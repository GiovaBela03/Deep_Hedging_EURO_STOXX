"""
Deep hedging of a short Euro Stoxx 50 call inside a multi-asset fund, with transaction costs.

A neural network learns a no-trade band around the Black-Scholes delta and is trained to
maximise the tail of the hedging P&L (CVaR 95%) plus its mean. It is compared with daily
and band-based Black-Scholes delta hedging on out-of-sample simulations, historical
windows and stress scenarios.

Usage:
    python deep_hedging.py [seed] [epochs] [lambda_mean]
    e.g. python deep_hedging.py 42 250 1.0

All results are written to a folder named results_lam<lambda>_ep<equity premium>/.
"""

import numpy as np
from scipy.stats import norm
import yfinance as yf
import datetime as dt
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import scipy
import matplotlib
import sys, os, csv, platform

# ==============================================================================
# 0: CONFIGURATION (all adjustable parameters in one place)
# ==============================================================================
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42

# --- Market parameters (held constant, by assumption) ---
risk_free = 0.02442
div_y = 0.038
cost = 0.002             # 20 bps (0.20%) per unit of notional traded

# --- Volatility risk premium: a stated assumption, not a market quote ---
# Estimated with analysis/vol_risk_premium.py (mean VSTOXX minus the historical volatility used in the model)
vrp_spread = 0.032861154863737276
vstoxx_override = None   # optional: e.g. 0.19 to price the premium with today's implied volatility
vrp_grid = (0.0, 0.02, 0.04, 0.06)   # scenarios for the sensitivity table

# --- Fund composition ---
# The equity sleeve represents an MSCI World ETF (SWDA). For simplicity it is modelled with the
# same simulated Euro Stoxx 50 path as the option (correlation = 1), plus the dividend yield and
# the equity premium below.
w_bond, w_equity, w_overlay = 0.50, 0.15, 0.35
collateral_earns_rf = True   # the capital of the overlay sleeve (35%) earns the risk-free rate
capital_eur = 100_000
equity_premium = 0.096       # estimated with analysis/equity_premium.py (SWDA historical CAGR minus risk-free)
equity_premium_grid = (0.0, 0.02, 0.04)

# --- Simulation ---
simulating_days = 30
simulation_number = 50000
oos_paths = 10000
stress_paths = 10000
hist_start = "2015-01-01"
data_start = "2006-01-01"
data_end = dt.datetime(2026, 11, 11)   # fixed end date, so results are reproducible

# --- Neural network and training ---
max_deviation = 0.10     # hard cap: |network delta - BSM delta| <= max_deviation at every step
learning_rate = 0.003
lr_final_factor = 0.05   # learning rate decays (cosine) down to learning_rate * lr_final_factor
num_epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 250
batch_size = 10000
alpha = 0.05             # CVaR level used in the loss (worst 5%)
# loss = -CVaR - lambda_mean * mean(P&L); lambda_mean = 0 gives a pure CVaR objective
lambda_mean = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0

# --- Benchmarks and statistics ---
band_benchmark = 0.05    # main band benchmark
band_grid = (0.02, 0.03, 0.05, 0.08, 0.10)   # BSM bands used to trace the cost/risk frontier
n_boot = 2000            # bootstrap resamples for confidence intervals

# --- Extra analyses and output ---
cost_grid_bps = (5, 10, 20, 50)   # trading costs for the sensitivity table
n_annual_sims = 20000             # simulated years for the annual view
# one folder per (lambda, equity premium) pair, so different settings are never mixed when aggregating
output_dir = f"results_lam{lambda_mean:g}_ep{equity_premium:g}"

np.random.seed(seed)
torch.manual_seed(seed)
assert abs(w_bond + w_equity + w_overlay - 1.0) < 1e-9, "Portfolio weights must sum to 1"
os.makedirs(output_dir, exist_ok=True)

# Results log: every printed number is also stored here and written to a CSV at the end
records = []


def rec(test, scope, name, metric, value):
    records.append({"seed": seed, "test": test, "scope": scope, "name": name,
                    "metric": metric, "value": float(value)})

# ==============================================================================
# 1: DATA AND MARKET PARAMETERS
# ==============================================================================
dat = yf.Ticker("^STOXX50E")
data = dat.history(start=data_start, end=data_end)["Close"].dropna()
if data.empty:
    raise RuntimeError("No data downloaded for ^STOXX50E: check the connection or the ticker.")

daily_log_returns = np.log(data / data.shift(1)).dropna()
sigma = float(daily_log_returns.std())
annual_sigma = sigma * np.sqrt(252)
S0 = float(data.iloc[-1])

# Implied volatility is used ONLY to price the premium received (not to simulate the paths)
if vstoxx_override is not None:
    implied_sigma = float(vstoxx_override)
    vrp_effective = implied_sigma - annual_sigma
else:
    implied_sigma = annual_sigma + vrp_spread
    vrp_effective = vrp_spread

print(f"S0: {S0:.2f} | Historical (realised) vol: {annual_sigma*100:.2f}% | "
      f"Implied vol: {implied_sigma*100:.2f}% (VRP {vrp_effective*100:.2f} points)")

# ==============================================================================
# 2: MONTE CARLO SIMULATION (risk-neutral measure)
# ==============================================================================
dt_step = 1.0 / 252.0
strike = S0 * 1.0

drift_daily = (risk_free - div_y - 0.5 * (annual_sigma ** 2)) * dt_step


def simulate_gbm_paths(n_paths):
    """Generate n_paths GBM price paths, shape (n_paths, days + 1), first column = S0.
    Training calls it at every epoch, so the network always sees new scenarios."""
    z = np.random.normal(0.0, 1.0, (n_paths, simulating_days))
    prices = S0 * np.exp(drift_daily + sigma * z).cumprod(axis=1)
    return np.concatenate([np.full((n_paths, 1), S0), prices], axis=1)

# ==============================================================================
# 3: BLACK-SCHOLES-MERTON FUNCTIONS
# ==============================================================================
def bsm_call_matrices(s_mat, strike, tau_mat, rate, div_y, sigma_val):
    sqrt_t = np.sqrt(tau_mat)
    d1 = (np.log(s_mat / strike) + (rate - div_y + 0.5 * (sigma_val ** 2)) * tau_mat) / (sigma_val * sqrt_t)
    d2 = d1 - sigma_val * sqrt_t

    price = s_mat * np.exp(-div_y * tau_mat) * norm.cdf(d1) - strike * np.exp(-rate * tau_mat) * norm.cdf(d2)
    delta = np.exp(-div_y * tau_mat) * norm.cdf(d1)
    return price, delta


def bsm_delta_gamma_torch(s_tens, strike, tau_tens, rate, div_y, sigma_val, t_total):
    """BSM delta and a dimensionless gamma used as a network input.
    gamma_feat = S * Gamma * sigma * sqrt(T_total) = exp(-q*tau) * phi(d1) * sqrt(T_total / tau).
    It measures how fast delta changes: high close to expiry with the price near the strike,
    i.e. when rebalancing matters most. It stays roughly in [0, 2.2], so it is well scaled."""
    sqrt_t = torch.sqrt(tau_tens)
    d1 = (torch.log(s_tens / strike) + (rate - div_y + 0.5 * (sigma_val ** 2)) * tau_tens) / (sigma_val * sqrt_t)
    disc = torch.exp(-div_y * tau_tens)
    delta = disc * torch.special.ndtr(d1)
    phi = torch.exp(-0.5 * d1 ** 2) / float(np.sqrt(2.0 * np.pi))
    gamma_feat = disc * phi * torch.sqrt(t_total / tau_tens)
    return delta, gamma_feat

# ==============================================================================
# 4: NEURAL NETWORK (HEDGING AGENT)
# ==============================================================================
class HedgingAgent(nn.Module):
    """The network outputs the half-width w of a no-trade band around the BSM delta.
    The trading rule is the same as the "BSM band" benchmark: if the held delta is inside
    [bsm - w, bsm + w] nothing is traded, otherwise the position moves to the edge of the band.
    Inputs (5): log-moneyness, sqrt(time to expiry), yesterday's delta, gap (bsm - yesterday's delta), gamma."""
    def __init__(self, input_dimension=5, hidden_dimension=64, max_deviation=0.10):
        super().__init__()
        self.max_deviation = max_deviation

        # no dropout: the hedging policy should be deterministic
        self.backbone = nn.Sequential(
            nn.Linear(input_dimension, hidden_dimension),
            nn.LayerNorm(hidden_dimension),
            nn.SiLU(),

            nn.Linear(hidden_dimension, hidden_dimension),
            nn.LayerNorm(hidden_dimension),
            nn.SiLU(),
        )

        self.band_head = nn.Linear(hidden_dimension, 1)
        # small weights and zero bias: sigmoid ~ 0.5 in every state -> w = max_deviation / 2 = 0.05 at start,
        # i.e. the network STARTS as the "BSM band 0.05" benchmark and then learns where to tighten or widen
        nn.init.normal_(self.band_head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.band_head.bias)

    def forward(self, x):
        delta_prev = x[:, 2:3]
        gap = x[:, 3:4]
        bsm_d = delta_prev + gap          # today's BSM delta (gap = bsm_d - delta_prev)

        h = self.backbone(x)
        # band half-width in (0, max_deviation): it is also the risk limit |network delta - BSM delta| <= w
        w = self.max_deviation * torch.sigmoid(self.band_head(h))

        # clamp the held delta inside the band: exactly the same rule as the np.where in the benchmark
        delta = torch.minimum(torch.maximum(delta_prev, bsm_d - w), bsm_d + w)

        return torch.clamp(delta, min=0.0, max=1.0)

# ==============================================================================
# 5: LOSS FUNCTION AND OVERLAY ACCOUNTING (WITH FINAL LIQUIDATION)
# ==============================================================================
def compute_loss(agent, s_full_tensor, strike, rate, div_y, annual_sigma, premium_t0, cost_rate=0.002, alpha=0.05,
                 lam=None):
    """Simulate hedging the short call and return (loss, overlay P&L per path, costs per path).
    P&L is in index points per 1 unit of notional.
    The loss is -CVaR(overlay) - lam * mean(overlay): the mean term makes trading costs count
    in ALL scenarios, not only in the worst 5% (lam = 0 gives a pure CVaR objective)."""
    if lam is None:
        lam = lambda_mean
    device = s_full_tensor.device
    n_paths = s_full_tensor.shape[0]
    n_days = s_full_tensor.shape[1] - 1
    dt_step = 1.0 / 252.0
    t_total = n_days * dt_step
    vol_scale = annual_sigma * np.sqrt(t_total)

    s_all_t = s_full_tensor[:, :-1]
    days_left_vec = torch.arange(n_days, 0, -1, dtype=torch.float32, device=device).unsqueeze(0)
    tau_all = days_left_vec * dt_step
    sqrt_tau_all = torch.sqrt(days_left_vec / float(n_days)).expand(n_paths, n_days)
    log_m_all = torch.log(s_all_t / strike) / vol_scale
    bsm_d_all, gamma_all = bsm_delta_gamma_torch(s_all_t, strike, tau_all, rate, div_y, annual_sigma, t_total)

    # Accounting at t = 0 (the premium received earns the risk-free rate)
    delta_prev = torch.zeros((n_paths, 1), dtype=torch.float32, device=device)
    cash_account = torch.full((n_paths, 1), float(premium_t0), dtype=torch.float32, device=device)
    total_costs = torch.zeros((n_paths, 1), dtype=torch.float32, device=device)
    growth_r = float(np.exp(rate * dt_step))
    div_factor = float(np.exp(div_y * dt_step) - 1.0)

    # Time loop over the life of the option (t = 0 to t = n_days - 1)
    for t in range(n_days):
        s_t = s_all_t[:, t:t + 1]
        log_m = log_m_all[:, t:t + 1]
        sqrt_tau = sqrt_tau_all[:, t:t + 1]
        bsm_d = bsm_d_all[:, t:t + 1]
        gap = bsm_d - delta_prev
        gamma_t = gamma_all[:, t:t + 1]

        x = torch.cat([log_m, sqrt_tau, delta_prev, gap, gamma_t], dim=1)
        delta_t = agent(x)

        trade = delta_t - delta_prev
        cost_t = cost_rate * torch.abs(trade) * s_t
        total_costs = total_costs + cost_t
        cash_account = cash_account - trade * s_t - cost_t
        cash_account = cash_account * growth_r + delta_t * s_t * div_factor
        delta_prev = delta_t

    # Final liquidation at expiry
    s_end = s_full_tensor[:, -1:]
    liquidation_cost = cost_rate * torch.abs(delta_prev) * s_end
    total_costs = total_costs + liquidation_cost

    portfolio_value_end = cash_account + delta_prev * s_end - liquidation_cost
    payoff = torch.clamp(s_end - strike, min=0.0)
    pnl_overlay = (portfolio_value_end - payoff).squeeze(1)

    # LOSS = -CVaR of the OVERLAY only (tail quality) - lam * mean of the overlay (costs in every scenario)
    sorted_pnl, _ = torch.sort(pnl_overlay)
    cutoff = max(1, round(alpha * n_paths))
    cvar = sorted_pnl[:cutoff].mean()

    return -cvar - lam * pnl_overlay.mean(), pnl_overlay, total_costs.squeeze(1)

# ==============================================================================
# 5B: BSM BENCHMARKS (DAILY AND WITH A NO-TRADE BAND)
# ==============================================================================
def bsm_backtest_pnl(s_full_np, strike, rate, div_y, annual_sigma, premium_t0, cost_rate=0.002, band=0.0):
    """BSM delta hedging. band = 0 -> rebalance every day to 100% of the theoretical delta.
    band > 0 -> rebalance only when delta drifts more than 'band' away, moving to the edge of the band.
    Returns (overlay P&L per path, costs per path), in the same units as compute_loss."""
    n_paths = s_full_np.shape[0]
    n_days = s_full_np.shape[1] - 1
    dt_step = 1.0 / 252.0

    s_all_t = s_full_np[:, :-1]
    days_left_vec = np.arange(n_days, 0, -1, dtype=np.float64).reshape(1, -1)
    tau_all = days_left_vec * dt_step

    _, bsm_d_all = bsm_call_matrices(s_all_t, strike, tau_all, rate, div_y, annual_sigma)

    delta_prev = np.zeros((n_paths, 1))
    cash_account = np.full((n_paths, 1), float(premium_t0))
    total_costs = np.zeros((n_paths, 1))
    growth_r = np.exp(rate * dt_step)
    div_factor = np.exp(div_y * dt_step) - 1.0

    for t in range(n_days):
        s_t = s_all_t[:, t:t + 1]
        bsm_d = bsm_d_all[:, t:t + 1]
        gap = bsm_d - delta_prev
        delta_t = np.where(gap > band, bsm_d - band,
                           np.where(gap < -band, bsm_d + band, delta_prev))
        delta_t = np.clip(delta_t, 0.0, 1.0)

        trade = delta_t - delta_prev
        cost_t = cost_rate * np.abs(trade) * s_t
        total_costs = total_costs + cost_t
        cash_account = cash_account - trade * s_t - cost_t
        cash_account = cash_account * growth_r + delta_t * s_t * div_factor
        delta_prev = delta_t

    s_end = s_full_np[:, -1:]
    liquidation_cost = cost_rate * np.abs(delta_prev) * s_end
    total_costs = total_costs + liquidation_cost

    portfolio_value_end = cash_account + delta_prev * s_end - liquidation_cost
    payoff = np.maximum(s_end - strike, 0.0)
    pnl_overlay = (portfolio_value_end - payoff).squeeze(1)

    return pnl_overlay, total_costs.squeeze(1)

# ==============================================================================
# 5C: FUND (50% bonds + 15% equity + 35% overlay), METRICS AND COMPARISONS
# ==============================================================================
NN_NAME = "Neural network"
DAILY_NAME = "BSM daily"


def band_label(b):
    return f"BSM band {b:.2f}"


band_name = band_label(band_benchmark)            # main band benchmark (0.05)
wide_band_name = band_label(max_deviation)        # band as wide as the network's limit (0.10)
# all BSM bands to compute (the main one is always included, even if not in the grid)
all_bands = sorted(set(round(b, 4) for b in band_grid) | {round(band_benchmark, 4), round(max_deviation, 4)})
# references for the direct network-vs-benchmark comparisons
compare_refs = [DAILY_NAME, band_name] + ([wide_band_name] if wide_band_name != band_name else [])

NO_OVERLAY_NAME = f"No overlay ({(w_bond + w_overlay)*100:.0f}% bonds + {w_equity*100:.0f}% equity)"


def fund_return(pnl_overlay, s_0, s_end, n_days, rate, div_y, eq_prem=None):
    """Fund return as a fraction of NAV (NAV = S0 per 1 unit of notional)."""
    ep = equity_premium if eq_prem is None else eq_prem
    t_total = n_days / 252.0
    r_bond = np.exp(rate * t_total) - 1.0
    r_eq = (s_end / s_0) * np.exp((div_y + ep) * t_total) - 1.0
    r_ovl = pnl_overlay / s_0
    r_collat = r_bond if collateral_earns_rf else 0.0
    return w_bond * r_bond + w_equity * r_eq + w_overlay * (r_ovl + r_collat)


def risk_metrics(x):
    s = np.sort(x)
    n = len(s)
    c95 = max(1, round(0.05 * n))
    c99 = max(1, round(0.01 * n))
    return {"mean": x.mean(), "std": x.std(), "var95": s[c95 - 1], "var99": s[c99 - 1], "cvar95": s[:c95].mean()}


def cvar_of(x, level=0.05):
    k = max(1, round(level * len(x)))
    return np.partition(x, k - 1)[:k].mean()


def run_strategies(agent, device, s_full_np, strike, premium, hedge_sigma, cost_rate):
    """Run all strategies on the same paths: daily BSM, BSM with several bands, neural network."""
    out = {}
    out[DAILY_NAME] = bsm_backtest_pnl(s_full_np, strike, risk_free, div_y, hedge_sigma, premium,
                                       cost_rate=cost_rate, band=0.0)
    for b in all_bands:
        out[band_label(b)] = bsm_backtest_pnl(s_full_np, strike, risk_free, div_y, hedge_sigma, premium,
                                              cost_rate=cost_rate, band=b)
    s_t = torch.tensor(s_full_np, dtype=torch.float32, device=device)
    with torch.no_grad():
        _, ovl, costs = compute_loss(agent, s_t, strike, risk_free, div_y, hedge_sigma, premium,
                                     cost_rate=cost_rate, alpha=alpha)
    out[NN_NAME] = (ovl.cpu().numpy().astype(np.float64), costs.cpu().numpy().astype(np.float64))
    return out


def print_risk_report(title, results, s_full_np, test_id=None, eq_prem=None):
    """Risk tables in % (negative values = loss): overlay first, then the whole fund."""
    s0 = s_full_np[:, 0]
    s_end = s_full_np[:, -1]
    n_days = s_full_np.shape[1] - 1
    print(f"\n==================== {title} ====================")
    print("OVERLAY (return in % of the hedged notional)")
    for name, (ovl, costs) in results.items():
        m = risk_metrics(ovl / s0)
        print(f"{name:15s} | Mean {m['mean']*100:7.3f}% | Std {m['std']*100:6.3f}% | VaR95 {m['var95']*100:7.3f}% | "
              f"VaR99 {m['var99']*100:7.3f}% | CVaR95 {m['cvar95']*100:7.3f}% | Costs {np.mean(costs / s0)*100:6.3f}%")
        if test_id:
            for k, v in m.items():
                rec(test_id, "overlay", name, k, v)
            rec(test_id, "overlay", name, "costs", np.mean(costs / s0))
    print(f"FUND (% of NAV; last column in EUR on a capital of {capital_eur:,.0f})")
    for name, (ovl, costs) in results.items():
        m = risk_metrics(fund_return(ovl, s0, s_end, n_days, risk_free, div_y, eq_prem))
        print(f"{name:15s} | Mean {m['mean']*100:7.3f}% | Std {m['std']*100:6.3f}% | VaR95 {m['var95']*100:7.3f}% | "
              f"VaR99 {m['var99']*100:7.3f}% | CVaR95 {m['cvar95']*100:7.3f}% | CVaR95 {m['cvar95']*capital_eur:9.0f} EUR")
        if test_id:
            for k, v in m.items():
                rec(test_id, "fund", name, k, v)
    c_nn = np.mean(results[NN_NAME][1] / s0)
    for ref in compare_refs:
        c_ref = np.mean(results[ref][1] / s0)
        diff = (c_ref - c_nn) / c_ref * 100.0 if c_ref > 0 else 0.0
        print(f"--> Trading costs: network vs {ref}: {diff:+.1f}% (positive = the network spends less)")
        if test_id:
            rec(test_id, "overlay", f"Network vs {ref}", "cost_saving_pct", diff)


def paired_bootstrap(a, b, stat_fn, n_boot=2000, seed=0):
    """Difference stat(a) - stat(b) with a 95% CI from a PAIRED bootstrap (same paths resampled for both)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = stat_fn(a[idx]) - stat_fn(b[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return stat_fn(a) - stat_fn(b), lo, hi


def print_paired_comparison(results, s_full_np):
    """Can the network-vs-benchmark difference be told apart from Monte Carlo noise? (overlay, % of notional)"""
    s0 = s_full_np[:, 0]
    nn_ret = results[NN_NAME][0] / s0
    nn_cost = results[NN_NAME][1] / s0
    print("STATISTICAL COMPARISON (network - benchmark, 95% CI from paired bootstrap; CVaR and mean: "
          "positive = better for the network; costs: negative = the network spends less)")
    for ref in compare_refs:
        ref_ret = results[ref][0] / s0
        ref_cost = results[ref][1] / s0
        for label, fn, a, b in [("CVaR95 overlay", cvar_of, nn_ret, ref_ret),
                                ("Mean overlay", np.mean, nn_ret, ref_ret),
                                ("Costs", np.mean, nn_cost, ref_cost)]:
            d, lo, hi = paired_bootstrap(a, b, fn, n_boot=n_boot)
            verdict = "significant" if (lo > 0 or hi < 0) else "NOT distinguishable from zero"
            print(f"  vs {ref:14s} | {label:15s}: {d*100:+8.3f}%  95% CI [{lo*100:+8.3f}%, {hi*100:+8.3f}%]  -> {verdict}")


def print_vrp_sensitivity(results, s_full_np, strike, premium_used):
    """The VRP changes the premium, so it shifts the P&L of EVERY strategy by a constant (and does not
    change the network's optimal policy, because CVaR is translation-invariant). The table is exact."""
    s0 = s_full_np[:, 0]
    n_days = s_full_np.shape[1] - 1
    tau = np.array([[n_days / 252.0]])
    grid = sorted(set(round(v, 4) for v in vrp_grid) | {round(vrp_effective, 4)})
    print("\nSENSITIVITY TO THE VRP (overlay, % of notional: mean | CVaR95)")
    names = list(results.keys())
    print("VRP (vol points) | Premium (points) | " + " | ".join(f"{n:^21s}" for n in names))
    for v in grid:
        prem_v = float(bsm_call_matrices(np.array([[s0[0]]]), strike, tau, risk_free, div_y, annual_sigma + v)[0][0, 0])
        shift = (prem_v - premium_used) * np.exp(risk_free * n_days / 252.0)
        cells = []
        for n in names:
            r = (results[n][0] + shift) / s0
            cells.append(f"{r.mean()*100:7.3f}% | {cvar_of(r)*100:7.3f}%")
        mark = " *" if abs(v - round(vrp_effective, 4)) < 1e-9 else "  "
        print(f"{v*100:8.1f}{mark:5s}   | {prem_v:13.1f}  | " + " | ".join(cells))
    print("(* = assumption used in the rest of the script)")

# ==============================================================================
# 5D: DOES THE OVERLAY IMPROVE THE FUND? / ANNUAL VIEW / COST SENSITIVITY
# ==============================================================================

def fund_return_no_overlay(s_0, s_end, n_days, rate, div_y, eq_prem=None):
    ep = equity_premium if eq_prem is None else eq_prem
    t_total = n_days / 252.0
    r_bond = np.exp(rate * t_total) - 1.0
    r_eq = (s_end / s_0) * np.exp((div_y + ep) * t_total) - 1.0
    return (w_bond + w_overlay) * r_bond + w_equity * r_eq


def fund_variants(results, s_full_np, eq_prem=None):
    s0 = s_full_np[:, 0]
    s_end = s_full_np[:, -1]
    n_days = s_full_np.shape[1] - 1
    r_bond = np.exp(risk_free * n_days / 252.0) - 1.0
    variants = {
        "100% bonds": np.full(len(s0), r_bond),
        NO_OVERLAY_NAME: fund_return_no_overlay(s0, s_end, n_days, risk_free, div_y, eq_prem),
    }
    for name, (ovl, _) in results.items():
        variants[f"With overlay: {name}"] = fund_return(ovl, s0, s_end, n_days, risk_free, div_y, eq_prem)
    return variants


def print_fund_comparison(test_id, title, results, s_full_np, with_bootstrap=False, eq_prem=None):
    """The key question: does adding the overlay improve the fund compared with not having it?"""
    variants = fund_variants(results, s_full_np, eq_prem)
    keys = list(variants)
    base = variants[keys[1]]
    print(f"\nDOES THE OVERLAY IMPROVE THE FUND? ({title}; return per {s_full_np.shape[1]-1}-trading-day cycle, % of NAV)")
    for k in keys:
        m = risk_metrics(variants[k])
        print(f"{k:58s} | Mean {m['mean']*100:7.3f}% | Std {m['std']*100:6.3f}% | CVaR95 {m['cvar95']*100:7.3f}% | "
              f"CVaR95 {m['cvar95']*capital_eur:8.0f} EUR")
        for kk in ("mean", "std", "cvar95"):
            rec(test_id, "fund_variant", k, kk, m[kk])
    print("Value added by the overlay = fund with overlay - fund without overlay (basis points of NAV; 1 bp = 0.01%)")
    for k in keys[2:]:
        fr = variants[k]
        d_mean = fr.mean() - base.mean()
        d_cvar = cvar_of(fr) - cvar_of(base)
        rec(test_id, "fund_variant", k, "delta_mean_vs_no_overlay", d_mean)
        rec(test_id, "fund_variant", k, "delta_cvar95_vs_no_overlay", d_cvar)
        line = f"  {k:36s} | Delta mean {d_mean*1e4:+7.2f} bp | Delta CVaR95 {d_cvar*1e4:+7.2f} bp"
        if with_bootstrap:
            _, lo_m, hi_m = paired_bootstrap(fr, base, np.mean, n_boot=n_boot)
            _, lo_c, hi_c = paired_bootstrap(fr, base, cvar_of, n_boot=n_boot)
            line += f" | 95% CI mean [{lo_m*1e4:+.2f}, {hi_m*1e4:+.2f}] | 95% CI CVaR [{lo_c*1e4:+.2f}, {hi_c*1e4:+.2f}]"
        print(line)
    print("Note: the value added depends on the assumed VRP (see the VRP sensitivity): with a low or zero VRP "
          "the overlay can become negative.")


def print_annual_view(test_id, results, s_full_np):
    """Annual view: chains several cycles by drawing (with replacement) the returns of the simulated cycles."""
    n_days = s_full_np.shape[1] - 1
    cycles = max(1, round(252.0 / n_days))
    annualization = 252.0 / (cycles * n_days)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, s_full_np.shape[0], (n_annual_sims, cycles))   # SAME draws for every fund
    print(f"\nANNUAL VIEW ({n_annual_sims} simulated years; 1 year = {cycles} cycles of {n_days} trading days = "
          f"{cycles*n_days} days, annualised to 252)")
    print(f"Assumptions: independent cycles, drawn from the Test 1 scenarios. "
          f"Assumed equity premium: {equity_premium * 100:.1f}% per year over the risk-free rate.")
    for k, fr in fund_variants(results, s_full_np).items():
        ann = np.prod(1.0 + fr[idx], axis=1) ** annualization - 1.0
        m = risk_metrics(ann)
        p_neg = float((ann < 0).mean())
        worst = float(ann.min())
        print(f"{k:58s} | Mean {m['mean']*100:6.2f}% | Std {m['std']*100:5.2f}% | VaR95 {m['var95']*100:6.2f}% | "
              f"CVaR95 {m['cvar95']*100:6.2f}% | Worst year {worst*100:6.2f}% | Negative year {p_neg*100:5.1f}% | "
              f"CVaR95 {m['cvar95']*capital_eur:8.0f} EUR")
        for kk in ("mean", "std", "var95", "cvar95"):
            rec(test_id + "_ANNUAL", "fund_variant", k, kk, m[kk])
        rec(test_id + "_ANNUAL", "fund_variant", k, "prob_negative_year", p_neg)
        rec(test_id + "_ANNUAL", "fund_variant", k, "worst_year", worst)


def print_equity_premium_sensitivity(test_id, results, s_full_np):
    """How the fund (annual view) changes with the assumed equity premium."""
    n_days = s_full_np.shape[1] - 1
    cycles = max(1, round(252.0 / n_days))
    annualization = 252.0 / (cycles * n_days)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, s_full_np.shape[0], (n_annual_sims, cycles))
    show = ("100% bonds", "No overlay", "With overlay: " + band_name, "With overlay: " + NN_NAME)
    print("\nSENSITIVITY TO THE EQUITY PREMIUM (annual view; premium = expected annual equity return over the risk-free rate)")
    print("Premium | Fund                                                       |  Mean |   Std | CVaR95 | Negative year")
    for ep in sorted(set(equity_premium_grid) | {equity_premium}):
        for k, fr in fund_variants(results, s_full_np, eq_prem=ep).items():
            if not k.startswith(show):
                continue
            ann = np.prod(1.0 + fr[idx], axis=1) ** annualization - 1.0
            m = risk_metrics(ann)
            p_neg = float((ann < 0).mean())
            print(f"{ep*100:5.1f}% | {k:58s} | {m['mean']*100:5.2f}% | {m['std']*100:4.2f}% | {m['cvar95']*100:6.2f}% | {p_neg*100:6.1f}%")
            for kk in ("mean", "std", "cvar95"):
                rec(test_id + "_EQUITY_PREMIUM", "fund_variant", f"{k} @premium{ep*100:.1f}%", kk, m[kk])
            rec(test_id + "_EQUITY_PREMIUM", "fund_variant", f"{k} @premium{ep*100:.1f}%", "prob_negative_year", p_neg)


def print_cost_sensitivity(agent, device, s_full_np, strike, premium, hedge_sigma):
    """Same strategies with different trading costs. The network is trained at the base cost and NOT retrained."""
    s0 = s_full_np[:, 0]
    print(f"\nSENSITIVITY TO TRADING COSTS (overlay, % of notional). Network trained at {cost*1e4:.0f} bps, not retrained.")
    print("Cost (bps) | Strategy        |    Mean |  CVaR95 |   Costs")
    for bps in cost_grid_bps:
        res = run_strategies(agent, device, s_full_np, strike, premium, hedge_sigma, bps / 1e4)
        for name, (ovl, costs) in res.items():
            r = ovl / s0
            c = float(np.mean(costs / s0))
            print(f"{bps:10.0f} | {name:15s} | {r.mean()*100:6.3f}% | {cvar_of(r)*100:6.3f}% | {c*100:6.3f}%")
            rec("COST_SENS", "overlay", f"{name} @{bps}bps", "mean", r.mean())
            rec("COST_SENS", "overlay", f"{name} @{bps}bps", "cvar95", cvar_of(r))
            rec("COST_SENS", "overlay", f"{name} @{bps}bps", "costs", c)

# ==============================================================================
# 6: TRAINING LOOP
# ==============================================================================
def train_hedging_agent(strike, premium_init, annual_sigma):
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Training on: {device} | lambda_mean = {lambda_mean:g} | max band = {max_deviation}")

    agent = HedgingAgent(input_dimension=5, hidden_dimension=64, max_deviation=max_deviation).to(device)
    agent.train()

    optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate)
    # decaying (cosine) learning rate: large steps at the start, fine steps at the end
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs,
                                                           eta_min=learning_rate * lr_final_factor)

    train_history = []
    cutoff = max(1, round(alpha * batch_size))

    for epoch in range(num_epochs):
        # NEW scenarios at every epoch
        s_epoch = torch.tensor(simulate_gbm_paths(simulation_number), dtype=torch.float32, device=device)
        perm = torch.randperm(simulation_number, device=device)
        epoch_losses, epoch_pnls, epoch_cvars = [], [], []

        for i in range(0, simulation_number, batch_size):
            batch_s = s_epoch[perm[i:i + batch_size]]

            optimizer.zero_grad()

            loss, pnl, _ = compute_loss(
                agent, batch_s, strike, risk_free, div_y, annual_sigma, premium_init,
                cost_rate=cost, alpha=alpha, lam=lambda_mean
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())
            epoch_pnls.append(pnl.mean().item())
            epoch_cvars.append(torch.sort(pnl.detach())[0][:cutoff].mean().item())

        scheduler.step()
        train_history.append(float(np.mean(epoch_losses)))

        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f"Epoch {epoch:3d}/{num_epochs:3d} | Loss: {np.mean(epoch_losses):8.4f} | "
                  f"Overlay CVaR: {np.mean(epoch_cvars):8.4f} | Mean overlay P&L: {np.mean(epoch_pnls):8.4f} "
                  f"(index points) | lr {scheduler.get_last_lr()[0]:.5f}")

    print("Training completed.")
    agent.eval()
    return agent, device, train_history


# Premium received at t = 0, priced with implied volatility (includes the VRP)
premium_t0_arr, _ = bsm_call_matrices(
    np.array([[S0]]), strike, np.array([[simulating_days / 252.0]]),
    risk_free, div_y, implied_sigma
)
premium_t0 = float(premium_t0_arr[0, 0])
print(f"ATM call premium received at t = 0 (with VRP): {premium_t0:.2f} points\n")

trained_agent, current_device, train_history = train_hedging_agent(strike, premium_t0, annual_sigma)

# Save weights and learning curve
torch.save(trained_agent.state_dict(), os.path.join(output_dir, f"agent_seed{seed}.pt"))
rec("TRAIN", "loss", "-CVaR - lambda*mean (index points)", "first_epoch", train_history[0])
rec("TRAIN", "loss", "-CVaR - lambda*mean (index points)", "last_epoch", train_history[-1])
plt.figure(figsize=(7, 4))
plt.plot(train_history)
plt.title(f"Learning curve (seed {seed}, lambda {lambda_mean:g}): -CVaR - lambda*mean per epoch")
plt.xlabel("Epoch")
plt.ylabel("Loss (index points)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"learning_curve_seed{seed}.png"), dpi=130)
plt.close()

# ==============================================================================
# 7: TEST 1 - OUT-OF-SAMPLE (paths never seen in training)
# ==============================================================================
z_oos = np.random.normal(0.0, 1.0, (oos_paths, simulating_days))
simulated_prices_oos = S0 * np.exp(drift_daily + sigma * z_oos).cumprod(axis=1)
s_full_oos_np = np.concatenate([np.full((oos_paths, 1), S0), simulated_prices_oos], axis=1)

print(f"\n--- Test 1: out-of-sample ({oos_paths} scenarios) ---")
res_oos = run_strategies(trained_agent, current_device, s_full_oos_np, strike, premium_t0, annual_sigma, cost)
print_risk_report(f"TEST 1: OUT-OF-SAMPLE ({oos_paths} scenarios)", res_oos, s_full_oos_np, test_id="T1_OOS")
print_paired_comparison(res_oos, s_full_oos_np)
print_vrp_sensitivity(res_oos, s_full_oos_np, strike, premium_t0)
print_fund_comparison("T1_OOS", "Test 1, out-of-sample", res_oos, s_full_oos_np, with_bootstrap=True)
print_annual_view("T1_OOS", res_oos, s_full_oos_np)
print_equity_premium_sensitivity("T1_OOS", res_oos, s_full_oos_np)
print_cost_sensitivity(trained_agent, current_device, s_full_oos_np, strike, premium_t0, annual_sigma)

# ==============================================================================
# 8: TEST 2 - REAL HISTORY (since 2015)
# ==============================================================================
# On historical windows the price path already contains the realised equity return,
# so no extra equity premium is added to the equity sleeve (eq_prem = 0).
print("\n--- Test 2: real history (30-trading-day windows) ---")
window_days = simulating_days
prices_history = data[data.index >= hist_start].values.astype(np.float64)

# 31-price windows normalised to their own S0: strike = 1, premium per 1 unit of notional
# (the model is homogeneous in the price level, so results are directly in % of notional).
windows_all = np.lib.stride_tricks.sliding_window_view(prices_history, window_days + 1)
windows_all = windows_all / windows_all[:, [0]]
windows_non_overlap = windows_all[::window_days]

premium_unit = float(bsm_call_matrices(
    np.array([[1.0]]), 1.0, np.array([[window_days / 252.0]]), risk_free, div_y, implied_sigma)[0][0, 0])

res_hist_non = run_strategies(trained_agent, current_device, windows_non_overlap, 1.0, premium_unit, annual_sigma, cost)
print_risk_report(f"TEST 2a: HISTORY, NON-OVERLAPPING WINDOWS (N={len(windows_non_overlap)}) - main test",
                  res_hist_non, windows_non_overlap, test_id="T2a_HIST_NON_OVERLAP", eq_prem=0.0)
print_fund_comparison("T2a_HIST_NON_OVERLAP", "Test 2a, history", res_hist_non, windows_non_overlap, eq_prem=0.0)

res_hist_all = run_strategies(trained_agent, current_device, windows_all, 1.0, premium_unit, annual_sigma, cost)
print_risk_report(f"TEST 2b: HISTORY, ALL OVERLAPPING WINDOWS (N={len(windows_all)}, ~{len(windows_all)//window_days} independent)",
                  res_hist_all, windows_all, test_id="T2b_HIST_OVERLAP", eq_prem=0.0)
print("Limits of Test 2: volatility, rate (2.442%), dividend yield and premium are constant over the whole period; "
      "volatility is estimated on the full history (including data after each window).")

# ==============================================================================
# 9: TEST 3 - STRESS (volatility x1.5, costs x2)
# ==============================================================================
print("\n--- Test 3: stress test (volatility x1.5, costs x2) ---")
stressed_sigma = annual_sigma * 1.5
stressed_cost = cost * 2.0

drift_stress = (risk_free - div_y - 0.5 * (stressed_sigma ** 2)) * dt_step
sigma_daily_stress = stressed_sigma / np.sqrt(252)
z_stress = np.random.normal(0.0, 1.0, (stress_paths, simulating_days))
simulated_prices_stress = S0 * np.exp(drift_stress + sigma_daily_stress * z_stress).cumprod(axis=1)
s_full_stress_np = np.concatenate([np.full((stress_paths, 1), S0), simulated_prices_stress], axis=1)

# 3a: the hedger does NOT know about the volatility shock (delta computed with the original vol): a true robustness test
res_stress_a = run_strategies(trained_agent, current_device, s_full_stress_np, strike, premium_t0,
                              annual_sigma, stressed_cost)
print_risk_report("TEST 3a: STRESS, hedger NOT informed of the volatility shock", res_stress_a, s_full_stress_np,
                  test_id="T3a_STRESS_UNINFORMED")
print_paired_comparison(res_stress_a, s_full_stress_np)
print_fund_comparison("T3a_STRESS_UNINFORMED", "Test 3a, stress", res_stress_a, s_full_stress_np)

# 3b: the hedger recalibrates volatility immediately
res_stress_b = run_strategies(trained_agent, current_device, s_full_stress_np, strike, premium_t0,
                              stressed_sigma, stressed_cost)
print_risk_report("TEST 3b: STRESS, hedger INFORMED of the volatility shock", res_stress_b, s_full_stress_np,
                  test_id="T3b_STRESS_INFORMED")

# ==============================================================================
# 10: CHARTS (out-of-sample histograms, overlay and fund)
# ==============================================================================
s0_oos = s_full_oos_np[:, 0]
s_end_oos = s_full_oos_np[:, -1]
colors = {DAILY_NAME: "tab:red", band_name: "tab:green", NN_NAME: "tab:blue"}
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for name, (ovl, _) in res_oos.items():
    if name not in colors:      # the extra bands only appear in the frontier chart below
        continue
    axes[0].hist(ovl / s0_oos * 100, bins=80, alpha=0.45, density=True, label=name, color=colors[name])
    fr = fund_return(ovl, s0_oos, s_end_oos, simulating_days, risk_free, div_y)
    axes[1].hist(fr * 100, bins=80, alpha=0.45, density=True, label=name, color=colors[name])
axes[0].set_title("OVERLAY: final P&L (% of notional) - out-of-sample")
axes[1].set_title("FUND (50% bonds + 15% equity + 35% overlay): return (% of NAV)")
for ax in axes:
    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("%")
    ax.set_ylabel("Probability density")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"hedging_comparison_seed{seed}.png"), dpi=150)
plt.close()

# Cost/risk frontier (Test 1): each point is a strategy. The network truly beats the bands only if it lies
# ABOVE the curve traced by the BSM bands (same cost/mean with a better CVaR, or vice versa).
band_pts = [(np.mean(res_oos[band_label(b)][1] / s0_oos) * 100, cvar_of(res_oos[band_label(b)][0] / s0_oos) * 100,
             np.mean(res_oos[band_label(b)][0] / s0_oos) * 100, b) for b in all_bands]
nn_ovl, nn_cost = res_oos[NN_NAME]
nn_pt = (np.mean(nn_cost / s0_oos) * 100, cvar_of(nn_ovl / s0_oos) * 100, np.mean(nn_ovl / s0_oos) * 100)
dly_ovl, dly_cost = res_oos[DAILY_NAME]
dly_pt = (np.mean(dly_cost / s0_oos) * 100, cvar_of(dly_ovl / s0_oos) * 100, np.mean(dly_ovl / s0_oos) * 100)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, ix, xlabel in ((axes[0], 0, "Mean trading costs (% of notional)"), (axes[1], 2, "Mean overlay P&L (% of notional)")):
    ax.plot([p[ix] for p in band_pts], [p[1] for p in band_pts], "o-", color="tab:green", label="BSM with band")
    for p in band_pts:
        ax.annotate(f"{p[3]:.2f}", (p[ix], p[1]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.plot(dly_pt[ix], dly_pt[1], "s", color="tab:red", label=DAILY_NAME)
    ax.plot(nn_pt[ix], nn_pt[1], "*", color="tab:blue", markersize=15, label=NN_NAME)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Overlay CVaR95 (% of notional, higher = better)")
    ax.grid(True, alpha=0.3)
    ax.legend()
axes[0].set_title("Frontier: tail vs costs (better = top left)")
axes[1].set_title("Frontier: tail vs mean (better = top right)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"frontier_seed{seed}.png"), dpi=150)
plt.close()

# ==============================================================================
# 11: SAVE RESULTS (CSV) AND RUN INFORMATION
# ==============================================================================
with open(os.path.join(output_dir, f"results_seed{seed}.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["seed", "test", "scope", "name", "metric", "value"])
    writer.writeheader()
    writer.writerows(records)

with open(os.path.join(output_dir, f"run_info_seed{seed}.txt"), "w") as f:
    f.write(f"seed: {seed}\n")
    f.write(f"equity_premium: {equity_premium}\n")
    f.write(f"run date: {dt.datetime.now().isoformat(timespec='seconds')}\n")
    f.write(f"last data day: {data.index[-1]}\n")
    f.write(f"S0: {S0:.2f} | annual historical vol: {annual_sigma:.4f} | implied vol: {implied_sigma:.4f} | premium: {premium_t0:.2f}\n")
    f.write(f"device: {current_device} | epochs: {num_epochs} | batch: {batch_size} | lr: {learning_rate}\n")
    f.write(f"max_deviation (max band): {max_deviation} | lambda_mean: {lambda_mean} | final lr: {learning_rate * lr_final_factor} "
            f"| benchmark band: {band_benchmark} | comparison bands: {all_bands}\n")
    f.write(f"cost: {cost} | risk_free: {risk_free} | div_y: {div_y} | VRP: {vrp_effective:.4f}\n")
    f.write(f"weights: bonds {w_bond} / equity {w_equity} / overlay {w_overlay} | collateral earns r_f: {collateral_earns_rf}\n")
    f.write(f"python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | "
            f"torch {torch.__version__} | matplotlib {matplotlib.__version__} | yfinance {getattr(yf, '__version__', 'n/a')}\n")

print(f"\nSaved in '{output_dir}/': results_seed{seed}.csv, agent_seed{seed}.pt, learning_curve_seed{seed}.png, "
      f"hedging_comparison_seed{seed}.png, frontier_seed{seed}.png, run_info_seed{seed}.txt")
