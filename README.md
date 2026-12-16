# Deep Hedging with Transaction Costs: a Euro Stoxx 50 Option Overlay

A neural network learns how to hedge a short at-the-money call on the Euro Stoxx 50 held inside a multi-asset fund, when every trade costs money. It is compared with classical Black-Scholes delta hedging on simulated scenarios, on real historical data since 2015 and under stress.

**Headline result.** Out of sample, the network has the best tail risk of all the strategies tested (CVaR 95% of −1.10% of notional, against −1.36% for daily delta hedging and −1.23% for the best fixed band) while spending 31% less on trading costs than daily hedging. The same ranking holds on real data since 2015 and under stress. At the level of the whole fund, however, the gain does not carry over (see Results).

## The problem

A fund sells a one-month at-the-money call on the Euro Stoxx 50 to collect the option premium (an "overlay") and hedges the exposure by trading the index. Hedging every day removes most of the risk but is expensive; hedging less often saves costs but leaves more risk in the tails. The question is whether a neural network can find a better trade-off than the standard rules.

**Fund composition**

| Sleeve | Weight | Modelled as |
|---|---|---|
| Bonds | 50% | Risk-free rate |
| Equity | 15% | iShares Core MSCI World (SWDA), proxied by the Euro Stoxx 50 path |
| Option overlay | 35% | Short ATM call on the Euro Stoxx 50, delta-hedged; the capital earns the risk-free rate |

## Method

**Market model.** Daily Euro Stoxx 50 prices from Yahoo Finance (2006 to 10 November 2026). Price paths are simulated with a geometric Brownian motion under the risk-neutral measure, using the historical volatility of the index.

**Option pricing.** The premium received is priced with Black-Scholes using an implied volatility equal to historical volatility plus a volatility risk premium (VRP), estimated from the VSTOXX index (see `analysis/vol_risk_premium.py`).

**Hedging network.** A feed-forward network (two hidden layers of 64 units, LayerNorm, SiLU) does not choose the hedge directly: it chooses the width of a no-trade band around the Black-Scholes delta. If the current position is inside the band nothing is traded; otherwise the position moves to the edge of the band. The band is capped at ±0.10 delta, which also acts as a risk limit. Inputs: moneyness, time to expiry, current position, distance from the Black-Scholes delta and a scaled gamma.

**Objective.** The network maximises the expected shortfall (CVaR 95%) of the overlay P&L plus its mean, net of transaction costs of 20 basis points per unit traded. New Monte Carlo scenarios (50,000 paths) are generated at every training epoch; training uses Adam with a cosine learning-rate schedule.

**Benchmarks.** Daily Black-Scholes delta hedging, and band-based delta hedging with fixed bands from 0.02 to 0.10.

**Tests**
1. **Out of sample:** 10,000 new simulated paths, with risk measures (VaR 95%/99%, CVaR 95%, costs) for the overlay and for the whole fund, and paired bootstrap 95% confidence intervals for the differences between strategies.
2. **Real history:** rolling 30-day windows of the Euro Stoxx 50 since 2015 (non-overlapping and overlapping).
3. **Stress:** volatility ×1.5 and costs ×2, with a hedger that does and does not know about the volatility shock.

Sensitivity analyses cover the VRP, trading costs (5 to 50 bps) and the equity premium. An annual view chains 30-day cycles to show the fund's yearly risk.

## Results

Five training seeds. Values are the mean ± standard deviation across seeds, in % of the hedged notional per 30-trading-day cycle (negative = loss). CVaR 95% is the average of the worst 5% of outcomes, so a higher value is better.

**Option overlay, Test 1 (10,000 out-of-sample paths)**

| Strategy | Mean P&L | CVaR 95% | Trading costs |
|---|---|---|---|
| BSM daily | −0.09 ± 0.00 | −1.36 ± 0.03 | 0.54 ± 0.00 |
| BSM band 0.03 | +0.02 ± 0.00 | −1.23 ± 0.03 | 0.43 ± 0.00 |
| BSM band 0.05 | +0.07 ± 0.00 | −1.26 ± 0.02 | 0.38 ± 0.00 |
| BSM band 0.10 | +0.14 ± 0.01 | −1.63 ± 0.02 | 0.32 ± 0.00 |
| **Neural network** | +0.08 ± 0.01 | **−1.10 ± 0.01** | 0.37 ± 0.00 |

![Tail risk vs trading costs](figures/frontier_across_seeds.png)

No fixed band reaches the network's combination of cost and tail risk: it sits above the curve traced by the Black-Scholes bands.

**Other tests (overlay, CVaR 95%)**

| Strategy | Real history since 2015 (non-overlapping windows) | Stress, hedger not informed | Stress, hedger informed |
|---|---|---|---|
| BSM daily | −2.63 | −5.45 ± 0.05 | −4.13 ± 0.02 |
| BSM band 0.05 | −2.18 | −4.81 ± 0.05 | −3.89 ± 0.01 |
| BSM band 0.10 | −1.95 | −4.56 ± 0.02 | −4.44 ± 0.01 |
| **Neural network** | **−1.88 ± 0.00** | **−4.43 ± 0.03** | **−3.62 ± 0.01** |

Under stress every strategy loses money on average, because the premium was priced with the original volatility. With trading costs of 50 bps the network's advantage widens (CVaR −1.82% against −2.06% for the 0.05 band and −2.52% for daily hedging). At 5 bps the strategies are almost equal.

**Whole fund (50% bonds, 15% equity, 35% overlay), Test 1**

| Fund | Annual mean return | Annual CVaR 95% | Probability of a negative year |
|---|---|---|---|
| Without overlay (85% bonds + 15% equity) | 3.91% | −2.96% | 12.9% |
| With overlay, BSM daily | 3.62% | −3.13% | 14.3% |
| With overlay, BSM band 0.05 | 4.11% | −2.85% | 11.4% |
| With overlay, neural network | 4.14% | −3.07% | 12.0% |

The network is trained to protect the tail of the overlay alone, not of the whole fund. At fund level it adds about 2.7 bp of return per cycle but makes the fund's 30-day CVaR about 17 bp worse than the fund without an overlay, while the 0.05 band costs about 11 bp. These fund figures also depend on the assumed volatility risk premium and on the 9.6% equity premium; with an equity premium of 0% the mean annual return falls to between 2.4% and 2.6% for all variants.

The tables above come from five runs on the same data. The paired bootstrap confidence intervals are printed by the script for each run but are not stored in the CSV, so they are not reported here.

## Assumptions and data sources

| Parameter | Value | Source |
|---|---|---|
| Risk-free rate (euro area) | 2.442% | Yahoo Finance, fixed at the time of the project |
| Euro Stoxx 50 dividend yield | 3.8% | Yahoo Finance, fixed at the time of the project |
| Volatility risk premium | 3.29 vol points | `analysis/vol_risk_premium.py`: mean VSTOXX minus the model's historical volatility |
| Equity premium | 9.6% | `analysis/equity_premium.py`: SWDA historical CAGR minus the risk-free rate |
| Transaction costs | 20 bps per unit traded | Assumption |
| Euro Stoxx 50 and SWDA prices | daily closes | Yahoo Finance via `yfinance` |
| VSTOXX (V2TX) | daily closes, 30 Mar 2007 to 13 Oct 2026 | `data/vstoxx.csv` (source not recorded) |

## Limitations

- **Constant volatility in the simulations.** In a world where prices follow a geometric Brownian motion with known volatility, Black-Scholes delta hedging is already close to optimal, so the network can only improve on it by managing transaction costs. Gains in a world with stochastic volatility or jumps are not tested here.
- **Equity sleeve proxy.** The equity sleeve represents an MSCI World ETF but is modelled with the Euro Stoxx 50 path (correlation 1). This overstates the link between the equity sleeve and the option.
- **Favourable equity premium.** The 9.6% premium comes from SWDA's price history since its launch, a period that starts after the 2008 financial crisis. Results for 0-4% are reported as well.
- **Look-ahead in the historical test.** Volatility, rates, dividend yield and the VRP are constant and estimated on the full sample, including data after each historical window.
- **Data source.** Yahoo Finance data can change over time; the end date is fixed to make runs reproducible.

## How to run

```bash
pip install -r requirements.txt

# main experiment: seed, epochs, lambda (weight of the mean in the objective)
python deep_hedging.py 42 250 1.0

# repeat with other seeds, then aggregate
python deep_hedging.py 1 250 1.0
python deep_hedging.py 2 250 1.0
python aggregate_seeds.py results_lam1_ep0.096

# supporting analyses
python analysis/equity_premium.py
python analysis/vol_risk_premium.py data/vstoxx.csv
```

Each run writes its results to `results_lam<lambda>_ep<equity premium>/`: a CSV with every metric, the trained weights, the learning curve and two charts.

## Repository structure

```
deep_hedging.py              main experiment: simulation, training, tests, charts
aggregate_seeds.py           mean and standard deviation across seeds
analysis/vol_risk_premium.py VRP estimate, data statistics, figures 1-2
analysis/equity_premium.py   equity premium estimate from SWDA
data/vstoxx.csv              daily VSTOXX series
figures/                     charts used in this README
```

## Authors

Giovanni Belardinelli (code) and Elena Caravaggi (co-author).

Parts of the code were written with the help of an AI assistant.
