"""
Aggregate several runs of deep_hedging.py (different seeds): mean and standard deviation of every metric.

Usage:
    python aggregate_seeds.py [results_folder]

If no folder is given, the script looks for a single folder named results_* in the current directory.
It writes summary_across_seeds.csv inside that folder and prints the main tables.
"""
import glob
import os
import sys

import pandas as pd

NN_NAME = "Neural network"
DAILY_NAME = "BSM daily"

if len(sys.argv) > 1:
    folder = sys.argv[1]
else:
    candidates = sorted(d for d in glob.glob("results_*") if os.path.isdir(d))
    if len(candidates) != 1:
        raise SystemExit("Pass the results folder as an argument. Folders found: "
                         + (", ".join(candidates) if candidates else "none"))
    folder = candidates[0]

files = sorted(glob.glob(os.path.join(folder, "results_seed*.csv")))
if not files:
    raise SystemExit(f"No results_seed*.csv files in '{folder}'")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
n_seeds = df["seed"].nunique()
print(f"Files read: {len(files)} | seeds: {sorted(df['seed'].unique())}")
(df.groupby(["test", "scope", "name", "metric"])["value"].agg(["mean", "std", "min", "max", "count"])
   .reset_index().to_csv(os.path.join(folder, "summary_across_seeds.csv"), index=False))


def show(title, test, scope, metrics, scale=100.0, unit="%"):
    sub = df[(df.test == test) & (df.scope == scope) & (df.metric.isin(metrics))]
    if sub.empty:
        return
    print(f"\n{title}  (mean ± std. dev. over {n_seeds} seeds)")
    print(f"{'':58s}" + "".join(f"| {m:^24s}" for m in metrics))
    for nm in dict.fromkeys(sub["name"]):
        cells = []
        for m in metrics:
            v = sub[(sub.name == nm) & (sub.metric == m)]["value"] * scale
            sd = v.std(ddof=1) if len(v) > 1 else float("nan")
            cells.append(f"{v.mean():8.3f}{unit} ± {sd:6.3f}")
        print(f"{nm:58s}" + "".join(f"| {c:^24s}" for c in cells))


show("OVERLAY - Test 1 out-of-sample (% of notional)", "T1_OOS", "overlay", ["mean", "cvar95", "costs"])
show("DOES THE OVERLAY IMPROVE THE FUND? value added vs fund without overlay (basis points of NAV)", "T1_OOS",
     "fund_variant", ["delta_mean_vs_no_overlay", "delta_cvar95_vs_no_overlay"], scale=1e4, unit=" bp")
show("ANNUAL VIEW - funds compared", "T1_OOS_ANNUAL", "fund_variant",
     ["mean", "std", "cvar95", "worst_year", "prob_negative_year"])
show("OVERLAY - Test 2a history (non-overlapping windows)", "T2a_HIST_NON_OVERLAP", "overlay", ["mean", "cvar95", "costs"])
show("OVERLAY - Test 3a stress (hedger not informed)", "T3a_STRESS_UNINFORMED", "overlay", ["mean", "cvar95", "costs"])
show("SENSITIVITY TO TRADING COSTS (overlay)", "COST_SENS", "overlay", ["mean", "cvar95", "costs"])

t1 = df[(df.test == "T1_OOS") & (df.scope == "overlay")]
pc = t1[t1.metric == "cvar95"].pivot(index="seed", columns="name", values="value")
pk = t1[t1.metric == "costs"].pivot(index="seed", columns="name", values="value")
print(f"\nCOUNT OVER {n_seeds} SEEDS (Test 1, overlay)")
for ref in [DAILY_NAME] + [c for c in pc.columns if c.startswith("BSM band")]:
    if NN_NAME in pc and ref in pc:
        print(f"  Network better than {ref:15s} on CVaR95 in {(pc[NN_NAME] > pc[ref]).sum()}/{n_seeds} seeds | "
              f"with lower costs in {(pk[NN_NAME] < pk[ref]).sum()}/{n_seeds} seeds")
print(f"\nFull table: {os.path.join(folder, 'summary_across_seeds.csv')}")
