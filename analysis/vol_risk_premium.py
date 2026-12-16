"""
Volatility risk premium (VRP) of the Euro Stoxx 50 and descriptive statistics of the data.

Compares implied volatility (VSTOXX, V2TX) with realised volatility and estimates the VRP used
in deep_hedging.py (parameter vrp_spread). Also produces Table 1 and Figures 1-2 used in the README.

Input: a CSV with the daily VSTOXX series, semicolon-separated, with columns
    DATA (dd/mm/yyyy), V2TX (decimal comma accepted), optional TICKER.

Usage (from the repository root):
    python analysis/vol_risk_premium.py [path_to_vstoxx_csv]
"""
import datetime as dt
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

vstoxx_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "vstoxx.csv")
out_dir = "figures"
os.makedirs(out_dir, exist_ok=True)

# Same data window as deep_hedging.py, so the VRP is consistent with the model
model_data_start = "2006-01-01"
data_end = dt.datetime(2026, 11, 11)
vrp_start = "2007-03-30"          # first date used for the VSTOXX comparison
realised_window = 21              # trading days for realised volatility

# --- 1. Load and clean VSTOXX (implied volatility) ---
data_v2tx = pd.read_csv(vstoxx_path, sep=";")
data_v2tx["DATA"] = pd.to_datetime(data_v2tx["DATA"], format="%d/%m/%Y")
data_v2tx = data_v2tx.set_index("DATA")
if "TICKER" in data_v2tx.columns:
    del data_v2tx["TICKER"]
data_v2tx["V2TX"] = data_v2tx["V2TX"].astype(str).str.replace(",", ".").astype(float)
data_v2tx = data_v2tx.sort_index()
data_v2tx.index = pd.to_datetime(data_v2tx.index).normalize()

# --- 2. Download Euro Stoxx 50 prices from Yahoo Finance ---
ticker = yf.Ticker("^STOXX50E")
prices_model = ticker.history(start=model_data_start, end=data_end)["Close"].dropna()
prices_model.index = prices_model.index.tz_localize(None).normalize()
prices = prices_model[prices_model.index >= vrp_start]

# --- 3. Log returns and merge with VSTOXX by date ---
log_returns = np.log(prices / prices.shift(1))
df = pd.DataFrame({"Price": prices, "Log_Returns": log_returns})
df["Implied_Vol"] = data_v2tx["V2TX"]
df = df.dropna()

# --- 4. Realised volatility (rolling 21 days, annualised, vol points) and spread ---
df["Realised_Vol"] = df["Log_Returns"].rolling(window=realised_window).std() * np.sqrt(252) * 100
df["Vol_Spread"] = df["Implied_Vol"] - df["Realised_Vol"]
df = df.dropna()

iv = df["Implied_Vol"]
rv = df["Realised_Vol"]
r = df["Log_Returns"]
spread = df["Vol_Spread"]

# --- 5. VRP estimates ---
model_log_returns = np.log(prices_model / prices_model.shift(1)).dropna()
model_hist_vol = model_log_returns.std() * np.sqrt(252) * 100   # the historical vol used by deep_hedging.py

print("Mean VSTOXX:", round(iv.mean(), 2), "| Mean 21-day realised vol:", round(rv.mean(), 2))
print("VRP (mean of volatilities):", round(iv.mean() - rv.mean(), 2))
print("VRP (variance-based):", round(np.sqrt((iv ** 2).mean()) - np.sqrt((rv ** 2).mean()), 2))
print("Historical vol used in the model (full period):", round(model_hist_vol, 2))
vrp_model = iv.mean() - model_hist_vol
print(f"VRP used in the model = mean VSTOXX - model historical vol: {vrp_model:.4f} points "
      f"-> vrp_spread = {vrp_model / 100:.6f}")

# --- 6. Table 1: descriptive statistics of the inputs ---
table1 = pd.Series({
    "Period": f"{df.index[0].date()} to {df.index[-1].date()}",
    "Trading days": len(df),
    "Mean daily log return (%)": round(r.mean() * 100, 3),
    "Annualised volatility (%)": round(r.std() * np.sqrt(252) * 100, 2),
    "Skewness of daily returns": round(r.skew(), 2),
    "Excess kurtosis of daily returns": round(r.kurt(), 2),
    "Worst / best day (%)": f"{r.min()*100:.2f} / {r.max()*100:.2f}",
    "Mean VSTOXX (vol points)": round(iv.mean(), 2),
    "Mean 21-day realised volatility (vol points)": round(rv.mean(), 2),
    "VRP, mean of volatilities (points)": round(iv.mean() - rv.mean(), 2),
    "VRP, variance-based (points)": round(np.sqrt((iv ** 2).mean()) - np.sqrt((rv ** 2).mean()), 2),
    "VRP: median / standard deviation (points)": f"{spread.median():.2f} / {spread.std():.2f}",
    "Days with implied above realised (%)": round((spread > 0).mean() * 100, 1),
})
print("\nTABLE 1 - DATA STATISTICS\n" + table1.to_string())
table1.to_csv(os.path.join(out_dir, "table1_data_statistics.csv"), header=["value"])

# --- 7. Figure 1: implied vs realised volatility (monthly averages) ---
iv_m = iv.resample("ME").mean()
rv_m = rv.resample("ME").mean()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(iv_m.index, iv_m, lw=1.2, label="Implied volatility (VSTOXX), monthly average")
ax.plot(rv_m.index, rv_m, lw=1.2, label="Realised volatility (21 days), monthly average")
ax.fill_between(iv_m.index, rv_m, iv_m, where=iv_m >= rv_m, alpha=0.2, label="Implied above realised")
ax.set_ylabel("Volatility points")
ax.set_title("Euro Stoxx 50: implied vs realised volatility")
ax.legend(loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "figure1_implied_vs_realised.png"), dpi=200)
plt.close(fig)

# --- 8. Figure 2: distribution of daily returns vs a normal distribution ---
z = (r - r.mean()) / r.std()
x = np.linspace(-6, 6, 400)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(z, bins=120, range=(-6, 6), density=True, alpha=0.6, label="Daily log returns (standardised)")
ax.plot(x, np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi), lw=1.5, label="Normal distribution")
ax.set_yscale("log")
ax.set_xlabel("Standard deviations from the mean")
ax.set_ylabel("Density (log scale)")
ax.set_title("Euro Stoxx 50 daily returns: fat tails")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "figure2_return_distribution.png"), dpi=200)
plt.close(fig)

# --- 9. Number of historical windows in Test 2 (same rule as deep_hedging.py) ---
p = prices_model[prices_model.index >= "2015-01-01"]
n_overlap = len(p) - 30
n_non_overlap = len(range(0, n_overlap, 30))
print("Overlapping windows:", n_overlap, "| Non-overlapping windows:", n_non_overlap)
