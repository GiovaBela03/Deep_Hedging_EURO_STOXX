"""
Equity premium used for the equity sleeve of the fund (parameter equity_premium in deep_hedging.py).

The equity sleeve is invested in iShares Core MSCI World (SWDA.MI, accumulating). The premium is
its historical compound annual growth rate (CAGR) minus the risk-free rate used in the model.

Note: the series starts after the 2008 financial crisis, so this estimate is a favourable one.
deep_hedging.py also reports results for lower premiums (equity_premium_grid).

Usage (from the repository root):
    python analysis/equity_premium.py
"""
import datetime as dt

import yfinance as yf

risk_free = 0.02442                   # same as deep_hedging.py
data_end = dt.datetime(2026, 11, 11)  # same fixed end date as deep_hedging.py

data = yf.Ticker("SWDA.MI").history(start="2000-01-01", end=data_end)["Close"].dropna()
years = (data.index[-1] - data.index[0]).days / 365.25
cagr = (data.iloc[-1] / data.iloc[0]) ** (1 / years) - 1
print(f"SWDA from {data.index[0].date()} to {data.index[-1].date()}")
print(f"CAGR {cagr*100:.2f}% over {years:.1f} years -> equity premium {(cagr - risk_free)*100:.2f}%")
