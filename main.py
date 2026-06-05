import numpy as np
import pandas as pd

# If you don't have these:
# pip install yfinance pandas numpy

import yfinance as yf


# -----------------------------
# 1) Inputs: holdings + benchmark
# -----------------------------
# Market values (USD) from your screenshot (edit as needed)
# NOTE: I excluded the option by default.
holdings_mv = {
    "ALMU": 2614.60,
    "AMZN": 1050.24,
    "CRWD": 388.20,
    "DELL": 489.08,
    "GOOGL": 1261.80,
    "INVZ": 94.10,
    "PANW": 447.00,
    "PLTR": 672.75,
    "TER": 1299.40,
    "XLE": 1099.79,
}

cash_mv = 580.48  # cash beta = 0

benchmark = "SPY"  # change to VTI, QQQ, etc.

# yfinance tickers sometimes differ. If something fails, map it here.
# Example: "BRK.B" -> "BRK-B" for yfinance
ticker_map = {
    # "ALMU": "ALMU",   # if ALMU isn't on Yahoo, you'll need the correct symbol (maybe OTC / different suffix)
}

start = "2024-01-01"   # choose your lookback window
end = None             # None = through today
use_log_returns = False


# -----------------------------
# 2) Download data
# -----------------------------
tickers = list(holdings_mv.keys())
tickers_yf = [ticker_map.get(t, t) for t in tickers]
all_tickers = tickers_yf + [benchmark]

px = yf.download(all_tickers, start=start, end=end, auto_adjust=False, progress=False)["Adj Close"]

# If yfinance returns a Series when only one ticker, force DataFrame
if isinstance(px, pd.Series):
    px = px.to_frame()

# Drop columns that are entirely missing
px = px.dropna(axis=1, how="all")

# Map back to your original tickers (inverse map)
inv_map = {v: k for k, v in ticker_map.items()}
px.columns = [inv_map.get(c, c) for c in px.columns]

# Ensure benchmark exists
if benchmark not in px.columns:
    raise ValueError(f"Benchmark {benchmark} not found in downloaded data columns: {list(px.columns)}")

# Keep only tickers we successfully downloaded + benchmark
available = [t for t in tickers if t in px.columns]
missing = sorted(set(tickers) - set(available))
if missing:
    print("WARNING: Missing tickers (not downloaded):", missing)
    print("You likely need correct Yahoo tickers / suffixes in ticker_map.")


# -----------------------------
# 3) Returns
# -----------------------------
px = px[available + [benchmark]].dropna()

if use_log_returns:
    rets = np.log(px).diff().dropna()
else:
    rets = px.pct_change().dropna()

mkt = rets[benchmark]
asset_rets = rets[available]


# -----------------------------
# 4) Betas vs benchmark
# -----------------------------
def beta(y: pd.Series, x: pd.Series) -> float:
    # slope = cov(y,x)/var(x)
    return np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)

betas_vs_mkt = asset_rets.apply(lambda col: beta(col, mkt), axis=0).sort_values(ascending=False)

# Optional: annualized vol (rough sanity check)
ann_vol = asset_rets.std() * np.sqrt(252)
mkt_vol = mkt.std() * np.sqrt(252)


# -----------------------------
# 5) Portfolio beta (market-value weights)
# -----------------------------
mv = pd.Series({t: holdings_mv[t] for t in available}, dtype=float)

total_port_mv = mv.sum() + cash_mv  # include cash in total, cash beta=0
weights = mv / total_port_mv

port_beta = float((weights * betas_vs_mkt.loc[available]).sum())  # cash contributes 0


# -----------------------------
# 6) Pairwise "beta between stocks" matrix + correlation
# -----------------------------
# beta_{i|j} = cov(ri, rj) / var(rj)
cov = asset_rets.cov()
var = asset_rets.var()
pairwise_beta = cov.div(var, axis=1)   # divide each column by its variance
pairwise_corr = asset_rets.corr()


# -----------------------------
# 7) Output
# -----------------------------
summary = pd.DataFrame({
    "beta_vs_" + benchmark: betas_vs_mkt,
    "ann_vol": ann_vol,
    "weight_in_port": weights,
    "mv_usd": mv,
}).sort_values("weight_in_port", ascending=False)

print("\n=== Summary (sorted by portfolio weight) ===")
print(summary.to_string(float_format=lambda x: f"{x:,.4f}"))

print(f"\nBenchmark {benchmark} annualized vol (approx): {mkt_vol:,.4f}")
print(f"Portfolio beta vs {benchmark} (incl cash beta=0): {port_beta:,.4f}")

print("\n=== Pairwise beta matrix: beta(row | col) ===")
print(pairwise_beta.to_string(float_format=lambda x: f"{x:,.4f}"))

print("\n=== Correlation matrix ===")
print(pairwise_corr.to_string(float_format=lambda x: f"{x:,.4f}"))