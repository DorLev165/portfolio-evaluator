"""Portfolio beta and correlation analysis engine."""

import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional


def beta(y: pd.Series, x: pd.Series) -> float:
    """Slope = cov(y,x) / var(x)"""
    return np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)


def analyze_portfolio(
    holdings_mv: dict[str, float],
    cash_mv: float = 0.0,
    benchmark: str = "SPY",
    start: str = "2024-01-01",
    end: Optional[str] = None,
    ticker_map: Optional[dict[str, str]] = None,
) -> dict:
    """
    Analyze portfolio: betas vs benchmark, pairwise betas, correlations.
    Returns dict with summary, port_beta, mkt_vol, pairwise_beta, pairwise_corr, missing, available.
    """
    ticker_map = ticker_map or {}
    tickers = list(holdings_mv.keys())
    if not tickers:
        return {
            "error": "No holdings provided",
            "summary": None,
            "port_beta": 0.0,
            "mkt_vol": 0.0,
            "pairwise_beta": None,
            "pairwise_corr": None,
            "missing": [],
            "available": [],
            "port_rets": None,
        }

    tickers_yf = [ticker_map.get(t, t) for t in tickers]
    all_tickers = tickers_yf + [benchmark]

    px = yf.download(all_tickers, start=start, end=end, auto_adjust=False, progress=False)["Adj Close"]

    if isinstance(px, pd.Series):
        px = px.to_frame()

    px = px.dropna(axis=1, how="all")

    inv_map = {v: k for k, v in ticker_map.items()}
    px.columns = [inv_map.get(c, c) for c in px.columns]

    if benchmark not in px.columns:
        return {
            "error": f"Benchmark {benchmark} not found in downloaded data",
            "summary": None,
            "port_beta": 0.0,
            "mkt_vol": 0.0,
            "pairwise_beta": None,
            "pairwise_corr": None,
            "missing": tickers,
            "available": [],
            "port_rets": None,
        }

    available = [t for t in tickers if t in px.columns]
    missing = sorted(set(tickers) - set(available))

    px = px[available + [benchmark]].dropna()
    rets = px.pct_change().dropna()

    mkt = rets[benchmark]
    asset_rets = rets[available]

    betas_vs_mkt = asset_rets.apply(lambda col: beta(col, mkt), axis=0).sort_values(ascending=False)
    ann_vol = asset_rets.std() * np.sqrt(252)
    mkt_vol = float(mkt.std() * np.sqrt(252))

    mv = pd.Series({t: holdings_mv[t] for t in available}, dtype=float)
    total_port_mv = mv.sum() + cash_mv
    weights = mv / total_port_mv if total_port_mv > 0 else mv * 0

    port_beta = float((weights * betas_vs_mkt.loc[available]).sum()) if len(available) > 0 else 0.0

    cov = asset_rets.cov()
    var = asset_rets.var()
    pairwise_beta = cov.div(var, axis=1)
    pairwise_corr = asset_rets.corr()

    summary = pd.DataFrame({
        f"beta_vs_{benchmark}": betas_vs_mkt,
        "ann_vol": ann_vol,
        "weight_in_port": weights,
        "mv_usd": mv,
    }).sort_values("weight_in_port", ascending=False)

    # Portfolio return series (for hedging analysis)
    port_rets = (weights * asset_rets).sum(axis=1)

    return {
        "error": None,
        "summary": summary,
        "port_beta": port_beta,
        "mkt_vol": mkt_vol,
        "pairwise_beta": pairwise_beta,
        "pairwise_corr": pairwise_corr,
        "missing": missing,
        "available": available,
        "benchmark": benchmark,
        "port_rets": port_rets,
        "weights": weights,
        "mkt_rets": mkt,
    }
