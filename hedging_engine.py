"""
Hedging suggestions: use Gemini to suggest tickers, then compute
beta/correlation vs portfolio and return top 10 most negative.
"""

import re
import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional

from portfolio_engine import beta


def _get_hedge_tickers_from_gemini(
    api_key: str,
    holdings: list[str],
    holdings_mv: dict[str, float],
    benchmark: str,
    extra_guidance: Optional[str] = None,
    as_of_date: Optional[str] = None,
) -> list[str]:
    """Ask Gemini for 50-100 ticker suggestions for hedging. Returns list of tickers only."""
    try:
        from google import genai
    except ImportError:
        raise ImportError("Install google-genai: pip install google-genai")

    port_summary = ", ".join(f"{t} (${v:,.0f})" for t, v in list(holdings_mv.items())[:20])
    if len(holdings_mv) > 20:
        port_summary += f" ... and {len(holdings_mv) - 20} more"

    guidance = ""
    if extra_guidance and extra_guidance.strip():
        guidance = f"\n\nADDITIONAL GUIDANCE (prioritize this): {extra_guidance.strip()}"

    as_of_context = ""
    if as_of_date:
        as_of_context = f"\n\nANALYZE AS OF {as_of_date}. Suggest hedges that would have made sense at that point in time (use only information that would have been available then)."

    prompt = f"""Given this portfolio, suggest 50-100 stock tickers that could serve as hedges:
- Assets with negative or low correlation to this portfolio
- Defensive sectors (utilities, staples, healthcare, bonds)
- commodities, gold, stocks, etc.
- stocks with short term volatility (such as earnings, news, etc.) and negative correlation to the portfolio
- Assets that could lower portfolio variance while maintaining reasonable expected return

Portfolio holdings: {port_summary}
Benchmark: {benchmark}
{guidance}{as_of_context}

Return ONLY a list of ticker symbols. One ticker per line, or comma-separated. No explanations, no extra text, no duplicates. Use Yahoo Finance ticker format (e.g. BRK-B not BRK.B if needed).
Example format:
AAPL
TLT
GLD
VXX
"""

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    text = response.text.strip()

    # Parse: tickers can be comma-separated, space-separated, or newline-separated
    tickers = re.findall(r"\b([A-Z0-9]{2,6}(?:[\.\-][A-Z0-9]{1,3})?)\b", text.upper())
    # Dedupe and filter nonsense
    seen = set()
    result = []
    exclude = set(h.upper() for h in holdings) | {benchmark.upper()}
    for t in tickers:
        t_clean = t.replace(".", "-")  # yfinance uses BRK-B
        if t_clean not in seen and t_clean not in exclude and len(t_clean) >= 2:
            seen.add(t_clean)
            result.append(t_clean)

    return result[:100]  # Cap at 100


def get_hedging_suggestions(
    port_rets: pd.Series,
    holdings: list[str],
    holdings_mv: dict[str, float],
    benchmark: str = "SPY",
    start: str = "2024-01-01",
    end: Optional[str] = None,
    as_of_date: Optional[str] = None,
    top_n: int = 10,
    api_key: Optional[str] = None,
    extra_guidance: Optional[str] = None,
) -> tuple[pd.DataFrame, dict[str, pd.Series], Optional[str]]:
    """
    1. Get 50-100 ticker suggestions from Gemini based on portfolio
    2. Download data and compute beta/correlation vs portfolio for each
    3. Return top_n with most negative correlation/beta

    Returns:
        (DataFrame, dict of ticker->return series for simulator, error or None)
    """
    if not api_key:
        return pd.DataFrame(), {}, "Gemini API key required for hedging suggestions."

    # Step 1: Get tickers from Gemini
    try:
        candidates = _get_hedge_tickers_from_gemini(
            api_key=api_key,
            holdings=holdings,
            holdings_mv=holdings_mv,
            benchmark=benchmark,
            extra_guidance=extra_guidance,
            as_of_date=as_of_date or end,
        )
    except Exception as e:
        return pd.DataFrame(), {}, f"Gemini error: {e}"

    if not candidates:
        return pd.DataFrame(), {}, "Gemini returned no ticker suggestions."

    # Step 2: Download data for candidates
    raw = yf.download(candidates, start=start, end=end, auto_adjust=False, progress=False, threads=False)

    if isinstance(raw, pd.Series):
        px = raw.to_frame()
    elif isinstance(raw.columns, pd.MultiIndex):
        # (Ticker, OHLCV) or (OHLCV, Ticker)
        levels = raw.columns.get_level_values(0)
        if "Adj Close" in levels:
            px = raw["Adj Close"].copy()
        else:
            px = raw.xs("Adj Close", axis=1, level=1)
    else:
        px = raw[["Adj Close"]] if "Adj Close" in raw.columns else raw

    if isinstance(px, pd.Series):
        px = px.to_frame()
    px = px.dropna(axis=1, how="all")

    # Align with portfolio dates
    common_idx = port_rets.index.intersection(px.index)
    if len(common_idx) < 30:
        return pd.DataFrame(), {}, "Insufficient overlapping data."

    port_aligned = port_rets.loc[common_idx].dropna()
    px_aligned = px.loc[common_idx].dropna()

    valid_cols = [c for c in px_aligned.columns if px_aligned[c].notna().sum() >= 30]
    if not valid_cols:
        return pd.DataFrame(), {}, "No valid candidate data after download."

    px_aligned = px_aligned[valid_cols]
    cand_rets = px_aligned.pct_change().dropna()

    both_idx = port_aligned.index.intersection(cand_rets.index)
    port_aligned = port_aligned.loc[both_idx]
    cand_rets = cand_rets.loc[both_idx]

    # Step 3: Compute stats for each
    results = []
    for ticker in cand_rets.columns:
        c_ret = cand_rets[ticker].dropna()
        overlap = port_aligned.index.intersection(c_ret.index)
        if len(overlap) < 30:
            continue

        p = port_aligned.loc[overlap]
        c = c_ret.loc[overlap]

        beta_vs_port = beta(c, p)
        corr = float(p.corr(c))
        ann_ret = float(c.mean() * 252)
        ann_vol = float(c.std() * np.sqrt(252))

        results.append({
            "Ticker": ticker,
            "Beta vs portfolio": beta_vs_port,
            "Correlation": corr,
            "Ann. return": ann_ret,
            "Ann. vol": ann_vol,
        })

    if not results:
        return pd.DataFrame(), {}, "Could not compute stats for any candidate."

    df = pd.DataFrame(results)

    # Sort by "most negative" - use correlation as primary (most negative first)
    df["_sort"] = df["Correlation"]
    df = df.sort_values("_sort", ascending=True).drop(columns=["_sort"])

    top = df.head(top_n).copy()
    top["Beta vs portfolio"] = top["Beta vs portfolio"].round(3)
    top["Correlation"] = top["Correlation"].round(3)
    top["Ann. return"] = top["Ann. return"].round(4)
    top["Ann. vol"] = top["Ann. vol"].round(4)

    # Return series for each top ticker (aligned with port_aligned index)
    hedge_rets = {}
    for ticker in top["Ticker"]:
        c_ret = cand_rets[ticker].dropna()
        overlap = port_aligned.index.intersection(c_ret.index)
        if len(overlap) >= 30:
            hedge_rets[ticker] = c_ret.loc[overlap].reindex(port_aligned.index).ffill().bfill()

    return top, hedge_rets, None


def compute_portfolio_with_hedge(
    port_rets: pd.Series,
    port_total: float,
    hedge_rets: pd.Series,
    hedge_investment: float,
    mkt_rets: pd.Series,
) -> tuple[float, float, float, float]:
    """
    Given current portfolio and adding $hedge_investment to a hedge, compute new beta, vol, and backtest returns.
    Returns (new_beta, new_ann_vol, port_cum_ret, new_cum_ret).
    """
    idx = port_rets.index.intersection(hedge_rets.index)
    p = port_rets.loc[idx].dropna()
    if len(p) < 30:
        return float("nan"), float("nan"), float("nan"), float("nan")

    port_cum_ret = float(np.prod(1 + p) - 1)

    if hedge_investment <= 0:
        new_rets = p.copy()
    else:
        new_total = port_total + hedge_investment
        w_port = port_total / new_total
        w_hedge = hedge_investment / new_total
        h = hedge_rets.loc[p.index].reindex(p.index).ffill().bfill()
        new_rets = w_port * p + w_hedge * h

    new_cum_ret = float(np.prod(1 + new_rets) - 1)

    common = new_rets.dropna().index.intersection(mkt_rets.dropna().index)
    if len(common) < 30:
        return float("nan"), float("nan"), port_cum_ret, new_cum_ret

    nr = new_rets.loc[common].dropna()
    mk = mkt_rets.loc[nr.index].reindex(nr.index).ffill().bfill()

    new_beta = beta(nr, mk)
    new_ann_vol = float(nr.std() * np.sqrt(252))

    return new_beta, new_ann_vol, port_cum_ret, new_cum_ret


def _get_stock_iv_from_options(ticker: str) -> Optional[float]:
    """Get ATM implied vol from options (~30 DTE). Returns IV as decimal (0.25 = 25%) or None."""
    import yfinance as yf
    from datetime import datetime, timedelta

    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="5d")
        if hist.empty:
            return None
        spot = float(hist["Close"].iloc[-1])

        if not hasattr(t, "options") or not t.options:
            return None
        expirations = t.options

        # Pick expiry closest to 30 DTE
        today = datetime.now().date()
        best_exp = None
        best_dte = 999
        for exp_str in expirations[:12]:
            try:
                exp = datetime.strptime(exp_str, "%Y-%m-%d").date()
                dte = (exp - today).days
                if 7 <= dte <= 60 and abs(dte - 30) < best_dte:
                    best_dte = abs(dte - 30)
                    best_exp = exp_str
            except ValueError:
                continue
        if best_exp is None and expirations:
            best_exp = expirations[0]

        chain = t.option_chain(best_exp)
        calls = chain.calls
        if calls.empty or "impliedVolatility" not in calls.columns:
            return None

        # ATM: strike closest to spot
        calls = calls[calls["impliedVolatility"].notna() & (calls["impliedVolatility"] > 0)]
        if calls.empty:
            return None
        calls = calls.copy()
        calls["dist"] = abs(calls["strike"] - spot)
        atm = calls.nsmallest(3, "dist")
        iv = atm["impliedVolatility"].mean()
        return float(iv)
    except Exception:
        return None


def _get_portfolio_iv_historical(
    tickers: list[str],
    weights: pd.Series,
    dates: pd.DatetimeIndex,
    api_key: str,
) -> pd.Series:
    """Fetch historical options IV via Alpha Vantage (requires premium). Returns portfolio-weighted IV series."""
    import requests

    result = {}
    for d in dates:
        total_iv = 0.0
        total_w = 0.0
        for ticker in tickers:
            w = float(weights.get(ticker, 0))
            if w <= 0:
                continue
            url = f"https://www.alphavantage.co/query?function=HISTORICAL_OPTIONS&symbol={ticker}&date={d.strftime('%Y-%m-%d')}&apikey={api_key}"
            try:
                r = requests.get(url, timeout=10)
                data = r.json()
                if "Information" in data and "premium" in str(data.get("Information", "")).lower():
                    continue
                for key in data:
                    if key not in ("Meta Data", "Information"):
                        for opt in data.get(key, {}).get("options", []):
                            iv = opt.get("impliedVolatility") or opt.get("implied_volatility")
                            if iv is not None:
                                total_iv += float(iv) * w
                                total_w += w
                                break
                        break
            except Exception:
                pass
        if total_w > 0:
            result[d] = (total_iv / total_w) * 100
    return pd.Series(result)


def get_volatility_chart_data(
    port_rets: pd.Series,
    port_total: float,
    hedge_rets: Optional[pd.Series],
    hedge_investment: float,
    start: str,
    end: Optional[str] = None,
    window: int = 30,
    holdings: Optional[list[str]] = None,
    weights: Optional[pd.Series] = None,
    alphavantage_key: Optional[str] = None,
) -> Optional[dict]:
    """
    Compute 30-day rolling variance and portfolio implied vol (from options).
    Returns dict with port_rolling_vol, hedge_rolling_vol, port_implied_vol (Series).
    """
    import yfinance as yf

    port_rets = port_rets.dropna()
    if isinstance(port_rets, pd.DataFrame):
        port_rets = port_rets.iloc[:, 0]
    if len(port_rets) < window:
        return None

    port_var = port_rets.rolling(window=window, min_periods=window).var()
    port_rolling_vol = np.sqrt(port_var * 252) * 100

    hedge_rolling_vol = None
    if hedge_rets is not None and hedge_investment > 0:
        idx = port_rets.index.intersection(hedge_rets.index)
        p = port_rets.loc[idx].dropna()
        if isinstance(p, pd.DataFrame):
            p = p.iloc[:, 0]
        h = hedge_rets.loc[p.index].reindex(p.index).ffill().bfill()
        if isinstance(h, pd.DataFrame):
            h = h.iloc[:, 0]
        new_total = port_total + hedge_investment
        w_port = port_total / new_total
        w_hedge = hedge_investment / new_total
        new_rets = w_port * p + w_hedge * h
        if isinstance(new_rets, pd.DataFrame):
            new_rets = new_rets.iloc[:, 0]
        new_var = new_rets.rolling(window=window, min_periods=window).var()
        hedge_rolling_vol = pd.Series(np.sqrt(new_var * 252) * 100, index=new_var.index)

    # Vol reduction stats (for diagnostics when hedge is applied)
    vol_reduction_stats = None
    if hedge_rolling_vol is not None:
        pv = port_rolling_vol.dropna()
        hv = hedge_rolling_vol.dropna()
        common = pv.index.intersection(hv.index)
        if len(common) >= 30:
            ratio = hv.loc[common].values / np.maximum(pv.loc[common].values, 1e-8)
            reduction_pct = (1 - ratio) * 100
            vol_reduction_stats = {
                "mean_reduction_pct": float(np.nanmean(reduction_pct)),
                "std_reduction_pct": float(np.nanstd(reduction_pct)),
                "min_reduction_pct": float(np.nanmin(reduction_pct)),
                "max_reduction_pct": float(np.nanmax(reduction_pct)),
            }

    # Portfolio implied vol from options (each stock) - commented out for now
    # port_implied_vol = pd.Series(dtype=float)
    # port_implied_vol_estimated = False  # True when scaling realized vol (no historical IV)
    # if holdings and weights is not None and len(holdings) > 0:
    #     if alphavantage_key:
    #         # Historical: sample dates (weekly to limit API calls)
    #         dates = pd.date_range(start=start, end=end or pd.Timestamp.today(), freq="W")
    #         if len(dates) > 0:
    #             port_implied_vol = _get_portfolio_iv_historical(holdings, weights, dates, alphavantage_key)
    #             if not port_implied_vol.empty:
    #                 port_implied_vol = port_implied_vol.reindex(port_rolling_vol.index).ffill().bfill()
    #
    #     if port_implied_vol.empty:
    #         # Current IV from yfinance options (per-stock, weighted)
    #         iv_sum = 0.0
    #         w_sum = 0.0
    #         for t in holdings:
    #             w = float(weights.get(t, 0))
    #             if w <= 0:
    #                 continue
    #             iv = _get_stock_iv_from_options(t)
    #             if iv is not None:
    #                 iv_sum += iv * w
    #                 w_sum += w
    #         if w_sum > 0:
    #             port_iv_pct = (iv_sum / w_sum) * 100
    #             # Build time-varying IV proxy: scale realized vol to match current IV
    #             # (avoids flat line when historical IV isn't available)
    #             curr_realized = port_rolling_vol.iloc[-1] if len(port_rolling_vol) > 0 else np.nan
    #             if pd.notna(curr_realized) and curr_realized > 0:
    #                 scale = port_iv_pct / curr_realized
    #                 port_implied_vol = (port_rolling_vol * scale).dropna()
    #                 port_implied_vol_estimated = True
    #             else:
    #                 port_implied_vol = pd.Series(
    #                     port_iv_pct,
    #                     index=port_rolling_vol.index,
    #                 )
    port_implied_vol = pd.Series(dtype=float)
    port_implied_vol_estimated = False

    return {
        "port_rolling_vol": port_rolling_vol,
        "hedge_rolling_vol": hedge_rolling_vol,
        "port_implied_vol": port_implied_vol,
        "port_implied_vol_estimated": port_implied_vol_estimated,
        "vol_reduction_stats": vol_reduction_stats,
    }
