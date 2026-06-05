"""
Portfolio Beta & Correlation Analyzer - Web UI
Upload a screenshot or enter positions manually to analyze your portfolio.
Uses Gemini LLM for parsing pasted text and extracting positions from screenshots.
"""

import os
from datetime import date, datetime, timedelta

import streamlit as st
import pandas as pd
from PIL import Image

from portfolio_engine import analyze_portfolio
from gemini_parser import parse_positions_from_text, extract_from_image
from hedging_engine import get_hedging_suggestions, compute_portfolio_with_hedge, get_volatility_chart_data
from portfolio_storage import list_saved, save, load

# Load API key from .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Page config
st.set_page_config(
    page_title="Portfolio Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0e1117;
        margin-bottom: 0.5rem;
        font-family: 'JetBrains Mono', 'SF Mono', monospace;
    }
    .sub-header {
        color: #6b7280;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        padding: 1rem 1.5rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin: 0.5rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stDataFrame"] {
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 600;
    }
    .warning-box {
        background: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
    }
    .success-box {
        background: #d1fae5;
        border-left: 4px solid #10b981;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
    }
</style>
""", unsafe_allow_html=True)


# Header
st.markdown('<p class="main-header">📊 Portfolio Beta & Correlation Analyzer</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Enter positions manually, paste from your broker, or upload a screenshot.</p>',
    unsafe_allow_html=True,
)

# Sidebar settings
with st.sidebar:
    st.header("⚙️ Settings")
    gemini_api_key = st.text_input(
        "Gemini API key",
        value="",
        type="password",
        help="Required for paste & screenshot parsing. Leave blank if set in .env",
    )
    # alphavantage_key = st.text_input(
    #     "Alpha Vantage API key",
    #     value=os.environ.get("ALPHAVANTAGE_API_KEY", ""),
    #     type="password",
    #     help="Optional: for historical implied vol. Free key at alphavantage.co",
    # )
    # if alphavantage_key:
    #     st.session_state["alphavantage_key"] = alphavantage_key

    st.subheader("💾 Saved portfolios")
    saved = list_saved()
    if saved:
        load_options = [f"{p['name']} ({p.get('created_at', '')[:10]})" for p in saved]
        load_idx = st.selectbox("Load", range(len(load_options)), format_func=lambda i: load_options[i], key="load_select")
        if st.button("Load portfolio"):
            p = saved[load_idx]
            data = load(p["id"])
            if data:
                st.session_state.holdings_mv = data["holdings_mv"]
                df_data = [{"Ticker": k, "Market Value (USD)": v} for k, v in data["holdings_mv"].items()]
                st.session_state.manual_df = pd.DataFrame(df_data) if df_data else pd.DataFrame([{"Ticker": "", "Market Value (USD)": 0.0}])
                st.session_state.benchmark = data["benchmark"]
                st.session_state.cash_mv = data["cash_mv"]
                st.session_state.start_date = data["start_date"]
                st.session_state.pop("analysis_result", None)
                st.session_state.pop("hedge_suggestions", None)
                st.session_state.pop("hedge_rets", None)
                st.rerun()
    else:
        st.caption("No saved portfolios yet.")

    st.divider()
    st.subheader("Settings")
    bm_options = ["SPY", "QQQ", "VTI", "VOO", "IWM"]
    bm_default = st.session_state.get("benchmark", "SPY")
    bm_idx = bm_options.index(bm_default) if bm_default in bm_options else 0
    benchmark = st.selectbox("Benchmark", bm_options, index=bm_idx, key="benchmark")
    cash_mv = st.number_input("Cash (USD)", min_value=0.0, value=float(st.session_state.get("cash_mv", 0)), step=100.0, key="cash_mv")
    start_date = st.text_input("Lookback start", value=st.session_state.get("start_date", "2024-01-01"), key="start_date")
    try:
        start_parsed = datetime.strptime(start_date, "%Y-%m-%d").date() if start_date else date(2020, 1, 1)
    except ValueError:
        start_parsed = date(2020, 1, 1)
    as_of_date = st.date_input(
        "View as of date",
        value=st.session_state.get("as_of_date", date.today()),
        min_value=start_parsed,
        max_value=date.today(),
        help="All data, correlations, betas, hedges, and charts use only data up to this date.",
        key="as_of_date",
    )

    st.caption("Save current portfolio")
    save_name = st.text_input("Portfolio name", placeholder="My portfolio", key="save_name")
    if st.button("Save portfolio"):
        curr = st.session_state.get("holdings_mv", {})
        if curr:
            save(save_name.strip() or "Portfolio", curr, cash_mv, benchmark, start_date)
            st.success("Saved!")
            st.rerun()
        else:
            st.warning("Add positions first.")

# Input method tabs
tab1, tab2, tab3 = st.tabs(["✏️ Manual entry", "📋 Paste text", "📷 Upload screenshot"])

holdings_mv: dict[str, float] = {}

with tab1:
    st.subheader("Add your positions")
    st.caption("Add rows, edit, or delete. Leave Market Value as 0 to ignore a row.")
    if "manual_df" not in st.session_state:
        st.session_state.manual_df = pd.DataFrame([{"Ticker": "", "Market Value (USD)": 0.0}])
    manual_edited = st.data_editor(
        st.session_state.manual_df,
        use_container_width=True,
        num_rows="dynamic",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker"),
            "Market Value (USD)": st.column_config.NumberColumn("Market Value (USD)", format="$%.2f", default=0),
        },
        hide_index=True,
    )
    st.session_state.manual_df = manual_edited
    for _, row in manual_edited.iterrows():
        if row["Ticker"] and row["Market Value (USD)"] and float(row["Market Value (USD)"]) > 0:
            holdings_mv[str(row["Ticker"]).strip().upper()] = float(row["Market Value (USD)"])

with tab2:
    st.subheader("Paste from your brokerage")
    st.caption("Copy your positions table and paste below. Gemini extracts tickers and values.")
    pasted = st.text_area("Pasted positions", height=150, placeholder="AAPL    1250.50\nGOOGL   980.00\n...")
    if pasted:
        api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
        parsed = parse_positions_from_text(pasted, api_key=api_key)
        if parsed:
            holdings_mv = parsed
            st.success(f"Parsed {len(parsed)} positions")
            st.dataframe(
                pd.DataFrame(list(parsed.items()), columns=["Ticker", "Market Value (USD)"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No positions detected. Add a Gemini API key in Settings and try again.")

with tab3:
    st.subheader("Upload portfolio screenshot")
    st.caption("Upload a screenshot of your portfolio. Gemini extracts positions from the image.")
    uploaded = st.file_uploader("Choose image", type=["png", "jpg", "jpeg"], key="screenshot")
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, use_container_width=True, caption="Uploaded image")
        if st.button("Extract positions from image"):
            api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                st.error("Add your Gemini API key in Settings (sidebar) to use screenshot extraction.")
            else:
                with st.spinner("Gemini is reading your portfolio..."):
                    extracted = extract_from_image(img, api_key=api_key)
                if extracted:
                    holdings_mv = extracted
                    st.success(f"Extracted {len(extracted)} positions. Review below before analyzing.")
                    st.dataframe(
                        pd.DataFrame(list(extracted.items()), columns=["Ticker", "Market Value (USD)"]),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.warning("No positions found in image. Try manual entry or paste.")

# Persist holdings across tab switches
if "holdings_mv" not in st.session_state:
    st.session_state.holdings_mv = {}
if holdings_mv:
    st.session_state.holdings_mv = holdings_mv
    # Sync manual tab when data comes from paste/screenshot
    st.session_state.manual_df = pd.DataFrame(
        [{"Ticker": k, "Market Value (USD)": v} for k, v in holdings_mv.items()]
    )

holdings_mv = st.session_state.holdings_mv.copy()

# Allow editing parsed/manual data
if holdings_mv:
    st.divider()
    st.subheader("Your positions (edit if needed)")
    edit_df = pd.DataFrame(
        [{"Ticker": k, "Market Value (USD)": v} for k, v in holdings_mv.items()],
        columns=["Ticker", "Market Value (USD)"],
    )
    edited = st.data_editor(
        edit_df,
        use_container_width=True,
        num_rows="dynamic",
        column_config={"Ticker": st.column_config.TextColumn("Ticker"), "Market Value (USD)": st.column_config.NumberColumn("Market Value (USD)", format="$%.2f")},
        hide_index=True,
    )
    holdings_mv = {str(row["Ticker"]).strip().upper(): float(row["Market Value (USD)"]) for _, row in edited.iterrows() if row["Ticker"] and pd.notna(row["Market Value (USD)"]) and float(row["Market Value (USD)"]) > 0}
    st.session_state.holdings_mv = holdings_mv

# Analyze button
st.divider()
if st.button("📈 Analyze portfolio", type="primary", use_container_width=True):
    if not holdings_mv:
        st.error("Add at least one position (manual entry, paste, or screenshot).")
    else:
        with st.spinner("Fetching market data and computing betas..."):
            result = analyze_portfolio(
                holdings_mv=holdings_mv,
                cash_mv=cash_mv,
                benchmark=benchmark,
                start=start_date,
                end=as_of_date.strftime("%Y-%m-%d") if as_of_date else None,
                ticker_map={},
            )
        if result["error"]:
            st.error(result["error"])
        else:
            result["as_of_date"] = as_of_date
            st.session_state["analysis_result"] = result
            st.session_state["analysis_holdings"] = holdings_mv
            st.session_state.pop("hedge_suggestions", None)  # Clear old hedges

# Display results if we have them
if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    holdings_mv_display = st.session_state.get("analysis_holdings", holdings_mv)

    # If as-of date changed since analysis, clear hedges and prompt re-analyze
    result_as_of = result.get("as_of_date")
    if result_as_of is not None and as_of_date is not None and result_as_of != as_of_date:
        st.session_state.pop("hedge_suggestions", None)
        st.session_state.pop("hedge_rets", None)
        st.warning(
            f"View as of date changed to {as_of_date}. Click **Analyze portfolio** to refresh all data, betas, correlations, and hedging suggestions."
        )

    if result.get("error"):
        st.error(result["error"])
    else:
        if result.get("missing"):
            st.markdown(
                f'<div class="warning-box">⚠️ Could not fetch: {", ".join(result["missing"])}. Check ticker symbols.</div>',
                unsafe_allow_html=True,
            )

        # Show as-of date when applicable
        if result.get("as_of_date"):
            st.caption(f"**Viewing as of {result['as_of_date']}** — All data, betas, correlations, and charts use only data up to this date.")

        # Key metrics
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Portfolio Beta vs {result["benchmark"]}</div><div class="metric-value">{result["port_beta"]:.3f}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Benchmark ann. vol</div><div class="metric-value">{result["mkt_vol"]:.2%}</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            total = sum(holdings_mv_display.values()) + cash_mv
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">Total portfolio value</div><div class="metric-value">${total:,.0f}</div></div>',
                unsafe_allow_html=True,
            )

        st.subheader("📋 Holdings summary")
        summary = result["summary"]
        summary_display = summary.rename(columns={
            f"beta_vs_{result['benchmark']}": f"Beta vs {result['benchmark']}",
            "ann_vol": "Ann. volatility",
            "weight_in_port": "Weight",
            "mv_usd": "Market value (USD)",
        })
        st.dataframe(
            summary_display.style.format("{:,.4f}"),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("🔗 Pairwise beta matrix")
        st.caption("beta(row | col) = how much row moves when col moves 1%")
        st.dataframe(
            result["pairwise_beta"].style.format("{:.2f}"),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("📊 Correlation matrix")
        st.dataframe(
            result["pairwise_corr"].style.format("{:.2f}"),
            use_container_width=True,
            hide_index=True,
        )

        # Hedging suggestions button
        st.divider()
        hedge_clicked = st.button("🛡️ Create hedging suggestions", use_container_width=True)

        # Search for more with specific guidance (shown after initial hedges exist)
        if "hedge_suggestions" in st.session_state:
            with st.expander("🔍 Search for more (with specific guidance)", expanded=False):
                guidance = st.text_input(
                    "Guidance",
                    placeholder="e.g. European utilities, gold miners, inverse sector ETFs...",
                    key="hedge_guidance",
                )
                if st.button("Search for more", key="search_more_btn"):
                    api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
                    if api_key and guidance.strip():
                        with st.spinner("Searching with your guidance..."):
                            hedges_more, hedge_rets_more, err = get_hedging_suggestions(
                                port_rets=result["port_rets"],
                                holdings=result["available"],
                                holdings_mv=holdings_mv_display,
                                benchmark=result["benchmark"],
                                start=start_date,
                                end=(
                                    result["as_of_date"].strftime("%Y-%m-%d")
                                    if result.get("as_of_date")
                                    else (as_of_date.strftime("%Y-%m-%d") if as_of_date else None)
                                ),
                                top_n=10,
                                api_key=api_key,
                                extra_guidance=guidance.strip(),
                            )
                        if err:
                            st.error(err)
                        else:
                            st.session_state["hedge_suggestions"] = hedges_more
                            st.session_state["hedge_rets"] = hedge_rets_more
                            st.success("Updated with new suggestions.")

        if hedge_clicked:
            api_key = gemini_api_key or os.environ.get("GEMINI_API_KEY")
            with st.spinner("Gemini suggesting tickers, then computing stats..."):
                hedges, hedge_rets, err = get_hedging_suggestions(
                    port_rets=result["port_rets"],
                    holdings=result["available"],
                    holdings_mv=holdings_mv_display,
                    benchmark=result["benchmark"],
                    start=start_date,
                    end=(
                        result["as_of_date"].strftime("%Y-%m-%d")
                        if result.get("as_of_date")
                        else (as_of_date.strftime("%Y-%m-%d") if as_of_date else None)
                    ),
                    top_n=10,
                    api_key=api_key,
                )
            if err:
                st.error(err)
                st.session_state.pop("hedge_suggestions", None)
                st.session_state.pop("hedge_rets", None)
            else:
                st.session_state["hedge_suggestions"] = hedges
                st.session_state["hedge_rets"] = hedge_rets

        if "hedge_suggestions" in st.session_state:
            hedges = st.session_state["hedge_suggestions"]
            hedge_rets = st.session_state.get("hedge_rets", {})
            if hedges.empty:
                st.info("No hedging candidates found.")
            else:
                st.subheader("🛡️ Hedging suggestions")
                st.caption(
                    "Top 10 assets with most negative correlation to your portfolio. "
                    "Click one below to simulate adding it to your portfolio."
                )

                # Display as clickable rows - use selectbox for selection
                tickers = hedges["Ticker"].tolist()
                selected = st.selectbox(
                    "Select a hedge to simulate",
                    options=["— Select —"] + tickers,
                    key="hedge_select",
                )

                port_total = sum(holdings_mv_display.values()) + cash_mv

                # Volatility chart: 30-day rolling vol + portfolio implied vol from options
                result_as_of = result.get("as_of_date")
                chart_end = result_as_of.strftime("%Y-%m-%d") if result_as_of else None
                chart_data = get_volatility_chart_data(
                    port_rets=result["port_rets"],
                    port_total=port_total,
                    hedge_rets=hedge_rets.get(selected) if selected and selected != "— Select —" else None,
                    hedge_investment=float(st.session_state.get("hedge_slider", 0)) if selected and selected != "— Select —" else 0,
                    start=start_date,
                    end=chart_end,
                    holdings=result.get("available", []),
                    weights=result.get("weights"),
                    alphavantage_key=None,  # IV disabled for now
                )
                if chart_data and not chart_data["port_rolling_vol"].dropna().empty:
                    import plotly.graph_objects as go
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=chart_data["port_rolling_vol"].dropna().index,
                            y=chart_data["port_rolling_vol"].dropna().values,
                            name="Portfolio 30d rolling vol",
                            line=dict(color="#3b82f6"),
                        )
                    )
                    if chart_data["hedge_rolling_vol"] is not None and not chart_data["hedge_rolling_vol"].dropna().empty:
                        hv = chart_data["hedge_rolling_vol"]
                        if isinstance(hv, pd.DataFrame):
                            hv = hv.iloc[:, 0]
                        fig.add_trace(
                            go.Scatter(
                                x=hv.dropna().index,
                                y=hv.dropna().values,
                                name="With hedge 30d rolling vol",
                                line=dict(color="#10b981"),
                            )
                        )
                    # if not chart_data.get("port_implied_vol", pd.Series()).empty:
                    #     iv_aligned = chart_data["port_implied_vol"].reindex(chart_data["port_rolling_vol"].index).ffill().bfill()
                    #     iv_label = "Portfolio implied vol (est.)" if chart_data.get("port_implied_vol_estimated") else "Portfolio implied vol (options)"
                    #     fig.add_trace(
                    #         go.Scatter(
                    #             x=iv_aligned.dropna().index,
                    #             y=iv_aligned.dropna().values,
                    #             name=iv_label,
                    #             line=dict(color="#f59e0b", dash="dash"),
                    #         )
                    #     )
                    fig.update_layout(
                        title="30-day rolling realized vol",
                        xaxis_title="Date",
                        yaxis=dict(title="Volatility (%)"),
                        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
                        height=400,
                        margin=dict(l=60, r=60),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Portfolio: 30-day rolling realized variance (ann. vol %).")
                    # Diagnostic: vol reduction stats (hedge line is computed from actual combined returns)
                    stats = chart_data.get("vol_reduction_stats")
                    if stats:
                        st.caption(
                            f"**Hedge vol check:** Reduction in 30d vol ranged {stats['min_reduction_pct']:.1f}%–{stats['max_reduction_pct']:.1f}% "
                            f"(mean {stats['mean_reduction_pct']:.1f}%, std {stats['std_reduction_pct']:.1f}%). "
                            "Computed from actual combined returns each day."
                        )

                if selected and selected != "— Select —":
                    mkt_rets = result.get("mkt_rets")
                    if mkt_rets is not None and selected in hedge_rets:
                        st.markdown("---")
                        st.markdown(f"**Simulate adding {selected} to your portfolio**")
                        max_inv = min(port_total * 0.5, 50000)
                        invest = st.slider(
                            f"Investment in {selected} ($)",
                            min_value=0.0,
                            max_value=float(max_inv),
                            value=0.0,
                            step=100.0,
                            key="hedge_slider",
                        )
                        new_beta, new_vol, port_cum_ret, new_cum_ret = compute_portfolio_with_hedge(
                            port_rets=result["port_rets"],
                            port_total=port_total,
                            hedge_rets=hedge_rets[selected],
                            hedge_investment=invest,
                            mkt_rets=mkt_rets,
                        )
                        c1, c2, c3 = st.columns(3)
                        with c1:
                            st.metric("Current portfolio beta", f"{result['port_beta']:.3f}", "")
                        with c2:
                            delta_beta = new_beta - result["port_beta"] if invest > 0 else 0
                            st.metric("New portfolio beta", f"{new_beta:.3f}", f"{delta_beta:+.3f}")
                        with c3:
                            port_vol = float((result["port_rets"].std() * (252**0.5)))
                            delta_vol = (new_vol - port_vol) if invest > 0 else 0
                            st.metric("New portfolio ann. vol", f"{new_vol:.2%}", f"{delta_vol:+.2%}")

                        st.caption("Backtest — return over lookback period")
                        r1, r2 = st.columns(2)
                        with r1:
                            st.metric("Portfolio only", f"{port_cum_ret:.2%}", "")
                        with r2:
                            delta_ret = new_cum_ret - port_cum_ret if invest > 0 else 0
                            st.metric("With hedge ($" + f"{invest:,.0f}" + " in " + selected + ")", f"{new_cum_ret:.2%}", f"{delta_ret:+.2%}")
                    else:
                        st.info("Market data needed for simulator. Re-run analysis to enable.")

                st.dataframe(
                    hedges.style.format({
                        "Beta vs portfolio": "{:.3f}",
                        "Correlation": "{:.3f}",
                        "Ann. return": "{:.2%}",
                        "Ann. vol": "{:.2%}",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
