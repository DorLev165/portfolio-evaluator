# Portfolio Evaluator

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dorlev165-portfolio-evaluator.streamlit.app/)

A web-based portfolio analytics tool that computes beta, correlation, and AI-powered hedging suggestions for stock portfolios. Enter positions manually, paste broker data, or upload a screenshot, and the app fetches live market data to analyze risk vs. a chosen benchmark.

## Features

- **Three input modes**: manual table entry, paste from broker, screenshot upload (parsed with Gemini vision)
- **Beta analysis**: per-stock beta vs. configurable benchmark (SPY, QQQ, VTI, VOO, IWM), pairwise beta matrix, correlation matrix
- **AI hedging**: Gemini suggests 50-100 hedge candidates, ranked by negative correlation to your portfolio
- **Hedge simulator**: slider to set dollar amount, shows impact on portfolio beta, volatility, and cumulative return
- **Rolling volatility**: 30-day realized vol chart with and without hedge overlay
- **Historical view**: scope all calculations to a past date
- **Save/load**: named portfolios persisted to local JSON

## Architecture

```
app.py               # Streamlit front end (UI, tabs, sidebar)
portfolio_engine.py   # Quant core: beta, correlation, return series via yfinance
hedging_engine.py     # Gemini-powered hedge candidate generation and ranking
gemini_parser.py      # AI parsing of pasted text / screenshots to ticker-value pairs
portfolio_storage.py  # Save/load portfolios to portfolios.json
main.py               # Standalone CLI analysis (no UI, no API key needed)
```

## Quick Start

```bash
pip install -r requirements.txt
```

Add your Gemini API key (required for paste/screenshot input and hedge suggestions):

```bash
cp .env.example .env   # or create .env with GEMINI_API_KEY=your_key
```

Run the web app:

```bash
streamlit run app.py
```

Or run the standalone CLI (no API key needed):

```bash
python main.py
```

## Tech Stack

Streamlit, yfinance, Google Gemini 2.5 Flash, pandas, NumPy, Plotly, Pillow
