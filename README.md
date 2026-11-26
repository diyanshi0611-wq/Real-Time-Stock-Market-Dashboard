# PulseMarket — Real-Time Stock Market Dashboard

A live financial dashboard built with **Python, Pandas, Plotly, Requests, and Streamlit** that streams real-time market quotes, interactive technical charts, multi-stock benchmarks, and financial news without mock or demo data.

## Features
- **Live Market Pulse**: Real-time index & asset ticker strip (`S&P 500`, `NASDAQ`, `DOW 30`, `VIX`, `BTC/USD`, `GOLD`).
- **Live Symbol Search & Global Exchanges**: Search and track US equities (`AAPL`, `NVDA`), Indian equities (`RELIANCE.NS`, `TCS.NS`), indices (`^GSPC`), commodities (`GC=F`), and crypto (`BTC-USD`).
- **Interactive Plotly Technical Charts**: Candlestick, OHLC, and Area charts with synchronized Volume, `SMA 20/50`, `EMA 20`, `Bollinger Bands`, session-anchored `VWAP`, `RSI (14)`, and `MACD (12, 26, 9)`.
- **Quantitative & Signal Analytics**: Automated technical indicator summary, Period Return, Max Drawdown, Annualized Volatility, Sharpe Ratio, and return distribution histogram.
- **Multi-Stock Comparison & Watchlist Monitor**: Normalized percentage return comparison, Pearson correlation heatmap, live sortable watchlist table, and CSV exports.
- **Live Auto-Refresh**: Non-blocking fragment auto-refresh (`15s`, `30s`, `60s`, `5m`, or manual).

## Project Structure
```text
├── app.py                  # Main Streamlit dashboard application
├── pyproject.toml          # Project metadata and uv dependencies
├── requirements.txt        # Pinned pip requirements
├── .streamlit/config.toml  # Dark financial terminal theme
├── src/
│   ├── market_api.py       # Requests-based live market data client & formatters
│   ├── indicators.py       # Pandas/NumPy technical indicators & risk metrics
│   ├── charts.py           # Interactive Plotly chart builders
│   └── styles.py           # Custom CSS & safe HTML card renderers
└── tests/
    ├── test_indicators.py  # Unit tests for indicator & risk math
    └── test_market_api.py  # Unit & parsing tests for market API client
```

## Quick Start

### Using `uv` (recommended)
```powershell
uv sync
uv run streamlit run app.py
```

### Using `venv` + `pip`
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Running Tests
```powershell
uv run pytest -v
```
