"""PulseMarket — Real-Time Stock Market Dashboard built with Streamlit, Pandas, Plotly & Requests."""

from __future__ import annotations

from datetime import datetime
import pandas as pd
import streamlit as st

from src.charts import (
    build_comparison_chart,
    build_correlation_heatmap,
    build_price_chart,
    build_returns_distribution,
)
from src.indicators import (
    add_indicators,
    compute_risk_metrics,
    generate_technical_summary,
)
from src.market_api import (
    DEFAULT_INTERVAL_BY_RANGE,
    DEFAULT_WATCHLIST,
    INTERVAL_LABELS,
    MARKET_BENCHMARKS,
    RANGE_INTERVAL_MAP,
    RANGE_LABELS,
    MarketAPIError,
    MarketDataClient,
    format_compact_number,
    format_price,
    is_intraday_interval,
    resolve_interval,
)
from src.styles import (
    inject_custom_css,
    render_hero_header,
    render_kpi_card,
    render_market_pulse,
    render_news_cards,
    render_range_card,
    render_signal_cards,
)

st.set_page_config(
    page_title="PulseMarket | Real-Time Stock Market Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


@st.cache_resource
def get_client() -> MarketDataClient:
    """Create a shared HTTP client instance across reruns."""
    return MarketDataClient(timeout=10.0)


@st.cache_data(ttl=12, show_spinner=False)
def fetch_quotes_cached(symbols: tuple[str, ...], nonce: int) -> dict[str, dict]:
    del nonce
    return get_client().get_quotes(list(symbols))


@st.cache_data(ttl=15, show_spinner=False)
def fetch_ohlcv_cached(
    symbol: str,
    range_key: str,
    interval: str,
    include_prepost: bool,
    nonce: int,
) -> tuple[pd.DataFrame, dict]:
    del nonce
    return get_client().get_historical_ohlcv(
        symbol=symbol,
        range_key=range_key,
        interval=interval,
        include_prepost=include_prepost,
    )


@st.cache_data(ttl=120, show_spinner=False)
def fetch_search_cached(query: str) -> list[dict]:
    items = get_client().search_tickers(query, limit=8)
    return [
        {
            "symbol": m.symbol,
            "name": m.name,
            "exchange": m.exchange,
            "quote_type": m.quote_type,
        }
        for m in items
    ]


@st.cache_data(ttl=120, show_spinner=False)
def fetch_news_cached(symbol: str, nonce: int) -> list[dict]:
    del nonce
    items = get_client().get_news(symbol, count=10)
    return [
        {
            "title": n.title,
            "publisher": n.publisher,
            "link": n.link,
            "published_at": n.published_at,
            "related_tickers": n.related_tickers,
        }
        for n in items
    ]


def _init_session_state() -> None:
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = list(DEFAULT_WATCHLIST)
    if "active_symbol" not in st.session_state:
        st.session_state.active_symbol = "AAPL"
    if "range_key" not in st.session_state:
        st.session_state.range_key = "3mo"
    if "interval" not in st.session_state:
        st.session_state.interval = "1d"
    if "refresh_nonce" not in st.session_state:
        st.session_state.refresh_nonce = 0


def _set_active_symbol(symbol: str) -> None:
    clean = symbol.strip().upper()
    if clean:
        st.session_state.active_symbol = clean


_init_session_state()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📈 PulseMarket")
    st.caption("Live equities, indices & crypto analytics")

    col_ref1, col_ref2 = st.columns([1.2, 1])
    with col_ref1:
        refresh_choice = st.selectbox(
            "Auto-Refresh",
            options=["Off", "15s", "30s", "60s", "5m"],
            index=2,
            help="Automatically polls live quotes and bars inside the active view.",
        )
    with col_ref2:
        st.markdown("<div style='height: 1.72rem'></div>", unsafe_allow_html=True)
        if st.button("↻ Refresh", width="stretch"):
            st.session_state.refresh_nonce += 1

    st.divider()

    # Live Ticker Search
    search_query = st.text_input(
        "Search Ticker or Company",
        placeholder="e.g. NVDA, Tesla, TCS.NS, BTC-USD",
        help="Searches live Yahoo Finance symbols via Requests API.",
    )
    if search_query.strip():
        try:
            matches = fetch_search_cached(search_query.strip())
        except MarketAPIError as err:
            st.warning(str(err))
            matches = []

        if matches:
            option_map = {
                f"{m['symbol']} — {m['name']} ({m['exchange'] or m['quote_type']})": m["symbol"]
                for m in matches
            }
            chosen_label = st.selectbox(
                "Matching Symbols",
                options=list(option_map.keys()),
                key="search_match_select",
            )
            c_load, c_add = st.columns(2)
            chosen_sym = option_map[chosen_label]
            with c_load:
                if st.button("Load Chart", width="stretch", type="primary"):
                    _set_active_symbol(chosen_sym)
                    st.rerun()
            with c_add:
                if st.button("+ Watchlist", width="stretch"):
                    if chosen_sym not in st.session_state.watchlist:
                        st.session_state.watchlist.append(chosen_sym)
                    _set_active_symbol(chosen_sym)
                    st.rerun()
        else:
            direct_sym = search_query.strip().upper()
            if st.button(f"Load '{direct_sym}' directly", width="stretch"):
                _set_active_symbol(direct_sym)
                st.rerun()

    # Active Symbol & Watchlist Quick-Switch
    watchlist: list[str] = st.session_state.watchlist
    active_symbol: str = st.session_state.active_symbol
    select_options = watchlist if active_symbol in watchlist else [active_symbol] + watchlist

    selected_from_list = st.selectbox(
        "Active Symbol",
        options=select_options,
        index=select_options.index(active_symbol),
    )
    if selected_from_list != active_symbol:
        _set_active_symbol(selected_from_list)
        st.rerun()

    wl_col1, wl_col2 = st.columns(2)
    with wl_col1:
        in_watchlist = active_symbol in watchlist
        if not in_watchlist:
            if st.button("★ Pin to List", width="stretch"):
                st.session_state.watchlist.append(active_symbol)
                st.rerun()
        else:
            if st.button("Remove", width="stretch", disabled=len(watchlist) <= 1):
                st.session_state.watchlist = [s for s in watchlist if s != active_symbol]
                st.session_state.active_symbol = st.session_state.watchlist[0]
                st.rerun()
    with wl_col2:
        if st.button("Reset List", width="stretch"):
            st.session_state.watchlist = list(DEFAULT_WATCHLIST)
            if st.session_state.active_symbol not in st.session_state.watchlist:
                st.session_state.active_symbol = st.session_state.watchlist[0]
            st.rerun()

    st.divider()

    # Timeframe & Interval Controls
    range_keys = list(RANGE_LABELS.keys())
    chosen_range = st.selectbox(
        "Timeframe",
        options=range_keys,
        index=range_keys.index(st.session_state.range_key),
        format_func=lambda k: RANGE_LABELS[k],
    )
    if chosen_range != st.session_state.range_key:
        st.session_state.range_key = chosen_range
        st.session_state.interval = DEFAULT_INTERVAL_BY_RANGE[chosen_range]

    valid_intervals = RANGE_INTERVAL_MAP[st.session_state.range_key]
    current_interval = resolve_interval(st.session_state.range_key, st.session_state.interval)
    chosen_interval = st.selectbox(
        "Bar Interval",
        options=valid_intervals,
        index=valid_intervals.index(current_interval),
        format_func=lambda k: INTERVAL_LABELS.get(k, k),
    )
    st.session_state.interval = chosen_interval

    chart_style = st.radio(
        "Chart Style",
        options=["Candlestick", "Area Line", "OHLC"],
        horizontal=True,
    )

    include_prepost = False
    if is_intraday_interval(chosen_interval):
        include_prepost = st.checkbox("Include Pre/Post Market", value=False)

    st.divider()
    st.markdown("**Technical Indicators**")
    ind_c1, ind_c2 = st.columns(2)
    with ind_c1:
        show_sma20 = st.checkbox("SMA 20", value=True)
        show_ema20 = st.checkbox("EMA 20", value=False)
        show_vwap = st.checkbox("VWAP", value=is_intraday_interval(chosen_interval))
        show_rsi = st.checkbox("RSI (14)", value=True)
    with ind_c2:
        show_sma50 = st.checkbox("SMA 50", value=True)
        show_bb = st.checkbox("Bollinger", value=False)
        show_macd = st.checkbox("MACD", value=True)


# ---------------------------------------------------------------------------
# Live Auto-Refreshing Dashboard Body
# ---------------------------------------------------------------------------
REFRESH_SECONDS_MAP: dict[str, int | None] = {
    "Off": None,
    "15s": 15,
    "30s": 30,
    "60s": 60,
    "5m": 300,
}
run_every_sec = REFRESH_SECONDS_MAP[refresh_choice]


@st.fragment(run_every=run_every_sec)
def render_live_dashboard(
    symbol: str,
    watchlist_symbols: list[str],
    range_key: str,
    interval: str,
    chart_type: str,
    prepost: bool,
    sma20: bool,
    sma50: bool,
    ema20: bool,
    bb: bool,
    vwap: bool,
    rsi: bool,
    macd: bool,
    nonce: int,
) -> None:
    updated_label = datetime.now().strftime("%H:%M:%S")
    benchmark_syms = tuple(sym for sym, _ in MARKET_BENCHMARKS)

    # Fetch live benchmark pulse + active stock + watchlist quotes together
    all_quote_syms = tuple(dict.fromkeys([*benchmark_syms, symbol, *watchlist_symbols]))
    try:
        quotes = fetch_quotes_cached(all_quote_syms, nonce)
    except MarketAPIError:
        quotes = {}

    render_market_pulse(MARKET_BENCHMARKS, quotes)

    # Fetch OHLCV bars for active symbol
    try:
        raw_df, meta = fetch_ohlcv_cached(symbol, range_key, interval, prepost, nonce)
    except MarketAPIError as err:
        st.error(
            f"Unable to load live market data for **{symbol}**: {err}\n\n"
            "Verify the ticker symbol (examples: `AAPL`, `MSFT`, `NVDA`, `RELIANCE.NS`, `BTC-USD`)."
        )
        return

    df = add_indicators(raw_df, interval=interval)
    quote = quotes.get(symbol)
    if not quote:
        # Build minimal quote from chart metadata if batch quote missed
        from src.market_api import _normalize_meta_as_quote

        quote = _normalize_meta_as_quote(meta)

    currency = str(quote.get("currency") or "USD")
    render_hero_header(quote, updated_label)

    # Key KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_range_card(
            "Day Range",
            quote.get("day_low"),
            quote.get("day_high"),
            quote.get("price"),
            currency,
        )
    with k2:
        render_range_card(
            "52-Week Range",
            quote.get("week_52_low"),
            quote.get("week_52_high"),
            quote.get("price"),
            currency,
        )
    with k3:
        vol = quote.get("volume")
        avg_vol = quote.get("avg_volume")
        vol_sub = f"Avg 3M: {format_compact_number(avg_vol)}" if avg_vol else "Session volume"
        render_kpi_card("Volume", format_compact_number(vol), vol_sub)
    with k4:
        mcap = quote.get("market_cap")
        beta = quote.get("beta")
        mcap_sub = f"Beta: {beta:.2f}" if beta is not None else f"Prev Close: {format_price(quote.get('previous_close'), currency)}"
        render_kpi_card("Market Cap", format_compact_number(mcap, currency), mcap_sub)
    with k5:
        pe_ttm = quote.get("pe_trailing")
        eps = quote.get("eps")
        div_y = quote.get("dividend_yield")
        pe_str = f"{pe_ttm:.2f}" if pe_ttm is not None else "—"
        sub_parts = []
        if eps is not None:
            sub_parts.append(f"EPS {format_price(eps, currency)}")
        if div_y is not None:
            sub_parts.append(f"Div {div_y:.2f}%")
        render_kpi_card("P/E (TTM)", pe_str, " · ".join(sub_parts) if sub_parts else "Valuation")

    st.markdown("<div style='height: 0.65rem'></div>", unsafe_allow_html=True)

    tab_chart, tab_compare, tab_watchlist, tab_data = st.tabs(
        [
            "📊 Live Chart & Signals",
            "⚖️ Multi-Stock Compare",
            "📋 Watchlist Board",
            "📰 News & OHLCV Data",
        ]
    )

    # -----------------------------------------------------------------------
    # Tab 1: Interactive Chart + Signals + Risk Analytics
    # -----------------------------------------------------------------------
    with tab_chart:
        chart_col, side_col = st.columns([3.1, 1.15], gap="medium")
        with chart_col:
            fig = build_price_chart(
                df=df,
                symbol=symbol,
                currency=currency,
                interval=interval,
                chart_type=chart_type,
                show_sma20=sma20,
                show_sma50=sma50,
                show_ema20=ema20,
                show_bb=bb,
                show_vwap=vwap,
                show_rsi=rsi,
                show_macd=macd,
            )
            st.plotly_chart(
                fig,
                width="stretch",
                theme=None,
                config={"displaylogo": False, "scrollZoom": True},
            )

        with side_col:
            st.markdown("#### Technical Readout")
            signals = generate_technical_summary(df, quote)
            if signals:
                render_signal_cards(signals)
            else:
                st.info("Not enough bars in this timeframe for indicator signals.")

            st.markdown("#### Quantitative Metrics")
            risk = compute_risk_metrics(df, interval=interval)
            r1, r2 = st.columns(2)
            with r1:
                pr = risk["period_return_pct"]
                render_kpi_card(
                    f"{RANGE_LABELS[range_key]} Return",
                    f"{pr:+.2f}%" if pr is not None else "—",
                )
            with r2:
                dd = risk["max_drawdown_pct"]
                render_kpi_card(
                    "Max Drawdown",
                    f"{dd:.2f}%" if dd is not None else "—",
                )
            st.markdown("<div style='height: 0.45rem'></div>", unsafe_allow_html=True)
            r3, r4 = st.columns(2)
            with r3:
                av = risk["annualized_vol_pct"]
                render_kpi_card(
                    "Ann. Volatility",
                    f"{av:.1f}%" if av is not None else "—",
                )
            with r4:
                sr = risk["sharpe_ratio"]
                render_kpi_card(
                    "Sharpe (rf=4%)",
                    f"{sr:.2f}" if sr is not None else "—",
                )

            with st.expander("Return Distribution", expanded=False):
                dist_fig = build_returns_distribution(df, symbol)
                st.plotly_chart(dist_fig, width="stretch", theme=None, config={"displayModeBar": False})

    # -----------------------------------------------------------------------
    # Tab 2: Multi-Stock Compare
    # -----------------------------------------------------------------------
    with tab_compare:
        compare_pool = list(dict.fromkeys([symbol, *watchlist_symbols, "^GSPC"]))
        default_compare = [s for s in [symbol, "MSFT", "NVDA", "^GSPC"] if s in compare_pool][:4]
        if len(default_compare) < 2 and len(compare_pool) >= 2:
            default_compare = compare_pool[:2]

        selected_compare = st.multiselect(
            "Select up to 6 tickers to benchmark",
            options=compare_pool,
            default=default_compare,
            max_selections=6,
        )

        if len(selected_compare) < 1:
            st.info("Select at least one symbol above to view relative performance.")
        else:
            series_map: dict[str, pd.DataFrame] = {}
            for c_sym in selected_compare:
                try:
                    c_df, _ = fetch_ohlcv_cached(c_sym, range_key, interval, False, nonce)
                    series_map[c_sym] = c_df
                except MarketAPIError:
                    continue

            if series_map:
                cmp_col, corr_col = st.columns([1.55, 1.15], gap="medium")
                with cmp_col:
                    st.markdown(f"#### Normalized Performance ({RANGE_LABELS[range_key]})")
                    st.plotly_chart(
                        build_comparison_chart(series_map),
                        width="stretch",
                        theme=None,
                        config={"displaylogo": False},
                    )
                with corr_col:
                    st.markdown("#### Return Correlation")
                    if len(series_map) >= 2:
                        st.plotly_chart(
                            build_correlation_heatmap(series_map),
                            width="stretch",
                            theme=None,
                            config={"displayModeBar": False},
                        )
                    else:
                        st.info("Select 2 or more tickers for correlation.")

                # Side-by-side comparison table
                cmp_rows = []
                for c_sym, c_df in series_map.items():
                    q = quotes.get(c_sym, {})
                    r = compute_risk_metrics(c_df, interval=interval)
                    cmp_rows.append(
                        {
                            "Symbol": c_sym,
                            "Name": q.get("short_name") or c_sym,
                            "Price": q.get("price"),
                            "Currency": q.get("currency") or "USD",
                            "Day %": q.get("change_pct"),
                            f"{RANGE_LABELS[range_key]} %": r["period_return_pct"],
                            "Ann. Vol %": r["annualized_vol_pct"],
                            "Max DD %": r["max_drawdown_pct"],
                            "P/E": q.get("pe_trailing"),
                            "Market Cap": q.get("market_cap"),
                        }
                    )
                cmp_table = pd.DataFrame(cmp_rows)
                st.dataframe(
                    cmp_table,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Price": st.column_config.NumberColumn(format="%.2f"),
                        "Day %": st.column_config.NumberColumn(format="%+.2f%%"),
                        f"{RANGE_LABELS[range_key]} %": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Ann. Vol %": st.column_config.NumberColumn(format="%.1f%%"),
                        "Max DD %": st.column_config.NumberColumn(format="%.2f%%"),
                        "P/E": st.column_config.NumberColumn(format="%.2f"),
                        "Market Cap": st.column_config.NumberColumn(format="compact"),
                    },
                )
            else:
                st.warning("Could not load comparison bars for the selected symbols.")

    # -----------------------------------------------------------------------
    # Tab 3: Watchlist Board
    # -----------------------------------------------------------------------
    with tab_watchlist:
        st.markdown("#### Live Watchlist Monitor")
        wl_rows = []
        for w_sym in watchlist_symbols:
            q = quotes.get(w_sym)
            if not q:
                continue
            hi52 = q.get("week_52_high")
            lo52 = q.get("week_52_low")
            px = q.get("price")
            pct_from_hi = ((px / hi52) - 1.0) * 100.0 if (px and hi52) else None
            pos_52 = (
                ((px - lo52) / (hi52 - lo52)) * 100.0
                if (px is not None and hi52 is not None and lo52 is not None and hi52 > lo52)
                else None
            )
            wl_rows.append(
                {
                    "Symbol": w_sym,
                    "Company": q.get("short_name") or w_sym,
                    "Currency": q.get("currency") or "USD",
                    "Last Price": px,
                    "Change": q.get("change"),
                    "Day %": q.get("change_pct"),
                    "Volume": q.get("volume"),
                    "Market Cap": q.get("market_cap"),
                    "P/E": q.get("pe_trailing"),
                    "52W Pos": pos_52,
                    "From 52W High": pct_from_hi,
                }
            )

        if wl_rows:
            wl_df = pd.DataFrame(wl_rows)
            st.dataframe(
                wl_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Last Price": st.column_config.NumberColumn(format="%.2f"),
                    "Change": st.column_config.NumberColumn(format="%+.2f"),
                    "Day %": st.column_config.NumberColumn(format="%+.2f%%"),
                    "Volume": st.column_config.NumberColumn(format="compact"),
                    "Market Cap": st.column_config.NumberColumn(format="compact"),
                    "P/E": st.column_config.NumberColumn(format="%.2f"),
                    "52W Pos": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.0f%%"
                    ),
                    "From 52W High": st.column_config.NumberColumn(format="%+.2f%%"),
                },
            )
            st.download_button(
                "⬇ Export Watchlist CSV",
                data=wl_df.to_csv(index=False).encode("utf-8"),
                file_name=f"watchlist_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )
        else:
            st.info("No live watchlist quotes could be loaded right now.")

    # -----------------------------------------------------------------------
    # Tab 4: Live News & Raw OHLCV + Indicators Data
    # -----------------------------------------------------------------------
    with tab_data:
        news_col, table_col = st.columns([1.05, 1.45], gap="medium")
        with news_col:
            st.markdown(f"#### Latest News — {symbol}")
            try:
                news_items = fetch_news_cached(symbol, nonce)
            except MarketAPIError as err:
                news_items = []
                st.warning(f"News unavailable: {err}")

            if news_items:
                render_news_cards(news_items)
            else:
                st.info(f"No recent headlines returned for {symbol}.")

        with table_col:
            st.markdown(f"#### Historical Bars & Indicators ({len(df)} bars)")
            display_cols = [
                c
                for c in [
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Volume",
                    "SMA_20",
                    "SMA_50",
                    "EMA_20",
                    "RSI",
                    "MACD",
                    "VWAP",
                    "Return_Pct",
                ]
                if c in df.columns
            ]
            table_df = df[display_cols].sort_index(ascending=False).round(3)
            st.dataframe(table_df, width="stretch", height=440)
            st.download_button(
                f"⬇ Download {symbol} OHLCV + Indicators CSV",
                data=table_df.to_csv().encode("utf-8"),
                file_name=f"{symbol}_{range_key}_{interval}.csv",
                mime="text/csv",
            )


render_live_dashboard(
    symbol=st.session_state.active_symbol,
    watchlist_symbols=st.session_state.watchlist,
    range_key=st.session_state.range_key,
    interval=st.session_state.interval,
    chart_type=chart_style,
    prepost=include_prepost,
    sma20=show_sma20,
    sma50=show_sma50,
    ema20=show_ema20,
    bb=show_bb,
    vwap=show_vwap,
    rsi=show_rsi,
    macd=show_macd,
    nonce=st.session_state.refresh_nonce,
)
