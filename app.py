"""
app.py — DESTINY SCALP Streamlit UI

Dashboard:
    4H  -> Major Area of Interest
    1H  -> Bias + Premium/Discount
    15M -> Valid Liquidity Sweep
    5M  -> BOS + Displacement + OB + FVG
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config import (
    APP_NAME,
    ATR_LENGTH,
    DATA_SOURCE_NAME,
    DEFAULT_RISK_PCT,
    GOLD_SYMBOL,
    MAX_TRADES_PER_DAY,
    RR_TARGET,
    SESSION_END_UTC,
    SESSION_START_UTC,
    SWEEP_PIVOT_STRENGTH,
    WATCHLIST,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

log = logging.getLogger("scalp_app")

try:
    from broker import (
        account_lock,
        load_account,
    )

    BROKER_OK = True
except Exception:
    BROKER_OK = False
    log.exception("Broker import failed")

try:
    import worker as worker_module  # noqa: F401

    WORKER_OK = True
except Exception:
    WORKER_OK = False
    log.exception("Worker import failed")

try:
    from strategy import (
        detect_1h_bias,
        detect_4h_area,
        detect_5m_setup,
        detect_premium_discount,
        detect_valid_sweeps,
        find_active_5m_setup,
    )
    from data_loader import fetch_all_timeframes

    STRATEGY_OK = True
except Exception:
    STRATEGY_OK = False
    log.exception("Strategy/data imports failed")

try:
    from backtest import (
        BacktestResult,
        result_summary,
        run_backtest,
        trades_to_dataframe,
    )

    BACKTEST_OK = True
except Exception:
    BACKTEST_OK = False

st.set_page_config(
    page_title=APP_NAME,
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=60, show_spinner=False)
def _cached_timeframes(symbol: str, closed_only: bool = True) -> dict[str, pd.DataFrame]:
    """Cache multi-timeframe candles for 60s so switching pages does not re-download."""
    return fetch_all_timeframes(symbol, closed_only=closed_only)


def _get_timeframes(symbol: str, closed_only: bool = True) -> dict[str, pd.DataFrame]:
    frames = _cached_timeframes(symbol, closed_only=closed_only)
    df5 = frames.get("5M")
    if df5 is None or df5.empty:
        _cached_timeframes.clear()
        frames = fetch_all_timeframes(symbol, closed_only=closed_only)
    return frames


DEFAULTS = {
    "username": "default",
    "page": "Dashboard",
    "symbol": GOLD_SYMBOL,
    "chart_bars": 500,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

PAGES = [
    "Dashboard",
    "Chart",
    "Signals",
    "Backtest",
    "Settings",
]

current_page = st.session_state.page
if current_page not in PAGES:
    current_page = "Dashboard"

st.sidebar.title(f"⚡ {APP_NAME}")
st.sidebar.caption("4H -> 1H -> 15M -> 5M Cascade")
st.sidebar.divider()

st.session_state.page = st.sidebar.radio(
    "Navigation",
    PAGES,
    index=PAGES.index(current_page),
)

st.sidebar.divider()

symbol_options = [symbol for _, symbol in WATCHLIST]

st.session_state.symbol = st.sidebar.selectbox(
    "Market",
    symbol_options,
    index=(
        symbol_options.index(st.session_state.symbol)
        if st.session_state.symbol in symbol_options
        else 0
    ),
)

if st.sidebar.button("Refresh Market Data", width="stretch"):
    _cached_timeframes.clear()
    st.rerun()

username = st.sidebar.text_input(
    "Account username",
    value=st.session_state.username,
)
st.session_state.username = username.strip() or "default"

st.sidebar.caption(f"Logged in as: **{st.session_state.username}**")
st.sidebar.divider()
st.sidebar.caption(f"Session: {SESSION_START_UTC}:00-{SESSION_END_UTC}:00 UTC")
st.sidebar.caption(f"Target: 1:{RR_TARGET}")
st.sidebar.caption(f"Max trades/day: {MAX_TRADES_PER_DAY}")

current_page = st.session_state.page

st.title(f"⚡ {APP_NAME} — {current_page}")
st.caption(f"{DATA_SOURCE_NAME} • Multi-timeframe day-trading engine")
st.divider()

STATE_PATH = Path("data/scalp_state.json")


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            log.exception("Could not load worker state")

    return {
        "status": "idle",
        "cycle_count": 0,
        "signals": [],
        "warnings": [],
        "scanned": [],
        "daily_trade_counts": {},
    }


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    required = ["Open", "High", "Low", "Close"]
    if any(column not in df.columns for column in required):
        return pd.DataFrame()

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    for column in ["Open", "High", "Low", "Close", "Volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()
    return df


def _atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> float:
    if df.empty or len(df) < 2:
        return 0.0

    previous_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    value = atr.iloc[-1]
    return 0.0 if pd.isna(value) else float(value)


def _safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


def _empty(message: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        height=700,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        annotations=[
            dict(
                text=message,
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
                font=dict(size=16),
            )
        ],
    )
    return fig


def _candles(df: pd.DataFrame, title: str) -> go.Figure:
    if df.empty:
        return _empty("No market data available")

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.82, 0.18],
        vertical_spacing=0.025,
    )

    x = pd.to_datetime(df.index)

    fig.add_trace(
        go.Candlestick(
            x=x,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing=dict(line=dict(width=1)),
            decreasing=dict(line=dict(width=1)),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    volume_colors = [
        "#26a69a" if close >= open_ else "#ef5350"
        for open_, close in zip(df["Open"], df["Close"])
    ]

    fig.add_trace(
        go.Bar(
            x=x,
            y=df["Volume"],
            marker_color=volume_colors,
            opacity=0.40,
            name="Volume",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=780,
        title=dict(text=f"<b>{title}</b>", x=0.01, font=dict(size=15)),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=80, t=50, b=10),
        hovermode="x unified",
        dragmode="pan",
    )

    fig.update_xaxes(gridcolor="#1f2530", zeroline=False, rangeslider_visible=False)
    fig.update_yaxes(gridcolor="#1f2530", zeroline=False, side="right")
    return fig


def _rgba(hex_color: str, opacity: float) -> str:
    color = hex_color.replace("#", "")
    if len(color) != 6:
        return f"rgba(128,128,128,{opacity})"
    r = int(color[0:2], 16)
    g = int(color[2:4], 16)
    b = int(color[4:6], 16)
    return f"rgba({r},{g},{b},{opacity})"


def _add_zone_box(fig, low, high, label, color, opacity=0.15):
    low = float(low)
    high = float(high)
    if low > high:
        low, high = high, low

    fig.add_hrect(
        y0=low,
        y1=high,
        fillcolor=_rgba(color, opacity),
        line=dict(color=_rgba(color, 0.9), width=1.5),
        layer="below",
        row=1,
        col=1,
    )

    fig.add_annotation(
        x=0.995,
        y=(low + high) / 2,
        xref="paper",
        yref="y",
        text=label,
        showarrow=False,
        xanchor="right",
        yanchor="middle",
        font=dict(size=10, color=color),
        bgcolor="rgba(0,0,0,0.65)",
        borderpad=3,
        row=1,
        col=1,
    )


def _add_hline(fig, y, label, color, dash="dash", width=2):
    if y is None:
        return
    y = float(y)

    fig.add_hline(
        y=y,
        line=dict(color=color, width=width, dash=dash),
        layer="above",
        row=1,
        col=1,
    )

    fig.add_annotation(
        x=0.995,
        y=y,
        xref="paper",
        yref="y",
        text=f"{label} {y:.5g}",
        showarrow=False,
        xanchor="right",
        yanchor="middle",
        font=dict(size=10, color=color),
        bgcolor="rgba(0,0,0,0.65)",
        borderpad=3,
        row=1,
        col=1,
    )


def _get_active_setup(df: pd.DataFrame):
    if df.empty:
        return None
    try:
        return find_active_5m_setup(df)
    except Exception:
        log.exception("find_active_5m_setup failed")
    return None


def _draw_5m_setup(fig, setup):
    if not setup:
        return

    direction = int(setup.get("direction", 0))

    ob_low = _safe_float(setup.get("ob_low"))
    ob_high = _safe_float(setup.get("ob_high"))
    if ob_low is not None and ob_high is not None:
        _add_zone_box(
            fig,
            ob_low,
            ob_high,
            "5M BULL OB" if direction == 1 else "5M BEAR OB",
            "#26a69a" if direction == 1 else "#ef5350",
            0.16,
        )

    fvg_low = _safe_float(setup.get("fvg_low"))
    fvg_high = _safe_float(setup.get("fvg_high"))
    if fvg_low is not None and fvg_high is not None:
        _add_zone_box(
            fig,
            fvg_low,
            fvg_high,
            "5M BULL FVG" if direction == 1 else "5M BEAR FVG",
            "#60a5fa" if direction == 1 else "#f59e0b",
            0.12,
        )

    bos = _safe_float(setup.get("bos_level"))
    if bos is not None:
        _add_hline(fig, bos, "5M BOS", "#a78bfa", "dot", 1)


def _draw_4h_areas(fig, areas):
    if not areas:
        return

    area_list = areas if isinstance(areas, list) else [areas]
    for area in area_list:
        low = _safe_float(area.get("low") if isinstance(area, dict) else getattr(area, "low", None))
        high = _safe_float(area.get("high") if isinstance(area, dict) else getattr(area, "high", None))
        kind = str(area.get("kind", "4H AOI") if isinstance(area, dict) else getattr(area, "kind", "4H AOI")).upper()
        if low is not None and high is not None:
            _add_zone_box(fig, low, high, f"4H {kind}", "#a78bfa", 0.12)


def _draw_pd(fig, pd_zone):
    if not pd_zone:
        return

    low = _safe_float(pd_zone.get("low") if isinstance(pd_zone, dict) else getattr(pd_zone, "low", None))
    high = _safe_float(pd_zone.get("high") if isinstance(pd_zone, dict) else getattr(pd_zone, "high", None))
    if low is None or high is None:
        return

    midpoint = (low + high) / 2.0
    _add_zone_box(fig, low, midpoint, "DISCOUNT", "#26a69a", 0.06)
    _add_zone_box(fig, midpoint, high, "PREMIUM", "#ef5350", 0.06)
    _add_hline(fig, midpoint, "50%", "#facc15", "dot", 1)


def _draw_sweeps(fig, sweeps):
    if not sweeps:
        return

    for sweep in sweeps:
        if isinstance(sweep, dict):
            price = _safe_float(sweep.get("level", sweep.get("price")))
            direction = int(sweep.get("direction", 0))
            label = sweep.get("kind") or sweep.get("label") or "SWEEP"
        else:
            price = _safe_float(getattr(sweep, "level", getattr(sweep, "price", None)))
            direction = int(getattr(sweep, "direction", 0))
            label = getattr(sweep, "kind", None) or getattr(sweep, "label", "SWEEP")

        if price is None:
            continue

        color = "#26a69a" if direction == 1 else "#ef5350"
        _add_hline(fig, price, f"15M {label}", color, "dot", 1)


def build_chart(frames: dict, symbol: str):
    df4h = _normalize_df(frames.get("4H"))
    df1h = _normalize_df(frames.get("1H"))
    df15 = _normalize_df(frames.get("15M"))
    df5 = _normalize_df(frames.get("5M"))

    if df5.empty:
        return _empty("5M market data unavailable")

    bars = int(st.session_state.chart_bars)
    chart_df = df5.tail(bars)
    fig = _candles(chart_df, f"{symbol} — 5M Execution Chart")

    areas_4h = []
    if STRATEGY_OK and not df4h.empty:
        try:
            areas_4h = detect_4h_area(df4h)
            _draw_4h_areas(fig, areas_4h)
        except Exception:
            log.exception("4H area drawing failed")

    pd_zone = {}
    if STRATEGY_OK and not df1h.empty:
        try:
            pd_zone = detect_premium_discount(df1h)
            _draw_pd(fig, pd_zone)
        except Exception:
            log.exception("Premium/discount drawing failed")

    if STRATEGY_OK and not df15.empty:
        try:
            sweeps = detect_valid_sweeps(df15, areas_4h, pd_zone)
            _draw_sweeps(fig, sweeps)
        except Exception:
            log.exception("15M sweep drawing failed")

    if STRATEGY_OK:
        try:
            setup = _get_active_setup(df5)
            _draw_5m_setup(fig, setup)
        except Exception:
            log.exception("5M setup drawing failed")

    return fig


def render_account():
    st.subheader("Virtual Account")

    if not BROKER_OK:
        st.warning("Broker module unavailable.")
        return

    username = st.session_state.username

    try:
        with account_lock(username):
            account = load_account(username)

        positions = getattr(account, "positions", [])
        balance = float(getattr(account, "balance", 0.0))
        equity_fn = getattr(account, "equity", None)
        equity = float(equity_fn() if callable(equity_fn) else balance)

        c1, c2, c3 = st.columns(3)
        c1.metric("Balance", f"${balance:,.2f}")
        c2.metric("Equity", f"${equity:,.2f}")
        c3.metric("Open positions", len(positions))

        if positions:
            rows = [
                pos if isinstance(pos, dict) else pos.to_dict() if hasattr(pos, "to_dict") else vars(pos)
                for pos in positions
            ]
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    except Exception as exc:
        st.error(f"Account error: {exc}")


def render_dashboard():
    state = _load_state()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Worker", str(state.get("status", "idle")).upper())
    c2.metric("Cycles", int(state.get("cycle_count", 0)))
    c3.metric("Signals", len(state.get("signals", [])))
    c4.metric("Warnings", len(state.get("warnings", [])))

    st.caption("Last scan: " + str(state.get("last_scan_utc", "never")))
    st.divider()

    render_account()
    st.divider()

    st.subheader(f"{st.session_state.symbol} market")

    try:
        frames = _get_timeframes(st.session_state.symbol, closed_only=True)
        if "5M" not in frames or frames["5M"].empty:
            st.error("No 5M market data.")
            return

        df5 = _normalize_df(frames["5M"])
        current_price = float(df5["Close"].iloc[-1])
        atr = _atr(df5)

        c1, c2, c3 = st.columns(3)
        c1.metric("Current price", f"{current_price:.5f}")
        c2.metric("5M ATR", f"{atr:.5f}")
        c3.metric("5M candles", len(df5))

        fig = build_chart(frames, st.session_state.symbol)
        st.plotly_chart(
            fig,
            width="stretch",
            config={"scrollZoom": True, "displaylogo": False},
        )

    except Exception as exc:
        st.error(f"Dashboard market error: {exc}")


def render_chart_page():
    c1, c2 = st.columns([3, 1])
    with c1:
        st.subheader(f"{st.session_state.symbol} — MTF execution chart")
    with c2:
        st.session_state.chart_bars = st.selectbox(
            "5M candles",
            [300, 500, 1000, 2000, 5000],
            index=1,
        )

    try:
        frames = _get_timeframes(st.session_state.symbol, closed_only=True)
        fig = build_chart(frames, st.session_state.symbol)
        st.plotly_chart(
            fig,
            width="stretch",
            config={"scrollZoom": True, "displaylogo": False},
        )

        st.divider()
        st.subheader("Multi-timeframe structure")
        cols = st.columns(4)
        for column, timeframe in zip(cols, ["4H", "1H", "15M", "5M"]):
            df = frames.get(timeframe, pd.DataFrame())
            column.metric(timeframe, "READY" if not df.empty else "MISSING")

    except Exception as exc:
        st.error(f"Chart error: {exc}")


def render_signals():
    state = _load_state()
    signals = list(state.get("signals", []))

    st.subheader("Strategy signals")
    if not signals:
        st.info("No signals recorded yet.")
        return

    rows = [
        {
            "Time": signal.get("bar_time", ""),
            "Symbol": signal.get("symbol", ""),
            "Direction": signal.get("direction", ""),
            "Entry": signal.get("entry", ""),
            "SL": signal.get("sl", ""),
            "TP": signal.get("tp", ""),
            "RR": signal.get("rr", ""),
            "Bias": signal.get("htf_bias", ""),
            "Location": signal.get("location", ""),
            "Sweep": signal.get("sweep", ""),
            "Execution": signal.get("execution_status", ""),
        }
        for signal in reversed(signals)
    ]

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_backtest():
    st.subheader("Backtest")

    if not BACKTEST_OK:
        st.warning("backtest.py is not available.")
        return

    symbol = st.selectbox("Backtest market", symbol_options, key="backtest_symbol")

    if st.button("Run backtest", type="primary"):
        try:
            with st.spinner("Running backtest..."):
                result = run_backtest(symbol)

            if isinstance(result, BacktestResult):
                st.json(result_summary(result))
                trades_df = trades_to_dataframe(result)
                if not trades_df.empty:
                    st.dataframe(trades_df, width="stretch", hide_index=True)
            elif isinstance(result, pd.DataFrame):
                st.dataframe(result, width="stretch", hide_index=True)
            elif isinstance(result, dict):
                st.json(result)
            else:
                st.write(result)

        except Exception as exc:
            log.exception("Backtest failed")
            st.error(f"Backtest failed: {exc}")


def render_settings():
    st.subheader("System settings")
    st.write(
        {
            "Application": APP_NAME,
            "Data provider": DATA_SOURCE_NAME,
            "Gold": GOLD_SYMBOL,
            "Session UTC": f"{SESSION_START_UTC}:00-{SESSION_END_UTC}:00",
            "RR target": RR_TARGET,
            "Default risk %": DEFAULT_RISK_PCT,
            "Max trades/day": MAX_TRADES_PER_DAY,
            "Sweep strength": SWEEP_PIVOT_STRENGTH,
            "Strategy status": "READY" if STRATEGY_OK else "ERROR",
            "Broker status": "READY" if BROKER_OK else "ERROR",
            "Worker import": "READY" if WORKER_OK else "ERROR",
        }
    )

    st.divider()
    st.subheader("Railway / Cloud environment")
    st.caption("Optional environment variables (only needed if using Supabase):")
    st.code(
        "SUPABASE_URL\nSUPABASE_SERVICE_KEY",
        language="text",
    )


if current_page == "Dashboard":
    render_dashboard()
elif current_page == "Chart":
    render_chart_page()
elif current_page == "Signals":
    render_signals()
elif current_page == "Backtest":
    render_backtest()
elif current_page == "Settings":
    render_settings()

st.divider()
st.caption(
    f"{APP_NAME} • {DATA_SOURCE_NAME} • 4H -> 1H -> 15M -> 5M • Closed candles only"
)
