"""
app.py — DESTINY SCALP Streamlit UI

Dashboard:
    4H  → Major Area of Interest
    1H  → Bias + Premium/Discount
    15M → Valid Liquidity Sweep
    5M  → BOS + Displacement + OB + FVG

Market data:
    Twelve Data
    XAU/USD
    BTC/USD
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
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
    MAX_SIGNALS,
    MAX_TRADES_PER_DAY,
    RR_TARGET,
    SESSION_END_UTC,
    SESSION_START_UTC,
    SWEEP_PIVOT_STRENGTH,
    WATCHLIST,
)

# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

log = logging.getLogger("scalp_app")


# ============================================================
# IMPORTS
# ============================================================

try:
    from broker import (
        account_lock,
        load_account,
        save_account,
    )

    BROKER_OK = True
except Exception:
    BROKER_OK = False
    log.exception("Broker import failed")


try:
    import worker as worker_module

    WORKER_OK = True
except Exception:
    WORKER_OK = False
    log.exception("Worker import failed")


try:
    from data_loader import fetch_all_timeframes

    from strategy import (
        detect_4h_area,
        detect_1h_bias,
        detect_premium_discount,
        detect_valid_sweeps,
        detect_5m_setup,
        find_active_5m_setup,
        _find_pivots,
    )

    STRATEGY_OK = True
except Exception:
    STRATEGY_OK = False
    log.exception("Strategy/data imports failed")


try:
    from backtest import run_backtest

    BACKTEST_OK = True
except Exception:
    BACKTEST_OK = False


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "username": "default",
    "page": "Dashboard",
    "symbol": GOLD_SYMBOL,
    "chart_bars": 500,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# SIDEBAR
# ============================================================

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
st.sidebar.caption("4H → 1H → 15M → 5M Cascade")
st.sidebar.divider()

st.session_state.page = st.sidebar.radio(
    "Navigation",
    PAGES,
    index=PAGES.index(current_page),
)

st.sidebar.divider()

symbol_options = [
    symbol
    for _, symbol in WATCHLIST
]

st.session_state.symbol = st.sidebar.selectbox(
    "Market",
    symbol_options,
    index=(
        symbol_options.index(
            st.session_state.symbol
        )
        if st.session_state.symbol in symbol_options
        else 0
    ),
)

username = st.sidebar.text_input(
    "Account username",
    value=st.session_state.username,
)

st.session_state.username = (
    username.strip()
    or "default"
)

st.sidebar.caption(
    f"Logged in as: **{st.session_state.username}**"
)

st.sidebar.divider()

st.sidebar.caption(
    f"Session: {SESSION_START_UTC}:00–"
    f"{SESSION_END_UTC}:00 UTC"
)

st.sidebar.caption(
    f"Target: 1:{RR_TARGET}"
)

st.sidebar.caption(
    f"Max trades/day: {MAX_TRADES_PER_DAY}"
)

current_page = st.session_state.page

st.title(
    f"⚡ {APP_NAME} — {current_page}"
)

st.caption(
    f"{DATA_SOURCE_NAME} • "
    f"Multi-timeframe day-trading engine"
)

st.divider()


# ============================================================
# STATE
# ============================================================

STATE_PATH = Path(
    "data/scalp_state.json"
)


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            data = json.loads(
                STATE_PATH.read_text(
                    encoding="utf-8"
                )
            )

            if isinstance(data, dict):
                return data

        except Exception:
            log.exception(
                "Could not load worker state"
            )

    return {
        "status": "idle",
        "cycle_count": 0,
        "signals": [],
        "warnings": [],
        "scanned": [],
        "daily_trade_counts": {},
    }


# ============================================================
# DATA HELPERS
# ============================================================

def _normalize_df(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    if isinstance(
        df.columns,
        pd.MultiIndex,
    ):
        df.columns = [
            c[0]
            if isinstance(c, tuple)
            else c
            for c in df.columns
        ]

    required = [
        "Open",
        "High",
        "Low",
        "Close",
    ]

    if any(
        column not in df.columns
        for column in required
    ):
        return pd.DataFrame()

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    for column in [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
        ]
    )

    df = df[
        ~df.index.duplicated(
            keep="last"
        )
    ]

    df = df.sort_index()

    return df


def _atr(
    df: pd.DataFrame,
    length: int = ATR_LENGTH,
) -> float:

    if df.empty or len(df) < 2:
        return 0.0

    previous_close = df["Close"].shift(1)

    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (
                df["High"]
                - previous_close
            ).abs(),
            (
                df["Low"]
                - previous_close
            ).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(
        alpha=1 / length,
        adjust=False,
        min_periods=length,
    ).mean()

    value = atr.iloc[-1]

    return (
        0.0
        if pd.isna(value)
        else float(value)
    )


def _safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


# ============================================================
# EMPTY FIGURE
# ============================================================

def _empty(
    message: str,
) -> go.Figure:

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


# ============================================================
# BASE CANDLE CHART
# ============================================================

def _candles(
    df: pd.DataFrame,
    title: str,
) -> go.Figure:

    if df.empty:
        return _empty(
            "No market data available"
        )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[
            0.82,
            0.18,
        ],
        vertical_spacing=0.025,
    )

    x = pd.to_datetime(
        df.index
    )

    fig.add_trace(
        go.Candlestick(
            x=x,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing=dict(
                line=dict(width=1)
            ),
            decreasing=dict(
                line=dict(width=1)
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    volume_colors = [
        "#26a69a"
        if close >= open_
        else "#ef5350"
        for open_, close
        in zip(
            df["Open"],
            df["Close"],
        )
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
        title=dict(
            text=f"<b>{title}</b>",
            x=0.01,
            font=dict(size=15),
        ),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        xaxis_rangeslider_visible=False,
        margin=dict(
            l=10,
            r=80,
            t=50,
            b=10,
        ),
        hovermode="x unified",
        dragmode="pan",
    )

    fig.update_xaxes(
        gridcolor="#1f2530",
        zeroline=False,
        rangeslider_visible=False,
    )

    fig.update_yaxes(
        gridcolor="#1f2530",
        zeroline=False,
        side="right",
    )

    return fig


# ============================================================
# DRAWING HELPERS
# ============================================================

def _rgba(
    hex_color: str,
    opacity: float,
) -> str:

    color = hex_color.replace(
        "#",
        "",
    )

    if len(color) != 6:
        return (
            f"rgba(128,128,128,{opacity})"
        )

    r = int(
        color[0:2],
        16,
    )

    g = int(
        color[2:4],
        16,
    )

    b = int(
        color[4:6],
        16,
    )

    return (
        f"rgba({r},{g},{b},{opacity})"
    )


def _add_zone_box(
    fig,
    low,
    high,
    label,
    color,
    opacity=0.15,
):

    low = float(low)
    high = float(high)

    if low > high:
        low, high = high, low

    fig.add_hrect(
        y0=low,
        y1=high,
        fillcolor=_rgba(
            color,
            opacity,
        ),
        line=dict(
            color=_rgba(
                color,
                0.9,
            ),
            width=1.5,
        ),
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
        font=dict(
            size=10,
            color=color,
        ),
        bgcolor="rgba(0,0,0,0.65)",
        borderpad=3,
        row=1,
        col=1,
    )


def _add_hline(
    fig,
    y,
    label,
    color,
    dash="dash",
    width=2,
):

    if y is None:
        return

    y = float(y)

    fig.add_hline(
        y=y,
        line=dict(
            color=color,
            width=width,
            dash=dash,
        ),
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
        font=dict(
            size=10,
            color=color,
        ),
        bgcolor="rgba(0,0,0,0.65)",
        borderpad=3,
        row=1,
        col=1,
    )


def _add_trade_levels(
    fig,
    entry,
    sl,
    tp,
):

    _add_hline(
        fig,
        entry,
        "ENTRY",
        "#facc15",
        "solid",
        2,
    )

    _add_hline(
        fig,
        sl,
        "SL",
        "#ef5350",
        "dash",
        2,
    )

    _add_hline(
        fig,
        tp,
        "TP",
        "#26a69a",
        "dash",
        2,
    )


# ============================================================
# SWING MARKERS
# ============================================================

def _add_swing_markers(
    fig,
    df,
    strength=5,
):

    if df.empty:
        return

    try:
        highs, lows = _find_pivots(
            df,
            strength,
        )
    except Exception:
        return

    if highs:

        x_values = []
        y_values = []

        for index, price in highs:

            if (
                0 <= index < len(df)
            ):
                x_values.append(
                    df.index[index]
                )
                y_values.append(
                    price
                )

        if x_values:

            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="markers",
                    marker=dict(
                        symbol="triangle-down",
                        size=8,
                    ),
                    name="Swing High",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

    if lows:

        x_values = []
        y_values = []

        for index, price in lows:

            if (
                0 <= index < len(df)
            ):
                x_values.append(
                    df.index[index]
                )
                y_values.append(
                    price
                )

        if x_values:

            fig.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="markers",
                    marker=dict(
                        symbol="triangle-up",
                        size=8,
                    ),
                    name="Swing Low",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )


# ============================================================
# ACTIVE 5M SETUP
# ============================================================

def _get_active_setup(
    df: pd.DataFrame,
):

    if df.empty:
        return None

    try:
        return find_active_5m_setup(
            df
        )
    except Exception:
        log.exception(
            "find_active_5m_setup failed"
        )

    return None


# ============================================================
# DRAW 5M OB / FVG
# ============================================================

def _draw_5m_setup(
    fig,
    setup,
):

    if not setup:
        return

    direction = int(
        setup.get(
            "direction",
            0,
        )
    )

    # --------------------------------------------------------
    # OB
    # --------------------------------------------------------

    ob_low = _safe_float(
        setup.get("ob_low")
    )

    ob_high = _safe_float(
        setup.get("ob_high")
    )

    if (
        ob_low is not None
        and ob_high is not None
    ):

        active = setup.get(
            "ob_active",
            True,
        )

        if active:

            _add_zone_box(
                fig,
                ob_low,
                ob_high,
                (
                    "5M BULL OB"
                    if direction == 1
                    else "5M BEAR OB"
                ),
                (
                    "#26a69a"
                    if direction == 1
                    else "#ef5350"
                ),
                0.16,
            )

    # --------------------------------------------------------
    # FVG
    # --------------------------------------------------------

    fvg_low = _safe_float(
        setup.get("fvg_low")
    )

    fvg_high = _safe_float(
        setup.get("fvg_high")
    )

    if (
        fvg_low is not None
        and fvg_high is not None
    ):

        active = setup.get(
            "fvg_active",
            True,
        )

        if active:

            _add_zone_box(
                fig,
                fvg_low,
                fvg_high,
                (
                    "5M BULL FVG"
                    if direction == 1
                    else "5M BEAR FVG"
                ),
                (
                    "#60a5fa"
                    if direction == 1
                    else "#f59e0b"
                ),
                0.12,
            )

    # --------------------------------------------------------
    # BOS
    # --------------------------------------------------------

    bos = _safe_float(
        setup.get("bos_level")
    )

    if bos is not None:

        _add_hline(
            fig,
            bos,
            "5M BOS",
            "#a78bfa",
            "dot",
            1,
        )


# ============================================================
# 4H AREA
# ============================================================

def _draw_4h_area(
    fig,
    area,
):

    if not area:
        return

    low = _safe_float(
        area.get("low")
        if isinstance(area, dict)
        else getattr(
            area,
            "low",
            None,
        )
    )

    high = _safe_float(
        area.get("high")
        if isinstance(area, dict)
        else getattr(
            area,
            "high",
            None,
        )
    )

    if (
        low is None
        or high is None
    ):
        return

    _add_zone_box(
        fig,
        low,
        high,
        "4H AOI",
        "#a78bfa",
        0.12,
    )


# ============================================================
# 1H PREMIUM / DISCOUNT
# ============================================================

def _draw_pd(
    fig,
    pd_zone,
):

    if not pd_zone:
        return

    low = _safe_float(
        pd_zone.get("low")
        if isinstance(pd_zone, dict)
        else getattr(
            pd_zone,
            "low",
            None,
        )
    )

    high = _safe_float(
        pd_zone.get("high")
        if isinstance(pd_zone, dict)
        else getattr(
            pd_zone,
            "high",
            None,
        )
    )

    if (
        low is None
        or high is None
    ):
        return

    midpoint = (
        low + high
    ) / 2.0

    _add_zone_box(
        fig,
        low,
        midpoint,
        "DISCOUNT",
        "#26a69a",
        0.06,
    )

    _add_zone_box(
        fig,
        midpoint,
        high,
        "PREMIUM",
        "#ef5350",
        0.06,
    )

    _add_hline(
        fig,
        midpoint,
        "50%",
        "#facc15",
        "dot",
        1,
    )


# ============================================================
# 15M VALID LIQUIDITY
# ============================================================

def _draw_sweeps(
    fig,
    sweeps,
):

    if not sweeps:
        return

    for sweep in sweeps:

        if isinstance(
            sweep,
            dict,
        ):
            price = _safe_float(
                sweep.get(
                    "price"
                )
            )

            direction = int(
                sweep.get(
                    "direction",
                    0,
                )
            )

            label = sweep.get(
                "label",
                "LIQUIDITY",
            )

        else:
            price = _safe_float(
                getattr(
                    sweep,
                    "price",
                    None,
                )
            )

            direction = int(
                getattr(
                    sweep,
                    "direction",
                    0,
                )
            )

            label = getattr(
                sweep,
                "label",
                "LIQUIDITY",
            )

        if price is None:
            continue

        color = (
            "#26a69a"
            if direction == 1
            else "#ef5350"
        )

        _add_hline(
            fig,
            price,
            f"15M {label}",
            color,
            "dot",
            1,
        )


# ============================================================
# BUILD FULL MTF CHART
# ============================================================

def build_chart(
    frames: dict,
    symbol: str,
):

    df4h = _normalize_df(
        frames.get("4H")
    )

    df1h = _normalize_df(
        frames.get("1H")
    )

    df15 = _normalize_df(
        frames.get("15M")
    )

    df5 = _normalize_df(
        frames.get("5M")
    )

    if df5.empty:
        return _empty(
            "5M market data unavailable"
        )

    bars = int(
        st.session_state.chart_bars
    )

    chart_df = df5.tail(
        bars
    )

    fig = _candles(
        chart_df,
        f"{symbol} — 5M Execution Chart",
    )

    # --------------------------------------------------------
    # 4H AOI
    # --------------------------------------------------------

    if not df4h.empty:

        try:
            area = detect_4h_area(
                df4h
            )

            _draw_4h_area(
                fig,
                area,
            )

        except Exception:
            log.exception(
                "4H area drawing failed"
            )

    # --------------------------------------------------------
    # 1H P/D
    # --------------------------------------------------------

    if not df1h.empty:

        try:
            pd_zone = (
                detect_premium_discount(
                    df1h
                )
            )

            _draw_pd(
                fig,
                pd_zone,
            )

        except Exception:
            log.exception(
                "Premium/discount drawing failed"
            )

    # --------------------------------------------------------
    # 15M liquidity sweeps
    # --------------------------------------------------------

    if not df15.empty:

        try:
            sweeps = detect_valid_sweeps(
                df15,
                df4h,
                df1h,
            )

            _draw_sweeps(
                fig,
                sweeps,
            )

        except Exception:
            log.exception(
                "15M sweep drawing failed"
            )

    # --------------------------------------------------------
    # 5M OB/FVG/BOS
    # --------------------------------------------------------

    try:

        setup = _get_active_setup(
            df5
        )

        _draw_5m_setup(
            fig,
            setup,
        )

    except Exception:
        log.exception(
            "5M setup drawing failed"
        )

    return fig


# ============================================================
# MARKET ANALYSIS
# ============================================================

def analyze_symbol(
    symbol: str,
):

    if not STRATEGY_OK:
        return None, None

    frames = fetch_all_timeframes(
        symbol,
        closed_only=True,
    )

    missing = [
        tf
        for tf, df in frames.items()
        if df is None
        or df.empty
    ]

    if missing:
        return frames, (
            f"Missing timeframe data: "
            f"{', '.join(missing)}"
        )

    try:

        from strategy import analyze_market

        analysis = analyze_market(
            symbol,
            frames,
        )

        return frames, analysis

    except Exception as exc:

        log.exception(
            "Market analysis failed"
        )

        return frames, (
            f"Analysis error: {exc}"
        )


# ============================================================
# ACCOUNT PANEL
# ============================================================

def render_account():

    st.subheader("Virtual Account")

    if not BROKER_OK:
        st.warning(
            "Broker module unavailable."
        )
        return

    username = (
        st.session_state.username
    )

    try:

        with account_lock(username):
            account = load_account(
                username
            )

        positions = getattr(
            account,
            "positions",
            [],
        )

        balance = float(
            getattr(
                account,
                "balance",
                0.0,
            )
        )

        equity = float(
            getattr(
                account,
                "equity",
                balance,
            )
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Balance",
            f"${balance:,.2f}",
        )

        c2.metric(
            "Equity",
            f"${equity:,.2f}",
        )

        c3.metric(
            "Open positions",
            len(positions),
        )

        if positions:

            rows = []

            for position in positions:

                if isinstance(
                    position,
                    dict,
                ):
                    rows.append(position)
                else:
                    rows.append(
                        getattr(
                            position,
                            "__dict__",
                            {},
                        )
                    )

            if rows:
                st.dataframe(
                    pd.DataFrame(rows),
                    use_container_width=True,
                    hide_index=True,
                )

    except Exception as exc:

        st.error(
            f"Account error: {exc}"
        )


# ============================================================
# DASHBOARD
# ============================================================

def render_dashboard():

    state = _load_state()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Worker",
        str(
            state.get(
                "status",
                "idle",
            )
        ).upper(),
    )

    c2.metric(
        "Cycles",
        int(
            state.get(
                "cycle_count",
                0,
            )
        ),
    )

    c3.metric(
        "Signals",
        len(
            state.get(
                "signals",
                [],
            )
        ),
    )

    c4.metric(
        "Warnings",
        len(
            state.get(
                "warnings",
                [],
            )
        ),
    )

    st.caption(
        "Last scan: "
        + str(
            state.get(
                "last_scan_utc",
                "never",
            )
        )
    )

    st.divider()

    render_account()

    st.divider()

    st.subheader(
        f"{st.session_state.symbol} market"
    )

    try:

        frames = fetch_all_timeframes(
            st.session_state.symbol,
            closed_only=True,
        )

        if (
            "5M" not in frames
            or frames["5M"].empty
        ):
            st.error(
                "No 5M market data."
            )
            return

        df5 = _normalize_df(
            frames["5M"]
        )

        current_price = float(
            df5["Close"].iloc[-1]
        )

        atr = _atr(df5)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Current price",
            f"{current_price:.5f}",
        )

        c2.metric(
            "5M ATR",
            f"{atr:.5f}",
        )

        c3.metric(
            "5M candles",
            len(df5),
        )

        fig = build_chart(
            frames,
            st.session_state.symbol,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "scrollZoom": True,
                "displaylogo": False,
            },
        )

    except Exception as exc:

        st.error(
            f"Dashboard market error: {exc}"
        )


# ============================================================
# CHART PAGE
# ============================================================

def render_chart_page():

    c1, c2 = st.columns(
        [3, 1]
    )

    with c1:

        st.subheader(
            f"{st.session_state.symbol} — "
            "MTF execution chart"
        )

    with c2:

        st.session_state.chart_bars = st.selectbox(
            "5M candles",
            [300, 500, 1000, 2000, 5000],
            index=1,
        )

    try:

        frames = fetch_all_timeframes(
            st.session_state.symbol,
            closed_only=True,
        )

        fig = build_chart(
            frames,
            st.session_state.symbol,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={
                "scrollZoom": True,
                "displaylogo": False,
            },
        )

        st.divider()

        # ----------------------------------------------------
        # MTF status
        # ----------------------------------------------------

        st.subheader(
            "Multi-timeframe structure"
        )

        cols = st.columns(4)

        for column, timeframe in zip(
            cols,
            [
                "4H",
                "1H",
                "15M",
                "5M",
            ],
        ):

            df = frames.get(
                timeframe,
                pd.DataFrame(),
            )

            column.metric(
                timeframe,
                (
                    "READY"
                    if not df.empty
                    else "MISSING"
                ),
            )

    except Exception as exc:

        st.error(
            f"Chart error: {exc}"
        )


# ============================================================
# SIGNALS PAGE
# ============================================================

def render_signals():

    state = _load_state()

    signals = list(
        state.get(
            "signals",
            [],
        )
    )

    st.subheader(
        "Strategy signals"
    )

    if not signals:

        st.info(
            "No signals recorded yet."
        )
        return

    rows = []

    for signal in reversed(
        signals
    ):

        rows.append(
            {
                "Time": signal.get(
                    "bar_time",
                    "",
                ),
                "Symbol": signal.get(
                    "symbol",
                    "",
                ),
                "Direction": signal.get(
                    "direction",
                    "",
                ),
                "Entry": signal.get(
                    "entry",
                    "",
                ),
                "SL": signal.get(
                    "sl",
                    "",
                ),
                "TP": signal.get(
                    "tp",
                    "",
                ),
                "RR": signal.get(
                    "rr",
                    "",
                ),
                "Bias": signal.get(
                    "htf_bias",
                    "",
                ),
                "Location": signal.get(
                    "location",
                    "",
                ),
                "Sweep": signal.get(
                    "sweep",
                    "",
                ),
                "Execution": signal.get(
                    "execution_status",
                    "",
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# BACKTEST PAGE
# ============================================================

def render_backtest():

    st.subheader(
        "Backtest"
    )

    if not BACKTEST_OK:

        st.warning(
            "backtest.py is not available."
        )
        return

    st.info(
        "Backtest execution uses the "
        "strategy implementation in backtest.py."
    )

    symbol = st.selectbox(
        "Backtest market",
        symbol_options,
        key="backtest_symbol",
    )

    if st.button(
        "Run backtest",
        type="primary",
    ):

        try:

            with st.spinner(
                "Running backtest..."
            ):

                result = run_backtest(
                    symbol
                )

            if isinstance(
                result,
                pd.DataFrame,
            ):

                st.dataframe(
                    result,
                    use_container_width=True,
                    hide_index=True,
                )

            elif isinstance(
                result,
                dict,
            ):

                st.json(result)

            else:

                st.write(result)

        except TypeError:

            st.error(
                "Your backtest.py uses a "
                "different run_backtest() "
                "signature. The live trading "
                "engine is unaffected."
            )

        except Exception as exc:

            log.exception(
                "Backtest failed"
            )

            st.error(
                f"Backtest failed: {exc}"
            )


# ============================================================
# SETTINGS
# ============================================================

def render_settings():

    st.subheader(
        "System settings"
    )

    st.write(
        {
            "Application": APP_NAME,
            "Data provider": DATA_SOURCE_NAME,
            "Gold": GOLD_SYMBOL,
            "Session UTC": (
                f"{SESSION_START_UTC}:00–"
                f"{SESSION_END_UTC}:00"
            ),
            "RR target": RR_TARGET,
            "Default risk %": DEFAULT_RISK_PCT,
            "Max trades/day": MAX_TRADES_PER_DAY,
            "Sweep strength": SWEEP_PIVOT_STRENGTH,
            "Strategy status": (
                "READY"
                if STRATEGY_OK
                else "ERROR"
            ),
            "Broker status": (
                "READY"
                if BROKER_OK
                else "ERROR"
            ),
            "Worker import": (
                "READY"
                if WORKER_OK
                else "ERROR"
            ),
        }
    )

    st.divider()

    st.subheader(
        "Railway environment"
    )

    st.caption(
        "Required server-side variables:"
    )

    st.code(
        "TWELVE_DATA_API_KEY\n"
        "SUPABASE_URL\n"
        "SUPABASE_SERVICE_KEY",
        language="text",
    )

    st.warning(
        "Never place API keys or Supabase "
        "service keys directly in this file."
    )


# ============================================================
# AUTO REFRESH
# ============================================================

def _auto_refresh():

    try:
        st.fragment(
            run_every="60s"
        )
    except Exception:
        pass


# ============================================================
# ROUTER
# ============================================================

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


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    f"{APP_NAME} • "
    f"{DATA_SOURCE_NAME} • "
    f"4H → 1H → 15M → 5M • "
    f"Closed candles only"
    )
