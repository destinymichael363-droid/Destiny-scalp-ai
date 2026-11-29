"""
app.py — DESTINY SCALP Streamlit UI.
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
    DEFAULT_RISK_PCT,
    RR_TARGET,
    SESSION_END_UTC,
    SESSION_START_UTC,
    SWEEP_PIVOT_STRENGTH,
    SWEEP_ZONE_ATR_BUFFER,
    ATR_LENGTH,
    WATCHLIST,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("scalp_app")


# ============================================================
# IMPORTS
# ============================================================

try:
    from broker import load_account, account_lock, save_account
    BROKER_OK = True
except Exception:
    BROKER_OK = False

try:
    import worker as worker_module
    WORKER_OK = True
except Exception:
    WORKER_OK = False

try:
    from data_loader import fetch_ohlcv, fetch_all_timeframes
    from strategy import (
        detect_4h_area,
        detect_1h_bias,
        detect_premium_discount,
        detect_valid_sweeps,
        detect_5m_setup,
        _find_pivots,
    )
    STRATEGY_OK = True
except Exception as exc:
    log.exception("strategy import failed")
    STRATEGY_OK = False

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
    "chart_bars": 1000,
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ============================================================
# SIDEBAR
# ============================================================

PAGES = ["Dashboard", "Chart", "Signals", "Backtest", "Settings"]

current = st.session_state.page
if current not in PAGES:
    current = "Dashboard"

st.sidebar.title(f"⚡ {APP_NAME}")
st.sidebar.caption("4H → 1H → 15M → 5M Cascade")
st.sidebar.divider()

st.session_state.page = st.sidebar.radio(
    "Navigation",
    PAGES,
    index=PAGES.index(current),
)

st.sidebar.divider()

username = st.sidebar.text_input(
    "Account username",
    value=st.session_state.username,
)

st.session_state.username = username.strip() or "default"

st.sidebar.caption(
    f"Logged in as: **{st.session_state.username}**"
)

st.sidebar.divider()

st.sidebar.caption(
    f"Session: {SESSION_START_UTC}:00–{SESSION_END_UTC}:00 UTC\n\n"
    f"RR target: 1:{RR_TARGET}"
)

current_page = st.session_state.page

st.title(f"⚡ {APP_NAME} — {current_page}")
st.caption("Multi-timeframe day-trading AI")
st.divider()


# ============================================================
# STATE
# ============================================================

STATE_PATH = Path("data/scalp_state.json")


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(
                STATE_PATH.read_text(encoding="utf-8")
            )
        except Exception:
            pass

    return {
        "status": "idle",
        "cycle_count": 0,
        "signals": [],
        "warnings": [],
        "scanned": [],
    }


# ============================================================
# DATA HELPERS
# ============================================================

def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make sure OHLCV is numeric, sorted, unique and timezone-safe.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            c[0] if isinstance(c, tuple) else c
            for c in df.columns
        ]

    required = ["Open", "High", "Low", "Close"]

    for col in required:
        if col not in df.columns:
            return pd.DataFrame()

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    df = df.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    return df


def _atr(df: pd.DataFrame, length: int = 14) -> float:
    if df.empty or len(df) < 2:
        return 0.0

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(
        alpha=1 / length,
        adjust=False,
        min_periods=length,
    ).mean()

    value = atr.iloc[-1]

    if pd.isna(value):
        return 0.0

    return float(value)


# ============================================================
# FIGURE
# ============================================================

def _empty(msg: str) -> go.Figure:
    fig = go.Figure()

    fig.update_layout(
        template="plotly_dark",
        height=700,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        annotations=[
            dict(
                text=msg,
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


def _candles(
    df: pd.DataFrame,
    title: str,
) -> go.Figure:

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
            increasing=dict(
                line=dict(width=1),
            ),
            decreasing=dict(
                line=dict(width=1),
            ),
            name="Price",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    volume_colors = [
        "#26a69a" if c >= o else "#ef5350"
        for o, c in zip(
            df["Open"],
            df["Close"],
        )
    ]

    fig.add_trace(
        go.Bar(
            x=x,
            y=df["Volume"],
            marker_color=volume_colors,
            marker_line_width=0,
            opacity=0.45,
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
            r=70,
            t=45,
            b=10,
        ),
        hovermode="x unified",
        dragmode="pan",
        showlegend=True,
        legend=dict(
            orientation="h",
            y=1.02,
            x=0,
        ),
    )

    fig.update_xaxes(
        gridcolor="#1f2530",
        zeroline=False,
        linecolor="#1f2530",
        rangeslider_visible=False,
    )

    fig.update_yaxes(
        gridcolor="#1f2530",
        zeroline=False,
        linecolor="#1f2530",
        side="right",
    )

    return fig


# ============================================================
# DRAWING HELPERS
# ============================================================

def _rgba(hex_color: str, opacity: float) -> str:
    color = hex_color.replace("#", "")

    if len(color) != 6:
        return f"rgba(128,128,128,{opacity})"

    r = int(color[0:2], 16)
    g = int(color[2:4], 16)
    b = int(color[4:6], 16)

    return f"rgba({r},{g},{b},{opacity})"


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
        fillcolor=_rgba(color, opacity),
        line=dict(
            color=_rgba(color, 0.9),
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
            color=_rgba(color, 1),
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
        h_idx = [i for i, _ in highs]
        h_px = [p for _, p in highs]

        valid = [
            i for i in h_idx
            if 0 <= i < len(df)
        ]

        if valid:
            h_px2 = [
                h_px[n]
                for n, i in enumerate(h_idx)
                if i in valid
            ]

            fig.add_trace(
                go.Scatter(
                    x=[df.index[i] for i in valid],
                    y=h_px2,
                    mode="markers",
                    marker=dict(
                        symbol="cross-open",
                        size=8,
                        line=dict(width=2),
                    ),
                    name="Swing High",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )

    if lows:
        l_idx = [i for i, _ in lows]
        l_px = [p for _, p in lows]

        valid = [
            i for i in l_idx
            if 0 <= i < len(df)
        ]

        if valid:
            l_px2 = [
                l_px[n]
                for n, i in enumerate(l_idx)
                if i in valid
            ]

            fig.add_trace(
                go.Scatter(
                    x=[df.index[i] for i in valid],
                    y=l_px2,
                    mode="markers",
                    marker=dict(
                        symbol="cross-open",
                        size=8,
                        line=dict(width=2),
                    ),
                    name="Swing Low",
                    showlegend=False,
                ),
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
# 5M ACTIVE OB/FVG ENGINE FOR CHART
# ============================================================

def _zone_invalidated(
    df: pd.DataFrame,
    start_i: int,
    low: float,
    high: float,
    direction: int,
) -> bool:
    """
    A bullish zone disappears after a CLOSED candle
    closes below its lower boundary.

    A bearish zone disappears after a CLOSED candle
    closes above its upper boundary.
    """

    if start_i >= len(df) - 1:
        return False

    future = df.iloc[start_i + 1 :]

    if future.empty:
        return False

    if direction == 1:
        return bool(
            (future["Close"] < low).any()
        )

    return bool(
        (future["Close"] > high).any()
    )


def _find_active_5m_zones(
    df: pd.DataFrame,
    scan_bars: int = 500,
):
    """
    Replays recent 5M bars through the existing strategy
    and keeps the latest OB/FVG zones that have not been
    invalidated by a confirmed closing price.

    This does not alter the trading strategy itself.
    It only gives the chart persistent zones.
    """

    if df.empty or len(df) < 30:
        return None

    start = max(
        25,
        len(df) - scan_bars,
    )

    latest = None

    # Replay only the recent section.
    for i in range(start, len(df)):
        prefix = df.iloc[: i + 1]

        try:
            setup = detect_5m_setup(prefix)
        except Exception:
            continue

        if not setup:
            continue

        try:
            direction = int(setup["direction"])

            ob_low = float(setup["ob_low"])
            ob_high = float(setup["ob_high"])

            fvg_low = float(setup["fvg_low"])
            fvg_high = float(setup["fvg_high"])

            bos_level = float(setup["bos_level"])
        except Exception:
            continue

        latest = {
            "direction": direction,
            "ob_low": min(ob_low, ob_high),
            "ob_high": max(ob_low, ob_high),
            "fvg_low": min(fvg_low, fvg_high),
            "fvg_high": max(fvg_low, fvg_high),
            "bos_level": bos_level,
            "created_index": i,
        }

    if latest is None:
        return None

    created = latest["created_index"]

    # Remove the setup if its zones were invalidated
    # by a later CLOSED candle.
    ob_invalid = _zone_invalidated(
        df,
        created,
        latest["ob_low"],
        latest["ob_high"],
        latest["direction"],
    )

    fvg_invalid = _zone_invalidated(
        df,
        created,
        latest["fvg_low"],
        latest["fvg_high"],
        latest["direction"],
    )

    latest["ob_active"] = not ob_invalid
    latest["fvg_active"] = not fvg_invalid

    if not latest["ob_active"] and not latest["fvg_active"]:
        return None

    return latest


# ============================================================
# DASHBOARD
# ============================================================

def render_dashboard():
    state = _load_state()

    st.subheader("Scanner status")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Status",
        str(state.get("status", "idle")).upper(),
    )

    c2.metric(
        "Cycles",
        int(state.get("cycle_count", 0)),
    )

    c3.metric(
        "Last scan",
        str(state.get("last_scan_utc", "never")),
    )

    st.divider()

    st.subheader("Account")

    if not BROKER_OK:
        st.warning("Broker unavailable.")
    else:
        try:
            with account_lock(
                st.session_state.username
            ):
                acct = load_account(
                    st.session_state.username
                )

            c
