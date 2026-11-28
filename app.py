"""
app.py — DESTINY SCALP Streamlit UI.

Pages:
  Dashboard  — bias, positions, balance, Run Scan button
  Chart      — 4H/1H/15M/5M candlesticks with zone overlays
  Signals    — recent signals with execution status
  Backtest   — run backtest, see stats
  Settings   — read-only config view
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
    WATCHLIST,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("scalp_app")

# ============================================================
# IMPORTS (with graceful failure)
# ============================================================

try:
    from broker import load_account, account_lock
    BROKER_OK = True
except Exception as exc:
    log.exception("broker import failed")
    BROKER_OK = False
    st.error(f"broker import failed: {exc}")

try:
    import worker as worker_module
    WORKER_OK = True
except Exception as exc:
    log.exception("worker import failed")
    WORKER_OK = False
    st.error(f"worker import failed: {exc}")

try:
    from data_loader import fetch_ohlcv, fetch_all_timeframes
    from strategy import (
        detect_4h_area,
        detect_1h_bias,
        detect_premium_discount,
        detect_valid_sweeps,
        detect_5m_setup,
    )
    STRATEGY_OK = True
except Exception as exc:
    log.exception("strategy import failed")
    STRATEGY_OK = False
    st.error(f"strategy import failed: {exc}")

try:
    from backtest import run_backtest  # built later
    BACKTEST_OK = True
except Exception:
    BACKTEST_OK = False


# ============================================================
# PAGE CONFIG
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
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ============================================================
# SIDEBAR
# ============================================================

PAGES = ["Dashboard", "Chart", "Signals", "Backtest", "Settings"]

st.sidebar.title(f"⚡ {APP_NAME}")
st.sidebar.caption("1H → 15M → 5M Cascade")
st.sidebar.divider()

current = st.session_state.page
if current not in PAGES:
    current = "Dashboard"

st.session_state.page = st.sidebar.radio(
    "Navigation", PAGES, index=PAGES.index(current)
)

st.sidebar.divider()

username = st.sidebar.text_input(
    "Account username", value=st.session_state.username
)
st.session_state.username = username.strip() or "default"

st.sidebar.caption(f"Logged in as: **{st.session_state.username}**")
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
# STATE HELPERS
# ============================================================

STATE_PATH = Path("data/scalp_state.json")


def _load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"status": "idle", "cycle_count": 0, "signals": [], "warnings": [], "scanned": []}


# ============================================================
# DASHBOARD
# ============================================================

def render_dashboard() -> None:
    state = _load_state()

    st.subheader("Scanner status")

    c1, c2, c3 = st.columns(3)
    c1.metric("Status", str(state.get("status", "idle")).upper())
    c2.metric("Cycles", int(state.get("cycle_count", 0)))
    c3.metric("Last scan", str(state.get("last_scan_utc", "never")))

    st.divider()

    # ---- Account summary ----
    st.subheader("Account")
    if not BROKER_OK:
        st.warning("Broker unavailable.")
    else:
        try:
            with account_lock(st.session_state.username):
                acct = load_account(st.session_state.username)
            c1, c2, c3 = st.columns(3)
            c1.metric("Balance", f"${acct.balance:,.2f}")
            c2.metric("Open positions", len(acct.positions))
            c3.metric("Closed trades", len(acct.trade_history))

            if acct.positions:
                rows = [
                    {
                        "Symbol": p.symbol,
                        "Side": p.side,
                        "Entry": f"{p.entry_price:.5g}",
                        "SL": f"{p.stop_loss:.5g}",
                        "TP": f"{p.take_profit:.5g}",
                        "Units": f"{p.units:.4g}",
                        "Opened": p.opened_utc,
                    }
                    for p in acct.positions
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.info("No open positions.")
        except Exception as exc:
            st.error(f"Could not load account: {exc}")

    st.divider()

    # ---- Run scan ----
    st.subheader("Scan")
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("🔍 Run Scan Now", use_container_width=True):
            if not WORKER_OK:
                st.error("Worker module unavailable.")
            else:
                with st.spinner("Scanning markets..."):
                    try:
                        new_state = worker_module.scan_once()
                        st.success(
                            f"Scan complete: {len(new_state.get('signals', []))} signals, "
                            f"{len(new_state.get('warnings', []))} warnings"
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Scan failed: {exc}")
    with col2:
        st.caption("Runs one full cycle: fetch all pairs → strategy → execute → monitor TP/SL")

    st.divider()

    # ---- Last scan result ----
    st.subheader("Last scan result")
    scanned = state.get("scanned", [])
    if scanned:
        for s in scanned:
            st.text(s)
    else:
        st.info("No scans yet.")

    warnings = state.get("warnings", [])
    if warnings:
        st.subheader("Warnings")
        for w in warnings:
            st.warning(w)


# ============================================================
# CHART
# ============================================================

def _empty(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template="plotly_dark", height=500,
                      annotations=[dict(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)])
    return fig


def _candles(df: pd.DataFrame, title: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                       row_heights=[0.78, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing=dict(line=dict(color="#26a69a"), fillcolor="#26a69a"),
        decreasing=dict(line=dict(color="#ef5350"), fillcolor="#ef5350"),
        name="Price", showlegend=False,
    ), row=1, col=1)
    colors = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=colors,
                        showlegend=False, opacity=0.5), row=2, col=1)
    fig.update_layout(template="plotly_dark", height=700, title=title,
                     xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10))
    fig.update_xaxes(gridcolor="#1f2530")
    fig.update_yaxes(gridcolor="#1f2530")
    return fig


def _overlay_zones(fig, zones, color, label):
    for z in zones:
        fig.add_hrect(
            y0=z.low, y1=z.high,
            fillcolor=color, line_width=1,
            line_color=color.replace("0.1", "0.6"),
            annotation_text=label, annotation_position="right",
            row=1, col=1,
        )


def render_chart() -> None:
    st.subheader("Chart")

    if not STRATEGY_OK:
        st.error("Strategy module unavailable.")
        return

    symbol_names = [n for n, _ in WATCHLIST]
    c1, c2 = st.columns(2)
    with c1:
        display = st.selectbox("Symbol", symbol_names)
    with c2:
        tf = st.selectbox("Timeframe", ["4H", "1H", "15M", "5M"], index=1)

    symbol = dict(WATCHLIST)[display]

    with st.spinner(f"Loading {display} {tf}..."):
        try:
            df = fetch_ohlcv(symbol, tf)
        except Exception as exc:
            st.error(f"fetch failed: {exc}")
            return

    if df is None or df.empty:
        st.error(f"No data for {display} {tf}")
        return

    title = f"{display} — {tf} — {len(df)} bars — last {df['Close'].iloc[-1]:.5g}"
    fig = _candles(df, title)

    # Overlays
    if tf == "4H":
        try:
            zones = detect_4h_area(df)
            _overlay_zones(fig, zones, "rgba(156,39,176,0.10)", "4H zone")
        except Exception:
            pass
    elif tf == "1H":
        try:
            pd_range = detect_premium_discount(df)
            if pd_range:
                mid = pd_range["mid"]
                fig.add_hrect(y0=mid, y1=pd_range["high"], fillcolor="rgba(242,54,69,0.10)",
                             line_width=1, line_color="rgba(242,54,69,0.5)", row=1, col=1)
                fig.add_hrect(y0=pd_range["low"], y1=mid, fillcolor="rgba(8,153,129,0.10)",
                             line_width=1, line_color="rgba(8,153,129,0.5)", row=1, col=1)
                fig.add_hline(y=mid, line_dash="dot", line_color="white",
                             annotation_text="50%", row=1, col=1)
        except Exception:
            pass
    elif tf == "15M":
        try:
            frames = fetch_all_timeframes(symbol)
            if all(not f.empty for f in frames.values()):
                area = detect_4h_area(frames["4H"])
                pdr = detect_premium_discount(frames["1H"])
                sweeps = detect_valid_sweeps(df, area, pdr)
                for s in sweeps[-10:]:
                    fig.add_hline(y=s["level"], line_dash="dot",
                                 line_color="#F23645" if s["direction"] == -1 else "#089981",
                                 annotation_text=s["kind"].upper(), annotation_position="left",
                                 row=1, col=1)
# ============================================================
# CHART
# ============================================================

def _empty(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        height=600,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        annotations=[dict(
            text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False, font=dict(size=16, color="#d1d4dc"),
        )],
    )
    return fig


def _candles(df: pd.DataFrame, title: str) -> go.Figure:
    """Base candlestick + volume chart with thick, visible candles."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.78, 0.22],
        vertical_spacing=0.03,
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
            increasing=dict(
                line=dict(color="#26a69a", width=1.5),
                fillcolor="#26a69a",
            ),
            decreasing=dict(
                line=dict(color="#ef5350", width=1.5),
                fillcolor="#ef5350",
            ),
            name="Price",
            showlegend=False,
        ),
        row=1, col=1,
    )

    colors = [
        "#26a69a" if c >= o else "#ef5350"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index, y=df["Volume"],
            marker_color=colors,
            marker_line_width=0,
            showlegend=False, opacity=0.5,
        ),
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=750,
        title=dict(text=f"<b>{title}</b>", font=dict(size=15, color="#d1d4dc"), x=0.01),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="x unified",
        dragmode="pan",
    )

    fig.update_xaxes(gridcolor="#1f2530", zeroline=False, linecolor="#1f2530",
                    tickfont=dict(color="#d1d4dc"))
    fig.update_yaxes(gridcolor="#1f2530", zeroline=False, linecolor="#1f2530",
                    tickfont=dict(color="#d1d4dc"), side="right")

    return fig


def _add_zone_box(fig, low, high, label, color, opacity=0.15):
    """
    Draw a visible zone box with a label on the right.

    color: hex string like "#9C27B0"
    """
    # Convert hex to rgba for fillcolor
    r = int(color[1:3], 16)
    g = int(color[3:5], 16)
    b = int(color[5:7], 16)
    fill = f"rgba({r},{g},{b},{opacity})"
    border = f"rgba({r},{g},{b},0.9)"

    fig.add_hrect(
        y0=low, y1=high,
        fillcolor=fill,
        line=dict(color=border, width=2),
        layer="below",
        row=1, col=1,
    )
    # Label on the right edge, vertically centered in the zone
    fig.add_annotation(
        x=1.0, y=(low + high) / 2.0,
        xref="paper", yref="y",
        text=label,
        showarrow=False,
        xanchor="left", yanchor="middle",
        font=dict(size=10, color=border),
        bgcolor="rgba(0,0,0,0.7)",
        borderpad=3,
        row=1, col=1,
    )


def _add_hline(fig, y, label, color, dash="dash", width=2):
    """Horizontal line with a label on the right edge."""
    fig.add_hline(
        y=y,
        line=dict(color=color, width=width, dash=dash),
        layer="above",
        row=1, col=1,
    )
    fig.add_annotation(
        x=1.0, y=y,
        xref="paper", yref="y",
        text=f"{label} {y:.5g}",
        showarrow=False,
        xanchor="left", yanchor="middle",
        font=dict(size=10, color=color),
        bgcolor="rgba(0,0,0,0.7)",
        borderpad=3,
        row=1, col=1,
    )


def _add_swing_markers(fig, df, strength=5, color_up="#26a69a", color_down="#ef5350"):
    """Mark confirmed swing highs (▼) and lows (▲) with small circles."""
    from strategy import _find_pivots
    highs, lows = _find_pivots(df, strength)
    if not highs and not lows:
        return

    if highs:
        h_idx = [i for i, _ in highs]
        h_px = [p for _, p in highs]
        h_ts = [df.index[i] for i in h_idx]
        fig.add_trace(
            go.Scatter(
                x=h_ts, y=h_px,
                mode="markers",
                marker=dict(symbol="circle-open", size=10,
                           color=color_down, line=dict(width=2)),
                name="Swing High", showlegend=False,
                hovertemplate="Swing High %{y:.5g}<extra></extra>",
            ),
            row=1, col=1,
        )

    if lows:
        l_idx = [i for i, _ in lows]
        l_px = [p for _, p in lows]
        l_ts = [df.index[i] for i in l_idx]
        fig.add_trace(
            go.Scatter(
                x=l_ts, y=l_px,
                mode="markers",
                marker=dict(symbol="circle-open", size=10,
                           color=color_up, line=dict(width=2)),
                name="Swing Low", showlegend=False,
                hovertemplate="Swing Low %{y:.5g}<extra></extra>",
            ),
            row=1, col=1,
        )


def _add_trade_levels(fig, entry, sl, tp, direction):
    """Draw entry/SL/TP lines for an active trade."""
    _add_hline(fig, entry, "Entry", "#facc15", dash="solid", width=2)
    _add_hline(fig, sl, "SL", "#ef5350", dash="dash", width=2)
    _add_hline(fig, tp, "TP", "#26a69a", dash="dash", width=2)


def render_chart() -> None:
    st.subheader("Chart")

    if not STRATEGY_OK:
        st.error("Strategy module unavailable.")
        return

    symbol_names = [n for n, _ in WATCHLIST]
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        display = st.selectbox("Symbol", symbol_names)
    with c2:
        tf = st.selectbox("Timeframe", ["4H", "1H", "15M", "5M"], index=1)
    with c3:
        show_trade = st.checkbox("Show active trade", value=True)

    symbol = dict(WATCHLIST)[display]

    with st.spinner(f"Loading {display} {tf}..."):
        try:
            df = fetch_ohlcv(symbol, tf)
        except Exception as exc:
            st.error(f"fetch failed: {exc}")
            return

    if df is None or df.empty:
        st.error(f"No data for {display} {tf}")
        return

    # Keep last 300 bars for clarity
    df_plot = df.tail(300) if len(df) > 300 else df

    title = f"{display} — {tf} — {len(df)} bars — last {df['Close'].iloc[-1]:.5g}"
    fig = _candles(df_plot, title)

    # ---- Overlays ----
    if tf == "4H":
        # 4H major areas
        try:
            zones = detect_4h_area(df)
            for z in zones:
                label = "4H Major High" if z.kind == "4h_high" else "4H Major Low"
                _add_zone_box(fig, z.low, z.high, label, "#9C27B0", opacity=0.15)
        except Exception:
            pass
        # Mark swings
        try:
            _add_swing_markers(fig, df_plot, strength=5)
        except Exception:
            pass

    elif tf == "1H":
        # Premium/discount boxes
        try:
            pd_range = detect_premium_discount(df)
            if pd_range:
                mid = pd_range["mid"]
                _add_zone_box(fig, mid, pd_range["high"], "PREMIUM", "#F23645", opacity=0.12)
                _add_zone_box(fig, pd_range["low"], mid, "DISCOUNT", "#089981", opacity=0.12)
                _add_hline(fig, mid, "50%", "#ffffff", dash="dot", width=1)
        except Exception:
            pass
        # Mark swings
        try:
            _add_swing_markers(fig, df_plot, strength=5)
        except Exception:
            pass

    elif tf == "15M":
        # Liquidity sweep markers
        try:
            frames = fetch_all_timeframes(symbol)
            if all(not f.empty for f in frames.values()):
                area = detect_4h_area(frames["4H"])
                pdr = detect_premium_discount(frames["1H"])
                sweeps = detect_valid_sweeps(df, area, pdr)
                for s in sweeps[-15:]:
                    color = "#F23645" if s["direction"] == -1 else "#089981"
                    label = "SSL Swept" if s["direction"] == -1 else "BSL Swept"
                    _add_hline(fig, s["level"], label, color, dash="dot", width=1)
        except Exception:
            pass
        # Mark swings with sweep pivot strength
        try:
            _add_swing_markers(fig, df_plot, strength=SWEEP_PIVOT_STRENGTH)
        except Exception:
            pass

    elif tf == "5M":
        # OB + FVG boxes
        try:
            setup = detect_5m_setup(df)
            if setup:
                ob_color = "#089981" if setup["direction"] == 1 else "#F23645"
                _add_zone_box(fig, setup["ob_low"], setup["ob_high"], "5M OB", ob_color, opacity=0.20)
                _add_zone_box(fig, setup["fvg_low"], setup["fvg_high"], "5M FVG", "#00BCD4", opacity=0.20)
                # BOS level line
                _add_hline(fig, setup["bos_level"], "BOS", "#2196F3", dash="dash", width=1)
        except Exception:
            pass

    # ---- Active trade levels ----
    if show_trade and BROKER_OK:
        try:
            with account_lock(st.session_state.username):
                acct = load_account(st.session_state.username)
# ============================================================
# CHART
# ============================================================

def _empty(msg: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        height=600,
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        annotations=[dict(
            text=msg, x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False, font=dict(size=16, color="#d1d4dc"),
        )],
    )
    return fig


def _candles(df: pd.DataFrame, title: str) -> go.Figure:
    """Base candlestick + volume chart with thick, visible candles."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.78, 0.22],
        vertical_spacing=0.03,
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
            increasing=dict(
                line=dict(color="#26a69a", width=1.5),
                fillcolor="#26a69a",
            ),
            decreasing=dict(
                line=dict(color="#ef5350", width=1.5),
                fillcolor="#ef5350",
            ),
            name="Price",
            showlegend=False,
        ),
        row=1, col=1,
    )

    colors = [
        "#26a69a" if c >= o else "#ef5350"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index, y=df["Volume"],
            marker_color=colors,
            marker_line_width=0,
            showlegend=False, opacity=0.5,
        ),
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=750,
        title=dict(text=f"<b>{title}</b>", font=dict(size=15, color="#d1d4dc"), x=0.01),
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="x unified",
        dragmode="pan",
    )

    fig.update_xaxes(gridcolor="#1f2530", zeroline=False, linecolor="#1f2530",
                    tickfont=dict(color="#d1d4dc"))
    fig.update_yaxes(gridcolor="#1f2530", zeroline=False, linecolor="#1f2530",
                    tickfont=dict(color="#d1d4dc"), side="right")

    return fig


def _add_zone_box(fig, low, high, label, color, opacity=0.15):
    """
    Draw a visible zone box with a label on the right.

    color: hex string like "#9C27B0"
    """
    # Convert hex to rgba for fillcolor
    r = int(color[1:3], 16)
    g = int(color[3:5], 16)
    b = int(color[5:7], 16)
    fill = f"rgba({r},{g},{b},{opacity})"
    border = f"rgba({r},{g},{b},0.9)"

    fig.add_hrect(
        y0=low, y1=high,
        fillcolor=fill,
        line=dict(color=border, width=2),
        layer="below",
        row=1, col=1,
    )
    # Label on the right edge, vertically centered in the zone
    fig.add_annotation(
        x=1.0, y=(low + high) / 2.0,
        xref="paper", yref="y",
        text=label,
        showarrow=False,
        xanchor="left", yanchor="middle",
        font=dict(size=10, color=border),
        bgcolor="rgba(0,0,0,0.7)",
        borderpad=3,
        row=1, col=1,
    )


def _add_hline(fig, y, label, color, dash="dash", width=2):
    """Horizontal line with a label on the right edge."""
    fig.add_hline(
        y=y,
        line=dict(color=color, width=width, dash=dash),
        layer="above",
        row=1, col=1,
    )
    fig.add_annotation(
        x=1.0, y=y,
        xref="paper", yref="y",
        text=f"{label} {y:.5g}",
        showarrow=False,
        xanchor="left", yanchor="middle",
        font=dict(size=10, color=color),
        bgcolor="rgba(0,0,0,0.7)",
        borderpad=3,
        row=1, col=1,
    )


def _add_swing_markers(fig, df, strength=5, color_up="#26a69a", color_down="#ef5350"):
    """Mark confirmed swing highs (▼) and lows (▲) with small circles."""
    from strategy import _find_pivots
    highs, lows = _find_pivots(df, strength)
    if not highs and not lows:
        return

    if highs:
        h_idx = [i for i, _ in highs]
        h_px = [p for _, p in highs]
        h_ts = [df.index[i] for i in h_idx]
        fig.add_trace(
            go.Scatter(
                x=h_ts, y=h_px,
                mode="markers",
                marker=dict(symbol="circle-open", size=10,
                           color=color_down, line=dict(width=2)),
                name="Swing High", showlegend=False,
                hovertemplate="Swing High %{y:.5g}<extra></extra>",
            ),
            row=1, col=1,
        )

    if lows:
        l_idx = [i for i, _ in lows]
        l_px = [p for _, p in lows]
        l_ts = [df.index[i] for i in l_idx]
        fig.add_trace(
            go.Scatter(
                x=l_ts, y=l_px,
                mode="markers",
                marker=dict(symbol="circle-open", size=10,
                           color=color_up, line=dict(width=2)),
                name="Swing Low", showlegend=False,
                hovertemplate="Swing Low %{y:.5g}<extra></extra>",
            ),
            row=1, col=1,
        )


def _add_trade_levels(fig, entry, sl, tp, direction):
    """Draw entry/SL/TP lines for an active trade."""
    _add_hline(fig, entry, "Entry", "#facc15", dash="solid", width=2)
    _add_hline(fig, sl, "SL", "#ef5350", dash="dash", width=2)
    _add_hline(fig, tp, "TP", "#26a69a", dash="dash", width=2)


def render_chart() -> None:
    st.subheader("Chart")

    if not STRATEGY_OK:
        st.error("Strategy module unavailable.")
        return

    symbol_names = [n for n, _ in WATCHLIST]
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        display = st.selectbox("Symbol", symbol_names)
    with c2:
        tf = st.selectbox("Timeframe", ["4H", "1H", "15M", "5M"], index=1)
    with c3:
        show_trade = st.checkbox("Show active trade", value=True)

    symbol = dict(WATCHLIST)[display]

    with st.spinner(f"Loading {display} {tf}..."):
        try:
            df = fetch_ohlcv(symbol, tf)
        except Exception as exc:
            st.error(f"fetch failed: {exc}")
            return

    if df is None or df.empty:
        st.error(f"No data for {display} {tf}")
        return

    # Keep last 300 bars for clarity
    df_plot = df.tail(300) if len(df) > 300 else df

    title = f"{display} — {tf} — {len(df)} bars — last {df['Close'].iloc[-1]:.5g}"
    fig = _candles(df_plot, title)

    # ---- Overlays ----
    if tf == "4H":
        # 4H major areas
        try:
            zones = detect_4h_area(df)
            for z in zones:
                label = "4H Major High" if z.kind == "4h_high" else "4H Major Low"
                _add_zone_box(fig, z.low, z.high, label, "#9C27B0", opacity=0.15)
        except Exception:
            pass
        # Mark swings
        try:
            _add_swing_markers(fig, df_plot, strength=5)
        except Exception:
            pass

    elif tf == "1H":
        # Premium/discount boxes
        try:
            pd_range = detect_premium_discount(df)
            if pd_range:
                mid = pd_range["mid"]
                _add_zone_box(fig, mid, pd_range["high"], "PREMIUM", "#F23645", opacity=0.12)
                _add_zone_box(fig, pd_range["low"], mid, "DISCOUNT", "#089981", opacity=0.12)
                _add_hline(fig, mid, "50%", "#ffffff", dash="dot", width=1)
        except Exception:
            pass
        # Mark swings
        try:
            _add_swing_markers(fig, df_plot, strength=5)
        except Exception:
            pass

    elif tf == "15M":
        # Liquidity sweep markers
        try:
            frames = fetch_all_timeframes(symbol)
            if all(not f.empty for f in frames.values()):
                area = detect_4h_area(frames["4H"])
                pdr = detect_premium_discount(frames["1H"])
                sweeps = detect_valid_sweeps(df, area, pdr)
                for s in sweeps[-15:]:
                    color = "#F23645" if s["direction"] == -1 else "#089981"
                    label = "SSL Swept" if s["direction"] == -1 else "BSL Swept"
                    _add_hline(fig, s["level"], label, color, dash="dot", width=1)
        except Exception:
            pass
        # Mark swings with sweep pivot strength
        try:
            _add_swing_markers(fig, df_plot, strength=SWEEP_PIVOT_STRENGTH)
        except Exception:
            pass

    elif tf == "5M":
        # OB + FVG boxes
        try:
            setup = detect_5m_setup(df)
            if setup:
                ob_color = "#089981" if setup["direction"] == 1 else "#F23645"
                _add_zone_box(fig, setup["ob_low"], setup["ob_high"], "5M OB", ob_color, opacity=0.20)
                _add_zone_box(fig, setup["fvg_low"], setup["fvg_high"], "5M FVG", "#00BCD4", opacity=0.20)
                # BOS level line
                _add_hline(fig, setup["bos_level"], "BOS", "#2196F3", dash="dash", width=1)
        except Exception:
            pass

    # ---- Active trade levels ----
    if show_trade and BROKER_OK:
        try:
            with account_lock(st.session_state.username):
                acct = load_account(st.session_state.username)
            # Find an open position for this symbol
            for pos in acct.positions:
                if pos.symbol == symbol:
                    _add_trade_levels(fig, pos.entry_price, pos.stop_loss, pos.take_profit, pos.side)
                    break
        except Exception:
            pass

    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"{len(df)} bars total · showing last {len(df_plot)} · "
        f"last close {df['Close'].iloc[-1]:.5g} · at {df.index[-1]}"
      )
# ============================================================
# SIGNALS
# ============================================================

def render_signals() -> None:
    st.subheader("Signals")

    state = _load_state()
    signals = state.get("signals", [])

    if not signals:
        st.info("No signals yet. Run a scan from the Dashboard.")
        return

    for sig in reversed(signals):
        with st.container(border=True):
            st.markdown(f"### {sig.get('symbol', '?')} — {sig.get('direction', '?')}")

            c1, c2, c3 = st.columns(3)
            c1.metric("Entry", sig.get("entry", "—"))
            c2.metric("SL", sig.get("sl", "—"))
            c3.metric("TP", sig.get("tp", "—"))

            c1, c2 = st.columns(2)
            c1.metric("RR", sig.get("rr", "—"))
            c2.metric("Status", sig.get("execution_status", "—"))

            st.caption(f"Time: {sig.get('bar_time', '?')}")
            st.write("**Reason:**", sig.get("reason", "—"))


# ============================================================
# BACKTEST
# ============================================================

def render_backtest() -> None:
    st.subheader("Backtest")

    if not BACKTEST_OK:
        st.warning(
            "Backtest module not yet available. "
            "This will work after `backtest.py` is added."
        )
        return

    symbol_names = [n for n, _ in WATCHLIST]
    c1, c2, c3 = st.columns(3)
    with c1:
        display = st.selectbox("Symbol", symbol_names, key="bt_sym")
    with c2:
        months = st.selectbox("Period (months)", [3, 6, 12], index=1, key="bt_mo")
    with c3:
        risk = st.number_input("Risk %", min_value=0.5, max_value=5.0,
                              value=2.0, step=0.5, key="bt_risk")

    symbol = dict(WATCHLIST)[display]

    if st.button("Run Backtest", use_container_width=True):
        progress = st.progress(0)
        status = st.empty()

        def cb(i, total, msg):
            progress.progress(min(100, int(i / max(total, 1) * 100)))
            status.info(msg)

        try:
            with st.spinner("Backtesting..."):
                result = run_backtest(symbol=symbol, period_months=months,
                                     risk_per_trade=risk, progress_callback=cb)
            progress.progress(100)
            status.success(f"Done: {result.total_trades} trades")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Trades", result.total_trades)
            c2.metric("Win rate", f"{result.win_rate:.1f}%")
            c3.metric("Total R", f"{result.total_r:+.2f}")
            c4.metric("Profit factor", f"{result.profit_factor:.2f}")

            c1, c2 = st.columns(2)
            c1.metric("Start balance", f"${result.starting_balance:,.2f}")
            c2.metric("End balance", f"${result.ending_balance:,.2f}")

            if result.trades:
                st.divider()
                rows = [
                    {
                        "Time": str(t.entry_time),
                        "Dir": t.direction,
                        "Entry": f"{t.entry_price:.5g}",
                        "SL": f"{t.sl:.5g}",
                        "TP": f"{t.tp:.5g}",
                        "Exit": f"{t.exit_price:.5g}",
                        "Reason": t.exit_reason,
                        "R": f"{t.r_multiple:+.2f}",
                    }
                    for t in result.trades
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        except Exception as exc:
            log.exception("backtest failed")
            st.error(f"Backtest failed: {exc}")


# ============================================================
# SETTINGS
# ============================================================

def render_settings() -> None:
    st.subheader("Settings")
    st.caption("Config values are read from `config.py`. Edit that file to change.")

    st.markdown("**Strategy**")
    st.write(f"- Watchlist: {', '.join(n for n, _ in WATCHLIST)}")
    st.write(f"- RR target: **1:{RR_TARGET}**")
    st.write(f"- Sweep pivot strength: **{SWEEP_PIVOT_STRENGTH}**")
    st.write(f"- Session: **{SESSION_START_UTC}:00 – {SESSION_END_UTC}:00 UTC**")
    st.write(f"- Default risk: **{DEFAULT_RISK_PCT}%** per trade")

    st.divider()
    st.markdown("**Account**")
    st.write(f"- Username: **{st.session_state.username}**")
    if BROKER_OK:
        try:
            with account_lock(st.session_state.username):
                acct = load_account(st.session_state.username)
            st.write(f"- Balance: **${acct.balance:,.2f}**")
            st.write(f"- Starting: **${acct.starting_balance:,.2f}**")
        except Exception as exc:
            st.warning(f"Could not read account: {exc}")

    st.divider()
    st.markdown("**Danger zone**")
    if st.button("Reset account to starting balance", type="secondary"):
        try:
            with account_lock(st.session_state.username):
                acct = load_account(st.session_state.username)
                acct.reset()
                from broker import save_account
                save_account(st.session_state.username, acct)
            st.success("Account reset.")
            st.rerun()
        except Exception as exc:
            st.error(f"Reset failed: {exc}")


# ============================================================
# ROUTING
# ============================================================

if current_page == "Dashboard":
    render_dashboard()
elif current_page == "Chart":
    render_chart()
elif current_page == "Signals":
    render_signals()
elif current_page == "Backtest":
    render_backtest()
elif current_page == "Settings":
    render_settings()
