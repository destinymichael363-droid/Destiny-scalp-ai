from __future__ import annotations

import json
import logging
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config import (
    APP_NAME, DATA_SOURCE_NAME, GOLD_SYMBOL, RR_TARGET, 
    SESSION_START_UTC, SESSION_END_UTC, WATCHLIST
)

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("scalp_app")

# ============================================================
# IMPORTS
# ============================================================
try:
    from broker import account_lock, load_account
    from worker import scan_once
    from data_loader import fetch_all_timeframes
    # UPDATED IMPORTS TO MATCH NEW STRATEGY.PY
    from strategy import (
        detect_sr_zones, detect_dominant_trend, 
        detect_premium_discount, find_1m_ob_fvg_entry
    )
    CORE_OK = True
except Exception as e:
    CORE_OK = False
    log.exception("Imports failed")

# ============================================================
# PAGE CONFIG & STATE
# ============================================================
st.set_page_config(page_title=APP_NAME, page_icon="⚡", layout="wide")

@st.cache_data(ttl=60, show_spinner=False)
def _cached_tf(symbol: str) -> dict[str, pd.DataFrame]:
    return fetch_all_timeframes(symbol, closed_only=True)

DEFAULTS = {"username": "default", "page": "Dashboard", "symbol": GOLD_SYMBOL}
for k, v in DEFAULTS.items():
    if k not in st.session_state: st.session_state[k] = v

PAGES = ["Dashboard", "Chart", "Account", "Signals", "Settings"]
current = st.session_state.page if st.session_state.page in PAGES else "Dashboard"

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title(f"⚡ {APP_NAME}")
st.sidebar.caption("1H Trend -> 15M/5M S/R Sweep -> 1M OB/FVG")
st.sidebar.divider()

st.session_state.page = st.sidebar.radio("Navigation", PAGES, index=PAGES.index(current))
st.sidebar.divider()

symbols = [s for _, s in WATCHLIST]
st.session_state.symbol = st.sidebar.selectbox("Market", symbols)

if st.sidebar.button("Refresh Data", use_container_width=True):
    _cached_tf.clear()
    st.rerun()

username = st.sidebar.text_input("Account", value=st.session_state.username)
st.session_state.username = username.strip() or "default"
st.sidebar.caption(f"User: **{st.session_state.username}**")
st.sidebar.caption(f"Session: {SESSION_START_UTC}:00-{SESSION_END_UTC}:00 UTC")

st.title(f"⚡ {APP_NAME} — {st.session_state.page}")

STATE_PATH = Path("data/scalp_state.json")

def load_state():
    if STATE_PATH.exists():
        try: return json.loads(STATE_PATH.read_text())
        except: pass
    return {"status": "idle", "cycle_count": 0, "signals": [], "warnings": []}

# ============================================================
# CHART BUILDER
# ============================================================
def build_chart(frames: dict, symbol: str, selected_tf: str):
    df = frames.get(selected_tf)
    if df is None or df.empty: 
        return go.Figure()

    # Limit the candles for performance (e.g., last 150 bars)
    df = df.tail(150)
    x = pd.to_datetime(df.index)
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.03)
    
    fig.add_trace(go.Candlestick(
        x=x, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing=dict(line=dict(width=1.5, color="#26a69a"), fillcolor="#26a69a"), 
        decreasing=dict(line=dict(width=1.5, color="#ef5350"), fillcolor="#ef5350"),
        showlegend=False
    ), row=1, col=1)
    
    colors = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=x, y=df["Volume"], marker_color=colors, opacity=0.4, showlegend=False), row=2, col=1)

    # --- ADD BOS & LIQUIDITY (Pine Script Translation) ---
    if CORE_OK:
        from strategy import _find_pivots
        highs, lows = _find_pivots(df, 3) # strength 3
        
        # Draw Liquidity Levels (BSL / SSL)
        for idx, price in highs[-5:]:
            fig.add_hline(y=price, line=dict(color="#2962FF", width=1, dash="dash"), row=1, col=1)
        for idx, price in lows[-5:]:
            fig.add_hline(y=price, line=dict(color="#FF9800", width=1, dash="dash"), row=1, col=1)
            
        # Draw BOS Lines
        close = df["Close"]
        prev_close = close.shift(1)
        for idx, price in highs[-3:]:
            # If a candle closed above the high
            if any((close.iloc[idx+1:] > price) & (prev_close.iloc[idx+1:] <= price)):
                fig.add_hline(y=price, line=dict(color="#00C853", width=2), row=1, col=1)
        for idx, price in lows[-3:]:
            # If a candle closed below the low
            if any((close.iloc[idx+1:] < price) & (prev_close.iloc[idx+1:] >= price)):
                fig.add_hline(y=price, line=dict(color="#F23645", width=2), row=1, col=1)

        # Draw S/R Zones based on selected timeframe
        if selected_tf in ["15M", "5M"]:
            from strategy import detect_sr_zones
            zones = detect_sr_zones(df)
            for z in zones:
                color = "rgba(242,54,69,0.15)" if z.kind == "resistance" else "rgba(8,153,129,0.15)"
                border = "#F23645" if z.kind == "resistance" else "#089981"
                fig.add_hrect(y0=z.low, y1=z.high, fillcolor=color, line=dict(color=border, width=1), row=1, col=1)

        # Draw OB / FVG Entry (Only show on 1M chart)
        if selected_tf == "1M":
            from strategy import detect_dominant_trend, find_1m_ob_fvg_entry
            df1h = frames.get("1H")
# ============================================================
# CHART BUILDER
# ============================================================
def build_chart(frames: dict, symbol: str, selected_tf: str):
    df = frames.get(selected_tf)
    if df is None or df.empty: 
        return go.Figure()

    df = df.tail(150)
    x = pd.to_datetime(df.index)
    
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.03)
    
    fig.add_trace(go.Candlestick(
        x=x, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        increasing=dict(line=dict(width=1.5, color="#26a69a"), fillcolor="#26a69a"), 
        decreasing=dict(line=dict(width=1.5, color="#ef5350"), fillcolor="#ef5350"),
        showlegend=False
    ), row=1, col=1)
    
    colors = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(x=x, y=df["Volume"], marker_color=colors, opacity=0.4, showlegend=False), row=2, col=1)

    if CORE_OK:
        from strategy import _find_pivots, detect_sr_zones, detect_dominant_trend, find_1m_ob_fvg_entry
        
        # --- BOS & LIQUIDITY ---
        highs, lows = _find_pivots(df, 3)
        for idx, price in highs[-5:]:
            fig.add_hline(y=price, line=dict(color="#2962FF", width=1, dash="dash"), row=1, col=1)
        for idx, price in lows[-5:]:
            fig.add_hline(y=price, line=dict(color="#FF9800", width=1, dash="dash"), row=1, col=1)
            
        close = df["Close"]
        prev_close = close.shift(1)
        for idx, price in highs[-3:]:
            if any((close.iloc[idx+1:] > price) & (prev_close.iloc[idx+1:] <= price)):
                fig.add_hline(y=price, line=dict(color="#00C853", width=2), row=1, col=1)
        for idx, price in lows[-3:]:
            if any((close.iloc[idx+1:] < price) & (prev_close.iloc[idx+1:] >= price)):
                fig.add_hline(y=price, line=dict(color="#F23645", width=2), row=1, col=1)

        # --- S/R ZONES ---
        if selected_tf in ["15M", "5M"]:
            zones = detect_sr_zones(df)
            for z in zones:
                color = "rgba(242,54,69,0.15)" if z.kind == "resistance" else "rgba(8,153,129,0.15)"
                border = "#F23645" if z.kind == "resistance" else "#089981"
                fig.add_hrect(y0=z.low, y1=z.high, fillcolor=color, line=dict(color=border, width=1), row=1, col=1)

        # --- 1M OB/FVG ---
        if selected_tf == "1M":
            df1h = frames.get("1H")
            bias = detect_dominant_trend(df1h) if df1h is not None else 0
            setup = find_1m_ob_fvg_entry(df, bias)
            if setup:
                fig.add_hrect(y0=setup["ob_low"], y1=setup["ob_high"], fillcolor="rgba(8,153,129,0.25)", line=dict(color="#089981", width=1), row=1, col=1)
                fig.add_hrect(y0=setup["fvg_low"], y1=setup["fvg_high"], fillcolor="rgba(41,98,255,0.25)", line=dict(color="#2962FF", width=1), row=1, col=1)
                fig.add_hrect(y0=setup["overlap_low"], y1=setup["overlap_high"], fillcolor="rgba(250,204,21,0.3)", line=dict(color="#facc15", width=2), row=1, col=1)

    fig.update_layout(
        template="plotly_dark", height=750, xaxis_rangeslider_visible=False,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        margin=dict(l=10, r=80, t=40, b=10), dragmode="pan",
    )
    fig.update_xaxes(gridcolor="#1f2530", showticklabels=True)
    fig.update_yaxes(gridcolor="#1f2530", side="right", autorange=True, fixedrange=False)
    
    return fig

# ============================================================
# CHART PAGE
# ============================================================
def render_chart():
    if not CORE_OK: 
        st.error("Data modules missing.")
        return
    
    # Add Timeframe Selector
    tf_options = ["1M", "5M", "15M", "1H", "4H"]
    selected_tf = st.radio("Select Timeframe", tf_options, horizontal=True, index=1) 
    
    frames = _cached_tf(st.session_state.symbol)
    # Pass the selected_tf into the function
    fig = build_chart(frames, st.session_state.symbol, selected_tf)
    
    st.plotly_chart(fig, use_container_width=True, config={
        "scrollZoom": True, 
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"]
    })
    
    # Add a Timeframe Selector specifically for the chart
    tf_options = ["1M", "5M", "15M", "1H", "4H"]
    selected_tf = st.radio("Select Timeframe", tf_options, horizontal=True, index=1) # Default 5M
    
    frames = _cached_tf(st.session_state.symbol)
    fig = build_chart(frames, st.session_state.symbol, selected_tf)
    
    # config removes the ugly modebar and makes it easier to zoom
    st.plotly_chart(fig, use_container_width=True, config={
        "scrollZoom": True, 
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"]
    })

# ============================================================
# PAGES
# ============================================================
def render_dashboard():
    state = load_state()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Worker", str(state.get("status", "idle")).upper())
    c2.metric("Cycles", state.get("cycle_count", 0))
    c3.metric("Signals", len(state.get("signals", [])))
    c4.metric("Warnings", len(state.get("warnings", [])))
    
    st.divider()
    if st.button("🔍 Run Manual Scan", type="primary", key="btn_scan_dash"):
        with st.spinner("Scanning..."):
            if CORE_OK:
                scan_once()
                st.rerun()
            else:
                st.error("Core modules not loaded. Check logs.")

def render_chart():
    if not CORE_OK: 
        st.error("Data modules missing.")
        return
    frames = _cached_tf(st.session_state.symbol)
    fig = build_chart(frames, st.session_state.symbol)
    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})



# ============================================================
# ROUTING
# ============================================================
if st.session_state.page == "Dashboard": render_dashboard()
elif st.session_state.page == "Chart": render_chart()
elif st.session_state.page == "Account": render_account()
elif st.session_state.page == "Signals": render_signals()
elif st.session_state.page == "Settings": render_settings()
