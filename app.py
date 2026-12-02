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
    
    # Try to import the new strategy functions
    try:
        from strategy import (
            detect_sr_zones, detect_dominant_trend, 
            detect_premium_discount, find_1m_ob_fvg_overlap, _find_pivots
        )
    except ImportError:
        # Fallback to old names just in case the file didn't save
        from strategy import (
            detect_sr_zones, detect_dominant_trend, 
            detect_premium_discount, find_5m_ob_fvg_entry as find_1m_ob_fvg_overlap, _find_pivots
        )
        
    CORE_OK = True
except Exception as e:
    CORE_OK = False
    log.exception("Imports failed")

# ============================================================
# PAGE CONFIG & STATE
# ============================================================
st.set_page_config(
    page_title="Destiny AI",  # <--- This changes the name in the browser tab and home screen
    page_icon="⚡",            # <--- You can use any emoji here, or a URL to a custom logo
    layout="wide", 
    initial_sidebar_state="expanded"
)

# --- FIX MOBILE APP NAME AND ICON ---
st.markdown(
    """
    <head>
        <title>Destiny AI</title>
        <link rel="apple-touch-icon" href="https://cdn-icons-png.flaticon.com/512/2933/2933245.png">
        <meta name="apple-mobile-web-app-title" content="Destiny AI">
        <meta name="application-name" content="Destiny AI">
    </head>
    """,
    unsafe_allow_html=True
)

hide_streamlit_branding = """
<style>
#MainMenu {visibility: hidden;}
.stDeployButton {display: none;}
[data-testid="stToolbar"] {visibility: hidden;}
footer {visibility: hidden;}
.block-container {padding-top: 1rem !important;}
</style>
"""
st.markdown(hide_streamlit_branding, unsafe_allow_html=True)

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
st.sidebar.caption("1H Trend -> S/R Sweep -> 1M OB/FVG")
st.sidebar.divider()

st.session_state.page = st.sidebar.radio("Navigation", PAGES, index=PAGES.index(current))
st.sidebar.divider()

symbols = [s for _, s in WATCHLIST]
if symbols:
    st.session_state.symbol = st.sidebar.selectbox("Market", symbols)
else:
    st.sidebar.warning("WATCHLIST is empty in config.py")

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
def build_chart(frames: dict, symbol: str, selected_tf: str, lookback_bars: int):
    df = frames.get(selected_tf)
    if df is None or df.empty: 
        return go.Figure()

    df = df.tail(lookback_bars)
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

    current_price = float(df["Close"].iloc[-1])
    prev_price = float(df["Close"].iloc[-2]) if len(df) > 1 else current_price
    price_color = "#26a69a" if current_price >= prev_price else "#ef5350"

    fig.add_hline(
        y=current_price, 
        line=dict(color=price_color, width=1.5, dash="dot"),
        annotation_text=f" {current_price:,.5f} ", 
        annotation_position="top right",
        annotation_font=dict(color="#ffffff", size=12),
        annotation_bgcolor=price_color,
        row=1, col=1
    )

    if CORE_OK:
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

        if selected_tf in ["15M", "1H", "4H"]:
            zones = detect_sr_zones(df)
            for z in zones:
                color = "rgba(242,54,69,0.15)" if z.kind == "resistance" else "rgba(8,153,129,0.15)"
                border = "#F23645" if z.kind == "resistance" else "#089981"
                fig.add_hrect(y0=z.low, y1=z.high, fillcolor=color, line=dict(color=border, width=1), row=1, col=1)

        if selected_tf == "1M":
            df1h = frames.get("1H")
            bias = detect_dominant_trend(df1h) if df1h is not None else 0
            setup = find_1m_ob_fvg_overlap(df, bias)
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
# PAGE RENDERERS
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
    
    col1, col2 = st.columns([2, 2])
    with col1:
        tf_options = ["1M", "5M", "15M", "1H", "4H"]
        selected_tf = st.radio("Select Timeframe", tf_options, horizontal=True, index=1)
    with col2:
        lookback = st.select_slider(
            "Historical Lookback (Candles)", 
            options=[50, 150, 300, 500, 1000], 
            value=150
        )
    
    frames = _cached_tf(st.session_state.symbol)
    fig = build_chart(frames, st.session_state.symbol, selected_tf, lookback)
    
    st.plotly_chart(fig, use_container_width=True, config={
        "scrollZoom": True, 
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"]
    })

def render_account():
    st.subheader("Virtual Account")
    if not CORE_OK: return
    with account_lock(st.session_state.username):
        acct = load_account(st.session_state.username)
    
    c1, c2 = st.columns(2)
    c1.metric("Balance", f"${getattr(acct, 'balance', 0):,.2f}")
    c2.metric("Starting Balance", f"${getattr(acct, 'starting_balance', 10000.0):,.2f}")
    
    if acct.positions:
        st.write("### Open Positions")
        st.dataframe(pd.DataFrame([p.to_dict() for p in acct.positions]), use_container_width=True, hide_index=True)
    else:
        st.info("No open positions.")
        
    if acct.trade_history:
        st.write("### Trade History")
        st.dataframe(pd.DataFrame(acct.trade_history), use_container_width=True, hide_index=True)

def render_signals():
    state = load_state()
    signals = state.get("signals", [])
    if not signals: 
        st.info("No signals yet.")
    else:
        st.dataframe(pd.DataFrame(signals), use_container_width=True, hide_index=True)

def render_settings():
    st.json({"App": APP_NAME, "RR": RR_TARGET, "Data": DATA_SOURCE_NAME})

# ============================================================
# ROUTING
# ============================================================
if st.session_state.page == "Dashboard": render_dashboard()
elif st.session_state.page == "Chart": render_chart()
elif st.session_state.page == "Account": render_account()
elif st.session_state.page == "Signals": render_signals()
elif st.session_state.page == "Settings": render_settings()
