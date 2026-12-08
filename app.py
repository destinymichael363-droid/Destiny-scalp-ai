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
    # UPDATED IMPORTS TO MATCH NEW 4H/15M STRATEGY
    from strategy import (
        detect_4h_zones, detect_15m_setup, _find_pivots
    )
    CORE_OK = True
except Exception as e:
    CORE_OK = False
    log.exception("Imports failed")
import os

import os
import json
import urllib.request
import streamlit as st

def load_state_from_supabase():
    # 1. Try to get keys from Streamlit Secrets first, then fallback to environment variables
    try:
        url = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", "")).strip()
        key = st.secrets.get("SUPABASE_SERVICE_KEY", os.getenv("SUPABASE_SERVICE_KEY", "")).strip()
    except Exception:
        url = os.getenv("SUPABASE_URL", "").strip()
        key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
        
    # 2. If keys are missing, show a warning so you know why it's idle
    if not url or not key:
        st.warning("⚠️ Supabase keys not found in Streamlit Secrets. Falling back to local file.")
        return load_state() 
        
    try:
        # 3. Fetch the latest state from Supabase
        req = urllib.request.Request(
            f"{url}/rest/v1/scalp_state?id=eq.default&select=payload",
            headers={"apikey": key, "Authorization": f"Bearer {key}"}
        )
        with urllib.request.urlopen(req, timeout=8) as response:
            data = json.loads(response.read().decode())
            if data and len(data) > 0:
                return data[0]["payload"]
            else:
                st.warning("⚠️ Connected to Supabase, but the table is empty.")
    except Exception as e:
        st.error(f"Cloud Sync Error: {e}")
        
    # 4. Fallback if everything fails
    return {"status": "idle", "cycle_count": 0, "signals": [], "warnings": [], "scanned": []}
# ============================================================
# PAGE CONFIG & STATE
# ============================================================
st.set_page_config(
    page_title="Destiny AI", 
    page_icon="⚡", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

@st.cache_data(ttl=60, show_spinner=False)
def _cached_tf(symbol: str) -> dict[str, pd.DataFrame]:
    return fetch_all_timeframes(symbol, closed_only=True)

DEFAULTS = {"username": "default", "page": "Dashboard", "symbol": GOLD_SYMBOL}
for k, v in DEFAULTS.items():
    if k not in st.session_state: st.session_state[k] = v

PAGES = ["Dashboard", "Chart", "Account", "Signals", "Settings"]
current = st.session_state.page if st.session_state.page in PAGES else "Dashboard"
import streamlit as st
import time

# ... (your page config and manifest code) ...

# --- AUTO REFRESH LOGIC ---
# Create an empty placeholder
placeholder = st.empty()

# Check if 60 seconds have passed since the last refresh
if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()

# If 60 seconds have passed, trigger a rerun
if time.time() - st.session_state.last_refresh > 60:
    st.session_state.last_refresh = time.time()
    st.rerun()
# --------------------------
# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title(f"⚡ {APP_NAME}")
st.sidebar.caption("4H AOI -> 15M Sweep -> 15M OB")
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
def build_chart(frames: dict, symbol: str, selected_tf: str, lookback_bars: int, analysis=None):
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

    # Live Price Line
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
    # 1. Always try to draw 4H Zones if we have 4H data
    df_4h = frames.get("4H")
    if df_4h is not None and not df_4h.empty:
        zones_4h = detect_4h_zones(df_4h)
        for z in zones_4h:
            color = "rgba(8,153,129,0.2)" if z.direction == 1 else "rgba(242,54,69,0.2)"
            border = "#089981" if z.direction == 1 else "#F23645"
            
            # Ensure the box has a minimum height so it doesn't look like a line
            box_height = abs(z.high - z.low)
            if box_height < (current_price * 0.005):
                mid = (z.high + z.low) / 2
                y0 = mid - (current_price * 0.0025)
                y1 = mid + (current_price * 0.0025)
            else:
                y0 = z.low
                y1 = z.high

            fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line=dict(color=border, width=1), row=1, col=1)

    # 2. If we are on the 15m chart, draw the 15m Order Block
    if selected_tf == "15M" and analysis and analysis.setup_15m:
        setup = analysis.setup_15m
        
        # Ensure the 15m OB is visible
        box_height = abs(setup["ob_high"] - setup["ob_low"])
        if box_height < (current_price * 0.002): 
            mid = (setup["ob_high"] + setup["ob_low"]) / 2
            y0 = mid - (current_price * 0.001)
            y1 = mid + (current_price * 0.001)
        else:
            y0 = setup["ob_low"]
            y1 = setup["ob_high"]

        fig.add_hrect(
            y0=y0, 
            y1=y1, 
            fillcolor="rgba(38,166,154,0.3)", 
            line=dict(color="#26a69a", width=2), 
            row=1, col=1
        )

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
    state = load_state_from_supabase()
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
        tf_options = ["15M", "1H", "4H"]
        selected_tf = st.radio("Select Timeframe", tf_options, horizontal=True, index=0)
    with col2:
        lookback = st.select_slider(
            "Historical Lookback (Candles)", 
            options=[50, 150, 300, 500, 1000], 
            value=150
        )
    
    frames = _cached_tf(st.session_state.symbol)
    # 1. Calculate the analysis first so we know where the 15m OB is
    from strategy import analyze_market
    analysis = analyze_market(st.session_state.symbol, frames)
    fig = build_chart(frames, st.session_state.symbol, selected_tf, lookback,analysis)
    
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
    state = load_state_from_supabase()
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
