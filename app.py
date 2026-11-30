from __future__ import annotations

import json
import logging
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from config import (
    APP_NAME, ATR_LENGTH, DATA_SOURCE_NAME, DEFAULT_RISK_PCT,
    GOLD_SYMBOL, MAX_TRADES_PER_DAY, RR_TARGET, SESSION_END_UTC,
    SESSION_START_UTC, SWEEP_PIVOT_STRENGTH, WATCHLIST,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("scalp_app")

try:
    from broker import account_lock, load_account
    from worker import scan_once
    from data_loader import fetch_all_timeframes
    from strategy import (
        detect_1h_bias, detect_4h_area, detect_5m_setup,
        detect_premium_discount, detect_valid_sweeps,
    )
    CORE_OK = True
except Exception as e:
    CORE_OK = False
    log.exception("Imports failed")

st.set_page_config(page_title=APP_NAME, page_icon="⚡", layout="wide")

@st.cache_data(ttl=60, show_spinner=False)
def _cached_tf(symbol: str) -> dict[str, pd.DataFrame]:
    return fetch_all_timeframes(symbol, closed_only=True)

DEFAULTS = {"username": "default", "page": "Dashboard", "symbol": GOLD_SYMBOL}
for k, v in DEFAULTS.items():
    if k not in st.session_state: st.session_state[k] = v

PAGES = ["Dashboard", "Chart", "Signals", "Backtest", "Settings"]
current = st.session_state.page if st.session_state.page in PAGES else "Dashboard"

st.sidebar.title(f"⚡ {APP_NAME}")
st.sidebar.caption("4H -> 1H -> 15M -> 5M Cascade")
st.sidebar.divider()

st.session_state.page = st.sidebar.radio("Navigation", PAGES, index=PAGES.index(current))
st.sidebar.divider()

symbols = [s for _, s in WATCHLIST]
st.session_state.symbol = st.sidebar.selectbox("Market", symbols)

if st.sidebar.button("Refresh Data", width="stretch"):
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

def build_chart(frames: dict, symbol: str):
    df5 = frames.get("5M")
    if df5 is None or df5.empty: return go.Figure()

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.03)
    x = pd.to_datetime(df5.index)
    
    fig.add_trace(go.Candlestick(
        x=x, open=df5["Open"], high=df5["High"], low=df5["Low"], close=df5["Close"],
        increasing=dict(line=dict(width=1.5)), decreasing=dict(line=dict(width=1.5)), showlegend=False
    ), row=1, col=1)
    PAGES = ["Dashboard", "Chart", "Account", "Signals", "Backtest", "Settings"]
    colors = ["#26a69a" if c >= o else "#ef5350" for o, c in zip(df5["Open"], df5["Close"])]
    fig.add_trace(go.Bar(x=x, y=df5["Volume"], marker_color=colors, opacity=0.4, showlegend=False), row=2, col=1)

    fig.update_layout(
        template="plotly_dark", height=750, xaxis_rangeslider_visible=False,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
        margin=dict(l=10, r=80, t=40, b=10), dragmode="pan",
    )
    fig.update_xaxes(gridcolor="#1f2530")
    fig.update_yaxes(gridcolor="#1f2530", side="right")
    
    if CORE_OK:
        df1h = frames.get("1H")
        if df1h is not None and not df1h.empty:
            pd_zone = detect_premium_discount(df1h)
            if pd_zone:
                fig.add_hline(y=pd_zone["mid"], line=dict(color="#facc15", width=1, dash="dot"), row=1, col=1)
                
        setup = detect_5m_setup(df5)
        if setup:
            fig.add_hrect(y0=setup["ob_low"], y1=setup["ob_high"], fillcolor="rgba(38,166,154,0.15)", line_width=1, row=1, col=1)
            fig.add_hrect(y0=setup["fvg_low"], y1=setup["fvg_high"], fillcolor="rgba(96,165,250,0.15)", line_width=1, row=1, col=1)

    return fig

def render_dashboard():
    state = load_state()
    
    # Use a unique key for the metrics to avoid duplicate ID errors
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Worker", str(state.get("status", "idle")).upper())
    c2.metric("Cycles", state.get("cycle_count", 0))
    c3.metric("Signals", len(state.get("signals", [])))
    c4.metric("Warnings", len(state.get("warnings", [])))
    
    st.divider()
    if st.button("🔍 Run Manual Scan", type="primary", key="manual_scan_btn"):
        with st.spinner("Scanning..."):
            if CORE_OK:
                scan_once()
                st.rerun()
            else:
                st.error("Core modules not loaded.")

    st.divider()
    st.subheader("Virtual Account")
    if CORE_OK:
        with account_lock(st.session_state.username):
            acct = load_account(st.session_state.username)
        
        col1, col2 = st.columns(2)
        col1.metric("Balance", f"${acct.balance:,.2f}")
        col2.metric("Starting Balance", f"${acct.starting_balance:,.2f}")
        
        if acct.positions:
            st.write("### Open Positions")
            st.dataframe(pd.DataFrame([p.to_dict() for p in acct.positions]), width="stretch", hide_index=True)
        else:
            st.info("No open positions.")
            
        if acct.trade_history:
            st.write("### Trade History")
            st.dataframe(pd.DataFrame(acct.trade_history), width="stretch", hide_index=True)
    st.divider()
    st.subheader("Virtual Account")
    if CORE_OK:
        with account_lock(st.session_state.username):
            acct = load_account(st.session_state.username)
        
        col1, col2 = st.columns(2)
        col1.metric("Balance", f"${acct.balance:,.2f}")
        col2.metric("Starting Balance", f"${acct.starting_balance:,.2f}")
        
        if acct.positions:
            st.write("### Open Positions")
            st.dataframe(pd.DataFrame([p.to_dict() for p in acct.positions]), width="stretch", hide_index=True)
        else:
            st.info("No open positions.")
            
        if acct.trade_history:
            st.write("### Trade History")
            st.dataframe(pd.DataFrame(acct.trade_history), width="stretch", hide_index=True)
def render_chart():
    if not CORE_OK: return
    frames = _cached_tf(st.session_state.symbol)
    fig = build_chart(frames, st.session_state.symbol)
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True})

def render_signals():
    state = load_state()
    signals = state.get("signals", [])
    if not signals: st.info("No signals yet.")
    else:
        st.dataframe(pd.DataFrame(signals), width="stretch", hide_index=True)

def render_settings():
    st.json({"App": APP_NAME, "RR": RR_TARGET, "Max Trades": MAX_TRADES_PER_DAY})

if st.session_state.page == "Dashboard": render_dashboard()
elif st.session_state.page == "Chart": render_chart()
elif st.session_state.page == "Signals": render_signals()
elif st.session_state.page == "Backtest": st.info("Backtest coming soon.")
elif st.session_state.page == "Settings": render_settings()
# ============================================================
# ROUTING (Place this at the very bottom of app.py)
# ============================================================

def render_account_page():
    st.subheader("Virtual Account")
    if not CORE_OK: return
    with account_lock(st.session_state.username):
        acct = load_account(st.session_state.username)
    
    c1, c2 = st.columns(2)
    c1.metric("Balance", f"${acct.balance:,.2f}")
    c2.metric("Starting Balance", f"${acct.starting_balance:,.2f}")
    
    if acct.positions:
        st.write("### Open Positions")
        st.dataframe(pd.DataFrame([p.to_dict() for p in acct.positions]), width="stretch", hide_index=True)
    else:
        st.info("No open positions.")
        
    if acct.trade_history:
        st.write("### Trade History")
        st.dataframe(pd.DataFrame(acct.trade_history), width="stretch", hide_index=True)

if st.session_state.page == "Dashboard": 
    render_dashboard()
elif st.session_state.page == "Chart": 
    render_chart()
elif st.session_state.page == "Account": 
    render_account_page()
elif st.session_state.page == "Signals": 
    render_signals()
elif st.session_state.page == "Backtest": 
    st.info("Backtest coming soon.")
elif st.session_state.page == "Settings": 
    render_settings()
