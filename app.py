import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests

st.set_page_config(
    page_title="Destiny AI · Scalp",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== BRIDGE STREAMLIT SECRETS -> ENV ====================
try:
    # Telegram (worker.py reads TELEGRAM_TOKEN, app reads TELEGRAM_BOT_TOKEN)
    if st.secrets.get("TELEGRAM_BOT_TOKEN"):
        os.environ["TELEGRAM_TOKEN"] = str(st.secrets["TELEGRAM_BOT_TOKEN"])
        os.environ["TELEGRAM_BOT_TOKEN"] = str(st.secrets["TELEGRAM_BOT_TOKEN"])
    elif st.secrets.get("TELEGRAM_TOKEN"):
        os.environ["TELEGRAM_TOKEN"] = str(st.secrets["TELEGRAM_TOKEN"])
        os.environ["TELEGRAM_BOT_TOKEN"] = str(st.secrets["TELEGRAM_TOKEN"])

    if st.secrets.get("TELEGRAM_CHAT_ID"):
        os.environ["TELEGRAM_CHAT_ID"] = str(st.secrets["TELEGRAM_CHAT_ID"])

    if st.secrets.get("TWELVE_DATA_API_KEY"):
        os.environ["TWELVE_DATA_API_KEY"] = str(st.secrets["TWELVE_DATA_API_KEY"])

    if st.secrets.get("AUTO_EXEC_USERS"):
        os.environ["AUTO_EXEC_USERS"] = str(st.secrets["AUTO_EXEC_USERS"])
    else:
        os.environ.setdefault("AUTO_EXEC_USERS", "destiny")
except Exception:
    pass

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("Destiny AI · Scalp")
    st.caption("Sidebar restored ✅")
    st.divider()
    page = st.radio(
        "Navigate",
        ["Chart", "Signals", "Worker", "Telegram", "Account", "Settings"],
        index=0,
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("v1 · Destiny AI")

# ==================== SHARED CONSTANTS ====================
TF_MAP = {"5M": "5m", "15M": "15m", "1H": "60", "4H": "240"}
SYMBOL = "BTCUSDT"

PIVOT_LEN = 5
INTERNAL_LOOKBACK = 14
MAX_INTERNAL_OBS = 50
OB_LOOKBACK = 20
MIN_OB_ATR = 0.35
SWEEP_OB_EXPIRY = 24
DISPLACEMENT_SEARCH = 8
MIN_DISPLACEMENT_ATR = 0.80
MIN_CLOSE_LOC = 0.65
FVG_SEARCH_BARS = 24
ATR_LEN = 14
MIN_FVG_ATR = 0.20
VOL_LEN = 20
MIN_FVG_VOL_RATIO = 1.5
MAX_HIST_SETUPS = 10
BASE_DOM_LEN = 24
HOURLY_DOM_LEN = 24
VOL_LOOKBACK = 100

LIQ_SWING_LEN = 5
EQUAL_TOL_ATR = 0.1
LIQ_LINE_WIDTH = 2
LIQ_MAX_LEVELS = 50

PD_LOOKBACK = 100
EQ_WIDTH = 2

HTF_OB_LOOKBACK = 20
HTF_MAX_BULL_OBS = 3
HTF_MAX_BEAR_OBS = 3

HTF_BULL_COLOR = "#2962FF"
LTF_BULL_COLOR = "#089981"
BEAR_COLOR = "#F23645"
TREND_BULL = "#00C853"
TREND_BEAR = "#F23645"
EQH_COLOR = "#F23645"
EQL_COLOR = "#089981"
PREMIUM_COLOR = "rgba(242,54,69,0.10)"
DISCOUNT_COLOR = "rgba(8,153,129,0.10)"
EQ_COLOR = "rgba(255,165,0,0.75)"


# ==================== DATA FETCH ====================
@st.cache_data(ttl=60)
def fetch_ohlcv(symbol: str, interval: str, limit: int):
    errors = []
    try:
        r = requests.get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": symbol.upper(), "interval": interval, "limit": min(limit, 1000)},
            timeout=10, headers={"User-Agent": "Mozilla/5.0"},
        )
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, list) and data:
                df = pd.DataFrame(data, columns=[
                    "timestamp", "open", "high", "low", "close", "volume",
                    "close_time", "qav", "num_trades", "taker_base", "taker_quote", "ignore"
                ])
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                return df[["timestamp", "open", "high", "low", "close", "volume"]].dropna().tail(limit).reset_index(drop=True)
        errors.append(f"Binance {r.status_code}")
    except Exception as e:
        errors.append(f"Binance {e}")
    try:
        bybit_iv = {"5m": "5", "15m": "15", "60": "60", "240": "240"}.get(interval, interval)
        r = requests.get(
            "https://api.bybit.com/v5/market/kline",
            params={"category": "spot", "symbol": symbol.upper(), "interval": bybit_iv, "limit": min(limit, 1000)},
            timeout=10, headers={"User-Agent": "Mozilla/5.0"},
        )
        if r.status_code == 200:
            rows = r.json().get("result", {}).get("list", [])
            if rows:
                rows = sorted(rows, key=lambda x: int(x[0]))
                df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"])
                df["timestamp"] = pd.to_datetime(df["timestamp"].astype(float).astype(int), unit="ms")
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                return df[["timestamp", "open", "high", "low", "close", "volume"]].dropna().tail(limit).reset_index(drop=True)
        errors.append(f"Bybit {r.status_code}")
    except Exception as e:
        errors.append(f"Bybit {e}")
    try:
        okx_bar = {"5m": "5m", "15m": "15m", "60": "1H", "240": "4H"}.get(interval, "15m")
        okx_sym = symbol.upper().replace("USDT", "-USDT")
        r = requests.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": okx_sym, "bar": okx_bar, "limit": min(limit, 300)},
            timeout=10, headers={"User-Agent": "Mozilla/5.0"},
        )
        if r.status_code == 200:
            rows = r.json().get("data", [])
            if rows:
                rows = sorted(rows, key=lambda x: int(x[0]))
                df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume", "volCcy", "volCcyQuote", "confirm"])
                df["timestamp"] = pd.to_datetime(df["timestamp"].astype(float).astype(int), unit="ms")
                for c in ["open", "high", "low", "close", "volume"]:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                return df[["timestamp", "open", "high", "low", "close", "volume"]].dropna().tail(limit).reset_index(drop=True)
        errors.append(f"OKX {r.status_code}")
    except Exception as e:
        errors.append(f"OKX {e}")
    st.error("Data fetch failed: " + " | ".join(errors))
    return pd.DataFrame()


# ==================== ENGINE HELPERS ====================
def calc_atr(df, length=ATR_LEN):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(length).mean().bfill().values

def pivot_high(arr, left, right):
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(left, n - right):
        w = arr[i - left:i + right + 1]
        if arr[i] == np.max(w):
            out[i + right] = arr[i]
    return out

def pivot_low(arr, left, right):
    n = len(arr)
    out = np.full(n, np.nan)
    for i in range(left, n - right):
        w = arr[i - left:i + right + 1]
        if arr[i] == np.min(w):
            out[i + right] = arr[i]
    return out


def compute_liquidity(df, atr):
    highs, lows, closes = df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    ph = pivot_high(highs, LIQ_SWING_LEN, LIQ_SWING_LEN)
    pl = pivot_low(lows, LIQ_SWING_LEN, LIQ_SWING_LEN)
    prior_hi = prior_lo = np.nan
    prior_hi_bar = prior_lo_bar = None
    levels = []
    for i in range(n):
        if not np.isnan(ph[i]):
            pb = i - LIQ_SWING_LEN
            tol = atr[pb] * EQUAL_TOL_ATR if pb < len(atr) and not np.isnan(atr[pb]) else 0
            if not np.isnan(prior_hi) and prior_hi_bar is not None and abs(ph[i] - prior_hi) <= tol:
                levels.append({"price": (ph[i] + prior_hi) / 2.0, "dir": 1, "pivot_bar": pb,
                               "start_bar": prior_hi_bar, "swept": False, "removed": False, "sweep_bar": None})
                if len(levels) > LIQ_MAX_LEVELS: levels.pop(0)
            prior_hi = ph[i]; prior_hi_bar = pb
        if not np.isnan(pl[i]):
            pb = i - LIQ_SWING_LEN
            tol = atr[pb] * EQUAL_TOL_ATR if pb < len(atr) and not np.isnan(atr[pb]) else 0
            if not np.isnan(prior_lo) and prior_lo_bar is not None and abs(pl[i] - prior_lo) <= tol:
                levels.append({"price": (pl[i] + prior_lo) / 2.0, "dir": -1, "pivot_bar": pb,
                               "start_bar": prior_lo_bar, "swept": False, "removed": False, "sweep_bar": None})
                if len(levels) > LIQ_MAX_LEVELS: levels.pop(0)
            prior_lo = pl[i]; prior_lo_bar = pb
    bsl_sweep = np.zeros(n, bool); ssl_sweep = np.zeros(n, bool)
    for i in range(n):
        for lv in levels:
            if lv["removed"] or i <= lv["pivot_bar"]: continue
            price = lv["price"]
            if lv["dir"] == 1:
                close_break = closes[i] > price; wick_sweep = highs[i] > price and closes[i] < price
            else:
                close_break = closes[i] < price; wick_sweep = lows[i] < price and closes[i] > price
            if close_break:
                lv["removed"] = True
            elif not lv["swept"] and wick_sweep:
                lv["swept"] = True; lv["sweep_bar"] = i
                if lv["dir"] == 1: bsl_sweep[i] = True
                else: ssl_sweep[i] = True
    return levels, bsl_sweep, ssl_sweep


def detect_bos(df, pivot_len=PIVOT_LEN):
    highs, lows, closes = df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    sh = pivot_high(highs, pivot_len, pivot_len)
    sl = pivot_low(lows, pivot_len, pivot_len)
    last_sh = last_sl = np.nan
    last_sh_bar = last_sl_bar = None
    sh_broken = sl_broken = False
    bull_bos = np.zeros(n, bool); bear_bos = np.zeros(n, bool)
    bos_lines = []
    for i in range(n):
        if not np.isnan(sh[i]):
            last_sh = sh[i]; last_sh_bar = i - pivot_len; sh_broken = False
        if not np.isnan(sl[i]):
            last_sl = sl[i]; last_sl_bar = i - pivot_len; sl_broken = False
        if i > 0 and not np.isnan(last_sh) and not sh_broken and closes[i - 1] <= last_sh < closes[i]:
            bull_bos[i] = True; sh_broken = True
            if last_sh_bar is not None: bos_lines.append((last_sh_bar, i, last_sh, True))
        if i > 0 and not np.isnan(last_sl) and not sl_broken and closes[i - 1] >= last_sl > closes[i]:
            bear_bos[i] = True; sl_broken = True
            if last_sl_bar is not None: bos_lines.append((last_sl_bar, i, last_sl, False))
    return bull_bos, bear_bos, bos_lines


def compute_dominant_trend(df, is_one_hour=False):
    highs, lows, closes = df["high"].values, df["low"].values, df["close"].values
    atr = calc_atr(df, 14)
    avg_atr = pd.Series(atr).rolling(VOL_LOOKBACK).mean().bfill().values
    vol_ratio = np.where(avg_atr > 0, atr / avg_atr, 1.0)
    adjusted = BASE_DOM_LEN * np.clip(vol_ratio, 0.75, 1.50)
    auto_len = np.clip(np.round(adjusted), 12, 40).astype(int)
    dom_len = HOURLY_DOM_LEN if is_one_hour else int(np.median(auto_len))
    th = pivot_high(highs, dom_len, dom_len)
    tl = pivot_low(lows, dom_len, dom_len)
    prev_h = latest_h = prev_l = latest_l = np.nan
    prev_h_bar = latest_h_bar = prev_l_bar = latest_l_bar = None
    trend_dir = 0
    trendline_broken = False
    trend_lines = []
    for i in range(len(df)):
        if not np.isnan(th[i]):
            prev_h, prev_h_bar = latest_h, latest_h_bar
            latest_h, latest_h_bar = th[i], i - dom_len
        if not np.isnan(tl[i]):
            prev_l, prev_l_bar = latest_l, latest_l_bar
            latest_l, latest_l_bar = tl[i], i - dom_len
        if any(np.isnan([prev_h, latest_h, prev_l, latest_l])):
            bull_struct = bear_struct = False
        else:
            bull_struct = latest_h > prev_h and latest_l > prev_l
            bear_struct = latest_h < prev_h and latest_l < prev_l
        raw_dir = 1 if (bull_struct and not bear_struct) else (-1 if (bear_struct and not bull_struct) else 0)
        new_bull_line = not np.isnan(tl[i]) and not np.isnan(prev_l) and latest_l > prev_l
        new_bear_line = not np.isnan(th[i]) and not np.isnan(prev_h) and latest_h < prev_h
        if new_bull_line and not new_bear_line:
            trend_dir = 1; trendline_broken = False
        elif new_bear_line and not new_bull_line:
            trend_dir = -1; trendline_broken = False
        elif new_bull_line and new_bear_line:
            trend_dir = raw_dir; trendline_broken = False
        projected = np.nan
        if trend_dir == 1 and prev_l_bar is not None and latest_l_bar is not None and latest_l_bar > prev_l_bar:
            slope = (latest_l - prev_l) / float(latest_l_bar - prev_l_bar)
            projected = latest_l + slope * float(i - latest_l_bar)
        elif trend_dir == -1 and prev_h_bar is not None and latest_h_bar is not None and latest_h_bar > prev_h_bar:
            slope = (latest_h - prev_h) / float(latest_h_bar - prev_h_bar)
            projected = latest_h + slope * float(i - latest_h_bar)
        if not trendline_broken and not np.isnan(projected):
            if (trend_dir == 1 and closes[i] < projected) or (trend_dir == -1 and closes[i] > projected):
                trendline_broken = True
        if trend_dir != 0 and not np.isnan(projected):
            anchor_bar = prev_l_bar if trend_dir == 1 else prev_h_bar
            anchor_price = prev_l if trend_dir == 1 else prev_h
            if anchor_bar is not None:
                col = TREND_BULL if (trend_dir == 1 and not trendline_broken) else (TREND_BEAR if not trendline_broken else "#888888")
                trend_lines.append((anchor_bar, i, anchor_price, projected, col))
    return (0 if trendline_broken else trend_dir), trend_lines


def compute_internal_obs(df, atr, avg_vol):
    opens, highs, lows, closes, vols = (
        df["open"].values, df["high"].values, df["low"].values,
        df["close"].values, df["volume"].values
    )
    n = len(df)
    SB = INTERNAL_LOOKBACK
    internal_sw_hi = pivot_high(highs, SB, SB)
    internal_sw_lo = pivot_low(lows, SB, SB)
    last_sh = last_sl = np.nan
    sh_broken = sl_broken = False
    internal_obs = []
    for i in range(n):
        if not np.isnan(internal_sw_hi[i]):
            last_sh = internal_sw_hi[i]; sh_broken = False
        if not np.isnan(internal_sw_lo[i]):
            last_sl = internal_sw_lo[i]; sl_broken = False
        if i > 0 and not sh_broken and not np.isnan(last_sh) and closes[i - 1] <= last_sh < closes[i]:
            sh_broken = True
            disp = None
            for k in range(min(DISPLACEMENT_SEARCH + 1, i + 1)):
                idx = i - k
                span = highs[idx] - lows[idx]; body = closes[idx] - opens[idx]
                if closes[idx] > opens[idx] and span > 0 and body >= atr[idx] * MIN_DISPLACEMENT_ATR \
                        and (closes[idx] - lows[idx]) / span >= MIN_CLOSE_LOC \
                        and vols[idx] >= avg_vol[idx] * MIN_FVG_VOL_RATIO:
                    disp = k; break
            start = (disp + 1) if disp is not None else 1
            src = None
            for j in range(start, SB + 1):
                if i - j >= 0 and closes[i - j] < opens[i - j]:
                    src = j; break
            if src is not None:
                idx = i - src
                internal_obs.append({"top": highs[idx], "bottom": lows[idx], "dir": 1, "start_bar": idx, "removed": False})
        if i > 0 and not sl_broken and not np.isnan(last_sl) and closes[i - 1] >= last_sl > closes[i]:
            sl_broken = True
            disp = None
            for k in range(min(DISPLACEMENT_SEARCH + 1, i + 1)):
                idx = i - k
                span = highs[idx] - lows[idx]; body = opens[idx] - closes[idx]
                if closes[idx] < opens[idx] and span > 0 and body >= atr[idx] * MIN_DISPLACEMENT_ATR \
                        and (highs[idx] - closes[idx]) / span >= MIN_CLOSE_LOC \
                        and vols[idx] >= avg_vol[idx] * MIN_FVG_VOL_RATIO:
                    disp = k; break
            start = (disp + 1) if disp is not None else 1
            src = None
            for j in range(start, SB + 1):
                if i - j >= 0 and closes[i - j] > opens[i - j]:
                    src = j; break
            if src is not None:
                idx = i - src
                internal_obs.append({"top": highs[idx], "bottom": lows[idx], "dir": -1, "start_bar": idx, "removed": False})
        for ob in internal_obs:
            if ob["removed"]: continue
            if (ob["dir"] == 1 and closes[i] < ob["bottom"]) or (ob["dir"] == -1 and closes[i] > ob["top"]):
                ob["removed"] = True
    active = [ob for ob in internal_obs if not ob["removed"]]
    return active[-MAX_INTERNAL_OBS:]


def compute_zones(df, atr, avg_vol, bull_bos, bear_bos, bsl_sweep, ssl_sweep):
    opens, highs, lows, closes, vols = (
        df["open"].values, df["high"].values, df["low"].values,
        df["close"].values, df["volume"].values
    )
    n = len(df)
    zones = []
    bull_pending = None; bear_pending = None
    bsl_ob_pending = False; bsl_ob_bar = None
    ssl_ob_pending = False; ssl_ob_bar = None
    new_bull_setup_idx = []; new_bear_setup_idx = []
    for i in range(n):
        if bsl_sweep[i]:
            bsl_ob_pending = True; bsl_ob_bar = i; ssl_ob_pending = False; ssl_ob_bar = None
        if ssl_sweep[i]:
            ssl_ob_pending = True; ssl_ob_bar = i; bsl_ob_pending = False; bsl_ob_bar = None
        if bsl_ob_pending and bsl_ob_bar is not None and i - bsl_ob_bar > SWEEP_OB_EXPIRY:
            bsl_ob_pending = False
        if ssl_ob_pending and ssl_ob_bar is not None and i - ssl_ob_bar > SWEEP_OB_EXPIRY:
            ssl_ob_pending = False
        if bull_bos[i]:
            bull_pending = None
            disp = None
            for k in range(min(DISPLACEMENT_SEARCH + 1, i + 1)):
                idx = i - k
                span = highs[idx] - lows[idx]; body = closes[idx] - opens[idx]
                if closes[idx] > opens[idx] and span > 0 and body >= atr[idx] * MIN_DISPLACEMENT_ATR \
                        and (closes[idx] - lows[idx]) / span >= MIN_CLOSE_LOC:
                    disp = k; break
            ob_off = None
            if disp is not None:
                for j in range(disp + 1, min(OB_LOOKBACK + 1, i + 1)):
                    idx = i - j
                    if closes[idx] < opens[idx] and (highs[idx] - lows[idx]) >= atr[idx] * MIN_OB_ATR:
                        ob_off = j; break
            if ob_off is not None:
                ob_idx = i - ob_off
                cand_hi, cand_lo = highs[ob_idx], lows[ob_idx]
                matched = None
                for k in range(min(FVG_SEARCH_BARS + 1, i)):
                    if k >= ob_off or i - (k + 2) < 0: break
                    idx_mid = i - (k + 1); idx_old = i - (k + 2)
                    vol_pass = vols[idx_mid] >= avg_vol[idx_mid] * MIN_FVG_VOL_RATIO
                    gap = lows[i - k] - highs[idx_old]
                    if vol_pass and gap >= atr[i - k] * MIN_FVG_ATR and gap > 0 and lows[i - k] > highs[idx_old]:
                        fvg_lo, fvg_hi = highs[idx_old], lows[i - k]
                        if max(cand_lo, fvg_lo) < min(cand_hi, fvg_hi):
                            matched = (fvg_lo, fvg_hi, i - k); break
                sweep_qual = ssl_ob_pending and ssl_ob_bar is not None and i > ssl_ob_bar
                if matched:
                    zones.append({"dir": 1, "ob_top": cand_hi, "ob_bottom": cand_lo, "ob_start": ob_idx,
                                  "fvg_top": matched[1], "fvg_bottom": matched[0], "fvg_start": matched[2],
                                  "has_fvg": True, "removed": False})
                    new_bull_setup_idx.append(i)
                    if sweep_qual: ssl_ob_pending = False; ssl_ob_bar = None
                elif sweep_qual:
                    zones.append({"dir": 1, "ob_top": cand_hi, "ob_bottom": cand_lo, "ob_start": ob_idx,
                                  "fvg_top": None, "fvg_bottom": None, "fvg_start": None,
                                  "has_fvg": False, "removed": False})
                    new_bull_setup_idx.append(i)
                    ssl_ob_pending = False; ssl_ob_bar = None
                else:
                    bull_pending = {"top": cand_hi, "bottom": cand_lo, "start": ob_idx, "since": i}
        if bear_bos[i]:
            bear_pending = None
            disp = None
            for k in range(min(DISPLACEMENT_SEARCH + 1, i + 1)):
                idx = i - k
                span = highs[idx] - lows[idx]; body = opens[idx] - closes[idx]
                if closes[idx] < opens[idx] and span > 0 and body >= atr[idx] * MIN_DISPLACEMENT_ATR \
                        and (highs[idx] - closes[idx]) / span >= MIN_CLOSE_LOC:
                    disp = k; break
            ob_off = None
            if disp is not None:
                for j in range(disp + 1, min(OB_LOOKBACK + 1, i + 1)):
                    idx = i - j
                    if closes[idx] > opens[idx] and (highs[idx] - lows[idx]) >= atr[idx] * MIN_OB_ATR:
                        ob_off = j; break
            if ob_off is not None:
                ob_idx = i - ob_off
                cand_hi, cand_lo = highs[ob_idx], lows[ob_idx]
                matched = None
                for k in range(min(FVG_SEARCH_BARS + 1, i)):
                    if k >= ob_off or i - (k + 2) < 0: break
                    idx_mid = i - (k + 1); idx_old = i - (k + 2)
                    vol_pass = vols[idx_mid] >= avg_vol[idx_mid] * MIN_FVG_VOL_RATIO
                    gap = lows[idx_old] - highs[i - k]
                    if vol_pass and gap >= atr[i - k] * MIN_FVG_ATR and gap > 0 and highs[i - k] < lows[idx_old]:
                        fvg_lo, fvg_hi = highs[i - k], lows[idx_old]
                        if max(cand_lo, fvg_lo) < min(cand_hi, fvg_hi):
                            matched = (fvg_lo, fvg_hi, i - k); break
                sweep_qual = bsl_ob_pending and bsl_ob_bar is not None and i > bsl_ob_bar
                if matched:
                    zones.append({"dir": -1, "ob_top": cand_hi, "ob_bottom": cand_lo, "ob_start": ob_idx,
                                  "fvg_top": matched[1], "fvg_bottom": matched[0], "fvg_start": matched[2],
                                  "has_fvg": True, "removed": False})
                    new_bear_setup_idx.append(i)
                    if sweep_qual: bsl_ob_pending = False; bsl_ob_bar = None
                elif sweep_qual:
                    zones.append({"dir": -1, "ob_top": cand_hi, "ob_bottom": cand_lo, "ob_start": ob_idx,
                                  "fvg_top": None, "fvg_bottom": None, "fvg_start": None,
                                  "has_fvg": False, "removed": False})
                    new_bear_setup_idx.append(i)
                    bsl_ob_pending = False; bsl_ob_bar = None
                else:
                    bear_pending = {"top": cand_hi, "bottom": cand_lo, "start": ob_idx, "since": i}
        if bull_pending is not None:
            if i - bull_pending["since"] > FVG_SEARCH_BARS:
                bull_pending = None
            elif i >= 2:
                vol_pass = vols[i - 1] >= avg_vol[i - 1] * MIN_FVG_VOL_RATIO
                gap = lows[i] - highs[i - 2]
                if vol_pass and gap >= atr[i] * MIN_FVG_ATR and lows[i] > highs[i - 2]:
                    fvg_lo, fvg_hi = highs[i - 2], lows[i]
                    if max(bull_pending["bottom"], fvg_lo) < min(bull_pending["top"], fvg_hi):
                        zones.append({"dir": 1, "ob_top": bull_pending["top"], "ob_bottom": bull_pending["bottom"],
                                      "ob_start": bull_pending["start"], "fvg_top": fvg_hi, "fvg_bottom": fvg_lo,
                                      "fvg_start": i, "has_fvg": True, "removed": False})
                        new_bull_setup_idx.append(i); bull_pending = None
        if bear_pending is not None:
            if i - bear_pending["since"] > FVG_SEARCH_BARS:
                bear_pending = None
            elif i >= 2:
                vol_pass = vols[i - 1] >= avg_vol[i - 1] * MIN_FVG_VOL_RATIO
                gap = lows[i - 2] - highs[i]
                if vol_pass and gap >= atr[i] * MIN_FVG_ATR and highs[i] < lows[i - 2]:
                    fvg_lo, fvg_hi = highs[i], lows[i - 2]
                    if max(bear_pending["bottom"], fvg_lo) < min(bear_pending["top"], fvg_hi):
                        zones.append({"dir": -1, "ob_top": bear_pending["top"], "ob_bottom": bear_pending["bottom"],
                                      "ob_start": bear_pending["start"], "fvg_top": fvg_hi, "fvg_bottom": fvg_lo,
                                      "fvg_start": i, "has_fvg": True, "removed": False})
                        new_bear_setup_idx.append(i); bear_pending = None
        for z in zones:
            if z["removed"]: continue
            ob_invalid = (closes[i] < z["ob_bottom"]) if z["dir"] == 1 else (closes[i] > z["ob_top"])
            fvg_invalid = z["has_fvg"] and ((closes[i] < z["fvg_bottom"]) if z["dir"] == 1 else (closes[i] > z["fvg_top"]))
            if ob_invalid or fvg_invalid: z["removed"] = True
    active = [z for z in zones if not z["removed"]]
    return active[-MAX_HIST_SETUPS:], new_bull_setup_idx, new_bear_setup_idx


def compute_htf_ob_bb(df, bull_bos, bear_bos, atr):
    opens, highs, lows, closes = df["open"].values, df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    obs = []
    for i in range(n):
        if bull_bos[i]:
            disp = None
            for k in range(min(9, i + 1)):
                idx = i - k; span = highs[idx] - lows[idx]; body = closes[idx] - opens[idx]
                if span > 0 and body >= atr[idx] * MIN_DISPLACEMENT_ATR and (closes[idx] - lows[idx]) / span >= MIN_CLOSE_LOC:
                    disp = k; break
            ob_off = None
            if disp is not None:
                for j in range(disp + 1, min(HTF_OB_LOOKBACK + 1, i + 1)):
                    idx = i - j
                    if closes[idx] < opens[idx] and (highs[idx] - lows[idx]) >= atr[idx] * MIN_OB_ATR:
                        ob_off = j; break
            if ob_off is not None:
                idx = i - ob_off
                obs.append({"type": "Bullish OB", "dir": 1, "top": highs[idx], "bottom": lows[idx],
                            "start": idx, "isBreaker": False})
        if bear_bos[i]:
            disp = None
            for k in range(min(9, i + 1)):
                idx = i - k; span = highs[idx] - lows[idx]; body = opens[idx] - closes[idx]
                if span > 0 and body >= atr[idx] * MIN_DISPLACEMENT_ATR and (highs[idx] - closes[idx]) / span >= MIN_CLOSE_LOC:
                    disp = k; break
            ob_off = None
            if disp is not None:
                for j in range(disp + 1, min(HTF_OB_LOOKBACK + 1, i + 1)):
                    idx = i - j
                    if closes[idx] > opens[idx] and (highs[idx] - lows[idx]) >= atr[idx] * MIN_OB_ATR:
                        ob_off = j; break
            if ob_off is not None:
                idx = i - ob_off
                obs.append({"type": "Bearish OB", "dir": -1, "top": highs[idx], "bottom": lows[idx],
                            "start": idx, "isBreaker": False})
        c = closes[i]
        next_obs = []
        for ob in obs:
            if not ob["isBreaker"]:
                flip_bear = ob["dir"] == 1 and c < ob["bottom"]
                flip_bull = ob["dir"] == -1 and c > ob["top"]
                if flip_bear or flip_bull:
                    ob["isBreaker"] = True
                    ob["dir"] = 1 if flip_bull else -1
                    ob["type"] = "Bullish BB" if flip_bull else "Bearish BB"
                    next_obs.append(ob)
                elif (ob["dir"] == 1 and c < ob["bottom"]) or (ob["dir"] == -1 and c > ob["top"]):
                    continue
                else:
                    next_obs.append(ob)
            else:
                if (ob["dir"] == 1 and c < ob["bottom"]) or (ob["dir"] == -1 and c > ob["top"]):
                    continue
                next_obs.append(ob)
        obs = next_obs
        kept = []
        bull_cnt = bear_cnt = 0
        for ob in reversed(obs):
            if ob["dir"] == 1:
                bull_cnt += 1
                if bull_cnt > HTF_MAX_BULL_OBS: continue
            else:
                bear_cnt += 1
                if bear_cnt > HTF_MAX_BEAR_OBS: continue
            kept.append(ob)
        obs = list(reversed(kept))
    return obs


def compute_htf_context_on_ltf(df_ltf, htf_interval):
    htf_df = fetch_ohlcv(SYMBOL, htf_interval, 300)
    if htf_df.empty or len(htf_df) < 20:
        n = len(df_ltf)
        return np.array(["eq"] * n), np.zeros(n, bool), np.zeros(n, bool)
    htf_atr = calc_atr(htf_df)
    htf_bb, htf_sb, _ = detect_bos(htf_df)
    htf_obs = compute_htf_ob_bb(htf_df, htf_bb, htf_sb, htf_atr)
    pd_high_series = htf_df["high"].rolling(PD_LOOKBACK, min_periods=20).max().values
    pd_low_series = htf_df["low"].rolling(PD_LOOKBACK, min_periods=20).min().values
    htf_times = htf_df["timestamp"].values
    htf_closes = htf_df["close"].values
    htf_zone = []; htf_bull_conf = []; htf_bear_conf = []
    for i in range(len(htf_df)):
        if np.isnan(pd_high_series[i]) or np.isnan(pd_low_series[i]):
            htf_zone.append("eq"); htf_bull_conf.append(False); htf_bear_conf.append(False); continue
        eq = (pd_high_series[i] + pd_low_series[i]) / 2.0
        price = htf_closes[i]
        zone = "premium" if price > eq else ("discount" if price < eq else "eq")
        htf_zone.append(zone)
        bull_conf = any(ob["dir"] == 1 and ob["start"] <= i and ob["bottom"] <= price <= ob["top"] for ob in htf_obs)
        bear_conf = any(ob["dir"] == -1 and ob["start"] <= i and ob["bottom"] <= price <= ob["top"] for ob in htf_obs)
        htf_bull_conf.append(bull_conf); htf_bear_conf.append(bear_conf)
    ltf_times = df_ltf["timestamp"].values
    htf_df2 = pd.DataFrame({"timestamp": pd.to_datetime(htf_times), "zone": htf_zone,
                            "bull_conf": htf_bull_conf, "bear_conf": htf_bear_conf})
    ltf_df2 = pd.DataFrame({"timestamp": pd.to_datetime(ltf_times)})
    merged = pd.merge_asof(ltf_df2.sort_values("timestamp"), htf_df2.sort_values("timestamp"),
                           on="timestamp", direction="backward")
    merged = merged.fillna({"zone": "eq", "bull_conf": False, "bear_conf": False})
    return merged["zone"].values, merged["bull_conf"].values.astype(bool), merged["bear_conf"].values.astype(bool)


# ==================== PAGE: CHART ====================
def render_chart():
    st.title("SCALP — Chart")
    st.markdown("Select Timeframe")
    tf = st.radio("Select Timeframe", ["15M", "5M", "1H", "4H"], index=1, horizontal=True, label_visibility="collapsed")
    lookback = st.slider("Historical Lookback (Candles)", min_value=50, max_value=500, value=150)

    interval = TF_MAP[tf]
    df = fetch_ohlcv(SYMBOL, interval, lookback)
    if df.empty:
        st.error(f"No candles returned for {tf}.")
        return

    is_ltf = tf in ["5M", "15M"]
    is_htf = tf in ["1H", "4H"]
    is_one_hour = (tf == "1H")

    atr = calc_atr(df)
    avg_vol = pd.Series(df["volume"].values).rolling(VOL_LEN).mean().bfill().values
    bull_bos, bear_bos, bos_lines = detect_bos(df)
    trend_dir, trend_lines = compute_dominant_trend(df, is_one_hour)
    liq_levels, bsl_sweep, ssl_sweep = compute_liquidity(df, atr)

    if is_ltf:
        internal_obs = compute_internal_obs(df, atr, avg_vol)
        zones, new_bull_idx, new_bear_idx = compute_zones(df, atr, avg_vol, bull_bos, bear_bos, bsl_sweep, ssl_sweep)
        htf_obs = []
        htf_zone_arr, htf_bull_conf_arr, htf_bear_conf_arr = compute_htf_context_on_ltf(df, "60")
        validated_long_idx = []; validated_short_idx = []
        blocked_long_idx = []; blocked_short_idx = []
        for idx in new_bull_idx:
            if idx >= len(df): continue
            if htf_zone_arr[idx] == "discount":
                validated_long_idx.append((idx, htf_bull_conf_arr[idx]))
            else:
                blocked_long_idx.append(idx)
        for idx in new_bear_idx:
            if idx >= len(df): continue
            if htf_zone_arr[idx] == "premium":
                validated_short_idx.append((idx, htf_bear_conf_arr[idx]))
            else:
                blocked_short_idx.append(idx)
    else:
        internal_obs = []
        zones, new_bull_idx, new_bear_idx = [], [], []
        htf_obs = compute_htf_ob_bb(df, bull_bos, bear_bos, atr)
        validated_long_idx = []; validated_short_idx = []
        blocked_long_idx = []; blocked_short_idx = []

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["timestamp"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350", name=SYMBOL,
    ))
    end_x = df["timestamp"].iloc[-1]
    last_close = df["close"].iloc[-1]

    if is_htf:
        pd_high = df["high"].tail(PD_LOOKBACK).max()
        pd_low = df["low"].tail(PD_LOOKBACK).min()
        pd_eq = (pd_high + pd_low) / 2.0
        left_x = df["timestamp"].iloc[max(0, len(df) - PD_LOOKBACK)]
        fig.add_shape(type="rect", x0=left_x, x1=end_x, y0=pd_eq, y1=pd_high,
                      fillcolor=PREMIUM_COLOR, line=dict(width=0), layer="below")
        fig.add_shape(type="rect", x0=left_x, x1=end_x, y0=pd_low, y1=pd_eq,
                      fillcolor=DISCOUNT_COLOR, line=dict(width=0), layer="below")
        fig.add_shape(type="line", x0=left_x, x1=end_x, y0=pd_eq, y1=pd_eq,
                      line=dict(color=EQ_COLOR, width=EQ_WIDTH))
        fig.add_annotation(x=end_x, y=pd_eq, text="EQ", showarrow=False,
                           font=dict(color="#FFA500", size=10), xanchor="right")

    bos_width = 2 if is_htf else 1
    for b1, b2, lvl, is_bull in bos_lines:
        fig.add_shape(type="line", x0=df["timestamp"].iloc[b1], x1=df["timestamp"].iloc[b2],
                      y0=lvl, y1=lvl,
                      line=dict(color=(HTF_BULL_COLOR if is_htf else LTF_BULL_COLOR) if is_bull else BEAR_COLOR, width=bos_width))

    if is_ltf:
        for b1, b2, lvl, is_bull in bos_lines:
            mid = (b1 + b2) // 2
            col = LTF_BULL_COLOR if is_bull else BEAR_COLOR
            fig.add_annotation(x=df["timestamp"].iloc[mid], y=lvl, text="BOS",
                               showarrow=False, font=dict(color=col, size=8),
                               yshift=8 if is_bull else -8)

    for ob in internal_obs:
        col = LTF_BULL_COLOR if ob["dir"] == 1 else BEAR_COLOR
        fig.add_shape(type="rect", x0=df["timestamp"].iloc[ob["start_bar"]], x1=end_x,
                      y0=ob["bottom"], y1=ob["top"],
                      fillcolor="rgba(8,153,129,0.12)" if ob["dir"] == 1 else "rgba(242,54,69,0.12)",
                      line=dict(color=col, width=1))
        fig.add_annotation(x=end_x, y=(ob["top"] + ob["bottom"]) / 2,
                           text="Internal Bull OB" if ob["dir"] == 1 else "Internal Bear OB",
                           showarrow=False, font=dict(color=col, size=9), xanchor="right")

    for z in zones:
        col = LTF_BULL_COLOR if z["dir"] == 1 else BEAR_COLOR
        fill_ob = "rgba(8,153,129,0.15)" if z["dir"] == 1 else "rgba(242,54,69,0.15)"
        fig.add_shape(type="rect", x0=df["timestamp"].iloc[z["ob_start"]], x1=end_x,
                      y0=z["ob_bottom"], y1=z["ob_top"], fillcolor=fill_ob, line=dict(color=col, width=1.5))
        fig.add_annotation(x=end_x, y=(z["ob_top"] + z["ob_bottom"]) / 2,
                           text="Bullish OB" if z["dir"] == 1 else "Bearish OB",
                           showarrow=False, font=dict(color=col, size=10), xanchor="right")
        if z["has_fvg"]:
            fill_fvg = "rgba(8,153,129,0.25)" if z["dir"] == 1 else "rgba(242,54,69,0.25)"
            fig.add_shape(type="rect", x0=df["timestamp"].iloc[z["fvg_start"]], x1=end_x,
                          y0=z["fvg_bottom"], y1=z["fvg_top"], fillcolor=fill_fvg, line=dict(color=col, width=1.5))
            fig.add_annotation(x=end_x, y=(z["fvg_top"] + z["fvg_bottom"]) / 2,
                               text="Bullish FVG" if z["dir"] == 1 else "Bearish FVG",
                               showarrow=False, font=dict(color=col, size=9), xanchor="right")

    for ob in htf_obs:
        col = HTF_BULL_COLOR if ob["dir"] == 1 else BEAR_COLOR
        fill = "rgba(41,98,255,0.15)" if ob["dir"] == 1 else "rgba(242,54,69,0.15)"
        fig.add_shape(type="rect", x0=df["timestamp"].iloc[ob["start"]], x1=end_x,
                      y0=ob["bottom"], y1=ob["top"], fillcolor=fill,
                      line=dict(color=col, width=1.5, dash=None if not ob["isBreaker"] else "dot"))
        fig.add_annotation(x=end_x, y=(ob["top"] + ob["bottom"]) / 2,
                           text=ob["type"], showarrow=False, font=dict(color=col, size=10), xanchor="right")

    if is_ltf:
        for a_bar, b_bar, a_price, b_price, col in trend_lines[-1:]:
            fig.add_shape(type="line", x0=df["timestamp"].iloc[a_bar], x1=df["timestamp"].iloc[b_bar],
                          y0=a_price, y1=b_price, line=dict(color=col, width=3))
        for lv in liq_levels:
            if lv["removed"]: continue
            col = EQH_COLOR if lv["dir"] == 1 else EQL_COLOR
            end_bar = lv["sweep_bar"] if lv["swept"] and lv["sweep_bar"] is not None else len(df) - 1
            fig.add_shape(type="line", x0=df["timestamp"].iloc[lv["start_bar"]], x1=df["timestamp"].iloc[end_bar],
                          y0=lv["price"], y1=lv["price"], line=dict(color=col, width=LIQ_LINE_WIDTH))
            fig.add_annotation(x=df["timestamp"].iloc[end_bar], y=lv["price"],
                               text="EQH / BSL" if lv["dir"] == 1 else "EQL / SSL",
                               showarrow=False, font=dict(color=col, size=9),
                               yshift=8 if lv["dir"] == 1 else -8)
            if lv["swept"] and lv["sweep_bar"] is not None:
                fig.add_annotation(x=df["timestamp"].iloc[lv["sweep_bar"]], y=lv["price"],
                                   text="BSL swept" if lv["dir"] == 1 else "SSL swept",
                                   showarrow=True, arrowhead=2, ax=0, ay=-25 if lv["dir"] == 1 else 25,
                                   font=dict(color="white", size=8), bgcolor=col)

    for idx, conf in validated_long_idx:
        text = "VALID LONG" + (" + HTF CONFLUENCE" if conf else "")
        fig.add_annotation(x=df["timestamp"].iloc[idx], y=df["low"].iloc[idx],
                           text=text, showarrow=True, arrowhead=2,
                           font=dict(color="white", size=9), bgcolor=TREND_BULL, yshift=-20)
    for idx, conf in validated_short_idx:
        text = "VALID SHORT" + (" + HTF CONFLUENCE" if conf else "")
        fig.add_annotation(x=df["timestamp"].iloc[idx], y=df["high"].iloc[idx],
                           text=text, showarrow=True, arrowhead=2,
                           font=dict(color="white", size=9), bgcolor=TREND_BEAR, yshift=20)
    for idx in blocked_long_idx:
        fig.add_annotation(x=df["timestamp"].iloc[idx], y=df["low"].iloc[idx],
                           text="LONG BLOCKED\n(HTF Premium)", showarrow=True, arrowhead=2,
                           font=dict(color="white", size=8), bgcolor="#888888", yshift=-25)
    for idx in blocked_short_idx:
        fig.add_annotation(x=df["timestamp"].iloc[idx], y=df["high"].iloc[idx],
                           text="SHORT BLOCKED\n(HTF Discount)", showarrow=True, arrowhead=2,
                           font=dict(color="white", size=8), bgcolor="#888888", yshift=25)

    fig.add_hline(y=last_close, line_color="#ef5350",
                  annotation_text=f"{last_close:.2f}", annotation_position="top left")
    fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False,
                      height=650, margin=dict(l=10, r=10, t=30, b=10), showlegend=False)
    st.plotly_chart(fig, width="stretch")


# ==================== PAGE ROUTER ====================
if page == "Chart":
    render_chart()

elif page == "Signals":
    st.title("Signals")
    try:
        import worker
        state = worker.load_state()
        signals = state.get("signals", [])
        if not signals:
            st.info("No signals generated yet. Run a cycle in the Worker tab.")
        else:
            st.dataframe(pd.DataFrame(signals))
        if state.get("warnings"):
            st.warning("Warnings: " + " | ".join(state["warnings"]))
        st.caption(f"Last scan: {state.get('last_scan_utc', '—')} | Cycle: {state.get('cycle_count', 0)}")
    except Exception as e:
        st.error(f"Signals error: {e}")

elif page == "Worker":
    st.title("Worker / Executor")
    try:
        import worker
    except Exception as e:
        st.error(f"worker import failed: {e}")
        st.stop()

    st.success("worker.py loaded ✅")
    try:
        st.write("Active traders:", worker.discover_traders() or "⚠️ none — set AUTO_EXEC_USERS in secrets")
    except Exception as e:
        st.warning(f"discover_traders error: {e}")

    if st.button("▶ Run full cycle (scan + monitor + execute)"):
        with st.spinner("Running scan_once..."):
            try:
                state = worker.scan_once()
                st.success("Cycle completed ✅")
                st.json(state)
            except Exception as e:
                st.error(f"{type(e).__name__}: {e}")

    st.divider()
    if st.button("📨 Send test Telegram"):
        try:
            import worker as w
            w.send_telegram_alert(
                os.getenv("TELEGRAM_TOKEN"),
                os.getenv("TELEGRAM_CHAT_ID"),
                "Test alert from Destiny AI ✅",
            )
            st.success("Telegram send triggered — check your Telegram.")
        except Exception as e:
            st.error(f"Telegram error: {e}")

elif page == "Telegram":
    st.title("Telegram")
    token = os.getenv("TELEGRAM_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    st.write("Token:", "✅ present" if token else "❌ missing")
    st.write("Chat ID:", "✅ present" if chat_id else "❌ missing")
    if st.button("Send test message"):
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={"chat_id": chat_id, "text": "Test from Destiny AI ✅"},
                timeout=10,
            )
            st.write(r.json())
        except Exception as e:
            st.error(f"Telegram error: {e}")

elif page == "Account":
    st.title("Virtual Account")
    import broker

    username = os.getenv("AUTO_EXEC_USERS", "destiny").split(",")[0].strip() or "default"
    acct = broker.load_account(username)

    st.caption(f"Active account: {username}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Balance", f"${acct.balance:,.2f}")
    c2.metric("Open Positions", len(acct.positions))
    c3.metric("Closed Trades", len(acct.trade_history))

    st.subheader("Open Positions")
    if acct.positions:
        st.dataframe(pd.DataFrame([p.to_dict() for p in acct.positions]))
    else:
        st.info("No open positions.")

    st.subheader("Trade History")
    if acct.trade_history:
        st.dataframe(pd.DataFrame(acct.trade_history))
    else:
        st.info("No closed trades yet.")

    st.divider()
    st.subheader("⚡ Virtual Account Generator / Balance Manager")

    tab1, tab2, tab3, tab4 = st.tabs(["Create / Top-Up", "Set Balance", "Reset", "All Accounts"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            new_user = st.text_input("New account username", value="")
            start_bal = st.number_input("Starting balance ($)", min_value=100.0, value=10000.0, step=1000.0)
            if st.button("Create virtual account"):
                if not new_user.strip():
                    st.warning("Enter a username.")
                else:
                    broker.create_virtual_account(new_user.strip(), start_bal)
                    st.success(f"Account '{new_user}' created with ${start_bal:,.2f}")

        with col2:
            target_user = st.text_input("Account to top-up", value=username)
            topup_amt = st.number_input("Amount to add ($)", min_value=10.0, value=5000.0, step=500.0)
            if st.button("➕ Increase balance"):
                broker.increase_balance(target_user.strip(), topup_amt)
                st.success(f"Added ${topup_amt:,.2f} to '{target_user}'")

    with tab2:
        target_user2 = st.text_input("Account username", value=username, key="setbal_user")
        new_bal = st.number_input("New balance ($)", min_value=0.0, value=float(acct.balance), step=1000.0, key="setbal_amt")
        if st.button("Set balance"):
            broker.set_balance(target_user2.strip(), new_bal)
            st.success(f"Balance for '{target_user2}' set to ${new_bal:,.2f}")

    with tab3:
        target_user3 = st.text_input("Account to reset", value=username, key="reset_user")
        reset_bal = st.number_input("Reset starting balance ($)", min_value=100.0, value=10000.0, step=1000.0, key="reset_amt")
        if st.button("🔄 Reset account"):
            broker.reset_account(target_user3.strip(), reset_bal)
            st.success(f"Account '{target_user3}' reset to ${reset_bal:,.2f}")

    with tab4:
        accounts = broker.list_accounts()
        st.write("Accounts found:", accounts)
        if accounts:
            rows = []
            for u in accounts:
                a = broker.load_account(u)
                rows.append({
                    "username": a.username,
                    "balance": a.balance,
                    "starting_balance": a.starting_balance,
                    "open_positions": len(a.positions),
                    "closed_trades": len(a.trade_history),
                })
            st.dataframe(pd.DataFrame(rows))

elif page == "Settings":
    st.title("Settings")
    st.write("**Active configuration**")
    st.json({
        "AUTO_EXEC_USERS": os.getenv("AUTO_EXEC_USERS", ""),
        "TELEGRAM_TOKEN set": bool(os.getenv("TELEGRAM_TOKEN")),
        "TELEGRAM_CHAT_ID set": bool(os.getenv("TELEGRAM_CHAT_ID")),
        "TWELVE_DATA_API_KEY set": bool(os.getenv("TWELVE_DATA_API_KEY")),
        "TF_MAP": TF_MAP,
        "SYMBOL": SYMBOL,
        "INTERNAL_LOOKBACK": INTERNAL_LOOKBACK,
        "LIQ_SWING_LEN": LIQ_SWING_LEN,
        "EQUAL_TOL_ATR": EQUAL_TOL_ATR,
    })
