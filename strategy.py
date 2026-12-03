from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import os

from config import (
    SESSION_START_UTC, SESSION_END_UTC, USE_SESSION_FILTER,
    SL_ATR_BUFFER
)

# HARDCODED SETTINGS FROM YOUR PINE SCRIPTS
ATR_LENGTH = 14
OB_LENGTH = 10
BOS_SWEEP_LOOKBACK = 20
RVOL_LENGTH = 20
MIN_RVOL = 1.0
DELTA_EMA_LENGTH = 8
MIN_DELTA = 0.25

# YOUR NEW RR TARGET (1:5)
RR_TARGET = 5.0 

@dataclass
class Zone:
    low: float
    high: float
    kind: str
    direction: int
    @property
    def midpoint(self) -> float: return (self.low + self.high) / 2.0

@dataclass
class StrategySignal:
    symbol: str
    direction: str
    entry: float
    stop_loss: float
    take_profit: float
    rr_ratio: float
    reason: str
    bar_time: str
    htf_bias: str = ""
    location: str = ""
    sweep: str = ""
    setup: str = ""

@dataclass
class MarketAnalysis:
    symbol: str
    frames: dict
    bias_4h: int = 0
    setup_15m: dict | None = None
    signal: StrategySignal | None = None
    reason: str = ""

def _atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> pd.Series:
    if df.empty: return pd.Series(dtype=float)
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0/length, adjust=False, min_periods=1).mean()

def _last_atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> float:
    s = _atr(df, length)
    return float(s.iloc[-1]) if not s.empty and pd.notna(s.iloc[-1]) else 0.0

def _find_pivots(df: pd.DataFrame, strength: int) -> tuple[list, list]:
    highs, lows = [], []
    if len(df) < 2 * strength + 1: return highs, lows
    h, l = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    for i in range(strength, len(df) - strength):
        hw, lw = h[i-strength:i+strength+1], l[i-strength:i+strength+1]
        if h[i] == hw.max() and (hw == h[i]).sum() == 1: highs.append((i, float(h[i])))
        if l[i] == lw.min() and (lw == l[i]).sum() == 1: lows.append((i, float(l[i])))
    return highs, lows

# =====================================================================
# 1. 4H MAJOR ZONES (Order Block Detector)
# =====================================================================
def detect_4h_zones(df_4h: pd.DataFrame) -> list[Zone]:
    if len(df_4h) < OB_LENGTH + 5: return []
    atr = _last_atr(df_4h)
    if atr <= 0: return []
    
    highs, lows = _find_pivots(df_4h, OB_LENGTH)
    zones = []
    
    # Bullish OB (Low of the swing)
    if lows:
        p_low = lows[-1][1]
        zones.append(Zone(p_low, p_low + (atr * 0.5), "bullish_ob", 1))
    # Bearish OB (High of the swing)
    if highs:
        p_high = highs[-1][1]
        zones.append(Zone(p_high - (atr * 0.5), p_high, "bearish_ob", -1))
        
    return zones

# =====================================================================
# 2. 15M BOS, SWEEP, AND OB DETECTION
# =====================================================================
def detect_15m_setup(df_15m: pd.DataFrame, direction: int) -> dict | None:
    if len(df_15m) < BOS_SWEEP_LOOKBACK + 10: return None
    atr_val = _last_atr(df_15m)
    if atr_val <= 0: return None

    # 1. Volume / Delta Proxy
    raw_delta = (df_15m["Close"] - df_15m["Open"]) / (df_15m["High"] - df_15m["Low"]).replace(0, np.nan)
    delta_proxy = raw_delta.ewm(span=DELTA_EMA_LENGTH, adjust=False).mean().fillna(0)
    avg_vol = df_15m["Volume"].rolling(RVOL_LENGTH).mean()
    rvol = (df_15m["Volume"] / avg_vol).fillna(1.0)
    
    current_rvol = float(rvol.iloc[-1])
    current_delta = float(delta_proxy.iloc[-1])
    
    if current_rvol < MIN_RVOL: return None
    if direction == 1 and current_delta < MIN_DELTA: return None
    if direction == -1 and current_delta > -MIN_DELTA: return None

    # 2. Liquidity Sweep (Pine Script logic)
    prev_high = float(df_15m["High"].iloc[-BOS_SWEEP_LOOKBACK:-1].max())
    prev_low = float(df_15m["Low"].iloc[-BOS_SWEEP_LOOKBACK:-1].min())
    last_close = float(df_15m["Close"].iloc[-1])
    last_high = float(df_15m["High"].iloc[-1])
    last_low = float(df_15m["Low"].iloc[-1])

    sweep = False
    if direction == 1 and last_low < prev_low and last_close > prev_low:
        sweep = True
    if direction == -1 and last_high > prev_high and last_close < prev_high:
        sweep = True
        
    if not sweep: return None

    # 3. BOS Detection
    highs, lows = _find_pivots(df_15m, 5)
    bos_dir = 0
    if direction == 1:
        for _, p_px in highs[-5:]:
            if last_close > p_px: bos_dir = 1; break
    if direction == -1:
        for _, p_px in lows[-5:]:
            if last_close < p_px: bos_dir = -1; break
            
    if bos_dir == 0 or bos_dir != direction: return None

    # 4. Order Block (The last opposite candle before the BOS)
    ob_low, ob_high = 0.0, 0.0
    if direction == 1:
        for i in range(len(df_15m)-1, len(df_15m)-BOS_SWEEP_LOOKBACK, -1):
            if float(df_15m["Close"].iloc[i]) < float(df_15m["Open"].iloc[i]): # Bearish candle
                ob_low = float(df_15m["Low"].iloc[i])
                ob_high = float(df_15m["High"].iloc[i])
                break
    else:
        for i in range(len(df_15m)-1, len(df_15m)-BOS_SWEEP_LOOKBACK, -1):
            if float(df_15m["Close"].iloc[i]) > float(df_15m["Open"].iloc[i]): # Bullish candle
                ob_low = float(df_15m["Low"].iloc[i])
                ob_high = float(df_15m["High"].iloc[i])
                break
                
    if ob_low == 0.0: return None

    return {
        "direction": bos_dir,
        "ob_low": ob_low,
        "ob_high": ob_high,
        "entry_price": last_close,
        "atr": atr_val
    }

# =====================================================================
# 3. MAIN ANALYSIS ENGINE
# =====================================================================
def analyze_market(symbol: str, frames: dict) -> MarketAnalysis:
    res = MarketAnalysis(symbol, frames)
    
    df_4h = frames.get("4H")
    df_1h = frames.get("1H")
    df_15m = frames.get("15M")
    
    if any(df is None or df.empty for df in (df_4h, df_1h, df_15m)):
        res.reason = "missing data"
        return res
        
    now = datetime.now(timezone.utc)
    if USE_SESSION_FILTER and not (SESSION_START_UTC <= now.hour < SESSION_END_UTC):
        res.reason = "outside session"
        return res

    # 1. Identify 4H Zones and 1H Bias
    zones_4h = detect_4h_zones(df_4h)
    if not zones_4h:
        res.reason = "no 4H zones"
        return res
        
    # Determine HTF Bias from the 4H zones
    # If price is closer to a bearish OB, we look for shorts. If closer to bullish, longs.
    current_price = float(df_15m["Close"].iloc[-1])
    closest_zone = min(zones_4h, key=lambda z: min(abs(current_price - z.low), abs(current_price - z.high)))
    res.bias_4h = closest_zone.direction
    
    # 2. Look for 15M Setup in the direction of the 4H zone
    res.setup_15m = detect_15m_setup(df_15m, res.bias_4h)
    if not res.setup_15m:
        res.reason = "no 15M sweep/BOS/OB setup"
        return res

    # 3. Generate Signal with 1:5 RR
    sl_dist = res.setup_15m["atr"] * SL_ATR_BUFFER
    if res.bias_4h == 1:
        sl = res.setup_15m["ob_low"] - sl_dist
        tp = current_price + abs(current_price - sl) * RR_TARGET
        side = "LONG"
    else:
        sl = res.setup_15m["ob_high"] + sl_dist
        tp = current_price - abs(sl - current_price) * RR_TARGET
        side = "SHORT"

    loc = "4H Bullish Zone" if res.bias_4h == 1 else "4H Bearish Zone"
    
    res.signal = StrategySignal(
        symbol=symbol, 
        direction=side, 
        entry=round(current_price, 5), 
        stop_loss=round(sl, 5), 
        take_profit=round(tp, 5), 
        rr_ratio=RR_TARGET,
        reason="4H OB + 15M Sweep/BOS/OB",
        bar_time=str(df_15m.index[-1]),
        htf_bias="BULLISH" if res.bias_4h == 1 else "BEARISH", 
        location=loc, 
        sweep="15M SWEEP", 
        setup="15M OB + BOS"
    )
    res.reason = "VALID"
    return res
