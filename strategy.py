from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import (
    SESSION_START_UTC, SESSION_END_UTC, USE_SESSION_FILTER,
    SL_ATR_BUFFER
)

# --- YOUR EXACT PINE SCRIPT SETTINGS ---
ATR_LENGTH = 14
VOLUME_PIVOT_LENGTH = 6    # <--- Changed to 6
SWEEP_LOOKBACK = 16        # <--- Changed to 16
RVOL_LENGTH = 20
MIN_RVOL = 1.0
DELTA_EMA_LENGTH = 8
MIN_DELTA = 0.25
RR_TARGET = 5.0            # 1:5 RR

@dataclass
class Zone:
    low: float
    high: float
    kind: str
    direction: int
    mitigated: bool = False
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
# 1. 4H ZONES (Using Volume Pivot 6 and CLOSE price)
# =====================================================================
def detect_4h_zones(df_4h: pd.DataFrame) -> list[Zone]:
    if len(df_4h) < VOLUME_PIVOT_LENGTH + 5: return []
    atr = _last_atr(df_4h)
    if atr <= 0: return []
    
    # We find pivots based on VOLUME (like your Pine Script ta.pivothigh(volume, length, length))
    highs, lows = _find_pivots(df_4h, VOLUME_PIVOT_LENGTH)
    zones = []
    
    # Bullish OB: hl2 (midpoint) to CLOSE
    if lows:
        # FIXED: Index is [0], Price is [1]
        p_low_idx, p_low = lows[-1][0], lows[-1][1]
        pivot_bar = df_4h.iloc[p_low_idx]
        # USE CLOSE INSTEAD OF LOW
        pivot_close = float(pivot_bar["Close"])
        hl2 = (pivot_bar["High"] + pivot_bar["Low"]) / 2.0
        zones.append(Zone(pivot_close, hl2, "bullish_ob", 1))
        
    # Bearish OB: CLOSE to hl2 (midpoint)
    if highs:
        # FIXED: Index is [0], Price is [1]
        p_high_idx, p_high = highs[-1][0], highs[-1][1]
        pivot_bar = df_4h.iloc[p_high_idx]
        # USE CLOSE INSTEAD OF HIGH
        pivot_close = float(pivot_bar["Close"])
        hl2 = (pivot_bar["High"] + pivot_bar["Low"]) / 2.0
        zones.append(Zone(hl2, pivot_close, "bearish_ob", -1))
        
    return zones

# =====================================================================
# 2. 15M SETUP (Sweep 16 + Volume/Delta Filter + BOS)
# =====================================================================
def detect_15m_setup(df_15m: pd.DataFrame, direction: int) -> dict | None:
    if len(df_15m) < SWEEP_LOOKBACK + 10: return None
    atr_val = _last_atr(df_15m)
    if atr_val <= 0: return None

    # 1. Volume & Delta (From your Pine Script)
    raw_delta = (df_15m["Close"] - df_15m["Open"]) / (df_15m["High"] - df_15m["Low"]).replace(0, np.nan)
    delta_proxy = raw_delta.ewm(span=DELTA_EMA_LENGTH, adjust=False).mean().fillna(0)
    avg_vol = df_15m["Volume"].rolling(RVOL_LENGTH).mean()
    rvol = (df_15m["Volume"] / avg_vol).fillna(1.0)
    
    current_rvol = float(rvol.iloc[-1])
    current_delta = float(delta_proxy.iloc[-1])
    
    # Filter Check
    if current_rvol < MIN_RVOL: return None
    if direction == 1 and current_delta < MIN_DELTA: return None
    if direction == -1 and current_delta > -MIN_DELTA: return None

    # 2. Liquidity Sweep (Using SWEEP_LOOKBACK = 16)
    prev_high = float(df_15m["High"].iloc[-SWEEP_LOOKBACK:-1].max())
    prev_low = float(df_15m["Low"].iloc[-SWEEP_LOOKBACK:-1].min())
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

    # 4. Order Block Creation (Scanning for minima/maxima)
    ob_low, ob_high = 0.0, 0.0
    ob_index = -1
    
    if direction == 1:
        # For bullish, find the lowest low (minima)
        for i in range(len(df_15m)-1, len(df_15m)-SWEEP_LOOKBACK, -1):
            if float(df_15m["Low"].iloc[i]) == df_15m["Low"].iloc[i-10:i].min():
                ob_low = float(df_15m["Low"].iloc[i])
                ob_high = float(df_15m["High"].iloc[i])
                ob_index = i
                break
    else:
        # For bearish, find the highest high (maxima)
        for i in range(len(df_15m)-1, len(df_15m)-SWEEP_LOOKBACK, -1):
            if float(df_15m["High"].iloc[i]) == df_15m["High"].iloc[i-10:i].max():
                ob_low = float(df_15m["Low"].iloc[i])
                ob_high = float(df_15m["High"].iloc[i])
                ob_index = i
                break
                
    if ob_low == 0.0 or ob_index == -1: return None

    # 5. 20% Mitigation Check
    ob_range = ob_high - ob_low
    if ob_range <= 0: return None
    
    mitigated = False
    for j in range(ob_index + 1, len(df_15m)):
        if direction == 1:
            if float(df_15m["Low"].iloc[j]) <= (ob_high - (ob_range * 0.20)):
                mitigated = True
                break
        else:
            if float(df_15m["High"].iloc[j]) >= (ob_low + (ob_range * 0.20)):
                mitigated = True
                break
                
    if not mitigated: return None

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
    df_15m = frames.get("15M")
    
    if any(df is None or df.empty for df in (df_4h, df_15m)):
        res.reason = "missing data"
        return res
        
    now = datetime.now(timezone.utc)
    if USE_SESSION_FILTER and not (SESSION_START_UTC <= now.hour < SESSION_END_UTC):
        res.reason = "outside session"
        return res

    # 1. 4H Bias
    zones_4h = detect_4h_zones(df_4h)
    if not zones_4h:
        res.reason = "no 4H zones"
        return res
        
    current_price = float(df_15m["Close"].iloc[-1])
    closest_zone = min(zones_4h, key=lambda z: min(abs(current_price - z.low), abs(current_price - z.high)))
    res.bias_4h = closest_zone.direction
    
    # 2. 15M Setup
    res.setup_15m = detect_15m_setup(df_15m, res.bias_4h)
    if not res.setup_15m:
        res.reason = "no 15M setup (sweep/BOS/OB/Mitigation)"
        return res

    # 3. Generate Signal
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
        reason="4H OB + 15M Sweep/BOS/OB/Mitigation",
        bar_time=str(df_15m.index[-1]),
        htf_bias="BULLISH" if res.bias_4h == 1 else "BEARISH", 
        location=loc, 
        sweep="15M SWEEP", 
        setup="15M OB (20% Mitigated)"
    )
    res.reason = "VALID"
    return res
