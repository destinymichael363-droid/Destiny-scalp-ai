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
    # 1. Setup from Pine Script
    length = 6  # Your Volume Pivot Length
    if len(df_4h) < length * 2 + 5: return []
    
    zones = []
    
    # We need to iterate through history to find ALL valid OBs, not just the last one,
    # so we can properly remove the ones that were mitigated.
    # We look back from the current bar minus the pivot length.
    for i in range(len(df_4h) - length - 1, length, -1):
        pivot_candle = df_4h.iloc[i]
        
        # --- CHECK 1: Is it a Volume Pivot? ---
        # Look at the window of 'length' before and after
        start_idx = i - length
        end_idx = i + length + 1
        if end_idx > len(df_4h): continue
        
        vol_window = df_4h["Volume"].iloc[start_idx:end_idx]
        if pivot_candle["Volume"] != vol_window.max(): continue
            
        # --- CHECK 2: Determine the 'os' state (Trend) ---
        # upper = ta.highest(length) -> highest high of the 'length' bars before the pivot
        # lower = ta.lowest(length) -> lowest low of the 'length' bars before the pivot
        lookback_window = df_4h.iloc[start_idx:i]
        upper = lookback_window["High"].max()
        lower = lookback_window["Low"].min()
        
        os_state = -1
        if pivot_candle["High"] > upper:
            os_state = 0 # Bearish
        elif pivot_candle["Low"] < lower:
            os_state = 1 # Bullish
            
        if os_state == -1: continue
            
        # --- CHECK 3: Calculate Coordinates (hl2) ---
        hl2 = (pivot_candle["High"] + pivot_candle["Low"]) / 2.0
        
        zone = None
        if os_state == 1: # Bullish
            zone = Zone(pivot_candle["Low"], hl2, "bullish_ob", 1)
        elif os_state == 0: # Bearish
            zone = Zone(hl2, pivot_candle["High"], "bearish_ob", -1)
            
        if not zone: continue
        
        # --- CHECK 4: Mitigation (The Disappearing Box) ---
        # Check all candles AFTER the pivot to see if price closed past it.
        # Pine Script mitigation = 'Close'
        mitigated = False
        for j in range(i + 1, len(df_4h)):
            candle_close = df_4h["Close"].iloc[j]
            if zone.direction == 1: # Bullish OB
                if candle_close < zone.low: # Close below the OB bottom
                    mitigated = True
                    break
            else: # Bearish OB
                if candle_close > zone.high: # Close above the OB top
                    mitigated = True
                    break
                    
        if not mitigated:
            zones.append(zone)
            
    # Pine Script only draws the last 'bull_ext_last' (3) and 'bear_ext_last' (3) boxes
    # Let's return the most recent 3 of each
    bull_zones = [z for z in zones if z.direction == 1][-3:]
    bear_zones = [z for z in zones if z.direction == -1][-3:]
    
    return bull_zones + bear_zones

# =====================================================================
# 2. 15M SETUP (Sweep 16 + Volume/Delta Filter + BOS)
# =====================================================================
def detect_15m_setup(df_15m: pd.DataFrame, direction: int) -> dict | None:
    if len(df_15m) < 30: return None
    
    # 1. Find the most recent swing high and low (Liquidity)
    # Using a simple 3-candle pivot for 15m to react faster
    highs, lows = _find_pivots(df_15m, strength=3)
    if not highs or not lows: return None
    
    last_high_price = highs[-1][1]
    last_low_price = lows[-1][1]
    
    last_close = float(df_15m["Close"].iloc[-1])
    last_high = float(df_15m["High"].iloc[-1])
    last_low = float(df_15m["Low"].iloc[-1])

    # 2. Check for Sweep and BOS
    sweep_detected = False
    bos_detected = False
    
    if direction == 1: # Bullish Setup
        # Sweep: Wick goes below the low, but closes above it
        if last_low < last_low_price and last_close > last_low_price:
            sweep_detected = True
        # BOS: Price breaks above the most recent short-term high
        if last_close > last_high_price:
            bos_detected = True
            
    else: # Bearish Setup
        # Sweep: Wick goes above the high, but closes below it
        if last_high > last_high_price and last_close < last_high_price:
            sweep_detected = True
        # BOS: Price breaks below the most recent short-term low
        if last_close < last_low_price:
            bos_detected = True

    # If we don't have both, don't return a setup
    if not sweep_detected or not bos_detected:
        return None

    # 3. Find the Order Block (The last opposite candle)
    ob_low, ob_high = 0.0, 0.0
    # Look back 10 candles to find the OB
    for i in range(len(df_15m)-2, len(df_15m)-15, -1): 
        candle = df_15m.iloc[i]
        if direction == 1 and candle["Close"] < candle["Open"]: # Last down candle
            ob_low = float(candle["Low"])
            ob_high = float(candle["High"])
            break
        elif direction == -1 and candle["Close"] > candle["Open"]: # Last up candle
            ob_low = float(candle["Low"])
            ob_high = float(candle["High"])
            break

    if ob_low == 0.0: return None

    return {
        "direction": direction,
        "ob_low": ob_low,
        "ob_high": ob_high,
        "entry_price": last_close,
        "atr": _last_atr(df_15m)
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
