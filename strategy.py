from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import (
    SESSION_START_UTC, SESSION_END_UTC, USE_SESSION_FILTER,
    RR_TARGET, SL_ATR_BUFFER
)

# HARDCODED SETTINGS (To prevent ImportErrors)
ATR_LENGTH = 14
SR_LENGTH = 8
OB_LOOKBACK = 20
MIN_OB_ATR = 0.35
MIN_DISPLACEMENT_ATR = 0.80
MIN_CLOSE_LOCATION = 0.65
MIN_FVG_ATR = 0.20
USE_VOLUME_FILTER = True
VOLUME_LENGTH = 20
MIN_FVG_VOLUME_RATIO = 1.5
PIVOT_TREND_LENGTH = 24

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
    bias_1h: int = 0
    premium_discount: dict = field(default_factory=dict)
    area_4h: list[Zone] = field(default_factory=list)
    valid_sweeps: list[dict] = field(default_factory=list)
    setup_1m: dict | None = None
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
# 1. MAJOR S/R LEVELS
# =====================================================================
def detect_sr_zones(df: pd.DataFrame, length=SR_LENGTH) -> list[Zone]:
    if len(df) < 2 * length + 1: return []
    atr = _last_atr(df)
    if atr <= 0: return []
    highs, lows = _find_pivots(df, length)
    zones = []
    if highs:
        p_high = highs[-1][1]
        zones.append(Zone(p_high - atr, p_high, "resistance", -1))
    if lows:
        p_low = lows[-1][1]
        zones.append(Zone(p_low, p_low + atr, "support", 1))
    return zones

def detect_dominant_trend(df: pd.DataFrame) -> int:
    highs, lows = _find_pivots(df, PIVOT_TREND_LENGTH)
    if len(highs) < 2 or len(lows) < 2: return 0
    if highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]: return 1
    if highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]: return -1
    return 0

def detect_premium_discount(df: pd.DataFrame) -> dict:
    highs, lows = _find_pivots(df, 5)
    if not highs or not lows: return {}
    h, l = highs[-1][1], lows[-1][1]
    if h <= l: return {}
    return {"low": l, "mid": (h+l)/2.0, "high": h}

# =====================================================================
# 2. LIQUIDITY SWEEP
# =====================================================================
def detect_liquidity_sweep(df: pd.DataFrame, sr_zones: list[Zone], direction: int) -> bool:
    if len(df) < 5 or not sr_zones: return False
    last_close = float(df["Close"].iloc[-1])
    last_high = float(df["High"].iloc[-1])
    last_low = float(df["Low"].iloc[-1])
    
    in_zone = any((last_low <= z.high and last_high >= z.low) for z in sr_zones)
    if not in_zone: return False

    highs, lows = _find_pivots(df, 3)
    if direction == 1:
        for _, p_px in lows[-5:]:
            if last_low < p_px and last_close > p_px: return True
    elif direction == -1:
        for _, p_px in highs[-5:]:
            if last_high > p_px and last_close < p_px: return True
    return False

# =====================================================================
# 3. 1M BOS + OB + FVG OVERLAP (Entry)
# =====================================================================
def find_1m_ob_fvg_overlap(df_1m: pd.DataFrame, direction: int) -> dict | None:
    if len(df_1m) < OB_LOOKBACK + 10: return None
    atr_val = _last_atr(df_1m)
    if atr_val <= 0: return None
    
    avg_vol = df_1m["Volume"].rolling(VOLUME_LENGTH).mean()
    highs, lows = _find_pivots(df_1m, 3)
    close, prev = float(df_1m["Close"].iloc[-1]), float(df_1m["Close"].iloc[-2])
    
    bos_dir = 0
    if highs and close > highs[-1][1] and prev <= highs[-1][1]: bos_dir = 1
    elif lows and close < lows[-1][1] and prev >= lows[-1][1]: bos_dir = -1
    
    if bos_dir == 0 or bos_dir != direction: return None

    o, h, l, c = float(df_1m["Open"].iloc[-1]), float(df_1m["High"].iloc[-1]), float(df_1m["Low"].iloc[-1]), float(df_1m["Close"].iloc[-1])
    candle_range = h - l
    if candle_range == 0: return None
    body = abs(c - o)
    if body < atr_val * MIN_DISPLACEMENT_ATR: return None
    if bos_dir == 1 and (c - l) / candle_range < MIN_CLOSE_LOCATION: return None
    if bos_dir == -1 and (h - c) / candle_range < MIN_CLOSE_LOCATION: return None

    ob = None
    for i in range(len(df_1m)-2, max(len(df_1m)-OB_LOOKBACK, -1), -1):
        co, cc, ch, cl = float(df_1m["Open"].iloc[i]), float(df_1m["Close"].iloc[i]), float(df_1m["High"].iloc[i]), float(df_1m["Low"].iloc[i])
        if (ch - cl) >= atr_val * MIN_OB_ATR:
            if bos_dir == 1 and cc < co: ob = (cl, ch); break
            if bos_dir == -1 and cc > co: ob = (cl, ch); break
    if not ob: return None

    fvg = None
    c3_high, c3_low = float(df_1m["High"].iloc[-3]), float(df_1m["Low"].iloc[-3])
    if bos_dir == 1 and l > c3_high and (l - c3_high) >= atr_val * MIN_FVG_ATR: fvg = (c3_high, l)
    if bos_dir == -1 and c3_low > h and (c3_low - h) >= atr_val * MIN_FVG_ATR: fvg = (h, c3_low)
    if not fvg: return None

    overlap_low = max(ob[0], fvg[0])
    overlap_high = min(ob[1], fvg[1])
    if overlap_low >= overlap_high: return None

    if USE_VOLUME_FILTER:
        current_vol = float(df_1m["Volume"].iloc[-1])
        avg = float(avg_vol.iloc[-1]) if not avg_vol.empty else 0
        if avg > 0 and current_vol < (avg * MIN_FVG_VOLUME_RATIO): return None

    return {
        "direction": bos_dir, 
        "ob_low": ob[0], "ob_high": ob[1],
        "fvg_low": fvg[0], "fvg_high": fvg[1], 
        "overlap_low": overlap_low, "overlap_high": overlap_high,
        "bos_level": highs[-1][1] if bos_dir == 1 else lows[-1][1],
        "created_time": df_1m.index[-1], "atr": atr_val
    }

# =====================================================================
# 4. NEW: 15M OPPOSING ZONE CONFLICT FILTER
# =====================================================================
def detect_opposing_zone(df_15m: pd.DataFrame, direction: int) -> bool:
    """
    Checks if there is a valid 15M OB or FVG in the opposite direction
    blocking the trade.
    """
    if len(df_15m) < 20: return False
    atr_val = _last_atr(df_15m)
    if atr_val <= 0: return False

    current_price = float(df_15m["Close"].iloc[-1])
    
    # Find recent pivots to determine BOS
    highs, lows = _find_pivots(df_15m, 3)
    
    # If we are LONG (direction==1), we look for a Bearish 15M OB/FVG ABOVE us
    if direction == 1:
        # Check for Bearish FVG (Price gaps down)
        for i in range(len(df_15m)-3, len(df_15m)-15, -1):
            if i < 2: break
            c1_low = float(df_15m["Low"].iloc[i])
            c3_high = float(df_15m["High"].iloc[i-2])
            if c1_low > c3_high and (c1_low - c3_high) >= atr_val * MIN_FVG_ATR:
                # If this bearish FVG is above current price, it's a conflict
                if c3_high > current_price: 
                    return True
                    
    # If we are SHORT (direction==-1), we look for a Bullish 15M OB/FVG BELOW us
    elif direction == -1:
        # Check for Bullish FVG (Price gaps up)
        for i in range(len(df_15m)-3, len(df_15m)-15, -1):
            if i < 2: break
            c1_high = float(df_15m["High"].iloc[i])
            c3_low = float(df_15m["Low"].iloc[i-2])
            if c1_high < c3_low and (c3_low - c1_high) >= atr_val * MIN_FVG_ATR:
                # If this bullish FVG is below current price, it's a conflict
                if c1_high < current_price:
                    return True
                    
    return False

# =====================================================================
# 5. MAIN ANALYSIS ENGINE
# =====================================================================
def analyze_market(symbol: str, frames: dict) -> MarketAnalysis:
    res = MarketAnalysis(symbol, frames)
    
    df_4h = frames.get("4H")
    df_1h = frames.get("1H")
    df_15m = frames.get("15M")
    df_5m = frames.get("5M")
    df_1m = frames.get("1M")
    
    if any(df is None or df.empty for df in (df_4h, df_1h, df_15m, df_5m, df_1m)):
        res.reason = "missing data"
        return res
        
    now = datetime.now(timezone.utc)
    if USE_SESSION_FILTER and not (SESSION_START_UTC <= now.hour < SESSION_END_UTC):
        res.reason = "outside session"
        return res

    # 1. 1H Trend
    res.bias_1h = detect_dominant_trend(df_1h)
    if res.bias_1h == 0: 
        res.reason = "1H neutral/choppy"
        return res
        
    # 2. Major S/R Zones (15M, 1H, 4H only - No 5M here)
    zones_4h = detect_sr_zones(df_4h)
    zones_1h = detect_sr_zones(df_1h)
    zones_15m = detect_sr_zones(df_15m)
    major_sr_zones = zones_4h + zones_1h + zones_15m
    
    # 3. Minor S/R Zones (5M only)
    minor_sr_zones = detect_sr_zones(df_5m)
    
    # 4. Premium/Discount
    res.premium_discount = detect_premium_discount(df_1h)
    
    # 5. THE 1M TRIGGER
    # We look for a sweep on the 1M chart of the MINOR (5M) zones OR MAJOR zones
    # to catch the precise reversal.
    all_zones_for_sweep = major_sr_zones + minor_sr_zones
    
    # Check if the 1M chart just swept one of the S/R levels
    sweep_1m = detect_liquidity_sweep(df_1m, all_zones_for_sweep, res.bias_1h)
    
    # We also still check if the 15M/5M swept a major level, just to filter out bad trades
    sweep_15m = detect_liquidity_sweep(df_15m, major_sr_zones, res.bias_1h)
    
    if not (sweep_1m or sweep_15m):
        res.reason = "no 1M/15M sweep at S/R"
        return res
        
    # 6. 1M OB/FVG Overlap Entry (After the sweep)
    res.setup_1m = find_1m_ob_fvg_overlap(df_1m, res.bias_1h)
    if not res.setup_1m:
        res.reason = "no 1M OB+FVG overlap after sweep"
        return res
        
    # 7. 15M CONFLICT FILTER (No flips, avoid opposing zones)
    if detect_opposing_zone(df_15m, res.bias_1h):
        res.reason = "conflicting 15M opposing zone"
        return res
        
    # 8. Final Checks
    price = float(df_1m["Close"].iloc[-1])
    mid = res.premium_discount.get("mid", price)
    
    if res.bias_1h == 1 and price > mid:
        res.reason = "long not in discount"
        return res
    if res.bias_1h == -1 and price < mid:
        res.reason = "short not in premium"
        return res

    sl_dist = res.setup_1m["atr"] * SL_ATR_BUFFER
    if res.bias_1h == 1:
        sl = res.setup_1m["overlap_low"] - sl_dist
        tp = price + abs(price - sl) * RR_TARGET
        side = "LONG"
    else:
        sl = res.setup_1m["overlap_high"] + sl_dist
        tp = price - abs(sl - price) * RR_TARGET
        side = "SHORT"

    loc = "DISCOUNT" if res.bias_1h == 1 else "PREMIUM"
    
    res.signal = StrategySignal(
        symbol=symbol, 
        direction=side, 
        entry=round(price, 5), 
        stop_loss=round(sl, 5), 
        take_profit=round(tp, 5), 
        rr_ratio=RR_TARGET,
        reason="Major S/R + 1M Sweep + 1M OB/FVG",
        bar_time=str(df_1m.index[-1]),
        htf_bias="BULLISH" if res.bias_1h == 1 else "BEARISH", 
        location=loc, 
        sweep="1M SWEEP", 
        setup="1M OB+FVG Overlap"
    )
    res.reason = "VALID"
    return res
        
    # 2. Major S/R Zones
    zones_4h = detect_sr_zones(df_4h)
    zones_1h = detect_sr_zones(df_1h)
    zones_15m = detect_sr_zones(df_15m)
    all_sr_zones = zones_4h + zones_1h + zones_15m
    
    # 3. Premium/Discount
    res.premium_discount = detect_premium_discount(df_1h)
    
    # 4. Liquidity Sweep
    sweep_15m = detect_liquidity_sweep(df_15m, all_sr_zones, res.bias_1h)
    sweep_5m = detect_liquidity_sweep(df_5m, all_sr_zones, res.bias_1h)
    
    if not (sweep_15m or sweep_5m):
        res.reason = "no liquidity sweep at S/R"
        return res
        
    # 5. 1M OB/FVG Overlap Entry
    res.setup_1m = find_1m_ob_fvg_overlap(df_1m, res.bias_1h)
    if not res.setup_1m:
        res.reason = "no 1M OB+FVG overlap"
        return res
        
    # 6. 15M CONFLICT FILTER (The new protection)
    if detect_opposing_zone(df_15m, res.bias_1h):
        res.reason = "conflicting 15M opposing zone"
        return res
        
    # 7. Final Checks
    price = float(df_1m["Close"].iloc[-1])
    mid = res.premium_discount.get("mid", price)
    
    if res.bias_1h == 1 and price > mid:
        res.reason = "long not in discount"
        return res
    if res.bias_1h == -1 and price < mid:
        res.reason = "short not in premium"
        return res

    sl_dist = res.setup_1m["atr"] * SL_ATR_BUFFER
    if res.bias_1h == 1:
        sl = res.setup_1m["overlap_low"] - sl_dist
        tp = price + abs(price - sl) * RR_TARGET
        side = "LONG"
    else:
        sl = res.setup_1m["overlap_high"] + sl_dist
        tp = price - abs(sl - price) * RR_TARGET
        side = "SHORT"

    loc = "DISCOUNT" if res.bias_1h == 1 else "PREMIUM"
    
    res.signal = StrategySignal(
        symbol=symbol, 
        direction=side, 
        entry=round(price, 5), 
        stop_loss=round(sl, 5), 
        take_profit=round(tp, 5), 
        rr_ratio=RR_TARGET,
        reason="1H Trend + S/R Sweep + 1M OB/FVG",
        bar_time=str(df_1m.index[-1]),
        htf_bias="BULLISH" if res.bias_1h == 1 else "BEARISH", 
        location=loc, 
        sweep="SWEEP", 
        setup="1M OB+FVG Overlap"
    )
    res.reason = "VALID"
    return res
