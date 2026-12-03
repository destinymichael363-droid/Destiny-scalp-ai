from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import os

from config import (
    SESSION_START_UTC, SESSION_END_UTC, USE_SESSION_FILTER,
    RR_TARGET, SL_ATR_BUFFER
)

# HARDCODED SETTINGS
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
def detect_liquidity_sweep(df: pd.DataFrame, sr_zones: list[Zone], direction: int) -> int | None:
    if len(df) < 5 or not sr_zones: return None
    last_close = float(df["Close"].iloc[-1])
    last_high = float(df["High"].iloc[-1])
    last_low = float(df["Low"].iloc[-1])
    
    in_zone = any((last_low <= z.high and last_high >= z.low) for z in sr_zones)
    if not in_zone: return None

    highs, lows = _find_pivots(df, 3)
    if direction == 1:
        for p_idx, p_px in lows[-5:]:
            if last_low < p_px and last_close > p_px: 
                return len(df) - 1
    elif direction == -1:
        for p_idx, p_px in highs[-5:]:
            if last_high > p_px and last_close < p_px: 
                return len(df) - 1
    return None

# =====================================================================
# 3. 1M BOS + OB + FVG OVERLAP (1st or 2nd only)
# =====================================================================
def find_1m_ob_fvg_overlap(df_1m: pd.DataFrame, direction: int, last_sweep_bar: int) -> dict | None:
    if len(df_1m) < OB_LOOKBACK + 10: return None
    atr_val = _last_atr(df_1m)
    if atr_val <= 0: return None
    
    avg_vol = df_1m["Volume"].rolling(VOLUME_LENGTH).mean()
    highs, lows = _find_pivots(df_1m, 3)
    
    scan_start = max(last_sweep_bar + 1, len(df_1m) - OB_LOOKBACK)
    
    fvg_count = 0
    last_valid_ob_fvg = None
    
    for i in range(scan_start, len(df_1m) - 2):
        close = float(df_1m["Close"].iloc[i])
        prev_close = float(df_1m["Close"].iloc[i-1])
        
        bos_dir = 0
        for _, p_px in highs[-5:]:
            if close > p_px and prev_close <= p_px: bos_dir = 1; break
        for _, p_px in lows[-5:]:
            if close < p_px and prev_close >= p_px: bos_dir = -1; break
            
        if bos_dir == 0 or bos_dir != direction: continue

        o, h, l, c = float(df_1m["Open"].iloc[i]), float(df_1m["High"].iloc[i]), float(df_1m["Low"].iloc[i]), float(df_1m["Close"].iloc[i])
        candle_range = h - l
        if candle_range == 0: continue
        body = abs(c - o)
        
        if body < atr_val * MIN_DISPLACEMENT_ATR: continue
        if bos_dir == 1 and (c - l) / candle_range < MIN_CLOSE_LOCATION: continue
        if bos_dir == -1 and (h - c) / candle_range < MIN_CLOSE_LOCATION: continue

        ob = None
        for j in range(i-1, max(i-OB_LOOKBACK, -1), -1):
            co, cc, ch, cl = float(df_1m["Open"].iloc[j]), float(df_1m["Close"].iloc[j]), float(df_1m["High"].iloc[j]), float(df_1m["Low"].iloc[j])
            if (ch - cl) >= atr_val * MIN_OB_ATR:
                if bos_dir == 1 and cc < co: ob = (cl, ch); break
                if bos_dir == -1 and cc > co: ob = (cl, ch); break
        if not ob: continue

        fvg = None
        if i >= 2:
            c3_high, c3_low = float(df_1m["High"].iloc[i-2]), float(df_1m["Low"].iloc[i-2])
            if bos_dir == 1 and l > c3_high and (l - c3_high) >= atr_val * MIN_FVG_ATR: fvg = (c3_high, l)
            if bos_dir == -1 and c3_low > h and (c3_low - h) >= atr_val * MIN_FVG_ATR: fvg = (h, c3_low)
        if not fvg: continue

        overlap_low = max(ob[0], fvg[0])
        overlap_high = min(ob[1], fvg[1])
        if overlap_low >= overlap_high: continue

        if USE_VOLUME_FILTER:
            current_vol = float(df_1m["Volume"].iloc[i])
            avg = float(avg_vol.iloc[i]) if not avg_vol.empty else 0
            if avg > 0 and current_vol < (avg * MIN_FVG_VOLUME_RATIO): continue

        fvg_count += 1
        
        if fvg_count <= 2:
            last_valid_ob_fvg = {
                "direction": bos_dir, 
                "ob_low": ob[0], "ob_high": ob[1],
                "fvg_low": fvg[0], "fvg_high": fvg[1], 
                "overlap_low": overlap_low, "overlap_high": overlap_high,
                "created_time": df_1m.index[i], "atr": atr_val,
                "fvg_number": fvg_count
            }
        else:
            return None

    return last_valid_ob_fvg

# =====================================================================
# 4. 15M OPPOSING ZONE FILTER
# =====================================================================
def detect_opposing_zone(df_15m: pd.DataFrame, direction: int) -> bool:
    if len(df_15m) < 20: return False
    atr_val = _last_atr(df_15m)
    if atr_val <= 0: return False
    current_price = float(df_15m["Close"].iloc[-1])
    
    if direction == 1:
        for i in range(len(df_15m)-3, len(df_15m)-15, -1):
            if i < 2: break
            c1_low = float(df_15m["Low"].iloc[i])
            c3_high = float(df_15m["High"].iloc[i-2])
            if c1_low > c3_high and (c1_low - c3_high) >= atr_val * MIN_FVG_ATR:
                if c3_high > current_price: return True
    elif direction == -1:
        for i in range(len(df_15m)-3, len(df_15m)-15, -1):
            if i < 2: break
            c1_high = float(df_15m["High"].iloc[i])
            c3_low = float(df_15m["Low"].iloc[i-2])
            if c1_high < c3_low and (c3_low - c1_high) >= atr_val * MIN_FVG_ATR:
                if c1_high < current_price: return True
    return False

# =====================================================================
# 5. FUNDAMENTAL NEWS FILTER
# =====================================================================
def is_high_impact_news_imminent(minutes_before=45, minutes_after=45):
    """
    Checks if there is a high-impact USD or Crypto economic event
    within the specified time window.
    """
    api_key = os.getenv("ECON_API_KEY")
    if not api_key:
        return False # If no key, don't block trades

    now = datetime.now(timezone.utc)
    
    url = "https://api-v4.fcsapi.com/forex/economy_cal"
    params = {
        "access_key": api_key,
        "importance": "2",  # High impact only
        "currency": "USD",
        "from": now.strftime("%Y-%m-%d"),
        "to": (now + timedelta(days=1)).strftime("%Y-%m-%d")
    }
    
    try:
        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        if not data.get("status"):
            return False
            
        for event in data.get("response", []):
            event_time = pd.to_datetime(event["date"]).tz_localize("UTC")
            
            if (event_time - timedelta(minutes=minutes_before)) <= now <= (event_time + timedelta(minutes=minutes_after)):
                print(f"BLOCKED: High impact news imminent: {event['title']} at {event_time}")
                return True
                
    except Exception as e:
        print(f"News check failed: {e}")
        return False
        
    return False

# =====================================================================
# 6. MAIN ANALYSIS ENGINE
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

    # --- FUNDAMENTAL FILTER ---
    if is_high_impact_news_imminent():
        res.reason = "High impact news imminent"
        return res
    # --------------------------

    # 1. HTF Bias
    res.bias_1h = detect_dominant_trend(df_1h)
    if res.bias_1h == 0: 
        res.reason = "1H neutral/choppy"
        return res
        
    # 2. Get All Zones
    major_zones = detect_sr_zones(df_15m) + detect_sr_zones(df_1h) + detect_sr_zones(df_4h)
    zones_5m = detect_sr_zones(df_5m)
    all_zones = major_zones + zones_5m
    
    # 3. Premium/Discount
    res.premium_discount = detect_premium_discount(df_1h)
    
    # 4. 1M Sweep
    sweep_bar = detect_liquidity_sweep(df_1m, all_zones, res.bias_1h)
    if sweep_bar is None:
        res.reason = "no 1M liquidity sweep"
        return res
        
    # 5. 1M Entry (1st or 2nd FVG)
    res.setup_1m = find_1m_ob_fvg_overlap(df_1m, res.bias_1h, sweep_bar)
    if not res.setup_1m:
        res.reason = "no 1M OB+FVG overlap (or 3rd FVG reached)"
        return res
        
    # 6. 15M Opposing Filter
    if detect_opposing_zone(df_15m, res.bias_1h):
        res.reason = "conflicting 15M opposing zone"
        return res
        
    # 7. 5M Conflict Filter
    current_price = float(df_1m["Close"].iloc[-1])
    tp_price = current_price + (current_price - res.setup_1m["overlap_low"]) * RR_TARGET if res.bias_1h == 1 else current_price - (res.setup_1m["overlap_high"] - current_price) * RR_TARGET
    
    for z in zones_5m:
        if res.bias_1h == 1 and z.kind == "resistance" and z.low > current_price and z.high < tp_price:
            res.reason = "conflicting 5M resistance blocking long"
            return res
        if res.bias_1h == -1 and z.kind == "support" and z.high < current_price and z.low > tp_price:
            res.reason = "conflicting 5M support blocking short"
            return res

    # 8. Premium/Discount Check
    mid = res.premium_discount.get("mid", current_price)
    if res.bias_1h == 1 and current_price > mid:
        res.reason = "long not in discount"
        return res
    if res.bias_1h == -1 and current_price < mid:
        res.reason = "short not in premium"
        return res

    # Generate Signal
    sl_dist = res.setup_1m["atr"] * SL_ATR_BUFFER
    if res.bias_1h == 1:
        sl = res.setup_1m["overlap_low"] - sl_dist
        tp = current_price + abs(current_price - sl) * RR_TARGET
        side = "LONG"
    else:
        sl = res.setup_1m["overlap_high"] + sl_dist
        tp = current_price - abs(sl - current_price) * RR_TARGET
        side = "SHORT"

    loc = "DISCOUNT" if res.bias_1h == 1 else "PREMIUM"
    
    res.signal = StrategySignal(
        symbol=symbol, 
        direction=side, 
        entry=round(current_price, 5), 
        stop_loss=round(sl, 5), 
        take_profit=round(tp, 5), 
        rr_ratio=RR_TARGET,
        reason=f"{res.setup_1m['fvg_number']} FVG after sweep",
        bar_time=str(df_1m.index[-1]),
        htf_bias="BULLISH" if res.bias_1h == 1 else "BEARISH", 
        location=loc, 
        sweep="1M SWEEP", 
        setup=f"OB+FVG #{res.setup_1m['fvg_number']}"
    )
    res.reason = "VALID"
    return res
