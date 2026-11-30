from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import (
    AREA_4H_ATR_BUFFER, ATR_LENGTH, DISPLACEMENT_ATR_MULT, FVG_SIZE_ATR_MULT,
    OB_RANGE_ATR_MULT, PIVOT_1H_LENGTH, PIVOT_4H_LENGTH, RR_TARGET,
    SESSION_END_UTC, SESSION_START_UTC, SL_ATR_BUFFER, SWEEP_LOOKBACK_1H_BARS,
    SWEEP_MIN_PENETRATION_ATR, SWEEP_PIVOT_STRENGTH, SWEEP_ZONE_ATR_BUFFER,
    USE_RETEST_ENTRY, USE_SESSION_FILTER, USE_ZONE_INVALIDATION,
)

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
    setup_5m: dict | None = None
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

def detect_4h_area(df: pd.DataFrame) -> list[Zone]:
    if len(df) < 2 * PIVOT_4H_LENGTH + 1: return []
    atr = _last_atr(df)
    if atr <= 0: return []
    pad = atr * AREA_4H_ATR_BUFFER
    highs, lows = _find_pivots(df, PIVOT_4H_LENGTH)
    zones = []
    if highs: zones.append(Zone(highs[-1][1]-pad, highs[-1][1]+pad, "4h_high", 0))
    if lows: zones.append(Zone(lows[-1][1]-pad, lows[-1][1]+pad, "4h_low", 0))
    return zones

def detect_1h_bias(df: pd.DataFrame) -> int:
    highs, lows = _find_pivots(df, PIVOT_1H_LENGTH)
    if len(highs) < 2 or len(lows) < 2: return 0
    if highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]: return 1
    if highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]: return -1
    return 0

def detect_premium_discount(df: pd.DataFrame) -> dict:
    highs, lows = _find_pivots(df, PIVOT_1H_LENGTH)
    if not highs or not lows: return {}
    h, l = highs[-1][1], lows[-1][1]
    if h <= l: return {}
    return {"low": l, "mid": (h+l)/2.0, "high": h}

def detect_valid_sweeps(df_15m: pd.DataFrame, area_4h: list[Zone], pd_range: dict) -> list[dict]:
    if df_15m.empty: return []
    atr = _last_atr(df_15m)
    if atr <= 0: return []
    highs, lows = _find_pivots(df_15m, SWEEP_PIVOT_STRENGTH)
    
    bounds = [z.low for z in area_4h] + [z.high for z in area_4h] + [z.midpoint for z in area_4h]
    if pd_range: bounds += [pd_range.get("low"), pd_range.get("high"), pd_range.get("mid")]
    if not bounds: return []
    
    buf = atr * SWEEP_ZONE_ATR_BUFFER
    cutoff = df_15m.index[-1] - pd.Timedelta(hours=12)
    sweeps = []
    
    for p_idx, p_px in highs[-10:]:
        if df_15m.index[p_idx] < cutoff: continue
        for j in range(p_idx + SWEEP_PIVOT_STRENGTH + 1, len(df_15m)):
            if df_15m.index[j] < cutoff: continue
            hi, lo, c = float(df_15m["High"].iloc[j]), float(df_15m["Low"].iloc[j]), float(df_15m["Close"].iloc[j])
            if (hi - p_px) >= atr * SWEEP_MIN_PENETRATION_ATR and c < p_px:
                if any(lo <= b + buf and hi >= b - buf for b in bounds if b is not None):
                    sweeps.append({"bar_ts": df_15m.index[j], "level": p_px, "direction": -1, "kind": "BSL"})
                    break
                    
    for p_idx, p_px in lows[-10:]:
        if df_15m.index[p_idx] < cutoff: continue
        for j in range(p_idx + SWEEP_PIVOT_STRENGTH + 1, len(df_15m)):
            if df_15m.index[j] < cutoff: continue
            hi, lo, c = float(df_15m["High"].iloc[j]), float(df_15m["Low"].iloc[j]), float(df_15m["Close"].iloc[j])
            if (p_px - lo) >= atr * SWEEP_MIN_PENETRATION_ATR and c > p_px:
                if any(lo <= b + buf and hi >= b - buf for b in bounds if b is not None):
                    sweeps.append({"bar_ts": df_15m.index[j], "level": p_px, "direction": 1, "kind": "SSL"})
                    break
    return sorted(sweeps, key=lambda x: x["bar_ts"], reverse=True)

def find_active_5m_setup(df_5m: pd.DataFrame, direction: int | None = None) -> dict | None:
    if len(df_5m) < 15: return None
    atr = _last_atr(df_5m)
    if atr <= 0: return None
    
    highs, lows = _find_pivots(df_5m, 3)
    close, prev = float(df_5m["Close"].iloc[-1]), float(df_5m["Close"].iloc[-2])
    o, h, l = float(df_5m["Open"].iloc[-1]), float(df_5m["High"].iloc[-1]), float(df_5m["Low"].iloc[-1])
    
    bos_dir, bos_level = 0, 0.0
    if highs and close > highs[-1][1] and prev <= highs[-1][1]:
        bos_dir, bos_level = 1, highs[-1][1]
    elif lows and close < lows[-1][1] and prev >= lows[-1][1]:
        bos_dir, bos_level = -1, lows[-1][1]
        
    if bos_dir == 0 or (direction is not None and bos_dir != direction): return None
    
    body = abs(close - o)
    if body < atr * DISPLACEMENT_ATR_MULT: return None
    if bos_dir == 1 and close <= o: return None
    if bos_dir == -1 and close >= o: return None
    
    fvg = None
    c3_high, c3_low = float(df_5m["High"].iloc[-3]), float(df_5m["Low"].iloc[-3])
    if bos_dir == 1 and l > c3_high and (l - c3_high) >= atr * FVG_SIZE_ATR_MULT: fvg = (c3_high, l)
    if bos_dir == -1 and c3_low > h and (c3_low - h) >= atr * FVG_SIZE_ATR_MULT: fvg = (h, c3_low)
    if not fvg: return None
    
    ob = None
    for i in range(len(df_5m)-2, max(len(df_5m)-9, -1), -1):
        co, cc, ch, cl = float(df_5m["Open"].iloc[i]), float(df_5m["Close"].iloc[i]), float(df_5m["High"].iloc[i]), float(df_5m["Low"].iloc[i])
        if (ch - cl) >= atr * OB_RANGE_ATR_MULT:
            if bos_dir == 1 and cc < co: ob = (cl, ch, i); break
            if bos_dir == -1 and cc > co: ob = (cl, ch, i); break
    if not ob: return None
    
    return {
        "direction": bos_dir, "ob_low": ob[0], "ob_high": ob[1],
        "fvg_low": fvg[0], "fvg_high": fvg[1], "bos_level": bos_level,
        "created_time": df_5m.index[-1], "atr": atr
    }

def analyze_market(symbol: str, frames: dict) -> MarketAnalysis:
    res = MarketAnalysis(symbol, frames)
    df_4h, df_1h, df_15m, df_5m = frames.get("4H"), frames.get("1H"), frames.get("15M"), frames.get("5M")
    
    if any(df is None or df.empty for df in (df_4h, df_1h, df_15m, df_5m)):
        res.reason = "missing data"
        return res
        
    res.area_4h = detect_4h_area(df_4h)
    if not res.area_4h: res.reason = "no 4H AOI"; return res
    
    res.bias_1h = detect_1h_bias(df_1h)
    if res.bias_1h == 0: res.reason = "1H neutral"; return res
    
    res.premium_discount = detect_premium_discount(df_1h)
    if not res.premium_discount: res.reason = "no PD range"; return res
    
    now = datetime.now(timezone.utc)
    if USE_SESSION_FILTER and not (SESSION_START_UTC <= now.hour < SESSION_END_UTC):
        res.reason = "outside session"
        return res
        
    res.valid_sweeps = detect_valid_sweeps(df_15m, res.area_4h, res.premium_discount)
    sweep = next((s for s in res.valid_sweeps if s["direction"] == res.bias_1h), None)
    if not sweep: res.reason = "no 15M sweep"; return res
    
    res.setup_5m = find_active_5m_setup(df_5m, direction=res.bias_1h)
    if not res.setup_5m: res.reason = "no 5M setup"; return res
    
    if res.setup_5m["created_time"] <= sweep["bar_ts"]:
        res.reason = "5M setup before sweep"
        return res
        
    price = float(df_5m["Close"].iloc[-1])
    mid = res.premium_discount["mid"]
    if res.bias_1h == 1 and price > mid:
        res.reason = "long not in discount"
        return res
    if res.bias_1h == -1 and price < mid:
        res.reason = "short not in premium"
        return res
        
    sl_dist = res.setup_5m["atr"] * SL_ATR_BUFFER
    if res.bias_1h == 1:
        sl = res.setup_5m["ob_low"] - sl_dist
        tp = price + abs(price - sl) * RR_TARGET
        side = "LONG"
    else:
        sl = res.setup_5m["ob_high"] + sl_dist
        tp = price - abs(sl - price) * RR_TARGET
        side = "SHORT"
        
    loc = "DISCOUNT" if res.bias_1h == 1 else "PREMIUM"
    res.signal = StrategySignal(
        symbol, side, round(price, 5), round(sl, 5), round(tp, 5), RR_TARGET,
        "4H AOI + 1H Bias + 15M Sweep + 5M Setup", str(df_5m.index[-1]),
        "BULLISH" if res.bias_1h == 1 else "BEARISH", loc, sweep["kind"], "5M BOS+FVG"
    )
    res.reason = "VALID"
    return res
