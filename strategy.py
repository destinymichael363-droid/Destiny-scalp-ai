from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import (
    SESSION_START_UTC, SESSION_END_UTC, USE_SESSION_FILTER,
    SL_ATR_BUFFER, RR_TARGET
)

# =====================================================================
# SETTINGS — MATCHING THE PINE SCRIPT
# =====================================================================
ATR_LENGTH = 14
PD_LOOKBACK = 100           # Premium/Discount 100-bar range on HTF

# HTF OB (1H/4H)
HTF_OB_SWING = 5
HTF_OB_LOOKBACK = 20
HTF_DISP_BODY_ATR = 0.80
HTF_CLOSE_STRENGTH = 0.65
HTF_OB_RANGE_ATR = 0.35
HTF_MAX_BULL_OB = 3
HTF_MAX_BEAR_OB = 3

# LTF Liquidity (5m/15m)
LIQ_SWING = 5
LIQ_ATR_TOL = 0.1
SWEEP_EXPIRY_BARS = 24

# LTF BOS / OB / Displacement
LTF_PIVOT_SWING = 5
LTF_OB_LOOKBACK = 20
LTF_DISP_BODY_ATR = 0.80
LTF_CLOSE_STRENGTH = 0.65
LTF_OB_RANGE_ATR = 0.35

# FVG (optional)
FVG_SIZE_ATR = 0.20
FVG_VOLUME_RATIO = 1.5
FVG_SEARCH_BARS = 24

# Internal OB
INTERNAL_OB_LOOKBACK = 12   # your change from 2 to 12
INTERNAL_DISP_BODY_ATR = 0.80
INTERNAL_CLOSE_STRENGTH = 0.65
INTERNAL_VOLUME_RATIO = 1.5

# Entry
OB_RETRACE_PCT = 20.0       # 20% retrace into OB
STOP_BUFFER_ATR = 0.10


# =====================================================================
# DATACLASSES
# =====================================================================
@dataclass
class Zone:
    low: float
    high: float
    kind: str
    direction: int
    start_time: str | pd.Timestamp | None = None
    mitigated: bool = False
    is_breaker: bool = False

    @property
    def midpoint(self) -> float:
        return (self.low + self.high) / 2.0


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


# =====================================================================
# HELPERS
# =====================================================================
def _atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=1).mean()


def _last_atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> float:
    s = _atr(df, length)
    return float(s.iloc[-1]) if not s.empty and pd.notna(s.iloc[-1]) else 0.0


def _find_pivots(df: pd.DataFrame, strength: int) -> tuple[list, list]:
    highs, lows = [], []
    if len(df) < 2 * strength + 1:
        return highs, lows
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    for i in range(strength, len(df) - strength):
        hw = h[i - strength:i + strength + 1]
        lw = l[i - strength:i + strength + 1]
        if h[i] == hw.max() and (hw == h[i]).sum() == 1:
            highs.append((i, float(h[i])))
        if l[i] == lw.min() and (lw == l[i]).sum() == 1:
            lows.append((i, float(l[i])))
    return highs, lows


def _eqh_eql_levels(df: pd.DataFrame) -> list[dict]:
    """Detect EQH/EQL liquidity levels with ATR tolerance."""
    levels = []
    if len(df) < LIQ_SWING * 2 + 2:
        return levels
    atr_series = _atr(df)
    highs, lows = _find_pivots(df, LIQ_SWING)

    # Equal Highs
    last_high = None
    for idx, price in highs:
        if last_high is not None:
            tol = float(atr_series.iloc[idx]) * LIQ_ATR_TOL if pd.notna(atr_series.iloc[idx]) else 0.0
            if abs(price - last_high[1]) <= tol:
                levels.append({
                    "price": (price + last_high[1]) / 2.0,
                    "direction": 1,      # BSL
                    "idx": idx,
                    "swept": False
                })
        last_high = (idx, price)

    # Equal Lows
    last_low = None
    for idx, price in lows:
        if last_low is not None:
            tol = float(atr_series.iloc[idx]) * LIQ_ATR_TOL if pd.notna(atr_series.iloc[idx]) else 0.0
            if abs(price - last_low[1]) <= tol:
                levels.append({
                    "price": (price + last_low[1]) / 2.0,
                    "direction": -1,     # SSL
                    "idx": idx,
                    "swept": False
                })
        last_low = (idx, price)

    return levels


def _detect_sweep(df: pd.DataFrame, direction: int, levels: list[dict]) -> dict | None:
    """
    Find the most recent valid sweep in the last SWEEP_EXPIRY_BARS bars.
    Wick beyond + close back inside = valid.
    Close through = breakout, delete.
    """
    if not levels or len(df) < 2:
        return None

    for i in range(len(df) - 1, max(1, len(df) - SWEEP_EXPIRY_BARS) - 1, -1):
        row = df.iloc[i]
        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])

        for lv in levels:
            if lv["swept"]:
                continue
            if lv["direction"] == 1 and direction == -1:
                # BSL sweep for short
                if high > lv["price"] and close < lv["price"]:
                    lv["swept"] = True
                    return {"bar": i, "price": lv["price"], "direction": 1, "type": "BSL"}
            elif lv["direction"] == -1 and direction == 1:
                # SSL sweep for long
                if low < lv["price"] and close > lv["price"]:
                    lv["swept"] = True
                    return {"bar": i, "price": lv["price"], "direction": -1, "type": "SSL"}

    return None


def _detect_bos_after_sweep(df: pd.DataFrame, sweep_bar: int, direction: int) -> bool:
    """BOS must happen AFTER the sweep bar."""
    if sweep_bar >= len(df) - 1:
        return False

    highs, lows = _find_pivots(df, LTF_PIVOT_SWING)
    if direction == -1:  # short: need bearish BOS
        candidate_lows = [l for l in lows if l[0] > sweep_bar]
        if not candidate_lows:
            return False
        last_low_price = candidate_lows[-1][1]
        last_close = float(df["Close"].iloc[-1])
        return last_close < last_low_price
    else:  # long: need bullish BOS
        candidate_highs = [h for h in highs if h[0] > sweep_bar]
        if not candidate_highs:
            return False
        last_high_price = candidate_highs[-1][1]
        last_close = float(df["Close"].iloc[-1])
        return last_close > last_high_price


def _displacement_ok(df: pd.DataFrame, direction: int) -> bool:
    if len(df) < 2:
        return False
    atr = _last_atr(df)
    if atr <= 0:
        return False
    row = df.iloc[-1]
    body = float(row["Close"]) - float(row["Open"]) if direction == 1 else float(row["Open"]) - float(row["Close"])
    rng = float(row["High"]) - float(row["Low"])
    if rng <= 0:
        return False
    if body < atr * LTF_DISP_BODY_ATR:
        return False
    close_strength = (float(row["Close"]) - float(row["Low"])) / rng if direction == 1 else (float(row["High"]) - float(row["Close"])) / rng
    return close_strength >= LTF_CLOSE_STRENGTH


def _find_ob(df: pd.DataFrame, direction: int) -> dict | None:
    """Last opposite candle before displacement, range >= 0.35 ATR, within 20 bars."""
    if len(df) < LTF_OB_LOOKBACK:
        return None
    atr_series = _atr(df)
    for i in range(len(df) - 2, max(1, len(df) - LTF_OB_LOOKBACK) - 1, -1):
        row = df.iloc[i]
        is_opposite = (direction == 1 and float(row["Close"]) < float(row["Open"])) or \
                      (direction == -1 and float(row["Close"]) > float(row["Open"]))
        if not is_opposite:
            continue
        rng = float(row["High"]) - float(row["Low"])
        atr_i = float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
        if atr_i > 0 and rng >= atr_i * LTF_OB_RANGE_ATR:
            return {
                "low": float(row["Low"]),
                "high": float(row["High"]),
                "idx": i
            }
    return None


def _fvg_overlaps(df: pd.DataFrame, ob: dict) -> bool:
    """Optional FVG overlap, with volume and size filter."""
    if len(df) < 4:
        return False
    atr = _last_atr(df)
    if atr <= 0:
        return False
    avg_vol = float(df["Volume"].rolling(20).mean().iloc[-1]) if "Volume" in df.columns else 0.0
    for i in range(len(df) - 1, max(2, len(df) - FVG_SEARCH_BARS) - 1, -1):
        if i < 2:
            continue
        row = df.iloc[i]
        prev2 = df.iloc[i - 2]
        vol_i = float(row["Volume"]) if "Volume" in df.columns else 0.0
        if avg_vol > 0 and vol_i < avg_vol * FVG_VOLUME_RATIO:
            continue
        bull_gap = float(row["Low"]) > float(prev2["High"]) and (float(row["Low"]) - float(prev2["High"])) >= atr * FVG_SIZE_ATR
        bear_gap = float(row["High"]) < float(prev2["Low"]) and (float(prev2["Low"]) - float(row["High"])) >= atr * FVG_SIZE_ATR
        if bull_gap and max(ob["low"], float(prev2["High"])) < min(ob["high"], float(row["Low"])):
            return True
        if bear_gap and max(ob["low"], float(row["High"])) < min(ob["high"], float(prev2["Low"])):
            return True
    return False


# =====================================================================
# HTF ZONES (OB / Breaker Block)
# =====================================================================
def detect_htf_zones(df_htf: pd.DataFrame) -> list[Zone]:
    """Detect HTF OB using BOS + displacement + OB range. Returns recent bull/bear OBs."""
    if len(df_htf) < HTF_OB_LOOKBACK + 10:
        return []
    atr_series = _atr(df_htf)
    highs, lows = _find_pivots(df_htf, HTF_OB_SWING)

    zones: list[Zone] = []
    # We look for breakouts and pair them with the last opposite candle
    for i in range(len(df_htf) - 1, max(1, len(df_htf) - 200), -1):
        row = df_htf.iloc[i]
        close = float(row["Close"])
        open_ = float(row["Open"])
        atr_i = float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
        if atr_i <= 0:
            continue

        # Bullish BOS: close above last swing high
        prev_highs = [h for h in highs if h[0] < i]
        prev_lows = [l for l in lows if l[0] < i]
        if not prev_highs or not prev_lows:
            continue

        last_swing_high = prev_highs[-1][1]
        last_swing_low = prev_lows[-1][1]

        if close > last_swing_high:
            # displacement check
            body = close - open_
            rng = float(row["High"]) - float(row["Low"])
            if body >= atr_i * HTF_DISP_BODY_ATR and rng > 0 and (close - float(row["Low"])) / rng >= HTF_CLOSE_STRENGTH:
                ob = _find_ob(df_htf.iloc[:i], 1)
                if ob:
                    zones.append(Zone(low=ob["low"], high=ob["high"], kind="bullish_ob",
                                      direction=1, start_time=df_htf.index[ob["idx"]]))

        if close < last_swing_low:
            body = open_ - close
            rng = float(row["High"]) - float(row["Low"])
            if body >= atr_i * HTF_DISP_BODY_ATR and rng > 0 and (float(row["High"]) - close) / rng >= HTF_CLOSE_STRENGTH:
                ob = _find_ob(df_htf.iloc[:i], -1)
                if ob:
                    zones.append(Zone(low=ob["low"], high=ob["high"], kind="bearish_ob",
                                      direction=-1, start_time=df_htf.index[ob["idx"]]))

    # Keep only recent 3 bull + 3 bear, remove invalidated
    bull = [z for z in zones if z.direction == 1][-HTF_MAX_BULL_OB:]
    bear = [z for z in zones if z.direction == -1][-HTF_MAX_BEAR_OB:]
    return bull + bear


def _pd_bias(df_htf: pd.DataFrame) -> int:
    """Return +1 for discount (long), -1 for premium (short), 0 for equilibrium."""
    if df_htf.empty or len(df_htf) < PD_LOOKBACK:
        return 0
    pd_high = float(df_htf["High"].rolling(PD_LOOKBACK).max().iloc[-1])
    pd_low = float(df_htf["Low"].rolling(PD_LOOKBACK).min().iloc[-1])
    if not (pd_high > pd_low):
        return 0
    mid = (pd_high + pd_low) / 2.0
    price = float(df_htf["Close"].iloc[-1])
    atr = _last_atr(df_htf)
    band = atr * 0.1
    if price > mid + band:
        return -1  # premium → shorts
    if price < mid - band:
        return 1   # discount → longs
    return 0


# =====================================================================
# LTF SETUP (sweep → BOS → displacement → OB → optional FVG)
# =====================================================================
def detect_ltf_setup(df_ltf: pd.DataFrame, direction: int) -> dict | None:
    if len(df_ltf) < 30:
        return None

    levels = _eqh_eql_levels(df_ltf)
    if not levels:
        return None

    sweep = _detect_sweep(df_ltf, direction, levels)
    if not sweep:
        return None

    if not _detect_bos_after_sweep(df_ltf, sweep["bar"], direction):
        return None

    if not _displacement_ok(df_ltf, direction):
        return None

    ob = _find_ob(df_ltf, direction)
    if not ob:
        return None

    has_fvg = _fvg_overlaps(df_ltf, ob)
    return {
        "direction": direction,
        "ob_low": ob["low"],
        "ob_high": ob["high"],
        "entry_price": float(df_ltf["Close"].iloc[-1]),
        "atr": _last_atr(df_ltf),
        "sweep_bar": sweep["bar"],
        "sweep_price": sweep["price"],
        "has_fvg": has_fvg
    }


# =====================================================================
# MAIN ANALYSIS
# =====================================================================
def analyze_market(symbol: str, frames: dict) -> MarketAnalysis:
    res = MarketAnalysis(symbol, frames)

    df_htf = frames.get("1H") or frames.get("4H")
    df_ltf = frames.get("5M") or frames.get("15M")
    if df_htf is None or df_htf.empty or df_ltf is None or df_ltf.empty:
        res.reason = "missing data"
        return res

    now = datetime.now(timezone.utc)
    if USE_SESSION_FILTER and not (SESSION_START_UTC <= now.hour < SESSION_END_UTC):
        res.reason = "outside session"
        return res

    # HTF bias via Premium/Discount
    bias = _pd_bias(df_htf)
    res.bias_4h = bias
    if bias == 0:
        res.reason = "HTF equilibrium"
        return res

    # HTF OB/BB optional confirmation
    htf_zones = detect_htf_zones(df_htf)
    htf_confirmed = any(z.direction == bias and z.low <= float(df_htf["Close"].iloc[-1]) <= z.high for z in htf_zones)

    # LTF setup
    res.setup_15m = detect_ltf_setup(df_ltf, bias)
    if not res.setup_15m:
        res.reason = "no LTF setup (sweep/BOS/displacement/OB)"
        return res

    # Entry / SL / TP
    atr = res.setup_15m["atr"]
    entry = res.setup_15m["entry_price"]
    ob_low = res.setup_15m["ob_low"]
    ob_high = res.setup_15m["ob_high"]

    # Entry at 20% retrace into OB (for long: near ob_high; for short: near ob_low)
    if bias == 1:
        entry_price = ob_high - (ob_high - ob_low) * (OB_RETRACE_PCT / 100.0)
        sl = res.setup_15m["sweep_price"] - atr * STOP_BUFFER_ATR
        risk = entry_price - sl
        tp = entry_price + risk * RR_TARGET
        side = "LONG"
    else:
        entry_price = ob_low + (ob_high - ob_low) * (OB_RETRACE_PCT / 100.0)
        sl = res.setup_15m["sweep_price"] + atr * STOP_BUFFER_ATR
        risk = sl - entry_price
        tp = entry_price - risk * RR_TARGET
        side = "SHORT"

    res.signal = StrategySignal(
        symbol=symbol,
        direction=side,
        entry=round(entry_price, 5),
        stop_loss=round(sl, 5),
        take_profit=round(tp, 5),
        rr_ratio=RR_TARGET,
        reason="HTF bias + LTF sweep + BOS + displacement + OB" + (" + FVG" if res.setup_15m["has_fvg"] else ""),
        bar_time=str(df_ltf.index[-1]),
        htf_bias="DISCOUNT" if bias == 1 else "PREMIUM",
        location="HTF Discount" if bias == 1 else "HTF Premium",
        sweep="SSL sweep" if bias == 1 else "BSL sweep",
        setup=("OB + FVG" if res.setup_15m["has_fvg"] else "OB only")
    )
    res.reason = "VALID" + ("" if htf_confirmed else " (no HTF OB/BB)")
    return res
