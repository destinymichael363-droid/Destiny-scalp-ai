"""
strategy.py — DESTINY SCALP core logic.

Python port of the Pine strategy:
  4H major area of interest
  1H swing bias + premium/discount
  15M valid liquidity sweep (at zone only)
  5M BOS + OB + FVG setup
  All timeframes must agree before entry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import (
    ATR_LENGTH,
    AREA_4H_ATR_BUFFER,
    DISPLACEMENT_ATR_MULT,
    FVG_SIZE_ATR_MULT,
    MAX_TRADES_PER_DAY,
    OB_RANGE_ATR_MULT,
    PIVOT_1H_LENGTH,
    PIVOT_4H_LENGTH,
    RR_TARGET,
    SESSION_END_UTC,
    SESSION_START_UTC,
    SL_ATR_BUFFER,
    SWEEP_LOOKBACK_1H_BARS,
    SWEEP_MIN_PENETRATION_ATR,
    SWEEP_PIVOT_STRENGTH,
    SWEEP_ZONE_ATR_BUFFER,
    USE_RETEST_ENTRY,
    USE_SESSION_FILTER,
)


# ============================================================
# DATA TYPES
# ============================================================

@dataclass
class Zone:
    """A horizontal price zone (OB, FVG, or area of interest)."""
    low: float
    high: float
    kind: str          # "ob" | "fvg" | "4h_high" | "4h_low"
    direction: int     # 1 bullish, -1 bearish, 0 neutral
    created_bar: int = 0

    @property
    def midpoint(self) -> float:
        return (self.low + self.high) / 2.0


@dataclass
class StrategySignal:
    symbol: str
    direction: str          # "LONG" | "SHORT"
    entry: float
    stop_loss: float
    take_profit: float
    rr_ratio: float
    reason: str
    bar_time: str
    # Diagnostic info
    htf_bias: str = ""
    location: str = ""
    sweep: str = ""
    setup: str = ""


@dataclass
class MarketAnalysis:
    symbol: str
    frames: dict[str, pd.DataFrame]
    bias_1h: int = 0                       # 1 bull, -1 bear, 0 neutral
    premium_discount: dict = field(default_factory=dict)
    area_4h: list[Zone] = field(default_factory=list)
    valid_sweeps: list[dict] = field(default_factory=list)
    setup_5m: dict | None = None
    signal: StrategySignal | None = None
    reason: str = ""
    diagnostics: dict = field(default_factory=dict)


# ============================================================
# SMALL HELPERS
# ============================================================

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> pd.Series:
    """Wilder ATR — matches Pine's ta.atr."""
    if df is None or df.empty or len(df) < 2:
        return pd.Series(dtype=float)
    high = pd.to_numeric(df["High"], errors="coerce")
    low = pd.to_numeric(df["Low"], errors="coerce")
    close = pd.to_numeric(df["Close"], errors="coerce")
    prev = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev).abs(), (low - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=1).mean()


def _last_atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> float:
    s = _atr(df, length)
    if s.empty:
        return 0.0
    v = s.iloc[-1]
    return float(v) if pd.notna(v) else 0.0


def _find_pivots(df: pd.DataFrame, strength: int) -> tuple[list, list]:
    """
    Return (pivot_highs, pivot_lows) as lists of (bar_idx, price).

    A pivot high at bar i requires strength bars on each side.
    """
    highs, lows = [], []
    n = len(df)
    if n < 2 * strength + 1:
        return highs, lows

    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)

    for i in range(strength, n - strength):
        window_h = h[i - strength:i + strength + 1]
        window_l = l[i - strength:i + strength + 1]
        if not np.isfinite(window_h).all() or not np.isfinite(window_l).all():
            continue
        if h[i] == window_h.max() and (window_h == h[i]).sum() == 1:
            highs.append((i, float(h[i])))
        if l[i] == window_l.min() and (window_l == l[i]).sum() == 1:
            lows.append((i, float(l[i])))

    return highs, lows


def _in_session(now: datetime | None = None) -> bool:
    if not USE_SESSION_FILTER:
        return True
    if now is None:
        now = _utc_now()
    return SESSION_START_UTC <= now.hour < SESSION_END_UTC


# ============================================================
# 4H — MAJOR AREA OF INTEREST
# ============================================================

def detect_4h_area(df_4h: pd.DataFrame) -> list[Zone]:
    """
    Return 4H major high/low zones from the last confirmed pivots.

    Each zone = price ± AREA_4H_ATR_BUFFER × ATR(14).
    """
    if df_4h is None or df_4h.empty or len(df_4h) < 2 * PIVOT_4H_LENGTH + 1:
        return []

    atr = _last_atr(df_4h)
    if atr <= 0:
        return []

    pad = atr * AREA_4H_ATR_BUFFER
    highs, lows = _find_pivots(df_4h, PIVOT_4H_LENGTH)

    zones: list[Zone] = []

    if highs:
        _, price = highs[-1]
        zones.append(Zone(low=price - pad, high=price + pad, kind="4h_high", direction=0))

    if lows:
        _, price = lows[-1]
        zones.append(Zone(low=price - pad, high=price + pad, kind="4h_low", direction=0))

    return zones


# ============================================================
# 1H — BIAS + PREMIUM/DISCOUNT
# ============================================================

def detect_1h_bias(df_1h: pd.DataFrame) -> int:
    """
    Return 1 if bullish (HH+HL), -1 if bearish (LH+LL), 0 otherwise.

    Uses last two confirmed 1H pivots on each side.
    """
    if df_1h is None or df_1h.empty or len(df_1h) < 2 * PIVOT_1H_LENGTH + 3:
        return 0

    highs, lows = _find_pivots(df_1h, PIVOT_1H_LENGTH)
    if len(highs) < 2 or len(lows) < 2:
        return 0

    last_h, prev_h = highs[-1][1], highs[-2][1]
    last_l, prev_l = lows[-1][1], lows[-2][1]

    bull = last_h > prev_h and last_l > prev_l
    bear = last_h < prev_h and last_l < prev_l

    if bull and not bear:
        return 1
    if bear and not bull:
        return -1
    return 0


def detect_premium_discount(df_1h: pd.DataFrame) -> dict:
    """
    Premium/discount from the last confirmed 1H swing high/low.

    Returns {"low": float, "mid": float, "high": float}.
    """
    if df_1h is None or df_1h.empty or len(df_1h) < 2 * PIVOT_1H_LENGTH + 3:
        return {}

    highs, lows = _find_pivots(df_1h, PIVOT_1H_LENGTH)
    if not highs or not lows:
        return {}

    h = highs[-1][1]
    l = lows[-1][1]
    if h <= l:
        return {}

    return {"low": l, "mid": (h + l) / 2.0, "high": h}


# ============================================================
# 15M — VALID LIQUIDITY SWEEP
# ============================================================

def detect_valid_sweeps(
    df_15m: pd.DataFrame,
    area_4h: list[Zone],
    pd_range: dict,
    now: datetime | None = None,
) -> list[dict]:
    """
    Valid 15M sweeps = wick past a 15M swing, close back inside,
    AND the swept level is near a 1H or 4H zone.

    Returns list of dicts with: bar_ts, level, direction, kind.
    """
    if df_15m is None or df_15m.empty or len(df_15m) < 2 * SWEEP_PIVOT_STRENGTH + 1:
        return []

    atr_15m = _last_atr(df_15m)
    if atr_15m <= 0:
        return []

    highs, lows = _find_pivots(df_15m, SWEEP_PIVOT_STRENGTH)
    if not highs and not lows:
        return []

    # Build the list of "zones of interest" — 4H area + 1H premium/discount boundaries
    zone_prices: list[float] = []
    for z in area_4h:
        zone_prices.append(z.low)
        zone_prices.append(z.high)
    if pd_range:
        zone_prices.append(pd_range["high"])
        zone_prices.append(pd_range["low"])

    if not zone_prices:
        return []

    buffer = atr_15m * SWEEP_ZONE_ATR_BUFFER

    def _is_near_zone(price: float) -> bool:
        return any(abs(price - zp) <= buffer for zp in zone_prices)

    # Use the most recent 15M bars to look for a valid sweep
    lookback = min(len(df_15m) - 2, 50)
    cutoff_ts = df_15m.index[-1] - pd.Timedelta(hours=12)
    recent_bars = df_15m.tail(lookback)

    sweeps: list[dict] = []

    # High sweep: wick above a pivot high, close below
    for pivot_idx, pivot_price in highs[-10:]:
        # pivot must be confirmed before the lookback window
        if pivot_idx >= len(df_15m) - 1:
            continue
        pivot_ts = df_15m.index[pivot_idx]
        if pivot_ts < cutoff_ts:
            continue

        # Look at bars AFTER the pivot
        for j in range(pivot_idx + SWEEP_PIVOT_STRENGTH + 1, len(df_15m)):
            bar_ts = df_15m.index[j]
            if bar_ts < cutoff_ts:
                continue
            bar_high = float(df_15m["High"].iloc[j])
            bar_close = float(df_15m["Close"].iloc[j])
            penetrated = bar_high > pivot_price + atr_15m * SWEEP_MIN_PENETRATION_ATR
            closed_back = bar_close < pivot_price
            if penetrated and closed_back and _is_near_zone(pivot_price):
                sweeps.append({
                    "bar_ts": bar_ts,
                    "level": pivot_price,
                    "direction": -1,  # sweep high = bearish signal
                    "kind": "ssl",
                })
                break

    # Low sweep: wick below a pivot low, close above
    for pivot_idx, pivot_price in lows[-10:]:
        if pivot_idx >= len(df_15m) - 1:
            continue
        pivot_ts = df_15m.index[pivot_idx]
        if pivot_ts < cutoff_ts:
            continue

        for j in range(pivot_idx + SWEEP_PIVOT_STRENGTH + 1, len(df_15m)):
            bar_ts = df_15m.index[j]
            if bar_ts < cutoff_ts:
                continue
            bar_low = float(df_15m["Low"].iloc[j])
            bar_close = float(df_15m["Close"].iloc[j])
            penetrated = bar_low < pivot_price - atr_15m * SWEEP_MIN_PENETRATION_ATR
            closed_back = bar_close > pivot_price
            if penetrated and closed_back and _is_near_zone(pivot_price):
                sweeps.append({
                    "bar_ts": bar_ts,
                    "level": pivot_price,
                    "direction": 1,  # sweep low = bullish signal
                    "kind": "bsl",
                })
                break

    return sweeps


def _recent_sweep(sweeps: list[dict], direction: int, df_1h: pd.DataFrame) -> dict | None:
    """Return the most recent sweep of the given direction that's still fresh."""
    if not sweeps:
        return None
    matching = [s for s in sweeps if s["direction"] == direction]
    if not matching:
        return None
    latest = max(matching, key=lambda s: s["bar_ts"])

    # Must be within SWEEP_LOOKBACK_1H_BARS of the latest 1H bar
    if df_1h is not None and not df_1h.empty:
        latest_1h_ts = df_1h.index[-1]
        if pd.Timestamp(latest["bar_ts"]) < (latest_1h_ts - pd.Timedelta(hours=SWEEP_LOOKBACK_1H_BARS)):
            return None
    return latest


# ============================================================
# 5M — BOS + DISPLACEMENT + FVG + OB
# ============================================================

def detect_5m_setup(df_5m: pd.DataFrame) -> dict | None:
    """
    Detect a valid 5M setup on the most recent bar.

    Returns dict with direction, ob_low, ob_high, fvg_low, fvg_high, bos_level.
    Returns None if no valid setup.
    """
    if df_5m is None or df_5m.empty or len(df_5m) < 10:
        return None

    atr_series = _atr(df_5m)
    if atr_series.empty or pd.isna(atr_series.iloc[-1]):
        return None
    atr = float(atr_series.iloc[-1])
    if atr <= 0:
        return None

    highs, lows = _find_pivots(df_5m, 3)
    if not highs or not lows:
        return None

    last_bar = df_5m.iloc[-1]
    prev_bar = df_5m.iloc[-2]
    o = float(last_bar["Open"])
    h = float(last_bar["High"])
    l = float(last_bar["Low"])
    c = float(last_bar["Close"])

    # Bullish BOS: close crosses above the last pivot high
    _, last_pivot_high = highs[-1]
    bull_bos = c > last_pivot_high and float(prev_bar["Close"]) <= last_pivot_high

    # Bearish BOS: close crosses below the last pivot low
    _, last_pivot_low = lows[-1]
    bear_bos = c < last_pivot_low and float(prev_bar["Close"]) >= last_pivot_low

    if not (bull_bos or bear_bos):
        return None

    # Displacement check
    if bull_bos:
        body = c - o
        if body < atr * DISPLACEMENT_ATR_MULT:
            return None
    else:
        body = o - c
        if body < atr * DISPLACEMENT_ATR_MULT:
            return None

    # FVG check: 2 bars ago vs current
    if bull_bos:
        gap_low = float(df_5m["High"].iloc[-3])
        gap_high = l
        gap_size = gap_high - gap_low
        if gap_size < atr * FVG_SIZE_ATR_MULT or gap_high <= gap_low:
            return None
        fvg_low, fvg_high = gap_low, gap_high
    else:
        gap_low = h
        gap_high = float(df_5m["Low"].iloc[-3])
        gap_size = gap_high - gap_low
        if gap_size < atr * FVG_SIZE_ATR_MULT or gap_high <= gap_low:
            return None
        fvg_low, fvg_high = gap_low, gap_high

    # OB: last opposite candle in the 5 bars before current
    ob_low, ob_high = None, None
    for i in range(len(df_5m) - 2, max(len(df_5m) - 7, -1), -1):
        bar = df_5m.iloc[i]
        bo = float(bar["Open"])
        bc = float(bar["Close"])
        bh = float(bar["High"])
        bl = float(bar["Low"])
        bar_range = bh - bl
        if bar_range < atr * OB_RANGE_ATR_MULT:
            continue
        if bull_bos and bc < bo:
            ob_low, ob_high = bl, bh
            break
        if bear_bos and bc > bo:
            ob_low, ob_high = bl, bh
            break

    if ob_low is None or ob_high is None:
        return None

    return {
        "direction": 1 if bull_bos else -1,
        "ob_low": ob_low,
        "ob_high": ob_high,
        "fvg_low": fvg_low,
        "fvg_high": fvg_high,
        "bos_level": last_pivot_high if bull_bos else last_pivot_low,
        "atr": atr,
    }


# ============================================================
# ENTRY / SL / TP
# ============================================================

def _validate_entry(
    direction: int,
    setup: dict,
    pd_range: dict,
) -> tuple[bool, str]:
    """Check premium/discount location for the entry direction."""
    if direction == 1:
        # Long must be in discount
        mid = pd_range.get("mid")
        if mid is None:
            return False, "no premium/discount range"
        last_price = (setup["ob_low"] + setup["ob_high"]) / 2.0
        if last_price > mid:
            return False, "long not in discount"
        return True, "ok"
    else:
        mid = pd_range.get("mid")
        if mid is None:
            return False, "no premium/discount range"
        last_price = (setup["ob_low"] + setup["ob_high"]) / 2.0
        if last_price < mid:
            return False, "short not in premium"
        return True, "ok"


def compute_sl_tp(
    direction: int,
    setup: dict,
    symbol: str,
    current_price: float,
    bar_ts: str,
    bias_label: str = "",
    location_label: str = "",
    sweep_label: str = "",
) -> StrategySignal:
    """Build the StrategySignal from a valid setup."""
    atr = setup["atr"]

    if direction == 1:
        sl = setup["ob_low"] - atr * SL_ATR_BUFFER
        risk = current_price - sl
        if risk <= 0:
            risk = atr * 0.5
            sl = current_price - risk
        tp = current_price + risk * RR_TARGET
        side = "LONG"
    else:
        sl = setup["ob_high"] + atr * SL_ATR_BUFFER
        risk = sl - current_price
        if risk <= 0:
            risk = atr * 0.5
            sl = current_price + risk
        tp = current_price - risk * RR_TARGET
        side = "SHORT"

    actual_rr = abs(tp - current_price) / risk if risk > 0 else 0.0

    reason_parts = [
        f"1H bias: {bias_label or 'n/a'}",
        f"Location: {location_label or 'n/a'}",
        f"15M sweep: {sweep_label or 'n/a'}",
        "5M BOS+OB+FVG valid",
    ]

    return StrategySignal(
        symbol=symbol,
        direction=side,
        entry=round(current_price, 5),
        stop_loss=round(sl, 5),
        take_profit=round(tp, 5),
        rr_ratio=round(actual_rr, 3),
        reason=" | ".join(reason_parts),
        bar_time=bar_ts,
        htf_bias=bias_label,
        location=location_label,
        sweep=sweep_label,
        setup="5M BOS+OB+FVG",
    )


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def analyze_market(
    symbol: str,
    frames: dict[str, pd.DataFrame],
    *,
    now: datetime | None = None,
) -> MarketAnalysis:
    """
    Run the full strategy cascade for one symbol.

    frames = {"4H": df, "1H": df, "15M": df, "5M": df}
    """
    result = MarketAnalysis(symbol=symbol, frames=frames)

    df_4h = frames.get("4H")
    df_1h = frames.get("1H")
    df_15m = frames.get("15M")
    df_5m = frames.get("5M")

    if any(df is None or df.empty for df in (df_4h, df_1h, df_15m, df_5m)):
        result.reason = "missing timeframe data"
        return result

    # 1. 4H major area
    result.area_4h = detect_4h_area(df_4h)

    # 2. 1H bias
    result.bias_1h = detect_1h_bias(df_1h)

    # 3. Premium/discount
    result.premium_discount = detect_premium_discount(df_1h)

    # 4. 15M valid sweeps
    result.valid_sweeps = detect_valid_sweeps(
        df_15m, result.area_4h, result.premium_discount, now=now
    )

    # 5. 5M setup
    result.setup_5m = detect_5m_setup(df_5m)

    # Diagnostics
    result.diagnostics = {
        "bias_1h": result.bias_1h,
        "premium_discount": result.premium_discount,
        "area_4h_count": len(result.area_4h),
        "sweeps_count": len(result.valid_sweeps),
        "has_5m_setup": result.setup_5m is not None,
        "in_session": _in_session(now),
    }

    # No trade outside session
    if not _in_session(now):
        result.reason = "outside session"
        return result

    # Bias must be directional
    if result.bias_1h == 0:
        result.reason = "1H bias neutral"
        return result

    # Need a 5M setup
    if result.setup_5m is None:
        result.reason = "no valid 5M setup"
        return result

    # Setup direction must match bias
    if result.setup_5m["direction"] != result.bias_1h:
        result.reason = f"5M direction {result.setup_5m['direction']} != 1H bias {result.bias_1h}"
        return result

    # Need a recent matching sweep
    sweep = _recent_sweep(result.valid_sweeps, result.bias_1h, df_1h)
    if sweep is None:
        result.reason = "no recent matching sweep"
        return result

    # Premium/discount validation
    ok, why = _validate_entry(result.bias_1h, result.setup_5m, result.premium_discount)
    if not ok:
        result.reason = why
        return result

    # All checks passed — build the signal
    current_price = float(df_5m["Close"].iloc[-1])
    bar_ts = str(df_5m.index[-1])

    bias_label = "BULLISH" if result.bias_1h == 1 else "BEARISH"
    mid = result.premium_discount.get("mid", 0.0)
    location_label = "DISCOUNT" if current_price < mid else "PREMIUM"
    sweep_label = f"{sweep['kind'].upper()} swept at {sweep['level']:.5g}"

    result.signal = compute_sl_tp(
        direction=result.bias_1h,
        setup=result.setup_5m,
        symbol=symbol,
        current_price=current_price,
        bar_ts=bar_ts,
        bias_label=bias_label,
        location_label=location_label,
        sweep_label=sweep_label,
    )
    result.reason = "valid signal"
    return result
