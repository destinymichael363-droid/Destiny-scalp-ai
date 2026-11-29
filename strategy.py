"""
strategy.py — DESTINY SCALP

Multi-timeframe execution chain:

    4H  -> Major Area of Interest
    1H  -> Market Bias + Premium/Discount
    15M -> Valid Liquidity Sweep at AOI
    5M  -> BOS + Displacement + OB + FVG
    5M  -> Retest / location validation
    Risk -> SL + 3R TP

Important:
    Only CLOSED candles are used for decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from config import (
    AREA_4H_ATR_BUFFER,
    ATR_LENGTH,
    DISPLACEMENT_ATR_MULT,
    FVG_SIZE_ATR_MULT,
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
    USE_ZONE_INVALIDATION,
)


@dataclass
class Zone:
    low: float
    high: float
    kind: str
    direction: int
    created_bar: int = 0
    created_time: str = ""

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
    frames: dict[str, pd.DataFrame]

    bias_1h: int = 0
    premium_discount: dict = field(default_factory=dict)
    area_4h: list[Zone] = field(default_factory=list)
    valid_sweeps: list[dict] = field(default_factory=list)
    setup_5m: dict | None = None
    signal: StrategySignal | None = None
    reason: str = ""
    diagnostics: dict = field(default_factory=dict)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> pd.Series:
    if df is None or df.empty or len(df) < 2:
        return pd.Series(dtype=float)

    high = pd.to_numeric(df["High"], errors="coerce")
    low = pd.to_numeric(df["Low"], errors="coerce")
    close = pd.to_numeric(df["Close"], errors="coerce")
    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return true_range.ewm(
        alpha=1.0 / length,
        adjust=False,
        min_periods=1,
    ).mean()


def _last_atr(df: pd.DataFrame, length: int = ATR_LENGTH) -> float:
    values = _atr(df, length)
    if values.empty:
        return 0.0
    value = values.iloc[-1]
    if pd.isna(value):
        return 0.0
    return float(value)


def _find_pivots(df: pd.DataFrame, strength: int) -> tuple[list, list]:
    highs = []
    lows = []

    if df is None or df.empty or len(df) < (2 * strength + 1):
        return highs, lows

    high_values = df["High"].to_numpy(dtype=float)
    low_values = df["Low"].to_numpy(dtype=float)

    for i in range(strength, len(df) - strength):
        high_window = high_values[i - strength : i + strength + 1]
        low_window = low_values[i - strength : i + strength + 1]

        if not np.isfinite(high_window).all() or not np.isfinite(low_window).all():
            continue

        current_high = high_values[i]
        current_low = low_values[i]

        if current_high == high_window.max() and (high_window == current_high).sum() == 1:
            highs.append((i, float(current_high)))

        if current_low == low_window.min() and (low_window == current_low).sum() == 1:
            lows.append((i, float(current_low)))

    return highs, lows


def _in_session(now: datetime | None = None) -> bool:
    if not USE_SESSION_FILTER:
        return True
    if now is None:
        now = _utc_now()
    hour = now.hour
    return SESSION_START_UTC <= hour < SESSION_END_UTC


def detect_4h_area(df_4h: pd.DataFrame) -> list[Zone]:
    if df_4h is None or df_4h.empty or len(df_4h) < 2 * PIVOT_4H_LENGTH + 1:
        return []

    atr = _last_atr(df_4h)
    if atr <= 0:
        return []

    padding = atr * AREA_4H_ATR_BUFFER
    highs, lows = _find_pivots(df_4h, PIVOT_4H_LENGTH)
    zones = []

    if highs:
        index, price = highs[-1]
        zones.append(
            Zone(
                low=price - padding,
                high=price + padding,
                kind="4h_high",
                direction=0,
                created_bar=index,
                created_time=str(df_4h.index[index]),
            )
        )

    if lows:
        index, price = lows[-1]
        zones.append(
            Zone(
                low=price - padding,
                high=price + padding,
                kind="4h_low",
                direction=0,
                created_bar=index,
                created_time=str(df_4h.index[index]),
            )
        )

    return zones


def detect_1h_bias(df_1h: pd.DataFrame) -> int:
    if df_1h is None or df_1h.empty or len(df_1h) < 2 * PIVOT_1H_LENGTH + 3:
        return 0

    highs, lows = _find_pivots(df_1h, PIVOT_1H_LENGTH)
    if len(highs) < 2 or len(lows) < 2:
        return 0

    previous_high = highs[-2][1]
    latest_high = highs[-1][1]
    previous_low = lows[-2][1]
    latest_low = lows[-1][1]

    if latest_high > previous_high and latest_low > previous_low:
        return 1
    if latest_high < previous_high and latest_low < previous_low:
        return -1
    return 0


def detect_premium_discount(df_1h: pd.DataFrame) -> dict:
    if df_1h is None or df_1h.empty or len(df_1h) < 2 * PIVOT_1H_LENGTH + 3:
        return {}

    highs, lows = _find_pivots(df_1h, PIVOT_1H_LENGTH)
    if not highs or not lows:
        return {}

    swing_high = highs[-1][1]
    swing_low = lows[-1][1]
    if swing_high <= swing_low:
        return {}

    return {
        "low": swing_low,
        "mid": (swing_high + swing_low) / 2.0,
        "high": swing_high,
    }


def detect_valid_sweeps(
    df_15m: pd.DataFrame,
    area_4h: list[Zone],
    pd_range: dict,
    now: datetime | None = None,
) -> list[dict]:
    if df_15m is None or df_15m.empty or len(df_15m) < 2 * SWEEP_PIVOT_STRENGTH + 3:
        return []

    atr = _last_atr(df_15m)
    if atr <= 0:
        return []

    highs, lows = _find_pivots(df_15m, SWEEP_PIVOT_STRENGTH)
    if not highs and not lows:
        return []

    boundaries: list[float] = []
    for zone in area_4h or []:
        boundaries.extend([zone.low, zone.high, zone.midpoint])

    if pd_range:
        for key in ("low", "high", "mid"):
            if pd_range.get(key) is not None:
                boundaries.append(float(pd_range[key]))

    if not boundaries:
        return []

    area_buffer = atr * SWEEP_ZONE_ATR_BUFFER

    def candle_at_aoi(bar_high: float, bar_low: float, level: float) -> bool:
        return bar_low <= level + area_buffer and bar_high >= level - area_buffer

    latest_ts = _timestamp(df_15m.index[-1])
    cutoff = latest_ts - pd.Timedelta(hours=12)
    sweeps = []

    for pivot_idx, pivot_price in highs[-15:]:
        pivot_ts = _timestamp(df_15m.index[pivot_idx])
        if pivot_ts < cutoff:
            continue

        start = pivot_idx + SWEEP_PIVOT_STRENGTH + 1
        for j in range(start, len(df_15m)):
            bar_ts = _timestamp(df_15m.index[j])
            if bar_ts < cutoff:
                continue

            bar_high = float(df_15m["High"].iloc[j])
            bar_low = float(df_15m["Low"].iloc[j])
            bar_close = float(df_15m["Close"].iloc[j])
            penetration = bar_high - pivot_price

            if (
                penetration >= atr * SWEEP_MIN_PENETRATION_ATR
                and bar_close < pivot_price
                and any(candle_at_aoi(bar_high, bar_low, lvl) for lvl in boundaries)
            ):
                sweeps.append(
                    {
                        "bar_ts": bar_ts,
                        "level": float(pivot_price),
                        "direction": -1,
                        "kind": "BSL",
                        "liquidity": "BUY_SIDE",
                        "aoi": True,
                        "penetration": float(penetration),
                    }
                )
                break

    for pivot_idx, pivot_price in lows[-15:]:
        pivot_ts = _timestamp(df_15m.index[pivot_idx])
        if pivot_ts < cutoff:
            continue

        start = pivot_idx + SWEEP_PIVOT_STRENGTH + 1
        for j in range(start, len(df_15m)):
            bar_ts = _timestamp(df_15m.index[j])
            if bar_ts < cutoff:
                continue

            bar_high = float(df_15m["High"].iloc[j])
            bar_low = float(df_15m["Low"].iloc[j])
            bar_close = float(df_15m["Close"].iloc[j])
            penetration = pivot_price - bar_low

            if (
                penetration >= atr * SWEEP_MIN_PENETRATION_ATR
                and bar_close > pivot_price
                and any(candle_at_aoi(bar_high, bar_low, lvl) for lvl in boundaries)
            ):
                sweeps.append(
                    {
                        "bar_ts": bar_ts,
                        "level": float(pivot_price),
                        "direction": 1,
                        "kind": "SSL",
                        "liquidity": "SELL_SIDE",
                        "aoi": True,
                        "penetration": float(penetration),
                    }
                )
                break

    sweeps.sort(key=lambda x: x["bar_ts"], reverse=True)
    return sweeps


def _recent_sweep(sweeps: list[dict], direction: int, df_1h: pd.DataFrame) -> dict | None:
    if not sweeps:
        return None

    matching = [s for s in sweeps if s.get("direction") == direction]
    if not matching:
        return None

    latest = max(matching, key=lambda x: x["bar_ts"])
    if df_1h is not None and not df_1h.empty:
        latest_1h = _timestamp(df_1h.index[-1])
        sweep_time = _timestamp(latest["bar_ts"])
        if latest_1h - sweep_time > pd.Timedelta(hours=SWEEP_LOOKBACK_1H_BARS):
            return None

    return latest


def _detect_5m_bos(df_5m: pd.DataFrame) -> dict | None:
    if df_5m is None or df_5m.empty or len(df_5m) < 12:
        return None

    highs, lows = _find_pivots(df_5m, 3)
    if not highs and not lows:
        return None

    close = float(df_5m["Close"].iloc[-1])
    previous_close = float(df_5m["Close"].iloc[-2])

    if highs:
        pivot_index, pivot_high = highs[-1]
        if close > pivot_high and previous_close <= pivot_high:
            return {
                "direction": 1,
                "bos_level": float(pivot_high),
                "bos_index": len(df_5m) - 1,
                "pivot_index": pivot_index,
            }

    if lows:
        pivot_index, pivot_low = lows[-1]
        if close < pivot_low and previous_close >= pivot_low:
            return {
                "direction": -1,
                "bos_level": float(pivot_low),
                "bos_index": len(df_5m) - 1,
                "pivot_index": pivot_index,
            }

    return None


def _detect_fvg(df_5m: pd.DataFrame, direction: int, atr: float) -> tuple[float, float] | None:
    if len(df_5m) < 3:
        return None

    first = df_5m.iloc[-3]
    current = df_5m.iloc[-1]
    first_high = float(first["High"])
    first_low = float(first["Low"])
    current_high = float(current["High"])
    current_low = float(current["Low"])
    minimum_gap = atr * FVG_SIZE_ATR_MULT

    if direction == 1 and current_low > first_high and (current_low - first_high) >= minimum_gap:
        return (first_high, current_low)

    if direction == -1 and first_low > current_high and (first_low - current_high) >= minimum_gap:
        return (current_high, first_low)

    return None


def _detect_order_block(
    df_5m: pd.DataFrame,
    direction: int,
    atr: float,
    bos_index: int,
) -> tuple[float, float, int] | None:
    start = min(bos_index - 1, len(df_5m) - 2)
    end = max(0, start - 7)

    for i in range(start, end - 1, -1):
        candle = df_5m.iloc[i]
        o = float(candle["Open"])
        c = float(candle["Close"])
        h = float(candle["High"])
        l = float(candle["Low"])

        if (h - l) <= 0 or (h - l) < atr * OB_RANGE_ATR_MULT:
            continue

        if direction == 1 and c < o:
            return (l, h, i)
        if direction == -1 and c > o:
            return (l, h, i)

    return None


def _zone_invalidated(
    df_5m: pd.DataFrame,
    direction: int,
    ob_low: float,
    ob_high: float,
    fvg_low: float,
    fvg_high: float,
    created_index: int,
) -> bool:
    if not USE_ZONE_INVALIDATION or df_5m.empty or created_index >= len(df_5m) - 1:
        return False

    for i in range(created_index + 1, len(df_5m)):
        close = float(df_5m["Close"].iloc[i])
        if direction == 1 and (close < ob_low or close < fvg_low):
            return True
        if direction == -1 and (close > ob_high or close > fvg_high):
            return True

    return False


def detect_5m_setup(df_5m: pd.DataFrame) -> dict | None:
    if df_5m is None or df_5m.empty or len(df_5m) < 15:
        return None

    atr = _last_atr(df_5m)
    if atr <= 0:
        return None

    bos = _detect_5m_bos(df_5m)
    if bos is None:
        return None

    direction = bos["direction"]
    current = df_5m.iloc[-1]
    open_price = float(current["Open"])
    close_price = float(current["Close"])
    body = abs(close_price - open_price)

    if body < atr * DISPLACEMENT_ATR_MULT:
        return None

    if direction == 1 and close_price <= open_price:
        return None
    if direction == -1 and close_price >= open_price:
        return None

    fvg = _detect_fvg(df_5m, direction, atr)
    if fvg is None:
        return None
    fvg_low, fvg_high = fvg

    ob = _detect_order_block(df_5m, direction, atr, bos["bos_index"])
    if ob is None:
        return None
    ob_low, ob_high, ob_index = ob

    created_index = bos["bos_index"]
    if _zone_invalidated(df_5m, direction, ob_low, ob_high, fvg_low, fvg_high, created_index):
        return None

    return {
        "direction": direction,
        "ob_low": float(ob_low),
        "ob_high": float(ob_high),
        "fvg_low": float(fvg_low),
        "fvg_high": float(fvg_high),
        "bos_level": float(bos["bos_level"]),
        "bos_index": int(created_index),
        "created_index": int(created_index),
        "created_time": str(df_5m.index[created_index]),
        "ob_index": int(ob_index),
        "atr": float(atr),
    }


def find_active_5m_setup(df_5m: pd.DataFrame, direction: int | None = None) -> dict | None:
    if df_5m is None or df_5m.empty or len(df_5m) < 20:
        return None

    latest_setup = None
    for i in range(15, len(df_5m)):
        prefix = df_5m.iloc[: i + 1].copy()
        setup = detect_5m_setup(prefix)
        if setup is None:
            continue
        if direction is not None and setup["direction"] != direction:
            continue
        latest_setup = setup

    return latest_setup


def _validate_entry(
    direction: int,
    setup: dict,
    pd_range: dict,
    current_price: float,
) -> tuple[bool, str]:
    if not pd_range or pd_range.get("mid") is None:
        return False, "no premium/discount range"

    midpoint = float(pd_range["mid"])
    if direction == 1:
        return (True, "discount") if current_price <= midpoint else (False, "long not in discount")
    return (True, "premium") if current_price >= midpoint else (False, "short not in premium")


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
    atr = float(setup["atr"])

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

    rr = abs(tp - current_price) / risk if risk > 0 else 0.0
    reason = f"4H AOI + 1H {bias_label} + 15M {sweep_label} + 5M BOS/OB/FVG + {location_label}"

    return StrategySignal(
        symbol=symbol,
        direction=side,
        entry=round(current_price, 5),
        stop_loss=round(sl, 5),
        take_profit=round(tp, 5),
        rr_ratio=round(rr, 3),
        reason=reason,
        bar_time=bar_ts,
        htf_bias=bias_label,
        location=location_label,
        sweep=sweep_label,
        setup="5M BOS + OB + FVG",
    )


def analyze_market(
    symbol: str,
    frames: dict[str, pd.DataFrame],
    *,
    now: datetime | None = None,
) -> MarketAnalysis:
    result = MarketAnalysis(symbol=symbol, frames=frames)

    df_4h = frames.get("4H")
    df_1h = frames.get("1H")
    df_15m = frames.get("15M")
    df_5m = frames.get("5M")

    missing = [tf for tf, df in (("4H", df_4h), ("1H", df_1h), ("15M", df_15m), ("5M", df_5m)) if df is None or df.empty]
    if missing:
        result.reason = "missing timeframe data: " + ", ".join(missing)
        return result

    result.area_4h = detect_4h_area(df_4h)
    if not result.area_4h:
        result.reason = "no confirmed 4H major area"
        return result

    result.bias_1h = detect_1h_bias(df_1h)
    if result.bias_1h == 0:
        result.reason = "1H bias neutral"
        return result

    result.premium_discount = detect_premium_discount(df_1h)
    if not result.premium_discount:
        result.reason = "no valid 1H premium/discount range"
        return result

    if not _in_session(now):
        result.reason = "outside trading session"
        return result

    result.valid_sweeps = detect_valid_sweeps(df_15m, result.area_4h, result.premium_discount, now=now)
    if not result.valid_sweeps:
        result.reason = "no valid 15M liquidity sweep at AOI"
        return result

    sweep = _recent_sweep(result.valid_sweeps, result.bias_1h, df_1h)
    if sweep is None:
        result.reason = "no recent sweep matching 1H bias"
        return result

    setup = find_active_5m_setup(df_5m, direction=result.bias_1h)
    result.setup_5m = setup
    if setup is None:
        result.reason = "no active valid 5M BOS/OB/FVG setup"
        return result

    if _timestamp(setup["created_time"]) <= _timestamp(sweep["bar_ts"]):
        result.reason = "5M setup occurred before 15M liquidity sweep"
        return result

    current_price = float(df_5m["Close"].iloc[-1])
    valid_location, location = _validate_entry(result.bias_1h, setup, result.premium_discount, current_price)
    if not valid_location:
        result.reason = location
        return result

    if USE_RETEST_ENTRY:
        touched_zone = (
            (current_price <= setup["ob_high"] and current_price >= setup["fvg_low"])
            if result.bias_1h == 1
            else (current_price >= setup["ob_low"] and current_price <= setup["fvg_high"])
        )
        if not touched_zone:
            location = location + " | WAITING_RETEST"

    bias_label = "BULLISH" if result.bias_1h == 1 else "BEARISH"
    sweep_label = f"{sweep['kind']} {sweep['liquidity']} sweep @ {sweep['level']:.5g}"

    result.signal = compute_sl_tp(
        direction=result.bias_1h,
        setup=setup,
        symbol=symbol,
        current_price=current_price,
        bar_ts=str(df_5m.index[-1]),
        bias_label=bias_label,
        location_label=location,
        sweep_label=sweep_label,
    )

    result.diagnostics = {
        "bias_1h": result.bias_1h,
        "bias_label": bias_label,
        "area_4h_count": len(result.area_4h),
        "sweeps_count": len(result.valid_sweeps),
        "selected_sweep": sweep,
        "premium_discount": result.premium_discount,
        "active_5m_setup": setup,
        "session": _in_session(now),
        "retest_mode": USE_RETEST_ENTRY,
        "zone_invalidation": USE_ZONE_INVALIDATION,
    }
    result.reason = "VALID SIGNAL: 4H AOI -> 1H bias -> 15M liquidity sweep -> 5M BOS/OB/FVG"
    return result
