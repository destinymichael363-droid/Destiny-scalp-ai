from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from config import (
    SESSION_START_UTC, SESSION_END_UTC, USE_SESSION_FILTER,
    RR_TARGET
)

# =====================================================================
# SETTINGS
# =====================================================================
ATR_LENGTH = 14
PD_LOOKBACK = 100

HTF_OB_SWING = 5
HTF_OB_LOOKBACK = 20
HTF_DISP_BODY_ATR = 0.80
HTF_CLOSE_STRENGTH = 0.65
HTF_OB_RANGE_ATR = 0.35
HTF_MAX_BULL_OB = 3
HTF_MAX_BEAR_OB = 3

LIQ_SWING = 5
LIQ_ATR_TOL = 0.1
SWEEP_EXPIRY_BARS = 24

LTF_PIVOT_SWING = 5
LTF_OB_LOOKBACK = 20
LTF_DISP_BODY_ATR = 0.80
LTF_CLOSE_STRENGTH = 0.65
LTF_OB_RANGE_ATR = 0.35

FVG_SIZE_ATR = 0.20
FVG_VOLUME_RATIO = 1.5
FVG_SEARCH_BARS = 24

INTERNAL_OB_LOOKBACK = 12
INTERNAL_DISP_BODY_ATR = 0.80
INTERNAL_CLOSE_STRENGTH = 0.65
INTERNAL_VOLUME_RATIO = 1.5
MAX_INTERNAL_OB = 50

OB_RETRACE_PCT = 20.0
STOP_BUFFER_ATR = 0.10
EXECUTION_EXPIRY_BARS = 24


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
    pd_high: float | None = None
    pd_low: float | None = None
    pd_eq: float | None = None
    htf_zones: list | None = None
    ltf_levels: list | None = None
    bos_lines: list | None = None
    sweep_labels: list | None = None
    internal_obs: list | None = None
    pdh: float | None = None
    pdl: float | None = None
    trendline: dict | None = None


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
    levels = []
    if len(df) < LIQ_SWING * 2 + 2:
        return levels
    atr_series = _atr(df)
    highs, lows = _find_pivots(df, LIQ_SWING)

    last_high = None
    for idx, price in highs:
        if last_high is not None:
            tol = float(atr_series.iloc[idx]) * LIQ_ATR_TOL if pd.notna(atr_series.iloc[idx]) else 0.0
            if abs(price - last_high[1]) <= tol:
                levels.append({"price": (price + last_high[1]) / 2.0, "direction": 1,
                               "idx": idx, "swept": False, "pivot_idx": last_high[0],
                               "kind": "EQH"})
        last_high = (idx, price)

    last_low = None
    for idx, price in lows:
        if last_low is not None:
            tol = float(atr_series.iloc[idx]) * LIQ_ATR_TOL if pd.notna(atr_series.iloc[idx]) else 0.0
            if abs(price - last_low[1]) <= tol:
                levels.append({"price": (price + last_low[1]) / 2.0, "direction": -1,
                               "idx": idx, "swept": False, "pivot_idx": last_low[0],
                               "kind": "EQL"})
        last_low = (idx, price)

    return levels


def _detect_sweep(df: pd.DataFrame, direction: int, levels: list[dict],
                  sweep_labels: list | None = None) -> dict | None:
    if not levels or len(df) < 2:
        return None

    for i in range(len(df)):
        row = df.iloc[i]
        high = float(row["High"])
        low = float(row["Low"])
        close = float(row["Close"])

        remaining = []
        for lv in levels:
            if lv["swept"]:
                continue

            if lv["direction"] == 1:
                if close > lv["price"]:
                    continue
                if high > lv["price"] and close < lv["price"] and direction == -1:
                    lv["swept"] = True
                    if sweep_labels is not None:
                        sweep_labels.append({"idx": i, "price": lv["price"], "type": "BSL swept"})
                    return {"bar": i, "price": lv["price"], "direction": 1,
                            "type": "BSL", "pivot_idx": lv.get("pivot_idx")}
            else:
                if close < lv["price"]:
                    continue
                if low < lv["price"] and close > lv["price"] and direction == 1:
                    lv["swept"] = True
                    if sweep_labels is not None:
                        sweep_labels.append({"idx": i, "price": lv["price"], "type": "SSL swept"})
                    return {"bar": i, "price": lv["price"], "direction": -1,
                            "type": "SSL", "pivot_idx": lv.get("pivot_idx")}

            remaining.append(lv)
        levels[:] = remaining
    return None


def _bos_after_sweep(df: pd.DataFrame, sweep_bar: int, direction: int,
                     bos_lines: list | None = None) -> int | None:
    if sweep_bar >= len(df) - 1:
        return None
    highs, lows = _find_pivots(df, LTF_PIVOT_SWING)
    if direction == -1:
        candidate_lows = [l for l in lows if l[0] > sweep_bar]
        if not candidate_lows:
            return None
        bos_idx_pivot, bos_level = candidate_lows[-1]
        for i in range(sweep_bar + 1, len(df)):
            if float(df["Close"].iloc[i]) < bos_level:
                if bos_lines is not None:
                    bos_lines.append({"pivot_idx": bos_idx_pivot, "bos_idx": i,
                                      "price": bos_level, "direction": -1})
                return i
    else:
        candidate_highs = [h for h in highs if h[0] > sweep_bar]
        if not candidate_highs:
            return None
        bos_idx_pivot, bos_level = candidate_highs[-1]
        for i in range(sweep_bar + 1, len(df)):
            if float(df["Close"].iloc[i]) > bos_level:
                if bos_lines is not None:
                    bos_lines.append({"pivot_idx": bos_idx_pivot, "bos_idx": i,
                                      "price": bos_level, "direction": 1})
                return i
    return None


def _displacement_ok_at(df: pd.DataFrame, idx: int, direction: int,
                         body_atr: float = LTF_DISP_BODY_ATR,
                         close_str: float = LTF_CLOSE_STRENGTH) -> bool:
    if idx < 1 or idx >= len(df):
        return False
    atr_series = _atr(df)
    atr = float(atr_series.iloc[idx]) if pd.notna(atr_series.iloc[idx]) else 0.0
    if atr <= 0:
        return False
    row = df.iloc[idx]
    body = (float(row["Close"]) - float(row["Open"])) if direction == 1 else (float(row["Open"]) - float(row["Close"]))
    rng = float(row["High"]) - float(row["Low"])
    if rng <= 0 or body < atr * body_atr:
        return False
    strength = ((float(row["Close"]) - float(row["Low"])) / rng) if direction == 1 else ((float(row["High"]) - float(row["Close"])) / rng)
    return strength >= close_str


def _find_ob_before(df: pd.DataFrame, before_idx: int, direction: int,
                    lookback: int = LTF_OB_LOOKBACK,
                    range_atr: float = LTF_OB_RANGE_ATR) -> dict | None:
    if before_idx < 1:
        return None
    atr_series = _atr(df)
    start = max(1, before_idx - lookback)
    for i in range(before_idx - 1, start - 1, -1):
        row = df.iloc[i]
        is_opposite = (direction == 1 and float(row["Close"]) < float(row["Open"])) or \
                      (direction == -1 and float(row["Close"]) > float(row["Open"]))
        if not is_opposite:
            continue
        rng = float(row["High"]) - float(row["Low"])
        atr_i = float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
        if atr_i > 0 and rng >= atr_i * range_atr:
            return {"low": float(row["Low"]), "high": float(row["High"]), "idx": i}
    return None


def _fvg_overlaps(df: pd.DataFrame, ob: dict) -> bool:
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


def detect_htf_zones(df_htf: pd.DataFrame) -> list[Zone]:
    if len(df_htf) < HTF_OB_LOOKBACK + 10:
        return []
    atr_series = _atr(df_htf)
    highs, lows = _find_pivots(df_htf, HTF_OB_SWING)
    zones: list[Zone] = []

    for i in range(len(df_htf) - 1, max(1, len(df_htf) - 200), -1):
        row = df_htf.iloc[i]
        close = float(row["Close"])
        open_ = float(row["Open"])
        atr_i = float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
        if atr_i <= 0:
            continue

        prev_highs = [h for h in highs if h[0] < i]
        prev_lows = [l for l in lows if l[0] < i]
        if not prev_highs or not prev_lows:
            continue

        last_swing_high = prev_highs[-1][1]
        last_swing_low = prev_lows[-1][1]

        if close > last_swing_high:
            body = close - open_
            rng = float(row["High"]) - float(row["Low"])
            if body >= atr_i * HTF_DISP_BODY_ATR and rng > 0 and (close - float(row["Low"])) / rng >= HTF_CLOSE_STRENGTH:
                ob = _find_ob_before(df_htf, i, 1, HTF_OB_LOOKBACK, HTF_OB_RANGE_ATR)
                if ob:
                    zones.append(Zone(low=ob["low"], high=ob["high"], kind="bullish_ob",
                                      direction=1, start_time=df_htf.index[ob["idx"]]))

        if close < last_swing_low:
            body = open_ - close
            rng = float(row["High"]) - float(row["Low"])
            if body >= atr_i * HTF_DISP_BODY_ATR and rng > 0 and (float(row["High"]) - close) / rng >= HTF_CLOSE_STRENGTH:
                ob = _find_ob_before(df_htf, i, -1, HTF_OB_LOOKBACK, HTF_OB_RANGE_ATR)
                if ob:
                    zones.append(Zone(low=ob["low"], high=ob["high"], kind="bearish_ob",
                                      direction=-1, start_time=df_htf.index[ob["idx"]]))

    last_close = float(df_htf["Close"].iloc[-1])
    final_zones: list[Zone] = []
    for z in zones:
        if z.direction == 1:
            if last_close < z.low:
                z.is_breaker = True
                z.direction = -1
                final_zones.append(z)
            else:
                final_zones.append(z)
        else:
            if last_close > z.high:
                z.is_breaker = True
                z.direction = 1
                final_zones.append(z)
            else:
                final_zones.append(z)

    bull = [z for z in final_zones if z.direction == 1][-HTF_MAX_BULL_OB:]
    bear = [z for z in final_zones if z.direction == -1][-HTF_MAX_BEAR_OB:]
    return bull + bear


def detect_internal_obs(df_ltf: pd.DataFrame) -> list[dict]:
    if len(df_ltf) < INTERNAL_OB_LOOKBACK + 5:
        return []

    atr_series = _atr(df_ltf)
    highs, lows = _find_pivots(df_ltf, INTERNAL_OB_LOOKBACK)
    obs: list[dict] = []

    for i in range(len(df_ltf) - 1, max(1, len(df_ltf) - 200), -1):
        row = df_ltf.iloc[i]
        close = float(row["Close"])
        open_ = float(row["Open"])
        atr_i = float(atr_series.iloc[i]) if pd.notna(atr_series.iloc[i]) else 0.0
        if atr_i <= 0:
            continue

        prev_highs = [h for h in highs if h[0] < i]
        prev_lows = [l for l in lows if l[0] < i]
        if not prev_highs or not prev_lows:
            continue

        last_high = prev_highs[-1][1]
        last_low = prev_lows[-1][1]

        if close > last_high and _displacement_ok_at(df_ltf, i, 1, INTERNAL_DISP_BODY_ATR, INTERNAL_CLOSE_STRENGTH):
            ob = _find_ob_before(df_ltf, i, 1, INTERNAL_OB_LOOKBACK, LTF_OB_RANGE_ATR)
            if ob:
                obs.append({"low": ob["low"], "high": ob["high"], "direction": 1,
                            "start_time": df_ltf.index[ob["idx"]], "idx": i})

        if close < last_low and _displacement_ok_at(df_ltf, i, -1, INTERNAL_DISP_BODY_ATR, INTERNAL_CLOSE_STRENGTH):
            ob = _find_ob_before(df_ltf, i, -1, INTERNAL_OB_LOOKBACK, LTF_OB_RANGE_ATR)
            if ob:
                obs.append({"low": ob["low"], "high": ob["high"], "direction": -1,
                            "start_time": df_ltf.index[ob["idx"]], "idx": i})

    last_close = float(df_ltf["Close"].iloc[-1])
    valid = []
    for ob in obs:
        if ob["direction"] == 1 and last_close < ob["low"]:
            continue
        if ob["direction"] == -1 and last_close > ob["high"]:
            continue
        valid.append(ob)

    return valid[-MAX_INTERNAL_OB:]


def detect_ltf_setup(df_ltf: pd.DataFrame, direction: int,
                     sweep_labels: list | None = None,
                     bos_lines: list | None = None) -> dict | None:
    if len(df_ltf) < 30:
        return None
    levels = _eqh_eql_levels(df_ltf)
    if not levels:
        return None
    sweep = _detect_sweep(df_ltf, direction, levels, sweep_labels)
    if not sweep:
        return None
    bos_idx = _bos_after_sweep(df_ltf, sweep["bar"], direction, bos_lines)
    if bos_idx is None:
        return None
    if not _displacement_ok_at(df_ltf, bos_idx, direction):
        return None
    ob = _find_ob_before(df_ltf, bos_idx, direction)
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
        "sweep_type": sweep["type"],
        "has_fvg": has_fvg,
        "bos_bar": bos_idx
    }


def _pd_bias(df_htf: pd.DataFrame) -> tuple[int, float | None, float | None, float | None]:
    if df_htf.empty or len(df_htf) < PD_LOOKBACK:
        return 0, None, None, None
    pd_high = float(df_htf["High"].rolling(PD_LOOKBACK).max().iloc[-1])
    pd_low = float(df_htf["Low"].rolling(PD_LOOKBACK).min().iloc[-1])
    if not (pd_high > pd_low):
        return 0, None, None, None
    mid = (pd_high + pd_low) / 2.0
    price = float(df_htf["Close"].iloc[-1])
    atr = _last_atr(df_htf)
    band = atr * 0.1
    if price > mid + band:
        return -1, pd_high, pd_low, mid
    if price < mid - band:
        return 1, pd_high, pd_low, mid
    return 0, pd_high, pd_low, mid


def _pdh_pdl(df_htf: pd.DataFrame) -> tuple[float | None, float | None]:
    try:
        daily_high = df_htf["High"].resample("D").max()
        daily_low = df_htf["Low"].resample("D").min()
        if len(daily_high) >= 2:
            return float(daily_high.iloc[-2]), float(daily_low.iloc[-2])
    except Exception:
        pass
    return None, None


def _dominant_trendline(df_htf: pd.DataFrame) -> dict | None:
    highs, lows = _find_pivots(df_htf, HTF_OB_SWING)
    if len(lows) >= 2 and lows[-1][1] > lows[-2][1]:
        return {"type": "bullish", "x1": lows[-2][0], "y1": lows[-2][1],
                "x2": lows[-1][0], "y2": lows[-1][1]}
    if len(highs) >= 2 and highs[-1][1] < highs[-2][1]:
        return {"type": "bearish", "x1": highs[-2][0], "y1": highs[-2][1],
                "x2": highs[-1][0], "y2": highs[-1][1]}
    return None


def analyze_market(symbol: str, frames: dict) -> MarketAnalysis:
    res = MarketAnalysis(symbol, frames)

    df_htf = frames.get("1H")
    if df_htf is None or df_htf.empty:
        df_htf = frames.get("4H")

    df_ltf = frames.get("5M")
    if df_ltf is None or df_ltf.empty:
        df_ltf = frames.get("15M")

    if df_htf is None or df_htf.empty or df_ltf is None or df_ltf.empty:
        res.reason = "missing data"
        return res

    now = datetime.now(timezone.utc)
    if USE_SESSION_FILTER and not (SESSION_START_UTC <= now.hour < SESSION_END_UTC):
        res.reason = "outside session"
        return res

    bias, pd_high, pd_low, pd_eq = _pd_bias(df_htf)
    res.bias_4h = bias
    res.pd_high = pd_high
    res.pd_low = pd_low
    res.pd_eq = pd_eq
    res.pdh, res.pdl = _pdh_pdl(df_htf)
    res.trendline = _dominant_trendline(df_htf)

    res.htf_zones = detect_htf_zones(df_htf)
    res.ltf_levels = _eqh_eql_levels(df_ltf)
    res.internal_obs = detect_internal_obs(df_ltf)
    res.sweep_labels = []
    res.bos_lines = []

    if bias == 0:
        res.reason = "HTF equilibrium"
        return res

    res.setup_15m = detect_ltf_setup(df_ltf, bias, res.sweep_labels, res.bos_lines)
    if not res.setup_15m:
        res.reason = "no LTF setup (sweep/BOS/displacement/OB)"
        return res

    atr = res.setup_15m["atr"]
    ob_low = res.setup_15m["ob_low"]
    ob_high = res.setup_15m["ob_high"]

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

    if bias == 1 and res.pdh is not None and res.pdh > entry_price and res.pdh < tp:
        tp = res.pdh
    if bias == -1 and res.pdl is not None and res.pdl < entry_price and res.pdl > tp:
        tp = res.pdl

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
    res.reason = "VALID"
    return res
