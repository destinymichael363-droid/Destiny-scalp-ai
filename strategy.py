"""
strategy.py — DESTINY SCALP

Multi-timeframe execution chain:

    4H  → Major Area of Interest
    1H  → Market Bias + Premium/Discount
    15M → Valid Liquidity Sweep at AOI
    5M  → BOS + Displacement + OB + FVG
    5M  → Retest / location validation
    Risk → SL + 3R TP

Important:
    Only CLOSED candles are used for decisions.

Liquidity logic:
    SELL-SIDE LIQUIDITY (SSL)
        → price sweeps below a valid low
        → candle closes back above
        → bullish opportunity

    BUY-SIDE LIQUIDITY (BSL)
        → price sweeps above a valid high
        → candle closes back below
        → bearish opportunity

5M zones:
    OB/FVG remain valid only while no later CLOSED candle
    closes through their invalidation boundary.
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
    USE_ZONE_INVALIDATION,
    INVALIDATION_ON_CLOSE,
)


# ============================================================
# DATA TYPES
# ============================================================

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

    premium_discount: dict = field(
        default_factory=dict
    )

    area_4h: list[Zone] = field(
        default_factory=list
    )

    valid_sweeps: list[dict] = field(
        default_factory=list
    )

    setup_5m: dict | None = None

    signal: StrategySignal | None = None

    reason: str = ""

    diagnostics: dict = field(
        default_factory=dict
    )


# ============================================================
# TIME
# ============================================================

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)

    if ts.tzinfo is None:
        return ts.tz_localize("UTC")

    return ts.tz_convert("UTC")


# ============================================================
# ATR
# ============================================================

def _atr(
    df: pd.DataFrame,
    length: int = ATR_LENGTH,
) -> pd.Series:

    if (
        df is None
        or df.empty
        or len(df) < 2
    ):
        return pd.Series(
            dtype=float
        )

    high = pd.to_numeric(
        df["High"],
        errors="coerce",
    )

    low = pd.to_numeric(
        df["Low"],
        errors="coerce",
    )

    close = pd.to_numeric(
        df["Close"],
        errors="coerce",
    )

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


def _last_atr(
    df: pd.DataFrame,
    length: int = ATR_LENGTH,
) -> float:

    values = _atr(
        df,
        length,
    )

    if values.empty:
        return 0.0

    value = values.iloc[-1]

    if pd.isna(value):
        return 0.0

    return float(value)


# ============================================================
# PIVOTS
# ============================================================

def _find_pivots(
    df: pd.DataFrame,
    strength: int,
) -> tuple[list, list]:

    highs = []
    lows = []

    if (
        df is None
        or df.empty
        or len(df) < (2 * strength + 1)
    ):
        return highs, lows

    high_values = df["High"].to_numpy(
        dtype=float
    )

    low_values = df["Low"].to_numpy(
        dtype=float
    )

    for i in range(
        strength,
        len(df) - strength,
    ):

        high_window = high_values[
            i - strength:
            i + strength + 1
        ]

        low_window = low_values[
            i - strength:
            i + strength + 1
        ]

        if (
            not np.isfinite(
                high_window
            ).all()
            or not np.isfinite(
                low_window
            ).all()
        ):
            continue

        current_high = high_values[i]
        current_low = low_values[i]

        if (
            current_high
            == high_window.max()
            and (
                high_window
                == current_high
            ).sum()
            == 1
        ):
            highs.append(
                (
                    i,
                    float(current_high),
                )
            )

        if (
            current_low
            == low_window.min()
            and (
                low_window
                == current_low
            ).sum()
            == 1
        ):
            lows.append(
                (
                    i,
                    float(current_low),
                )
            )

    return highs, lows


# ============================================================
# SESSION
# ============================================================

def _in_session(
    now: datetime | None = None,
) -> bool:

    if not USE_SESSION_FILTER:
        return True

    if now is None:
        now = _utc_now()

    hour = now.hour

    return (
        SESSION_START_UTC
        <= hour
        < SESSION_END_UTC
    )


# ============================================================
# 4H — MAJOR AREA
# ============================================================

def detect_4h_area(
    df_4h: pd.DataFrame,
) -> list[Zone]:
    """
    Finds the latest confirmed 4H swing high and low.

    These are the major areas where the lower timeframes
    are allowed to search for liquidity sweeps.
    """

    if (
        df_4h is None
        or df_4h.empty
        or len(df_4h)
        < 2 * PIVOT_4H_LENGTH + 1
    ):
        return []

    atr = _last_atr(
        df_4h
    )

    if atr <= 0:
        return []

    padding = (
        atr
        * AREA_4H_ATR_BUFFER
    )

    highs, lows = _find_pivots(
        df_4h,
        PIVOT_4H_LENGTH,
    )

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
                created_time=str(
                    df_4h.index[index]
                ),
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
                created_time=str(
                    df_4h.index[index]
                ),
            )
        )

    return zones


# ============================================================
# 1H — BIAS
# ============================================================

def detect_1h_bias(
    df_1h: pd.DataFrame,
) -> int:
    """
    +1 = bullish HH + HL
    -1 = bearish LH + LL
     0 = neutral
    """

    if (
        df_1h is None
        or df_1h.empty
        or len(df_1h)
        < 2 * PIVOT_1H_LENGTH + 3
    ):
        return 0

    highs, lows = _find_pivots(
        df_1h,
        PIVOT_1H_LENGTH,
    )

    if (
        len(highs) < 2
        or len(lows) < 2
    ):
        return 0

    previous_high = highs[-2][1]
    latest_high = highs[-1][1]

    previous_low = lows[-2][1]
    latest_low = lows[-1][1]

    bullish = (
        latest_high > previous_high
        and latest_low > previous_low
    )

    bearish = (
        latest_high < previous_high
        and latest_low < previous_low
    )

    if bullish:
        return 1

    if bearish:
        return -1

    return 0


# ============================================================
# 1H — PREMIUM / DISCOUNT
# ============================================================

def detect_premium_discount(
    df_1h: pd.DataFrame,
) -> dict:

    if (
        df_1h is None
        or df_1h.empty
        or len(df_1h)
        < 2 * PIVOT_1H_LENGTH + 3
    ):
        return {}

    highs, lows = _find_pivots(
        df_1h,
        PIVOT_1H_LENGTH,
    )

    if not highs or not lows:
        return {}

    swing_high = highs[-1][1]
    swing_low = lows[-1][1]

    if swing_high <= swing_low:
        return {}

    midpoint = (
        swing_high
        + swing_low
    ) / 2.0

    return {
        "low": swing_low,
        "mid": midpoint,
        "high": swing_high,
    }


# ============================================================
# AREA HELPERS
# ============================================================

def _price_inside_zone(
    price: float,
    zone: Zone,
) -> bool:

    return (
        zone.low
        <= price
        <= zone.high
    )


def _candle_intersects_zone(
    high: float,
    low: float,
    zone: Zone,
) -> bool:

    return (
        high >= zone.low
        and low <= zone.high
    )


def _nearest_aoi(
    price: float,
    areas: list[Zone],
) -> Zone | None:

    if not areas:
        return None

    return min(
        areas,
        key=lambda z: min(
            abs(price - z.low),
            abs(price - z.high),
            abs(price - z.midpoint),
        ),
    )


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
    Finds ONLY meaningful 15M liquidity sweeps.

    Bullish:
        price trades below a confirmed swing low,
        penetrates it,
        then CLOSES back above it.

    Bearish:
        price trades above a confirmed swing high,
        penetrates it,
        then CLOSES back below it.

    The sweep candle itself must interact with an important
    4H area or 1H premium/discount boundary.

    This prevents every random 15M liquidity grab from becoming
    a signal.
    """

    if (
        df_15m is None
        or df_15m.empty
        or len(df_15m)
        < 2 * SWEEP_PIVOT_STRENGTH + 3
    ):
        return []

    atr = _last_atr(
        df_15m
    )

    if atr <= 0:
        return []

    highs, lows = _find_pivots(
        df_15m,
        SWEEP_PIVOT_STRENGTH,
    )

    if not highs and not lows:
        return []

    # --------------------------------------------------------
    # Important price boundaries
    # --------------------------------------------------------

    boundaries = []

    for zone in area_4h:

        boundaries.extend(
            [
                zone.low,
                zone.high,
                zone.midpoint,
            ]
        )

    if pd_range:

        if pd_range.get("low") is not None:
            boundaries.append(
                float(pd_range["low"])
            )

        if pd_range.get("high") is not None:
            boundaries.append(
                float(pd_range["high"])
            )

        if pd_range.get("mid") is not None:
            boundaries.append(
                float(pd_range["mid"])
            )

    if not boundaries:
        return []

    area_buffer = (
        atr
        * SWEEP_ZONE_ATR_BUFFER
    )

    def candle_at_aoi(
        bar_high: float,
        bar_low: float,
        level: float,
    ) -> bool:

        # Direct interaction with the important level.
        if (
            bar_low
            <= level + area_buffer
            and bar_high
            >= level - area_buffer
        ):
            return True

        return False

    # --------------------------------------------------------
    # Only recent sweeps
    # --------------------------------------------------------

    latest_ts = _timestamp(
        df_15m.index[-1]
    )

    cutoff = (
        latest_ts
        - pd.Timedelta(
            hours=12
        )
    )

    sweeps = []

    # ========================================================
    # HIGH SWEEP
    #
    # Buy-side liquidity taken.
    # This creates a bearish directional event.
    # ========================================================

    for pivot_idx, pivot_price in highs[-15:]:

        pivot_ts = _timestamp(
            df_15m.index[pivot_idx]
        )

        if pivot_ts < cutoff:
            continue

        # Need candles after the confirmed pivot.
        start = (
            pivot_idx
            + SWEEP_PIVOT_STRENGTH
            + 1
        )

        for j in range(
            start,
            len(df_15m),
        ):

            bar_ts = _timestamp(
                df_15m.index[j]
            )

            if bar_ts < cutoff:
                continue

            bar_high = float(
                df_15m["High"].iloc[j]
            )

            bar_low = float(
                df_15m["Low"].iloc[j]
            )

            bar_close = float(
                df_15m["Close"].iloc[j]
            )

            penetration = (
                bar_high
                - pivot_price
            )

            penetrated = (
                penetration
                >= atr
                * SWEEP_MIN_PENETRATION_ATR
            )

            closed_back = (
                bar_close
                < pivot_price
            )

            at_aoi = any(
                candle_at_aoi(
                    bar_high,
                    bar_low,
                    level,
                )
                for level in boundaries
            )

            if (
                penetrated
                and closed_back
                and at_aoi
            ):

                sweeps.append(
                    {
                        "bar_ts": bar_ts,
                        "level": float(
                            pivot_price
                        ),
                        "direction": -1,
                        "kind": "BSL",
                        "liquidity": "BUY_SIDE",
                        "aoi": True,
                        "penetration": float(
                            penetration
                        ),
                    }
                )

                # One sweep per pivot.
                break

    # ========================================================
    # LOW SWEEP
    #
    # Sell-side liquidity taken.
    # This creates a bullish directional event.
    # ========================================================

    for pivot_idx, pivot_price in lows[-15:]:

        pivot_ts = _timestamp(
            df_15m.index[pivot_idx]
        )

        if pivot_ts < cutoff:
            continue

        start = (
            pivot_idx
            + SWEEP_PIVOT_STRENGTH
            + 1
        )

        for j in range(
            start,
            len(df_15m),
        ):

            bar_ts = _timestamp(
                df_15m.index[j]
            )

            if bar_ts < cutoff:
                continue

            bar_high = float(
                df_15m["High"].iloc[j]
            )

            bar_low = float(
                df_15m["Low"].iloc[j]
            )

            bar_close = float(
                df_15m["Close"].iloc[j]
            )

            penetration = (
                pivot_price
                - bar_low
            )

            penetrated = (
                penetration
                >= atr
                * SWEEP_MIN_PENETRATION_ATR
            )

            closed_back = (
                bar_close
                > pivot_price
            )

            at_aoi = any(
                candle_at_aoi(
                    bar_high,
                    bar_low,
                    level,
                )
                for level in boundaries
            )

            if (
                penetrated
                and closed_back
                and at_aoi
            ):

                sweeps.append(
                    {
                        "bar_ts": bar_ts,
                        "level": float(
                            pivot_price
                        ),
                        "direction": 1,
                        "kind": "SSL",
                        "liquidity": "SELL_SIDE",
                        "aoi": True,
                        "penetration": float(
                            penetration
                        ),
                    }
                )

                break

    # --------------------------------------------------------
    # Sort newest first
    # --------------------------------------------------------

    sweeps.sort(
        key=lambda x: x["bar_ts"],
        reverse=True,
    )

    return sweeps


# ============================================================
# RECENT SWEEP
# ============================================================

def _recent_sweep(
    sweeps: list[dict],
    direction: int,
    df_1h: pd.DataFrame,
) -> dict | None:

    if not sweeps:
        return None

    matching = [
        sweep
        for sweep in sweeps
        if sweep.get(
            "direction"
        ) == direction
    ]

    if not matching:
        return None

    latest = max(
        matching,
        key=lambda x: x["bar_ts"],
    )

    if (
        df_1h is not None
        and not df_1h.empty
    ):

        latest_1h = _timestamp(
            df_1h.index[-1]
        )

        sweep_time = _timestamp(
            latest["bar_ts"]
        )

        max_age = pd.Timedelta(
            hours=SWEEP_LOOKBACK_1H_BARS
        )

        if (
            latest_1h
            - sweep_time
            > max_age
        ):
            return None

    return latest


# ============================================================
# 5M — BOS
# ============================================================

def _detect_5m_bos(
    df_5m: pd.DataFrame,
) -> dict | None:

    if (
        df_5m is None
        or df_5m.empty
        or len(df_5m) < 12
    ):
        return None

    highs, lows = _find_pivots(
        df_5m,
        3,
    )

    if not highs and not lows:
        return None

    current = df_5m.iloc[-1]
    previous = df_5m.iloc[-2]

    close = float(
        current["Close"]
    )

    previous_close = float(
        previous["Close"]
    )

    # --------------------------------------------------------
    # Bullish BOS
    # --------------------------------------------------------

    if highs:

        pivot_index, pivot_high = highs[-1]

        if (
            close > pivot_high
            and previous_close
            <= pivot_high
        ):

            return {
                "direction": 1,
                "bos_level": float(
                    pivot_high
                ),
                "bos_index": len(df_5m) - 1,
                "pivot_index": pivot_index,
            }

    # --------------------------------------------------------
    # Bearish BOS
    # --------------------------------------------------------

    if lows:

        pivot_index, pivot_low = lows[-1]

        if (
            close < pivot_low
            and previous_close
            >= pivot_low
        ):

            return {
                "direction": -1,
                "bos_level": float(
                    pivot_low
                ),
                "bos_index": len(df_5m) - 1,
                "pivot_index": pivot_index,
            }

    return None


# ============================================================
# 5M — FVG
# ============================================================

def _detect_fvg(
    df_5m: pd.DataFrame,
    direction: int,
    atr: float,
) -> tuple[float, float] | None:

    if len(df_5m) < 3:
        return None

    first = df_5m.iloc[-3]
    current = df_5m.iloc[-1]

    first_high = float(
        first["High"]
    )

    first_low = float(
        first["Low"]
    )

    current_high = float(
        current["High"]
    )

    current_low = float(
        current["Low"]
    )

    minimum_gap = (
        atr
        * FVG_SIZE_ATR_MULT
    )

    # Bullish FVG:
    # current low > high of candle -2
    if direction == 1:

        gap_low = first_high
        gap_high = current_low

        if (
            gap_high > gap_low
            and gap_high - gap_low
            >= minimum_gap
        ):
            return (
                gap_low,
                gap_high,
            )

    # Bearish FVG:
    # current high < low of candle -2
    if direction == -1:

        gap_low = current_high
        gap_high = first_low

        if (
            gap_high > gap_low
            and gap_high - gap_low
            >= minimum_gap
        ):
            return (
                gap_low,
                gap_high,
            )

    return None


# ============================================================
# 5M — ORDER BLOCK
# ============================================================

def _detect_order_block(
    df_5m: pd.DataFrame,
    direction: int,
    atr: float,
    bos_index: int,
) -> tuple[float, float, int] | None:
    """
    Finds the last meaningful opposite candle before BOS.
    """

    start = min(
        bos_index - 1,
        len(df_5m) - 2,
    )

    end = max(
        0,
        start - 7,
    )

    for i in range(
        start,
        end - 1,
        -1,
    ):

        candle = df_5m.iloc[i]

        o = float(
            candle["Open"]
        )

        c = float(
            candle["Close"]
        )

        h = float(
            candle["High"]
        )

        l = float(
            candle["Low"]
        )

        candle_range = h - l

        if candle_range <= 0:
            continue

        # Avoid tiny insignificant candles.
        if (
            candle_range
            < atr * OB_RANGE_ATR_MULT
        ):
            continue

        # Bullish BOS → bearish candle becomes bullish OB.
        if (
            direction == 1
            and c < o
        ):
            return (
                l,
                h,
                i,
            )

        # Bearish BOS → bullish candle becomes bearish OB.
        if (
            direction == -1
            and c > o
        ):
            return (
                l,
                h,
                i,
            )

    return None


# ============================================================
# ZONE INVALIDATION
# ============================================================

def _zone_invalidated(
    df_5m: pd.DataFrame,
    direction: int,
    ob_low: float,
    ob_high: float,
    fvg_low: float,
    fvg_high: float,
    created_index: int,
) -> bool:
    """
    A zone is invalidated ONLY by a later CLOSED candle.

    Bullish:
        close below zone low.

    Bearish:
        close above zone high.
    """

    if not USE_ZONE_INVALIDATION:
        return False

    if df_5m.empty:
        return False

    if created_index >= len(df_5m) - 1:
        return False

    for i in range(
        created_index + 1,
        len(df_5m),
    ):

        close = float(
            df_5m["Close"].iloc[i]
        )

        if direction == 1:

            ob_broken = (
                close < ob_low
            )

            fvg_broken = (
                close < fvg_low
            )

            if (
                ob_broken
                or fvg_broken
            ):
                return True

        else:

            ob_broken = (
                close > ob_high
            )

            fvg_broken = (
                close > fvg_high
            )

            if (
                ob_broken
                or fvg_broken
            ):
                return True

    return False


# ============================================================
# 5M — COMPLETE SETUP
# ============================================================

def detect_5m_setup(
    df_5m: pd.DataFrame,
) -> dict | None:
    """
    Detect:

        BOS
        +
        displacement
        +
        FVG
        +
        OB
        +
        zone validity

    on the latest CLOSED 5M candle.
    """

    if (
        df_5m is None
        or df_5m.empty
        or len(df_5m) < 15
    ):
        return None

    atr = _last_atr(
        df_5m
    )

    if atr <= 0:
        return None

    bos = _detect_5m_bos(
        df_5m
    )

    if bos is None:
        return None

    direction = bos[
        "direction"
    ]

    current = df_5m.iloc[-1]

    open_price = float(
        current["Open"]
    )

    close_price = float(
        current["Close"]
    )

    body = abs(
        close_price
        - open_price
    )

    # --------------------------------------------------------
    # Displacement
    # --------------------------------------------------------

    if (
        body
        < atr * DISPLACEMENT_ATR_MULT
    ):
        return None

    # Directional displacement.
    if direction == 1:

        if close_price <= open_price:
            return None

    else:

        if close_price >= open_price:
            return None

    # --------------------------------------------------------
    # FVG
    # --------------------------------------------------------

    fvg = _detect_fvg(
        df_5m,
        direction,
        atr,
    )

    if fvg is None:
        return None

    fvg_low, fvg_high = fvg

    # --------------------------------------------------------
    # OB
    # --------------------------------------------------------

    ob = _detect_order_block(
        df_5m,
        direction,
        atr,
        bos["bos_index"],
    )

    if ob is None:
        return None

    ob_low, ob_high, ob_index = ob

    # --------------------------------------------------------
    # The setup is created on the BOS candle.
    # --------------------------------------------------------

    created_index = bos[
        "bos_index"
    ]

    created_time = str(
        df_5m.index[
            created_index
        ]
    )

    # --------------------------------------------------------
    # Invalidation
    # --------------------------------------------------------

    if _zone_invalidated(
        df_5m=df_5m,
        direction=direction,
        ob_low=ob_low,
        ob_high=ob_high,
        fvg_low=fvg_low,
        fvg_high=fvg_high,
        created_index=created_index,
    ):
        return None

    return {
        "direction": direction,

        "ob_low": float(
            ob_low
        ),

        "ob_high": float(
            ob_high
        ),

        "fvg_low": float(
            fvg_low
        ),

        "fvg_high": float(
            fvg_high
        ),

        "bos_level": float(
            bos["bos_level"]
        ),

        "bos_index": int(
            created_index
        ),

        "created_index": int(
            created_index
        ),

        "created_time": created_time,

        "ob_index": int(
            ob_index
        ),

        "atr": float(
            atr
        ),
    }


# ============================================================
# 5M HISTORICAL ACTIVE SETUP
# ============================================================

def find_active_5m_setup(
    df_5m: pd.DataFrame,
    direction: int | None = None,
) -> dict | None:
    """
    Replays CLOSED 5M candles to find the most recent
    still-valid BOS/OB/FVG setup.

    This is important because a setup can remain valid
    after the BOS candle has passed.
    """

    if (
        df_5m is None
        or df_5m.empty
        or len(df_5m) < 20
    ):
        return None

    latest_setup = None

    # Start sufficiently far into the dataset so pivots
    # can be confirmed.
    start = 15

    for i in range(
        start,
        len(df_5m),
    ):

        prefix = df_5m.iloc[
            : i + 1
        ].copy()

        setup = detect_5m_setup(
            prefix
        )

        if setup is None:
            continue

        if (
            direction is not None
            and setup["direction"]
            != direction
        ):
            continue

        latest_setup = setup

    return latest_setup


# ============================================================
# ENTRY LOCATION
# ============================================================

def _validate_entry(
    direction: int,
    setup: dict,
    pd_range: dict,
    current_price: float,
) -> tuple[bool, str]:

    if not pd_range:
        return (
            False,
            "no premium/discount range",
        )

    midpoint = pd_range.get(
        "mid"
    )

    if midpoint is None:
        return (
            False,
            "no premium/discount midpoint",
        )

    if direction == 1:

        if current_price > midpoint:
            return (
                False,
                "long not in discount",
            )

        return (
            True,
            "discount",
        )

    if current_price < midpoint:
        return (
            False,
            "short not in premium",
        )

    return (
        True,
        "premium",
    )


# ============================================================
# SL / TP
# ============================================================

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

    atr = float(
        setup["atr"]
    )

    # --------------------------------------------------------
    # LONG
    # --------------------------------------------------------

    if direction == 1:

        sl = (
            setup["ob_low"]
            - atr * SL_ATR_BUFFER
        )

        risk = (
            current_price
            - sl
        )

        if risk <= 0:

            risk = (
                atr * 0.5
            )

            sl = (
                current_price
                - risk
            )

        tp = (
            current_price
            + risk * RR_TARGET
        )

        side = "LONG"

    # --------------------------------------------------------
    # SHORT
    # --------------------------------------------------------

    else:

        sl = (
            setup["ob_high"]
            + atr * SL_ATR_BUFFER
        )

        risk = (
            sl
            - current_price
        )

        if risk <= 0:

            risk = (
                atr * 0.5
            )

            sl = (
                current_price
                + risk
            )

        tp = (
            current_price
            - risk * RR_TARGET
        )

        side = "SHORT"

    rr = (
        abs(
            tp
            - current_price
        )
        / risk
        if risk > 0
        else 0.0
    )

    reason = (
        f"4H AOI + "
        f"1H {bias_label} + "
        f"15M {sweep_label} + "
        f"5M BOS/OB/FVG + "
        f"{location_label}"
    )

    return StrategySignal(
        symbol=symbol,
        direction=side,
        entry=round(
            current_price,
            5,
        ),
        stop_loss=round(
            sl,
            5,
        ),
        take_profit=round(
            tp,
            5,
        ),
        rr_ratio=round(
            rr,
            3,
        ),
        reason=reason,
        bar_time=bar_ts,
        htf_bias=bias_label,
        location=location_label,
        sweep=sweep_label,
        setup="5M BOS + OB + FVG",
    )


# ============================================================
# MAIN STRATEGY
# ============================================================

def analyze_market(
    symbol: str,
    frames: dict[str, pd.DataFrame],
    *,
    now: datetime | None = None,
) -> MarketAnalysis:

    result = MarketAnalysis(
        symbol=symbol,
        frames=frames,
    )

    df_4h = frames.get(
        "4H"
    )

    df_1h = frames.get(
        "1H"
    )

    df_15m = frames.get(
        "15M"
    )

    df_5m = frames.get(
        "5M"
    )

    # ========================================================
    # DATA CHECK
    # ========================================================

    missing = []

    for tf, df in (
        ("4H", df_4h),
        ("1H", df_1h),
        ("15M", df_15m),
        ("5M", df_5m),
    ):

        if (
            df is None
            or df.empty
        ):
            missing.append(tf)

    if missing:

        result.reason = (
            "missing timeframe data: "
            + ", ".join(missing)
        )

        return result

    # ========================================================
    # 1. 4H MAJOR AREA
    # ========================================================

    result.area_4h = detect_4h_area(
        df_4h
    )

    if not result.area_4h:

        result.reason = (
            "no confirmed 4H major area"
        )

        return result

    # ========================================================
    # 2. 1H BIAS
    # ========================================================

    result.bias_1h = detect_1h_bias(
        df_1h
    )

    if result.bias_1h == 0:

        result.reason = (
            "1H bias neutral"
        )

        return result

    # ========================================================
    # 3. PREMIUM / DISCOUNT
    # ========================================================

    result.premium_discount = (
        detect_premium_discount(
            df_1h
        )
    )

    if not result.premium_discount:

        result.reason = (
            "no valid 1H premium/discount range"
        )

        return result

    # ========================================================
    # 4. SESSION
    # ========================================================

    if not _in_session(now):

        result.reason = (
            "outside trading session"
        )

        return result

    # ========================================================
    # 5. 15M VALID LIQUIDITY SWEEP
    # ========================================================

    result.valid_sweeps = (
        detect_valid_sweeps(
            df_15m,
            result.area_4h,
            result.premium_discount,
            now=now,
        )
    )

    if not result.valid_sweeps:

        result.reason = (
            "no valid 15M liquidity sweep at AOI"
        )

        return result

    # ========================================================
    # 6. MATCH SWEEP WITH 1H BIAS
    # ========================================================

    sweep = _recent_sweep(
        result.valid_sweeps,
        result.bias_1h,
        df_1h,
    )

    if sweep is None:

        result.reason = (
            "no recent sweep matching 1H bias"
        )

        return result

    # ========================================================
    # 7. 5M ACTIVE SETUP
    # ========================================================

    setup = find_active_5m_setup(
        df_5m,
        direction=result.bias_1h,
    )

    result.setup_5m = setup

    if setup is None:

        result.reason = (
            "no active valid 5M BOS/OB/FVG setup"
        )

        return result

    # ========================================================
    # 8. 5M SETUP MUST OCCUR AFTER SWEEP
    # ========================================================

    sweep_time = _timestamp(
        sweep["bar_ts"]
    )

    setup_time = _timestamp(
        setup["created_time"]
    )

    if setup_time <= sweep_time:

        result.reason = (
            "5M setup occurred before 15M liquidity sweep"
        )

        return result

    # ========================================================
    # 9. CURRENT PRICE
    # ========================================================

    current_price = float(
        df_5m["Close"].iloc[-1]
    )

    # ========================================================
    # 10. PREMIUM / DISCOUNT
    # ========================================================

    valid_location, location = (
        _validate_entry(
            direction=result.bias_1h,
            setup=setup,
            pd_range=result.premium_discount,
            current_price=current_price,
        )
    )

    if not valid_location:

        result.reason = location

        return result

    # ========================================================
    # 11. OPTIONAL RETEST LOGIC
    # ========================================================

    if USE_RETEST_ENTRY:

        if result.bias_1h == 1:

            touched_zone = (
                current_price
                <= setup["ob_high"]
                and current_price
                >= setup["fvg_low"]
            )

        else:

            touched_zone = (
                current_price
                >= setup["ob_low"]
                and current_price
                <= setup["fvg_high"]
            )

        # Do not reject a valid setup solely because price
        # has moved away from the zone after the BOS.
        # The setup remains valid and the worker can monitor it.
        if not touched_zone:
            location = (
                location
                + " | WAITING_RETEST"
            )

    # ========================================================
    # 12. BUILD SIGNAL
    # ========================================================

    bias_label = (
        "BULLISH"
        if result.bias_1h == 1
        else "BEARISH"
    )

    sweep_label = (
        f"{sweep['kind']} "
        f"{sweep['liquidity']} "
        f"sweep @ "
        f"{sweep['level']:.5g}"
    )

    result.signal = compute_sl_tp(
        direction=result.bias_1h,
        setup=setup,
        symbol=symbol,
        current_price=current_price,
        bar_ts=str(
            df_5m.index[-1]
        ),
        bias_label=bias_label,
        location_label=location,
        sweep_label=sweep_label,
    )

    # ========================================================
    # DIAGNOSTICS
    # ========================================================

    result.diagnostics = {

        "bias_1h": result.bias_1h,

        "bias_label": bias_label,

        "area_4h_count": len(
            result.area_4h
        ),

        "sweeps_count": len(
            result.valid_sweeps
        ),

        "selected_sweep": sweep,

        "premium_discount": (
            result.premium_discount
        ),

        "active_5m_setup": setup,

        "session": _in_session(
            now
        ),

        "retest_mode": (
            USE_RETEST_ENTRY
        ),

        "zone_invalidation": (
            USE_ZONE_INVALIDATION
        ),
    }

    result.reason = (
        "VALID SIGNAL: "
        "4H AOI → "
        "1H bias → "
        "15M liquidity sweep → "
        "5M BOS/OB/FVG"
    )

    return result
