"""
data_loader.py — DESTINY SCALP market data engine.

Current provider:
    Yahoo Finance via yfinance.

Important:
    GC=F = COMEX Gold Futures, NOT spot XAUUSD.

Supported:
    4H
    1H
    15M
    5M
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from config import INTERVAL_MAP, OHLCV, TF_MINUTES

log = logging.getLogger("scalp_data")


# ============================================================
# CONSTANTS
# ============================================================

SUPPORTED_TIMEFRAMES = (
    "4H",
    "1H",
    "15M",
    "5M",
)

# Yahoo Finance can reject some long intraday requests.
# These periods are intentionally conservative.
SAFE_PERIODS = {
    "4H": "120d",
    "1H": "60d",
    "15M": "60d",
    "5M": "60d",
}


# ============================================================
# TIME
# ============================================================

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)

    if ts.tzinfo is None:
        return ts.tz_localize("UTC")

    return ts.tz_convert("UTC")


# ============================================================
# EMPTY FRAME
# ============================================================

def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        columns=OHLCV,
        index=pd.DatetimeIndex(
            [],
            tz="UTC",
            name="Datetime",
        ),
    )


# ============================================================
# CLEAN DATA
# ============================================================

def _clean_ohlcv(
    df,
    tail=None,
) -> pd.DataFrame:

    if df is None:
        return _empty()

    if not isinstance(df, pd.DataFrame):
        return _empty()

    if df.empty:
        return _empty()

    out = df.copy()

    # --------------------------------------------------------
    # Flatten Yahoo MultiIndex
    # --------------------------------------------------------

    if isinstance(
        out.columns,
        pd.MultiIndex,
    ):
        flattened = []

        for col in out.columns:
            if isinstance(col, tuple):
                # Yahoo commonly returns:
                # ("Open", "GC=F")
                # ("High", "GC=F")
                flattened.append(col[0])
            else:
                flattened.append(col)

        out.columns = flattened

    # Remove duplicate columns.
    out = out.loc[
        :,
        ~out.columns.duplicated(),
    ]

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required = {
        "Open",
        "High",
        "Low",
        "Close",
    }

    missing = required.difference(
        out.columns
    )

    if missing:
        log.warning(
            "OHLCV missing columns: %s",
            sorted(missing),
        )
        return _empty()

    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    # --------------------------------------------------------
    # Select OHLCV
    # --------------------------------------------------------

    try:
        out = out[
            [
                "Open",
                "High",
                "Low",
                "Close",
                "Volume",
            ]
        ].copy()
    except Exception:
        return _empty()

    # --------------------------------------------------------
    # Numeric
    # --------------------------------------------------------

    for col in OHLCV:
        out[col] = pd.to_numeric(
            out[col],
            errors="coerce",
        )

    out = out.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close",
        ]
    )

    if out.empty:
        return _empty()

    # --------------------------------------------------------
    # Index
    # --------------------------------------------------------

    try:
        idx = pd.to_datetime(
            out.index,
            utc=True,
            errors="coerce",
        )

        out.index = idx
    except Exception:
        return _empty()

    out = out[
        ~out.index.isna()
    ]

    out = out[
        ~out.index.duplicated(
            keep="last"
        )
    ]

    out = out.sort_index()

    # --------------------------------------------------------
    # Optional tail
    # --------------------------------------------------------

    if (
        tail is not None
        and int(tail) > 0
    ):
        out = out.tail(
            int(tail)
        )

    return out


# ============================================================
# FORMING CANDLE
# ============================================================

def _drop_forming_bar(
    df: pd.DataFrame,
    bar_minutes: int,
) -> pd.DataFrame:

    if (
        df is None
        or df.empty
        or bar_minutes <= 0
    ):
        return df

    out = df.copy()

    try:
        last_ts = _utc_timestamp(
            out.index[-1]
        )
    except Exception:
        return out

    now = pd.Timestamp(
        _utc_now()
    )

    # If candle has not finished, remove it.
    if (
        last_ts
        + pd.Timedelta(
            minutes=bar_minutes
        )
        > now
    ):
        return out.iloc[:-1]

    return out


# ============================================================
# RESAMPLE
# ============================================================

def _resample(
    df: pd.DataFrame,
    rule: str,
) -> pd.DataFrame:

    if df is None or df.empty:
        return _empty()

    try:
        source = _clean_ohlcv(df)

        if source.empty:
            return _empty()

        result = (
            source.resample(
                rule,
                label="left",
                closed="left",
                origin="start_day",
            )
            .agg(
                {
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }
            )
        )

        result = result.dropna(
            subset=[
                "Open",
                "High",
                "Low",
                "Close",
            ]
        )

        return _clean_ohlcv(result)

    except Exception as exc:
        log.exception(
            "Resampling failed: %s",
            exc,
        )

        return _empty()


# ============================================================
# YAHOO DOWNLOAD
# ============================================================

def _download_yahoo(
    symbol: str,
    interval: str,
    period: str,
) -> pd.DataFrame:

    log.info(
        "Yahoo download: %s | interval=%s | period=%s",
        symbol,
        interval,
        period,
    )

    try:
        data = yf.download(
            tickers=symbol,
            period=period,
            interval=interval,
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
            group_by="column",
        )

        cleaned = _clean_ohlcv(data)

        if not cleaned.empty:
            return cleaned

    except Exception as exc:
        log.warning(
            "yf.download failed for %s: %s",
            symbol,
            exc,
        )

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    try:
        ticker = yf.Ticker(symbol)

        data = ticker.history(
            period=period,
            interval=interval,
            auto_adjust=False,
            actions=False,
        )

        cleaned = _clean_ohlcv(data)

        if not cleaned.empty:
            return cleaned

    except Exception as exc:
        log.warning(
            "Ticker.history failed for %s: %s",
            symbol,
            exc,
        )

    return _empty()


# ============================================================
# FETCH ONE TIMEFRAME
# ============================================================

def fetch_ohlcv(
    symbol,
    timeframe,
    *,
    closed_only=True,
    tail=None,
):
    """
    Fetch OHLCV for one timeframe.

    Supported:
        4H
        1H
        15M
        5M
    """

    timeframe = str(
        timeframe
    ).upper()

    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe "
            f"{timeframe!r}. "
            f"Expected one of "
            f"{SUPPORTED_TIMEFRAMES}"
        )

    if not symbol:
        raise ValueError(
            "Symbol cannot be empty."
        )

    cfg = INTERVAL_MAP.get(
        timeframe,
        {},
    )

    interval = cfg.get(
        "interval"
    )

    if not interval:
        raise ValueError(
            f"No interval configured "
            f"for {timeframe}"
        )

    # Use a safe period rather than
    # blindly trusting a potentially
    # unsupported config period.
    period = SAFE_PERIODS.get(
        timeframe,
        cfg.get(
            "period",
            "30d",
        ),
    )

    needs_resample = bool(
        cfg.get(
            "resample",
            False,
        )
    )

    resample_rule = cfg.get(
        "resample_rule"
    )

    # --------------------------------------------------------
    # Fetch source data
    # --------------------------------------------------------

    raw = _download_yahoo(
        symbol=symbol,
        interval=interval,
        period=period,
    )

    if raw.empty:
        log.error(
            "NO DATA: %s %s",
            symbol,
            timeframe,
        )

        return _empty()

    # --------------------------------------------------------
    # 4H
    #
    # Download 1H, remove the unfinished
    # 1H candle, then build confirmed 4H.
    # --------------------------------------------------------

    if needs_resample:

        if closed_only:
            raw = _drop_forming_bar(
                raw,
                60,
            )

        if raw.empty:
            return _empty()

        if not resample_rule:
            raise ValueError(
                f"Missing resample_rule "
                f"for {timeframe}"
            )

        df = _resample(
            raw,
            resample_rule,
        )

    else:
        df = raw

    if df.empty:
        return _empty()

    # --------------------------------------------------------
    # Remove unfinished final candle.
    # --------------------------------------------------------

    if closed_only:

        minutes = TF_MINUTES.get(
            timeframe,
            0,
        )

        if minutes > 0:
            df = _drop_forming_bar(
                df,
                minutes,
            )

    # --------------------------------------------------------
    # Final cleanup
    # --------------------------------------------------------

    df = _clean_ohlcv(df)

    if df.empty:
        return _empty()

    if (
        tail is not None
        and int(tail) > 0
    ):
        df = df.tail(
            int(tail)
        )

    log.info(
        "Loaded %s %s: %d closed candles | %s → %s",
        symbol,
        timeframe,
        len(df),
        df.index[0],
        df.index[-1],
    )

    return df


# ============================================================
# ALL TIMEFRAMES
# ============================================================

def fetch_all_timeframes(
    symbol,
    *,
    closed_only=True,
):
    """
    Fetch all four strategy timeframes.
    """

    result = {}

    for timeframe in SUPPORTED_TIMEFRAMES:

        try:
            result[timeframe] = fetch_ohlcv(
                symbol,
                timeframe,
                closed_only=closed_only,
            )

        except Exception as exc:
            log.exception(
                "Failed loading %s %s",
                symbol,
                timeframe,
            )

            result[timeframe] = _empty()

    return result
