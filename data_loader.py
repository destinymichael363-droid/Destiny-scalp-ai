"""
data_loader.py — DESTINY SCALP market data engine.

Provider:
    Twelve Data

Symbols:
    XAU/USD  = Gold Spot
    BTC/USD  = Bitcoin

Timeframes:
    4H
    1H
    15M
    5M

Important:
    Strategy decisions use CLOSED candles only.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
import requests

from config import (
    DATA_OUTPUTSIZE,
    INTERVAL_MAP,
    OHLCV,
    TF_MINUTES,
    TWELVE_DATA_API_KEY_ENV,
    TWELVE_DATA_BASE_URL,
)

log = logging.getLogger("scalp_data")

SUPPORTED_TIMEFRAMES = (
    "4H",
    "1H",
    "15M",
    "5M",
)

REQUEST_TIMEOUT = 20
RETRY_COUNT = 2


def _utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _get_api_key() -> str:
    api_key = os.getenv(TWELVE_DATA_API_KEY_ENV, "").strip()
    if not api_key:
        raise RuntimeError(
            f"Missing {TWELVE_DATA_API_KEY_ENV}. "
            "Add your Twelve Data API key to Railway Variables."
        )
    return api_key


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        columns=OHLCV,
        index=pd.DatetimeIndex([], tz="UTC", name="Datetime"),
    )


def _clean_ohlcv(df, tail=None) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return _empty()

    out = df.copy()

    rename_map = {}
    for col in out.columns:
        name = str(col).strip().lower()
        if name == "open":
            rename_map[col] = "Open"
        elif name == "high":
            rename_map[col] = "High"
        elif name == "low":
            rename_map[col] = "Low"
        elif name == "close":
            rename_map[col] = "Close"
        elif name == "volume":
            rename_map[col] = "Volume"

    out = out.rename(columns=rename_map)

    required = {"Open", "High", "Low", "Close"}
    missing = required.difference(out.columns)
    if missing:
        log.warning("OHLCV missing columns: %s", sorted(missing))
        return _empty()

    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    try:
        out = out[["Open", "High", "Low", "Close", "Volume"]].copy()
    except Exception:
        return _empty()

    for col in OHLCV:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    if out.empty:
        return _empty()

    try:
        out.index = pd.to_datetime(out.index, utc=True, errors="coerce")
    except Exception:
        return _empty()

    out = out[~out.index.isna()]
    out = out[~out.index.duplicated(keep="last")]
    out = out.sort_index()

    if tail is not None and int(tail) > 0:
        out = out.tail(int(tail))

    return out


def _drop_forming_bar(df: pd.DataFrame, bar_minutes: int) -> pd.DataFrame:
    if df is None or df.empty or bar_minutes <= 0:
        return df

    out = df.copy()
    try:
        last_ts = _utc_timestamp(out.index[-1])
    except Exception:
        return out

    now = pd.Timestamp.now(tz="UTC")
    if last_ts + pd.Timedelta(minutes=bar_minutes) > now:
        return out.iloc[:-1]

    return out


def _request_time_series(symbol: str, interval: str, outputsize: int) -> pd.DataFrame:
    api_key = _get_api_key()
    url = f"{TWELVE_DATA_BASE_URL.rstrip('/')}/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": int(outputsize),
        "apikey": api_key,
        "format": "JSON",
    }

    last_error = None

    for attempt in range(1, RETRY_COUNT + 1):
        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            payload = response.json()

            if isinstance(payload, dict):
                if payload.get("status") == "error":
                    message = payload.get("message", "Unknown Twelve Data error")
                    code = payload.get("code", "unknown")
                    raise RuntimeError(f"Twelve Data error {code}: {message}")
                values = payload.get("values")
            else:
                values = None

            if not values:
                raise RuntimeError(f"No price data returned for {symbol} {interval}.")

            rows = []
            for item in values:
                if not isinstance(item, dict):
                    continue
                dt = item.get("datetime")
                if not dt:
                    continue
                rows.append(
                    {
                        "Datetime": dt,
                        "Open": item.get("open"),
                        "High": item.get("high"),
                        "Low": item.get("low"),
                        "Close": item.get("close"),
                        "Volume": item.get("volume", 0),
                    }
                )

            if not rows:
                raise RuntimeError(f"Empty OHLC response for {symbol} {interval}.")

            df = pd.DataFrame(rows).set_index("Datetime")
            cleaned = _clean_ohlcv(df)
            if cleaned.empty:
                raise RuntimeError(f"Invalid OHLC data for {symbol} {interval}.")

            log.info(
                "Twelve Data loaded: %s | %s | %d candles",
                symbol,
                interval,
                len(cleaned),
            )
            return cleaned

        except Exception as exc:
            last_error = exc
            log.warning(
                "Twelve Data request failed (attempt %d/%d): %s %s — %s",
                attempt,
                RETRY_COUNT,
                symbol,
                interval,
                exc,
            )

    raise RuntimeError(f"Unable to load {symbol} {interval}: {last_error}")


def fetch_ohlcv(symbol, timeframe, *, closed_only=True, tail=None):
    """Fetch OHLCV for one timeframe (4H, 1H, 15M, 5M)."""
    timeframe = str(timeframe).upper()
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe {timeframe!r}. Expected one of {SUPPORTED_TIMEFRAMES}"
        )

    if not symbol:
        raise ValueError("Symbol cannot be empty.")

    cfg = INTERVAL_MAP.get(timeframe, {})
    interval = cfg.get("interval")
    if not interval:
        raise ValueError(f"No interval configured for {timeframe}")

    outputsize = DATA_OUTPUTSIZE.get(timeframe, 1000)

    log.info(
        "Fetching %s | %s | interval=%s | outputsize=%s",
        symbol,
        timeframe,
        interval,
        outputsize,
    )

    try:
        df = _request_time_series(
            symbol=symbol,
            interval=interval,
            outputsize=outputsize,
        )
    except Exception as exc:
        log.error("DATA FAILURE: %s %s — %s", symbol, timeframe, exc)
        return _empty()

    if df.empty:
        return _empty()

    if closed_only:
        minutes = TF_MINUTES.get(timeframe, 0)
        if minutes > 0:
            df = _drop_forming_bar(df, minutes)

    if df.empty:
        return _empty()

    df = _clean_ohlcv(df)
    if df.empty:
        return _empty()

    if tail is not None and int(tail) > 0:
        df = df.tail(int(tail))

    log.info(
        "Loaded %s %s: %d CLOSED candles | %s -> %s",
        symbol,
        timeframe,
        len(df),
        df.index[0],
        df.index[-1],
    )
    return df


def fetch_all_timeframes(symbol, *, closed_only=True):
    """Fetch 4H, 1H, 15M, 5M for one symbol."""
    result = {}
    for timeframe in SUPPORTED_TIMEFRAMES:
        try:
            result[timeframe] = fetch_ohlcv(
                symbol,
                timeframe,
                closed_only=closed_only,
            )
        except Exception:
            log.exception("Failed loading %s %s", symbol, timeframe)
            result[timeframe] = _empty()
    return result
