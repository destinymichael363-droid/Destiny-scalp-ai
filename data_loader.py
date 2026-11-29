"""
data_loader.py — DESTINY SCALP market data engine (Zero API Keys Required).

Providers:
    BTC/USD -> Binance Public Market Data API (no API key), fallback to Yahoo Finance
    XAU/USD -> Yahoo Finance (GC=F, no API key), fallback to biquote.io (XAUUSD)

Timeframes:
    4H, 1H, 15M, 5M

Important:
    Strategy decisions use CLOSED candles only.
"""

from __future__ import annotations

import logging

import pandas as pd
import requests
import yfinance as yf

from config import (
    DATA_OUTPUTSIZE,
    OHLCV,
    TF_MINUTES,
)

log = logging.getLogger("scalp_data")

SUPPORTED_TIMEFRAMES = ("4H", "1H", "15M", "5M")
REQUEST_TIMEOUT = 20
RETRY_COUNT = 2

BINANCE_INTERVAL_MAP = {
    "4H": "4h",
    "1H": "1h",
    "15M": "15m",
    "5M": "5m",
}

BIQUOTE_INTERVAL_MAP = {
    "4H": "4h",
    "1H": "1h",
    "15M": "15m",
    "5M": "5m",
}

YF_INTERVAL_MAP = {
    "4H": ("1h", "730d"),
    "1H": ("1h", "730d"),
    "15M": ("15m", "60d"),
    "5M": ("5m", "60d"),
}


def _utc_timestamp(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        columns=OHLCV,
        index=pd.DatetimeIndex([], tz="UTC", name="Datetime"),
    )


def _clean_ohlcv(df: pd.DataFrame, tail=None) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return _empty()

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]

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
    if required.difference(out.columns):
        return _empty()

    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    out = out[["Open", "High", "Low", "Close", "Volume"]].copy()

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

    try:
        last_ts = _utc_timestamp(df.index[-1])
    except Exception:
        return df

    now = pd.Timestamp.now(tz="UTC")
    if last_ts + pd.Timedelta(minutes=bar_minutes) > now:
        return df.iloc[:-1]

    return df


def _fetch_binance_btc(timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch public BTC/USDT candles from Binance without an API key."""
    interval = BINANCE_INTERVAL_MAP[timeframe]
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {
        "symbol": "BTCUSDT",
        "interval": interval,
        "limit": min(int(limit), 1000),
    }

    resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    raw = resp.json()

    if not isinstance(raw, list) or not raw:
        raise RuntimeError(f"Empty Binance response for BTCUSDT {timeframe}")

    rows = [
        {
            "Datetime": pd.to_datetime(int(k[0]), unit="ms", utc=True),
            "Open": k[1],
            "High": k[2],
            "Low": k[3],
            "Close": k[4],
            "Volume": k[5],
        }
        for k in raw
    ]

    df = pd.DataFrame(rows).set_index("Datetime")
    return _clean_ohlcv(df)


def _fetch_biquote_ohlc(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch public OHLC candles from biquote.io without an API key."""
    clean_symbol = symbol.replace("/", "").upper()
    interval = BIQUOTE_INTERVAL_MAP[timeframe]
    url = f"https://biquote.io/api/{clean_symbol}/ohlc"
    params = {
        "interval": interval,
        "limit": min(int(limit), 1000),
    }

    resp = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    payload = resp.json()

    bars = payload.get("bars") if isinstance(payload, dict) else None
    if not bars:
        raise RuntimeError(f"Empty biquote response for {clean_symbol} {timeframe}")

    rows = [
        {
            "Datetime": bar.get("openTime"),
            "Open": bar.get("open"),
            "High": bar.get("high"),
            "Low": bar.get("low"),
            "Close": bar.get("close"),
            "Volume": bar.get("volume", 0.0),
        }
        for bar in bars
        if isinstance(bar, dict) and bar.get("openTime")
    ]

    df = pd.DataFrame(rows).set_index("Datetime")
    return _clean_ohlcv(df)


def _fetch_yfinance(ticker: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetch public OHLCV candles from Yahoo Finance without an API key."""
    yf_interval, period = YF_INTERVAL_MAP[timeframe]
    raw = yf.download(
        tickers=ticker,
        interval=yf_interval,
        period=period,
        progress=False,
        auto_adjust=False,
        threads=False,
    )

    cleaned = _clean_ohlcv(raw)
    if cleaned.empty:
        raise RuntimeError(f"Empty Yahoo Finance response for {ticker} {timeframe}")

    if timeframe == "4H":
        cleaned = (
            cleaned.resample("4h")
            .agg(
                {
                    "Open": "first",
                    "High": "max",
                    "Low": "min",
                    "Close": "last",
                    "Volume": "sum",
                }
            )
            .dropna(subset=["Open", "High", "Low", "Close"])
        )

    return cleaned.tail(int(limit))


def _request_keyless_series(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    clean_symbol = symbol.replace("/", "").upper()
    last_error = None

    for attempt in range(1, RETRY_COUNT + 1):
        try:
            if clean_symbol in ("BTCUSD", "BTCUSDT"):
                try:
                    df = _fetch_binance_btc(timeframe, limit)
                    if not df.empty:
                        return df
                except Exception as binance_exc:
                    log.warning("Binance failed for %s %s, falling back to Yahoo Finance: %s", symbol, timeframe, binance_exc)
                return _fetch_yfinance("BTC-USD", timeframe, limit)

            if clean_symbol == "XAUUSD":
                try:
                    df = _fetch_yfinance("GC=F", timeframe, limit)
                    if not df.empty:
                        return df
                except Exception as yf_exc:
                    log.warning("Yahoo Finance failed for %s %s, falling back to biquote: %s", symbol, timeframe, yf_exc)
                return _fetch_biquote_ohlc("XAUUSD", timeframe, limit)

            return _fetch_yfinance(symbol, timeframe, limit)
        except Exception as exc:
            last_error = exc
            log.warning(
                "Keyless data request failed (attempt %d/%d): %s %s — %s",
                attempt,
                RETRY_COUNT,
                symbol,
                timeframe,
                exc,
            )

    raise RuntimeError(f"Unable to load {symbol} {timeframe}: {last_error}")


def fetch_ohlcv(symbol, timeframe, *, closed_only=True, tail=None):
    """Fetch OHLCV for one timeframe (4H, 1H, 15M, 5M) with zero API keys."""
    timeframe = str(timeframe).upper()
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(
            f"Unsupported timeframe {timeframe!r}. Expected one of {SUPPORTED_TIMEFRAMES}"
        )

    if not symbol:
        raise ValueError("Symbol cannot be empty.")

    limit = DATA_OUTPUTSIZE.get(timeframe, 1000)

    try:
        df = _request_keyless_series(symbol=symbol, timeframe=timeframe, limit=limit)
    except Exception as exc:
        log.error("DATA FAILURE: %s %s — %s", symbol, timeframe, exc)
        return _empty()

    if df.empty:
        return _empty()

    if closed_only:
        minutes = TF_MINUTES.get(timeframe, 0)
        if minutes > 0:
            df = _drop_forming_bar(df, minutes)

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
