"""
data_loader.py — OHLCV fetching for DESTINY SCALP.

Fetches 1H, 15M, and 5M data from yfinance. Handles forming-bar
removal, column normalisation, and resampling.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from config import INTERVAL_MAP, OHLCV, TF_MINUTES


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _clean_ohlcv(
    df: pd.DataFrame | None,
    tail: int | None = None,
) -> pd.DataFrame:
    """Normalise raw yfinance data to standard OHLCV format."""
    empty = pd.DataFrame(columns=OHLCV)

    if df is None or df.empty:
        return empty

    out = df.copy()

    # yfinance sometimes returns MultiIndex columns for single tickers
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)

    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(out.columns):
        return empty

    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    out = out[OHLCV].copy()

    for col in OHLCV:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()

    if tail is not None and tail > 0:
        out = out.tail(tail)

    return out


def _drop_forming_bar(df: pd.DataFrame, bar_minutes: int) -> pd.DataFrame:
    """
    Remove the current still-forming candle.

    yfinance timestamps mark the bar's START, so a bar is still forming
    if its start + duration > now.
    """
    if df is None or df.empty:
        return df

    last_ts = pd.Timestamp(df.index[-1])

    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")

    if last_ts + pd.Timedelta(minutes=bar_minutes) > pd.Timestamp(_utc_now()):
        return df.iloc[:-1]

    return df


def _resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV to a higher timeframe (e.g. '4h', '1D')."""
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLCV)

    try:
        res = df.resample(rule, label="left", closed="left").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        })
        return _clean_ohlcv(res)
    except Exception:
        return pd.DataFrame(columns=OHLCV)


def fetch_ohlcv(
    symbol: str,
    timeframe: str,
    *,
    closed_only: bool = True,
    tail: int | None = None,
) -> pd.DataFrame:
    """
    Fetch OHLCV for one symbol and one timeframe.

    timeframe must be one of: "1H", "15M", "5M"
    closed_only: drop the current forming bar
    tail: keep only the last N bars (None = all available)

    Returns empty DataFrame if fetch fails.
    """
    if timeframe not in INTERVAL_MAP:
        raise ValueError(
            f"unsupported timeframe {timeframe!r}; "
            f"expected one of {list(INTERVAL_MAP)}"
        )

    cfg = INTERVAL_MAP[timeframe]
    interval = cfg["interval"]
    period = cfg["period"]

    df = pd.DataFrame(columns=OHLCV)

    # Primary: bulk download
    try:
        dl = yf.download(
            tickers=symbol,
            period=period,
            interval=interval,
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
        )
        df = _clean_ohlcv(dl, tail=tail)
    except Exception:
        pass

    # Fallback: Ticker.history
    if df.empty:
        try:
            raw = yf.Ticker(symbol).history(
                period=period,
                interval=interval,
                auto_adjust=False,
                actions=False,
            )
            df = _clean_ohlcv(raw, tail=tail)
        except Exception:
            pass

    if df.empty:
        return df

    bar_min = TF_MINUTES.get(timeframe, 0)
    if closed_only and bar_min:
        df = _drop_forming_bar(df, bar_min)

    return df


def fetch_all_timeframes(
    symbol: str,
    *,
    closed_only: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Fetch 1H, 15M, and 5M for one symbol in one call.

    Returns {"1H": df, "15M": df, "5M": df}.
    """
    return {
        tf: fetch_ohlcv(symbol, tf, closed_only=closed_only)
        for tf in ("1H", "15M", "5M")
  }
