"""
data_loader.py — OHLCV fetching for DESTINY SCALP.

Fetches 4H (via 1H resample), 1H, 15M, and 5M.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from config import INTERVAL_MAP, OHLCV, TF_MINUTES


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _clean_ohlcv(df, tail=None):
    empty = pd.DataFrame(columns=OHLCV)
    if df is None or df.empty:
        return empty
    out = df.copy()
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


def _drop_forming_bar(df, bar_minutes):
    if df is None or df.empty:
        return df
    last_ts = pd.Timestamp(df.index[-1])
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    if last_ts + pd.Timedelta(minutes=bar_minutes) > pd.Timestamp(_utc_now()):
        return df.iloc[:-1]
    return df


def _resample(df, rule):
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


def fetch_ohlcv(symbol, timeframe, *, closed_only=True, tail=None):
    """
    Fetch OHLCV for one symbol and one timeframe.

    timeframe: "4H" | "1H" | "15M" | "5M"
    """
    if timeframe not in INTERVAL_MAP:
        raise ValueError(
            f"unsupported timeframe {timeframe!r}; "
            f"expected one of {list(INTERVAL_MAP)}"
        )

    cfg = INTERVAL_MAP[timeframe]
    interval = cfg["interval"]
    period = cfg["period"]
    needs_resample = cfg.get("resample", False)
    resample_rule = cfg.get("resample_rule")

    df = pd.DataFrame(columns=OHLCV)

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
        df = _clean_ohlcv(dl, tail=None if needs_resample else tail)
    except Exception:
        pass

    if df.empty:
        try:
            raw = yf.Ticker(symbol).history(
                period=period,
                interval=interval,
                auto_adjust=False,
                actions=False,
            )
            df = _clean_ohlcv(raw, tail=None if needs_resample else tail)
        except Exception:
            pass

    if df.empty:
        return df

    # Drop the 1H forming bar before resampling
    if needs_resample and closed_only:
        df = _drop_forming_bar(df, 60)

    if needs_resample and resample_rule:
        df = _resample(df, resample_rule)

    bar_min = TF_MINUTES.get(timeframe, 0)
    if closed_only and bar_min:
        df = _drop_forming_bar(df, bar_min)

    if tail is not None and tail > 0:
        df = df.tail(tail)

    return df


def fetch_all_timeframes(symbol, *, closed_only=True):
    """
    Fetch 4H, 1H, 15M, 5M for one symbol in one call.
    """
    return {
        tf: fetch_ohlcv(symbol, tf, closed_only=closed_only)
        for tf in ("4H", "1H", "15M", "5M")
    }
