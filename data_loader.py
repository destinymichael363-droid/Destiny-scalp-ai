from __future__ import annotations

import logging
import os
import requests
import pandas as pd
import yfinance as yf

from config import OHLCV, TF_MINUTES

log = logging.getLogger("scalp_data")

SUPPORTED_TIMEFRAMES = ("4H", "1H", "15M")

BINANCE_INTERVAL_MAP = {"4H": "4h", "1H": "1h", "15M": "15m"}
YF_INTERVAL_MAP = {
    "4H": ("1h", "730d"),
    "1H": ("1h", "730d"),
    "15M": ("15m", "60d"),
}

def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC", name="Datetime"))

def _clean_ohlcv(df: pd.DataFrame, tail=None) -> pd.DataFrame:
    if df is None or df.empty:
        return _empty()
    out = df.copy()
    
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] if isinstance(c, tuple) else c for c in out.columns]

    rename = {}
    for col in out.columns:
        name = str(col).strip().lower()
        if name == "open": rename[col] = "Open"
        elif name == "high": rename[col] = "High"
        elif name == "low": rename[col] = "Low"
        elif name == "close": rename[col] = "Close"
        elif name == "volume": rename[col] = "Volume"
    out = out.rename(columns=rename)

    if {"Open", "High", "Low", "Close"}.difference(out.columns):
        return _empty()
    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    out = out[["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in OHLCV:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        
    out = out.dropna(subset=["Open", "High", "Low", "Close"])
    out.index = pd.to_datetime(out.index, utc=True)
    out = out[~out.index.duplicated(keep="last")].sort_index()

    if tail is not None:
        out = out.tail(int(tail))
    return out

def _drop_forming_bar(df: pd.DataFrame, bar_minutes: int) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    last_ts = df.index[-1]
    if last_ts + pd.Timedelta(minutes=bar_minutes) > pd.Timestamp.now(tz="UTC"):
        return df.iloc[:-1]
    return df

def _fetch_twelvedata(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    api_key = (os.getenv("TWELVE_DATA_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Twelve Data API key missing")
        
    td_interval = {"15M": "15min", "1H": "1h", "4H": "4h"}.get(timeframe)
    
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": td_interval,
        "outputsize": min(limit, 5000),
        "apikey": api_key,
        "format": "JSON"
    }
    
    resp = requests.get(url, params=params, timeout=15)
    data = resp.json()
    if data.get("status") == "error" or "values" not in data:
        raise RuntimeError(f"TwelveData error: {data.get('message', 'Unknown')}")
        
    rows = []
    for v in data["values"]:
        rows.append({
            "Datetime": v["datetime"],
            "Open": float(v["open"]),
            "High": float(v["high"]),
            "Low": float(v["low"]),
            "Close": float(v["close"]),
            "Volume": float(v.get("volume", 0))
        })
    df = pd.DataFrame(rows).set_index("Datetime")
    return _clean_ohlcv(df)

def _fetch_binance_btc(timeframe: str, limit: int) -> pd.DataFrame:
    interval = BINANCE_INTERVAL_MAP[timeframe]
    url = "https://data-api.binance.vision/api/v3/klines"
    resp = requests.get(url, params={"symbol": "BTCUSDT", "interval": interval, "limit": min(limit, 1000)}, timeout=15)
    raw = resp.json()
    rows = [{
        "Datetime": pd.to_datetime(int(k[0]), unit="ms", utc=True),
        "Open": k[1], "High": k[2], "Low": k[3], "Close": k[4], "Volume": k[5]
    } for k in raw]
    return _clean_ohlcv(pd.DataFrame(rows).set_index("Datetime"))

def _fetch_yfinance(ticker: str, timeframe: str, limit: int) -> pd.DataFrame:
    yf_interval, period = YF_INTERVAL_MAP[timeframe]
    # Use a session with a user-agent to avoid 401 errors
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    raw = yf.download(ticker, interval=yf_interval, period=period, progress=False, session=session)
    cleaned = _clean_ohlcv(raw)
    if timeframe == "4H" and not cleaned.empty:
        cleaned = cleaned.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return cleaned.tail(int(limit))

def fetch_ohlcv(symbol, timeframe, *, closed_only=True, tail=None):
    timeframe = str(timeframe).upper()
    limit = 2000
    df = None
    
    # 1. TRY TWELVE DATA FIRST
    try:
        df = _fetch_twelvedata(symbol, timeframe, limit)
        log.info(f"TwelveData success for {symbol} {timeframe}")
    except Exception as e:
        log.warning(f"TwelveData failed for {symbol} {timeframe}: {e}. Using fallback.")
        
    # 2. FALLBACKS
    if df is None or df.empty:
        try:
            if "BTC" in symbol:
                df = _fetch_binance_btc(timeframe, limit)
                log.info(f"Binance fallback success for {symbol} {timeframe}")
            else:
                # Map symbols to correct Yahoo Finance tickers
                if "XAU" in symbol:
                    ticker = "GC=F"  # Gold futures
                elif "EUR" in symbol:
                    ticker = "EURUSD=X"
                elif "WTI" in symbol:
                    ticker = "CL=F"  # Crude Oil futures
                else:
                    ticker = symbol
                
                df = _fetch_yfinance(ticker, timeframe, limit)
                log.info(f"Yahoo fallback success for {symbol} ({ticker}) {timeframe}")
        except Exception as e:
            log.error(f"All sources failed for {symbol} {timeframe}: {e}")
            return _empty()

    if closed_only:
        df = _drop_forming_bar(df, TF_MINUTES.get(timeframe, 0))
    if tail:
        df = df.tail(int(tail))
    return df

def fetch_all_timeframes(symbol, *, closed_only=True):
    return {tf: fetch_ohlcv(symbol, tf, closed_only=closed_only) for tf in SUPPORTED_TIMEFRAMES}
