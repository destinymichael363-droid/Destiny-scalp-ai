from __future__ import annotations

import logging
import os
import time
import requests
import pandas as pd
import yfinance as yf

from config import OHLCV, TF_MINUTES, WATCHLIST

log = logging.getLogger("scalp_data")

SUPPORTED_TIMEFRAMES = ("4H", "1H", "15M", "5M")

BINANCE_INTERVAL_MAP = {"4H": "4h", "1H": "1h", "15M": "15m", "5M": "5M"}
YF_INTERVAL_MAP = {
    "4H": ("1h", "730d"),
    "1H": ("1h", "730d"),
    "15M": ("15m", "60d"),
    "5M" : ("5m", "80d"),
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

def _fetch_twelvedata_batch(symbols: list[str], timeframe: str, limit: int) -> dict[str, pd.DataFrame]:
    api_key = (os.getenv("TWELVE_DATA_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("Twelve Data API key missing")
        
    td_interval = {"15M": "15min", "1H": "1h", "4H": "4h"}.get(timeframe)
    if not td_interval:
        return {}

    symbol_str = ",".join(symbols)
    
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol_str,
        "interval": td_interval,
        "outputsize": min(limit, 5000),
        "apikey": api_key,
        "format": "JSON"
    }
    
    resp = requests.get(url, params=params, timeout=20)
    data = resp.json()
    
    results = {}
    
    # Handle single symbol response vs multiple symbol response
    if len(symbols) == 1:
        data = {symbols[0]: data}

    for sym in symbols:
        sym_data = data.get(sym, {})
        
        if sym_data.get("status") == "error" or "values" not in sym_data:
            log.warning(f"TwelveData failed for {sym} {timeframe}: {sym_data.get('message', 'Unknown')}")
            results[sym] = _empty()
            continue
            
        rows = []
        for v in sym_data["values"]:
            rows.append({
                "Datetime": v["datetime"],
                "Open": float(v["open"]),
                "High": float(v["high"]),
                "Low": float(v["low"]),
                "Close": float(v["close"]),
                "Volume": float(v.get("volume", 0))
            })
        df = pd.DataFrame(rows).set_index("Datetime")
        results[sym] = _clean_ohlcv(df, tail=limit)
        
    return results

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
    session = requests.Session()
    session.headers.update({'User-Agent': 'Mozilla/5.0'})
    raw = yf.download(ticker, interval=yf_interval, period=period, progress=False, session=session)
    cleaned = _clean_ohlcv(raw)
    if timeframe == "4H" and not cleaned.empty:
        cleaned = cleaned.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return cleaned.tail(int(limit))

def _fetch_with_fallback(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    """Fetches data for a single symbol, trying TwelveData, then Binance, then Yahoo."""
    
    # 1. Try Twelve Data (Single Request)
    api_key = (os.getenv("TWELVE_DATA_API_KEY") or "").strip()
    if api_key:
        try:
            td_interval = {"15M": "15min", "1H": "1h", "4H": "4h"}.get(timeframe)
            url = "https://api.twelvedata.com/time_series"
            params = {"symbol": symbol, "interval": td_interval, "outputsize": limit, "apikey": api_key, "format": "JSON"}
            resp = requests.get(url, params=params, timeout=15)
            data = resp.json()
            if data.get("status") != "error" and "values" in data:
                rows = [{"Datetime": v["datetime"], "Open": float(v["open"]), "High": float(v["high"]), "Low": float(v["low"]), "Close": float(v["close"]), "Volume": float(v.get("volume", 0))} for v in data["values"]]
                return _clean_ohlcv(pd.DataFrame(rows).set_index("Datetime"), tail=limit)
        except Exception:
            pass # Silently fall through to the next source

    # 2. Fallback to Binance (BTC only)
    if "BTC" in symbol:
        try:
            return _fetch_binance_btc(timeframe, limit)
        except Exception:
            pass

    # 3. Fallback to Yahoo Finance
    try:
        if "XAU" in symbol:
            ticker = "GC=F"
        elif "EUR" in symbol:
            ticker = "EURUSD=X"
        elif "WTI" in symbol:
            ticker = "CL=F"
        else:
            ticker = symbol
        return _fetch_yfinance(ticker, timeframe, limit)
    except Exception:
        pass

    return _empty()

def fetch_all_timeframes_batch():
    """
    Fetches all symbols for all timeframes.
    Returns: dict[symbol][tf] = DataFrame
    """
    symbols = [sym for _, sym in WATCHLIST]
    all_data = {}
    
    for tf in SUPPORTED_TIMEFRAMES:
        log.info(f"Fetching {tf} for {len(symbols)} symbols...")
        
        # Try a batch request first to save API credits
        batch_success = False
        try:
            batch_result = _fetch_twelvedata_batch(symbols, tf, 2000)
            # Check if the batch actually returned data (not just empty dfs)
            if any(not df.empty for df in batch_result.values()):
                all_data[tf] = batch_result
                batch_success = True
        except Exception as e:
            log.warning(f"Batch fetch failed for {tf}: {e}")

        # If the batch failed completely, fall back to individual requests
        if not batch_success:
            log.info(f"Falling back to individual fetches for {tf}")
            all_data[tf] = {sym: _fetch_with_fallback(sym, tf, 2000) for sym in symbols}

        # Sleep between timeframes to avoid rate limits
        time.sleep(5)
        
    # Restructure to dict[symbol][tf]
    restructured = {}
    for sym in symbols:
        restructured[sym] = {}
        for tf in SUPPORTED_TIMEFRAMES:
            df = all_data.get(tf, {}).get(sym, _empty())
            restructured[sym][tf] = _drop_forming_bar(df, TF_MINUTES.get(tf, 0)) if not df.empty else df
            
    return restructured

def fetch_all_timeframes(symbol, *, closed_only=True):
    """
    Compatibility function for worker.py. 
    It fetches the batch and returns the specific symbol's data.
    """
    batch_data = fetch_all_timeframes_batch()
    if symbol in batch_data:
        return batch_data[symbol]
    return {tf: _empty() for tf in SUPPORTED_TIMEFRAMES}
