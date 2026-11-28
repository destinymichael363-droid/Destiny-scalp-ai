"""
backtest.py — Historical replay of the DESTINY SCALP strategy.

Replays the strategy on closed candles from a chosen period.
For each 5M bar close, slices 1H and 15M up to that timestamp,
runs strategy.analyze_market, simulates the trade forward.

Limitations:
  - yfinance only gives 60 days of 15M and 5M data
  - 1H gets 730 days but strategy needs 4H (resampled from 1H)
  - So the max backtest period is ~60 days (2 months)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from config import RR_TARGET, SL_ATR_BUFFER
from data_loader import fetch_all_timeframes
from strategy import analyze_market


@dataclass
class BacktestTrade:
    symbol: str
    direction: str
    entry_time: Any
    entry_price: float
    sl: float
    tp: float
    exit_price: float
    exit_time: Any
    exit_reason: str
    r_multiple: float
    bars_held: int


@dataclass
class BacktestResult:
    symbol: str
    period_months: int
    starting_balance: float
    ending_balance: float
    risk_per_trade: float

    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    timeouts: int = 0

    total_r: float = 0.0
    gross_wins_r: float = 0.0
    gross_losses_r: float = 0.0
    max_drawdown_r: float = 0.0

    trades: list[BacktestTrade] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.wins / self.total_trades * 100.0

    @property
    def profit_factor(self) -> float:
        if self.gross_losses_r == 0:
            return float("inf") if self.gross_wins_r > 0 else 0.0
        return self.gross_wins_r / abs(self.gross_losses_r)

    @property
    def avg_r(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return self.total_r / self.total_trades


_PERIOD_MAP = {
    3: {"4H": "30d", "1H": "30d", "15M": "30d", "5M": "30d"},
    6: {"4H": "60d", "1H": "60d", "15M": "60d", "5M": "60d"},
    12: {"4H": "60d", "1H": "60d", "15M": "60d", "5M": "60d"},  # capped
}

# How many 5M bars forward to scan for TP/SL resolution
_MAX_FORWARD_BARS = 200


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _slice_until(df: pd.DataFrame, ts) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    try:
        return df[df.index < ts]
    except Exception:
        return df


def _find_exit(
    df_5m: pd.DataFrame,
    entry_idx: int,
    direction: str,
    sl: float,
    tp: float,
) -> tuple[float, int, str]:
    """
    Scan forward from entry_idx for the first CLOSE beyond SL or TP.
    Returns (exit_price, bars_held, reason).
    """
    n = len(df_5m)
    end = min(entry_idx + _MAX_FORWARD_BARS, n)

    for i in range(entry_idx + 1, end):
        bar_close = float(df_5m["Close"].iloc[i])

        if direction == "LONG":
            if bar_close <= sl:
                return bar_close, i - entry_idx, "SL"
            if bar_close >= tp:
                return bar_close, i - entry_idx, "TP"
        else:
            if bar_close >= sl:
                return bar_close, i - entry_idx, "SL"
            if bar_close <= tp:
                return bar_close, i - entry_idx, "TP"

    last_i = end - 1
    last_close = float(df_5m["Close"].iloc[last_i])
    return last_close, last_i - entry_idx, "TIMEOUT"


def _r_multiple(direction: str, entry: float, exit_price: float, sl: float) -> float:
    risk = abs(entry - sl)
    if risk <= 0:
        return 0.0
    if direction == "LONG":
        return (exit_price - entry) / risk
    return (entry - exit_price) / risk


def run_backtest(
    symbol: str,
    period_months: int = 3,
    starting_balance: float = 10_000.0,
    risk_per_trade: float = 2.0,
    progress_callback=None,
) -> BacktestResult:
    """
    Replay the strategy on history for ONE symbol.

    period_months: 3, 6, or 12 (capped at ~60 days by yfinance)
    """
    if period_months not in _PERIOD_MAP:
        raise ValueError(f"period_months must be one of {list(_PERIOD_MAP)}")

    periods = _PERIOD_MAP[period_months]

    result = BacktestResult(
        symbol=symbol,
        period_months=period_months,
        starting_balance=starting_balance,
        ending_balance=starting_balance,
        risk_per_trade=risk_per_trade,
    )

    def _report(i, total, msg):
        if progress_callback:
            progress_callback(i, total, msg)

    _report(0, 5, f"Loading data for {symbol}...")

    # Load all 4 timeframes with custom periods
    from data_loader import fetch_ohlcv
    df_4h = fetch_ohlcv(symbol, "4H")
    df_1h = fetch_ohlcv(symbol, "1H")
    df_15m = fetch_ohlcv(symbol, "15M")
    df_5m = fetch_ohlcv(symbol, "5M")

    if any(df is None or df.empty for df in (df_4h, df_1h, df_15m, df_5m)):
        _report(5, 5, f"No data for {symbol}")
        return result

    _report(1, 5, f"Data loaded: 4H={len(df_4h)} 1H={len(df_1h)} 15M={len(df_15m)} 5M={len(df_5m)}")

    # Use 5M index as the timeline. Skip first 50 for warmup, last 10 for forward room.
    timeline = df_5m.index
    start_idx = 50
    end_idx = len(timeline) - 10

    if end_idx <= start_idx:
        _report(5, 5, f"Not enough 5M bars for {symbol}")
        return result

    total_bars = end_idx - start_idx
    last_signal_ts = None
    min_gap_bars = 12  # avoid stacking multiple trades from the same setup

    for step, i in enumerate(range(start_idx, end_idx)):
        decision_ts = timeline[i]

        if step % 50 == 0:
            pct = int((step / total_bars) * 100)
            _report(2, 5, f"Replaying {symbol}: {pct}% ({result.total_trades} trades)")

        # Skip if we just fired a signal (avoid duplicate trades)
        if last_signal_ts is not None:
            try:
                bars_since = (decision_ts - last_signal_ts) / pd.Timedelta(minutes=5)
                if bars_since < min_gap_bars:
                    continue
            except Exception:
                pass

        s5 = _slice_until(df_5m, decision_ts)
        s15 = _slice_until(df_15m, decision_ts)
        s1h = _slice_until(df_1h, decision_ts)
        s4h = _slice_until(df_4h, decision_ts)

        if any(df.empty for df in (s5, s15, s1h, s4h)):
            continue

        try:
            analysis = analyze_market(
                symbol,
                {"4H": s4h, "1H": s1h, "15M": s15, "5M": s5},
                now=pd.Timestamp(decision_ts).to_pydatetime(),
            )
        except Exception:
            continue

        sig = analysis.signal
        if sig is None:
            continue

        entry = sig.entry
        sl = sig.stop_loss
        tp = sig.take_profit

        # Find matching 5M index for forward simulation
        try:
            forward_idx = df_5m.index.searchsorted(decision_ts, side="left")
        except Exception:
            continue

        if forward_idx < 0 or forward_idx >= len(df_5m):
            continue

        exit_price, bars_held, reason = _find_exit(df_5m, forward_idx, sig.direction, sl, tp)

        exit_ts = df_5m.index[forward_idx + bars_held] if (
            forward_idx + bars_held < len(df_5m)
        ) else df_5m.index[-1]

        r_mult = _r_multiple(sig.direction, entry, exit_price, sl)

        risk_usd = result.ending_balance * (risk_per_trade / 100.0)
        pnl_usd = risk_usd * r_mult
        result.ending_balance = max(0.0, result.ending_balance + pnl_usd)

        result.total_trades += 1
        result.total_r += r_mult

        if reason == "TP":
            result.wins += 1
            result.gross_wins_r += r_mult
        elif reason == "SL":
            result.losses += 1
            result.gross_losses_r += r_mult
        else:
            result.timeouts += 1
            if r_mult >= 0:
                result.gross_wins_r += r_mult
            else:
                result.gross_losses_r += r_mult

        if result.total_r < -result.max_drawdown_r:
            result.max_drawdown_r = -result.total_r

        result.trades.append(BacktestTrade(
            symbol=symbol,
            direction=sig.direction,
            entry_time=decision_ts,
            entry_price=entry,
            sl=sl,
            tp=tp,
            exit_price=exit_price,
            exit_time=exit_ts,
            exit_reason=reason,
            r_multiple=round(r_mult, 3),
            bars_held=bars_held,
        ))

        last_signal_ts = decision_ts

    _report(5, 5, f"Done: {result.total_trades} trades")

    return result
