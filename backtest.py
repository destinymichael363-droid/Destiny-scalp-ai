"""
backtest.py — DESTINY SCALP Historical Replay

Backtests the live DESTINY SCALP strategy using:
    4H -> 1H -> 15M -> 5M
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from config import DEFAULT_BALANCE, MAX_TRADES_PER_DAY
from data_loader import fetch_ohlcv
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
    pnl_usd: float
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
    max_drawdown_usd: float = 0.0
    trades: list[BacktestTrade] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return (self.wins / self.total_trades * 100.0) if self.total_trades > 0 else 0.0

    @property
    def profit_factor(self) -> float:
        if self.gross_losses_r == 0:
            return float("inf") if self.gross_wins_r > 0 else 0.0
        return self.gross_wins_r / abs(self.gross_losses_r)

    @property
    def avg_r(self) -> float:
        return (self.total_r / self.total_trades) if self.total_trades > 0 else 0.0

    @property
    def net_profit(self) -> float:
        return round(self.ending_balance - self.starting_balance, 2)

    @property
    def return_pct(self) -> float:
        return (self.net_profit / self.starting_balance * 100.0) if self.starting_balance > 0 else 0.0


_MAX_FORWARD_BARS = 200
_WARMUP_BARS = 300
_MIN_SIGNAL_GAP_BARS = 3


def _normalise_index(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    data = df.copy()
    try:
        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(data.index, utc=True, errors="coerce")
        elif data.index.tz is None:
            data.index = data.index.tz_localize("UTC")
        else:
            data.index = data.index.tz_convert("UTC")

        data = data[~data.index.isna()]
        data = data[~data.index.duplicated(keep="last")]
        return data.sort_index()
    except Exception:
        return df


def _slice_until(df: pd.DataFrame, timestamp) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    try:
        ts = pd.Timestamp(timestamp)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return df[df.index <= ts]
    except Exception:
        return df


def _ensure_ohlc(df: pd.DataFrame) -> bool:
    required = {"Open", "High", "Low", "Close"}
    return df is not None and not df.empty and required.issubset(set(df.columns))


def _find_exit(
    df_5m: pd.DataFrame,
    entry_idx: int,
    direction: str,
    sl: float,
    tp: float,
) -> tuple[float, int, str, int]:
    n = len(df_5m)
    if entry_idx >= n - 1:
        return float(df_5m["Close"].iloc[-1]), 0, "TIMEOUT", n - 1

    end = min(entry_idx + _MAX_FORWARD_BARS + 1, n)
    for i in range(entry_idx + 1, end):
        try:
            close = float(df_5m["Close"].iloc[i])
        except (TypeError, ValueError):
            continue

        if direction == "LONG":
            if close <= sl:
                return close, i - entry_idx, "SL", i
            if close >= tp:
                return close, i - entry_idx, "TP", i
        else:
            if close >= sl:
                return close, i - entry_idx, "SL", i
            if close <= tp:
                return close, i - entry_idx, "TP", i

    last_i = max(0, end - 1)
    last_close = float(df_5m["Close"].iloc[last_i])
    return last_close, last_i - entry_idx, "TIMEOUT", last_i


def _r_multiple(direction: str, entry: float, exit_price: float, sl: float) -> float:
    risk = abs(entry - sl)
    if risk <= 0:
        return 0.0
    return ((exit_price - entry) / risk) if direction == "LONG" else ((entry - exit_price) / risk)


def _apply_period_filter(df: pd.DataFrame, period_months: int) -> pd.DataFrame:
    if df is None or df.empty or period_months <= 0:
        return df
    try:
        latest = df.index.max()
        cutoff = latest - pd.DateOffset(months=period_months)
        filtered = df[df.index >= cutoff]
        if not filtered.empty:
            return filtered
    except Exception:
        pass
    return df


def _load_backtest_data(symbol: str, period_months: int) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for timeframe in ("4H", "1H", "15M", "5M"):
        try:
            df = fetch_ohlcv(symbol, timeframe)
            if df is None:
                frames[timeframe] = pd.DataFrame()
                continue
            df = _normalise_index(df)
            df = _apply_period_filter(df, period_months)
            frames[timeframe] = df
        except Exception:
            frames[timeframe] = pd.DataFrame()
    return frames


def run_backtest(
    symbol: str,
    period_months: int = 3,
    starting_balance: float = DEFAULT_BALANCE,
    risk_per_trade: float = 2.0,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> BacktestResult:
    symbol = str(symbol).strip().upper()
    period_months = int(period_months)
    starting_balance = float(starting_balance)
    risk_per_trade = float(risk_per_trade)

    if period_months <= 0:
        raise ValueError("period_months must be greater than zero")
    if starting_balance <= 0:
        raise ValueError("starting_balance must be greater than zero")
    if risk_per_trade <= 0:
        raise ValueError("risk_per_trade must be greater than zero")

    result = BacktestResult(
        symbol=symbol,
        period_months=period_months,
        starting_balance=starting_balance,
        ending_balance=starting_balance,
        risk_per_trade=risk_per_trade,
    )

    def report(current: int, total: int, message: str) -> None:
        if progress_callback:
            try:
                progress_callback(current, total, message)
            except Exception:
                pass

    report(0, 5, f"Loading Twelve Data for {symbol}...")
    frames = _load_backtest_data(symbol, period_months)
    df_4h = frames.get("4H", pd.DataFrame())
    df_1h = frames.get("1H", pd.DataFrame())
    df_15m = frames.get("15M", pd.DataFrame())
    df_5m = frames.get("5M", pd.DataFrame())

    if not all(_ensure_ohlc(df) for df in (df_4h, df_1h, df_15m, df_5m)):
        report(5, 5, f"Insufficient data for {symbol}")
        return result

    report(
        1,
        5,
        f"Loaded {symbol}: 4H={len(df_4h)} | 1H={len(df_1h)} | 15M={len(df_15m)} | 5M={len(df_5m)}",
    )

    timeline = df_5m.index
    if len(timeline) <= (_WARMUP_BARS + 20):
        report(5, 5, f"Not enough 5M history for {symbol}")
        return result

    start_idx = _WARMUP_BARS
    end_idx = max(start_idx, len(timeline) - 2)
    if end_idx <= start_idx:
        return result

    total_bars = end_idx - start_idx
    balance = starting_balance
    open_trade_until_idx: int | None = None
    last_signal_idx: int | None = None
    trades_today: dict[str, int] = {}
    equity_peak = starting_balance

    for step, i in enumerate(range(start_idx, end_idx)):
        decision_ts = timeline[i]

        if step % 25 == 0 or step == total_bars - 1:
            pct = int(step / max(total_bars - 1, 1) * 100)
            report(
                2,
                5,
                f"Replaying {symbol}: {pct}% | {result.total_trades} trades | Balance ${balance:,.2f}",
            )

        if open_trade_until_idx is not None and i <= open_trade_until_idx:
            continue

        if last_signal_idx is not None and (i - last_signal_idx) < _MIN_SIGNAL_GAP_BARS:
            continue

        s4h = _slice_until(df_4h, decision_ts)
        s1h = _slice_until(df_1h, decision_ts)
        s15 = _slice_until(df_15m, decision_ts)
        s5 = _slice_until(df_5m, decision_ts)

        if any(frame is None or frame.empty for frame in (s4h, s1h, s15, s5)):
            continue

        try:
            analysis = analyze_market(
                symbol,
                {"4H": s4h, "1H": s1h, "15M": s15, "5M": s5},
                now=pd.Timestamp(decision_ts).to_pydatetime(),
            )
        except Exception:
            continue

        signal = getattr(analysis, "signal", None) if analysis else None
        if signal is None:
            continue

        direction = str(getattr(signal, "direction", "")).upper()
        if direction not in ("LONG", "SHORT"):
            continue

        try:
            entry = float(signal.entry)
            sl = float(signal.stop_loss)
            tp = float(signal.take_profit)
        except (TypeError, ValueError, AttributeError):
            continue

        if entry <= 0 or sl <= 0 or tp <= 0:
            continue
        if direction == "LONG" and not (sl < entry < tp):
            continue
        if direction == "SHORT" and not (tp < entry < sl):
            continue

        day_key = pd.Timestamp(decision_ts).tz_convert("UTC").strftime("%Y-%m-%d")
        day_count = trades_today.get(day_key, 0)
        if day_count >= MAX_TRADES_PER_DAY:
            continue

        try:
            forward_idx = df_5m.index.searchsorted(decision_ts, side="left")
        except Exception:
            continue

        if forward_idx < 0 or forward_idx >= len(df_5m):
            continue

        risk_distance = abs(entry - sl)
        if risk_distance <= 0:
            continue

        risk_usd = balance * risk_per_trade / 100.0
        exit_price, bars_held, exit_reason, exit_idx = _find_exit(
            df_5m, forward_idx, direction, sl, tp
        )

        if exit_idx < forward_idx or exit_idx >= len(df_5m):
            continue

        exit_ts = df_5m.index[exit_idx]
        r_mult = _r_multiple(direction, entry, exit_price, sl)
        pnl_usd = risk_usd * r_mult
        balance = max(0.0, balance + pnl_usd)

        result.total_trades += 1
        result.total_r += r_mult
        result.ending_balance = round(balance, 2)

        if exit_reason == "TP":
            result.wins += 1
            result.gross_wins_r += max(r_mult, 0.0)
        elif exit_reason == "SL":
            result.losses += 1
            result.gross_losses_r += min(r_mult, 0.0)
        else:
            result.timeouts += 1
            if r_mult >= 0:
                result.gross_wins_r += r_mult
            else:
                result.gross_losses_r += r_mult

        if balance > equity_peak:
            equity_peak = balance

        drawdown_usd = equity_peak - balance
        drawdown_r = -result.total_r if result.total_r < 0 else 0.0
        result.max_drawdown_usd = max(result.max_drawdown_usd, drawdown_usd)
        result.max_drawdown_r = max(result.max_drawdown_r, drawdown_r)

        result.trades.append(
            BacktestTrade(
                symbol=symbol,
                direction=direction,
                entry_time=decision_ts,
                entry_price=round(entry, 5),
                sl=round(sl, 5),
                tp=round(tp, 5),
                exit_price=round(exit_price, 5),
                exit_time=exit_ts,
                exit_reason=exit_reason,
                r_multiple=round(r_mult, 3),
                pnl_usd=round(pnl_usd, 2),
                bars_held=bars_held,
            )
        )

        trades_today[day_key] = day_count + 1
        open_trade_until_idx = exit_idx
        last_signal_idx = i

    result.ending_balance = round(balance, 2)
    report(
        5,
        5,
        f"Done: {symbol} | {result.total_trades} trades | Win rate {result.win_rate:.1f}% | Net ${result.net_profit:+,.2f} | Avg R {result.avg_r:+.2f}",
    )
    return result


def run_backtest_many(
    symbols: list[str],
    period_months: int = 3,
    starting_balance: float = DEFAULT_BALANCE,
    risk_per_trade: float = 2.0,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[BacktestResult]:
    results: list[BacktestResult] = []
    clean_symbols = [str(s).strip().upper() for s in symbols if str(s).strip()]
    total = len(clean_symbols)

    for index, symbol in enumerate(clean_symbols):
        def symbol_progress(current: int, inner_total: int, message: str) -> None:
            if progress_callback:
                progress_callback(index * 5 + min(current, 5), max(total, 1) * 5, message)

        try:
            results.append(
                run_backtest(
                    symbol=symbol,
                    period_months=period_months,
                    starting_balance=starting_balance,
                    risk_per_trade=risk_per_trade,
                    progress_callback=symbol_progress,
                )
            )
        except Exception as exc:
            if progress_callback:
                progress_callback((index + 1) * 5, max(total, 1) * 5, f"Backtest failed for {symbol}: {exc}")

    return results


def trades_to_dataframe(result: BacktestResult) -> pd.DataFrame:
    if not result.trades:
        return pd.DataFrame(
            columns=[
                "symbol",
                "direction",
                "entry_time",
                "entry_price",
                "sl",
                "tp",
                "exit_price",
                "exit_time",
                "exit_reason",
                "r_multiple",
                "pnl_usd",
                "bars_held",
            ]
        )

    return pd.DataFrame(
        [
            {
                "symbol": trade.symbol,
                "direction": trade.direction,
                "entry_time": trade.entry_time,
                "entry_price": trade.entry_price,
                "sl": trade.sl,
                "tp": trade.tp,
                "exit_price": trade.exit_price,
                "exit_time": trade.exit_time,
                "exit_reason": trade.exit_reason,
                "r_multiple": trade.r_multiple,
                "pnl_usd": trade.pnl_usd,
                "bars_held": trade.bars_held,
            }
            for trade in result.trades
        ]
    )


def result_summary(result: BacktestResult) -> dict:
    return {
        "symbol": result.symbol,
        "period_months": result.period_months,
        "starting_balance": round(result.starting_balance, 2),
        "ending_balance": round(result.ending_balance, 2),
        "net_profit": round(result.net_profit, 2),
        "return_pct": round(result.return_pct, 2),
        "total_trades": result.total_trades,
        "wins": result.wins,
        "losses": result.losses,
        "timeouts": result.timeouts,
        "win_rate": round(result.win_rate, 2),
        "profit_factor": result.profit_factor if result.profit_factor != float("inf") else "∞",
        "total_r": round(result.total_r, 3),
        "average_r": round(result.avg_r, 3),
        "max_drawdown_r": round(result.max_drawdown_r, 3),
        "max_drawdown_usd": round(result.max_drawdown_usd, 2),
    }
