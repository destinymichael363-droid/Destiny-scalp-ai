"""
backtest.py — DESTINY SCALP Historical Replay

Backtests the live DESTINY SCALP strategy using the same:

    4H → 1H → 15M → 5M

logic used by strategy.py.

Data source:
    Twelve Data via data_loader.py

Important:
    - Uses CLOSED candles only.
    - Signal is generated from information available at the
      decision candle close.
    - Entry is simulated at the signal entry price.
    - TP/SL are evaluated using subsequent CLOSED 5M candles.
    - No overlapping trades on the same symbol.
    - Risk is compounded from the simulated account balance.
    - Historical data availability depends on the Twelve Data
      plan and outputsize configured in config.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from config import (
    DEFAULT_BALANCE,
    MAX_TRADES_PER_DAY,
    RR_TARGET,
    SL_ATR_BUFFER,
)
from data_loader import fetch_ohlcv
from strategy import analyze_market


# ============================================================
# DATA TYPES
# ============================================================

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

    trades: list[BacktestTrade] = field(
        default_factory=list
    )

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    @property
    def win_rate(self) -> float:

        if self.total_trades <= 0:
            return 0.0

        return (
            self.wins
            / self.total_trades
            * 100.0
        )

    @property
    def profit_factor(self) -> float:

        if self.gross_losses_r == 0:

            if self.gross_wins_r > 0:
                return float("inf")

            return 0.0

        return (
            self.gross_wins_r
            / abs(self.gross_losses_r)
        )

    @property
    def avg_r(self) -> float:

        if self.total_trades <= 0:
            return 0.0

        return (
            self.total_r
            / self.total_trades
        )

    @property
    def net_profit(self) -> float:

        return round(
            self.ending_balance
            - self.starting_balance,
            2,
        )

    @property
    def return_pct(self) -> float:

        if self.starting_balance <= 0:
            return 0.0

        return (
            self.net_profit
            / self.starting_balance
            * 100.0
        )


# ============================================================
# CONSTANTS
# ============================================================

_MAX_FORWARD_BARS = 200

# Warmup gives the strategy enough historical candles for:
# ATR, pivots, liquidity, AOI, BOS, OB and FVG.
_WARMUP_BARS = 300

# Prevent another signal immediately after a trade.
_MIN_SIGNAL_GAP_BARS = 3


# ============================================================
# HELPERS
# ============================================================

def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _normalise_index(
    df: pd.DataFrame,
) -> pd.DataFrame:

    if df is None or df.empty:
        return df

    data = df.copy()

    try:

        if not isinstance(
            data.index,
            pd.DatetimeIndex,
        ):

            data.index = pd.to_datetime(
                data.index,
                utc=True,
                errors="coerce",
            )

        elif data.index.tz is None:

            data.index = (
                data.index.tz_localize(
                    "UTC"
                )
            )

        else:

            data.index = (
                data.index.tz_convert(
                    "UTC"
                )
            )

        data = data[
            ~data.index.isna()
        ]

        data = data[
            ~data.index.duplicated(
                keep="last"
            )
        ]

        return data.sort_index()

    except Exception:

        return df


def _slice_until(
    df: pd.DataFrame,
    timestamp,
) -> pd.DataFrame:

    if df is None or df.empty:
        return df

    try:

        timestamp = pd.Timestamp(
            timestamp
        )

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(
                "UTC"
            )
        else:
            timestamp = timestamp.tz_convert(
                "UTC"
            )

        return df[
            df.index <= timestamp
        ]

    except Exception:

        return df


def _bars_before(
    df: pd.DataFrame,
    timestamp,
) -> pd.DataFrame:

    if df is None or df.empty:
        return df

    try:

        timestamp = pd.Timestamp(
            timestamp
        )

        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(
                "UTC"
            )
        else:
            timestamp = timestamp.tz_convert(
                "UTC"
            )

        return df[
            df.index < timestamp
        ]

    except Exception:

        return df


def _ensure_ohlc(
    df: pd.DataFrame,
) -> bool:

    required = {
        "Open",
        "High",
        "Low",
        "Close",
    }

    return (
        df is not None
        and not df.empty
        and required.issubset(
            set(df.columns)
        )
    )


# ============================================================
# FORWARD TP / SL REPLAY
# ============================================================

def _find_exit(
    df_5m: pd.DataFrame,
    entry_idx: int,
    direction: str,
    sl: float,
    tp: float,
) -> tuple[
    float,
    int,
    str,
    int,
]:

    n = len(df_5m)

    if entry_idx >= n - 1:

        last = float(
            df_5m["Close"].iloc[-1]
        )

        return (
            last,
            0,
            "TIMEOUT",
            n - 1,
        )

    end = min(
        entry_idx
        + _MAX_FORWARD_BARS
        + 1,
        n,
    )

    # --------------------------------------------------------
    # Only CLOSED candles after entry are evaluated.
    # --------------------------------------------------------

    for i in range(
        entry_idx + 1,
        end,
    ):

        try:

            close = float(
                df_5m["Close"].iloc[i]
            )

        except (
            TypeError,
            ValueError,
        ):

            continue

        if direction == "LONG":

            if close <= sl:

                return (
                    close,
                    i - entry_idx,
                    "SL",
                    i,
                )

            if close >= tp:

                return (
                    close,
                    i - entry_idx,
                    "TP",
                    i,
                )

        else:

            if close >= sl:

                return (
                    close,
                    i - entry_idx,
                    "SL",
                    i,
                )

            if close <= tp:

                return (
                    close,
                    i - entry_idx,
                    "TP",
                    i,
                )

    # --------------------------------------------------------
    # Timeout.
    # --------------------------------------------------------

    last_i = end - 1

    if last_i < 0:
        last_i = 0

    last_close = float(
        df_5m["Close"].iloc[last_i]
    )

    return (
        last_close,
        last_i - entry_idx,
        "TIMEOUT",
        last_i,
    )


# ============================================================
# R MULTIPLE
# ============================================================

def _r_multiple(
    direction: str,
    entry: float,
    exit_price: float,
    sl: float,
) -> float:

    risk = abs(
        entry - sl
    )

    if risk <= 0:
        return 0.0

    if direction == "LONG":

        return (
            exit_price - entry
        ) / risk

    return (
        entry - exit_price
    ) / risk


# ============================================================
# PERIOD FILTER
# ============================================================

def _apply_period_filter(
    df: pd.DataFrame,
    period_months: int,
) -> pd.DataFrame:

    if df is None or df.empty:
        return df

    if period_months <= 0:
        return df

    try:

        latest = df.index.max()

        cutoff = (
            latest
            - pd.DateOffset(
                months=period_months
            )
        )

        filtered = df[
            df.index >= cutoff
        ]

        if not filtered.empty:
            return filtered

    except Exception:
        pass

    return df


# ============================================================
# DATA LOADING
# ============================================================

def _load_backtest_data(
    symbol: str,
    period_months: int,
) -> dict[str, pd.DataFrame]:

    frames: dict[
        str,
        pd.DataFrame,
    ] = {}

    for timeframe in (
        "4H",
        "1H",
        "15M",
        "5M",
    ):

        try:

            df = fetch_ohlcv(
                symbol,
                timeframe,
            )

            if df is None:
                frames[timeframe] = (
                    pd.DataFrame()
                )
                continue

            df = _normalise_index(
                df
            )

            df = _apply_period_filter(
                df,
                period_months,
            )

            frames[timeframe] = df

        except Exception:

            frames[timeframe] = (
                pd.DataFrame()
            )

    return frames


# ============================================================
# BACKTEST
# ============================================================

def run_backtest(
    symbol: str,
    period_months: int = 3,
    starting_balance: float = DEFAULT_BALANCE,
    risk_per_trade: float = 2.0,
    progress_callback: Callable[
        [int, int, str],
        None,
    ] | None = None,
) -> BacktestResult:
    """
    Replay DESTINY SCALP on historical data.

    period_months:
        Requested historical window.

        IMPORTANT:
        The actual available history is determined by the
        Twelve Data plan and DATA_OUTPUTSIZE in config.py.

    starting_balance:
        Simulated starting account balance.

    risk_per_trade:
        Percentage of current simulated balance risked
        on each trade.

    progress_callback:
        Optional callback:
            callback(current, total, message)
    """

    symbol = str(
        symbol
    ).strip().upper()

    period_months = int(
        period_months
    )

    if period_months <= 0:
        raise ValueError(
            "period_months must be greater than zero"
        )

    starting_balance = float(
        starting_balance
    )

    if starting_balance <= 0:
        raise ValueError(
            "starting_balance must be greater than zero"
        )

    risk_per_trade = float(
        risk_per_trade
    )

    if risk_per_trade <= 0:
        raise ValueError(
            "risk_per_trade must be greater than zero"
        )

    result = BacktestResult(
        symbol=symbol,
        period_months=period_months,
        starting_balance=starting_balance,
        ending_balance=starting_balance,
        risk_per_trade=risk_per_trade,
    )

    # --------------------------------------------------------
    # Progress helper
    # --------------------------------------------------------

    def report(
        current: int,
        total: int,
        message: str,
    ) -> None:

        if progress_callback:

            try:

                progress_callback(
                    current,
                    total,
                    message,
                )

            except Exception:

                pass

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    report(
        0,
        5,
        f"Loading Twelve Data for {symbol}...",
    )

    frames = _load_backtest_data(
        symbol,
        period_months,
    )

    df_4h = frames.get(
        "4H",
        pd.DataFrame(),
    )

    df_1h = frames.get(
        "1H",
        pd.DataFrame(),
    )

    df_15m = frames.get(
        "15M",
        pd.DataFrame(),
    )

    df_5m = frames.get(
        "5M",
        pd.DataFrame(),
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    if not all(
        _ensure_ohlc(df)
        for df in (
            df_4h,
            df_1h,
            df_15m,
            df_5m,
        )
    ):

        report(
            5,
            5,
            f"Insufficient data for {symbol}",
        )

        return result

    report(
        1,
        5,
        (
            f"Loaded {symbol}: "
            f"4H={len(df_4h)} | "
            f"1H={len(df_1h)} | "
            f"15M={len(df_15m)} | "
            f"5M={len(df_5m)}"
        ),
    )

    # --------------------------------------------------------
    # Timeline
    # --------------------------------------------------------

    timeline = df_5m.index

    if len(timeline) <= (
        _WARMUP_BARS + 20
    ):

        report(
            5,
            5,
            (
                f"Not enough 5M history for "
                f"{symbol}"
            ),
        )

        return result

    start_idx = _WARMUP_BARS

    # Leave enough candles for forward TP/SL replay.
    end_idx = max(
        start_idx,
        len(timeline) - 2,
    )

    if end_idx <= start_idx:

        return result

    total_bars = (
        end_idx - start_idx
    )

    # --------------------------------------------------------
    # Backtest state
    # --------------------------------------------------------

    balance = starting_balance

    open_trade_until_idx: int | None = None

    last_signal_idx: int | None = None

    trades_today: dict[
        str,
        int,
    ] = {}

    equity_peak = starting_balance

    # --------------------------------------------------------
    # Main replay
    # --------------------------------------------------------

    for step, i in enumerate(
        range(
            start_idx,
            end_idx,
        )
    ):

        decision_ts = timeline[i]

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            step % 25 == 0
            or step == total_bars - 1
        ):

            pct = int(
                step
                / max(total_bars - 1, 1)
                * 100
            )

            report(
                2,
                5,
                (
                    f"Replaying {symbol}: "
                    f"{pct}% | "
                    f"{result.total_trades} trades | "
                    f"Balance ${balance:,.2f}"
                ),
            )

        # ----------------------------------------------------
        # Never create another trade while an earlier
        # simulated trade is still active.
        # ----------------------------------------------------

        if (
            open_trade_until_idx is not None
            and i <= open_trade_until_idx
        ):

            continue

        # ----------------------------------------------------
        # Small spacing protection
        # ----------------------------------------------------

        if last_signal_idx is not None:

            if (
                i - last_signal_idx
                < _MIN_SIGNAL_GAP_BARS
            ):

                continue

        # ----------------------------------------------------
        # Slice all timeframes at the same CLOSED
        # decision timestamp.
        #
        # IMPORTANT:
        # <= means the candle at decision_ts is available
        # because it has already CLOSED.
        # ----------------------------------------------------

        s4h = _slice_until(
            df_4h,
            decision_ts,
        )

        s1h = _slice_until(
            df_1h,
            decision_ts,
        )

        s15 = _slice_until(
            df_15m,
            decision_ts,
        )

        s5 = _slice_until(
            df_5m,
            decision_ts,
        )

        if any(
            frame is None
            or frame.empty
            for frame in (
                s4h,
                s1h,
                s15,
                s5,
            )
        ):

            continue

        # ----------------------------------------------------
        # Run exact strategy
        # ----------------------------------------------------

        try:

            analysis = analyze_market(
                symbol,
                {
                    "4H": s4h,
                    "1H": s1h,
                    "15M": s15,
                    "5M": s5,
                },
                now=pd.Timestamp(
                    decision_ts
                ).to_pydatetime(),
            )

        except Exception:

            continue

        if analysis is None:
            continue

        signal = getattr(
            analysis,
            "signal",
            None,
        )

        if signal is None:
            continue

        direction = str(
            getattr(
                signal,
                "direction",
                "",
            )
        ).upper()

        if direction not in (
            "LONG",
            "SHORT",
        ):

            continue

        try:

            entry = float(
                signal.entry
            )

            sl = float(
                signal.stop_loss
            )

            tp = float(
                signal.take_profit
            )

        except (
            TypeError,
            ValueError,
            AttributeError,
        ):

            continue

        if (
            entry <= 0
            or sl <= 0
            or tp <= 0
        ):

            continue

        # ----------------------------------------------------
        # Validate trade geometry
        # ----------------------------------------------------

        if direction == "LONG":

            if not (
                sl < entry < tp
            ):
                continue

        else:

            if not (
                tp < entry < sl
            ):
                continue

        # ----------------------------------------------------
        # Daily trade limit
        # ----------------------------------------------------

        day_key = (
            pd.Timestamp(
                decision_ts
            )
            .tz_convert("UTC")
            .strftime("%Y-%m-%d")
        )

        day_count = trades_today.get(
            day_key,
            0,
        )

        if day_count >= MAX_TRADES_PER_DAY:
            continue

        # ----------------------------------------------------
        # Locate exact decision candle.
        # ----------------------------------------------------

        try:

            forward_idx = (
                df_5m.index.searchsorted(
                    decision_ts,
                    side="left",
                )
            )

        except Exception:

            continue

        if (
            forward_idx < 0
            or forward_idx >= len(df_5m)
        ):

            continue

        # ----------------------------------------------------
        # Risk
        # ----------------------------------------------------

        risk_distance = abs(
            entry - sl
        )

        if risk_distance <= 0:
            continue

        risk_usd = (
            balance
            * risk_per_trade
            / 100.0
        )

        # ----------------------------------------------------
        # Simulate forward trade.
        #
        # Exit starts AFTER the signal candle.
        # ----------------------------------------------------

        (
            exit_price,
            bars_held,
            exit_reason,
            exit_idx,
        ) = _find_exit(
            df_5m,
            forward_idx,
            direction,
            sl,
            tp,
        )

        if (
            exit_idx < forward_idx
            or exit_idx >= len(df_5m)
        ):

            continue

        exit_ts = df_5m.index[
            exit_idx
        ]

        # ----------------------------------------------------
        # R multiple
        # ----------------------------------------------------

        r_mult = _r_multiple(
            direction,
            entry,
            exit_price,
            sl,
        )

        # ----------------------------------------------------
        # Dollar P&L
        # ----------------------------------------------------

        pnl_usd = (
            risk_usd
            * r_mult
        )

        balance = max(
            0.0,
            balance + pnl_usd,
        )

        # ----------------------------------------------------
        # Update result
        # ----------------------------------------------------

        result.total_trades += 1

        result.total_r += r_mult

        result.ending_balance = round(
            balance,
            2,
        )

        if exit_reason == "TP":

            result.wins += 1

            result.gross_wins_r += (
                max(r_mult, 0.0)
            )

        elif exit_reason == "SL":

            result.losses += 1

            result.gross_losses_r += (
                min(r_mult, 0.0)
            )

        else:

            result.timeouts += 1

            if r_mult >= 0:

                result.gross_wins_r += r_mult

            else:

                result.gross_losses_r += r_mult

        # ----------------------------------------------------
        # Drawdown
        # ----------------------------------------------------

        if balance > equity_peak:

            equity_peak = balance

        drawdown_usd = (
            equity_peak
            - balance
        )

        drawdown_r = (
            -result.total_r
            if result.total_r < 0
            else 0.0
        )

        result.max_drawdown_usd = max(
            result.max_drawdown_usd,
            drawdown_usd,
        )

        result.max_drawdown_r = max(
            result.max_drawdown_r,
            drawdown_r,
        )

        # ----------------------------------------------------
        # Store trade
        # ----------------------------------------------------

        result.trades.append(
            BacktestTrade(
                symbol=symbol,
                direction=direction,
                entry_time=decision_ts,
                entry_price=round(
                    entry,
                    5,
                ),
                sl=round(
                    sl,
                    5,
                ),
                tp=round(
                    tp,
                    5,
                ),
                exit_price=round(
                    exit_price,
                    5,
                ),
                exit_time=exit_ts,
                exit_reason=exit_reason,
                r_multiple=round(
                    r_mult,
                    3,
                ),
                pnl_usd=round(
                    pnl_usd,
                    2,
                ),
                bars_held=bars_held,
            )
        )

        # ----------------------------------------------------
        # Update daily trade count
        # ----------------------------------------------------

        trades_today[day_key] = (
            day_count + 1
        )

        # ----------------------------------------------------
        # Lock replay until this simulated
        # position has finished.
        # ----------------------------------------------------

        open_trade_until_idx = (
            exit_idx
        )

        last_signal_idx = i

    # ========================================================
    # FINISHED
    # ========================================================

    result.ending_balance = round(
        balance,
        2,
    )

    report(
        5,
        5,
        (
            f"Done: {symbol} | "
            f"{result.total_trades} trades | "
            f"Win rate {result.win_rate:.1f}% | "
            f"Net ${result.net_profit:+,.2f} | "
            f"Avg R {result.avg_r:+.2f}"
        ),
    )

    return result


# ============================================================
# MULTI-SYMBOL BACKTEST
# ============================================================

def run_backtest_many(
    symbols: list[str],
    period_months: int = 3,
    starting_balance: float = DEFAULT_BALANCE,
    risk_per_trade: float = 2.0,
    progress_callback: Callable[
        [int, int, str],
        None,
    ] | None = None,
) -> list[BacktestResult]:
    """
    Run the same backtest independently for multiple symbols.

    Each symbol receives its own starting balance.
    """

    results: list[
        BacktestResult
    ] = []

    symbols = [
        str(symbol).strip().upper()
        for symbol in symbols
        if str(symbol).strip()
    ]

    total = len(symbols)

    for index, symbol in enumerate(
        symbols
    ):

        def symbol_progress(
            current: int,
            inner_total: int,
            message: str,
        ) -> None:

            if progress_callback:

                overall_current = (
                    index * 5
                    + min(current, 5)
                )

                overall_total = (
                    max(total, 1)
                    * 5
                )

                progress_callback(
                    overall_current,
                    overall_total,
                    message,
                )

        try:

            result = run_backtest(
                symbol=symbol,
                period_months=period_months,
                starting_balance=starting_balance,
                risk_per_trade=risk_per_trade,
                progress_callback=symbol_progress,
            )

            results.append(result)

        except Exception as exc:

            report_message = (
                f"Backtest failed for "
                f"{symbol}: {exc}"
            )

            if progress_callback:

                progress_callback(
                    (index + 1) * 5,
                    max(total, 1) * 5,
                    report_message,
                )

    return results


# ============================================================
# RESULT EXPORT
# ============================================================

def trades_to_dataframe(
    result: BacktestResult,
) -> pd.DataFrame:
    """
    Convert BacktestTrade records into a DataFrame
    for Streamlit display/download.
    """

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


# ============================================================
# SUMMARY
# ============================================================

def result_summary(
    result: BacktestResult,
) -> dict:

    return {
        "symbol": result.symbol,
        "period_months": result.period_months,
        "starting_balance": round(
            result.starting_balance,
            2,
        ),
        "ending_balance": round(
            result.ending_balance,
            2,
        ),
        "net_profit": round(
            result.net_profit,
            2,
        ),
        "return_pct": round(
            result.return_pct,
            2,
        ),
        "total_trades": result.total_trades,
        "wins": result.wins,
        "losses": result.losses,
        "timeouts": result.timeouts,
        "win_rate": round(
            result.win_rate,
            2,
        ),
        "profit_factor": (
            result.profit_factor
            if result.profit_factor
            != float("inf")
            else "∞"
        ),
        "total_r": round(
            result.total_r,
            3,
        ),
        "average_r": round(
            result.avg_r,
            3,
        ),
        "max_drawdown_r": round(
            result.max_drawdown_r,
            3,
        ),
        "max_drawdown_usd": round(
            result.max_drawdown_usd,
            2,
        ),
      }
