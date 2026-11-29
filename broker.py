"""
broker.py — DESTINY SCALP Virtual Broker

Virtual trading account synchronized with:
    config.py
    worker.py
    app.py

Features:
    - Risk-based position sizing
    - Leverage/margin tracking
    - Close-based TP/SL
    - Per-account file locking
    - Atomic persistence
    - Full trade history
    - Optional Supabase synchronization
    - Maximum open-position protection
    - Maximum aggregate-risk protection

IMPORTANT:
    This is a VIRTUAL broker.
    It does not place real broker orders.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal

import pandas as pd

from config import (
    DEFAULT_BALANCE,
    DEFAULT_RISK_PCT,
    MARGIN_RATE,
    MAX_AUTO_OPEN_POSITIONS,
    MAX_CLOSED_LOG,
    MAX_LEVERAGE,
    MAX_RISK_PCT_PER_TRADE,
    MAX_TOTAL_RISK_PCT,
    SUPABASE_ACCOUNTS_TABLE,
)

log = logging.getLogger("broker")

VA_DIR = Path("data/scalp_accounts")

Side = Literal["LONG", "SHORT"]


# ============================================================
# TIME
# ============================================================

def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ============================================================
# POSITION
# ============================================================

@dataclass
class Position:
    symbol: str
    side: Side
    entry_price: float
    stop_loss: float
    take_profit: float
    units: float
    margin_used: float
    risk_usd: float
    rr_ratio: float
    opened_utc: str
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "units": self.units,
            "margin_used": self.margin_used,
            "risk_usd": self.risk_usd,
            "rr_ratio": self.rr_ratio,
            "opened_utc": self.opened_utc,
            "reason": self.reason,
        }

    @staticmethod
    def from_dict(data: dict) -> "Position":
        side = str(data.get("side", "LONG")).upper()

        if side not in ("LONG", "SHORT"):
            side = "LONG"

        return Position(
            symbol=str(data.get("symbol", "")),
            side=side,  # type: ignore[arg-type]
            entry_price=float(data.get("entry_price", 0.0)),
            stop_loss=float(data.get("stop_loss", 0.0)),
            take_profit=float(data.get("take_profit", 0.0)),
            units=float(data.get("units", 0.0)),
            margin_used=float(data.get("margin_used", 0.0)),
            risk_usd=float(data.get("risk_usd", 0.0)),
            rr_ratio=float(data.get("rr_ratio", 0.0)),
            opened_utc=str(data.get("opened_utc", "")),
            reason=str(data.get("reason", "")),
        )


# ============================================================
# VIRTUAL ACCOUNT
# ============================================================

@dataclass
class VirtualAccount:
    balance: float = DEFAULT_BALANCE
    starting_balance: float = DEFAULT_BALANCE
    positions: list[Position] = field(default_factory=list)
    trade_history: list[dict] = field(default_factory=list)

    # --------------------------------------------------------
    # OPEN POSITION
    # --------------------------------------------------------

    def open_position(
        self,
        symbol: str,
        side: Side,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        risk_pct: float = DEFAULT_RISK_PCT,
        reason: str = "",
    ) -> tuple[bool, str]:

        symbol = str(symbol).strip().upper()
        side = str(side).upper()  # type: ignore[assignment]

        # ----------------------------------------------------
        # Basic validation
        # ----------------------------------------------------

        if not symbol:
            return False, "symbol is empty"

        if side not in ("LONG", "SHORT"):
            return False, "side must be LONG or SHORT"

        if entry_price <= 0:
            return False, "entry price must be positive"

        if stop_loss <= 0:
            return False, "stop loss must be positive"

        if take_profit <= 0:
            return False, "take profit must be positive"

        if self.balance <= 0:
            return False, "account has no available balance"

        # ----------------------------------------------------
        # Price structure
        # ----------------------------------------------------

        if side == "LONG":

            if not (stop_loss < entry_price < take_profit):
                return False, "LONG requires SL < entry < TP"

        else:

            if not (take_profit < entry_price < stop_loss):
                return False, "SHORT requires TP < entry < SL"

        # ----------------------------------------------------
        # Prevent duplicate symbol positions
        # ----------------------------------------------------

        for existing in self.positions:

            if existing.symbol.upper() == symbol:
                return False, f"{symbol} already has an open position"

        # ----------------------------------------------------
        # Maximum position count
        # ----------------------------------------------------

        if len(self.positions) >= MAX_AUTO_OPEN_POSITIONS:
            return False, "maximum open positions reached"

        # ----------------------------------------------------
        # Risk percentage
        # ----------------------------------------------------

        risk_pct = float(risk_pct)

        risk_pct = min(
            max(risk_pct, 0.0),
            float(MAX_RISK_PCT_PER_TRADE),
        )

        if risk_pct <= 0:
            return False, "risk_pct must be greater than zero"

        # ----------------------------------------------------
        # Risk amount
        # ----------------------------------------------------

        risk_usd = self.balance * (risk_pct / 100.0)

        stop_distance = abs(entry_price - stop_loss)

        if stop_distance <= 0:
            return False, "stop distance is zero"

        # ----------------------------------------------------
        # Risk-based position sizing
        #
        # Risk = units × stop distance
        # ----------------------------------------------------

        units = risk_usd / stop_distance

        if units <= 0:
            return False, "calculated position size is zero"

        notional = units * entry_price

        # ----------------------------------------------------
        # Margin
        #
        # MAX_LEVERAGE is the primary calculation.
        # MARGIN_RATE is respected as an additional minimum
        # margin requirement when configured.
        # ----------------------------------------------------

        leverage_margin = notional / max(float(MAX_LEVERAGE), 1.0)

        rate_margin = notional * max(float(MARGIN_RATE), 0.0)

        margin = max(leverage_margin, rate_margin)

        # ----------------------------------------------------
        # Available margin protection
        # ----------------------------------------------------

        if margin > self.balance:

            margin = self.balance

            if margin <= 0:
                return False, "insufficient available margin"

            units = (margin * max(float(MAX_LEVERAGE), 1.0)) / entry_price

            if units <= 0:
                return False, "unable to calculate reduced position size"

            risk_usd = units * stop_distance

        # ----------------------------------------------------
        # Aggregate risk protection
        # ----------------------------------------------------

        current_risk = self.open_risk_dollars()

        maximum_total_risk = (
            self.starting_balance
            * float(MAX_TOTAL_RISK_PCT)
            / 100.0
        )

        if current_risk + risk_usd > maximum_total_risk:

            remaining_risk = maximum_total_risk - current_risk

            if remaining_risk <= 0:
                return False, (
                    f"maximum total risk of "
                    f"{MAX_TOTAL_RISK_PCT}% reached"
                )

            risk_usd = remaining_risk

            units = risk_usd / stop_distance

            if units <= 0:
                return False, "remaining risk allowance is too small"

            notional = units * entry_price

            leverage_margin = notional / max(float(MAX_LEVERAGE), 1.0)
            rate_margin = notional * max(float(MARGIN_RATE), 0.0)

            margin = max(leverage_margin, rate_margin)

            if margin > self.balance:

                margin = self.balance

                units = (
                    margin
                    * max(float(MAX_LEVERAGE), 1.0)
                    / entry_price
                )

                risk_usd = units * stop_distance

        # ----------------------------------------------------
        # Final validation
        # ----------------------------------------------------

        if units <= 0:
            return False, "final position size is zero"

        if margin <= 0:
            return False, "final margin is zero"

        if margin > self.balance:
            return False, "insufficient balance for margin"

        rr = abs(take_profit - entry_price) / stop_distance

        if rr <= 0:
            return False, "invalid risk/reward ratio"

        # ----------------------------------------------------
        # Reserve margin
        # ----------------------------------------------------

        self.balance = round(
            self.balance - margin,
            2,
        )

        position = Position(
            symbol=symbol,
            side=side,  # type: ignore[arg-type]
            entry_price=round(entry_price, 5),
            stop_loss=round(stop_loss, 5),
            take_profit=round(take_profit, 5),
            units=round(units, 6),
            margin_used=round(margin, 2),
            risk_usd=round(risk_usd, 2),
            rr_ratio=round(rr, 3),
            opened_utc=_utc_iso(),
            reason=reason,
        )

        self.positions.append(position)

        return True, (
            f"opened {side} {symbol} @ {entry_price:.5g} | "
            f"SL {stop_loss:.5g} | "
            f"TP {take_profit:.5g} | "
            f"RR 1:{rr:.2f} | "
            f"risk ${risk_usd:.2f} | "
            f"margin ${margin:.2f}"
        )

    # --------------------------------------------------------
    # CLOSE POSITION
    # --------------------------------------------------------

    def close_position(
        self,
        index: int,
        exit_price: float,
        reason: str = "manual",
    ) -> tuple[bool, str]:

        if index < 0 or index >= len(self.positions):
            return False, "position not found"

        if exit_price <= 0:
            return False, "exit price must be positive"

        position = self.positions.pop(index)

        if position.side == "LONG":

            pnl = (
                exit_price - position.entry_price
            ) * position.units

        else:

            pnl = (
                position.entry_price - exit_price
            ) * position.units

        # ----------------------------------------------------
        # Return reserved margin + P&L
        #
        # Balance is never allowed to become negative.
        # ----------------------------------------------------

        returned_balance = position.margin_used + pnl

        self.balance = round(
            max(0.0, self.balance + returned_balance),
            2,
        )

        r_multiple = (
            pnl / position.risk_usd
            if position.risk_usd > 0
            else 0.0
        )

        record = {
            "symbol": position.symbol,
            "side": position.side,
            "entry": position.entry_price,
            "exit": round(exit_price, 5),
            "sl": position.stop_loss,
            "tp": position.take_profit,
            "units": position.units,
            "margin_used": position.margin_used,
            "risk_usd": position.risk_usd,
            "rr_ratio": position.rr_ratio,
            "pnl_usd": round(pnl, 2),
            "r_multiple": round(r_multiple, 3),
            "reason": reason,
            "opened_utc": position.opened_utc,
            "closed_utc": _utc_iso(),
        }

        self.trade_history.append(record)

        self.trade_history = (
            self.trade_history[-MAX_CLOSED_LOG:]
        )

        return True, (
            f"closed {position.side} "
            f"{position.symbol} "
            f"({reason}) | "
            f"P&L ${pnl:+.2f} | "
            f"{r_multiple:+.2f}R"
        )

    # --------------------------------------------------------
    # TP / SL EVALUATION
    # --------------------------------------------------------

    def evaluate_tp_sl(
        self,
        df_by_symbol: dict[str, pd.DataFrame],
        *,
        close_based: bool = True,
    ) -> list[str]:

        messages: list[str] = []

        # Reverse iteration prevents index shifting.
        for index in range(
            len(self.positions) - 1,
            -1,
            -1,
        ):

            position = self.positions[index]

            df = df_by_symbol.get(position.symbol)

            if df is None or df.empty:
                continue

            bars = _bars_after_open(
                df,
                position.opened_utc,
            )

            if bars.empty:
                continue

            exit_price, reason = _check_exit(
                position,
                bars,
                close_based,
            )

            if exit_price is None:
                continue

            ok, message = self.close_position(
                index,
                exit_price,
                reason=reason,
            )

            if ok:
                messages.append(message)

        return messages

    # --------------------------------------------------------
    # UNREALIZED P&L
    # --------------------------------------------------------

    def unrealized_pnl(
        self,
        current_prices: dict[str, float],
    ) -> float:

        total = 0.0

        for position in self.positions:

            price = float(
                current_prices.get(
                    position.symbol,
                    position.entry_price,
                )
            )

            if position.side == "LONG":

                total += (
                    price - position.entry_price
                ) * position.units

            else:

                total += (
                    position.entry_price - price
                ) * position.units

        return round(total, 2)

    # --------------------------------------------------------
    # EQUITY
    # --------------------------------------------------------

    def equity(
        self,
        current_prices: dict[str, float] | None = None,
    ) -> float:

        current_prices = current_prices or {}

        return round(
            self.balance
            + self.unrealized_pnl(current_prices),
            2,
        )

    # --------------------------------------------------------
    # OPEN RISK
    # --------------------------------------------------------

    def open_risk_dollars(self) -> float:

        total = 0.0

        for position in self.positions:

            total += (
                abs(
                    position.entry_price
                    - position.stop_loss
                )
                * abs(position.units)
            )

        return round(total, 2)

    # --------------------------------------------------------
    # RESET
    # --------------------------------------------------------

    def reset(
        self,
        new_balance: float | None = None,
    ) -> None:

        base = (
            float(new_balance)
            if new_balance is not None
            else float(self.starting_balance)
        )

        if base <= 0:
            raise ValueError(
                "new balance must be greater than zero"
            )

        self.starting_balance = base
        self.balance = base

        self.positions.clear()
        self.trade_history.clear()


# ============================================================
# BAR FILTER
# ============================================================

def _bars_after_open(
    df: pd.DataFrame,
    opened_utc: str,
) -> pd.DataFrame:

    if df is None or df.empty:
        return pd.DataFrame()

    try:

        data = df.copy()

        if not isinstance(data.index, pd.DatetimeIndex):
            data.index = pd.to_datetime(
                data.index,
                utc=True,
                errors="coerce",
            )

        else:

            if data.index.tz is None:
                data.index = data.index.tz_localize(
                    "UTC"
                )
            else:
                data.index = data.index.tz_convert(
                    "UTC"
                )

        data = data[
            ~data.index.isna()
        ]

        opened = pd.to_datetime(
            opened_utc,
            utc=True,
            errors="coerce",
        )

        if pd.isna(opened):
            return data.tail(1)

        return data[
            data.index > opened
        ]

    except Exception:

        log.exception(
            "Could not filter bars after position open"
        )

        return df.tail(1)


# ============================================================
# TP / SL CHECK
# ============================================================

def _check_exit(
    position: Position,
    bars: pd.DataFrame,
    close_based: bool,
) -> tuple[float | None, str]:

    required = {
        "Open",
        "High",
        "Low",
        "Close",
    }

    if not required.issubset(
        set(bars.columns)
    ):
        return None, ""

    for _, bar in bars.iterrows():

        try:

            high = float(bar["High"])
            low = float(bar["Low"])
            close = float(bar["Close"])

        except (TypeError, ValueError):

            continue

        # ----------------------------------------------------
        # CLOSE-BASED
        # ----------------------------------------------------

        if close_based:

            if position.side == "LONG":

                if close <= position.stop_loss:
                    return close, "SL close"

                if close >= position.take_profit:
                    return close, "TP close"

            else:

                if close >= position.stop_loss:
                    return close, "SL close"

                if close <= position.take_profit:
                    return close, "TP close"

        # ----------------------------------------------------
        # WICK-BASED
        # ----------------------------------------------------

        else:

            if position.side == "LONG":

                if low <= position.stop_loss:
                    return (
                        position.stop_loss,
                        "SL wick",
                    )

                if high >= position.take_profit:
                    return (
                        position.take_profit,
                        "TP wick",
                    )

            else:

                if high >= position.stop_loss:
                    return (
                        position.stop_loss,
                        "SL wick",
                    )

                if low <= position.take_profit:
                    return (
                        position.take_profit,
                        "TP wick",
                    )

    return None, ""


# ============================================================
# FILE PATHS
# ============================================================

def _safe_username(
    username: str,
) -> str:

    safe = "".join(
        character
        if character.isalnum()
        or character in ("_", "-")
        else "_"
        for character in str(username)
    )

    return safe[:40] or "default"


def _account_path(
    username: str,
) -> Path:

    VA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    return (
        VA_DIR
        / f"{_safe_username(username)}.json"
    )


# ============================================================
# ACCOUNT LOCK
# ============================================================

@contextmanager
def account_lock(
    username: str,
    timeout: float = 10.0,
    stale_after: float = 60.0,
) -> Iterator[None]:

    lock_path = (
        _account_path(username)
        .with_suffix(".lock")
    )

    deadline = (
        time.monotonic()
        + timeout
    )

    fd = None

    while fd is None:

        try:

            fd = os.open(
                str(lock_path),
                os.O_CREAT
                | os.O_EXCL
                | os.O_WRONLY,
            )

        except FileExistsError:

            try:

                age = (
                    time.time()
                    - lock_path.stat().st_mtime
                )

                if age > stale_after:

                    lock_path.unlink(
                        missing_ok=True
                    )

                    continue

            except OSError:
                pass

            if time.monotonic() >= deadline:

                raise TimeoutError(
                    f"could not lock account "
                    f"{username!r}"
                )

            time.sleep(0.05)

    try:

        yield

    finally:

        try:
            os.close(fd)
        except OSError:
            pass

        try:
            lock_path.unlink(
                missing_ok=True
            )
        except OSError:
            pass


# ============================================================
# SAVE ACCOUNT
# ============================================================

def save_account(
    username: str,
    account: VirtualAccount,
) -> None:

    path = _account_path(username)

    tmp = path.with_suffix(
        ".json.tmp"
    )

    payload = {
        "balance": round(
            account.balance,
            2,
        ),
        "starting_balance": round(
            account.starting_balance,
            2,
        ),
        "positions": [
            position.to_dict()
            for position in account.positions
        ],
        "trade_history": (
            account.trade_history[
                -MAX_CLOSED_LOG:
            ]
        ),
        "updated_utc": _utc_iso(),
    }

    try:

        tmp.write_text(
            json.dumps(
                payload,
                indent=2,
            ),
            encoding="utf-8",
        )

        os.replace(
            tmp,
            path,
        )

    except Exception:

        log.exception(
            "save_account failed for %s",
            username,
        )

        try:
            tmp.unlink(
                missing_ok=True
            )
        except OSError:
            pass

        raise

    # Supabase is optional.
    # Local storage remains the source of truth.
    try:

        _supabase_save(
            username,
            payload,
        )

    except Exception:

        log.exception(
            "Supabase synchronization failed"
        )


# ============================================================
# LOAD ACCOUNT
# ============================================================

def load_account(
    username: str,
) -> VirtualAccount:

    path = _account_path(username)

    account = VirtualAccount()

    if not path.exists():
        return account

    try:

        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

        if not isinstance(data, dict):
            return account

        account.balance = float(
            data.get(
                "balance",
                DEFAULT_BALANCE,
            )
        )

        account.starting_balance = float(
            data.get(
                "starting_balance",
                DEFAULT_BALANCE,
            )
        )

        if account.balance < 0:
            account.balance = 0.0

        if account.starting_balance <= 0:
            account.starting_balance = (
                DEFAULT_BALANCE
            )

        # ----------------------------------------------------
        # Positions
        # ----------------------------------------------------

        positions = []

        for item in (
            data.get("positions") or []
        ):

            if not isinstance(item, dict):
                continue

            try:

                position = Position.from_dict(
                    item
                )

                if (
                    position.symbol
                    and position.entry_price > 0
                    and position.units > 0
                ):
                    positions.append(
                        position
                    )

            except Exception:

                log.warning(
                    "Ignoring malformed "
                    "position for %s",
                    username,
                )

        account.positions = positions[
            :MAX_AUTO_OPEN_POSITIONS
        ]

        # ----------------------------------------------------
        # Trade history
        # ----------------------------------------------------

        history = data.get(
            "trade_history"
        ) or []

        if isinstance(history, list):

            account.trade_history = (
                history[-MAX_CLOSED_LOG:]
            )

        else:

            account.trade_history = []

    except Exception:

        log.exception(
            "load_account failed for %s",
            username,
        )

    return account


# ============================================================
# SUPABASE CONFIG
# ============================================================

def _supabase_config() -> tuple[str, str]:

    url = (
        os.getenv(
            "SUPABASE_URL",
            "",
        )
        .strip()
        .rstrip("/")
    )

    service_key = os.getenv(
        "SUPABASE_SERVICE_KEY",
        "",
    ).strip()

    generic_key = os.getenv(
        "SUPABASE_KEY",
        "",
    ).strip()

    anon_key = os.getenv(
        "SUPABASE_ANON_KEY",
        "",
    ).strip()

    key = (
        service_key
        or generic_key
        or anon_key
    )

    return url, key


# ============================================================
# SUPABASE SAVE
# ============================================================

def _supabase_save(
    username: str,
    payload: dict,
) -> None:

    url, key = _supabase_config()

    if not url or not key:
        return

    body = json.dumps(
        [
            {
                "username": username,
                "payload": payload,
            }
        ]
    ).encode("utf-8")

    endpoint = (
        f"{url}/rest/v1/"
        f"{SUPABASE_ACCOUNTS_TABLE}"
        "?on_conflict=username"
    )

    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Prefer": (
                "resolution=merge-duplicates,"
                "return=minimal"
            ),
        },
        method="POST",
    )

    try:

        with urllib.request.urlopen(
            request,
            timeout=8,
        ):
            pass

    except Exception as exc:

        log.warning(
            "Supabase save failed for %s: %s",
            username,
            exc,
        )


# ============================================================
# RISK GUARD
# ============================================================

def can_open_new_position(
    account: VirtualAccount,
    symbol: str,
    side: str,
    new_risk_usd: float,
) -> tuple[bool, str]:

    symbol = str(symbol).strip().upper()
    side = str(side).strip().upper()

    if side not in ("LONG", "SHORT"):
        return False, "invalid side"

    if not symbol:
        return False, "symbol is empty"

    try:
        new_risk_usd = float(
            new_risk_usd
        )
    except (TypeError, ValueError):

        return False, "invalid risk amount"

    if new_risk_usd <= 0:
        return False, "new risk must be greater than zero"

    # --------------------------------------------------------
    # Maximum positions
    # --------------------------------------------------------

    if len(account.positions) >= (
        MAX_AUTO_OPEN_POSITIONS
    ):

        return (
            False,
            "maximum open positions reached",
        )

    # --------------------------------------------------------
    # One position per symbol
    # --------------------------------------------------------

    for position in account.positions:

        if position.symbol.upper() == symbol:

            return (
                False,
                f"{symbol} already has an open position",
            )

    # --------------------------------------------------------
    # Aggregate risk
    #
    # Use starting balance rather than the reduced
    # free balance because margin reservation should
    # not artificially shrink the risk allowance.
    # --------------------------------------------------------

    current_risk = (
        account.open_risk_dollars()
    )

    maximum_risk = (
        account.starting_balance
        * float(MAX_TOTAL_RISK_PCT)
        / 100.0
    )

    if (
        current_risk + new_risk_usd
        > maximum_risk
    ):

        return (
            False,
            f"total risk would exceed "
            f"{MAX_TOTAL_RISK_PCT}% "
            f"(${maximum_risk:.2f})",
        )

    return True, "ok"
