"""
broker.py — Virtual account for DESTINY SCALP.

Features:
  - Risk-based position sizing
  - Margin tracking
  - Close-based TP/SL (matching Pine strategy)
  - Per-account file lock (thread-safe)
  - Atomic save (no corruption on crash)
  - Full trade history
  - Supabase sync (optional, same pattern as old AI)
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.parse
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


# ============================================================
# DATA TYPES
# ============================================================

@dataclass
class Position:
    symbol: str
    side: Literal["LONG", "SHORT"]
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
    def from_dict(d: dict) -> "Position":
        return Position(
            symbol=str(d.get("symbol", "")),
            side=str(d.get("side", "LONG")),
            entry_price=float(d.get("entry_price", 0.0)),
            stop_loss=float(d.get("stop_loss", 0.0)),
            take_profit=float(d.get("take_profit", 0.0)),
            units=float(d.get("units", 0.0)),
            margin_used=float(d.get("margin_used", 0.0)),
            risk_usd=float(d.get("risk_usd", 0.0)),
            rr_ratio=float(d.get("rr_ratio", 0.0)),
            opened_utc=str(d.get("opened_utc", "")),
            reason=str(d.get("reason", "")),
        )


@dataclass
class VirtualAccount:
    balance: float = DEFAULT_BALANCE
    starting_balance: float = DEFAULT_BALANCE
    positions: list[Position] = field(default_factory=list)
    trade_history: list[dict] = field(default_factory=list)

    # ---------- opening ----------

    def open_position(
        self,
        symbol: str,
        side: Literal["LONG", "SHORT"],
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        risk_pct: float = DEFAULT_RISK_PCT,
        reason: str = "",
    ) -> tuple[bool, str]:
        # Validation
        if entry_price <= 0 or stop_loss <= 0 or take_profit <= 0:
            return False, "prices must be positive"
        if side == "LONG" and not (stop_loss < entry_price < take_profit):
            return False, "LONG: SL < entry < TP required"
        if side == "SHORT" and not (take_profit < entry_price < stop_loss):
            return False, "SHORT: TP < entry < SL required"
        if self.balance <= 0:
            return False, "no balance"

        risk_pct = min(max(risk_pct, 0.0), MAX_RISK_PCT_PER_TRADE)
        if risk_pct <= 0:
            return False, "risk_pct must be > 0"

        # Risk-based sizing
        risk_usd = self.balance * (risk_pct / 100.0)
        stop_distance = abs(entry_price - stop_loss)
        if stop_distance <= 0:
            return False, "stop distance is zero"

        units = risk_usd / stop_distance
        notional = units * entry_price
        margin = notional / MAX_LEVERAGE

        # Cap margin at available balance
        if margin > self.balance:
            margin = self.balance
            units = (margin * MAX_LEVERAGE) / entry_price
            risk_usd = units * stop_distance

        if units <= 0 or margin <= 0:
            return False, "computed units or margin is zero"

        rr = abs(take_profit - entry_price) / stop_distance

        # Deduct margin
        self.balance = round(self.balance - margin, 2)

        pos = Position(
            symbol=symbol,
            side=side,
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
        self.positions.append(pos)

        return True, (
            f"opened {side} {symbol} @ {entry_price:.5g} | "
            f"SL {stop_loss:.5g} TP {take_profit:.5g} | "
            f"1:{rr:.1f} RR | margin ${margin:.2f}"
        )

    # ---------- closing ----------

    def close_position(
        self,
        index: int,
        exit_price: float,
        reason: str = "manual",
    ) -> tuple[bool, str]:
        if index < 0 or index >= len(self.positions):
            return False, "position not found"
        if exit_price <= 0:
            return False, "exit price must be > 0"

        pos = self.positions.pop(index)

        if pos.side == "LONG":
            pnl = (exit_price - pos.entry_price) * pos.units
        else:
            pnl = (pos.entry_price - exit_price) * pos.units

        # Refund margin + PnL (can go negative for the trade, but not below 0 for the balance)
        returned = max(0.0, pos.margin_used + pnl)
        self.balance = round(self.balance + returned, 2)

        r_mult = pnl / pos.risk_usd if pos.risk_usd > 0 else 0.0

        self.trade_history.append({
            "symbol": pos.symbol,
            "side": pos.side,
            "entry": pos.entry_price,
            "exit": round(exit_price, 5),
            "sl": pos.stop_loss,
            "tp": pos.take_profit,
            "units": pos.units,
            "pnl_usd": round(pnl, 2),
            "r_multiple": round(r_mult, 3),
            "reason": reason,
            "opened_utc": pos.opened_utc,
            "closed_utc": _utc_iso(),
        })
        self.trade_history = self.trade_history[-MAX_CLOSED_LOG:]

        return True, (
            f"closed {pos.side} {pos.symbol} ({reason}) | "
            f"P&L ${pnl:+.2f} ({r_mult:+.2f}R)"
        )

    # ---------- TP/SL evaluation ----------

    def evaluate_tp_sl(
        self,
        df_by_symbol: dict[str, pd.DataFrame],
        *,
        close_based: bool = True,
    ) -> list[str]:
        """
        Check every open position for TP/SL hit.

        close_based=True (default): only exit when a candle CLOSES
        beyond SL/TP. This matches the Pine strategy.

        close_based=False: exit when a wick touches (more aggressive).

        df_by_symbol should map symbol -> recent 5M DataFrame.
        """
        messages: list[str] = []

        # Iterate in reverse so index removal doesn't shift
        for idx in range(len(self.positions) - 1, -1, -1):
            pos = self.positions[idx]
            df = df_by_symbol.get(pos.symbol)

            if df is None or df.empty:
                continue

            # Find bars that opened after the position was opened
            try:
                opened_ts = pd.to_datetime(pos.opened_utc, utc=True)
            except Exception:
                opened_ts = None

            if opened_ts is not None:
                try:
                    idx_dt = df.index
                    if getattr(idx_dt, "tz", None) is None:
                        idx_dt = idx_dt.tz_localize("UTC")
                    sub = df[idx_dt > opened_ts]
                except Exception:
                    sub = df.tail(1)
            else:
                sub = df.tail(1)

            if sub.empty:
                continue

            exit_price, exit_reason = _check_exit(pos, sub, close_based)
            if exit_price is None:
                continue

            ok, msg = self.close_position(idx, exit_price, reason=exit_reason)
            if ok:
                messages.append(msg)

        return messages

    # ---------- stats ----------

    def unrealized_pnl(self, current_prices: dict[str, float]) -> float:
        total = 0.0
        for pos in self.positions:
            px = current_prices.get(pos.symbol, pos.entry_price)
            if pos.side == "LONG":
                total += (px - pos.entry_price) * pos.units
            else:
                total += (pos.entry_price - px) * pos.units
        return round(total, 2)

    def open_risk_dollars(self) -> float:
        total = 0.0
        for pos in self.positions:
            total += abs(pos.entry_price - pos.stop_loss) * abs(pos.units)
        return total

    def reset(self, new_balance: float | None = None) -> None:
        base = float(new_balance) if new_balance is not None else self.starting_balance
        self.starting_balance = base
        self.balance = base
        self.positions.clear()
        self.trade_history.clear()


# ============================================================
# TP/SL CHECK
# ============================================================

def _check_exit(
    pos: Position,
    bars: pd.DataFrame,
    close_based: bool,
) -> tuple[float | None, str]:
    """
    Scan bars for first TP/SL hit.

    Returns (exit_price, reason) or (None, "").
    """
    for _, bar in bars.iterrows():
        o = float(bar["Open"])
        h = float(bar["High"])
        l = float(bar["Low"])
        c = float(bar["Close"])

        if close_based:
            if pos.side == "LONG":
                if c <= pos.stop_loss:
                    return c, "SL close"
                if c >= pos.take_profit:
                    return c, "TP close"
            else:
                if c >= pos.stop_loss:
                    return c, "SL close"
                if c <= pos.take_profit:
                    return c, "TP close"
        else:
            if pos.side == "LONG":
                if l <= pos.stop_loss:
                    return pos.stop_loss, "SL wick"
                if h >= pos.take_profit:
                    return pos.take_profit, "TP wick"
            else:
                if h >= pos.stop_loss:
                    return pos.stop_loss, "SL wick"
                if l <= pos.take_profit:
                    return pos.take_profit, "TP wick"

    return None, ""


# ============================================================
# PERSISTENCE — file lock + atomic write
# ============================================================

def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_username(username: str) -> str:
    return "".join(
        c if c.isalnum() or c in ("_", "-") else "_"
        for c in username
    )[:40] or "default"


def _account_path(username: str) -> Path:
    VA_DIR.mkdir(parents=True, exist_ok=True)
    return VA_DIR / f"{_safe_username(username)}.json"


@contextmanager
def account_lock(username: str, timeout: float = 10.0, stale_after: float = 60.0) -> Iterator[None]:
    """Per-account file lock. Prevents concurrent writes to the same account file."""
    lock_path = _account_path(username).with_suffix(".lock")
    deadline = time.monotonic() + timeout
    fd = None

    while fd is None:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale_after:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"could not lock account {username!r}")
            time.sleep(0.05)

    try:
        yield
    finally:
        os.close(fd)
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def save_account(username: str, account: VirtualAccount) -> None:
    """Atomic save. Writes to .tmp then renames."""
    path = _account_path(username)
    tmp = path.with_suffix(".json.tmp")

    payload = {
        "balance": round(account.balance, 2),
        "starting_balance": round(account.starting_balance, 2),
        "positions": [p.to_dict() for p in account.positions],
        "trade_history": account.trade_history[-MAX_CLOSED_LOG:],
        "updated_utc": _utc_iso(),
    }

    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        log.exception("save_account failed for %s", username)
        raise

    _supabase_save(username, payload)


def load_account(username: str) -> VirtualAccount:
    """Load from local file, or return a fresh default account."""
    path = _account_path(username)
    acct = VirtualAccount()

    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                acct.balance = float(data.get("balance", DEFAULT_BALANCE))
                acct.starting_balance = float(data.get("starting_balance", DEFAULT_BALANCE))
                acct.positions = [
                    Position.from_dict(p)
                    for p in (data.get("positions") or [])
                    if isinstance(p, dict)
                ]
                acct.trade_history = list(data.get("trade_history") or [])
        except Exception:
            log.exception("load_account failed for %s", username)

    return acct


# ============================================================
# SUPABASE (optional, same env vars as old AI)
# ============================================================

def _supabase_config() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    service = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    generic = os.getenv("SUPABASE_KEY", "").strip()
    anon = os.getenv("SUPABASE_ANON_KEY", "").strip()
    key = service or generic or anon
    return url, key


def _supabase_save(username: str, payload: dict) -> None:
    """Push payload to Supabase. Silent failure (local file is source of truth)."""
    url, key = _supabase_config()
    if not url or not key:
        return

    body = json.dumps([{"username": username, "payload": payload}]).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/rest/v1/{SUPABASE_ACCOUNTS_TABLE}?on_conflict=username",
        data=body,
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Prefer": "resolution=merge-duplicates",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8):
            pass
    except Exception as exc:
        log.warning("Supabase save failed for %s: %s", username, exc)


# ============================================================
# CONVENIENCE — risk/exposure guards
# ============================================================

def can_open_new_position(
    account: VirtualAccount,
    symbol: str,
    side: str,
    new_risk_usd: float,
) -> tuple[bool, str]:
    """Check whether opening a new position is allowed given current state."""
    if len(account.positions) >= MAX_AUTO_OPEN_POSITIONS:
        return False, "max positions reached"

    for pos in account.positions:
        if pos.symbol == symbol:
            return False, "symbol already open"

    total_risk = account.open_risk_dollars() + new_risk_usd
    max_risk = account.balance * MAX_TOTAL_RISK_PCT / 100.0
    if total_risk > max_risk:
        return False, f"total risk would exceed {MAX_TOTAL_RISK_PCT}%"

    return True, "ok"
