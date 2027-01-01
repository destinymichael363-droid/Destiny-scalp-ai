from __future__ import annotations

import json
import logging
import os
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator
import datetime

log = logging.getLogger("scalp_broker")

DATA_DIR = Path("data")
ACCOUNTS_DIR = DATA_DIR / "accounts"


@dataclass
class Position:
    id: str
    symbol: str
    side: str
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_pct: float
    risk_usd: float
    reason: str
    opened_at: str
    at_breakeven: bool = False
    entry_bar_ts: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Account:
    username: str
    starting_balance: float = 10000.0
    balance: float = 10000.0
    positions: list[Position] = field(default_factory=list)
    trade_history: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "username": self.username,
            "starting_balance": self.starting_balance,
            "balance": self.balance,
            "positions": [p.to_dict() for p in self.positions],
            "trade_history": self.trade_history,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Account":
        acct = cls(username=data.get("username", "default"))
        acct.starting_balance = data.get("starting_balance", 10000.0)
        acct.balance = data.get("balance", 10000.0)
        acct.positions = [
            Position(**{
                **p,
                "at_breakeven": p.get("at_breakeven", False),
                "entry_bar_ts": p.get("entry_bar_ts", ""),
            })
            for p in data.get("positions", [])
        ]
        acct.trade_history = data.get("trade_history", [])
        return acct

    def open_position(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        risk_pct: float,
        reason: str,
        entry_bar_ts: str = "",
    ) -> tuple[bool, str]:
        risk_usd = self.balance * (risk_pct / 100.0)
        pos = Position(
            id=f"{symbol}_{side}_{int(datetime.datetime.now().timestamp())}",
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_pct=risk_pct,
            risk_usd=risk_usd,
            reason=reason,
            opened_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            at_breakeven=False,
            entry_bar_ts=entry_bar_ts,
        )
        self.positions.append(pos)
        return True, "Opened successfully"


def _get_account_path(username: str) -> Path:
    safe_name = "".join(c for c in username if c.isalnum() or c in ("-", "_")).strip()
    if not safe_name:
        safe_name = "default"
    return ACCOUNTS_DIR / f"account_{safe_name}.json"


# ==================== SUPABASE PERSISTENCE ====================

def _supabase_load_account(username: str):
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    if not url or not key:
        return None
    try:
        req = urllib.request.Request(
            f"{url}/rest/v1/scalp_accounts?username=eq.{username}&select=payload",
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            method="GET",
        )
        rows = json.loads(urllib.request.urlopen(req, timeout=8).read())
        if rows and "payload" in rows[0]:
            return rows[0]["payload"]
    except Exception as e:
        log.error(f"Supabase load_account failed: {e}")
    return None


def _supabase_save_account(username: str, payload: dict):
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    if not url or not key:
        return
    try:
        req = urllib.request.Request(
            f"{url}/rest/v1/scalp_accounts?on_conflict=username",
            data=json.dumps([{"username": username, "payload": payload}], default=str).encode(),
            headers={
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            },
            method="POST",
        )
        urllib.request.urlopen(req, timeout=8)
    except Exception as e:
        log.error(f"Supabase save_account failed: {e}")


def load_account(username: str = "default") -> Account:
    remote = _supabase_load_account(username)
    if remote:
        try:
            return Account.from_dict(remote)
        except Exception as e:
            log.error(f"Failed to parse remote account {username}: {e}")

    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _get_account_path(username)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            acct = Account.from_dict(data)
            _supabase_save_account(username, acct.to_dict())
            return acct
        except Exception as e:
            log.error(f"Failed to load local account {username}: {e}")

    new_acct = Account(username=username)
    save_account(username, new_acct)
    return new_acct


def save_account(username: str, account: Account) -> None:
    payload = account.to_dict()
    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _get_account_path(username)
    try:
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    except Exception as e:
        log.error(f"Failed to save local account {username}: {e}")
    _supabase_save_account(username, payload)


@contextmanager
def account_lock(username: str) -> Iterator[None]:
    yield


def can_open_new_position(account: Account, symbol: str, side: str, risk_usd: float) -> tuple[bool, str]:
    for pos in account.positions:
        if pos.symbol == symbol:
            return False, f"Already have open position for {symbol}"
    if risk_usd > account.balance:
        return False, "Insufficient balance for risk size"
    if len(account.positions) >= 5:
        return False, "Maximum concurrent trades reached (5)"
    return True, "OK"


def close_position(username: str, position_id: str, close_price: float, reason: str) -> None:
    with account_lock(username):
        acct = load_account(username)
        pos_to_close = None
        for pos in acct.positions:
            if pos.id == position_id:
                pos_to_close = pos
                break
        if not pos_to_close:
            return

        if pos_to_close.side == "LONG":
            pnl = (close_price - pos_to_close.entry_price) / (
                pos_to_close.entry_price - pos_to_close.stop_loss
            ) * pos_to_close.risk_usd
        else:
            pnl = (pos_to_close.entry_price - close_price) / (
                pos_to_close.stop_loss - pos_to_close.entry_price
            ) * pos_to_close.risk_usd

        acct.balance += pnl
        history_entry = pos_to_close.to_dict()
        history_entry.update({
            "close_price": close_price,
            "close_reason": reason,
            "pnl": round(pnl, 2),
            "closed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        acct.trade_history.append(history_entry)
        acct.positions.remove(pos_to_close)
        save_account(username, acct)


# ==================== VIRTUAL ACCOUNT GENERATOR ====================

def create_virtual_account(username: str, starting_balance: float = 10000.0) -> Account:
    path = _get_account_path(username)
    if _supabase_load_account(username) or path.exists():
        return load_account(username)
    acct = Account(username=username, starting_balance=starting_balance, balance=starting_balance)
    save_account(username, acct)
    return acct


def increase_balance(username: str, amount: float) -> Account:
    acct = load_account(username)
    acct.balance += float(amount)
    acct.starting_balance += float(amount)
    save_account(username, acct)
    return acct


def set_balance(username: str, new_balance: float) -> Account:
    acct = load_account(username)
    acct.balance = float(new_balance)
    save_account(username, acct)
    return acct


def reset_account(username: str, starting_balance: float = 10000.0) -> Account:
    acct = Account(username=username, starting_balance=starting_balance, balance=starting_balance)
    save_account(username, acct)
    return acct


def list_accounts() -> list[str]:
    names = set()
    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    for p in ACCOUNTS_DIR.glob("account_*.json"):
        names.add(p.stem.replace("account_", ""))

    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    if url and key:
        try:
            req = urllib.request.Request(
                f"{url}/rest/v1/scalp_accounts?select=username",
                headers={"apikey": key, "Authorization": f"Bearer {key}"},
                method="GET",
            )
            rows = json.loads(urllib.request.urlopen(req, timeout=8).read())
            for r in rows:
                if r.get("username"):
                    names.add(r["username"])
        except Exception as e:
            log.error(f"Supabase list_accounts failed: {e}")
    return sorted(names)
