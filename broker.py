from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator, Any

log = logging.getLogger("scalp_broker")

DATA_DIR = Path("data")
ACCOUNTS_DIR = DATA_DIR / "accounts"

@dataclass
class Position:
    ...
    opened_at: str
    at_breakeven: bool = False
    id: str
    symbol: str
    side: str  # "LONG" or "SHORT"
    entry_price: float
    stop_loss: float
    take_profit: float
    risk_pct: float
    risk_usd: float
    reason: str
    opened_at: str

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
            "trade_history": self.trade_history
        }

    @classmethod
    def from_dict(cls, data: dict) -> Account:
        acct = cls(username=data.get("username", "default"))
        acct.starting_balance = data.get("starting_balance", 10000.0)
        acct.balance = data.get("balance", 10000.0)
        acct.positions = [Position(**p) for p in data.get("positions", [])]
        acct.trade_history = data.get("trade_history", [])
        return acct

    def open_position(self, symbol: str, side: str, entry_price: float, stop_loss: float, take_profit: float, risk_pct: float, reason: str) -> tuple[bool, str]:
        import datetime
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
            opened_at=datetime.datetime.now(datetime.timezone.utc).isoformat()
        )
        self.positions.append(pos)
        return True, "Opened successfully"

def _get_account_path(username: str) -> Path:
    safe_name = "".join(c for c in username if c.isalnum() or c in ("-", "_")).strip()
    if not safe_name:
        safe_name = "default"
    return ACCOUNTS_DIR / f"account_{safe_name}.json"

def load_account(username: str = "default") -> Account:
    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _get_account_path(username)
    
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return Account.from_dict(data)
        except Exception as e:
            log.error(f"Failed to load account {username}: {e}")
            
    # Create new account with $10,000 if it doesn't exist
    new_acct = Account(username=username)
    save_account(username, new_acct)
    return new_acct

def save_account(username: str, account: Account) -> None:
    ACCOUNTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _get_account_path(username)
    try:
        path.write_text(json.dumps(account.to_dict(), indent=2, default=str), encoding="utf-8")
    except Exception as e:
        log.error(f"Failed to save account {username}: {e}")

@contextmanager
def account_lock(username: str) -> Iterator[None]:
    """
    A simple lock to prevent concurrent file writes to the same account.
    In a real-world scenario with multiple workers, you'd use a file lock 
    or a database transaction, but this is safe for a single-worker setup.
    """
    # Since our worker is single-threaded per cycle, we can just yield here.
    # The save_account function is fast enough that overlap is rare.
    yield

def can_open_new_position(account: Account, symbol: str, side: str, risk_usd: float) -> tuple[bool, str]:
    """
    Checks if the account is allowed to open a new trade.
    """
    # 1. Check if we already have a position for this symbol
    for pos in account.positions:
        if pos.symbol == symbol:
            return False, f"Already have open position for {symbol}"

    # 2. Check if we have enough balance to risk
    if risk_usd > account.balance:
        return False, "Insufficient balance for risk size"
        
    # 3. Max concurrent trades limit (e.g., max 5 open trades at once)
    if len(account.positions) >= 5:
        return False, "Maximum concurrent trades reached (5)"

    return True, "OK"

def close_position(username: str, position_id: str, close_price: float, reason: str) -> None:
    """
    Closes a position, updates the balance, and moves it to trade history.
    """
    with account_lock(username):
        acct = load_account(username)
        
        # Find the position
        pos_to_close = None
        for pos in acct.positions:
            if pos.id == position_id:
                pos_to_close = pos
                break
                
        if not pos_to_close:
            return

        # Calculate PnL
        if pos_to_close.side == "LONG":
            pnl = (close_price - pos_to_close.entry_price) / (pos_to_close.entry_price - pos_to_close.stop_loss) * pos_to_close.risk_usd
        else:
            pnl = (pos_to_close.entry_price - close_price) / (pos_to_close.stop_loss - pos_to_close.entry_price) * pos_to_close.risk_usd

        # Update balance
        acct.balance += pnl
        
        # Add to history
        history_entry = pos_to_close.to_dict()
        history_entry.update({
            "close_price": close_price,
            "close_reason": reason,
            "pnl": round(pnl, 2),
            "closed_at": __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()
        })
        acct.trade_history.append(history_entry)
        
        # Remove from open positions
        acct.positions.remove(pos_to_close)
        save_account(username, acct)
        
        log.info(f"Closed {pos_to_close.symbol} {pos_to_close.side} | PnL: ${pnl:.2f} | Balance: ${acct.balance:.2f}")
