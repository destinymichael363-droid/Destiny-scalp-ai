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
    DEFAULT_BALANCE, DEFAULT_RISK_PCT, MARGIN_RATE, MAX_AUTO_OPEN_POSITIONS,
    MAX_CLOSED_LOG, MAX_LEVERAGE, MAX_RISK_PCT_PER_TRADE, MAX_TOTAL_RISK_PCT,
    SUPABASE_ACCOUNTS_TABLE,
)

log = logging.getLogger("broker")
VA_DIR = Path("data/scalp_accounts")
Side = Literal["LONG", "SHORT"]

def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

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
        return self.__dict__

    @staticmethod
    def from_dict(data: dict) -> "Position":
        side = str(data.get("side", "LONG")).upper()
        return Position(
            symbol=str(data.get("symbol", "")),
            side=side,
            entry_price=float(data.get("entry_price", 0)),
            stop_loss=float(data.get("stop_loss", 0)),
            take_profit=float(data.get("take_profit", 0)),
            units=float(data.get("units", 0)),
            margin_used=float(data.get("margin_used", 0)),
            risk_usd=float(data.get("risk_usd", 0)),
            rr_ratio=float(data.get("rr_ratio", 0)),
            opened_utc=str(data.get("opened_utc", "")),
            reason=str(data.get("reason", "")),
        )

@dataclass
class VirtualAccount:
    balance: float = DEFAULT_BALANCE
    starting_balance: float = DEFAULT_BALANCE
    positions: list[Position] = field(default_factory=list)
    trade_history: list[dict] = field(default_factory=list)

    def open_position(self, symbol: str, side: Side, entry_price: float, stop_loss: float, take_profit: float, risk_pct: float = DEFAULT_RISK_PCT, reason: str = "") -> tuple[bool, str]:
        symbol = str(symbol).strip().upper()
        side = str(side).upper()
        
        if side == "LONG" and not (stop_loss < entry_price < take_profit): return False, "LONG requires SL < entry < TP"
        if side == "SHORT" and not (take_profit < entry_price < stop_loss): return False, "SHORT requires TP < entry < SL"
        if self.balance <= 0: return False, "no available balance"
        for existing in self.positions:
            if existing.symbol.upper() == symbol: return False, f"{symbol} already open"
        if len(self.positions) >= MAX_AUTO_OPEN_POSITIONS: return False, "max positions reached"

        risk_pct = min(max(float(risk_pct), 0.0), float(MAX_RISK_PCT_PER_TRADE))
        risk_usd = self.balance * (risk_pct / 100.0)
        stop_distance = abs(entry_price - stop_loss)
        if stop_distance <= 0: return False, "stop distance is zero"

        units = risk_usd / stop_distance
        notional = units * entry_price
        margin = notional / max(float(MAX_LEVERAGE), 1.0)

        if margin > self.balance:
            margin = self.balance
            units = (margin * float(MAX_LEVERAGE)) / entry_price
            risk_usd = units * stop_distance

        if units <= 0 or margin <= 0: return False, "invalid size"

        rr = abs(take_profit - entry_price) / stop_distance
        self.balance = round(self.balance - margin, 2)
        
        self.positions.append(Position(
            symbol=symbol, side=side, entry_price=round(entry_price, 5),
            stop_loss=round(stop_loss, 5), take_profit=round(take_profit, 5),
            units=round(units, 6), margin_used=round(margin, 2),
            risk_usd=round(risk_usd, 2), rr_ratio=round(rr, 3),
            opened_utc=_utc_iso(), reason=reason
        ))
        return True, f"opened {side} {symbol} @ {entry_price:.5g} | RR 1:{rr:.2f}"

    def close_position(self, index: int, exit_price: float, reason: str = "manual") -> tuple[bool, str]:
        if index < 0 or index >= len(self.positions): return False, "not found"
        pos = self.positions.pop(index)
        pnl = (exit_price - pos.entry_price) * pos.units if pos.side == "LONG" else (pos.entry_price - exit_price) * pos.units
        self.balance = round(max(0.0, self.balance + pos.margin_used + pnl), 2)
        r_mult = pnl / pos.risk_usd if pos.risk_usd > 0 else 0.0
        
        self.trade_history.append({
            "symbol": pos.symbol, "side": pos.side, "entry": pos.entry_price,
            "exit": round(exit_price, 5), "pnl_usd": round(pnl, 2),
            "r_multiple": round(r_mult, 3), "reason": reason, "closed_utc": _utc_iso()
        })
        self.trade_history = self.trade_history[-MAX_CLOSED_LOG:]
        return True, f"closed {pos.side} {pos.symbol} | P&L ${pnl:+.2f} ({r_mult:+.2f}R)"

    def evaluate_tp_sl(self, df_by_symbol: dict[str, pd.DataFrame], *, close_based: bool = True) -> list[str]:
        msgs = []
        for i in range(len(self.positions) - 1, -1, -1):
            pos = self.positions[i]
            df = df_by_symbol.get(pos.symbol)
            if df is None or df.empty: continue
            
            try:
                opened = pd.to_datetime(pos.opened_utc, utc=True)
                bars = df[df.index > opened]
            except: continue

            for _, bar in bars.iterrows():
                c = float(bar["Close"])
                if pos.side == "LONG":
                    if c <= pos.stop_loss: 
                        ok, msg = self.close_position(i, c, "SL close")
                        if ok: msgs.append(msg)
                        break
                    if c >= pos.take_profit:
                        ok, msg = self.close_position(i, c, "TP close")
                        if ok: msgs.append(msg)
                        break
                else:
                    if c >= pos.stop_loss:
                        ok, msg = self.close_position(i, c, "SL close")
                        if ok: msgs.append(msg)
                        break
                    if c <= pos.take_profit:
                        ok, msg = self.close_position(i, c, "TP close")
                        if ok: msgs.append(msg)
                        break
        return msgs

    def open_risk_dollars(self) -> float:
        return sum(abs(p.entry_price - p.stop_loss) * abs(p.units) for p in self.positions)

def _account_path(username: str) -> Path:
    safe = "".join(c if c.isalnum() else "_" for c in str(username))[:40] or "default"
    VA_DIR.mkdir(parents=True, exist_ok=True)
    return VA_DIR / f"{safe}.json"

@contextmanager
def account_lock(username: str, timeout: float = 10.0):
    lock_path = _account_path(username).with_suffix(".lock")
    deadline = time.monotonic() + timeout
    fd = None
    while fd is None:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline: raise TimeoutError("lock timeout")
            time.sleep(0.05)
    try: yield
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)

def save_account(username: str, account: VirtualAccount) -> None:
    path = _account_path(username)
    payload = {
        "balance": account.balance,
        "starting_balance": account.starting_balance,
        "positions": [p.to_dict() for p in account.positions],
        "trade_history": account.trade_history[-MAX_CLOSED_LOG:],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    if url and key:
        try:
            req = urllib.request.Request(
                f"{url}/rest/v1/{SUPABASE_ACCOUNTS_TABLE}?on_conflict=username",
                data=json.dumps([{"username": username, "payload": payload}]).encode(),
                headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Prefer": "resolution=merge-duplicates"},
                method="POST"
            )
            urllib.request.urlopen(req, timeout=5)
        except Exception as e: log.warning("Supabase sync failed: %s", e)

def load_account(username: str) -> VirtualAccount:
    path = _account_path(username)
    acct = VirtualAccount()
    if not path.exists(): return acct
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        acct.balance = float(data.get("balance", DEFAULT_BALANCE))
        acct.starting_balance = float(data.get("starting_balance", DEFAULT_BALANCE))
        acct.positions = [Position.from_dict(p) for p in data.get("positions", [])]
        acct.trade_history = data.get("trade_history", [])
    except Exception: pass
    return acct

def can_open_new_position(account: VirtualAccount, symbol: str, side: str, new_risk_usd: float) -> tuple[bool, str]:
    if len(account.positions) >= MAX_AUTO_OPEN_POSITIONS: return False, "max positions"
    for p in account.positions:
        if p.symbol.upper() == str(symbol).upper(): return False, "symbol already open"
    max_risk = account.starting_balance * (MAX_TOTAL_RISK_PCT / 100.0)
    if account.open_risk_dollars() + new_risk_usd > max_risk: return False, "max risk reached"
    return True, "ok"
