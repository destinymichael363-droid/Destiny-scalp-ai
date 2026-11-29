"""
worker.py — DESTINY SCALP scan loop.

Every 60 seconds:
  1. Fetch 4H/1H/15M/5M for each pair
  2. Run strategy.analyze_market
  3. If valid signal → auto-open via broker
  4. Evaluate TP/SL on all open positions
  5. Save state to local file + Supabase
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from broker import (
    VirtualAccount,
    account_lock,
    can_open_new_position,
    load_account,
    save_account,
)
from config import (
    DEFAULT_RISK_PCT,
    MAX_SIGNALS,
    POLL_INTERVAL_SEC,
    SUPABASE_STATE_TABLE,
    WATCHLIST,
)
from data_loader import fetch_all_timeframes
from strategy import analyze_market

log = logging.getLogger("worker")

STATE_PATH = Path("data/scalp_state.json")


# ============================================================
# STATE PERSISTENCE
# ============================================================

def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _supabase_config() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    secret = os.getenv("SUPABASE_SECRET_KEY", "").strip()
    service = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    generic = os.getenv("SUPABASE_KEY", "").strip()
    anon = os.getenv("SUPABASE_ANON_KEY", "").strip()

    return url, (secret or service or generic or anon)


def _supabase_save_state(state: dict) -> None:
    url, key = _supabase_config()
    if not url or not key:
        return
    body = json.dumps([{"id": "default", "payload": state}]).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/rest/v1/{SUPABASE_STATE_TABLE}?on_conflict=id",
        data=body,
        headers={
            "apikey": key,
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
        log.warning("Supabase state save failed: %s", exc)


def load_state() -> dict:
    """Load from local file, fall back to default."""
    if STATE_PATH.exists():
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("signals", [])
                data.setdefault("last_scan_utc", "never")
                data.setdefault("cycle_count", 0)
                data.setdefault("warnings", [])
                data.setdefault("scanned", [])
                return data
        except Exception:
            log.exception("could not read state file")
    return {
        "status": "starting",
        "last_scan_utc": "never",
        "cycle_count": 0,
        "signals": [],
        "scanned": [],
        "warnings": [],
    }


def save_state(state: dict) -> None:
    """Atomic save + Supabase mirror."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, STATE_PATH)
    _supabase_save_state(state)


# ============================================================
# DISCOVER TRADERS
# ============================================================

def discover_traders() -> list[str]:
    """
    Return all usernames who should receive auto-executed signals.

    Reads from environment + local account files.
    """
    users: set[str] = set()

    env_users = os.getenv("AUTO_EXEC_USERS", "").strip()
    if env_users:
        for u in env_users.split(","):
            clean = u.strip()
            if clean:
                users.add(clean)

    single = os.getenv("AUTO_EXEC_USER", "").strip()
    if single:
        users.add(single)

    from broker import VA_DIR
    if VA_DIR.exists():
        for p in VA_DIR.glob("*.json"):
            if p.stem:
                users.add(p.stem)

    return sorted(users)


# ============================================================
# AUTO-EXECUTION
# ============================================================

def auto_execute_signal(signal, traders: list[str], risk_pct: float) -> str:
    """
    Try to open the signal for every trader.

    Returns a status string: "executed (alice, bob)" / "blocked (...)" / "no trader"
    """
    if not traders:
        return "no_trader"

    executed: list[str] = []
    blocked: list[str] = []

    entry = signal.entry
    sl = signal.stop_loss
    tp = signal.take_profit
    side = signal.direction
    symbol = signal.symbol

    for username in traders:
        try:
            with account_lock(username):
                acct = load_account(username)

                # Exposure / risk guard
                risk_usd = acct.balance * (risk_pct / 100.0)
                ok, why = can_open_new_position(acct, symbol, side, risk_usd)
                if not ok:
                    blocked.append(f"{username}:{why}")
                    continue

                opened, msg = acct.open_position(
                    symbol=symbol,
                    side=side,
                    entry_price=entry,
                    stop_loss=sl,
                    take_profit=tp,
                    risk_pct=risk_pct,
                    reason=signal.reason,
                )
                if opened:
                    save_account(username, acct)
                    executed.append(username)
                else:
                    blocked.append(f"{username}:{msg}")

        except Exception:
            log.exception("auto-execute failed for %s", username)

    if executed:
        return f"executed ({', '.join(executed)})"
    if blocked:
        return f"blocked ({', '.join(blocked[:3])})"
    return "no_fill"


# ============================================================
# TP/SL MONITORING
# ============================================================

def monitor_positions(traders: list[str], price_bars: dict[str, pd.DataFrame]) -> int:
    """
    Check every open position across all traders for TP/SL hit.

    Returns number of positions closed.
    """
    total_closed = 0

    for username in traders:
        try:
            with account_lock(username):
                acct = load_account(username)
                if not acct.positions:
                    continue

                messages = acct.evaluate_tp_sl(price_bars, close_based=True)

                if messages:
                    save_account(username, acct)
                    total_closed += len(messages)
                    for m in messages:
                        log.info("[%s] %s", username, m)

        except Exception:
            log.exception("TP/SL monitor failed for %s", username)

    return total_closed


# ============================================================
# MAIN SCAN
# ============================================================

def scan_once(
    *,
    risk_pct: float = DEFAULT_RISK_PCT,
    force: bool = False,
) -> dict:
    """
    Run one full scan cycle.

    Returns the updated state dict.
    """
    state = load_state()
    state["status"] = "running"
    state["last_scan_utc"] = _utc_now_str()
    state["cycle_count"] = int(state.get("cycle_count", 0)) + 1

    signals = list(state.get("signals") or [])
    scanned: list[str] = []
    warnings: list[str] = []
    price_bars: dict[str, pd.DataFrame] = {}

    traders = discover_traders()

    # ---- Per-symbol scan ----
    for display_name, symbol in WATCHLIST:
        try:
            # Fetch all 4 timeframes
            frames = fetch_all_timeframes(symbol, closed_only=True)

            missing = [tf for tf, df in frames.items() if df is None or df.empty]
            if missing:
                warnings.append(f"{display_name}: missing {', '.join(missing)}")
                continue

            # Store latest 5M for TP/SL monitoring
            price_bars[symbol] = frames["5M"]

            # Run strategy
            analysis = analyze_market(symbol, frames)

            scanned.append(
                f"{symbol}@{frames['5M'].index[-1]}"
                f" bias={analysis.bias_1h:+d}"
                f" sweeps={len(analysis.valid_sweeps)}"
                f" setup={analysis.setup_5m is not None}"
            )

            # No signal — log the reason and continue
            if analysis.signal is None:
                if analysis.reason and analysis.reason not in ("outside session", "1H bias neutral"):
                    warnings.append(f"{display_name}: {analysis.reason}")
                continue

            sig = analysis.signal

            # Dedupe: skip if same symbol+direction+bar already recorded
            dedupe_key = f"{sig.symbol}|{sig.direction}|{sig.bar_time}"
            existing_keys = {s.get("dedupe_key") for s in signals}
            if dedupe_key in existing_keys:
                continue

            # Auto-execute
            status = auto_execute_signal(sig, traders, risk_pct)

            signals.append({
                "dedupe_key": dedupe_key,
                "symbol": sig.symbol,
                "direction": sig.direction,
                "entry": sig.entry,
                "sl": sig.stop_loss,
                "tp": sig.take_profit,
                "rr": sig.rr_ratio,
                "reason": sig.reason,
                "bar_time": sig.bar_time,
                "logged_utc": _utc_now_str(),
                "execution_status": status,
                "htf_bias": sig.htf_bias,
                "location": sig.location,
                "sweep": sig.sweep,
            })

        except Exception as exc:
            log.exception("scan failed for %s", symbol)
            warnings.append(f"{display_name}: scan error: {exc}")

    # ---- TP/SL monitoring ----
    try:
        monitor_positions(traders, price_bars)
    except Exception:
        log.exception("monitor_positions failed")
        warnings.append("TP/SL monitor error")

    # ---- Save ----
    state["status"] = "running"
    state["scanned"] = scanned
    state["warnings"] = warnings
    state["signals"] = signals[-MAX_SIGNALS:]

    save_state(state)
    return state


# ============================================================
# LOOP (for local dev / background process)
# ============================================================

def run_forever() -> None:
    """Continuous scan loop. Use for a background process (not Streamlit)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    log.info("DESTINY SCALP worker starting — interval %ds", POLL_INTERVAL_SEC)

    while True:
        try:
            state = scan_once()
            log.info(
                "cycle %d done | %d signals | %d warnings",
                state["cycle_count"],
                len(state["signals"]),
                len(state["warnings"]),
            )
        except Exception:
            log.exception("scan cycle crashed")
        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    run_forever()
