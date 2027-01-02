from __future__ import annotations

import json
import logging
import os
import time
import threading
import requests
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from broker import account_lock, can_open_new_position, load_account, save_account, close_position
from config import DEFAULT_RISK_PCT, MAX_SIGNALS, POLL_INTERVAL_SEC, SUPABASE_STATE_TABLE, WATCHLIST
from data_loader import fetch_all_timeframes
from strategy import analyze_market

log = logging.getLogger("worker")
STATE_PATH = Path("data/scalp_state.json")

# ---- Locks to prevent overlapping / duplicate execution ----
_SCAN_LOCK = threading.Lock()
_RECENT_EXECUTED: dict[str, float] = {}  # key -> unix ts
_DUP_WINDOW_SEC = 300  # 5 minutes dedupe window


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _supabase_save_state(state: dict) -> None:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    if not url or not key:
        return
    try:
        req = urllib.request.Request(
            f"{url}/rest/v1/{SUPABASE_STATE_TABLE}?on_conflict=id",
            data=json.dumps([{"id": "default", "payload": state}], default=str).encode(),
            headers={
                "apikey": key,
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            },
            method="POST",
        )
        urllib.request.urlopen(req, timeout=8)
        log.info("Successfully synced state to Supabase.")
    except Exception as e:
        log.error("Supabase state sync failed: %s", e)


def load_state() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"status": "idle", "cycle_count": 0, "signals": [], "warnings": [], "scanned": []}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    _supabase_save_state(state)


def discover_traders() -> list[str]:
    users = set()
    env_users = os.getenv("AUTO_EXEC_USERS", "").strip()
    if env_users:
        users.update(u.strip() for u in env_users.split(",") if u.strip())
    single = os.getenv("AUTO_EXEC_USER", "").strip()
    if single:
        users.add(single)
    return sorted(list(users))


def send_telegram_alert(token, chat_id, message):
    if not token or not chat_id:
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=5)
    except Exception:
        pass


def _signal_key(signal) -> str:
    try:
        return f"{signal.symbol}|{signal.direction}|{round(float(signal.entry), 4)}|{signal.bar_time}"
    except Exception:
        return f"{getattr(signal, 'symbol', '?')}|{getattr(signal, 'direction', '?')}"


def auto_execute(signal, traders: list[str], state: dict) -> str:
    if not traders:
        return "no_trader"

    key = _signal_key(signal)
    now = time.time()
    last = _RECENT_EXECUTED.get(key)
    if last and (now - last) < _DUP_WINDOW_SEC:
        log.info(f"Duplicate signal blocked in-memory: {key}")
        return "duplicate_blocked"

    executed = []

    entry_bar_ts = ""
    if hasattr(signal, "bar_time") and signal.bar_time is not None:
        try:
            entry_bar_ts = str(signal.bar_time)
        except Exception:
            entry_bar_ts = ""

    for user in traders:
        try:
            with account_lock(user):
                acct = load_account(user)
                risk_usd = acct.balance * (DEFAULT_RISK_PCT / 100.0)
                allowed, why = can_open_new_position(acct, signal.symbol, signal.direction, risk_usd)
                if not allowed:
                    log.info(f"[{user}] blocked opening {signal.symbol}: {why}")
                    continue

                ok, msg = acct.open_position(
                    symbol=signal.symbol,
                    side=signal.direction,
                    entry_price=signal.entry,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    risk_pct=DEFAULT_RISK_PCT,
                    reason=signal.reason,
                    entry_bar_ts=entry_bar_ts,
                )
                if ok:
                    save_account(user, acct)
                    executed.append(user)
                    send_telegram_alert(
                        os.getenv("TELEGRAM_TOKEN"),
                        os.getenv("TELEGRAM_CHAT_ID"),
                        f"🟢 OPENED {signal.symbol} {signal.direction} @ {signal.entry}",
                    )
        except Exception:
            log.exception("Exec failed for %s", user)

    if executed:
        _RECENT_EXECUTED[key] = now
        return f"executed ({', '.join(executed)})"
    return "blocked"


def monitor(traders: list[str], price_bars: dict[str, pd.DataFrame]) -> None:
    for user in traders:
        try:
            with account_lock(user):
                acct = load_account(user)
                if not acct.positions:
                    continue

                for pos in acct.positions[:]:
                    df = price_bars.get(pos.symbol)
                    if df is None or df.empty or len(df) < 2:
                        continue

                    last_bar = df.iloc[-2]
                    bar_time = df.index[-2]

                    entry_ts = getattr(pos, "entry_bar_ts", "") or ""
                    if entry_ts and str(bar_time) <= entry_ts:
                        continue

                    high = float(last_bar["High"])
                    low = float(last_bar["Low"])
                    risk_distance = abs(pos.entry_price - pos.stop_loss)
                    if risk_distance <= 0:
                        continue

                    if pos.side == "LONG":
                        if high >= pos.take_profit:
                            close_position(user, pos.id, pos.take_profit, "TP")
                            send_telegram_alert(
                                os.getenv("TELEGRAM_TOKEN"),
                                os.getenv("TELEGRAM_CHAT_ID"),
                                f"✅ CLOSED {pos.symbol} LONG - TP HIT!",
                            )
                            continue
                        if low <= pos.stop_loss:
                            close_position(user, pos.id, pos.stop_loss, "SL")
                            send_telegram_alert(
                                os.getenv("TELEGRAM_TOKEN"),
                                os.getenv("TELEGRAM_CHAT_ID"),
                                f"❌ CLOSED {pos.symbol} LONG - SL HIT!",
                            )
                            continue
                        if not pos.at_breakeven and high >= pos.entry_price + risk_distance:
                            pos.stop_loss = pos.entry_price
                            pos.at_breakeven = True
                            save_account(user, acct)
                            send_telegram_alert(
                                os.getenv("TELEGRAM_TOKEN"),
                                os.getenv("TELEGRAM_CHAT_ID"),
                                f"🛡️ {pos.symbol} LONG: SL moved to Breakeven (1:1 Hit)",
                            )

                    elif pos.side == "SHORT":
                        if low <= pos.take_profit:
                            close_position(user, pos.id, pos.take_profit, "TP")
                            send_telegram_alert(
                                os.getenv("TELEGRAM_TOKEN"),
                                os.getenv("TELEGRAM_CHAT_ID"),
                                f"✅ CLOSED {pos.symbol} SHORT - TP HIT!",
                            )
                            continue
                        if high >= pos.stop_loss:
                            close_position(user, pos.id, pos.stop_loss, "SL")
                            send_telegram_alert(
                                os.getenv("TELEGRAM_TOKEN"),
                                os.getenv("TELEGRAM_CHAT_ID"),
                                f"❌ CLOSED {pos.symbol} SHORT - SL HIT!",
                            )
                            continue
                        if not pos.at_breakeven and low <= pos.entry_price - risk_distance:
                            pos.stop_loss = pos.entry_price
                            pos.at_breakeven = True
                            save_account(user, acct)
                            send_telegram_alert(
                                os.getenv("TELEGRAM_TOKEN"),
                                os.getenv("TELEGRAM_CHAT_ID"),
                                f"🛡️ {pos.symbol} SHORT: SL moved to Breakeven (1:1 Hit)",
                            )
        except Exception:
            log.exception("Monitor failed for %s", user)


def scan_once() -> dict:
    if not _SCAN_LOCK.acquire(blocking=False):
        log.warning("scan_once already running — skipping duplicate call")
        return load_state()

    try:
        state = load_state()
        state["status"] = "running"
        state["cycle_count"] = state.get("cycle_count", 0) + 1
        state["last_scan_utc"] = _utc_now_str()

        signals = state.get("signals", [])
        scanned = []
        warnings = []
        price_bars = {}
        traders = discover_traders()

        from data_loader import fetch_all_timeframes_batch
        try:
            batch_frames = fetch_all_timeframes_batch()
        except Exception as e:
            log.error(f"Batch fetch completely failed: {e}")
            batch_frames = {}

        executed_this_cycle = set()

        for name, symbol in WATCHLIST:
            try:
                log.info("[%s] processing...", symbol)
                frames = batch_frames.get(symbol, {})

                missing = [tf for tf, df in frames.items() if df is None or df.empty]
                if missing:
                    warnings.append(f"{name}: missing {', '.join(missing)}")
                    continue

                price_bars[symbol] = frames["15M"]
                analysis = analyze_market(symbol, frames)
                scanned.append(f"{symbol} @ {frames['15M'].index[-1]} | {analysis.reason}")

                if analysis.signal:
                    if symbol in executed_this_cycle:
                        log.info("[%s] duplicate symbol in same cycle skipped", symbol)
                        continue

                    status = auto_execute(analysis.signal, traders, state)
                    executed_this_cycle.add(symbol)

                    sig_key = (
                        symbol,
                        analysis.signal.direction,
                        round(float(analysis.signal.entry), 4),
                        str(analysis.signal.bar_time),
                    )
                    existing_keys = {
                        (
                            s["symbol"],
                            s["direction"],
                            round(float(s["entry"]), 4),
                            str(s["time"]),
                        )
                        for s in signals
                    }
                    if sig_key not in existing_keys:
                        signals.append({
                            "symbol": symbol,
                            "direction": analysis.signal.direction,
                            "entry": analysis.signal.entry,
                            "sl": analysis.signal.stop_loss,
                            "tp": analysis.signal.take_profit,
                            "reason": analysis.signal.reason,
                            "time": analysis.signal.bar_time,
                            "status": status,
                        })
                    log.info("[%s] SIGNAL %s | %s", symbol, analysis.signal.direction, status)
                else:
                    if analysis.reason not in (
                        "outside session", "1H neutral", "no 15M setup (sweep/BOS/OB/Mitigation)"
                    ):
                        warnings.append(f"{name}: {analysis.reason}")
            except Exception as e:
                log.exception("Scan failed for %s", symbol)
                warnings.append(f"{name}: {e}")

        monitor(traders, price_bars)

        state["scanned"] = scanned
        state["warnings"] = warnings
        state["signals"] = signals[-MAX_SIGNALS:]
        save_state(state)
        return state
    finally:
        _SCAN_LOCK.release()


def run_forever() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    log.info("DESTINY SCALP WORKER STARTING")
    while True:
        try:
            state = scan_once()
            log.info(
                "Cycle %d done | %d signals | %d warnings",
                state["cycle_count"],
                len(state["signals"]),
                len(state["warnings"]),
            )
        except Exception:
            log.exception("Cycle crashed")
        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    run_forever()
