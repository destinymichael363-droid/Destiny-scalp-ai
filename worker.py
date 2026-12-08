from __future__ import annotations

import json
import logging
import os
import time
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

def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def _supabase_save_state(state: dict) -> None:
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    if not url or not key: return
    try:
        req = urllib.request.Request(
            f"{url}/rest/v1/{SUPABASE_STATE_TABLE}?on_conflict=id",
            data=json.dumps([{"id": "default", "payload": state}], default=str).encode(),
            headers={
                "apikey": key, 
                "Content-Type": "application/json", 
                "Prefer": "resolution=merge-duplicates"
            }, # <-- REMOVED the "Authorization" header
            method="POST"
        )
        urllib.request.urlopen(req, timeout=8)
        log.info("Successfully synced state to Supabase.") # <-- Added log for success
    except Exception as e:
        log.error("Supabase state sync failed: %s", e) # <-- Changed to error for visibility

def load_state() -> dict:
    if STATE_PATH.exists():
        try: return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except: pass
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
    if single: users.add(single)
    return sorted(list(users))

def send_telegram_alert(token, chat_id, message):
    if not token or not chat_id: return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=5)
    except Exception:
        pass

def auto_execute(signal, traders: list[str], state: dict) -> str:
    if not traders: return "no_trader"
    executed = []

    send_telegram_alert(
        os.getenv("TELEGRAM_TOKEN"),
        os.getenv("TELEGRAM_CHAT_ID"),
        f"🟢 OPENED {signal.symbol} {signal.direction} @ {signal.entry}"
    )

    for user in traders:
        try:
            with account_lock(user):
                acct = load_account(user)
                risk_usd = acct.balance * (DEFAULT_RISK_PCT / 100.0)
                allowed, why = can_open_new_position(acct, signal.symbol, signal.direction, risk_usd)
                if not allowed: continue
                
                ok, msg = acct.open_position(
                    symbol=signal.symbol, side=signal.direction,
                    entry_price=signal.entry, stop_loss=signal.stop_loss, take_profit=signal.take_profit,
                    risk_pct=DEFAULT_RISK_PCT, reason=signal.reason
                )
                if ok:
                    save_account(user, acct)
                    executed.append(user)
        except Exception:
            log.exception("Exec failed for %s", user)
            
    return f"executed ({', '.join(executed)})" if executed else "blocked"

def monitor(traders: list[str], price_bars: dict[str, pd.DataFrame]) -> None:
    for user in traders:
        try:
            with account_lock(user):
                acct = load_account(user)
                if acct.positions:
                    for pos in acct.positions[:]:
                        df = price_bars.get(pos.symbol)
                        if df is None or df.empty: continue
                        
                        current_price = float(df["Close"].iloc[-1])
                        
                        # Calculate Risk Distance (Entry to SL)
                        risk_distance = abs(pos.entry_price - pos.stop_loss)
                        
                        # --- CHECK 1: LONG POSITIONS ---
                        if pos.side == "LONG":
                            # 1. Check if we hit Take Profit
                            if current_price >= pos.take_profit:
                                close_position(user, pos.id, current_price, "TP")
                                send_telegram_alert(os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), f"✅ CLOSED {pos.symbol} LONG - TP HIT!")
                            
                            # 2. Check if we hit Stop Loss
                            elif current_price <= pos.stop_loss:
                                close_position(user, pos.id, current_price, "SL")
                                send_telegram_alert(os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), f"❌ CLOSED {pos.symbol} LONG - SL HIT!")
                            
                            # 3. Check for Breakeven (1:1 RR)
                            elif not pos.at_breakeven and current_price >= (pos.entry_price + risk_distance):
                                pos.stop_loss = pos.entry_price
                                pos.at_breakeven = True
                                save_account(user, acct)
                                send_telegram_alert(os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), f"🛡️ {pos.symbol} LONG: SL moved to Breakeven (1:1 Hit)")

                        # --- CHECK 2: SHORT POSITIONS ---
                        elif pos.side == "SHORT":
                            # 1. Check if we hit Take Profit
                            if current_price <= pos.take_profit:
                                close_position(user, pos.id, current_price, "TP")
                                send_telegram_alert(os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), f"✅ CLOSED {pos.symbol} SHORT - TP HIT!")
                            
                            # 2. Check if we hit Stop Loss
                            elif current_price >= pos.stop_loss:
                                close_position(user, pos.id, current_price, "SL")
                                send_telegram_alert(os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), f"❌ CLOSED {pos.symbol} SHORT - SL HIT!")
                            
                            # 3. Check for Breakeven (1:1 RR)
                            elif not pos.at_breakeven and current_price <= (pos.entry_price - risk_distance):
                                pos.stop_loss = pos.entry_price
                                pos.at_breakeven = True
                                save_account(user, acct)
                                send_telegram_alert(os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID"), f"🛡️ {pos.symbol} SHORT: SL moved to Breakeven (1:1 Hit)")
                                
        except Exception:
            log.exception("Monitor failed for %s", user)
def scan_once() -> dict:
    state = load_state()
    state["status"] = "running"
    state["cycle_count"] = state.get("cycle_count", 0) + 1
    state["last_scan_utc"] = _utc_now_str()
    
    signals = state.get("signals", [])
    scanned = []
    warnings = []
    price_bars = {}
    traders = discover_traders()

    # --- BATCH FETCH ALL DATA AT ONCE ---
    from data_loader import fetch_all_timeframes_batch
    try:
        batch_frames = fetch_all_timeframes_batch()
    except Exception as e:
        log.error(f"Batch fetch completely failed: {e}")
        batch_frames = {}
    # ------------------------------------

    for name, symbol in WATCHLIST:
        try:
            log.info("[%s] processing...", symbol)
            # Use the pre-fetched frames
            frames = batch_frames.get(symbol, {})
            
            missing = [tf for tf, df in frames.items() if df.empty]
            
            if missing:
                warnings.append(f"{name}: missing {', '.join(missing)}")
                continue
                
            price_bars[symbol] = frames["15M"] # 15M for monitoring
            analysis = analyze_market(symbol, frames)
            scanned.append(f"{symbol} @ {frames['15M'].index[-1]} | {analysis.reason}")
            
            if analysis.signal:
                status = auto_execute(analysis.signal, traders, state)
                signals.append({
                    "symbol": symbol, "direction": analysis.signal.direction,
                    "entry": analysis.signal.entry, "sl": analysis.signal.stop_loss,
                    "tp": analysis.signal.take_profit, "reason": analysis.signal.reason,
                    "time": analysis.signal.bar_time, "status": status
                })
                log.info("[%s] SIGNAL %s | %s", symbol, analysis.signal.direction, status)
            else:
                if analysis.reason not in ("outside session", "1H neutral", "no 15M setup (sweep/BOS/OB/Mitigation)"):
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

def run_forever() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    log.info("DESTINY SCALP WORKER STARTING")
    while True:
        try:
            state = scan_once()
            log.info("Cycle %d done | %d signals | %d warnings", state["cycle_count"], len(state["signals"]), len(state["warnings"]))
        except Exception:
            log.exception("Cycle crashed")
        time.sleep(POLL_INTERVAL_SEC)

if __name__ == "__main__":
    run_forever()
