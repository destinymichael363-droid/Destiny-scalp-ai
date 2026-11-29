"""
worker.py — DESTINY SCALP

Railway background worker.

Every cycle:
    1. Fetch XAU/USD + BTC/USD (or WATCHLIST symbols)
    2. Fetch 4H / 1H / 15M / 5M
    3. Run the MTF strategy
    4. Reject duplicate signals
    5. Enforce daily trade limit
    6. Auto-open valid signals
    7. Monitor TP/SL
    8. Save local + Supabase state

Run:
    python worker.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from broker import (
    account_lock,
    can_open_new_position,
    load_account,
    save_account,
)
from config import (
    DEFAULT_RISK_PCT,
    MAX_RISK_PCT_PER_TRADE,
    MAX_SIGNALS,
    MAX_TRADES_PER_DAY,
    POLL_INTERVAL_SEC,
    SUPABASE_STATE_TABLE,
    WATCHLIST,
)
from data_loader import fetch_all_timeframes
from strategy import analyze_market

log = logging.getLogger("worker")

STATE_PATH = Path("data/scalp_state.json")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_str() -> str:
    return utc_now().strftime("%Y-%m-%d %H:%M:%S UTC")


def _utc_date() -> str:
    return utc_now().strftime("%Y-%m-%d")


def _supabase_config() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    service = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    secret = os.getenv("SUPABASE_SECRET_KEY", "").strip()
    generic = os.getenv("SUPABASE_KEY", "").strip()
    anon = os.getenv("SUPABASE_ANON_KEY", "").strip()
    return url, (service or secret or generic or anon)


def _supabase_save_state(state: dict) -> None:
    url, key = _supabase_config()
    if not url or not key:
        return

    body = json.dumps(
        [{"id": "default", "payload": state}],
        default=str,
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{url}/rest/v1/{SUPABASE_STATE_TABLE}?on_conflict=id",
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
        with urllib.request.urlopen(request, timeout=8):
            pass
    except Exception as exc:
        log.warning("Supabase state save failed: %s", exc)


def _default_state() -> dict:
    return {
        "status": "starting",
        "last_scan_utc": "never",
        "cycle_count": 0,
        "signals": [],
        "scanned": [],
        "warnings": [],
        "processed_signals": [],
        "daily_trade_counts": {},
        "user_signal_history": {},
        "last_successful_scan_utc": "never",
        "worker_started_utc": _utc_now_str(),
    }


def load_state() -> dict:
    if not STATE_PATH.exists():
        return _default_state()

    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _default_state()

        defaults = _default_state()
        for key, value in defaults.items():
            data.setdefault(key, value)
        return data
    except Exception:
        log.exception("Could not read worker state; falling back to default in memory")
        return _default_state()


def save_state(state: dict) -> None:
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(state, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(tmp, STATE_PATH)
    except Exception:
        log.exception("Failed to save local worker state")

    _supabase_save_state(state)


def _append_processed_signal(state: dict, fingerprint: str, limit: int = 1000) -> None:
    existing = list(state.get("processed_signals") or [])
    if fingerprint not in existing:
        existing.append(fingerprint)
    state["processed_signals"] = existing[-limit:]


def discover_traders() -> list[str]:
    users: set[str] = set()

    env_users = os.getenv("AUTO_EXEC_USERS", "").strip()
    if env_users:
        for username in env_users.split(","):
            username = username.strip()
            if username:
                users.add(username)

    single_user = os.getenv("AUTO_EXEC_USER", "").strip()
    if single_user:
        users.add(single_user)

    try:
        from broker import VA_DIR

        if VA_DIR.exists():
            for account_file in VA_DIR.glob("*.json"):
                if account_file.stem:
                    users.add(account_file.stem)
    except Exception:
        log.exception("Could not discover local virtual accounts")

    return sorted(users)


def signal_fingerprint(signal) -> str:
    raw = "|".join(
        [
            str(signal.symbol),
            str(signal.direction),
            str(signal.bar_time),
            f"{float(signal.entry):.8f}",
            f"{float(signal.stop_loss):.8f}",
            f"{float(signal.take_profit):.8f}",
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _clean_daily_trade_counts(state: dict) -> None:
    today = _utc_date()
    counts = state.setdefault("daily_trade_counts", {})
    if not isinstance(counts, dict):
        state["daily_trade_counts"] = {}
        return

    for day_key in list(counts.keys()):
        if day_key != today:
            del counts[day_key]


def trades_opened_today(state: dict, username: str) -> int:
    today = _utc_date()
    counts = state.setdefault("daily_trade_counts", {})
    day_counts = counts.setdefault(today, {})
    return int(day_counts.get(username, 0))


def increment_daily_trade_count(state: dict, username: str) -> None:
    today = _utc_date()
    counts = state.setdefault("daily_trade_counts", {})
    day_counts = counts.setdefault(today, {})
    day_counts[username] = int(day_counts.get(username, 0)) + 1


def user_has_signal(state: dict, username: str, fingerprint: str) -> bool:
    history = state.setdefault("user_signal_history", {})
    return fingerprint in history.get(username, [])


def record_user_signal(state: dict, username: str, fingerprint: str) -> None:
    history = state.setdefault("user_signal_history", {})
    user_history = list(history.setdefault(username, []))
    if fingerprint not in user_history:
        user_history.append(fingerprint)
    history[username] = user_history[-500:]


def auto_execute_signal(
    signal,
    traders: list[str],
    risk_pct: float,
    state: dict,
) -> str:
    if not traders:
        return "no_trader"

    risk_pct = max(
        0.0,
        min(float(risk_pct), float(MAX_RISK_PCT_PER_TRADE)),
    )

    fingerprint = signal_fingerprint(signal)
    executed: list[str] = []
    blocked: list[str] = []

    entry = float(signal.entry)
    stop_loss = float(signal.stop_loss)
    take_profit = float(signal.take_profit)

    for username in traders:
        try:
            if user_has_signal(state, username, fingerprint):
                blocked.append(f"{username}:duplicate")
                continue

            today_count = trades_opened_today(state, username)
            if today_count >= MAX_TRADES_PER_DAY:
                blocked.append(f"{username}:daily_limit")
                continue

            with account_lock(username):
                acct = load_account(username)

                risk_usd = acct.balance * (risk_pct / 100.0)
                allowed, why = can_open_new_position(
                    acct,
                    signal.symbol,
                    signal.direction,
                    risk_usd,
                )

                if not allowed:
                    blocked.append(f"{username}:{why}")
                    continue

                opened, message = acct.open_position(
                    symbol=signal.symbol,
                    side=signal.direction,
                    entry_price=entry,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    risk_pct=risk_pct,
                    reason=signal.reason,
                )

                if not opened:
                    blocked.append(f"{username}:{message}")
                    continue

                save_account(username, acct)
                increment_daily_trade_count(state, username)
                record_user_signal(state, username, fingerprint)
                executed.append(username)

                log.info(
                    "[%s] OPENED %s %s entry=%.5f sl=%.5f tp=%.5f",
                    username,
                    signal.symbol,
                    signal.direction,
                    entry,
                    stop_loss,
                    take_profit,
                )

        except Exception:
            log.exception("Auto-execution failed for %s", username)
            blocked.append(f"{username}:execution_error")

    if executed:
        return f"executed ({', '.join(executed)})"

    if blocked:
        return f"blocked ({', '.join(blocked[:5])})"

    return "no_fill"


def monitor_positions(
    traders: list[str],
    price_bars: dict[str, pd.DataFrame],
) -> int:
    total_closed = 0

    if not traders or not price_bars:
        return 0

    for username in traders:
        try:
            with account_lock(username):
                acct = load_account(username)
                if not acct.positions:
                    continue

                messages = acct.evaluate_tp_sl(price_bars, close_based=True)
                if not messages:
                    continue

                save_account(username, acct)
                total_closed += len(messages)

                for message in messages:
                    log.info("[%s] %s", username, message)

        except Exception:
            log.exception("TP/SL monitoring failed for %s", username)

    return total_closed


def _analysis_summary(
    symbol: str,
    frames: dict[str, pd.DataFrame],
    analysis,
) -> str:
    latest_time = (
        frames["5M"].index[-1]
        if "5M" in frames and frames["5M"] is not None and not frames["5M"].empty
        else "unknown"
    )

    return (
        f"{symbol} @ {latest_time}"
        f" | bias={analysis.bias_1h:+d}"
        f" | sweeps={len(analysis.valid_sweeps)}"
        f" | setup={analysis.setup_5m is not None}"
        f" | signal={analysis.signal is not None}"
    )


def scan_once(
    *,
    risk_pct: float = DEFAULT_RISK_PCT,
    force: bool = False,
) -> dict:
    state = load_state()
    _clean_daily_trade_counts(state)

    state["status"] = "running"
    state["last_scan_utc"] = _utc_now_str()
    state["cycle_count"] = int(state.get("cycle_count", 0)) + 1

    signals = list(state.get("signals") or [])
    scanned: list[str] = []
    warnings: list[str] = []
    price_bars: dict[str, pd.DataFrame] = {}

    traders = discover_traders()
    processed_set = set(state.get("processed_signals") or [])

    log.info("Scan cycle %d | traders=%d", state["cycle_count"], len(traders))

    for display_name, symbol in WATCHLIST:
        try:
            log.info("[%s] fetching market data", symbol)
            frames = fetch_all_timeframes(symbol, closed_only=True)

            missing = [
                timeframe
                for timeframe, dataframe in frames.items()
                if dataframe is None or dataframe.empty
            ]

            if missing:
                warning = f"{display_name}: missing {', '.join(missing)}"
                warnings.append(warning)
                log.warning(warning)
                continue

            if "5M" in frames and frames["5M"] is not None and not frames["5M"].empty:
                price_bars[symbol] = frames["5M"]

            analysis = analyze_market(symbol, frames)
            summary = _analysis_summary(symbol, frames, analysis)
            scanned.append(summary)
            log.info("[%s] %s", symbol, summary)

            if analysis.signal is None:
                reason = str(analysis.reason or "").strip()
                if reason and reason not in {"outside session", "1H bias neutral"}:
                    warnings.append(f"{display_name}: {reason}")
                continue

            signal = analysis.signal
            fingerprint = signal_fingerprint(signal)

            if fingerprint in processed_set and not force:
                log.info("[%s] duplicate signal skipped", symbol)
                continue

            execution_status = auto_execute_signal(
                signal,
                traders,
                risk_pct,
                state,
            )

            processed_set.add(fingerprint)
            _append_processed_signal(state, fingerprint)

            signals.append(
                {
                    "fingerprint": fingerprint,
                    "symbol": signal.symbol,
                    "direction": signal.direction,
                    "entry": float(signal.entry),
                    "sl": float(signal.stop_loss),
                    "tp": float(signal.take_profit),
                    "rr": float(signal.rr_ratio),
                    "reason": signal.reason,
                    "bar_time": signal.bar_time,
                    "logged_utc": _utc_now_str(),
                    "execution_status": execution_status,
                    "htf_bias": signal.htf_bias,
                    "location": signal.location,
                    "sweep": signal.sweep,
                }
            )

            log.info("[%s] signal %s | %s", symbol, signal.direction, execution_status)

        except Exception as exc:
            log.exception("Scan failed for %s", symbol)
            warnings.append(f"{display_name}: scan error: {exc}")

    try:
        closed = monitor_positions(traders, price_bars)
        if closed:
            log.info("TP/SL monitor closed %d position(s)", closed)
    except Exception:
        log.exception("TP/SL monitor failed")
        warnings.append("TP/SL monitor error")

    state["status"] = "running"
    state["scanned"] = scanned
    state["warnings"] = warnings
    state["signals"] = signals[-MAX_SIGNALS:]
    state["last_successful_scan_utc"] = _utc_now_str()

    save_state(state)
    return state


def run_forever() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    log.info("=" * 70)
    log.info("DESTINY SCALP WORKER STARTING")
    log.info("Poll interval: %ds", POLL_INTERVAL_SEC)
    log.info("Max trades/day: %d", MAX_TRADES_PER_DAY)
    log.info("Max risk/trade: %.2f%%", MAX_RISK_PCT_PER_TRADE)
    log.info("=" * 70)

    while True:
        cycle_started = time.monotonic()

        try:
            state = scan_once()
            elapsed = time.monotonic() - cycle_started
            log.info(
                "Cycle %d complete | signals=%d | warnings=%d | elapsed=%.2fs",
                state["cycle_count"],
                len(state["signals"]),
                len(state["warnings"]),
                elapsed,
            )
        except KeyboardInterrupt:
            log.info("DESTINY SCALP worker stopped.")
            break
        except Exception:
            log.exception("Entire scan cycle crashed")

        elapsed = time.monotonic() - cycle_started
        sleep_for = max(1.0, float(POLL_INTERVAL_SEC) - elapsed)
        time.sleep(sleep_for)


if __name__ == "__main__":
    run_forever()
