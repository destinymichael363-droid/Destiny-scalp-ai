from __future__ import annotations

import os

# ============================================================
# APP SETTINGS
# ============================================================
APP_NAME = "DESTINY SCALP"
DATA_SOURCE_NAME = "Binance/Yahoo (Free)"
GOLD_SYMBOL = "XAUUSD"

# The list of markets the AI scans. Format: ("Name", "Symbol")
WATCHLIST = [
    ("Gold", "XAUUSD"),
    ("Bitcoin", "BTCUSD"),
    ("Ethereum", "ETHUSD"),
]

# ============================================================
# STRATEGY SETTINGS
# ============================================================
DEFAULT_RISK_PCT = 1.0  # Risk 1% of account per trade
RR_TARGET = 2.0         # Take Profit is 2x the Stop Loss size
SL_ATR_BUFFER = 0.5     # Stop loss buffer (0.5 ATR)

USE_SESSION_FILTER = True
SESSION_START_UTC = 7   # 7:00 AM UTC
SESSION_END_UTC = 16    # 4:00 PM UTC

MAX_SIGNALS = 50        # How many signals to keep in memory
POLL_INTERVAL_SEC = 60  # How often the worker scans (in seconds)

# ============================================================
# DATABASE (SUPABASE)
# ============================================================
SUPABASE_STATE_TABLE = "state"

# ============================================================
# DATA LOADER SETTINGS
# ============================================================
OHLCV = ["Open", "High", "Low", "Close", "Volume"]

TF_MINUTES = {
    "4H": 240,
    "1H": 60,
    "15M": 15,
    "5M": 5
}

INTERVAL_MAP = {
    "4H": {"interval": "4h"},
    "1H": {"interval": "1h"},
    "15M": {"interval": "15min"},
    "5M": {"interval": "5min"}
}
