from __future__ import annotations

import os

# ============================================================
# APP SETTINGS
# ============================================================
APP_NAME = "DESTINY SCALP"
DATA_SOURCE_NAME = "Binance/Yahoo (Free)"
GOLD_SYMBOL = "XAUUSD"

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

# THESE WERE MISSING AND ARE REQUIRED BY STRATEGY.PY:
ATR_LENGTH = 14
PIVOT_1H_LENGTH = 5
PIVOT_4H_LENGTH = 8
OB_RANGE_ATR_MULT = 0.35
DISPLACEMENT_ATR_MULT = 0.80
FVG_SIZE_ATR_MULT = 0.20
AREA_4H_ATR_BUFFER = 0.5
SWEEP_LOOKBACK_1H_BARS = 10
SWEEP_MIN_PENETRATION_ATR = 0.1
SWEEP_PIVOT_STRENGTH = 3
SWEEP_ZONE_ATR_BUFFER = 0.2
USE_RETEST_ENTRY = True
USE_ZONE_INVALIDATION = True

USE_SESSION_FILTER = True
SESSION_START_UTC = 7   # 7:00 AM UTC
SESSION_END_UTC = 16    # 4:00 PM UTC

MAX_SIGNALS = 50        
POLL_INTERVAL_SEC = 60  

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
