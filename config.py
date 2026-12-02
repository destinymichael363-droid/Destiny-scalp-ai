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
DEFAULT_RISK_PCT = 1.0  
RR_TARGET = 2.0         
SL_ATR_BUFFER = 0.5     
ATR_LENGTH = 14   

USE_SESSION_FILTER = True
SESSION_START_UTC = 7   
SESSION_END_UTC = 16    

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
    "5M": 5,
    "1M": 1
}

INTERVAL_MAP = {
    "4H": {"interval": "4h"},
    "1H": {"interval": "1h"},
    "15M": {"interval": "15min"},
    "5M": {"interval": "5min"}
    "1M": ("interval": "1min")
}
