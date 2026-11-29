"""
config.py — DESTINY SCALP
Multi-timeframe day-trading AI (4H -> 1H -> 15M -> 5M).

Market data:
    XAU/USD — Gold Spot via Twelve Data
    BTC/USD — Bitcoin via Twelve Data

Set TWELVE_DATA_API_KEY in Railway environment variables.
"""

from __future__ import annotations

APP_NAME = "DESTINY SCALP"
STRATEGY_VERSION = "2.1"

MARKET_DATA_PROVIDER = "twelvedata"
TWELVE_DATA_BASE_URL = "https://api.twelvedata.com"
TWELVE_DATA_API_KEY_ENV = "TWELVE_DATA_API_KEY"

WATCHLIST: list[tuple[str, str]] = [
    ("Gold", "XAU/USD"),
    ("Bitcoin", "BTC/USD"),
]

TF_4H = "4H"
TF_1H = "1H"
TF_15M = "15M"
TF_5M = "5M"

INTERVAL_MAP = {
    "4H": {"interval": "4h", "period": None, "resample": False},
    "1H": {"interval": "1h", "period": None, "resample": False},
    "15M": {"interval": "15min", "period": None, "resample": False},
    "5M": {"interval": "5min", "period": None, "resample": False},
}

TF_MINUTES = {
    "4H": 240,
    "1H": 60,
    "15M": 15,
    "5M": 5,
}

DATA_OUTPUTSIZE = {
    "4H": 1000,
    "1H": 2000,
    "15M": 3000,
    "5M": 5000,
}

PIVOT_4H_LENGTH = 5
AREA_4H_ATR_BUFFER = 0.30

PIVOT_1H_LENGTH = 5

SWEEP_PIVOT_STRENGTH = 8
SWEEP_MIN_PENETRATION_ATR = 0.15
SWEEP_LOOKBACK_1H_BARS = 12
SWEEP_ZONE_ATR_BUFFER = 0.50

ATR_LENGTH = 14
DISPLACEMENT_ATR_MULT = 0.80
OB_RANGE_ATR_MULT = 0.35
FVG_SIZE_ATR_MULT = 0.20

USE_ZONE_INVALIDATION = True
INVALIDATION_ON_CLOSE = True

USE_RETEST_ENTRY = True

RR_TARGET = 3.0
SL_ATR_BUFFER = 0.15
MAX_TRADES_PER_DAY = 3
DEFAULT_RISK_PCT = 2.0
MAX_RISK_PCT_PER_TRADE = 5.0
MAX_TOTAL_RISK_PCT = 6.5

USE_SESSION_FILTER = True
SESSION_START_UTC = 7
SESSION_END_UTC = 16

DEFAULT_BALANCE = 10_000.0
MAX_LEVERAGE = 20.0
MARGIN_RATE = 0.05
MAX_AUTO_OPEN_POSITIONS = 3
MAX_CLOSED_LOG = 500

SUPABASE_ACCOUNTS_TABLE = "scalp_accounts"
SUPABASE_STATE_TABLE = "scalp_state"

MAX_SIGNALS = 25
POLL_INTERVAL_SEC = 60

OHLCV: list[str] = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

DATA_SOURCE_NAME = "Twelve Data"
GOLD_SYMBOL = "XAU/USD"
BITCOIN_SYMBOL = "BTC/USD"

REQUIRE_ALL_TIMEFRAMES = True
CLOSED_CANDLES_ONLY = True
