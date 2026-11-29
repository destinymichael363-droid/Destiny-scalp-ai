"""
config.py — DESTINY SCALP
Multi-timeframe day-trading AI (4H → 1H → 15M → 5M).

Market data:
    XAU/USD — Gold Spot via Twelve Data
    BTC/USD — Bitcoin via Twelve Data

Set TWELVE_DATA_API_KEY in Railway environment variables.
"""

from __future__ import annotations


# ============================================================
# APPLICATION
# ============================================================

APP_NAME = "DESTINY SCALP"
STRATEGY_VERSION = "2.1"


# ============================================================
# MARKET DATA PROVIDER
# ============================================================

# Twelve Data gives us actual XAU/USD spot data instead of
# Yahoo's GC=F gold futures proxy.

MARKET_DATA_PROVIDER = "twelvedata"

TWELVE_DATA_BASE_URL = "https://api.twelvedata.com"

# Railway Environment Variable:
# TWELVE_DATA_API_KEY=your_key_here
TWELVE_DATA_API_KEY_ENV = "TWELVE_DATA_API_KEY"


# ============================================================
# WATCHLIST
# ============================================================

WATCHLIST: list[tuple[str, str]] = [
    ("Gold", "XAU/USD"),
    ("Bitcoin", "BTC/USD"),
]


# ============================================================
# TIMEFRAMES
# ============================================================

TF_4H = "4H"
TF_1H = "1H"
TF_15M = "15M"
TF_5M = "5M"


INTERVAL_MAP = {
    "4H": {
        "interval": "4h",
        "period": None,
        "resample": False,
    },

    "1H": {
        "interval": "1h",
        "period": None,
        "resample": False,
    },

    "15M": {
        "interval": "15min",
        "period": None,
        "resample": False,
    },

    "5M": {
        "interval": "5min",
        "period": None,
        "resample": False,
    },
}


TF_MINUTES = {
    "4H": 240,
    "1H": 60,
    "15M": 15,
    "5M": 5,
}


# ============================================================
# HISTORICAL DATA
# ============================================================

# Maximum records requested from Twelve Data per request.
# The API supports up to 5000 records per request.

DATA_OUTPUTSIZE = {
    "4H": 1000,
    "1H": 2000,
    "15M": 3000,
    "5M": 5000,
}


# ============================================================
# 4H — MAJOR AREA OF INTEREST
# ============================================================

PIVOT_4H_LENGTH = 5

# 4H zone = pivot level ± ATR × buffer
AREA_4H_ATR_BUFFER = 0.30


# ============================================================
# 1H — MARKET BIAS
# ============================================================

PIVOT_1H_LENGTH = 5


# ============================================================
# 1H — PREMIUM / DISCOUNT
# ============================================================

# Premium/discount is calculated from the latest confirmed
# 1H swing high and swing low.

# No arbitrary 100-bar lookback.


# ============================================================
# 15M — VALID LIQUIDITY SWEEP
# ============================================================

SWEEP_PIVOT_STRENGTH = 8

# Minimum wick penetration beyond liquidity level.
SWEEP_MIN_PENETRATION_ATR = 0.15

# Sweep must occur within this many 1H bars.
SWEEP_LOOKBACK_1H_BARS = 12

# Sweep must occur around an important area.
SWEEP_ZONE_ATR_BUFFER = 0.50


# ============================================================
# 5M — BOS / DISPLACEMENT / OB / FVG
# ============================================================

ATR_LENGTH = 14

DISPLACEMENT_ATR_MULT = 0.80

OB_RANGE_ATR_MULT = 0.35

FVG_SIZE_ATR_MULT = 0.20


# ============================================================
# 5M ZONE LIFECYCLE
# ============================================================

# A valid OB/FVG remains active until a CLOSED 5M candle
# closes through the invalidation boundary.

USE_ZONE_INVALIDATION = True

# Require candle CLOSE, not wick, to invalidate.
INVALIDATION_ON_CLOSE = True


# ============================================================
# ENTRY
# ============================================================

USE_RETEST_ENTRY = True

# Long setup:
#     SSL sweep
#     bullish 5M BOS
#     bullish OB/FVG
#     price in discount
#
# Short setup:
#     BSL sweep
#     bearish 5M BOS
#     bearish OB/FVG
#     price in premium.


# ============================================================
# RISK MANAGEMENT
# ============================================================

RR_TARGET = 3.0

SL_ATR_BUFFER = 0.15

MAX_TRADES_PER_DAY = 3

DEFAULT_RISK_PCT = 2.0

MAX_RISK_PCT_PER_TRADE = 5.0

MAX_TOTAL_RISK_PCT = 6.5


# ============================================================
# SESSION FILTER
# ============================================================

USE_SESSION_FILTER = True

SESSION_START_UTC = 7
SESSION_END_UTC = 16


# ============================================================
# VIRTUAL ACCOUNT
# ============================================================

DEFAULT_BALANCE = 10_000.0

MAX_LEVERAGE = 20.0

MARGIN_RATE = 0.05

MAX_AUTO_OPEN_POSITIONS = 3

MAX_CLOSED_LOG = 500


# ============================================================
# SUPABASE
# ============================================================

SUPABASE_ACCOUNTS_TABLE = "scalp_accounts"

SUPABASE_STATE_TABLE = "scalp_state"


# ============================================================
# WORKER / SCANNING
# ============================================================

MAX_SIGNALS = 25

# Worker checks the market every 60 seconds.
POLL_INTERVAL_SEC = 60


# ============================================================
# OHLCV
# ============================================================

OHLCV: list[str] = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]


# ============================================================
# DISPLAY / IDENTIFICATION
# ============================================================

DATA_SOURCE_NAME = "Twelve Data"

GOLD_SYMBOL = "XAU/USD"

BITCOIN_SYMBOL = "BTC/USD"


# ============================================================
# SAFETY / DATA QUALITY
# ============================================================

# Never trade if one of the required timeframes is empty.

REQUIRE_ALL_TIMEFRAMES = True

# Only use completed candles for strategy decisions.
CLOSED_CANDLES_ONLY = True
