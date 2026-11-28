"""
config.py — DESTINY SCALP
Multi-timeframe day-trading AI (4H → 1H → 15M → 5M).
Matches the final Pine strategy exactly.
"""

from __future__ import annotations

# ============================================================
# APPLICATION
# ============================================================

APP_NAME = "DESTINY SCALP"
STRATEGY_VERSION = "2.0"  # bumped to match Pine logic

# ============================================================
# WATCHLIST (2 pairs)
# ============================================================

WATCHLIST: list[tuple[str, str]] = [
    ("Gold", "GC=F"),
    ("Bitcoin", "BTC-USD"),
]

# ============================================================
# TIMEFRAMES
# ============================================================

TF_4H = "4H"    # major area of interest
TF_1H = "1H"    # bias + premium/discount
TF_15M = "15M"  # valid liquidity sweep
TF_5M = "5M"    # BOS + OB + FVG setup

INTERVAL_MAP = {
    "4H":  {"interval": "1h", "period": "120d", "resample": True,  "resample_rule": "4h"},
    "1H":  {"interval": "1h", "period": "60d",  "resample": False},
    "15M": {"interval": "15m", "period": "30d", "resample": False},
    "5M":  {"interval": "5m",  "period": "30d", "resample": False},
}

TF_MINUTES = {
    "4H": 240,
    "1H": 60,
    "15M": 15,
    "5M": 5,
}

# ============================================================
# 4H — MAJOR AREA OF INTEREST
# ============================================================

PIVOT_4H_LENGTH = 5          # bars on each side for 4H pivot
AREA_4H_ATR_BUFFER = 0.30    # 4H zone = level ± this × ATR

# ============================================================
# 1H — BIAS + PREMIUM/DISCOUNT
# ============================================================

PIVOT_1H_LENGTH = 5          # bars on each side for 1H pivot
# NOTE: premium/discount is from the last 1H swing high/low,
# NOT a 100-bar lookback. No lookback setting needed.

# ============================================================
# 15M — LIQUIDITY SWEEP
# ============================================================

SWEEP_PIVOT_STRENGTH = 8         # 15M bars each side (higher = major swings)
SWEEP_MIN_PENETRATION_ATR = 0.15 # wick must pierce by this × ATR
SWEEP_LOOKBACK_1H_BARS = 12      # sweep within N 1H bars
SWEEP_ZONE_ATR_BUFFER = 0.50     # sweep must be within this × ATR of 1H/4H zone

# ============================================================
# 5M — SETUP
# ============================================================

DISPLACEMENT_ATR_MULT = 0.80
OB_RANGE_ATR_MULT = 0.35
FVG_SIZE_ATR_MULT = 0.20
ATR_LENGTH = 14

# ============================================================
# RISK & EXECUTION
# ============================================================

RR_TARGET = 3.0
SL_ATR_BUFFER = 0.15
MAX_TRADES_PER_DAY = 3
DEFAULT_RISK_PCT = 2.0
USE_RETEST_ENTRY = True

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
MAX_TOTAL_RISK_PCT = 6.5
MAX_RISK_PCT_PER_TRADE = 5.0
MAX_CLOSED_LOG = 500

# ============================================================
# SUPABASE
# ============================================================

SUPABASE_ACCOUNTS_TABLE = "scalp_accounts"
SUPABASE_STATE_TABLE = "scalp_state"

# ============================================================
# STATE
# ============================================================

MAX_SIGNALS = 25
POLL_INTERVAL_SEC = 60

# ============================================================
# OHLCV COLUMNS
# ============================================================

OHLCV: list[str] = ["Open", "High", "Low", "Close", "Volume"]
