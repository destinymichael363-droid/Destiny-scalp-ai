"""
config.py — DESTINY SCALP
Multi-timeframe day-trading AI (1H → 15M → 5M).
"""

from __future__ import annotations

# ============================================================
# APPLICATION
# ============================================================

APP_NAME = "DESTINY SCALP"
STRATEGY_VERSION = "1.0"

# ============================================================
# WATCHLIST (2 pairs — Gold + BTC)
# ============================================================
# (display_name, yfinance_ticker)

WATCHLIST: list[tuple[str, str]] = [
    ("Gold", "GC=F"),
    ("Bitcoin", "BTC-USD"),
]

# ============================================================
# TIMEFRAMES
# ============================================================

BIAS_TF = "1H"       # higher timeframe: direction
SWEEP_TF = "15M"     # mid timeframe: liquidity sweep
SETUP_TF = "5M"      # entry timeframe: BOS + OB + FVG

# yfinance mapping
INTERVAL_MAP = {
    "1H":  {"interval": "1h",  "period": "60d",  "resample": False},
    "15M": {"interval": "15m", "period": "30d",  "resample": False},
    "5M":  {"interval": "5m",  "period": "30d",  "resample": False},
}

# Bar length in minutes (used for forming-bar detection)
TF_MINUTES = {
    "1H": 60,
    "15M": 15,
    "5M": 5,
}

# ============================================================
# STRATEGY PARAMETERS
# ============================================================

# 1H bias detection
PIVOT_LENGTH = 5                 # bars on each side for a confirmed pivot
PREMIUM_DISCOUNT_LOOKBACK = 100  # 1H bars for range calc

# 15M liquidity sweep
SWEEP_PIVOT_STRENGTH = 8         # 15M bars each side (higher = only major swings)
SWEEP_MIN_PENETRATION_ATR = 0.15 # wick must pierce by this × ATR
SWEEP_LOOKBACK_1H_BARS = 12      # sweep must be within N 1H bars of setup

# 5M setup
DISPLACEMENT_ATR_MULT = 0.80     # body must be ≥ this × ATR
OB_RANGE_ATR_MULT = 0.35         # OB candle range ≥ this × ATR
FVG_SIZE_ATR_MULT = 0.20         # FVG gap ≥ this × ATR
ATR_LENGTH = 14

# ============================================================
# RISK & EXECUTION
# ============================================================

RR_TARGET = 3.0                  # 1:3 risk-reward
SL_ATR_BUFFER = 0.15             # SL = OB edge - this × ATR
MAX_TRADES_PER_DAY = 3
DEFAULT_RISK_PCT = 2.0           # % of balance per trade
USE_RETEST_ENTRY = True          # limit order at OB 50%, not chase

# ============================================================
# SESSION FILTER (London + NY overlap)
# ============================================================

USE_SESSION_FILTER = True
SESSION_START_UTC = 7            # 07:00 UTC = 08:00 Lagos
SESSION_END_UTC = 16             # 16:00 UTC = 17:00 Lagos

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
# SUPABASE (same project as old AI, different tables)
# ============================================================

SUPABASE_ACCOUNTS_TABLE = "scalp_accounts"
SUPABASE_STATE_TABLE = "scalp_state"

# ============================================================
# STATE
# ============================================================

MAX_SIGNALS = 25
POLL_INTERVAL_SEC = 60           # scan every minute; worker checks 5M closes

# ============================================================
# OHLCV COLUMNS
# ============================================================

OHLCV: list[str] = ["Open", "High", "Low", "Close", "Volume"]
