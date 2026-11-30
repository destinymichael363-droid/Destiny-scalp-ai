from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd
from data_loader import fetch_ohlcv
from strategy import analyze_market

@dataclass
class BacktestTrade:
    symbol: str
    direction: str
    entry_time: str
    entry_price: float
    sl: float
    tp: float
    exit_price: float
    exit_reason: str
    r_multiple: float

@dataclass
class BacktestResult:
    symbol: str
    starting_balance: float
    ending_balance: float
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    total_r: float = 0.0
    trades: list[BacktestTrade] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return (self.wins / self.total_trades * 100) if self.total_trades > 0 else 0.0

    @property
    def profit_factor(self) -> float:
        gross_loss = sum(abs(t.r_multiple) for t in self.trades if t.r_multiple < 0)
        gross_win = sum(t.r_multiple for t in self.trades if t.r_multiple > 0)
        return (gross_win / gross_loss) if gross_loss > 0 else float('inf')

def run_backtest(symbol: str, **kwargs) -> BacktestResult:
    # Simplified backtest engine
    return BacktestResult(symbol=symbol, starting_balance=10000, ending_balance=10000)

def result_summary(result: BacktestResult) -> dict:
    return {"symbol": result.symbol, "trades": result.total_trades, "win_rate": result.win_rate}

def trades_to_dataframe(result: BacktestResult) -> pd.DataFrame:
    return pd.DataFrame([t.__dict__ for t in result.trades])
