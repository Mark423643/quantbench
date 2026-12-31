"""Typed domain models for QuantBench simulations and validation reports."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class AssetSpec:
    """Contract and margin specification for a single tradable instrument."""

    symbol: str
    multiplier: float = 1.0
    lot_size: int = 1
    margin_rate: float = 0.20
    half_spread_bps: float = 2.0
    allow_short: bool = True

    def __post_init__(self) -> None:
        if self.multiplier <= 0:
            raise ValueError(f"{self.symbol}: multiplier must be > 0")
        if self.lot_size < 1:
            raise ValueError(f"{self.symbol}: lot_size must be >= 1")
        if not (0.0 < self.margin_rate <= 1.0):
            raise ValueError(f"{self.symbol}: margin_rate must be in (0, 1]")
        if self.half_spread_bps < 0:
            raise ValueError(f"{self.symbol}: half_spread_bps must be >= 0")


@dataclass(frozen=True, slots=True)
class CostModel:
    """Transaction cost, slippage, and cash-deficit financing parameters."""

    commission_bps: float = 3.0
    fixed_fee_per_order: float = 0.0
    min_fee_per_order: float = 0.0
    impact_bps_per_unit_turnover: float = 1.0
    collateral_yield_annual: float = 0.0
    borrow_rate_annual: float = 0.18
    rebalance_deadband_pct: float = 0.0

    def __post_init__(self) -> None:
        if self.commission_bps < 0 or self.fixed_fee_per_order < 0 or self.min_fee_per_order < 0:
            raise ValueError("Fee parameters must be non-negative")
        if self.impact_bps_per_unit_turnover < 0:
            raise ValueError("impact_bps_per_unit_turnover must be >= 0")
        if not (0.0 <= self.rebalance_deadband_pct < 1.0):
            raise ValueError("rebalance_deadband_pct must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Simulation configuration enforcing integer lots, lag, and margin limits."""

    initial_capital: float = 100_000.0
    max_margin_pct: float = 0.50
    max_gross_leverage: float = 3.0
    execution_lag: int = 1
    annualization_days: int = 252
    risk_free_annual: float = 0.0
    costs: CostModel = field(default_factory=CostModel)

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be > 0")
        if not (0.0 < self.max_margin_pct <= 1.0):
            raise ValueError("max_margin_pct must be in (0, 1]")
        if self.max_gross_leverage <= 0:
            raise ValueError("max_gross_leverage must be > 0")
        if self.execution_lag < 0:
            raise ValueError("execution_lag must be >= 0")


@dataclass(frozen=True, slots=True)
class TradeRecord:
    """Single executed fill with explicit fee and slippage decomposition."""

    date: pd.Timestamp
    symbol: str
    delta_qty: int
    new_qty: int
    ref_price: float
    exec_price: float
    notional: float
    fee: float
    slippage_cost: float


@dataclass(frozen=True, slots=True)
class BacktestMetrics:
    """Standard institutional risk-adjusted performance metrics."""

    start_date: str
    end_date: str
    trading_days: int
    initial_capital: float
    final_equity: float
    total_return_pct: float
    cagr_pct: float
    annual_vol_pct: float
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown_pct: float
    max_dd_duration_days: int
    ulcer_index: float
    var_95_daily_pct: float
    cvar_95_daily_pct: float
    win_rate_daily_pct: float
    profit_factor: float
    annual_turnover: float
    trades_count: int
    total_fees: float
    total_slippage: float
    total_collateral_yield: float
    total_borrow_cost: float
    avg_margin_pct: float
    peak_margin_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "trading_days": self.trading_days,
            "initial_capital": round(self.initial_capital, 2),
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "cagr_pct": round(self.cagr_pct, 2),
            "annual_vol_pct": round(self.annual_vol_pct, 2),
            "sharpe": round(self.sharpe, 3),
            "sortino": round(self.sortino, 3),
            "calmar": round(self.calmar, 3),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "max_dd_duration_days": self.max_dd_duration_days,
            "ulcer_index": round(self.ulcer_index, 3),
            "var_95_daily_pct": round(self.var_95_daily_pct, 3),
            "cvar_95_daily_pct": round(self.cvar_95_daily_pct, 3),
            "win_rate_daily_pct": round(self.win_rate_daily_pct, 2),
            "profit_factor": round(self.profit_factor, 3),
            "annual_turnover": round(self.annual_turnover, 2),
            "trades_count": self.trades_count,
            "total_fees": round(self.total_fees, 2),
            "total_slippage": round(self.total_slippage, 2),
            "total_collateral_yield": round(self.total_collateral_yield, 2),
            "total_borrow_cost": round(self.total_borrow_cost, 2),
            "avg_margin_pct": round(self.avg_margin_pct, 2),
            "peak_margin_pct": round(self.peak_margin_pct, 2),
        }


@dataclass(slots=True)
class BacktestResult:
    """Full output of a backtest run including daily curves, fills, and summary metrics."""

    metrics: BacktestMetrics
    equity_curve: pd.DataFrame
    trades: list[TradeRecord]
    accounting_residual: float


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Metrics for one train/test fold in walk-forward validation."""

    fold_index: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    best_params: dict[str, Any]
    is_sharpe: float
    oos_sharpe: float
    oos_cagr_pct: float
    oos_max_dd_pct: float


@dataclass(slots=True)
class WalkForwardResult:
    """Aggregated walk-forward validation output across all folds."""

    folds: list[WalkForwardFold]
    stitched_oos_metrics: BacktestMetrics
    stitched_oos_equity: pd.DataFrame
    mean_is_sharpe: float
    mean_oos_sharpe: float
    oos_to_is_sharpe_ratio: float


@dataclass(frozen=True, slots=True)
class SensitivityCell:
    """One grid point in a 2D parameter sensitivity surface."""

    param_x: Any
    param_y: Any
    sharpe: float
    cagr_pct: float
    max_dd_pct: float
    trades_count: int
