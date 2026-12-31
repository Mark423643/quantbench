"""Tests for BacktestEngine accounting identity, zero-lookahead guarantee, and risk caps."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbench.data import generate_synthetic_universe
from quantbench.engine import BacktestEngine
from quantbench.models import AssetSpec, BacktestConfig, CostModel
from quantbench.strategies import (
    BuyAndHoldStrategy,
    DualMovingAverageStrategy,
    VolatilityTargetedMomentumStrategy,
)


class _ConstantWeightsStrategy:
    def __init__(self, weights: dict[str, float]) -> None:
        self._weights = weights

    def compute_weights(self, history: pd.DataFrame) -> dict[str, float]:
        del history
        return dict(self._weights)


def test_exact_accounting_identity() -> None:
    prices, specs = generate_synthetic_universe(n_days=300, seed=7)
    cfg = BacktestConfig(
        initial_capital=150_000.0,
        max_margin_pct=0.40,
        max_gross_leverage=2.5,
        execution_lag=1,
        costs=CostModel(
            commission_bps=3.0,
            fixed_fee_per_order=2.0,
            impact_bps_per_unit_turnover=1.5,
            collateral_yield_annual=0.08,
            borrow_rate_annual=0.18,
            rebalance_deadband_pct=0.05,
        ),
    )
    res = BacktestEngine(cfg, specs).run(
        prices,
        VolatilityTargetedMomentumStrategy(lookback=30, vol_window=20, target_vol=0.16),
    )
    assert abs(res.accounting_residual) < 1e-8
    assert res.metrics.trades_count > 0
    assert res.metrics.total_fees > 0.0
    assert res.metrics.total_slippage > 0.0
    assert res.metrics.total_collateral_yield > 0.0


def test_strict_zero_lookahead_guarantee() -> None:
    """Mutating future prices strictly after cutoff bar T must not alter bars <= T."""
    prices, specs = generate_synthetic_universe(n_days=220, seed=11)
    cutoff = 140
    mutated = prices.copy()
    mutated.iloc[cutoff + 1 :] = mutated.iloc[cutoff + 1 :] * 50.0

    cfg = BacktestConfig(initial_capital=100_000.0, execution_lag=1)
    strat = DualMovingAverageStrategy(fast_window=15, slow_window=45, target_vol=0.15)

    res_orig = BacktestEngine(cfg, specs).run(prices, strat)
    res_mut = BacktestEngine(cfg, specs).run(mutated, strat)

    pd.testing.assert_frame_equal(
        res_orig.equity_curve.iloc[: cutoff + 1],
        res_mut.equity_curve.iloc[: cutoff + 1],
    )
    cutoff_ts = prices.index[cutoff]
    trades_orig = [t for t in res_orig.trades if t.date <= cutoff_ts]
    trades_mut = [t for t in res_mut.trades if t.date <= cutoff_ts]
    assert trades_orig == trades_mut


def test_integer_lot_size_margin_cap_and_no_short() -> None:
    dates = pd.bdate_range("2025-01-01", periods=30)
    prices = pd.DataFrame(
        {
            "LOT10": np.linspace(100.0, 115.0, 30),
            "LONG_ONLY": np.linspace(50.0, 45.0, 30),
        },
        index=dates,
    )
    specs = {
        "LOT10": AssetSpec("LOT10", multiplier=1.0, lot_size=10, margin_rate=0.50, allow_short=True),
        "LONG_ONLY": AssetSpec("LONG_ONLY", multiplier=1.0, lot_size=5, margin_rate=0.50, allow_short=False),
    }
    cfg = BacktestConfig(initial_capital=20_000.0, max_margin_pct=0.35, execution_lag=0)
    strat = _ConstantWeightsStrategy({"LOT10": 1.5, "LONG_ONLY": -1.0})

    res = BacktestEngine(cfg, specs).run(prices, strat)
    assert abs(res.accounting_residual) < 1e-8
    assert res.metrics.peak_margin_pct <= 35.0 + 1e-6

    for tr in res.trades:
        if tr.symbol == "LOT10":
            assert tr.delta_qty % 10 == 0
            assert tr.new_qty % 10 == 0
        if tr.symbol == "LONG_ONLY":
            assert tr.new_qty >= 0


def test_margin_shortfall_incurs_borrow_cost() -> None:
    dates = pd.bdate_range("2025-01-01", periods=10)
    # Sharp drop pushes leveraged long into equity < required margin
    px = np.array([100.0, 100.0, 45.0, 45.0, 45.0, 45.0, 45.0, 45.0, 45.0, 45.0])
    prices = pd.DataFrame({"A": px}, index=dates)
    specs = {"A": AssetSpec("A", multiplier=1.0, lot_size=1, margin_rate=0.40, half_spread_bps=0.0)}
    cfg = BacktestConfig(
        initial_capital=10_000.0,
        max_margin_pct=0.80,
        max_gross_leverage=2.0,
        execution_lag=0,
        costs=CostModel(commission_bps=0.0, impact_bps_per_unit_turnover=0.0, borrow_rate_annual=0.25),
    )
    res = BacktestEngine(cfg, specs).run(prices, BuyAndHoldStrategy(target_leverage=2.0))
    assert abs(res.accounting_residual) < 1e-8
    assert res.metrics.total_borrow_cost > 0.0


def test_rebalance_deadband_reduces_churn() -> None:
    prices, specs = generate_synthetic_universe(n_days=260, seed=19)
    strat = VolatilityTargetedMomentumStrategy(lookback=30, vol_window=20, target_vol=0.16)
    cfg_no_db = BacktestConfig(initial_capital=100_000.0, costs=CostModel(rebalance_deadband_pct=0.0))
    cfg_db = BacktestConfig(initial_capital=100_000.0, costs=CostModel(rebalance_deadband_pct=0.25))

    r0 = BacktestEngine(cfg_no_db, specs).run(prices, strat)
    r1 = BacktestEngine(cfg_db, specs).run(prices, strat)
    assert r1.metrics.trades_count < r0.metrics.trades_count
    assert abs(r1.accounting_residual) < 1e-8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_capital": 0.0},
        {"max_margin_pct": 1.5},
        {"max_gross_leverage": 0.0},
        {"execution_lag": -1},
    ],
)
def test_invalid_backtest_config_raises(kwargs: dict[str, float | int]) -> None:
    with pytest.raises(ValueError):
        BacktestConfig(**kwargs)  # type: ignore[arg-type]


def test_empty_or_single_bar_prices_raises() -> None:
    dates = pd.bdate_range("2025-01-01", periods=1)
    df = pd.DataFrame({"A": [100.0]}, index=dates)
    with pytest.raises(ValueError, match="at least 2 rows"):
        BacktestEngine(BacktestConfig()).run(df, BuyAndHoldStrategy())

