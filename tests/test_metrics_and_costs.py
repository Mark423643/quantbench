"""Tests for cost model, lot rounding, and risk/performance metrics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantbench.costs import estimate_fill_cost, round_to_lot
from quantbench.metrics import compute_drawdown_series, compute_metrics, max_drawdown_duration
from quantbench.models import AssetSpec, CostModel


@pytest.mark.parametrize(
    "raw, lot, expected",
    [
        (27.9, 10, 20),
        (-27.9, 10, -20),
        (9.99, 10, 0),
        (0.0, 1, 0),
        (float("nan"), 1, 0),
        (3.8, 1, 3),
    ],
)
def test_round_to_lot(raw: float, lot: int, expected: int) -> None:
    assert round_to_lot(raw, lot) == expected


def test_estimate_fill_cost_spread_impact_and_min_fee() -> None:
    spec = AssetSpec("FUT", multiplier=10.0, lot_size=1, margin_rate=0.2, half_spread_bps=2.0)
    costs = CostModel(
        commission_bps=3.0,
        fixed_fee_per_order=1.0,
        min_fee_per_order=10.0,
        impact_bps_per_unit_turnover=4.0,
    )
    exec_px, notional, fee, slip = estimate_fill_cost(
        delta_qty=5,
        ref_price=100.0,
        spec=spec,
        costs=costs,
        portfolio_equity=50_000.0,
    )
    assert notional == pytest.approx(5_000.0)
    # turnover = 0.1 -> slip_bps = 2.0 + 4.0 * 0.1 = 2.4 bps
    expected_slip_rate = 2.4 / 10_000.0
    assert exec_px == pytest.approx(100.0 * (1.0 + expected_slip_rate))
    assert slip == pytest.approx(5_000.0 * expected_slip_rate)
    # var_fee = 5000 * 3bps = 1.5 + fixed 1.0 = 2.5 < min_fee 10.0
    assert fee == pytest.approx(10.0)

    # Selling crosses downward
    sell_px, _, _, _ = estimate_fill_cost(
        delta_qty=-5,
        ref_price=100.0,
        spec=spec,
        costs=costs,
        portfolio_equity=50_000.0,
    )
    assert sell_px < 100.0


def test_metrics_known_equity_curve() -> None:
    dates = pd.bdate_range("2025-01-01", periods=6)
    # Peak 120 on bar 1 -> trough 90 on bar 3 (-25% DD, 3 underwater bars) -> recover 130 on bar 5
    eq = pd.Series([100.0, 120.0, 108.0, 90.0, 105.0, 130.0], index=dates)
    dd = compute_drawdown_series(eq)
    assert float(dd.min()) == pytest.approx(-0.25)
    assert max_drawdown_duration(dd) == 3

    df = pd.DataFrame({"equity": eq, "margin_pct": np.full(6, 0.25)}, index=dates)
    m = compute_metrics(
        equity_curve=df,
        initial_capital=100.0,
        trades_count=4,
        total_fees=1.2,
        total_slippage=0.8,
        total_collateral_yield=0.5,
        total_borrow_cost=0.0,
        total_traded_notional=200.0,
        annualization_days=252,
    )
    assert m.total_return_pct == pytest.approx(30.0)
    assert m.max_drawdown_pct == pytest.approx(-25.0)
    assert m.max_dd_duration_days == 3
    assert m.avg_margin_pct == pytest.approx(25.0)
    assert math.isfinite(m.sharpe) and math.isfinite(m.sortino) and math.isfinite(m.ulcer_index)
    assert m.var_95_daily_pct <= 0.0
    assert m.cvar_95_daily_pct <= m.var_95_daily_pct + 1e-12
