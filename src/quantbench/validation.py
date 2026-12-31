"""Anti-overfitting validation: rolling walk-forward analysis and 2D sensitivity grids."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from quantbench.engine import BacktestEngine, Strategy
from quantbench.metrics import compute_drawdown_series, compute_metrics
from quantbench.models import (
    AssetSpec,
    BacktestConfig,
    SensitivityCell,
    WalkForwardFold,
    WalkForwardResult,
)


def walk_forward_validate(
    *,
    prices: pd.DataFrame,
    config: BacktestConfig,
    specs: dict[str, AssetSpec] | None,
    param_grid: Sequence[dict[str, Any]],
    strategy_factory: Callable[[dict[str, Any]], Strategy],
    train_bars: int = 252,
    test_bars: int = 126,
    warmup_bars: int = 65,
) -> WalkForwardResult:
    """Run rolling train/test walk-forward validation with stitched OOS equity curve.

    Each test fold runs with `warmup_bars` of preceding prices for indicator initialization,
    then slices strictly to the unseen OOS dates to eliminate cold-start distortion without leakage.
    """
    if not param_grid:
        raise ValueError("param_grid must be non-empty")
    n_total = len(prices)
    if n_total < train_bars + test_bars:
        raise ValueError(
            f"Need at least train_bars + test_bars ({train_bars + test_bars}) rows, got {n_total}"
        )

    engine = BacktestEngine(config, specs)
    folds: list[WalkForwardFold] = []
    oos_return_chunks: list[pd.Series] = []
    oos_margin_chunks: list[pd.Series] = []
    total_trades = 0
    total_fees = 0.0
    total_slip = 0.0
    total_yield = 0.0
    total_borrow = 0.0
    total_traded = 0.0

    cursor = 0
    fold_idx = 1
    while cursor + train_bars + test_bars <= n_total:
        train_slice = prices.iloc[cursor : cursor + train_bars]
        test_start_idx = cursor + train_bars
        test_end_idx = min(test_start_idx + test_bars, n_total)
        warm_start_idx = max(0, test_start_idx - warmup_bars)
        test_with_warmup = prices.iloc[warm_start_idx:test_end_idx]
        test_start_ts = prices.index[test_start_idx]

        # Select best parameter tuple strictly on training slice
        best_params = dict(param_grid[0])
        best_is_sharpe = -1e9
        for params in param_grid:
            res_is = engine.run(train_slice, strategy_factory(params))
            if res_is.metrics.sharpe > best_is_sharpe:
                best_is_sharpe = res_is.metrics.sharpe
                best_params = dict(params)

        # Evaluate winner on unseen OOS window (using warmup slice only for indicator lookback)
        res_oos_full = engine.run(test_with_warmup, strategy_factory(best_params))
        oos_curve = res_oos_full.equity_curve.loc[test_start_ts:]
        oos_rets = oos_curve["equity"].pct_change().fillna(0.0)
        oos_return_chunks.append(oos_rets)
        oos_margin_chunks.append(oos_curve["margin_pct"])

        oos_trades = [t for t in res_oos_full.trades if t.date >= test_start_ts]
        fold_fees = sum(t.fee for t in oos_trades)
        fold_slip = sum(t.slippage_cost for t in oos_trades)
        fold_notional = sum(t.notional for t in oos_trades)

        total_trades += len(oos_trades)
        total_fees += fold_fees
        total_slip += fold_slip
        total_traded += fold_notional

        # Re-normalize fold OOS equity to initial_capital for clean fold metrics
        fold_eq = config.initial_capital * (1.0 + oos_rets).cumprod()
        fold_df = pd.DataFrame(
            {"equity": fold_eq, "margin_pct": oos_curve["margin_pct"].to_numpy(dtype=float)},
            index=oos_curve.index,
        )
        fold_metrics = compute_metrics(
            equity_curve=fold_df,
            initial_capital=config.initial_capital,
            trades_count=len(oos_trades),
            total_fees=fold_fees,
            total_slippage=fold_slip,
            total_collateral_yield=0.0,
            total_borrow_cost=0.0,
            total_traded_notional=fold_notional,
            annualization_days=config.annualization_days,
            risk_free_annual=config.risk_free_annual,
        )

        folds.append(
            WalkForwardFold(
                fold_index=fold_idx,
                train_start=str(pd.Timestamp(train_slice.index[0]).date()),
                train_end=str(pd.Timestamp(train_slice.index[-1]).date()),
                test_start=str(pd.Timestamp(oos_curve.index[0]).date()),
                test_end=str(pd.Timestamp(oos_curve.index[-1]).date()),
                best_params=best_params,
                is_sharpe=best_is_sharpe,
                oos_sharpe=fold_metrics.sharpe,
                oos_cagr_pct=fold_metrics.cagr_pct,
                oos_max_dd_pct=fold_metrics.max_drawdown_pct,
            )
        )

        cursor += test_bars
        fold_idx += 1

    stitched_rets = pd.concat(oos_return_chunks)
    stitched_margins = pd.concat(oos_margin_chunks)
    stitched_eq = config.initial_capital * (1.0 + stitched_rets).cumprod()
    stitched_df = pd.DataFrame(
        {
            "equity": stitched_eq,
            "margin_pct": stitched_margins.to_numpy(dtype=float),
            "drawdown": compute_drawdown_series(stitched_eq),
        },
        index=stitched_rets.index,
    )
    stitched_metrics = compute_metrics(
        equity_curve=stitched_df,
        initial_capital=config.initial_capital,
        trades_count=total_trades,
        total_fees=total_fees,
        total_slippage=total_slip,
        total_collateral_yield=total_yield,
        total_borrow_cost=total_borrow,
        total_traded_notional=total_traded,
        annualization_days=config.annualization_days,
        risk_free_annual=config.risk_free_annual,
    )

    mean_is = float(np.mean([f.is_sharpe for f in folds]))
    mean_oos = float(np.mean([f.oos_sharpe for f in folds]))
    ratio = (mean_oos / mean_is) if abs(mean_is) > 1e-6 else 0.0

    return WalkForwardResult(
        folds=folds,
        stitched_oos_metrics=stitched_metrics,
        stitched_oos_equity=stitched_df,
        mean_is_sharpe=mean_is,
        mean_oos_sharpe=mean_oos,
        oos_to_is_sharpe_ratio=ratio,
    )


def parameter_sensitivity_grid(
    *,
    prices: pd.DataFrame,
    config: BacktestConfig,
    specs: dict[str, AssetSpec] | None,
    x_values: Sequence[Any],
    y_values: Sequence[Any],
    strategy_factory: Callable[[Any, Any], Strategy],
) -> list[SensitivityCell]:
    """Evaluate a 2D parameter grid to check for smooth performance plateaus vs fragile spikes."""
    engine = BacktestEngine(config, specs)
    cells: list[SensitivityCell] = []
    for x in x_values:
        for y in y_values:
            res = engine.run(prices, strategy_factory(x, y))
            m = res.metrics
            cells.append(
                SensitivityCell(
                    param_x=x,
                    param_y=y,
                    sharpe=m.sharpe,
                    cagr_pct=m.cagr_pct,
                    max_dd_pct=m.max_drawdown_pct,
                    trades_count=m.trades_count,
                )
            )
    return cells
