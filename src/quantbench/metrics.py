"""Institutional risk and performance analytics computed with pure NumPy."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from quantbench.models import BacktestMetrics


def compute_drawdown_series(equity: pd.Series) -> pd.Series:
    """Return fractional drawdown series in (-1, 0]."""
    running_peak = equity.cummax()
    return (equity / running_peak) - 1.0


def max_drawdown_duration(drawdown: pd.Series) -> int:
    """Compute longest consecutive number of bars spent below the previous equity peak."""
    longest = 0
    current = 0
    for val in drawdown.to_numpy(dtype=float):
        if val < 0.0:
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
    return longest


def compute_metrics(
    *,
    equity_curve: pd.DataFrame,
    initial_capital: float,
    trades_count: int,
    total_fees: float,
    total_slippage: float,
    total_collateral_yield: float,
    total_borrow_cost: float,
    total_traded_notional: float,
    annualization_days: int = 252,
    risk_free_annual: float = 0.0,
) -> BacktestMetrics:
    """Compute complete risk-adjusted metrics from a daily equity_curve DataFrame."""
    eq = equity_curve["equity"].astype(float)
    n_bars = len(eq)
    if n_bars == 0:
        raise ValueError("equity_curve must contain at least one bar")

    start_date = str(pd.Timestamp(equity_curve.index[0]).date())
    end_date = str(pd.Timestamp(equity_curve.index[-1]).date())
    final_equity = float(eq.iloc[-1])
    total_ret = (final_equity / initial_capital) - 1.0

    years = max(n_bars / float(annualization_days), 1.0 / annualization_days)
    cagr = (final_equity / initial_capital) ** (1.0 / years) - 1.0 if final_equity > 0.0 else -1.0

    daily_ret = eq.pct_change().dropna().to_numpy(dtype=float)
    rf_daily = risk_free_annual / float(annualization_days)

    if daily_ret.size >= 2:
        excess = daily_ret - rf_daily
        std_d = float(np.std(daily_ret, ddof=1))
        ann_vol = std_d * math.sqrt(annualization_days)
        sharpe = (float(np.mean(excess)) / std_d * math.sqrt(annualization_days)) if std_d > 1e-12 else 0.0

        downside = np.minimum(excess, 0.0)
        downside_dev = float(np.sqrt(np.mean(downside * downside)))
        sortino = (
            float(np.mean(excess)) / downside_dev * math.sqrt(annualization_days)
            if downside_dev > 1e-12
            else 0.0
        )

        var_95 = float(np.percentile(daily_ret, 5.0))
        tail = daily_ret[daily_ret <= var_95]
        cvar_95 = float(np.mean(tail)) if tail.size > 0 else var_95

        pos_sum = float(np.sum(daily_ret[daily_ret > 0.0]))
        neg_sum = float(np.abs(np.sum(daily_ret[daily_ret < 0.0])))
        profit_factor = (pos_sum / neg_sum) if neg_sum > 1e-12 else (99.0 if pos_sum > 0 else 0.0)
        nonzero = daily_ret[daily_ret != 0.0]
        win_rate = (float(np.mean(nonzero > 0.0)) * 100.0) if nonzero.size > 0 else 0.0
    else:
        ann_vol = 0.0
        sharpe = 0.0
        sortino = 0.0
        var_95 = 0.0
        cvar_95 = 0.0
        profit_factor = 0.0
        win_rate = 0.0

    dd = compute_drawdown_series(eq)
    max_dd = float(dd.min())
    max_dd_days = max_drawdown_duration(dd)
    ulcer = float(np.sqrt(np.mean(np.square(dd.to_numpy(dtype=float) * 100.0))))
    calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    avg_eq = float(eq.mean()) if float(eq.mean()) > 0 else initial_capital
    annual_turnover = (total_traded_notional / avg_eq) / years if years > 0 else 0.0

    margin_col = equity_curve["margin_pct"].to_numpy(dtype=float) if "margin_pct" in equity_curve else np.zeros(n_bars)
    avg_margin = float(np.mean(margin_col)) * 100.0
    peak_margin = float(np.max(margin_col)) * 100.0

    return BacktestMetrics(
        start_date=start_date,
        end_date=end_date,
        trading_days=n_bars,
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_return_pct=total_ret * 100.0,
        cagr_pct=cagr * 100.0,
        annual_vol_pct=ann_vol * 100.0,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        max_drawdown_pct=max_dd * 100.0,
        max_dd_duration_days=max_dd_days,
        ulcer_index=ulcer,
        var_95_daily_pct=var_95 * 100.0,
        cvar_95_daily_pct=cvar_95 * 100.0,
        win_rate_daily_pct=win_rate,
        profit_factor=profit_factor,
        annual_turnover=annual_turnover,
        trades_count=trades_count,
        total_fees=total_fees,
        total_slippage=total_slippage,
        total_collateral_yield=total_collateral_yield,
        total_borrow_cost=total_borrow_cost,
        avg_margin_pct=avg_margin,
        peak_margin_pct=peak_margin,
    )
