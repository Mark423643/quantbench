"""Event-driven portfolio backtester enforcing zero-lookahead, integer lots, and exact accounting."""
from __future__ import annotations

import math
from collections import deque
from typing import Protocol

import numpy as np
import pandas as pd

from quantbench.costs import estimate_fill_cost, round_to_lot
from quantbench.metrics import compute_drawdown_series, compute_metrics
from quantbench.models import AssetSpec, BacktestConfig, BacktestResult, TradeRecord


class Strategy(Protocol):
    """Protocol for portfolio strategies returning target weights per symbol."""

    def compute_weights(self, history: pd.DataFrame) -> dict[str, float]:
        """Compute target portfolio weights using ONLY prices observed up to history.index[-1]."""
        ...


class BacktestEngine:
    """Bar-by-bar multi-asset simulator with strict lag, margin caps, and full cost accounting."""

    def __init__(
        self,
        config: BacktestConfig,
        specs: dict[str, AssetSpec] | None = None,
    ) -> None:
        self._cfg = config
        self._specs = dict(specs or {})

    def _spec_for(self, symbol: str) -> AssetSpec:
        if symbol not in self._specs:
            self._specs[symbol] = AssetSpec(symbol=symbol)
        return self._specs[symbol]

    def _apply_risk_caps(
        self,
        raw_weights: dict[str, float],
        symbols: list[str],
    ) -> dict[str, float]:
        weights: dict[str, float] = {}
        for sym in symbols:
            w = float(raw_weights.get(sym, 0.0))
            if not math.isfinite(w):
                w = 0.0
            spec = self._spec_for(sym)
            if w < 0.0 and not spec.allow_short:
                w = 0.0
            weights[sym] = w

        gross = sum(abs(w) for w in weights.values())
        if gross > self._cfg.max_gross_leverage and gross > 0.0:
            scale = self._cfg.max_gross_leverage / gross
            weights = {s: w * scale for s, w in weights.items()}

        margin_frac = sum(abs(w) * self._spec_for(s).margin_rate for s, w in weights.items())
        if margin_frac > self._cfg.max_margin_pct and margin_frac > 0.0:
            scale = self._cfg.max_margin_pct / margin_frac
            weights = {s: w * scale for s, w in weights.items()}

        return weights

    def run(self, prices: pd.DataFrame, strategy: Strategy) -> BacktestResult:
        """Execute backtest over a DatetimeIndex DataFrame of close prices."""
        if prices.empty or len(prices) < 2:
            raise ValueError("prices DataFrame must have at least 2 rows")
        if not prices.index.is_monotonic_increasing:
            prices = prices.sort_index()

        symbols = [str(c) for c in prices.columns]
        price_arr = prices.to_numpy(dtype=float)
        dates = prices.index
        n_bars, n_syms = price_arr.shape
        specs = [self._spec_for(s) for s in symbols]
        costs = self._cfg.costs

        equity = float(self._cfg.initial_capital)
        positions = np.zeros(n_syms, dtype=np.int64)
        trades: list[TradeRecord] = []

        cum_mtm = 0.0
        cum_yield = 0.0
        cum_borrow = 0.0
        cum_fees = 0.0
        cum_slippage = 0.0
        total_traded_notional = 0.0

        # Queue of delayed target weights enforcing execution_lag
        lag = self._cfg.execution_lag
        pending_queue: deque[dict[str, float]] = deque(
            ({s: 0.0 for s in symbols} for _ in range(lag)),
            maxlen=max(lag, 1),
        )

        eq_series = np.empty(n_bars, dtype=float)
        margin_pct_series = np.empty(n_bars, dtype=float)
        gross_lev_series = np.empty(n_bars, dtype=float)
        daily_pnl_series = np.empty(n_bars, dtype=float)

        for i in range(n_bars):
            px_now = price_arr[i]
            eq_prev = equity

            # 1. Mark-to-market open positions and apply daily financing
            mtm_pnl = 0.0
            if i > 0:
                px_prev = price_arr[i - 1]
                for j in range(n_syms):
                    qty = int(positions[j])
                    if qty != 0 and math.isfinite(px_now[j]) and math.isfinite(px_prev[j]):
                        mtm_pnl += qty * (px_now[j] - px_prev[j]) * specs[j].multiplier

                carry = (
                    max(eq_prev, 0.0)
                    * (costs.collateral_yield_annual / float(self._cfg.annualization_days))
                )
                prev_margin = sum(
                    abs(int(positions[j])) * px_prev[j] * specs[j].multiplier * specs[j].margin_rate
                    for j in range(n_syms)
                    if positions[j] != 0 and math.isfinite(px_prev[j])
                )
                shortfall = max(prev_margin - eq_prev, 0.0) + max(-eq_prev, 0.0)
                borrow = shortfall * (costs.borrow_rate_annual / float(self._cfg.annualization_days))

                equity = equity + mtm_pnl + carry - borrow
                cum_mtm += mtm_pnl
                cum_yield += carry
                cum_borrow += borrow

            # 2. Compute strategy signal strictly from observed bars [0..i]
            history_view = prices.iloc[: i + 1]
            sig_today = self._apply_risk_caps(strategy.compute_weights(history_view), symbols)

            if lag == 0:
                exec_weights = sig_today
            else:
                exec_weights = pending_queue.popleft()
                pending_queue.append(sig_today)

            # 3. Convert target weights to integer lots and enforce post-rounding margin cap
            target_qty = np.zeros(n_syms, dtype=np.int64)
            if equity > 0.0:
                for j, sym in enumerate(symbols):
                    px = float(px_now[j])
                    if not math.isfinite(px) or px <= 0.0:
                        target_qty[j] = positions[j]
                        continue
                    w = exec_weights.get(sym, 0.0)
                    raw_c = (w * equity) / (px * specs[j].multiplier)
                    tgt = round_to_lot(raw_c, specs[j].lot_size)

                    cur = int(positions[j])
                    if (
                        costs.rebalance_deadband_pct > 0.0
                        and cur != 0
                        and tgt != 0
                        and (cur * tgt > 0)
                        and abs(tgt - cur) / abs(cur) < costs.rebalance_deadband_pct
                    ):
                        tgt = cur
                    target_qty[j] = tgt

                # Guard against integer rounding (or opening fee/slippage drag) exceeding max_margin_pct
                while True:
                    cur_margin = sum(
                        abs(int(target_qty[j]))
                        * float(px_now[j])
                        * specs[j].multiplier
                        * specs[j].margin_rate
                        for j in range(n_syms)
                        if target_qty[j] != 0 and math.isfinite(px_now[j]) and px_now[j] > 0.0
                    )
                    est_drag = 0.0
                    for j in range(n_syms):
                        d_q = int(target_qty[j] - positions[j])
                        if d_q != 0 and math.isfinite(px_now[j]) and px_now[j] > 0.0:
                            _, _, f_est, s_est = estimate_fill_cost(
                                delta_qty=d_q,
                                ref_price=float(px_now[j]),
                                spec=specs[j],
                                costs=costs,
                                portfolio_equity=max(equity, 1.0),
                            )
                            est_drag += f_est + s_est
                    eff_eq = max(equity - est_drag, 0.0)
                    if cur_margin <= self._cfg.max_margin_pct * eff_eq + 1e-9:
                        break
                    # Trim one lot from the largest margin contributor
                    margins = [
                        (
                            abs(int(target_qty[j]))
                            * float(px_now[j])
                            * specs[j].multiplier
                            * specs[j].margin_rate
                            if target_qty[j] != 0 and math.isfinite(px_now[j])
                            else 0.0,
                            j,
                        )
                        for j in range(n_syms)
                    ]
                    _, worst_j = max(margins)
                    if target_qty[worst_j] == 0:
                        break
                    step = specs[worst_j].lot_size
                    if target_qty[worst_j] > 0:
                        target_qty[worst_j] = max(0, target_qty[worst_j] - step)
                    else:
                        target_qty[worst_j] = min(0, target_qty[worst_j] + step)

            # 4. Execute fills and deduct explicit fee + slippage
            bar_fee = 0.0
            bar_slip = 0.0
            for j, sym in enumerate(symbols):
                delta = int(target_qty[j] - positions[j])
                if delta == 0:
                    continue
                px = float(px_now[j])
                if not math.isfinite(px) or px <= 0.0:
                    continue
                exec_px, notional, fee, slip = estimate_fill_cost(
                    delta_qty=delta,
                    ref_price=px,
                    spec=specs[j],
                    costs=costs,
                    portfolio_equity=max(equity, 1.0),
                )
                positions[j] = target_qty[j]
                bar_fee += fee
                bar_slip += slip
                total_traded_notional += notional
                trades.append(
                    TradeRecord(
                        date=pd.Timestamp(dates[i]),
                        symbol=sym,
                        delta_qty=delta,
                        new_qty=int(positions[j]),
                        ref_price=px,
                        exec_price=exec_px,
                        notional=notional,
                        fee=fee,
                        slippage_cost=slip,
                    )
                )

            equity -= bar_fee + bar_slip
            cum_fees += bar_fee
            cum_slippage += bar_slip

            gross_notional = sum(
                abs(int(positions[j])) * float(px_now[j]) * specs[j].multiplier
                for j in range(n_syms)
                if positions[j] != 0 and math.isfinite(px_now[j])
            )
            req_margin = sum(
                abs(int(positions[j]))
                * float(px_now[j])
                * specs[j].multiplier
                * specs[j].margin_rate
                for j in range(n_syms)
                if positions[j] != 0 and math.isfinite(px_now[j])
            )

            eq_series[i] = equity
            margin_pct_series[i] = (req_margin / equity) if equity > 0.0 else 1.0
            gross_lev_series[i] = (gross_notional / equity) if equity > 0.0 else 0.0
            daily_pnl_series[i] = equity - eq_prev

        curve = pd.DataFrame(
            {
                "equity": eq_series,
                "daily_pnl": daily_pnl_series,
                "margin_pct": margin_pct_series,
                "gross_leverage": gross_lev_series,
            },
            index=dates,
        )
        curve["drawdown"] = compute_drawdown_series(curve["equity"])

        expected_final = (
            self._cfg.initial_capital
            + cum_mtm
            + cum_yield
            - cum_borrow
            - cum_fees
            - cum_slippage
        )
        residual = float(equity - expected_final)

        metrics = compute_metrics(
            equity_curve=curve,
            initial_capital=float(self._cfg.initial_capital),
            trades_count=len(trades),
            total_fees=float(cum_fees),
            total_slippage=float(cum_slippage),
            total_collateral_yield=float(cum_yield),
            total_borrow_cost=float(cum_borrow),
            total_traded_notional=float(total_traded_notional),
            annualization_days=self._cfg.annualization_days,
            risk_free_annual=self._cfg.risk_free_annual,
        )
        return BacktestResult(
            metrics=metrics,
            equity_curve=curve,
            trades=trades,
            accounting_residual=residual,
        )
