"""Execution realism: integer lot rounding, commission, spread, and market-impact slippage."""
from __future__ import annotations

import math

from quantbench.models import AssetSpec, CostModel


def round_to_lot(raw_qty: float, lot_size: int) -> int:
    """Round a fractional contract quantity toward zero in multiples of lot_size."""
    if not math.isfinite(raw_qty) or raw_qty == 0.0:
        return 0
    lots = math.trunc(raw_qty / lot_size)
    return lots * lot_size


def estimate_fill_cost(
    *,
    delta_qty: int,
    ref_price: float,
    spec: AssetSpec,
    costs: CostModel,
    portfolio_equity: float,
) -> tuple[float, float, float, float]:
    """Compute (exec_price, notional, commission_fee, slippage_cost) for one trade fill.

    Slippage combines half-spread crossing plus linear impact proportional to trade turnover.
    """
    if delta_qty == 0 or ref_price <= 0.0:
        return ref_price, 0.0, 0.0, 0.0

    notional = abs(delta_qty) * ref_price * spec.multiplier
    turnover_frac = (notional / portfolio_equity) if portfolio_equity > 0.0 else 0.0
    total_slip_bps = spec.half_spread_bps + costs.impact_bps_per_unit_turnover * turnover_frac
    slip_rate = total_slip_bps / 10_000.0

    direction = 1.0 if delta_qty > 0 else -1.0
    exec_price = ref_price * (1.0 + direction * slip_rate)
    slippage_cost = notional * slip_rate

    var_fee = notional * (costs.commission_bps / 10_000.0)
    fee = max(var_fee + costs.fixed_fee_per_order, costs.min_fee_per_order)
    return exec_price, notional, fee, slippage_cost
