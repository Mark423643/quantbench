"""Market data utilities: CSV loader and deterministic regime-switching synthetic universe."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from quantbench.models import AssetSpec


def load_prices_csv(path: str | Path, *, date_column: str = "date") -> pd.DataFrame:
    """Load wide close-price matrix (rows=DatetimeIndex, columns=symbols) from CSV."""
    df = pd.read_csv(path, parse_dates=[date_column])
    df = df.set_index(date_column).sort_index()
    df = df.apply(pd.to_numeric, errors="coerce").ffill().dropna(how="all")
    if df.empty:
        raise ValueError(f"No valid price rows loaded from {path}")
    return df


def generate_synthetic_universe(
    *,
    n_days: int = 756,
    seed: int = 42,
    start_date: str = "2023-01-02",
) -> tuple[pd.DataFrame, dict[str, AssetSpec]]:
    """Generate a reproducible 4-asset multi-regime price panel for testing and demos.

    Assets exhibit alternating trend and mean-reversion regimes with realistic cross-correlation.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)
    symbols = ("EQ_IDX", "FX_PAIR", "GOLD", "ENERGY")
    base_prices = np.array([4000.0, 90.0, 2000.0, 75.0])
    base_vols = np.array([0.16, 0.12, 0.15, 0.30]) / np.sqrt(252.0)

    corr = np.array(
        [
            [1.00, -0.25, 0.10, 0.25],
            [-0.25, 1.00, 0.35, -0.10],
            [0.10, 0.35, 1.00, 0.15],
            [0.25, -0.10, 0.15, 1.00],
        ]
    )
    chol = np.linalg.cholesky(corr)
    shocks = rng.standard_normal((n_days, len(symbols))) @ chol.T

    # Slow regime drifts (persistent multi-quarter trends + reversals)
    t = np.linspace(0.0, 1.0, n_days)
    drifts = np.column_stack(
        [
            0.00045 * np.sin(2.0 * np.pi * 1.4 * t) + 0.00025,
            0.00035 * np.cos(2.0 * np.pi * 1.7 * t),
            0.00040 * np.sin(2.0 * np.pi * 1.1 * t + 0.6) + 0.00018,
            0.00075 * np.sin(2.0 * np.pi * 2.1 * t + 1.2),
        ]
    )
    # Periodic volatility clusters
    vol_regime = 1.0 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.0 * t))
    log_rets = drifts + shocks * (base_vols[None, :] * vol_regime[:, None])
    log_rets[0, :] = 0.0
    prices = base_prices[None, :] * np.exp(np.cumsum(log_rets, axis=0))

    df = pd.DataFrame(prices, index=dates, columns=list(symbols))
    specs = {
        "EQ_IDX": AssetSpec("EQ_IDX", multiplier=1.0, lot_size=1, margin_rate=0.15, half_spread_bps=1.5),
        "FX_PAIR": AssetSpec("FX_PAIR", multiplier=100.0, lot_size=1, margin_rate=0.12, half_spread_bps=1.0),
        "GOLD": AssetSpec("GOLD", multiplier=1.0, lot_size=1, margin_rate=0.15, half_spread_bps=1.5),
        "ENERGY": AssetSpec("ENERGY", multiplier=10.0, lot_size=1, margin_rate=0.25, half_spread_bps=3.0),
    }
    return df, specs
