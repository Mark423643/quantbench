"""Textbook reference portfolio strategies for demos, tests, and walk-forward baselines."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


class BuyAndHoldStrategy:
    """Static equal-weight long-only benchmark."""

    def __init__(self, target_leverage: float = 1.0) -> None:
        self._target_leverage = float(target_leverage)

    def compute_weights(self, history: pd.DataFrame) -> dict[str, float]:
        cols = [str(c) for c in history.columns]
        if not cols:
            return {}
        w = self._target_leverage / len(cols)
        return dict.fromkeys(cols, w)


class DualMovingAverageStrategy:
    """Classic fast/slow SMA trend-following strategy with inverse-volatility sizing."""

    def __init__(
        self,
        fast_window: int = 20,
        slow_window: int = 60,
        vol_window: int = 20,
        target_vol: float = 0.15,
    ) -> None:
        if fast_window < 2 or slow_window <= fast_window:
            raise ValueError("Require 2 <= fast_window < slow_window")
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.vol_window = vol_window
        self.target_vol = target_vol

    def compute_weights(self, history: pd.DataFrame) -> dict[str, float]:
        cols = [str(c) for c in history.columns]
        if len(history) < self.slow_window + 1:
            return dict.fromkeys(cols, 0.0)

        arr = history.to_numpy(dtype=float)
        n_syms = arr.shape[1]
        fast_ma = np.mean(arr[-self.fast_window :], axis=0)
        slow_ma = np.mean(arr[-self.slow_window :], axis=0)
        rets = np.diff(arr[-(self.vol_window + 1) :], axis=0) / np.maximum(
            arr[-(self.vol_window + 1) : -1], 1e-12
        )
        ann_vol = np.std(rets, axis=0, ddof=1) * math.sqrt(252.0)

        per_asset_budget = self.target_vol / math.sqrt(max(n_syms, 1))
        weights: dict[str, float] = {}
        for j, sym in enumerate(cols):
            vol = float(ann_vol[j])
            if not math.isfinite(vol) or vol < 1e-4:
                weights[sym] = 0.0
                continue
            signal = 1.0 if fast_ma[j] > slow_ma[j] else -1.0
            weights[sym] = signal * min(per_asset_budget / vol, 1.0)
        return weights


class VolatilityTargetedMomentumStrategy:
    """Time-series momentum (TSMOM) scaled inversely to trailing realized volatility."""

    def __init__(
        self,
        lookback: int = 40,
        vol_window: int = 20,
        target_vol: float = 0.16,
    ) -> None:
        if lookback < 5 or vol_window < 5:
            raise ValueError("lookback and vol_window must be >= 5")
        self.lookback = lookback
        self.vol_window = vol_window
        self.target_vol = target_vol

    def compute_weights(self, history: pd.DataFrame) -> dict[str, float]:
        cols = [str(c) for c in history.columns]
        needed = max(self.lookback, self.vol_window) + 1
        if len(history) < needed:
            return dict.fromkeys(cols, 0.0)

        arr = history.to_numpy(dtype=float)
        n_syms = arr.shape[1]
        mom = arr[-1] / np.maximum(arr[-1 - self.lookback], 1e-12) - 1.0
        rets = np.diff(arr[-(self.vol_window + 1) :], axis=0) / np.maximum(
            arr[-(self.vol_window + 1) : -1], 1e-12
        )
        ann_vol = np.std(rets, axis=0, ddof=1) * math.sqrt(252.0)

        per_asset_budget = self.target_vol / math.sqrt(max(n_syms, 1))
        weights: dict[str, float] = {}
        for j, sym in enumerate(cols):
            vol = float(ann_vol[j])
            if not math.isfinite(vol) or vol < 1e-4 or not math.isfinite(mom[j]):
                weights[sym] = 0.0
                continue
            signal = 1.0 if mom[j] > 0.0 else (-1.0 if mom[j] < 0.0 else 0.0)
            weights[sym] = signal * min(per_asset_budget / vol, 1.0)
        return weights
