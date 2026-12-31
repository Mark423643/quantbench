"""Tests for walk-forward validation, 2D sensitivity grids, HTML tearsheet, CSV loader, and CLI."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbench.cli import main as cli_main
from quantbench.data import generate_synthetic_universe, load_prices_csv
from quantbench.engine import BacktestEngine
from quantbench.models import BacktestConfig
from quantbench.report import render_tearsheet_html, write_tearsheet_html
from quantbench.strategies import DualMovingAverageStrategy, VolatilityTargetedMomentumStrategy
from quantbench.validation import parameter_sensitivity_grid, walk_forward_validate


def test_walk_forward_strict_temporal_split() -> None:
    prices, specs = generate_synthetic_universe(n_days=630, seed=42)
    cfg = BacktestConfig(initial_capital=100_000.0, execution_lag=1)
    grid = [{"lookback": lb, "vol_window": 20, "target_vol": 0.16} for lb in (20, 40, 60)]

    wf = walk_forward_validate(
        prices=prices,
        config=cfg,
        specs=specs,
        param_grid=grid,
        strategy_factory=lambda p: VolatilityTargetedMomentumStrategy(**p),
        train_bars=252,
        test_bars=126,
        warmup_bars=65,
    )
    assert len(wf.folds) == 3
    for fold in wf.folds:
        assert fold.train_end < fold.test_start
        assert fold.test_start <= fold.test_end
    assert len(wf.stitched_oos_equity) == 126 * 3


def test_parameter_sensitivity_grid() -> None:
    prices, specs = generate_synthetic_universe(n_days=300, seed=9)
    cfg = BacktestConfig(initial_capital=100_000.0, execution_lag=1)
    cells = parameter_sensitivity_grid(
        prices=prices,
        config=cfg,
        specs=specs,
        x_values=[10, 20],
        y_values=[50, 70],
        strategy_factory=lambda f, s: DualMovingAverageStrategy(fast_window=f, slow_window=s),
    )
    assert len(cells) == 4
    assert {(c.param_x, c.param_y) for c in cells} == {(10, 50), (10, 70), (20, 50), (20, 70)}


def test_html_tearsheet_and_csv_roundtrip(tmp_path: Path) -> None:
    prices, specs = generate_synthetic_universe(n_days=160, seed=3)
    csv_file = tmp_path / "prices.csv"
    prices.to_csv(csv_file, index_label="date")
    loaded = load_prices_csv(csv_file)
    assert list(loaded.columns) == list(prices.columns)
    assert len(loaded) == len(prices)

    res = BacktestEngine(BacktestConfig(initial_capital=50_000.0), specs).run(
        loaded,
        VolatilityTargetedMomentumStrategy(lookback=20, vol_window=15),
    )
    html_str = render_tearsheet_html(res, title="Test <Report>")
    assert "Test &lt;Report&gt;" in html_str
    assert "<svg" in html_str
    assert "<polyline" in html_str

    out_path = write_tearsheet_html(res, tmp_path / "out" / "report.html")
    assert out_path.exists()
    assert out_path.stat().st_size > 1000


def test_cli_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_html = tmp_path / "demo.html"
    assert cli_main(["demo", "--days", "260", "--out", str(out_html), "--json"]) == 0
    demo_js = json.loads(capsys.readouterr().out)
    assert demo_js["trading_days"] == 260
    assert abs(demo_js["accounting_residual"]) < 1e-8
    assert out_html.exists()

    assert cli_main(["walk-forward", "--days", "520", "--json"]) == 0
    wf_js = json.loads(capsys.readouterr().out)
    assert wf_js["folds"] >= 2

    assert cli_main(["sensitivity", "--days", "260", "--json"]) == 0
    sens_js = json.loads(capsys.readouterr().out)
    assert len(sens_js) == 9

    assert cli_main(["benchmark", "--days", "252", "--runs", "3", "--json"]) == 0
    bench_js = json.loads(capsys.readouterr().out)
    assert bench_js["runs"] == 3
    assert bench_js["throughput_bars_per_sec"] > 0
