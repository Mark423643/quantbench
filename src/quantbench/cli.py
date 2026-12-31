"""Command-line interface for QuantBench demos, validation, and benchmarks."""
from __future__ import annotations

import argparse
import json
import time

from quantbench import __version__
from quantbench.data import generate_synthetic_universe, load_prices_csv
from quantbench.engine import BacktestEngine
from quantbench.models import BacktestConfig, CostModel
from quantbench.report import write_tearsheet_html
from quantbench.strategies import (
    DualMovingAverageStrategy,
    VolatilityTargetedMomentumStrategy,
)
from quantbench.validation import parameter_sensitivity_grid, walk_forward_validate


def _default_config(capital: float) -> BacktestConfig:
    return BacktestConfig(
        initial_capital=capital,
        max_margin_pct=0.45,
        max_gross_leverage=2.5,
        execution_lag=1,
        costs=CostModel(
            commission_bps=2.5,
            impact_bps_per_unit_turnover=1.0,
            collateral_yield_annual=0.04,
            borrow_rate_annual=0.12,
            rebalance_deadband_pct=0.10,
        ),
    )


def _cmd_demo(
    *,
    csv_path: str | None,
    days: int,
    capital: float,
    out_html: str | None,
    as_json: bool,
) -> int:
    if csv_path:
        prices = load_prices_csv(csv_path)
        specs = None
    else:
        prices, specs = generate_synthetic_universe(n_days=days, seed=42)

    cfg = _default_config(capital)
    strat = VolatilityTargetedMomentumStrategy(lookback=40, vol_window=20, target_vol=0.16)
    res = BacktestEngine(cfg, specs).run(prices, strat)

    if out_html:
        write_tearsheet_html(res, out_html, title="QuantBench TSMOM Demo")

    if as_json:
        payload = res.metrics.to_dict()
        payload["accounting_residual"] = res.accounting_residual
        print(json.dumps(payload, indent=2))
    else:
        m = res.metrics
        print(
            f"QUANTBENCH DEMO ({m.start_date} .. {m.end_date}, {m.trading_days} bars)\n"
            f"  Equity   : {m.final_equity:,.2f} ({m.total_return_pct:+.2f}%, CAGR {m.cagr_pct:+.2f}%)\n"
            f"  Risk     : Vol {m.annual_vol_pct:.2f}% | MaxDD {m.max_drawdown_pct:.2f}% ({m.max_dd_duration_days}d)\n"
            f"  Ratios   : Sharpe {m.sharpe:.2f} | Sortino {m.sortino:.2f} | Calmar {m.calmar:.2f}\n"
            f"  Costs    : Trades {m.trades_count} | Fees {m.total_fees:,.2f} | Slippage {m.total_slippage:,.2f}\n"
            f"  Residual : {res.accounting_residual:.2e}"
        )
        if out_html:
            print(f"  Report   : {out_html}")
    return 0


def _cmd_walk_forward(*, days: int, capital: float, as_json: bool) -> int:
    prices, specs = generate_synthetic_universe(n_days=days, seed=42)
    cfg = _default_config(capital)
    grid = [
        {"lookback": lb, "vol_window": 20, "target_vol": 0.16}
        for lb in (20, 40, 60, 80)
    ]
    wf = walk_forward_validate(
        prices=prices,
        config=cfg,
        specs=specs,
        param_grid=grid,
        strategy_factory=lambda p: VolatilityTargetedMomentumStrategy(**p),
        train_bars=252,
        test_bars=126,
    )
    if as_json:
        print(
            json.dumps(
                {
                    "folds": len(wf.folds),
                    "mean_is_sharpe": round(wf.mean_is_sharpe, 3),
                    "mean_oos_sharpe": round(wf.mean_oos_sharpe, 3),
                    "oos_to_is_ratio": round(wf.oos_to_is_sharpe_ratio, 3),
                    "stitched_oos": wf.stitched_oos_metrics.to_dict(),
                },
                indent=2,
            )
        )
    else:
        m = wf.stitched_oos_metrics
        print(
            f"QUANTBENCH WALK-FORWARD ({len(wf.folds)} folds)\n"
            f"  Mean IS Sharpe  : {wf.mean_is_sharpe:.2f}\n"
            f"  Mean OOS Sharpe : {wf.mean_oos_sharpe:.2f} (OOS/IS ratio {wf.oos_to_is_sharpe_ratio:.2f})\n"
            f"  Stitched OOS    : CAGR {m.cagr_pct:+.2f}% | Sharpe {m.sharpe:.2f} | MaxDD {m.max_drawdown_pct:.2f}%"
        )
    return 0


def _cmd_sensitivity(*, days: int, capital: float, as_json: bool) -> int:
    prices, specs = generate_synthetic_universe(n_days=days, seed=42)
    cfg = _default_config(capital)
    fasts = [10, 20, 30]
    slows = [50, 70, 90]
    cells = parameter_sensitivity_grid(
        prices=prices,
        config=cfg,
        specs=specs,
        x_values=fasts,
        y_values=slows,
        strategy_factory=lambda f, s: DualMovingAverageStrategy(fast_window=f, slow_window=s),
    )
    if as_json:
        print(
            json.dumps(
                [
                    {
                        "fast": c.param_x,
                        "slow": c.param_y,
                        "sharpe": round(c.sharpe, 3),
                        "cagr_pct": round(c.cagr_pct, 2),
                        "max_dd_pct": round(c.max_dd_pct, 2),
                    }
                    for c in cells
                ],
                indent=2,
            )
        )
    else:
        print("QUANTBENCH 2D SENSITIVITY (fast_window x slow_window -> Sharpe / CAGR / MaxDD):")
        for c in cells:
            print(
                f"  fast={c.param_x:2d} slow={c.param_y:2d} -> "
                f"Sharpe {c.sharpe:+.2f} | CAGR {c.cagr_pct:+.2f}% | MaxDD {c.max_dd_pct:.2f}%"
            )
    return 0


def _cmd_benchmark(*, days: int, runs: int, as_json: bool) -> int:
    prices, specs = generate_synthetic_universe(n_days=days, seed=42)
    cfg = _default_config(100_000.0)
    strat = VolatilityTargetedMomentumStrategy(lookback=40, vol_window=20, target_vol=0.16)
    engine = BacktestEngine(cfg, specs)

    t0 = time.perf_counter()
    last_res = None
    for _ in range(runs):
        last_res = engine.run(prices, strat)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_run_ms = elapsed_ms / max(runs, 1)
    bars_per_sec = (days * runs) / (elapsed_ms / 1000.0) if elapsed_ms > 0 else 0.0

    report = {
        "bars_per_run": days,
        "assets": len(prices.columns),
        "runs": runs,
        "total_ms": round(elapsed_ms, 2),
        "avg_run_ms": round(per_run_ms, 2),
        "throughput_bars_per_sec": round(bars_per_sec, 1),
        "accounting_residual": last_res.accounting_residual if last_res else 0.0,
    }
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"QUANTBENCH BENCHMARK ({runs} runs x {days} bars x {len(prices.columns)} assets)\n"
            f"  Avg backtest : {report['avg_run_ms']:.2f} ms/run "
            f"({report['throughput_bars_per_sec']:,.1f} bars/s)\n"
            f"  Residual     : {report['accounting_residual']:.2e}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantbench",
        description="Event-driven portfolio backtester and walk-forward validation CLI.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run TSMOM backtest on CSV or synthetic multi-regime data")
    p_demo.add_argument("--csv", default=None, help="Optional wide close-price CSV file")
    p_demo.add_argument("--days", type=int, default=756, help="Synthetic business days (default 756)")
    p_demo.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    p_demo.add_argument("--out", default=None, help="Optional HTML tearsheet output path")
    p_demo.add_argument("--json", action="store_true", help="Emit JSON output")

    p_wf = sub.add_parser("walk-forward", help="Run rolling walk-forward validation")
    p_wf.add_argument("--days", type=int, default=1008, help="Synthetic business days")
    p_wf.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    p_wf.add_argument("--json", action="store_true", help="Emit JSON output")

    p_sens = sub.add_parser("sensitivity", help="Run 2D parameter sensitivity grid")
    p_sens.add_argument("--days", type=int, default=756, help="Synthetic business days")
    p_sens.add_argument("--capital", type=float, default=100_000.0, help="Initial capital")
    p_sens.add_argument("--json", action="store_true", help="Emit JSON output")

    p_bench = sub.add_parser("benchmark", help="Measure simulation throughput")
    p_bench.add_argument("--days", type=int, default=1008, help="Bars per run")
    p_bench.add_argument("--runs", type=int, default=20, help="Number of repeated runs")
    p_bench.add_argument("--json", action="store_true", help="Emit JSON output")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(
            csv_path=args.csv,
            days=args.days,
            capital=args.capital,
            out_html=args.out,
            as_json=args.json,
        )
    if args.command == "walk-forward":
        return _cmd_walk_forward(days=args.days, capital=args.capital, as_json=args.json)
    if args.command == "sensitivity":
        return _cmd_sensitivity(days=args.days, capital=args.capital, as_json=args.json)
    if args.command == "benchmark":
        return _cmd_benchmark(days=args.days, runs=args.runs, as_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
