# QuantBench

[![CI](https://img.shields.io/github/actions/workflow/status/Mark423643/quantbench/ci.yml?branch=main&style=flat-square)](https://github.com/Mark423643/quantbench/actions)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg?style=flat-square)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=flat-square)](LICENSE)

Event-driven multi-asset portfolio backtester and anti-overfitting validation library built on `NumPy` and `pandas`.

Most naive vectorized backtests ignore integer lot rounding, post-fee margin constraints, spread/impact slippage, and lookahead leakage. QuantBench enforces bar-by-bar execution with strict lag queues, post-cost margin caps, exact cash-flow accounting (`residual < 1e-9`), rolling walk-forward validation, 2D sensitivity grids, and zero-dependency SVG/HTML tearsheets.

![QuantBench Institutional HTML Tearsheet](docs/screenshots/tearsheet.png)

## Architecture

```text
Price panel (CSV or synthetic multi-regime DataFrame)
   |
   v
BacktestEngine (engine.py)
   1. Mark-to-market open integer positions from t-1 -> t
   2. Accrue daily collateral yield and deduct margin-shortfall borrow cost
   3. Pass strictly truncated prices[:t+1] to Strategy.compute_weights()
   4. Pop delayed target weights from execution_lag FIFO queue (default lag=1)
   5. Enforce allow_short, max_gross_leverage, integer lot_size, rebalance deadband,
      and post-fee max_margin_pct cap
   6. Execute fills via CostModel (commission + fixed/min fee + half-spread + impact)
   |
   v
Outputs & Anti-Overfitting Diagnostics
   - BacktestResult: daily equity/drawdown/margin curves, TradeRecords, residual check
   - metrics.py:     CAGR, Sharpe, Sortino, Calmar, MaxDD/duration, Ulcer, VaR/CVaR 95%
   - validation.py:  rolling walk-forward IS/OOS splits + 2D parameter sensitivity matrix
   - report.py:      self-contained Alpine Ivory & Pine-Teal HTML tearsheet with inline SVG charts
```

### Exact Accounting Identity

Every run independently verifies that final equity reconciles to cumulative mark-to-market PnL, financing, and explicit execution drag:

```text
final_equity == initial_capital + cum_mtm_pnl + cum_collateral_yield
                - cum_borrow_cost - cum_fees - cum_slippage
```

Both the accounting identity (`abs(residual) < 1e-8`) and strict zero-lookahead invariance (mutating future prices after cutoff bar `T` leaves bars `<= T` bit-for-bit identical) are verified in `tests/test_engine.py`.

## Quickstart

```bash
git clone https://github.com/Mark423643/quantbench.git
cd quantbench
uv sync --extra dev

# Run a 3-year multi-asset TSMOM demo and generate a standalone SVG/HTML tearsheet
uv run quantbench demo --days 756 --out reports/tearsheet.html

# Run rolling 6-fold walk-forward validation (252d train / 126d OOS test)
uv run quantbench walk-forward --days 1008

# Run 2D parameter sensitivity sweep (fast_window x slow_window)
uv run quantbench sensitivity --days 756

# Run simulation throughput benchmark
uv run quantbench benchmark --days 1008 --runs 20
```

## Python API

```python
from quantbench.data import generate_synthetic_universe
from quantbench.engine import BacktestEngine
from quantbench.models import BacktestConfig, CostModel
from quantbench.report import write_tearsheet_html
from quantbench.strategies import VolatilityTargetedMomentumStrategy

prices, specs = generate_synthetic_universe(n_days=756, seed=42)

config = BacktestConfig(
    initial_capital=100_000.0,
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

strategy = VolatilityTargetedMomentumStrategy(lookback=40, vol_window=20, target_vol=0.16)
result = BacktestEngine(config, specs).run(prices, strategy)

print(result.metrics.to_dict())
print(f"Accounting residual: {result.accounting_residual:.2e}")
write_tearsheet_html(result, "reports/tsmom_tearsheet.html")
```

To plug in a custom strategy, implement a single method matching the `Strategy` protocol:

```python
import pandas as pd

class MyStrategy:
    def compute_weights(self, history: pd.DataFrame) -> dict[str, float]:
        # `history` contains strictly bars observed up to the current bar.
        return {col: 0.25 for col in history.columns}
```

## Benchmark and Tests

Measured locally on Python 3.14 (`uv run quantbench benchmark --days 1008 --runs 20`, 4 assets x 1,008 trading days bar-by-bar with integer lots, dynamic margin cap, and fill ledger):

- Average backtest time: `~193 ms/run` (`~5,230 bars/s`)
- Accounting residual: `< 1e-9`

Run lint and all `22` unit and integration tests:

```bash
uv run ruff check src tests
uv run pytest -v
```

## Project Layout

```text
src/quantbench/
  models.py      AssetSpec, CostModel, BacktestConfig, TradeRecord, BacktestMetrics
  costs.py       Integer lot rounding, half-spread + turnover-impact slippage, fees
  metrics.py     Sharpe, Sortino, Calmar, MaxDD/duration, Ulcer Index, VaR/CVaR 95%
  engine.py      Bar-by-bar simulator with execution_lag queue and post-fee margin gate
  strategies.py  BuyAndHold, DualMovingAverage, VolatilityTargetedMomentum baselines
  validation.py  Rolling walk-forward validation and 2D sensitivity surface sweep
  report.py      Zero-dependency HTML + inline SVG tearsheet generator
  data.py        CSV price loader and deterministic multi-regime synthetic generator
  cli.py         CLI subcommands (demo, walk-forward, sensitivity, benchmark)
tests/           22 tests covering accounting identity, zero-lookahead, costs, and CLI
```

## License

[MIT](LICENSE)
