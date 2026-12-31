"""Zero-dependency self-contained HTML + inline SVG tearsheet generator."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np

from quantbench.models import BacktestResult


def _polyline_points(
    values: np.ndarray,
    *,
    width: float,
    height: float,
    pad: float = 16.0,
) -> str:
    n = values.size
    if n == 0:
        return ""
    v_min = float(np.min(values))
    v_max = float(np.max(values))
    span = v_max - v_min if (v_max - v_min) > 1e-12 else 1.0
    xs = np.linspace(pad, width - pad, n) if n > 1 else np.array([pad])
    ys = height - pad - ((values - v_min) / span) * (height - 2.0 * pad)
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))


def render_tearsheet_html(result: BacktestResult, *, title: str = "QuantBench Tearsheet") -> str:
    """Render a standalone HTML report with inline SVG equity and underwater drawdown charts."""
    m = result.metrics
    eq = result.equity_curve["equity"].to_numpy(dtype=float)
    dd = result.equity_curve["drawdown"].to_numpy(dtype=float) * 100.0

    eq_pts = _polyline_points(eq, width=820.0, height=220.0)
    dd_pts = _polyline_points(dd, width=820.0, height=130.0)

    safe_title = html.escape(title)
    rows = [
        ("Period", f"{m.start_date} to {m.end_date} ({m.trading_days} bars)"),
        ("Final Equity", f"{m.final_equity:,.2f} (from {m.initial_capital:,.2f})"),
        ("Total Return / CAGR", f"{m.total_return_pct:+.2f}% / {m.cagr_pct:+.2f}%"),
        ("Annual Volatility", f"{m.annual_vol_pct:.2f}%"),
        ("Sharpe / Sortino / Calmar", f"{m.sharpe:.2f} / {m.sortino:.2f} / {m.calmar:.2f}"),
        ("Max Drawdown / Duration", f"{m.max_drawdown_pct:.2f}% ({m.max_dd_duration_days} days)"),
        ("Ulcer Index", f"{m.ulcer_index:.2f}"),
        ("Daily VaR 95% / CVaR 95%", f"{m.var_95_daily_pct:.2f}% / {m.cvar_95_daily_pct:.2f}%"),
        ("Win Rate / Profit Factor", f"{m.win_rate_daily_pct:.1f}% / {m.profit_factor:.2f}"),
        ("Trades / Annual Turnover", f"{m.trades_count} / {m.annual_turnover:.2f}x"),
        ("Fees / Slippage Drag", f"{m.total_fees:,.2f} / {m.total_slippage:,.2f}"),
        ("Avg / Peak Margin", f"{m.avg_margin_pct:.1f}% / {m.peak_margin_pct:.1f}%"),
        ("Accounting Residual", f"{result.accounting_residual:.2e}"),
    ]
    table_rows = "\n".join(
        f"<tr><td>{html.escape(k)}</td><td><code>{html.escape(v)}</code></td></tr>"
        for k, v in rows
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{safe_title}</title>
<style>
  body {{ font-family: ui-sans-serif, system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 24px auto; max-width: 900px; padding: 0 16px; }}
  h1, h2 {{ font-weight: 600; color: #f0f6fc; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin: 16px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #21262d; }}
  td:last-child {{ text-align: right; }}
  svg {{ width: 100%; height: auto; display: block; background: #0d1117; border-radius: 6px; }}
</style>
</head>
<body>
  <h1>{safe_title}</h1>
  <div class="card">
    <h2>Equity Curve</h2>
    <svg viewBox="0 0 820 220" role="img" aria-label="Equity curve">
      <polyline fill="none" stroke="#58a6ff" stroke-width="2" points="{eq_pts}" />
    </svg>
  </div>
  <div class="card">
    <h2>Underwater Drawdown (%)</h2>
    <svg viewBox="0 0 820 130" role="img" aria-label="Underwater drawdown">
      <polyline fill="none" stroke="#f85149" stroke-width="2" points="{dd_pts}" />
    </svg>
  </div>
  <div class="card">
    <h2>Summary Metrics</h2>
    <table>{table_rows}</table>
  </div>
</body>
</html>
"""


def write_tearsheet_html(
    result: BacktestResult,
    output_path: str | Path,
    *,
    title: str = "QuantBench Tearsheet",
) -> Path:
    """Write rendered HTML tearsheet to disk and return its resolved Path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_tearsheet_html(result, title=title), encoding="utf-8")
    return out.resolve()
