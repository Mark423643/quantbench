"""Zero-dependency self-contained HTML + inline SVG tearsheet generator."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from quantbench.models import BacktestResult


def _format_date_label(idx_val: object) -> str:
    if isinstance(idx_val, pd.Timestamp):
        return idx_val.strftime("%Y-%m-%d")
    return str(idx_val)[:10]


def _format_compact_number(value: float) -> str:
    abs_v = abs(value)
    if abs_v >= 1_000_000.0:
        return f"{value / 1_000_000.0:,.2f}M"
    if abs_v >= 10_000.0:
        return f"{value / 1_000.0:,.1f}k"
    return f"{value:,.0f}"


def _build_equity_svg(
    values: np.ndarray,
    dates: list[str],
    initial_capital: float,
    *,
    width: float = 960.0,
    height: float = 256.0,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 70.0, 26.0, 24.0, 32.0
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = values.size

    if n == 0:
        return (
            f'<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="Equity curve">'
            '<polyline fill="none" stroke="#16654E" stroke-width="2" points="" />'
            "</svg>"
        )

    v_min = float(min(np.min(values), initial_capital))
    v_max = float(max(np.max(values), initial_capital))
    raw_span = v_max - v_min
    margin = raw_span * 0.08 if raw_span > 1e-9 else max(1.0, abs(v_max) * 0.05)
    y_lo = v_min - margin
    y_hi = v_max + margin
    span = y_hi - y_lo

    xs = np.linspace(pad_l, pad_l + plot_w, n) if n > 1 else np.array([pad_l])
    ys = pad_t + plot_h - ((values - y_lo) / span) * plot_h
    base_y = pad_t + plot_h

    line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    area_pts = f"{xs[0]:.1f},{base_y:.1f} {line_pts} {xs[-1]:.1f},{base_y:.1f}"

    grid_parts: list[str] = []
    for i in range(5):
        frac = i / 4.0
        val = y_lo + span * (1.0 - frac)
        gy = pad_t + plot_h * frac
        stroke = "#D0D4DC" if i == 4 else "#E2E5EA"
        grid_parts.append(
            f'<line x1="{pad_l:.1f}" y1="{gy:.1f}" x2="{width - pad_r:.1f}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
        )
        grid_parts.append(
            f'<text x="{pad_l - 10:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" '
            f'fill="#4A4F57" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">'
            f"{html.escape(_format_compact_number(val))}</text>"
        )

    # Initial capital baseline
    init_y = pad_t + plot_h - ((initial_capital - y_lo) / span) * plot_h
    baseline_svg = (
        f'<line x1="{pad_l:.1f}" y1="{init_y:.1f}" x2="{width - pad_r:.1f}" y2="{init_y:.1f}" '
        f'stroke="#737880" stroke-width="1.2" stroke-dasharray="4 4" />'
    )

    # X-axis date ticks
    x_ticks: list[str] = []
    tick_count = min(5, n)
    tick_indices = np.linspace(0, n - 1, tick_count, dtype=int) if tick_count > 1 else np.array([0])
    for idx_pos, idx in enumerate(tick_indices):
        tx = float(xs[idx])
        anchor = "start" if idx_pos == 0 else ("end" if idx_pos == len(tick_indices) - 1 else "middle")
        lbl = dates[int(idx)] if int(idx) < len(dates) else ""
        x_ticks.append(
            f'<text x="{tx:.1f}" y="{height - 9:.1f}" text-anchor="{anchor}" '
            f'fill="#4A4F57" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">'
            f"{html.escape(lbl)}</text>"
        )

    # Peak & final markers
    peak_idx = int(np.argmax(values))
    px, py = float(xs[peak_idx]), float(ys[peak_idx])
    fx, fy = float(xs[-1]), float(ys[-1])
    peak_anchor = "end" if px > pad_l + plot_w * 0.72 else "start"
    peak_dx = -8.0 if peak_anchor == "end" else 8.0
    peak_label = f"Peak {values[peak_idx]:,.0f}"
    if peak_idx < len(dates):
        peak_label += f" ({dates[peak_idx]})"

    markers_svg = (
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="#FFFFFF" stroke="#16654E" stroke-width="2" />'
        f'<text x="{px + peak_dx:.1f}" y="{max(14.0, py - 7.0):.1f}" text-anchor="{peak_anchor}" '
        f'fill="#16654E" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" font-weight="600">'
        f"{html.escape(peak_label)}</text>"
        f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="4" fill="#16654E" stroke="#FFFFFF" stroke-width="1.5" />'
    )

    return f"""<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="Equity curve">
  <defs>
    <linearGradient id="qb-eq-grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#16654E" stop-opacity="0.18" />
      <stop offset="100%" stop-color="#16654E" stop-opacity="0.01" />
    </linearGradient>
  </defs>
  {"".join(grid_parts)}
  {baseline_svg}
  <polygon fill="url(#qb-eq-grad)" points="{area_pts}" />
  <polyline fill="none" stroke="#16654E" stroke-width="2.1" stroke-linejoin="round" stroke-linecap="round" points="{line_pts}" />
  {markers_svg}
  {"".join(x_ticks)}
</svg>"""


def _build_drawdown_svg(
    dd_pct: np.ndarray,
    dates: list[str],
    *,
    width: float = 960.0,
    height: float = 158.0,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 70.0, 26.0, 16.0, 30.0
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = dd_pct.size

    if n == 0:
        return (
            f'<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="Underwater drawdown">'
            '<polyline fill="none" stroke="#A83901" stroke-width="1.8" points="" />'
            "</svg>"
        )

    min_dd = float(min(0.0, np.min(dd_pct)))
    y_lo = min_dd * 1.15 if min_dd < -1e-6 else -1.0
    y_hi = 0.0
    span = y_hi - y_lo

    xs = np.linspace(pad_l, pad_l + plot_w, n) if n > 1 else np.array([pad_l])
    ys = pad_t + ((y_hi - dd_pct) / span) * plot_h
    zero_y = pad_t

    line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
    area_pts = f"{xs[0]:.1f},{zero_y:.1f} {line_pts} {xs[-1]:.1f},{zero_y:.1f}"

    grid_parts: list[str] = []
    for i in range(4):
        frac = i / 3.0
        val = y_hi - span * frac
        gy = pad_t + plot_h * frac
        stroke = "#737880" if i == 0 else "#E2E5EA"
        sw = "1.2" if i == 0 else "1"
        grid_parts.append(
            f'<line x1="{pad_l:.1f}" y1="{gy:.1f}" x2="{width - pad_r:.1f}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" />'
        )
        grid_parts.append(
            f'<text x="{pad_l - 10:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" '
            f'fill="#4A4F57" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">'
            f"{val:.1f}%</text>"
        )

    x_ticks: list[str] = []
    tick_count = min(5, n)
    tick_indices = np.linspace(0, n - 1, tick_count, dtype=int) if tick_count > 1 else np.array([0])
    for idx_pos, idx in enumerate(tick_indices):
        tx = float(xs[idx])
        anchor = "start" if idx_pos == 0 else ("end" if idx_pos == len(tick_indices) - 1 else "middle")
        lbl = dates[int(idx)] if int(idx) < len(dates) else ""
        x_ticks.append(
            f'<text x="{tx:.1f}" y="{height - 8:.1f}" text-anchor="{anchor}" '
            f'fill="#4A4F57" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">'
            f"{html.escape(lbl)}</text>"
        )

    trough_idx = int(np.argmin(dd_pct))
    tx, ty = float(xs[trough_idx]), float(ys[trough_idx])
    trough_anchor = "end" if tx > pad_l + plot_w * 0.68 else "start"
    trough_dx = -8.0 if trough_anchor == "end" else 8.0
    trough_label = f"Max DD {dd_pct[trough_idx]:.2f}%"
    if trough_idx < len(dates):
        trough_label += f" ({dates[trough_idx]})"

    marker_svg = (
        f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="3.5" fill="#A83901" stroke="#FFFFFF" stroke-width="1.5" />'
        f'<text x="{tx + trough_dx:.1f}" y="{min(pad_t + plot_h - 4.0, ty + 14.0):.1f}" text-anchor="{trough_anchor}" '
        f'fill="#A83901" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11" font-weight="600">'
        f"{html.escape(trough_label)}</text>"
    )

    return f"""<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="Underwater drawdown">
  <defs>
    <linearGradient id="qb-dd-grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#A83901" stop-opacity="0.06" />
      <stop offset="100%" stop-color="#A83901" stop-opacity="0.24" />
    </linearGradient>
  </defs>
  {"".join(grid_parts)}
  <polygon fill="url(#qb-dd-grad)" points="{area_pts}" />
  <polyline fill="none" stroke="#A83901" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" points="{line_pts}" />
  {marker_svg}
  {"".join(x_ticks)}
</svg>"""


def _render_ledger_rows(rows: list[tuple[str, str]]) -> str:
    return "\n".join(
        f'<tr><td class="ledger-k">{html.escape(k)}</td>'
        f'<td class="ledger-v">{html.escape(v)}</td></tr>'
        for k, v in rows
    )


def render_tearsheet_html(result: BacktestResult, *, title: str = "QuantBench Tearsheet") -> str:
    """Render a standalone Swiss-precision institutional HTML tearsheet with inline SVG charts."""
    m = result.metrics
    eq = result.equity_curve["equity"].to_numpy(dtype=float)
    dd = result.equity_curve["drawdown"].to_numpy(dtype=float) * 100.0
    dates = [_format_date_label(idx) for idx in result.equity_curve.index]

    eq_svg = _build_equity_svg(eq, dates, m.initial_capital)
    dd_svg = _build_drawdown_svg(dd, dates)

    safe_title = html.escape(title)
    ret_cls = "emerald" if m.total_return_pct >= 0 else "papaya"
    sharpe_cls = "emerald" if m.sharpe >= 1.0 else ("papaya" if m.sharpe < 0 else "")
    accounting_ok = abs(result.accounting_residual) < 1e-6
    audit_cls = "emerald" if accounting_ok else "papaya"
    audit_label = (
        f"Accounting Verified · Δ {result.accounting_residual:.1e}"
        if accounting_ok
        else f"Accounting Warning · Δ {result.accounting_residual:.1e}"
    )

    perf_rows = [
        ("Evaluation Period", f"{m.start_date} → {m.end_date} ({m.trading_days} bars)"),
        ("Total Return / CAGR", f"{m.total_return_pct:+.2f}% / {m.cagr_pct:+.2f}%"),
        ("Annualized Volatility", f"{m.annual_vol_pct:.2f}%"),
        ("Sharpe / Sortino / Calmar", f"{m.sharpe:.2f} / {m.sortino:.2f} / {m.calmar:.2f}"),
        ("Max Drawdown / Duration", f"{m.max_drawdown_pct:.2f}% ({m.max_dd_duration_days} days)"),
        ("Ulcer Index", f"{m.ulcer_index:.2f}"),
        ("Daily VaR 95% / CVaR 95%", f"{m.var_95_daily_pct:.2f}% / {m.cvar_95_daily_pct:.2f}%"),
    ]
    exec_rows = [
        ("Final / Initial Equity", f"{m.final_equity:,.2f} / {m.initial_capital:,.2f}"),
        ("Daily Win Rate / Profit Factor", f"{m.win_rate_daily_pct:.1f}% / {m.profit_factor:.2f}"),
        ("Executed Trades / Turnover", f"{m.trades_count:,} / {m.annual_turnover:.2f}x"),
        ("Total Fees / Slippage Drag", f"{m.total_fees:,.2f} / {m.total_slippage:,.2f}"),
        ("Collateral Yield / Borrow Cost", f"{m.total_collateral_yield:,.2f} / {m.total_borrow_cost:,.2f}"),
        ("Average / Peak Margin Used", f"{m.avg_margin_pct:.1f}% / {m.peak_margin_pct:.1f}%"),
        ("Cash-Equity Accounting Residual", f"{result.accounting_residual:.2e}"),
    ]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='6' fill='%2314171A'/%3E%3Crect x='6' y='7' width='8' height='8' rx='2' fill='%23A83901'/%3E%3Crect x='6' y='20' width='20' height='5' rx='1.5' fill='%2316654E'/%3E%3C/svg%3E">
<title>{safe_title}</title>
<style>
  :root {{
    --surface: #F7F8FA;
    --surface-lowest: #FFFFFF;
    --surface-low: #F1F3F6;
    --ink: #14171A;
    --ink-muted: #4A4F57;
    --border: #D0D4DC;
    --gridline: #E2E5EA;
    --emerald: #16654E;
    --emerald-bg: #E1F2EC;
    --emerald-ink: #0E4736;
    --papaya: #A83901;
    --papaya-bg: #FCE8DF;
    --papaya-ink: #631E00;
    --font-sans: "Instrument Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --font-mono: "Source Code Pro", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  *, *::before, *::after {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 20px 24px 36px;
    background: var(--surface);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 13.5px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }}
  .sheet {{
    max-width: 1160px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .panel {{
    background: var(--surface-lowest);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }}
  .header-bar {{
    padding: 18px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .brand-row {{
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .brand-mark {{
    width: 11px;
    height: 11px;
    border-radius: 2px;
    background: var(--papaya);
    flex-shrink: 0;
  }}
  h1 {{
    margin: 0;
    font-size: 20px;
    font-weight: 650;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .subtitle {{
    margin-top: 2px;
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--ink-muted);
    font-variant-numeric: tabular-nums;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 4px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.02em;
    font-variant-numeric: tabular-nums;
  }}
  .pill.emerald {{ background: var(--emerald-bg); color: var(--emerald-ink); }}
  .pill.papaya {{ background: var(--papaya-bg); color: var(--papaya-ink); }}
  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
  }}
  .kpi-cell {{
    padding: 18px 22px;
    border-right: 1px solid var(--gridline);
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .kpi-cell:last-child {{ border-right: 0; }}
  .micro {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--ink-muted);
  }}
  .kpi-val {{
    font-family: var(--font-mono);
    font-size: 26px;
    font-weight: 600;
    line-height: 30px;
    letter-spacing: -0.02em;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
  }}
  .kpi-sub {{
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--ink-muted);
    font-variant-numeric: tabular-nums;
  }}
  .emerald {{ color: var(--emerald); }}
  .papaya {{ color: var(--papaya); }}
  .chart-panel {{
    padding: 18px 24px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .panel-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  h2 {{
    margin: 0;
    font-size: 15.5px;
    font-weight: 650;
    letter-spacing: -0.01em;
    color: var(--ink);
  }}
  .panel-meta {{
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--ink-muted);
    font-variant-numeric: tabular-nums;
  }}
  svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .ledger-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }}
  .ledger-card {{
    padding: 18px 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  td {{
    padding: 8px 0;
    border-bottom: 1px solid var(--gridline);
  }}
  tr:last-child td {{ border-bottom: 0; }}
  .ledger-k {{ color: var(--ink-muted); }}
  .ledger-v {{
    text-align: right;
    font-family: var(--font-mono);
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
  }}
  .footer-note {{
    display: flex;
    justify-content: space-between;
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--ink-muted);
    padding: 0 4px;
  }}
  @media (max-width: 860px) {{
    .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .kpi-cell:nth-child(2) {{ border-right: 0; }}
    .kpi-cell:nth-child(1), .kpi-cell:nth-child(2) {{ border-bottom: 1px solid var(--gridline); }}
    .ledger-grid {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .panel {{ break-inside: avoid; }}
  }}
</style>
</head>
<body>
  <div class="sheet">
    <header class="panel header-bar">
      <div class="brand-row">
        <span class="brand-mark" aria-hidden="true"></span>
        <div>
          <h1>{safe_title}</h1>
          <div class="subtitle">{html.escape(m.start_date)} → {html.escape(m.end_date)} · {m.trading_days:,} trading bars · {m.trades_count:,} fills</div>
        </div>
      </div>
      <span class="pill {audit_cls}">{html.escape(audit_label)}</span>
    </header>

    <section class="panel kpi-strip" aria-label="Headline performance metrics">
      <div class="kpi-cell">
        <span class="micro">Total Return</span>
        <span class="kpi-val {ret_cls}">{m.total_return_pct:+.2f}%</span>
        <span class="kpi-sub">CAGR {m.cagr_pct:+.2f}%</span>
      </div>
      <div class="kpi-cell">
        <span class="micro">Sharpe Ratio</span>
        <span class="kpi-val {sharpe_cls}">{m.sharpe:.2f}</span>
        <span class="kpi-sub">Sortino {m.sortino:.2f} · Calmar {m.calmar:.2f}</span>
      </div>
      <div class="kpi-cell">
        <span class="micro">Max Drawdown</span>
        <span class="kpi-val papaya">{m.max_drawdown_pct:.2f}%</span>
        <span class="kpi-sub">{m.max_dd_duration_days} days · Ulcer {m.ulcer_index:.2f}</span>
      </div>
      <div class="kpi-cell">
        <span class="micro">Final Equity</span>
        <span class="kpi-val">{m.final_equity:,.2f}</span>
        <span class="kpi-sub">from {m.initial_capital:,.2f} · Vol {m.annual_vol_pct:.1f}%</span>
      </div>
    </section>

    <section class="panel chart-panel">
      <div class="panel-head">
        <h2>Equity Curve</h2>
        <span class="panel-meta">Baseline {m.initial_capital:,.0f} · Peak {float(np.max(eq)) if eq.size else m.initial_capital:,.0f} · Final {m.final_equity:,.0f}</span>
      </div>
      {eq_svg}
    </section>

    <section class="panel chart-panel">
      <div class="panel-head">
        <h2>Underwater Drawdown</h2>
        <span class="panel-meta">Max DD {m.max_drawdown_pct:.2f}% · Longest underwater {m.max_dd_duration_days} bars · Daily CVaR 95% {m.cvar_95_daily_pct:.2f}%</span>
      </div>
      {dd_svg}
    </section>

    <section class="ledger-grid">
      <div class="panel ledger-card">
        <h2>Performance &amp; Risk Summary</h2>
        <table>{_render_ledger_rows(perf_rows)}</table>
      </div>
      <div class="panel ledger-card">
        <h2>Execution, Costs &amp; Accounting</h2>
        <table>{_render_ledger_rows(exec_rows)}</table>
      </div>
    </section>

    <footer class="footer-note">
      <span>QuantBench · Deterministic Multi-Asset Research Engine</span>
      <span>Self-contained zero-dependency SVG report</span>
    </footer>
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
