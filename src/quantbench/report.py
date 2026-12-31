"""Zero-dependency self-contained HTML + inline SVG tearsheet generator."""
from __future__ import annotations

import html
import json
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


def _find_max_dd_window(dd_pct: np.ndarray) -> tuple[int, int, int]:
    """Return (peak_idx, trough_idx, recovery_idx) for the deepest drawdown episode."""
    n = dd_pct.size
    if n == 0:
        return 0, 0, 0
    trough_idx = int(np.argmin(dd_pct))
    peak_idx = trough_idx
    while peak_idx > 0 and dd_pct[peak_idx] < -1e-9:
        peak_idx -= 1
    recovery_idx = trough_idx
    while recovery_idx < n - 1 and dd_pct[recovery_idx] < -1e-9:
        recovery_idx += 1
    return peak_idx, trough_idx, recovery_idx


def _build_joined_svg(
    eq: np.ndarray,
    dd_pct: np.ndarray,
    dates: list[str],
    initial_capital: float,
    *,
    width: float = 1120.0,
    eq_height: float = 296.0,
    dd_height: float = 128.0,
    gap: float = 28.0,
) -> tuple[str, dict[str, object]]:
    """Build a crisp joined two-panel Alpine Pine-Teal / Bordeaux SVG sharing one time axis."""
    pad_l, pad_r, pad_t, pad_b = 16.0, 74.0, 24.0, 30.0
    total_h = pad_t + eq_height + gap + dd_height + pad_b
    plot_w = width - pad_l - pad_r
    eq_top = pad_t
    eq_bot = eq_top + eq_height
    dd_top = eq_bot + gap
    dd_bot = dd_top + dd_height
    n = eq.size

    if n == 0:
        svg = (
            f'<svg id="qb-chart" viewBox="0 0 {width:.0f} {total_h:.0f}" role="img" '
            f'aria-label="Equity curve and underwater drawdown">'
            f'<polyline fill="none" stroke="#0F5C4D" stroke-width="2.4" points="" />'
            f"</svg>"
        )
        return svg, {}

    v_min = float(min(np.min(eq), initial_capital))
    v_max = float(max(np.max(eq), initial_capital))
    raw_span = v_max - v_min
    margin = raw_span * 0.08 if raw_span > 1e-9 else max(1.0, abs(v_max) * 0.05)
    y_lo, y_hi = v_min - margin, v_max + margin
    eq_span = y_hi - y_lo

    min_dd = float(min(0.0, np.min(dd_pct)))
    dd_lo = min_dd * 1.15 if min_dd < -1e-6 else -1.0
    dd_span = -dd_lo

    xs = np.linspace(pad_l, pad_l + plot_w, n) if n > 1 else np.array([pad_l])
    eq_ys = eq_top + eq_height - ((eq - y_lo) / eq_span) * eq_height
    dd_ys = dd_top + ((0.0 - dd_pct) / dd_span) * dd_height

    # Log-scale Y coordinates for interactive Linear/Log switch
    safe_eq = np.maximum(eq, 1e-6)
    log_vals = np.log(safe_eq)
    log_lo = float(min(np.min(log_vals), np.log(max(initial_capital, 1e-6))))
    log_hi = float(max(np.max(log_vals), np.log(max(initial_capital, 1e-6))))
    log_margin = (log_hi - log_lo) * 0.08 if (log_hi - log_lo) > 1e-9 else 0.05
    log_lo -= log_margin
    log_hi += log_margin
    eq_ys_log = eq_top + eq_height - ((log_vals - log_lo) / (log_hi - log_lo)) * eq_height

    eq_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, eq_ys, strict=True))
    eq_pts_log = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, eq_ys_log, strict=True))
    eq_area = f"{xs[0]:.1f},{eq_bot:.1f} {eq_pts} {xs[-1]:.1f},{eq_bot:.1f}"
    eq_area_log = f"{xs[0]:.1f},{eq_bot:.1f} {eq_pts_log} {xs[-1]:.1f},{eq_bot:.1f}"
    dd_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, dd_ys, strict=True))
    dd_area = f"{xs[0]:.1f},{dd_top:.1f} {dd_pts} {xs[-1]:.1f},{dd_top:.1f}"

    # Soft blush highlight band for the deepest drawdown window
    pk_i, tr_i, rec_i = _find_max_dd_window(dd_pct)
    band_x1, band_x2 = float(xs[pk_i]), float(xs[rec_i])
    band_w = max(2.0, band_x2 - band_x1)
    tr_x, tr_y = float(xs[tr_i]), float(dd_ys[tr_i])
    tr_date = dates[tr_i] if tr_i < len(dates) else ""
    band_label = f"Max DD {dd_pct[tr_i]:.2f}% ({tr_date})"
    band_svg = ""
    if min_dd < -0.5:
        lbl_x = min(pad_l + plot_w - 8.0, max(pad_l + 8.0, band_x1 + 8.0))
        lbl_anchor = "end" if lbl_x > pad_l + plot_w * 0.72 else "start"
        band_svg = (
            f'<rect x="{band_x1:.1f}" y="{eq_top:.1f}" width="{band_w:.1f}" '
            f'height="{dd_bot - eq_top:.1f}" rx="4" fill="#C23045" fill-opacity="0.065" />'
            f'<text x="{lbl_x:.1f}" y="{eq_top + 15:.1f}" text-anchor="{lbl_anchor}" '
            f'fill="#9E2235" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="11" font-weight="600">{html.escape(band_label)}</text>'
        )

    eq_grid: list[str] = []
    for i in range(5):
        frac = i / 4.0
        val = y_lo + eq_span * (1.0 - frac)
        gy = eq_top + eq_height * frac
        stroke = "#D8D5CC" if i == 4 else "#ECEAE3"
        eq_grid.append(
            f'<line x1="{pad_l:.1f}" y1="{gy:.1f}" x2="{pad_l + plot_w:.1f}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
        )
        eq_grid.append(
            f'<text class="eq-ytick" data-idx="{i}" x="{pad_l + plot_w + 10:.1f}" y="{gy + 3.5:.1f}" '
            f'text-anchor="start" fill="#6B706C" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" '
            f'font-size="11">{html.escape(_format_compact_number(val))}</text>'
        )

    init_y = eq_top + eq_height - ((initial_capital - y_lo) / eq_span) * eq_height
    init_y_log = eq_top + eq_height - ((np.log(max(initial_capital, 1e-6)) - log_lo) / (log_hi - log_lo)) * eq_height
    base_line = (
        f'<line id="qb-base-line" x1="{pad_l:.1f}" y1="{init_y:.1f}" x2="{pad_l + plot_w:.1f}" '
        f'y2="{init_y:.1f}" stroke="#9BA19C" stroke-width="1.1" stroke-dasharray="4 4" />'
    )

    dd_grid: list[str] = []
    for i in range(4):
        frac = i / 3.0
        val = 0.0 - dd_span * frac
        gy = dd_top + dd_height * frac
        stroke = "#D8D5CC" if i == 0 else "#ECEAE3"
        dd_grid.append(
            f'<line x1="{pad_l:.1f}" y1="{gy:.1f}" x2="{pad_l + plot_w:.1f}" y2="{gy:.1f}" '
            f'stroke="{stroke}" stroke-width="1" />'
        )
        dd_grid.append(
            f'<text x="{pad_l + plot_w + 10:.1f}" y="{gy + 3.5:.1f}" text-anchor="start" '
            f'fill="{"#9E2235" if i == 3 else "#6B706C"}" '
            f'font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">{val:.1f}%</text>'
        )

    x_ticks: list[str] = []
    tick_count = min(6, n)
    tick_indices = np.linspace(0, n - 1, tick_count, dtype=int) if tick_count > 1 else np.array([0])
    for idx_pos, idx in enumerate(tick_indices):
        tx = float(xs[idx])
        anchor = "start" if idx_pos == 0 else ("end" if idx_pos == len(tick_indices) - 1 else "middle")
        lbl = dates[int(idx)] if int(idx) < len(dates) else ""
        x_ticks.append(
            f'<text x="{tx:.1f}" y="{total_h - 8:.1f}" text-anchor="{anchor}" '
            f'fill="#6B706C" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">'
            f"{html.escape(lbl)}</text>"
        )

    fx, fy = float(xs[-1]), float(eq_ys[-1])
    end_lbl = f"Closing {_format_compact_number(float(eq[-1]))}"
    end_marker = (
        f'<circle id="qb-end-dot" cx="{fx:.1f}" cy="{fy:.1f}" r="4.2" fill="#0F5C4D" stroke="#FFFFFF" stroke-width="2" />'
        f'<text id="qb-end-lbl" x="{fx:.1f}" y="{eq_top - 8:.1f}" text-anchor="end" '
        f'fill="#0F5C4D" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11.5" font-weight="600">'
        f"{html.escape(end_lbl)}</text>"
    )
    trough_marker = (
        f'<circle cx="{tr_x:.1f}" cy="{tr_y:.1f}" r="4" fill="#C23045" stroke="#FFFFFF" stroke-width="1.8" />'
    )

    captions = (
        f'<text x="{pad_l:.1f}" y="{eq_top - 8:.1f}" fill="#535A56" font-size="11.5" font-weight="600">'
        f"Portfolio equity (net of fees &amp; slippage)</text>"
        f'<text x="{pad_l:.1f}" y="{dd_top - 8:.1f}" fill="#535A56" font-size="11.5" font-weight="600">'
        f"Underwater drawdown (%)</text>"
    )

    crosshair = (
        f'<g id="qb-crosshair" style="display:none">'
        f'<line id="qb-xh-line" x1="0" y1="{eq_top:.1f}" x2="0" y2="{dd_bot:.1f}" stroke="#1B2421" stroke-width="1" stroke-dasharray="3 3" />'
        f'<circle id="qb-xh-eq" cx="0" cy="0" r="4.5" fill="#0F5C4D" stroke="#FFFFFF" stroke-width="2" />'
        f'<circle id="qb-xh-dd" cx="0" cy="0" r="4.5" fill="#C23045" stroke="#FFFFFF" stroke-width="2" />'
        f"</g>"
        f'<rect id="qb-hit" x="{pad_l:.1f}" y="{eq_top:.1f}" width="{plot_w:.1f}" height="{dd_bot - eq_top:.1f}" fill="transparent" style="cursor:crosshair" />'
    )

    svg = f"""<svg id="qb-chart" viewBox="0 0 {width:.0f} {total_h:.0f}" role="img" aria-label="Equity curve and underwater drawdown">
  <defs>
    <linearGradient id="qb-eq-grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0F5C4D" stop-opacity="0.22" />
      <stop offset="100%" stop-color="#0F5C4D" stop-opacity="0.01" />
    </linearGradient>
    <linearGradient id="qb-dd-grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#C23045" stop-opacity="0.08" />
      <stop offset="100%" stop-color="#C23045" stop-opacity="0.30" />
    </linearGradient>
  </defs>
  {band_svg}
  {captions}
  {"".join(eq_grid)}
  {base_line}
  {"".join(dd_grid)}
  <polygon id="qb-eq-area" fill="url(#qb-eq-grad)" points="{eq_area}" />
  <polygon fill="url(#qb-dd-grad)" points="{dd_area}" />
  <polyline fill="none" stroke="#C23045" stroke-width="1.65" stroke-linejoin="round" points="{dd_pts}" />
  <polyline id="qb-eq-line" fill="none" stroke="#0F5C4D" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" points="{eq_pts}" />
  {end_marker}
  {trough_marker}
  {"".join(x_ticks)}
  {crosshair}
</svg>"""

    step = max(1, n // 500)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    log_ticks = [_format_compact_number(float(np.exp(log_lo + (log_hi - log_lo) * (1.0 - i / 4.0)))) for i in range(5)]
    lin_ticks = [_format_compact_number(y_lo + eq_span * (1.0 - i / 4.0)) for i in range(5)]

    chart_meta: dict[str, object] = {
        "padL": round(pad_l, 1),
        "plotW": round(plot_w, 1),
        "eqPtsLin": eq_pts,
        "eqPtsLog": eq_pts_log,
        "eqAreaLin": eq_area,
        "eqAreaLog": eq_area_log,
        "baseLin": round(init_y, 1),
        "baseLog": round(init_y_log, 1),
        "endLin": round(float(eq_ys[-1]), 1),
        "endLog": round(float(eq_ys_log[-1]), 1),
        "ticksLin": lin_ticks,
        "ticksLog": log_ticks,
        "pts": [
            [
                round(float(xs[i]), 1),
                round(float(eq_ys[i]), 1),
                round(float(eq_ys_log[i]), 1),
                round(float(dd_ys[i]), 1),
                dates[i] if i < len(dates) else "",
                round(float(eq[i]), 2),
                round(float(dd_pct[i]), 2),
            ]
            for i in idxs
        ],
    }
    return svg, chart_meta


def _render_ledger_rows(rows: list[tuple[str, str, bool, str]]) -> str:
    parts: list[str] = []
    for k, v, is_total, tone in rows:
        row_cls = ' class="total-row"' if is_total else ""
        val_cls = f' class="ledger-v {tone}"' if tone else ' class="ledger-v"'
        parts.append(
            f'<tr{row_cls}><td class="ledger-k">{html.escape(k)}</td>'
            f'<td{val_cls}>{html.escape(v)}</td></tr>'
        )
    return "\n".join(parts)


def render_tearsheet_html(result: BacktestResult, *, title: str = "QuantBench Tearsheet") -> str:
    """Render a standalone modern Alpine Ivory & Pine-Teal portfolio studio HTML tearsheet."""
    m = result.metrics
    eq = result.equity_curve["equity"].to_numpy(dtype=float)
    dd = result.equity_curve["drawdown"].to_numpy(dtype=float) * 100.0
    dates = [_format_date_label(idx) for idx in result.equity_curve.index]

    joined_svg, chart_meta = _build_joined_svg(eq, dd, dates, m.initial_capital)
    safe_title = html.escape(title)
    accounting_ok = abs(result.accounting_residual) < 1e-6
    audit_badge_cls = "ok" if accounting_ok else "err"
    audit_text = (
        f"Accounting verified · {result.accounting_residual:.1e}"
        if accounting_ok
        else f"Accounting discrepancy · {result.accounting_residual:.1e}"
    )

    net_pnl = m.final_equity - m.initial_capital
    gross_pnl = net_pnl + m.total_fees + m.total_slippage + m.total_borrow_cost - m.total_collateral_yield
    ret_tone = "pos" if m.total_return_pct >= 0 else "neg"
    pnl_tone = "pos" if net_pnl >= 0 else "neg"

    perf_rows: list[tuple[str, str, bool, str]] = [
        ("Evaluation period", f"{m.start_date} to {m.end_date} ({m.trading_days:,} bars)", False, ""),
        ("Total return", f"{m.total_return_pct:+.2f}%", False, ret_tone),
        ("Compound annual growth (CAGR)", f"{m.cagr_pct:+.2f}%", False, "pos" if m.cagr_pct >= 0 else "neg"),
        ("Annualised volatility", f"{m.annual_vol_pct:.2f}%", False, ""),
        ("Sharpe / Sortino / Calmar", f"{m.sharpe:.2f} / {m.sortino:.2f} / {m.calmar:.2f}", False, ""),
        ("Max drawdown & duration", f"{m.max_drawdown_pct:.2f}% ({m.max_dd_duration_days} days)", False, "neg"),
        ("Ulcer index", f"{m.ulcer_index:.2f}", False, ""),
        ("Daily VaR 95% / CVaR 95%", f"{m.var_95_daily_pct:.2f}% / {m.cvar_95_daily_pct:.2f}%", False, ""),
        ("Daily win rate / profit factor", f"{m.win_rate_daily_pct:.1f}% / {m.profit_factor:.2f}", True, ""),
    ]
    exec_rows: list[tuple[str, str, bool, str]] = [
        ("Opening capital", f"{m.initial_capital:,.2f}", False, ""),
        ("Gross mark-to-market P&L", f"{gross_pnl:+,.2f}", False, "pos" if gross_pnl >= 0 else "neg"),
        ("Collateral yield", f"{m.total_collateral_yield:+,.2f}", False, "pos" if m.total_collateral_yield > 0 else ""),
        ("Borrow financing cost", f"{-m.total_borrow_cost:,.2f}" if m.total_borrow_cost > 0 else "0.00", False, "neg" if m.total_borrow_cost > 0 else ""),
        ("Commissions & fees", f"{-m.total_fees:,.2f}" if m.total_fees > 0 else "0.00", False, "neg" if m.total_fees > 0 else ""),
        ("Spread & impact slippage", f"{-m.total_slippage:,.2f}" if m.total_slippage > 0 else "0.00", False, "neg" if m.total_slippage > 0 else ""),
        ("Net P&L", f"{net_pnl:+,.2f}", False, pnl_tone),
        ("Trades / turnover / peak margin", f"{m.trades_count:,} / {m.annual_turnover:.1f}x / {m.peak_margin_pct:.1f}%", False, ""),
        ("Closing equity", f"{m.final_equity:,.2f}", True, ""),
    ]

    meta_json = json.dumps(chart_meta, separators=(",", ":")).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%230F5C4D'/%3E%3Cpath d='M7 22L13 15L18 18L25 10' stroke='%23FFFFFF' stroke-width='2.4' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<title>{safe_title}</title>
<style>
  :root {{
    --desk: #F5F4F0;
    --sheet: #FFFFFF;
    --well: #FAF9F6;
    --seg-bg: #EAE8E1;
    --border: #E5E3DC;
    --ink: #171E1B;
    --secondary: #535C58;
    --muted: #7C8480;
    --pine: #0F5C4D;
    --pine-hover: #0B473B;
    --pine-soft: #E6F3F0;
    --pine-ink: #0A3E34;
    --rose: #C23045;
    --rose-soft: #FCECEF;
    --rose-ink: #861B2B;
    --shadow: 0 1px 2px rgba(23, 30, 27, 0.04), 0 8px 24px rgba(23, 30, 27, 0.045);
    --pill-shadow: 0 1px 2px rgba(23, 30, 27, 0.08);
    --font-sans: "Plus Jakarta Sans", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: "Cascadia Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: var(--desk);
    color: var(--ink);
    font-family: var(--font-sans);
    font-size: 13.5px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .topbar {{
    position: sticky;
    top: 0;
    z-index: 20;
    height: 56px;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border);
  }}
  .topbar-inner {{
    max-width: 1220px;
    height: 100%;
    margin: 0 auto;
    padding: 0 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .brand {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .brand-name {{
    font-size: 15.5px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
  }}
  .cmd-actions {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .audit-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 9999px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
  }}
  .audit-pill.ok {{ background: var(--pine-soft); color: var(--pine-ink); }}
  .audit-pill.err {{ background: var(--rose-soft); color: var(--rose-ink); }}
  .audit-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }}
  .scale-toggle {{
    display: inline-flex;
    padding: 3px;
    gap: 2px;
    border-radius: 9px;
    background: var(--seg-bg);
  }}
  .scale-btn {{
    appearance: none;
    border: 0;
    border-radius: 6px;
    padding: 5px 12px;
    background: transparent;
    color: var(--secondary);
    font-family: var(--font-sans);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 120ms ease, color 120ms ease, box-shadow 120ms ease;
  }}
  .scale-btn.active {{
    background: var(--sheet);
    color: var(--ink);
    box-shadow: var(--pill-shadow);
  }}
  .print-btn {{
    appearance: none;
    border: 0;
    border-radius: 8px;
    padding: 7px 14px;
    background: var(--pine);
    color: #FFFFFF;
    font-family: var(--font-sans);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 120ms ease;
  }}
  .print-btn:hover {{ background: var(--pine-hover); }}

  .page {{
    max-width: 1220px;
    margin: 0 auto;
    padding: 20px 24px 36px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .sheet {{
    background: var(--sheet);
    border-radius: 14px;
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
  }}

  /* Hero Strategy & KPI Sheet */
  .hero-sheet {{
    padding: 22px 26px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }}
  .hero-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}
  h1 {{
    font-size: 24px;
    font-weight: 700;
    line-height: 1.2;
    letter-spacing: -0.025em;
    color: var(--ink);
  }}
  .masthead-sub {{
    margin-top: 5px;
    font-size: 13px;
    color: var(--secondary);
    font-variant-numeric: tabular-nums;
  }}
  .return-pill {{
    display: inline-flex;
    align-items: center;
    padding: 6px 13px;
    border-radius: 9999px;
    font-family: var(--font-mono);
    font-size: 13px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }}
  .return-pill.pos {{ background: var(--pine-soft); color: var(--pine-ink); }}
  .return-pill.neg {{ background: var(--rose-soft); color: var(--rose-ink); }}

  .kpi-strip {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    padding-top: 18px;
    border-top: 1px solid var(--border);
  }}
  .kpi-cell {{
    padding-right: 20px;
  }}
  .kpi-cell + .kpi-cell {{
    padding-left: 22px;
    border-left: 1px solid var(--border);
  }}
  .kpi-lbl {{
    display: block;
    font-size: 12px;
    font-weight: 600;
    color: var(--secondary);
    margin-bottom: 6px;
  }}
  .kpi-num {{
    display: block;
    font-size: 32px;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
  }}
  .kpi-num.pine {{ color: var(--pine); }}
  .kpi-num.rose {{ color: var(--rose); }}
  .kpi-sub {{
    display: block;
    margin-top: 6px;
    font-family: var(--font-mono);
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }}

  /* Chart Sheet */
  .chart-sheet {{
    padding: 20px 24px 18px;
  }}
  .chart-readout {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
    padding: 8px 14px;
    border-radius: 9px;
    background: var(--well);
    border: 1px solid var(--border);
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--secondary);
    font-variant-numeric: tabular-nums;
    flex-wrap: wrap;
  }}
  .chart-readout strong {{ color: var(--ink); font-weight: 600; }}
  .chart-readout .dd-val {{ color: var(--rose); font-weight: 600; }}
  svg {{ width: 100%; height: auto; display: block; }}

  /* Two Floating Ledger Sheets */
  .ledgers {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }}
  .ledger-sheet {{
    padding: 20px 24px;
  }}
  h2 {{
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--ink);
    margin-bottom: 12px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  td {{
    padding: 9px 6px;
    border-bottom: 1px solid #EFECE5;
  }}
  tr:hover:not(.total-row) td {{
    background: var(--well);
  }}
  .ledger-k {{ color: var(--secondary); }}
  .ledger-v {{
    text-align: right;
    font-family: var(--font-mono);
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ink);
    font-variant-numeric: tabular-nums;
  }}
  .ledger-v.pos {{ color: var(--pine); font-weight: 600; }}
  .ledger-v.neg {{ color: var(--rose); font-weight: 600; }}
  tr.total-row td {{
    padding-top: 12px;
    padding-bottom: 10px;
    font-weight: 700;
    color: var(--ink);
    border-top: 1.5px solid var(--border);
    border-bottom: 0;
  }}

  .sheet-footer {{
    padding: 4px 6px 0;
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
    flex-wrap: wrap;
    gap: 8px;
  }}

  @media (max-width: 860px) {{
    .kpi-strip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    .kpi-cell + .kpi-cell {{ border-left: 0; padding-left: 0; }}
    .ledgers {{ grid-template-columns: 1fr; }}
  }}
  @media print {{
    @page {{ size: A4 portrait; margin: 12mm; }}
    html, body {{ background: #FFFFFF; }}
    .topbar, #qb-crosshair {{ display: none !important; }}
    .page {{ padding: 0; max-width: none; gap: 12px; }}
    .sheet {{ box-shadow: none; border-color: #D8D5CC; }}
    .ledgers {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
  }}
</style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <svg width="24" height="24" viewBox="0 0 32 32" fill="none" aria-hidden="true">
          <rect width="32" height="32" rx="8" fill="#0F5C4D"/>
          <path d="M7.5 22L13.5 15L18.5 18L24.5 10" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <span class="brand-name">QuantBench</span>
      </div>
      <div class="cmd-actions">
        <span class="audit-pill {audit_badge_cls}"><span class="audit-dot"></span>{html.escape(audit_text)}</span>
        <div class="scale-toggle" role="group" aria-label="Equity scale">
          <button class="scale-btn active" id="btn-scale-lin" type="button">Linear</button>
          <button class="scale-btn" id="btn-scale-log" type="button">Log</button>
        </div>
        <button class="print-btn" id="btn-print" type="button">Print report</button>
      </div>
    </div>
  </header>

  <main class="page">
    <section class="sheet hero-sheet">
      <div class="hero-top">
        <div>
          <h1>{safe_title}</h1>
          <div class="masthead-sub">Backtest {html.escape(m.start_date)} &ndash; {html.escape(m.end_date)} &middot; {m.trading_days:,} trading bars &middot; net of fees, spread &amp; slippage</div>
        </div>
        <span class="return-pill {ret_tone}">Total return {m.total_return_pct:+.2f}%</span>
      </div>

      <div class="kpi-strip" aria-label="Headline risk metrics">
        <div class="kpi-cell">
          <span class="kpi-lbl">Sharpe ratio</span>
          <span class="kpi-num pine">{m.sharpe:.2f}</span>
          <span class="kpi-sub">Sortino {m.sortino:.2f} &middot; Calmar {m.calmar:.2f}</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">Max drawdown</span>
          <span class="kpi-num rose">{m.max_drawdown_pct:.2f}%</span>
          <span class="kpi-sub">{m.max_dd_duration_days} bars &middot; Ulcer {m.ulcer_index:.2f}</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">Annualised volatility</span>
          <span class="kpi-num">{m.annual_vol_pct:.1f}%</span>
          <span class="kpi-sub">CAGR {m.cagr_pct:+.2f}% &middot; Win {m.win_rate_daily_pct:.1f}%</span>
        </div>
        <div class="kpi-cell">
          <span class="kpi-lbl">95% daily VaR</span>
          <span class="kpi-num">{m.var_95_daily_pct:.2f}%</span>
          <span class="kpi-sub">CVaR 95% {m.cvar_95_daily_pct:.2f}%</span>
        </div>
      </div>
    </section>

    <section class="sheet chart-sheet" aria-label="Equity curve and drawdown">
      <div class="chart-readout">
        <span id="qb-scrub-status">Hover or press &larr;/&rarr; to inspect bar-by-bar equity &amp; drawdown</span>
        <span>Closing <strong>{m.final_equity:,.2f}</strong> &middot; Max DD <span class="dd-val">{m.max_drawdown_pct:.2f}%</span></span>
      </div>
      {joined_svg}
    </section>

    <section class="ledgers">
      <div class="sheet ledger-sheet">
        <h2>Performance &amp; Risk</h2>
        <table>{_render_ledger_rows(perf_rows)}</table>
      </div>
      <div class="sheet ledger-sheet">
        <h2>Execution &amp; Accounting</h2>
        <table>{_render_ledger_rows(exec_rows)}</table>
      </div>
    </section>

    <footer class="sheet-footer">
      <span>QuantBench &middot; Deterministic Multi-Asset Research Engine &middot; Simulated results, net of costs.</span>
      <span>Residual {result.accounting_residual:.2e} &middot; Zero external dependencies</span>
    </footer>
  </main>

  <script>
  (function() {{
    const meta = {meta_json};
    let isLog = false;
    let activeIdx = -1;
    const eqLine = document.getElementById("qb-eq-line");
    const eqArea = document.getElementById("qb-eq-area");
    const baseLine = document.getElementById("qb-base-line");
    const endDot = document.getElementById("qb-end-dot");
    const endLbl = document.getElementById("qb-end-lbl");
    const xh = document.getElementById("qb-crosshair");
    const xhLine = document.getElementById("qb-xh-line");
    const xhEq = document.getElementById("qb-xh-eq");
    const xhDd = document.getElementById("qb-xh-dd");
    const hit = document.getElementById("qb-hit");
    const status = document.getElementById("qb-scrub-status");
    const btnLin = document.getElementById("btn-scale-lin");
    const btnLog = document.getElementById("btn-scale-log");
    const btnPrint = document.getElementById("btn-print");

    if (btnPrint) btnPrint.addEventListener("click", () => window.print());

    function applyScale(logMode) {{
      isLog = logMode;
      if (btnLin) btnLin.classList.toggle("active", !isLog);
      if (btnLog) btnLog.classList.toggle("active", isLog);
      if (!eqLine || !meta.pts) return;
      eqLine.setAttribute("points", isLog ? meta.eqPtsLog : meta.eqPtsLin);
      if (eqArea) eqArea.setAttribute("points", isLog ? meta.eqAreaLog : meta.eqAreaLin);
      if (baseLine) {{
        const by = isLog ? meta.baseLog : meta.baseLin;
        baseLine.setAttribute("y1", by);
        baseLine.setAttribute("y2", by);
      }}
      if (endDot && endLbl) {{
        const ey = isLog ? meta.endLog : meta.endLin;
        endDot.setAttribute("cy", ey);
      }}
      const ticks = isLog ? meta.ticksLog : meta.ticksLin;
      document.querySelectorAll(".eq-ytick").forEach((el) => {{
        const i = Number(el.dataset.idx);
        if (ticks[i]) el.textContent = ticks[i];
      }});
      if (activeIdx >= 0) renderCrosshair(activeIdx);
    }}

    if (btnLin) btnLin.addEventListener("click", () => applyScale(false));
    if (btnLog) btnLog.addEventListener("click", () => applyScale(true));

    function renderCrosshair(idx) {{
      if (!meta.pts || !meta.pts.length || !xh) return;
      activeIdx = Math.max(0, Math.min(meta.pts.length - 1, idx));
      const p = meta.pts[activeIdx];
      const yEq = isLog ? p[2] : p[1];
      xh.style.display = "inline";
      xhLine.setAttribute("x1", p[0]);
      xhLine.setAttribute("x2", p[0]);
      xhEq.setAttribute("cx", p[0]);
      xhEq.setAttribute("cy", yEq);
      xhDd.setAttribute("cx", p[0]);
      xhDd.setAttribute("cy", p[3]);
      if (status) {{
        status.innerHTML =
          "Date <strong>" + p[4] + "</strong> &middot; Equity <strong>" +
          Number(p[5]).toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}) +
          "</strong> &middot; Drawdown <span class=\\"dd-val\\">" + Number(p[6]).toFixed(2) + "%</span>";
      }}
    }}

    function clearCrosshair() {{
      activeIdx = -1;
      if (xh) xh.style.display = "none";
      if (status) status.textContent = "Hover or press left/right arrows to inspect bar-by-bar equity & drawdown";
    }}

    if (hit && meta.pts && meta.pts.length) {{
      hit.addEventListener("mousemove", (ev) => {{
        const rect = hit.getBoundingClientRect();
        const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
        renderCrosshair(Math.round(ratio * (meta.pts.length - 1)));
      }});
      hit.addEventListener("mouseleave", clearCrosshair);
      document.addEventListener("keydown", (ev) => {{
        if (ev.key === "ArrowRight") {{
          renderCrosshair(activeIdx < 0 ? 0 : activeIdx + 1);
        }} else if (ev.key === "ArrowLeft") {{
          renderCrosshair(activeIdx < 0 ? meta.pts.length - 1 : activeIdx - 1);
        }} else if (ev.key === "Escape") {{
          clearCrosshair();
        }}
      }});
    }}
  }})();
  </script>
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
