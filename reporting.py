"""
reporting.py
============
Visualisation and HTML tearsheet generation for the Monte Carlo VaR engine.

Charts produced
---------------
1.  P&L Distribution + VaR/CVaR annotations      (all three methods)
2.  Correlation heatmap
3.  Cumulative portfolio return (IS vs OOS)
4.  Rolling VaR backtest with breach markers
5.  Stress test comparison bar chart
6.  Asset volatility vs weight scatter
7.  QQ-plot of portfolio returns vs Normal
8.  Drawdown chart

All charts are embedded as Base64 PNGs in the HTML tearsheet.
"""

import base64
import io
import warnings
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mtick
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
PALETTE = {
    "bg":           "#0d1117",
    "panel":        "#161b22",
    "border":       "#30363d",
    "text":         "#e6edf3",
    "muted":        "#8b949e",
    "mc":           "#58a6ff",     # Monte Carlo — blue
    "hist":         "#3fb950",     # Historical  — green
    "param":        "#f78166",     # Parametric  — red/orange
    "var_line":     "#ffa657",     # VaR marker  — amber
    "cvar_line":    "#ff7b72",     # CVaR marker — coral
    "breach":       "#f85149",     # Breach dots  — red
    "accent":       "#d2a8ff",     # Accent       — purple
    "neutral":      "#484f58",
}

plt.rcParams.update({
    "figure.facecolor":    PALETTE["bg"],
    "axes.facecolor":      PALETTE["panel"],
    "axes.edgecolor":      PALETTE["border"],
    "axes.labelcolor":     PALETTE["text"],
    "xtick.color":         PALETTE["muted"],
    "ytick.color":         PALETTE["muted"],
    "text.color":          PALETTE["text"],
    "grid.color":          PALETTE["border"],
    "grid.linestyle":      "--",
    "grid.alpha":          0.5,
    "legend.facecolor":    PALETTE["panel"],
    "legend.edgecolor":    PALETTE["border"],
    "font.family":         "monospace",
    "font.size":           9,
    "axes.titlesize":      10,
    "axes.titleweight":    "bold",
})

FIG_DPI = 150


# ---------------------------------------------------------------------------
# Helper: figure → base64 PNG
# ---------------------------------------------------------------------------

def _fig_to_b64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=FIG_DPI, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


# ---------------------------------------------------------------------------
# Individual chart functions
# ---------------------------------------------------------------------------

def plot_pnl_distribution(
    mc_pnl: np.ndarray,
    hist_pnl: Optional[np.ndarray] = None,
    confidence_levels: List[float] = [0.95, 0.99],
) -> plt.Figure:
    """P&L histogram with VaR/CVaR annotations."""
    from .risk_metrics import mc_var, mc_cvar

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    # MC distribution
    ax.hist(mc_pnl, bins=120, density=True, alpha=0.75,
            color=PALETTE["mc"], label="MC Simulated P&L", linewidth=0)

    # Overlay KDE
    kde_x = np.linspace(mc_pnl.min(), mc_pnl.max(), 400)
    kde = stats.gaussian_kde(mc_pnl)
    ax.plot(kde_x, kde(kde_x), color=PALETTE["mc"], lw=1.5, alpha=0.9)

    # VaR / CVaR lines
    colors_cl = ["#ffa657", "#f85149"]
    for cl, col in zip(confidence_levels, colors_cl):
        v = mc_var(mc_pnl, cl)
        c = mc_cvar(mc_pnl, cl)
        ax.axvline(-v, color=col, lw=1.5, ls="--",
                   label=f"VaR {int(cl*100)}% = {v:.2%}")
        ax.axvline(-c, color=col, lw=1.0, ls=":",
                   label=f"CVaR {int(cl*100)}% = {c:.2%}")

    ax.set_xlabel("Portfolio P&L (fraction)")
    ax.set_ylabel("Density")
    ax.set_title("Monte Carlo P&L Distribution — VaR & CVaR Annotations")
    ax.legend(fontsize=8, loc="upper left")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame) -> plt.Figure:
    """Annotated correlation heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])
    n = len(corr)
    data = corr.values

    im = ax.imshow(data, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.yaxis.set_tick_params(color=PALETTE["muted"])
    cb.outline.set_edgecolor(PALETTE["border"])

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(corr.index, fontsize=8)

    for i in range(n):
        for j in range(n):
            val = data[i, j]
            col = "black" if abs(val) > 0.6 else PALETTE["text"]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7.5, color=col, fontweight="bold")

    ax.set_title("Asset Correlation Matrix (Historical)")
    fig.tight_layout()
    return fig


def plot_cumulative_returns(
    is_port: pd.Series,
    oos_port: pd.Series,
) -> plt.Figure:
    """Cumulative return split into IS and OOS periods."""
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    cum_is = (1 + is_port).cumprod()
    cum_oos = (1 + oos_port).cumprod()
    cum_oos = cum_oos / cum_oos.iloc[0] * cum_is.iloc[-1]

    ax.plot(cum_is.index, cum_is, color=PALETTE["mc"], lw=1.4,
            label="In-Sample (80%)")
    ax.plot(cum_oos.index, cum_oos, color=PALETTE["hist"], lw=1.4,
            label="Out-of-Sample (20%)")
    ax.axvline(oos_port.index[0], color=PALETTE["muted"],
               lw=1, ls="--", alpha=0.7, label="IS / OOS split")

    ax.set_ylabel("Cumulative Return (rebased)")
    ax.set_title("Cumulative Portfolio Return — In-Sample vs Out-of-Sample")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_rolling_backtest(bt: pd.DataFrame, confidence: float = 0.95) -> plt.Figure:
    """Rolling VaR backtest with breach markers."""
    fig, ax = plt.subplots(figsize=(11, 4), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    ax.plot(bt.index, -bt["VaR_estimate"], color=PALETTE["var_line"],
            lw=1.3, label=f"Rolling {int(confidence*100)}% 1-Day VaR")
    ax.plot(bt.index, bt["realized_return"], color=PALETTE["hist"],
            lw=0.7, alpha=0.6, label="Realised Return")

    breaches = bt[bt["breach"]]
    ax.scatter(breaches.index, breaches["realized_return"],
               color=PALETTE["breach"], zorder=5, s=20,
               label=f"Breaches ({len(breaches)})")

    n_total = len(bt)
    expected = int(n_total * (1 - confidence))
    ax.set_title(
        f"Rolling Historical VaR Backtest   |   "
        f"Breaches: {len(breaches)} / {n_total} obs  "
        f"(expected ≈ {expected})"
    )
    ax.set_ylabel("Return / Loss")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_stress_comparison(stress_df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart comparing VaR/CVaR across stress scenarios."""
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    scenarios = stress_df.index.tolist()
    metric_cols = [c for c in stress_df.columns if c != "Description"]
    n_metrics = len(metric_cols)
    x = np.arange(len(scenarios))
    width = 0.18
    colors = [PALETTE["mc"], PALETTE["hist"], PALETTE["param"], PALETTE["accent"],
              PALETTE["var_line"], PALETTE["cvar_line"]]

    for i, (col, col_color) in enumerate(zip(metric_cols, colors)):
        offset = (i - n_metrics / 2 + 0.5) * width
        vals = stress_df[col].values
        bars = ax.bar(x + offset, vals, width=width, label=col,
                      color=col_color, alpha=0.85, linewidth=0)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002,
                    f"{h:.1%}", ha="center", va="bottom", fontsize=7,
                    color=PALETTE["text"])

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, rotation=15, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
    ax.set_ylabel("Loss (VaR / CVaR)")
    ax.set_title("Stress Test Results — VaR & CVaR by Scenario")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_qqplot(port_returns: pd.Series) -> plt.Figure:
    """QQ-plot of portfolio returns vs Normal — reveals fat tails."""
    fig, ax = plt.subplots(figsize=(5, 5), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    r = port_returns.dropna().values
    (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
    ax.scatter(osm, osr, color=PALETTE["mc"], alpha=0.5, s=8, label="Empirical")
    ref_x = np.array([osm.min(), osm.max()])
    ax.plot(ref_x, slope * ref_x + intercept, color=PALETTE["param"],
            lw=1.5, label="Normal reference")

    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Sample Quantiles")
    ax.set_title("QQ-Plot: Portfolio Returns vs Normal")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_drawdown(port_returns: pd.Series) -> plt.Figure:
    """Underwater equity curve (drawdown chart)."""
    fig, ax = plt.subplots(figsize=(10, 3), facecolor=PALETTE["bg"])
    ax.set_facecolor(PALETTE["panel"])

    cum = (1 + port_returns).cumprod()
    rolling_max = cum.cummax()
    dd = cum / rolling_max - 1

    ax.fill_between(dd.index, dd.values, 0,
                    color=PALETTE["breach"], alpha=0.45, label="Drawdown")
    ax.plot(dd.index, dd.values, color=PALETTE["breach"], lw=0.8)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
    ax.set_title(f"Portfolio Drawdown   |   Max DD: {dd.min():.2%}")
    ax.set_ylabel("Drawdown")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# HTML tearsheet
# ---------------------------------------------------------------------------

def generate_html_tearsheet(
    mc_pnl: np.ndarray,
    risk_table: pd.DataFrame,
    stress_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    is_port: pd.Series,
    oos_port: pd.Series,
    bt: pd.DataFrame,
    param_summary: pd.DataFrame,
    kupiec_results: Dict,
    output_path: str = "reports/var_tearsheet.html",
    confidence_levels: List[float] = [0.95, 0.99],
) -> str:
    """
    Render a self-contained HTML tearsheet with all charts and tables.

    All images are embedded as Base64 PNGs — no external assets needed.

    Parameters
    ----------
    output_path : str
        File path to write the HTML report.

    Returns
    -------
    str
        The path written.
    """
    import os
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    # ---- Generate all charts ----
    print("  Generating charts...")
    charts = {}
    charts["pnl_dist"]   = _fig_to_b64(plot_pnl_distribution(mc_pnl, confidence_levels=confidence_levels))
    charts["corr"]       = _fig_to_b64(plot_correlation_heatmap(corr_df))
    charts["cumret"]     = _fig_to_b64(plot_cumulative_returns(is_port, oos_port))
    charts["bt"]         = _fig_to_b64(plot_rolling_backtest(bt))
    charts["stress"]     = _fig_to_b64(plot_stress_comparison(stress_df))
    full_port = pd.concat([is_port, oos_port])
    charts["qq"]         = _fig_to_b64(plot_qqplot(full_port))
    charts["dd"]         = _fig_to_b64(plot_drawdown(full_port))
    plt.close("all")

    # ---- Format helper ----
    def pct(v):
        try:
            return f"{float(v):.2%}"
        except Exception:
            return str(v)

    def fmt_risk_table(df: pd.DataFrame) -> str:
        html = '<table class="risk-table"><thead><tr><th>Confidence</th>'
        for col in df.columns:
            html += f"<th>{col}</th>"
        html += "</tr></thead><tbody>"
        for idx, row in df.iterrows():
            html += f"<tr><td><b>{idx}</b></td>"
            for v in row:
                html += f"<td>{pct(v)}</td>"
            html += "</tr>"
        html += "</tbody></table>"
        return html

    def fmt_stress_table(df: pd.DataFrame) -> str:
        cols = [c for c in df.columns if c != "Description"]
        html = '<table class="risk-table"><thead><tr><th>Scenario</th>'
        for col in cols:
            html += f"<th>{col}</th>"
        html += "<th>Description</th></tr></thead><tbody>"
        for idx, row in df.iterrows():
            html += f"<tr><td><b>{idx}</b></td>"
            for c in cols:
                html += f"<td>{pct(row[c])}</td>"
            html += f"<td style='font-size:11px;color:#8b949e'>{row.get('Description','')}</td>"
            html += "</tr>"
        html += "</tbody></table>"
        return html

    def fmt_kupiec(d: Dict) -> str:
        reject = d.get("reject_h0_5pct", False)
        verdict = "❌ REJECT H₀" if reject else "✅ FAIL TO REJECT H₀"
        color = "#f85149" if reject else "#3fb950"
        return f"""
        <table class="risk-table">
          <tr><td>Observations</td><td>{d['n_observations']}</td></tr>
          <tr><td>Breaches</td><td>{d['n_breaches']}</td></tr>
          <tr><td>Expected Breaches</td><td>{d['expected_breaches']}</td></tr>
          <tr><td>Breach Rate</td><td>{d['breach_rate']}%</td></tr>
          <tr><td>LR Statistic</td><td>{d['lr_stat']}</td></tr>
          <tr><td>p-value</td><td>{d['p_value']}</td></tr>
          <tr><td>Verdict (5%)</td><td style="color:{color};font-weight:bold">{verdict}</td></tr>
        </table>"""

    def fmt_params(df: pd.DataFrame) -> str:
        html = '<table class="risk-table"><thead><tr><th>Asset</th>'
        for c in df.columns:
            html += f"<th>{c}</th>"
        html += "</tr></thead><tbody>"
        for idx, row in df.iterrows():
            html += f"<tr><td>{idx}</td>"
            for v in row:
                try:
                    html += f"<td>{float(v):.2%}</td>"
                except Exception:
                    html += f"<td>{v}</td>"
            html += "</tr>"
        html += "</tbody></table>"
        return html

    generated = datetime.now().strftime("%Y-%m-%d %H:%M UTC")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Monte Carlo VaR — Portfolio Risk Tearsheet</title>
<style>
  :root {{
    --bg:#0d1117; --panel:#161b22; --border:#30363d;
    --text:#e6edf3; --muted:#8b949e; --blue:#58a6ff;
    --green:#3fb950; --red:#f85149; --amber:#ffa657; --purple:#d2a8ff;
  }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ background:var(--bg); color:var(--text); font-family:'Courier New',monospace;
          font-size:13px; padding:24px; }}
  h1 {{ font-size:22px; color:var(--blue); letter-spacing:2px; margin-bottom:4px; }}
  h2 {{ font-size:14px; color:var(--amber); letter-spacing:1px; margin:24px 0 10px;
        border-bottom:1px solid var(--border); padding-bottom:6px; }}
  h3 {{ font-size:12px; color:var(--purple); margin:16px 0 8px; }}
  .meta {{ color:var(--muted); font-size:11px; margin-bottom:24px; }}
  .grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
  .grid-3 {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; }}
  .card {{ background:var(--panel); border:1px solid var(--border);
           border-radius:6px; padding:16px; }}
  .chart-full {{ width:100%; border-radius:4px; margin-bottom:16px; }}
  .chart-half {{ width:100%; border-radius:4px; }}
  .risk-table {{ width:100%; border-collapse:collapse; font-size:11.5px; }}
  .risk-table th {{ background:#1c2128; color:var(--muted); padding:6px 10px;
                   text-align:left; border-bottom:1px solid var(--border); }}
  .risk-table td {{ padding:5px 10px; border-bottom:1px solid var(--border); }}
  .risk-table tr:last-child td {{ border-bottom:none; }}
  .risk-table tr:hover {{ background:#1c2128; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:20px;
            font-size:10px; font-weight:bold; }}
  .badge-blue {{ background:#1f3d6e; color:var(--blue); }}
  .badge-green {{ background:#1b3a2d; color:var(--green); }}
  .badge-red {{ background:#3d1f1f; color:var(--red); }}
  footer {{ margin-top:40px; color:var(--muted); font-size:10px;
            border-top:1px solid var(--border); padding-top:12px; }}
</style>
</head>
<body>

<h1>⚡ MONTE CARLO VAR ENGINE</h1>
<div class="meta">
  Portfolio Risk Tearsheet &nbsp;|&nbsp; Generated: {generated} &nbsp;|&nbsp;
  <span class="badge badge-blue">Monte Carlo</span>&nbsp;
  <span class="badge badge-green">Historical Sim</span>&nbsp;
  <span class="badge badge-red">Parametric</span>
</div>

<h2>1. P&amp;L Distribution &amp; VaR / CVaR</h2>
<img class="chart-full" src="data:image/png;base64,{charts['pnl_dist']}" alt="P&L Distribution"/>

<h2>2. Risk Metrics Comparison Table</h2>
<div class="card">
  {fmt_risk_table(risk_table)}
  <div style="color:var(--muted);font-size:10.5px;margin-top:8px">
    All figures expressed as fractional loss (positive = loss).
    Horizon: {risk_table.shape[0]}-level table.
    MC=Monte Carlo &nbsp;|&nbsp; Hist=Historical Simulation &nbsp;|&nbsp; Param=Parametric Gaussian.
  </div>
</div>

<h2>3. Cumulative Return — In-Sample vs Out-of-Sample</h2>
<img class="chart-full" src="data:image/png;base64,{charts['cumret']}" alt="Cumulative Returns"/>

<h2>4. Asset Parameters (Annualised)</h2>
<div class="card">
  {fmt_params(param_summary)}
</div>

<h2>5. Asset Correlation Matrix</h2>
<div class="grid-2">
  <div><img class="chart-half" src="data:image/png;base64,{charts['corr']}" alt="Correlation"/></div>
  <div>
    <h3>Kupiec POF Backtest (95% VaR — OOS)</h3>
    <div class="card">{fmt_kupiec(kupiec_results)}</div>
    <div style="color:var(--muted);font-size:10.5px;margin-top:8px">
      Kupiec (1995) test checks whether the breach rate is statistically
      consistent with the stated confidence level.
      H₀: breach rate = 5%. Reject H₀ ⇒ model mis-specified.
    </div>
  </div>
</div>

<h2>6. Rolling VaR Backtest</h2>
<img class="chart-full" src="data:image/png;base64,{charts['bt']}" alt="Backtest"/>

<h2>7. Drawdown Chart</h2>
<img class="chart-full" src="data:image/png;base64,{charts['dd']}" alt="Drawdown"/>

<h2>8. Stress Test Results</h2>
<div class="card">
  {fmt_stress_table(stress_df)}
</div>
<img class="chart-full" src="data:image/png;base64,{charts['stress']}" alt="Stress Tests"/>

<h2>9. QQ-Plot: Portfolio Returns vs Normal</h2>
<div class="grid-2">
  <div><img class="chart-half" src="data:image/png;base64,{charts['qq']}" alt="QQ Plot"/></div>
  <div class="card" style="font-size:11.5px;line-height:1.8">
    <b style="color:var(--amber)">Interpretation</b><br/>
    Points departing from the reference line in the tails indicate
    <b>fat tails</b> — actual losses in extreme scenarios exceed the
    normal model prediction. This is why:<br/><br/>
    • Monte Carlo (empirical distribution) &gt; Parametric VaR in crises.<br/>
    • Historical Simulation captures past tail events directly.<br/>
    • Stress testing is essential to capture regime changes.<br/><br/>
    The QQ-plot is a standard diagnostic for evaluating the normality
    assumption implicit in the Parametric method.
  </div>
</div>

<footer>
  Monte Carlo VaR Engine v1.0.0 &nbsp;|&nbsp;
  Methodology: Cholesky-decomposed correlated GBM paths, {50_000:,} simulations &nbsp;|&nbsp;
  Risk measures: VaR (Basel) + CVaR (coherent) &nbsp;|&nbsp;
  Backtest: Kupiec (1995) POF test &nbsp;|&nbsp;
  Stress: GFC 2008, COVID-19, Dot-com, Mild Recession
</footer>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"  ✅  Tearsheet written → {output_path}")
    return output_path
