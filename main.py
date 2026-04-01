"""
main.py
=======
Command-line entry point for the Monte Carlo VaR Engine.

Usage
-----
    python main.py                          # run with default settings
    python main.py --sims 100000           # 100k simulations
    python main.py --horizon 21            # 1-month horizon
    python main.py --seed 99              # reproducibility seed
    python main.py --no-tearsheet         # skip HTML report

The script:
    1.  Loads the 5-asset synthetic portfolio (IS + OOS split 80/20).
    2.  Fits the Monte Carlo engine on in-sample data.
    3.  Runs 50 000 (or --sims) scenario paths.
    4.  Computes VaR/CVaR across three methods and three confidence levels.
    5.  Runs all stress test scenarios.
    6.  Executes the Kupiec backtest on out-of-sample returns.
    7.  Generates a rolling VaR backtest series.
    8.  Writes an HTML tearsheet to reports/var_tearsheet.html.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Monte Carlo VaR & Expected Shortfall Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--sims",        type=int,   default=50_000,
                   help="Number of Monte Carlo simulations")
    p.add_argument("--horizon",     type=int,   default=10,
                   help="Risk horizon in trading days (Basel default = 10)")
    p.add_argument("--seed",        type=int,   default=42,
                   help="Random seed for reproducibility")
    p.add_argument("--n-days",      type=int,   default=1260,
                   help="Synthetic history length (trading days)")
    p.add_argument("--train-frac",  type=float, default=0.80,
                   help="Fraction of data used for in-sample fitting")
    p.add_argument("--no-tearsheet",action="store_true",
                   help="Skip HTML tearsheet generation")
    p.add_argument("--output-dir",  type=str,   default="reports",
                   help="Directory for output files")
    return p


# ---------------------------------------------------------------------------
# Pretty print helpers
# ---------------------------------------------------------------------------

SEP = "=" * 65

def _banner(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def _print_risk_table(df: pd.DataFrame) -> None:
    col_w = 14
    header = f"{'Confidence':^12}" + "".join(f"{c:^{col_w}}" for c in df.columns)
    print(header)
    print("-" * len(header))
    for idx, row in df.iterrows():
        line = f"{idx:^12}" + "".join(f"{v*100:>12.2f}%  " for v in row)
        print(line)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    args = _build_parser().parse_args(argv)
    t_start = time.perf_counter()

    # ---- Imports (here to avoid slow startup for --help) ----
    from src.data_loader import load_sample_portfolio
    from src.simulation import MonteCarloEngine, SimulationConfig
    from src.risk_metrics import (
        compute_risk_table, mc_var, mc_cvar, kupiec_pof_test,
    )
    from src.stress_test import StressTestEngine
    from src.portfolio import (
        normalise_weights, train_test_split, portfolio_returns,
        summary_stats, rolling_var_backtest,
    )

    CONFIDENCE_LEVELS = [0.90, 0.95, 0.99]

    # ================================================================
    # 1. Data loading
    # ================================================================
    _banner("STEP 1 — Data Loading")
    prices, returns, weights_dict = load_sample_portfolio(
        seed=args.seed, n_days=args.n_days
    )
    weights_arr = normalise_weights(weights_dict)

    print(f"  Assets       : {list(returns.columns)}")
    print(f"  Period       : {returns.index[0].date()} → {returns.index[-1].date()}")
    print(f"  Observations : {len(returns):,} trading days")

    # ================================================================
    # 2. Train / test split
    # ================================================================
    _banner("STEP 2 — In-Sample / Out-of-Sample Split")
    returns_is, returns_oos = train_test_split(returns, args.train_frac)
    is_port = portfolio_returns(returns_is, weights_arr)
    oos_port = portfolio_returns(returns_oos, weights_arr)

    print(f"  In-sample  : {len(returns_is):,} obs  "
          f"({returns_is.index[0].date()} → {returns_is.index[-1].date()})")
    print(f"  OOS        : {len(returns_oos):,} obs  "
          f"({returns_oos.index[0].date()} → {returns_oos.index[-1].date()})")

    # ================================================================
    # 3. Fit engine on IS data only
    # ================================================================
    _banner("STEP 3 — Parameter Estimation (In-Sample)")
    cfg = SimulationConfig(
        n_simulations=args.sims,
        horizon=args.horizon,
        seed=args.seed,
    )
    engine = MonteCarloEngine(returns_is, weights_dict, cfg)
    param_summary = engine.get_parameter_summary()
    print(param_summary.to_string())

    # ================================================================
    # 4. Run Monte Carlo
    # ================================================================
    _banner(f"STEP 4 — Monte Carlo Simulation ({args.sims:,} paths, "
            f"horizon={args.horizon}d)")
    mc_pnl = engine.run()
    print(f"  Simulated P&L  : mean={mc_pnl.mean():.3%}  "
          f"std={mc_pnl.std():.3%}  "
          f"min={mc_pnl.min():.3%}  max={mc_pnl.max():.3%}")

    # ================================================================
    # 5. Risk metrics
    # ================================================================
    _banner("STEP 5 — VaR & CVaR Comparison Table")
    risk_table = compute_risk_table(
        mc_pnl, returns_is, weights_arr,
        confidence_levels=CONFIDENCE_LEVELS,
        horizon=args.horizon,
    )
    _print_risk_table(risk_table)

    # ================================================================
    # 6. Kupiec backtest (OOS)
    # ================================================================
    _banner("STEP 6 — Kupiec POF Backtest (Out-of-Sample)")
    # Use IS-estimated 1-day parametric VaR as the forecast
    from src.risk_metrics import parametric_var
    var_1d_95 = parametric_var(returns_is, weights_arr, 0.95, horizon=1)
    kupiec = kupiec_pof_test(oos_port.values, var_1d_95, 0.95)
    print(f"  VaR estimate (1-day, 95%): {var_1d_95:.3%}")
    for k, v in kupiec.items():
        print(f"  {k:<25}: {v}")

    # ================================================================
    # 7. Rolling VaR backtest
    # ================================================================
    _banner("STEP 7 — Rolling VaR Backtest")
    bt = rolling_var_backtest(returns, weights_arr, window=252, confidence=0.95)
    breach_rate = bt["breach"].mean()
    print(f"  Backtest obs  : {len(bt):,}")
    print(f"  Breaches      : {bt['breach'].sum()} ({breach_rate:.2%})")
    print(f"  Expected      : ~5.00% for 95% VaR")

    # ================================================================
    # 8. Stress tests
    # ================================================================
    _banner("STEP 8 — Stress Test Scenarios")
    stress_engine = StressTestEngine(engine)
    stress_df = stress_engine.run_all(confidence_levels=[0.95, 0.99])
    print(stress_df[[c for c in stress_df.columns if c != "Description"]].to_string())

    # ================================================================
    # 9. Summary statistics
    # ================================================================
    _banner("STEP 9 — Portfolio Summary Statistics")
    print("\n  ── In-Sample ──")
    print(summary_stats(is_port).to_string())
    print("\n  ── Out-of-Sample ──")
    print(summary_stats(oos_port).to_string())

    # ================================================================
    # 10. HTML tearsheet
    # ================================================================
    if not args.no_tearsheet:
        _banner("STEP 10 — HTML Tearsheet")
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        output_path = f"{args.output_dir}/var_tearsheet.html"

        from src.reporting import generate_html_tearsheet
        generate_html_tearsheet(
            mc_pnl=mc_pnl,
            risk_table=risk_table,
            stress_df=stress_df,
            corr_df=engine.get_correlation_matrix(),
            is_port=is_port,
            oos_port=oos_port,
            bt=bt,
            param_summary=param_summary,
            kupiec_results=kupiec,
            output_path=output_path,
            confidence_levels=CONFIDENCE_LEVELS,
        )

    elapsed = time.perf_counter() - t_start
    _banner(f"DONE  ({elapsed:.1f}s)")
    print(f"  Tearsheet → {args.output_dir}/var_tearsheet.html")
    print()


if __name__ == "__main__":
    main()
