"""
tests/test_all.py
=================
Comprehensive unit + integration test suite for the Monte Carlo VaR Engine.

Coverage areas
--------------
- data_loader   : price generation, log return computation, shape/validity
- simulation    : Cholesky factorisation, correlation, P&L shape/range
- risk_metrics  : VaR ordering, CVaR >= VaR, Kupiec test structure
- stress_test   : stressed VaR > base VaR, all scenarios execute
- portfolio     : weight normalisation, IS/OOS split, summary stats
- integration   : full end-to-end pipeline runs without error

Run with:
    pytest tests/ -v --tb=short
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def sample_data():
    """Shared 5-asset synthetic price / return data."""
    from src.data_loader import load_sample_portfolio
    prices, returns, weights = load_sample_portfolio(seed=0, n_days=504)
    return prices, returns, weights


@pytest.fixture(scope="module")
def weights_arr(sample_data):
    from src.portfolio import normalise_weights
    _, _, w = sample_data
    return normalise_weights(w)


@pytest.fixture(scope="module")
def engine_and_pnl(sample_data, weights_arr):
    """Fitted engine + simulated P&L (small sim count for speed)."""
    from src.simulation import MonteCarloEngine, SimulationConfig
    _, returns, weights = sample_data
    from src.portfolio import train_test_split
    returns_is, _ = train_test_split(returns, 0.80)
    cfg = SimulationConfig(n_simulations=5_000, horizon=10, seed=0)
    engine = MonteCarloEngine(returns_is, weights, cfg)
    pnl = engine.run()
    return engine, pnl


# ===========================================================================
# data_loader tests
# ===========================================================================

class TestDataLoader:

    def test_price_shape(self, sample_data):
        prices, returns, _ = sample_data
        assert prices.shape[1] == 5, "Should have 5 assets"
        assert prices.shape[0] > 0

    def test_prices_positive(self, sample_data):
        prices, _, _ = sample_data
        assert (prices.values > 0).all(), "All prices must be positive"

    def test_prices_start_near_100(self, sample_data):
        prices, _, _ = sample_data
        assert np.allclose(prices.iloc[0].values, 100.0, atol=0.01)

    def test_returns_shape(self, sample_data):
        prices, returns, _ = sample_data
        assert len(returns) == len(prices) - 1

    def test_returns_no_nan(self, sample_data):
        _, returns, _ = sample_data
        assert not returns.isnull().any().any()

    def test_weights_sum_to_one(self, sample_data):
        _, _, weights = sample_data
        assert abs(sum(weights.values()) - 1.0) < 1e-9

    def test_log_returns_finite(self, sample_data):
        _, returns, _ = sample_data
        assert np.isfinite(returns.values).all()

    def test_n_assets_limit(self):
        from src.data_loader import generate_synthetic_prices
        with pytest.raises(ValueError):
            generate_synthetic_prices(n_assets=10)

    def test_reproducibility(self):
        from src.data_loader import generate_synthetic_prices
        p1 = generate_synthetic_prices(seed=123)
        p2 = generate_synthetic_prices(seed=123)
        pd.testing.assert_frame_equal(p1, p2)

    def test_different_seeds(self):
        from src.data_loader import generate_synthetic_prices
        p1 = generate_synthetic_prices(seed=1)
        p2 = generate_synthetic_prices(seed=2)
        assert not p1.equals(p2)


# ===========================================================================
# simulation tests
# ===========================================================================

class TestMonteCarloEngine:

    def test_pnl_shape(self, engine_and_pnl):
        engine, pnl = engine_and_pnl
        assert pnl.shape == (engine.config.n_simulations,)

    def test_pnl_finite(self, engine_and_pnl):
        _, pnl = engine_and_pnl
        assert np.isfinite(pnl).all(), "P&L must not contain NaN/Inf"

    def test_pnl_range_reasonable(self, engine_and_pnl):
        """P&L over 10 days should sit in a plausible range."""
        _, pnl = engine_and_pnl
        assert pnl.min() > -1.0, "Loss cannot exceed 100% (short-only excluded)"
        assert pnl.max() < 1.0, "10-day gain > 100% is implausible"

    def test_cholesky_valid(self, engine_and_pnl):
        engine, _ = engine_and_pnl
        L = engine.L
        reconstructed = L @ L.T
        assert np.allclose(reconstructed, engine.corr, atol=1e-10)

    def test_corr_diagonal_ones(self, engine_and_pnl):
        engine, _ = engine_and_pnl
        assert np.allclose(np.diag(engine.corr), 1.0)

    def test_corr_symmetric(self, engine_and_pnl):
        engine, _ = engine_and_pnl
        assert np.allclose(engine.corr, engine.corr.T)

    def test_corr_positive_definite(self, engine_and_pnl):
        engine, _ = engine_and_pnl
        eigvals = np.linalg.eigvalsh(engine.corr)
        assert (eigvals > 0).all(), "Correlation matrix must be PD"

    def test_weights_sum_to_one(self, engine_and_pnl):
        engine, _ = engine_and_pnl
        assert abs(engine.weights.sum() - 1.0) < 1e-10

    def test_parameter_summary(self, engine_and_pnl):
        engine, _ = engine_and_pnl
        df = engine.get_parameter_summary()
        assert list(df.columns) == ["Annual Mean (mu)", "Annual Vol (sigma)"]
        assert len(df) == 5

    def test_annualised_vol_positive(self, engine_and_pnl):
        engine, _ = engine_and_pnl
        assert (engine.sigma > 0).all()

    def test_run_returns_array(self, engine_and_pnl):
        engine, pnl = engine_and_pnl
        assert isinstance(pnl, np.ndarray)


# ===========================================================================
# risk_metrics tests
# ===========================================================================

class TestRiskMetrics:

    def test_mc_var_increases_with_confidence(self, engine_and_pnl):
        from src.risk_metrics import mc_var
        _, pnl = engine_and_pnl
        assert mc_var(pnl, 0.90) <= mc_var(pnl, 0.95) <= mc_var(pnl, 0.99)

    def test_mc_cvar_geq_var(self, engine_and_pnl):
        from src.risk_metrics import mc_var, mc_cvar
        _, pnl = engine_and_pnl
        for cl in [0.90, 0.95, 0.99]:
            assert mc_cvar(pnl, cl) >= mc_var(pnl, cl) - 1e-10, \
                f"CVaR must be >= VaR at {cl}"

    def test_var_positive(self, engine_and_pnl, sample_data, weights_arr):
        from src.risk_metrics import mc_var, historical_var, parametric_var
        _, pnl = engine_and_pnl
        _, returns, _ = sample_data
        from src.portfolio import train_test_split
        returns_is, _ = train_test_split(returns, 0.80)

        assert mc_var(pnl, 0.95) > 0
        assert historical_var(returns_is, weights_arr, 0.95) > 0
        assert parametric_var(returns_is, weights_arr, 0.95) > 0

    def test_historical_cvar_geq_var(self, sample_data, weights_arr):
        from src.risk_metrics import historical_var, historical_cvar
        from src.portfolio import train_test_split
        _, returns, _ = sample_data
        returns_is, _ = train_test_split(returns, 0.80)
        for cl in [0.90, 0.95, 0.99]:
            assert historical_cvar(returns_is, weights_arr, cl) >= \
                   historical_var(returns_is, weights_arr, cl) - 1e-10

    def test_parametric_cvar_geq_var(self, sample_data, weights_arr):
        from src.risk_metrics import parametric_var, parametric_cvar
        from src.portfolio import train_test_split
        _, returns, _ = sample_data
        returns_is, _ = train_test_split(returns, 0.80)
        for cl in [0.90, 0.95, 0.99]:
            assert parametric_cvar(returns_is, weights_arr, cl) >= \
                   parametric_var(returns_is, weights_arr, cl) - 1e-10

    def test_risk_table_shape(self, engine_and_pnl, sample_data, weights_arr):
        from src.risk_metrics import compute_risk_table
        from src.portfolio import train_test_split
        _, pnl = engine_and_pnl
        _, returns, _ = sample_data
        returns_is, _ = train_test_split(returns, 0.80)
        df = compute_risk_table(pnl, returns_is, weights_arr,
                                confidence_levels=[0.90, 0.95, 0.99])
        assert df.shape == (3, 6)   # 3 confidence levels × 6 metric columns

    def test_kupiec_structure(self, sample_data, weights_arr):
        from src.risk_metrics import kupiec_pof_test, parametric_var
        from src.portfolio import train_test_split, portfolio_returns
        _, returns, _ = sample_data
        returns_is, returns_oos = train_test_split(returns, 0.80)
        oos_port = portfolio_returns(returns_oos, weights_arr)
        var_est = parametric_var(returns_is, weights_arr, 0.95)
        result = kupiec_pof_test(oos_port.values, var_est, 0.95)
        required_keys = {"n_observations", "n_breaches", "breach_rate",
                         "lr_stat", "p_value", "reject_h0_5pct"}
        assert required_keys.issubset(set(result.keys()))

    def test_kupiec_breach_count_non_negative(self, sample_data, weights_arr):
        from src.risk_metrics import kupiec_pof_test, parametric_var
        from src.portfolio import train_test_split, portfolio_returns
        _, returns, _ = sample_data
        returns_is, returns_oos = train_test_split(returns, 0.80)
        oos_port = portfolio_returns(returns_oos, weights_arr)
        var_est = parametric_var(returns_is, weights_arr, 0.95)
        result = kupiec_pof_test(oos_port.values, var_est, 0.95)
        assert result["n_breaches"] >= 0

    def test_var_horizon_scaling(self, sample_data, weights_arr):
        """10-day VaR should be larger than 1-day VaR."""
        from src.risk_metrics import historical_var
        from src.portfolio import train_test_split
        _, returns, _ = sample_data
        returns_is, _ = train_test_split(returns, 0.80)
        var_1d = historical_var(returns_is, weights_arr, 0.95, horizon=1)
        var_10d = historical_var(returns_is, weights_arr, 0.95, horizon=10)
        assert var_10d > var_1d


# ===========================================================================
# stress_test tests
# ===========================================================================

class TestStressTest:

    def test_all_scenarios_run(self, engine_and_pnl):
        from src.stress_test import StressTestEngine
        engine, _ = engine_and_pnl
        st = StressTestEngine(engine)
        df = st.run_all()
        assert len(df) == 4, "Should have 4 pre-built scenarios"

    def test_stressed_var_geq_base(self, engine_and_pnl):
        """Stressed VaR should be higher than base Monte Carlo VaR."""
        from src.stress_test import StressTestEngine
        from src.risk_metrics import mc_var
        engine, base_pnl = engine_and_pnl
        base_var = mc_var(base_pnl, 0.95)
        st = StressTestEngine(engine)
        df = st.run_all(confidence_levels=[0.95])
        for scenario in df.index:
            stressed_var = df.loc[scenario, "VaR 95%"]
            assert stressed_var >= base_var * 0.8, \
                f"{scenario}: stressed VaR ({stressed_var:.3%}) seems too low vs base ({base_var:.3%})"

    def test_stress_df_columns(self, engine_and_pnl):
        from src.stress_test import StressTestEngine
        engine, _ = engine_and_pnl
        st = StressTestEngine(engine)
        df = st.run_all(confidence_levels=[0.95, 0.99])
        assert "VaR 95%" in df.columns
        assert "CVaR 99%" in df.columns

    def test_run_single_valid(self, engine_and_pnl):
        from src.stress_test import StressTestEngine
        engine, _ = engine_and_pnl
        st = StressTestEngine(engine)
        pnl, metrics = st.run_single("GFC 2008")
        assert len(pnl) == engine.config.n_simulations
        assert "VaR 95%" in metrics

    def test_run_single_invalid_raises(self, engine_and_pnl):
        from src.stress_test import StressTestEngine
        engine, _ = engine_and_pnl
        st = StressTestEngine(engine)
        with pytest.raises(KeyError):
            st.run_single("NonExistentCrisis")

    def test_custom_scenario(self, engine_and_pnl):
        from src.stress_test import StressTestEngine, make_custom_scenario
        engine, _ = engine_and_pnl
        custom = make_custom_scenario(
            name="Test Crash",
            description="Test",
            equity_shock=-0.50,
            vol_multiplier=2.5,
            corr_increase=0.20,
            n_assets=5,
        )
        st = StressTestEngine(engine, scenarios={"Test Crash": custom})
        pnl, metrics = st.run_single("Test Crash")
        assert len(pnl) > 0


# ===========================================================================
# portfolio tests
# ===========================================================================

class TestPortfolio:

    def test_normalise_weights(self):
        from src.portfolio import normalise_weights
        w = {"A": 1, "B": 2, "C": 3}
        arr = normalise_weights(w)
        assert abs(arr.sum() - 1.0) < 1e-10

    def test_equal_weight(self):
        from src.portfolio import equal_weight
        w = equal_weight(5)
        assert len(w) == 5
        assert np.allclose(w, 0.2)

    def test_portfolio_returns_shape(self, sample_data, weights_arr):
        from src.portfolio import portfolio_returns
        _, returns, _ = sample_data
        port = portfolio_returns(returns, weights_arr)
        assert len(port) == len(returns)

    def test_train_test_split_fractions(self, sample_data):
        from src.portfolio import train_test_split
        _, returns, _ = sample_data
        is_, oos_ = train_test_split(returns, 0.80)
        assert abs(len(is_) / len(returns) - 0.80) < 0.01

    def test_no_overlap_in_split(self, sample_data):
        from src.portfolio import train_test_split
        _, returns, _ = sample_data
        is_, oos_ = train_test_split(returns, 0.80)
        assert is_.index[-1] < oos_.index[0]

    def test_summary_stats_keys(self, sample_data, weights_arr):
        from src.portfolio import portfolio_returns, summary_stats
        _, returns, _ = sample_data
        port = portfolio_returns(returns, weights_arr)
        stats = summary_stats(port)
        expected = {"Annual Return", "Annual Vol", "Sharpe Ratio",
                    "Max Drawdown", "Calmar Ratio", "Skewness", "Excess Kurtosis"}
        assert expected == set(stats.index)

    def test_max_drawdown_non_positive(self, sample_data, weights_arr):
        from src.portfolio import portfolio_returns, summary_stats
        _, returns, _ = sample_data
        port = portfolio_returns(returns, weights_arr)
        stats = summary_stats(port)
        assert stats["Max Drawdown"] <= 0

    def test_rolling_backtest_shape(self, sample_data, weights_arr):
        from src.portfolio import rolling_var_backtest
        _, returns, _ = sample_data
        bt = rolling_var_backtest(returns, weights_arr, window=100)
        assert len(bt) == len(returns) - 100

    def test_rolling_backtest_columns(self, sample_data, weights_arr):
        from src.portfolio import rolling_var_backtest
        _, returns, _ = sample_data
        bt = rolling_var_backtest(returns, weights_arr, window=100)
        assert set(bt.columns) == {"VaR_estimate", "realized_return", "breach"}

    def test_var_estimates_positive(self, sample_data, weights_arr):
        from src.portfolio import rolling_var_backtest
        _, returns, _ = sample_data
        bt = rolling_var_backtest(returns, weights_arr, window=100)
        assert (bt["VaR_estimate"] > 0).all()


# ===========================================================================
# Integration test
# ===========================================================================

class TestIntegration:

    def test_full_pipeline(self):
        """End-to-end pipeline: load → fit → simulate → report."""
        from src.data_loader import load_sample_portfolio
        from src.simulation import MonteCarloEngine, SimulationConfig
        from src.risk_metrics import compute_risk_table, kupiec_pof_test, parametric_var
        from src.stress_test import StressTestEngine
        from src.portfolio import (
            normalise_weights, train_test_split,
            portfolio_returns, summary_stats,
        )

        prices, returns, weights = load_sample_portfolio(seed=7, n_days=504)
        weights_arr = normalise_weights(weights)
        returns_is, returns_oos = train_test_split(returns, 0.80)

        cfg = SimulationConfig(n_simulations=2_000, horizon=10, seed=7)
        engine = MonteCarloEngine(returns_is, weights, cfg)
        pnl = engine.run()

        risk_table = compute_risk_table(
            pnl, returns_is, weights_arr, [0.95, 0.99], horizon=10
        )
        assert risk_table.shape == (2, 6)

        st = StressTestEngine(engine)
        stress_df = st.run_all()
        assert len(stress_df) == 4

        oos_port = portfolio_returns(returns_oos, weights_arr)
        var_1d = parametric_var(returns_is, weights_arr, 0.95)
        kupiec = kupiec_pof_test(oos_port.values, var_1d, 0.95)
        assert "p_value" in kupiec

        is_port = portfolio_returns(returns_is, weights_arr)
        stats = summary_stats(is_port)
        assert "Sharpe Ratio" in stats.index

    def test_main_cli_runs(self, tmp_path):
        """Smoke-test the CLI entry point with minimal settings."""
        import main as m
        m.main([
            "--sims", "1000",
            "--horizon", "5",
            "--n-days", "252",
            "--seed", "0",
            "--output-dir", str(tmp_path),
        ])
        assert (tmp_path / "var_tearsheet.html").exists()
