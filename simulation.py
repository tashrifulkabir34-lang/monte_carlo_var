"""
simulation.py
=============
Monte Carlo simulation engine for correlated multi-asset portfolio returns.

The engine implements the standard risk-neutral GBM framework augmented
with a Cholesky-based correlation structure.  All random number generation
is seeded for reproducibility.

Key steps
---------
1.  Estimate mu and sigma from historical returns (MLE).
2.  Estimate the asset correlation matrix and validate positive-definiteness.
3.  Compute the lower Cholesky factor L such that L @ L.T = rho.
4.  Draw T * N_SIM independent standard normals and left-multiply by L.T
    to obtain correlated normals.
5.  Convert to correlated GBM log-returns, then portfolio P&L.

Classes
-------
MonteCarloEngine
    Main simulation class.  Call `.run()` to generate scenario P&L.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass
class SimulationConfig:
    """
    Configuration for a single Monte Carlo run.

    Parameters
    ----------
    n_simulations : int
        Number of independent scenario paths (default 50 000).
    horizon : int
        Risk horizon in trading days (default 10 = Basel 2-week horizon).
    dt : float
        Time step in years (default 1/252).
    seed : int
        Random seed.  Change for out-of-sample checks.
    """
    n_simulations: int = 50_000
    horizon: int = 10
    dt: float = 1 / 252
    seed: int = 0


class MonteCarloEngine:
    """
    Correlated Geometric Brownian Motion Monte Carlo engine.

    Parameters
    ----------
    returns : pd.DataFrame
        Historical daily log-return matrix, shape (T, N_assets).
    weights : Dict[str, float]
        Portfolio weights keyed by asset name.  Need not sum to 1 —
        they are normalised internally.
    config : SimulationConfig
        Simulation hyper-parameters.

    Attributes
    ----------
    mu : np.ndarray
        Annualised mean log-return vector, shape (N,).
    sigma : np.ndarray
        Annualised volatility vector, shape (N,).
    corr : np.ndarray
        (N, N) correlation matrix estimated from historical returns.
    L : np.ndarray
        Lower Cholesky factor of corr.
    portfolio_pnl : np.ndarray or None
        Simulated horizon P&L as a fraction of portfolio value (set after
        calling `.run()`).
    """

    def __init__(
        self,
        returns: pd.DataFrame,
        weights: Dict[str, float],
        config: Optional[SimulationConfig] = None,
    ) -> None:
        self.returns = returns
        self.config = config or SimulationConfig()

        # Normalise weights
        total = sum(weights.values())
        self.weights = np.array(
            [weights[c] / total for c in returns.columns], dtype=float
        )
        self.asset_names = list(returns.columns)
        self.n_assets = len(self.asset_names)

        # Estimate distribution parameters from full history
        self._fit_parameters()

        # Output
        self.portfolio_pnl: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Parameter estimation
    # ------------------------------------------------------------------

    def _fit_parameters(self) -> None:
        """
        Estimate mu, sigma, correlation matrix, and Cholesky factor from
        the historical return matrix.

        Uses daily sample statistics then annualises (×252) for mu,
        (×sqrt(252)) for sigma.  Correlations are scale-invariant so no
        annualisation is needed.

        Raises
        ------
        np.linalg.LinAlgError
            If the estimated correlation matrix is not positive-definite.
            This typically indicates near-collinear assets; use a
            regularised estimator in that case.
        """
        daily_mu = self.returns.mean().values           # (N,)
        daily_sigma = self.returns.std().values         # (N,)

        self.mu = daily_mu * 252                        # annualised
        self.sigma = daily_sigma * np.sqrt(252)        # annualised

        # Pearson correlation matrix
        self.corr = self.returns.corr().values          # (N, N)

        # Lower Cholesky factor — will raise if corr is not PD
        try:
            self.L = np.linalg.cholesky(self.corr)
        except np.linalg.LinAlgError as exc:
            # Nudge the diagonal (Tikhonov regularisation) and retry
            regularised = self.corr + 1e-6 * np.eye(self.n_assets)
            self.L = np.linalg.cholesky(regularised)
            import warnings
            warnings.warn(
                "Correlation matrix was not positive-definite; applied "
                f"1e-6 diagonal regularisation. Original error: {exc}"
            )

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def run(self) -> np.ndarray:
        """
        Run the Monte Carlo simulation.

        Algorithm
        ---------
        For each of `n_simulations` paths, simulate `horizon` daily
        log-return vectors:

            r_t = mu_d * dt + sigma_d * sqrt(dt) * (L @ z_t)

        where z_t ~ N(0, I_N) and mu_d, sigma_d are the *daily*
        drift and volatility scalars respectively.

        The path P&L for a single simulation is then:

            P&L = w.T @ (exp(sum_t r_t) - 1)

        Returns
        -------
        portfolio_pnl : np.ndarray
            Shape (n_simulations,).  Each element is the simulated
            fractional portfolio return over the horizon.
        """
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        dt = cfg.dt
        N, M, T = self.n_assets, cfg.n_simulations, cfg.horizon

        # Daily drift and vol
        mu_d = (self.mu - 0.5 * self.sigma**2) * dt          # (N,)
        sig_d = self.sigma * np.sqrt(dt)                      # (N,)

        # Draw M * T independent standard normals → (T, N, M) via reshape
        z = rng.standard_normal((T * M, N))                   # (T*M, N)

        # Correlate: each row z[i] → L @ z[i]  (broadcast)
        z_corr = z @ self.L.T                                 # (T*M, N)

        # GBM log-returns, shape (T, M, N) after reshape
        log_rets = (mu_d + sig_d * z_corr)                    # (T*M, N)
        log_rets = log_rets.reshape(T, M, N)                  # (T, M, N)

        # Sum over time → cumulative log-return per asset per simulation
        cum_log = log_rets.sum(axis=0)                        # (M, N)

        # Simple (arithmetic) returns from cumulative log
        simple_rets = np.exp(cum_log) - 1.0                  # (M, N)

        # Portfolio P&L = weighted sum of asset returns
        self.portfolio_pnl = simple_rets @ self.weights       # (M,)

        return self.portfolio_pnl

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_correlation_matrix(self) -> pd.DataFrame:
        """Return the estimated correlation matrix as a DataFrame."""
        return pd.DataFrame(
            self.corr, index=self.asset_names, columns=self.asset_names
        )

    def get_parameter_summary(self) -> pd.DataFrame:
        """Return a DataFrame of annualised mu and sigma per asset."""
        return pd.DataFrame(
            {"Annual Mean (mu)": self.mu, "Annual Vol (sigma)": self.sigma},
            index=self.asset_names,
        )
