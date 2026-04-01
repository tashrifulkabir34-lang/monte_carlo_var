"""
data_loader.py
==============
Utilities for generating synthetic portfolio data and loading historical
price series. All synthetic data uses realistic equity parameters calibrated
to long-run S&P 500 sector statistics.

Functions
---------
- generate_synthetic_prices   : GBM-based synthetic price history
- compute_log_returns         : Log return computation from price series
- load_sample_portfolio       : Pre-built 5-asset sample portfolio
"""

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict


# ---------------------------------------------------------------------------
# Constants — calibrated to approximate real S&P 500 sector statistics
# ---------------------------------------------------------------------------
ASSET_PARAMS: Dict[str, Dict[str, float]] = {
    "Tech (QQQ)":      {"mu": 0.18, "sigma": 0.22},
    "Finance (XLF)":   {"mu": 0.12, "sigma": 0.20},
    "Healthcare (XLV)":{"mu": 0.10, "sigma": 0.15},
    "Energy (XLE)":    {"mu": 0.08, "sigma": 0.25},
    "Utilities (XLU)": {"mu": 0.06, "sigma": 0.12},
}

# Realistic long-run sector correlation matrix (lower triangle = upper triangle)
SECTOR_CORR: np.ndarray = np.array([
    [1.00, 0.65, 0.45, 0.35, 0.20],
    [0.65, 1.00, 0.50, 0.55, 0.30],
    [0.45, 0.50, 1.00, 0.30, 0.35],
    [0.35, 0.55, 0.30, 1.00, 0.25],
    [0.20, 0.30, 0.35, 0.25, 1.00],
])


def generate_synthetic_prices(
    n_assets: int = 5,
    n_days: int = 1260,          # 5 years of trading days
    seed: int = 42,
    dt: float = 1 / 252,
) -> pd.DataFrame:
    """
    Generate correlated synthetic asset prices using Geometric Brownian Motion.

    Uses the Cholesky factorisation of the sector correlation matrix to
    produce correlated Wiener increments, then applies the GBM exact
    discretisation:

        S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)

    where Z ~ Cholesky(rho) * N(0,I).

    Parameters
    ----------
    n_assets : int
        Number of assets (max 5 to match ASSET_PARAMS).
    n_days : int
        Number of trading days to simulate.
    seed : int
        NumPy random seed for reproducibility.
    dt : float
        Time step in years (default 1/252 for daily).

    Returns
    -------
    pd.DataFrame
        Shape (n_days+1, n_assets) — price levels indexed by date.
    """
    if n_assets > len(ASSET_PARAMS):
        raise ValueError(f"n_assets cannot exceed {len(ASSET_PARAMS)}.")

    rng = np.random.default_rng(seed)
    asset_names = list(ASSET_PARAMS.keys())[:n_assets]
    mus = np.array([ASSET_PARAMS[a]["mu"] for a in asset_names])
    sigmas = np.array([ASSET_PARAMS[a]["sigma"] for a in asset_names])
    corr = SECTOR_CORR[:n_assets, :n_assets]

    # Cholesky decomposition — ensures positive-definiteness
    L = np.linalg.cholesky(corr)

    # Correlated standard normals: shape (n_days, n_assets)
    Z_independent = rng.standard_normal((n_days, n_assets))
    Z_correlated = Z_independent @ L.T

    # GBM exact discretisation
    drift = (mus - 0.5 * sigmas**2) * dt
    diffusion = sigmas * np.sqrt(dt) * Z_correlated
    log_increments = drift + diffusion            # (n_days, n_assets)

    # Cumulative product gives price paths; start at S0 = 100
    log_prices = np.vstack([np.zeros(n_assets), np.cumsum(log_increments, axis=0)])
    prices = 100.0 * np.exp(log_prices)

    # Build date index (business days)
    end_date = pd.Timestamp("2024-12-31")
    dates = pd.bdate_range(end=end_date, periods=n_days + 1)
    return pd.DataFrame(prices, index=dates, columns=asset_names)


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns from a price DataFrame.

    Log returns are preferred over simple returns for multi-period
    aggregation and their approximate normality properties.

    Parameters
    ----------
    prices : pd.DataFrame
        Price levels (any shape, must not contain zeros or NaN).

    Returns
    -------
    pd.DataFrame
        Log returns, same columns, length = len(prices) - 1.
    """
    if prices.isnull().any().any():
        raise ValueError("Price DataFrame contains NaN values.")
    return np.log(prices / prices.shift(1)).dropna()


def load_sample_portfolio(
    seed: int = 42,
    n_days: int = 1260,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """
    Load the pre-built 5-asset sample portfolio.

    Returns
    -------
    prices : pd.DataFrame
        Synthetic daily price levels.
    returns : pd.DataFrame
        Daily log returns.
    weights : dict
        Equal-weight portfolio weights.
    """
    prices = generate_synthetic_prices(n_assets=5, n_days=n_days, seed=seed)
    returns = compute_log_returns(prices)
    n = prices.shape[1]
    weights = {col: 1.0 / n for col in prices.columns}
    return prices, returns, weights
