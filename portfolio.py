"""
portfolio.py
============
Portfolio construction helpers: weight management, return aggregation,
in-sample / out-of-sample splitting, and rolling VaR backtest utilities.

The standard split convention used throughout this engine:
    - In-sample  (IS) : first 80% of the return history → parameter estimation
    - Out-of-sample (OOS): last 20%                      → model validation

This prevents look-ahead bias and ensures all reported metrics reflect
genuine out-of-sample performance.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional


# ---------------------------------------------------------------------------
# Weight utilities
# ---------------------------------------------------------------------------

def normalise_weights(weights: Dict[str, float]) -> np.ndarray:
    """
    Convert a weight dict to a normalised numpy array.

    Parameters
    ----------
    weights : Dict[str, float]
        Keys should match DataFrame column order.

    Returns
    -------
    np.ndarray
        Weights summing to 1.
    """
    w = np.array(list(weights.values()), dtype=float)
    return w / w.sum()


def equal_weight(n: int) -> np.ndarray:
    """Return an equal-weight vector of length n."""
    return np.ones(n) / n


# ---------------------------------------------------------------------------
# Return aggregation
# ---------------------------------------------------------------------------

def portfolio_returns(
    returns: pd.DataFrame, weights: np.ndarray
) -> pd.Series:
    """
    Compute daily portfolio log-returns from asset returns and weights.

    Parameters
    ----------
    returns : pd.DataFrame
        Asset log-return matrix.
    weights : np.ndarray
        Weight vector (should sum to 1).

    Returns
    -------
    pd.Series
        Daily portfolio returns.
    """
    return pd.Series(
        returns.values @ weights,
        index=returns.index,
        name="Portfolio",
    )


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def train_test_split(
    returns: pd.DataFrame,
    train_frac: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split a return DataFrame into in-sample and out-of-sample periods.

    Parameters
    ----------
    returns : pd.DataFrame
        Full return history.
    train_frac : float
        Fraction of observations to use for training.

    Returns
    -------
    train : pd.DataFrame
        In-sample returns.
    test : pd.DataFrame
        Out-of-sample returns.
    """
    n = len(returns)
    cutoff = int(n * train_frac)
    return returns.iloc[:cutoff], returns.iloc[cutoff:]


# ---------------------------------------------------------------------------
# Portfolio summary statistics
# ---------------------------------------------------------------------------

def summary_stats(port_returns: pd.Series, freq: int = 252) -> pd.Series:
    """
    Compute standard annualised performance statistics.

    Parameters
    ----------
    port_returns : pd.Series
        Daily portfolio returns.
    freq : int
        Trading days per year (default 252).

    Returns
    -------
    pd.Series
        Named statistics: Annual Return, Annual Vol, Sharpe, Max Drawdown,
        Skewness, Excess Kurtosis, Calmar Ratio.
    """
    r = port_returns.dropna()
    ann_ret = r.mean() * freq
    ann_vol = r.std(ddof=1) * np.sqrt(freq)
    sharpe = ann_ret / ann_vol if ann_vol != 0 else np.nan

    # Maximum drawdown
    cumulative = (1 + r).cumprod()
    rolling_max = cumulative.cummax()
    drawdowns = cumulative / rolling_max - 1
    max_dd = drawdowns.min()

    calmar = ann_ret / abs(max_dd) if max_dd != 0 else np.nan

    from scipy.stats import skew, kurtosis
    sk = float(skew(r))
    kurt = float(kurtosis(r))    # excess kurtosis (Fisher definition)

    return pd.Series({
        "Annual Return":    round(ann_ret, 4),
        "Annual Vol":       round(ann_vol, 4),
        "Sharpe Ratio":     round(sharpe, 4),
        "Max Drawdown":     round(max_dd, 4),
        "Calmar Ratio":     round(calmar, 4),
        "Skewness":         round(sk, 4),
        "Excess Kurtosis":  round(kurt, 4),
    })


# ---------------------------------------------------------------------------
# Rolling VaR backtest
# ---------------------------------------------------------------------------

def rolling_var_backtest(
    returns: pd.DataFrame,
    weights: np.ndarray,
    window: int = 252,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """
    Compute rolling historical VaR and flag actual breaches.

    Uses an expanding (min 60 obs) or fixed rolling window of historical
    returns to produce a daily 1-day VaR estimate, then compares it
    against the realised next-day portfolio return.

    Parameters
    ----------
    returns : pd.DataFrame
        Full asset return history.
    weights : np.ndarray
        Portfolio weight vector.
    window : int
        Look-back window for rolling estimation (trading days).
    confidence : float
        VaR confidence level.

    Returns
    -------
    pd.DataFrame
        Columns: date, VaR_estimate, realized_return, breach.
    """
    port_ret = portfolio_returns(returns, weights)
    n = len(port_ret)
    var_estimates = []
    breaches = []

    for i in range(window, n):
        hist = port_ret.iloc[i - window: i].values
        var_est = float(-np.percentile(hist, (1 - confidence) * 100))
        realized = float(port_ret.iloc[i])
        var_estimates.append(var_est)
        breaches.append(realized < -var_est)

    df = pd.DataFrame({
        "VaR_estimate":    var_estimates,
        "realized_return": port_ret.iloc[window:].values,
        "breach":          breaches,
    }, index=port_ret.index[window:])

    return df
