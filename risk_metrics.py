"""
risk_metrics.py
===============
Portfolio risk metric calculators supporting three methodologies:

1.  **Monte Carlo VaR / CVaR** — from simulated P&L distribution.
2.  **Historical Simulation VaR / CVaR** — directly from empirical returns.
3.  **Parametric (Gaussian) VaR / CVaR** — closed-form normal assumption.

All functions return *loss* as a positive number at a given confidence level
(e.g., VaR(95%) = 3.1% means the portfolio loses more than 3.1% with 5%
probability).

References
----------
- Basel Committee on Banking Supervision (2019). "Minimum capital requirements
  for market risk." BIS.
- McNeil, A., Frey, R., & Embrechts, P. (2015). "Quantitative Risk Management."
  Princeton University Press.
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
RiskTable = Dict[str, Dict[str, float]]


# ---------------------------------------------------------------------------
# Monte Carlo VaR / CVaR
# ---------------------------------------------------------------------------

def mc_var(pnl: np.ndarray, confidence: float = 0.95) -> float:
    """
    Monte Carlo Value-at-Risk.

    Parameters
    ----------
    pnl : np.ndarray
        Simulated portfolio P&L (fractional returns).  Losses are negative.
    confidence : float
        Confidence level, e.g. 0.95 for 95% VaR.

    Returns
    -------
    float
        VaR as a positive loss fraction.
    """
    return float(-np.percentile(pnl, (1 - confidence) * 100))


def mc_cvar(pnl: np.ndarray, confidence: float = 0.95) -> float:
    """
    Monte Carlo Expected Shortfall (CVaR / ES).

    CVaR is the mean of losses *beyond* the VaR threshold — a coherent
    risk measure unlike VaR.

    Parameters
    ----------
    pnl : np.ndarray
        Simulated portfolio P&L.
    confidence : float
        Confidence level.

    Returns
    -------
    float
        CVaR as a positive loss fraction.
    """
    var = mc_var(pnl, confidence)
    tail = pnl[pnl <= -var]
    if len(tail) == 0:
        return var
    return float(-tail.mean())


# ---------------------------------------------------------------------------
# Historical Simulation VaR / CVaR
# ---------------------------------------------------------------------------

def historical_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
) -> float:
    """
    Historical Simulation Value-at-Risk.

    Computes realised daily portfolio returns from the empirical history
    and takes the appropriate quantile.  No distributional assumption is
    made — this is the 'model-free' benchmark.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log-return matrix.
    weights : np.ndarray
        Portfolio weight vector (must sum to 1).
    confidence : float
        Confidence level.
    horizon : int
        Risk horizon in days.  For H > 1 the square-root-of-time scaling
        is applied (standard Basel approximation).

    Returns
    -------
    float
        VaR as a positive loss fraction.
    """
    port_returns = (returns.values @ weights)
    scaled = port_returns * np.sqrt(horizon)
    return float(-np.percentile(scaled, (1 - confidence) * 100))


def historical_cvar(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
) -> float:
    """
    Historical Simulation Expected Shortfall.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log-return matrix.
    weights : np.ndarray
        Portfolio weight vector.
    confidence : float
        Confidence level.
    horizon : int
        Risk horizon in days.

    Returns
    -------
    float
        CVaR as a positive loss fraction.
    """
    port_returns = (returns.values @ weights)
    scaled = port_returns * np.sqrt(horizon)
    var = float(-np.percentile(scaled, (1 - confidence) * 100))
    tail = scaled[scaled <= -var]
    if len(tail) == 0:
        return var
    return float(-tail.mean())


# ---------------------------------------------------------------------------
# Parametric (Gaussian) VaR / CVaR
# ---------------------------------------------------------------------------

def parametric_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
) -> float:
    """
    Parametric (Normal / Gaussian) Value-at-Risk.

    Assumes portfolio returns are normally distributed.  Closed-form:

        VaR = -(mu_p * H - z_alpha * sigma_p * sqrt(H))

    where mu_p and sigma_p are the daily portfolio mean and volatility,
    H = horizon, and z_alpha = Phi^{-1}(1 - confidence).

    This is the quickest to compute but underestimates tail risk in
    practice due to fat tails / skewness.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log-return matrix.
    weights : np.ndarray
        Portfolio weight vector.
    confidence : float
        Confidence level.
    horizon : int
        Risk horizon in days.

    Returns
    -------
    float
        VaR as a positive loss fraction.
    """
    port_returns = returns.values @ weights
    mu_p = port_returns.mean()
    sigma_p = port_returns.std(ddof=1)
    z = stats.norm.ppf(1 - confidence)
    return float(-(mu_p * horizon + z * sigma_p * np.sqrt(horizon)))


def parametric_cvar(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
) -> float:
    """
    Parametric (Normal / Gaussian) Expected Shortfall.

    Closed-form under normality:

        CVaR = -(mu_p * H - sigma_p * sqrt(H) * phi(z_alpha) / (1 - alpha))

    where phi is the standard normal PDF.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log-return matrix.
    weights : np.ndarray
        Portfolio weight vector.
    confidence : float
        Confidence level.
    horizon : int
        Risk horizon in days.

    Returns
    -------
    float
        CVaR as a positive loss fraction.
    """
    port_returns = returns.values @ weights
    mu_p = port_returns.mean()
    sigma_p = port_returns.std(ddof=1)
    z = stats.norm.ppf(1 - confidence)
    phi_z = stats.norm.pdf(z)
    alpha = 1 - confidence
    cvar_1d = -(mu_p - sigma_p * phi_z / alpha)
    return float(cvar_1d * np.sqrt(horizon))


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def compute_risk_table(
    mc_pnl: np.ndarray,
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence_levels: List[float] = [0.90, 0.95, 0.99],
    horizon: int = 10,
) -> pd.DataFrame:
    """
    Compute a comparison table of VaR and CVaR across all three methods
    and multiple confidence levels.

    Parameters
    ----------
    mc_pnl : np.ndarray
        Simulated portfolio P&L array (from MonteCarloEngine.run()).
    returns : pd.DataFrame
        Historical daily log-returns.
    weights : np.ndarray
        Normalised portfolio weight vector.
    confidence_levels : list of float
        Confidence levels to compute metrics at.
    horizon : int
        Risk horizon in trading days.

    Returns
    -------
    pd.DataFrame
        Multi-level columns: (Method, Metric) × confidence levels.
    """
    records = []
    for cl in confidence_levels:
        row = {
            "Confidence": f"{int(cl*100)}%",
            "MC VaR":           mc_var(mc_pnl, cl),
            "MC CVaR":          mc_cvar(mc_pnl, cl),
            "Hist VaR":         historical_var(returns, weights, cl, horizon),
            "Hist CVaR":        historical_cvar(returns, weights, cl, horizon),
            "Param VaR":        parametric_var(returns, weights, cl, horizon),
            "Param CVaR":       parametric_cvar(returns, weights, cl, horizon),
        }
        records.append(row)

    df = pd.DataFrame(records).set_index("Confidence")
    return df


# ---------------------------------------------------------------------------
# Backtest / Out-of-sample breach counting (Kupiec test)
# ---------------------------------------------------------------------------

def kupiec_pof_test(
    port_returns: np.ndarray,
    var_estimate: float,
    confidence: float,
) -> Dict[str, float]:
    """
    Kupiec (1995) Proportion of Failures (POF) test for VaR model validity.

    Tests H0: the empirical breach rate equals (1 - confidence).

    Test statistic:

        LR_POF = -2 * ln[(1-p)^{T-N} * p^N] + 2 * ln[(1-N/T)^{T-N} * (N/T)^N]

    which is chi-squared distributed with 1 degree of freedom under H0.

    Parameters
    ----------
    port_returns : np.ndarray
        Out-of-sample daily portfolio returns.
    var_estimate : float
        VaR estimate (positive loss fraction, 1-day).
    confidence : float
        Confidence level used for VaR estimation.

    Returns
    -------
    dict
        Keys: 'n_breaches', 'breach_rate', 'lr_stat', 'p_value',
              'expected_breaches'.
    """
    T = len(port_returns)
    breaches = (port_returns < -var_estimate).sum()
    N = int(breaches)
    p = 1 - confidence
    p_hat = N / T if T > 0 else 0.0

    # Avoid log(0)
    eps = 1e-12
    p_hat_safe = np.clip(p_hat, eps, 1 - eps)
    p_safe = np.clip(p, eps, 1 - eps)

    lr = -2 * (
        (T - N) * np.log(1 - p_safe) + N * np.log(p_safe)
    ) + 2 * (
        (T - N) * np.log(1 - p_hat_safe) + N * np.log(p_hat_safe)
    )

    p_value = float(1 - stats.chi2.cdf(lr, df=1))

    return {
        "n_observations": T,
        "n_breaches": N,
        "expected_breaches": round(p * T, 1),
        "breach_rate": round(p_hat * 100, 2),
        "lr_stat": round(float(lr), 4),
        "p_value": round(p_value, 4),
        "reject_h0_5pct": p_value < 0.05,
    }
