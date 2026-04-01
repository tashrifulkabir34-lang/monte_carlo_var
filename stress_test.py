"""
stress_test.py
==============
Stress testing scenarios for portfolio risk analysis.

Three pre-built historical scenarios are implemented:
    - GFC 2008     : Peak stress period (Sep–Nov 2008)
    - COVID-19 2020: Market crash (Feb–Mar 2020)
    - Dot-com 2000 : Technology sector bust

Each scenario applies calibrated shocked returns to the simulated paths
so that the tail behaviour reflects crisis conditions rather than the
calm historical average.

Additionally, a `CustomScenario` class allows user-defined factor shocks.

References
----------
- BIS Working Paper 314: "Value-at-Risk and Expected Shortfall under
  extreme conditions" (2010).
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .simulation import MonteCarloEngine, SimulationConfig


# ---------------------------------------------------------------------------
# Pre-built scenario definitions
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    """
    A named stress scenario defined by shocked asset parameters.

    Parameters
    ----------
    name : str
        Human-readable scenario label.
    description : str
        Brief description of the event.
    mu_shocks : np.ndarray
        Additive shocks (annualised) to each asset's drift (negative = crisis).
    vol_multiplier : float
        Multiplicative factor applied to each asset's volatility.
    corr_increase : float
        Additive increase to all off-diagonal correlation entries,
        clipped to [-1, 1].  Captures correlation spikes in crises.
    """
    name: str
    description: str
    mu_shocks: np.ndarray
    vol_multiplier: float
    corr_increase: float


def _build_scenarios(n_assets: int) -> Dict[str, Scenario]:
    """
    Construct the dictionary of pre-built stress scenarios for n_assets.

    Returns
    -------
    dict
        Keys are scenario names; values are Scenario dataclass instances.
    """
    return {
        "GFC 2008": Scenario(
            name="GFC 2008",
            description=(
                "Global Financial Crisis peak stress (Sep–Nov 2008). "
                "S&P 500 fell ~45% from peak; volatility (VIX) exceeded 80."
            ),
            mu_shocks=np.array([-0.60, -0.80, -0.30, -0.55, -0.20][:n_assets]),
            vol_multiplier=3.5,
            corr_increase=0.30,
        ),
        "COVID-19 2020": Scenario(
            name="COVID-19 2020",
            description=(
                "COVID-19 market crash (Feb–Mar 2020). "
                "S&P 500 fell ~34% in 33 days; fastest bear market on record."
            ),
            mu_shocks=np.array([-0.45, -0.40, -0.25, -0.60, -0.15][:n_assets]),
            vol_multiplier=2.8,
            corr_increase=0.25,
        ),
        "Dot-com 2000": Scenario(
            name="Dot-com 2000",
            description=(
                "Technology bust (Mar 2000 – Oct 2002). "
                "NASDAQ fell ~78%; prolonged drawdown over 2.5 years."
            ),
            mu_shocks=np.array([-0.85, -0.25, -0.15, -0.10, -0.05][:n_assets]),
            vol_multiplier=2.0,
            corr_increase=0.15,
        ),
        "Mild Recession": Scenario(
            name="Mild Recession",
            description=(
                "Generic mild recession scenario. "
                "Moderate drawdown with moderate volatility increase."
            ),
            mu_shocks=np.array([-0.20, -0.25, -0.15, -0.18, -0.08][:n_assets]),
            vol_multiplier=1.5,
            corr_increase=0.10,
        ),
    }


# ---------------------------------------------------------------------------
# Stress test engine
# ---------------------------------------------------------------------------

class StressTestEngine:
    """
    Apply stress scenarios to a MonteCarloEngine and compute stressed VaR/CVaR.

    Parameters
    ----------
    engine : MonteCarloEngine
        A fitted (not necessarily run) Monte Carlo engine.
    scenarios : dict, optional
        Dictionary of Scenario objects.  Defaults to pre-built scenarios.
    """

    def __init__(
        self,
        engine: MonteCarloEngine,
        scenarios: Optional[Dict[str, Scenario]] = None,
    ) -> None:
        self.engine = engine
        self.n_assets = engine.n_assets
        self.scenarios = scenarios or _build_scenarios(self.n_assets)

    def _shocked_pnl(self, scenario: Scenario) -> np.ndarray:
        """
        Re-run the Monte Carlo engine with shocked parameters.

        Shock protocol
        --------------
        1. mu_shocked  = mu + mu_shocks (annualised drift reduction)
        2. sig_shocked = sigma * vol_multiplier
        3. corr_shocked = clip(corr + corr_increase * off-diag, -1, 1)
        4. Re-Cholesky the shocked correlation.

        If the shocked correlation is not PD (can happen with large
        corr_increase), Tikhonov regularisation is applied.

        Returns
        -------
        np.ndarray
            Simulated portfolio P&L under the stress scenario.
        """
        cfg = self.engine.config
        rng = np.random.default_rng(cfg.seed + 1)   # different seed to base

        mu_s = self.engine.mu + scenario.mu_shocks
        sig_s = self.engine.sigma * scenario.vol_multiplier

        # Shocked correlation
        corr_s = self.engine.corr.copy()
        mask = ~np.eye(self.n_assets, dtype=bool)    # off-diagonal mask
        corr_s[mask] = np.clip(corr_s[mask] + scenario.corr_increase, -0.99, 0.99)
        np.fill_diagonal(corr_s, 1.0)               # ensure unit diagonal

        # Cholesky with iterative Tikhonov regularisation
        L_s = None
        for reg in [0.0, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 0.1]:
            try:
                mat = corr_s + reg * np.eye(self.n_assets)
                # Re-normalise diagonal to 1 after regularisation
                d = np.sqrt(np.diag(mat))
                mat = mat / np.outer(d, d)
                L_s = np.linalg.cholesky(mat)
                break
            except np.linalg.LinAlgError:
                continue
        if L_s is None:
            # Last resort: use identity (uncorrelated shocks)
            L_s = np.eye(self.n_assets)

        dt = cfg.dt
        N, M, T = self.n_assets, cfg.n_simulations, cfg.horizon

        mu_d = (mu_s - 0.5 * sig_s**2) * dt
        sig_d = sig_s * np.sqrt(dt)

        z = rng.standard_normal((T * M, N))
        z_corr = z @ L_s.T
        log_rets = (mu_d + sig_d * z_corr).reshape(T, M, N)
        cum_log = log_rets.sum(axis=0)
        simple_rets = np.exp(cum_log) - 1.0
        return simple_rets @ self.engine.weights

    def run_all(
        self, confidence_levels: List[float] = [0.95, 0.99]
    ) -> pd.DataFrame:
        """
        Run all pre-built stress scenarios and return a summary DataFrame.

        Returns
        -------
        pd.DataFrame
            Index: scenario names.
            Columns: VaR and CVaR at each confidence level, plus
            description.
        """
        from .risk_metrics import mc_var, mc_cvar

        rows = []
        for name, scenario in self.scenarios.items():
            pnl = self._shocked_pnl(scenario)
            row: Dict[str, object] = {"Scenario": name}
            for cl in confidence_levels:
                row[f"VaR {int(cl*100)}%"] = mc_var(pnl, cl)
                row[f"CVaR {int(cl*100)}%"] = mc_cvar(pnl, cl)
            row["Description"] = scenario.description
            rows.append(row)

        df = pd.DataFrame(rows).set_index("Scenario")
        return df

    def run_single(
        self,
        scenario_name: str,
        confidence_levels: List[float] = [0.95, 0.99],
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Run a single named scenario.

        Returns
        -------
        pnl : np.ndarray
            Stressed portfolio P&L array.
        metrics : dict
            VaR and CVaR at each confidence level.
        """
        from .risk_metrics import mc_var, mc_cvar

        if scenario_name not in self.scenarios:
            raise KeyError(
                f"Unknown scenario '{scenario_name}'. "
                f"Available: {list(self.scenarios.keys())}"
            )
        pnl = self._shocked_pnl(self.scenarios[scenario_name])
        metrics = {}
        for cl in confidence_levels:
            metrics[f"VaR {int(cl*100)}%"] = mc_var(pnl, cl)
            metrics[f"CVaR {int(cl*100)}%"] = mc_cvar(pnl, cl)
        return pnl, metrics


# ---------------------------------------------------------------------------
# Custom scenario helper
# ---------------------------------------------------------------------------

def make_custom_scenario(
    name: str,
    description: str,
    equity_shock: float,
    vol_multiplier: float,
    corr_increase: float,
    n_assets: int,
) -> Scenario:
    """
    Build a custom scenario with a uniform equity shock across all assets.

    Parameters
    ----------
    name : str
        Scenario label.
    description : str
        Brief description.
    equity_shock : float
        Annualised drift shock, applied uniformly (negative = crash).
    vol_multiplier : float
        Volatility scaling factor.
    corr_increase : float
        Off-diagonal correlation shock.
    n_assets : int
        Number of assets in the portfolio.

    Returns
    -------
    Scenario
    """
    return Scenario(
        name=name,
        description=description,
        mu_shocks=np.full(n_assets, equity_shock),
        vol_multiplier=vol_multiplier,
        corr_increase=corr_increase,
    )
