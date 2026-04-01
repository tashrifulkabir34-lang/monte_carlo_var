"""
Monte Carlo VaR Calculator
==========================
A professional-grade portfolio risk engine implementing Monte Carlo simulation
for Value-at-Risk (VaR) and Expected Shortfall (CVaR) estimation.

Modules
-------
- simulation    : Correlated GBM path generation via Cholesky decomposition
- risk_metrics  : VaR, CVaR, Historical VaR, Parametric VaR
- stress_test   : Stress scenario engine (2008 GFC, COVID-19, Custom)
- portfolio     : Portfolio construction and return aggregation
- reporting     : HTML tearsheet and console reporting
- data_loader   : Synthetic and historical data utilities
"""

__version__ = "1.0.0"
__author__ = "Tasrif"
