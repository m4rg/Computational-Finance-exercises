## Exercise: Portfolio Simulation and Martingale Test (`portfolio_martingale_simulation.py`)

This script performs a Monte Carlo simulation of a three‑asset portfolio under the log‑normal model. It addresses three main points:

1. **Consistency of the correlation matrix** – checks whether the given correlation matrix is symmetric and positive definite (all eigenvalues > 0).
2. **Martingale property for each asset** – verifies that the expected price of each asset at time T equals its initial price (since the risk‑free rate is assumed zero).
3. **Martingale property for the whole portfolio** – verifies that the expected portfolio value at time T equals its initial value.

### Input Data
- Weights: [0.5, 0.3, 0.2]
- Volatilities: [0.2, 0.3, 0.4]
- Correlation matrix: