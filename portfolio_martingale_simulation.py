import numpy as np

# =============================================================================
# INPUT DATA (From Table 3.1 of the lecture notes)
# =============================================================================
# Portfolio weights (asset proportions)
weights = np.array([0.5, 0.3, 0.2])

# Asset volatilities
sigmas = np.array([0.2, 0.3, 0.4])

# Correlation matrix rho
# rho[0,1] = 0.80, rho[0,2] = -0.20, rho[1,2] = -0.60
rho = np.array([
    [1.0,  0.8, -0.2],
    [0.8,  1.0, -0.6],
    [-0.2, -0.6,  1.0]
])

# Simulation settings
S0 = np.array([1.0, 1.0, 1.0])   # Initial price set to 1.0
T = 1.0                          # Time horizon 1 year
num_sims = 100_000               # Number of Monte Carlo paths

# =============================================================================
# PROBLEM 1: CHECK CONSISTENCY OF THE CORRELATION MATRIX
# =============================================================================
# A matrix is consistent if it is symmetric and positive definite.
# It is positive definite if all eigenvalues are > 0.

eigenvalues = np.linalg.eigvals(rho)
is_consistent = np.all(eigenvalues > 0)

print("-" * 60)
print("POINT 1: MATRIX CONSISTENCY")
print("-" * 60)
print(f"Eigenvalues: {eigenvalues}")
print(f"Is the matrix consistent? {is_consistent}")
print("-" * 60 + "\n")


# =============================================================================
# SIMULATION SETUP (Cholesky decomposition)
# =============================================================================
# To generate correlated processes we need the matrix L such that rho = L * L^T.
L = np.linalg.cholesky(rho)

# Generate independent normal shocks and then correlate them
Z = np.random.standard_normal((num_sims, 3))
correlated_Z = Z @ L.T

# Price evolution of the assets (Log-Normal model)
# S(T) = S(0) * exp( -0.5 * sigma^2 * T + sigma * sqrt(T) * Z )
ST = S0 * np.exp(-0.5 * sigmas**2 * T + sigmas * np.sqrt(T) * correlated_Z)


# =============================================================================
# PROBLEM 2: CHECK MARTINGALE PROPERTY FOR EACH ASSET
# =============================================================================
# In the absence of interest rates (r=0), we must have E[S(T)] = S(0).

ST_means = np.mean(ST, axis=0)
# Monte Carlo error at 3 sigma for statistical confidence
ST_errors = 3 * np.std(ST, axis=0) / np.sqrt(num_sims)

print("POINT 2: MARTINGALE OF INDIVIDUAL ASSETS (Target: 1.0)")
print("-" * 60)
for i in range(3):
    print(f"Asset S{i+1}: Mean = {ST_means[i]:.4f} | MC error (+/-) = {ST_errors[i]:.4f}")
print("-" * 60 + "\n")


# =============================================================================
# PROBLEM 3: CHECK MARTINGALE PROPERTY FOR THE PORTFOLIO
# =============================================================================
# The portfolio value is V(t) = sum(weights * asset).
# It must hold that E[V(T)] = V(0).

V0 = np.sum(weights * S0)               # Initial value
VT = np.sum(weights * ST, axis=1)        # Final value in each scenario
VT_mean = np.mean(VT)
VT_error = 3 * np.std(VT) / np.sqrt(num_sims)

print("POINT 3: MARTINGALE OF THE WHOLE PORTFOLIO")
print("-" * 60)
print(f"Initial Value (V0): {V0:.4f}")
print(f"Average Final Value (VT): {VT_mean:.4f} +/- {VT_error:.4f}")
print("-" * 60)