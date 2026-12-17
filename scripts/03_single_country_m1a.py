import time
from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Select the market using --country US or --country EU.
# Default: US (also convenient for running directly in Spyder).
parser = argparse.ArgumentParser(description="Individual-country AFNS estimation")
parser.add_argument("--country", choices=["US", "EU"], default="US")
args, _ = parser.parse_known_args()
MARKET_FOLDER, FILE_PREFIX = ("US SOFR", "SOFR") if args.country == "US" else ("EU ESTR", "ESTR")
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

# =============================================================================
# 1. DATA: OIS bootstrap
# =============================================================================
FILEPATH = (str(PROJECT_ROOT / 'data' / '260922 Bloomberg data.xlsx'))

MATURITY_MAP = {
    "1M": 1/12, "3M": 1/4, "6M": 1/2, "9M": 3/4,
    "1Y": 1., "2Y": 2., "3Y": 3., "4Y": 4., "5Y": 5.,
    "6Y": 6., "7Y": 7., "8Y": 8., "9Y": 9., "10Y": 10.
}
labels = list(MATURITY_MAP)
tau = np.array(list(MATURITY_MAP.values()), dtype=float)
df = pd.read_excel(FILEPATH, sheet_name=f"{FILE_PREFIX} OIS")
df[labels] = df[labels].astype(float) / 100.
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)
if not (df["Date"].diff().dropna() == pd.Timedelta(days=7)).all():
    raise ValueError("Observations are not exactly seven days apart.")

P = pd.DataFrame(index=df.index)
for m, years in [("1M", 1/12), ("3M", 1/4), ("6M", 1/2),
                 ("9M", 3/4), ("1Y", 1.)]:
    P[m] = 1. / (1. + years * df[m])
for n in range(2, 11):
    m = f"{n}Y"
    P[m] = (1. - df[m] * sum(P[f"{j}Y"] for j in range(1, n))) / (1. + df[m])
Y = -np.log(P[labels].to_numpy(dtype=float)) / tau[None, :]
if not np.isfinite(Y).all():
    raise ValueError("Non-finite bootstrapped yields.")
print(f"{FILE_PREFIX}: {len(Y)} dates, {Y.shape[1]} maturities; delta=1/52")

# =============================================================================
# 2. M0 OPTIMUM AS REFERENCE; M1a HAS ONE EXTRA CORRELATION
# =============================================================================
COUNTRY_DIR = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'Baseline' / MARKET_FOLDER
M0_FILE = COUNTRY_DIR / f"{FILE_PREFIX}_Multistart_Results.xlsx"
M1_DIR = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1a' / MARKET_FOLDER
M1_DIR.mkdir(parents=True, exist_ok=True)

M0_NAMES = ["lambda", "kappa_L", "kappa_S", "kappa_C",
            "theta_L", "theta_S", "theta_C",
            "sigma_L", "sigma_S", "sigma_C", "measurement_sd"]

m0_forward = pd.read_excel(M0_FILE, sheet_name="All Forward Runs")
m0_refined = pd.read_excel(M0_FILE, sheet_name="Refined Candidates")
m0_all = pd.concat([m0_forward, m0_refined], ignore_index=True)
m0_valid = m0_all.loc[
    m0_all["success"].astype(bool)
    & np.isfinite(m0_all["negative_loglik"])
    & (m0_all["negative_loglik"] < 1e90)
].copy()
if m0_valid.empty:
    raise RuntimeError("No valid M0 optimum found in Excel workbook")
m0_best = m0_valid.loc[m0_valid["negative_loglik"].idxmin()]
m0_p = m0_best[M0_NAMES].to_numpy(dtype=float)
m0_nll_saved = float(m0_best["negative_loglik"])

# Parameter order: 11 original M0 parameters, then rho_LS.
# The reference vector corresponds EXACTLY to the saved M0 optimum.
ref = np.r_[m0_p, 0.0]
positive = np.array([0, 1, 2, 3, 7, 8, 9, 10])
theta_indices = np.array([4, 5, 6])
theta_scale = np.array([0.02, 0.02, 0.02])
RHO_INDEX = 11

def unpack(z):
    p = ref.copy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p[positive] *= np.exp(z[positive])
    p[theta_indices] += theta_scale * z[theta_indices]
    p[RHO_INDEX] = np.tanh(z[RHO_INDEX])
    return p


def pack(p):
    z = np.zeros(12)
    z[positive] = np.log(p[positive] / ref[positive])
    z[theta_indices] = (p[theta_indices] - ref[theta_indices]) / theta_scale
    z[RHO_INDEX] = np.arctanh(p[RHO_INDEX])
    return z

print("Loaded M0 optimum:", m0_nll_saved)
print("M1a reference parameters:", ref)

# =============================================================================
# 3. AFNS MEASUREMENT EQUATION AND EXACT CORRELATED OU TRANSITION
# =============================================================================
def ns_loadings(lam):
    x = lam * tau
    slope = -np.expm1(-x) / x
    curvature = slope - np.exp(-x)
    return np.column_stack((np.ones_like(tau), slope, curvature))


def afns_A(lam, sigma, rho):
    # Exact analytical AFNS convexity adjustment, with level-slope covariance.
    e1 = np.exp(-lam * tau)
    e2 = np.exp(-2 * lam * tau)
    I_L = tau**3 / 3.
    I_S = (tau - 2 * (1-e1)/lam + (1-e2)/(2*lam)) / lam**2
    I_C = (4*lam*tau - 11 + (8*lam*tau + 16)*e1
           - (2*lam**2*tau**2 + 6*lam*tau + 5)*e2) / (4*lam**3)
    I_LS = (tau**2 / (2*lam)
            - (1 - (1 + lam*tau)*e1) / lam**3)
    return (0.5 * (sigma[0]**2 * I_L + sigma[1]**2 * I_S
                   + sigma[2]**2 * I_C)
            + rho * sigma[0] * sigma[1] * I_LS)


def ou_matrices(kappa, sigma, rho):
    """Exact stationary and weekly OU covariances for diagonal K, correlated L/S."""
    C = np.diag(sigma**2)
    C[0, 1] = C[1, 0] = rho * sigma[0] * sigma[1]
    ksum = kappa[:, None] + kappa[None, :]
    Vinf = C / ksum
    Q = Vinf * (-np.expm1(-ksum * DELTA))
    return Vinf, Q

DELTA = 1. / 52.
LOG_2PI = np.log(2. * np.pi)


def nll(z, Y_data=None):
    if Y_data is None:
        Y_data = Y
    p = unpack(z)
    if not np.isfinite(p).all() or abs(p[RHO_INDEX]) >= 0.999999:
        return 1e100
    lam, kappa, theta, sigma, h, rho = p[0], p[1:4], p[4:7], p[7:10], p[10], p[11]
    if min(lam, *kappa, *sigma, h) <= 0:
        return 1e100
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            H = ns_loadings(lam)
            intercept = -afns_A(lam, sigma, rho) / tau
            phi = np.exp(-kappa * DELTA)
            Vinf, Q = ou_matrices(kappa, sigma, rho)
            R = h**2 * np.eye(len(tau))
            x = theta.copy()
            V = Vinf.copy()
            ll = 0.
            for obs in Y_data:
                innov = obs - intercept - H @ x
                S = H @ V @ H.T + R
                chol = cho_factor(S, lower=True, check_finite=False)
                Sinv_innov = cho_solve(chol, innov, check_finite=False)
                logdet = 2. * np.log(np.diag(chol[0])).sum()
                ll += 0.5 * (len(tau)*LOG_2PI + logdet + innov @ Sinv_innov)
                K = cho_solve(chol, H @ V, check_finite=False).T
                x = x + K @ innov
                # Joseph form for numerical covariance stability.
                I_KH = np.eye(3) - K @ H
                V = I_KH @ V @ I_KH.T + K @ R @ K.T
                x = theta + phi * (x - theta)
                V = (phi[:, None] * V) * phi[None, :] + Q
        return float(ll) if np.isfinite(ll) else 1e100
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return 1e100


# =============================================================================
# 4. MULTISTART DESIGN
# =============================================================================
# The 15 starting points are generated around the saved M0 optimum.
# The first point is exactly M0 (rho=0).
PARAMETER_NAMES = [
    "lambda", "kappa_L", "kappa_S", "kappa_C",
    "theta_L", "theta_S", "theta_C",
    "sigma_L", "sigma_S", "sigma_C", "measurement_sd", "rho_LS"
]

# Nesting check: M1a at rho=0 must match saved M0 likelihood.
m0_check = nll(np.zeros(12))
print(f"M0 saved nll: {m0_nll_saved:.8f}; nested M1a nll: {m0_check:.8f}")
if not np.isclose(m0_check, m0_nll_saved, atol=1e-4, rtol=0):
    raise RuntimeError("M1a at rho=0 does not reproduce M0 likelihood")
OUTPUT_DIR = M1_DIR
OUTPUT_FILE = OUTPUT_DIR / f"{FILE_PREFIX}_M1a_Multistart_Results.xlsx"
RNG_SEED = 20261101
N_STARTS = 15
NEAR_BEST_TOL = 0.01   # Absolute difference in negative log-likelihood

# Perturbations in scaled coordinates. For positive parameters z is log ratio;
# for theta, z=1 corresponds to an absolute shift of 0.02.
rng = np.random.default_rng(RNG_SEED)
starts = [np.zeros(12)]
for size, count in [(0.20, 4), (0.50, 5), (1.00, 5)]:
    for _ in range(count):
        starts.append(rng.normal(0.0, size, size=12))
starts = np.asarray(starts)
assert len(starts) == N_STARTS

OPTIONS_FORWARD = {
    "maxiter": 1000, "maxfun": 20000,
    "ftol": 1e-12, "gtol": 1e-5, "maxls": 30
}
OPTIONS_CENTRAL = {
    "maxiter": 1000, "maxfun": 20000,
    "ftol": 1e-12, "gtol": 1e-5, "maxls": 30
}


def run_optimization(z0, gradient, options):
    t0 = time.perf_counter()
    result = minimize(nll, z0.copy(), method="L-BFGS-B",
                      jac=gradient, options=options)
    return result, time.perf_counter() - t0


def result_row(run_id, result, seconds, stage):
    row = {
        "run": run_id,
        "stage": stage,
        "success": bool(result.success),
        "message": str(result.message),
        "negative_loglik": float(result.fun),
        "iterations": int(result.nit),
        "function_evals": int(result.nfev),
        "gradient_evals": int(result.njev),
        "max_abs_gradient": float(np.max(np.abs(result.jac))),
        "seconds": seconds
    }
    row.update(dict(zip(PARAMETER_NAMES, unpack(result.x))))
    return row


# =============================================================================
# 5. OPTIMIZE ALL 15 STARTING VALUES WITH FORWARD DIFFERENCES
# =============================================================================
print(f"\nRunning {N_STARTS} predetermined starts (2-point gradients)")
print(f"Initial M0 optimum: {dict(zip(PARAMETER_NAMES, ref))}")
forward_results = []
forward_rows = []

for i, z0 in enumerate(starts, start=1):
    result, seconds = run_optimization(z0, "2-point", OPTIONS_FORWARD)
    forward_results.append(result)
    forward_rows.append(result_row(i, result, seconds, "forward"))
    print(f"Start {i:2d}/{N_STARTS}: -logL={result.fun:,.6f}, "
          f"success={result.success}, |grad|max={np.max(np.abs(result.jac)):.4g}, "
          f"time={seconds:.1f}s")

forward_df = pd.DataFrame(forward_rows)

# =============================================================================
# 6. REFINE THE THREE BEST FORWARD SOLUTIONS WITH CENTRAL DIFFERENCES
# Rank by negative log-likelihood (smaller is better). Exclude unsuccessful,
# non-finite or penalty-valued solutions. Do NOT select distinct local optima:
# the purpose here is to refine the three best forward-difference estimates.
eligible = [i for i, r in enumerate(forward_results)
            if r.success and np.isfinite(r.fun) and r.fun < 1e90
            and np.isfinite(r.x).all()]
selected = sorted(eligible, key=lambda i: forward_results[i].fun)[:3]
if not selected:
    raise RuntimeError("No successful finite forward solutions to refine.")

print("\nRefining the three best forward candidates (3-point gradients)")
refined_results = []
refined_rows = []
for i in selected:
    result, seconds = run_optimization(forward_results[i].x,
                                       "3-point", OPTIONS_CENTRAL)
    refined_results.append(result)
    refined_rows.append(result_row(i + 1, result, seconds, "central_refined"))
    print(f"From start {i+1:2d}: -logL={result.fun:,.6f}, "
          f"success={result.success}, |grad|max={np.max(np.abs(result.jac)):.4g}, "
          f"time={seconds:.1f}s")

refined_df = pd.DataFrame(refined_rows)

# =============================================================================
# 7. SUMMARIES AND SAVE TO EXCEL
# =============================================================================
# A run counts as converged here if SciPy reports success and the objective is
# finite. Gradient norms are reported separately (success != small gradient).
converged = forward_df[
    forward_df["success"] & np.isfinite(forward_df["negative_loglik"])
    & (forward_df["negative_loglik"] < 1e90)
].copy()

# Use the best observed likelihood from both stages for the near-best cutoff.
all_valid = pd.concat([converged, refined_df[
    refined_df["success"] & np.isfinite(refined_df["negative_loglik"])
    & (refined_df["negative_loglik"] < 1e90)
]], ignore_index=True)
if all_valid.empty:
    raise RuntimeError("No successful finite optimization. Check printed diagnostics.")
best_nll = all_valid["negative_loglik"].min()
near_best = converged[
    converged["negative_loglik"] - best_nll < NEAR_BEST_TOL
].copy()


def parameter_summary(frame):
    if frame.empty:
        return pd.DataFrame({"parameter": PARAMETER_NAMES,
                             "mean": np.nan, "std": np.nan,
                             "min": np.nan, "max": np.nan})
    return pd.DataFrame({
        "parameter": PARAMETER_NAMES,
        "mean": frame[PARAMETER_NAMES].mean().values,
        "std": frame[PARAMETER_NAMES].std(ddof=1).values,
        "min": frame[PARAMETER_NAMES].min().values,
        "max": frame[PARAMETER_NAMES].max().values
    })

# Summarize all forward runs separately from refined candidates: mixing the
# two stages would double-count selected starting values.
summary_all = parameter_summary(converged)
summary_near = parameter_summary(near_best)

start_df = pd.DataFrame([dict(run=i+1, **dict(zip(PARAMETER_NAMES, unpack(z))))
                         for i, z in enumerate(starts)])

best_row = all_valid.loc[all_valid["negative_loglik"].idxmin()]
print("\n" + "="*65)
print(f"Best negative log-likelihood: {best_nll:.8f}")
print(f"Best solution: run {int(best_row['run'])}, stage {best_row['stage']}")
print(f"Successful forward runs: {len(converged)}/{N_STARTS}")
print(f"Forward runs within {NEAR_BEST_TOL:g} of best: "
      f"{len(near_best)}/{N_STARTS}")
print("\nBest parameter estimates:")
for name in PARAMETER_NAMES:
    print(f"  {name:16s} {best_row[name]:.10g}")
print("\nMean and SD across successful forward runs:")
print(summary_all[["parameter", "mean", "std"]].to_string(index=False))
print("\nMean and SD across near-best forward runs:")
print(summary_near[["parameter", "mean", "std"]].to_string(index=False))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
with pd.ExcelWriter(OUTPUT_FILE) as writer:
    start_df.to_excel(writer, sheet_name="Starting Values", index=False)
    forward_df.to_excel(writer, sheet_name="All Forward Runs", index=False)
    refined_df.to_excel(writer, sheet_name="Refined Candidates", index=False)
    summary_all.to_excel(writer, sheet_name="Summary All Converged", index=False)
    summary_near.to_excel(writer, sheet_name="Summary Near Best", index=False)
    pd.DataFrame([{
        "number_of_starts": N_STARTS,
        "seed": RNG_SEED,
        "near_best_tolerance": NEAR_BEST_TOL,
        "best_negative_loglik": best_nll,
        "successful_forward_runs": len(converged),
        "near_best_forward_runs": len(near_best),
        "delta": DELTA
    }]).to_excel(writer, sheet_name="Run Information", index=False)
print(f"\nResults saved to: {OUTPUT_FILE}")


# =============================================================================
# 8. NUMERICAL HESSIAN, STANDARD ERRORS AND CONFIDENCE INTERVALS
# =============================================================================

# Select the best refined solution by negative log-likelihood
valid_refined = [
    r for r in refined_results
    if r.success and np.isfinite(r.fun) and r.fun < 1e90
]

if not valid_refined:
    raise RuntimeError("No valid refined solution for standard errors.")

best_refined = min(valid_refined, key=lambda r: r.fun)
z_hat = best_refined.x.copy()
p_hat = unpack(z_hat)


def numerical_hessian(fun, x, step):
    """Central finite-difference Hessian in scaled coordinates."""
    n = len(x)
    H = np.empty((n, n))
    f0 = fun(x)

    for i in range(n):
        ei = np.zeros(n)
        ei[i] = step

        H[i, i] = (
            fun(x + ei) - 2*f0 + fun(x - ei)
        ) / step**2

        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = step

            H[i, j] = (
                fun(x + ei + ej)
                - fun(x + ei - ej)
                - fun(x - ei + ej)
                + fun(x - ei - ej)
            ) / (4*step**2)

            H[j, i] = H[i, j]

    return (H + H.T) / 2


# Jacobian of the transformation from scaled to original parameters
derivatives = p_hat.copy()
derivatives[theta_indices] = theta_scale
derivatives[RHO_INDEX] = 1.0 - p_hat[RHO_INDEX]**2
J = np.diag(derivatives)

steps = [2e-3, 1e-3, 5e-4]
se_rows = []
diagnostic_rows = []

print("\nNumerical Hessian and standard errors")

for step in steps:
    H = numerical_hessian(nll, z_hat, step)
    eigenvalues = np.linalg.eigvalsh(H)

    positive_definite = np.all(eigenvalues > 0)
    condition_number = np.linalg.cond(H)

    diagnostic_rows.append({
        "step": step,
        "positive_definite": positive_definite,
        "min_eigenvalue": eigenvalues[0],
        "max_eigenvalue": eigenvalues[-1],
        "condition_number": condition_number
    })

    print(
        f"Step={step:g}, "
        f"positive definite={positive_definite}, "
        f"condition number={condition_number:.4g}"
    )

    if not positive_definite:
        continue

    # Covariance matrix in scaled coordinates
    covariance_z = np.linalg.solve(H, np.eye(len(z_hat)))

    # Delta method: covariance matrix in original parameter space
    covariance_p = J @ covariance_z @ J.T

    standard_errors = np.sqrt(np.diag(covariance_p))
    standard_errors_z = np.sqrt(np.diag(covariance_z))

    for i, name in enumerate(PARAMETER_NAMES):
        estimate = p_hat[i]
        se = standard_errors[i]

        if i == RHO_INDEX:
            se_z = standard_errors_z[i]
            ci_lower = np.tanh(z_hat[i] - 1.96 * se_z)
            ci_upper = np.tanh(z_hat[i] + 1.96 * se_z)
            ci_method = "Fisher/tanh transformed"
        elif i in theta_indices:
            # Symmetric confidence interval for unrestricted parameters
            ci_lower = estimate - 1.96 * se
            ci_upper = estimate + 1.96 * se
            ci_method = "Normal"
        else:
            # Confidence interval in log-transformed parameter space
            se_log = standard_errors_z[i]
            ci_lower = estimate * np.exp(-1.96 * se_log)
            ci_upper = estimate * np.exp(1.96 * se_log)
            ci_method = "Log-transformed"

        se_rows.append({
            "step": step,
            "parameter": name,
            "estimate": estimate,
            "standard_error": se,
            "ci_lower_95": ci_lower,
            "ci_upper_95": ci_upper,
            "ci_method": ci_method
        })

se_df = pd.DataFrame(se_rows)
hessian_df = pd.DataFrame(diagnostic_rows)

if se_df.empty:
    print("WARNING: No positive-definite Hessian. No standard errors.")
else:
    print("\nParameter estimates, standard errors and 95% confidence intervals")
    print("(Step size = 0.001)")

    print(
        se_df[np.isclose(se_df["step"], 1e-3)][
            [
                "parameter",
                "estimate",
                "standard_error",
                "ci_lower_95",
                "ci_upper_95"
            ]
        ].to_string(index=False)
    )

# Overwrite only the two relevant sheets in the existing Excel workbook
with pd.ExcelWriter(
    OUTPUT_FILE,
    engine="openpyxl",
    mode="a",
    if_sheet_exists="replace"
) as writer:

    hessian_df.to_excel(
        writer,
        sheet_name="Hessian Diagnostics",
        index=False
    )

    se_df.to_excel(
        writer,
        sheet_name="Standard Errors",
        index=False
    )

print(f"\nStandard errors and confidence intervals saved to: {OUTPUT_FILE}")



# =============================================================================
# 10. M1a: MODEL-FIT AND KALMAN FILTER DIAGNOSTICS
# =============================================================================

import numpy as np
import pandas as pd

from pathlib import Path
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

# -------------------------------------------------------------------------
# A. Load estimated parameters from existing Excel workbook
# -------------------------------------------------------------------------

COUNTRY_DIR = M1_DIR

PARAMETER_FILE = OUTPUT_FILE
DIAGNOSTICS_FILE = COUNTRY_DIR / f"{FILE_PREFIX}_M1a_Model_Diagnostics.xlsx"

if not PARAMETER_FILE.exists():
    raise FileNotFoundError(PARAMETER_FILE)

forward_df = pd.read_excel(
    PARAMETER_FILE, sheet_name="All Forward Runs"
)

refined_df = pd.read_excel(
    PARAMETER_FILE, sheet_name="Refined Candidates"
)

all_runs = pd.concat(
    [forward_df, refined_df],
    ignore_index=True
)

# Select best successful estimation
valid_runs = all_runs.loc[
    (all_runs["success"] == True)
    & np.isfinite(all_runs["negative_loglik"])
    & (all_runs["negative_loglik"] < 1e90)
].copy()

if valid_runs.empty:
    raise RuntimeError("No valid estimated parameters found.")

best_row = valid_runs.loc[
    valid_runs["negative_loglik"].idxmin()
]

diag_p = best_row[PARAMETER_NAMES].to_numpy(dtype=float)

print(f"\nLoaded {FILE_PREFIX} parameter estimates:")
print(f"Run: {best_row['run']}")
print(f"Stage: {best_row['stage']}")
print(f"Saved negative log-likelihood: "
      f"{best_row['negative_loglik']:.6f}")

for name, value in zip(PARAMETER_NAMES, diag_p):
    print(f"{name:18s} {value:.10f}")

# -------------------------------------------------------------------------
# B. Model setup
# -------------------------------------------------------------------------

diag_Y = Y.copy()
diag_dates = pd.to_datetime(df["Date"]).to_numpy()

T, N = diag_Y.shape

diag_lam = diag_p[0]
diag_kappa = diag_p[1:4]
diag_theta = diag_p[4:7]
diag_sigma = diag_p[7:10]
diag_h = diag_p[10]
diag_rho = diag_p[11]

diag_H = ns_loadings(diag_lam)
diag_intercept = -afns_A(diag_lam, diag_sigma, diag_rho) / tau

diag_phi = np.exp(-diag_kappa * DELTA)
diag_Phi = np.diag(diag_phi)

diag_Vinf, diag_Q = ou_matrices(diag_kappa, diag_sigma, diag_rho)
diag_R = diag_h**2 * np.eye(N)

# -------------------------------------------------------------------------
# C. Kalman filter (no smoothing)
# -------------------------------------------------------------------------

x_filt = np.zeros((T, 3))
y_pred = np.zeros((T, N))

innovations = np.zeros((T, N))
standardized_innovations = np.zeros((T, N))

x = diag_theta.copy()
V = diag_Vinf.copy()

for t in range(T):

    # Predicted yields before observing date t
    y_pred[t] = diag_intercept + diag_H @ x

    innovations[t] = diag_Y[t] - y_pred[t]

    S = diag_H @ V @ diag_H.T + diag_R

    chol = cho_factor(
        S, lower=True, check_finite=False
    )

    standardized_innovations[t] = (
        innovations[t] / np.sqrt(np.diag(S))
    )

    K = cho_solve(
        chol, diag_H @ V, check_finite=False
    ).T

    # Update states with current observations
    x = x + K @ innovations[t]

    I_KH = np.eye(3) - K @ diag_H

    V = (
        I_KH @ V @ I_KH.T
        + K @ diag_R @ K.T
    )

    V = 0.5 * (V + V.T)

    x_filt[t] = x

    # Predict next date
    x = diag_theta + diag_phi * (x - diag_theta)
    V = diag_Phi @ V @ diag_Phi.T + diag_Q

# -------------------------------------------------------------------------
# D. Filtered model-implied yields
# -------------------------------------------------------------------------

y_filtered = (
    diag_intercept[None, :]
    + x_filt @ diag_H.T
)

# Observed minus filtered fitted yields
errors_filtered_bp = 10000 * (diag_Y - y_filtered)

# One-step-ahead innovations
errors_pred_bp = 10000 * innovations

# -------------------------------------------------------------------------
# E. Fit statistics
# -------------------------------------------------------------------------

rmse_filtered = np.sqrt(
    np.mean(errors_filtered_bp**2, axis=0)
)

mae_filtered = np.mean(
    np.abs(errors_filtered_bp), axis=0
)

mean_error_filtered = np.mean(
    errors_filtered_bp, axis=0
)

max_abs_error_filtered = np.max(
    np.abs(errors_filtered_bp), axis=0
)

rmse_pred = np.sqrt(
    np.mean(errors_pred_bp**2, axis=0)
)

overall_rmse = np.sqrt(
    np.mean(errors_filtered_bp**2)
)

overall_mae = np.mean(
    np.abs(errors_filtered_bp)
)

overall_mean_error = np.mean(errors_filtered_bp)

overall_max_abs_error = np.max(
    np.abs(errors_filtered_bp)
)

overall_pred_rmse = np.sqrt(
    np.mean(errors_pred_bp**2)
)

# -------------------------------------------------------------------------
# F. Standardized innovation diagnostics
# -------------------------------------------------------------------------

def diag_acf(series, lag):
    return float(
        np.corrcoef(series[:-lag], series[lag:])[0, 1]
    )


def diag_ljung_box(series, lags=10):

    n = len(series)

    acfs = np.array([
        diag_acf(series, k)
        for k in range(1, lags + 1)
    ])

    Q = n * (n + 2) * np.sum(
        acfs**2 / (n - np.arange(1, lags + 1))
    )

    return float(chi2.sf(Q, df=lags))


acf1 = np.array([
    diag_acf(standardized_innovations[:, i], 1)
    for i in range(N)
])

lb_pvalues = np.array([
    diag_ljung_box(standardized_innovations[:, i], 10)
    for i in range(N)
])

# -------------------------------------------------------------------------
# G. Log-likelihood, AIC and BIC
# -------------------------------------------------------------------------

# Reconstruct transformed optimization coordinates
diag_z = pack(diag_p)

# One likelihood evaluation, no optimization
diag_nll = nll(diag_z, diag_Y)

# Check agreement with saved estimation result
saved_nll = float(best_row["negative_loglik"])

if not np.isclose(
    diag_nll, saved_nll, rtol=0, atol=1e-4
):
    raise RuntimeError(
        "Likelihood does not match saved estimation. "
        f"Calculated={diag_nll}, saved={saved_nll}"
    )

diag_n_params = len(PARAMETER_NAMES)

diag_aic = 2 * diag_n_params + 2 * diag_nll

diag_bic = (
    diag_n_params * np.log(T)
    + 2 * diag_nll
)

# -------------------------------------------------------------------------
# H. Results tables
# -------------------------------------------------------------------------

summary_table = pd.DataFrame({
    "Statistic": [
        "Observations",
        "Maturities",
        "Estimated parameters",
        "Log-likelihood",
        "AIC",
        "BIC",
        "Filtered RMSE (bp)",
        "Filtered MAE (bp)",
        "Filtered mean error (bp)",
        "Filtered maximum absolute error (bp)",
        "One-step-ahead RMSE (bp)"
    ],
    "Value": [
        T,
        N,
        diag_n_params,
        -diag_nll,
        diag_aic,
        diag_bic,
        overall_rmse,
        overall_mae,
        overall_mean_error,
        overall_max_abs_error,
        overall_pred_rmse
    ]
})

diagnostics_table = pd.DataFrame({
    "Maturity": labels,
    "RMSE_filtered_bp": rmse_filtered,
    "MAE_filtered_bp": mae_filtered,
    "Mean_error_filtered_bp": mean_error_filtered,
    "Max_abs_error_filtered_bp": max_abs_error_filtered,
    "RMSE_prediction_bp": rmse_pred,
    "Innovation_ACF1": acf1,
    "Ljung_Box_pvalue_lag10": lb_pvalues
})

parameters_table = pd.DataFrame({
    "Parameter": PARAMETER_NAMES,
    "Estimate": diag_p
})

factors_table = pd.DataFrame({
    "Date": diag_dates,
    "Level_filtered": x_filt[:, 0],
    "Slope_filtered": x_filt[:, 1],
    "Curvature_filtered": x_filt[:, 2]
})

observed_yields_table = pd.DataFrame(
    diag_Y, columns=labels
)
observed_yields_table.insert(0, "Date", diag_dates)

fitted_yields_table = pd.DataFrame(
    y_filtered, columns=labels
)
fitted_yields_table.insert(0, "Date", diag_dates)

fitting_errors_table = pd.DataFrame(
    errors_filtered_bp, columns=labels
)
fitting_errors_table.insert(0, "Date", diag_dates)

innovations_table = pd.DataFrame(
    errors_pred_bp, columns=labels
)
innovations_table.insert(0, "Date", diag_dates)

# -------------------------------------------------------------------------
# I. Print diagnostics
# -------------------------------------------------------------------------

print("\n" + "=" * 75)
print(f"{FILE_PREFIX} M1a: MODEL-FIT AND KALMAN FILTER DIAGNOSTICS")
print("=" * 75)

print(f"\nObservations: {T}")
print(f"Maturities: {N}")
print(f"Parameters: {diag_n_params}")

print(f"\nLog-likelihood: {-diag_nll:.6f}")
print(f"AIC: {diag_aic:.6f}")
print(f"BIC: {diag_bic:.6f}")

print(f"\nOverall filtered RMSE: {overall_rmse:.4f} bp")
print(f"Overall filtered MAE: {overall_mae:.4f} bp")
print(f"Overall filtered mean error: "
      f"{overall_mean_error:.4f} bp")
print(f"Overall filtered maximum absolute error: "
      f"{overall_max_abs_error:.4f} bp")

print(f"\nOverall one-step-ahead RMSE: "
      f"{overall_pred_rmse:.4f} bp")

print("\nDiagnostics by maturity:")
print(diagnostics_table.to_string(index=False))

print("\nEstimated long-run means versus filtered averages:")

for i, name in enumerate(["Level", "Slope", "Curvature"]):
    print(
        f"{name:>10}: "
        f"theta_P={diag_theta[i]: .6f}, "
        f"filtered_mean={np.mean(x_filt[:, i]): .6f}"
    )

# -------------------------------------------------------------------------
# J. Save to NEW Excel workbook
# -------------------------------------------------------------------------

with pd.ExcelWriter(
    DIAGNOSTICS_FILE, engine="openpyxl"
) as writer:

    summary_table.to_excel(
        writer, sheet_name="Summary", index=False
    )

    diagnostics_table.to_excel(
        writer, sheet_name="By_Maturity", index=False
    )

    parameters_table.to_excel(
        writer, sheet_name="Parameters", index=False
    )

    factors_table.to_excel(
        writer, sheet_name="Filtered_Factors", index=False
    )

    observed_yields_table.to_excel(
        writer, sheet_name="Observed_Yields", index=False
    )

    fitted_yields_table.to_excel(
        writer, sheet_name="Filtered_Fitted_Yields",
        index=False
    )

    fitting_errors_table.to_excel(
        writer, sheet_name="Fitting_Errors_bp",
        index=False
    )

    innovations_table.to_excel(
        writer, sheet_name="Innovations_bp", index=False
    )

print(f"\nDiagnostics saved to: {DIAGNOSTICS_FILE}")

# -------------------------------------------------------------------------
# 12. ONE-STEP-AHEAD RMSE: INITIALIZATION / BURN-IN CHECK
# =============================================================================
# Standalone section: can be run in a fresh Spyder kernel.
# Reads saved innovations and updates the existing diagnostics workbook.
# No optimization or Kalman filter rerun.

from pathlib import Path
import numpy as np
import pandas as pd

COUNTRY = MARKET_FOLDER

DIAG_DIR = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1a' / COUNTRY

DIAG_FILE = DIAG_DIR / f"{FILE_PREFIX}_M1a_Model_Diagnostics.xlsx"

MATURITIES = [
    "1M", "3M", "6M", "9M", "1Y", "2Y", "3Y",
    "4Y", "5Y", "6Y", "7Y", "8Y", "9Y", "10Y"
]

BURN_IN_PERIODS = [0, 1, 20]

if not DIAG_FILE.exists():
    raise FileNotFoundError(DIAG_FILE)

# Read the saved one-step-ahead innovations in basis points.
innovations_df = pd.read_excel(
    DIAG_FILE, sheet_name="Innovations_bp"
)

missing = [m for m in MATURITIES if m not in innovations_df.columns]
if missing:
    raise ValueError(f"Missing maturities: {missing}")

errors = innovations_df[MATURITIES].to_numpy(dtype=float)

if not np.isfinite(errors).all():
    raise ValueError("Innovation data contain missing or non-finite values.")

summary_rows = []
maturity_rows = []

for burn_in in BURN_IN_PERIODS:

    adjusted = errors[burn_in:, :]

    overall_rmse = np.sqrt(np.mean(adjusted**2))
    maturity_rmse = np.sqrt(np.mean(adjusted**2, axis=0))

    summary_rows.append({
        "Excluded_observations": burn_in,
        "Observations_used": adjusted.shape[0],
        "RMSE_prediction_bp": overall_rmse
    })

    for maturity, rmse in zip(MATURITIES, maturity_rmse):
        maturity_rows.append({
            "Maturity": maturity,
            "Excluded_observations": burn_in,
            "RMSE_prediction_bp": rmse
        })

summary_df = pd.DataFrame(summary_rows)

maturity_df = pd.DataFrame(maturity_rows).pivot(
    index="Maturity",
    columns="Excluded_observations",
    values="RMSE_prediction_bp"
).reindex(MATURITIES).reset_index()

maturity_df.columns = [
    "Maturity",
    "RMSE_all_bp",
    "RMSE_excl_1_bp",
    "RMSE_excl_20_bp"
]

maturity_df["Change_excl_1_bp"] = (
    maturity_df["RMSE_excl_1_bp"] - maturity_df["RMSE_all_bp"]
)

maturity_df["Change_excl_20_bp"] = (
    maturity_df["RMSE_excl_20_bp"] - maturity_df["RMSE_all_bp"]
)

# Add two sheets without modifying existing sheets.
with pd.ExcelWriter(
    DIAG_FILE,
    engine="openpyxl",
    mode="a",
    if_sheet_exists="replace"
) as writer:

    summary_df.to_excel(
        writer,
        sheet_name="RMSE Burn-in Summary",
        index=False
    )

    maturity_df.to_excel(
        writer,
        sheet_name="RMSE Burn-in By Maturity",
        index=False
    )

print("\n" + "=" * 70)
print(f"{COUNTRY}: ONE-STEP-AHEAD RMSE BURN-IN CHECK")
print("=" * 70)

print("\nOverall prediction RMSE:")
print(summary_df.to_string(index=False))

print("\nPrediction RMSE by maturity:")
print(maturity_df.to_string(index=False))

print(f"\nUpdated file: {DIAG_FILE}")
