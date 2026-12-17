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
# 2. ECONOMICALLY MOTIVATED INITIAL GUESS AND SCALING
# =============================================================================
# Order: lambda, kappa(3), theta(3), sigma(3), measurement SD
# Initial guesses, NOT taken from any previous estimation:
# lambda: conventional NS decay; kappa: slow level, moderate slope,
#         faster curvature; theta: plausible long-run factor levels;
# sigma: annualized factor volatilities; h: 10 bp yield measurement SD.
ref = np.array([
    0.50,
    0.10, 0.20, 0.50,
    0.03, -0.02, -0.01,
    0.005, 0.005, 0.010,
    0.001
])
positive = np.array([0, 1, 2, 3, 7, 8, 9, 10])
theta_indices = np.array([4, 5, 6])
theta_scale = np.array([0.02, 0.02, 0.02])


def unpack(z):
    p = ref.copy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p[positive] *= np.exp(z[positive])
    p[theta_indices] += theta_scale * z[theta_indices]
    return p


# =============================================================================
# 3. AFNS MEASUREMENT EQUATION AND EXACT DIAGONAL OU TRANSITION
# =============================================================================
def ns_loadings(lam):
    x = lam * tau
    slope = -np.expm1(-x) / x
    curvature = slope - np.exp(-x)
    return np.column_stack((np.ones_like(tau), slope, curvature))


def afns_A(lam, sigma):
    # Analytical AFNS convexity adjustment.
    e1 = np.exp(-lam * tau)
    e2 = np.exp(-2 * lam * tau)
    I_L = tau**3 / 3.
    I_S = (tau - 2 * (1-e1)/lam + (1-e2)/(2*lam)) / lam**2
    I_C = (4*lam*tau - 11 + (8*lam*tau + 16)*e1
           - (2*lam**2*tau**2 + 6*lam*tau + 5)*e2) / (4*lam**3)
    return 0.5 * (sigma[0]**2 * I_L + sigma[1]**2 * I_S
                  + sigma[2]**2 * I_C)


DELTA = 1. / 52.
LOG_2PI = np.log(2. * np.pi)


def nll(z, Y_data=None):
    if Y_data is None:
        Y_data = Y
    p = unpack(z)
    if not np.isfinite(p).all():
        return 1e100
    lam, kappa, theta, sigma, h = p[0], p[1:4], p[4:7], p[7:10], p[10]
    if min(lam, *kappa, *sigma, h) <= 0:
        return 1e100
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            H = ns_loadings(lam)
            intercept = -afns_A(lam, sigma) / tau
            phi = np.exp(-kappa * DELTA)
            stationary_var = sigma**2 / (2. * kappa)
            q = stationary_var * (-np.expm1(-2. * kappa * DELTA))
            R = h**2 * np.eye(len(tau))
            x = theta.copy()
            V = np.diag(stationary_var)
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
                V = (phi[:, None] * V) * phi[None, :] + np.diag(q)
        return float(ll) if np.isfinite(ll) else 1e100
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return 1e100


# =============================================================================
# 4. MULTISTART DESIGN
# =============================================================================
# The 15 starting points are generated BEFORE optimization. They do not use
# results from this or any previous estimation.
PARAMETER_NAMES = [
    "lambda", "kappa_L", "kappa_S", "kappa_C",
    "theta_L", "theta_S", "theta_C",
    "sigma_L", "sigma_S", "sigma_C", "measurement_sd"
]
OUTPUT_DIR = PROJECT_ROOT / "results" / "Single Country Estimations" / "Baseline" / MARKET_FOLDER
OUTPUT_FILE = OUTPUT_DIR / f"{FILE_PREFIX}_Multistart_Results.xlsx"
RNG_SEED = 20261101
N_STARTS = 15
NEAR_BEST_TOL = 0.01   # Absolute difference in negative log-likelihood

# Perturbations in scaled coordinates. For positive parameters z is log ratio;
# for theta, z=1 corresponds to an absolute shift of 0.02.
rng = np.random.default_rng(RNG_SEED)
starts = [np.zeros(11)]
for size, count in [(0.20, 4), (0.50, 5), (1.00, 5)]:
    for _ in range(count):
        starts.append(rng.normal(0.0, size, size=11))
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
print(f"Initial economic guess: {dict(zip(PARAMETER_NAMES, ref))}")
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

        if i in theta_indices:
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
# 10. MODEL DIAGNOSTICS (NO RE-ESTIMATION)
# =============================================================================
# Run Sections 1-4 first, then run this section.
# Reads the preferred estimates from the existing Excel file.
# Excludes the first date from one-step-ahead error diagnostics,
# but retains it in the Kalman filter and filtered diagnostics.
# =============================================================================
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'Baseline' / MARKET_FOLDER
OUTPUT_FILE = OUTPUT_DIR / f"{FILE_PREFIX}_Multistart_Results.xlsx"
DIAGNOSTICS_FILE = OUTPUT_DIR / f"{FILE_PREFIX}_M0_Diagnostics.xlsx"

# Load previously estimated parameters
saved_se = pd.read_excel(OUTPUT_FILE, sheet_name="Standard Errors")
saved_se = saved_se.loc[np.isclose(saved_se["step"], 0.001)].copy()
saved_se = saved_se.set_index("parameter")

if not set(PARAMETER_NAMES).issubset(saved_se.index):
    raise ValueError("Some parameter estimates are missing from Excel.")

p_diag = saved_se.loc[PARAMETER_NAMES, "estimate"].to_numpy(dtype=float)

lam = p_diag[0]
kappa = p_diag[1:4]
theta = p_diag[4:7]
sigma = p_diag[7:10]
h = p_diag[10]

print(f"\nRunning {FILE_PREFIX} M0 diagnostics using saved parameters")
print(dict(zip(PARAMETER_NAMES, p_diag)))

# Model matrices
H = ns_loadings(lam)
intercept = -afns_A(lam, sigma) / tau
phi = np.exp(-kappa * DELTA)

stationary_var = sigma**2 / (2.0 * kappa)
q = stationary_var * (-np.expm1(-2.0 * kappa * DELTA))
R = h**2 * np.eye(len(tau))

n_dates, n_maturities = Y.shape

# Storage
filtered_states = np.zeros((n_dates, 3))
predicted_states = np.zeros((n_dates, 3))

filtered_yields = np.zeros_like(Y)
predicted_yields = np.zeros_like(Y)

filtered_errors = np.zeros_like(Y)
innovations = np.zeros_like(Y)
standardized_innovations = np.zeros_like(Y)

# Stationary initial distribution
x = theta.copy()
V = np.diag(stationary_var)

I3 = np.eye(3)
loglik = 0.0

# Kalman filter
for t in range(n_dates):

    # Prediction before incorporating observation t
    predicted_states[t] = x
    predicted_yields[t] = intercept + H @ x

    innov = Y[t] - predicted_yields[t]
    innovations[t] = innov

    S = H @ V @ H.T + R
    chol = cho_factor(S, lower=True, check_finite=False)

    Sinv_innov = cho_solve(chol, innov, check_finite=False)
    logdet = 2.0 * np.log(np.diag(chol[0])).sum()

    loglik += -0.5 * (
        n_maturities * LOG_2PI
        + logdet
        + innov @ Sinv_innov
    )

    # Marginal standardized innovations
    standardized_innovations[t] = innov / np.sqrt(np.diag(S))

    # Kalman update
    K = cho_solve(chol, H @ V, check_finite=False).T

    x_filtered = x + K @ innov

    I_KH = I3 - K @ H
    V_filtered = I_KH @ V @ I_KH.T + K @ R @ K.T

    filtered_states[t] = x_filtered
    filtered_yields[t] = intercept + H @ x_filtered
    filtered_errors[t] = Y[t] - filtered_yields[t]

    # Predict next period
    x = theta + phi * (x_filtered - theta)
    V = ((phi[:, None] * V_filtered) * phi[None, :]
         + np.diag(q))


# =============================================================================
# DIAGNOSTIC STATISTICS
# =============================================================================

# Filtered errors use all observations
fe = filtered_errors * 10000.0

# One-step-ahead errors exclude the first observation
pe = innovations[1:] * 10000.0

def rmse(a):
    return np.sqrt(np.mean(a**2))

def mae(a):
    return np.mean(np.abs(a))

def acf1(a):
    return np.corrcoef(a[:-1], a[1:])[0, 1]


overall = pd.DataFrame([{
    "model": f"{FILE_PREFIX} M0",
    "dates_total": n_dates,
    "dates_one_step": n_dates - 1,
    "maturities": n_maturities,
    "log_likelihood_full": loglik,
    "filtered_rmse_bp": rmse(fe),
    "filtered_mae_bp": mae(fe),
    "filtered_mean_error_bp": np.mean(fe),
    "filtered_max_abs_error_bp": np.max(np.abs(fe)),
    "one_step_rmse_bp": rmse(pe),
    "one_step_mae_bp": mae(pe),
    "one_step_mean_error_bp": np.mean(pe),
    "one_step_max_abs_error_bp": np.max(np.abs(pe))
}])

maturity_rows = []

for j, label in enumerate(labels):
    maturity_rows.append({
        "maturity": label,
        "tau": tau[j],
        "filtered_rmse_bp": rmse(fe[:, j]),
        "filtered_mae_bp": mae(fe[:, j]),
        "filtered_mean_error_bp": np.mean(fe[:, j]),
        "filtered_max_abs_error_bp": np.max(np.abs(fe[:, j])),
        "one_step_rmse_bp": rmse(pe[:, j]),
        "one_step_mae_bp": mae(pe[:, j]),
        "one_step_mean_error_bp": np.mean(pe[:, j]),
        "one_step_max_abs_error_bp": np.max(np.abs(pe[:, j])),
        "innovation_acf1": acf1(innovations[1:, j]),
        "standardized_innovation_acf1":
            acf1(standardized_innovations[1:, j]),
        "standardized_innovation_sd":
            np.std(standardized_innovations[1:, j], ddof=1)
    })

maturity_diagnostics = pd.DataFrame(maturity_rows)

# Time-series outputs
dates = df["Date"].to_numpy()

def series_frame(values, columns):
    result = pd.DataFrame(values, columns=columns)
    result.insert(0, "Date", dates)
    return result

states_df = series_frame(
    filtered_states, ["Level", "Slope", "Curvature"]
)

predicted_states_df = series_frame(
    predicted_states, ["Level", "Slope", "Curvature"]
)

filtered_yields_df = series_frame(filtered_yields, labels)
predicted_yields_df = series_frame(predicted_yields, labels)

filtered_errors_df = series_frame(fe, labels)
innovations_df = series_frame(innovations * 10000.0, labels)
standardized_df = series_frame(standardized_innovations, labels)

# Flag the initial observation explicitly
innovations_df.insert(
    1, "Included_in_RMSE", [False] + [True] * (n_dates - 1)
)

# Save outputs
with pd.ExcelWriter(DIAGNOSTICS_FILE, engine="openpyxl") as writer:
    overall.to_excel(writer, sheet_name="Overall Diagnostics", index=False)
    maturity_diagnostics.to_excel(
        writer, sheet_name="Maturity Diagnostics", index=False
    )
    states_df.to_excel(writer, sheet_name="Filtered States", index=False)
    predicted_states_df.to_excel(
        writer, sheet_name="Predicted States", index=False
    )
    filtered_yields_df.to_excel(
        writer, sheet_name="Filtered Yields", index=False
    )
    predicted_yields_df.to_excel(
        writer, sheet_name="Predicted Yields", index=False
    )
    filtered_errors_df.to_excel(
        writer, sheet_name="Filtered Errors bp", index=False
    )
    innovations_df.to_excel(
        writer, sheet_name="Innovations bp", index=False
    )
    standardized_df.to_excel(
        writer, sheet_name="Standardized Innovations", index=False
    )

print("\n" + "=" * 65)
print(f"{FILE_PREFIX} M0 DIAGNOSTICS")
print("=" * 65)
print(overall.T.to_string(header=False))
print("\nDiagnostics by maturity:")
print(maturity_diagnostics.to_string(index=False))
print(f"\nDiagnostics saved to: {DIAGNOSTICS_FILE}")
