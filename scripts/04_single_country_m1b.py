# =============================================================================
# SOFR M1b: random-walk level and slope; OU curvature; correlated L/S shocks
# Single optimization from best saved M1a solution, standard errors, diagnostics.
# Run this entire script in Spyder. Original M1a files are read, never modified.
# =============================================================================
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

# =============================================================================
# 1. PATHS AND DATA
# =============================================================================
DATA_FILE = PROJECT_ROOT / 'data' / '260922 Bloomberg data.xlsx'
M1A_FILE = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1a' / 'US SOFR' / 'SOFR_M1a_Multistart_Results.xlsx'
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1b' / 'US SOFR'
RESULTS_FILE = OUTPUT_DIR / "SOFR_M1b_Results.xlsx"
DIAGNOSTICS_FILE = OUTPUT_DIR / "SOFR_M1b_Diagnostics.xlsx"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MATURITY_MAP = {
    "1M": 1/12, "3M": 1/4, "6M": 1/2, "9M": 3/4,
    "1Y": 1., "2Y": 2., "3Y": 3., "4Y": 4., "5Y": 5.,
    "6Y": 6., "7Y": 7., "8Y": 8., "9Y": 9., "10Y": 10.
}
labels = list(MATURITY_MAP)
tau = np.array(list(MATURITY_MAP.values()), dtype=float)
DELTA = 1. / 52.
LOG_2PI = np.log(2. * np.pi)
INITIAL_RW_VARIANCE = 1.0  # variance (not standard deviation)

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)
if not M1A_FILE.exists():
    raise FileNotFoundError(M1A_FILE)

df = pd.read_excel(DATA_FILE, sheet_name="SOFR OIS")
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
T, N = Y.shape
print(f"SOFR M1b: {T} dates, {N} maturities, delta={DELTA:g}")

# =============================================================================
# 2. LOAD BEST M1a ESTIMATE AND DEFINE EIGHT M1b PARAMETERS
# =============================================================================
M1A_NAMES = [
    "lambda", "kappa_L", "kappa_S", "kappa_C",
    "theta_L", "theta_S", "theta_C",
    "sigma_L", "sigma_S", "sigma_C", "measurement_sd", "rho_LS"
]
PARAMETER_NAMES = [
    "lambda", "kappa_C", "theta_C", "sigma_L", "sigma_S",
    "sigma_C", "measurement_sd", "rho_LS"
]
forward = pd.read_excel(M1A_FILE, sheet_name="All Forward Runs")
refined = pd.read_excel(M1A_FILE, sheet_name="Refined Candidates")
all_m1a = pd.concat([forward, refined], ignore_index=True)
valid = all_m1a.loc[
    all_m1a["success"].astype(bool)
    & np.isfinite(all_m1a["negative_loglik"])
    & (all_m1a["negative_loglik"] < 1e90)
].copy()
if valid.empty:
    raise RuntimeError("No valid M1a parameter estimates in workbook.")
best_m1a = valid.loc[valid["negative_loglik"].idxmin()]
ref = best_m1a[PARAMETER_NAMES].to_numpy(dtype=float)
if not np.isfinite(ref).all() or np.any(ref[[0, 1, 3, 4, 5, 6]] <= 0):
    raise ValueError("Invalid starting parameters loaded from M1a.")
if not (-0.999999 < ref[7] < 0.999999):
    raise ValueError("Invalid M1a correlation starting value.")

POSITIVE = np.array([0, 1, 3, 4, 5, 6])
THETA_INDEX = 2
RHO_INDEX = 7
THETA_SCALE = 0.02

def unpack(z):
    p = ref.copy()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        p[POSITIVE] = ref[POSITIVE] * np.exp(z[POSITIVE])
    p[THETA_INDEX] = ref[THETA_INDEX] + THETA_SCALE * z[THETA_INDEX]
    p[RHO_INDEX] = np.tanh(z[RHO_INDEX])
    return p

def pack(p):
    z = np.zeros(len(PARAMETER_NAMES))
    z[POSITIVE] = np.log(p[POSITIVE] / ref[POSITIVE])
    z[THETA_INDEX] = (p[THETA_INDEX] - ref[THETA_INDEX]) / THETA_SCALE
    z[RHO_INDEX] = np.arctanh(p[RHO_INDEX])
    return z

print("\nBest M1a solution used for initialization:")
print(f"  run={best_m1a['run']}, stage={best_m1a['stage']}, "
      f"negative loglik={best_m1a['negative_loglik']:.6f}")
for name, value in zip(PARAMETER_NAMES, ref):
    print(f"  {name:18s} {value:.10g}")

# =============================================================================
# 3. SAME AFNS PRICING AS M1a; NEW PHYSICAL TRANSITION
# =============================================================================
def ns_loadings(lam):
    x = lam * tau
    slope = -np.expm1(-x) / x
    curvature = slope - np.exp(-x)
    return np.column_stack((np.ones_like(tau), slope, curvature))

def afns_A(lam, sigma, rho):
    # Unchanged analytical AFNS convexity adjustment from M1a.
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

def model_matrices(p):
    lam, kappa_C, theta_C, sig_L, sig_S, sig_C, h, rho = p
    sigma = np.array([sig_L, sig_S, sig_C])
    H = ns_loadings(lam)
    intercept = -afns_A(lam, sigma, rho) / tau
    phi_C = np.exp(-kappa_C * DELTA)
    Phi = np.diag([1., 1., phi_C])
    drift = np.array([0., 0., (1. - phi_C) * theta_C])
    Q = np.zeros((3, 3))
    Q[0, 0] = sig_L**2 * DELTA
    Q[1, 1] = sig_S**2 * DELTA
    Q[0, 1] = Q[1, 0] = rho * sig_L * sig_S * DELTA
    Q[2, 2] = sig_C**2 * (-np.expm1(-2. * kappa_C * DELTA)) / (2. * kappa_C)
    R = h**2 * np.eye(N)
    x0 = np.array([0., 0., theta_C])
    V0 = np.diag([INITIAL_RW_VARIANCE, INITIAL_RW_VARIANCE,
                  sig_C**2 / (2. * kappa_C)])
    return H, intercept, Phi, drift, Q, R, x0, V0

def kalman(p, save=False):
    H, intercept, Phi, drift, Q, R, x, V = model_matrices(p)
    nll_full = 0.
    nll_excl_first = 0.
    if save:
        x_filtered = np.empty((T, 3))
        x_predicted = np.empty((T, 3))
        y_predicted = np.empty((T, N))
        innovations = np.empty((T, N))
        standardized = np.empty((T, N))
        loglik_contributions = np.empty(T)
    for t in range(T):
        pred = intercept + H @ x
        innov = Y[t] - pred
        S = H @ V @ H.T + R
        chol = cho_factor(S, lower=True, check_finite=False)
        Sinv_innov = cho_solve(chol, innov, check_finite=False)
        logdet = 2. * np.log(np.diag(chol[0])).sum()
        contribution = 0.5 * (N * LOG_2PI + logdet + innov @ Sinv_innov)
        nll_full += contribution
        if t > 0:
            nll_excl_first += contribution
        if save:
            x_predicted[t] = x
            y_predicted[t] = pred
            innovations[t] = innov
            standardized[t] = innov / np.sqrt(np.diag(S))
            loglik_contributions[t] = -contribution
        K = cho_solve(chol, H @ V, check_finite=False).T
        x = x + K @ innov
        I_KH = np.eye(3) - K @ H
        V = I_KH @ V @ I_KH.T + K @ R @ K.T
        V = 0.5 * (V + V.T)
        if save:
            x_filtered[t] = x
        x = drift + Phi @ x
        V = Phi @ V @ Phi.T + Q
        V = 0.5 * (V + V.T)
    if not save:
        return float(nll_full)
    y_filtered = intercept[None, :] + x_filtered @ H.T
    return {
        "nll_full": nll_full, "nll_excl_first": nll_excl_first,
        "x_filtered": x_filtered, "x_predicted": x_predicted,
        "y_filtered": y_filtered, "y_predicted": y_predicted,
        "innovations": innovations, "standardized": standardized,
        "loglik_contributions": loglik_contributions,
    }

def nll(z):
    p = unpack(z)
    if (not np.isfinite(p).all()
            or np.any(p[POSITIVE] <= 0)
            or abs(p[RHO_INDEX]) >= 0.999999):
        return 1e100
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            result = kalman(p)
        return result if np.isfinite(result) else 1e100
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, OverflowError):
        return 1e100

# =============================================================================
# 4. ONE OPTIMIZATION (NO MULTISTART)
# =============================================================================
OPTIONS = {"maxiter": 1500, "maxfun": 25000,
           "ftol": 1e-12, "gtol": 1e-5, "maxls": 30}
z0 = np.zeros(len(PARAMETER_NAMES))
initial_nll = nll(z0)
print(f"\nInitial M1b negative log-likelihood: {initial_nll:.8f}")
t0 = time.perf_counter()
result = minimize(nll, z0, method="L-BFGS-B", jac="3-point", options=OPTIONS)
seconds = time.perf_counter() - t0
z_hat = result.x.copy()
p_hat = unpack(z_hat)
final_nll = nll(z_hat)
if not np.isfinite(final_nll) or final_nll >= 1e90:
    raise RuntimeError("M1b estimation ended at invalid likelihood.")
print("\nM1b estimation finished")
print(f"Success: {result.success}; message: {result.message}")
print(f"Negative log-likelihood: {final_nll:.8f}")
print(f"Iterations: {result.nit}; evaluations: {result.nfev}; seconds: {seconds:.1f}")
print(f"Max absolute scaled gradient: {np.max(np.abs(result.jac)):.6g}")
for name, value in zip(PARAMETER_NAMES, p_hat):
    print(f"  {name:18s} {value:.10g}")
if not result.success:
    print("WARNING: optimizer did not report convergence; inspect gradient and results.")

# =============================================================================
# 5. NUMERICAL HESSIAN AND STANDARD ERRORS (SAME APPROACH AS M1a)
# =============================================================================
def numerical_hessian(fun, x, step):
    n = len(x)
    hess = np.empty((n, n))
    f0 = fun(x)
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = step
        hess[i, i] = (fun(x + ei) - 2*f0 + fun(x - ei)) / step**2
        for j in range(i+1, n):
            ej = np.zeros(n)
            ej[j] = step
            hess[i, j] = (fun(x + ei + ej) - fun(x + ei - ej)
                          - fun(x - ei + ej) + fun(x - ei - ej)) / (4*step**2)
            hess[j, i] = hess[i, j]
    return 0.5 * (hess + hess.T)

# Jacobian from scaled coordinates to original parameters.
derivatives = p_hat.copy()
derivatives[THETA_INDEX] = THETA_SCALE
derivatives[RHO_INDEX] = 1. - p_hat[RHO_INDEX]**2
J = np.diag(derivatives)
se_rows = []
hessian_rows = []
for step in [2e-3, 1e-3, 5e-4]:
    hess = numerical_hessian(nll, z_hat, step)
    eigenvalues = np.linalg.eigvalsh(hess)
    is_pd = bool(np.all(eigenvalues > 0))
    condition = float(np.linalg.cond(hess))
    hessian_rows.append({
        "step": step, "positive_definite": is_pd,
        "min_eigenvalue": eigenvalues[0],
        "max_eigenvalue": eigenvalues[-1],
        "condition_number": condition,
    })
    print(f"Hessian step {step:g}: positive definite={is_pd}, condition={condition:.4g}")
    if not is_pd:
        for name, estimate in zip(PARAMETER_NAMES, p_hat):
            se_rows.append({"step": step, "parameter": name,
                            "estimate": estimate, "standard_error": np.nan,
                            "ci_lower_95": np.nan, "ci_upper_95": np.nan,
                            "ci_method": "Hessian not positive definite"})
        continue
    covariance_z = np.linalg.solve(hess, np.eye(len(z_hat)))
    covariance_p = J @ covariance_z @ J.T
    se_p = np.sqrt(np.diag(covariance_p))
    se_z = np.sqrt(np.diag(covariance_z))
    for i, name in enumerate(PARAMETER_NAMES):
        estimate = p_hat[i]
        if i == RHO_INDEX:
            lo = np.tanh(z_hat[i] - 1.96 * se_z[i])
            hi = np.tanh(z_hat[i] + 1.96 * se_z[i])
            method = "Fisher/tanh transformed"
        elif i == THETA_INDEX:
            lo, hi = estimate - 1.96 * se_p[i], estimate + 1.96 * se_p[i]
            method = "Normal"
        else:
            lo = estimate * np.exp(-1.96 * se_z[i])
            hi = estimate * np.exp(1.96 * se_z[i])
            method = "Log-transformed"
        se_rows.append({"step": step, "parameter": name,
                        "estimate": estimate, "standard_error": se_p[i],
                        "ci_lower_95": lo, "ci_upper_95": hi,
                        "ci_method": method})
se_df = pd.DataFrame(se_rows)
hessian_df = pd.DataFrame(hessian_rows)
print("\nStandard errors (step=0.001):")
print(se_df.loc[np.isclose(se_df["step"], 1e-3),
                ["parameter", "estimate", "standard_error"]].to_string(index=False))

# =============================================================================
# 6. FINAL FILTER AND DIAGNOSTICS
# =============================================================================
diag = kalman(p_hat, save=True)
if not np.isclose(diag["nll_full"], final_nll, atol=1e-5, rtol=0):
    raise RuntimeError("Diagnostic filter likelihood differs from estimation likelihood.")
filtered_errors_bp = 10000. * (Y - diag["y_filtered"])
innovation_errors_bp = 10000. * diag["innovations"]
# First observation used in filtering/likelihood, excluded ONLY from the
# one-step-ahead RMSE and innovation autocorrelation diagnostics.
innovation_excl_first = innovation_errors_bp[1:]
standardized_excl_first = diag["standardized"][1:]

def acf1(a):
    return float(np.corrcoef(a[:-1], a[1:])[0, 1])

def ljung_box_pvalue(a, lags=10):
    n = len(a)
    acfs = np.array([np.corrcoef(a[:-lag], a[lag:])[0, 1]
                     for lag in range(1, lags+1)])
    q = n*(n+2) * np.sum(acfs**2 / (n - np.arange(1, lags+1)))
    return float(chi2.sf(q, df=lags))

filtered_rmse = np.sqrt(np.mean(filtered_errors_bp**2, axis=0))
pred_rmse = np.sqrt(np.mean(innovation_excl_first**2, axis=0))
acf_raw = np.array([acf1(innovation_excl_first[:, j]) for j in range(N)])
acf_standardized = np.array([acf1(standardized_excl_first[:, j]) for j in range(N)])
lb_pvalues = np.array([ljung_box_pvalue(standardized_excl_first[:, j])
                       for j in range(N)])
num_params = len(PARAMETER_NAMES)
AIC = 2*num_params + 2*diag["nll_full"]
BIC = num_params*np.log(T) + 2*diag["nll_full"]
summary = pd.DataFrame({
    "Statistic": ["Observations", "Maturities", "Estimated parameters",
                  "Log-likelihood (full)", "Log-likelihood (excluding first)",
                  "AIC (full)", "BIC (full)",
                  "Filtered RMSE (bp, all observations)",
                  "One-step-ahead RMSE (bp, excluding first)",
                  "Initial RW variance", "Optimization success",
                  "Maximum absolute scaled gradient"],
    "Value": [T, N, num_params, -diag["nll_full"], -diag["nll_excl_first"],
              AIC, BIC, np.sqrt(np.mean(filtered_errors_bp**2)),
              np.sqrt(np.mean(innovation_excl_first**2)),
              INITIAL_RW_VARIANCE, bool(result.success),
              float(np.max(np.abs(result.jac)))]
})
by_maturity = pd.DataFrame({
    "Maturity": labels,
    "RMSE_filtered_bp": filtered_rmse,
    "RMSE_one_step_excl_first_bp": pred_rmse,
    "Innovation_ACF1_excl_first": acf_raw,
    "Standardized_innovation_ACF1_excl_first": acf_standardized,
    "Ljung_Box_pvalue_lag10_excl_first": lb_pvalues,
})

print("\nSOFR M1b overall diagnostics:")
print(summary.to_string(index=False))
print("\nDiagnostics by maturity:")
print(by_maturity.to_string(index=False))

# =============================================================================
# 7. SAVE TWO EXCEL FILES
# =============================================================================
run_info = pd.DataFrame([{
    "success": bool(result.success), "message": str(result.message),
    "negative_loglik": final_nll, "initial_negative_loglik": initial_nll,
    "iterations": int(result.nit), "function_evals": int(result.nfev),
    "gradient_evals": int(result.njev),
    "max_abs_gradient": float(np.max(np.abs(result.jac))),
    "seconds": seconds, "initial_rw_variance": INITIAL_RW_VARIANCE,
    "m1a_source_run": best_m1a["run"], "m1a_source_stage": best_m1a["stage"],
    "m1a_source_nll": float(best_m1a["negative_loglik"]),
    "notes": "One 3-point L-BFGS-B optimization; no multistarts"
}])
params_table = pd.DataFrame({"parameter": PARAMETER_NAMES,
                             "starting_value_from_M1a": ref,
                             "estimate": p_hat})
with pd.ExcelWriter(RESULTS_FILE, engine="openpyxl") as writer:
    params_table.to_excel(writer, sheet_name="Parameters", index=False)
    run_info.to_excel(writer, sheet_name="Optimization", index=False)
    summary.to_excel(writer, sheet_name="Model Summary", index=False)
    se_df.to_excel(writer, sheet_name="Standard Errors", index=False)
    hessian_df.to_excel(writer, sheet_name="Hessian Diagnostics", index=False)

dates = pd.to_datetime(df["Date"])
def dated_table(array, columns):
    out = pd.DataFrame(array, columns=columns)
    out.insert(0, "Date", dates)
    return out

state_cols = ["Level", "Slope", "Curvature"]
with pd.ExcelWriter(DIAGNOSTICS_FILE, engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False)
    by_maturity.to_excel(writer, sheet_name="By Maturity", index=False)
    params_table.to_excel(writer, sheet_name="Parameters", index=False)
    dated_table(diag["x_filtered"], state_cols).to_excel(
        writer, sheet_name="Filtered States", index=False)
    dated_table(diag["x_predicted"], state_cols).to_excel(
        writer, sheet_name="Predicted States", index=False)
    dated_table(Y, labels).to_excel(writer, sheet_name="Observed Yields", index=False)
    dated_table(diag["y_filtered"], labels).to_excel(
        writer, sheet_name="Filtered Yields", index=False)
    dated_table(diag["y_predicted"], labels).to_excel(
        writer, sheet_name="Predicted Yields", index=False)
    dated_table(filtered_errors_bp, labels).to_excel(
        writer, sheet_name="Filtered Errors bp", index=False)
    dated_table(innovation_errors_bp, labels).to_excel(
        writer, sheet_name="Innovations bp", index=False)
    dated_table(diag["standardized"], labels).to_excel(
        writer, sheet_name="Standardized Innovations", index=False)
    dated_table(diag["loglik_contributions"][:, None], ["loglik_contribution"]).to_excel(
        writer, sheet_name="Loglik by Date", index=False)

print(f"\nEstimation results saved to: {RESULTS_FILE}")
print(f"Diagnostics saved to: {DIAGNOSTICS_FILE}")
print("Finished SOFR M1b.")
