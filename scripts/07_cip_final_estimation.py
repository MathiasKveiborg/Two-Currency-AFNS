"""CIP V2: standalone three-factor Nelson-Siegel basis estimation
with the exact deterministic FX convexity adjustment.
Run this entire file in Spyder. Paths are relative to the project folder.
The likelihood is evaluated in annualized decimal-rate units.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.special import gammainc
from numpy.polynomial.legendre import leggauss

# =============================================================================
# 1. SETTINGS
# =============================================================================
INPUT_FILE = PROJECT_ROOT / 'data' / '260922 Bloomberg data.xlsx'
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'CIP Estimation' / 'V2'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ORIGINAL_RESULTS = OUTPUT_DIR.parent / "V1" / "CIP_V1_Results.xlsx"
ORIGINAL_DIAGNOSTICS = OUTPUT_DIR.parent / "V1" / "CIP_V1_Diagnostics.xlsx"
# True: original optimum + the four original starting vectors.
# False: only the original optimum (followed by central-difference refinement).
RUN_ORIGINAL_STARTS = True
MATURITY_YEARS = {
    "1M": 1/12, "3M": 1/4, "6M": 1/2, "9M": 3/4,
    "1Y": 1., "2Y": 2., "3Y": 3., "4Y": 4., "5Y": 5.,
    "6Y": 6., "7Y": 7., "8Y": 8., "9Y": 9., "10Y": 10.
}
MATURITIES = list(MATURITY_YEARS)
TAU = np.array(list(MATURITY_YEARS.values()))
SAMPLE_START = pd.Timestamp("2010-01-01")
SAMPLE_END = pd.Timestamp("2025-12-26")
DELTA = 1/52
LOG2PI = np.log(2*np.pi)
PARAM_NAMES = ["lambda_b", "kappa_L", "kappa_S", "kappa_C",
               "theta_L", "theta_S", "theta_C",
               "sigma_L", "sigma_S",
               "sigma_C", "measurement_sd"]
if not INPUT_FILE.is_file():
    raise FileNotFoundError(f"Bloomberg input workbook not found: {INPUT_FILE}")

# =============================================================================
# 2. LOAD AND ALIGN BLOOMBERG DATA
# =============================================================================
def load_sheet(sheet_name, columns):
    frame = pd.read_excel(INPUT_FILE, sheet_name=sheet_name)
    frame.columns = frame.columns.astype(str).str.strip()
    missing = [x for x in ["Date", *columns] if x not in frame.columns]
    if missing:
        raise ValueError(f"{sheet_name}: missing columns {missing}")
    frame = frame[["Date", *columns]].copy()
    frame["Date"] = pd.to_datetime(frame["Date"])
    if frame["Date"].duplicated().any():
        raise ValueError(f"{sheet_name}: duplicate dates")
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    frame = frame.loc[frame["Date"].between(SAMPLE_START, SAMPLE_END)]
    return frame.sort_values("Date").reset_index(drop=True)

us_par = load_sheet("SOFR OIS", MATURITIES)
eu_par = load_sheet("ESTR OIS", MATURITIES)
fx_raw = load_sheet("FX data", ["Spot", *MATURITIES])
common_dates = set(us_par.Date) & set(eu_par.Date) & set(fx_raw.Date)
if not common_dates:
    raise ValueError("No common dates across Bloomberg sheets")
def align(frame):
    return frame.loc[frame.Date.isin(common_dates)].sort_values("Date").reset_index(drop=True)
us_par, eu_par, fx_raw = map(align, [us_par, eu_par, fx_raw])
dates = us_par.Date
if not dates.equals(eu_par.Date) or not dates.equals(fx_raw.Date):
    raise ValueError("Dates not aligned")
if not dates.diff().dropna().eq(pd.Timedelta(days=7)).all():
    raise ValueError("Sample does not consist of consecutive weekly dates")
if len(dates) != 835:
    print(f"WARNING: expected 835 observations, found {len(dates)}")

us_rates, eu_rates = us_par.copy(), eu_par.copy()
us_rates[MATURITIES] /= 100.
eu_rates[MATURITIES] /= 100.
fx_out = fx_raw.copy()
fx_out[MATURITIES] = fx_raw[MATURITIES].div(10000.).add(fx_raw.Spot, axis=0)
fx_clean = fx_out.copy()

# =============================================================================
# 3. THE THREE CONFIRMED FORWARD CORRECTIONS
# =============================================================================
def correct_forward(date, target, lower, upper):
    date = pd.Timestamp(date)
    matches = fx_clean.index[fx_clean.Date.eq(date)]
    if len(matches) != 1:
        raise ValueError(f"Correction date not uniquely present: {date.date()}")
    t = int(matches[0])
    if t == 0:
        raise ValueError("Correction needs previous weekly observation")
    a, b, c = (MATURITY_YEARS[x] for x in [lower, target, upper])
    w_low, w_up = (c-b)/(c-a), (b-a)/(c-a)
    log_change = (w_low*np.log(fx_clean.at[t, lower]/fx_clean.at[t-1, lower])
                  + w_up*np.log(fx_clean.at[t, upper]/fx_clean.at[t-1, upper]))
    old = float(fx_clean.at[t, target])
    new = float(fx_clean.at[t-1, target]*np.exp(log_change))
    fx_clean.at[t, target] = new
    return {"Date": date, "Maturity": target,
            "Original_forward": old, "Corrected_forward": new}

corrections = [
    correct_forward("2010-01-08", "6Y", "5Y", "7Y"),
    correct_forward("2010-08-06", "8Y", "7Y", "9Y"),
    correct_forward("2010-04-02", "8Y", "7Y", "9Y")
]
correction_log = pd.DataFrame(corrections)
print("\nThree forward corrections:\n", correction_log.to_string(index=False))

# =============================================================================
# 4. BOOTSTRAP OBSERVED ZERO-COUPON YIELDS (SAME CONVENTION AS SOURCE)
# =============================================================================
def bootstrap_zcbs(rates):
    z = pd.DataFrame({"Date": rates.Date.copy()})
    for maturity in MATURITIES[:5]:
        z[maturity] = 1/(1+MATURITY_YEARS[maturity]*rates[maturity])
    for n in range(2, 11):
        mat = f"{n}Y"
        z[mat] = (1-rates[mat]*sum(z[f"{i}Y"] for i in range(1, n)))/(1+rates[mat])
    if not (z[MATURITIES].to_numpy() > 0).all():
        raise ValueError("Nonpositive bootstrapped discount factor")
    return z

def zcb_to_yields(z):
    y = z.copy()
    for maturity, tau in MATURITY_YEARS.items():
        y[maturity] = -np.log(z[maturity])/tau
    return y

us_yields = zcb_to_yields(bootstrap_zcbs(us_rates))
eu_yields = zcb_to_yields(bootstrap_zcbs(eu_rates))
if not (fx_clean[["Spot", *MATURITIES]].to_numpy() > 0).all():
    raise ValueError("Nonpositive spot or outright forward quote")

# =============================================================================
# 5. OBSERVED ANNUALIZED LOG CIP DEVIATIONS
# =============================================================================
cip_log = pd.DataFrame({"Date": dates.copy()})
cip_ann = pd.DataFrame({"Date": dates.copy()})
for maturity, tau in MATURITY_YEARS.items():
    deviation = (np.log(fx_clean[maturity]/fx_clean.Spot)
                 - tau*(us_yields[maturity]-eu_yields[maturity]))
    cip_log[maturity] = deviation
    cip_ann[maturity] = deviation/tau
Y = cip_ann[MATURITIES].to_numpy(dtype=float)  # annualized decimal rates
if not np.isfinite(Y).all():
    raise ValueError("Non-finite annualized CIP deviations")
T, n = Y.shape

with pd.ExcelWriter(OUTPUT_DIR/"CIP_V2_Market_Data.xlsx", engine="openpyxl") as writer:
    cip_ann.to_excel(writer, sheet_name="Annualized CIP decimal", index=False)
    cip_log.to_excel(writer, sheet_name="Log CIP decimal", index=False)
    us_yields.to_excel(writer, sheet_name="US Zero Coupon", index=False)
    eu_yields.to_excel(writer, sheet_name="EU Zero Coupon", index=False)
    fx_clean.to_excel(writer, sheet_name="Clean FX Forwards", index=False)
    correction_log.to_excel(writer, sheet_name="FX Corrections", index=False)

# =============================================================================
# 6. NELSON-SIEGEL LOADINGS AND EXACT OU KALMAN FILTER
# =============================================================================
def ns_loadings(lam):
    z = lam*TAU
    slope = -np.expm1(-z)/z
    curvature = slope-np.exp(-z)
    return np.column_stack([np.ones(n), slope, curvature])

# Exact deterministic log-forward adjustment:
# A_FX(tau) = 0.5 * Var^Q_US(int_t^{t+tau} b_u du).
# Basis shocks are independent of the rate/FX shocks and of each other.
# Under Q_US, b = L + S, and K_b has the AFNS form with decay lambda_b.
# The integrated shock loadings are u, (1-exp(-lam*u))/lam,
# and (1-(1+lam*u)*exp(-lam*u))/lam.
# For the standalone annualized CIP measurement equation use A_FX / TAU.
# Use analytical integrals for lam*tau >= 2; for small arguments use
# Gauss-Legendre quadrature to avoid cancellation in the closed forms.
_GL_NODES, _GL_WEIGHTS = leggauss(32)
_GL_NODES = (_GL_NODES + 1.0) / 2.0
_GL_WEIGHTS = _GL_WEIGHTS / 2.0


def basis_convexity(lam, sigma, maturities=TAU):
    """Return raw A_FX(tau), in log-forward units (not annualized)."""
    tau = np.asarray(maturities, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    z = lam * tau
    i_level = tau**3 / 3.0
    i_slope = np.empty_like(tau)
    i_curvature = np.empty_like(tau)

    small = z < 2.0
    if np.any(small):
        u = tau[small, None] * _GL_NODES[None, :]
        x = lam * u
        g_slope = -np.expm1(-x) / lam
        # gammainc(2,x) = 1 - (1+x)*exp(-x), stable even near x=0.
        g_curvature = gammainc(2.0, x) / lam
        i_slope[small] = tau[small] * (g_slope**2 @ _GL_WEIGHTS)
        i_curvature[small] = tau[small] * (g_curvature**2 @ _GL_WEIGHTS)

    large = ~small
    if np.any(large):
        x = z[large]
        e = np.exp(-x)
        i_slope[large] = (x - 1.5 + 2.0*e - 0.5*e**2) / lam**3
        i_curvature[large] = (
            x - 2.75 + 2.0*(x+2.0)*e
            - (0.5*x**2 + 1.5*x + 1.25)*e**2
        ) / lam**3

    return 0.5 * (sigma[0]**2*i_level + sigma[1]**2*i_slope
                  + sigma[2]**2*i_curvature)


# Optimize in transformed coordinates. Positive parameters are represented
# by logarithms; decimal-valued means and volatilities are scaled only
# in optimizer coordinates. All model calculations use decimal-rate units.
THETA_SCALE = 0.01
SIGMA_SCALE = 0.001
MEAS_SCALE = 0.001

def pack_parameters(p):
    p = np.asarray(p, dtype=float)
    return np.r_[np.log(p[0]), np.log(p[1:4]),
                 p[4:7] / THETA_SCALE,
                 np.log(p[7:10] / SIGMA_SCALE),
                 np.log(p[10] / MEAS_SCALE)]

def unpack_parameters(raw):
    raw = np.asarray(raw, dtype=float)
    # Reject extreme trial points rather than clipping the parameters.
    if not np.isfinite(raw).all() or np.max(np.abs(raw[[0,1,2,3,7,8,9,10]])) > 30:
        return None
    return np.r_[np.exp(raw[0]), np.exp(raw[1:4]),
                 raw[4:7] * THETA_SCALE,
                 np.exp(raw[7:10]) * SIGMA_SCALE,
                 np.exp(raw[10]) * MEAS_SCALE]

def kalman(raw, return_details=False):
    p = unpack_parameters(raw)
    if p is None:
        return 1e100 if not return_details else None
    lam = p[0]
    kappa = p[1:4]
    theta = p[4:7]
    sigma = p[7:10]
    meas_sd = p[10]
    if (lam <= 0 or np.any(kappa <= 0) or np.any(sigma <= 0)
            or meas_sd <= 0):
        return 1e100 if not return_details else None
    H = ns_loadings(lam)
    # Recompute at EVERY likelihood evaluation (also during Hessian evaluation).
    A_FX = basis_convexity(lam, sigma)
    intercept = A_FX / TAU
    if not np.isfinite(intercept).all():
        return 1e100 if not return_details else None
    A = np.exp(-kappa*DELTA)
    stationary_var = sigma**2/(2*kappa)
    Q = stationary_var*(1-A**2)
    R = meas_sd**2
    x = theta.copy()
    P = np.diag(stationary_var)
    ll = 0.
    if return_details:
        fitted = np.empty((T, n))
        predicted = np.empty((T, n))
        innovations = np.empty((T, n))
        factors = np.empty((T, 3))
        ll_contributions = np.empty(T)
    for t in range(T):
        v = Y[t]-intercept-H@x
        # Innovation covariance is n x n; Cholesky guarantees correct Gaussian likelihood.
        F = H@P@H.T + R*np.eye(n)
        try:
            c, lower = cho_factor(F, lower=True, check_finite=False)
            z = cho_solve((c, lower), v, check_finite=False)
            FinvH = cho_solve((c, lower), H, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e100 if not return_details else None
        logdet = 2*np.log(np.diag(c)).sum()
        contribution = -.5*(n*LOG2PI+logdet+v@z)
        ll += contribution
        K = P@FinvH.T
        x_upd = x+K@v
        # Joseph form for stable covariance updating.
        J = np.eye(3)-K@H
        P_upd = J@P@J.T + R*K@K.T
        P_upd = (P_upd+P_upd.T)/2
        if return_details:
            predicted[t] = intercept+H@x
            fitted[t] = intercept+H@x_upd
            innovations[t] = v
            factors[t] = x_upd
            ll_contributions[t] = contribution
        x = theta+A*(x_upd-theta)
        P = (A[:, None]*P_upd)*A[None, :]+np.diag(Q)
        P = (P+P.T)/2
    if return_details:
        return {"loglik": ll, "fitted": fitted, "predicted": predicted,
                "innovations": innovations, "factors": factors,
                "loglik_contributions": ll_contributions, "H": H,
                "A_FX": A_FX, "intercept": intercept}
    return -ll

# =============================================================================
# 7. MULTIPLE STARTING VALUES
# =============================================================================
# Initial level/slope/curvature from cross-sectional OLS at each date.
H0 = ns_loadings(0.5)
ols_factors = Y@np.linalg.pinv(H0).T
mu = ols_factors.mean(axis=0)
std = np.maximum(ols_factors.std(axis=0, ddof=1), 0.0001)
base = np.array([0.5, .15, .15, .4, *mu, *(std*np.sqrt(.4)), 0.0008], dtype=float)
# Read the original optimized parameters in the original units.
old_params_df = pd.read_excel(ORIGINAL_RESULTS, sheet_name="Parameters")
old_params_map = old_params_df.set_index("Parameter")["Estimate"]
old_p = old_params_map.loc[PARAM_NAMES].to_numpy(dtype=float)
if (not np.isfinite(old_p).all() or
        np.any(old_p[[0,1,2,3,7,8,9,10]] <= 0)):
    raise ValueError("Invalid original CIP V1 parameter estimates")

original_starts = [base.copy()]
for lam, speed, noise in [(0.25, .08, 0.0005), (0.9, .35, 0.0012), (0.5, .7, 0.0020)]:
    p = base.copy()
    p[0] = lam
    p[1:4] = speed
    p[7:10] = np.maximum(std*np.sqrt(2*speed), 0.0001)
    p[10] = noise
    original_starts.append(p)
starts = [old_p.copy()]
if RUN_ORIGINAL_STARTS:
    starts.extend(original_starts)
# No direct bounds: positivity follows from the exponential transformations.
OPTIONS_FORWARD = {"maxiter": 1000, "maxfun": 20000, "ftol": 1e-12,
                   "gtol": 1e-5, "maxls": 30}
OPTIONS_CENTRAL = OPTIONS_FORWARD.copy()
NEAR_BEST_TOL = 0.01

print(f"\nSample: {dates.iloc[0].date()} to {dates.iloc[-1].date()}, "
      f"{T} weeks, {n} maturities")
print("Likelihood uses annualized decimal-rate units, including A_FX(tau)/tau.")
print("Start 1: original optimized CIP V1 parameter vector.")
print(f"Additional original starting vectors: {len(starts)-1}")
old_A = basis_convexity(old_p[0], old_p[7:10])
print("Annualized adjustment at old parameters (bp):")
print(pd.DataFrame({"Maturity": MATURITIES,
                    "A_FX_over_tau_bp": 10000*old_A/TAU}).to_string(index=False))
start_time = perf_counter()
forward_runs = []
forward_rows = []


def optimization_row(start, stage, result, seconds):
    grad = np.asarray(result.jac, dtype=float)
    params = unpack_parameters(result.x)
    row = {
        "Start": start, "Stage": stage, "Success": bool(result.success),
        "Message": str(result.message), "NegativeLogLikelihood": float(result.fun),
        "Iterations": int(result.nit), "FunctionEvaluations": int(result.nfev),
        "GradientEvaluations": int(result.njev),
        "MaxAbsoluteGradient": float(np.max(np.abs(grad))) if np.isfinite(grad).all() else np.nan,
        "Seconds": seconds
    }
    if params is not None:
        row.update(dict(zip(PARAM_NAMES, params)))
    return row


# First stage: forward finite differences for every starting value.
for i, p0 in enumerate(starts, 1):
    raw0 = pack_parameters(p0)
    print(f"\nForward optimization {i}/{len(starts)}", flush=True)
    t0 = perf_counter()
    res = minimize(kalman, raw0, method="L-BFGS-B", jac="2-point",
                   options=OPTIONS_FORWARD)
    seconds = perf_counter() - t0
    forward_runs.append(res)
    row = optimization_row(i, "forward", res, seconds)
    forward_rows.append(row)
    print(f"  success={res.success}, -logL={res.fun:.6f}, "
          f"|grad|max={row['MaxAbsoluteGradient']:.5g}, "
          f"iterations={res.nit}, time={seconds:.1f}s", flush=True)

forward_df = pd.DataFrame(forward_rows)
valid_forward_indices = [i for i, r in enumerate(forward_runs)
                         if r.success and np.isfinite(r.fun) and r.fun < 1e90
                         and np.isfinite(r.x).all()]
if not valid_forward_indices:
    raise RuntimeError("No successful forward-difference optimization; inspect output")

# Second stage: central finite differences at the three best forward solutions.
selected = sorted(valid_forward_indices,
                  key=lambda i: forward_runs[i].fun)[:3]
refined_runs = []
refined_rows = []
for i in selected:
    print(f"\nCentral-difference refinement from start {i+1}", flush=True)
    t0 = perf_counter()
    res = minimize(kalman, forward_runs[i].x.copy(), method="L-BFGS-B",
                   jac="3-point", options=OPTIONS_CENTRAL)
    seconds = perf_counter() - t0
    refined_runs.append(res)
    row = optimization_row(i+1, "central_refined", res, seconds)
    refined_rows.append(row)
    print(f"  success={res.success}, -logL={res.fun:.6f}, "
          f"|grad|max={row['MaxAbsoluteGradient']:.5g}, "
          f"iterations={res.nit}, time={seconds:.1f}s", flush=True)

refined_df = pd.DataFrame(refined_rows)
all_candidates = [(r, i+1, "forward") for i, r in enumerate(forward_runs)]
all_candidates += [(r, i+1, "central_refined") for i, r in
                   zip(selected, refined_runs)]
valid_candidates = [(r, i, stage) for r, i, stage in all_candidates
                    if r.success and np.isfinite(r.fun) and r.fun < 1e90
                    and np.isfinite(r.x).all()]
if not valid_candidates:
    raise RuntimeError("No successful finite optimization result")
best, best_start, best_stage = min(valid_candidates, key=lambda item: item[0].fun)
p = unpack_parameters(best.x)
out = kalman(best.x, return_details=True)
if out is None:
    raise RuntimeError("Failed to evaluate Kalman filter at best estimates")

best_nll = best.fun
near_best_forward = forward_df.loc[
    forward_df["Success"] &
    ((forward_df["NegativeLogLikelihood"] - best_nll) < NEAR_BEST_TOL)
].copy()
print(f"\nBest logL={out['loglik']:.6f}; start={best_start}, stage={best_stage}; "
      f"elapsed={(perf_counter()-start_time)/60:.2f} min")
print(f"Successful forward starts: {len(valid_forward_indices)}/{len(starts)}")
print(f"Forward starts within {NEAR_BEST_TOL:g} NLL of best: "
      f"{len(near_best_forward)}/{len(starts)}")
print(pd.DataFrame({"Parameter": PARAM_NAMES, "Estimate": p}).to_string(index=False))

# =============================================================================
# 8. SAVE RESULTS AND DIAGNOSTICS
# =============================================================================
def dated_matrix(array):
    return pd.DataFrame(array, columns=MATURITIES).assign(Date=dates).loc[:, ["Date", *MATURITIES]]
filtered_errors = Y-out["fitted"]
rmse_by_maturity = np.sqrt(np.mean(filtered_errors**2, axis=0))
pred_rmse_by_maturity = np.sqrt(np.mean(out["innovations"][1:]**2, axis=0))
summary = pd.DataFrame({
    "Metric": ["Log-likelihood (decimal units)", "AIC", "BIC", "Number of observations",
               "Number of maturities", "Number of parameters", "Filtered RMSE (decimal)",
               "One-step RMSE excl first (decimal)", "Filtered RMSE (bp)",
               "One-step RMSE excl first (bp)", "Optimization success", "Iterations", "Max absolute gradient"],
    "Value": [out["loglik"], 2*len(p)-2*out["loglik"],
              np.log(T)*len(p)-2*out["loglik"], T, n, len(p),
              np.sqrt(np.mean(filtered_errors**2)),
              np.sqrt(np.mean(out["innovations"][1:]**2)),
              10000*np.sqrt(np.mean(filtered_errors**2)),
              10000*np.sqrt(np.mean(out["innovations"][1:]**2)),
              str(best.success), best.nit,
              float(np.max(np.abs(best.jac)))]
})
by_mat = pd.DataFrame({"Maturity": MATURITIES,
                       "Filtered_RMSE_decimal": rmse_by_maturity,
                       "One_step_RMSE_excl_first_decimal": pred_rmse_by_maturity,
                       "Filtered_RMSE_bp": 10000*rmse_by_maturity,
                       "One_step_RMSE_excl_first_bp": 10000*pred_rmse_by_maturity})
start_df = pd.DataFrame([{"Start": i, **dict(zip(PARAM_NAMES, v))}
                         for i, v in enumerate(starts, 1)])
run_info = pd.DataFrame([{
    "Forward_starts": len(starts), "Successful_forward_starts": len(valid_forward_indices),
    "Refined_candidates": len(refined_runs), "Near_best_forward_starts": len(near_best_forward),
    "Near_best_NLL_tolerance": NEAR_BEST_TOL,
    "Best_start": best_start, "Best_stage": best_stage,
    "Best_negative_loglik": best_nll,
    "Forward_gradient": "2-point", "Refined_gradient": "3-point",
    "ftol": OPTIONS_FORWARD["ftol"], "gtol": OPTIONS_FORWARD["gtol"],
    "maxiter": OPTIONS_FORWARD["maxiter"], "maxfun": OPTIONS_FORWARD["maxfun"],
    "maxls": OPTIONS_FORWARD["maxls"]
}])
# Compact comparisons with the previous estimation, without changing its files.
convexity_df = pd.DataFrame({
    "Maturity": MATURITIES, "Tau_years": TAU,
    "A_FX_log": out["A_FX"],
    "A_FX_over_tau_decimal": out["intercept"],
    "A_FX_over_tau_bp": 10000*out["intercept"],
    "A_FX_over_tau_at_V1_params_bp": 10000*old_A/TAU,
})
parameter_comparison = pd.DataFrame({
    "Parameter": PARAM_NAMES, "V1_without_A": old_p,
    "V2_with_A": p, "Change_V2_minus_V1": p-old_p,
})
old_summary = pd.read_excel(ORIGINAL_RESULTS, sheet_name="Summary")
compare_metrics = ["Log-likelihood (decimal units)", "AIC", "BIC",
                   "Filtered RMSE (bp)", "One-step RMSE excl first (bp)"]
summary_comparison = pd.DataFrame({
    "Metric": compare_metrics,
    "V1_without_A": old_summary.set_index("Metric").loc[compare_metrics, "Value"].astype(float).values,
    "V2_with_A": summary.set_index("Metric").loc[compare_metrics, "Value"].astype(float).values,
})
summary_comparison["Change_V2_minus_V1"] = summary_comparison["V2_with_A"]-summary_comparison["V1_without_A"]
old_by_mat = pd.read_excel(ORIGINAL_DIAGNOSTICS, sheet_name="RMSE By Maturity").set_index("Maturity").loc[MATURITIES]
rmse_comparison = pd.DataFrame({
    "Maturity": MATURITIES,
    "Filtered_V1_bp": old_by_mat["Filtered_RMSE_bp"].to_numpy(),
    "Filtered_V2_bp": 10000*rmse_by_maturity,
    "One_step_V1_bp": old_by_mat["One_step_RMSE_excl_first_bp"].to_numpy(),
    "One_step_V2_bp": 10000*pred_rmse_by_maturity,
})
print("\nComparison with original model:")
print(summary_comparison.to_string(index=False))
print(parameter_comparison.to_string(index=False))
print("\nConvexity adjustment at new estimates:")
print(convexity_df.to_string(index=False))

factor_df = pd.DataFrame(out["factors"], columns=["Level", "Slope", "Curvature"])
factor_df.insert(0, "Date", dates)
with pd.ExcelWriter(OUTPUT_DIR/"CIP_V2_Results.xlsx", engine="openpyxl") as writer:
    pd.DataFrame({"Parameter": PARAM_NAMES, "Estimate": p}).to_excel(writer, sheet_name="Parameters", index=False)
    summary.to_excel(writer, sheet_name="Summary", index=False)
    summary_comparison.to_excel(writer, sheet_name="V1 V2 Summary", index=False)
    parameter_comparison.to_excel(writer, sheet_name="V1 V2 Parameters", index=False)
    rmse_comparison.to_excel(writer, sheet_name="V1 V2 RMSE by Maturity", index=False)
    convexity_df.to_excel(writer, sheet_name="Convexity Adjustment", index=False)
    start_df.to_excel(writer, sheet_name="Starting Values", index=False)
    forward_df.to_excel(writer, sheet_name="All Forward Runs", index=False)
    refined_df.to_excel(writer, sheet_name="Refined Candidates", index=False)
    near_best_forward.to_excel(writer, sheet_name="Near Best Forward", index=False)
    run_info.to_excel(writer, sheet_name="Run Information", index=False)
    pd.DataFrame(out["H"], columns=["Level", "Slope", "Curvature"]).assign(Maturity=MATURITIES).to_excel(writer, sheet_name="NS Loadings", index=False)
with pd.ExcelWriter(OUTPUT_DIR/"CIP_V2_Diagnostics.xlsx", engine="openpyxl") as writer:
    dated_matrix(Y).to_excel(writer, sheet_name="Observed decimal", index=False)
    dated_matrix(out["fitted"]).to_excel(writer, sheet_name="Filtered Fit decimal", index=False)
    dated_matrix(filtered_errors).to_excel(writer, sheet_name="Filtered Errors decimal", index=False)
    dated_matrix(out["predicted"]).to_excel(writer, sheet_name="One Step Predictions decimal", index=False)
    dated_matrix(out["innovations"]).to_excel(writer, sheet_name="Innovations decimal", index=False)
    factor_df.to_excel(writer, sheet_name="Filtered Factors", index=False)
    dated_matrix(10000*Y).to_excel(writer, sheet_name="Observed bp", index=False)
    dated_matrix(10000*out["fitted"]).to_excel(writer, sheet_name="Filtered Fit bp", index=False)
    dated_matrix(10000*filtered_errors).to_excel(writer, sheet_name="Filtered Errors bp", index=False)
    factor_bp = factor_df.copy()
    factor_bp[["Level", "Slope", "Curvature"]] *= 10000
    factor_bp.to_excel(writer, sheet_name="Filtered Factors bp", index=False)
    by_mat.to_excel(writer, sheet_name="RMSE By Maturity", index=False)
    convexity_df.to_excel(writer, sheet_name="Convexity Adjustment", index=False)
    pd.DataFrame({"Date": dates, "LogLikelihoodContribution": out["loglik_contributions"]}).to_excel(writer, sheet_name="LogL By Date", index=False)

print("\nSaved files to:", OUTPUT_DIR)


# =============================================================================
# 10. NUMERICAL HESSIAN, STANDARD ERRORS AND CONFIDENCE INTERVALS
# =============================================================================

def numerical_hessian(fun, x, step):
    """Central finite-difference Hessian in scaled optimizer coordinates."""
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


# Best estimated parameters
z_hat = best.x.copy()
p_hat = unpack_parameters(z_hat)

# Jacobian of the transformation to original parameter units
derivatives = p_hat.copy()
derivatives[4:7] = THETA_SCALE

J = np.diag(derivatives)

steps = [2e-3, 1e-3, 5e-4]

se_rows = []
diagnostic_rows = []

print("\nNumerical Hessian and standard errors")

for step in steps:

    H = numerical_hessian(kalman, z_hat, step)

    eigenvalues = np.linalg.eigvalsh(H)
    positive_definite = bool(np.all(eigenvalues > 0))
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

    # Covariance matrix in scaled optimizer coordinates
    covariance_z = np.linalg.solve(H, np.eye(len(z_hat)))

    # Delta method: covariance in original parameter units
    covariance_p = J @ covariance_z @ J.T

    standard_errors = np.sqrt(np.diag(covariance_p))
    standard_errors_z = np.sqrt(np.diag(covariance_z))

    for i, name in enumerate(PARAM_NAMES):

        estimate = p_hat[i]
        se = standard_errors[i]

        if 4 <= i <= 6:
            # Unrestricted long-run means
            ci_lower = estimate - 1.96 * se
            ci_upper = estimate + 1.96 * se
            ci_method = "Normal"

        else:
            # Positive parameters estimated in logs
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


# Save to existing results workbook
RESULTS_FILE = OUTPUT_DIR / "CIP_V2_Results.xlsx"

with pd.ExcelWriter(
    RESULTS_FILE,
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

print(f"\nStandard errors and confidence intervals saved to: {RESULTS_FILE}")



# =============================================================================
# 11. CIP: LAG-1 AUTOCORRELATION OF ONE-STEP-AHEAD INNOVATIONS
# =============================================================================

from pathlib import Path
import numpy as np
import pandas as pd

DIAGNOSTICS_FILE = (
    OUTPUT_DIR / "CIP_V2_Diagnostics.xlsx"
)

# Load existing one-step-ahead innovations
innovations_df = pd.read_excel(
    DIAGNOSTICS_FILE,
    sheet_name="Innovations decimal"
)

# Exclude first observation to avoid initialization effects
innovations = innovations_df[MATURITIES].to_numpy(dtype=float)[1:, :]

if not np.isfinite(innovations).all():
    raise ValueError("Innovations contain missing or non-finite values.")

# Lag-1 autocorrelation for each maturity
acf1 = []

for j in range(len(MATURITIES)):
    series = innovations[:, j]

    correlation = np.corrcoef(
        series[:-1],
        series[1:]
    )[0, 1]

    acf1.append(correlation)

# Approximate 95% reference bounds under zero autocorrelation
n_obs = innovations.shape[0]
reference_bound = 1.96 / np.sqrt(n_obs)

acf_table = pd.DataFrame({
    "Maturity": MATURITIES,
    "ACF_lag1": acf1,
    "Abs_ACF_lag1": np.abs(acf1),
    "Reference_bound_95": reference_bound,
    "Outside_95_reference": np.abs(acf1) > reference_bound
})

print("\n" + "=" * 65)
print("CIP: LAG-1 AUTOCORRELATION OF INNOVATIONS")
print("=" * 65)

print(f"\nObservations used: {n_obs}")
print(f"Approximate 95% reference bounds: +/- {reference_bound:.4f}")

print("\nAutocorrelation by maturity:")
print(acf_table.to_string(index=False))

# Save as a new sheet in the existing diagnostics workbook
with pd.ExcelWriter(
    DIAGNOSTICS_FILE,
    engine="openpyxl",
    mode="a",
    if_sheet_exists="replace"
) as writer:

    acf_table.to_excel(
        writer,
        sheet_name="Innovation ACF1",
        index=False
    )

print(f"\nUpdated diagnostics file: {DIAGNOSTICS_FILE}")
