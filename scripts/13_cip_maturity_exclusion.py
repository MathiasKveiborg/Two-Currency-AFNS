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
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'Maturity Exclusion' / 'CIP Standalone'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ORIGINAL_RESULTS = OUTPUT_DIR.parent.parent / "CIP Estimation" / "V2" / "CIP_V2_Results.xlsx"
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

def kalman(raw, retained, return_details=False):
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
    H_full = ns_loadings(lam)
    H = H_full[retained]
    m = int(np.sum(retained))
    # Recompute at EVERY likelihood evaluation (also during Hessian evaluation).
    A_FX = basis_convexity(lam, sigma)
    intercept_full = A_FX / TAU
    intercept = intercept_full[retained]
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
        v = Y[t, retained]-intercept-H@x
        # Innovation covariance is n x n; Cholesky guarantees correct Gaussian likelihood.
        F = H@P@H.T + R*np.eye(m)
        try:
            c, lower = cho_factor(F, lower=True, check_finite=False)
            z = cho_solve((c, lower), v, check_finite=False)
            FinvH = cho_solve((c, lower), H, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e100 if not return_details else None
        logdet = 2*np.log(np.diag(c)).sum()
        contribution = -.5*(m*LOG2PI+logdet+v@z)
        ll += contribution
        K = P@FinvH.T
        x_upd = x+K@v
        # Joseph form for stable covariance updating.
        J = np.eye(3)-K@H
        P_upd = J@P@J.T + R*K@K.T
        P_upd = (P_upd+P_upd.T)/2
        if return_details:
            predicted[t] = intercept_full+H_full@x
            fitted[t] = intercept_full+H_full@x_upd
            innovations[t] = Y[t]-predicted[t]
            factors[t] = x_upd
            ll_contributions[t] = contribution
        x = theta+A*(x_upd-theta)
        P = (A[:, None]*P_upd)*A[None, :]+np.diag(Q)
        P = (P+P.T)/2
    if return_details:
        return {"loglik": ll, "fitted": fitted, "predicted": predicted,
                "innovations": innovations, "factors": factors,
                "loglik_contributions": ll_contributions, "H": H_full,
                "A_FX": A_FX, "intercept": intercept_full}
    return -ll

# =============================================================================
# 7. MATURITY EXCLUSION ESTIMATION
# =============================================================================
OPTIONS = {"maxiter": 1000, "maxfun": 20000, "ftol": 1e-12,
           "gtol": 1e-5, "maxls": 30}
original = pd.read_excel(ORIGINAL_RESULTS, sheet_name="Parameters")
p0 = original.set_index("Parameter").loc[PARAM_NAMES, "Estimate"].to_numpy(float)
if not np.isfinite(p0).all() or np.any(p0[[0,1,2,3,7,8,9,10]] <= 0):
    raise ValueError("Invalid CIP V2 starting parameters")
raw0 = pack_parameters(p0)
results = {}
optimization = []

def dated_matrix(a):
    df = pd.DataFrame(a, columns=MATURITIES)
    df.insert(0, "Date", dates)
    return df

def save_outputs():
    parameters = pd.DataFrame({"Parameter": PARAM_NAMES})
    overall = []
    maturity_rows = []
    groups = {"All maturities": np.ones(n, dtype=bool),
              "1M": np.array(MATURITIES) == "1M",
              "3M": np.array(MATURITIES) == "3M",
              "6M and above": TAU >= .5}
    for name, (p, out, mask) in results.items():
        parameters[name] = p
        errors = Y - out["fitted"]
        pred = out["innovations"][1:]
        for group, g in groups.items():
            for unit, scale in [("Annualized CIP (bp)", np.ones(n)*10000),
                                ("Log CIP (log x 10^4)", TAU*10000)]:
                overall.append({"Model": name, "Evaluation set": group, "Unit": unit,
                    "Filtered RMSE": np.sqrt(np.mean((errors[:,g]*scale[g])**2)),
                    "One-step RMSE": np.sqrt(np.mean((pred[:,g]*scale[g])**2))})
        for j, mat in enumerate(MATURITIES):
            f = 10000*np.sqrt(np.mean(errors[:,j]**2))
            q = 10000*np.sqrt(np.mean(pred[:,j]**2))
            maturity_rows.append({"Model": name, "Maturity": mat, "Retained": bool(mask[j]),
                "Filtered RMSE bp": f, "One-step RMSE bp": q,
                "Filtered log RMSE x10000": f*TAU[j], "One-step log RMSE x10000": q*TAU[j]})
    with pd.ExcelWriter(OUTPUT_DIR/"CIP_Standalone_Maturity_Exclusion_Results.xlsx", engine="openpyxl") as w:
        parameters.to_excel(w, sheet_name="Parameters", index=False)
        pd.DataFrame(optimization).to_excel(w, sheet_name="Optimization", index=False)
        pd.DataFrame(overall).to_excel(w, sheet_name="Overall RMSE", index=False)
        pd.DataFrame(maturity_rows).to_excel(w, sheet_name="RMSE by Maturity", index=False)
        convexity = pd.DataFrame({"Maturity": MATURITIES, "Tau": TAU})
        for name, (_, out, _) in results.items():
            convexity[name] = out["intercept"]*10000
        convexity.to_excel(w, sheet_name="Convexity bp", index=False)
    with pd.ExcelWriter(OUTPUT_DIR/"CIP_Standalone_Maturity_Exclusion_Filtered_Data.xlsx", engine="openpyxl") as w:
        dated_matrix(Y).to_excel(w, sheet_name="Observed CIP decimal", index=False)
        dated_matrix(Y*TAU).to_excel(w, sheet_name="Observed Log CIP", index=False)
        correction_log.to_excel(w, sheet_name="FX Corrections", index=False)
        for name, (_, out, _) in results.items():
            factors = pd.DataFrame(out["factors"], columns=["Level", "Slope", "Curvature"])
            factors.insert(0, "Date", dates)
            factors.to_excel(w, sheet_name=name+" States", index=False)
            dated_matrix(out["fitted"]).to_excel(w, sheet_name=name+" Fitted", index=False)
            dated_matrix(Y-out["fitted"]).to_excel(w, sheet_name=name+" Errors", index=False)
            dated_matrix(out["predicted"]).to_excel(w, sheet_name=name+" Predicted", index=False)
    print("Excel outputs saved.", flush=True)

for name, excluded in [("Original", []), ("Reduced A", ["1M"]),
                       ("Reduced B", ["1M", "3M"])]:
    mask = ~np.isin(MATURITIES, excluded)
    print(f"\n{name}: excluded {excluded}; retained {mask.sum()} maturities", flush=True)
    objective = lambda raw: kalman(raw, mask)
    if name == "Original":
        out = kalman(raw0, mask, return_details=True)
        if out is None:
            raise RuntimeError("Original filter failed")
        results[name] = (p0.copy(), out, mask)
        optimization.append({"Model": name, "Stage": "Original fixed parameters",
                             "NegativeLogLikelihood": -out["loglik"]})
        old_summary = pd.read_excel(ORIGINAL_RESULTS, sheet_name="Summary")
        old_ll = float(old_summary.set_index("Metric").loc["Log-likelihood (decimal units)", "Value"])
        if not np.isclose(out["loglik"], old_ll, rtol=0, atol=1e-4):
            raise RuntimeError(f"Original likelihood mismatch: {out['loglik']} vs {old_ll}")
        save_outputs()
        continue
    candidates = []
    start = raw0.copy()
    for stage, jac in [("Forward", "2-point"), ("Central refinement", "3-point")]:
        t0 = perf_counter()
        counter = [0]
        def callback(xk):
            counter[0] += 1
            if counter[0] % 10 == 0:
                print(f"{name} / {stage}: iteration {counter[0]}, elapsed {(perf_counter()-t0)/60:.1f} min", flush=True)
        res = minimize(objective, start, method="L-BFGS-B", jac=jac,
                       options=OPTIONS, callback=callback)
        valid = np.isfinite(res.fun) and res.fun < 1e90 and np.isfinite(res.x).all()
        optimization.append({"Model": name, "Stage": stage, "Success": bool(res.success),
            "Message": str(res.message), "NegativeLogLikelihood": res.fun,
            "Iterations": res.nit, "FunctionEvaluations": res.nfev,
            "MaxAbsoluteGradient": np.max(np.abs(res.jac)), "Seconds": perf_counter()-t0})
        print(optimization[-1], flush=True)
        if valid:
            candidates.append(res)
            start = res.x.copy()
    if not candidates:
        save_outputs()
        raise RuntimeError(f"No finite solution for {name}")
    successful = [r for r in candidates if r.success]
    best = min(successful or candidates, key=lambda r:r.fun)
    if not best.success:
        print(f"WARNING: {name} has no converged solution; saving provisional estimates", flush=True)
    out = kalman(best.x, mask, return_details=True)
    if out is None:
        raise RuntimeError(f"Filter failed for {name}")
    optimization.append({"Model": name, "Stage": "Selected solution", "Success": bool(best.success),
                         "NegativeLogLikelihood": best.fun})
    results[name] = (unpack_parameters(best.x), out, mask)
    save_outputs()
    print(pd.DataFrame({"Parameter": PARAM_NAMES, "Estimate": results[name][0]}).to_string(index=False))
print("\nFinished:", OUTPUT_DIR)
