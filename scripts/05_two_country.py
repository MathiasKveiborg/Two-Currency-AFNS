# =============================================================================
# M1 TWO COUNTRY: STAGE 1 - CROSS-COUNTRY CORRELATIONS ONLY
# Joint SOFR / ESTR AFNS model, with all 24 M1a parameters fixed
# =============================================================================

import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

# =============================================================================
# 1. SETTINGS AND FILE PATHS
# =============================================================================

ROOT = PROJECT_ROOT / 'results'

M1A_DIR = ROOT / "Single Country Estimations" / "M1" / "M1a"

SOFR_FILE = M1A_DIR / "US SOFR" / "SOFR_M1a_Model_Diagnostics.xlsx"
ESTR_FILE = M1A_DIR / "EU ESTR" / "ESTR_M1a_Model_Diagnostics.xlsx"

OUTPUT_DIR = ROOT / "Two Country Estimation" / "M1 Two Country"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "M1_Two_Country_Stage1_Results.xlsx"

MATURITY_MAP = {
    "1M": 1/12, "3M": 1/4, "6M": 1/2, "9M": 3/4,
    "1Y": 1., "2Y": 2., "3Y": 3., "4Y": 4., "5Y": 5.,
    "6Y": 6., "7Y": 7., "8Y": 8., "9Y": 9., "10Y": 10.
}
LABELS = list(MATURITY_MAP)
TAU = np.array(list(MATURITY_MAP.values()), dtype=float)

DELTA = 1. / 52.
LOG_2PI = np.log(2. * np.pi)

COUNTRY_NAMES = [
    "lambda", "kappa_L", "kappa_S", "kappa_C",
    "theta_L", "theta_S", "theta_C",
    "sigma_L", "sigma_S", "sigma_C", "measurement_sd", "rho_LS"
]
CROSS_NAMES = ["rho_L_US_EU", "rho_S_US_EU", "rho_C_US_EU"]
ALL_NAMES = (
    ["US_" + name for name in COUNTRY_NAMES]
    + ["EU_" + name for name in COUNTRY_NAMES]
    + CROSS_NAMES
)

STARTS = np.array([
    [0.00, 0.00, 0.00],
    [0.40, 0.40, 0.40],
    [0.70, 0.40, 0.60]
], dtype=float)

BOUNDS = [(-0.99, 0.99)] * 3
OPTIONS = {
    "maxiter": 500,
    "maxfun": 10000,
    "ftol": 1e-12,
    "gtol": 1e-5,
    "maxls": 30
}

# =============================================================================
# 2. LOAD SINGLE-COUNTRY M1a ESTIMATES AND OBSERVED ZERO-COUPON YIELDS
# =============================================================================

def load_market(path, market):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {market} M1a diagnostics: {path}")

    par = pd.read_excel(path, sheet_name="Parameters")
    par["Parameter"] = par["Parameter"].astype(str).str.strip()
    if par["Parameter"].duplicated().any():
        raise ValueError(f"Duplicate {market} parameter names.")

    par = par.set_index("Parameter")["Estimate"]
    missing = [name for name in COUNTRY_NAMES if name not in par.index]
    if missing:
        raise ValueError(f"{market}: missing parameters: {missing}")

    p = par.reindex(COUNTRY_NAMES).to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"{market}: non-finite parameter estimate.")

    obs = pd.read_excel(path, sheet_name="Observed_Yields")
    missing_yields = ["Date"] + [x for x in LABELS if x not in obs.columns]
    if "Date" not in obs.columns or any(x not in obs.columns for x in LABELS):
        raise ValueError(f"{market}: missing Date or maturity columns.")

    obs = obs[["Date"] + LABELS].copy()
    obs["Date"] = pd.to_datetime(obs["Date"])
    obs = obs.sort_values("Date").reset_index(drop=True)

    if obs["Date"].duplicated().any():
        raise ValueError(f"{market}: duplicate dates.")
    if not np.isfinite(obs[LABELS].to_numpy(dtype=float)).all():
        raise ValueError(f"{market}: non-finite observed yields.")

    summary = pd.read_excel(path, sheet_name="Summary")
    stats = dict(zip(summary.iloc[:, 0].astype(str), summary.iloc[:, 1]))
    saved_ll = float(stats["Log-likelihood"])

    return p, obs, saved_ll


p_us, obs_us, ll_us_saved = load_market(SOFR_FILE, "SOFR")
p_eu, obs_eu, ll_eu_saved = load_market(ESTR_FILE, "ESTR")

data = pd.merge(
    obs_us, obs_eu, on="Date", how="inner",
    suffixes=("_US", "_EU"), validate="one_to_one"
).sort_values("Date").reset_index(drop=True)

if len(data) != len(obs_us) or len(data) != len(obs_eu):
    raise ValueError(
        "SOFR and ESTR dates do not match exactly. "
        "Independent likelihood nesting requires the same observation dates."
    )

if not (data["Date"].diff().dropna() == pd.Timedelta(days=7)).all():
    raise ValueError("Dates are not exactly seven days apart.")

Y_US = data[[m + "_US" for m in LABELS]].to_numpy(dtype=float)
Y_EU = data[[m + "_EU" for m in LABELS]].to_numpy(dtype=float)
Y = np.column_stack([Y_US, Y_EU])

T, N_OBS = Y.shape
N_STATE = 6

print("=" * 75)
print("M1 TWO COUNTRY: STAGE 1 - FIXED SINGLE-COUNTRY PARAMETERS")
print("=" * 75)
print(f"Dates: {T}")
print(f"Observables: {N_OBS} (14 SOFR + 14 ESTR)")
print(f"States: {N_STATE}")
print(f"Sample: {data['Date'].iloc[0].date()} to {data['Date'].iloc[-1].date()}")
print(f"Saved SOFR M1a logL: {ll_us_saved:.9f}")
print(f"Saved ESTR M1a logL: {ll_eu_saved:.9f}")

# =============================================================================
# 3. AFNS MEASUREMENT EQUATIONS
# =============================================================================

def ns_loadings(lam):
    x = lam * TAU
    slope = -np.expm1(-x) / x
    curvature = slope - np.exp(-x)
    return np.column_stack((np.ones_like(TAU), slope, curvature))


def afns_A(lam, sigma, rho_ls):
    e1 = np.exp(-lam * TAU)
    e2 = np.exp(-2. * lam * TAU)

    I_L = TAU**3 / 3.
    I_S = (TAU - 2. * (1. - e1) / lam
           + (1. - e2) / (2. * lam)) / lam**2
    I_C = (
        4. * lam * TAU - 11.
        + (8. * lam * TAU + 16.) * e1
        - (2. * lam**2 * TAU**2 + 6. * lam * TAU + 5.) * e2
    ) / (4. * lam**3)
    I_LS = (
        TAU**2 / (2. * lam)
        - (1. - (1. + lam * TAU) * e1) / lam**3
    )

    return (
        0.5 * (
            sigma[0]**2 * I_L
            + sigma[1]**2 * I_S
            + sigma[2]**2 * I_C
        )
        + rho_ls * sigma[0] * sigma[1] * I_LS
    )


def country_cholesky(p):
    sigma = p[7:10]
    rho_ls = p[11]
    if not (-1. < rho_ls < 1.):
        raise ValueError("Invalid within-country level-slope correlation.")
    a = rho_ls * sigma[1]
    b = sigma[1] * np.sqrt(1. - rho_ls**2)
    return np.array([
        [sigma[0], 0., 0.],
        [a, b, 0.],
        [0., 0., sigma[2]]
    ])


H_US = ns_loadings(p_us[0])
H_EU = ns_loadings(p_eu[0])
H = np.zeros((N_OBS, N_STATE))
H[:14, :3] = H_US
H[14:, 3:] = H_EU

INTERCEPT = np.r_[
    -afns_A(p_us[0], p_us[7:10], p_us[11]) / TAU,
    -afns_A(p_eu[0], p_eu[7:10], p_eu[11]) / TAU
]

KAPPA = np.r_[p_us[1:4], p_eu[1:4]]
THETA = np.r_[p_us[4:7], p_eu[4:7]]
PHI = np.exp(-KAPPA * DELTA)
KSUM = KAPPA[:, None] + KAPPA[None, :]

SIGMA_US = country_cholesky(p_us)
SIGMA_EU = country_cholesky(p_eu)

MEAS_VAR = np.r_[
    np.full(14, p_us[10]**2),
    np.full(14, p_eu[10]**2)
]
R = np.diag(MEAS_VAR)

if np.any(KAPPA <= 0.) or np.any(MEAS_VAR <= 0.):
    raise ValueError("Stationary initialization requires positive kappa and measurement SD.")

# =============================================================================
# 4. SIX-FACTOR DIFFUSION AND EXACT OU TRANSITION
# =============================================================================

def joint_sigma(rho):
    """6x6 lower-triangular diffusion preserving both M1a marginal covariances."""
    rho = np.asarray(rho, dtype=float)
    if rho.shape != (3,) or not np.isfinite(rho).all():
        raise ValueError("Invalid cross-country correlation vector.")
    if np.any(np.abs(rho) >= 1.):
        raise ValueError("Cross-country correlations must be strictly inside (-1,1).")

    D = np.diag(rho)
    B = np.diag(np.sqrt(1. - rho**2))

    S = np.zeros((6, 6))
    S[:3, :3] = SIGMA_US
    S[3:, :3] = SIGMA_EU @ D
    S[3:, 3:] = SIGMA_EU @ B
    return S


def state_covariances(rho):
    S = joint_sigma(rho)
    omega = S @ S.T
    Vinf = omega / KSUM
    Q = Vinf * (-np.expm1(-KSUM * DELTA))
    return S, omega, Vinf, Q


# =============================================================================
# 5. KALMAN FILTER LOG-LIKELIHOOD
# =============================================================================

I6 = np.eye(N_STATE)

def nll(rho):
    try:
        _, _, Vinf, Q = state_covariances(rho)
        x = THETA.copy()
        V = Vinf.copy()
        ll = 0.

        for obs in Y:
            innov = obs - INTERCEPT - H @ x
            F = H @ V @ H.T + R
            chol = cho_factor(F, lower=True, check_finite=False)
            Finv_innov = cho_solve(chol, innov, check_finite=False)
            logdet = 2. * np.log(np.diag(chol[0])).sum()

            ll += 0.5 * (
                N_OBS * LOG_2PI + logdet + innov @ Finv_innov
            )

            gain = cho_solve(chol, H @ V, check_finite=False).T
            x = x + gain @ innov

            # Joseph-form filtered covariance update
            I_KH = I6 - gain @ H
            V = I_KH @ V @ I_KH.T + (gain * MEAS_VAR[None, :]) @ gain.T

            # Exact weekly prediction
            x = THETA + PHI * (x - THETA)
            V = (PHI[:, None] * V) * PHI[None, :] + Q

        return float(ll) if np.isfinite(ll) else 1e100

    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return 1e100


# =============================================================================
# 6. ZERO-CORRELATION NESTING CHECK
# =============================================================================

expected_nll = -(ll_us_saved + ll_eu_saved)

t0 = time.perf_counter()
zero_nll = nll(np.zeros(3))
single_eval_seconds = time.perf_counter() - t0

print("\n" + "=" * 75)
print("ZERO-CORRELATION VALIDATION")
print("=" * 75)
print(f"Expected joint -logL: {expected_nll:.9f}")
print(f"Calculated joint -logL: {zero_nll:.9f}")
print(f"Difference:             {zero_nll - expected_nll:+.9f}")
print(f"One likelihood evaluation: {single_eval_seconds:.3f} seconds")

# Allow for Excel-stored parameter rounding and floating-point differences.
# A larger discrepancy indicates inconsistent inputs or likelihood conventions.
NESTING_TOL = 0.05
if not np.isclose(zero_nll, expected_nll, rtol=0., atol=NESTING_TOL):
    raise RuntimeError(
        "Zero-correlation joint likelihood does not reproduce the sum "
        "of the saved M1a likelihoods. Check the input workbooks and "
        "Kalman filter conventions before optimization."
    )

# =============================================================================
# 7. THREE STARTING VALUES: OPTIMIZE CROSS-COUNTRY CORRELATIONS
# =============================================================================

print("\n" + "=" * 75)
print("THREE-START OPTIMIZATION")
print("=" * 75)

rows = []
results = []

for i, rho0 in enumerate(STARTS, start=1):
    print(f"\nStart {i}/{len(STARTS)}: {rho0}")
    start_time = time.perf_counter()

    result = minimize(
        nll,
        rho0.copy(),
        method="L-BFGS-B",
        jac="3-point",
        bounds=BOUNDS,
        options=OPTIONS
    )
    seconds = time.perf_counter() - start_time

    row = {
        "run": i,
        "success": bool(result.success),
        "message": str(result.message),
        "negative_loglik": float(result.fun),
        "loglik": -float(result.fun),
        "gain_vs_independent": zero_nll - float(result.fun),
        "iterations": int(result.nit),
        "function_evals": int(result.nfev),
        "gradient_evals": int(result.njev),
        "max_abs_gradient": float(np.max(np.abs(result.jac))),
        "seconds": seconds
    }
    row.update({
        "start_" + name: float(value)
        for name, value in zip(CROSS_NAMES, rho0)
    })
    row.update({
        name: float(value)
        for name, value in zip(CROSS_NAMES, result.x)
    })

    rows.append(row)
    results.append(result)

    print(f"Success: {result.success}")
    print(f"Message: {result.message}")
    print(f"-logL: {result.fun:.9f}")
    print(f"Gain in logL: {zero_nll - result.fun:.9f}")
    print(f"Estimated rho: {result.x}")
    print(f"Max absolute gradient: {row['max_abs_gradient']:.6g}")
    print(f"Iterations: {result.nit}; evaluations: {result.nfev}")
    print(f"Runtime: {seconds:.1f} seconds")

valid = [
    r for r in results
    if np.isfinite(r.fun) and r.fun < 1e90 and np.isfinite(r.x).all()
]
if not valid:
    raise RuntimeError("No finite optimization result.")

successful = [r for r in valid if r.success]
best = min(successful if successful else valid, key=lambda r: r.fun)
rho_best = best.x.copy()

# =============================================================================
# 8. IMPLIED STRUCTURAL FACTOR-SHOCK CORRELATIONS
# =============================================================================

S_best, OMEGA_best, VINF_best, Q_best = state_covariances(rho_best)
std = np.sqrt(np.diag(OMEGA_best))
CORR_best = OMEGA_best / np.outer(std, std)

STATE_NAMES = [
    "US_Level", "US_Slope", "US_Curvature",
    "EU_Level", "EU_Slope", "EU_Curvature"
]

pairs = [
    ("US_Level", "EU_Level", 0, 3),
    ("US_Slope", "EU_Slope", 1, 4),
    ("US_Curvature", "EU_Curvature", 2, 5),
    ("US_Level", "EU_Slope", 0, 4),
    ("US_Slope", "EU_Level", 1, 3),
    ("US_Level", "EU_Curvature", 0, 5),
    ("US_Curvature", "EU_Level", 2, 3),
    ("US_Slope", "EU_Curvature", 1, 5),
    ("US_Curvature", "EU_Slope", 2, 4)
]
implied_rows = [
    {"Factor_1": a, "Factor_2": b, "Correlation": CORR_best[i, j]}
    for a, b, i, j in pairs
]

print("\n" + "=" * 75)
print("BEST STAGE 1 RESULT")
print("=" * 75)
print(f"Success: {best.success}")
print(f"Best -logL: {best.fun:.9f}")
print(f"Independent -logL: {zero_nll:.9f}")
print(f"Improvement in logL: {zero_nll - best.fun:.9f}")

for name, value in zip(CROSS_NAMES, rho_best):
    print(f"{name}: {value:.8f}")

print("\nImplied correlations between actual factor innovations:")
for item in implied_rows[:5]:
    print(f"{item['Factor_1']:>15} / {item['Factor_2']:<15}: "
          f"{item['Correlation']:+.6f}")

print(f"\nMinimum covariance eigenvalue: {np.linalg.eigvalsh(OMEGA_best).min():.6e}")

# =============================================================================
# 9. SAVE STAGE 1 RESULTS AND STAGE 2 STARTING VECTOR
# =============================================================================

all_params = np.r_[p_us, p_eu, rho_best]

benchmark = pd.DataFrame([
    {"Model": "Independent M1a (zero cross-country rho)",
     "Log_likelihood": -zero_nll, "Parameters_total": 24},
    {"Model": "Joint M1 Stage 1 (country parameters fixed)",
     "Log_likelihood": -best.fun, "Parameters_total": 27}
])
benchmark["AIC"] = 2. * benchmark["Parameters_total"] - 2. * benchmark["Log_likelihood"]
benchmark["BIC"] = (
    np.log(T) * benchmark["Parameters_total"]
    - 2. * benchmark["Log_likelihood"]
)

validation = pd.DataFrame([
    {"Statistic": "SOFR saved log-likelihood", "Value": ll_us_saved},
    {"Statistic": "ESTR saved log-likelihood", "Value": ll_eu_saved},
    {"Statistic": "Expected independent joint negative log-likelihood",
     "Value": expected_nll},
    {"Statistic": "Calculated independent joint negative log-likelihood",
     "Value": zero_nll},
    {"Statistic": "Nesting difference", "Value": zero_nll - expected_nll},
    {"Statistic": "Best Stage 1 negative log-likelihood", "Value": best.fun},
    {"Statistic": "Improvement in log-likelihood", "Value": zero_nll - best.fun},
    {"Statistic": "Dates", "Value": T},
    {"Statistic": "Observables", "Value": N_OBS},
    {"Statistic": "Free parameters in Stage 1", "Value": 3},
    {"Statistic": "Total model parameters", "Value": 27}
])

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    pd.DataFrame(rows).to_excel(
        writer, sheet_name="Three Starts", index=False
    )
    validation.to_excel(
        writer, sheet_name="Validation", index=False
    )
    benchmark.to_excel(
        writer, sheet_name="Model Comparison", index=False
    )
    pd.DataFrame({
        "Parameter": ALL_NAMES,
        "Estimate": all_params,
        "Stage1_Status": ["Fixed"] * 24 + ["Estimated"] * 3
    }).to_excel(
        writer, sheet_name="Stage2 Starting Values", index=False
    )
    pd.DataFrame(implied_rows).to_excel(
        writer, sheet_name="Implied Cross Correlations", index=False
    )
    pd.DataFrame(
        CORR_best, index=STATE_NAMES, columns=STATE_NAMES
    ).to_excel(writer, sheet_name="Factor Correlation Matrix")
    pd.DataFrame(
        OMEGA_best, index=STATE_NAMES, columns=STATE_NAMES
    ).to_excel(writer, sheet_name="Instantaneous Covariance")
    pd.DataFrame(
        S_best, index=STATE_NAMES,
        columns=["Brownian_" + str(i) for i in range(1, 7)]
    ).to_excel(writer, sheet_name="Diffusion Sigma")

print("\n" + "=" * 75)
print("STAGE 1 COMPLETED")
print("=" * 75)
print(f"Results saved to: {OUTPUT_FILE}")
print("Stage 2 has NOT been run.")



# =============================================================================
# 10. STAGE 2: FULL JOINT ESTIMATION (27 PARAMETERS, ONE START)
# =============================================================================
# Append Sections 10-12 AFTER Section 9 of the Stage 1 script.
# The code uses the variables and functions already defined above.

STAGE2_FILE = OUTPUT_DIR / "M1_Two_Country_Stage2_Results.xlsx"
STAGE2_STEPS = [0.002, 0.001, 0.0005]
STAGE2_HESSIAN_STEP_FOR_CI = 0.001

# Transformations: log for positive parameters, Fisher z for correlations,
# identity for unrestricted physical long-run means (theta).
STAGE2_TRANSFORMS = []
for country in ("US", "EU"):
    for name in COUNTRY_NAMES:
        if name == "rho_LS":
            STAGE2_TRANSFORMS.append("fisher")
        elif name.startswith("theta_"):
            STAGE2_TRANSFORMS.append("identity")
        else:
            STAGE2_TRANSFORMS.append("log")
STAGE2_TRANSFORMS.extend(["fisher"] * 3)


def stage2_to_z(p):
    z = np.asarray(p, dtype=float).copy()
    for j, kind in enumerate(STAGE2_TRANSFORMS):
        if kind == "log":
            if z[j] <= 0.:
                raise ValueError(f"Positive parameter required: {ALL_NAMES[j]}")
            z[j] = np.log(z[j])
        elif kind == "fisher":
            if abs(z[j]) >= 1.:
                raise ValueError(f"Correlation outside (-1,1): {ALL_NAMES[j]}")
            z[j] = np.arctanh(z[j])
    return z


def stage2_from_z(z):
    p = np.asarray(z, dtype=float).copy()
    for j, kind in enumerate(STAGE2_TRANSFORMS):
        if kind == "log":
            p[j] = np.exp(np.clip(p[j], -100., 50.))
        elif kind == "fisher":
            p[j] = np.tanh(p[j])
    return p


def stage2_nll(z):
    """Six-state joint Kalman likelihood with all 27 parameters free."""
    try:
        p = stage2_from_z(z)
        if not np.isfinite(p).all():
            return 1e100
        us, eu, rho = p[:12], p[12:24], p[24:]
        if np.any(np.abs(rho) >= 1. - 1e-12):
            return 1e100
        if abs(us[11]) >= 1. - 1e-12 or abs(eu[11]) >= 1. - 1e-12:
            return 1e100

        Hu = ns_loadings(us[0])
        He = ns_loadings(eu[0])
        H2 = np.zeros((N_OBS, N_STATE))
        H2[:14, :3] = Hu
        H2[14:, 3:] = He
        c2 = np.r_[(-afns_A(us[0], us[7:10], us[11]) / TAU),
                   (-afns_A(eu[0], eu[7:10], eu[11]) / TAU)]

        kappa = np.r_[us[1:4], eu[1:4]]
        theta = np.r_[us[4:7], eu[4:7]]
        phi = np.exp(-kappa * DELTA)
        ksum = kappa[:, None] + kappa[None, :]

        # Use local country Cholesky factors; the original function
        # country_cholesky(p) does not depend on global parameters.
        Su = country_cholesky(us)
        Se = country_cholesky(eu)
        S2 = np.zeros((6, 6))
        S2[:3, :3] = Su
        S2[3:, :3] = Se @ np.diag(rho)
        S2[3:, 3:] = Se @ np.diag(np.sqrt(1. - rho**2))
        omega = S2 @ S2.T
        Vinf = omega / ksum
        Q2 = Vinf * (-np.expm1(-ksum * DELTA))

        measurement_var = np.r_[np.full(14, us[10]**2),
                                np.full(14, eu[10]**2)]
        R2 = np.diag(measurement_var)
        x = theta.copy()
        V = Vinf.copy()
        total_nll = 0.

        for obs in Y:
            innovation = obs - c2 - H2 @ x
            F = H2 @ V @ H2.T + R2
            chol = cho_factor(F, lower=True, check_finite=False)
            solved = cho_solve(chol, innovation, check_finite=False)
            logdet = 2. * np.log(np.diag(chol[0])).sum()
            total_nll += 0.5 * (N_OBS * LOG_2PI + logdet + innovation @ solved)

            gain = cho_solve(chol, H2 @ V, check_finite=False).T
            x += gain @ innovation
            I_KH = I6 - gain @ H2
            V = I_KH @ V @ I_KH.T + (gain * measurement_var[None, :]) @ gain.T
            x = theta + phi * (x - theta)
            V = (phi[:, None] * V) * phi[None, :] + Q2

        return float(total_nll) if np.isfinite(total_nll) else 1e100
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        return 1e100


stage2_start_p = np.r_[p_us, p_eu, rho_best]
stage2_start_z = stage2_to_z(stage2_start_p)
stage2_initial_nll = stage2_nll(stage2_start_z)
print("\n" + "=" * 75)
print("STAGE 2: FULL 27-PARAMETER JOINT OPTIMIZATION")
print("=" * 75)
print(f"Stage 1 optimum -logL: {best.fun:.9f}")
print(f"Stage 2 initial -logL: {stage2_initial_nll:.9f}")
if abs(stage2_initial_nll - best.fun) > 1e-5:
    raise RuntimeError("Stage 2 likelihood does not match Stage 1 at its starting values.")

stage2_t0 = time.perf_counter()
stage2_result = minimize(
    stage2_nll,
    stage2_start_z,
    method="L-BFGS-B",
    jac="3-point",
    options={"maxiter": 2000, "maxfun": 100000,
             "ftol": 1e-12, "gtol": 1e-5, "maxls": 40}
)
stage2_seconds = time.perf_counter() - stage2_t0
stage2_z = stage2_result.x.copy()
stage2_p = stage2_from_z(stage2_z)
stage2_gradient = np.asarray(stage2_result.jac, dtype=float)

print(f"Success: {stage2_result.success}")
print(f"Message: {stage2_result.message}")
print(f"-logL: {stage2_result.fun:.9f}")
print(f"Gain versus Stage 1: {best.fun - stage2_result.fun:.9f}")
print(f"Gain versus independent M1a: {zero_nll - stage2_result.fun:.9f}")
print(f"Iterations: {stage2_result.nit}")
print(f"Function evaluations: {stage2_result.nfev}")
print(f"Max absolute transformed gradient: {np.max(np.abs(stage2_gradient)):.6g}")
print(f"Runtime: {stage2_seconds / 60.:.2f} minutes")

estimates = pd.DataFrame({
    "parameter": ALL_NAMES,
    "starting_value": stage2_start_p,
    "estimate": stage2_p,
    "change": stage2_p - stage2_start_p,
    "transformation": STAGE2_TRANSFORMS,
    "transformed_gradient": stage2_gradient
})
print("\nParameter estimates:")
print(estimates.to_string(index=False, float_format=lambda v: f"{v:.9g}"))

stage2_summary = pd.DataFrame([
    {"statistic": "success", "value": bool(stage2_result.success)},
    {"statistic": "message", "value": str(stage2_result.message)},
    {"statistic": "log_likelihood", "value": -float(stage2_result.fun)},
    {"statistic": "negative_log_likelihood", "value": float(stage2_result.fun)},
    {"statistic": "gain_vs_stage1", "value": float(best.fun - stage2_result.fun)},
    {"statistic": "gain_vs_independent", "value": float(zero_nll - stage2_result.fun)},
    {"statistic": "iterations", "value": int(stage2_result.nit)},
    {"statistic": "function_evaluations", "value": int(stage2_result.nfev)},
    {"statistic": "max_absolute_transformed_gradient",
     "value": float(np.max(np.abs(stage2_gradient)))},
    {"statistic": "runtime_seconds", "value": stage2_seconds},
    {"statistic": "AIC", "value": 2 * 27 + 2 * stage2_result.fun},
    {"statistic": "BIC", "value": np.log(T) * 27 + 2 * stage2_result.fun}
])

# Save the optimum BEFORE starting the more expensive Hessian calculations.
with pd.ExcelWriter(STAGE2_FILE, engine="openpyxl") as writer:
    stage2_summary.to_excel(writer, sheet_name="Optimization", index=False)
    estimates.to_excel(writer, sheet_name="Parameters", index=False)
print(f"\nOptimization saved: {STAGE2_FILE}")

# =============================================================================
# 11. NUMERICAL HESSIAN AND CONFIDENCE INTERVALS AT THE FULL OPTIMUM
# =============================================================================
# Central differences of the full 27-dimensional negative log-likelihood.
# The Hessian is computed in transformed coordinates. Standard errors are
# mapped to the original scale by the delta method; confidence interval
# endpoints are mapped back with exp/tanh where appropriate.


def stage2_hessian(fun, z, step):
    n = len(z)
    eye = np.eye(n)
    f0 = fun(z)
    hess = np.empty((n, n), dtype=float)
    for i in range(n):
        ei = step * eye[i]
        hess[i, i] = (fun(z + ei) - 2. * f0 + fun(z - ei)) / step**2
        for j in range(i + 1, n):
            ej = step * eye[j]
            hess_ij = (
                fun(z + ei + ej) - fun(z + ei - ej)
                - fun(z - ei + ej) + fun(z - ei - ej)
            ) / (4. * step**2)
            hess[i, j] = hess_ij
            hess[j, i] = hess_ij
    return (hess + hess.T) / 2.


def stage2_ci_table(z, covariance_z, step):
    se_z = np.sqrt(np.diag(covariance_z))
    p = stage2_from_z(z)
    rows_ci = []
    for j, (name, kind) in enumerate(zip(ALL_NAMES, STAGE2_TRANSFORMS)):
        lo_z = z[j] - 1.96 * se_z[j]
        hi_z = z[j] + 1.96 * se_z[j]
        if kind == "log":
            se_original = p[j] * se_z[j]
            lo, hi = np.exp(lo_z), np.exp(hi_z)
        elif kind == "fisher":
            se_original = (1. - p[j]**2) * se_z[j]
            lo, hi = np.tanh(lo_z), np.tanh(hi_z)
        else:
            se_original = se_z[j]
            lo, hi = lo_z, hi_z
        rows_ci.append({
            "step": step, "parameter": name, "estimate": p[j],
            "standard_error": se_original,
            "ci_lower_95": lo, "ci_upper_95": hi,
            "transformed_standard_error": se_z[j],
            "transformation": kind
        })
    return pd.DataFrame(rows_ci)


hessian_checks = []
ci_tables = []
hessian_matrices = {}

if not stage2_result.success:
    print("\nWARNING: Optimizer did not report convergence; Hessian intervals may be unreliable.")

for step in STAGE2_STEPS:
    print(f"\nCalculating full 27x27 Hessian: step={step} ...", flush=True)
    ht0 = time.perf_counter()
    HESS = stage2_hessian(stage2_nll, stage2_z, step)
    eig = np.linalg.eigvalsh(HESS)
    is_pd = bool(np.isfinite(eig).all() and np.min(eig) > 0.)
    condition = float(np.linalg.cond(HESS)) if np.isfinite(HESS).all() else np.inf
    hessian_checks.append({
        "step": step,
        "positive_definite": is_pd,
        "minimum_eigenvalue": float(eig.min()),
        "maximum_eigenvalue": float(eig.max()),
        "condition_number": condition,
        "seconds": time.perf_counter() - ht0
    })
    hessian_matrices[step] = HESS
    print(f"Positive definite: {is_pd}; condition number: {condition:.6g}")

    if is_pd:
        covariance_z = np.linalg.inv(HESS)
        ci_tables.append(stage2_ci_table(stage2_z, covariance_z, step))
    else:
        print("WARNING: Hessian is not positive definite; no standard errors for this step.")

checks_df = pd.DataFrame(hessian_checks)
ci_df = (pd.concat(ci_tables, ignore_index=True)
         if ci_tables else pd.DataFrame())

if not ci_df.empty:
    selected = ci_df.loc[np.isclose(ci_df["step"], STAGE2_HESSIAN_STEP_FOR_CI)]
    if not selected.empty:
        print("\nStandard errors and 95% confidence intervals (step=0.001):")
        print(selected[["parameter", "estimate", "standard_error",
                        "ci_lower_95", "ci_upper_95"]].to_string(index=False))

# =============================================================================
# 12. SAVE FULL STAGE 2 RESULTS
# =============================================================================

with pd.ExcelWriter(STAGE2_FILE, engine="openpyxl") as writer:
    stage2_summary.to_excel(writer, sheet_name="Optimization", index=False)
    estimates.to_excel(writer, sheet_name="Parameters", index=False)
    checks_df.to_excel(writer, sheet_name="Hessian Checks", index=False)
    if not ci_df.empty:
        ci_df.to_excel(writer, sheet_name="Standard Errors", index=False)
    for step, hess in hessian_matrices.items():
        sheet = "Hessian " + str(step)
        pd.DataFrame(hess, index=ALL_NAMES, columns=ALL_NAMES).to_excel(
            writer, sheet_name=sheet
        )

print("\n" + "=" * 75)
print("STAGE 2 COMPLETED - FULL JOINT ESTIMATION AND UNCERTAINTY")
print("=" * 75)
print(f"Results saved to: {STAGE2_FILE}")



# =============================================================================
# 13. JOINT M1 DIAGNOSTICS (APPEND AFTER STAGE 2, SECTION 12)
# =============================================================================
# No re-estimation or Hessian calculations in this section.
# Run this section in the same Spyder session after Sections 1-12, or run the
# entire combined script. Results are saved beside the combined script.

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import chi2

# ============================================================
# DIAGNOSTICS OUTPUT PATHS
# ============================================================

DIAG_OUTPUT_DIR = PROJECT_ROOT / 'results' / 'Two Country Estimation' / 'M1 Two Country'

DIAG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DIAG_FILE = DIAG_OUTPUT_DIR / "M1_Two_Country_Diagnostics.xlsx"

# Reconstruct every model matrix from the FINAL 27 Stage 2 estimates.
# Do not use H, INTERCEPT, THETA, etc. from Stage 1: those are fixed at M1a.
_dp = np.asarray(stage2_p, dtype=float)
if _dp.shape != (27,) or not np.all(np.isfinite(_dp)):
    raise ValueError("Stage 2 final 27-parameter vector is missing or invalid")
_du, _de, _drho = _dp[:12], _dp[12:24], _dp[24:27]
_dH = np.zeros((28, 6))
_dH[:14, :3] = ns_loadings(_du[0])
_dH[14:, 3:] = ns_loadings(_de[0])
_dc = np.r_[ -afns_A(_du[0], _du[7:10], _du[11]) / TAU,
               -afns_A(_de[0], _de[7:10], _de[11]) / TAU ]
_dk = np.r_[_du[1:4], _de[1:4]]
_dtheta = np.r_[_du[4:7], _de[4:7]]
_dphi = np.exp(-_dk * DELTA)
_dksum = _dk[:, None] + _dk[None, :]
_dSu = country_cholesky(_du)
_dSe = country_cholesky(_de)
_dSigma = np.zeros((6, 6))
_dSigma[:3, :3] = _dSu
_dSigma[3:, :3] = _dSe @ np.diag(_drho)
_dSigma[3:, 3:] = _dSe @ np.diag(np.sqrt(1. - _drho**2))
_domega = _dSigma @ _dSigma.T
_dVinf = _domega / _dksum
_dQ = _dVinf * (-np.expm1(-_dksum * DELTA))
_dmeasvar = np.r_[np.full(14, _du[10]**2), np.full(14, _de[10]**2)]
_dR = np.diag(_dmeasvar)
_dI = np.eye(6)

# Kalman filter with stationary initialization, matching Stage 2 likelihood.
_dx = _dtheta.copy()
_dV = _dVinf.copy()
_dstates = np.empty((T, 6))
_dinnov = np.empty((T, 28))
_dpredicted_y = np.empty((T, 28))
_dfiltered_y = np.empty((T, 28))
_dinnov_var = np.empty((T, 28))
_dnll = 0.

for _t, _obs in enumerate(Y):
    _dyp = _dc + _dH @ _dx
    _dv = _obs - _dyp
    _dF = _dH @ _dV @ _dH.T + _dR
    _dchol = cho_factor(_dF, lower=True, check_finite=False)
    _dsol = cho_solve(_dchol, _dv, check_finite=False)
    _dnll += 0.5 * (28 * LOG_2PI
                    + 2. * np.log(np.diag(_dchol[0])).sum()
                    + _dv @ _dsol)
    _dG = cho_solve(_dchol, _dH @ _dV, check_finite=False).T
    _dx = _dx + _dG @ _dv
    _dIKH = _dI - _dG @ _dH
    _dV = (_dIKH @ _dV @ _dIKH.T
           + (_dG * _dmeasvar[None, :]) @ _dG.T)
    _dV = 0.5 * (_dV + _dV.T)

    _dstates[_t] = _dx
    _dinnov[_t] = _dv
    _dpredicted_y[_t] = _dyp
    _dfiltered_y[_t] = _dc + _dH @ _dx
    _dinnov_var[_t] = np.diag(_dF)

    _dx = _dtheta + _dphi * (_dx - _dtheta)
    _dV = (_dphi[:, None] * _dV) * _dphi[None, :] + _dQ

# Essential check: diagnostics must use EXACTLY the Stage 2 likelihood model.
_dll = -float(_dnll)
_dreference_ll = -float(stage2_result.fun)
if abs(_dll - _dreference_ll) > 1e-5:
    raise RuntimeError(
        f"Diagnostic filter logL {_dll:.9f} differs from Stage 2 "
        f"{_dreference_ll:.9f}. Do not trust diagnostics."
    )

# Observed - fitted, in basis points; same sign convention as M1a.
_derr_bp = 10000. * (Y - _dfiltered_y)
_dpred_err_bp = 10000. * _dinnov
_dz = _dinnov / np.sqrt(_dinnov_var)
_dlag = min(10, T - 1)
_dlabels = list(LABELS)
_ddates = pd.to_datetime(data["Date"]).reset_index(drop=True)


def _diag_acf1(series):
    z = np.asarray(series, dtype=float)
    z = z - z.mean()
    den = np.dot(z, z)
    return float(np.dot(z[1:], z[:-1]) / den) if den > 0 else np.nan


def _diag_lb_pvalue(series, lag=10):
    """Ljung-Box test, with no degrees-of-freedom adjustment, as in M1a."""
    z = np.asarray(series, dtype=float)
    z = z - z.mean()
    n = len(z)
    den = np.dot(z, z)
    if den <= 0 or n <= lag:
        return np.nan
    r = np.array([np.dot(z[k:], z[:-k]) / den
                  for k in range(1, lag + 1)])
    q = n * (n + 2.) * np.sum(r**2 / (n - np.arange(1, lag + 1)))
    return float(chi2.sf(q, lag))


def _diag_timeseries(arr, colnames):
    out = pd.DataFrame(arr, columns=colnames)
    out.insert(0, "Date", _ddates.to_numpy())
    return out


def _diag_market_sheets(first, market_name):
    inds = slice(first, first + 14)
    err = _derr_bp[:, inds]
    pred_err = _dpred_err_bp[:, inds]
    innovation = _dinnov[:, inds]
    rmse = np.sqrt(np.mean(err**2, axis=0))
    mae = np.mean(np.abs(err), axis=0)
    mean_err = np.mean(err, axis=0)
    max_err = np.max(np.abs(err), axis=0)
    pred_rmse = np.sqrt(np.mean(pred_err**2, axis=0))

    summary = pd.DataFrame([
        ("Observations", T),
        ("Maturities", 14),
        ("Estimated parameters (joint model)", 27),
        ("Log-likelihood (joint model)", _dll),
        ("AIC (joint model)", 2 * 27 - 2 * _dll),
        ("BIC (joint model)", np.log(T) * 27 - 2 * _dll),
        ("Filtered RMSE (bp)", float(np.sqrt(np.mean(err**2)))),
        ("Filtered MAE (bp)", float(np.mean(np.abs(err)))),
        ("Filtered mean error (bp)", float(np.mean(err))),
        ("Filtered maximum absolute error (bp)", float(np.max(np.abs(err)))),
        ("One-step-ahead RMSE (bp)", float(np.sqrt(np.mean(pred_err**2)))),
    ], columns=["Statistic", "Value"])
    bymat = pd.DataFrame({
        "Maturity": _dlabels,
        "RMSE_filtered_bp": rmse,
        "MAE_filtered_bp": mae,
        "Mean_error_filtered_bp": mean_err,
        "Max_abs_error_filtered_bp": max_err,
        "RMSE_prediction_bp": pred_rmse,
        # Match original M1a workbook: ACF/LB on RAW innovations.
        "Innovation_ACF1": [_diag_acf1(innovation[:, j]) for j in range(14)],
        "Ljung_Box_pvalue_lag10": [
            _diag_lb_pvalue(innovation[:, j], _dlag) for j in range(14)
        ],
    })
    return {
        market_name + " Summary": summary,
        market_name + " By Maturity": bymat,
        market_name + " Observed": _diag_timeseries(Y[:, inds], _dlabels),
        market_name + " Fitted": _diag_timeseries(_dfiltered_y[:, inds], _dlabels),
        market_name + " Errors bp": _diag_timeseries(err, _dlabels),
        market_name + " Innovations bp": _diag_timeseries(
            10000. * innovation, _dlabels
        ),
    }


_dsheet = {}
_dsheet.update(_diag_market_sheets(0, "US"))
_dsheet.update(_diag_market_sheets(14, "EU"))
_dsheet["Filtered Factors"] = _diag_timeseries(
    _dstates,
    ["US_Level", "US_Slope", "US_Curvature",
     "EU_Level", "EU_Slope", "EU_Curvature"]
)
_dsheet["Joint Summary"] = pd.DataFrame([
    ("Observations", T),
    ("Observables", 28),
    ("States", 6),
    ("Estimated parameters", 27),
    ("Log-likelihood", _dll),
    ("AIC", 2 * 27 - 2 * _dll),
    ("BIC", np.log(T) * 27 - 2 * _dll),
    ("Stage 2 likelihood check (abs difference)", abs(_dll - _dreference_ll)),
], columns=["Statistic", "Value"])

# Export one workbook; market-specific RMSEs are NEVER pooled.
with pd.ExcelWriter(DIAG_FILE, engine="openpyxl",
                    datetime_format="yyyy-mm-dd") as writer:
    for sheet_name, frame in _dsheet.items():
        frame.to_excel(writer, sheet_name=sheet_name, index=False)

print("\n" + "=" * 75)
print("JOINT M1 DIAGNOSTICS COMPLETE")
print("=" * 75)
print(f"Stage 2 log-likelihood reproduced: {_dll:.9f}")
for name in ("US", "EU"):
    frame = _dsheet[name + " Summary"]
    stats = dict(zip(frame["Statistic"], frame["Value"]))
    print(f"{name}: filtered RMSE = {stats['Filtered RMSE (bp)']:.4f} bp; "
          f"one-step RMSE = {stats['One-step-ahead RMSE (bp)']:.4f} bp")
    print(_dsheet[name + " By Maturity"].round(4).to_string(index=False))
print(f"Excel saved: {DIAG_FILE}")


# =============================================================================
# 14. ONE-STEP-AHEAD RMSE: INITIALIZATION / BURN-IN CHECK
# =============================================================================
# Uses the prediction errors already calculated in Section 13.
# No re-estimation or Kalman filter rerun.
# Adds two sheets to the existing diagnostics Excel workbook.

import numpy as np
import pandas as pd

BURN_IN_PERIODS = [0, 1, 20]

burnin_summary = []
burnin_maturity = []

for country, start_col in [("US", 0), ("EU", 14)]:

    # Country-specific prediction errors in basis points
    errors = _dpred_err_bp[:, start_col:start_col + 14]

    for burn_in in BURN_IN_PERIODS:

        errors_adj = errors[burn_in:, :]

        # Overall country RMSE
        overall_rmse = np.sqrt(np.mean(errors_adj**2))

        burnin_summary.append({
            "Country": country,
            "Excluded_observations": burn_in,
            "Observations_used": len(errors_adj),
            "RMSE_prediction_bp": overall_rmse
        })

        # RMSE for each maturity
        rmse_by_maturity = np.sqrt(
            np.mean(errors_adj**2, axis=0)
        )

        for maturity, rmse in zip(LABELS, rmse_by_maturity):

            burnin_maturity.append({
                "Country": country,
                "Maturity": maturity,
                "Excluded_observations": burn_in,
                "RMSE_prediction_bp": rmse
            })


burnin_summary_df = pd.DataFrame(burnin_summary)
burnin_maturity_df = pd.DataFrame(burnin_maturity)

# Put maturity results into a convenient comparison format
burnin_maturity_wide = burnin_maturity_df.pivot(
    index=["Country", "Maturity"],
    columns="Excluded_observations",
    values="RMSE_prediction_bp"
).reset_index()

burnin_maturity_wide.columns = [
    "Country",
    "Maturity",
    "RMSE_all_bp",
    "RMSE_excl_1_bp",
    "RMSE_excl_20_bp"
]

burnin_maturity_wide["Change_excl_1_bp"] = (
    burnin_maturity_wide["RMSE_excl_1_bp"]
    - burnin_maturity_wide["RMSE_all_bp"]
)

burnin_maturity_wide["Change_excl_20_bp"] = (
    burnin_maturity_wide["RMSE_excl_20_bp"]
    - burnin_maturity_wide["RMSE_all_bp"]
)

# Preserve original maturity order
burnin_maturity_wide["Maturity"] = pd.Categorical(
    burnin_maturity_wide["Maturity"],
    categories=LABELS,
    ordered=True
)

burnin_maturity_wide = burnin_maturity_wide.sort_values(
    ["Country", "Maturity"]
)

# Add sheets to EXISTING Excel file
# No existing sheets are modified.

with pd.ExcelWriter(
    DIAG_FILE,
    engine="openpyxl",
    mode="a",
    if_sheet_exists="replace"
) as writer:

    burnin_summary_df.to_excel(
        writer,
        sheet_name="RMSE Burn-in Summary",
        index=False
    )

    burnin_maturity_wide.to_excel(
        writer,
        sheet_name="RMSE Burn-in By Maturity",
        index=False
    )


print("\n" + "=" * 75)
print("ONE-STEP-AHEAD RMSE: BURN-IN COMPARISON")
print("=" * 75)

print("\nOverall RMSE:")
print(
    burnin_summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nRMSE by maturity:")
print(
    burnin_maturity_wide.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print(f"\nUpdated Excel file: {DIAG_FILE}")
