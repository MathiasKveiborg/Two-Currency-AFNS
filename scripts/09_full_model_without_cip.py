"""
FULL* MODEL: US SOFR / EU ESTR / LOG FX, imposing covered interest parity.
7 states, 43 observations, 31 estimated parameters.

Stage 1: freeze the 27 M1 Two Country parameters and estimate 4 FX parameters.
Stage 2: re-estimate all 31 parameters, starting from Stage 1.
Same data, rate model, physical FX dynamics, measurement error structure,
parameter transformations and optimization settings as Full model 3.

The forward measurement equation imposes log F = log S + tau*(y_US-y_EU).
There are no basis states, basis parameters or FX basis convexity adjustment.
The spot measurement SD remains fixed at 1e-6.

Output: parameter estimates, optimizer status, and overall/maturity RMSEs.
No Hessian, standard errors, ACFs, plots or daily data exports.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

# =============================================================================
# 1. SETTINGS AND INPUT PATHS
# =============================================================================
ROOT = PROJECT_ROOT
M1_FILE = PROJECT_ROOT / 'results' / 'Two Country Estimation' / 'M1 Two Country' / 'M1_Two_Country_Stage2_Results.xlsx'
SOFR_FILE = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1a' / 'US SOFR' / 'SOFR_M1a_Model_Diagnostics.xlsx'
ESTR_FILE = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1a' / 'EU ESTR' / 'ESTR_M1a_Model_Diagnostics.xlsx'
BLOOMBERG_FILE = PROJECT_ROOT / 'data' / '260922 Bloomberg data.xlsx'

SCRIPT_DIR = PROJECT_ROOT / 'results' / 'Full model 3' / 'Without CIP'

OUTPUT_DIR = SCRIPT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SPOT_MEAS_SD = 1e-6  # Fixed measurement SD for observed log spot
RESULTS_FILE = OUTPUT_DIR / "Full_Model_Without_CIP_Results.xlsx"

MATURITY_YEARS = {
    "1M": 1/12, "3M": 1/4, "6M": 1/2, "9M": 3/4,
    "1Y": 1., "2Y": 2., "3Y": 3., "4Y": 4., "5Y": 5.,
    "6Y": 6., "7Y": 7., "8Y": 8., "9Y": 9., "10Y": 10.
}
LABELS = list(MATURITY_YEARS)
TAU = np.array(list(MATURITY_YEARS.values()), dtype=float)
DELTA = 1. / 52.
LOG2PI = np.log(2. * np.pi)
SAMPLE_START = pd.Timestamp("2010-01-01")
SAMPLE_END = pd.Timestamp("2025-12-26")
N_STATE, N_OBS = 7, 43

COUNTRY_NAMES = [
    "lambda", "kappa_L", "kappa_S", "kappa_C",
    "theta_L", "theta_S", "theta_C",
    "sigma_L", "sigma_S", "sigma_C", "measurement_sd", "rho_LS"
]
CROSS_NAMES = ["rho_L_US_EU", "rho_S_US_EU", "rho_C_US_EU"]
RATE_NAMES = (
    ["US_" + s for s in COUNTRY_NAMES] +
    ["EU_" + s for s in COUNTRY_NAMES] + CROSS_NAMES
)
FX_NAMES = ["FX_kappa_P", "FX_theta_P", "FX_sigma",
            "FX_forward_annualized_measurement_sd"]
ALL_NAMES = RATE_NAMES + FX_NAMES
assert len(ALL_NAMES) == 31
STATE_NAMES = [
    "US_L", "US_S", "US_C", "EU_L", "EU_S", "EU_C",
    "Log_Spot"
]
OBS_NAMES = (
    ["US_" + m for m in LABELS] +
    ["EU_" + m for m in LABELS] +
    ["F_" + m for m in LABELS] + ["Log_Spot"]
)
assert len(OBS_NAMES) == N_OBS

OPTIONS_STAGE1 = dict(maxiter=700, maxfun=25000, ftol=1e-12,
                      gtol=1e-5, maxls=40)
OPTIONS_STAGE2 = dict(maxiter=2000, maxfun=100000, ftol=1e-12,
                      gtol=1e-5, maxls=40)
PENALTY = 1e100

# Parameter coordinates: log for positive, Fisher for correlations, identity
# for unrestricted means. Rescale small parameters for numerical optimization.
TRANSFORMS = []
SCALES = []
for market in ("US", "EU"):
    for name in COUNTRY_NAMES:
        if name == "rho_LS":
            TRANSFORMS.append("fisher")
            SCALES.append(1.)
        elif name.startswith("theta_"):
            TRANSFORMS.append("identity")
            SCALES.append(.01)
        else:
            TRANSFORMS.append("log")
            SCALES.append(.001 if name.startswith("sigma_") or
                          name == "measurement_sd" else 1.)
TRANSFORMS.extend(["fisher"] * 3)
SCALES.extend([1.] * 3)
TRANSFORMS.extend(["log", "identity", "log", "log"])
SCALES.extend([1., 1., .01, .001])
SCALES = np.asarray(SCALES, dtype=float)

# =============================================================================
# 2. LOAD SAVED PARAMETERS BY NAME
# =============================================================================
def read_named_parameters(file, sheet, expected_names):
    if not file.is_file():
        raise FileNotFoundError(f"Required input not found: {file}")
    df = pd.read_excel(file, sheet_name=sheet)
    df.columns = df.columns.astype(str).str.strip()
    name_col = next((x for x in ("parameter", "Parameter")
                     if x in df.columns), None)
    val_col = next((x for x in ("estimate", "Estimate")
                    if x in df.columns), None)
    if name_col is None or val_col is None:
        raise ValueError(f"{file.name}/{sheet}: missing parameter/estimate columns.")
    names = df[name_col].astype(str).str.strip()
    if names.duplicated().any():
        raise ValueError(f"Duplicate parameter names in {file.name}/{sheet}")
    values = pd.Series(pd.to_numeric(df[val_col], errors="raise").to_numpy(),
                       index=names)
    missing = [s for s in expected_names if s not in values.index]
    if missing:
        raise ValueError(f"{file.name}/{sheet}: missing parameters {missing}")
    p = values.reindex(expected_names).to_numpy(dtype=float)
    if not np.isfinite(p).all():
        raise ValueError(f"Non-finite parameter in {file.name}/{sheet}")
    return p

rate_start = read_named_parameters(M1_FILE, "Parameters", RATE_NAMES)
print("Loaded 27 final M1 Two Country parameters.")

# =============================================================================
# 3. LOAD AND ALIGN MARKET DATA (MATCH FULL MODEL EXACTLY)
# =============================================================================
def load_bloomberg(sheet, columns):
    if not BLOOMBERG_FILE.is_file():
        raise FileNotFoundError(BLOOMBERG_FILE)
    df = pd.read_excel(BLOOMBERG_FILE, sheet_name=sheet)
    df.columns = df.columns.astype(str).str.strip()
    missing = [c for c in ["Date", *columns] if c not in df.columns]
    if missing:
        raise ValueError(f"{sheet}: missing {missing}")
    df = df[["Date", *columns]].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    if df["Date"].duplicated().any():
        raise ValueError(f"{sheet}: duplicate dates")
    for c in columns:
        df[c] = pd.to_numeric(df[c], errors="raise")
    return df.loc[df.Date.between(SAMPLE_START, SAMPLE_END)].sort_values(
        "Date").reset_index(drop=True)

us_swap = load_bloomberg("SOFR OIS", LABELS)
eu_swap = load_bloomberg("ESTR OIS", LABELS)
fx_raw = load_bloomberg("FX data", ["Spot", *LABELS])
common_dates = set(us_swap.Date) & set(eu_swap.Date) & set(fx_raw.Date)
if not common_dates:
    raise ValueError("No overlapping dates in Bloomberg workbook.")

def align(df):
    return df.loc[df.Date.isin(common_dates)].sort_values(
        "Date").reset_index(drop=True)

us_swap, eu_swap, fx_raw = [align(x) for x in (us_swap, eu_swap, fx_raw)]
dates = pd.DatetimeIndex(us_swap.Date)
if not (dates.equals(pd.DatetimeIndex(eu_swap.Date)) and
        dates.equals(pd.DatetimeIndex(fx_raw.Date))):
    raise ValueError("Bloomberg dates not aligned.")
if not dates.to_series().diff().dropna().eq(pd.Timedelta(days=7)).all():
    raise ValueError("Non-consecutive weekly Bloomberg observations.")
T = len(dates)
if T != 835:
    print(f"WARNING: expected 835 dates, found {T}.")

# The source Bloomberg OIS columns are swap rates in percent.
us_rates = us_swap.copy()
eu_rates = eu_swap.copy()
us_rates[LABELS] /= 100.
eu_rates[LABELS] /= 100.

def bootstrap_yields(rates):
    z = pd.DataFrame({"Date": rates.Date.copy()})
    for mat in LABELS[:5]:
        z[mat] = 1. / (1. + MATURITY_YEARS[mat] * rates[mat])
    for n in range(2, 11):
        mat = f"{n}Y"
        z[mat] = (1. - rates[mat] *
                  sum(z[f"{j}Y"] for j in range(1, n))) / (1. + rates[mat])
    if not (z[LABELS].to_numpy() > 0).all():
        raise ValueError("Nonpositive bootstrapped discount factor.")
    y = z.copy()
    for mat, tau in MATURITY_YEARS.items():
        y[mat] = -np.log(z[mat]) / tau
    return y

us_yields = bootstrap_yields(us_rates)
eu_yields = bootstrap_yields(eu_rates)

# FX data: Spot is outright; forward columns are forward points / 10000.
fx_clean = fx_raw.copy()
fx_clean[LABELS] = fx_raw[LABELS].div(10000.).add(fx_raw.Spot, axis=0)

def correct_forward(date, target, lower, upper):
    date = pd.Timestamp(date)
    idx = fx_clean.index[fx_clean.Date.eq(date)]
    if len(idx) != 1:
        raise ValueError(f"FX correction date missing/nonunique: {date}")
    i = int(idx[0])
    if i == 0:
        raise ValueError("Correction requires previous observation.")
    a, b, c = (MATURITY_YEARS[x] for x in (lower, target, upper))
    wl, wu = (c-b)/(c-a), (b-a)/(c-a)
    change = (wl*np.log(fx_clean.at[i, lower]/fx_clean.at[i-1, lower]) +
              wu*np.log(fx_clean.at[i, upper]/fx_clean.at[i-1, upper]))
    old = float(fx_clean.at[i, target])
    new = float(fx_clean.at[i-1, target] * np.exp(change))
    fx_clean.at[i, target] = new
    return dict(Date=date, Maturity=target,
                Original_forward=old, Corrected_forward=new)

corrections = pd.DataFrame([
    correct_forward("2010-01-08", "6Y", "5Y", "7Y"),
    correct_forward("2010-08-06", "8Y", "7Y", "9Y"),
    correct_forward("2010-04-02", "8Y", "7Y", "9Y")
])
if not (fx_clean[["Spot", *LABELS]].to_numpy() > 0).all():
    raise ValueError("Nonpositive FX spot or outright forward.")

log_spot = np.log(fx_clean.Spot.to_numpy(dtype=float))
log_forward = np.log(fx_clean[LABELS].to_numpy(dtype=float))
log_forward_ann = log_forward / TAU[None, :]
Y = np.column_stack([
    us_yields[LABELS].to_numpy(dtype=float),
    eu_yields[LABELS].to_numpy(dtype=float),
    log_forward,
    log_spot
])
if Y.shape != (T, N_OBS) or not np.isfinite(Y).all():
    raise ValueError("Invalid joint observation matrix.")

# Validate Bloomberg yields against those used to estimate M1a.
def validate_m1a_observations(file, reference, market):
    if not file.is_file():
        raise FileNotFoundError(file)
    df = pd.read_excel(file, sheet_name="Observed_Yields")
    df.columns = df.columns.astype(str).str.strip()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.loc[df.Date.isin(dates)].sort_values("Date").reset_index(drop=True)
    if not pd.DatetimeIndex(df.Date).equals(dates):
        raise ValueError(f"{market}: M1a observation dates differ from Bloomberg.")
    err = np.max(np.abs(df[LABELS].to_numpy(dtype=float) -
                        reference[LABELS].to_numpy(dtype=float)))
    print(f"{market}: max Bloomberg vs M1a yield discrepancy = {err:.3e}")
    if err > 1e-8:
        raise ValueError(f"{market}: yield construction differs from M1a.")

validate_m1a_observations(SOFR_FILE, us_yields, "SOFR")
validate_m1a_observations(ESTR_FILE, eu_yields, "ESTR")
print(f"Sample: {dates[0].date()} to {dates[-1].date()}, "
      f"{T} dates, {N_OBS} observables, {N_STATE} states.")

# =============================================================================
# 4. AFNS / NS MEASUREMENT LOADINGS (MATCH M1 TWO COUNTRY)
# =============================================================================
def ns_loadings(lam):
    z = lam * TAU
    slope = -np.expm1(-z) / z
    curvature = slope - np.exp(-z)
    return np.column_stack([np.ones_like(TAU), slope, curvature])

def afns_A(lam, sigma, rho_ls):
    e1 = np.exp(-lam * TAU)
    e2 = np.exp(-2. * lam * TAU)
    I_L = TAU**3 / 3.
    I_S = (TAU - 2. * (1. - e1) / lam +
           (1. - e2) / (2. * lam)) / lam**2
    I_C = (
        4. * lam * TAU - 11.
        + (8. * lam * TAU + 16.) * e1
        - (2. * lam**2 * TAU**2 + 6. * lam * TAU + 5.) * e2
    ) / (4. * lam**3)
    I_LS = (TAU**2 / (2. * lam)
            - (1. - (1. + lam * TAU) * e1) / lam**3)
    return (0.5 * (sigma[0]**2 * I_L +
                   sigma[1]**2 * I_S +
                   sigma[2]**2 * I_C)
            + rho_ls * sigma[0] * sigma[1] * I_LS)

def country_cholesky(p):
    sigma = p[7:10]
    rho = p[11]
    if abs(rho) >= 1.:
        raise ValueError("Invalid within-country correlation.")
    return np.array([
        [sigma[0], 0., 0.],
        [rho * sigma[1], sigma[1] * np.sqrt(1. - rho**2), 0.],
        [0., 0., sigma[2]]
    ])

def build_system(p):
    us, eu, cross = p[:12], p[12:24], p[24:27]
    fx = p[27:31]
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite parameters.")
    if (np.any(np.abs(cross) >= 1.-1e-10) or
        abs(us[11]) >= 1.-1e-10 or abs(eu[11]) >= 1.-1e-10):
        raise ValueError("Correlation boundary.")
    kappa = np.r_[us[1:4], eu[1:4], fx[0]]
    theta = np.r_[us[4:7], eu[4:7], fx[1]]
    if (np.any(kappa <= 1e-8) or np.any(kappa > 100.) or
        any(x <= 1e-9 for x in
            [us[0], eu[0], fx[2], fx[3]]) or
        np.any(np.r_[us[7:11], eu[7:11]] <= 1e-9)):
        raise ValueError("Invalid positive parameters.")
    if max(us[0], eu[0]) > 100.:
        raise ValueError("Decay parameter too large.")

    Hu, He = [ns_loadings(x) for x in (us[0], eu[0])]
    au = -afns_A(us[0], us[7:10], us[11]) / TAU
    ae = -afns_A(eu[0], eu[7:10], eu[11]) / TAU
    H = np.zeros((N_OBS, N_STATE))
    c = np.zeros(N_OBS)
    H[:14, :3] = Hu
    H[14:28, 3:6] = He
    c[:14] = au
    c[14:28] = ae
    # Raw log forward under CIP = s + tau * (y_US - y_EU)
    H[28:42, :3] = TAU[:, None] * Hu
    H[28:42, 3:6] = -TAU[:, None] * He
    H[28:42, 6] = 1.
    c[28:42] = TAU * (au - ae)
    H[42, 6] = 1.

    Su = country_cholesky(us)
    Se = country_cholesky(eu)
    Sigma = np.zeros((N_STATE, N_STATE))
    Sigma[:3, :3] = Su
    Sigma[3:6, :3] = Se @ np.diag(cross)
    Sigma[3:6, 3:6] = Se @ np.diag(np.sqrt(1. - cross**2))
    Sigma[6, 6] = fx[2]
    omega = Sigma @ Sigma.T

    ksum = kappa[:, None] + kappa[None, :]
    Vinf = omega / ksum
    phi = np.exp(-kappa * DELTA)
    Q = Vinf * (-np.expm1(-ksum * DELTA))
    meas_var = np.r_[
        np.full(14, us[10]**2),
        np.full(14, eu[10]**2),
        (TAU * fx[3])**2,
        SPOT_MEAS_SD**2
    ]
    return dict(H=H, c=c, theta=theta, phi=phi, Q=Q, Vinf=Vinf,
                meas_var=meas_var)

# =============================================================================
# 5. PARAMETER TRANSFORMATIONS
# =============================================================================
def to_z(p):
    z = np.asarray(p, dtype=float).copy()
    for j, kind in enumerate(TRANSFORMS):
        if kind == "log":
            if p[j] <= 0.:
                raise ValueError(f"Nonpositive {ALL_NAMES[j]}")
            z[j] = np.log(p[j] / SCALES[j])
        elif kind == "fisher":
            if abs(p[j]) >= 1.:
                raise ValueError(f"Invalid correlation {ALL_NAMES[j]}")
            z[j] = np.arctanh(p[j])
        else:
            z[j] = p[j] / SCALES[j]
    return z

def from_z(z):
    p = np.asarray(z, dtype=float).copy()
    if not np.isfinite(p).all() or np.max(np.abs(p)) > 100.:
        raise ValueError("Nonfinite/extreme transformed parameters.")
    for j, kind in enumerate(TRANSFORMS):
        if kind == "log":
            if abs(z[j]) > 35.:
                raise ValueError("Extreme log parameter.")
            p[j] = SCALES[j] * np.exp(z[j])
        elif kind == "fisher":
            p[j] = np.tanh(z[j])
        else:
            p[j] = SCALES[j] * z[j]
    return p

# =============================================================================
# 6. EXACT OU KALMAN FILTER AND GAUSSIAN LIKELIHOOD
# =============================================================================
def kalman(p, details=False):
    sys = build_system(p)
    H, c = sys["H"], sys["c"]
    theta, phi, Q = sys["theta"], sys["phi"], sys["Q"]
    meas_var = sys["meas_var"]
    x = theta.copy()
    V = sys["Vinf"].copy()
    I = np.eye(N_STATE)
    nll = 0.
    if details:
        filtered_values = np.empty((T, N_OBS))
        predicted_values = np.empty((T, N_OBS))

    for t, obs in enumerate(Y):
        pred_y = c + H @ x
        innovation = obs - pred_y
        F = (H @ V) @ H.T
        F.flat[::N_OBS+1] += meas_var
        chol = cho_factor(F, lower=True, check_finite=False)
        solved = cho_solve(chol, innovation, check_finite=False)
        ll_t = 0.5 * (N_OBS * LOG2PI +
                      2. * np.log(np.diag(chol[0])).sum() +
                      innovation @ solved)
        nll += ll_t
        gain = cho_solve(chol, H @ V, check_finite=False).T
        if details:
            predicted_values[t] = pred_y
        x = x + gain @ innovation
        IKH = I - gain @ H
        V = IKH @ V @ IKH.T + (gain * meas_var[None, :]) @ gain.T
        V = 0.5 * (V + V.T)
        if details:
            filtered_values[t] = c + H @ x
        x = theta + phi * (x - theta)
        V = (phi[:, None] * V) * phi[None, :] + Q
        V = 0.5 * (V + V.T)
    if not np.isfinite(nll):
        raise FloatingPointError("Nonfinite likelihood.")
    if not details:
        return float(nll)
    return dict(nll=float(nll), filtered_values=filtered_values,
                predicted_values=predicted_values)

def safe_nll(p):
    try:
        return kalman(p)
    except (ValueError, FloatingPointError, OverflowError,
            np.linalg.LinAlgError, ZeroDivisionError):
        return PENALTY

# =============================================================================
# 7. STAGE 1: FOUR NEW FX PARAMETERS ONLY
# =============================================================================
# Single starting vector, based on spot level and annualized log-return variation.
fx_kappa_start = 0.5
fx_theta_start = float(np.mean(log_spot))
weekly_changes = np.diff(log_spot)
fx_sigma_start = max(float(np.std(weekly_changes, ddof=1) /
                           np.sqrt(DELTA)), .01)
# Residual annualized CIP deviations suggest a reasonable measurement start.
observed_cip = (
    log_forward_ann - log_spot[:, None] / TAU[None, :] -
    us_yields[LABELS].to_numpy() + eu_yields[LABELS].to_numpy()
)
fx_meas_start = max(float(np.std(observed_cip, ddof=1)) * .1, .0005)
fx_start = np.array([fx_kappa_start, fx_theta_start, fx_sigma_start,
                     fx_meas_start])
start_p = np.r_[rate_start, fx_start]
assert len(start_p) == 31
fixed_p = start_p.copy()
z_start = to_z(start_p)

def stage1_nll(z4):
    try:
        p = fixed_p.copy()
        p[27:] = from_z(np.r_[z_start[:27], z4])[27:]
        return safe_nll(p)
    except (ValueError, FloatingPointError, OverflowError):
        return PENALTY

print("\n" + "="*75)
print("STAGE 1: FOUR NEW FX PARAMETERS (27 FIXED)")
print("="*75)
print(pd.DataFrame({"parameter": FX_NAMES, "start": fx_start}).to_string(index=False))
t0 = perf_counter()
stage1 = minimize(stage1_nll, z_start[27:], method="L-BFGS-B",
                  jac="3-point", options=OPTIONS_STAGE1)
seconds1 = perf_counter() - t0
stage1_p = start_p.copy()
stage1_p[27:] = from_z(np.r_[z_start[:27], stage1.x])[27:]
if not np.isfinite(stage1.fun) or stage1.fun >= PENALTY:
    raise RuntimeError("Stage 1 failed to find a valid likelihood.")
print(f"Success: {stage1.success}; message: {stage1.message}")
print(f"-logL: {stage1.fun:.9f}; iterations: {stage1.nit}; "
      f"evaluations: {stage1.nfev}; runtime: {seconds1/60:.2f} min")
print(f"Max absolute transformed gradient: {np.max(np.abs(stage1.jac)):.6g}")

# =============================================================================
# 8. STAGE 2: ALL 31 PARAMETERS FREE (SINGLE START)
# =============================================================================
stage2_start_z = to_z(stage1_p)
initial2 = safe_nll(from_z(stage2_start_z))
if abs(initial2 - float(stage1.fun)) > 1e-5:
    raise RuntimeError("Stage 2 starting likelihood differs from Stage 1.")
def stage2_nll(z):
    try:
        return safe_nll(from_z(z))
    except (ValueError, FloatingPointError, OverflowError):
        return PENALTY

print("\n" + "="*75)
print("STAGE 2: ALL 31 PARAMETERS FREE")
print("="*75)
t0 = perf_counter()
stage2 = minimize(stage2_nll, stage2_start_z, method="L-BFGS-B",
                  jac="3-point", options=OPTIONS_STAGE2)
seconds2 = perf_counter() - t0
final_p = from_z(stage2.x)
if not np.isfinite(stage2.fun) or stage2.fun >= PENALTY:
    raise RuntimeError("Stage 2 failed to find a valid likelihood.")
print(f"Success: {stage2.success}; message: {stage2.message}")
print(f"-logL: {stage2.fun:.9f}; iterations: {stage2.nit}; "
      f"evaluations: {stage2.nfev}; runtime: {seconds2/60:.2f} min")
print(f"Max absolute transformed gradient: {np.max(np.abs(stage2.jac)):.6g}")
print(f"Gain in log-likelihood vs Stage 1: {stage1.fun-stage2.fun:.9f}")
if not stage2.success:
    print("WARNING: Stage 2 optimizer did not report convergence.")
if np.max(np.abs(stage2.jac)) > OPTIONS_STAGE2["gtol"]:
    print("NOTE: Gradient exceeds gtol; inspect relative-function convergence.")


# =============================================================================
# 9. RMSEs (OVERALL AND BY MATURITY)
# =============================================================================
out = kalman(final_p, details=True)
if abs(out["nll"] - float(stage2.fun)) > 1e-5:
    raise RuntimeError("Final filter likelihood differs from optimizer.")

fitted = out["filtered_values"]
predicted = out["predicted_values"]
filtered_errors = Y - fitted
one_step_errors = Y[1:] - predicted[1:]

def annualized_forward_premium(values):
    return (values[:, 28:42] - values[:, 42:43]) / TAU[None, :]

def model_cip(values):
    return annualized_forward_premium(values) - (
        values[:, :14] - values[:, 14:28])

# The theoretical fitted and predicted CIP deviations must both be zero.
for values in (fitted, predicted):
    if np.max(np.abs(model_cip(values))) > 1e-10:
        raise RuntimeError("CIP identity fails in the restricted model.")

premium_obs = annualized_forward_premium(Y)
premium_fit = annualized_forward_premium(fitted)
premium_pred = annualized_forward_premium(predicted)

# Every RMSE in the thesis comparison table is in annualized bp.
# Use model-implied spot in model premiums, and observed spot in market premiums.
# Full* has identically zero latent CIP deviations, so its errors are the
# observed deviations themselves. The first date is excluded only for OSA.
groups = [
    ("SOFR yields", "bp", LABELS,
     filtered_errors[:, :14], one_step_errors[:, :14]),
    ("ESTR yields", "bp", LABELS,
     filtered_errors[:, 14:28], one_step_errors[:, 14:28]),
    ("Annualized log forward premiums", "bp", LABELS,
     premium_obs - premium_fit, (premium_obs - premium_pred)[1:]),
    ("Annualized log-CIP deviations", "bp", LABELS,
     observed_cip, observed_cip[1:]),
    ("Raw log forwards", "log x 10000", LABELS,
     filtered_errors[:, 28:42], one_step_errors[:, 28:42]),
    ("Log spot", "log x 10000", ["Spot"],
     filtered_errors[:, 42:43], one_step_errors[:, 42:43])
]

def rmse(errors, axis=None):
    return 1e4 * np.sqrt(np.mean(errors**2, axis=axis))

summary_rows, maturity_rows = [], []
for market, unit, labels, err_f, err_p in groups:
    summary_rows.append(dict(
        Market=market, Unit=unit,
        Filtered_RMSE=rmse(err_f),
        OneStep_RMSE_Excl_First=rmse(err_p),
        Filtered_N=T, OneStep_N=T-1
    ))
    for maturity, f, p in zip(labels, rmse(err_f, axis=0),
                             rmse(err_p, axis=0)):
        maturity_rows.append(dict(
            Market=market, Maturity=maturity, Unit=unit,
            Filtered_RMSE=f, OneStep_RMSE_Excl_First=p,
            Filtered_N=T, OneStep_N=T-1
        ))

rmse_summary = pd.DataFrame(summary_rows)
rmse_by_maturity = pd.DataFrame(maturity_rows)

# =============================================================================
# 10. SAVE RESULTS
# =============================================================================
parameters_df = pd.DataFrame({
    "parameter": ALL_NAMES + ["FX_spot_measurement_sd"],
    "initial_value": np.r_[start_p, SPOT_MEAS_SD],
    "stage1_estimate": np.r_[stage1_p, SPOT_MEAS_SD],
    "stage2_estimate": np.r_[final_p, SPOT_MEAS_SD],
    "stage2_status": ["Estimated"]*31 + ["Fixed"]
})

# Include convergence information so the benchmark can be checked before
# comparing the results. BIC uses the same weekly T convention as Full.
optimization = pd.DataFrame([
    dict(Stage=label, Success=bool(result.success),
         Message=str(result.message), LogLikelihood=-float(result.fun),
         FreeParameters=n_free, Iterations=int(result.nit),
         FunctionEvaluations=int(result.nfev),
         MaxAbsGradient=float(np.max(np.abs(result.jac))),
         RuntimeMinutes=seconds/60,
         BIC=(np.log(T)*31 + 2*result.fun if n_free == 31 else np.nan))
    for label, result, n_free, seconds in [
        ("Stage 1", stage1, 4, seconds1),
        ("Stage 2", stage2, 31, seconds2)
    ]
])

measurement_errors = pd.DataFrame({
    "Market": ["SOFR yields", "ESTR yields",
               "Annualized log forwards", "Log spot"],
    "Measurement_SD": [final_p[10], final_p[22], final_p[30], SPOT_MEAS_SD],
    "Measurement_SD_x10000": 1e4*np.array(
        [final_p[10], final_p[22], final_p[30], SPOT_MEAS_SD]),
    "Status": ["Estimated", "Estimated", "Estimated", "Fixed"]
})

with pd.ExcelWriter(RESULTS_FILE, engine="openpyxl") as writer:
    parameters_df.to_excel(writer, sheet_name="Parameters", index=False)
    measurement_errors.to_excel(writer, sheet_name="Measurement Errors", index=False)
    rmse_summary.to_excel(writer, sheet_name="RMSE Summary", index=False)
    rmse_by_maturity.to_excel(writer, sheet_name="RMSE by Maturity", index=False)
    optimization.to_excel(writer, sheet_name="Optimization", index=False)

print("\nOverall RMSEs (first observation excluded for one-step-ahead):")
print(rmse_summary.iloc[:4].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print("\nMeasurement errors:")
print(measurement_errors.to_string(index=False))
print(f"\nResults saved to: {RESULTS_FILE}")
