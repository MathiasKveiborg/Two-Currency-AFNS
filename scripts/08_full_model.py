"""
FULL MODEL 3: US SOFR / EU ESTR / CIP / LOG FX (10 states, 43 observations)
Includes the deterministic FX convexity adjustment, as in standalone CIP V2.

Stage 1: freeze 27 M1 Two Country and 10 CIP parameters; estimate four FX parameters.
Stage 2: re-optimize all 41 free parameters from the Stage 1 solution.

Inputs and outputs are relative to the project folder.
Run in Spyder using %runfile.
Single start per stage; after estimation, compute Hessian and standard errors
from the saved Stage 2 estimates (no confidence intervals).

Measurement convention:
    observed raw log forward = log(F_t(tau))
    d_CIP(tau) = C_b(tau) @ X_b + A_FX(tau) / tau
    fitted = s_t + tau * (y_US(tau) - y_EU(tau) + C_b(tau) @ X_b) + A_FX(tau)
    forward measurement SD(tau) = tau * sigma_F
Spot measurement SD is FIXED at 1e-6, not estimated.
Stage 1 uses the existing M1 Two Country and new CIP V2 estimates.
A_FX is recalculated at every likelihood evaluation; no extra parameters.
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
# 1. SETTINGS AND INPUT PATHS
# =============================================================================
ROOT = PROJECT_ROOT
M1_FILE = PROJECT_ROOT / 'results' / 'Two Country Estimation' / 'M1 Two Country' / 'M1_Two_Country_Stage2_Results.xlsx'
CIP_FILE = PROJECT_ROOT / 'results' / 'CIP Estimation' / 'V2' / 'CIP_V2_Results.xlsx'
SOFR_FILE = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1a' / 'US SOFR' / 'SOFR_M1a_Model_Diagnostics.xlsx'
ESTR_FILE = PROJECT_ROOT / 'results' / 'Single Country Estimations' / 'M1' / 'M1a' / 'EU ESTR' / 'ESTR_M1a_Model_Diagnostics.xlsx'
BLOOMBERG_FILE = PROJECT_ROOT / 'data' / '260922 Bloomberg data.xlsx'

SCRIPT_DIR = PROJECT_ROOT / 'results' / 'Full model 3'

OUTPUT_DIR = SCRIPT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SPOT_MEAS_SD = 1e-6  # Fixed measurement SD for observed log spot
RESULTS_FILE = OUTPUT_DIR / "Full_Model_Results.xlsx"
DAILY_FILE = OUTPUT_DIR / "Full_Model_Daily_Data.xlsx"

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
N_STATE, N_OBS = 10, 43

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
BASIS_NAMES = [
    "lambda_b", "kappa_L", "kappa_S", "kappa_C",
    "theta_L", "theta_S", "theta_C",
    "sigma_L", "sigma_S", "sigma_C"
]
BASIS_FULL_NAMES = ["B_" + s for s in BASIS_NAMES]
FX_NAMES = ["FX_kappa_P", "FX_theta_P", "FX_sigma",
            "FX_forward_annualized_measurement_sd"]
ALL_NAMES = RATE_NAMES + BASIS_FULL_NAMES + FX_NAMES
assert len(ALL_NAMES) == 41
STATE_NAMES = [
    "US_L", "US_S", "US_C", "EU_L", "EU_S", "EU_C",
    "B_L", "B_S", "B_C", "Log_Spot"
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
for name in BASIS_NAMES:
    TRANSFORMS.append("identity" if name.startswith("theta_") else "log")
    SCALES.append(.01 if name.startswith("theta_") else
                  .001 if name.startswith("sigma_") else 1.)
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
basis_start = read_named_parameters(CIP_FILE, "Parameters",
                                    [*BASIS_NAMES])
print("Loaded 27 final M1 Two Country parameters and 10 CIP V2 parameters.")

# =============================================================================
# 3. LOAD AND ALIGN MARKET DATA (MATCH CIP V2 EXACTLY)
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

# Exact deterministic log-forward adjustment:
# A_FX(tau) = 0.5 * Var^Q_US(int_t^{t+tau} b_u du).
# Basis shocks are independent of the rate/FX shocks and of each other.
# Under Q_US, b = L + S, and K_b has the AFNS form with decay lambda_b.
# The integrated shock loadings are u, (1-exp(-lam*u))/lam,
# and (1-(1+lam*u)*exp(-lam*u))/lam.
# For raw log forwards use A_FX; for annualized CIP diagnostics use A_FX / TAU.
# Identical calculation to standalone CIP V2.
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
    b, fx = p[27:37], p[37:41]
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite parameters.")
    if (np.any(np.abs(cross) >= 1.-1e-10) or
        abs(us[11]) >= 1.-1e-10 or abs(eu[11]) >= 1.-1e-10):
        raise ValueError("Correlation boundary.")
    kappa = np.r_[us[1:4], eu[1:4], b[1:4], fx[0]]
    theta = np.r_[us[4:7], eu[4:7], b[4:7], fx[1]]
    if (np.any(kappa <= 1e-8) or np.any(kappa > 100.) or
        any(x <= 1e-9 for x in
            [us[0], eu[0], b[0], fx[2], fx[3]]) or
        np.any(np.r_[us[7:11], eu[7:11], b[7:10]] <= 1e-9)):
        raise ValueError("Invalid positive parameters.")
    if max(us[0], eu[0], b[0]) > 100.:
        raise ValueError("Decay parameter too large.")

    Hu, He, Hb = [ns_loadings(x) for x in (us[0], eu[0], b[0])]
    au = -afns_A(us[0], us[7:10], us[11]) / TAU
    ae = -afns_A(eu[0], eu[7:10], eu[11]) / TAU
    # Recompute at every likelihood evaluation, including Hessian evaluations.
    A_FX = basis_convexity(b[0], b[7:10])
    if not np.isfinite(A_FX).all():
        raise FloatingPointError("Nonfinite FX convexity adjustment.")

    H = np.zeros((N_OBS, N_STATE))
    c = np.zeros(N_OBS)
    H[:14, :3] = Hu
    H[14:28, 3:6] = He
    c[:14] = au
    c[14:28] = ae
    # Raw log forward = s + tau * (y_US - y_EU + Hb @ X_b) + A_FX
    H[28:42, :3] = TAU[:, None] * Hu
    H[28:42, 3:6] = -TAU[:, None] * He
    H[28:42, 6:9] = TAU[:, None] * Hb
    H[28:42, 9] = 1.
    c[28:42] = TAU * (au - ae) + A_FX
    H[42, 9] = 1.

    Su = country_cholesky(us)
    Se = country_cholesky(eu)
    Sigma = np.zeros((N_STATE, N_STATE))
    Sigma[:3, :3] = Su
    Sigma[3:6, :3] = Se @ np.diag(cross)
    Sigma[3:6, 3:6] = Se @ np.diag(np.sqrt(1. - cross**2))
    Sigma[6:9, 6:9] = np.diag(b[7:10])
    Sigma[9, 9] = fx[2]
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
                Sigma=Sigma, omega=omega, meas_var=meas_var, kappa=kappa,
                A_FX=A_FX)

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
        filtered_states = np.empty((T, N_STATE))
        predicted_states = np.empty((T, N_STATE))
        filtered_values = np.empty((T, N_OBS))
        predicted_values = np.empty((T, N_OBS))
        innovations = np.empty((T, N_OBS))
        innovation_sd = np.empty((T, N_OBS))
        ll_contributions = np.empty(T)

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
            predicted_states[t] = x
            predicted_values[t] = pred_y
            innovations[t] = innovation
            innovation_sd[t] = np.sqrt(np.diag(F))
            ll_contributions[t] = -ll_t
        x = x + gain @ innovation
        IKH = I - gain @ H
        V = IKH @ V @ IKH.T + (gain * meas_var[None, :]) @ gain.T
        V = 0.5 * (V + V.T)
        if details:
            filtered_states[t] = x
            filtered_values[t] = c + H @ x
        x = theta + phi * (x - theta)
        V = (phi[:, None] * V) * phi[None, :] + Q
        V = 0.5 * (V + V.T)
    if not np.isfinite(nll):
        raise FloatingPointError("Nonfinite likelihood.")
    if not details:
        return float(nll)
    return dict(nll=float(nll), system=sys, filtered_states=filtered_states,
                predicted_states=predicted_states, filtered_values=filtered_values,
                predicted_values=predicted_values, innovations=innovations,
                innovation_sd=innovation_sd, ll_contributions=ll_contributions)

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
start_p = np.r_[rate_start, basis_start, fx_start]
assert len(start_p) == 41
fixed_p = start_p.copy()
z_start = to_z(start_p)

def stage1_nll(z4):
    try:
        p = fixed_p.copy()
        p[37:] = from_z(np.r_[z_start[:37], z4])[37:]
        return safe_nll(p)
    except (ValueError, FloatingPointError, OverflowError):
        return PENALTY

print("\n" + "="*75)
print("STAGE 1: FOUR NEW FX PARAMETERS (37 FIXED)")
print("="*75)
print(pd.DataFrame({"parameter": FX_NAMES, "start": fx_start}).to_string(index=False))
t0 = perf_counter()
stage1 = minimize(stage1_nll, z_start[37:], method="L-BFGS-B",
                  jac="3-point", options=OPTIONS_STAGE1)
seconds1 = perf_counter() - t0
stage1_p = start_p.copy()
stage1_p[37:] = from_z(np.r_[z_start[:37], stage1.x])[37:]
if not np.isfinite(stage1.fun) or stage1.fun >= PENALTY:
    raise RuntimeError("Stage 1 failed to find a valid likelihood.")
print(f"Success: {stage1.success}; message: {stage1.message}")
print(f"-logL: {stage1.fun:.9f}; iterations: {stage1.nit}; "
      f"evaluations: {stage1.nfev}; runtime: {seconds1/60:.2f} min")
print(f"Max absolute transformed gradient: {np.max(np.abs(stage1.jac)):.6g}")

# =============================================================================
# 8. STAGE 2: ALL 41 PARAMETERS FREE (SINGLE START)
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
print("STAGE 2: ALL 41 PARAMETERS FREE")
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
# 9. FILTERED STATES, PREDICTIONS, RMSE AND DIAGNOSTICS
# =============================================================================
out = kalman(final_p, details=True)
if abs(out["nll"] - float(stage2.fun)) > 1e-5:
    raise RuntimeError("Diagnostic filter likelihood differs from optimizer.")
filtered_errors = Y - out["filtered_values"]
innovations = out["innovations"]
# The first one-step innovation is INCLUDED in likelihood, but EXCLUDED
# from all one-step RMSE / mean-error / innovation ACF diagnostics.
valid_one_step = innovations[1:]
filtered_rmse = np.sqrt(np.mean(filtered_errors**2, axis=0))
one_step_rmse = np.sqrt(np.mean(valid_one_step**2, axis=0))
filtered_bias = np.mean(filtered_errors, axis=0)
one_step_bias = np.mean(valid_one_step, axis=0)

def error_scale(j):
    return 10000.  # Yields: bp; log prices: log units x 10,000

rmse_rows = []
for j, name in enumerate(OBS_NAMES):
    rmse_rows.append({
        "Market": "SOFR" if j < 14 else "ESTR" if j < 28 else
                  "FX Forward" if j < 42 else "Log Spot",
        "Maturity": LABELS[j % 14] if j < 42 else "Spot",
        "Variable": name,
        "Unit": "bp" if j < 28 else "log x 10000",
        "Filtered_RMSE": filtered_rmse[j] * error_scale(j),
        "OneStep_RMSE_Excl_First": one_step_rmse[j] * error_scale(j),
        "Filtered_Mean_Error": filtered_bias[j] * error_scale(j),
        "OneStep_Mean_Error_Excl_First": one_step_bias[j] * error_scale(j),
        "Filtered_N": T, "OneStep_N": T-1
    })
rmse_df = pd.DataFrame(rmse_rows)
summary_rows = []
for name, sl in [("SOFR", slice(0,14)), ("ESTR", slice(14,28)),
                 ("FX Forward", slice(28,42)), ("Log Spot", slice(42,43))]:
    scale = 10000.
    summary_rows.append({
        "Market": name, "Unit": "bp" if name in ("SOFR", "ESTR") else "log x 10000",
        "Filtered_RMSE": scale * np.sqrt(np.mean(filtered_errors[:, sl]**2)),
        "OneStep_RMSE_Excl_First":
            scale * np.sqrt(np.mean(innovations[1:, sl]**2)),
        "Filtered_N": T, "OneStep_N": T-1
    })
rmse_summary = pd.DataFrame(summary_rows)

def lag1_acf(a):
    x = np.asarray(a, dtype=float)
    x = x - x.mean()
    denom = np.dot(x, x)
    return float(np.dot(x[:-1], x[1:]) / denom) if denom > 0. else np.nan

acf_df = pd.DataFrame({
    "Variable": OBS_NAMES,
    "Innovation_ACF1_Excl_First":
        [lag1_acf(valid_one_step[:, j]) for j in range(N_OBS)],
    "Standardized_Innovation_ACF1_Excl_First":
        [lag1_acf((innovations[1:, j] /
                   out["innovation_sd"][1:, j])) for j in range(N_OBS)]
})
system = out["system"]
eig_omega = np.linalg.eigvalsh(system["omega"])
eig_vinf = np.linalg.eigvalsh(system["Vinf"])

# =============================================================================
# 10. CIP DEVIATIONS: ANNUALIZED AND RAW LOG, FILTERED AND ONE-STEP
# =============================================================================
# The market-implied CIP deviation is calculated from OBSERVED forwards,
# OBSERVED spot and OBSERVED yields, rather than from fitted observables.
# One-step diagnostics exclude the first observation, as for other RMSEs.
basis_loadings = ns_loadings(final_p[27])
cip_market_ann = observed_cip
# Use the same deterministic adjustment as the measurement equation.
A_FX_final = system["A_FX"]
cip_intercept_ann = A_FX_final / TAU
cip_filtered_ann = (out["filtered_states"][:, 6:9] @ basis_loadings.T
                    + cip_intercept_ann[None, :])
cip_predicted_ann = (out["predicted_states"][:, 6:9] @ basis_loadings.T
                     + cip_intercept_ann[None, :])
cip_market_log = TAU[None, :] * cip_market_ann
cip_filtered_log = TAU[None, :] * cip_filtered_ann
cip_predicted_log = TAU[None, :] * cip_predicted_ann

# Independently reconstruct CIP from the model-implied yields, spot and forwards.
# This checks that the adjustment enters the measurement equation and the CIP
# diagnostics consistently, with the correct sign and maturity scaling.
def cip_from_model_values(values):
    return ((values[:, 28:42] - values[:, 42:43]) / TAU[None, :]
            - (values[:, :14] - values[:, 14:28]))

cip_identity_filtered = float(np.max(np.abs(
    cip_filtered_ann - cip_from_model_values(out["filtered_values"]))))
cip_identity_predicted = float(np.max(np.abs(
    cip_predicted_ann - cip_from_model_values(out["predicted_values"]))))
if max(cip_identity_filtered, cip_identity_predicted) > 1e-10:
    raise RuntimeError("Model-implied CIP does not match the forward measurement equation.")

# Stage 1 uses the standalone CIP V2 parameters; Stage 2 re-estimates them.
A_FX_stage1 = basis_convexity(stage1_p[27], stage1_p[34:37])
convexity_df = pd.DataFrame({
    "Maturity": LABELS,
    "Tau_Years": TAU,
    "Stage1_A_FX_Log": A_FX_stage1,
    "Stage1_A_FX_Annualized_bp": 1e4 * A_FX_stage1 / TAU,
    "Stage2_A_FX_Log": A_FX_final,
    "Stage2_A_FX_Annualized_bp": 1e4 * cip_intercept_ann
})

cip_err_ann_filt = cip_market_ann - cip_filtered_ann
cip_err_ann_pred = cip_market_ann - cip_predicted_ann
cip_err_log_filt = cip_market_log - cip_filtered_log
cip_err_log_pred = cip_market_log - cip_predicted_log

cip_rmse_df = pd.DataFrame({
    "Maturity": LABELS,
    "Tau_Years": TAU,
    "Annualized_Filtered_RMSE_bp": 1e4 * np.sqrt(np.mean(cip_err_ann_filt**2, axis=0)),
    "Annualized_OneStep_RMSE_bp": 1e4 * np.sqrt(np.mean(cip_err_ann_pred[1:]**2, axis=0)),
    "Log_Filtered_RMSE_x10000": 1e4 * np.sqrt(np.mean(cip_err_log_filt**2, axis=0)),
    "Log_OneStep_RMSE_x10000": 1e4 * np.sqrt(np.mean(cip_err_log_pred[1:]**2, axis=0)),
    "Filtered_N": T,
    "OneStep_N": T-1
})
cip_rmse_summary = pd.DataFrame([{
    "Metric": "CIP annualized (bp)",
    "Filtered_Pooled_RMSE": 1e4 * np.sqrt(np.mean(cip_err_ann_filt**2)),
    "OneStep_Pooled_RMSE": 1e4 * np.sqrt(np.mean(cip_err_ann_pred[1:]**2))
}, {
    "Metric": "CIP nonannualized (log x 10000)",
    "Filtered_Pooled_RMSE": 1e4 * np.sqrt(np.mean(cip_err_log_filt**2)),
    "OneStep_Pooled_RMSE": 1e4 * np.sqrt(np.mean(cip_err_log_pred[1:]**2))
}])

# =============================================================================
# 11A. WRITE SUMMARY RESULTS (BEFORE STANDARD ERRORS)
# =============================================================================
def optimizer_table(result, runtime, stage, n_free):
    return pd.DataFrame([
        {"Statistic": "Stage", "Value": stage},
        {"Statistic": "Success", "Value": bool(result.success)},
        {"Statistic": "Message", "Value": str(result.message)},
        {"Statistic": "Negative log likelihood", "Value": float(result.fun)},
        {"Statistic": "Log likelihood", "Value": -float(result.fun)},
        {"Statistic": "Iterations", "Value": int(result.nit)},
        {"Statistic": "Function evaluations", "Value": int(result.nfev)},
        {"Statistic": "Max absolute transformed gradient",
         "Value": float(np.max(np.abs(result.jac)))},
        {"Statistic": "Runtime minutes", "Value": runtime / 60.},
        {"Statistic": "Free parameters", "Value": n_free},
        {"Statistic": "Total parameters", "Value": 41},
        {"Statistic": "Dates", "Value": T},
        {"Statistic": "Observables", "Value": N_OBS}
    ])

parameters_df = pd.DataFrame({
    "parameter": ALL_NAMES,
    "source": ["M1 Two Country Stage2"]*27 + ["CIP V2"]*10 +
              ["New FX"]*4,
    "transformation": TRANSFORMS,
    "initial_value": start_p,
    "stage1_estimate": stage1_p,
    "stage2_estimate": final_p,
    "change_stage2_vs_stage1": final_p - stage1_p,
    "stage1_status": ["Fixed"]*37 + ["Estimated"]*4,
    "stage2_status": ["Estimated"]*41,
    "stage2_transformed_gradient": stage2.jac
})
parameters_df = pd.concat([parameters_df, pd.DataFrame([{
    "parameter": "FX_spot_measurement_sd",
    "source": "Fixed by specification",
    "transformation": "fixed",
    "initial_value": SPOT_MEAS_SD,
    "stage1_estimate": SPOT_MEAS_SD,
    "stage2_estimate": SPOT_MEAS_SD,
    "change_stage2_vs_stage1": 0.,
    "stage1_status": "Fixed",
    "stage2_status": "Fixed",
    "stage2_transformed_gradient": np.nan
}])], ignore_index=True)
comparison = pd.DataFrame([
    {"Model": "Stage 1: 4 free, 37 fixed", "LogLikelihood": -stage1.fun,
     "FreeParameters": 4, "AIC": 2*4+2*stage1.fun,
     "BIC": np.log(T)*4+2*stage1.fun},
    {"Model": "Stage 2: all 41 free", "LogLikelihood": -stage2.fun,
     "FreeParameters": 41, "AIC": 2*41+2*stage2.fun,
     "BIC": np.log(T)*41+2*stage2.fun}
])
# Stage 1 AIC/BIC use four estimated parameters conditional on the fixed
# preliminary estimates; they are NOT unconditional model-selection criteria.
validation = pd.DataFrame([
    {"Check": "Likelihood diagnostic minus Stage2",
     "Value": out["nll"]-float(stage2.fun)},
    {"Check": "Stage2 initial minus Stage1 NLL",
     "Value": initial2-float(stage1.fun)},
    {"Check": "Number of dates", "Value": T},
    {"Check": "One-step RMSE dates (first excluded)", "Value": T-1},
    {"Check": "Number of states", "Value": N_STATE},
    {"Check": "Number of observables", "Value": N_OBS},
    {"Check": "Min eigenvalue instantaneous covariance",
     "Value": eig_omega.min()},
    {"Check": "Min eigenvalue unconditional state covariance",
     "Value": eig_vinf.min()},
    {"Check": "FX-foreign rate instantaneous covariance",
     "Value": float(np.max(np.abs(system["omega"][9, 3:6])))},
    {"Check": "FX convexity adjustment included", "Value": True},
    {"Check": "Basis vs yield/FX instantaneous covariance (max abs)",
     "Value": float(np.max(np.abs(system["omega"][6:9, [0,1,2,3,4,5,9]])))},
    {"Check": "Filtered annualized CIP identity (max abs discrepancy)",
     "Value": cip_identity_filtered},
    {"Check": "Predicted annualized CIP identity (max abs discrepancy)",
     "Value": cip_identity_predicted},
    {"Check": "Measurement error assumption",
     "Value": "Diagonal R; raw log forward SD=tau*sigma_F; spot SD fixed at 1e-6"},
    {"Check": "Likelihood first observation included", "Value": True},
    {"Check": "One-step RMSE first observation excluded", "Value": True}
])

with pd.ExcelWriter(RESULTS_FILE, engine="openpyxl") as writer:
    optimizer_table(stage1, seconds1, "Stage 1", 4).to_excel(
        writer, sheet_name="Stage1 Optimization", index=False)
    optimizer_table(stage2, seconds2, "Stage 2", 41).to_excel(
        writer, sheet_name="Stage2 Optimization", index=False)
    parameters_df.to_excel(writer, sheet_name="Parameters", index=False)
    comparison.to_excel(writer, sheet_name="Model Comparison", index=False)
    rmse_summary.to_excel(writer, sheet_name="RMSE Summary", index=False)
    rmse_df.to_excel(writer, sheet_name="RMSE by Maturity", index=False)
    cip_rmse_summary.to_excel(writer, sheet_name="CIP RMSE Summary", index=False)
    cip_rmse_df.to_excel(writer, sheet_name="CIP RMSE by Maturity", index=False)
    convexity_df.to_excel(writer, sheet_name="Convexity Adjustment", index=False)
    acf_df.to_excel(writer, sheet_name="Innovation ACF1", index=False)
    validation.to_excel(writer, sheet_name="Model Validation", index=False)
    corrections.to_excel(writer, sheet_name="FX Corrections", index=False)
    pd.DataFrame(system["Sigma"], index=STATE_NAMES,
                 columns=["Brownian_"+str(i) for i in range(1,11)]).to_excel(
                     writer, sheet_name="Diffusion Sigma")
    pd.DataFrame(system["omega"], index=STATE_NAMES,
                 columns=STATE_NAMES).to_excel(
                     writer, sheet_name="Instantaneous Covariance")
    pd.DataFrame(system["H"], index=OBS_NAMES,
                 columns=STATE_NAMES).to_excel(
                     writer, sheet_name="Measurement Loadings")
    pd.DataFrame({"Variable": OBS_NAMES, "Intercept": system["c"],
                  "Measurement_SD": np.sqrt(system["meas_var"]),
                  "Measurement_SD_Status": ["Estimated"]*28 +
                      ["tau * estimated sigma_F"]*14 + ["Fixed at 1e-6"]}).to_excel(
                      writer, sheet_name="Measurement Parameters", index=False)

# =============================================================================
# 11B. WRITE DAILY DATA SEPARATELY
# =============================================================================
def daily_frame(values, columns):
    df = pd.DataFrame(values, columns=columns)
    df.insert(0, "Date", dates)
    return df

with pd.ExcelWriter(DAILY_FILE, engine="openpyxl") as writer:
    daily_frame(out["filtered_states"], STATE_NAMES).to_excel(
        writer, sheet_name="Filtered States", index=False)
    daily_frame(out["predicted_states"], STATE_NAMES).to_excel(
        writer, sheet_name="Predicted States", index=False)
    daily_frame(Y, OBS_NAMES).to_excel(
        writer, sheet_name="Observed Data", index=False)
    daily_frame(out["filtered_values"], OBS_NAMES).to_excel(
        writer, sheet_name="Filtered Values", index=False)
    daily_frame(out["predicted_values"], OBS_NAMES).to_excel(
        writer, sheet_name="Predicted Values", index=False)
    daily_frame(filtered_errors, OBS_NAMES).to_excel(
        writer, sheet_name="Filtered Errors", index=False)
    daily_frame(innovations, OBS_NAMES).to_excel(
        writer, sheet_name="Innovations", index=False)
    daily_frame(out["innovation_sd"], OBS_NAMES).to_excel(
        writer, sheet_name="Innovation SD", index=False)
    daily_frame(innovations / out["innovation_sd"], OBS_NAMES).to_excel(
        writer, sheet_name="Standardized Innovations", index=False)
    daily_frame(10000*filtered_errors[:, :28], OBS_NAMES[:28]).to_excel(
        writer, sheet_name="Filtered Yield Errors bp", index=False)
    daily_frame(10000*innovations[:, :28], OBS_NAMES[:28]).to_excel(
        writer, sheet_name="Yield Innovations bp", index=False)
    daily_frame(10000*filtered_errors[:, 28:], OBS_NAMES[28:]).to_excel(
        writer, sheet_name="Filtered Log Errors x1e4", index=False)
    daily_frame(10000*innovations[:, 28:], OBS_NAMES[28:]).to_excel(
        writer, sheet_name="Log Innovations x1e4", index=False)
    for title, values in [("CIP Market Annualized", cip_market_ann),
                          ("CIP Filtered Annualized", cip_filtered_ann),
                          ("CIP Predicted Annualized", cip_predicted_ann),
                          ("CIP Market Log", cip_market_log),
                          ("CIP Filtered Log", cip_filtered_log),
                          ("CIP Predicted Log", cip_predicted_log)]:
        daily_frame(values, LABELS).to_excel(writer, sheet_name=title, index=False)
    daily_frame(out["ll_contributions"][:, None],
                ["LogLikelihoodContribution"]).to_excel(
                    writer, sheet_name="LogL by Date", index=False)
    daily_frame(fx_clean[["Spot", *LABELS]].to_numpy(),
                ["Spot", *["Forward_"+m for m in LABELS]]).to_excel(
                    writer, sheet_name="FX Outright Data", index=False)

print("\n" + "="*75)
print("FULL MODEL ESTIMATION COMPLETE")
print("="*75)
print(rmse_summary.to_string(index=False))
print("\nCIP RMSE by maturity (filtered and one-step):")
print(cip_rmse_df.to_string(index=False, float_format="%.4f"))
print("\nPooled CIP RMSE:")
print(cip_rmse_summary.to_string(index=False))
print("\nFX convexity adjustment at Stage 1 and Stage 2:")
print(convexity_df.to_string(index=False, float_format="%.8g"))
print(f"Fixed log spot measurement SD: {SPOT_MEAS_SD:.1e}")
print(f"Results: {RESULTS_FILE}")
print(f"Daily data: {DAILY_FILE}")


# =============================================================================
# 12. STANDARD ERRORS FROM THE SAVED FULL-MODEL ESTIMATES (NO OPTIMIZATION)
# =============================================================================
# This block runs automatically after Stage 2 and after the results are saved.
# To resume only the Hessian in a fresh session, first execute sections 1--6
# of THIS updated script (stop before Stage 1), then execute this block.
# Do not use the old standalone SE script: it omits A_FX.
#
# Computes the observed-information (negative log-likelihood) Hessian in the
# SAME 41 transformed/scaled coordinates used by the original optimizer.
# Positive parameters: log; correlations: Fisher; unrestricted means: scaled.
# Uses the delta method to report SEs on the original parameter scale.
#
# A single step of 0.001 requires 3,363 Kalman likelihood evaluations.
# Change to [0.002, 0.001, 0.0005] for a more expensive stability check.
# Does NOT run either optimization or overwrite any of the other result sheets.

from shutil import copy2

HESSIAN_STEPS = [0.001]
PRIMARY_H = 0.001
CHECKPOINT_HESSIAN = True

if not RESULTS_FILE.is_file():
    raise FileNotFoundError(
        f"Saved full-model results not found: {RESULTS_FILE}"
    )
if PRIMARY_H not in HESSIAN_STEPS:
    raise ValueError("PRIMARY_H must be included in HESSIAN_STEPS.")

# Read the final 41 parameter estimates from the NEW full-model workbook.
# The last row (FX_spot_measurement_sd) is fixed and is NOT a free parameter.
original_parameters = pd.read_excel(RESULTS_FILE, sheet_name="Parameters")
original_parameters.columns = original_parameters.columns.astype(str).str.strip()
if not {"parameter", "stage2_estimate"}.issubset(original_parameters.columns):
    raise ValueError("The Parameters sheet must have parameter and stage2_estimate columns.")
original_parameters["parameter"] = (
    original_parameters["parameter"].astype(str).str.strip()
)
if original_parameters["parameter"].duplicated().any():
    raise ValueError("Duplicate parameter names in saved Parameters sheet.")

saved_parameters = original_parameters.set_index("parameter")["stage2_estimate"]
missing = [name for name in ALL_NAMES if name not in saved_parameters.index]
if missing:
    raise ValueError(f"Saved workbook is missing parameters: {missing}")
p_hat = pd.to_numeric(
    saved_parameters.reindex(ALL_NAMES), errors="raise"
).to_numpy(dtype=float)
if len(p_hat) != 41 or not np.isfinite(p_hat).all():
    raise ValueError("Saved Stage 2 parameters are invalid.")
z_hat = to_z(p_hat)

# Verify that the original observations and the current likelihood code reproduce
# the SAVED optimum. This protects against changed data or model specifications.
saved_opt = pd.read_excel(RESULTS_FILE, sheet_name="Stage2 Optimization")
saved_opt.columns = saved_opt.columns.astype(str).str.strip()
saved_nll_series = saved_opt.loc[
    saved_opt["Statistic"].astype(str).str.strip() == "Negative log likelihood",
    "Value"
]
if len(saved_nll_series) != 1:
    raise ValueError("Cannot find saved Stage 2 negative log likelihood.")
saved_nll = float(saved_nll_series.iloc[0])
recomputed_nll = float(kalman(p_hat))
nll_difference = recomputed_nll - saved_nll
print("\n" + "=" * 72)
print("STANDARD ERRORS: LOADED SAVED STAGE 2 ESTIMATES")
print("=" * 72)
print(f"Free parameters: {len(p_hat)}")
print(f"Saved Stage 2 NLL:     {saved_nll:.9f}")
print(f"Recomputed NLL:       {recomputed_nll:.9f}")
print(f"Absolute difference:  {abs(nll_difference):.6g}")
if abs(nll_difference) > 1e-3:
    raise RuntimeError(
        "Recomputed likelihood does not match the saved Stage 2 likelihood. "
        "Check that Bloomberg inputs, FX corrections, sample and model code "
        "are unchanged. No standard errors or Excel sheets were written."
    )


def nll_at_z(z):
    """Likelihood at transformed parameters; never use a penalty in the Hessian."""
    value = float(kalman(from_z(z)))
    if not np.isfinite(value):
        raise FloatingPointError("Nonfinite likelihood during Hessian calculation.")
    return value


def central_hessian(z0, h):
    """Central finite-difference Hessian and gradient, with row checkpoints."""
    n = len(z0)
    h = float(h)
    H = np.zeros((n, n), dtype=float)
    gradient = np.empty(n, dtype=float)
    f0 = nll_at_z(z0)
    f_plus = np.empty(n, dtype=float)
    f_minus = np.empty(n, dtype=float)
    t_start = perf_counter()

    print(f"\nHessian step h={h:g}: computing diagonal ({2*n} evaluations)...", flush=True)
    for i in range(n):
        z_plus = z0.copy()
        z_minus = z0.copy()
        z_plus[i] += h
        z_minus[i] -= h
        f_plus[i] = nll_at_z(z_plus)
        f_minus[i] = nll_at_z(z_minus)
        H[i, i] = (f_plus[i] - 2.0*f0 + f_minus[i]) / h**2
        gradient[i] = (f_plus[i] - f_minus[i]) / (2.0*h)

    # Each completed off-diagonal row is saved so a long Spyder run can resume.
    checkpoint_name = "Full_Model_3_Hessian_Checkpoint_h" + str(h).replace(".", "p") + ".npz"
    checkpoint_file = OUTPUT_DIR / checkpoint_name
    start_row = 0
    if CHECKPOINT_HESSIAN and checkpoint_file.is_file():
        with np.load(checkpoint_file) as cp:
            same = (
                np.array_equal(cp["z_hat"], z0)
                and float(cp["step"]) == h
                and abs(float(cp["nll"]) - f0) < 1e-8
                and cp["H"].shape == H.shape
            )
            if same:
                H_old = cp["H"]
                start_row = int(cp["next_row"])
                if not (0 <= start_row <= n):
                    raise ValueError("Invalid Hessian checkpoint row.")
                # Reuse only the off-diagonal elements; diagonals were recalculated.
                for i in range(start_row):
                    H[i, i+1:] = H_old[i, i+1:]
                    H[i+1:, i] = H_old[i+1:, i]
                print(f"Resuming Hessian from completed row {start_row}/{n}.")
            else:
                print("Existing checkpoint does not match; starting Hessian again.")

    for i in range(start_row, n):
        for j in range(i+1, n):
            zz = z0.copy()
            zz[i], zz[j] = z0[i]+h, z0[j]+h
            f_pp = nll_at_z(zz)
            zz[j] = z0[j]-h
            f_pm = nll_at_z(zz)
            zz[i], zz[j] = z0[i]-h, z0[j]+h
            f_mp = nll_at_z(zz)
            zz[j] = z0[j]-h
            f_mm = nll_at_z(zz)
            H[i, j] = H[j, i] = (f_pp - f_pm - f_mp + f_mm) / (4.0*h*h)
        if CHECKPOINT_HESSIAN:
            np.savez(checkpoint_file, H=H, z_hat=z0, step=h,
                     nll=f0, next_row=i+1)
        elapsed = (perf_counter() - t_start)/60.0
        print(f"  Completed row {i+1:2d}/{n}; elapsed {elapsed:.1f} min", flush=True)

    H = (H + H.T)/2.0
    return H, gradient, (perf_counter() - t_start)/60.0


# Delta-method derivatives d(original parameter)/d(optimization coordinate).
# log: p = scale*exp(z) -> dp/dz = p
# fisher: p = tanh(z) -> dp/dz = 1-p**2
# identity: p = scale*z -> dp/dz = scale
jac_diag = np.array([
    p_hat[i] if kind == "log" else
    1.0 - p_hat[i]**2 if kind == "fisher" else
    SCALES[i]
    for i, kind in enumerate(TRANSFORMS)
], dtype=float)

hessian_outputs = {}
se_diagnostics = []
for h in HESSIAN_STEPS:
    H, grad, elapsed_minutes = central_hessian(z_hat, h)
    eigenvalues, eigenvectors = np.linalg.eigh(H)
    min_eig = float(eigenvalues[0])
    max_eig = float(eigenvalues[-1])
    is_pd = bool(min_eig > 0.0)
    cond = float(max_eig/min_eig) if is_pd else np.nan
    if is_pd:
        covariance_z = (eigenvectors / eigenvalues) @ eigenvectors.T
        covariance_z = (covariance_z + covariance_z.T)/2.0
        covariance_p = (jac_diag[:, None] * covariance_z) * jac_diag[None, :]
        covariance_p = (covariance_p + covariance_p.T)/2.0
        se_p = np.sqrt(np.maximum(np.diag(covariance_p), 0.0))
    else:
        covariance_p = None
        se_p = np.full(len(ALL_NAMES), np.nan)
        print(f"WARNING: Hessian at h={h:g} is NOT positive definite. "
              "No standard errors reported for this step.")
    if is_pd and cond > 1e12:
        print(f"WARNING: Hessian condition number is large ({cond:.3g}). "
              "Interpret standard errors cautiously.")
    hessian_outputs[h] = dict(H=H, gradient=grad, se=se_p,
                              covariance_p=covariance_p, pd=is_pd)
    se_diagnostics.append({
        "Hessian_step": h,
        "Number_of_parameters": len(ALL_NAMES),
        "Likelihood_evaluations": 1+2*len(ALL_NAMES)+2*len(ALL_NAMES)*(len(ALL_NAMES)-1),
        "Recomputed_NLL": recomputed_nll,
        "Saved_NLL": saved_nll,
        "NLL_difference": nll_difference,
        "Max_absolute_numerical_gradient": float(np.max(np.abs(grad))),
        "Min_Hessian_eigenvalue": min_eig,
        "Max_Hessian_eigenvalue": max_eig,
        "Hessian_positive_definite": is_pd,
        "Hessian_condition_number": cond,
        "Runtime_minutes_this_run": elapsed_minutes,
        "SE_status": "Calculated" if is_pd else "Unavailable: Hessian not positive definite"
    })

main = hessian_outputs[PRIMARY_H]
main_se = main["se"]
se_table = pd.DataFrame({
    "parameter": ALL_NAMES,
    "stage2_estimate": p_hat,
    "standard_error": main_se,
    "transformation": TRANSFORMS,
    "finite_difference_step": PRIMARY_H,
    "SE_status": ("Model-based inverse numerical Hessian" if main["pd"]
                  else "Unavailable: Hessian not positive definite")
})
# Spot measurement error is FIXED at 1e-6: no estimated sampling uncertainty.
se_table = pd.concat([se_table, pd.DataFrame([{
    "parameter": "FX_spot_measurement_sd",
    "stage2_estimate": SPOT_MEAS_SD,
    "standard_error": np.nan,
    "transformation": "fixed",
    "finite_difference_step": np.nan,
    "SE_status": "Fixed, not estimated"
}])], ignore_index=True)

# Add an SE column to the ORIGINAL Parameters sheet, preserving all other columns.
se_by_name = dict(zip(ALL_NAMES, main_se))
original_parameters["stage2_standard_error"] = (
    original_parameters["parameter"].map(se_by_name)
)

# Make a one-time backup before touching the original workbook.
backup_file = RESULTS_FILE.with_name("Full_Model_Results_backup_before_SE.xlsx")
if not backup_file.exists():
    copy2(RESULTS_FILE, backup_file)
    print(f"Backup created: {backup_file}")

# 'mode=a' is CRUCIAL: the other sheets are retained rather than overwritten.
# Close the Excel workbook before running this block in Spyder.
with pd.ExcelWriter(RESULTS_FILE, engine="openpyxl", mode="a",
                    if_sheet_exists="replace") as writer:
    original_parameters.to_excel(writer, sheet_name="Parameters", index=False)
    se_table.to_excel(writer, sheet_name="Standard Errors", index=False)
    pd.DataFrame(se_diagnostics).to_excel(
        writer, sheet_name="SE Diagnostics", index=False)
    pd.DataFrame(main["H"], index=ALL_NAMES, columns=ALL_NAMES).to_excel(
        writer, sheet_name="SE Hessian")
    # Always replace this sheet, so an earlier covariance is never left stale.
    covariance_to_save = (main["covariance_p"] if main["covariance_p"] is not None
                          else np.full((len(ALL_NAMES), len(ALL_NAMES)), np.nan))
    pd.DataFrame(covariance_to_save, index=ALL_NAMES,
                 columns=ALL_NAMES).to_excel(
        writer, sheet_name="SE Covariance")
    if len(HESSIAN_STEPS) > 1:
        comparison_df = pd.DataFrame({
            "parameter": ALL_NAMES,
            **{f"SE_h_{h:g}": hessian_outputs[h]["se"]
               for h in HESSIAN_STEPS}
        })
        comparison_df.to_excel(writer, sheet_name="SE Step Comparison", index=False)

print("\n" + "="*72)
print("STANDARD ERROR CALCULATION COMPLETE - NO RE-ESTIMATION")
print("="*72)
print(se_table[["parameter", "stage2_estimate", "standard_error"]]
      .to_string(index=False, float_format="%.8g"))
print("\nHessian diagnostics:")
print(pd.DataFrame(se_diagnostics).to_string(index=False))
print(f"\nUpdated workbook: {RESULTS_FILE}")
print("Original optimization, RMSE, diagnostics and daily-data sheets preserved.")
