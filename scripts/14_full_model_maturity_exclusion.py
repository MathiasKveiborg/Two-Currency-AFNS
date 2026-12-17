"""Full Model 3 maturity exclusions: reestimate all 41 free parameters.
Only selected FX forwards are removed from the likelihood and filter.
All original maturities are evaluated. No Hessian or figures.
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

SCRIPT_DIR = PROJECT_ROOT / 'results' / 'Maturity Exclusion' / 'CIP full'

OUTPUT_DIR = SCRIPT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
SPOT_MEAS_SD = 1e-6  # Fixed measurement SD for observed log spot
ORIGINAL_FILE = PROJECT_ROOT / "results" / "Full model 3" / "Full_Model_Results.xlsx"
RESULTS_FILE = OUTPUT_DIR / "Full_Model_Maturity_Exclusion_Results.xlsx"
DAILY_FILE = OUTPUT_DIR / "Full_Model_Maturity_Exclusion_Filtered_Data.xlsx"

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
def kalman(p, details=False, keep=None):
    sys = build_system(p)
    H_all, c_all = sys["H"], sys["c"]
    if keep is None:
        keep = np.arange(N_OBS)
    H, c = H_all[keep], c_all[keep]
    n_obs = len(keep)
    theta, phi, Q = sys["theta"], sys["phi"], sys["Q"]
    meas_var = sys["meas_var"][keep]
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

    for t, obs in enumerate(Y[:, keep]):
        pred_y = c + H @ x
        innovation = obs - pred_y
        F = (H @ V) @ H.T
        F.flat[::n_obs+1] += meas_var
        chol = cho_factor(F, lower=True, check_finite=False)
        solved = cho_solve(chol, innovation, check_finite=False)
        ll_t = 0.5 * (n_obs * LOG2PI +
                      2. * np.log(np.diag(chol[0])).sum() +
                      innovation @ solved)
        nll += ll_t
        gain = cho_solve(chol, H @ V, check_finite=False).T
        if details:
            predicted_states[t] = x
            predicted_values[t] = c_all + H_all @ x
            innovations[t] = Y[t] - predicted_values[t]
            innovation_sd[t] = np.sqrt(np.diag(H_all @ V @ H_all.T) + sys["meas_var"])
            ll_contributions[t] = -ll_t
        x = x + gain @ innovation
        IKH = I - gain @ H
        V = IKH @ V @ IKH.T + (gain * meas_var[None, :]) @ gain.T
        V = 0.5 * (V + V.T)
        if details:
            filtered_states[t] = x
            filtered_values[t] = c_all + H_all @ x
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

def safe_nll(p, keep=None):
    try:
        return kalman(p, keep=keep)
    except (ValueError, FloatingPointError, OverflowError,
            np.linalg.LinAlgError, ZeroDivisionError):
        return PENALTY

# 7. Load original final estimates and verify original likelihood
saved = pd.read_excel(ORIGINAL_FILE, sheet_name='Parameters')
if saved['parameter'].duplicated().any():
    raise ValueError('Duplicate saved parameter names.')
p0 = saved.set_index('parameter')['stage2_estimate'].reindex(ALL_NAMES).to_numpy(float)
if not np.isfinite(p0).all():
    raise ValueError('Missing or invalid original parameters.')
opt = pd.read_excel(ORIGINAL_FILE, sheet_name='Stage2 Optimization')
saved_nll = float(opt.loc[opt.Statistic.eq('Negative log likelihood'), 'Value'].iloc[0])
original = kalman(p0, details=True)
print(f'Original NLL: {original["nll"]:.9f}; saved: {saved_nll:.9f}')
if abs(original['nll'] - saved_nll) > 1e-3:
    raise RuntimeError('Original likelihood does not match saved Full Model 3.')

# 8. Diagnostics on the complete original maturity grid
parameters = {'Original': p0}
outputs = {'Original': original}
optimization = []
keeps = {'Original': np.arange(N_OBS),
         'Reduced A': np.delete(np.arange(N_OBS), [28]),
         'Reduced B': np.delete(np.arange(N_OBS), [28, 29])}

def metrics(values):
    premium = values[:, 28:42] - values[:, 42:43]
    ann = premium / TAU
    cip = ann - values[:, :14] + values[:, 14:28]
    return {'US SOFR yields': values[:, :14],
            'Euro-area ESTR yields': values[:, 14:28],
            'Log exchange rate': values[:, 42:43],
            'Log forward premiums': premium,
            'Annualized log forward premiums': ann,
            'Log-CIP deviations': cip * TAU,
            'Annualized log-CIP deviations': cip}

units = dict(zip(metrics(Y), ['bp','bp','log x 10000','log x 10000','bp','log x 10000','bp']))
market = metrics(Y)
groups = {'All maturities': slice(None), '1M': slice(0,1),
          '3M': slice(1,2), '6M and above': slice(2,None)}

def daily(values, columns):
    df = pd.DataFrame(values, columns=columns)
    df.insert(0, 'Date', dates)
    return df

def save_outputs():
    overall, maturity, grouped, convexity, validation = [], [], [], [], []
    for name, out in outputs.items():
        fitted = metrics(out['filtered_values'])
        predicted = metrics(out['predicted_values'])
        p = parameters[name]
        adjustment = out['system']['A_FX'] / TAU
        for states, m in [(out['filtered_states'], fitted), (out['predicted_states'], predicted)]:
            direct = states[:,6:9] @ ns_loadings(p[27]).T + adjustment
            if np.max(np.abs(direct - m['Annualized log-CIP deviations'])) > 1e-10:
                raise RuntimeError('CIP identity failed.')
        for variable, observed in market.items():
            ef = observed - fitted[variable]
            ep = observed[1:] - predicted[variable][1:]
            def row(sl):
                return {'Model': name, 'Variable': variable, 'Unit': units[variable],
                        'Filtered_RMSE': 1e4*np.sqrt(np.mean(ef[:,sl]**2)),
                        'OneStep_RMSE': 1e4*np.sqrt(np.mean(ep[:,sl]**2))}
            overall.append(row(slice(None)))
            if observed.shape[1] == 14:
                for j, mat in enumerate(LABELS):
                    maturity.append(dict(row(slice(j,j+1)), Maturity=mat))
                for group, sl in groups.items():
                    grouped.append(dict(row(sl), Evaluation_set=group))
        convexity.extend({'Model': name, 'Maturity': mat, 'Annualized_bp': 1e4*a}
                         for mat,a in zip(LABELS, adjustment))
        validation.append({'Model':name,'Dates':T,'Observables':len(keeps[name]),
                           'OneStep_dates':T-1,'NLL':out['nll'],
                           'Min_eigenvalue_omega':np.linalg.eigvalsh(out['system']['omega']).min()})
    with pd.ExcelWriter(RESULTS_FILE, engine='openpyxl') as w:
        pd.DataFrame({'Parameter': ALL_NAMES+['FX_spot_measurement_sd'],
                      **{k:np.r_[v,SPOT_MEAS_SD] for k,v in parameters.items()}}).to_excel(w,sheet_name='Parameters',index=False)
        pd.DataFrame(optimization).to_excel(w,sheet_name='Optimization',index=False)
        pd.DataFrame(overall).to_excel(w,sheet_name='Overall RMSE',index=False)
        pd.DataFrame(maturity).to_excel(w,sheet_name='RMSE by Maturity',index=False)
        pd.DataFrame(grouped).to_excel(w,sheet_name='RMSE by Group',index=False)
        pd.DataFrame(convexity).to_excel(w,sheet_name='Convexity bp',index=False)
        pd.DataFrame(validation).to_excel(w,sheet_name='Validation',index=False)
        corrections.to_excel(w,sheet_name='FX Corrections',index=False)
        for name,out in outputs.items():
            cov = out['system']['omega']; sd = np.sqrt(np.diag(cov))
            pd.DataFrame(cov,index=STATE_NAMES,columns=STATE_NAMES).to_excel(w,sheet_name='Cov '+name)
            pd.DataFrame(cov/np.outer(sd,sd),index=STATE_NAMES,columns=STATE_NAMES).to_excel(w,sheet_name='Corr '+name)
    with pd.ExcelWriter(DAILY_FILE, engine='openpyxl') as w:
        daily(Y,OBS_NAMES).to_excel(w,sheet_name='Observed Data',index=False)
        daily(market['Annualized log-CIP deviations'],LABELS).to_excel(w,sheet_name='Observed CIP annualized',index=False)
        for name,out in outputs.items():
            for key, suffix, cols in [('filtered_states','States',STATE_NAMES),('predicted_states','Pred States',STATE_NAMES),('filtered_values','Fitted',OBS_NAMES),('predicted_values','Predicted',OBS_NAMES)]:
                daily(out[key],cols).to_excel(w,sheet_name=name+' '+suffix,index=False)
            daily(Y-out['filtered_values'],OBS_NAMES).to_excel(w,sheet_name=name+' Errors',index=False)
            daily(metrics(out['filtered_values'])['Annualized log-CIP deviations'],LABELS).to_excel(w,sheet_name=name+' CIP annualized',index=False)
    print(pd.DataFrame(overall).to_string(index=False),flush=True)
    print(f'Saved {RESULTS_FILE} and {DAILY_FILE}',flush=True)

save_outputs()
# 9. Reestimate each reduced model independently from the original optimum
for name in ['Reduced A','Reduced B']:
    keep = keeps[name]
    def objective(z):
        try:
            return safe_nll(from_z(z), keep=keep)
        except (ValueError, FloatingPointError, OverflowError):
            return PENALTY
    z0 = to_z(p0)
    initial = objective(z0)
    if initial >= PENALTY:
        raise RuntimeError('Invalid starting likelihood.')
    start = perf_counter()
    iteration = [0]
    def callback(z):
        iteration[0] += 1
        if iteration[0] % 10 == 0:
            print(f'{name}: iteration {iteration[0]}, NLL {objective(z):.6f}, elapsed {(perf_counter()-start)/60:.1f} min',flush=True)
    print(f'\n{name}: {len(keep)} observations; 41 free parameters; initial NLL {initial:.6f}',flush=True)
    result = minimize(objective,z0,method='L-BFGS-B',jac='3-point',options=OPTIONS_STAGE2,callback=callback)
    elapsed = (perf_counter()-start)/60
    if not np.isfinite(result.fun) or result.fun >= PENALTY:
        raise RuntimeError(f'{name}: invalid final likelihood.')
    p = from_z(result.x)
    out = kalman(p,details=True,keep=keep)
    if abs(out['nll']-result.fun)>1e-5:
        raise RuntimeError('Diagnostic likelihood mismatch.')
    parameters[name] = p
    outputs[name] = out
    optimization.append({'Model':name,'Success':bool(result.success),'Message':str(result.message),
                         'Dates':T,'Observables':len(keep),'Free parameters':41,
                         'Initial negative logL':initial,'Final negative logL':result.fun,
                         'Iterations':result.nit,'Function evaluations':result.nfev,
                         'Max absolute transformed gradient':np.max(np.abs(result.jac)),
                         'Runtime minutes':elapsed})
    print(optimization[-1],flush=True)
    if not result.success:
        print('WARNING: optimizer did not report convergence.',flush=True)
    save_outputs()
print('FULL MODEL MATURITY EXCLUSIONS COMPLETE',flush=True)



# 
# =============================================================================
# 10. MATURITY EXCLUSION WITH FIXED YIELD MEASUREMENT ERRORS
# =============================================================================

name = 'Fixed Yield SD'
keep = keeps['Reduced B'].copy()

# Fix the two yield measurement standard deviations
fixed_names = [
    'US_measurement_sd',
    'EU_measurement_sd'
]

fixed_idx = np.array([
    ALL_NAMES.index(param) for param in fixed_names
])

free_idx = np.array([
    j for j in range(len(ALL_NAMES))
    if j not in fixed_idx
])

assert len(free_idx) == 39

# Original full model estimates in transformed space
z_original = to_z(p0)

# Starting values for the 39 free parameters
z0_fixed = z_original[free_idx].copy()


def expand_z(z_free):
    """
    Reconstruct the full transformed parameter vector,
    keeping the two yield measurement SDs fixed.
    """
    z_full = z_original.copy()
    z_full[free_idx] = z_free
    return z_full


def objective_fixed(z_free):
    try:
        p_full = from_z(expand_z(z_free))
        return safe_nll(p_full, keep=keep)

    except (ValueError, FloatingPointError, OverflowError):
        return PENALTY


# Initial likelihood
initial_fixed = objective_fixed(z0_fixed)

if initial_fixed >= PENALTY:
    raise RuntimeError('Invalid starting likelihood.')

print('\nFIXED YIELD MEASUREMENT SD ESTIMATION')
print(f'Observables: {len(keep)}')
print(f'Free parameters: {len(free_idx)}')
print(f'Initial NLL: {initial_fixed:.9f}')

print('\nFixed parameters:')

for j in fixed_idx:
    print(f'{ALL_NAMES[j]} = {p0[j]:.9f}')

# =============================================================================
# OPTIMIZATION
# =============================================================================

start_fixed = perf_counter()
iteration_fixed = [0]


def callback_fixed(z_free):

    iteration_fixed[0] += 1

    if iteration_fixed[0] % 10 == 0:

        elapsed = (perf_counter() - start_fixed) / 60

        print(
            f'{name}: iteration {iteration_fixed[0]}, '
            f'NLL {objective_fixed(z_free):.6f}, '
            f'elapsed {elapsed:.1f} min',
            flush=True
        )


result_fixed = minimize(
    objective_fixed,
    z0_fixed,
    method='L-BFGS-B',
    jac='3-point',
    options=OPTIONS_STAGE2,
    callback=callback_fixed
)

elapsed_fixed = (perf_counter() - start_fixed) / 60

if (
    not np.isfinite(result_fixed.fun)
    or result_fixed.fun >= PENALTY
):
    raise RuntimeError('Invalid final likelihood.')

# Reconstruct the full parameter vector
p_fixed = from_z(expand_z(result_fixed.x))

# Verify that the fixed parameters have not changed
np.testing.assert_allclose(
    p_fixed[fixed_idx],
    p0[fixed_idx],
    rtol=1e-12,
    atol=1e-15
)

# Run Kalman filter with full diagnostics
out_fixed = kalman(
    p_fixed,
    details=True,
    keep=keep
)

if abs(out_fixed['nll'] - result_fixed.fun) > 1e-5:
    raise RuntimeError('Diagnostic likelihood mismatch.')

# =============================================================================
# STORE RESULTS
# =============================================================================

parameters[name] = p_fixed
outputs[name] = out_fixed
keeps[name] = keep

# Avoid duplicate optimization rows if the cell is rerun
optimization[:] = [
    row for row in optimization
    if row['Model'] != name
]

optimization.append({
    'Model': name,
    'Success': bool(result_fixed.success),
    'Message': str(result_fixed.message),
    'Dates': T,
    'Observables': len(keep),
    'Free parameters': len(free_idx),
    'Initial negative logL': initial_fixed,
    'Final negative logL': result_fixed.fun,
    'Iterations': result_fixed.nit,
    'Function evaluations': result_fixed.nfev,
    'Max absolute transformed gradient':
        np.max(np.abs(result_fixed.jac)),
    'Runtime minutes': elapsed_fixed,
    'Fixed parameters': ', '.join(fixed_names)
})

print(optimization[-1], flush=True)

if not result_fixed.success:
    print(
        'WARNING: optimizer did not report convergence.',
        flush=True
    )

# =============================================================================
# SAVE NEW EXCEL FILES
# =============================================================================

# Preserve original output paths
previous_results_file = RESULTS_FILE
previous_daily_file = DAILY_FILE

RESULTS_FILE = (
    OUTPUT_DIR /
    'Full_Model_Fixed_Yield_SD_Results.xlsx'
)

DAILY_FILE = (
    OUTPUT_DIR /
    'Full_Model_Fixed_Yield_SD_Filtered_Data.xlsx'
)

try:
    save_outputs()

finally:
    # Restore original output paths
    RESULTS_FILE = previous_results_file
    DAILY_FILE = previous_daily_file

print('\nFIXED YIELD SD ESTIMATION COMPLETE', flush=True)
