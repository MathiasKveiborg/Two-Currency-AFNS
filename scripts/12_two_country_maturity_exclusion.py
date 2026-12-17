import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
ROOT = PROJECT_ROOT / 'results'

M1A_DIR = ROOT / "Single Country Estimations" / "M1" / "M1a"

SOFR_FILE = M1A_DIR / "US SOFR" / "SOFR_M1a_Model_Diagnostics.xlsx"
ESTR_FILE = M1A_DIR / "EU ESTR" / "ESTR_M1a_Model_Diagnostics.xlsx"
OUTPUT_DIR = ROOT / "Maturity Exclusion" / "Two Country"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ORIGINAL_FILE = ROOT / "Two Country Estimation" / "M1 Two Country" / "M1_Two_Country_Stage2_Results.xlsx"
RESULTS_FILE = OUTPUT_DIR / "Two_Country_Maturity_Exclusion_Results.xlsx"
STATES_FILE = OUTPUT_DIR / "Two_Country_Maturity_Exclusion_Filtered_Data.xlsx"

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
def load_market(path, market):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {market} M1a diagnostics: {path}")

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

    return obs


obs_us = load_market(SOFR_FILE, "SOFR")
obs_eu = load_market(ESTR_FILE, "ESTR")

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
STATE_NAMES = ["US_Level", "US_Slope", "US_Curvature", "EU_Level", "EU_Slope", "EU_Curvature"]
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

# Load the final unrestricted Stage 2 estimates, not the Stage 1 estimates.
par = pd.read_excel(ORIGINAL_FILE, sheet_name="Parameters")
par = par.set_index("parameter", verify_integrity=True)["estimate"]
p_original = par.reindex(ALL_NAMES).to_numpy(dtype=float)
if not np.isfinite(p_original).all():
    raise ValueError("Missing or invalid original Stage 2 estimates.")
z_original = stage2_to_z(p_original)

# Build the full measurement system, then subset only the filter inputs.
def model_matrices(p):
    us, eu, rho = p[:12], p[12:24], p[24:]
    if not np.isfinite(p).all() or np.any(np.abs(p[[11,23,24,25,26]]) >= 1.-1e-12):
        raise ValueError("Invalid parameters")
    H = np.zeros((28, 6))
    H[:14,:3] = ns_loadings(us[0])
    H[14:,3:] = ns_loadings(eu[0])
    c = np.r_[-afns_A(us[0], us[7:10], us[11])/TAU,
              -afns_A(eu[0], eu[7:10], eu[11])/TAU]
    kappa = np.r_[us[1:4], eu[1:4]]
    theta = np.r_[us[4:7], eu[4:7]]
    phi = np.exp(-kappa * DELTA)
    ksum = kappa[:,None] + kappa[None,:]
    Su, Se = country_cholesky(us), country_cholesky(eu)
    S = np.zeros((6,6))
    S[:3,:3] = Su
    S[3:,:3] = Se @ np.diag(rho)
    S[3:,3:] = Se @ np.diag(np.sqrt(1.-rho**2))
    omega = S @ S.T
    Vinf = omega / ksum
    Q = Vinf * (-np.expm1(-ksum * DELTA))
    meas = np.r_[np.full(14,us[10]**2),np.full(14,eu[10]**2)]
    if not all(np.isfinite(a).all() for a in (H,c,theta,phi,Vinf,Q,meas)):
        raise ValueError("Nonfinite model matrices")
    return H,c,theta,phi,Vinf,Q,meas,omega


def kalman(z, inds, save=False):
    Hfull,cfull,theta,phi,V,Q,measfull,omega = model_matrices(stage2_from_z(z))
    H,c,meas = Hfull[inds],cfull[inds],measfull[inds]
    R = np.diag(meas)
    x = theta.copy()
    I = np.eye(6)
    nll = 0.
    if save:
        states = np.empty((T,6))
        fitted = np.empty((T,28))
    for t, obs in enumerate(Y[:,inds]):
        innovation = obs - c - H @ x
        F = H @ V @ H.T + R
        chol = cho_factor(F, lower=True, check_finite=False)
        solved = cho_solve(chol, innovation, check_finite=False)
        nll += .5*(len(inds)*LOG_2PI + 2.*np.log(np.diag(chol[0])).sum() + innovation @ solved)
        gain = cho_solve(chol,H @ V,check_finite=False).T
        x += gain @ innovation
        IKH = I - gain @ H
        V = IKH @ V @ IKH.T + (gain * meas[None,:]) @ gain.T
        if save:
            states[t] = x
            fitted[t] = cfull + Hfull @ x
        x = theta + phi*(x-theta)
        V = (phi[:,None]*V)*phi[None,:] + Q
    if not np.isfinite(nll):
        raise ValueError("Nonfinite likelihood")
    if save:
        return nll,states,fitted,omega
    return float(nll)


def objective(z, inds):
    try:
        return kalman(z,inds)
    except (ValueError,FloatingPointError,OverflowError,np.linalg.LinAlgError):
        return 1e100


def joint_indices(m):
    return np.r_[m,m+14]

# Reproduce the original model without re-estimating it.
all_m = np.arange(14)
grids = {"Reduced A": all_m[::2], "Reduced B": all_m[1::2]}
fits = {"Original": kalman(z_original, joint_indices(all_m), save=True)}
parameters = {"Original": p_original}
summary = []
original_opt = pd.read_excel(ORIGINAL_FILE, sheet_name="Optimization")
saved_nll = float(original_opt.set_index("statistic").loc["negative_log_likelihood","value"])
if not np.isclose(fits["Original"][0],saved_nll,rtol=0,atol=0.05):
    raise RuntimeError("Original likelihood not reproduced; check input files.")
print(f"Original likelihood reproduced: {-fits['Original'][0]:.9f}; dates: {T}")

for name,m in grids.items():
    inds = joint_indices(m)
    print(f"\n{name}: {[LABELS[i] for i in m]}", flush=True)
    start = time.perf_counter()
    initial = objective(z_original,inds)
    if initial >= 1e90:
        raise RuntimeError(f"Invalid starting likelihood for {name}")
    result = minimize(objective,z_original.copy(),args=(inds,),method="L-BFGS-B",jac="3-point",
                      options={"maxiter":2000,"maxfun":100000,"ftol":1e-12,"gtol":1e-5,"maxls":40})
    if not np.isfinite(result.fun) or result.fun >= 1e90:
        raise RuntimeError(f"Invalid optimization result for {name}")
    fits[name] = kalman(result.x,inds,save=True)
    if not np.isclose(fits[name][0],result.fun,rtol=0,atol=1e-5):
        raise RuntimeError(f"Likelihood check failed for {name}")
    parameters[name] = stage2_from_z(result.x)
    summary.append({"Model":name,"Success":bool(result.success),"Message":str(result.message),
                    "Dates":T,"Observables":len(inds),"Free parameters":27,
                    "Initial negative logL":initial,"Final negative logL":result.fun,
                    "Iterations":result.nit,"Function evaluations":result.nfev,
                    "Max absolute transformed gradient":np.max(np.abs(result.jac)),
                    "Runtime minutes":(time.perf_counter()-start)/60})
    print(summary[-1],flush=True)
    if not result.success:
        print("WARNING: optimizer did not report convergence; interpret results cautiously.")

# Filtered errors on the entire original grid, in basis points.
errors = {name: 10000.*(Y-fit[2]) for name,fit in fits.items()}
def rmse(e):
    return np.sqrt(np.mean(e**2))

maturity_rows, overall_rows, group_rows = [],[],[]
for country,offset in [("SOFR",0),("ESTR",14)]:
    cols = offset+all_m
    overall_rows.append({"Country":country, **{name:rmse(e[:,cols]) for name,e in errors.items()}})
    for j,label in enumerate(LABELS):
        maturity_rows.append({"Country":country,"Maturity":label,
                              "Retained A":j in grids["Reduced A"],"Retained B":j in grids["Reduced B"],
                              **{name:rmse(e[:,offset+j]) for name,e in errors.items()}})
    for name,m in grids.items():
        for group, g in [("Retained",m),("Excluded",np.setdiff1d(all_m,m))]:
            a = rmse(errors["Original"][:,offset+g]); b = rmse(errors[name][:,offset+g])
            group_rows.append({"Country":country,"Model":name,"Group":group,
                               "Maturities":", ".join(LABELS[i] for i in g),
                               "Original RMSE bp":a,"Restricted RMSE bp":b,"Change bp":b-a})

with pd.ExcelWriter(RESULTS_FILE,engine="openpyxl") as writer:
    pd.DataFrame({"Parameter":ALL_NAMES,**parameters}).to_excel(writer,sheet_name="Parameters",index=False)
    pd.DataFrame(summary).to_excel(writer,sheet_name="Optimization",index=False)
    pd.DataFrame(overall_rows).to_excel(writer,sheet_name="Overall RMSE bp",index=False)
    pd.DataFrame(maturity_rows).to_excel(writer,sheet_name="RMSE by Maturity bp",index=False)
    pd.DataFrame(group_rows).to_excel(writer,sheet_name="Retained and Excluded",index=False)
    for name,fit in fits.items():
        omega = fit[3]; sd = np.sqrt(np.diag(omega))
        corr = omega/np.outer(sd,sd)
        pd.DataFrame(corr,index=STATE_NAMES,columns=STATE_NAMES).to_excel(writer,sheet_name="Corr "+name)
        pd.DataFrame(omega,index=STATE_NAMES,columns=STATE_NAMES).to_excel(writer,sheet_name="Cov "+name)

def dated(arr,columns):
    df = pd.DataFrame(arr,columns=columns)
    df.insert(0,"Date",data["Date"].to_numpy())
    return df

yield_names = [c+"_"+m for c in ("US","EU") for m in LABELS]
with pd.ExcelWriter(STATES_FILE,engine="openpyxl",datetime_format="yyyy-mm-dd") as writer:
    dated(Y,yield_names).to_excel(writer,sheet_name="Observed Yields",index=False)
    for name,fit in fits.items():
        dated(fit[1],STATE_NAMES).to_excel(writer,sheet_name=name+" States",index=False)
        dated(fit[2],yield_names).to_excel(writer,sheet_name=name+" Fitted Yields",index=False)
        dated(errors[name],yield_names).to_excel(writer,sheet_name=name+" Errors bp",index=False)
print("\nOverall filtered RMSE (bp):")
print(pd.DataFrame(overall_rows).to_string(index=False))
print(f"Results: {RESULTS_FILE}\nFiltered data: {STATES_FILE}")
