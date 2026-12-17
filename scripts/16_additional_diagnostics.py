"""Reproduce the additional reported diagnostics from saved estimation outputs.

No optimization or Kalman filter rerun is required. Filtered-state updates are
shock proxies, not observed structural innovations. All correlations exclude
the first observation, for which there is no preceding filtered state.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
MATS = ["1M", "3M", "6M", "9M"] + [f"{i}Y" for i in range(1, 11)]
FACTORS = ["Level", "Slope", "Curvature"]
STATE_NAMES = [f"{m}_{f}" for m in ("US", "EU", "B") for f in ("L", "S", "C")] + ["Log_Spot"]
DATES = pd.date_range("2010-01-01", "2025-12-26", freq="7D")


def series(book, sheet, columns):
    frame = pd.read_excel(book, sheet_name=sheet, usecols=["Date", *columns])
    frame["Date"] = pd.to_datetime(frame["Date"])
    frame = frame.set_index("Date").sort_index()[columns]
    if not frame.index.equals(DATES) or not np.isfinite(frame.to_numpy(float)).all():
        raise ValueError(f"Unexpected data in {book}, {sheet}")
    return frame


def ou_updates(states, parameters):
    """X[t|t] - E[X[t] | X[t-1|t-1]], using estimated diagonal OU drift."""
    kappa = parameters[["kappa_L", "kappa_S", "kappa_C"]].to_numpy(float)
    theta = parameters[["theta_L", "theta_S", "theta_C"]].to_numpy(float)
    prediction = theta + np.exp(-kappa / 52) * (states.to_numpy()[:-1] - theta)
    return pd.DataFrame(states.to_numpy()[1:] - prediction,
                        index=states.index[1:], columns=states.columns)


def individual_yield_correlations(root):
    updates = []
    for market, folder, prefix in [("US", "US SOFR", "SOFR"),
                                    ("EU", "EU ESTR", "ESTR")]:
        book = root / "Single Country Estimations" / "M1" / "M1a" / folder / f"{prefix}_M1a_Model_Diagnostics.xlsx"
        p = pd.read_excel(book, sheet_name="Parameters").set_index("Parameter")["Estimate"]
        states = series(book, "Filtered_Factors", [f"{f}_filtered" for f in FACTORS])
        states.columns = [f"{market} {f}" for f in FACTORS]
        updates.append(ou_updates(states, p))
    return pd.concat(updates, axis=1).corr()


def standalone_basis_correlations(root):
    folder = root / "CIP Estimation" / "V2"
    p = pd.read_excel(folder / "CIP_V2_Results.xlsx", sheet_name="Parameters").set_index("Parameter")["Estimate"]
    states = series(folder / "CIP_V2_Diagnostics.xlsx", "Filtered Factors", FACTORS)
    return ou_updates(states, p).corr()


def exchange_rate_correlations(root):
    book = root / "Full model 3" / "Full_Model_Daily_Data.xlsx"
    filtered = series(book, "Filtered States", STATE_NAMES)
    predicted = series(book, "Predicted States", STATE_NAMES)
    updates = (filtered - predicted).iloc[1:]
    result = pd.DataFrame(index=["Level", "Slope", "Level+Slope", "Curvature"],
                          columns=["US", "EU", "US-EU", "Basis"], dtype=float)
    for label, factors in [("Level", ["L"]), ("Slope", ["S"]),
                           ("Level+Slope", ["L", "S"]), ("Curvature", ["C"])]:
        us, eu, basis = [updates[[f"{m}_{f}" for f in factors]].sum(axis=1)
                         for m in ("US", "EU", "B")]
        for col, proxy in zip(result.columns, [us, eu, us - eu, basis]):
            result.loc[label, col] = updates["Log_Spot"].corr(proxy)
    return result


def spot_unit_root_test(root):
    from statsmodels.tsa.stattools import adfuller
    spot = series(root / "Full model 3" / "Full_Model_Daily_Data.xlsx",
                  "Observed Data", ["Log_Spot"])["Log_Spot"]
    # Classical Dickey-Fuller regression with intercept and no augmented lags.
    stat, p, lag, n, critical = adfuller(spot, maxlag=0, regression="c", autolag=None)
    return pd.DataFrame([{"Specification": "Constant, no lagged differences",
                          "Test statistic": stat, "p-value": p,
                          "Lagged differences": lag, "Observations": n,
                          **{f"Critical {k}": v for k, v in critical.items()}}])


def yield_error_diagnostics(root):
    """Maturity-exclusion diagnostics for the retained 6M+ maturities."""
    folder = root / "Maturity Exclusion" / "CIP full"
    rows = []
    mats = MATS[2:]
    columns = [f"{m}_{t}" for m in ("US", "EU") for t in mats]
    for name in ("Original", "Reduced A", "Reduced B", "Fixed Yield SD"):
        file = ("Full_Model_Fixed_Yield_SD_Filtered_Data.xlsx" if name == "Fixed Yield SD"
                else "Full_Model_Maturity_Exclusion_Filtered_Data.xlsx")
        errors = series(folder / file, name + " Errors", columns)
        us, eu = [errors[[f"{m}_{t}" for t in mats]].to_numpy().ravel()
                  for m in ("US", "EU")]
        rows.append({"Model": name, "US RMSE (bp)": 10000*np.sqrt(np.mean(us**2)),
                     "EU RMSE (bp)": 10000*np.sqrt(np.mean(eu**2)),
                     "Yield differential RMSE (bp)": 10000*np.sqrt(np.mean((us-eu)**2)),
                     "Correlation": np.corrcoef(us, eu)[0, 1]})
    return pd.DataFrame(rows)


def main(root=ROOT):
    tables = {"Individual yield correlations": individual_yield_correlations(root),
              "Standalone basis correlations": standalone_basis_correlations(root),
              "FX shock correlations": exchange_rate_correlations(root),
              "Dickey Fuller test": spot_unit_root_test(root),
              "Yield exclusion diagnostics": yield_error_diagnostics(root)}
    destination = root / "Additional Diagnostics"
    destination.mkdir(parents=True, exist_ok=True)
    file = destination / "Additional_Diagnostics.xlsx"
    with pd.ExcelWriter(file, engine="openpyxl") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=name.endswith("correlations"))
            print(f"\n{name}\n{table.round(6).to_string()}")
    print(f"Saved {file}")


if __name__ == "__main__":
    main()
