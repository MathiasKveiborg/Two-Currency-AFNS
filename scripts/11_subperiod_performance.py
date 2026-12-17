"""
SUBPERIOD ANALYSIS: M1 Two Country, standalone CIP V2, and Full Model 3.

Reads SAVED diagnostics only. Does not re-estimate any model or rerun a filter.
CIP V2 and Full Model 3 already include the deterministic FX convexity
adjustment in their saved fitted and predicted values. Do not add it again.
Produces one Excel workbook with full-sample and subperiod RMSE/ACF results.

Run this complete file in Spyder. Required: numpy, pandas, scipy, openpyxl.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# =============================================================================
# 1. INPUT / OUTPUT PATHS AND SUBPERIODS
# =============================================================================

# The environment override is optional and is only useful for testing.
ROOT = Path(os.environ.get(
    "SPECIALE_OUTPUT_ROOT",
    str(PROJECT_ROOT / 'results')
))

M1_FILE = (ROOT / "Two Country Estimation" / "M1 Two Country"
           / "M1_Two_Country_Diagnostics.xlsx")
CIP_FILE = ROOT / "CIP Estimation" / "V2" / "CIP_V2_Diagnostics.xlsx"
FULL_FILE = ROOT / "Full model 3" / "Full_Model_Daily_Data.xlsx"

OUTPUT_DIR = ROOT / "Subperiod analysis"
OUTPUT_FILE = OUTPUT_DIR / "Subperiod_Analysis.xlsx"

PERIODS = [
    ("Full sample", "2010-01-01", "2025-12-26"),
    ("2010-2015", "2010-01-01", "2015-12-31"),
    ("2016-2020", "2016-01-01", "2020-12-31"),
    ("2021-2025", "2021-01-01", "2025-12-26"),
]

MATURITY_YEARS = {
    "1M": 1/12, "3M": 1/4, "6M": 1/2, "9M": 3/4,
    "1Y": 1., "2Y": 2., "3Y": 3., "4Y": 4., "5Y": 5.,
    "6Y": 6., "7Y": 7., "8Y": 8., "9Y": 9., "10Y": 10.
}
MATS = list(MATURITY_YEARS)
TAU = np.array(list(MATURITY_YEARS.values()), dtype=float)
ACF_LAGS = 10
ALPHA = 0.05

for file in (M1_FILE, CIP_FILE, FULL_FILE):
    if not file.is_file():
        raise FileNotFoundError(
            f"Required diagnostics workbook not found:\n{file}\n"
            "Check the paths in Section 1. No estimation is required."
        )

# =============================================================================
# 2. READ DATED MATRICES WITH EXPLICIT COLUMN AND DATE VALIDATION
# =============================================================================

def read_matrix(path, sheet, columns):
    df = pd.read_excel(path, sheet_name=sheet)
    df.columns = df.columns.astype(str).str.strip()
    required = ["Date", *columns]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"{path.name} / {sheet}: missing columns {missing}")
    df = df[required].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="raise").dt.normalize()
    if df["Date"].isna().any() or df["Date"].duplicated().any():
        raise ValueError(f"{path.name} / {sheet}: missing/duplicate dates")
    df = df.sort_values("Date").set_index("Date")
    df.index.name = "Date"
    df = df.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(f"{path.name} / {sheet}: non-finite observations")
    return df

# All series must use exactly the same calendar to make comparisons meaningful.
reference_dates = read_matrix(CIP_FILE, "Observed decimal", MATS).index
if not reference_dates.is_monotonic_increasing:
    raise ValueError("The reference dates are not sorted")
if len(reference_dates) < 3:
    raise ValueError("Too few observations")


def aligned(df, label):
    if not df.index.equals(reference_dates):
        raise ValueError(
            f"Dates do not match across models: {label}. "
            "The script does not silently merge or drop dates."
        )
    return df


def load(path, sheet, columns):
    return aligned(read_matrix(path, sheet, columns), f"{path.name} / {sheet}")

# =============================================================================
# 3. COLLECT ERRORS FROM THE THREE EXISTING MODELS
# =============================================================================

# Each registered dataset holds observed-minus-fitted errors and one-step errors
# in the FINAL reporting unit. No refiltering or re-estimation is performed.
datasets = []


def register(model, variable, unit, filtered_errors, one_step_errors,
             source, scale=1.0):
    if not filtered_errors.index.equals(one_step_errors.index):
        raise ValueError(f"Date mismatch: {model}, {variable}")
    if list(filtered_errors.columns) != list(one_step_errors.columns):
        raise ValueError(f"Maturity/variable mismatch: {model}, {variable}")
    filt = filtered_errors.to_numpy(dtype=float) * scale
    pred = one_step_errors.to_numpy(dtype=float) * scale
    if not np.isfinite(filt).all() or not np.isfinite(pred).all():
        raise ValueError(f"Non-finite errors: {model}, {variable}")
    datasets.append(dict(
        model=model, variable=variable, unit=unit,
        columns=list(filtered_errors.columns), filtered=filt, one_step=pred,
        source=source
    ))

# A. Six-factor M1 Two Country: errors/innovations are ALREADY in bp.
m1_us_f = load(M1_FILE, "US Errors bp", MATS)
m1_us_p = load(M1_FILE, "US Innovations bp", MATS)
m1_eu_f = load(M1_FILE, "EU Errors bp", MATS)
m1_eu_p = load(M1_FILE, "EU Innovations bp", MATS)
register("M1 Two Country", "SOFR", "bp", m1_us_f, m1_us_p,
         "US Errors bp / US Innovations bp")
register("M1 Two Country", "ESTR", "bp", m1_eu_f, m1_eu_p,
         "EU Errors bp / EU Innovations bp")

# B. Standalone CIP V2: annualized decimal CIP deviations.
# Saved errors already account for A_FX(tau)/tau.
cip_f = load(CIP_FILE, "Filtered Errors decimal", MATS)
cip_p = load(CIP_FILE, "Innovations decimal", MATS)
register("Standalone CIP V2", "CIP annualized", "bp", cip_f, cip_p,
         "Filtered Errors decimal / Innovations decimal", scale=10000.)

# Nonannualized log CIP error = maturity (years) x annualized CIP error.
cip_f_log = cip_f.mul(TAU, axis=1)
cip_p_log = cip_p.mul(TAU, axis=1)
register("Standalone CIP V2", "CIP log", "log x 10000",
         cip_f_log, cip_p_log, "Annualized errors multiplied by tau",
         scale=10000.)

# C. Full Model 3: yields in decimal; FX data in log levels.
# Saved forward errors already account for A_FX(tau).
full_cols = (["US_" + m for m in MATS] +
             ["EU_" + m for m in MATS] +
             ["F_" + m for m in MATS] + ["Log_Spot"])
full_f = load(FULL_FILE, "Filtered Errors", full_cols)
full_p = load(FULL_FILE, "Innovations", full_cols)

for variable, cols, unit in [
    ("SOFR", ["US_" + m for m in MATS], "bp"),
    ("ESTR", ["EU_" + m for m in MATS], "bp"),
    ("FX forwards", ["F_" + m for m in MATS], "log x 10000"),
    ("FX spot", ["Log_Spot"], "log x 10000"),
]:
    f = full_f[cols].copy()
    p = full_p[cols].copy()
    # Use comparable maturity names in the output, not the source prefixes.
    f.columns = MATS if len(cols) == 14 else ["Spot"]
    p.columns = list(f.columns)
    register("Full Model", variable, unit, f, p,
             "Filtered Errors / Innovations", scale=10000.)

# CIP is an implied variable in Full Model 3, not a direct measurement.
# Saved annualized CIP = basis loadings @ basis states + A_FX(tau)/tau.
# Saved nonannualized CIP = tau * annualized CIP.
# Its one-step errors are market CIP minus predicted CIP (not Kalman innovations).
full_cip_market_ann = load(FULL_FILE, "CIP Market Annualized", MATS)
full_cip_filt_ann = load(FULL_FILE, "CIP Filtered Annualized", MATS)
full_cip_pred_ann = load(FULL_FILE, "CIP Predicted Annualized", MATS)
register("Full Model", "CIP annualized", "bp",
         full_cip_market_ann - full_cip_filt_ann,
         full_cip_market_ann - full_cip_pred_ann,
         "CIP Market/Filtered/Predicted Annualized", scale=10000.)

full_cip_market_log = load(FULL_FILE, "CIP Market Log", MATS)
full_cip_filt_log = load(FULL_FILE, "CIP Filtered Log", MATS)
full_cip_pred_log = load(FULL_FILE, "CIP Predicted Log", MATS)
register("Full Model", "CIP log", "log x 10000",
         full_cip_market_log - full_cip_filt_log,
         full_cip_market_log - full_cip_pred_log,
         "CIP Market/Filtered/Predicted Log", scale=10000.)

# =============================================================================
# 4. CONSISTENCY CHECKS ACROSS MODELS
# =============================================================================

m1_us_observed = load(M1_FILE, "US Observed", MATS)
m1_eu_observed = load(M1_FILE, "EU Observed", MATS)
full_observed = load(FULL_FILE, "Observed Data", full_cols)
cip_observed = load(CIP_FILE, "Observed decimal", MATS)

checks = []


def add_check(name, difference, unit, tolerance):
    checks.append(dict(
        Check=name, Max_Absolute_Difference=float(difference), Unit=unit,
        Tolerance=float(tolerance), Status="OK" if difference <= tolerance else "CHECK"
    ))

add_check("SOFR observed: M1 vs Full Model",
          10000. * np.max(np.abs(m1_us_observed.to_numpy() -
                    full_observed[["US_" + m for m in MATS]].to_numpy())),
          "bp", 0.0001)
add_check("ESTR observed: M1 vs Full Model",
          10000. * np.max(np.abs(m1_eu_observed.to_numpy() -
                    full_observed[["EU_" + m for m in MATS]].to_numpy())),
          "bp", 0.0001)
add_check("Market annualized CIP: Standalone vs Full Model",
          10000. * np.max(np.abs(cip_observed.to_numpy() -
                                     full_cip_market_ann.to_numpy())),
          "bp", 0.0001)

# =============================================================================
# 5. RMSE, LAG-ONE ACF AND LJUNG-BOX DIAGNOSTICS
# =============================================================================


def rmse(a):
    return float(np.sqrt(np.mean(np.square(a)))) if a.size else np.nan


def acf1(a):
    """Sample lag-1 ACF: demean once; divide by full demeaned sum of squares."""
    x = np.asarray(a, dtype=float)
    if len(x) < 3:
        return np.nan
    x = x - x.mean()
    den = float(np.dot(x, x))
    return float(np.dot(x[1:], x[:-1]) / den) if den > 0 else np.nan


def ljung_box_pvalue(a, lags=10):
    """Ljung-Box Q(lags) on raw one-step errors; no parameter df adjustment."""
    x = np.asarray(a, dtype=float)
    n = len(x)
    if n <= lags:
        return np.nan
    x = x - x.mean()
    den = float(np.dot(x, x))
    if den <= 0:
        return np.nan
    r = np.array([np.dot(x[k:], x[:-k]) / den
                  for k in range(1, lags + 1)], dtype=float)
    q = n * (n + 2.) * np.sum(r**2 / (n - np.arange(1, lags + 1)))
    return float(chi2.sf(q, lags))


overall_rmse_rows = []
by_mat_rmse_rows = []
overall_acf_rows = []
by_mat_acf_rows = []
period_counts = []

for period_name, start, end in PERIODS:
    period_mask = np.asarray((reference_dates >= pd.Timestamp(start)) &
                             (reference_dates <= pd.Timestamp(end)))
    # Only the FIRST observation of the ENTIRE sample is excluded.
    # Do not discard the first date of each later subperiod.
    pred_mask = period_mask.copy()
    pred_mask[0] = False
    n_filt, n_pred = int(period_mask.sum()), int(pred_mask.sum())
    if n_filt < 3 or n_pred < 3:
        raise ValueError(f"Too few observations in period {period_name}")
    period_counts.append(dict(
        Period=period_name, Start=start, End=end,
        Filtered_N_dates=n_filt, OneStep_N_dates=n_pred
    ))
    bound = 1.96 / np.sqrt(n_pred)

    for data in datasets:
        model, variable, unit = data["model"], data["variable"], data["unit"]
        filt = data["filtered"][period_mask, :]
        pred = data["one_step"][pred_mask, :]
        names = data["columns"]

        overall_rmse_rows.append(dict(
            Model=model, Variable=variable, Period=period_name, Unit=unit,
            Maturities=len(names), Filtered_N_dates=n_filt,
            OneStep_N_dates=n_pred,
            Filtered_RMSE=rmse(filt), OneStep_RMSE=rmse(pred)
        ))

        acfs = []
        lb_ps = []
        for j, maturity in enumerate(names):
            filt_j, pred_j = filt[:, j], pred[:, j]
            by_mat_rmse_rows.append(dict(
                Model=model, Variable=variable, Period=period_name,
                Maturity=maturity, Unit=unit,
                Filtered_N=n_filt, OneStep_N=n_pred,
                Filtered_RMSE=rmse(filt_j), OneStep_RMSE=rmse(pred_j),
                Filtered_Mean_Error=float(filt_j.mean()),
                OneStep_Mean_Error=float(pred_j.mean())
            ))
            acf = acf1(pred_j)
            pval = ljung_box_pvalue(pred_j, ACF_LAGS)
            acfs.append(acf)
            lb_ps.append(pval)
            by_mat_acf_rows.append(dict(
                Model=model, Variable=variable, Period=period_name,
                Maturity=maturity, OneStep_N=n_pred,
                ACF1=acf, Abs_ACF1=abs(acf),
                Reference_95=bound, Outside_95=(bool(abs(acf) > bound) if np.isfinite(acf) else None),
                Ljung_Box_Lags=ACF_LAGS, Ljung_Box_pvalue=pval,
                LB_Reject_5pct=(bool(pval < ALPHA) if np.isfinite(pval) else None)
            ))

        acfs = np.asarray(acfs, dtype=float)
        lb_ps = np.asarray(lb_ps, dtype=float)
        acfs_valid = acfs[np.isfinite(acfs)]
        lb_valid = lb_ps[np.isfinite(lb_ps)]
        overall_acf_rows.append(dict(
            Model=model, Variable=variable, Period=period_name,
            Maturities=len(names), OneStep_N=n_pred,
            ACF_Evaluable=len(acfs_valid), LB_Evaluable=len(lb_valid),
            Mean_ACF1=float(np.mean(acfs_valid)) if len(acfs_valid) else np.nan,
            Mean_Abs_ACF1=float(np.mean(np.abs(acfs_valid))) if len(acfs_valid) else np.nan,
            Max_Abs_ACF1=float(np.max(np.abs(acfs_valid))) if len(acfs_valid) else np.nan,
            Reference_95=bound,
            N_Outside_95=int(np.sum(np.abs(acfs_valid) > bound)),
            Share_Outside_95=(float(np.mean(np.abs(acfs_valid) > bound))
                              if len(acfs_valid) else np.nan),
            N_LB_Reject_5pct=int(np.sum(lb_valid < ALPHA)),
            Share_LB_Reject_5pct=(float(np.mean(lb_valid < ALPHA))
                                  if len(lb_valid) else np.nan)
        ))

overall_rmse_df = pd.DataFrame(overall_rmse_rows)
by_mat_rmse_df = pd.DataFrame(by_mat_rmse_rows)
overall_acf_df = pd.DataFrame(overall_acf_rows)
by_mat_acf_df = pd.DataFrame(by_mat_acf_rows)

# Side-by-side table: each model/variable has filtered and one-step RMSEs
# for the full sample and the three subperiods.
comparison_rows = []
for data in datasets:
    rows = overall_rmse_df.loc[
        (overall_rmse_df.Model == data["model"]) &
        (overall_rmse_df.Variable == data["variable"])
    ].set_index("Period")
    record = {"Model": data["model"], "Variable": data["variable"],
              "Unit": data["unit"]}
    for period_name, _, _ in PERIODS:
        record[period_name + " Filtered RMSE"] = rows.at[period_name, "Filtered_RMSE"]
        record[period_name + " OneStep RMSE"] = rows.at[period_name, "OneStep_RMSE"]
    comparison_rows.append(record)
comparison_df = pd.DataFrame(comparison_rows)

# =============================================================================
# 6. DOCUMENTATION AND SINGLE-WORKBOOK EXPORT
# =============================================================================

method_rows = [
    ("Purpose", "Subperiod diagnostics from SAVED full-sample estimates; no model re-estimation or Kalman refiltering."),
    ("Periods", "Full sample 2010-2025; 2010-2015; 2016-2020; 2021-2025 (inclusive)."),
    ("Filtered RMSE", "sqrt(mean((observed - filtered)^2)), pooled across dates and maturities for overall RMSE."),
    ("One-step RMSE", "sqrt(mean((observed - one-step prediction)^2)), pooled across dates and maturities."),
    ("Burn-in convention", "Exclude the first date of the FULL sample from every one-step RMSE, ACF and Ljung-Box calculation."),
    ("Subperiod boundary", "Keep the first observation of 2016-2020 and 2021-2025; predictions use the original full-sample filter history."),
    ("Lag-one ACF", "Sum((e_t-mean)*(e_(t-1)-mean)) / sum((e_t-mean)^2), calculated within each period."),
    ("ACF reference", "Approximate 95% zero-autocorrelation bounds: +/-1.96/sqrt(number of one-step observations)."),
    ("Ljung-Box", "Lag 10, chi-square(10) p-value, no parameter degrees-of-freedom correction; computed within each period."),
    ("Overall ACF", "Mean/mean absolute/max absolute of maturity-specific ACF1, not the ACF of pooled error values; constant series are excluded from ACF summaries."),
    ("SOFR / ESTR units", "Basis points (10,000 times the decimal yield error)."),
    ("CIP annualized units", "Basis points (10,000 times the annualized log CIP deviation error)."),
    ("CIP log units", "Nonannualized log CIP deviation error multiplied by 10,000; NOT basis points."),
    ("FX units", "Log FX forward / log spot error multiplied by 10,000; NOT basis points."),
    ("Standalone CIP log", "Derived from annualized CIP errors by multiplying each maturity by tau in years."),
    ("Full Model CIP", "Market CIP minus filtered/predicted model-implied CIP, including the deterministic FX convexity adjustment. These one-step errors are NOT direct Kalman innovations."),
    ("Model versions", "M1 Two Country (unchanged), standalone CIP V2, and Full Model 3. Both CIP V2 and Full Model 3 include the FX convexity adjustment in the saved diagnostics; no adjustment is added in this script."),
    ("M1 source", str(M1_FILE)),
    ("Standalone CIP source", str(CIP_FILE)),
    ("Full Model source", str(FULL_FILE)),
    ("Output", str(OUTPUT_FILE)),
]
methodology_df = pd.DataFrame(method_rows, columns=["Item", "Definition / source"])
period_counts_df = pd.DataFrame(period_counts)
data_checks_df = pd.DataFrame(checks)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sheets = [
    ("Overall RMSE", overall_rmse_df),
    ("RMSE by Maturity", by_mat_rmse_df),
    ("Overall ACF", overall_acf_df),
    ("ACF by Maturity", by_mat_acf_df),
    ("Full Sample Comparison", comparison_df),
    ("Period Counts", period_counts_df),
    ("Data Checks", data_checks_df),
    ("Methodology", methodology_df),
]

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    for sheet_name, frame in sheets:
        frame.to_excel(writer, sheet_name=sheet_name, index=False)
        ws = writer.sheets[sheet_name]
        ws.freeze_panes = "D2" if sheet_name not in (
            "Period Counts", "Data Checks", "Methodology") else "A2"
        ws.auto_filter.ref = ws.dimensions
        ws.sheet_view.showGridLines = False

        header_fill = PatternFill("solid", fgColor="17365D")
        header_font = Font(name="Aptos", size=10, color="FFFFFF", bold=True)
        body_font = Font(name="Aptos", size=10)
        alt_fill = PatternFill("solid", fgColor="F2F6FA")
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 32

        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = body_font
                if cell.row % 2 == 0:
                    cell.fill = alt_fill
                if isinstance(cell.value, float):
                    cell.number_format = "0.0000"

        for col_num, header_cell in enumerate(ws[1], start=1):
            header = str(header_cell.value)
            col_letter = get_column_letter(col_num)
            if sheet_name == "Methodology":
                width = 29 if col_num == 1 else 110
            elif sheet_name == "Data Checks":
                width = 53 if col_num == 1 else 22
            elif header == "Model":
                width = 21
            elif header == "Variable":
                width = 19
            elif header == "Period":
                width = 16
            elif header == "Unit":
                width = 18
            elif header == "Maturity":
                width = 13
            elif header in ("Start", "End"):
                width = 15
            else:
                width = min(30, max(15, len(header) + 3))
            ws.column_dimensions[col_letter].width = width

        if sheet_name == "Methodology":
            for row in ws.iter_rows(min_row=2):
                row[1].alignment = Alignment(wrap_text=True, vertical="top")
                ws.row_dimensions[row[0].row].height = 31

print("\n" + "=" * 78)
print("SUBPERIOD ANALYSIS COMPLETED (NO RE-ESTIMATION)")
print("=" * 78)
print("\nObservation counts:")
print(period_counts_df.to_string(index=False))
print("\nData consistency checks:")
print(data_checks_df.to_string(index=False))
if (data_checks_df["Status"] != "OK").any():
    print("WARNING: One or more observed series differ between models. Review Data Checks.")
print("\nOverall RMSE (full sample):")
print(overall_rmse_df.loc[overall_rmse_df.Period.eq("Full sample")].to_string(index=False))
print(f"\nSaved single workbook to:\n{OUTPUT_FILE}")
