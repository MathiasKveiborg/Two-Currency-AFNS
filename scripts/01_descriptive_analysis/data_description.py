"""Prepare the market data and reproduce the descriptive statistics and PCA.

Run from any working directory:
    python scripts/01_descriptive_analysis/data_description.py

Use --input and --output to override the default paths. The original source
workbook is never modified. The final figures are generated separately.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


# 1. Sample, maturity grid and file locations

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data" / "260922 Bloomberg data.xlsx"
OUTPUT_DIR = ROOT / "results" / "01_descriptive_analysis"

MATURITY_YEARS = {
    "1M": 1 / 12, "3M": 3 / 12, "6M": 6 / 12, "9M": 9 / 12,
    "1Y": 1.0, "2Y": 2.0, "3Y": 3.0, "4Y": 4.0,
    "5Y": 5.0, "6Y": 6.0, "7Y": 7.0, "8Y": 8.0,
    "9Y": 9.0, "10Y": 10.0,
}
MATURITIES = list(MATURITY_YEARS)
SAMPLE_START = pd.Timestamp("2010-01-01")
SAMPLE_END = pd.Timestamp("2025-12-26")
FORWARD_POINT_DIVISOR = 10000.0
CORRECTIONS = [
    ("2010-01-08", "6Y", "5Y", "7Y"),
    ("2010-08-06", "8Y", "7Y", "9Y"),
    ("2010-04-02", "8Y", "7Y", "9Y"),
]


# 2. Market data preparation

def load_sheet(input_file, sheet_name, required_columns):
    """Read, sort and restrict the original market observations."""
    frame = pd.read_excel(input_file, sheet_name=sheet_name)
    frame.columns = [str(col).strip() for col in frame.columns]
    missing = [col for col in ["Date", *required_columns]
               if col not in frame.columns]
    if missing:
        raise ValueError(f"{sheet_name}: missing columns {missing}")
    frame = frame[["Date", *required_columns]].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    if frame["Date"].duplicated().any():
        raise ValueError(f"{sheet_name}: duplicate dates")
    for col in required_columns:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    frame = frame.loc[
        frame["Date"].between(SAMPLE_START, SAMPLE_END)
    ].sort_values("Date").reset_index(drop=True)
    return frame


def align_market_data(*frames):
    """Use the common weekly sample in all three Bloomberg sheets."""
    common_dates = set.intersection(*(set(f["Date"]) for f in frames))
    aligned = [
        f.loc[f["Date"].isin(common_dates)]
        .sort_values("Date").reset_index(drop=True)
        for f in frames
    ]
    expected = pd.date_range(SAMPLE_START, SAMPLE_END, freq="7D")
    for frame in aligned:
        if not pd.DatetimeIndex(frame["Date"]).equals(expected):
            raise ValueError("Expected 835 consecutive weekly observation dates.")
        if not np.isfinite(frame.drop(columns="Date").to_numpy(float)).all():
            raise ValueError("Missing or non-finite market observations.")
    return aligned


def correct_forward(frame, date, target, lower, upper):
    """Interpolate neighboring maturities' weekly log changes, in place."""
    date = pd.Timestamp(date)
    matches = frame.index[frame["Date"].eq(date)]
    if len(matches) != 1:
        raise ValueError(f"Correction date {date.date()} not uniquely present")
    t = int(matches[0])
    if t == 0:
        raise ValueError("Cannot correct first observation using weekly changes")
    a, b, c = (MATURITY_YEARS[k] for k in (lower, target, upper))
    weight_lower = (c - b) / (c - a)
    weight_upper = (b - a) / (c - a)
    g_lower = np.log(frame.at[t, lower] / frame.at[t - 1, lower])
    g_upper = np.log(frame.at[t, upper] / frame.at[t - 1, upper])
    original = float(frame.at[t, target])
    corrected = float(frame.at[t - 1, target] *
                      np.exp(weight_lower * g_lower + weight_upper * g_upper))
    frame.at[t, target] = corrected
    return {"Date": date, "Maturity": target,
            "Original_forward": original, "Corrected_forward": corrected}


def bootstrap_zcbs(df_rates):
    """Bootstrap discount factors from decimal OIS par swap rates."""
    out = pd.DataFrame({"Date": df_rates["Date"].copy()})
    for maturity in MATURITIES[:5]:
        tau = MATURITY_YEARS[maturity]
        out[maturity] = 1.0 / (1.0 + tau * df_rates[maturity])
    for n in range(2, 11):
        maturity = f"{n}Y"
        previous_sum = sum(out[f"{i}Y"] for i in range(1, n))
        swap_rate = df_rates[maturity]
        out[maturity] = ((1.0 - swap_rate * previous_sum) /
                         (1.0 + swap_rate))
    if (out[MATURITIES] <= 0).any().any():
        raise ValueError("Nonpositive discount factor encountered")
    return out


def zcb_to_yields(zcbs):
    """Convert discount factors to continuously compounded decimal yields."""
    yields = zcbs.copy()
    for maturity, tau in MATURITY_YEARS.items():
        yields[maturity] = -np.log(zcbs[maturity]) / tau
    return yields


def prepare_market_data(input_file):
    us_pct, eu_pct, fx_raw = align_market_data(
        load_sheet(input_file, "SOFR OIS", MATURITIES),
        load_sheet(input_file, "ESTR OIS", MATURITIES),
        load_sheet(input_file, "FX data", ["Spot", *MATURITIES]),
    )

    # Bloomberg par swap rates are quoted in percentage units.
    us_rates, eu_rates = us_pct.copy(), eu_pct.copy()
    us_rates[MATURITIES] = us_rates[MATURITIES] / 100.0
    eu_rates[MATURITIES] = eu_rates[MATURITIES] / 100.0
    us_yields = zcb_to_yields(bootstrap_zcbs(us_rates))
    eu_yields = zcb_to_yields(bootstrap_zcbs(eu_rates))

    # Spot and outright forwards are quoted in USD per EUR.
    fx = fx_raw.copy()
    fx[MATURITIES] = (
        fx_raw[MATURITIES].div(FORWARD_POINT_DIVISOR)
        .add(fx_raw["Spot"], axis=0)
    )
    if (fx[["Spot", *MATURITIES]] <= 0).any().any():
        raise ValueError("Spot and outright forward FX rates must be positive")
    correction_log = pd.DataFrame([
        correct_forward(fx, *spec) for spec in CORRECTIONS
    ])

    # Log CIP deviation = log(F/S) - tau * (y_US - y_EU).
    log_cip = pd.DataFrame({"Date": fx["Date"].copy()})
    annualized_cip = log_cip.copy()
    for maturity, tau in MATURITY_YEARS.items():
        log_forward_premium = np.log(fx[maturity] / fx["Spot"])
        deviation = (
            log_forward_premium - tau *
            (us_yields[maturity] - eu_yields[maturity])
        )
        log_cip[maturity] = deviation
        annualized_cip[maturity] = deviation / tau

    return {
        "US_Par_Swaps": us_pct,
        "EU_Par_Swaps": eu_pct,
        "FX_Spot": fx[["Date", "Spot"]],
        "FX_Forwards": fx[["Date", *MATURITIES]],
        "US_Zero_Coupon": us_yields,
        "EU_Zero_Coupon": eu_yields,
        "Log_CIP": log_cip,
        "Annualized_Log_CIP": annualized_cip,
        "FX_Corrections": correction_log,
    }


# 3. Descriptive statistics

def descriptive_table(frame, columns, multiplier=1.0, include_signs=False):
    """One row per maturity; sample standard deviation (ddof=1)."""
    rows = []
    for col in columns:
        x = (pd.to_numeric(frame[col], errors="coerce") * multiplier)
        x = x.replace([np.inf, -np.inf], np.nan).dropna()
        if x.empty:
            raise ValueError(f"No valid observations for {col}")
        row = {
            "Maturity": col,
            "N": int(x.count()),
            "Mean": x.mean(),
            "Std_dev": x.std(ddof=1),
            "Min": x.min(),
            "P25": x.quantile(0.25),
            "Median": x.median(),
            "P75": x.quantile(0.75),
            "Max": x.max(),
        }
        if include_signs:
            row["Positive_pct"] = 100 * (x > 0).mean()
            row["Negative_pct"] = 100 * (x < 0).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def descriptive_statistics(market):
    return {
        "US_Par_Swaps": descriptive_table(market["US_Par_Swaps"], MATURITIES),
        "EU_Par_Swaps": descriptive_table(market["EU_Par_Swaps"], MATURITIES),
        "FX_Spot": descriptive_table(market["FX_Spot"], ["Spot"]),
        "FX_Forwards": descriptive_table(market["FX_Forwards"], MATURITIES),
        "US_Zero_Coupon": descriptive_table(
            market["US_Zero_Coupon"], MATURITIES, multiplier=100),
        "EU_Zero_Coupon": descriptive_table(
            market["EU_Zero_Coupon"], MATURITIES, multiplier=100),
        "Log_CIP": descriptive_table(
            market["Log_CIP"], MATURITIES, multiplier=10000, include_signs=True),
        "Annualized_Log_CIP": descriptive_table(
            market["Annualized_Log_CIP"], MATURITIES,
            multiplier=10000, include_signs=True),
    }


# 4. Principal component analysis on demeaned levels (no standardization)

def covariance_pca(frame, maturities, scale, reference=None):
    """Return the leading three eigenvectors and their explained variance."""
    X = frame[maturities].to_numpy(dtype=float) * scale
    if not np.isfinite(X).all():
        raise ValueError("Missing or non-finite PCA observations")
    X_centered = X - X.mean(axis=0)
    covariance = np.cov(X_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    explained = eigenvalues[:3] / eigenvalues.sum() * 100
    loadings = eigenvectors[:, :3].T.copy()

    if reference is None:
        # Orient level, slope and curvature as in the original script.
        signs = np.ones(3)
        if np.mean(loadings[0]) < 0:
            signs[0] = -1
        if loadings[1, 0] - loadings[1, -1] < 0:
            signs[1] = -1
        mid = len(maturities) // 2
        endpoint_mean = (loadings[2, 0] + loadings[2, -1]) / 2
        if loadings[2, mid] - endpoint_mean < 0:
            signs[2] = -1
        loadings *= signs[:, None]
    else:
        # Align the reduced-maturity eigenvectors with the unrestricted PCA.
        common_idx = [MATURITIES.index(m) for m in maturities]
        for j in range(3):
            if np.dot(loadings[j], reference[j, common_idx]) < 0:
                loadings[j] *= -1

    return {"loadings": loadings, "explained": explained,
            "eigenvalues": eigenvalues, "maturities": list(maturities)}


def pca_analysis(market):
    specs = [
        ("US zero-coupon yields", "US_Zero_Coupon", 100),
        ("Euro-area zero-coupon yields", "EU_Zero_Coupon", 100),
        ("Annualized log CIP deviations", "Annualized_Log_CIP", 10000),
    ]
    results, rows = {}, []
    for name, sheet, scale in specs:
        result = covariance_pca(market[sheet], MATURITIES, scale)
        results[name] = result
        explained = result["explained"]
        rows.append({
            "Term structure": name,
            "PC1 (%)": explained[0],
            "PC2 (%)": explained[1],
            "PC3 (%)": explained[2],
            "Cum. PC2 (%)": explained[:2].sum(),
            "Cum. PC3 (%)": explained[:3].sum(),
        })

    full = results["Annualized log CIP deviations"]
    robustness = {"All maturities": full}
    for name, excluded in {
        "Excluding 1M": ["1M"],
        "Excluding 1M and 3M": ["1M", "3M"],
    }.items():
        maturities = [m for m in MATURITIES if m not in excluded]
        robustness[name] = covariance_pca(
            market["Annualized_Log_CIP"], maturities, 10000,
            reference=full["loadings"],
        )

    summary = pd.DataFrame(rows)
    comparison = pd.DataFrame({
        "Component": ["PC1", "PC2", "PC3", "Cumulative PC3"],
        **{f"{name} (%)": [*result["explained"], result["explained"].sum()]
           for name, result in robustness.items()},
    })
    return summary, comparison, results, robustness


# 5. Export the tables used in the thesis and the prepared market observations

SHEET_DESCRIPTIONS = {
    "US_Par_Swaps": "US par swap rates (%); standard deviation in percentage points",
    "EU_Par_Swaps": "EU par swap rates (%); standard deviation in percentage points",
    "FX_Spot": "EUR/USD spot exchange rate (USD per EUR)",
    "FX_Forwards": "EUR/USD outright forward exchange rates (USD per EUR)",
    "US_Zero_Coupon": "US continuously compounded zero-coupon yields (%)",
    "EU_Zero_Coupon": "EU continuously compounded zero-coupon yields (%)",
    "Log_CIP": "Nonannualized log CIP deviations (basis points)",
    "Annualized_Log_CIP": "Annualized log CIP deviations (basis points)",
    "FX_Corrections": "Corrected using interpolated weekly log changes of neighboring maturities",
    "PCA_Explained_Variance": "Covariance PCA of demeaned term-structure levels; explained variance in percent",
    "CIP_PCA_Robustness": "Covariance PCA of demeaned term-structure levels; explained variance in percent",
}


def export_descriptives(path, tables):
    """Keep the original table sheet names and row-4 headers."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False, startrow=3)
            ws = writer.sheets[name]
            ws["A1"] = name.replace("_", " ")
            ws["A1"].font = Font(name="Aptos", size=15, bold=True, color="17365D")
            ws["A2"] = SHEET_DESCRIPTIONS[name]
            ws["A2"].font = Font(name="Aptos", size=10, italic=True, color="666666")
            for cell in ws[4]:
                cell.fill = PatternFill(fill_type="solid", fgColor="17365D")
                cell.font = Font(name="Aptos", bold=True, color="FFFFFF")
                cell.alignment = Alignment(horizontal="center")
            for row in ws.iter_rows(min_row=5):
                for cell in row:
                    if name == "FX_Corrections" and cell.column == 1:
                        cell.number_format = "dd-mm-yyyy"
                    elif isinstance(cell.value, (float, int)):
                        cell.number_format = (
                            "0" if ws.cell(4, cell.column).value == "N"
                            else "0.000000" if name == "FX_Corrections"
                            else "0.000"
                        )
            for col in ws.columns:
                width = max(16, len(str(col[3].value)) + 2)
                if col[0].column == 1:
                    width = 34 if name == "PCA_Explained_Variance" else 24
                ws.column_dimensions[get_column_letter(col[0].column)].width = width
            ws.freeze_panes = "B5"
            ws.auto_filter.ref = f"A4:{get_column_letter(ws.max_column)}{ws.max_row}"


def main(input_file=INPUT_FILE, output_dir=OUTPUT_DIR):
    input_file = Path(input_file)
    output_dir = Path(output_dir)
    market = prepare_market_data(input_file)
    tables = descriptive_statistics(market)
    summary, comparison, _, _ = pca_analysis(market)
    tables["FX_Corrections"] = market["FX_Corrections"]
    tables["PCA_Explained_Variance"] = summary
    tables["CIP_PCA_Robustness"] = comparison

    output_dir.mkdir(parents=True, exist_ok=True)
    descriptive_file = output_dir / "Descriptive_Statistics.xlsx"
    export_descriptives(descriptive_file, tables)

    # Export prepared observations separately for reproducibility. These are
    # derived from proprietary input data and must not be committed to Git.
    market_file = output_dir / "Prepared_Market_Data.xlsx"
    with pd.ExcelWriter(market_file, engine="openpyxl") as writer:
        for name, frame in market.items():
            frame.to_excel(writer, sheet_name=name, index=False)

    print(f"Common sample: {SAMPLE_START.date()} to {SAMPLE_END.date()}")
    print(f"Weekly observations: {len(market['US_Zero_Coupon'])}")
    print("\nPCA explained variance (%)")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nCIP PCA sensitivity to short maturities")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved {descriptive_file}")
    print(f"Saved {market_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    main(args.input, args.output)
