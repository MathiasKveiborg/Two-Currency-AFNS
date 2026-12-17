"""
Generate all thesis figures, using final estimation outputs (no optimization).

Run in Spyder or from a terminal:
    python Thesis_Final_Plots.py

Default: read saved workbooks in results/, write vector PDFs to
    results/Thesis Plots
No source workbook is modified. The former PNG figure is also exported under
its existing name for LaTeX compatibility.

Optional command-line arguments:
    --root PATH             results directory
    --output PATH           Figure output folder
    --input-dir PATH        Flat folder with copies of the estimation workbooks
                            (including filenames with upload suffixes).
    --show                  Display figures as well as saving them (default).
    --no-show               Save figures without displaying them.

The maturity-exclusion figures read the unrounded saved estimation outputs.
Run the maturity exclusion scripts before generating the figures.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import argparse
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MaxNLocator

# %% 1. SETTINGS

ROOT = PROJECT_ROOT / 'results'
OUTPUT_FOLDER = ROOT / "Thesis Plots"

LABELS = ["1M", "3M", "6M", "9M"] + [f"{i}Y" for i in range(1, 11)]
TAU = np.array([1/12, 1/4, 1/2, 3/4, *range(1, 11)], dtype=float)
CAT = np.arange(len(LABELS))
SELECTED = ["3M", "1Y", "5Y", "10Y"]
SAMPLE_START = pd.Timestamp("2010-01-01")
SAMPLE_END = pd.Timestamp("2025-12-26")
DATE_LIM = (SAMPLE_START, pd.Timestamp("2026-01-01"))
BP = 10000.0
PCT = 100.0

# Dates are deliberately chosen to illustrate distinct curve shapes or fitting
# behavior; not a random or representative statistical sample.
RAW_DATES = ["2011-11-25", "2016-07-01", "2022-09-23", "2023-07-28"]
YIELD_FIT_DATES = ["2016-07-01", "2022-09-23"]
CIP_FIT_DATES = ["2017-12-15", "2020-03-27", "2022-04-22"]
CIP_TRADEOFF_DATE = "2022-04-22"

# Consistent visual identity. Observed = black; preliminary = blue;
# full model = orange. The raw-market comparisons use distinct market colors.
BLACK = "#222222"
BLUE = "#24649A"
ORANGE = "#D16B16"
TEAL = "#087E8B"
GREEN = "#30834E"
RED = "#B54149"
GRAY = "#777777"
PURPLE = "#775DA6"
US_COLOR, EU_COLOR = BLUE, TEAL
PRE, FULL = BLUE, ORANGE
LINE = 1.25
MARK = 3.0
FIG_W = 7.1       # inches: close to the thesis text width, consistent font size
SHOW = True

# Optional exact path overrides if you rearrange your folders.
OVERRIDES = {
    "daily": None,
    "full_results": None,
    "two_country": None,
    "cip_diagnostics": None,
    "cip_results": None,
    "two_exclusion": None,
    "cip_exclusion": None,
    "full_exclusion": None,
}

# %% 2. DATA LOADING AND VALIDATION

def locate(root, flat_dir, key, relative, optional=False):
    """Resolve exact paths first; accept upload copies in an explicit flat dir."""
    if OVERRIDES[key] is not None:
        p = Path(OVERRIDES[key])
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    p = root / relative
    if p.is_file():
        return p
    if flat_dir is not None:
        name = Path(relative).name
        exact = flat_dir / name
        if exact.is_file():
            return exact
        stem, suffix = Path(name).stem, Path(name).suffix
        pattern = re.compile(re.escape(stem) + r"\s*\((\d+)\)" + re.escape(suffix) + r"$")
        matches = [(int(m.group(1)), x) for x in flat_dir.glob(stem + "*" + suffix)
                   if (m := pattern.fullmatch(x.name))]
        if matches:
            return max(matches, key=lambda a: a[0])[1]
    if optional:
        return None
    raise FileNotFoundError(f"Missing {key}: {p}. Update OVERRIDES or --input-dir.")

def read_series(book, sheet, columns):
    d = pd.read_excel(book, sheet_name=sheet, usecols=["Date", *columns])
    d["Date"] = pd.to_datetime(d["Date"], errors="raise").dt.normalize()
    d = d.set_index("Date").sort_index().loc[SAMPLE_START:SAMPLE_END, columns]
    if not d.index.is_unique or not np.isfinite(d.to_numpy(dtype=float)).all():
        raise ValueError(f"Invalid data in {book.name}: {sheet}")
    return d

def read_curve(book, sheet, prefix=""):
    d = read_series(book, sheet, [prefix + m for m in LABELS])
    d.columns = LABELS
    return d

def load_data(root, flat_dir=None):
    paths = {
        key: locate(root, flat_dir, key, relative)
        for key, relative in {
            "daily": "Full model 3/Full_Model_Daily_Data.xlsx",
            "full_results": "Full model 3/Full_Model_Results.xlsx",
            "two_country": "Two Country Estimation/M1 Two Country/M1_Two_Country_Diagnostics.xlsx",
            "cip_diagnostics": "CIP Estimation/V2/CIP_V2_Diagnostics.xlsx",
            "cip_results": "CIP Estimation/V2/CIP_V2_Results.xlsx",
            "two_exclusion": "Maturity Exclusion/Two Country/Two_Country_Maturity_Exclusion_Filtered_Data.xlsx",
            "cip_exclusion": "Maturity Exclusion/CIP Standalone/CIP_Standalone_Maturity_Exclusion_Results.xlsx",
            "full_exclusion": "Maturity Exclusion/CIP full/Full_Model_Maturity_Exclusion_Results.xlsx",
        }.items()
    }
    for k, v in paths.items():
        print(f"{k}: {v}")
    daily, two, cip = paths["daily"], paths["two_country"], paths["cip_diagnostics"]
    # Load the actual output of the estimation, not the raw Bloomberg workbook:
    # observed bootstrapped yields and FX forwards already include corrections.
    d = {}
    for market in ("US", "EU"):
        d[market + "_obs"] = read_curve(daily, "Observed Data", market + "_")
        d[market + "_full"] = read_curve(daily, "Filtered Values", market + "_")
        d[market + "_pre"] = read_curve(two, market + " Fitted")
        obs2 = read_curve(two, market + " Observed")
        if not d[market + "_obs"].index.equals(obs2.index):
            raise ValueError(f"{market} observed dates differ")
        np.testing.assert_allclose(d[market + "_obs"], obs2, atol=1e-10, rtol=0)
    d["CIP_obs"] = read_curve(daily, "CIP Market Annualized")
    d["CIP_full"] = read_curve(daily, "CIP Filtered Annualized")
    d["CIP_pre"] = read_curve(cip, "Filtered Fit decimal")
    obs2 = read_curve(cip, "Observed decimal")
    if not d["CIP_obs"].index.equals(obs2.index):
        raise ValueError("CIP observed dates differ")
    np.testing.assert_allclose(d["CIP_obs"], obs2, atol=1e-10, rtol=0)
    for key, sheet in (("obs", "Observed Data"), ("full", "Filtered Values")):
        d["F_" + key] = read_curve(daily, sheet, "F_")
        d["spot_" + key] = read_series(daily, sheet, ["Log_Spot"])["Log_Spot"]
        d["premium_" + key] = d["F_" + key].sub(d["spot_" + key], axis=0)
        d["diff_" + key] = d["US_" + key] - d["EU_" + key]
        # Exact annualization of raw log premiums.
        d["premium_ann_" + key] = d["premium_" + key].div(TAU, axis=1)
        np.testing.assert_allclose(
            d["premium_ann_" + key] - d["diff_" + key], d["CIP_" + key],
            atol=1e-10, rtol=0)
    d["basis_pre"] = read_series(cip, "Filtered Factors", ["Level", "Slope", "Curvature"])
    d["basis_full"] = read_series(daily, "Filtered States", ["B_L", "B_S", "B_C"])
    d["basis_full"].columns = d["basis_pre"].columns
    # Filtered yield states in decimal units, aligned observation by observation.
    factor_names = ["Level", "Slope", "Curvature"]
    for market in ("US", "EU"):
        d[market + "_factors_pre"] = read_series(
            two, "Filtered Factors", [f"{market}_{f}" for f in factor_names]
        )
        d[market + "_factors_full"] = read_series(
            daily, "Filtered States", [f"{market}_{f}" for f in ("L", "S", "C")]
        )
        for model in ("pre", "full"):
            d[market + "_factors_" + model].columns = factor_names
    dates = d["US_obs"].index
    expected = pd.date_range(SAMPLE_START, SAMPLE_END, freq="7D")
    if not dates.equals(expected):
        raise ValueError("Expected consecutive weekly sample of 835 dates.")
    for key, x in d.items():
        if not x.index.equals(dates):
            raise ValueError(f"Misaligned dates: {key}")
    p = pd.read_excel(paths["full_results"], sheet_name="Parameters").set_index("parameter")["stage2_estimate"]
    pc = pd.read_excel(paths["cip_results"], sheet_name="Parameters").set_index("Parameter")["Estimate"]
    lam_pre = float(pc["lambda_b"])
    exclusion_lambdas = (
        float(pd.read_excel(paths["cip_exclusion"], sheet_name="Parameters").set_index("Parameter").loc["lambda_b", "Reduced B"]),
        float(pd.read_excel(paths["full_exclusion"], sheet_name="Parameters").set_index("Parameter").loc["B_lambda_b", "Reduced B"]),
    )
    for model in ("Reduced A", "Reduced B"):
        for market in ("US", "EU"):
            d[market + "_" + model] = read_curve(paths["two_exclusion"], model + " Fitted Yields", market + "_")
            if not d[market + "_" + model].index.equals(dates):
                raise ValueError(f"Misaligned maturity-exclusion dates: {model}, {market}")
    return d, dates, p, lam_pre, exclusion_lambdas

# %% 3. SHARED FIGURE STYLE AND HELPERS

def set_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": .7,
        "axes.edgecolor": BLACK,
        "xtick.major.width": .7,
        "ytick.major.width": .7,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
    })

def panel_grid(rows, cols, height, *, sharex=False, sharey=False, legend=False,
               bottom=.14, left=.105, right=.985, hspace=.40, wspace=.29):
    fig, axes = plt.subplots(rows, cols, figsize=(FIG_W, height),
                             sharex=sharex, sharey=sharey, squeeze=False)
    fig.subplots_adjust(left=left, right=right, bottom=bottom,
                        top=.875 if legend else .95, hspace=hspace, wspace=wspace)
    for ax in axes.flat:
        ax.grid(axis="y", color="#D4D4D4", lw=.55, alpha=.65)
        ax.set_axisbelow(True)
    return fig, axes

def zero(ax):
    ax.axhline(0, color="#777777", lw=.65, alpha=.8, zorder=1)

def panel(ax, title):
    ax.set_title(title, pad=5)

def series(ax, x, y, label, color, ls="-", marker=None, zorder=3, **kwargs):
    return ax.plot(x, y, label=label, color=color, linestyle=ls, lw=LINE,
                   marker=marker, markersize=MARK, zorder=zorder, **kwargs)[0]

def time_axis(ax):
    ax.set_xlim(*DATE_LIM)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

def maturity_axis(ax, end=10, node_data=True):
    """Calendar maturity in years, with proportional distances."""
    ticks = np.arange(0, end + .01, 2 if end == 10 else .5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlim(0, end + .12 if node_data else end)
    ax.tick_params(axis="x", labelrotation=0)
    ax.set_xlabel("Maturity (years)")

def category_axis(ax):
    """Equal spacing across observed maturity categories."""
    ax.set_xlim(-.3, len(LABELS)-.7)
    ax.set_xticks(CAT)
    ax.set_xticklabels(LABELS)
    ax.tick_params(axis="x", labelrotation=0, labelsize=8.5)
    ax.set_xlabel("Maturity")

def shared_legend(fig, ax, ncol=3, **kwargs):
    handles, labels = ax.get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .995),
                        ncol=ncol, frameon=False, handlelength=2.5,
                        columnspacing=1.25, **kwargs)
    # Reserve sufficient space above the panels for legends of one or two rows.
    # Work in normalized figure coordinates, including the rendered panel titles.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bottom = legend.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y0
    panel_top = max(
        max(a.get_position().y1,
            a.title.get_window_extent(renderer).transformed(fig.transFigure.inverted()).y1)
        for a in fig.axes
    )
    gap = .07 / fig.get_figheight()
    overlap = panel_top + gap - legend_bottom
    if overlap > 0:
        fig.subplots_adjust(top=fig.subplotpars.top - overlap)

def save(fig, folder, name, legacy_png=False):
    dest = folder / (name + ".pdf")
    fig.savefig(dest, bbox_inches="tight", pad_inches=.045)
    if legacy_png:
        fig.savefig(folder / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=.045)
    print(f"Saved {dest.name}")
    if SHOW:
        plt.show(block=False)
    else:
        plt.close(fig)

def rmse(a, b, axis=0):
    return BP * np.sqrt(np.mean((np.asarray(a) - np.asarray(b))**2, axis=axis))

def date_title(date):
    return pd.Timestamp(date).strftime("%d %b %Y").lstrip("0")

def ns(lam, tau):
    tau = np.asarray(tau, dtype=float)
    z = lam * tau
    slope = np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0)
    return np.column_stack([np.ones_like(z), slope, slope - np.exp(-z)])

# %% 4. PCA (same covariance PCA and signs as the descriptive script)

def pca(frame):
    X = frame.to_numpy(dtype=float)
    X = X - X.mean(axis=0)
    eig, vec = np.linalg.eigh(np.cov(X, rowvar=False))
    order = np.argsort(eig)[::-1]
    eig, load = eig[order], vec[:, order[:3]].T.copy()
    if load[0].mean() < 0:
        load[0] *= -1
    if load[1, 0] < load[1, -1]:
        load[1] *= -1
    if load[2, load.shape[1]//2] < (load[2, 0] + load[2, -1])/2:
        load[2] *= -1
    return load, 100 * eig[:3] / eig.sum()

def pca_figures(d, folder):
    base, explained = pca(d["CIP_obs"])
    fig, axs = panel_grid(1, 3, 2.6, legend=True, left=.09, bottom=.20, wspace=.35)
    for j, ax in enumerate(axs.flat):
        for name, start, color, ls, marker in [
            ("All maturities", 0, BLACK, "-", "o"),
            ("Excluding 1M", 1, BLUE, "--", "s"),
            ("Excluding 1M and 3M", 2, ORANGE, "-.", "^"),
        ]:
            if start:
                load, exp = pca(d["CIP_obs"].iloc[:, start:])
                for k in range(3):
                    if np.dot(load[k], base[k, start:]) < 0:
                        load[k] *= -1
            else:
                load, exp = base.copy(), explained
            if j == 0:
                print(f"CIP PCA {name}: {exp.sum():.3f}% cumulative")
            series(ax, TAU[start:], load[j], name, color, ls, marker)
        zero(ax); panel(ax, f"PC{j+1}"); maturity_axis(ax)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if j == 0: ax.set_ylabel("Eigenvector loading")
    shared_legend(fig, axs[0,0])
    save(fig, folder, "fig_cip_pca_robustness")

    fig, axs = panel_grid(1, 3, 2.6, legend=True, left=.09, bottom=.20, wspace=.35)
    for j, (ax, name, frame) in enumerate(zip(axs.flat,
           ["US yields", "Euro area yields", "CIP deviations"],
           [d["US_obs"], d["EU_obs"], d["CIP_obs"]])):
        load, exp = pca(frame)
        for i, color in enumerate([BLUE, ORANGE, RED]):
            series(ax, TAU, load[i], f"PC{i+1}", color, ["-", "--", "-."][i], "o")
        print(f"PCA {name}: {exp.sum():.3f}% cumulative")
        zero(ax); panel(ax, name); maturity_axis(ax)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if j == 0: ax.set_ylabel("Eigenvector loading")
    shared_legend(fig, axs[0,0])
    save(fig, folder, "fig_pca_loadings")

# %% 5. RECONSTRUCT TWO-COUNTRY MATURITY EXCLUSION FILTER (NO OPTIMIZATION)

def afns_A(lam, sig, rho):
    # Same deterministic adjustment as M1 Two Country / Full model 3.
    t = TAU; e1 = np.exp(-lam*t); e2 = np.exp(-2*lam*t)
    IL = t**3/3
    IS = (t-2*(1-e1)/lam+(1-e2)/(2*lam))/lam**2
    IC = (4*lam*t-11+(8*lam*t+16)*e1-(2*lam**2*t**2+6*lam*t+5)*e2)/(4*lam**3)
    ILS = t**2/(2*lam)-(1-(1+lam*t)*e1)/lam**3
    return .5*(sig[0]**2*IL+sig[1]**2*IS+sig[2]**2*IC)+rho*sig[0]*sig[1]*ILS

def exclusion_figure(d, folder):
    Y=np.column_stack([d["US_obs"], d["EU_obs"]])
    orig=np.column_stack([d["US_pre"],d["EU_pre"]])
    a=np.arange(0,14,2); b=np.arange(1,14,2)
    fa=np.column_stack([d["US_Reduced A"], d["EU_Reduced A"]])
    fb=np.column_stack([d["US_Reduced B"], d["EU_Reduced B"]])
    for name, fit in [("Original", orig), ("Reduced A", fa), ("Reduced B", fb)]:
        result=[rmse(Y[:,:14],fit[:,:14],axis=None),rmse(Y[:,14:],fit[:,14:],axis=None)]
        print(f"Yield exclusion {name}: US/EU pooled RMSE {result[0]:.4f}, {result[1]:.4f}")
    fig, axs=panel_grid(1,2,2.65,legend=True,bottom=.17,sharey=True)
    for m, ax in enumerate(axs.flat):
        sl=slice(m*14,(m+1)*14)
        for name, fit, included, color, ls, marker in [
            ("Original",orig,CAT,BLACK,"-","o"),("Reduced A",fa,a,BLUE,"--","s"),
            ("Reduced B",fb,b,ORANGE,"-.","^")]:
            e=rmse(Y[:,sl],fit[:,sl])
            series(ax,CAT,e,name,color,ls)
            excluded=np.setdiff1d(CAT,included)
            ax.plot(included,e[included],linestyle="none",marker=marker,color=color,ms=3.6)
            ax.plot(excluded,e[excluded],linestyle="none",marker=marker,mfc="white",mec=color,ms=3.6)
        ax.set_ylim(bottom=0); category_axis(ax); panel(ax,["US yields","Euro area yields"][m])
    axs[0,0].set_ylabel("Filtered RMSE (bp)")
    shared_legend(fig,axs[0,0])
    save(fig,folder,"Two_Country_Maturity_Exclusion_RMSE")

# %% 6. EXISTING FIGURES

def forward_figure(d,dates,folder):
    fig,axs=panel_grid(2,2,4.0,sharex=True,legend=True,hspace=.32)
    for k,(ax,m) in enumerate(zip(axs.flat,SELECTED)):
        j=LABELS.index(m)
        series(ax,dates,BP*d["premium_obs"][m],"Market",BLACK)
        series(ax,dates,BP*TAU[j]*d["diff_obs"][m],"CIP-implied",BLUE,"--")
        zero(ax); time_axis(ax); panel(ax,m)
        if k%2==0: ax.set_ylabel("bp")
    shared_legend(fig,axs[0,0],2); save(fig,folder,"fig_forward_premiums")

def annualized_cip_figure(d,dates,folder):
    fig,axs=panel_grid(2,2,3.75,sharex=True,hspace=.33)
    for k,(ax,m) in enumerate(zip(axs.flat,SELECTED)):
        series(ax,dates,BP*d["CIP_obs"][m],"Observed",BLACK)
        zero(ax); time_axis(ax); panel(ax,m)
        if k%2==0: ax.set_ylabel("bp")
    save(fig,folder,"fig_annualized_cip")

def factors_figure(d,dates,folder,compare):
    fig,axs=panel_grid(3,1,4.45,sharex=True,legend=compare,bottom=.09,hspace=.34)
    for ax,f in zip(axs.flat,["Level","Slope","Curvature"]):
        series(ax,dates,d["basis_pre"][f],"Standalone CIP model",PRE)
        if compare: series(ax,dates,d["basis_full"][f],"Full model",FULL,"--")
        zero(ax); time_axis(ax); panel(ax,f)
    if compare: shared_legend(fig,axs[0,0],2)
    save(fig,folder,"fig_cip_factors_comparison" if compare else "CIP_V2_Filtered_Factors",
         legacy_png=not compare)

def yield_factors_figure(d, dates, folder, market):
    """Compare the country-specific filtered factors across the two models."""
    fig, axs = panel_grid(3, 1, 4.45, sharex=True, legend=True, bottom=.09, hspace=.34)
    for ax, factor in zip(axs.flat, ["Level", "Slope", "Curvature"]):
        series(ax, dates, d[market + "_factors_pre"][factor],
               "Two-country model", PRE)
        series(ax, dates, d[market + "_factors_full"][factor],
               "Full model", FULL, "--")
        zero(ax); time_axis(ax); panel(ax, factor)
    shared_legend(fig, axs[0,0], 2)
    name = "fig_us_factors_comparison" if market == "US" else "fig_eu_factors_comparison"
    save(fig, folder, name)

def loadings_figure(lam_pre,lam_full,folder,reduced=False,exclusion_lambdas=None):
    # Retain the shorter plotting horizon for Figure 5, full horizon for Fig. 11.
    end=10 if reduced else 2
    tt=np.linspace(0,end,501)
    specs=[("Standalone CIP model",lam_pre,PRE,"-"),("Full model",lam_full,FULL,"--")]
    if reduced:
        specs=[
            ("Standalone, original",lam_pre,PRE,"-"),
            ("Standalone, excl. 1M and 3M",exclusion_lambdas[0],PRE,"--"),
            ("Full, original",lam_full,FULL,"-"),
            ("Full, excl. 1M and 3M",exclusion_lambdas[1],FULL,"--")
        ]
    fig,axs=panel_grid(1,2,2.8 if reduced else 2.5,legend=True,bottom=.19)
    if reduced: fig.subplots_adjust(top=.79)
    for j,ax in enumerate(axs.flat):
        for name,lam,color,ls in specs:
            series(ax,tt,ns(lam,tt)[:,j+1],name,color,ls)
        panel(ax,["Slope","Curvature"][j]); maturity_axis(ax,end=end,node_data=False)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Factor loading")
    shared_legend(fig,axs[0,0],2)
    save(fig,folder,"fig_cip_exclusion_loadings" if reduced else "fig_cip_ns_loadings_comparison")

def comparison_rmse(d,folder):
    fig,axs=panel_grid(3,1,4.5,sharex=True,sharey=True,legend=True,bottom=.13,hspace=.38)
    for ax,key,title in zip(axs.flat,["US","EU","CIP"],["US yields","Euro area yields","Annualized log-CIP deviations"]):
        label="Two-country / standalone CIP model"
        series(ax,CAT,rmse(d[key+"_obs"],d[key+"_pre"]),label,PRE,"--","o")
        series(ax,CAT,rmse(d[key+"_obs"],d[key+"_full"]),"Full model",FULL,"-","s")
        ax.set_ylabel("RMSE (bp)"); ax.set_ylim(bottom=0); panel(ax,title)
    category_axis(axs[-1,0]); shared_legend(fig,axs[0,0],2)
    save(fig,folder,"fig_filtered_rmse_comparison")

def forward_cip_rmse(d,folder):
    fig,axs=panel_grid(1,1,2.6,legend=True,bottom=.18)
    ax=axs[0,0]
    series(ax,CAT,rmse(d["premium_ann_obs"],d["premium_ann_full"]),
           "Log forward premium",BLUE,"-","o")
    series(ax,CAT,rmse(d["CIP_obs"],d["CIP_full"]),
           "Log-CIP deviation",ORANGE,"--","s")
    category_axis(ax); ax.set_ylim(bottom=0); ax.set_ylabel("Filtered RMSE (bp)")
    shared_legend(fig,ax,2); save(fig,folder,"fig_full_forward_cip_rmse")

def subperiod_rmse(d,dates,folder):
    periods=[("2010–2015",2010,2015,BLUE,"-"),("2016–2020",2016,2020,TEAL,"--"),
             ("2021–2025",2021,2025,ORANGE,"-.")]
    fig,axs=panel_grid(2,1,3.8,sharex=True,sharey=True,legend=True,bottom=.14,hspace=.35)
    for ax,key,title in zip(axs.flat,["US","EU"],["US yields","Euro area yields"]):
        for name,start,end,color,ls in periods:
            mask=(dates.year>=start)&(dates.year<=end)
            series(ax,CAT,rmse(d[key+"_obs"].loc[mask],d[key+"_full"].loc[mask]),
                   name,color,ls,"o")
        panel(ax,title); ax.set_ylabel("RMSE (bp)"); ax.set_ylim(bottom=0)
    category_axis(axs[-1,0]); shared_legend(fig,axs[0,0])
    save(fig,folder,"fig_subperiod_yield_rmse")

def uip_figure(d,dates,p,folder):
    # 1Y: nonannualized and annualized log differences coincide.
    k=float(p["FX_kappa_P"]); theta=float(p["FX_theta_P"])
    st=d["spot_full"].to_numpy()
    premium=d["premium_full"]["1Y"].to_numpy()
    expected_change=(theta-st)*(-np.expm1(-k))
    rho_ou=premium-expected_change; rho_rw=premium
    fig,axs=panel_grid(1,1,2.8,legend=True,bottom=.14)
    ax=axs[0,0]
    series(ax,dates,BP*rho_ou,"Currency risk premium (OU)",ORANGE)
    series(ax,dates,BP*rho_rw,"Currency risk premium (RW)",GREEN,"--")
    series(ax,dates,BP*d["CIP_full"]["1Y"],"CIP deviation",RED,":")
    zero(ax); time_axis(ax); ax.set_ylabel("bp")
    shared_legend(fig,ax,3); save(fig,folder,"fig_currency_risk_premia")

def logspot(d,dates,folder):
    fig,axs=panel_grid(1,1,2.4,bottom=.16)
    ax=axs[0,0]
    series(ax,dates,d["spot_obs"],"Observed",BLACK)
    time_axis(ax); ax.set_ylabel("Log spot (USD per EUR)")
    save(fig,folder,"fig_eurusd_logspot")

# %% 7. NEW FIGURES

def observed_yields_time(d,dates,folder):
    # Four maturities, both currency areas in every panel.
    fig,axs=panel_grid(2,2,4.0,sharex=True,sharey=True,legend=True,hspace=.30)
    for k,(ax,m) in enumerate(zip(axs.flat,SELECTED)):
        series(ax,dates,PCT*d["US_obs"][m],"US",US_COLOR)
        series(ax,dates,PCT*d["EU_obs"][m],"Euro area",EU_COLOR,"--")
        zero(ax); time_axis(ax); panel(ax,m)
        if k%2==0: ax.set_ylabel("Yield (%)")
    shared_legend(fig,axs[0,0],2); save(fig,folder,"fig_observed_yields_timeseries")

def observed_yield_curves(d,folder):
    fig,axs=panel_grid(2,2,4.15,legend=True,sharex=True,bottom=.13,hspace=.36)
    for k,(ax,date) in enumerate(zip(axs.flat,RAW_DATES)):
        series(ax,TAU,PCT*d["US_obs"].loc[date],"US",US_COLOR,"-","o")
        series(ax,TAU,PCT*d["EU_obs"].loc[date],"Euro area",EU_COLOR,"--","s")
        zero(ax); panel(ax,date_title(date)); maturity_axis(ax)
        if k<2: ax.set_xlabel("")
        if k%2==0: ax.set_ylabel("Yield (%)")
    shared_legend(fig,axs[0,0],2); save(fig,folder,"fig_observed_yield_curves")

def fitted_yield_curves(d,folder):
    fig,axs=panel_grid(2,2,4.2,legend=True,sharex=True,bottom=.13,hspace=.39)
    for row,market in enumerate(["US","EU"]):
        for col,date in enumerate(YIELD_FIT_DATES):
            ax=axs[row,col]
            # Show the fitted values at the actual observed maturity nodes.
            # Lines connect the nodes; they are not an analytical re-evaluation.
            series(ax,TAU,PCT*d[market+"_obs"].loc[date],"Observed",BLACK,"-","o")
            series(ax,TAU,PCT*d[market+"_full"].loc[date],"Full model",FULL,"--")
            panel(ax,f"{'US' if market=='US' else 'Euro area'} — {date_title(date)}")
            maturity_axis(ax)
            if row==0: ax.set_xlabel("")
            if col==0: ax.set_ylabel("Yield (%)")
    shared_legend(fig,axs[0,0],2); save(fig,folder,"fig_fitted_yield_curves")

def cip_curves(ax,d,date):
    series(ax,TAU,BP*d["CIP_obs"].loc[date],"Observed",BLACK,"-","o")
    series(ax,TAU,BP*d["CIP_pre"].loc[date],"Standalone CIP model",PRE,"--")
    series(ax,TAU,BP*d["CIP_full"].loc[date],"Full model",FULL,"-.")
    zero(ax); maturity_axis(ax); ax.set_ylabel("bp")

def selected_cip_curves(d,folder):
    fig,axs=panel_grid(1,3,2.65,legend=True,bottom=.20,left=.09,wspace=.38)
    for ax,date in zip(axs.flat,CIP_FIT_DATES):
        cip_curves(ax,d,date); panel(ax,date_title(date))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    shared_legend(fig,axs[0,0],3); save(fig,folder,"fig_selected_cip_curves")

def cip_tradeoff(d,folder):
    # Illustrative date chosen for a pronounced joint-estimation trade-off.
    date=CIP_TRADEOFF_DATE
    fig,axs=panel_grid(2,1,4.6,bottom=.10,sharex=True,hspace=.39)
    fig.subplots_adjust(top=.86)
    ax=axs[0,0]
    cip_curves(ax,d,date); panel(ax,f"(a) Annualized log-CIP deviations — {date_title(date)}")
    ax.set_xlabel("")
    shared_legend(fig,ax,3)
    # Exact identity in annualized bp: e_premium = e_yield differential + e_CIP.
    ed=BP*(d["diff_obs"].loc[date]-d["diff_full"].loc[date])
    ec=BP*(d["CIP_obs"].loc[date]-d["CIP_full"].loc[date])
    ef=BP*(d["premium_ann_obs"].loc[date]-d["premium_ann_full"].loc[date])
    np.testing.assert_allclose(ed+ec,ef,atol=1e-7,rtol=0)
    ax=axs[1,0]
    series(ax,TAU,ed,"Yield differential",BLUE,"--","o")
    series(ax,TAU,ec,"CIP deviation",ORANGE,"-","s")
    series(ax,TAU,ef,"Forward premium",BLACK,"-.","^")
    zero(ax); maturity_axis(ax)
    panel(ax,"(b) Full-model fitting errors (observed minus fitted)")
    ax.set_ylabel("bp")
    ax.legend(loc="best", ncol=1, frameon=False)
    print(f"{date} 1M errors (bp): yield differential {ed.iloc[0]:.2f}, "
          f"CIP {ec.iloc[0]:.2f}, forward premium {ef.iloc[0]:.2f}")
    save(fig,folder,"fig_cip_joint_tradeoff")

# %% 8. RUN ALL FIGURES

def main(root=ROOT, output=OUTPUT_FOLDER, flat_dir=None, show=True):
    global SHOW
    SHOW=show
    set_style()
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    d,dates,p,lam_pre,exclusion_lambdas=load_data(Path(root),Path(flat_dir) if flat_dir else None)
    lam_full=float(p["B_lambda_b"])

    # Existing figures, same filenames as current LaTeX document.
    forward_figure(d,dates,output)
    annualized_cip_figure(d,dates,output)
    pca_figures(d,output)       # PCA robustness plus appendix PCA
    factors_figure(d,dates,output,compare=False)
    loadings_figure(lam_pre,lam_full,output,reduced=False)
    factors_figure(d,dates,output,compare=True)
    comparison_rmse(d,output)
    forward_cip_rmse(d,output)
    subperiod_rmse(d,dates,output)
    exclusion_figure(d,output)
    loadings_figure(lam_pre,lam_full,output,reduced=True,exclusion_lambdas=exclusion_lambdas)
    uip_figure(d,dates,p,output)
    logspot(d,dates,output)

    # New main-text and appendix figures.
    observed_yields_time(d,dates,output)
    observed_yield_curves(d,output)
    fitted_yield_curves(d,output)
    selected_cip_curves(d,output)
    cip_tradeoff(d,output)
    for market in ("US", "EU"):
        yield_factors_figure(d,dates,output,market)

    print(f"\nAll 21 vector figures generated in {output}.")
    if SHOW: plt.show()
    return d

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,default=None)
    parser.add_argument("--input-dir",type=Path,default=None)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--show", dest="show", action="store_true")
    display.add_argument("--no-show", dest="show", action="store_false")
    parser.set_defaults(show=True)
    # parse_known_args permits Spyder's IPython runfile arguments.
    args,_=parser.parse_known_args()
    main(args.root,args.output or args.root/"Thesis Plots",args.input_dir,args.show)
