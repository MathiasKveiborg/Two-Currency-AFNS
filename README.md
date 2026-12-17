# Joint affine two-currency term structure model — thesis replication code

Python code for a master's thesis in Mathematics–Economics, University of
Copenhagen. The project estimates US and euro area arbitrage-free
Nelson–Siegel (AFNS) yield curves and a joint affine model for yields, spot
and forward exchange rates, and covered interest rate parity (CIP) deviations.

The empirical sample consists of 835 weekly observations from 1 January 2010
to 26 December 2025, covering 14 maturities from one month to ten years.

## Data

The estimation uses Bloomberg market data. The proprietary input workbook
and observation-level outputs are not distributed in this repository. For
the required workbook layout, units and sample, see [data/README.md](data/README.md).
Place your own authorized copy of the workbook at:

```text
data/260922 Bloomberg data.xlsx
```

All default paths are relative to the project folder. Results are saved under
`results/`, with the original estimation folder and workbook names retained
for compatibility. The `.gitignore` excludes the input data, generated
results and local Python/IDE files.

## Setup

Use a Python environment with the packages listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The original package versions were not recorded in the supplied scripts,
so the requirements list is not a frozen environment. Different numerical
library versions or platforms can affect optimizer convergence and finite
difference derivatives.

## Replication order

From the repository root, run the following scripts in order. The scripts
can also be run in Spyder, using the indicated command-line options for each
individual-country model. The first script is descriptive only; subsequent
estimators retain their original data-loading and bootstrapping procedures.
In particular, they do not depend on the additional prepared-data workbook
from Step 1.

| Step | File in `scripts/` | Purpose |
| --- | --- | --- |
| 1 | `01_descriptive_analysis/data_description.py` | Bootstrap yields, correct FX forwards, compute statistics and PCA (including short-maturity exclusions) |
| 2 | `02_single_country_m0.py` | Baseline AFNS, run separately for US and euro area |
| 3 | `03_single_country_m1a.py` | Correlated level/slope shocks, run separately for US and euro area |
| 4 | `04_single_country_m1b.py` | US robustness specification with random-walk level and slope |
| 5 | `05_two_country.py` | Joint six-state yield model; two-stage estimation |
| 6 | `06_cip_initial_estimation.py` | Preliminary three-factor CIP basis estimation (V1, initialization for V2) |
| 7 | `07_cip_final_estimation.py` | Standalone CIP basis model including deterministic convexity adjustment (V2) |
| 8 | `08_full_model.py` | Joint ten-state model; two-stage optimization and standard errors |
| 9 | `09_full_model_without_cip.py` | Frictionless benchmark (Full*) |
| 10 | `10_forecast_performance.py` | In-sample multi-horizon prediction comparison with random walk |
| 11 | `11_subperiod_performance.py` | Subperiod diagnostics with fixed full-sample parameters |
| 12 | `12_two_country_maturity_exclusion.py` | Re-estimate joint yield model on reduced maturity sets |
| 13 | `13_cip_maturity_exclusion.py` | Exclude shortest maturities in standalone CIP specification |
| 14 | `14_full_model_maturity_exclusion.py` | Exclude shortest FX forwards; includes fixed yield-measurement-SD exercise |
| 15 | `15_uip_analysis.py` | Currency risk premia under OU and random-walk physical FX dynamics |
| 16 | `16_additional_diagnostics.py` | Filter-update correlations, Dickey–Fuller test and maturity-exclusion fitting-error diagnostics |
| 17 | `17_thesis_figures.py` | Generate all 21 thesis figures from saved results |

Example commands:

```bash
python scripts/01_descriptive_analysis/data_description.py
python scripts/02_single_country_m0.py --country US
python scripts/02_single_country_m0.py --country EU
python scripts/03_single_country_m1a.py --country US
python scripts/03_single_country_m1a.py --country EU
python scripts/04_single_country_m1b.py
python scripts/05_two_country.py
python scripts/06_cip_initial_estimation.py
python scripts/07_cip_final_estimation.py
python scripts/08_full_model.py
python scripts/09_full_model_without_cip.py
python scripts/10_forecast_performance.py
python scripts/11_subperiod_performance.py
python scripts/12_two_country_maturity_exclusion.py
python scripts/13_cip_maturity_exclusion.py
python scripts/14_full_model_maturity_exclusion.py
python scripts/15_uip_analysis.py
python scripts/16_additional_diagnostics.py
python scripts/17_thesis_figures.py --no-show
```

In Spyder, the default country for scripts 02 and 03 is US; set
`--country EU` in the script's run configuration to estimate the euro area
model. The figure script displays figures by default; `--no-show` saves
them without opening plot windows.

**Runtime:** Estimation, multistart optimization, numerical Hessians and
maturity-exclusion re-estimations can take considerable time. The later
diagnostic and plotting scripts use previously saved results and do not
re-estimate the models. To regenerate these outputs from an existing run, copy
the relevant original result workbooks into the corresponding locations under
`results/`. See [results/README.md](results/README.md).

## Code organization and conventions

- The original likelihood specifications, parameter transformations,
  optimization settings and model-based standard error procedures are retained.
- M0 and M1a are each shared between the two markets, using a country option.
- Preliminary CIP V1 is retained because CIP V2 uses its estimates and
  compares its fit with V1. Only V2 enters the subsequent joint model.
- The full model uses log outright forwards with maturity-scaled measurement
  error standard deviations, a fixed spot measurement error SD of $10^{-6}$,
  and the deterministic FX convexity adjustment.
- Filtered-state shock proxies are distinct from the underlying structural
  shocks. Prediction diagnostics generally exclude the initial observation
  (the additional burn-in checks are explicitly labeled).
- Exploratory Monte Carlo experiments, superseded maturity-exclusion and
  plotting scripts, and duplicate local plot sections have been omitted.
- All thesis figures are generated in one place. The maturity-exclusion
  figures read the saved unrounded fits and parameters, rather than copying
  rounded estimates from the document.

## Validation and limitations

During preparation of the replication package, all scripts were checked
for Python syntax. The refactored descriptive analysis and the reference
likelihoods of the consolidated M0/M1a estimators were compared with the
original versions on synthetic data. The forecast, subperiod and UIP analyses
and full-model exchange-rate shock correlations were tested on the saved
estimation workbooks. All 21 figures were generated in a test using saved
model outputs plus temporary fixtures for exclusion results that were not
available. Neither these fixtures nor the market data are distributed here.

The original raw workbook and all of the intermediate estimated result
workbooks were not available during this cleanup. The numerical estimation
pipeline has therefore not been rerun end to end; a full replication requires
the authorized market data and execution of the steps above. The additional
Dickey–Fuller diagnostic uses the classical regression with a constant and
zero lagged differences; the original estimation scripts did not include that
standalone test. The additional diagnostic calculations are reconstructed
from the procedures described in the thesis.
