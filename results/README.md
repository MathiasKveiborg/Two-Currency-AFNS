# Generated results

This directory contains locally generated workbooks, diagnostics and figures.
They are not included in the repository. Scripts create their output folders
as needed. The original workbook names and folder hierarchy have been retained,
so previously generated estimation outputs may be copied into corresponding
folders without re-estimating the models.

```text
results/
  01_descriptive_analysis/
  Single Country Estimations/
    Baseline/US SOFR/
    Baseline/EU ESTR/
    M1/M1a/US SOFR/
    M1/M1a/EU ESTR/
    M1/M1b/US SOFR/
  Two Country Estimation/M1 Two Country/
  CIP Estimation/V1/
  CIP Estimation/V2/
  Full model 3/
    Without CIP/
  Forecast Analysis/
  Subperiod analysis/
  Maturity Exclusion/
    Two Country/
    CIP Standalone/
    CIP full/
  UIP Analysis/
  Additional Diagnostics/
  Thesis Plots/
```

In particular, the final figures use the following original-format workbooks:

- `Full model 3/Full_Model_Daily_Data.xlsx`
- `Full model 3/Full_Model_Results.xlsx`
- `Two Country Estimation/M1 Two Country/M1_Two_Country_Diagnostics.xlsx`
- `CIP Estimation/V2/CIP_V2_Diagnostics.xlsx`
- `CIP Estimation/V2/CIP_V2_Results.xlsx`
- `Maturity Exclusion/Two Country/Two_Country_Maturity_Exclusion_Filtered_Data.xlsx`
- `Maturity Exclusion/CIP Standalone/CIP_Standalone_Maturity_Exclusion_Results.xlsx`
- `Maturity Exclusion/CIP full/Full_Model_Maturity_Exclusion_Results.xlsx`

Use the original, unrounded result files when available. Run
`python scripts/17_thesis_figures.py --no-show` from the repository root to
generate the PDFs in `results/Thesis Plots/` (and the legacy CIP states PNG).
No output workbook or market data is required for simply reading the code.
