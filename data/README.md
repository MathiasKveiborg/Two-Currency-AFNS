# Input data

Place the original Bloomberg workbook in this directory, named
`260922 Bloomberg data.xlsx`. The workbook is not distributed with the code.

Expected Excel sheets:

- `SOFR OIS`: Date and OIS par swap rate columns in percentage units.
- `ESTR OIS`: same layout, for the euro area.
- `FX data`: Date, Spot (USD per EUR), and FX forward points.

For each maturity-dependent sheet, the required maturity columns are:

`1M, 3M, 6M, 9M, 1Y, 2Y, 3Y, 4Y, 5Y, 6Y, 7Y, 8Y, 9Y, 10Y`.

The empirical sample comprises 835 weekly observations from 1 January 2010
to 26 December 2025, inclusive. The data preparation script aligns the
three sheets on their common dates, reconstructs outright forwards from
forward points, applies the three documented corrections and bootstraps
the zero-coupon yield curves. See Section 7 of the thesis for the data
sources and historical proxy conventions.

Do not upload the input workbook or derived observation-level data to
GitHub unless redistribution is permitted.
