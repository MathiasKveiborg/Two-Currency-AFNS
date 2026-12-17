# %% [markdown]
# # In-sample multi-horizon prediction analysis
# Fixed full-sample parameters; rolling weekly prediction origins.
# No re-estimation or Kalman filtering. One Excel output with pooled RMSEs.

# %% Settings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd

ROOT = PROJECT_ROOT / 'results'
SOURCE = ROOT / 'Full model 3'
OUTPUT = ROOT / 'Forecast Analysis'
HORIZONS = [1, 4, 13, 26, 52, 104, 156]
COMMON_ORIGINS = False
LABELS = ['1M','3M','6M','9M','1Y','2Y','3Y','4Y','5Y','6Y','7Y','8Y','9Y','10Y']
TAU = np.array([1/12,1/4,1/2,3/4,1,2,3,4,5,6,7,8,9,10])
STATE_NAMES = [f'{p}_{x}' for p in ['US','EU','B'] for x in ['L','S','C']] + ['Log_Spot']
OBS_NAMES = [f'{p}_{m}' for p in ['US','EU','F'] for m in LABELS] + ['Log_Spot']

# %% Read saved model outputs
results = SOURCE / 'Full_Model_Results.xlsx'
daily = SOURCE / 'Full_Model_Daily_Data.xlsx'
p = pd.read_excel(results, sheet_name='Parameters').set_index('parameter')['stage2_estimate']
H = pd.read_excel(results, sheet_name='Measurement Loadings', index_col=0).loc[OBS_NAMES, STATE_NAMES].to_numpy(float)
c = pd.read_excel(results, sheet_name='Measurement Parameters').set_index('Variable').loc[OBS_NAMES,'Intercept'].to_numpy(float)

def read_daily(sheet, columns):
    return pd.read_excel(daily, sheet_name=sheet, parse_dates=['Date']).set_index('Date').sort_index().loc[:,columns]

states = read_daily('Filtered States', STATE_NAMES)
observed = read_daily('Observed Data', OBS_NAMES)
fitted = read_daily('Filtered Values', OBS_NAMES)
predicted = read_daily('Predicted Values', OBS_NAMES)
for df in [observed, fitted, predicted]:
    if not states.index.equals(df.index):
        raise ValueError('Dates do not match across input sheets.')
if len(states) != 835 or not states.index.is_unique or not (states.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all():
    raise ValueError('Expected the original sample of 835 consecutive weekly observations.')
X = states.to_numpy(float)
Y = observed.to_numpy(float)
kappa = np.array([p[f'{a}_kappa_{b}'] for a in ['US','EU','B'] for b in ['L','S','C']] + [p['FX_kappa_P']])
theta = np.array([p[f'{a}_theta_{b}'] for a in ['US','EU','B'] for b in ['L','S','C']] + [p['FX_theta_P']])
if not all(np.isfinite(a).all() for a in [X,Y,H,c,kappa,theta]):
    raise ValueError('Nonfinite model inputs.')

# Verify saved measurement equations and one-step prediction alignment.
np.testing.assert_allclose(X @ H.T + c, fitted.to_numpy(float), atol=1e-9, rtol=0)
def forecast(x, h):
    expected = theta + (x-theta)*np.exp(-kappa*h/52.)
    return expected @ H.T + c
np.testing.assert_allclose(forecast(X[:-1],1), predicted.to_numpy(float)[1:], atol=1e-9, rtol=0)

# %% Quantities of interest (all scaled by 10,000)
def quantities(y):
    us, eu = y[:,:14], y[:,14:28]
    spot = y[:,42:43]
    premium = (y[:,28:42]-spot)/TAU
    cip = premium-(us-eu)
    return {'SOFR yields':us, 'ESTR yields':eu, 'Log exchange rate':spot,
            'Annualized log forward premiums':premium, 'Annualized log-CIP deviations':cip}

def rmse(a,b):
    return 10000*np.sqrt(np.mean((a-b)**2))

# %% Rolling prediction origins
rows = []
for h in HORIZONS:
    n = len(X)-(max(HORIZONS) if COMMON_ORIGINS else h)
    actual = quantities(Y[h:h+n])
    model = quantities(forecast(X[:n],h))
    rw = quantities(X[:n] @ H.T + c)
    for name in actual:
        m = rmse(actual[name],model[name])
        r = rmse(actual[name],rw[name])
        rows.append({'Variable':name,'Unit':'log x 10^4' if name=='Log exchange rate' else 'bp',
                     'Horizon (weeks)':h,'Predictions':n,'Model RMSE':m,'RW RMSE':r,
                     'Relative RMSE':m/r if r>0 else np.nan})
summary = pd.DataFrame(rows)
# One sheet, one row per quantity and horizon; no raw predictions exported.
OUTPUT.mkdir(parents=True, exist_ok=True)
path = OUTPUT / 'Forecast_Analysis_Results.xlsx'
with pd.ExcelWriter(path, engine='openpyxl') as writer:
    summary.to_excel(writer, sheet_name='RMSE', index=False)
    ws = writer.sheets['RMSE']
    ws.freeze_panes = 'C2'
    for col,width in zip('ABCDEFG',[37,16,19,15,16,16,18]):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2,min_col=5,max_col=7):
        for cell in row:
            cell.number_format = '0.0000'
print(summary.to_string(index=False))
print('\nValidation passed. Results saved to:',path)
