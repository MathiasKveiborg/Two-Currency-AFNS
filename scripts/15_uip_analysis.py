# %% [markdown]
# # UIP Analysis
#
# Application of the original estimated joint model to the
# analysis of currency risk premia and deviations from UIP.
#
# No re-estimation is performed. The filtered states and
# model-implied market quantities are held fixed.
#
# Two specifications of the physical exchange rate dynamics
# are considered:
#
# 1. The estimated Ornstein-Uhlenbeck process.
# 2. A driftless random walk.
#
# The analysis considers:
#
# - Conditional expectations under P and Q_US.
# - Implied log currency risk premia.
# - The deterministic pricing adjustment.
# - Annualized and non-annualized log-CIP deviations.
# - The decomposition of log UIP deviations.
#
# All calculations are performed in decimal units internally.
# Annualized quantities are reported in basis points.
# Non-annualized log quantities are reported multiplied by 10,000.


# %% Settings and inputs

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import gammainc

ROOT = PROJECT_ROOT / 'results'

SOURCE = ROOT / 'Full model 3'
OUTPUT = ROOT / 'UIP Analysis'

OUTPUT.mkdir(parents=True, exist_ok=True)

LABELS = [
    '1M', '3M', '6M', '9M', '1Y', '2Y', '3Y',
    '4Y', '5Y', '6Y', '7Y', '8Y', '9Y', '10Y'
]

TAU = np.array([
    1/12, 1/4, 1/2, 3/4, 1, 2, 3,
    4, 5, 6, 7, 8, 9, 10
])

# Maturity considered in the single thesis figure.
FIGURE_MATURITY = '1Y'

# Maturities considered in the summary table.
TABLE_MATURITIES = ['3M', '1Y', '5Y']

BP = 10000


# %% Read original estimates and filtered data

p = pd.read_excel(
    SOURCE / 'Full_Model_Results.xlsx',
    sheet_name='Parameters'
).set_index('parameter')['stage2_estimate']

book = SOURCE / 'Full_Model_Daily_Data.xlsx'


def read_sheet(name):
    return (
        pd.read_excel(
            book,
            sheet_name=name,
            parse_dates=['Date']
        )
        .set_index('Date')
        .sort_index()
    )


states = read_sheet('Filtered States')
fitted = read_sheet('Filtered Values')
cip_saved = read_sheet('CIP Filtered Annualized')

# Validate the sample.

assert states.index.equals(fitted.index)
assert states.index.equals(cip_saved.index)
assert states.index.is_unique
assert len(states) == 835

assert states.index[0] == pd.Timestamp('2010-01-01')
assert states.index[-1] == pd.Timestamp('2025-12-26')

dates = states.index

# Filtered log spot exchange rate.

s = states['Log_Spot'].to_numpy()[:, None]

# Model-implied log forward exchange rates.

f = fitted[
    ['F_' + m for m in LABELS]
].to_numpy()

# Model-implied annualized zero-coupon yields.

y_us = fitted[
    ['US_' + m for m in LABELS]
].to_numpy()

y_eu = fitted[
    ['EU_' + m for m in LABELS]
].to_numpy()

np.testing.assert_allclose(
    s[:, 0],
    fitted['Log_Spot'],
    atol=1e-10,
    rtol=0
)

# Estimated physical exchange rate parameters.

kappa = float(p['FX_kappa_P'])
theta = float(p['FX_theta_P'])
sigma = float(p['FX_sigma'])


# %% Risk-neutral conditional expectations

# Nelson-Siegel factor loadings.

def ns(lam):

    z = lam * TAU

    slope = -np.expm1(-z) / z

    return np.column_stack([
        np.ones_like(z),
        slope,
        slope - np.exp(-z)
    ])


# Numerically stable quadrature of the integrated shock
# loadings. Equivalent to the analytical AFNS and basis
# convexity formulas used in the original model.

nodes, weights = leggauss(64)

u = TAU[:, None] * (nodes + 1) / 2
w = weights / 2


def integrated_variance(lam, sig, rho=0.):

    gL = u

    gS = -np.expm1(-lam * u) / lam

    gC = gammainc(2., lam * u) / lam

    v = (
        (sig[0] * gL)**2
        + (sig[1] * gS)**2
        + (sig[2] * gC)**2
        + 2 * rho * sig[0] * sig[1] * gL * gS
    )

    return TAU * (v @ w)


load = {}
conv = {}

for prefix, lam_name in [
    ('US', 'US_lambda'),
    ('EU', 'EU_lambda'),
    ('B', 'B_lambda_b')
]:

    lam = float(p[lam_name])

    factors = states[
        [prefix + '_' + x for x in ['L', 'S', 'C']]
    ].to_numpy()

    load[prefix] = factors @ ns(lam).T

    sig = [
        float(p[prefix + '_sigma_' + x])
        for x in ['L', 'S', 'C']
    ]

    rho = (
        float(p[prefix + '_rho_LS'])
        if prefix != 'B'
        else 0.
    )

    conv[prefix] = (
        0.5 * integrated_variance(lam, sig, rho)
    )


# Conditional expectation of the future log exchange rate
# under the domestic risk-neutral measure:
#
# E^Q[s_T] = s_t
#          + tau * C_US X_US
#          - tau * C_EU X_EU
#          + tau * C_b X_b
#          - 0.5 * tau * sigma_s^2

log_adj = np.full_like(TAU, 0.5 * sigma**2)

q_expect = s + TAU * (
    load['US']
    - load['EU']
    + load['B']
    - log_adj
)

# Non-annualized expected log exchange rate change.

q_change = q_expect - s

# Annualized expected log exchange rate change.

q_change_ann = q_change / TAU


# %% Deterministic pricing adjustment

# The non-annualized pricing adjustment is:
#
# a(tau) = tau * (d_US(tau) - d_EU(tau))
#        + A_FX(tau)
#        + 0.5 * tau * sigma_s^2
#
# The annualized pricing adjustment is a(tau) / tau.

yield_adj = (
    -conv['US'] + conv['EU']
) / TAU

fx_adj = conv['B'] / TAU

a_ann = yield_adj + fx_adj + log_adj

a = TAU * a_ann

# Verify:
#
# f(t,T) = E^Q[s_T] + a(tau)

np.testing.assert_allclose(
    f - q_expect,
    np.broadcast_to(a, f.shape),
    atol=1e-9,
    rtol=0
)


# %% Physical conditional expectations

# Estimated OU specification:
#
# E^P[s_T] - s_t =
# (theta_s^P - s_t) * (1 - exp(-kappa_s^P * tau))

p_change_ou = (
    (theta - s)
    * (-np.expm1(-kappa * TAU))
)

p_expect_ou = s + p_change_ou

p_change_ou_ann = p_change_ou / TAU

# Driftless random walk specification:
#
# E^P[s_T] = s_t

p_expect_rw = np.broadcast_to(
    s, f.shape
).copy()

p_change_rw = np.zeros_like(f)

p_change_rw_ann = np.zeros_like(f)


# %% Log forward premiums and CIP deviations

# Non-annualized log forward premium.

forward_premium = f - s

# Annualized log forward premium.

forward_premium_ann = forward_premium / TAU

# Annualized yield differential.

yield_diff = y_us - y_eu

# Annualized log-CIP deviation:
#
# d_t(tau) = (f(t,T) - s_t) / tau
#            - (y_US(t,T) - y_EU(t,T))

cip_ann = forward_premium_ann - yield_diff

# Non-annualized log-CIP deviation:
#
# D_t(tau) = tau * d_t(tau)

cip = TAU * cip_ann

# Verify against the original full model output.

np.testing.assert_allclose(
    cip_ann,
    cip_saved[LABELS].to_numpy(),
    atol=1e-9,
    rtol=0
)


# %% Currency risk premia

# Non-annualized log currency risk premium:
#
# rho(t,T) = f(t,T) - E^P[s_T]

rho_ou = f - p_expect_ou

rho_rw = f - p_expect_rw

# Annualized log currency risk premia.

rho_ou_ann = rho_ou / TAU

rho_rw_ann = rho_rw / TAU

# Difference between the two physical specifications.

rho_diff = rho_rw - rho_ou

rho_diff_ann = rho_diff / TAU

# Verify the analytical expression for the difference.

np.testing.assert_allclose(
    rho_diff,
    p_change_ou,
    atol=1e-12,
    rtol=0
)


# %% Decomposition of currency risk premia

# Difference in conditional expectations under Q_US and P.

expect_diff_ou = q_expect - p_expect_ou

expect_diff_rw = q_expect - p_expect_rw

# Annualized differences in conditional expectations.

expect_diff_ou_ann = expect_diff_ou / TAU

expect_diff_rw_ann = expect_diff_rw / TAU

# Verify the non-annualized decomposition:
#
# rho(t,T) = E^Q[s_T] - E^P[s_T] + a(tau)

np.testing.assert_allclose(
    rho_ou,
    expect_diff_ou + a,
    atol=1e-9,
    rtol=0
)

np.testing.assert_allclose(
    rho_rw,
    expect_diff_rw + a,
    atol=1e-9,
    rtol=0
)

# Verify the annualized decomposition.

np.testing.assert_allclose(
    rho_ou_ann,
    expect_diff_ou_ann + a_ann,
    atol=1e-9,
    rtol=0
)

np.testing.assert_allclose(
    rho_rw_ann,
    expect_diff_rw_ann + a_ann,
    atol=1e-9,
    rtol=0
)


# %% Decomposition of UIP deviations

# Non-annualized log UIP deviations:
#
# tau * (y_US - y_EU) - (E^P[s_T] - s_t)

uip_ou = TAU * yield_diff - p_change_ou

uip_rw = TAU * yield_diff - p_change_rw

# Annualized log UIP deviations:
#
# U_t(tau) = y_US - y_EU
#            - (E^P[s_T] - s_t) / tau

uip_ou_ann = uip_ou / TAU

uip_rw_ann = uip_rw / TAU

# Verify the two-component decomposition:
#
# Non-annualized:
# UIP deviation = rho(t,T) - D_t(tau)
#
# Annualized:
# U_t(tau) = rho(t,T)/tau - d_t(tau)

np.testing.assert_allclose(
    uip_ou,
    rho_ou - cip,
    atol=1e-12,
    rtol=0
)

np.testing.assert_allclose(
    uip_rw,
    rho_rw - cip,
    atol=1e-12,
    rtol=0
)

np.testing.assert_allclose(
    uip_ou_ann,
    rho_ou_ann - cip_ann,
    atol=1e-12,
    rtol=0
)

np.testing.assert_allclose(
    uip_rw_ann,
    rho_rw_ann - cip_ann,
    atol=1e-12,
    rtol=0
)

# Verify the complete three-component decomposition:
#
# U_t(tau) =
#     (E^Q[s_T] - E^P[s_T]) / tau
#     + a(tau) / tau
#     - d_t(tau)

np.testing.assert_allclose(
    uip_ou_ann,
    expect_diff_ou_ann + a_ann - cip_ann,
    atol=1e-9,
    rtol=0
)

np.testing.assert_allclose(
    uip_rw_ann,
    expect_diff_rw_ann + a_ann - cip_ann,
    atol=1e-9,
    rtol=0
)


# %% Summary statistics

def mean_abs(values):

    return np.mean(
        np.abs(values),
        axis=0
    )


# Summary of annualized quantities in basis points.

summary = pd.DataFrame({

    'Maturity': LABELS,

    'Years': TAU,

    'Mean absolute Q expected change bp':
        BP * mean_abs(q_change_ann),

    'Mean absolute P expected change OU bp':
        BP * mean_abs(p_change_ou_ann),

    'Mean absolute P expected change RW bp':
        BP * mean_abs(p_change_rw_ann),

    'Mean absolute expectation difference OU bp':
        BP * mean_abs(expect_diff_ou_ann),

    'Mean absolute expectation difference RW bp':
        BP * mean_abs(expect_diff_rw_ann),

    'Mean absolute pricing adjustment bp':
        BP * np.abs(a_ann),

    'Mean absolute risk premium OU bp':
        BP * mean_abs(rho_ou_ann),

    'Mean absolute risk premium RW bp':
        BP * mean_abs(rho_rw_ann),

    'Mean absolute risk premium difference bp':
        BP * mean_abs(rho_diff_ann),

    'Mean absolute CIP deviation bp':
        BP * mean_abs(cip_ann),

    'Mean absolute UIP deviation OU bp':
        BP * mean_abs(uip_ou_ann),

    'Mean absolute UIP deviation RW bp':
        BP * mean_abs(uip_rw_ann)

})


# Corresponding non-annualized summary.
# All log quantities are multiplied by 10,000.

summary_non_ann = pd.DataFrame({

    'Maturity': LABELS,

    'Years': TAU,

    'Mean absolute Q expected change x10000':
        BP * mean_abs(q_change),

    'Mean absolute P expected change OU x10000':
        BP * mean_abs(p_change_ou),

    'Mean absolute P expected change RW x10000':
        BP * mean_abs(p_change_rw),

    'Mean absolute expectation difference OU x10000':
        BP * mean_abs(expect_diff_ou),

    'Mean absolute expectation difference RW x10000':
        BP * mean_abs(expect_diff_rw),

    'Mean absolute pricing adjustment x10000':
        BP * np.abs(a),

    'Mean absolute risk premium OU x10000':
        BP * mean_abs(rho_ou),

    'Mean absolute risk premium RW x10000':
        BP * mean_abs(rho_rw),

    'Mean absolute risk premium difference x10000':
        BP * mean_abs(rho_diff),

    'Mean absolute CIP deviation x10000':
        BP * mean_abs(cip),

    'Mean absolute UIP deviation OU x10000':
        BP * mean_abs(uip_ou),

    'Mean absolute UIP deviation RW x10000':
        BP * mean_abs(uip_rw)

})


# %% Deterministic pricing adjustment table

adjustments = pd.DataFrame({

    'Maturity': LABELS,

    'Years': TAU,

    'Yield convexity bp':
        BP * yield_adj,

    'FX convexity bp':
        BP * fx_adj,

    'Log adjustment bp':
        BP * log_adj,

    'Total annualized bp':
        BP * a_ann,

    'Total non-annualized x10000':
        BP * a

})


# %% Summary table for the thesis

# Mean absolute annualized magnitudes for selected maturities.
#
# The rows are not additive because absolute values are
# taken before averaging.

table_indices = [
    LABELS.index(m)
    for m in TABLE_MATURITIES
]

table_rows = [

    (
        'Difference in expectations (OU)',
        mean_abs(expect_diff_ou_ann)
    ),

    (
        'Difference in expectations (RW)',
        mean_abs(expect_diff_rw_ann)
    ),

    (
        'Pricing adjustment',
        np.abs(a_ann)
    ),

    (
        'Currency risk premium (OU)',
        mean_abs(rho_ou_ann)
    ),

    (
        'Currency risk premium (RW)',
        mean_abs(rho_rw_ann)
    ),

    (
        'CIP deviation',
        mean_abs(cip_ann)
    ),

    (
        'UIP deviation (OU)',
        mean_abs(uip_ou_ann)
    ),

    (
        'UIP deviation (RW)',
        mean_abs(uip_rw_ann)
    )

]

thesis_table = pd.DataFrame(

    [
        BP * values[table_indices]
        for _, values in table_rows
    ],

    index=[
        name for name, _ in table_rows
    ],

    columns=TABLE_MATURITIES

)

thesis_table.index.name = (
    'Mean absolute annualized magnitude (bp)'
)


# %% Additional signed summary statistics

# Signed means are included in the Excel output to show
# whether the components tend to reinforce or offset
# one another.
#
# Unlike the mean absolute magnitudes, the signed means
# satisfy the additive decomposition.

signed_summary = pd.DataFrame({

    'Maturity': LABELS,

    'Years': TAU,

    'Mean expectation difference OU bp':
        BP * np.mean(expect_diff_ou_ann, axis=0),

    'Mean expectation difference RW bp':
        BP * np.mean(expect_diff_rw_ann, axis=0),

    'Pricing adjustment bp':
        BP * a_ann,

    'Mean risk premium OU bp':
        BP * np.mean(rho_ou_ann, axis=0),

    'Mean risk premium RW bp':
        BP * np.mean(rho_rw_ann, axis=0),

    'Mean CIP deviation bp':
        BP * np.mean(cip_ann, axis=0),

    'Mean UIP deviation OU bp':
        BP * np.mean(uip_ou_ann, axis=0),

    'Mean UIP deviation RW bp':
        BP * np.mean(uip_rw_ann, axis=0)

})


# %% Settings and validation output

settings = pd.DataFrame({

    'Setting': [

        'Kappa P',
        'Theta P',
        'FX sigma',
        'Number of dates',
        'Sample start',
        'Sample end',
        'Physical specification 1',
        'Physical specification 2',
        'Filtered states',
        'Re-estimation',
        'Annualized reporting units',
        'Non-annualized reporting units'

    ],

    'Value': [

        kappa,
        theta,
        sigma,
        len(dates),
        dates[0].strftime('%Y-%m-%d'),
        dates[-1].strftime('%Y-%m-%d'),
        'Estimated Ornstein-Uhlenbeck',
        'Driftless random walk',
        'Held fixed',
        'None',
        'Basis points',
        'Log quantities multiplied by 10000'

    ]

})


validation = pd.DataFrame({

    'Identity': [

        'Forward pricing identity',

        'Annualized CIP deviations versus original output',

        'Risk premium decomposition OU',

        'Risk premium decomposition RW',

        'UIP decomposition OU',

        'UIP decomposition RW',

        'Three-component UIP decomposition OU',

        'Three-component UIP decomposition RW',

        'OU versus RW risk premium difference'

    ],

    'Maximum absolute discrepancy': [

        np.max(np.abs(
            f - q_expect - a
        )),

        np.max(np.abs(
            cip_ann - cip_saved[LABELS].to_numpy()
        )),

        np.max(np.abs(
            rho_ou_ann
            - expect_diff_ou_ann
            - a_ann
        )),

        np.max(np.abs(
            rho_rw_ann
            - expect_diff_rw_ann
            - a_ann
        )),

        np.max(np.abs(
            uip_ou_ann
            - rho_ou_ann
            + cip_ann
        )),

        np.max(np.abs(
            uip_rw_ann
            - rho_rw_ann
            + cip_ann
        )),

        np.max(np.abs(
            uip_ou_ann
            - expect_diff_ou_ann
            - a_ann
            + cip_ann
        )),

        np.max(np.abs(
            uip_rw_ann
            - expect_diff_rw_ann
            - a_ann
            + cip_ann
        )),

        np.max(np.abs(
            rho_diff - p_change_ou
        ))

    ]

})


# %% Excel output

excel_path = OUTPUT / 'UIP_Analysis_Results.xlsx'


def write_time_series(writer, name, values):

    pd.DataFrame(

        values,

        index=dates,

        columns=LABELS

    ).to_excel(

        writer,

        sheet_name=name,

        index_label='Date'

    )


with pd.ExcelWriter(
    excel_path,
    engine='openpyxl'
) as writer:

    # Summary sheets.

    settings.to_excel(
        writer,
        sheet_name='Settings',
        index=False
    )

    summary.to_excel(
        writer,
        sheet_name='Summary bp',
        index=False
    )

    thesis_table.to_excel(
        writer,
        sheet_name='Thesis Table bp'
    )

    adjustments.to_excel(
        writer,
        sheet_name='Pricing Adjustment bp',
        index=False
    )

    signed_summary.to_excel(
        writer,
        sheet_name='Signed Summary bp',
        index=False
    )

    summary_non_ann.to_excel(
        writer,
        sheet_name='Summary Nonannual x10000',
        index=False
    )

    validation.to_excel(
        writer,
        sheet_name='Validation',
        index=False
    )

    # Annualized time series in basis points.

    annualized_series = [

        ('Q Expected Change bp', q_change_ann),

        ('P Expected Change OU bp', p_change_ou_ann),

        ('P Expected Change RW bp', p_change_rw_ann),

        ('Expectation Diff OU bp', expect_diff_ou_ann),

        ('Expectation Diff RW bp', expect_diff_rw_ann),

        ('Forward Premium bp', forward_premium_ann),

        ('Yield Differential bp', yield_diff),

        ('Risk Premium OU bp', rho_ou_ann),

        ('Risk Premium RW bp', rho_rw_ann),

        ('Risk Premium Diff bp', rho_diff_ann),

        ('CIP Deviations bp', cip_ann),

        ('UIP Deviations OU bp', uip_ou_ann),

        ('UIP Deviations RW bp', uip_rw_ann)

    ]

    for name, values in annualized_series:

        write_time_series(
            writer,
            name,
            BP * values
        )

    # Non-annualized time series multiplied by 10,000.

    nonannualized_series = [

        ('Q Expected Change x10000', q_change),

        ('P Change OU x10000', p_change_ou),

        ('P Change RW x10000', p_change_rw),

        ('Expect Diff OU x10000', expect_diff_ou),

        ('Expect Diff RW x10000', expect_diff_rw),

        ('Forward Premium x10000', forward_premium),

        ('Risk Premium OU x10000', rho_ou),

        ('Risk Premium RW x10000', rho_rw),

        ('Risk Premium Diff x10000', rho_diff),

        ('CIP Deviations x10000', cip),

        ('UIP Deviations OU x10000', uip_ou),

        ('UIP Deviations RW x10000', uip_rw)

    ]

    for name, values in nonannualized_series:

        write_time_series(
            writer,
            name,
            BP * values
        )

    # Conditional expectations of future log spot levels.

    level_series = [

        ('Q Expected Log Spot', q_expect),

        ('P Expected Log Spot OU', p_expect_ou),

        ('P Expected Log Spot RW', p_expect_rw)

    ]

    for name, values in level_series:

        write_time_series(
            writer,
            name,
            values
        )

    # Basic Excel formatting.

    for worksheet in writer.sheets.values():

        worksheet.freeze_panes = 'B2'

        worksheet.column_dimensions['A'].width = 22

        for column in worksheet.iter_cols(
            min_col=2,
            max_col=worksheet.max_column
        ):

            letter = column[0].column_letter

            header = str(column[0].value)

            worksheet.column_dimensions[letter].width = min(
                max(len(header) + 2, 14),
                48
            )

    writer.sheets[
        'Thesis Table bp'
    ].column_dimensions['A'].width = 48

    writer.sheets[
        'Settings'
    ].column_dimensions['A'].width = 35

    writer.sheets[
        'Settings'
    ].column_dimensions['B'].width = 45

    writer.sheets[
        'Validation'
    ].column_dimensions['A'].width = 55


# %% Print results

print('\n' + '=' * 75)
print('UIP ANALYSIS')
print('=' * 75)

print('\nEstimated exchange rate parameters:')

print(f'Kappa P: {kappa:.8f}')
print(f'Theta P: {theta:.8f}')
print(f'FX sigma: {sigma:.8f}')

print('\nDeterministic pricing adjustments:')

print(
    adjustments.round(3).to_string(index=False)
)

print('\nSummary table for the thesis:')
print('Mean absolute annualized magnitudes (bp)')

print(
    thesis_table.round(2).to_string()
)

print('\nValidation:')

print(
    validation.to_string(index=False)
)

print('\nAll model identities verified.')

print('\nExcel results saved to:')
print(excel_path)
