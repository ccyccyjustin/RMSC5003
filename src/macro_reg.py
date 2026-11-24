"""CPI / Inflation / Forward-implied carry (1M, 3M) predictive regressions for G10 FX pairs.

All signals are built strictly point-in-time and mapped to the 55 cross pairs with
`strategy.create_pair_returns(..., base_ccy='USD')`, following the OIS/LIBOR analysis.

Sign conventions (same as the rest of the repo)
-----------------------------------------------
- rets_u        : daily log return of CCY/USD (positive = CCY appreciates vs USD).
- ImpCarry*_ann : annualized forward-implied carry of CCY vs USD (positive = CCY rate > USD rate).
- Pair 'AAABBB' : leg AAA minus leg BBB, e.g. carry_AUDJPY = carry_AUD - carry_JPY.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

import strategy as st
from stats import decompose_indicator_causal

TRADING_DAYS = 252
M1 = 22   # ~1 month of trading days
M3 = 63   # ~3 months of trading days


# ----------------------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------------------
def load_inputs(data_dir: str | Path = '../data/research') -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    names = ['rets_u', 'CPI', 'ImpCarry1M_ann', 'ImpCarry3M_ann']
    return {n: pd.read_csv(data_dir / f'{n}.csv', index_col=0, parse_dates=True) for n in names}


# ----------------------------------------------------------------------------------------
# 2. Point-in-time CPI signals
# ----------------------------------------------------------------------------------------
def lag_release(cpi: pd.DataFrame, release_lag: int = M1) -> pd.DataFrame:
    """CPI is stamped at the reference month-end but published 2-6 weeks later.

    Shifting by `release_lag` trading days makes the value usable only after publication.
    """
    return cpi.shift(release_lag)


def build_cpi_signals(
    cpi: pd.DataFrame,
    release_lag: int = M1,
    deseasonalize: bool = True,
    trend_span: int = 520,
) -> dict[str, pd.DataFrame]:
    """Returns annualized single-currency CPI signals (decimal units).

    - 'Inflation'   : YoY log CPI change (12M inflation level).
    - 'CPI_Mom'     : 3M log CPI change, annualized, seasonally adjusted with the causal
                      (prior-years-only) monthly seasonal component.
    - 'CPI_Accel'   : CPI_Mom - Inflation (is inflation re-accelerating vs. its 12M pace?).
    """
    log_cpi = np.log(lag_release(cpi, release_lag))
    inflation = log_cpi - log_cpi.shift(TRADING_DAYS)

    chg_1m = log_cpi - log_cpi.shift(M1)
    seasonal = pd.DataFrame(0.0, index=chg_1m.index, columns=chg_1m.columns)
    if deseasonalize:
        comp, _ = decompose_indicator_causal(chg_1m, trend_span=trend_span, season_freq='month')
        seasonal = comp['seasonal'].reindex_like(chg_1m).fillna(0.0)
    chg_1m_sa = chg_1m - seasonal
    cpi_mom = (chg_1m_sa + chg_1m_sa.shift(M1) + chg_1m_sa.shift(2 * M1)) * (TRADING_DAYS / M3)

    return {
        'Inflation': inflation,
        'CPI_Mom': cpi_mom,
        'CPI_Accel': cpi_mom - inflation,
    }


# ----------------------------------------------------------------------------------------
# 3. Pair panels
# ----------------------------------------------------------------------------------------
def to_pairs(df: pd.DataFrame) -> pd.DataFrame:
    return st.create_pair_returns(df, base_ccy='USD')


def build_pair_panels(inputs: dict[str, pd.DataFrame], release_lag: int = M1) -> dict:
    """Builds every X (signal) and Y (target) panel at the 55-pair level.

    X (annualized, % points) : Inflation, CPI_Mom, CPI_Accel, ImpCarry1M, ImpCarry3M, RealCarry3M
    Y (daily, decimal)       : Spot (pair spot log return), Total (spot + 3M carry accrual)
    Y (level, % points)      : ImpCarry3M level, for forward-change targets.
    """
    rets_u = inputs['rets_u']
    idx = rets_u.index
    cpi_sig = build_cpi_signals(inputs['CPI'].reindex(idx), release_lag=release_lag)

    carry1 = inputs['ImpCarry1M_ann'].reindex(idx).ffill(limit=2)
    carry3 = inputs['ImpCarry3M_ann'].reindex(idx).ffill(limit=2)

    X = {k: to_pairs(v) * 100 for k, v in cpi_sig.items()}
    X['ImpCarry1M'] = to_pairs(carry1) * 100
    X['ImpCarry3M'] = to_pairs(carry3) * 100
    # Real carry: nominal forward carry minus (lagged) inflation differential
    X['RealCarry3M'] = X['ImpCarry3M'] - X['Inflation']

    spot = to_pairs(rets_u)
    # Carry accrual on the 3M forward (the actual carry-trade instrument), day-count act/360
    dt = idx.to_series().diff().dt.days.fillna(1.0).clip(upper=5.0) / 360.0
    carry_ret = to_pairs(carry3).shift(1).mul(dt, axis=0)
    total = spot + carry_ret

    return {'X': X, 'spot': spot, 'total': total, 'carry3_level': X['ImpCarry3M']}


def forward_return(y: pd.DataFrame, h: int, annualize: bool = True) -> pd.DataFrame:
    """Cumulative return over (t, t+h], aligned at t; annualized in % points."""
    fwd = y.rolling(h, min_periods=int(h * 0.8)).sum().shift(-h)
    if annualize:
        fwd = fwd * (TRADING_DAYS / h) * 100
    return fwd


def forward_change(level: pd.DataFrame, h: int) -> pd.DataFrame:
    """Change of a level series over (t, t+h], aligned at t."""
    return level.shift(-h) - level


# ----------------------------------------------------------------------------------------
# 4. Pooled predictive regressions with Driscoll-Kraay standard errors
# ----------------------------------------------------------------------------------------
def winsorize_panel(df: pd.DataFrame, q: float = 0.01) -> pd.DataFrame:
    lo, hi = np.nanquantile(df.values, [q, 1 - q])
    return df.clip(lower=lo, upper=hi)


def panel_regression(
    x_dict: dict[str, pd.DataFrame],
    y: pd.DataFrame,
    h: int,
    start: str | None = None,
    end: str | None = None,
    winsor: float | None = 0.01,
    demean_time: bool = False,
) -> dict:
    """Pooled OLS: y_{i,t->t+h} = a + sum_k b_k * x^k_{i,t} + e, Driscoll-Kraay HAC (maxlags=h).

    `demean_time=True` removes the date fixed effect (pure cross-sectional / relative-value test).
    """
    cols = y.columns
    for v in x_dict.values():
        cols = cols.intersection(v.columns)

    frames = {k: v.loc[start:end, cols] for k, v in x_dict.items()}
    if winsor:
        frames = {k: winsorize_panel(v, winsor) for k, v in frames.items()}
    frames['y'] = y.loc[start:end, cols]

    df = pd.concat({k: v.stack() for k, v in frames.items()}, axis=1).dropna()
    df.index.names = ['Date', 'Pair']
    if len(df) < 500:
        return {'n': len(df)}

    if demean_time:
        df = df - df.groupby(level='Date').transform('mean')

    regs = list(x_dict.keys())
    X = sm.add_constant(df[regs]) if not demean_time else df[regs]
    time_codes = pd.factorize(df.index.get_level_values('Date'))[0]
    model = sm.OLS(df['y'], X).fit(
        cov_type='hac-groupsum', cov_kwds={'time': time_codes, 'maxlags': h}
    )
    return {
        'model': model,
        'n': int(model.nobs),
        'n_dates': int(df.index.get_level_values('Date').nunique()),
        'n_pairs': int(df.index.get_level_values('Pair').nunique()),
    }


def summarize_univariate(
    X: dict[str, pd.DataFrame],
    y: pd.DataFrame,
    horizons: list[int],
    periods: dict[str, tuple] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Beta / DK t-stat / R2 for each signal x horizon x sub-period (one regressor at a time)."""
    periods = periods or {'Full': (None, None)}
    rows = []
    for name, x in X.items():
        for h in horizons:
            y_fwd = forward_return(y, h) if y is not None else None
            for p_name, (s, e) in periods.items():
                res = panel_regression({name: x}, y_fwd, h, start=s, end=e, **kwargs)
                if 'model' not in res:
                    continue
                m = res['model']
                rows.append({
                    'Signal': name, 'Horizon': h, 'Period': p_name,
                    'Beta': m.params[name], 'SE': m.bse[name], 't(DK)': m.tvalues[name],
                    # UIP benchmark on spot: beta = -1 (high-rate currency depreciates by the carry)
                    't(Beta=-1)': (m.params[name] + 1.0) / m.bse[name],
                    'p': m.pvalues[name], 'R2 (%)': m.rsquared * 100,
                    'N': res['n'], 'Dates': res['n_dates'],
                })
    return pd.DataFrame(rows).set_index(['Signal', 'Horizon', 'Period'])


def summarize_multivariate(
    X: dict[str, pd.DataFrame],
    y_fwd: pd.DataFrame,
    h: int,
    periods: dict[str, tuple] | None = None,
    standardize: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Horse-race regression; with `standardize` each X is z-scored so betas are per 1 s.d."""
    periods = periods or {'Full': (None, None)}
    if standardize:
        X = {k: (v - np.nanmean(v.values)) / np.nanstd(v.values) for k, v in X.items()}
    out = {}
    for p_name, (s, e) in periods.items():
        res = panel_regression(X, y_fwd, h, start=s, end=e, **kwargs)
        if 'model' not in res:
            continue
        m = res['model']
        col = {}
        for k in X:
            col[(k, 'Beta')] = m.params[k]
            col[(k, 't(DK)')] = m.tvalues[k]
        col[('Model', 'R2 (%)')] = m.rsquared * 100
        col[('Model', 'N')] = res['n']
        out[p_name] = col
    return pd.DataFrame(out)


def ic_by_pair(x: pd.DataFrame, y_fwd: pd.DataFrame, start=None, end=None) -> pd.Series:
    """Time-series correlation of x_t with y_{t->t+h} for each pair (sign consistency check)."""
    cols = x.columns.intersection(y_fwd.columns)
    xs, ys = x.loc[start:end, cols], y_fwd.loc[start:end, cols]
    return xs.corrwith(ys).dropna()


# ----------------------------------------------------------------------------------------
# 5. Plots
# ----------------------------------------------------------------------------------------
TARGET_COLORS = {'Spot': '#2a78d6', 'Total': '#eb6834'}


def plot_beta_by_horizon(tables: dict[str, pd.DataFrame], signals: list[str], period: str,
                         ncols: int = 3, figsize_per: tuple = (5.2, 3.6), title: str | None = None):
    """Small multiples: beta +/- 1.96 SE (Driscoll-Kraay) against forecast horizon, one panel per signal."""
    import matplotlib.pyplot as plt

    nrows = int(np.ceil(len(signals) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows),
                             squeeze=False)
    for i, sig in enumerate(signals):
        ax = axes[i // ncols][i % ncols]
        for j, (tgt, tbl) in enumerate(tables.items()):
            sub = tbl.xs((sig, period), level=('Signal', 'Period'))
            hs = sub.index.to_numpy()
            x = np.arange(len(hs)) + (j - 0.5 * (len(tables) - 1)) * 0.15
            ax.errorbar(x, sub['Beta'], yerr=1.96 * sub['SE'], fmt='o', ms=8, lw=2, capsize=0,
                        color=TARGET_COLORS.get(tgt), label=tgt)
        ax.axhline(0, color='#6b6b6b', lw=1)
        if sig.startswith('ImpCarry') or sig.startswith('RealCarry'):
            ax.axhline(-1, color='#6b6b6b', lw=1, ls=':', label='UIP (spot) = -1')
        ax.set_xticks(np.arange(len(hs)))
        ax.set_xticklabels([f'{h}D' for h in hs])
        ax.set_title(sig, fontweight='bold')
        ax.grid(axis='y', alpha=0.25)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        if i % ncols == 0:
            ax.set_ylabel('Beta (ann. % return per 1pp signal)')
    for k in range(len(signals), nrows * ncols):
        axes[k // ncols][k % ncols].axis('off')
    handles, labels = axes[0][0].get_legend_handles_labels()
    for ax in axes.flat:
        h2, l2 = ax.get_legend_handles_labels()
        for h_, l_ in zip(h2, l2):
            if l_ not in labels:
                handles.append(h_); labels.append(l_)
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    if title:
        fig.suptitle(title, y=1.07, fontweight='bold')
    plt.tight_layout()
    plt.show()


def lead_lag_grid(x: pd.DataFrame, y_dict: dict[str, pd.DataFrame], horizons: list[int],
                  start: str, end: str, ind_name: str, n_bar_max: int = 30, corr_method: str = 'pearson'):
    """Friend's OIS lead-lag analysis (stats.ts_forward_corr), as a rows=target x cols=horizon grid."""
    import matplotlib.pyplot as plt
    import stats

    fig, axes = plt.subplots(len(y_dict), len(horizons), figsize=(6 * len(horizons), 4.5 * len(y_dict)),
                             squeeze=False)
    X = x.loc[start:end]
    for r, (y_name, y) in enumerate(y_dict.items()):
        Y = y.loc[start:end]
        cols = X.columns.intersection(Y.columns)
        for c, h in enumerate(horizons):
            step = int(np.ceil(2 * h / n_bar_max))
            lag_grids = np.arange(-h, h, step)
            ll = stats.ts_forward_corr(X[cols], Y[cols], horizon=h, lag_grids=lag_grids,
                                       weights='ewm', corr_method=corr_method)
            stats.plot_lead_lag_corr(ll, title=f'{ind_name} vs {y_name} - {h}D', ax=axes[r][c])
            axes[r][c].tick_params(axis='x', labelrotation=90, labelsize=7)
    fig.suptitle(f'Lead-lag forward correlation: {ind_name} ({start}-{end}); '
                 f'lag > 0 = signal leads', fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.show()
