"""Signal overlays on the baseline FX carry strategy.

S1: option-implied crash price (25D risk reversal, CrashPrice = -VolSkew)
S2: funding-liquidity stress (VIX)

Every overlay is a leverage multiplier m_t applied on top of the baseline weights w_t:
    w_overlay_t = m_t * w_t,     PnL_{t+1} = w_overlay_t . r_{t+1}
m_t only uses information available at the close of t - `lag` (default lag = 1 day,
i.e. one extra day of delay on top of the standard t -> t+1 execution, to be safe about
VIX (NY 16:15) / option-quote vs. FX close timing).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from scipy import stats

import strategy as st
import volatility as vol

DATA_DIR = Path(__file__).resolve().parent.parent / 'data' / 'research'
ANN = 252.0
_PD_VER = tuple(int(x) for x in pd.__version__.split('.')[:2])
M_FREQ = 'ME' if _PD_VER >= (2, 2) else 'M'


# ==============================================================================
# Data
# ==============================================================================

def _read(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / f'{name}.csv', index_col=0, parse_dates=True)


def build_baseline(
    data_dir: Path = DATA_DIR,
    target_vol: float = 0.10,
    cov_span: int = 120,
    min_cov_obs: int = 60,
) -> dict:
    """Rebuilds Strategy.ipynb Stage 1 ('1. Baseline All-Pair Carry', 10% ex-ante vol target).

    Returns dict with daily total returns `tot` (CCY/USD legs), baseline weights `w`
    (set at close t, earn r_{t+1}), baseline `pnl`, and the inputs.
    """
    rets_u = _read('rets_u', data_dir)
    carry = _read('ImpCarry1M_ann', data_dir)
    secs = list(rets_u.columns)

    delta_d = rets_u.index.to_series().diff().dt.days.fillna(1.0).clip(upper=5.0)
    carry_ff = carry.ffill(limit=2)
    carry_ret = carry_ff.shift(1).mul(delta_d / 360.0, axis=0)
    tot = rets_u + carry_ret

    cov_secs = vol.ewm_cov(rets_u[secs], span=cov_span, min_periods=min_cov_obs)

    carry_sig = st.remove_invalid_signal(carry_ff)
    carry_sig = carry_sig[rets_u.notna()]
    carry_sig = carry_sig.rank(pct=True, axis=1)
    carry_sig = carry_sig.sub(carry_sig.mean(axis=1), axis=0)
    sig_raw = st.create_pair_returns(carry_sig, base_ccy='USD')

    _, w = st.build_baseline_carry_signal(sig_raw=sig_raw, secs=secs, cov_u=cov_secs, target_vol=target_vol)
    pnl = portfolio_pnl(w, tot)
    return {'rets_u': rets_u, 'carry': carry_ff, 'tot': tot, 'w': w, 'pnl': pnl, 'secs': secs}


def align(x: pd.Series | pd.DataFrame, index: pd.DatetimeIndex, limit: int = 3):
    """Aligns a daily series to the FX trading calendar with a bounded forward-fill (no look-ahead)."""
    full = x.index.union(index)
    return x.reindex(full).ffill(limit=limit).reindex(index)


def load_vix(index: pd.DatetimeIndex, data_dir: Path = DATA_DIR) -> pd.Series:
    return align(_read('Liquidity', data_dir)['VIX Index'], index).rename('VIX')


def load_crash_price(index: pd.DatetimeIndex, secs: list[str], data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """CrashPrice = -VolSkew = IV(25D put FCY) - IV(25D call FCY), vol points. High = FCY crash insurance expensive."""
    vs = _read('VolSkew', data_dir).reindex(columns=secs)
    return -align(vs, index, limit=5)


# ==============================================================================
# Scores (all strictly causal: value at t uses data <= t)
# ==============================================================================

def rolling_z(x: pd.Series | pd.DataFrame, window: int = 252, min_periods: int = 126):
    m = x.rolling(window, min_periods=min_periods).mean()
    s = x.rolling(window, min_periods=min_periods).std()
    return (x - m) / s.replace(0.0, np.nan)


def vix_scores(vix: pd.Series, window: int = 252, spike_days: int = 5) -> pd.DataFrame:
    """VIX stress scores in rolling-SD units.

    level : z-score of log(VIX) vs its trailing 1Y distribution ("VIX is high")
    spike : z-score of the `spike_days` log change ("VIX is rising fast")
    """
    lv = np.log(vix)
    return pd.DataFrame({
        'level': rolling_z(lv, window),
        'spike': rolling_z(lv.diff(spike_days), window),
    })


def crash_scores(w: pd.DataFrame, crash_price: pd.DataFrame, window: int = 252, chg_days: int = 5) -> dict:
    """Exposure-weighted crash-price scores for the portfolio.

    Per currency, CrashPrice is first z-scored against its own trailing year (removes the
    structural JPY/CHF positive RR level). Then e_{i,t} = sign(w_{i,t}) * z_{i,t} is the crash
    price *against our position* (long AUD & AUD puts expensive -> e > 0; short JPY & JPY calls
    expensive -> CrashPrice_JPY < 0 -> e > 0). Portfolio score = |w|-weighted mean of e,
    re-standardized so thresholds are in SD units.
    """
    cz = rolling_z(crash_price, window).reindex(index=w.index, columns=w.columns)
    expo = w.where(cz.notna() & (w != 0))
    leg = np.sign(expo) * cz
    agg = (expo.abs() * leg).sum(axis=1, min_count=1) / expo.abs().sum(axis=1, min_count=1)
    return {
        'leg': leg,                                   # per-currency exposure-signed z
        'level': rolling_z(agg, window),              # portfolio: insurance expensive vs. normal
        'change': rolling_z(agg.diff(chg_days), window),  # portfolio: insurance getting expensive fast
    }


def realized_vol_score(pnl: pd.Series, fast: int = 20, window: int = 252) -> pd.Series:
    """Placebo score from the strategy's own realized vol (same transform as VIX 'level')."""
    rv = pnl.ewm(span=fast, min_periods=fast).std()
    return rolling_z(np.log(rv), window).rename('rv_level')


# ==============================================================================
# Rules: score -> leverage multiplier
# ==============================================================================

def rule_threshold(score: pd.Series, z_in: float = 2.0, cut: float = 0.5) -> pd.Series:
    """Binary: m = cut when score > z_in, else 1."""
    return pd.Series(np.where(score > z_in, cut, 1.0), index=score.index, name='mult')


def rule_linear(score: pd.Series, z0: float = 1.0, slope: float = 0.25, floor: float = 0.25) -> pd.Series:
    """Continuous de-leveraging: m = clip(1 - slope * (score - z0)+, floor, 1)."""
    m = 1.0 - slope * (score - z0).clip(lower=0.0)
    return m.clip(lower=floor, upper=1.0).fillna(1.0).rename('mult')


def rule_hysteresis(
    enter: pd.Series,
    exit_: pd.Series | None = None,
    z_in: float = 2.0,
    z_out: float = 1.0,
    cut: float = 0.5,
    recover_halflife: float = 10.0,
) -> pd.Series:
    """Cut fast, recover slowly.

    Enter stress when `enter` > z_in; leave only when `exit_` < z_out. In stress the target is
    `cut`; when stress ends the multiplier glides back to 1 with the given half-life (days).
    """
    exit_ = enter if exit_ is None else exit_.reindex(enter.index)
    e, x = enter.to_numpy(float), exit_.to_numpy(float)
    a = 1.0 - 0.5 ** (1.0 / recover_halflife)
    out = np.ones(len(e))
    stressed, prev = False, 1.0
    for t in range(len(e)):
        if not stressed and np.isfinite(e[t]) and e[t] > z_in:
            stressed = True
        elif stressed and np.isfinite(x[t]) and x[t] < z_out:
            stressed = False
        target = cut if stressed else 1.0
        prev = target if target <= prev else prev + a * (target - prev)
        if prev > 0.99:
            prev = 1.0
        out[t] = prev
    return pd.Series(out, index=enter.index, name='mult')


def rule_cut_then_boost(
    score: pd.Series,
    z_in: float = 2.0,
    z_out: float = 0.5,
    drop: float = 1.0,
    cut: float = 0.5,
    boost: float = 1.5,
) -> pd.Series:
    """Cut while stress builds, add leverage once stress has clearly peaked.

    normal -> stress when score > z_in (m = cut); stress -> recovery once score has fallen
    `drop` SD below the episode peak (m = boost); recovery -> normal when score < z_out;
    a new high during recovery re-enters stress. Tests BNP (2008) Table 8: after VIX spikes,
    future carry returns are higher.
    """
    s = score.to_numpy(float)
    out = np.ones(len(s))
    state, peak = 'normal', -np.inf
    for t in range(len(s)):
        x = s[t]
        if np.isfinite(x):
            if state == 'normal' and x > z_in:
                state, peak = 'stress', x
            elif state == 'stress':
                peak = max(peak, x)
                if x < peak - drop:
                    state = 'recovery'
            elif state == 'recovery':
                if x > peak:
                    state, peak = 'stress', x
                elif x < z_out:
                    state = 'normal'
        out[t] = {'normal': 1.0, 'stress': cut, 'recovery': boost}[state]
    return pd.Series(out, index=score.index, name='mult')


def rule_leg_linear(leg_score: pd.DataFrame, z0: float = 1.0, slope: float = 0.25, floor: float = 0.25) -> pd.DataFrame:
    """Per-currency version of rule_linear (only legs whose crash price is high *against* us are cut)."""
    m = 1.0 - slope * (leg_score - z0).clip(lower=0.0)
    return m.clip(lower=floor, upper=1.0).fillna(1.0)


def combine(*mults: pd.Series, how: str = 'product', floor: float = 0.0, cap: float = 2.0) -> pd.Series:
    df = pd.concat(mults, axis=1).fillna(1.0)
    m = df.prod(axis=1) if how == 'product' else df.min(axis=1)
    return m.clip(lower=floor, upper=cap).rename('mult')


# ==============================================================================
# Overlay application & P&L
# ==============================================================================

def portfolio_pnl(w: pd.DataFrame, tot: pd.DataFrame) -> pd.Series:
    return (w.shift(1) * tot[w.columns]).sum(axis=1, min_count=1)


def apply_overlay(w: pd.DataFrame, mult: pd.Series | pd.DataFrame, lag: int = 1) -> pd.DataFrame:
    """w_overlay_t = m_{t-lag} * w_t (missing multiplier -> 1, i.e. fall back to baseline)."""
    if isinstance(mult, pd.DataFrame):
        m = mult.reindex(index=w.index, columns=w.columns).shift(lag).fillna(1.0)
        return w * m
    m = mult.reindex(w.index).shift(lag).fillna(1.0)
    return w.mul(m, axis=0)


def run_overlay(base: dict, mult, lag: int = 1) -> dict:
    w_ov = apply_overlay(base['w'], mult, lag=lag)
    return {'w': w_ov, 'pnl': portfolio_pnl(w_ov, base['tot']), 'mult': mult}


# ==============================================================================
# Evaluation
# ==============================================================================

def turnover(w: pd.DataFrame) -> pd.Series:
    return w.fillna(0.0).diff().abs().sum(axis=1)


def perf_metrics(
    r: pd.Series,
    w: pd.DataFrame | None = None,
    mult: pd.Series | None = None,
    cost_bps: float = 1.0,
) -> dict:
    """Daily log-return performance & tail-risk metrics (VaR/ES are historical, positive = loss, %)."""
    r = r.dropna()
    if len(r) < 60:
        return {}
    mu, sd = r.mean() * ANN, r.std(ddof=1) * np.sqrt(ANN)
    dn = r[r < 0].std(ddof=1) * np.sqrt(ANN)
    eq = np.exp(r.cumsum())
    mdd = float((eq / eq.cummax() - 1.0).min())
    q95, q99 = np.quantile(r, 0.05), np.quantile(r, 0.01)
    out = {
        'AnnRet (%)': mu * 100, 'AnnVol (%)': sd * 100, 'Sharpe': mu / sd, 'Sortino': mu / dn,
        'MaxDD (%)': mdd * 100, 'Calmar': mu / abs(mdd),
        'Skew': stats.skew(r, bias=False), 'ExKurt': stats.kurtosis(r, bias=False),
        'Worst Wk (%)': r.resample('W-FRI').sum().min() * 100,
        'Worst Mo (%)': r.resample(M_FREQ).sum().min() * 100,
        'VaR95 (%)': -q95 * 100, 'ES95 (%)': -r[r <= q95].mean() * 100,
        'VaR99 (%)': -q99 * 100, 'ES99 (%)': -r[r <= q99].mean() * 100,
    }
    if w is not None:
        to = turnover(w).reindex(r.index).fillna(0.0)
        net = r - to * cost_bps * 1e-4
        out['Turnover (x/yr)'] = to.mean() * ANN
        out[f'Sharpe net {cost_bps:g}bp'] = net.mean() / net.std(ddof=1) * np.sqrt(ANN)
    if mult is not None:
        m = mult.reindex(r.index).fillna(1.0)
        out['Avg Lev'] = m.mean()
        out['% Days Cut'] = (m < 0.999).mean() * 100
    return out


def perf_table(runs: dict[str, dict], start=None, end=None, cost_bps: float = 1.0) -> pd.DataFrame:
    """runs: {name: {'pnl': Series, 'w': DataFrame, 'mult': Series|None}} -> metrics table."""
    rows = {}
    for k, v in runs.items():
        r = v['pnl'].loc[start:end]
        mult = v.get('mult')
        if isinstance(mult, pd.DataFrame):
            mult = None
        rows[k] = perf_metrics(r, v.get('w'), mult, cost_bps=cost_bps)
    return pd.DataFrame(rows).T


def vol_match(runs: dict[str, dict], ref_key: str, start=None, end=None) -> dict[str, dict]:
    """Rescales each P&L by one constant so its realized vol over [start, end] equals the reference.

    Sharpe/skew are unchanged; MaxDD/VaR/ES become comparable at equal risk. The constant is
    ex-post, so this is a comparison device, not a tradable strategy.
    """
    sd0 = runs[ref_key]['pnl'].loc[start:end].std()
    out = {}
    for k, v in runs.items():
        c = sd0 / v['pnl'].loc[start:end].std()
        out[k] = {'pnl': v['pnl'] * c, 'w': None if v.get('w') is None else v['w'] * c, 'mult': None}
    return out


def sharpe_diff_bootstrap(
    a: pd.Series, b: pd.Series, block: int = 21, n_boot: int = 2000, seed: int = 0,
) -> dict:
    """Circular block bootstrap of SR(a) - SR(b) on common dates (robust to fat tails & autocorrelation)."""
    j = pd.concat({'a': a, 'b': b}, axis=1).dropna().to_numpy()
    T = len(j)
    sr = lambda x: x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(ANN)
    s0 = sr(j)
    d0 = float(s0[0] - s0[1])
    rng = np.random.default_rng(seed)
    n_blk = int(np.ceil(T / block))
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, T, n_blk)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % T).ravel()[:T]
        s = sr(j[idx])
        diffs[i] = s[0] - s[1]
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {'SR diff': d0, 'CI 2.5%': np.quantile(diffs, 0.025), 'CI 97.5%': np.quantile(diffs, 0.975), 'p (two-sided)': p}


def sharpe_tests(runs: dict[str, dict], base_key: str, start=None, end=None, **kw) -> pd.DataFrame:
    base = runs[base_key]['pnl'].loc[start:end]
    return pd.DataFrame({
        k: sharpe_diff_bootstrap(v['pnl'].loc[start:end], base, **kw)
        for k, v in runs.items() if k != base_key
    }).T


CRISIS_WINDOWS = {
    'LTCM / JPY 1998': ('1998-08-01', '1998-10-31'),
    'GFC 2008': ('2008-08-01', '2009-03-31'),
    'Euro crisis 2011': ('2011-07-01', '2011-10-31'),
    'SNB 2015': ('2015-01-12', '2015-01-30'),
    'CNY deval 2015': ('2015-08-10', '2015-09-30'),
    'Volmageddon 2018': ('2018-01-26', '2018-02-28'),
    'COVID 2020': ('2020-02-20', '2020-04-30'),
    'Gilts / USD 2022': ('2022-08-01', '2022-10-31'),
    'JPY unwind 2024': ('2024-07-15', '2024-08-30'),
}


def episode_table(runs: dict[str, dict], windows: dict[str, tuple] = CRISIS_WINDOWS, post_days: int = 63) -> pd.DataFrame:
    """Cumulative P&L (%) inside each crisis window and over the `post_days` after it (does a cut miss the rebound?)."""
    rows = {}
    for ep, (s0, s1) in windows.items():
        row = {}
        for k, v in runs.items():
            p = v['pnl'].dropna()
            if p.index.min() > pd.Timestamp(s0):
                continue
            inside = p.loc[s0:s1]
            after = p.loc[pd.Timestamp(s1) + pd.Timedelta(days=1):].iloc[:post_days]
            row[(k, 'crisis')] = inside.sum() * 100
            row[(k, f'next {post_days}D')] = after.sum() * 100
        if row:
            rows[ep] = row
    return pd.DataFrame(rows).T


def forward_return_buckets(
    pnl: pd.Series, score: pd.Series, horizons=(5, 21, 63), n_bins: int = 5, start=None, end=None,
) -> pd.DataFrame:
    """Mean annualized baseline return over (t, t+h] by quintile of the score at t (non-overlap not imposed)."""
    out = {}
    s = score.loc[start:end]
    for h in horizons:
        fwd = pnl.rolling(h).sum().shift(-h).reindex(s.index) * (ANN / h) * 100
        j = pd.concat({'s': s, 'f': fwd}, axis=1).dropna()
        j['bin'] = pd.qcut(j['s'], n_bins, labels=[f'Q{i + 1}' for i in range(n_bins)])
        out[f'{h}D fwd ret (ann %)'] = j.groupby('bin', observed=False)['f'].mean()
    rng = pd.concat({'s': s}, axis=1).dropna()
    rng['bin'] = pd.qcut(rng['s'], n_bins, labels=[f'Q{i + 1}' for i in range(n_bins)])
    out['score range'] = rng.groupby('bin', observed=False)['s'].agg(lambda x: f'[{x.min():+.2f}, {x.max():+.2f}]')
    return pd.DataFrame(out)


def forward_tail_buckets(pnl: pd.Series, score: pd.Series, h: int = 21, n_bins: int = 5, start=None, end=None) -> pd.DataFrame:
    """Forward-window tail stats by score quintile: does the score flag upcoming crashes?"""
    s = score.loc[start:end]
    rows = {}
    j = pd.concat({'s': s}, axis=1).dropna()
    j['bin'] = pd.qcut(j['s'], n_bins, labels=[f'Q{i + 1}' for i in range(n_bins)])
    for b, g in j.groupby('bin', observed=False):
        days = []
        for t in g.index:
            loc = pnl.index.get_loc(t)
            days.append(pnl.iloc[loc + 1: loc + 1 + h].to_numpy())
        x = np.concatenate(days) if days else np.array([])
        x = x[np.isfinite(x)]
        q = np.quantile(x, 0.05)
        rows[b] = {
            f'Next-{h}D daily vol (ann %)': x.std(ddof=1) * np.sqrt(ANN) * 100,
            f'Next-{h}D daily skew': stats.skew(x, bias=False),
            f'Next-{h}D VaR95 (%)': -q * 100,
            f'Next-{h}D ES95 (%)': -x[x <= q].mean() * 100,
        }
    return pd.DataFrame(rows).T


def grid_search(
    base: dict,
    make_mult,
    grid: list[dict],
    splits: dict[str, tuple],
    lag: int = 1,
    metrics=('Sharpe', 'MaxDD (%)', 'ES99 (%)', 'Avg Lev'),
) -> pd.DataFrame:
    """Evaluates make_mult(**params) for each params dict over named sample splits."""
    rows = []
    base_m = {s: perf_metrics(base['pnl'].loc[s0:s1]) for s, (s0, s1) in splits.items()}
    for p in grid:
        run = run_overlay(base, make_mult(**p), lag=lag)
        row = dict(p)
        for sname, (s0, s1) in splits.items():
            r = run['pnl'].loc[s0:s1]
            m = perf_metrics(r, mult=run['mult'] if isinstance(run['mult'], pd.Series) else None)
            b = base_m[sname]
            for k in metrics:
                if k in m:
                    row[f'{sname} {k}'] = m[k]
            row[f'{sname} dSharpe'] = m['Sharpe'] - b['Sharpe']
            # Tail SHAPE at equal risk: rescale to the baseline's realized vol on this split
            vm = perf_metrics(r * (b['AnnVol (%)'] / m['AnnVol (%)']))
            row[f'{sname} VM ES99'] = vm['ES99 (%)']
            row[f'{sname} VM MaxDD'] = vm['MaxDD (%)']
            row[f'{sname} VM WorstMo'] = vm['Worst Mo (%)']
            row[f'{sname} dVM ES99'] = vm['ES99 (%)'] - b['ES99 (%)']
        rows.append(row)
    return pd.DataFrame(rows)


def select_params(
    gs: pd.DataFrame, objective: str = 'IS VM ES99', minimize: bool = True,
    constraint: str = 'IS dSharpe', constraint_min: float = 0.0,
) -> pd.Series:
    """Picks the grid row optimizing `objective` among rows satisfying `constraint >= constraint_min`.

    Default: smallest in-sample ES99 at equal vol (tail shape, not position size), subject to the in-sample
    Sharpe not falling below the baseline's (no buying tail protection by giving up return).
    """
    ok = gs[gs[constraint] >= constraint_min]
    if ok.empty:
        ok = gs
    return ok.loc[ok[objective].idxmin() if minimize else ok[objective].idxmax()]


# ==============================================================================
# Plots
# ==============================================================================

PALETTE = ['#1f4e78', '#d95f02', '#1b9e77', '#7570b3', '#e7298a', '#66a61e', '#a6761d', '#7f8c8d']


def plot_overlay_dashboard(
    runs: dict[str, dict], base_key: str, start=None, end=None, title: str = '', save_path: str | None = None,
    roll: int = 504,
):
    """2x2: cumulative wealth, drawdown, multipliers, rolling Sharpe difference vs. baseline."""
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), dpi=120)
    keys = list(runs)
    col = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(keys)}
    base = runs[base_key]['pnl'].loc[start:end]

    ax = axes[0, 0]
    for k in keys:
        r = runs[k]['pnl'].loc[start:end].dropna()
        sr = r.mean() / r.std() * np.sqrt(ANN)
        ax.plot(np.exp(r.cumsum()), color=col[k], lw=2.0 if k == base_key else 1.4,
                ls='--' if k == base_key else '-', label=f'{k} (SR={sr:.2f})')
    ax.set_yscale('log')
    ax.set_title('A. Cumulative wealth ($1, log scale)', fontweight='bold')
    ax.legend(fontsize=8.5, loc='upper left')

    ax = axes[0, 1]
    for k in keys:
        r = runs[k]['pnl'].loc[start:end].dropna()
        eq = np.exp(r.cumsum())
        dd = (eq / eq.cummax() - 1.0) * 100
        ax.plot(dd, color=col[k], lw=2.0 if k == base_key else 1.2, ls='--' if k == base_key else '-',
                label=f'{k} (MaxDD={dd.min():.1f}%)')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title('B. Drawdown', fontweight='bold')
    ax.legend(fontsize=8.5, loc='lower left')

    ax = axes[1, 0]
    for k in keys:
        m = runs[k].get('mult')
        if m is None:
            continue
        if isinstance(m, pd.DataFrame):
            w0 = runs[base_key]['w'].abs().sum(axis=1)
            m = (runs[k]['w'].abs().sum(axis=1) / w0.replace(0, np.nan))
        m = m.loc[start:end].rolling(5, min_periods=1).mean()
        ax.plot(m, color=col[k], lw=1.0, alpha=0.85, label=f'{k} (avg={m.mean():.2f})')
    ax.axhline(1.0, color='black', ls=':', lw=0.9)
    ax.set_title('C. Leverage multiplier m_t (5D avg)', fontweight='bold')
    ax.legend(fontsize=8.5, loc='lower left')

    ax = axes[1, 1]
    rs = lambda x: x.rolling(roll, min_periods=roll // 2).mean() / x.rolling(roll, min_periods=roll // 2).std() * np.sqrt(ANN)
    for k in keys:
        if k == base_key:
            continue
        d = rs(runs[k]['pnl'].loc[start:end]) - rs(base)
        ax.plot(d, color=col[k], lw=1.3, label=k)
    ax.axhline(0.0, color='black', lw=0.9)
    ax.set_title(f'D. Rolling {roll}D Sharpe minus baseline', fontweight='bold')
    ax.legend(fontsize=8.5, loc='lower left')

    for ax in axes.ravel():
        ax.grid(True, ls='--', alpha=0.35)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(title, fontsize=13.5, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


def plot_score(score_dict: dict[str, pd.Series], events: dict[str, str] | None = None, title: str = '',
               thresholds=(1.0, 2.0), start=None, end=None, raw: pd.Series | None = None, raw_label: str = ''):
    n = len(score_dict) + (raw is not None)
    fig, axes = plt.subplots(n, 1, figsize=(17, 2.6 * n), dpi=120, sharex=True)
    axes = np.atleast_1d(axes)
    i = 0
    if raw is not None:
        axes[0].plot(raw.loc[start:end], color='#1f4e78', lw=0.9)
        axes[0].set_ylabel(raw_label)
        i = 1
    for (k, s), ax in zip(score_dict.items(), axes[i:]):
        ax.plot(s.loc[start:end], color='#d95f02', lw=0.8)
        for th in thresholds:
            ax.axhline(th, color='#c0392b', ls='--', lw=0.8)
        ax.axhline(0, color='black', lw=0.6)
        ax.set_ylabel(k)
    for ax in axes:
        ax.grid(True, ls='--', alpha=0.35)
        if events:
            for d, lbl in events.items():
                ts = pd.Timestamp(d)
                if (start is None or ts >= pd.Timestamp(start)) and (end is None or ts <= pd.Timestamp(end)):
                    ax.axvline(ts, color='gray', lw=0.7, alpha=0.6)
    if events:
        for d, lbl in events.items():
            ts = pd.Timestamp(d)
            if (start is None or ts >= pd.Timestamp(start)) and (end is None or ts <= pd.Timestamp(end)):
                axes[0].annotate(lbl, (ts, 1.0), xycoords=('data', 'axes fraction'), fontsize=7.5, rotation=90, va='top', ha='right')
    fig.suptitle(title, fontweight='bold')
    plt.tight_layout()
    plt.show()
    return fig


def plot_buckets(tbl: pd.DataFrame, title: str = '', ylabel: str = 'Fwd baseline return (ann. %)'):
    cols = [c for c in tbl.columns if c != 'score range']
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
    x = np.arange(len(tbl))
    wd = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(x + (i - (len(cols) - 1) / 2) * wd, tbl[c].astype(float), wd, label=c, color=PALETTE[i])
    ax.axhline(0, color='black', lw=0.8)
    lbl = [f'{i}\n{r}' for i, r in zip(tbl.index, tbl['score range'])] if 'score range' in tbl else list(tbl.index)
    ax.set_xticks(x)
    ax.set_xticklabels(lbl, fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight='bold')
    ax.legend(fontsize=8.5)
    ax.grid(True, axis='y', ls='--', alpha=0.35)
    plt.tight_layout()
    plt.show()
    return fig


def plot_grid_heatmap(gs: pd.DataFrame, row: str, col: str, value: str, title: str = '', fmt: str = '{:+.2f}', ax=None):
    piv = gs.pivot_table(index=row, columns=col, values=value, aggfunc='mean')
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=120)
    vmax = np.nanmax(np.abs(piv.values)) or 1.0
    im = ax.imshow(piv.values, cmap='RdBu', vmin=-vmax, vmax=vmax, aspect='auto')
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([f'{c:g}' for c in piv.columns])
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f'{r:g}' for r in piv.index])
    ax.set_xlabel(col)
    ax.set_ylabel(row)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=8.5)
    ax.set_title(title, fontweight='bold', fontsize=10.5)
    plt.colorbar(im, ax=ax, fraction=0.04)
    return ax


CRISIS_EVENTS = {
    '1998-10-07': 'LTCM / JPY',
    '2001-09-11': '9/11',
    '2008-09-15': 'Lehman',
    '2010-05-06': 'Flash crash',
    '2011-08-05': 'US downgrade',
    '2015-01-15': 'SNB',
    '2015-08-24': 'CNY deval',
    '2018-02-05': 'Volmageddon',
    '2020-03-09': 'COVID',
    '2022-09-26': 'Gilts',
    '2024-08-05': 'JPY carry unwind',
}
