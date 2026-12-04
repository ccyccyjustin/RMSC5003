"""Risk-targeted optimisation of the S1 (RR), S2 (VIX) and S1S2 overlays on the BenchmarkStrategy baseline.

Baseline (BenchmarkStrategy.ipynb, '0. Baseline Demeaned Carry'): raw 1M implied carry, cross-sectionally
demeaned, scaled to 10% ex-ante vol with the 120D EWMA covariance. The overlay is a scalar leverage multiplier
on top of it (see overlay.py): w_ov_t = m_{t-lag} * w_t.

Objective (fixed before any result was looked at), measured on daily returns net of 1bp per unit turnover:

    min  R = 1/2 * Vol / Vol_0 + 1/2 * ES99 / ES99_0
    s.t. Sharpe >= Sharpe_0                     (protection must not cost risk-adjusted return)
         AnnRet >= kappa * AnnRet_0, kappa=0.85 (rules out "just hold less": constant 0.85x gives R = 0.85)

Anti-overfitting selection:
    1. Tier 1: constraints must hold in BOTH halves of the in-sample window; objective = max(R_half1, R_half2).
       Tier 2 (only if tier 1 is empty): constraints on the whole in-sample window; objective = R_IS.
       Tier 3 (nothing feasible): m = 1, i.e. stay with the baseline.
    2. Plateau rule: a cell's objective is the mean over its +-1-step grid neighbours, and at least half of
       the neighbours must be feasible. A lone lucky cell cannot be selected.
    3. Signal family and parameters are chosen in-sample only; walk-forward re-selection (expanding window,
       refit every January) gives a track record that contains no look-ahead at all.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import overlay as ov
import strategy as st
import volatility as vol

ANN = 252.0

GRID = {
    'z0': [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0],   # score at which de-leveraging starts (SD units)
    'slope': [0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5],  # leverage cut per SD above z0
    'floor': [0.0, 0.25, 0.5],                       # minimum leverage
    'hl': [0, 5, 10, 20],                            # recovery half-life in days (0 = recover immediately)
}
PARAMS = list(GRID)


# ==============================================================================
# Baseline (BenchmarkStrategy.ipynb)
# ==============================================================================

def build_benchmark_baseline(
    data_dir: Path = ov.DATA_DIR,
    variant: str = 'demeaned',
    target_vol: float = 0.10,
    cov_span: int = 120,
    min_cov_obs: int = 60,
    mvo_win: int = 780,
    mvo_shrink: float = 0.33,
) -> dict:
    """Rebuilds the BenchmarkStrategy.ipynb strategies.

    variant='demeaned' : '0. Baseline Demeaned Carry' (raw carry minus cross-sectional mean, 10% vol)
    variant='mvo'      : '2: MVO 780D (shrink=0.33)' (rolling 780D MVO on carry wrt USD, 10% vol)
    """
    rets_u = ov._read('rets_u', data_dir)
    carry = ov._read('ImpCarry1M_ann', data_dir)
    secs = list(rets_u.columns)

    delta_d = rets_u.index.to_series().diff().dt.days.fillna(1.0).clip(upper=5.0)
    carry_ff = carry.ffill(limit=2)
    tot = rets_u + carry_ff.shift(1).mul(delta_d / 360.0, axis=0)
    cov_secs = vol.ewm_cov(rets_u[secs], span=cov_span, min_periods=min_cov_obs)

    carry_clean = st.remove_invalid_signal(carry_ff)[rets_u.notna()]
    if variant == 'demeaned':
        w_raw = carry_clean.sub(carry_clean.mean(axis=1), axis=0)
    elif variant == 'mvo':
        tradable = carry_clean.notna() & tot[secs].notna()
        w_raw = st.rolling_mvo(carry_df=carry_clean, cov_secs_df=cov_secs, secs_list=secs, win=mvo_win, mu_win=1,
                               shrink_off_diag=mvo_shrink, tradable_df=tradable)
    else:
        raise ValueError(f'unknown variant {variant!r}')
    w = st.norm_pt_vol(w_raw, cov_secs, secs, target_vol)
    return {'rets_u': rets_u, 'carry': carry_ff, 'tot': tot, 'w': w, 'pnl': ov.portfolio_pnl(w, tot), 'secs': secs}


# ==============================================================================
# Signals and rule
# ==============================================================================

def composite(*scores: pd.Series) -> pd.Series:
    """Average of z-scores, re-standardised (rolling 252D) so thresholds stay in SD units."""
    return ov.rolling_z(pd.concat(scores, axis=1).mean(axis=1, skipna=False))


def signal_families(base: dict, data_dir: Path = ov.DATA_DIR) -> dict[str, dict[str, pd.Series]]:
    """Pre-specified candidate scores per strategy group (higher = more stress). All strictly causal."""
    idx, secs = base['w'].index, base['secs']
    cs = ov.crash_scores(base['w'], ov.load_crash_price(idx, secs, data_dir))
    vs = ov.vix_scores(ov.load_vix(idx, data_dir))
    rv_level = ov.realized_vol_score(base['pnl'])
    rv_change = ov.rolling_z(np.log(base['pnl'].ewm(span=20, min_periods=20).std()).diff(5))
    return {
        'S1': {
            'RR level': cs['level'],
            'RR change': cs['change'],
            'RR level+change': composite(cs['level'], cs['change']),
        },
        'S2': {
            'VIX level': vs['level'],
            'VIX spike': vs['spike'],
            'VIX level+spike': composite(vs['level'], vs['spike']),
        },
        'S1S2': {
            'RR level + VIX level': composite(cs['level'], vs['level']),
            'RR change + VIX spike': composite(cs['change'], vs['spike']),
            'All four': composite(cs['level'], cs['change'], vs['level'], vs['spike']),
            'max(RR level, VIX level)': pd.concat([cs['level'], vs['level']], axis=1).max(axis=1, skipna=False),
        },
        'Placebo': {
            'Own-vol level': rv_level,
            'Own-vol change': rv_change,
        },
    }


def _glide(target: np.ndarray, hl: float) -> np.ndarray:
    """Cut immediately, recover towards the target with half-life `hl` days (same logic as rule_hysteresis)."""
    if not hl:
        return target
    a = 1.0 - 0.5 ** (1.0 / hl)
    out = np.empty_like(target)
    prev = 1.0
    for t, tg in enumerate(target):
        prev = tg if tg <= prev else prev + a * (tg - prev)
        if prev > 0.99:
            prev = 1.0
        out[t] = prev
    return out


def rule_linear_glide(score: pd.Series, z0: float, slope: float, floor: float, hl: float = 0) -> pd.Series:
    """m = clip(1 - slope * (score - z0)+, floor, 1), with slow recovery (half-life `hl`) after a cut."""
    target = ov.rule_linear(score, z0=z0, slope=slope, floor=floor).to_numpy(float)
    return pd.Series(_glide(target, hl), index=score.index, name='mult')


def make_mult(score: pd.Series, p) -> pd.Series:
    return rule_linear_glide(score, float(p['z0']), float(p['slope']), float(p['floor']), float(p['hl']))


# ==============================================================================
# P&L net of costs
# ==============================================================================

def net_overlay(base: dict, mult: pd.Series | None, lag: int = 1, cost_bps: float = 1.0) -> dict:
    """Overlay run with P&L net of `cost_bps` per unit of turnover (baseline when mult is None)."""
    w = base['w'] if mult is None else ov.apply_overlay(base['w'], mult, lag=lag)
    gross = ov.portfolio_pnl(w, base['tot'])
    to = ov.turnover(w).reindex(gross.index).fillna(0.0)
    net = (gross - to * cost_bps * 1e-4).where(gross.notna())
    return {'pnl': net, 'gross': gross, 'w': w, 'mult': mult, 'turnover': to}


class _FastEngine:
    """Vectorised net P&L for many scalar multipliers on one baseline (exactly equal to net_overlay)."""

    def __init__(self, base: dict, lag: int = 1, cost_bps: float = 1.0):
        self.idx = base['w'].index
        self.W = base['w'].fillna(0.0).to_numpy()
        self.p = base['pnl'].reindex(self.idx).to_numpy()
        self.ok = np.isfinite(self.p)
        self.lag, self.cost = lag, cost_bps * 1e-4

    def net(self, m: np.ndarray) -> np.ndarray:
        T = len(m)
        ms = np.ones(T)
        ms[self.lag:] = m[:T - self.lag]                       # multiplier applied to w_t
        ms1 = np.r_[1.0, ms[:-1]]                              # ... to w_{t-1}, which earns r_t
        wo = self.W * ms[:, None]
        to = np.r_[0.0, np.abs(np.diff(wo, axis=0)).sum(axis=1)]
        out = ms1 * self.p - to * self.cost
        out[~self.ok] = np.nan
        return out


# ==============================================================================
# Grid evaluation over many windows
# ==============================================================================

def _window_stats(X: np.ndarray, L: np.ndarray, idx: pd.DatetimeIndex, windows: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for name, (s0, s1) in windows.items():
        sl = idx.slice_indexer(s0, s1)
        x, lev = X[sl], L[sl]
        x = x[np.isfinite(x[:, 0])]
        mu = x.mean(axis=0) * ANN
        sd = x.std(axis=0, ddof=1) * np.sqrt(ANN)
        q = np.quantile(x, 0.01, axis=0)
        tail = x <= q
        es = -(x * tail).sum(axis=0) / tail.sum(axis=0)
        out[name] = pd.DataFrame({'ret': mu * 100, 'vol': sd * 100, 'sr': mu / sd, 'es99': es * 100,
                                  'lev': lev.mean(axis=0)})
    return out


def evaluate_family(base: dict, score: pd.Series, windows: dict, grid: dict = GRID, lag: int = 1,
                    cost_bps: float = 1.0, _engine: _FastEngine | None = None) -> pd.DataFrame:
    """Every grid cell of the linear-glide rule on one score -> metrics relative to the baseline, per window.

    Columns: params, grid positions (i_<param>), and '<window> <metric>' with metrics
    R, ret_ratio, vol_ratio, es_ratio, dSR, lev.
    """
    eng = _engine or _FastEngine(base, lag, cost_bps)
    s = score.reindex(eng.idx)
    combos = list(itertools.product(*grid.values()))
    X = np.empty((len(eng.idx), len(combos)))
    L = np.empty_like(X)
    cache = {}
    for k, (z0, slope, floor, hl) in enumerate(combos):
        key = (z0, slope, floor)
        if key not in cache:
            cache = {key: ov.rule_linear(s, z0=z0, slope=slope, floor=floor).to_numpy(float)}
        m = _glide(cache[key], hl)
        X[:, k], L[:, k] = eng.net(m), m
    ones = np.ones(len(eng.idx))
    b = _window_stats(eng.net(ones)[:, None], ones[:, None], eng.idx, windows)
    st_ = _window_stats(X, L, eng.idx, windows)

    params = pd.DataFrame(combos, columns=PARAMS)
    for p in PARAMS:
        params[f'i_{p}'] = params[p].map({v: i for i, v in enumerate(grid[p])})
    cols = {}
    for w_, d in st_.items():
        b0 = b[w_].iloc[0]
        cols[f'{w_} vol_ratio'] = d['vol'] / b0['vol']
        cols[f'{w_} es_ratio'] = d['es99'] / b0['es99']
        cols[f'{w_} R'] = 0.5 * cols[f'{w_} vol_ratio'] + 0.5 * cols[f'{w_} es_ratio']
        cols[f'{w_} ret_ratio'] = d['ret'] / b0['ret']                 # only meaningful when base ret > 0
        cols[f'{w_} ret'] = d['ret']
        cols[f'{w_} base_ret'] = np.full(len(d), b0['ret'])
        cols[f'{w_} dSR'] = d['sr'] - b0['sr']
        cols[f'{w_} lev'] = d['lev']
    return pd.concat([params, pd.DataFrame(cols)], axis=1)


def evaluate_group(base: dict, families: dict[str, pd.Series], windows: dict, **kw) -> pd.DataFrame:
    eng = _FastEngine(base, kw.pop('lag', 1), kw.pop('cost_bps', 1.0))
    out = [evaluate_family(base, s, windows, _engine=eng, **kw).assign(family=f) for f, s in families.items()]
    return pd.concat(out, ignore_index=True)


# ==============================================================================
# Selection
# ==============================================================================

def _neighbour_mean(g: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Mean of `values` over the +-1-step grid neighbourhood within the same signal family."""
    out = np.empty(len(g))
    for fam, sub in g.groupby('family', sort=False):
        pos = sub.index.to_numpy()
        I = sub[[f'i_{p}' for p in PARAMS]].to_numpy()
        v = values[pos]
        for j, i in enumerate(pos):
            nb = np.abs(I - I[j]).max(axis=1) <= 1
            out[i] = np.nanmean(v[nb])
    return out


def select_rule(g: pd.DataFrame, is_win: str = 'IS', halves: tuple[str, str] = ('IS1', 'IS2'),
                kappa: float = 0.85, nb_min: float = 0.5) -> tuple[pd.Series | None, int, pd.DataFrame]:
    """Applies the tiered, plateau-smoothed selection. Returns (chosen row or None, tier, annotated table)."""
    g = g.reset_index(drop=True).copy()

    def feasible(wins):
        # Return floor: kappa * base return when the baseline made money; otherwise no worse than the baseline
        # (a ratio to a negative or ~0 base return flips sign / explodes).
        f = np.ones(len(g), bool)
        for w_ in wins:
            r0 = g[f'{w_} base_ret'].to_numpy()
            floor = np.where(r0 > 0, kappa * r0, r0)
            f &= (g[f'{w_} dSR'] >= 0).to_numpy() & (g[f'{w_} ret'].to_numpy() >= floor)
        return f

    for tier, wins, obj in [
        (1, halves, g[[f'{h} R' for h in halves]].max(axis=1).to_numpy()),
        (2, (is_win,), g[f'{is_win} R'].to_numpy()),
    ]:
        f = feasible(wins)
        g['feasible'] = f
        g['nb feasible'] = _neighbour_mean(g, f.astype(float))
        g['objective'] = obj
        g['nb objective'] = _neighbour_mean(g, obj)
        ok = g[g['feasible'] & (g['nb feasible'] >= nb_min)]
        if len(ok):
            return ok.loc[ok['nb objective'].idxmin()], tier, g
    return None, 3, g


# ==============================================================================
# Walk-forward
# ==============================================================================

def _wf_windows(train_start: str, years: list[int]) -> dict:
    windows = {}
    for y in years:
        t0, t1 = pd.Timestamp(train_start), pd.Timestamp(f'{y - 1}-12-31')
        mid = t0 + (t1 - t0) / 2
        windows.update({f'{y}|IS': (t0, t1), f'{y}|IS1': (t0, mid), f'{y}|IS2': (mid + pd.Timedelta(days=1), t1)})
    return windows


def _year_slice(g: pd.DataFrame, y: int) -> pd.DataFrame:
    sub = g[['family'] + PARAMS + [f'i_{p}' for p in PARAMS] + [c for c in g.columns if c.startswith(f'{y}|')]].copy()
    sub.columns = [c.split('|', 1)[1] if c.startswith(f'{y}|') else c for c in sub.columns]
    return sub


def walk_forward(base: dict, families: dict[str, pd.Series], train_start: str, first_year: int,
                 last_year: int | None = None, kappa: float = 0.85, select=None, **kw) -> dict:
    """Expanding-window re-selection every January; parameters chosen on data up to Dec 31 of the prior year.

    `select(g) -> (row, tier, table)` defaults to select_rule(g, kappa=kappa); pass e.g.
    `lambda g: select_risk_rule(g, lev_min=0.8)` for the risk-only objective.
    Returns {'mult': Series (stitched from the per-year selections), 'log': DataFrame of choices}.
    """
    select = select or (lambda g_: select_rule(g_, kappa=kappa))
    idx = base['w'].index
    last_year = last_year or idx[-1].year
    years = list(range(first_year, last_year + 1))
    g = evaluate_group(base, families, _wf_windows(train_start, years), **kw)

    mult = pd.Series(1.0, index=idx, name='mult')
    log = []
    cache = {}
    for y in years:
        row, tier, _ = select(_year_slice(g, y))
        if row is not None:
            key = (row['family'],) + tuple(row[p] for p in PARAMS)
            if key not in cache:
                cache[key] = make_mult(families[row['family']], row)
            mult.loc[str(y)] = cache[key].loc[str(y)]
            log.append({'year': y, 'tier': tier, 'family': row['family'], **{p: row[p] for p in PARAMS},
                        'IS R': row['IS R'], 'IS lev': row['IS lev'], 'IS ret_ratio': row['IS ret_ratio'],
                        'IS dSR': row['IS dSR']})
        else:
            log.append({'year': y, 'tier': 3, 'family': 'none (baseline)'})
    return {'mult': mult, 'log': pd.DataFrame(log).set_index('year')}


# ==============================================================================
# Reporting helpers
# ==============================================================================

def describe_rule(row) -> str:
    z0, sl, fl, hl = (float(row[p]) for p in PARAMS)
    full = z0 + (1 - fl) / sl
    rec = f', recover with {hl:g}D half-life' if hl else ''
    return f'{row["family"]}: cut from z>{z0:+g}, {sl:g}/SD, floor {fl:g} (reached at z={full:+.2f}){rec}'


def risk_table(runs: dict[str, dict], start=None, end=None, base_key: str | None = None) -> pd.DataFrame:
    """ov.perf_metrics on net P&L plus turnover and the objective R relative to `base_key`."""
    rows = {}
    for k, v in runs.items():
        r = v['pnl'].loc[start:end]
        m = v.get('mult')
        rows[k] = ov.perf_metrics(r, mult=m if isinstance(m, pd.Series) else None)
        if 'turnover' in v:
            rows[k]['Turnover (x/yr)'] = v['turnover'].loc[start:end].mean() * ANN
    t = pd.DataFrame(rows).T
    if base_key is not None:
        b = t.loc[base_key]
        t['Vol / base'] = t['AnnVol (%)'] / b['AnnVol (%)']
        t['ES99 / base'] = t['ES99 (%)'] / b['ES99 (%)']
        t['R'] = 0.5 * t['Vol / base'] + 0.5 * t['ES99 / base']
        t['Ret / base'] = t['AnnRet (%)'] / b['AnnRet (%)']
    return t


def frontier(g: pd.DataFrame, kappas=(0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0), oos: str = 'OOS') -> pd.DataFrame:
    """Re-runs the selection for several return-retention floors kappa: the risk-reduction / return trade-off."""
    rows = {}
    for k in kappas:
        row, tier, _ = select_rule(g, kappa=k)
        if row is None:
            continue
        rows[k] = {'tier': tier, 'family': row['family'], **{p: row[p] for p in PARAMS},
                   'IS R': row['IS R'], 'IS ret_ratio': row['IS ret_ratio'], 'IS dSR': row['IS dSR'],
                   f'{oos} R': row[f'{oos} R'], f'{oos} ret_ratio': row[f'{oos} ret_ratio'],
                   f'{oos} dSR': row[f'{oos} dSR'], f'{oos} lev': row[f'{oos} lev']}
    return pd.DataFrame(rows).T.rename_axis('kappa')


def plot_frontier(fr: dict[str, pd.DataFrame], oos: str = 'OOS', title: str = '', save_path=None):
    """Risk score R vs. return retention, IS and OOS, one line per strategy group; dashed = constant leverage."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=120, sharey=True)
    for ax, w_ in zip(axes, ['IS', oos]):
        xs = np.linspace(0.4, 1.3, 10)
        ax.plot(xs, xs, color='gray', ls='--', lw=1, label='Constant leverage (R = Ret ratio)')
        for i, (k, f) in enumerate(fr.items()):
            if f.empty:
                continue
            ax.plot(f[f'{w_} ret_ratio'].astype(float), f[f'{w_} R'].astype(float), marker='o',
                    color=ov.PALETTE[i], label=k)
            for kap, r in f.iterrows():
                ax.annotate(f'{kap:g}', (float(r[f'{w_} ret_ratio']), float(r[f'{w_} R'])), fontsize=7,
                            xytext=(3, 3), textcoords='offset points', color=ov.PALETTE[i])
        ax.axhline(1, color='black', lw=0.7)
        ax.axvline(1, color='black', lw=0.7)
        ax.set_xlabel('Return retained (AnnRet / baseline AnnRet)')
        ax.set_title(f'{w_}: lower-right is better', fontweight='bold')
        ax.grid(True, ls='--', alpha=0.35)
    axes[0].set_ylabel('Risk score R = ½ Vol ratio + ½ ES99 ratio')
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


# ==============================================================================
# Risk-only objective: smoother curve, lower Vol and ES99, return / Sharpe ignored
# ==============================================================================
#
#   min  R = 1/2 * Vol / Vol_0 + 1/2 * ES99 / ES99_0      s.t.  mean leverage >= lev_min
#
# Without a return constraint the unconstrained optimum is "hold nothing", and a constant 0.8x already gives
# R = 0.8. So the only constraint is an exposure budget (mean multiplier >= lev_min), and the yardstick for any
# overlay is the constant de-leverage with the SAME mean leverage: its Vol and ES99 ratios equal that leverage.
# Timing adds value only if R / mean leverage < 1 (risk per unit of exposure). lev_min is the risk dial.

def select_risk_rule(g: pd.DataFrame, lev_min: float, is_win: str = 'IS', halves: tuple[str, str] = ('IS1', 'IS2'),
                     nb_min: float = 0.5) -> tuple[pd.Series | None, int, pd.DataFrame]:
    """Tiered, plateau-smoothed selection for the risk-only objective (same tiers as select_rule).

    Tier 1: mean leverage >= lev_min in both IS halves, objective = worse half's R.
    Tier 2: mean leverage >= lev_min on the whole IS window, objective = R_IS.  Tier 3: none -> baseline.
    """
    g = g.reset_index(drop=True).copy()
    for tier, wins, obj in [
        (1, halves, g[[f'{h} R' for h in halves]].max(axis=1).to_numpy()),
        (2, (is_win,), g[f'{is_win} R'].to_numpy()),
    ]:
        f = np.ones(len(g), bool)
        for w_ in wins:
            f &= (g[f'{w_} lev'] >= lev_min).to_numpy()
        g['feasible'] = f
        g['nb feasible'] = _neighbour_mean(g, f.astype(float))
        g['objective'] = obj
        g['nb objective'] = _neighbour_mean(g, obj)
        ok = g[g['feasible'] & (g['nb feasible'] >= nb_min)]
        if len(ok):
            return ok.loc[ok['nb objective'].idxmin()], tier, g
    return None, 3, g


def risk_dial(g: pd.DataFrame, lev_mins=(0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6), oos: str = 'OOS') -> pd.DataFrame:
    """Risk-only selection for several exposure budgets; IS and OOS ratios plus risk per unit of exposure."""
    rows = {}
    for lm in lev_mins:
        row, tier, _ = select_risk_rule(g, lev_min=lm)
        if row is None:
            continue
        d = {'tier': tier, 'family': row['family'], **{p: row[p] for p in PARAMS}}
        for w_ in ('IS', oos):
            d[f'{w_} lev'] = row[f'{w_} lev']
            d[f'{w_} Vol ratio'] = row[f'{w_} vol_ratio']
            d[f'{w_} ES99 ratio'] = row[f'{w_} es_ratio']
            d[f'{w_} R / lev'] = row[f'{w_} R'] / row[f'{w_} lev']
        rows[lm] = d
    return pd.DataFrame(rows).T.rename_axis('lev_min')


def smoothness_metrics(pnl: pd.Series, mult: pd.Series | None = None, roll: int = 63) -> dict:
    """Level and shape of the risk: Vol, ES99, drawdowns, worst month, and how stable the realised vol is."""
    r = pnl.dropna()
    vol_ = r.std(ddof=1) * np.sqrt(ANN)
    q = r.quantile(0.01)
    es = -r[r <= q].mean()
    eq = r.cumsum()
    dd = eq - eq.cummax()
    rv = r.rolling(roll).std() * np.sqrt(ANN)
    mo = r.resample('ME').sum()
    out = {
        'AnnVol (%)': vol_ * 100,
        'ES99 (%)': es * 100,
        'MaxDD (%)': dd.min() * 100,
        'Ulcer (%)': np.sqrt((dd ** 2).mean()) * 100,
        'Worst month (%)': mo.min() * 100,
        f'{roll}D vol 5-95% range (%)': (rv.quantile(0.95) - rv.quantile(0.05)) * 100,
        'Vol of vol': rv.std() / rv.mean(),
        'ES99 / daily vol': es / (vol_ / np.sqrt(ANN)),
    }
    if mult is not None:
        out['Avg lev'] = mult.reindex(r.index).fillna(1.0).mean()
    return out


def smoothness_table(runs: dict[str, dict], start=None, end=None, base_key: str | None = None) -> pd.DataFrame:
    """smoothness_metrics per run; with base_key adds ratios to the baseline and to a same-leverage static."""
    rows = {k: smoothness_metrics(v['pnl'].loc[start:end],
                                  v['mult'].loc[start:end] if isinstance(v.get('mult'), pd.Series) else None)
            for k, v in runs.items()}
    t = pd.DataFrame(rows).T
    t['Avg lev'] = t['Avg lev'].fillna(1.0) if 'Avg lev' in t else 1.0
    if base_key is not None:
        b = t.loc[base_key]
        t['Vol / base'] = t['AnnVol (%)'] / b['AnnVol (%)']
        t['ES99 / base'] = t['ES99 (%)'] / b['ES99 (%)']
        t['Vol / static'] = t['Vol / base'] / t['Avg lev']
        t['ES99 / static'] = t['ES99 / base'] / t['Avg lev']
    return t


def _vol_es(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise daily vol and ES99 of a (T, k) array."""
    sd = x.std(axis=0, ddof=1)
    q = np.quantile(x, 0.01, axis=0)
    tail = x <= q
    es = -(x * tail).sum(axis=0) / tail.sum(axis=0)
    return sd, es


def risk_ratio_bootstrap(a: pd.Series, b: pd.Series, block: int = 21, n_boot: int = 2000, seed: int = 0) -> dict:
    """Circular block bootstrap of Vol(a)/Vol(b) and ES99(a)/ES99(b) on common dates.

    p = share of resamples in which the ratio is >= 1 (one-sided; H0: a is not less risky than b).
    """
    j = pd.concat({'a': a, 'b': b}, axis=1).dropna().to_numpy()
    T = len(j)
    sd0, es0 = _vol_es(j)
    rng = np.random.default_rng(seed)
    n_blk = int(np.ceil(T / block))
    vr, er = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, T, n_blk)
        ix = ((starts[:, None] + np.arange(block)[None, :]) % T).ravel()[:T]
        sd, es = _vol_es(j[ix])
        vr[i], er[i] = sd[0] / sd[1], es[0] / es[1]
    return {'Vol ratio': sd0[0] / sd0[1], 'Vol CI 2.5%': np.quantile(vr, 0.025),
            'Vol CI 97.5%': np.quantile(vr, 0.975), 'Vol p': (vr >= 1).mean(),
            'ES99 ratio': es0[0] / es0[1], 'ES99 CI 2.5%': np.quantile(er, 0.025),
            'ES99 CI 97.5%': np.quantile(er, 0.975), 'ES99 p': (er >= 1).mean()}


def static_match(base: dict, mult: pd.Series, start=None, end=None, lag: int = 1, cost_bps: float = 1.0) -> dict:
    """Constant leverage equal to the overlay's mean multiplier over [start, end]: the 'just hold less' yardstick."""
    idx = base['w'].index
    lev = float(mult.reindex(idx).fillna(1.0).loc[start:end].mean())
    run = net_overlay(base, pd.Series(lev, index=idx, name='mult'), lag=lag, cost_bps=cost_bps)
    run['lev'] = lev
    return run


def timing_permutation_test(base: dict, mult: pd.Series, start=None, end=None, n: int = 500, min_shift: int = 252,
                            seed: int = 0, lag: int = 1, cost_bps: float = 1.0) -> dict:
    """Is the TIMING informative? Circularly shifts the multiplier inside [start, end] by a random offset
    (>= min_shift days, so it keeps its own distribution and persistence but loses its alignment with markets)
    and recomputes Vol and ES99. p = share of shifted copies at least as good as the real one.
    """
    eng = _FastEngine(base, lag, cost_bps)
    m_full = mult.reindex(eng.idx).fillna(1.0).to_numpy()
    sl = eng.idx.slice_indexer(start, end)
    seg = m_full[sl]
    L = len(seg)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, L - min_shift, n)

    def stats(arr):
        full = m_full.copy()
        full[sl] = arr
        x = eng.net(full)[sl]
        x = x[np.isfinite(x)]
        sd, es = _vol_es(x[:, None])
        return sd[0] * np.sqrt(ANN) * 100, es[0] * 100

    v0, e0 = stats(seg)
    sims = np.array([stats(np.roll(seg, s)) for s in shifts])
    return {'Vol (%)': v0, 'Vol shifted median': np.median(sims[:, 0]), 'Vol p': (sims[:, 0] <= v0).mean(),
            'ES99 (%)': e0, 'ES99 shifted median': np.median(sims[:, 1]), 'ES99 p': (sims[:, 1] <= e0).mean()}


def subperiod_risk(runs: dict[str, dict], periods: dict, base_key: str,
                   cols=('Vol / base', 'ES99 / base', 'Vol / static', 'ES99 / static')) -> pd.DataFrame:
    """Risk ratios to the baseline and to a same-leverage static, in each sub-period."""
    out = {}
    for name, (a, b) in periods.items():
        t = smoothness_table(runs, a, b, base_key=base_key)
        for col in cols:
            out[(name, col)] = t[col]
    return pd.DataFrame(out).drop(index=base_key)


def plot_risk_dashboard(runs: dict[str, dict], base_key: str, start=None, end=None, roll: int = 63,
                        oos_start=None, title: str = '', save_path=None):
    """Equity (net, %), drawdown, rolling realised vol and multiplier for the baseline and the overlays."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 13), dpi=120, sharex=True,
                             gridspec_kw={'height_ratios': [3, 1.6, 1.6, 1.2]})
    for i, (k, v) in enumerate(runs.items()):
        r = v['pnl'].loc[start:end].fillna(0.0)
        eq = r.cumsum() * 100
        c = 'black' if k == base_key else ov.PALETTE[i % len(ov.PALETTE)]
        lw = 1.1 if k == base_key else 1.4
        axes[0].plot(eq.index, eq, color=c, lw=lw, label=k)
        axes[1].plot(eq.index, eq - eq.cummax(), color=c, lw=lw)
        axes[2].plot(r.index, r.rolling(roll).std() * np.sqrt(ANN) * 100, color=c, lw=lw)
        if isinstance(v.get('mult'), pd.Series):
            axes[3].plot(v['mult'].loc[start:end], color=c, lw=0.9)
    axes[0].set_ylabel('Cumulative P&L (%)')
    axes[1].set_ylabel('Drawdown (%)')
    axes[2].set_ylabel(f'{roll}D realised vol (%)')
    axes[3].set_ylabel('Leverage multiplier')
    axes[3].set_ylim(-0.05, 1.05)
    axes[0].legend(loc='upper left', fontsize=9)
    for ax in axes:
        ax.grid(True, ls='--', alpha=0.35)
        if oos_start is not None:
            ax.axvline(pd.Timestamp(oos_start), color='gray', ls=':', lw=1)
    axes[0].set_title(title, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


def plot_risk_dial(dials: dict[str, pd.DataFrame], oos: str = 'OOS', title: str = '', save_path=None):
    """R vs mean leverage, IS and OOS, one line per group; the dashed diagonal is constant leverage."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=120, sharey=True)
    for ax, w_ in zip(axes, ['IS', oos]):
        xs = np.linspace(0.55, 1.0, 10)
        ax.plot(xs, xs, color='gray', ls='--', lw=1, label='Constant leverage (R = leverage)')
        for i, (k, d) in enumerate(dials.items()):
            if d.empty:
                continue
            R = 0.5 * d[f'{w_} Vol ratio'].astype(float) + 0.5 * d[f'{w_} ES99 ratio'].astype(float)
            ax.plot(d[f'{w_} lev'].astype(float), R, marker='o', color=ov.PALETTE[i], label=k)
        ax.set_xlabel('Mean leverage multiplier')
        ax.set_title(f'{w_}: below the diagonal = less risk than holding less', fontweight='bold', fontsize=10)
        ax.grid(True, ls='--', alpha=0.35)
    axes[0].set_ylabel('R = ½ Vol ratio + ½ ES99 ratio')
    axes[0].legend(fontsize=8)
    fig.suptitle(title, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return fig


def risk_signal_families(base: dict, data_dir: Path = ov.DATA_DIR) -> dict[str, dict[str, pd.Series]]:
    """signal_families plus an 'S1S2+Vol' group that adds the strategy's own realised vol to RR and VIX
    (own vol is a placebo for return timing, but a legitimate input when the goal is only to smooth risk)."""
    fam = signal_families(base, data_dir)
    rr, vix, rv = fam['S1']['RR level'], fam['S2']['VIX level'], fam['Placebo']['Own-vol level']
    fam['S1S2+Vol'] = {
        'max(RR, VIX, own-vol)': pd.concat([rr, vix, rv], axis=1).max(axis=1, skipna=False),
        'RR + VIX + own-vol': composite(rr, vix, rv),
    }
    return fam


def risk_test_battery(base: dict, s0: dict, run: dict, start, n_boot: int = 2000, n_perm: int = 500) -> pd.Series:
    """T1 (vs baseline), T3 (vs same-leverage static) block bootstraps and T4 timing permutation, from `start`."""
    a = run['pnl'].loc[start:]
    vb = risk_ratio_bootstrap(a, s0['pnl'].loc[start:], n_boot=n_boot)
    vs_ = risk_ratio_bootstrap(a, static_match(base, run['mult'], start)['pnl'].loc[start:], n_boot=n_boot)
    pt = timing_permutation_test(base, run['mult'], start, n=n_perm)
    return pd.Series({
        'Vol / S0': vb['Vol ratio'], 'p(Vol)': vb['Vol p'], 'ES99 / S0': vb['ES99 ratio'], 'p(ES99)': vb['ES99 p'],
        'Vol / static': vs_['Vol ratio'], 'p(Vol) static': vs_['Vol p'],
        'ES99 / static': vs_['ES99 ratio'], 'p(ES99) static': vs_['ES99 p'],
        'perm p(Vol)': pt['Vol p'], 'perm p(ES99)': pt['ES99 p']})


def risk_verdict(T: pd.DataFrame, sub: pd.DataFrame | None = None, alpha: float = 0.05) -> pd.DataFrame:
    """Pass / FAIL per test from risk_test_battery rows (and subperiod_risk for T2)."""
    out = pd.DataFrame(index=T.index)
    out['T1 lower than S0'] = (T['p(Vol)'] < alpha) & (T['p(ES99)'] < alpha)
    if sub is not None:
        cols = [c for c in sub.columns if c[1] in ('Vol / base', 'ES99 / base')]
        out['T2 every sub-period'] = (sub.loc[T.index, cols] < 1).all(axis=1)
    out['T3 Vol < static'] = T['p(Vol) static'] < alpha
    out['T3 ES99 < static'] = T['p(ES99) static'] < alpha
    out['T4 timing informative'] = (T['perm p(Vol)'] < alpha) & (T['perm p(ES99)'] < alpha)
    return out.replace({True: 'pass', False: 'FAIL'})


def robustness_row(base: dict, mult: pd.Series, start, **kw) -> dict:
    """Vol / ES99 vs the baseline and vs the same-leverage static under other costs / lags (kw to net_overlay)."""
    s0 = net_overlay(base, None, **kw)
    run = net_overlay(base, mult, **kw)
    a = run['pnl'].loc[start:]
    vb = risk_ratio_bootstrap(a, s0['pnl'].loc[start:])
    vs_ = risk_ratio_bootstrap(a, static_match(base, mult, start, **kw)['pnl'].loc[start:])
    return {'Vol / S0': vb['Vol ratio'], 'ES99 / S0': vb['ES99 ratio'],
            'Vol / static': vs_['Vol ratio'], 'p(Vol) static': vs_['Vol p'],
            'ES99 / static': vs_['ES99 ratio'], 'p(ES99) static': vs_['ES99 p']}
