"""Builds every figure, table and number used in overlay_signals.tex from the research data.

Run from anywhere:  python slides/overlay_signals/make_figures.py
Outputs: figures/*.pdf, tables/*.tex, numbers.tex (macros read by the slides as \\res{key}).
"""
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.dates
import numpy as np
import pandas as pd

import overlay as ov
import overlay_opt as oo

FIG, TAB = HERE / 'figures', HERE / 'tables'
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

FULL, IS_END, OOS, WF = '2004-10-01', '2014-12-31', '2015-01-01', '2010-01-01'
WINDOWS = {'IS': (FULL, IS_END), 'IS1': (FULL, '2009-12-31'), 'IS2': ('2010-01-01', IS_END), 'OOS': (OOS, None)}
PERIODS = {'2004--09': (FULL, '2009-12-31'), '2010--14': ('2010-01-01', IS_END),
           '2015--20': (OOS, '2020-12-31'), '2021--26': ('2021-01-01', None)}
L_MIN = 0.8
GROUPS = ['S1', 'S2', 'S1S2']
EXTRA = ['S1S2+Vol', 'Placebo']

# Deck palette (kept in sync with the colours defined in overlay_signals.tex)
C = {'S0': '#222222', 'Static': '#8A8F98', 'S1': '#2F6690', 'S2': '#C8702A', 'S1S2': '#4F8A5B',
     'S1S2+Vol': '#7D5BA6', 'Placebo': '#B0B0B0', 'grid': '#D9DDE3'}
LABEL = {'S0': 'Baseline S0', 'Static': 'Static (same leverage)', 'S1': 'S1: risk reversal',
         'S2': 'S2: VIX', 'S1S2': 'S1S2: RR + VIX'}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
    'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': C['grid'], 'grid.linewidth': 0.6,
    'axes.edgecolor': '#555555', 'lines.linewidth': 1.2, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
})

NUM = {}


MINUS = re.compile(r'(?<![\w$\-])-(\d)')


def num(key, value, fmt='{:.3f}'):
    s = fmt.format(value) if not isinstance(value, str) else value
    # text-mode minus sign, except for raw parameters that pgfplots evaluates
    NUM[key] = s if key.endswith(('-z0', '-slope', '-floor', '-hl')) else MINUS.sub(r'$-$\1', s)


def pct(x, d=1):
    return f'{x:.{d}f}\\%'


def write_table(name, body):
    (TAB / f'{name}.tex').write_text(MINUS.sub(r'$-$\1', body), encoding='utf-8')


# ==============================================================================
# Runs
# ==============================================================================
base = oo.build_benchmark_baseline()
S0 = oo.net_overlay(base, None)
fam = oo.risk_signal_families(base)
G = {g: oo.evaluate_group(base, fam[g], WINDOWS) for g in GROUPS + EXTRA}
picks, runs = {}, {'S0': S0}
for g in GROUPS + EXTRA:
    row, tier, _ = oo.select_risk_rule(G[g], lev_min=L_MIN)
    picks[g] = row
    runs[g] = oo.net_overlay(base, oo.make_mult(fam[g][row['family']], row))
runs['Static'] = oo.static_match(base, runs['S2']['mult'], OOS)          # same mean leverage as S2, OOS
static_full = oo.static_match(base, runs['S2']['mult'], FULL)

# ---- baseline facts (full sample, net) ----
b_full = oo.smoothness_metrics(S0['pnl'].loc[FULL:])
num('S0-vol-full', b_full['AnnVol (%)'], '{:.1f}')
num('S0-es-full', b_full['ES99 (%)'], '{:.2f}')
num('S0-dd-full', b_full['MaxDD (%)'], '{:.1f}')
num('S0-wm-full', b_full['Worst month (%)'], '{:.1f}')
win = {k: v for k, v in ov.CRISIS_WINDOWS.items() if v[0] >= FULL}
ep = ov.episode_table({'S0': S0, 'Static': static_full, **{g: runs[g] for g in GROUPS}}, windows=win)
num('S0-covid', ep.loc['COVID 2020', ('S0', 'crisis')], '{:.1f}')
num('S0-gfc', ep.loc['GFC 2008', ('S0', 'crisis')], '{:.1f}')

# ---- rule descriptions ----
rows = []
for g in GROUPS + EXTRA:
    r = picks[g]
    lev = runs[g]['mult'].shift(1).loc[OOS:].mean()
    hl = f'{r["hl"]:g}' if r['hl'] else '--'
    rows.append(f'{g} & \\texttt{{{r["family"]}}} & ${r["z0"]:+g}$ & {r["slope"]:g} & {r["floor"]:g} & {hl} & {lev:.2f} \\\\')
    num(f'{g}-lev', lev, '{:.2f}')
    num(f'{g}-z0', r['z0'], '{:+g}')
    num(f'{g}-slope', r['slope'], '{:g}')
    num(f'{g}-floor', r['floor'], '{:g}')
    num(f'{g}-hl', r['hl'], '{:g}')
    num(f'{g}-family', r['family'], '{}')
write_table('rules', '\n'.join(rows[:3]) + '\n')
write_table('rules_extra', '\n'.join(rows[3:]) + '\n')

# ==============================================================================
# OOS risk table
# ==============================================================================
order = ['S0', 'Static', 'S1', 'S2', 'S1S2']
t = oo.smoothness_table({k: runs[k] for k in order}, OOS, base_key='S0')
lines = []
for k in order:
    r = t.loc[k]
    bold = (lambda s: f'\\textbf{{{s}}}') if k == 'S2' else (lambda s: s)
    lines.append(' & '.join([LABEL[k] if k != 'S2' else '\\textbf{S2: VIX}',
                             bold(f'{r["Avg lev"]:.2f}'), bold(f'{r["AnnVol (%)"]:.2f}'), bold(f'{r["ES99 (%)"]:.2f}'),
                             bold(f'{r["MaxDD (%)"]:.1f}'), bold(f'{r["Worst month (%)"]:.1f}'),
                             bold(f'{r["63D vol 5-95% range (%)"]:.1f}'), bold(f'{r["Vol of vol"]:.2f}')]) + ' \\\\')
    if k == 'Static':
        lines.append('\\midrule')
write_table('oos_risk', '\n'.join(lines) + '\n')
for k in order:
    r = t.loc[k]
    num(f'{k}-vol-oos', r['AnnVol (%)'], '{:.2f}')
    num(f'{k}-es-oos', r['ES99 (%)'], '{:.2f}')
    num(f'{k}-dd-oos', r['MaxDD (%)'], '{:.1f}')
    num(f'{k}-wm-oos', r['Worst month (%)'], '{:.1f}')
    num(f'{k}-range-oos', r['63D vol 5-95% range (%)'], '{:.1f}')
    num(f'{k}-volratio-oos', r['Vol / base'], '{:.3f}')
    num(f'{k}-esratio-oos', r['ES99 / base'], '{:.3f}')
    num(f'{k}-volcut-oos', 100 * (1 - r['Vol / base']), '{:.1f}')
    num(f'{k}-escut-oos', 100 * (1 - r['ES99 / base']), '{:.1f}')

# ==============================================================================
# Tests: fixed split, sub-periods, walk-forward, permutation
# ==============================================================================
T = pd.DataFrame({g: oo.risk_test_battery(base, S0, runs[g], OOS) for g in GROUPS + EXTRA}).T
sub = oo.subperiod_risk({k: runs[k] for k in ['S0'] + GROUPS + EXTRA}, PERIODS, 'S0')
wf_runs, wf_logs = {}, {}
for g in GROUPS + EXTRA:
    wf = oo.walk_forward(base, fam[g], FULL, 2010, select=lambda gg: oo.select_risk_rule(gg, lev_min=L_MIN))
    wf_runs[g] = oo.net_overlay(base, wf['mult'])
    wf_logs[g] = wf['log']
T_wf = pd.DataFrame({g: oo.risk_test_battery(base, S0, wf_runs[g], WF) for g in GROUPS + EXTRA}).T


def pfmt(p):
    s = '<0.001' if p < 0.001 else f'{p:.3f}'
    return f'\\textbf{{{s}}}' if p < 0.05 else s


def ok(b):
    return '\\pass' if b else '\\fail'


def test_rows(groups):
    out = []
    for g in groups:
        a, w = T.loc[g], T_wf.loc[g]
        out.append(f'{g} & {a["Vol / static"]:.3f} & {pfmt(a["p(Vol) static"])} & {a["ES99 / static"]:.3f} & '
                   f'{pfmt(a["p(ES99) static"])} & {w["Vol / static"]:.3f} & {pfmt(w["p(Vol) static"])} & '
                   f'{w["ES99 / static"]:.3f} & {pfmt(w["p(ES99) static"])} \\\\')
    return '\n'.join(out) + '\n'


write_table('tests_static', test_rows(GROUPS))
write_table('tests_static_extra', test_rows(EXTRA))

V = oo.risk_verdict(T, sub).replace({'pass': True, 'FAIL': False})
Vwf = oo.risk_verdict(T_wf).replace({'pass': True, 'FAIL': False})
rob = {g: {'3bp': oo.robustness_row(base, runs[g]['mult'], OOS, cost_bps=3.0),
           'lag2': oo.robustness_row(base, runs[g]['mult'], OOS, lag=2)} for g in GROUPS}
base_m = oo.build_benchmark_baseline(variant='mvo')
fam_m = oo.risk_signal_families(base_m)
for g in GROUPS:
    r = picks[g]
    rob[g]['mvo'] = oo.robustness_row(base_m, oo.make_mult(fam_m[g][r['family']], r), OOS)


def t6(g):
    return all(v['p(Vol) static'] < 0.05 and v['p(ES99) static'] < 0.05 for v in rob[g].values())


ver = []
for g in GROUPS:
    v, w = V.loc[g], Vwf.loc[g]
    t5 = bool(w['T1 lower than S0'] and w['T3 Vol < static'] and w['T3 ES99 < static'] and w['T4 timing informative'])
    cells = [v['T1 lower than S0'], v['T2 every sub-period'], v['T3 Vol < static'], v['T3 ES99 < static'],
             v['T4 timing informative'], t5, t6(g)]
    name = '\\textbf{S2}' if g == 'S2' else g
    ver.append(f'{name} & ' + ' & '.join(ok(bool(c)) for c in cells) + ' \\\\')
write_table('verdict', '\n'.join(ver) + '\n')

for g in GROUPS + EXTRA:
    a, w = T.loc[g], T_wf.loc[g]
    for k, col in [('vs', 'Vol / static'), ('vsp', 'p(Vol) static'), ('es', 'ES99 / static'),
                   ('esp', 'p(ES99) static'), ('permv', 'perm p(Vol)'), ('perme', 'perm p(ES99)')]:
        num(f'{g}-{k}', a[col], '{:.3f}')
        num(f'{g}-wf-{k}', w[col], '{:.3f}')
    num(f'{g}-vs-gain', 100 * (1 - a['Vol / static']), '{:.1f}')
    num(f'{g}-es-gain', 100 * (1 - a['ES99 / static']), '{:.1f}')

# robustness table for S2 (and S1S2 for contrast)
rr = []
for g in ['S2', 'S1S2']:
    for key, lab in [('3bp', '3bp costs'), ('lag2', '2-day lag'), ('mvo', 'MVO 780D baseline')]:
        v = rob[g][key]
        rr.append(f'{g if key == "3bp" else ""} & {lab} & {v["Vol / S0"]:.3f} & {v["ES99 / S0"]:.3f} & '
                  f'{v["Vol / static"]:.3f} & {pfmt(v["p(Vol) static"])} & {v["ES99 / static"]:.3f} & '
                  f'{pfmt(v["p(ES99) static"])} \\\\')
    if g == 'S2':
        rr.append('\\midrule')
write_table('robust', '\n'.join(rr) + '\n')

# sub-period table
sp = []
for g in GROUPS:
    cells = []
    for p in PERIODS:
        cells += [f'{sub.loc[g, (p, "Vol / base")]:.2f}', f'{sub.loc[g, (p, "ES99 / base")]:.2f}',
                  f'{sub.loc[g, (p, "ES99 / static")]:.2f}']
    sp.append(f'{g} & ' + ' & '.join(cells) + ' \\\\')
write_table('subperiods', '\n'.join(sp) + '\n')

# walk-forward choices for S2 (compressed into runs of identical rules)
log = wf_logs['S2']
seg, prev, start = [], None, None
for y, r in log.iterrows():
    key = (r['family'], r['z0'], r['slope'], r['floor'], r['hl'])
    if key != prev:
        if prev is not None:
            seg.append((start, last, prev))
        prev, start = key, y
    last = y
seg.append((start, last, prev))
wl = [f'{a}' + (f'--{b}' if b != a else '') + f' & \\texttt{{{k[0]}}} & ${k[1]:+g}$ & {k[2]:g} & {k[3]:g} & '
      f'{(f"{k[4]:g}" if k[4] else "--")} \\\\' for a, b, k in seg]
write_table('wf_s2', '\n'.join(wl) + '\n')
num('S2-wf-years', len(log), '{:d}')

# crisis table
cr = []
for c_ in ['GFC 2008', 'SNB 2015', 'CNY deval 2015', 'Volmageddon 2018', 'COVID 2020', 'JPY unwind 2024']:
    vals = [ep.loc[c_, (k, 'crisis')] for k in ['S0', 'Static', 'S1', 'S2', 'S1S2']]
    best = int(np.argmax(vals[2:])) + 2
    cells = [f'\\textbf{{{v:.1f}}}' if i == best else f'{v:.1f}' for i, v in enumerate(vals)]
    cr.append(f'{c_} & ' + ' & '.join(cells) + ' \\\\')
write_table('crisis', '\n'.join(cr) + '\n')
for c_, key in [('COVID 2020', 'covid'), ('GFC 2008', 'gfc'), ('JPY unwind 2024', 'jpy')]:
    for k in ['S0', 'Static', 'S1', 'S2', 'S1S2']:
        num(f'{k}-{key}', ep.loc[c_, (k, 'crisis')], '{:.1f}')

# ==============================================================================
# Figures
# ==============================================================================
# 1. Risk dial, OOS (and IS)
dials = {g: oo.risk_dial(G[g]) for g in GROUPS}
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.35), sharey=True)
for ax, w_ in zip(axes, ['IS', 'OOS']):
    xs = np.linspace(0.58, 1.0, 10)
    ax.plot(xs, xs, color=C['Static'], ls='--', lw=1, label='Hold less (constant leverage)')
    for g in GROUPS:
        d = dials[g]
        R = 0.5 * d[f'{w_} Vol ratio'].astype(float) + 0.5 * d[f'{w_} ES99 ratio'].astype(float)
        x = d[f'{w_} lev'].astype(float)
        ax.plot(x, R, marker='o', ms=3.5, color=C[g], label=LABEL[g])
        if g == 'S2':
            i = list(d.index).index(L_MIN)
            ax.scatter([x.iloc[i]], [R.iloc[i]], s=70, facecolor='none', edgecolor=C['S2'], lw=1.4, zorder=5)
    ax.set_title('In-sample 2004--2014' if w_ == 'IS' else 'Out-of-sample 2015--2026')
    ax.set_xlabel('Mean leverage multiplier')
    ax.set_xlim(0.58, 1.0)
axes[0].set_ylabel(r'$R=\frac{1}{2}\,$Vol ratio$+\frac{1}{2}\,$ES99 ratio')
axes[1].legend(loc='upper left', frameon=False)
plt.tight_layout()
plt.savefig(FIG / 'risk_dial.pdf')
plt.close()

# 2. Paths: equity, drawdown, rolling vol (full sample, OOS shaded)
show = {'S0': S0, 'Static': static_full, 'S2': runs['S2']}
fig, axes = plt.subplots(3, 1, figsize=(6.2, 2.9), sharex=True, gridspec_kw={'height_ratios': [2.0, 1.15, 1.15]})
for k, v in show.items():
    r = v['pnl'].loc[FULL:].fillna(0.0)
    eq = r.cumsum() * 100
    kw = dict(color=C[k], lw=1.0 if k != 'S2' else 1.3, ls='--' if k == 'Static' else '-')
    axes[0].plot(eq, label=LABEL[k] if k != 'Static' else 'Static (same mean leverage)', **kw)
    axes[1].plot(eq - eq.cummax(), **kw)
    axes[2].plot(r.rolling(63).std() * np.sqrt(252) * 100, **kw)
for ax, lab in zip(axes, ['Cumulative P&L (%)', 'Drawdown (%)', 'Rolling 63-day volatility (%)']):
    ax.set_title(lab, loc='left', fontsize=8, pad=2, color='#333333')
    ax.axvspan(pd.Timestamp(OOS), r.index[-1], color='#EEF1F5', zorder=0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h + [matplotlib.patches.Patch(color='#EEF1F5')], l + ['Out-of-sample 2015--2026'],
           loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4)
plt.savefig(FIG / 'paths.pdf')
plt.close()

# 3. Signals in action: COVID 2020 and JPY unwind 2024
episodes = [('COVID 2020', '2020-02-10', '2020-05-15'), ('JPY carry unwind 2024', '2024-07-01', '2024-09-13')]
fig, axes = plt.subplots(2, 2, figsize=(6.2, 2.45), sharex='col', gridspec_kw={'height_ratios': [1.5, 1]})
for j, (title, a, b) in enumerate(episodes):
    ax, axm = axes[0, j], axes[1, j]
    for k in ['S0', 'S1', 'S2']:
        r = runs[k]['pnl'].loc[a:b].fillna(0.0)
        ax.plot(r.cumsum() * 100, color=C[k], lw=1.3 if k != 'S0' else 1.1, label=LABEL[k])
    for k in ['S1', 'S2']:
        axm.plot(runs[k]['mult'].shift(1).loc[a:b], color=C[k], lw=1.2)
    ax.set_title(f'{title}: cumulative P&L (%)', fontsize=8.5)
    axm.set_title('applied multiplier $m$', loc='left', fontsize=8, pad=2, color='#333333')
    axm.set_ylim(0, 1.05)
    axm.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    axm.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b %Y'))
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.4)
plt.savefig(FIG / 'episodes.pdf')
plt.close()

# 4. Signals over time (21D mean), with S2's applied multiplier
fig, axes = plt.subplots(2, 1, figsize=(6.2, 2.7), sharex=True)
s1 = fam['S1'][picks['S1']['family']].loc[FULL:]
s2 = fam['S2'][picks['S2']['family']].loc[FULL:]
axes[0].plot(s1.rolling(21).mean(), color=C['S1'], lw=0.9, label=f'S1 score: {picks["S1"]["family"]}')
axes[0].plot(s2.rolling(21).mean(), color=C['S2'], lw=0.9, label=f'S2 score: {picks["S2"]["family"]}')
axes[0].axhline(0, color='#555555', lw=0.6)
axes[0].set_ylabel('z (21D mean)')
axes[0].legend(loc='upper left', frameon=False, ncol=2)
for k in ['S1', 'S2']:
    axes[1].plot(runs[k]['mult'].shift(1).loc[FULL:].rolling(21).mean(), color=C[k], lw=0.9)
axes[1].set_ylabel('Multiplier (21D mean)')
plt.tight_layout()
plt.savefig(FIG / 'signals.pdf')
plt.close()

# ==============================================================================
# numbers.tex
# ==============================================================================
lines = ['% Generated by make_figures.py. Do not edit by hand.']
for k, v in NUM.items():
    lines.append(f'\\expandafter\\def\\csname res@{k}\\endcsname{{{v}}}')
(HERE / 'numbers.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('figures:', sorted(p.name for p in FIG.iterdir()))
print('tables:', sorted(p.name for p in TAB.iterdir()))
print('numbers:', len(NUM))
