"""Builds the datasets behind the 'Carry Tail-Risk Overlay' page from notebook/VaR_Backtest_Overlay.ipynb results.

Inputs : output/overlay_showcase.json (exported by the last code cell of VaR_Backtest_Overlay.ipynb)
         src/overlay.py (to recompute the out-of-sample 2015-2026 comparison with the selected parameters)
Outputs: output/showcase/*.json, each {rows, meta}; meta carries this script's own text.
Strategies: S0 = baseline all-pair G10 carry (10% ex-ante vol target);
            S1xS2* = S0 x min(m_RR, m_VIX), m = clip(1 - slope*(z - z0)+, floor, 1), parameters chosen by in-sample ES99.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import overlay as ov

OUT = Path(__file__).resolve().parent
SRC = json.loads((ROOT / 'output' / 'overlay_showcase.json').read_text(encoding='utf-8'))
CODE = Path(__file__).read_text(encoding='utf-8')
META = [
    {'label': 'make_showcase_data.py', 'value': CODE, 'type': 'code', 'lang': 'python'},
    {'label': 'Notebook', 'value': 'notebook/VaR_Backtest_Overlay.ipynb (sections 1-7)'},
    {'label': 'Sample', 'value': '2004-10-01 to 2026-10-28, daily; in-sample 2004-2014, out-of-sample 2015-2026'},
]


def dump(name, rows, note=None):
    meta = META + ([{'label': 'Note', 'value': note}] if note else [])
    (OUT / f'{name}.json').write_text(json.dumps({'rows': rows, 'meta': meta}, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# 1. Scorecard (full sample 2004-2026): S0 vs S1xS2*
IDS = {'ES99 daily (%)': 'es99', 'VaR99 daily (%)': 'var99', 'Max drawdown (%)': 'maxdd', 'Worst month (%)': 'worst_mo',
       'Worst week (%)': 'worst_wk', 'Skewness': 'skew', 'Excess kurtosis': 'kurt', 'Annual return (%)': 'ann_ret',
       'Sharpe': 'sharpe', 'Return / avg FHS ES99': 'ret_per_es', 'HS 99%: exceptions (exp. ≈55)': 'hs_exc',
       'HS 99%: Kupiec p': 'hs_kupiec', 'HS 99%: max exceptions in 250D': 'hs_max250', 'HS 99%: % days in Basel red zone': 'hs_red',
       'FHS 99%: avg loss beyond VaR (%)': 'fhs_avg_excess', 'FHS 99%: worst loss beyond VaR (%)': 'fhs_worst_excess'}
rows = []
for c in SRC['scorecard']['S1xS2*']:
    key = IDS[c['Metric']] + ('_eqvol' if c['Group'] == 'Equal vol' else '')
    better_low = c['Metric'] in ('ES99 daily (%)', 'VaR99 daily (%)', 'Excess kurtosis', 'HS 99%: max exceptions in 250D',
                                 'HS 99%: % days in Basel red zone', 'FHS 99%: avg loss beyond VaR (%)', 'FHS 99%: worst loss beyond VaR (%)')
    pct = c['Change (%)']
    impr = None if pct is None else (-pct if better_low else pct)
    if key == 'hs_exc':   # closer to the expected 55.5 is better
        impr = (abs(c['S0 Baseline'] - 55.54) - abs(c['S1xS2*'] - 55.54)) / abs(c['S0 Baseline'] - 55.54) * 100
    if key == 'hs_kupiec':
        impr = None       # a p-value ratio is not meaningful; the page shows pass / fail
    rows.append({'id': key, 'group': c['Group'], 'metric': c['Metric'], 'baseline': r(c['S0 Baseline'], 4),
                 'overlay': r(c['S1xS2*'], 4), 'change': r(c['Change'], 4), 'improvement_pct': r(impr, 1),
                 'improved': 'yes' if c['Improved'] == '✓' else 'no'})
dump('scorecard', rows, 'Full sample 2004-10 to 2026-10. improvement_pct > 0 means the overlay is better on that metric. '
                        '"Equal vol" rescales the overlay to the baseline realized vol (one ex-post constant).')

# 2. Out-of-sample 2015-2026 comparison (recomputed with the ES99-selected parameters)
p = next(x for x in SRC['params'] if x['Strategy'] == 'S1xS2')
base = ov.build_baseline()
idx, secs = base['w'].index, base['secs']
cs = ov.crash_scores(base['w'], ov.load_crash_price(idx, secs))
vs = ov.vix_scores(ov.load_vix(idx))
mult = ov.combine(ov.rule_linear(cs['level'], p['z0'], p['slope'], p['floor']),
                  ov.rule_linear(vs['level'], p['z0'], p['slope'], p['floor']), how='min', floor=0.0, cap=1.0)
runs = {'S0': {'pnl': base['pnl'], 'w': base['w'], 'mult': None}, 'OV': ov.run_overlay(base, mult, lag=1)}
S = '2015-01-01'
raw = {k: ov.perf_metrics(v['pnl'].loc[S:]) for k, v in runs.items()}
vm = ov.vol_match(runs, 'S0', start=S)
eqv = {k: ov.perf_metrics(v['pnl'].loc[S:]) for k, v in vm.items()}
spec = [('es99', 'ES99 daily (%)', 'ES99 (%)', raw, True), ('es99_eqvol', 'ES99 daily, equal vol (%)', 'ES99 (%)', eqv, True),
        ('maxdd', 'Max drawdown (%)', 'MaxDD (%)', raw, False), ('worst_wk', 'Worst week (%)', 'Worst Wk (%)', raw, False),
        ('worst_mo', 'Worst month (%)', 'Worst Mo (%)', raw, False), ('ann_ret', 'Annual return (%)', 'AnnRet (%)', raw, False),
        ('sharpe', 'Sharpe', 'Sharpe', raw, False)]
rows = []
for key, label, col, src, low in spec:
    a, b = src['S0'][col], src['OV'][col]
    impr = (a - b) / abs(a) * 100 if low else (b - a) / abs(a) * 100
    rows.append({'id': key, 'metric': label, 'baseline': r(a, 4), 'overlay': r(b, 4), 'improvement_pct': r(impr, 1)})
dump('oos', rows, 'Out-of-sample only: 2015-01-01 to 2026-10-28. Parameters were chosen on 2004-2014 data.')

# 3. Weekly series: wealth, drawdown, applied leverage
keys = {'S0 Baseline': 's0', 'S1 RR*': 's1', 'S2 VIX*': 's2', 'S1xS2*': 's12'}
rows = []
for i, d in enumerate(SRC['dates']):
    row = {'date': d}
    for k, s in keys.items():
        row[f'wealth_{s}'] = SRC['equity'][k][i]
    row['dd_s0'] = SRC['drawdown']['S0 Baseline'][i]
    row['dd_s12'] = SRC['drawdown']['S1xS2*'][i]
    row['leverage'] = SRC['leverage'][i]
    rows.append(row)
dump('weekly', rows, 'Weekly (Friday) samples of daily series. Wealth starts at 1 on 2004-10-01; drawdown in %; '
                     'leverage = overlay multiplier applied that week (5-day average).')

# 4. Crisis episodes, 5. ten worst baseline days
dump('episodes', [{'episode': e['episode'], 'baseline': e['S0'], 'overlay': e['overlay'],
                   'saved': round(e['overlay'] - e['S0'], 2)} for e in SRC['episodes']],
     'Cumulative P&L (%) inside each crisis window (log returns summed).')
dump('worst_days', [{'date': w['date'], 'baseline_loss': w['S0'], 'overlay_loss': w['overlay'], 'leverage': w['lev'],
                     'avoided': round(w['S0'] - w['overlay'], 2)} for w in SRC['worst_days']],
     'The ten largest one-day losses of the baseline since 2004-10, and the overlay on the same days.')

# 6. 99% VaR backtests, 7. Basel zones
dump('backtest99', [{'strategy': b['Strategy'], 'model': b['Model'], 'exceptions': int(b['Exceptions']),
                     'kupiec_p': r(b['Kupiec p'], 3), 'christoffersen_p': r(b['Christoffersen ind p'], 3),
                     'max_250d': int(b['Max exc. in 250D']), 'avg_excess': r(b['Avg excess loss (%)'], 3),
                     'worst_excess': r(b['Worst excess loss (%)'], 3), 'z2': r(b['AS Z2'], 3),
                     'mcneil_frey_p': r(b['McNeil-Frey p'], 3), 'verdict': b['Verdict']} for b in SRC['backtest99']],
     '1-day 99% VaR/ES, forecasts for day t use data to t-1. Expected exceptions about 55.5 over 5,554 days.')
dump('zones', [{'strategy': z['Strategy'], 'model': z['Model'], 'green': z['green'], 'yellow': z['yellow'], 'red': z['red']}
               for z in SRC['zones']], 'Share of days (%) in each Basel traffic-light zone (rolling 250-day 99% exceptions).')

# 8. Parameter selection and robustness, 9. Return histogram at equal vol
rob = {x['Strategy']: x for x in SRC['robust']}
dump('params', [{'strategy': x['Strategy'], 'z0': x['z0'], 'slope': x['slope'], 'floor': x['floor'],
                 'is_es99_change': x['IS dVM ES99'], 'oos_es99_change': x['OOS dVM ES99'],
                 'oos_sharpe_change': x['OOS dSharpe'], 'avg_leverage': x['FULL Avg Lev'],
                 'share_grid_oos_thinner_tail': round(rob[x['Strategy']]['share of cells: OOS ES99 (equal vol) lower than S0'] * 100, 1)}
                for x in SRC['params']],
     'ES99 changes are at equal vol, in percentage points. share_grid_oos_thinner_tail = % of the 60 parameter sets '
     'whose out-of-sample ES99 is below the baseline.')
bins = SRC['hist_bins']
dump('hist', [{'lo': bins[i], 'hi': bins[i + 1], 'baseline': SRC['hist_S0'][i], 'overlay': SRC['hist_overlay_eqvol'][i]}
              for i in range(len(bins) - 1)], 'Daily returns (%), 2004-10 to 2026-10; the overlay rescaled to the baseline vol. '
                                              'Days outside [-6%, +3%] are not counted.')
print('written', sorted(x.name for x in OUT.glob('*.json')))
