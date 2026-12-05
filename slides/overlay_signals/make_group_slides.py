"""Builds the stress-signal overlay section for the group deck (presentation/fx_carry_trade.tex on Overleaf).

Run after make_figures.py:   python slides/overlay_signals/make_group_slides.py
Outputs (slides/overlay_signals/group/):
    overlay_section.tex                 7 frames in the group deck's style; paste before \\end{document}
    figures/Overlay_fig01_rule.png      upload to presentation/figures/
    figures/Overlay_fig02_risk_paths.png

Test statistics (bootstrap / walk-forward p-values, verdict) are read from numbers.tex and tables/verdict.tex.
Drawdowns, worst months and episode losses are recomputed here on compounded wealth, (1 + r).cumprod(),
which is the convention of the group deck (src/backtest.py).
"""
import re
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import overlay_opt as oo

OUT = HERE / 'group'
FIG = OUT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
FULL, OOS = '2004-10-01', '2015-01-01'
GROUPS = ['S1', 'S2', 'S1S2']

# group-deck palette (fx_carry_trade.tex): S0 = navy like their baseline, S2 = emerald, S1 = crimson
C = {'S0': '#1F4E78', 'Static': '#64748B', 'S1': '#C0392B', 'S2': '#1B9E77'}

# ------------------------------------------------------------------------------------------------
# Numbers from make_figures.py
# ------------------------------------------------------------------------------------------------
NUM = {}
for line in (HERE / 'numbers.tex').read_text(encoding='utf-8').splitlines():
    m = re.match(r'\\expandafter\\def\\csname res@(.+?)\\endcsname\{(.*)\}$', line)
    if m:
        NUM[m.group(1)] = m.group(2).replace('$-$', '-')

# ------------------------------------------------------------------------------------------------
# Runs (same rules as make_figures.py)
# ------------------------------------------------------------------------------------------------
base = oo.build_benchmark_baseline()
fam = oo.risk_signal_families(base)
mult = {g: oo.make_mult(fam[g][NUM[f'{g}-family']], {k: float(NUM[f'{g}-{k}']) for k in ['z0', 'slope', 'floor', 'hl']})
        for g in GROUPS}
runs = {'S0': oo.net_overlay(base, None), **{g: oo.net_overlay(base, mult[g]) for g in GROUPS}}
runs['Static'] = oo.static_match(base, mult['S2'], OOS)
static_full = oo.static_match(base, mult['S2'], FULL)


def stats(r):
    r = r.dropna()
    eq = (1 + r).cumprod()
    q = r.quantile(0.01)
    rv = r.rolling(63).std() * np.sqrt(252) * 100
    return {'vol': r.std() * np.sqrt(252) * 100, 'es': -r[r <= q].mean() * 100,
            'dd': (eq / eq.cummax() - 1).min() * 100, 'wm': ((1 + r).resample('ME').prod() - 1).min() * 100,
            'rng': rv.quantile(0.95) - rv.quantile(0.05), 'vov': rv.std() / rv.mean()}


def sharpe(r, start=OOS):
    x = r.loc[start:].dropna()
    return x.mean() / x.std() * np.sqrt(252)


def episode(r, a, b):
    x = r.loc[a:b].dropna()
    return ((1 + x).prod() - 1) * 100


S = {k: stats(v['pnl'].loc[OOS:]) for k, v in runs.items()}
LEV = {'S0': 1.0, 'Static': runs['Static']['lev'], **{g: mult[g].shift(1).loc[OOS:].mean() for g in GROUPS}}
F0 = stats(runs['S0']['pnl'].loc[FULL:])

# consistency with make_figures.py (convention-free statistics must match)
for k in ['S0', 'Static', *GROUPS]:
    assert abs(S[k]['vol'] - float(NUM[f'{k}-vol-oos'])) < 0.006, k
    assert abs(S[k]['es'] - float(NUM[f'{k}-es-oos'])) < 0.006, k

# ------------------------------------------------------------------------------------------------
# Figures in the group deck's matplotlib style
# ------------------------------------------------------------------------------------------------
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12, 'axes.titlesize': 15, 'axes.titleweight': 'bold',
    'axes.labelsize': 13, 'axes.labelweight': 'bold', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.linestyle': '--', 'grid.alpha': 0.35, 'legend.fontsize': 11.5,
    'legend.framealpha': 0.92, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
})

# 1. Selected de-leveraging rules m(s)
x = np.linspace(-2, 6, 400)
fig, ax = plt.subplots(figsize=(5.4, 3.3), dpi=220)
for g, name in [('S1', 'S1: RR change'), ('S2', 'S2: VIX spike')]:
    z0, k, fl = (float(NUM[f'{g}-{p}']) for p in ['z0', 'slope', 'floor'])
    ax.plot(x, np.clip(1 - k * np.clip(x - z0, 0, None), fl, 1), color=C[g], lw=2.8,
            label=name)
ax.set_title('Selected De-Leveraging Rules')
ax.set_xlabel('Stress score $s_t$ (SD units)')
ax.set_ylabel('Multiplier $m_t$')
ax.set_xlim(-2, 6)
ax.set_ylim(0, 1.08)
ax.legend(loc='lower left', fontsize=11)
plt.tight_layout()
plt.savefig(FIG / 'Overlay_fig01_rule.png', facecolor='white')
plt.close()

# 2. Underwater drawdown and rolling volatility, Oct 2004 - 2026, out-of-sample shaded
show = {'S0': (runs['S0'], 'Baseline S$_0$'), 'Static': (static_full, 'Static (same mean leverage)'),
        'S2': (runs['S2'], 'S2: VIX overlay')}
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), dpi=150)
for k, (v, lab) in show.items():
    r = v['pnl'].loc[FULL:].fillna(0.0)
    eq = (1 + r).cumprod()
    dd = (eq / eq.cummax() - 1) * 100
    kw = dict(color=C[k], lw=1.9 if k == 'S2' else 1.5, ls='--' if k == 'Static' else '-')
    axes[0].plot(dd, label=lab, **kw)
    axes[1].plot(r.rolling(63).std() * np.sqrt(252) * 100, **kw)
for ax in axes:
    ax.axvspan(pd.Timestamp(OOS), r.index[-1], color='#E8EEF5', zorder=0)
axes[0].axhline(0, color='black', lw=1)
axes[0].set_title('A. Underwater Drawdown Profile (%)')
axes[0].set_ylabel('Drawdown (%)')
axes[1].set_title('B. Rolling 63-Day Realized Volatility (%)')
axes[1].set_ylabel('Volatility (%)')
h, l = axes[0].get_legend_handles_labels()
fig.legend(h + [matplotlib.patches.Patch(color='#E8EEF5')], l + ['Out-of-sample 2015–2026'],
           loc='lower center', ncol=4, fontsize=12, frameon=False)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig(FIG / 'Overlay_fig02_risk_paths.png', facecolor='white')
plt.close()

# ------------------------------------------------------------------------------------------------
# Fill the frames
# ------------------------------------------------------------------------------------------------
def n(x, d=1):
    """Number in the deck's style: negatives in math mode ($-17.4$)."""
    return f'${x:.{d}f}$' if x < 0 else f'{x:.{d}f}'


def p(key):
    v = float(NUM[key])
    return f'\\postxt{{{v:.3f}}}' if v < 0.05 else f'{v:.3f}'


V = {
    'S0vol': n(F0['vol']), 'S0es': n(F0['es'], 2), 'S0dd': n(F0['dd']), 'S0wm': n(F0['wm']),
    'S0gfc': n(episode(runs['S0']['pnl'], '2008-08-01', '2009-03-31')),
    'S0covid': n(episode(runs['S0']['pnl'], '2020-02-20', '2020-04-30')),
    'volcut': NUM['S2-volcut-oos'], 'escut': NUM['S2-escut-oos'], 'vsgain': NUM['S2-vs-gain'],
    'esgain': NUM['S2-es-gain'], 'lev': f'{LEV["S2"]:.2f}',
    'ddS0': n(S['S0']['dd']), 'ddSt': n(S['Static']['dd']), 'ddS2': n(S['S2']['dd']),
    'rngS0': n(S['S0']['rng']), 'rngSt': n(S['Static']['rng']), 'rngS2': n(S['S2']['rng']),
    'esS0': n(S['S0']['es'], 2), 'esSt': n(S['Static']['es'], 2), 'esS2': n(S['S2']['es'], 2),
    'jpyS1': n(episode(runs['S1']['pnl'], '2024-07-15', '2024-08-30')),
    'jpyS2': n(episode(runs['S2']['pnl'], '2024-07-15', '2024-08-30')),
    'jpySt': n(episode(oo.static_match(base, mult['S2'], FULL)['pnl'], '2024-07-15', '2024-08-30')),
    'covS0': n(episode(runs['S0']['pnl'], '2020-02-20', '2020-04-30')),
    'covS2': n(episode(runs['S2']['pnl'], '2020-02-20', '2020-04-30')),
    **{f'p{i}': (f'$z_0={{{float(NUM[g + "-z0"]):+g}}}$, $\\kappa={NUM[g + "-slope"]}$, '
                 f'$\\underline{{m}}={NUM[g + "-floor"]}$, $h={NUM[g + "-hl"]}$D')
       for i, g in [(1, 'S1'), (2, 'S2')]},
    'srS0': f'{sharpe(runs["S0"]["pnl"]):.2f}', 'srS2': f'{sharpe(runs["S2"]["pnl"]):.2f}',
    'S1p': f'{float(NUM["S1-vsp"]):.2f}', 'S1esp': f'{float(NUM["S1-esp"]):.2f}',
    'S2vsp': f'{float(NUM["S2-vsp"]):.3f}', 'S2esp': f'{float(NUM["S2-esp"]):.3f}',
}

rows = []
for k, lab in [('S0', 'Baseline S$_0$'), ('Static', 'Static (same leverage)'), ('S1', 'S1: Risk reversal'),
               ('S2', 'S2: VIX'), ('S1S2', 'S1S2: RR + VIX')]:
    s = S[k]
    cells = [f'{LEV[k]:.2f}', f'{s["vol"]:.2f}\\%', f'{s["es"]:.2f}\\%', f'{n(s["dd"])}\\%', f'{n(s["wm"])}\\%']
    if k == 'S2':
        rows.append('\\rowcolor{softbg}')
        cells = [f'\\postxt{{{c}}}' for c in cells]
        lab = '\\textbf{S2: VIX}'
    rows.append(f'    {lab} & ' + ' & '.join(cells) + ' \\\\')
    if k == 'Static':
        rows.append('    \\midrule')
V['oos_rows'] = '\n'.join(rows)

rows = []
for g, lab in [('S1', 'S1: Risk reversal'), ('S2', '\\textbf{S2: VIX}'), ('S1S2', 'S1S2: RR + VIX')]:
    cells = [NUM[f'{g}-vs'], p(f'{g}-vsp'), NUM[f'{g}-es'], p(f'{g}-esp'),
             NUM[f'{g}-wf-vs'], p(f'{g}-wf-vsp'), NUM[f'{g}-wf-es'], p(f'{g}-wf-esp')]
    if g == 'S2':
        rows.append('\\rowcolor{softbg}')
    rows.append(f'    {lab} & ' + ' & '.join(cells) + ' \\\\')
V['test_rows'] = '\n'.join(rows)

verdict = (HERE / 'tables' / 'verdict.tex').read_text(encoding='utf-8').strip().splitlines()
vr = []
for line, lab in zip(verdict, ['S1: Risk reversal', '\\textbf{S2: VIX}', 'S1S2: RR + VIX']):
    cells = line.split('&', 1)[1].replace('\\pass', '{\\color{emerald}$\\checkmark$}').replace(
        '\\fail', '{\\color{crimson}$\\times$}')
    if 'S2: VIX' in lab:
        vr.append('\\rowcolor{softbg}')
    vr.append(f'    {lab} &{cells}')
V['verdict_rows'] = '\n'.join(vr)

TEMPLATE = r'''% ======================================================================
% SECTION 7: STRESS-SIGNAL RISK OVERLAY (RR & VIX)
% Generated by slides/overlay_signals/make_group_slides.py
% Figures: figures/Overlay_fig01_rule.png, figures/Overlay_fig02_risk_paths.png
% ======================================================================
\section{7. Stress-Signal Risk Overlay (RR \& VIX)}

% SLIDE 28: Question & yardstick
\begin{frame}{Can Stress Signals Time De-Leveraging?}
  \vspace*{0.06cm}
  \begin{columns}[T, totalwidth=\textwidth]
    \begin{column}{0.48\textwidth}
      \minibox[navy]{
        \kicker{Baseline S$_0$ (Section 4)}\\[0.04cm]
        {\footnotesize Demeaned 1M carry at \hi{10\% ex-ante vol} (120D EWMA), net of 1\,bp costs. The slow covariance reacts only \emph{after} losses burst.}
      }\\[0.22cm]
      \minibox[crimson]{
        \kicker{The Trap: Holding Less Always ``Works''}\\[0.04cm]
        {\footnotesize $\mathrm{Vol}(c\,r)=c\,\mathrm{Vol}(r)$ and $\mathrm{ES}(c\,r)=c\,\mathrm{ES}(r)$: a constant $0.8\times$ position cuts both by \alerttxt{20\%}, no signal needed.}
      }
    \end{column}
    \begin{column}{0.48\textwidth}
      \minibox[emerald]{
        \kicker{The Overlay \& the Right Yardstick}\\[0.04cm]
        {\footnotesize $w^{\text{ov}}_{t+1}=m_t\,w_{t+1}$ with $m_t\in[0,1]$ from a stress signal. It must beat the \hi{same-leverage static} portfolio $\bar m\,w_t$ on both Vol and 99\% ES.}
      }\\[0.22cm]
      {\scriptsize\bfseries\color{navy} Risk of S$_0$ (Oct 2004--2026)}
      \par\vspace*{0.02cm}
      {\scriptsize\setlength{\tabcolsep}{4.0pt}\renewcommand{\arraystretch}{1.10}%
      \begin{tabular}{@{}ccccc@{}}
        \toprule
        \textbf{AnnVol} & \textbf{99\% ES} & \textbf{MaxDD} & \textbf{GFC 2008} & \textbf{COVID 2020} \\
        \midrule
        <<S0vol>>\% & <<S0es>>\% & \alerttxt{<<S0dd>>\%} & \alerttxt{<<S0gfc>>\%} & \alerttxt{<<S0covid>>\%} \\
        \bottomrule
      \end{tabular}}
    \end{column}
  \end{columns}
\end{frame}

% SLIDE 29: Two stress signals & the de-leveraging rule
\begin{frame}{Two Stress Signals \& the De-Leveraging Rule}
  \begin{columns}[T, totalwidth=\textwidth]
    \begin{column}{0.52\textwidth}
      \minibox[crimson]{
        \kicker{S1: Risk-Reversal Crash Price}\\[0.02cm]
        {\footnotesize Exposure-signed 25$\Delta$ risk reversal ($z$: rolling 1Y z-score):}\\[-6pt]
        {\small\[
          s^{\text{RR}}_t = z\Big(\textstyle\sum_i |w_{i,t}|\,\mathrm{sign}(w_{i,t})\,z(\mathrm{CP}_{i,t}) \big/ \sum_i |w_{i,t}|\Big)
        \]}
      }\\[0.16cm]
      \minibox[emerald]{
        \kicker{S2: VIX (Global Risk Appetite)}\\[-6pt]
        {\small\[
          s^{\text{lvl}}_t = z\big(\log \mathrm{VIX}_t\big), \qquad s^{\text{spk}}_t = z\big(\Delta_5 \log \mathrm{VIX}_t\big)
        \]}
      }
    \end{column}
    \begin{column}{0.45\textwidth}
      \minibox[navy]{
        \kicker{Linear De-Leveraging Rule}\\[-6pt]
        {\small\[
          m_t = \mathrm{clip}\big(1-\kappa\,(s_t-z_0)^{+},\ \underline{m},\ 1\big)
        \]}\\[-6pt]
        {\footnotesize \textbf{S1} (RR change): <<p1>>\\ \textbf{S2} (VIX spike): <<p2>>}
      }
      \par\vspace*{0.02cm}
      \centering
      \includegraphics[width=\linewidth, height=0.32\textheight, keepaspectratio]{figures/Overlay_fig01_rule.png}
    \end{column}
  \end{columns}
\end{frame}

% SLIDE 30: Method
\begin{frame}{Risk-Only Optimisation \& a Six-Test Battery}
  \begin{columns}[T, totalwidth=\textwidth]
    \begin{column}{0.46\textwidth}
      \minibox[navy]{
        \kicker{Risk-Only Objective}\\[-6pt]
        {\small\[
          \min\ \tfrac12\,\mathrm{Vol}/\mathrm{Vol}_0 + \tfrac12\,\mathrm{ES}/\mathrm{ES}_0
          \ \ \text{s.t.}\ \ \bar m \ge 0.8
        \]}\\[-6pt]
        {\footnotesize 588 rules per score; return \& Sharpe excluded.}
      }
      \par\vspace*{0.08cm}
      \minibox[muted]{
        \kicker{Against Over-Fitting}\\[0.02cm]
        {\footnotesize Fit \textbf{2004--14}, test untouched \textbf{2015--26}; budget must hold in both in-sample halves (worse half scored); average over grid neighbours (a plateau).}
      }
    \end{column}
    \begin{column}{0.50\textwidth}
      {\scriptsize\bfseries\color{navy} Six-Test Battery (pass: $p<5\%$)}
      \par\vspace*{0.02cm}
      {\scriptsize\setlength{\tabcolsep}{3.6pt}\renewcommand{\arraystretch}{1.12}%
      \begin{tabular}{@{}cl@{}}
        \toprule
        \textbf{Test} & \textbf{Question} \\
        \midrule
        T1 & OOS Vol \& ES below S$_0$? (block bootstrap) \\
        T2 & Below S$_0$ in all four sub-periods? \\
        \rowcolor{softbg}
        \textbf{T3} & \hi{OOS Vol \& ES below the same-leverage static?} \\
        T4 & Timing permutation: do the cut \emph{dates} matter? \\
        T5 & Walk-forward 2010--2026, refit every January \\
        T6 & 3\,bp costs, 2-day lag, MVO 780D baseline \\
        \bottomrule
      \end{tabular}}
      \par\vspace*{0.10cm}
      {\scriptsize\color{muted} Block bootstrap of Vol \& ES ratios (21D blocks, 2{,}000 draws), one-sided $p$; permutation: 500 circular shifts of $m_t$ ($\ge$1Y).}
    \end{column}
  \end{columns}
\end{frame}

% SLIDE 31: Smoother path
\begin{frame}{S2 Trims Drawdowns \& Volatility Spikes (2004--2026)}
  \centering
  \includegraphics[width=0.98\textwidth, height=0.54\textheight, keepaspectratio]{figures/Overlay_fig02_risk_paths.png}
  \par\vspace*{0.08cm}
  \begin{columns}[T, totalwidth=\textwidth]
    \begin{column}{0.48\textwidth}\raggedright
      \begin{itemize}\setlength{\itemsep}{2pt}
        \item \textbf{Shallower Drawdowns:} OOS MaxDD falls from \alerttxt{<<ddS0>>\%} (S$_0$) to <<ddSt>>\% (static) and \postxt{<<ddS2>>\%} (S2); COVID 2020 loss <<covS0>>\% $\to$ \postxt{<<covS2>>\%}.
      \end{itemize}
    \end{column}
    \begin{column}{0.48\textwidth}\raggedright
      \begin{itemize}\setlength{\itemsep}{2pt}
        \item \textbf{Flatter Vol Spikes:} Static only scales the 2008, 2020 \& 2025 spikes; S2 trims them. 63D-vol 5--95\% range: <<rngS0>> $\to$ <<rngSt>> $\to$ \postxt{<<rngS2>>} pp.
      \end{itemize}
    \end{column}
  \end{columns}
\end{frame}

% SLIDE 32: OOS risk & tests vs static
\begin{frame}{Out-of-Sample Risk vs.\ the Same-Leverage Static (2015--2026)}
  \centering
  {\scriptsize\setlength{\tabcolsep}{5.0pt}\renewcommand{\arraystretch}{1.06}%
  \begin{tabular}{@{}lccccc@{}}
    \toprule
    \textbf{Strategy (OOS, net 1\,bp)} & \textbf{Mean $m$} & \textbf{AnnVol} & \textbf{99\% ES} & \textbf{MaxDD} & \textbf{Worst Month} \\
    \midrule
<<oos_rows>>
    \bottomrule
  \end{tabular}}
  \par\vspace*{0.10cm}
  {\scriptsize\setlength{\tabcolsep}{4.2pt}\renewcommand{\arraystretch}{1.06}%
  \begin{tabular}{@{}lcccccccc@{}}
    \toprule
    & \multicolumn{4}{c}{\textbf{T3: Fixed Split, OOS 2015--2026}} & \multicolumn{4}{c}{\textbf{T5: Walk-Forward 2010--2026}} \\
    \cmidrule(lr){2-5}\cmidrule(l){6-9}
    \textbf{Overlay vs.\ Static} & \textbf{Vol Ratio} & \textbf{$p$} & \textbf{ES Ratio} & \textbf{$p$} & \textbf{Vol Ratio} & \textbf{$p$} & \textbf{ES Ratio} & \textbf{$p$} \\
    \midrule
<<test_rows>>
    \bottomrule
  \end{tabular}}
  \par\vspace*{0.10cm}
  \raggedright
  {\footnotesize\color{ink}\textbf{Timing, Not Just Exposure:} Same mean leverage (<<lev>>$\times$), yet S2 has \postxt{<<vsgain>>\% lower Vol} and \postxt{<<esgain>>\% lower ES} than holding less; S1 is \alerttxt{indistinguishable} from it.}
\end{frame}

% SLIDE 33: Scorecard
\begin{frame}{Six-Test Scorecard: Only the VIX Overlay Passes Everything}
  \centering
  {\scriptsize\setlength{\tabcolsep}{7pt}\renewcommand{\arraystretch}{1.18}%
  \begin{tabular}{@{}lccccccc@{}}
    \toprule
    & \textbf{T1} & \textbf{T2} & \multicolumn{2}{c}{\textbf{T3: Below Static}} & \textbf{T4} & \textbf{T5} & \textbf{T6} \\
    \cmidrule(lr){4-5}
    \textbf{Overlay} & \textbf{Below S$_0$} & \textbf{Sub-Periods} & \textbf{Vol} & \textbf{99\% ES} & \textbf{Timing} & \textbf{Walk-Fwd} & \textbf{Robust} \\
    \midrule
<<verdict_rows>>
    \bottomrule
  \end{tabular}}
  \par\vspace*{0.26cm}
  \begin{columns}[T, totalwidth=\textwidth]
    \begin{column}{0.48\textwidth}
      \minibox[emerald]{
        \kicker{S2 (VIX): Robust Risk Reduction}\\[0.04cm]
        {\footnotesize Beats the static portfolio on Vol ($p=<<S2vsp>>$) and ES ($p=<<S2esp>>$); survives the walk-forward, 3\,bp costs, a 2-day lag and the MVO 780D baseline.}
      }
    \end{column}
    \begin{column}{0.48\textwidth}
      \minibox[crimson]{
        \kicker{S1 (RR): Real but Episodic}\\[0.04cm]
        {\footnotesize Caught the FX-specific 2024 JPY unwind early (\postxt{<<jpyS1>>\%} vs.\ <<jpyS2>>\% for S2, <<jpySt>>\% static), but on average not distinguishable from holding less ($p=<<S1p>>$ / $<<S1esp>>$); adding RR to VIX does not help.}
      }
    \end{column}
  \end{columns}
\end{frame}

% SLIDE 34: Takeaways
\begin{frame}{Stress-Signal Overlay: Takeaways \& Recommendation}
  \vspace*{0.06cm}
  \begin{columns}[T, totalwidth=\textwidth]
    \begin{column}{0.48\textwidth}
      \minibox[navy]{
        \kicker{1. Benchmark Against Holding Less}\\[0.04cm]
        {\footnotesize Any de-leverage beats S$_0$ mechanically. The fair test is the \textbf{same-leverage static} portfolio; a risk-only objective transfers out-of-sample because volatility is persistent.}
      }\\[0.24cm]
      \minibox[emerald]{
        \kicker{2. VIX Times the Cuts}\\[0.04cm]
        {\footnotesize OOS Vol \textbf{$-$<<volcut>>\%}, 99\% ES \textbf{$-$<<escut>>\%}, MaxDD \textbf{<<ddS0>>\% $\to$ <<ddS2>>\%}; \textbf{<<vsgain>>\% / <<esgain>>\%} below the static portfolio and passes all six tests.}
      }
    \end{column}
    \begin{column}{0.48\textwidth}
      \minibox[crimson]{
        \kicker{3. Caveats}\\[0.04cm]
        {\footnotesize Most of the cut is lower exposure (\textbf{<<lev>>$\times$} on average); return falls with exposure (OOS Sharpe <<srS0>> $\to$ <<srS2>>); 99\% ES rests on few tail days.}
      }\\[0.24cm]
      \minibox[navy]{
        \kicker{4. Recommendation}\\[0.04cm]
        {\footnotesize Apply the \textbf{S2 VIX-spike overlay} at a \textbf{0.8 exposure budget}: it tells us \emph{when} to hold less, turning ``monitor VIX'' into a rule.}
      }
    \end{column}
  \end{columns}
\end{frame}
'''

missing = set(re.findall(r'<<(\w+)>>', TEMPLATE)) - set(V)
assert not missing, missing
tex = re.sub(r'<<(\w+)>>', lambda m_: V[m_.group(1)], TEMPLATE)
(OUT / 'overlay_section.tex').write_text(tex, encoding='utf-8')
print('wrote', OUT / 'overlay_section.tex', '|', sorted(p_.name for p_ in FIG.iterdir()))
print({k: V[k] for k in ['S0dd', 'S0wm', 'S0gfc', 'S0covid', 'ddS0', 'ddSt', 'ddS2', 'covS0', 'covS2', 'jpyS1', 'jpyS2', 'jpySt']})
