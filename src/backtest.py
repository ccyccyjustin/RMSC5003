import pandas as pd
import numpy as np
from scipy import stats
import os
import utils as ut
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

BT_CFG = ut.load_yml(os.path.dirname(__file__) + '/../config.yml')['BACKTEST']

def evaluate_strategies(sig_dict, rets, bt_start=None):
    rets_start = rets.first_valid_index()
    if bt_start is None:
        bt_start = rets_start
    bt_start = pd.Timestamp(bt_start)
    rows, pnl, stats = [], {}, {'VaR': {}, 'ES': {}}
    for k, sig_df in sig_dict.items():
        sig_start = sig_df.first_valid_index()
        pnl_start = max(sig_start, bt_start)
        r = (sig_df.shift(1) * rets).sum(axis=1).loc[pnl_start:]
        res, eq, pv, pe = _evaluate_strategy(r, k)
        rows.append(res)
        pnl[k] = r
        stats['VaR'][k] = pv
        stats['ES'][k] = pe
    res_table = pd.DataFrame(rows).set_index('Strategy')
    return res_table, pnl, stats

def _evaluate_strategy(r: pd.Series, name: str, cfg=BT_CFG):
    min_var_obs = cfg['MIN_VAR_OBS']
    var_win = cfg['VAR_WIN']

    r = r.dropna()
    n = len(r)
    eq = np.exp(r.cumsum())#(1.0 + r).cumprod()
    cagr = (eq.iloc[-1]) ** (252.0 / n) - 1.0
    ann_ret = r.mean() * 252.0
    ann_vol = r.std(ddof=1) * np.sqrt(252.0)
    sharpe = ann_ret / ann_vol
    downside = r[r < 0].std(ddof=1) * np.sqrt(252.0)
    sortino = ann_ret / downside
    max_dd = (eq / eq.cummax() - 1.0).min()
    calmar = cagr / abs(max_dd)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r))

    # Full-sample realized daily 95% VaR & ES (positive loss %)
    var95_emp = -float(np.quantile(r, 0.05))
    es95_emp = -float(r[r <= -var95_emp].mean())

    # Parametric normal 95% VaR & ES
    mu_d, sig_d = float(r.mean()), float(r.std(ddof=1))
    z95 = stats.norm.ppf(0.95)
    var95_norm = -(mu_d - z95 * sig_d)
    es95_norm = -mu_d + (stats.norm.pdf(z95) / 0.05) * sig_d

    # Point-in-time rolling 252D 95% VaR & ES (strictly past <= t-1)
    r_arr = r.values
    pit_var_arr = np.full(n, np.nan)
    pit_es_arr = np.full(n, np.nan)
    for t_i in range(min_var_obs, n):
        win = r_arr[max(0, t_i - var_win):t_i]
        q05 = np.quantile(win, 0.05)
        pit_var_arr[t_i] = -q05
        pit_es_arr[t_i] = -win[win <= q05].mean()
    pit_var = pd.Series(pit_var_arr, index=r.index)
    pit_es = pd.Series(pit_es_arr, index=r.index)
    valid_p = pit_var.notna()
    breach = float((-r[valid_p] > pit_var[valid_p]).mean())

    return {
        'Strategy': name,
        'CAGR (%)': round(cagr * 100, 2),
        'Ann. Ret (%)': round(ann_ret * 100, 2),
        'Ann. Vol (%)': round(ann_vol * 100, 2),
        'Sharpe': round(sharpe, 3),
        'Sortino': round(sortino, 3),
        'Max DD (%)': round(max_dd * 100, 2),
        'Calmar': round(calmar, 3),
        'Skew': round(skew, 2),
        'Ex. Kurt': round(kurt, 2),
        '95% VaR (%)': round(var95_emp * 100, 3),
        '95% ES (%)': round(es95_emp * 100, 3),
        'Norm 95% ES (%)': round(es95_norm * 100, 3),
        'PIT VaR Avg (%)': round(float(pit_var.mean()) * 100, 3),
        'PIT ES Avg (%)': round(float(pit_es.mean()) * 100, 3),
        'PIT Breach (%)': round(breach * 100, 2),
    }, eq, pit_var, pit_es


def _compute_pit_es_series(
    r: pd.Series, window: int = 252, min_obs: int = 60, alpha: float = 0.05
) -> tuple[pd.Series, pd.Series]:
  """Computes strictly point-in-time rolling historical VaR and Expected Shortfall (positive loss)."""
  r_clean = r.dropna()
  arr = r_clean.values
  n = len(arr)
  pit_var = np.full(n, np.nan)
  pit_es = np.full(n, np.nan)
  for t in range(min_obs, n):
    win = arr[max(0, t - window) : t]
    q = np.quantile(win, alpha)
    pit_var[t] = -q
    pit_es[t] = -win[win <= q].mean()
  return (
      pd.Series(pit_var, index=r_clean.index),
      pd.Series(pit_es, index=r_clean.index),
  )


def _build_default_summary(
    returns_dict: dict[str, pd.Series],
    alpha: float = 0.05,
    ann_factor: float = 252.0,
) -> pd.DataFrame:
  """Builds summary performance and tail-risk metrics from a dictionary of return series."""
  z_alpha = stats.norm.ppf(1.0 - alpha)
  rows = []
  for name, r in returns_dict.items():
    r = r.dropna()
    eq = (1.0 + r).cumprod()
    ann_ret = float(r.mean() * ann_factor)
    ann_vol = float(r.std(ddof=1) * np.sqrt(ann_factor))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    max_dd = float((eq / eq.cummax() - 1.0).min())

    var_emp = -float(np.quantile(r, alpha))
    es_emp = -float(r[r <= -var_emp].mean())
    mu_d, sig_d = float(r.mean()), float(r.std(ddof=1))
    es_norm = -mu_d + (stats.norm.pdf(z_alpha) / alpha) * sig_d

    rows.append({
        'Strategy': name,
        'Sharpe': round(sharpe, 3),
        'Max DD (%)': round(max_dd * 100.0, 2),
        '95% VaR (%)': round(var_emp * 100.0, 3),
        '95% ES (%)': round(es_emp * 100.0, 3),
        'Norm 95% ES (%)': round(es_norm * 100.0, 3),
    })
  return pd.DataFrame(rows).set_index('Strategy')

def norm_port(returns_dict, target_vol=0.1, vol_span=60, min_vol_obs=20):
    # TODO:
    scaled_rets = {}
    for k, r in returns_dict.items():
      r_clean = r.dropna()
      pit_v = r_clean.ewm(
          span=vol_span, min_periods=min_vol_obs
      ).std().shift(1) * np.sqrt(252.0)
      scale = (target_vol / pit_v)
      scaled_rets[k] = (scale * r_clean).dropna()
    return scaled_rets

def plot_backtest_dashboard(
    returns_dict: dict[str, pd.Series] | pd.DataFrame,
    target_vol: None,
    portfolio_vol_kwargs: dict = {},
    plot_kwargs: list[str | tuple] | None = None,
    bar_keys: list[str] | None = None,
    short_labels: dict[str, str] | list[str] | None = None,
    style_map: dict[str, tuple[str, str, float]] | None = None,
    title: str = 'Strategy Backtest & Tail-Risk Dashboard',
    log_scale: bool = True,
    es_window: int = 252,
    es_min_obs: int = 60,
    figsize: tuple[float, float] = (18, 11),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
  """Renders a 2x2 backtest dashboard (Cumulative Wealth, Drawdowns, Rolling ES, Tail Risk Bars).

  Accepts either precomputed (`eq_dict`, `res_table`, `pit_es_dict`) or raw `returns_dict`
  (dict of Series or DataFrame), automatically computing any omitted components.
  """
  if isinstance(returns_dict, pd.DataFrame):
    returns_dict = {
        col: returns_dict[col].dropna() for col in returns_dict.columns
    }

  if target_vol is not None:
    returns_dict = norm_port(returns_dict, target_vol=target_vol, **portfolio_vol_kwargs)

  eq_dict = {k: np.exp(r.cumsum().fillna(0)) for k, r in returns_dict.items()}

  res_table = _build_default_summary(returns_dict)

  pit_es_dict = {
        k: _compute_pit_es_series(r, window=es_window, min_obs=es_min_obs)[1]
        for k, r in returns_dict.items()
  }

  all_keys = list(eq_dict.keys())
  default_palette = [
      '#1f4e78',
      '#d95f02',
      '#2ca02c',
      '#2e86c1',
      '#7f8c8d',
      '#7570b3',
      '#e7298a',
      '#66a61e',
      '#e6ab02',
      '#a6761d',
  ]
  resolved_styles: dict[str, tuple[str, str, float]] = {
      k: (default_palette[i % len(default_palette)], '-', 1.7)
      for i, k in enumerate(all_keys)
  }
  if style_map:
    resolved_styles.update(style_map)

  def _parse_series_specs(
      specs: list[str | tuple] | None, fallback: list[str]
  ) -> list[tuple[str, str, str, float]]:
    items = fallback if specs is None else specs
    parsed = []
    for item in items:
      if isinstance(item, tuple):
        k, col, ls, lw = item
        resolved_styles[k] = (col, ls, lw)
        parsed.append((k, col, ls, lw))
      else:
        col, ls, lw = resolved_styles.get(item, ('#1f4e78', '-', 1.7))
        parsed.append((item, col, ls, lw))
    return parsed

  plot_kwargs = _parse_series_specs(plot_kwargs, all_keys)
  fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=dpi)
  fig.patch.set_facecolor('white')

  # --- Panel A: Cumulative Wealth ---
  ax = axes[0, 0]
  for k, col, ls, lw in plot_kwargs:
    eq = eq_dict[k]
    sh = (
        res_table.loc[k, 'Sharpe']
        if k in res_table.index and 'Sharpe' in res_table.columns
        else np.nan
    )
    lbl = f'{k} (SR={sh:.2f})' if not np.isnan(sh) else k
    ax.plot(
        eq.index, eq.values, color=col, linestyle=ls, linewidth=lw, label=lbl
    )
  if log_scale:
    ax.set_yscale('log')
    ax.yaxis.set_minor_formatter(mtick.StrMethodFormatter('${x:,.1f}'))
  ax.yaxis.set_major_formatter(mtick.StrMethodFormatter('${x:,.1f}'))
  scale_txt = ', Log Scale' if log_scale else ''
  ax.set_title(
      f'A. Point-in-Time Cumulative Wealth ($1 Initial{scale_txt})',
      fontsize=11.5,
      fontweight='bold',
  )
  ax.set_ylabel('Portfolio Value')
  ax.legend(loc='upper left', fontsize=8.5, frameon=True)
  ax.grid(True, linestyle='--', alpha=0.35)
  sns.despine(ax=ax)

  # --- Panel B: Underwater Drawdown Profile ---
  ax = axes[0, 1]
  for k, col, ls, lw in plot_kwargs:
    eq = eq_dict[k]
    dd = (eq / eq.cummax() - 1.0) * 100.0
    mdd = (
        res_table.loc[k, 'Max DD (%)']
        if k in res_table.index and 'Max DD (%)' in res_table.columns
        else float(dd.min())
    )
    ax.plot(
        dd.index,
        dd.values,
        color=col,
        linestyle=ls,
        linewidth=lw,
        label=f'{k} (MaxDD={mdd:.1f}%)',
    )
  ax.axhline(0, color='black', linewidth=0.8)
  ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
  ax.set_title(
      'B. Underwater Drawdown Profile (%)', fontsize=11.5, fontweight='bold'
  )
  ax.set_ylabel('Drawdown (%)')
  ax.legend(loc='lower left', fontsize=8.5, frameon=True)
  ax.grid(True, linestyle='--', alpha=0.35)
  sns.despine(ax=ax)

  # --- Panel C: Rolling Point-in-Time Daily 95% Expected Shortfall ---
  ax = axes[1, 0]
  for k, col, ls, lw in plot_kwargs:
    pe = pit_es_dict[k] * 100.0
    ax.plot(
        pe.index,
        pe.values,
        color=col,
        linestyle=ls,
        linewidth=lw,
        label=f'{k} (Avg={pe.mean():.2f}%)',
    )
  ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
  ax.set_title(
      f'C. Point-in-Time Rolling {es_window}D Daily 95% Expected Shortfall'
      ' (Loss %)',
      fontsize=11.5,
      fontweight='bold',
  )
  ax.set_ylabel('Daily 95% ES (Loss %)')
  ax.legend(loc='upper right', fontsize=8.5, frameon=True)
  ax.grid(True, linestyle='--', alpha=0.35)
  sns.despine(ax=ax)

  # --- Panel D: Tail Loss Comparison (95% VaR vs Empirical & Normal 95% ES) ---
  ax = axes[1, 1]
  b_keys = list(res_table.index) if bar_keys is None else bar_keys
  x_pos = np.arange(len(b_keys))
  width = 0.27

  v_emp = [float(res_table.loc[k, '95% VaR (%)']) for k in b_keys]
  es_emp = [float(res_table.loc[k, '95% ES (%)']) for k in b_keys]
  es_nrm = [float(res_table.loc[k, 'Norm 95% ES (%)']) for k in b_keys]

  b1 = ax.bar(
      x_pos - width, v_emp, width, label='Realized 95% VaR', color='#2e86c1'
  )
  b2 = ax.bar(
      x_pos, es_emp, width, label='Realized 95% ES (CVaR)', color='#d95f02'
  )
  b3 = ax.bar(
      x_pos + width,
      es_nrm,
      width,
      label='Gaussian Normal 95% ES',
      color='#95a5a6',
  )

  for bars in (b1, b2, b3):
    for bar in bars:
      h = bar.get_height()
      ax.text(
          bar.get_x() + bar.get_width() / 2,
          h + 0.03,
          f'{h:.2f}%',
          ha='center',
          va='bottom',
          fontsize=7.5,
      )

  if isinstance(short_labels, dict):
    tick_labels = [short_labels.get(k, k) for k in b_keys]
  elif isinstance(short_labels, list):
    tick_labels = short_labels
  else:
    tick_labels = [k.replace(' (', '\n(') for k in b_keys]

  ax.set_xticks(x_pos)
  ax.set_xticklabels(tick_labels, fontsize=8.5)
  ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
  ax.set_ylim(0, max(es_emp) * 1.18)
  ax.set_title(
      'D. Daily Tail Risk: 95% VaR vs. Empirical & Gaussian 95% ES',
      fontsize=11.5,
      fontweight='bold',
  )
  ax.set_ylabel('Daily Loss (%)')
  ax.legend(loc='upper left', fontsize=8.5, frameon=True)
  ax.grid(True, axis='y', linestyle='--', alpha=0.35)
  sns.despine(ax=ax)

  fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
  plt.tight_layout(rect=[0, 0, 1, 0.97])

  if save_path is not None:
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
  if show:
    plt.show()
  return fig, axes
