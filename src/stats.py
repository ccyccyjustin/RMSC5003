"""Causal decomposition, cross-sectional correlation, and lead-lag analysis for G10 FX."""

import numpy as np
import pandas as pd
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import plot
import seaborn as sns
from statsmodels.stats.diagnostic import acorr_ljungbox


def compute_causal_seasonality(
    series: pd.Series,
    season_freq: str = 'month',
    lookback_yr: int = 5,
    min_prior_years: int = 2,
) -> tuple[pd.Series, pd.DataFrame]:
  """Zero-lookahead seasonality using ONLY completed prior calendar years (year < t.year)."""
  if season_freq == 'month':
    bucket = series.index.month
  elif season_freq == 'week':
    bucket = series.index.isocalendar().week.astype(int)
  elif season_freq == 'dayofweek':
    bucket = series.index.dayofweek
  else:
    raise ValueError("season_freq must be 'month', 'dayofweek', or 'week'")

  df_tmp = pd.DataFrame(
      {'val': series.values, 'year': series.index.year, 'bucket': bucket},
      index=series.index,
  )

  yb = (
      df_tmp.groupby(['year', 'bucket'])['val']
      .agg(['sum', 'count'])
      .unstack('bucket')
  )
  valid_years = yb['count'] > 0
  yb_sum = yb['sum'].where(valid_years)
  yb_cnt = yb['count'].where(valid_years)

  prior_sum = (
      yb_sum.rolling(lookback_yr, min_periods=min_prior_years).sum().shift(1)
  )
  prior_cnt = (
      yb_cnt.rolling(lookback_yr, min_periods=min_prior_years).sum().shift(1)
  )
  prior_bucket_mean = prior_sum / prior_cnt

  annual_offset = prior_bucket_mean.mean(axis=1)
  centered_table = prior_bucket_mean.sub(annual_offset, axis=0)

  lookup = centered_table.fillna(0.0).stack()
  lookup.index.names = ['year', 'bucket']
  mapped = df_tmp.set_index(['year', 'bucket']).index.map(lookup)
  daily_seasonal = pd.Series(
      mapped.values, index=series.index, dtype=float
  ).fillna(0.0)
  return daily_seasonal, centered_table


def decompose_indicator_causal(
    df: pd.DataFrame,
    trend_span: int = 65,
    season_freq: str = 'month',
    season_lookback_yr: int = 5,
    min_prior_years: int = 2,
    acf_lags: int = 22,
    lb_lags: tuple = (5, 22),
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
  """Zero-lookahead decomposition into Trend, Seasonality, and Residual."""
  trend_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
  seasonal_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
  resid_df = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
  diag_records = []
  season_ir_dict = {}

  for col in df.columns:
    y = df[col].astype(float)
    if y.notna().sum() < max(trend_span, 40):
      continue

    trend = y.ewm(
        span=trend_span, min_periods=max(5, trend_span // 4), adjust=False
    ).mean()
    detrended = y - trend

    seasonal, centered_table = compute_causal_seasonality(
        detrended,
        season_freq=season_freq,
        lookback_yr=season_lookback_yr,
        min_prior_years=min_prior_years,
    )
    resid = y - trend - seasonal

    trend_df[col] = trend
    seasonal_df[col] = seasonal
    resid_df[col] = resid

    # Mean / Std of seasonal coefficients per bucket across completed years
    b_mean = centered_table.mean(axis=0)
    b_std = seasonal.std()
    if b_std < 1e-7:
        b_std = np.nan
    season_ir_dict[col] = (b_mean / b_std).fillna(0.0)

    valid = pd.concat([y, trend, seasonal, resid], axis=1).dropna()
    valid.columns = ['y', 'T', 'S', 'E']
    var_e = valid['E'].var()
    var_te = (valid['T'] + valid['E']).var()
    var_se = (valid['S'] + valid['E']).var()

    trend_strength = max(0.0, 1.0 - var_e / var_te) if var_te > 0 else np.nan
    season_strength = max(0.0, 1.0 - var_e / var_se) if var_se > 0 else np.nan

    e_s = valid['E']
    acf_vals = [e_s.autocorr(lag=k) for k in range(1, acf_lags + 1)]

    diag_records.append({
        'Series': col,
        'Obs': len(valid),
        'trend_span': trend_span,
        'season_freq': season_freq,
        'Trend_Strength': round(trend_strength, 4),
        'Season_Strength': round(season_strength, 4),
        'ACF_Curve': acf_vals,
    })

  diagnostics = pd.DataFrame(diag_records).set_index('Series')
  active_cols = diagnostics.index.tolist()
  season_ir_df = (
      pd.DataFrame(season_ir_dict)[active_cols].T
      if active_cols
      else pd.DataFrame()
  )
  components = {
      'trend': trend_df,
      'seasonal': seasonal_df,
      'residual': resid_df,
      'season_ir': season_ir_df,
  }
  return components, diagnostics


def plot_indicator_decomp(
    components, diagnostics, ind_name=None, acf_lags=22, figsize=(20, 10)
):
  """Causal decomposition, seasonal consistency heatmap, and residual ACF diagnostics."""
  active_cols = diagnostics.index.tolist()
  trend_df = components['trend']
  seasonal_df = components['seasonal']
  resid_df = components['residual']

  trend_span = int(diagnostics['trend_span'].iloc[0])
  season_freq = str(diagnostics['season_freq'].iloc[0])

  if season_freq == 'month':
    bucket_labels = {
        1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
        7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec',
    }
  elif season_freq == 'dayofweek':
    bucket_labels = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri'}
  elif season_freq == 'week':
    bucket_labels = {w: f'W{w}' for w in range(1, 54)}
  else:
    bucket_labels = {}

  fig = plt.figure(figsize=figsize)
  gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.28, wspace=0.22)

  ax_trend = fig.add_subplot(gs[0, 0])
  ax_season = fig.add_subplot(gs[0, 1])
  ax_resid = fig.add_subplot(gs[0, 2])
  ax_heat = fig.add_subplot(gs[1, :2])
  ax_acf = fig.add_subplot(gs[1, 2])

  prefix = f'{ind_name}: ' if ind_name else ''
  fig.suptitle(
      f'{prefix}Causal Decomposition & Residual Diagnostics'
      f' (EWMA={trend_span}d, Seasonality={season_freq})',
      fontsize=13,
      fontweight='bold',
      y=0.97,
  )

  palette = sns.color_palette('tab10', n_colors=len(active_cols))
  color_map = dict(zip(active_cols, palette))

  # --- ROW 1, COL 0: Causal Trend + Annotated Trend Strength ---
  for col in active_cols:
    t_str = diagnostics.loc[col, 'Trend_Strength'] * 100.0
    ax_trend.plot(
        trend_df.index,
        trend_df[col],
        linewidth=1.1,
        alpha=0.9,
        color=color_map[col],
        label=f'{col} ({t_str:.1f}%)',
    )
  mean_t_str = diagnostics['Trend_Strength'].mean() * 100.0
  ax_trend.set_title(
      f'Causal Trend (Mean Strength: {mean_t_str:.1f}%)',
      fontweight='bold',
  )
  ax_trend.set_xlabel('')
  ax_trend.legend(
      title='Asset (Trend Strength)',
      title_fontsize=7.5,
      ncol=3,
      fontsize=7.5,
      loc='upper left',
      frameon=True,
      framealpha=0.88,
  )
  ax_trend.grid(True, alpha=0.3)

  # --- ROW 1, COL 1: Causal Seasonality + Annotated Seasonality Strength ---
  for col in active_cols:
    s_str = diagnostics.loc[col, 'Season_Strength'] * 100.0
    ax_season.plot(
        seasonal_df.index,
        seasonal_df[col],
        linewidth=1.0,
        alpha=0.9,
        color=color_map[col],
        label=f'{col} ({s_str:.1f}%)',
    )
  ax_season.axhline(0, color='black', linestyle='--', linewidth=0.7)
  mean_s_str = diagnostics['Season_Strength'].mean() * 100.0
  ax_season.set_title(
      f'Causal Seasonality ({season_freq} | Mean Strength: {mean_s_str:.1f}%)',
      fontweight='bold',
  )
  ax_season.set_xlabel('')
  ax_season.legend(
      title='Asset (Season Strength)',
      title_fontsize=7.5,
      ncol=3,
      fontsize=7.5,
      loc='upper right',
      frameon=True,
      framealpha=0.88,
  )
  ax_season.grid(True, alpha=0.3)

  # --- ROW 1, COL 2: Causal Residual ---
  for col in active_cols:
    ax_resid.plot(
        resid_df.index,
        resid_df[col],
        linewidth=0.8,
        alpha=0.85,
        color=color_map[col],
        label=col,
    )
  ax_resid.axhline(0, color='black', linestyle='--', linewidth=0.7)
  ax_resid.set_title('Causal Residual (Innovations)', fontweight='bold')
  ax_resid.set_xlabel('')
  ax_resid.grid(True, alpha=0.3)

  # --- ROW 2, COL 0..1 (SPANNED): Seasonal Coefficient Mean / Std Heatmap ---
  heat_df = components['season_ir'].loc[active_cols].copy()


  heat_df.columns = [bucket_labels.get(b, str(b)) for b in heat_df.columns]
  vmax = max(1.0, float(np.nanmax(np.abs(heat_df.values))))
  show_annot = len(heat_df.columns) <= 15

  plot.heatmap(
      heat_df,
      annot=show_annot,
      fmt='.2f',
      center=0,
      vmin=-vmax,
      vmax=vmax,
      cbar=True,
      cbar_kws={'shrink': 0.85, 'label': 'Mean / Std'},
      ax=ax_heat,
      linewidths=0.5,
      annot_kws={'size': 8.5},
  )
  ax_heat.set_title(
      f'Seasonal Coefficient Mean / Std ({season_freq.capitalize()} Buckets)',
      fontweight='bold',
  )
  ax_heat.set_xlabel(f'Seasonality ({season_freq.capitalize()})')
  ax_heat.set_ylabel('FX')
  ax_heat.tick_params(axis='x', rotation=0, labelsize=9)
  ax_heat.tick_params(axis='y', rotation=0, labelsize=9)

  # --- ROW 2, COL 2: Residual ACF Curves ---
  for col in active_cols:
    curve = diagnostics.loc[col, 'ACF_Curve'][:acf_lags]
    lags_arr = np.arange(1, len(curve) + 1)
    ax_acf.plot(
        lags_arr,
        curve,
        marker='o',
        markersize=3,
        linewidth=1.3,
        color=color_map[col],
        label=col,
    )
  med_obs = diagnostics['Obs'].median()
  conf_bound = 1.96 / np.sqrt(med_obs)
  lags_full = np.arange(1, acf_lags + 1)
  ax_acf.axhline(0, color='black', linestyle='-', linewidth=0.8)
  ax_acf.axhline(
      conf_bound,
      color='gray',
      linestyle='--',
      linewidth=0.9,
      label='95% WN Band',
  )
  ax_acf.axhline(-conf_bound, color='gray', linestyle='--', linewidth=0.9)
  ax_acf.fill_between(
      lags_full, -conf_bound, conf_bound, color='gray', alpha=0.12
  )
  ax_acf.set_title(
      f'Residual ACF Curves (Lags 1–{acf_lags}d)', fontweight='bold'
  )
  ax_acf.set_xlabel('Lag (Trading Days)')
  ax_acf.set_ylabel('Autocorrelation')
  ax_acf.set_ylim(-0.2, 1.05)
  ax_acf.legend(ncol=3, fontsize=7.5, loc='upper right', frameon=True)
  ax_acf.grid(True, alpha=0.3)

  plt.show()
  return


def cross_sectional_indicator_correlation(
    indicators_dict: dict[str, pd.DataFrame],
    currencies: list[str],
    use_causal_resid: bool = True,
    trend_span: int = 65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Computes cross-currency dispersion and pooled cross-indicator correlations."""
  processed_inds = {}
  cross_ccy_summary = []

  for ind_name, df in indicators_dict.items():
    cols = [c for c in currencies if c in df.columns]
    sub = df[cols].copy()
    if use_causal_resid:
      comp, _ = decompose_indicator_causal(sub, trend_span=trend_span)
      sub = comp['residual']

    z = (sub - sub.rolling(65, min_periods=22).mean()) / sub.rolling(
        260, min_periods=65
    ).std()
    processed_inds[ind_name] = z

    ccy_corr = z.corr()
    upper_vals = ccy_corr.values[np.triu_indices_from(ccy_corr.values, k=1)]
    upper_vals = upper_vals[~np.isnan(upper_vals)]
    cross_ccy_summary.append({
        'Indicator': ind_name,
        'Active_CCYs': len(cols),
        'Mean_CrossCCY_Corr': (
            round(float(np.mean(upper_vals)), 4) if len(upper_vals) else np.nan
        ),
        'Min_CrossCCY_Corr': (
            round(float(np.min(upper_vals)), 4) if len(upper_vals) else np.nan
        ),
        'Max_CrossCCY_Corr': (
            round(float(np.max(upper_vals)), 4) if len(upper_vals) else np.nan
        ),
    })

  panel_df = pd.DataFrame(
      {ind_name: z_df.stack(dropna=False) for ind_name, z_df in processed_inds.items()}
  )
  return pd.DataFrame(cross_ccy_summary).set_index('Indicator'), panel_df.corr()


def lead_lag_fx_correlation(
    indicator_df: pd.DataFrame,
    fx_ret_fcy: pd.DataFrame,
    lags: tuple = (-10, -5, -2, -1, 0, 1, 2, 5, 10, 21),
    horizon: int = 5,
) -> pd.DataFrame:
  """Computes Corr(X_{i, t - lag}, R_{i, t-horizon -> t}) across currencies."""
  fwd_ret = fx_ret_fcy.rolling(horizon).sum()
  common_cols = [c for c in indicator_df.columns if c in fwd_ret.columns]
  results = {}

  for lag in lags:
    lag_corrs = {}
    for ccy in common_cols:
      x_shifted = indicator_df[ccy].shift(lag)
      joint = pd.concat([x_shifted, fwd_ret[ccy]], axis=1).dropna()
      lag_corrs[ccy] = (
          joint.iloc[:, 0].corr(joint.iloc[:, 1]) if len(joint) > 100 else np.nan
      )
    results[f'Lag_{lag:+d}d'] = lag_corrs

  res_df = pd.DataFrame(results)
  res_df.loc['G10_Mean'] = res_df.mean()
  res_df.loc['G10_tStat'] = res_df.drop('G10_Mean').mean() / (
      res_df.drop('G10_Mean').std()
      / np.sqrt(res_df.drop('G10_Mean').notna().sum())
  )
  return res_df.round(4)