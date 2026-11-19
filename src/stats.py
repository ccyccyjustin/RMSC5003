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

  annual_offset = prior_bucket_mean.mean(axis=1) # The mean across buckets in one calendar year
  centered_table = prior_bucket_mean.sub(annual_offset, axis=0)

  lookup = centered_table.stack()
  lookup.index.names = ['year', 'bucket']
  mapped = df_tmp.set_index(['year', 'bucket']).index.map(lookup)
  daily_seasonal = pd.Series(
      mapped.values, index=series.index, dtype=float
  )
  return daily_seasonal, centered_table


def decompose_indicator_causal(
    df: pd.DataFrame,
    trend_span: int = 65,
    season_freq: str = 'month',
    season_lookback_yr: int = 5,
    min_prior_years: int = 2,
    acf_lags: int = 22,
    lb_lags: tuple = (5, 22),
    ffill_limit: int = 5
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

    has_data = y.ffill(limit=ffill_limit).notna()
    trend = y.ewm(
        span=trend_span, min_periods=max(5, trend_span // 4), adjust=False
    ).mean()
    trend = trend.where(has_data)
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
    components: dict[str, pd.DataFrame],
    diagnostics: pd.DataFrame,
    ind_name: str | None = None,
    acf_lags: int = 22,
    figsize: tuple[float, float] = (20, 10),
) -> None:
    """Plots a 2x3 dashboard of causal components, seasonal consistency heatmap, and residual ACFs."""
    active_cols = diagnostics.index.tolist()
    trend_df = components['trend']
    seasonal_df = components['seasonal']
    resid_df = components['residual']

    trend_span = int(diagnostics['trend_span'].iloc[0])
    season_freq = str(diagnostics['season_freq'].iloc[0])
    bucket_labels = plot._BUCKET_LABELS.get(season_freq, {})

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

    color_map = dict(zip(active_cols, sns.color_palette('tab10', n_colors=len(active_cols))))

    # Row 1, Col 0: Causal Trend + Trend Strength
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
    ax_trend.set_title(f'Causal Trend (Mean Strength: {mean_t_str:.1f}%)', fontweight='bold')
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

    # Row 1, Col 1: Causal Seasonality + Seasonality Strength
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

    # Row 1, Col 2: Causal Residual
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

    # Row 2, Col 0..1: Seasonal Coefficient Consistency Heatmap
    heat_df = components['season_ir'].loc[active_cols].copy()
    heat_df.columns = [bucket_labels.get(b, str(b)) for b in heat_df.columns]
    vmax = max(1.0, float(np.nanmax(np.abs(heat_df.values))))

    plot.heatmap(
        heat_df,
        annot=len(heat_df.columns) <= 15,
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

    # Row 2, Col 2: Residual ACF Curves
    for col in active_cols:
        curve = diagnostics.loc[col, 'ACF_Curve'][:acf_lags]
        ax_acf.plot(
            np.arange(1, len(curve) + 1),
            curve,
            marker='o',
            markersize=3,
            linewidth=1.3,
            color=color_map[col],
            label=col,
        )
    conf_bound = 1.96 / np.sqrt(diagnostics['Obs'].median())
    lags_full = np.arange(1, acf_lags + 1)
    ax_acf.axhline(0, color='black', linestyle='-', linewidth=0.8)
    ax_acf.axhline(conf_bound, color='gray', linestyle='--', linewidth=0.9, label='95% WN Band')
    ax_acf.axhline(-conf_bound, color='gray', linestyle='--', linewidth=0.9)
    ax_acf.fill_between(lags_full, -conf_bound, conf_bound, color='gray', alpha=0.12)
    ax_acf.set_title(f'Residual ACF Curves (Lags 1–{acf_lags}d)', fontweight='bold')
    ax_acf.set_xlabel('Lag (Trading Days)')
    ax_acf.set_ylabel('Autocorrelation')
    ax_acf.set_ylim(-0.2, 1.05)
    ax_acf.legend(ncol=3, fontsize=7.5, loc='upper right', frameon=True)
    ax_acf.grid(True, alpha=0.3)

    plt.show()


import pandas as pd
from scipy import stats


def get_ewm_weights(
    span: int,
    backward: bool = True,
) -> np.ndarray:
  """Computes exponentially weighted moving average (EWM) weights over `horizon` steps.

  Parameters
  ----------
  horizon : int
      Number of forward steps H (k = 0, 1, ..., H - 1).
  reverse : bool
      If False (default), weights decay forward from t: w_k = (1 - alpha)^k.
      If True, weights grow toward t + H - 1: w_k = (1 - alpha)^(H - 1 - k).
  """
  if span < 1:
    raise ValueError('span must be >= 1')

  alpha = 2.0 / (span + 1.0)
  exponents = np.arange(span)
  if backward:
      exponents = exponents[::-1]
  w = (1.0 - alpha) ** exponents
  w = w / w.sum()
  return w


def _to_2d_dataframe(
    arr: pd.DataFrame | pd.Series | np.ndarray, default_prefix: str = 'col'
) -> pd.DataFrame:
  """Normalizes a Series, DataFrame, or 1D/2D ndarray into a 2D DataFrame."""
  if isinstance(arr, pd.DataFrame):
    return arr.copy()
  if isinstance(arr, pd.Series):
    col_name = arr.name if arr.name is not None else f'{default_prefix}_0'
    return arr.to_frame(name=col_name)
  if isinstance(arr, np.ndarray):
    if arr.ndim == 1:
      return pd.DataFrame(arr, columns=[f'{default_prefix}_0'])
    if arr.ndim == 2:
      cols = [f'{default_prefix}_{i}' for i in range(arr.shape[1])]
      return pd.DataFrame(arr, columns=cols)
    raise ValueError(f'Expected 1D or 2D array, got {arr.ndim}D')
  raise TypeError(f'Unsupported input type: {type(arr)}')


def _hac_stats_1d(
    xv: np.ndarray,
    yv: np.ndarray,
    horizon: int,
    h_eff: float,
    corr_method: str = 'pearson',
) -> tuple[float, int, float, float, float]:
  """Computes correlation, N_obs, N_eff, Hansen-Hodrick HAC t-stat, and p-value for 1D arrays."""
  n = len(xv)
  n_eff = n / h_eff
  if corr_method == 'spearman':
    xr = stats.rankdata(xv)
    yr = stats.rankdata(yv)
    xz = (xr - xr.mean()) / xr.std(ddof=1)
    yz = (yr - yr.mean()) / yr.std(ddof=1)
  else:
    xz = (xv - xv.mean()) / xv.std(ddof=1)
    yz = (yv - yv.mean()) / yv.std(ddof=1)

  r_hat = float(np.mean(xz * yz))
  g = xz * (yz - r_hat * xz)
  lrv = float(np.mean(g**2))
  for lag in range(1, horizon):
    if lag < n:
      gamma_l = float(np.mean(g[lag:] * g[:-lag]))
      lrv += 2.0 * gamma_l

  se_hac = np.sqrt(max(lrv, 1e-12) / n)
  t_hac = r_hat / se_hac
  p_hac = 2.0 * (1.0 - stats.t.cdf(abs(t_hac), df=max(n_eff - 2, 1)))
  return r_hat, n, n_eff, float(t_hac), float(p_hac)


def _effective_x_columns(
    x_panel: pd.DataFrame, corr_method: str = 'pearson'
) -> float:
  """Computes effective number of independent columns M_eff(X) in [1, M] from R_X.

  Uses the spectral participation ratio: M_eff(X) = M^2 / sum_{i,j} R_X[i, j]^2.
  """
  valid_cols = [c for c in x_panel.columns if x_panel[c].notna().sum() > 2]
  m = len(valid_cols)
  if m <= 1:
    return float(max(m, 1))
  r_x = x_panel[valid_cols].corr(method=corr_method).fillna(0.0).values
  np.fill_diagonal(r_x, 1.0)
  m_eff = float((m**2) / np.sum(r_x**2))
  return float(np.clip(m_eff, 1.0, float(m)))


def _panel_driscoll_kraay_stats(
    x_panel: pd.DataFrame,
    y_panel: pd.DataFrame,
    horizon: int,
    h_eff: float,
    corr_method: str = 'pearson',
) -> tuple[float, int, float, float, float]:
  """Computes pooled correlation, X-correlation-adjusted N_eff, and Driscoll-Kraay HAC stats."""
  xy = pd.concat(
      {'X': x_panel.stack(), 'Y': y_panel.stack()}, axis=1
  ).dropna()
  n_stack = len(xy)
  if n_stack < 10:
    return np.nan, n_stack, np.nan, np.nan, np.nan

  if corr_method == 'spearman':
    xr = stats.rankdata(xy['X'].values)
    yr = stats.rankdata(xy['Y'].values)
    xz = (xr - xr.mean()) / xr.std(ddof=1)
    yz = (yr - yr.mean()) / yr.std(ddof=1)
  else:
    xv = xy['X'].values
    yv = xy['Y'].values
    xz = (xv - xv.mean()) / xv.std(ddof=1)
    yz = (yv - yv.mean()) / yv.std(ddof=1)

  r_all = float(np.mean(xz * yz))
  g_series = pd.Series(xz * (yz - r_all * xz), index=xy.index)
  g_t = g_series.groupby(level=0).sum().sort_index().values
  t_unique = len(g_t)

  # 1. Cross-sectional effective independent columns from X's correlation matrix R_X
  x_active = x_panel.where(y_panel.notna())
  m_eff_x = _effective_x_columns(x_active, corr_method=corr_method)
  m_actual = max(n_stack / max(t_unique, 1), 1.0)
  m_eff_scaled = float(
      np.clip(
          m_eff_x * (m_actual / max(x_active.shape[1], 1)), 1.0, m_actual
      )
  )

  # 2. Temporal overlap & persistence variance inflation from score LRV
  gamma_0_sum = float(np.sum(g_t**2))
  lrv_sum = gamma_0_sum
  for lag in range(1, horizon):
    if lag < t_unique:
      lrv_sum += 2.0 * float(np.sum(g_t[lag:] * g_t[:-lag]))
  lrv_sum_eff = max(lrv_sum, gamma_0_sum)

  temp_inflation = float(
      np.clip(lrv_sum_eff / max(gamma_0_sum, 1e-12), 1.0, h_eff)
  )
  n_eff = (t_unique / temp_inflation) * m_eff_scaled

  # 3. Driscoll-Kraay HAC t-stat & Student-t p-value
  se_dk = np.sqrt(lrv_sum_eff) / n_stack
  t_dk = r_all / se_dk
  p_dk = 2.0 * (1.0 - stats.t.cdf(abs(t_dk), df=max(n_eff - 2, 1)))
  return r_all, n_stack, float(n_eff), float(t_dk), float(p_dk)

def ts_forward_corr(
    x: pd.DataFrame | pd.Series | np.ndarray,
    y: pd.DataFrame | pd.Series | np.ndarray,
    horizon: int = 10,
    weights: str | np.ndarray | list | None = 'ewm',
    lag_grids: list | tuple | np.ndarray | range | int | None = None,
    corr_method: str = 'pearson',
    min_obs: int = 50,
) -> pd.DataFrame:
  """Phase-invariant forward correlation between x_{t-lag} and weighted y_{t:t+horizon-1}.

  Supports pd.DataFrame, pd.Series, and 1D/2D np.ndarray inputs, optional `lag_grids`
  sweep, and pooled (`ALL`) panel correlation with Driscoll-Kraay HAC inference when
  x and y are multi-column DataFrames.
  """
  if weights is None:
    w = np.ones(horizon, dtype=float) / horizon
  elif isinstance(weights, str) and weights.lower() == 'ewm':
    w = get_ewm_weights(span=horizon, backward=False)
  else:
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != horizon:
      raise ValueError(
          f"weights must be 'ewm', None, or 1D array of length {horizon}"
      )

  w_norm = w / w.sum()
  h_eff = 1.0 / float(np.sum(w_norm**2))

  is_both_df = isinstance(x, pd.DataFrame) and isinstance(y, pd.DataFrame)
  x_df = _to_2d_dataframe(x, default_prefix='x')
  y_df = _to_2d_dataframe(y, default_prefix='y')

  if x_df.shape[1] == 1 and y_df.shape[1] >= 1:
    x_single = x_df.iloc[:, 0]
    col_names = list(y_df.columns)
    pairs = [(col, x_single, y_df[col]) for col in col_names]
  elif is_both_df:
    col_names = [c for c in y_df.columns if c in x_df.columns]
    if not col_names:
      raise ValueError(
          'No overlapping column names found between DataFrames x and y.'
      )
    pairs = [(col, x_df[col], y_df[col]) for col in col_names]
  else:
    if x_df.shape[1] != y_df.shape[1]:
      raise ValueError(
          f'Column count mismatch: x has {x_df.shape[1]} cols, y has'
          f' {y_df.shape[1]} cols.'
      )
    col_names = list(y_df.columns)
    pairs = [
        (col_names[i], x_df.iloc[:, i], y_df.iloc[:, i])
        for i in range(y_df.shape[1])
    ]

  y_fwd_dict = {}
  x_aligned_dict = {}
  for name, x_s, y_s in pairs:
    if not x_s.index.equals(y_s.index):
      aligned = pd.concat([x_s.rename('x'), y_s.rename('y')], axis=1)
      x_s = aligned['x']
      y_s = aligned['y']
    x_aligned_dict[name] = x_s
    y_fwd_dict[name] = sum(w_norm[k] * y_s.shift(-k) for k in range(horizon))

  y_fwd_panel = pd.DataFrame(y_fwd_dict)

  single_lag_mode = lag_grids is None
  if lag_grids is None:
    lags = [0]
  elif isinstance(lag_grids, tuple):
    assert len(lag_grids) == 2
    lags = range(lag_grids[0], lag_grids[1])
  else:
    lags = lag_grids
  if not isinstance(lags, list):
    lags = [int(l) for l in lags]

  lag_results = {}
  for lag in lags:
    records = []
    x_shift_dict = {}
    for name in col_names:
      x_lag = x_aligned_dict[name].shift(lag)
      x_shift_dict[name] = x_lag
      y_fwd = y_fwd_dict[name]

      joint = pd.DataFrame({'x': x_lag, 'y_fwd': y_fwd}).dropna()
      n = len(joint)
      if n < max(min_obs, horizon * 2):
        records.append({'Series': name, 'N_obs': int(n)})
        continue

      r_hat, n_obs, n_eff, t_hac, p_hac = _hac_stats_1d(
          joint['x'].values,
          joint['y_fwd'].values,
          horizon=horizon,
          h_eff=h_eff,
          corr_method=corr_method,
      )
      records.append({
          'Series': name,
          'corr': round(r_hat, 4),
          'N_obs': int(n_obs),
          'N_eff': round(n_eff, 1),
          't_stat': round(t_hac, 3),
          'p_val': round(p_hac, 4),
      })

    res_df = pd.DataFrame(records).set_index('Series')

    if len(res_df) > 1 and 'corr' in res_df.columns:
      valid_r = res_df['corr'].dropna()
      if len(valid_r) > 1:
        mean_row = res_df.mean(numeric_only=True).round(4)
        mean_row['N_obs'] = int(res_df['N_obs'].mean())
        res_df.loc['MEAN'] = mean_row

    # Pooled ('ALL') stacked correlation when both x and y are multi-column DataFrames
    if is_both_df and len(col_names) > 1:
      x_shift_panel = pd.DataFrame(x_shift_dict)
      r_all, n_stack, n_eff_all, t_dk, p_dk = _panel_driscoll_kraay_stats(
          x_shift_panel[col_names],
          y_fwd_panel[col_names],
          horizon=horizon,
          h_eff=h_eff,
          corr_method=corr_method,
      )
      if not np.isnan(r_all):
        res_df.loc['ALL'] = {
            'corr': round(r_all, 4),
            'N_obs': int(n_stack),
            'N_eff': round(n_eff_all, 1),
            't_stat': round(t_dk, 3),
            'p_val': round(p_dk, 4),
        }

    lag_results[lag] = res_df

  if single_lag_mode:
    return lag_results[0]
  return pd.concat(lag_results, names=['Lag', 'Series'])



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


def cross_correlation(df, ind_name='', n_year=None, min_count_pct=0.25, **kwargs):
    df = df.dropna(how='all')
    df_mean = df.rolling(520, min_periods=260).mean()
    df_vol = df.rolling(520, min_periods=260).std()
    df_norm = (df - df_mean) / df_vol

    dist_mat_full_sample = 1 - df_norm.corr().abs()

    if n_year is not None:
        df_dict = {f'{k}-{k + n_year - 1}': v for k, v in df_norm.groupby(df_norm.index.year // n_year * n_year)}
    else:
        df_dict = {'Full Sample': df_norm}

    for k, v in df_dict.items():
        good_cols = v.notna().mean() > min_count_pct
        v_good = v.loc[:, good_cols]
        sample_size = len(v_good)
        corr = v_good.corr()
        plot.corr_map(corr, dist_mat=dist_mat_full_sample.loc[good_cols, good_cols],
                      title=f'Correlation of {ind_name} ({k}), obs={sample_size}', center=0,
                      **kwargs)


def plot_lead_lag_corr(
    ll_corr_df: pd.DataFrame,
    title: str = 'Lead-Lag Forward Correlation',
    alpha: float = 0.05,
    figsize: tuple[float, float] = (16, 6),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plots cross-sectional boxplots aligned with pooled panel correlation across lags."""
    corr_by_sec = (
        ll_corr_df['corr']
        .drop(index=['CrossSec_Mean', 'MEAN', 'ALL'], level='Series', errors='ignore')
        .unstack('Lag')
    )
    lags = corr_by_sec.columns
    positions = np.arange(1, len(lags) + 1)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)

    corr_by_sec.boxplot(ax=ax, positions=positions, widths=0.5, grid=True)

    if 'ALL' in ll_corr_df.index.get_level_values('Series'):
        corr_panel = ll_corr_df['corr'].xs('ALL', level='Series').reindex(lags)
        pval_panel = ll_corr_df['p_val'].xs('ALL', level='Series').reindex(lags)

        ax.plot(
            positions,
            corr_panel.values,
            color='#d62728',
            marker='o',
            markersize=6,
            linewidth=2.0,
            label=f'Panel Corr (ALL, p < {alpha:g})',
            zorder=5,
        )
        insig = pval_panel.values >= alpha
        if insig.any():
            ax.scatter(
                positions[insig],
                corr_panel.values[insig],
                facecolors='white',
                edgecolors='#d62728',
                s=45,
                linewidth=1.5,
                zorder=6,
                label=f'p >= {alpha:g}',
            )
        ax.legend(loc='upper right', frameon=True)

    ax.set_xticks(positions)
    ax.set_xticklabels([int(lag) if float(lag).is_integer() else lag for lag in lags])
    ax.axhline(0, color='black', linestyle='--', linewidth=1.0)
    ax.set_xlabel('Lag (Trading Days)')
    ax.set_ylabel('Forward Correlation')
    ax.set_title(title, fontweight='bold')

    if standalone:
        plt.tight_layout()
        plt.show()
    return ax


if __name__ == '__main__':
    def shift(arr, num, fill_value=0):
        if num > 0:
            return np.concatenate((np.full(num, fill_value), arr[:-num]))
        elif num == 0:
            return arr
        else:
            return np.concatenate((arr[-num:], np.full(-num, fill_value)))

    rho = 0.05
    x = np.random.normal(size=30000)
    z = np.random.normal(size=30000)
    y = shift(x, 1, fill_value=0) * rho + np.sqrt(1 - rho ** 2) * z

    hi = pd.DataFrame({'x': x, 'y': y})
    # hi['x'].shift(1).corr(hi['y']) # match np.corrcoef(shift(x, 1), y)

    fwd_win = 10
    # r1 = ts_forward_corr(hi['x'].shift(1), hi['y'], horizon=fwd_win)

    weights = 'ewm' #'ewm'
    shift_corrs = ts_forward_corr(x, y, weights=weights, horizon=fwd_win, lag_grids=(-10, 10))
    print(shift_corrs)
