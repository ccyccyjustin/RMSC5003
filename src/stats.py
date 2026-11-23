"""Causal decomposition, cross-sectional correlation, and lead-lag analysis for G10 FX."""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plot
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.weightstats import DescrStatsW
from statsmodels.tsa.stattools import acf
from scipy.stats.mstats import winsorize


def compute_causal_seasonality(
    series: pd.Series,
    season_freq: str = 'month',
    lookback_yr: int = 5,
    min_prior_years: int = 2,
) -> tuple[pd.Series, pd.DataFrame]:
  """Zero-lookahead seasonality using ONLY completed prior calendar years (year < t.year).

  Note: Kept strictly causal rather than using statsmodels STL/seasonal_decompose,
  which rely on two-sided filters that would introduce lookahead bias.
  """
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

  lookup = centered_table.stack()
  lookup.index.names = ['year', 'bucket']
  mapped = df_tmp.set_index(['year', 'bucket']).index.map(lookup)
  daily_seasonal = pd.Series(mapped.values, index=series.index, dtype=float)
  return daily_seasonal, centered_table


def decompose_indicator_causal(
    df: pd.DataFrame,
    trend_span: int = 65,
    season_freq: str = 'month',
    season_lookback_yr: int = 5,
    min_prior_years: int = 2,
    acf_lags: int = 22,
    lb_lags: tuple = (5, 22),
    ffill_limit: int = 5,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
  """Zero-lookahead decomposition into Trend, Seasonality, and Residual.

  Reuses statsmodels `acf` (FFT-accelerated) and `acorr_ljungbox` for residual
  autocorrelation diagnostics.
  """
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

    e_s = valid['E'].values
    max_acf = min(acf_lags, len(e_s) - 1)
    acf_vals = acf(e_s, nlags=max_acf, fft=True)[1:].tolist() if max_acf >= 1 else []

    rec = {
        'Series': col,
        'Obs': len(valid),
        'trend_span': trend_span,
        'season_freq': season_freq,
        'Trend_Strength': round(trend_strength, 4),
        'Season_Strength': round(season_strength, 4),
        'ACF_Curve': acf_vals,
    }

    valid_lb_lags = [int(k) for k in lb_lags if k < len(e_s)]
    if valid_lb_lags:
      lb_df = acorr_ljungbox(e_s, lags=valid_lb_lags, return_df=True)
      for k in valid_lb_lags:
        rec[f'LB_p_{k}d'] = round(float(lb_df.loc[k, 'lb_pvalue']), 4)

    diag_records.append(rec)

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


def get_ewm_weights(
    span: int,
    backward: bool = True,
) -> np.ndarray:
  """Computes exponentially weighted moving average (EWM) weights over `span` steps."""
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


def _resolve_hac_lags(t_len: int, horizon: int, maxlags: int | None, kernel: str) -> int:
  """Selects HAC lag length: Newey-West plug-in floor combined with overlapping horizon."""
  if maxlags is not None:
    return max(0, min(int(maxlags), t_len - 1))
  nw_auto = int(np.floor(4.0 * (max(t_len, 1) / 100.0) ** (2.0 / 9.0)))
  if kernel == 'uniform':
    # Pure Hansen-Hodrick truncation at H - 1 (or NW floor if horizon == 1)
    nlags = max(horizon - 1, nw_auto if horizon <= 1 else 0)
  else:
    # Bartlett kernel: at least max(ceil(1.5*(H-1)), NW rule-of-thumb) so overlap lags aren't over-damped
    nlags = max(int(np.ceil(1.5 * max(horizon - 1, 0))), nw_auto)
  return max(0, min(nlags, t_len - 1))


def _parse_panel_data(x_panel, y_panel, panel):
    y_df = _to_2d_dataframe(y_panel, default_prefix='Y')
    if isinstance(x_panel, dict):
        x_dict = {k: _to_2d_dataframe(v, default_prefix=k) for k, v in x_panel.items()}
    else:
        x_dict = {'X': _to_2d_dataframe(x_panel, default_prefix='X')}
    x_names = list(x_dict.keys())

    if not panel:
        cols_dict = {'Y': y_df.iloc[:, 0], **{k: df_x.iloc[:, 0] for k, df_x in x_dict.items()}}
        df_joint = pd.DataFrame(cols_dict).dropna().sort_index()
        n_obs = len(df_joint)
        t_unique = n_obs
        time_codes = np.arange(n_obs, dtype=int)
        entity_codes = np.zeros(n_obs, dtype=int)
        y_arr = df_joint['Y'].to_numpy(dtype=float, copy=True)
        X_arr = df_joint[x_names].to_numpy(dtype=float, copy=True)
    else:
        common_idx = y_df.index
        common_cols = list(y_df.columns)
        for df_x in x_dict.values():
            common_idx = common_idx.intersection(df_x.index)
            common_cols = [c for c in common_cols if c in df_x.columns]
        common_idx = common_idx.sort_values()

        Y_mat = y_df.reindex(index=common_idx, columns=common_cols).to_numpy(dtype=float)
        X_mats = [
            df_x.reindex(index=common_idx, columns=common_cols).to_numpy(dtype=float)
            for df_x in x_dict.values()
        ]
        valid = np.isfinite(Y_mat)
        for xm in X_mats:
            valid &= np.isfinite(xm)

        t_idx, entity_codes = np.nonzero(valid)
        _, time_codes = np.unique(t_idx, return_inverse=True)
        t_unique = int(time_codes.max() + 1) if len(time_codes) else 0
        y_arr = Y_mat[valid]
        X_arr = np.column_stack([xm[valid] for xm in X_mats]) if len(t_idx) else np.empty((0, len(x_names)))
        n_obs = len(y_arr)
    return X_arr, y_arr, n_obs, t_unique, time_codes, entity_codes, x_names

def _pct_rank(x):
    r = stats.rankdata(x)
    r_norm = (r - np.min(r)) / (np.max(r) - np.min(r)) * 2
    r_norm = r_norm - np.mean(r_norm)
    return r_norm


def _standardize_data(X_arr, y_arr, add_const, entity_codes, norm_by_asset, rank, q_clip=0.01):
    y_arr = np.asarray(y_arr, dtype=float).copy()
    X_arr = np.asarray(X_arr, dtype=float).copy()

    def _zscore_group(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
        s = pd.Series(v)
        mu = s.groupby(groups).transform('mean').to_numpy()
        sd = s.groupby(groups).transform('std').to_numpy()
        sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, np.nan)
        return (v - mu) / sd

    # 1. Rank or winsorize BEFORE final z-scoring so post-transform mean=0, std=1 holds
    if rank:
        if norm_by_asset:
            y_arr = pd.Series(y_arr).groupby(entity_codes).rank().to_numpy(dtype=float)
            for j in range(X_arr.shape[1]):
                X_arr[:, j] = pd.Series(X_arr[:, j]).groupby(entity_codes).rank().to_numpy(dtype=float)
        else:
            y_arr = stats.rankdata(y_arr)
            for j in range(X_arr.shape[1]):
                X_arr[:, j] = stats.rankdata(X_arr[:, j])
    else:
        y_arr = np.asarray(winsorize(y_arr, limits=[q_clip, q_clip], nan_policy='omit'), dtype=float)
        for j in range(X_arr.shape[1]):
            X_arr[:, j] = np.asarray(
                winsorize(X_arr[:, j], limits=[q_clip, q_clip], nan_policy='omit'), dtype=float
            )

    # 2. Standardize per entity (removes entity FE + unit scale) or pooled (so OLS slope == corr)
    if norm_by_asset:
        y_arr = _zscore_group(y_arr, entity_codes)
        for j in range(X_arr.shape[1]):
            X_arr[:, j] = _zscore_group(X_arr[:, j], entity_codes)
        add_const = False
    else:
        y_sd = y_arr.std(ddof=1)
        y_arr = (y_arr - y_arr.mean()) / (y_sd if y_sd > 1e-12 else np.nan)
        for j in range(X_arr.shape[1]):
            x_sd = X_arr[:, j].std(ddof=1)
            X_arr[:, j] = (X_arr[:, j] - X_arr[:, j].mean()) / (x_sd if x_sd > 1e-12 else np.nan)
        add_const = True

    return X_arr, y_arr, add_const


def panel_ols_driscoll_kraay(
    y_panel: pd.DataFrame | pd.Series,
    x_panel: pd.DataFrame | pd.Series | dict[str, pd.DataFrame | pd.Series],
    panel: bool = True,
    horizon: int = 1,
    maxlags: int | None = None,
    kernel: str = 'bartlett',
    add_const: bool = True,
    norm_by_asset: bool = True,
    rank: bool = False,
    use_correction: str | bool | None = None,
) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:
  """Fits 1D time-series or pooled/FE panel OLS with statsmodels Driscoll-Kraay SEs."""
  X_arr, y_arr, n_obs, t_unique, time_codes, entity_codes, x_names = _parse_panel_data(x_panel, y_panel, panel)

  if n_obs < 3:
    raise ValueError(f'Insufficient joint observations ({n_obs}) for panel OLS.')

  X_arr, y_arr, add_const = _standardize_data(X_arr, y_arr, add_const=add_const, rank=rank,
                                              entity_codes=entity_codes, norm_by_asset=norm_by_asset)

  # Perform OLS
  X_df = pd.DataFrame(X_arr, columns=x_names)
  if add_const:
    X_df = sm.add_constant(X_df, has_constant='add')

  nlags = _resolve_hac_lags(t_unique, horizon=horizon, maxlags=maxlags, kernel=kernel)
  weights_func = sw.kernel_dict[kernel]
  corr_opt = ('hac' if kernel != 'uniform' else False) if use_correction is None else use_correction

  hac_model = sm.OLS(pd.Series(y_arr, name='Y'), X_df)
  hac_res = hac_model.fit(
      cov_type='hac-groupsum',
      cov_kwds={
          'time': time_codes,  # Required: index of time periods
          'maxlags': nlags,  # Required: maximum number of lags (bandwidth)
          'weights_func': weights_func,
          'use_correction': corr_opt
      }
  )

  ols_res = sm.OLS(pd.Series(y_arr, name='Y'), X_df).fit()
  N_eff = n_obs * (ols_res.bse / hac_res.bse) ** 2

  summary_df = pd.DataFrame(
      {
          'coef': hac_res.params.values,
          'se': hac_res.bse,
          'tval': hac_res.tvalues,
          'pval': hac_res.pvalues,
          'nlags': nlags,
          'T_periods': t_unique,
          'N_obs': n_obs,
          'N_eff': N_eff
      },
      index=hac_res.params.index,
  )
  return hac_res, summary_df


def ts_forward_corr(
    x: pd.DataFrame | pd.Series | np.ndarray,
    y: pd.DataFrame | pd.Series | np.ndarray,
    horizon: int = 10,
    weights: str | np.ndarray | list | None = 'ewm',
    lag_grids: list | tuple | np.ndarray | range | int | None = None,
    corr_method: str = 'pearson',
    min_obs: int = 50,
    kernel: str = 'bartlett',
    maxlags: int | None = None,
    norm_by_asset: bool = True,
) -> pd.DataFrame:
  """Phase-invariant forward correlation between x_{t-lag} and weighted y_{t:t+horizon-1}.

  Delegates both individual-series HAC inference and pooled (`ALL`) panel inference
  to `panel_ols_driscoll_kraay()` (`sm.OLS` + `statsmodels` `cov_nw_groupsum`).
  """
  if weights is None:
    w = np.ones(horizon, dtype=float) / horizon
  elif isinstance(weights, str) and weights.lower() == 'ewm':
    w = get_ewm_weights(span=horizon, backward=False)
  else:
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != horizon:
      raise ValueError(f"weights must be 'ewm', None, or 1D array of length {horizon}")

  w_norm = w / w.sum()
  h_eff = 1.0 / float(np.sum(w_norm**2))
  use_rank = corr_method == 'spearman'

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
      raise ValueError('No overlapping column names found between DataFrames x and y.')
    pairs = [(col, x_df[col], y_df[col]) for col in col_names]
  else:
    if x_df.shape[1] != y_df.shape[1]:
      raise ValueError(f'Column count mismatch: x has {x_df.shape[1]} cols, y has {y_df.shape[1]} cols.')
    col_names = list(y_df.columns)
    pairs = [(col_names[i], x_df.iloc[:, i], y_df.iloc[:, i]) for i in range(y_df.shape[1])]

  y_fwd_dict, x_aligned_dict = {}, {}
  for name, x_s, y_s in pairs:
    if not x_s.index.equals(y_s.index):
      aligned = pd.concat([x_s.rename('x'), y_s.rename('y')], axis=1)
      x_s, y_s = aligned['x'], aligned['y']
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
    records = {}
    x_shift_dict = {}
    for name in col_names:
      x_lag = x_aligned_dict[name].shift(lag)
      x_shift_dict[name] = x_lag
      y_fwd = y_fwd_dict[name]

      n = int((x_lag.notna() & y_fwd.notna()).sum())
      if n < max(min_obs, horizon * 2):
        continue

      _, s_1d = panel_ols_driscoll_kraay(
          y_panel=y_fwd,
          x_panel=x_lag,
          panel=False,
          horizon=horizon,
          maxlags=maxlags,
          kernel=kernel,
          norm_by_asset=norm_by_asset,
          rank=use_rank,
          add_const=True
      )
      row = s_1d.loc['X']
      records[name] = row

    res_df = pd.concat(records, names=['Series'], axis=1).T

    if is_both_df and len(col_names) > 1:
      x_shift_panel = pd.DataFrame(x_shift_dict)[col_names]
      y_panel_sub = y_fwd_panel[col_names]
      n_stack = int((x_shift_panel.notna() & y_panel_sub.notna()).to_numpy().sum())
      if n_stack < 10:
        continue
      panel_mod, s_dk = panel_ols_driscoll_kraay(
            y_panel=y_panel_sub,
            x_panel=x_shift_panel,
            panel=True,
            horizon=horizon,
            maxlags=maxlags,
            kernel=kernel,
            norm_by_asset=norm_by_asset,
            rank=use_rank,
            add_const=True
      )
      row = s_dk.loc['X']
      res_df.loc['ALL'] = row

    lag_results[lag] = res_df

  return lag_results[0] if single_lag_mode else pd.concat(lag_results, names=['Lag', 'Series'])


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
        ll_corr_df['coef']
        .drop(index=['ALL'], level='Series', errors='ignore')
        .unstack('Lag')
    )
    lags = corr_by_sec.columns
    positions = np.arange(1, len(lags) + 1)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)

    corr_by_sec.boxplot(ax=ax, positions=positions, widths=0.5, grid=True)

    if 'ALL' in ll_corr_df.index.get_level_values('Series'):
        corr_panel = ll_corr_df['coef'].xs('ALL', level='Series').reindex(lags)
        pval_panel = ll_corr_df['pval'].xs('ALL', level='Series').reindex(lags)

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
    import strategy as st
    from pathlib import Path

    DATA_DIR = Path('../data/research')

    rets_u = pd.read_csv(DATA_DIR / 'rets_u.csv', index_col=0, parse_dates=True)
    imp_carry_u = pd.read_csv(DATA_DIR / 'ImpCarry3M_ann.csv', index_col=0, parse_dates=True)
    pair_rets_u = st.create_pair_returns(rets_u, base_ccy='USD')

    check_valid = rets_u.notna()
    check_valid['USD'] = True
    LIBOR = pd.read_csv(DATA_DIR / 'LIBOR.csv', index_col=0, parse_dates=True)[check_valid]
    OIS = pd.read_csv(DATA_DIR / 'OIS.csv', index_col=0, parse_dates=True)[check_valid]
    DR = pd.read_csv(DATA_DIR / 'DepositRate.csv', index_col=0, parse_dates=True)[check_valid]

    LIBOR_carry = st.create_pair_returns(LIBOR, base_ccy='USD')
    OIS_carry = st.create_pair_returns(OIS, base_ccy='USD')
    DR_carry = st.create_pair_returns(DR, base_ccy='USD')

    LIBOR_carry_stitch = OIS_carry.combine_first(LIBOR_carry).combine_first(DR_carry)
    LIBOR_data_source = (OIS_carry * 0 + 1).combine_first(LIBOR_carry * 0 + 2).combine_first(DR_carry * 0 + 3)

    X = LIBOR_carry_stitch.loc['2000':'2010']
    Y = pair_rets_u.loc['2000':'2010']

    fwd_win = 260
    lag_grids = range(-260, 260, 65)
    corr_method = 'pearson'
    hi = ts_forward_corr(X, Y, horizon=fwd_win, lag_grids=lag_grids,
                          weights='ewm', corr_method=corr_method, norm_by_asset=True)
    print(hi)
