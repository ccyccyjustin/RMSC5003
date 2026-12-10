"""Causal decomposition, cross-sectional correlation, and lead-lag analysis"""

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
from statsmodels.tsa.stattools import acf
from scipy.stats.mstats import winsorize
from typing import Sequence

def _apply_clean_style() -> None:
  """Applies consistent publication-ready matplotlib defaults."""
  plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
  plt.rcParams['axes.edgecolor'] = '#cccccc'
  plt.rcParams['axes.linewidth'] = 0.85


# ==============================================================================
# 1. CAUSAL DECOMPOSITION
# ==============================================================================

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
    if pd.isna(b_std) or b_std < 1e-7:
      b_std = np.nan
    season_ir_dict[col] = (b_mean / b_std).fillna(0.0)

    valid = pd.concat([y, trend, seasonal, resid], axis=1).dropna()
    valid.columns = ['y', 'T', 'S', 'E']
    if len(valid) < 5:
      continue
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
    _apply_clean_style()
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
      title='Asset (Trend Strength)', title_fontsize=7.5, ncol=3,
      fontsize=7.5, loc='upper left', frameon=True, framealpha=0.88,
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
      title='Asset (Season Strength)', title_fontsize=7.5, ncol=3,
      fontsize=7.5, loc='upper right', frameon=True, framealpha=0.88,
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


# ==============================================================================
# 2. EWM Functions
# ==============================================================================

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


def get_fwd_weights(horizon, weights):
    if weights is None or (isinstance(weights, str) and weights.lower() == 'equal'):
        w = np.ones(horizon, dtype=float) / horizon
    elif isinstance(weights, str) and weights.lower() == 'ewm':
        w = get_ewm_weights(span=horizon, backward=False)
    else:
        w = np.asarray(weights, dtype=float)
        if w.ndim != 1 or len(w) != horizon:
            raise ValueError(f"weights must be 'equal', 'ewm', None, or 1D array of length {horizon}")

    w_norm = w / w.sum()
    return w_norm


def compute_fwd_mean(
    y: pd.DataFrame | pd.Series | np.ndarray,
    horizon: int = 10,
    weights: str | np.ndarray | list | None = 'ewm',
):
    w_norm = get_fwd_weights(horizon, weights)
    return sum(w_norm[k] * y.shift(-k) for k in range(horizon))


def compute_fwd_var(y, h, weights='ewm'):
    w = get_fwd_weights(h, weights)
    V2 = np.sum(w ** 2)
    m1 = compute_fwd_mean(y, h, weights)
    m2 = compute_fwd_mean(y ** 2, h, weights)

    y_fwd_var = (m2 - m1 ** 2) / (1.0 - V2)
    return y_fwd_var


def compute_fwd_skew(y, h, weights='ewm'):
    w = get_fwd_weights(h, weights)
    V2, V3 = np.sum(w ** 2), np.sum(w ** 3)
    bias_corr = (1.0 - V2) ** 1.5 / (1.0 - 3.0 * V2 + 2.0 * V3)

    m1 = compute_fwd_mean(y, h, weights)
    m2 = compute_fwd_mean(y ** 2, h, weights)
    m3 = compute_fwd_mean(y ** 3, h, weights)

    var_fwd = (m2 - m1 ** 2)
    cm3_fwd = m3 - 3 * m1 * m2 + 2 * (m1 ** 3)

    y_fwd_skew = (cm3_fwd / (var_fwd ** 1.5)) * bias_corr
    return y_fwd_skew

# ==============================================================================
# 2. DRISCOLL-KRAAY PANEL OLS & FORWARD CORRELATION ENGINE
# ==============================================================================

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


def _parse_panel_data(
    x_panel: pd.DataFrame | pd.Series | dict[str, pd.DataFrame | pd.Series],
    y_panel: pd.DataFrame | pd.Series,
    panel: bool,
    mask: pd.Series | None = None,
):
    """Aligns 1D time-series or multi-column panel inputs into clean NumPy arrays."""
    y_df = _to_2d_dataframe(y_panel, default_prefix='Y')
    if isinstance(x_panel, dict):
        x_dict = {k: _to_2d_dataframe(v, default_prefix=k) for k, v in x_panel.items()}
    else:
        x_dict = {'X': _to_2d_dataframe(x_panel, default_prefix='X')}
    x_names = list(x_dict.keys())

    is_single_col = (not panel) or (
      (y_df.shape[1] == 1) and all(df_x.shape[1] == 1 for df_x in x_dict.values())
    )
    if is_single_col:
        cols_dict = {'Y': y_df.iloc[:, 0], **{k: df_x.iloc[:, 0] for k, df_x in x_dict.items()}}
        df_joint = pd.DataFrame(cols_dict).sort_index()
        if mask is not None:
            df_joint = df_joint.loc[mask.reindex(df_joint.index).fillna(False)]
        df_joint = df_joint.dropna()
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
        if mask is not None:
            m_al = mask.reindex(common_idx).fillna(False).to_numpy(dtype=bool)
            common_idx = common_idx[m_al]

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


def _zscore_group(v: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Within-entity z-score guarding against 1-obs or zero-std entities."""
    s = pd.Series(v)
    mu = s.groupby(groups).transform('mean').to_numpy()
    sd = s.groupby(groups).transform('std').to_numpy()
    sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, np.nan)
    return (v - mu) / sd


def _standardize_data(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    entity_codes: np.ndarray,
    norm_by_asset: bool,
    rank: bool,
    q_clip: float = 0.00,
) -> tuple[np.ndarray, np.ndarray]:
    """Winsorizes/ranks and z-scores before OLS so mean=0, std=1 holds strictly."""
    y_arr = np.asarray(y_arr, dtype=float).copy()
    X_arr = np.asarray(X_arr, dtype=float).copy()

    # 1. Rank or winsorize BEFORE final z-scoring so OLS slope equals exact correlation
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
        for j in range(X_arr.shape[1]):
            X_arr[:, j] = np.asarray(
                winsorize(X_arr[:, j], limits=[q_clip, q_clip], nan_policy='omit'), dtype=float
            )

        # 2. Standardize per entity (removes entity FE + unit scale) or pooled (so OLS slope == corr)
        if norm_by_asset:
            y_arr = _zscore_group(y_arr, entity_codes)
            for j in range(X_arr.shape[1]):
                X_arr[:, j] = _zscore_group(X_arr[:, j], entity_codes)
        else:
            y_sd = float(np.nanstd(y_arr, ddof=1))
            y_arr = (y_arr - float(np.nanmean(y_arr))) / (y_sd if y_sd > 1e-12 else np.nan)
            for j in range(X_arr.shape[1]):
                x_sd = float(np.nanstd(X_arr[:, j], ddof=1))
                X_arr[:, j] = (X_arr[:, j] - float(np.nanmean(X_arr[:, j]))) / (x_sd if x_sd > 1e-12 else np.nan)

    return X_arr, y_arr


def panel_ols_driscoll_kraay(
    y_panel: pd.DataFrame | pd.Series,
    x_panel: pd.DataFrame | pd.Series | dict[str, pd.DataFrame | pd.Series],
    panel: bool = True,
    horizon: int = 1,
    maxlags: int | None = None,
    kernel: str = 'bartlett',
    norm_by_asset: bool = True,
    rank: bool = False,
    q_clip: float = 0.00,
    use_correction: str | bool | None = None,
    mask: pd.Series | None = None,
    add_const: bool = True,
    use_t: bool | None = None,
) -> tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame]:
  """Fits 1D time-series or pooled/FE panel OLS with statsmodels Driscoll-Kraay SEs.

  Calls `sw.cov_nw_groupsum` directly (fitting `sm.OLS` only once) to avoid the
  statsmodels 0.14 `hac-groupsum` NaN p-value bug on date-sorted panels and to
  guard against finite-sample non-PSD variance under `kernel='uniform'`.
  """
  X_arr, y_arr, n_obs, t_unique, time_codes, entity_codes, x_names = _parse_panel_data(
      x_panel, y_panel, panel, mask=mask
  )

  if n_obs < 3:
    raise ValueError(f'Insufficient joint observations ({n_obs}) for panel OLS.')

  X_arr, y_arr = _standardize_data(
      X_arr,
      y_arr,
      entity_codes=entity_codes,
      norm_by_asset=norm_by_asset,
      rank=rank,
      q_clip=q_clip,
  )

  # Drop rows made non-finite by 1-obs or zero-std entities
  good = np.isfinite(y_arr) & np.all(np.isfinite(X_arr), axis=1)
  if not np.all(good):
    y_arr = y_arr[good]
    X_arr = X_arr[good]
    time_codes = time_codes[good]
    _, time_codes = np.unique(time_codes, return_inverse=True)
    n_obs = len(y_arr)
    t_unique = int(time_codes.max() + 1) if n_obs else 0
    if n_obs < 3:
      raise ValueError(f'Insufficient valid observations ({n_obs}) after standardization.')

  X_df = pd.DataFrame(X_arr, columns=x_names)
  if add_const:
    X_df = sm.add_constant(X_df, has_constant='add')

  nlags = _resolve_hac_lags(t_unique, horizon=horizon, maxlags=maxlags, kernel=kernel)
  weights_func = sw.kernel_dict[kernel]
  corr_opt = ('hac' if kernel != 'uniform' else False) if use_correction is None else use_correction

  hac_model = sm.OLS(pd.Series(y_arr, name='Y'), X_df)
  hac_res = hac_model.fit(
      cov_type='hac-groupsum', use_t=use_t,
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


def _get_lags(lag_grids):
    if lag_grids is None:
        lags = [0]
    elif isinstance(lag_grids, (int, np.integer)):
        lags = [int(lag_grids)]
    elif isinstance(lag_grids, tuple):
        assert len(lag_grids) == 2
        lags = list(range(int(lag_grids[0]), int(lag_grids[1])))
    else:
        lags = [int(l) for l in lag_grids]
    return lags


def align_fwd_target(x: pd.DataFrame | pd.Series | np.ndarray,
    y: pd.DataFrame | pd.Series | np.ndarray,
    horizon: int = 10,
    target: str = 'mean',
    weights: str | np.ndarray | list | None = 'ewm'
):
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

    assert target in ['mean', 'var', 'skew']
    fwd_func = {'mean': compute_fwd_mean, 'var': compute_fwd_var, 'skew': compute_fwd_skew}
    y_fwd_dict, x_aligned_dict = {}, {}
    for name, x_s, y_s in pairs:
        if not x_s.index.equals(y_s.index):
            aligned = pd.concat([x_s.rename('x'), y_s.rename('y')], axis=1)
            x_s, y_s = aligned['x'], aligned['y']
        x_aligned_dict[name] = x_s
        y_fwd_dict[name] = fwd_func[target](y_s, horizon, weights)

    x_aligned_dict = pd.DataFrame(x_aligned_dict)
    y_fwd_panel = pd.DataFrame(y_fwd_dict)
    return x_aligned_dict, y_fwd_panel


def ts_forward_corr(
    x: pd.DataFrame | pd.Series | np.ndarray,
    y: pd.DataFrame | pd.Series | np.ndarray,
    horizon: int = 10,
    target: str = 'mean',
    weights: str | np.ndarray | list | None = 'ewm',
    lag_grids: list | tuple | np.ndarray | range | int | None = None,
    corr_method: str = 'pearson',
    min_obs: int = 50,
    kernel: str = 'bartlett',
    maxlags: int | None = None,
    norm_by_asset: bool = True,
    q_clip: float = 0.00,
    mask: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict]:
  """Phase-invariant forward correlation between x_{t-lag} and weighted y_{t:t+horizon-1}.

  Delegates both individual-series HAC inference and pooled (`ALL`) panel inference
  to `panel_ols_driscoll_kraay()` (`sm.OLS` + `statsmodels` `cov_nw_groupsum`).

  Notes
  -----
  - `Lag >= 1` is strictly causal (x_{t-lag} predicting future returns r_{t..t+H-1}).
  - `Lag < 0` tests reverse causality (spot returns leading future x_{t+|lag|}).
  - `weights='equal'` (or `None`) computes true equal-weighted cumulative forward returns,
    matching UIP theory; `weights='ewm'` applies exponentially decaying forward weights.
  """
  use_rank = corr_method == 'spearman'
  is_both_df = isinstance(x, pd.DataFrame) and isinstance(y, pd.DataFrame)

  x_aligned_dict, y_fwd_panel = align_fwd_target(x, y, horizon, target, weights)
  col_names = list(y_fwd_panel.columns)
  single_lag_mode = lag_grids is None
  lags = _get_lags(lag_grids)

  lag_results = {}
  panel_mod = {}
  for lag in lags:
    records = {}
    x_shift_dict = {}
    for name in col_names:
      x_lag = x_aligned_dict[name].shift(lag)
      x_shift_dict[name] = x_lag
      y_fwd = y_fwd_panel[name]

      valid_pair = x_lag.notna() & y_fwd.notna()
      if mask is not None:
        valid_pair &= mask.reindex(x_lag.index).fillna(False)
      if int(valid_pair.sum()) < max(min_obs, horizon * 2):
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
          q_clip=q_clip,
          mask=mask,
      )
      records[name] = s_1d.loc['X']

    res_df = pd.concat(records, names=['Series'], axis=1).T

    if is_both_df and len(col_names) > 1:
      x_shift_panel = pd.DataFrame(x_shift_dict)[col_names]
      y_panel_sub = y_fwd_panel[col_names]
      valid_mat = x_shift_panel.notna() & y_panel_sub.notna()
      if mask is not None:
        valid_mat = valid_mat.loc[mask.reindex(valid_mat.index).fillna(False)]
      if int(valid_mat.to_numpy().sum()) >= max(min_obs, 10):
        pm, s_dk = panel_ols_driscoll_kraay(
            y_panel=y_panel_sub,
            x_panel=x_shift_panel,
            panel=True,
            horizon=horizon,
            maxlags=maxlags,
            kernel=kernel,
            norm_by_asset=norm_by_asset,
            rank=use_rank,
            q_clip=q_clip,
            mask=mask,
        )
        panel_mod[lag] = pm
        res_df.loc['ALL'] = s_dk.loc['X']

    lag_results[lag] = res_df

  return lag_results[0] if single_lag_mode else pd.concat(lag_results, names=['Lag', 'Series']), panel_mod


def rolling_normalized_panel_ols(
    X: pd.DataFrame | pd.Series,
    Y: pd.DataFrame | pd.Series,
    horizon: int = 1,
    lag: int = 1,
    win: int = 780,
    normalize: bool = True,
    beta_null: float = 0.0,
    maxlags: int | None = None,
    min_days: int | None = None,
    pit: bool = True
) -> pd.DataFrame:
    """Strictly causal O(T*L) rolling panel OLS with exact Bartlett Driscoll-Kraay SEs."""
    def _zscore(df: pd.DataFrame, span: int) -> pd.DataFrame:
        mu = df.ewm(span=span, min_periods=span // 3).mean()
        sigma = df.ewm(span=span, min_periods=span // 3).std()
        return (df - mu) / sigma.where(sigma > 1e-12, np.nan)

    X_al, Y_fwd = align_fwd_target(X, Y, horizon, 'mean', 'equal')
    if normalize:
        Y_al = _to_2d_dataframe(Y, default_prefix='y').reindex(
            index=Y_fwd.index, columns=Y_fwd.columns
        )
        w = get_fwd_weights(horizon, 'equal')
        X_use = _zscore(X_al, span=win).clip(-5.0, 5.0)
        Y_vol = Y_al.ewm(span=win, min_periods=win // 3).std()
        Y_use = Y_fwd / (
            Y_vol.where(Y_vol > 1e-12, np.nan).shift(max(lag, 1)) * np.sqrt(np.sum(w ** 2))
        )
    else:
        X_use, Y_use = X_al, Y_fwd

    # Strictly causal: on date t, Y_lag spans [t-h+1..t] and X_lag is from t-h+1-lag
    if pit:
        Y_lag = Y_use.shift(horizon - 1) #Orig: T,...,T+h-1 -> T-h+1,...,T
        X_lag = X_use.shift(lag + horizon - 1)
    else:
        # mimick center=True when pit is False
        Y_lag = Y_use.shift(-win // 2)
        X_lag = X_use.shift(lag).shift(-win // 2)

    valid = np.isfinite(X_lag) & np.isfinite(Y_lag)
    xv = X_lag.where(valid, 0.0).to_numpy(dtype=float)
    yv = Y_lag.where(valid, 0.0).to_numpy(dtype=float)
    vm = valid.to_numpy(dtype=float)
    T_len = len(X_al)

    # Daily panel sufficient stats: V_t = [N_t, sum_x, sum_y, sum_x2, sum_xy]
    V = np.column_stack([
        vm.sum(axis=1),
        xv.sum(axis=1),
        yv.sum(axis=1),
        (xv ** 2).sum(axis=1),
        (xv * yv).sum(axis=1),
    ])
    sy2_d = (yv ** 2).sum(axis=1)
    active_d = (V[:, 0] > 0).astype(float)

    def _roll_sum(A: np.ndarray, w_len: int) -> np.ndarray:
        cs = np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)], axis=0)
        out = np.full(A.shape, np.nan, dtype=float)
        if T_len >= w_len:
            out[w_len - 1:] = cs[w_len:] - cs[:-w_len]
        return out

    S = _roll_sum(V, win)
    n, sx, sy, sxx, sxy = S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4]
    syy = _roll_sum(sy2_d[:, None], win)[:, 0]
    active_days = _roll_sum(active_d[:, None], win)[:, 0]

    n_safe = np.where(n > 2, n, np.nan)
    ss_xx = sxx - (sx ** 2) / n_safe
    ss_yy = syy - (sy ** 2) / n_safe
    ss_xy = sxy - (sx * sy) / n_safe
    ss_xx_safe = np.where(ss_xx > 1e-12, ss_xx, np.nan)
    ss_yy_safe = np.where(ss_yy > 1e-12, ss_yy, np.nan)

    beta = ss_xy / ss_xx_safe
    xbar = sx / n_safe
    ybar = sy / n_safe
    alpha = ybar - beta * xbar
    corr = ss_xy / np.sqrt(ss_xx_safe * ss_yy_safe)

    # Exact vectorized Bartlett Driscoll-Kraay SE for rolling slope beta_T
    nlags = _resolve_hac_lags(win, horizon=horizon, maxlags=maxlags, kernel='bartlett')
    C = np.column_stack([xbar * alpha, 2.0 * xbar * beta - ybar, -xbar, -beta, np.ones(T_len)])

    G = np.zeros((T_len, 5, 5), dtype=float)
    if T_len >= win:
        P0 = V[:, :, None] * V[:, None, :]
        cs0 = np.concatenate([np.zeros((1, 5, 5)), np.cumsum(P0, axis=0)], axis=0)
        G[win - 1:] += cs0[win:] - cs0[:-win]
        for l in range(1, nlags + 1):
            w_eff = win - l
            if w_eff <= 0:
                break
            wl = 1.0 - l / (nlags + 1.0)
            Pl = V[l:, :, None] * V[:-l, None, :]
            Pl_sym = Pl + np.swapaxes(Pl, 1, 2)
            csl = np.concatenate([np.zeros((1, 5, 5)), np.cumsum(Pl_sym, axis=0)], axis=0)
            G[win - 1:] += wl * (csl[w_eff : T_len - l + 1] - csl[: T_len - win + 1])

    omega = np.einsum('ti,tij,tj->t', C, G, C)
    se = np.sqrt((n_safe / (n_safe - 2.0)) * np.maximum(omega, 1e-24) / (ss_xx_safe ** 2))
    se_corr = se * np.sqrt(ss_xx_safe / ss_yy_safe)

    tval = (beta - beta_null) / se
    df_eff = np.maximum(active_days / max(float(horizon), 1.0) - 2.0, 1.0)
    pval = 2.0 * (1.0 - stats.t.cdf(np.abs(tval), df=df_eff))

    mp = win if min_days is None else min_days
    roll_ols = pd.DataFrame({
        'beta': beta,
        'alpha': alpha,
        'corr': corr,
        'se': se,
        'se_corr': se_corr,
        'tval': tval,
        'pval': pval,
        'R2': corr ** 2,
        'N_obs': n,
    }, index=X_al.index)
    roll_ols.loc[active_days < mp] = np.nan
    return roll_ols

def dk_corr_summary(
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    horizon: int = 65,
    start: str | None = None,
    end: str | None = None,
    cols: list[str] | None = None,
    mask: pd.Series | None = None,
    weights: str = 'equal',
    lag: int = 1,
    norm_by_asset: bool = True,
    method: str = 'pearson',
) -> dict[str, float | int] | None:
  """Fast pooled Driscoll-Kraay correlation + cross-pair IQR diagnostics at a single lag."""
  if cols is None:
    cols = [c for c in y_df.columns if c in x_df.columns]
  if weights == 'ewm':
    w = get_ewm_weights(span=horizon, backward=False)
    y_fwd = pd.DataFrame({c: sum(w[k] * y_df[c].shift(-k) for k in range(horizon)) for c in cols})
  else:
    y_fwd = pd.DataFrame({
        c: y_df[c].rolling(horizon, min_periods=horizon).mean().shift(-(horizon - 1))
        for c in cols
    })

  x_s = x_df[cols].shift(lag)
  y_s = y_fwd[cols]
  if start is not None or end is not None:
    x_s = x_s.loc[start:end]
    y_s = y_s.loc[start:end]
  if mask is not None:
    m = mask.reindex(x_s.index).fillna(False)
    x_s = x_s.loc[m]
    y_s = y_s.loc[m]

  xy = pd.concat({'X': x_s.stack(), 'Y': y_s.stack()}, axis=1).dropna().sort_index(level=0)
  if len(xy) < 100:
    return None

  tc, ud = pd.factorize(xy.index.get_level_values(0), sort=True)
  ec = xy.index.get_level_values(1)
  xv, yv = xy['X'].values.copy(), xy['Y'].values.copy()

  if method == 'spearman':
    if norm_by_asset:
      xv = pd.Series(xv).groupby(ec).rank().to_numpy(dtype=float)
      yv = pd.Series(yv).groupby(ec).rank().to_numpy(dtype=float)
    else:
      xv = stats.rankdata(xv)
      yv = stats.rankdata(yv)

  if norm_by_asset:
    xv = _zscore_group(xv, ec)
    yv = _zscore_group(yv, ec)
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv, tc, ec_ok = xv[ok], yv[ok], tc[ok], ec[ok]
    _, tc = np.unique(tc, return_inverse=True)
    t_u = int(tc.max() + 1) if len(tc) else 0
  else:
    ec_ok = ec
    xv = (xv - xv.mean()) / xv.std(ddof=1)
    yv = (yv - yv.mean()) / yv.std(ddof=1)
    t_u = len(ud)

  if len(xv) < 50 or t_u < 5:
    return None

  ols = sm.OLS(yv, sm.add_constant(xv)).fit()
  nlags = _resolve_hac_lags(t_u, horizon=horizon, maxlags=None, kernel='bartlett')
  cov_dk = sw.cov_nw_groupsum(
      ols, nlags=nlags, time=tc, weights_func=sw.weights_bartlett, use_correction='hac'
  )
  r = float(ols.params[1])
  se = float(np.sqrt(max(cov_dk[1, 1], 1e-12)))
  t_val = r / se
  df_eff = max(t_u / max(float(horizon), 1.0) - 2.0, 1.0)
  p_t = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=df_eff)))

  df_xy = pd.DataFrame({'x': xv, 'y': yv, 'e': ec_ok})
  per_c = df_xy.groupby('e')[['x', 'y']].apply(
      lambda g: g['x'].corr(g['y']) if len(g) > 60 else np.nan
  ).dropna()

  return {
      'r': r,
      'se': se,
      't': t_val,
      'p_t': p_t,
      'T': t_u,
      'q25': float(per_c.quantile(0.25)) if len(per_c) else np.nan,
      'q50': float(per_c.median()) if len(per_c) else np.nan,
      'q75': float(per_c.quantile(0.75)) if len(per_c) else np.nan,
  }


def run_dk_panel(
    y_df: pd.DataFrame,
    x_dict: dict[str, pd.DataFrame | pd.Series],
    cols: list[str],
    start: str | None = None,
    end: str | None = None,
    entity_fe: bool = False,
    time_fe: bool = False,
    maxlags: int | None = None,
    *, omit_fe_intercept: bool = False, use_t: bool | None = None,
) -> dict:
    '''Thin FE wrapper that delegates all Driscoll-Kraay estimation to stats.panel_ols_driscoll_kraay.'''
    dfs = {'Y': y_df[cols].copy()}
    for k, v in x_dict.items():
        if isinstance(v, pd.Series):
            dfs[k] = pd.DataFrame({c: v for c in cols}, index=v.index)
        else:
            dfs[k] = v[cols].copy()
    if start is not None or end is not None:
        dfs = {k: df.loc[start:end] for k, df in dfs.items()}

    # Align strictly on common joint valid mask before optional FE demeaning
    common_idx = dfs['Y'].index
    for df in dfs.values():
        common_idx = common_idx.intersection(df.index)
    common_idx = common_idx.sort_values()
    aligned = {k: df.reindex(index=common_idx, columns=cols).astype(float) for k, df in dfs.items()}
    valid = pd.DataFrame(True, index=common_idx, columns=cols)
    for df in aligned.values():
        valid &= df.notna()
    aligned = {k: df.where(valid) for k, df in aligned.items()}

    if entity_fe and time_fe:
        for _ in range(15):
            for k in aligned:
                aligned[k] = aligned[k].sub(aligned[k].mean(axis=0), axis=1)
                aligned[k] = aligned[k].sub(aligned[k].mean(axis=1), axis=0)
    elif entity_fe:
        for k in aligned:
            aligned[k] = aligned[k].sub(aligned[k].mean(axis=0), axis=1)
    elif time_fe:
        for k in aligned:
            aligned[k] = aligned[k].sub(aligned[k].mean(axis=1), axis=0)

    ols_res, sum_df = panel_ols_driscoll_kraay(
        y_panel=aligned['Y'],
        x_panel={k: aligned[k] for k in x_dict},
        panel=True,
        add_const=not (omit_fe_intercept and (entity_fe or time_fe)),
        use_t=use_t,
        horizon=1,
        maxlags=maxlags,
        kernel='bartlett',
        norm_by_asset=False,
        rank=False,
        q_clip=0.0,
    )
    out = {
        'N_obs': int(sum_df['N_obs'].iloc[0]),
        'T_periods': int(sum_df['T_periods'].iloc[0]),
        'R2': round(float(ols_res.rsquared), 4),
    }
    for k in x_dict:
        r = sum_df.loc[k]
        out[k] = {
            'b': round(float(r['coef']), 4),
            'se': round(float(r['se']), 4),
            't': round(float(r['tval']), 2),
            'p': round(float(r['pval']), 4),
        }
    return out


def run_nw_1d(y_s: pd.Series, x_s: pd.Series, maxlags: int = 4, *, use_t: bool | None = None) -> dict:
    '''1D Newey-West HAC regression reusing stats.panel_ols_driscoll_kraay(panel=False).'''
    j = pd.concat({'y': y_s, 'x': x_s}, axis=1).dropna()
    ols_res, sum_df = panel_ols_driscoll_kraay(
        y_panel=j['y'],
        x_panel={'X': j['x']},
        panel=False,
        use_t=use_t,
        horizon=1,
        maxlags=maxlags,
        kernel='bartlett',
        norm_by_asset=False,
        rank=False,
        q_clip=0.0,
    )
    r = sum_df.loc['X']
    return {
        'b': round(float(r['coef']), 4),
        'se': round(float(r['se']), 4),
        't': round(float(r['tval']), 2),
        'p': round(float(r['pval']), 4),
        'r': round(float(j['y'].corr(j['x'])), 3),
        'R2': round(float(ols_res.rsquared), 4),
        'N': len(j),
    }


def run_multihorizon_panel(
    dep_specs: Sequence[tuple[str, pd.DataFrame, Sequence[str], str, str]],
    x_dict: pd.DataFrame,
    horizons: Sequence[int] = (1, 2, 3, 4),
    entity_fe: bool = True,
    maxlags: int = 4,
) -> tuple[pd.DataFrame, dict[str, list[float]]]:
    """Run Country-FE predictive panel regressions at horizons tau = 1..H (BNP Table 3)."""
    rows, t_store = [], {}
    for dep_name, ydf, clist, s0, s1 in dep_specs:
        row, t_list = {"Dependent Variable": dep_name}, []
        for tau in horizons:
            res = run_dk_panel(ydf.shift(-tau), x_dict, clist, s0, s1, entity_fe=entity_fe, maxlags=maxlags)
            for x_name in x_dict:
                row[f"{x_name} tau={tau} b"] = res[x_name]["b"]
                row[f"{x_name} tau={tau} t"] = res[x_name]["t"]
                t_list.append(res[x_name]["t"])
        rows.append(row)
        t_store[dep_name] = t_list
    return pd.DataFrame(rows).set_index("Dependent Variable"), t_store


# ==============================================================================
# 4. CROSS-SECTIONAL & LEAD-LAG PLOTTING + DIAGNOSTIC DASHBOARDS
# ==============================================================================

def compute_quintile_sort(
    x_df: pd.DataFrame,
    y_df: pd.DataFrame,
    cols: Sequence[str],
    start: str,
    end: str,
    q: int = 5,
    labels: Sequence[str] | None = None,
    scale_y: float = 1.0,
) -> tuple[pd.Series, pd.Series]:
    """Generic panel quantile sort returning (group_mean, group_sem)."""
    xy = pd.concat({
        "X": x_df.reindex(columns=cols).loc[start:end].stack(),
        "Y": (y_df.reindex(columns=cols).loc[start:end] * scale_y).stack(),
    }, axis=1).dropna()
    lbls = list(labels) if labels is not None else [f"Q{i}" for i in range(1, q + 1)]
    xy["Q"] = pd.qcut(xy["X"], q, labels=lbls)
    grp = xy.groupby("Q", observed=False)["Y"]
    return grp.mean(), grp.sem()


def cross_correlation(df, ind_name='', n_year=None, min_count_pct=0.25, **kwargs):
    """Plots clustered cross-sectional correlation heatmaps over full or chunked periods."""
    df = df.dropna(how='all')
    df_mean = df.rolling(520, min_periods=260).mean()
    df_vol = df.rolling(520, min_periods=260).std()
    df_norm = (df - df_mean) / df_vol

    dist_mat_full_sample = 1 - df_norm.corr().abs()

    if n_year is not None:
        df_dict = {
        f'{k}-{k + n_year - 1}': v
        for k, v in df_norm.groupby(df_norm.index.year // n_year * n_year)
        }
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
    show_boxes: bool = False,
    figsize: tuple[float, float] = (15, 5.4),
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Beautified lead-lag plot with reverse-causality vs causal shading, IQR ribbon, and DK p-values."""
    _apply_clean_style()
    corr_by_sec = (
    ll_corr_df['coef']
    .drop(index=['ALL', 'MEAN', 'CrossSec_Mean'], level='Series', errors='ignore')
    .unstack('Lag')
    )
    lags = np.array([int(l) if float(l).is_integer() else float(l) for l in corr_by_sec.columns])

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor('white')

    # Shade Lag < 0 (reverse causality) vs Lag >= 1 (causal predictive)
    if lags.min() < 0:
        ax.axvspan(lags.min(), 0, color='#95a5a6', alpha=0.10)
    if lags.max() >= 1:
        ax.axvspan(1, lags.max(), color='#1b9e77', alpha=0.06)
    if lags.min() <= 0 <= lags.max():
        ax.axvline(0.5, color='#333333', ls='--', lw=1.1)
    ax.axhline(0, color='black', lw=0.9)

    if show_boxes:
        widths = max((lags.max() - lags.min()) / max(len(lags) * 2.2, 1), 0.4)
        corr_by_sec.boxplot(ax=ax, positions=lags, widths=widths, grid=False)
    else:
        q25 = corr_by_sec.quantile(0.25, axis=0).values
        q50 = corr_by_sec.median(axis=0).values
        q75 = corr_by_sec.quantile(0.75, axis=0).values
        ax.fill_between(lags, q25, q75, color='#2e86c1', alpha=0.18, label='Cross-Pair IQR (25th–75th)')
        ax.plot(lags, q50, color='#2e86c1', ls=':', lw=1.4, label='Cross-Pair Median')

    if 'ALL' in ll_corr_df.index.get_level_values('Series'):
        corr_panel = ll_corr_df['coef'].xs('ALL', level='Series').reindex(corr_by_sec.columns).values
        pval_panel = ll_corr_df['pval'].xs('ALL', level='Series').reindex(corr_by_sec.columns).values
        ax.plot(lags, corr_panel, color='#c0392b', lw=2.3, zorder=5, label=f'Pooled Panel (ALL, DK $p < {alpha:g}$)')
        sig = pval_panel < alpha
    if sig.any():
        ax.scatter(lags[sig], corr_panel[sig], color='#c0392b', s=46, zorder=6)
    if (~sig).any():
        ax.scatter(
          lags[~sig], corr_panel[~sig], facecolors='white', edgecolors='#c0392b',
          s=44, lw=1.5, zorder=6, label=f'DK $p \\geq {alpha:g}$',
        )

    ax.set_xlabel('Lag (Trading Days: $X_{t-\\mathrm{lag}}$ vs. Forward Spot $r_{t \\to t+H-1}$)')
    ax.set_ylabel('Forward Correlation ($r$)')
    ax.set_title(title, fontsize=11.5, fontweight='bold')
    ax.legend(loc='upper right', fontsize=8.5, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, ls='--', alpha=0.35)
    sns.despine(ax=ax)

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
