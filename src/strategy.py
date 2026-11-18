import pandas as pd
import numpy as np

def create_pair_returns(df, base_ccy=None):
    df_pairs = pd.DataFrame()
    df2 = df.copy()

    if base_ccy is not None:
        df2[base_ccy] = 0.0

    cols = df2.columns
    cols_sort = sorted(cols)
    for (i, col1) in enumerate(cols_sort):
        for col2 in cols_sort[i+1:]:
            df_pairs[f'{col1}{col2}'] = df2[col1] - df2[col2]
    return df_pairs

def macd(df, win):
    fast = df.rolling(win, min_periods=win//3).mean()
    slow = df.rolling(win * 3, min_periods=win).mean()
    return fast - slow


def compute_pc1(
    rets_u: pd.DataFrame,
    window: int = 252,
    min_obs: int = 60,
    standardize: bool = False,
    anchor_sign: bool = True,
) -> tuple[pd.Series, pd.DataFrame | pd.Series, pd.Series | float]:
  """Computes the first principal component (PC1) and its asset loadings for `rets_u`.

  Parameters
  ----------
  rets_u : pd.DataFrame
      Daily asset return matrix (T x N), e.g., CCY/USD returns.
  window : int or None, default 252
      - If int: computes strictly point-in-time rolling PCA over trailing `[t - window + 1, t]`,
        and evaluates out-of-sample PC1 returns using `loadings.shift(1)`.
      - If None: computes static full-sample PCA on complete rows of `rets_u`.
  min_obs : int, default 60
      Minimum valid observations required in the trailing window (when `window` is int).
  standardize : bool, default False
      - False: PCA on sample covariance matrix.
      - True: PCA on sample correlation matrix (unit-variance standardized returns).
  anchor_sign : bool, default True
      Orients the unit eigenvector v1 so `sum(v1) >= 0` (meaning PC1 > 0 corresponds to
      broad CCY appreciation / USD depreciation) and preserves sign continuity across time.

  Returns
  -------
  pc1 : pd.Series
      PC1 factor return time series.
  loadings : pd.DataFrame or pd.Series
      Unit-norm PC1 eigenvector loadings v1 (DataFrame of shape T x N if rolling, Series if static).
  explained_var_ratio : pd.Series or float
      Proportion of total variance explained by PC1 (lambda_1 / sum(lambda_i)).
  """
  clean_df = rets_u.dropna(axis=1, how='all')
  cols = clean_df.columns
  n_days, n_assets = clean_df.shape

  r_arr = clean_df.values
  v1_arr = np.full((n_days, n_assets), np.nan)
  ev_ratio_arr = np.full(n_days, np.nan)

  prev_v1 = None
  prev_mask = None

  for t in range(min_obs - 1, n_days):
    start = max(0, t - window + 1)
    win = r_arr[start : t + 1]

    col_counts = np.isfinite(win).sum(axis=0)
    active = np.isfinite(r_arr[t]) & (col_counts >= min_obs)
    if active.sum() < 2:
      continue

    win_sub = win[:, active]
    good_rows = np.isfinite(win_sub).all(axis=1)
    if good_rows.sum() < min_obs:
      continue
    x = win_sub[good_rows]

    if standardize:
      stds = x.std(axis=0, ddof=1)
      if (stds <= 1e-12).any():
        continue
      x = (x - x.mean(axis=0)) / stds
    else:
      x = x - x.mean(axis=0)

    cov = np.cov(x, rowvar=False, ddof=1)
    if cov.ndim == 0:
      continue
    eigvals, eigvecs = np.linalg.eigh(cov)
    v1 = eigvecs[:, -1]

    if anchor_sign:
      if (
          prev_v1 is not None
          and prev_mask is not None
          and np.array_equal(prev_mask, active)
      ):
        if np.dot(prev_v1, v1) < 0:
          v1 = -v1
      elif np.sum(v1) < 0:
        v1 = -v1

    prev_v1 = v1
    prev_mask = active.copy()

    v1_arr[t, :] = 0.0
    v1_arr[t, active] = v1
    ev_ratio_arr[t] = float(eigvals[-1] / np.sum(eigvals))

  loadings_df = pd.DataFrame(v1_arr, index=clean_df.index, columns=cols)
  ev_ratio_s = pd.Series(
      ev_ratio_arr, index=clean_df.index, name='PC1_Explained_Var_Ratio'
  )

  if standardize:
    roll_std = clean_df.rolling(window, min_periods=min_obs).std().shift(1)
    r_eval = clean_df / roll_std
  else:
    r_eval = clean_df

  pc1_s = (loadings_df.shift(1) * r_eval).sum(axis=1, min_count=1)
  pc1_s.name = 'PC1'
  return pc1_s, loadings_df, ev_ratio_s