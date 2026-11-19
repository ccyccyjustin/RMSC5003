"""Causal volatility and covariance estimators for multi-currency FX portfolios."""

import numpy as np
import pandas as pd


def compute_ewm_cov_tensor(
    df: pd.DataFrame,
    span: int = 120,
    min_periods: int = 60,
) -> np.ndarray:
    """Computes a strictly point-in-time pairwise EWMA covariance tensor of shape (T, N, N).

    Parameters
    ----------
    df : pd.DataFrame
        Daily return panel of shape (T, N).
    span : int
        EWMA decay span in trading days.
    min_periods : int
        Minimum valid observations per asset before emitting a covariance matrix.

    Returns
    -------
    np.ndarray
        Causal covariance tensor of shape (T, N, N).
    """
    arr = df.values
    T, N = arr.shape
    alpha = 2.0 / (span + 1.0)
    cov_tensor = np.full((T, N, N), np.nan)

    w_sum = np.zeros(N)
    mean_v = np.zeros(N)
    w_pair = np.zeros((N, N))
    cov_m = np.zeros((N, N))
    obs_cnt = np.zeros(N, dtype=int)

    for t in range(T):
        x = arr[t]
        valid = np.isfinite(x)
        if not valid.any():
            continue

        obs_cnt[valid] += 1
        w_sum = (1.0 - alpha) * w_sum + valid.astype(float)
        mean_v = np.where(
            valid,
            mean_v + (np.where(valid, x, 0.0) - mean_v) / np.maximum(w_sum, 1.0),
            mean_v,
        )
        xc = np.where(valid, x - mean_v, 0.0)
        vm = valid.astype(float)
        both = np.outer(vm, vm)
        w_pair = (1.0 - alpha) * w_pair + both
        cov_m = np.where(
            both > 0,
            cov_m + (np.outer(xc, xc) - cov_m) / np.maximum(w_pair, 1.0),
            cov_m,
        )
        if (obs_cnt >= min_periods).sum() >= 2:
            cov_tensor[t] = cov_m

    return cov_tensor
