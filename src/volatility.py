"""Causal volatility and covariance estimators for multi-currency FX portfolios."""

import numpy as np
import pandas as pd


def ewm_cov(
    df: pd.DataFrame,
    span: int = 120,
    min_periods: int = 60,
    max_missing: int = 22,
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
    cov_df = df.ewm(span=span, min_periods=min_periods).cov()

    check_live = (
        df.notna()
        .rolling(window=max_missing, min_periods=1)
        .max()
        .to_numpy(dtype=bool)
    )

    T, N = df.shape
    pair_mask = (check_live[:, :, None] & check_live[:, None, :]).reshape(T * N, N)
    return cov_df.where(pair_mask)