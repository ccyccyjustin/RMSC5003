import numpy as np
import pandas as pd


def ewm_cov(
    df: pd.DataFrame,
    span: int = 120,
    min_periods: int = 60,
    max_missing: int = 22,
) -> pd.DataFrame:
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
    pd.DataFrame
        Rows indexed by (date, asset), one column per asset.
    """
    cov_df = df.ewm(span=span, min_periods=min_periods).cov()
    check_live = df.notna().rolling(window=max_missing, min_periods=1).max().to_numpy(dtype=bool)
    T, N = df.shape
    pair_mask = (check_live[:, :, None] & check_live[:, None, :]).reshape(T * N, N)
    return cov_df.where(pair_mask)


def to_cov_tensor(
    cov_u: pd.DataFrame | np.ndarray,
    dates: pd.DatetimeIndex,
    assets: list[str],
) -> np.ndarray:
    """Converts a (Date, Asset) x Asset MultiIndex DataFrame (or ndarray) to an aligned (T, M, M) array."""
    if isinstance(cov_u, np.ndarray):
        return cov_u
    T, M = len(dates), len(assets)
    idx = pd.MultiIndex.from_product([dates, assets])
    return cov_u.reindex(index=idx, columns=assets).to_numpy(dtype=float).reshape(T, M, M)