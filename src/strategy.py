"""FX pair construction, baseline carry strategies, and base-currency PC1-hedged sub-signals."""

import numpy as np
import pandas as pd
from fx_data import CONFIG as cfg
from volatility import to_cov_tensor


def remove_invalid_signal(sig, shift=1, end_dates=None):
    if shift < 0:
        raise ValueError("The holding-date offset must be non-negative")
    sig_clean = sig.copy()
    pred_dates = pd.Series(sig.index, index=sig.index).shift(-shift)
    for sec, sec_end in (cfg['END_DATE'] if end_dates is None else end_dates).items():
        if sec not in sig.columns:
            continue
        pred_delisted = pred_dates > pd.Timestamp(sec_end)
        sig_clean.loc[pred_delisted, sec] = np.nan
    return sig_clean


def create_pair_returns(
    df: pd.DataFrame,
    leg1: str | list[str] | None = None,
    base_ccy: str | None = None,
) -> pd.DataFrame:
    """Constructs all unique cross-pair spreads (CCY1 - CCY2) from a single-base panel."""
    df2 = df.copy()
    if base_ccy is not None:
        if base_ccy not in df:
            df2[base_ccy] = 0.0

    cols = [c for c in df2.columns if c != base_ccy] + [base_ccy]
    if leg1 is None:
        leg1 = cols
    elif not isinstance(leg1, list):
        leg1 = [leg1]

    pairs = {}
    for col1 in leg1:
        for col2 in cols:
            if (f'{col1}{col2}' in pairs) or (f'{col2}{col1}' in pairs) or (col1 == col2):
                continue
            pairs[f'{col1}{col2}'] = df2[col1] - df2[col2]

    return pd.DataFrame(pairs, index=df.index)


def map_pair_to_base(
    df: pd.DataFrame,
    base_ccy: str | None = None,
) -> pd.DataFrame:
    """Maps pair-level weights/exposures (CCY1CCY2) to net single-currency legs vs `base_ccy`."""
    ccys = []
    for col in df.columns:
        assert len(col) == 6, f"Expected 6-character pair column name, got '{col}'"
        for ccy in (col[:3], col[3:]):
            if ccy != base_ccy and ccy not in ccys:
                ccys.append(ccy)

    ccy_idx = {ccy: i for i, ccy in enumerate(ccys)}
    M = np.zeros((df.shape[1], len(ccys)), dtype=float)
    for p_i, col in enumerate(df.columns):
        ccy1, ccy2 = col[:3], col[3:]
        if ccy1 in ccy_idx:
            M[p_i, ccy_idx[ccy1]] += 1.0
        if ccy2 in ccy_idx:
            M[p_i, ccy_idx[ccy2]] -= 1.0

    vals = df.fillna(0.0).to_numpy(dtype=float) @ M
    valid_mask = (df.notna().to_numpy(dtype=float) @ np.abs(M)) > 0
    vals = np.where(valid_mask, vals, np.nan)
    return pd.DataFrame(vals, index=df.index, columns=ccys)


def get_base_pair_map(
    base_ccy: str,
    secs_list: list[str],
    secs_u_list: list[str],
) -> tuple[list[str], np.ndarray]:
    """Returns (pair_names, M_B) where r^{(B)} = r_u @ M_B and w_u = M_B @ w_B."""
    other_ccys = [c for c in secs_u_list if c != base_ccy]
    M_B = np.zeros((len(secs_list), len(other_ccys)), dtype=float)
    pair_names = []
    for col_i, c in enumerate(other_ccys):
        pair_names.append(f'{c}{base_ccy}')
        if c != 'USD':
            M_B[secs_list.index(c), col_i] += 1.0
        if base_ccy != 'USD':
            M_B[secs_list.index(base_ccy), col_i] -= 1.0
    return pair_names, M_B


def macd(df: pd.DataFrame, win: int) -> pd.DataFrame:
    """Simple moving-average convergence/divergence indicator."""
    fast = df.rolling(win, min_periods=win // 3).mean()
    slow = df.rolling(win * 3, min_periods=win).mean()
    return fast - slow


def zscore(df: pd.DataFrame, win: int) -> pd.DataFrame:
    """Simple moving-average convergence/divergence indicator."""
    mu = df.ewm(span=win, min_periods=win//3).mean()
    sigma = df.ewm(span=win, min_periods=win//3).std()
    z = (df - mu) / sigma
    z = z[df.ffill(limit=win//3).notna()]
    return z


def stitch_rate_carries(
    ois_carry: pd.DataFrame,
    libor_carry: pd.DataFrame,
    dr_carry: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
  """Stitches OIS -> LIBOR -> Deposit pair carries with stitch-free 1-day differencing.

  Taking `.diff()` *within* each rate source before `combine_first()` eliminates
  artificial level jumps on source switchover days (637 pair-days, median 5.5 bps,
  up to 79 bps) that otherwise contaminate rolling differences and MACD signals.
  """
  carry_stitch = ois_carry.combine_first(libor_carry).combine_first(dr_carry)
  data_source = (
      (ois_carry * 0.0 + 1.0)
      .combine_first(libor_carry * 0.0 + 2.0)
      .combine_first(dr_carry * 0.0 + 3.0)
  )
  diff_clean = (
      ois_carry.diff()
      .combine_first(libor_carry.diff())
      .combine_first(dr_carry.diff())
  )
  switchover_mask = data_source.diff().abs() > 0
  switchover_jumps_bps = carry_stitch.diff().where(switchover_mask) * 100.0
  normal_diff_bps = carry_stitch.diff().where(~switchover_mask) * 100.0

  return {
      'carry_stitch': carry_stitch,
      'data_source': data_source,
      'diff_clean': diff_clean,
      'switchover_mask': switchover_mask,
      'switchover_jumps_bps': switchover_jumps_bps,
      'normal_diff_bps': normal_diff_bps,
  }


def norm_pt_vol(w_u, cov_u, secs, target_vol=0.1):
    S_tensor = to_cov_tensor(cov_u, w_u.index, secs)
    daily_target = target_vol / np.sqrt(252.0)
    w_vals = w_u.to_numpy(dtype=float, copy=True)

    for t in range(len(w_u)):
        w_t = w_vals[t]
        S_u = S_tensor[t]
        cov_live = np.isfinite(np.diag(S_u))
        w_fin = np.isfinite(w_t)
        held = w_fin  # & (w_t != 0.0)

        if not held.any() or np.any(held & ~cov_live):
            w_vals[t] = np.nan
            continue
        S_sub = S_u[np.ix_(held, held)]
        if not np.isfinite(S_sub).all():
            w_vals[t] = np.nan
            continue

        p_var = float(w_t[held] @ S_sub @ w_t[held])
        if p_var > 1e-16:
            scale = daily_target / np.sqrt(p_var)
            # Live assets without carry (e.g. EUR pre-1999) get 0.0; disabled assets stay NaN
            w_vals[t] = np.where(cov_live, np.where(w_fin, w_t * scale, 0.0), np.nan)
        else:
            w_vals[t] = np.nan

    w_u = pd.DataFrame(w_vals, index=w_u.index, columns=secs)
    return w_u


def build_baseline_carry_signal(
    sig_raw: pd.DataFrame,
    secs: list[str],
    cov_u: pd.DataFrame | np.ndarray | None = None,
    target_vol: float | None = None,
    base_ccy: str = 'USD',
) -> pd.DataFrame:
    """Cross-sectional rank-demeaned all-pair FX carry signal with disabled-asset handling."""
    l1 = sig_raw.abs().sum(min_count=1, axis=1)
    sig_pair = sig_raw.div(l1, axis=0)
    w_u = map_pair_to_base(sig_pair, base_ccy=base_ccy).reindex(columns=secs)

    if cov_u is not None and target_vol is not None:
        w_u = norm_pt_vol(w_u, cov_u, secs, target_vol)
    return w_u


def rolling_mvo(
    carry_df: pd.DataFrame,
    cov_secs_df: pd.DataFrame,
    secs_list: list[str],
    win: int = 780,
    mu_win = None,
    min_cov_days: int = 1,
    shrink_off_diag: float = 0.0,
    ann_factor: float = 252.0,
    tradable_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Strictly causal rolling MVO in (n-1) CCY/USD space using raw carry wrt USD and `cov_secs`.

    Parameters
    ----------
    carry_df : DataFrame
        Annualized CCY/USD carry forecast (raw wrt USD, not demeaned).
    cov_secs_df : DataFrame
        Causal covariance tensor with MultiIndex (date, sec) and columns `secs_list`.
    secs_list : list[str]
        Non-USD currency tickers.
    win : int, default 780
        History window for the minimum covariance observation check; the solve uses the current EWMA matrix.
    mu_win : int | None, default None
        Trailing window for averaging carry forecast (defaults to `win`; use 1 for today's carry).
    min_cov_days : int, default 1
        Minimum valid `cov_secs` days inside `win` required for a currency to be active
        (note `cov_secs` already enforces `MIN_COV_OBS = 60`).
    shrink_off_diag : float, default 0.0
        Weight on the independent-currency covariance target (0.0 uses the empirical covariance).
    ann_factor : float, default 252.0
        Trading days per year to annualize daily `cov_secs`.
    tradable_df : DataFrame | None
        Boolean mask of currently tradable currencies on each date (handles DEM -> EUR cleanly).
    """
    if mu_win is None:
        mu_win = win

    dates = carry_df.index
    n_dates, n_secs = len(dates), len(secs_list)

    carry_clean = carry_df[secs_list].astype(float)
    if tradable_df is not None:
        trad_mask = tradable_df[secs_list].reindex(dates).fillna(False).to_numpy(dtype=bool)
    else:
        trad_mask = carry_clean.notna().to_numpy(dtype=bool)

    if mu_win > 1:
        mu_roll = carry_clean.rolling(mu_win, min_periods=1).mean()
    else:
        mu_roll = carry_clean
    mu_mat = mu_roll.to_numpy(dtype=float)

    # Align causal cov_secs to (T, N, N)
    cov_aligned = cov_secs_df.reindex(
        pd.MultiIndex.from_product([dates, secs_list]), columns=secs_list
    )
    cov_3d = cov_aligned.to_numpy(dtype=float).reshape(n_dates, n_secs, n_secs)

    diag_cnt = (
        pd.DataFrame(
            np.isfinite(np.diagonal(cov_3d, axis1=1, axis2=2)).astype(float), index=dates
        )
        .rolling(win, min_periods=1)
        .sum()
        .to_numpy(dtype=float)
    )

    w_arr = np.full((n_dates, n_secs), np.nan, dtype=float)
    min_req = min(min_cov_days, win)

    for t in range(n_dates):
        mu_t = mu_mat[t]
        S_t = cov_3d[t]
        diag_t = np.diag(S_t)
        active = np.where(
            trad_mask[t]
            & np.isfinite(mu_t)
            & np.isfinite(diag_t)
            & (diag_t > 1e-12)
            & (diag_cnt[t] >= min_req)
        )[0]
        if len(active) < 2:
            continue

        S_sub = S_t[np.ix_(active, active)]
        if not np.all(np.isfinite(S_sub)):
            active = active[np.all(np.isfinite(S_sub), axis=1)]
            if len(active) < 2:
                continue
            S_sub = S_t[np.ix_(active, active)]

        # Annualize & project to PSD (safe across unequal pair histories during DEM -> EUR transition)
        S_ann = 0.5 * (S_sub + S_sub.T) * ann_factor
        evals, evecs = np.linalg.eigh(S_ann)
        floor_var = max(float(np.median(np.diag(S_ann))) * 1e-4, 1e-6)
        S_psd = (evecs * np.maximum(evals, floor_var)) @ evecs.T

        # Base-currency-invariant "uncorrelated currencies" target in CCY/USD space:
        # S_indep = diag(v_1..v_m) + v_USD * 11^T
        m = len(active)
        n = m + 1
        d = np.diag(S_psd)

        # Full n x n pairwise variance matrix P (index 0 = USD, 1..m = active non-USD)
        P = np.zeros((n, n))
        P[0, 1:] = d
        P[1:, 0] = d
        P[1:, 1:] = d[:, None] + d[None, :] - 2.0 * S_psd
        np.fill_diagonal(P, 0.0)

        # Solve P_ij = v_i + v_j (i != j) in closed form (strictly numeraire-invariant)
        v = (P.sum(axis=1) - P.sum() / (2.0 * (n - 1))) / (n - 2)
        v = np.maximum(v, max(float(np.median(v)) * 0.1, 1e-6))

        S_target = np.diag(v[1:]) + v[0] * np.ones((m, m))
        S_reg = (1.0 - shrink_off_diag) * S_psd + shrink_off_diag * S_target

        wu = np.linalg.solve(S_reg, mu_t[active])
        if np.all(np.isfinite(wu)) and np.linalg.norm(wu) > 1e-12:
            w_arr[t, active] = wu

    return pd.DataFrame(w_arr, index=dates, columns=secs_list)


def build_signals(
    rets_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    vol_span: int = 60,
    min_vol_obs: int = 20,
    pca_window: int = 252,
    min_pca_obs: int = 60,
) -> dict[str, pd.DataFrame]:
    """Constructs the original 4 point-in-time close-t pair-level signal variants.

    Portfolio daily PnL for any strategy is computed uniformly as:
        pnl = (sig.shift(1) * rets_df).sum(axis=1)

    Returns
    -------
    dict[str, pd.DataFrame]
        1. '1. Raw Signal': Unit-leverage raw signal across active assets.
        2. '2. Equal-Vol Signal': Inverse-volatility weighted raw signal.
        3. '3. PC1-Hedged Signal': Cross-sectional signal orthogonal to rolling PC1 of `rets_df`.
        4. '4. PC1-Hedged Equal-Vol Signal': PC1-hedged signal scaled by inverse PC1-hedged
           asset volatility and re-orthogonalized against PC1.
    """
    raw_sig_t = sig_df.reindex(index=rets_df.index, columns=rets_df.columns).ffill(limit=2)
    vol_t = rets_df.ewm(span=vol_span, min_periods=min_vol_obs).std()
    valid_t = raw_sig_t.notna() & (raw_sig_t != 0) & vol_t.notna() & (vol_t > 1e-6)
    s_raw = raw_sig_t.where(valid_t, 0.0)

    # 1. Raw signal (unit gross exposure)
    sig_1 = s_raw.div(s_raw.abs().sum(axis=1).replace(0, np.nan), axis=0)

    # 2. Equal-vol signal (inverse volatility weighted)
    inv_vol_t = (1.0 / vol_t).where(valid_t, 0.0)
    w2 = s_raw * inv_vol_t
    sig_2 = w2.div(w2.abs().sum(axis=1).replace(0, np.nan), axis=0)

    # 3 & 4. Rolling PCA PC1-hedged cross-sectional signals (strictly <= close t)
    r_arr = rets_df.values
    w_raw_arr = s_raw.values
    valid_arr = valid_t.values
    n_days, n_assets = r_arr.shape

    w3_arr = np.full((n_days, n_assets), np.nan)
    w4_arr = np.full((n_days, n_assets), np.nan)

    for t in range(min_pca_obs - 1, n_days):
        active_cols = np.where(valid_arr[t])[0]
        if len(active_cols) < 2:
            continue

        start = max(0, t - pca_window + 1)
        win_r = r_arr[start : t + 1][:, active_cols]
        good_rows = np.isfinite(win_r).all(axis=1)
        if good_rows.sum() < min_pca_obs:
            continue
        win_clean = win_r[good_rows]

        cov = np.cov(win_clean, rowvar=False, ddof=1)
        if cov.ndim == 0:
            continue
        eigvals, eigvecs = np.linalg.eigh(cov)
        v1 = eigvecs[:, -1]
        lambda1 = max(float(eigvals[-1]), 0.0)

        # 3. Project active raw signal orthogonal to PC1 loading vector v1
        w_act = w_raw_arr[t, active_cols]
        w_hedged = w_act - np.dot(v1, w_act) * v1
        l1_3 = np.sum(np.abs(w_hedged))
        if l1_3 > 1e-12:
            w3_arr[t, :] = 0.0
            w3_arr[t, active_cols] = w_hedged / l1_3

        # 4. Scale by inverse PC1-hedged asset volatility and re-orthogonalize against v1
        hedged_vol = np.sqrt(np.maximum(np.diag(cov) - lambda1 * (v1**2), 1e-12))
        w_eq_hedged = w_hedged / hedged_vol
        w_eq_hedged = w_eq_hedged - np.dot(v1, w_eq_hedged) * v1
        l1_4 = np.sum(np.abs(w_eq_hedged))
        if l1_4 > 1e-12:
            w4_arr[t, :] = 0.0
            w4_arr[t, active_cols] = w_eq_hedged / l1_4

    sig_3 = pd.DataFrame(w3_arr, index=rets_df.index, columns=rets_df.columns)
    sig_4 = pd.DataFrame(w4_arr, index=rets_df.index, columns=rets_df.columns)

    return {
        '1. Raw Signal': sig_1,
        '2. Equal-Vol Signal': sig_2,
        '3. PC1-Hedged Signal': sig_3,
        '4. PC1-Hedged Equal-Vol Signal': sig_4,
    }


def build_single_base_hedged_signal(
    base_ccy: str,
    rets_u_df: pd.DataFrame,
    tot_u_df: pd.DataFrame,
    carry_df: pd.DataFrame,
    fl_df: pd.DataFrame,
    cov_u: pd.DataFrame | np.ndarray,
    secs_list: list[str],
    secs_u_list: list[str],
    vol_span: int = 60,
    vol_floor_ann: float = 0.04,
    hard_peg_ann: float = 0.005,
    target_vol: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pair_names, M_B = get_base_pair_map(base_ccy, secs_list, secs_u_list)

    r_spot_arr = rets_u_df[secs_list].fillna(0.0).to_numpy(float)
    r_tot_arr = tot_u_df[secs_list].fillna(0.0).to_numpy(float) #.combine_first(rets_u_df[secs_list])
    u_valid = rets_u_df[secs_list].notna().to_numpy(float)
    p_valid = (u_valid @ np.abs(M_B)) == np.sum(np.abs(M_B), axis=0)

    r_B_spot_df = pd.DataFrame(r_spot_arr @ M_B, index=rets_u_df.index, columns=pair_names).where(p_valid)
    r_B_tot_df = pd.DataFrame(r_tot_arr @ M_B, index=rets_u_df.index, columns=pair_names).where(p_valid)

    c_ext = carry_df[secs_list].ffill(limit=2).copy()
    c_ext['USD'] = 0.0
    carry_B_df = pd.DataFrame(
        {p: c_ext[p[:3]] - c_ext[p[3:]] for p in pair_names},
        index=carry_df.index,
    )

    vol_floor_daily = vol_floor_ann / np.sqrt(252.0)
    hard_peg_daily = hard_peg_ann / np.sqrt(252.0)
    daily_target = target_vol / np.sqrt(252.0)

    vol_raw_df = r_B_spot_df.ewm(span=vol_span, min_periods=20).std()
    vol_B_df = vol_raw_df.clip(lower=vol_floor_daily)

    T_len, N_p = r_B_tot_df.shape
    N_u = len(secs_list)
    w_B_arr = np.full((T_len, N_p), np.nan)
    w_u_arr = np.full((T_len, N_u), np.nan)

    S_tensor = to_cov_tensor(cov_u, rets_u_df.index, secs_list)
    l_B_arr = fl_df.reindex(rets_u_df.index)[base_ccy][secs_list].to_numpy(float)
    c_arr = carry_B_df.to_numpy(float)
    v_arr = vol_B_df.to_numpy(float)
    v_raw_arr = vol_raw_df.to_numpy(float)
    r_spot_ok = rets_u_df[secs_list].notna().to_numpy(bool)
    base_idx = secs_list.index(base_ccy) if base_ccy != 'USD' else None

    for t in range(60, T_len):
        l_t = l_B_arr[t]
        S_u = S_tensor[t]

        # Live securities: observed spot return, finite variance in S_u, finite loading in l_t
        live_u = r_spot_ok[t] & np.isfinite(np.diag(S_u)) & np.isfinite(l_t)
        if base_idx is not None and not live_u[base_idx]:
            continue
        if live_u.sum() < 2:
            continue
        S_u_live = S_u[np.ix_(live_u, live_u)]
        if not np.isfinite(S_u_live).all():
            continue

        pair_live = (np.abs(M_B[~live_u, :]).sum(axis=0) == 0) & p_valid[t]
        c_vals = c_arr[t]
        active = pair_live & np.isfinite(c_vals) & np.isfinite(v_raw_arr[t]) & (v_raw_arr[t] > hard_peg_daily)
        if active.sum() < 2:
            continue

        c_dm = c_vals[active] - np.mean(c_vals[active])
        s_act = np.sign(c_dm)
        s_act[s_act == 0] = 1.0
        sig_act = v_arr[t, active]

        M_B_act_live = M_B[np.ix_(live_u, active)]
        c_B = M_B_act_live.T @ (S_u_live @ l_t[live_u])
        c_tilde = c_B / sig_act
        ct_norm2 = float(np.dot(c_tilde, c_tilde))
        if ct_norm2 <= 1e-18:
            continue

        u_orth = s_act - (np.dot(c_tilde, s_act) / ct_norm2) * c_tilde
        w_act = u_orth / sig_act

        w_u_live = M_B_act_live @ w_act
        p_var = float(w_u_live @ S_u_live @ w_u_live)
        if p_var > 1e-16:
            scale = daily_target / np.sqrt(p_var)
            w_B_arr[t, pair_live] = 0.0
            w_B_arr[t, active] = w_act * scale
            w_u_arr[t, live_u] = w_u_live * scale

    w_B_df = pd.DataFrame(w_B_arr, index=tot_u_df.index, columns=pair_names)
    w_u_df = pd.DataFrame(w_u_arr, index=tot_u_df.index, columns=secs_list)
    return w_B_df, w_u_df, r_B_tot_df, vol_B_df


def build_all_base_hedged_signals(
    rets_u_df: pd.DataFrame,
    tot_u_df: pd.DataFrame,
    carry_df: pd.DataFrame,
    fl_df: pd.DataFrame,
    cov_u: pd.DataFrame,
    secs_list: list[str],
    secs_u_list: list[str],
    vol_span: int = 60,
    vol_floor_ann: float = 0.04,
    hard_peg_ann: float = 0.005,
    target_vol: float = 0.10,
) -> dict:
    """Constructs PC1-hedged equal-vol FX carry sub-signals for every base currency in `secs_u_list`."""
    tot_u_cont = tot_u_df[secs_list]#.combine_first(rets_u_df[secs_list])
    sub_w_B, sub_w_u, sub_r_B, sub_pnl, sub_pair_pnls = {}, {}, {}, {}, {}

    for B in secs_u_list:
        wB, wU, rB, _ = build_single_base_hedged_signal(
            base_ccy=B,
            rets_u_df=rets_u_df,
            tot_u_df=tot_u_cont,
            carry_df=carry_df,
            fl_df=fl_df,
            cov_u=cov_u,
            secs_list=secs_list,
            secs_u_list=secs_u_list,
            vol_span=vol_span,
            vol_floor_ann=vol_floor_ann,
            hard_peg_ann=hard_peg_ann,
            target_vol=target_vol,
        )
        sub_w_B[B] = wB
        sub_w_u[B] = wU
        sub_r_B[B] = rB
        sub_pnl[B] = (wU.shift(1) * tot_u_cont[secs_list]).sum(axis=1, min_count=1)
        sub_pair_pnls[B] = wB.shift(1) * rB

    return {
        'sub_w_B': sub_w_B,
        'sub_w_u': sub_w_u,
        'sub_r_B': sub_r_B,
        'sub_pnl_df': pd.DataFrame(sub_pnl),
        'sub_pair_pnls': sub_pair_pnls,
    }


def summarize_base_subsignals(
    sub_res: dict,
    f_tot_df: pd.DataFrame,
    secs_u_list: list[str],
    bt_start: str = '1989-01-30',
) -> pd.DataFrame:
    """Generates a verification table for all single-base PC1-hedged sub-signals."""
    rows = []
    sub_pnl_df = sub_res['sub_pnl_df']
    for B in secs_u_list:
        p = sub_pnl_df.loc[bt_start:, B].dropna()
        if len(p) < 252:
            rows.append({
                'Base': B, 'AnnRet (%)': np.nan, 'AnnVol (%)': np.nan, 'Sharpe': np.nan,
                'Corr w/ Own PC1': np.nan, 'Corr (ex-SNB)': np.nan,
                'Active PairVol Mean (%)': np.nan, 'Active PairVol CV': np.nan,
            })
            continue

        ann_ret = p.mean() * 252.0 * 100.0
        ann_vol = p.std(ddof=1) * np.sqrt(252.0) * 100.0
        sh = ann_ret / ann_vol
        c_own = p.corr(f_tot_df.loc[p.index, B])
        p_ex = p.drop(index=pd.Timestamp('2015-01-15'), errors='ignore')
        c_own_ex = p_ex.corr(f_tot_df.loc[p_ex.index, B])

        pv = sub_res['sub_pair_pnls'][B].loc[bt_start:].std(ddof=1) * np.sqrt(252.0) * 100.0
        pv_act = pv.drop(
            index=[x for x in pv.index if {x[:3], x[3:]} == {'EUR', 'DEM'}],
            errors='ignore',
        )
        pv_act = pv_act[pv_act > 0.1]
        rows.append({
            'Base': B,
            'AnnRet (%)': round(ann_ret, 2),
            'AnnVol (%)': round(ann_vol, 2),
            'Sharpe': round(sh, 3),
            'Corr w/ Own PC1': round(c_own, 4),
            'Corr (ex-SNB)': round(c_own_ex, 4),
            'Active PairVol Mean (%)': round(float(pv_act.mean()), 2) if len(pv_act) else np.nan,
            'Active PairVol CV': round(float(pv_act.std(ddof=1) / pv_act.mean()), 3) if len(pv_act) > 1 else np.nan,
        })
    return pd.DataFrame(rows).set_index('Base')
