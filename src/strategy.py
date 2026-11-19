"""FX pair construction, baseline carry strategies, and base-currency PC1-hedged sub-signals."""

import numpy as np
import pandas as pd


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

    cols = list(df2.columns)
    if leg1 is None:
        leg1 = cols
    elif not isinstance(leg1, list):
        leg1 = [leg1]

    pairs = {}
    for col1 in leg1:
        if base_ccy is not None:
            if col1 == base_ccy:
                continue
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


def build_baseline_carry_signal(
    pair_tot_df: pd.DataFrame,
    pair_carry_df: pd.DataFrame,
    secs: list[str],
    cov_u: np.ndarray | None = None,
    vol_span: int = 60,
    min_vol_obs: int = 20,
    target_vol: float | None = None,
    base_ccy: str = 'USD',
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Builds the cross-sectional rank-demeaned all-pair FX carry strategy.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (sig_pair_df, w_u_df): Pair-level weights and equivalent net CCY/USD weights.
        If `cov_u` and `target_vol` are provided, scales `w_u_df` (and `sig_pair_df`)
        point-in-time to ex-ante annualized volatility `target_vol`.
    """
    sig_raw = pair_carry_df.rank(pct=True, axis=1)
    sig_raw = sig_raw.sub(sig_raw.mean(axis=1), axis=0)
    vol_pair = pair_tot_df.ewm(span=vol_span, min_periods=min_vol_obs).std()
    valid_pair = sig_raw.notna() & (sig_raw != 0) & vol_pair.notna() & (vol_pair > 1e-6)
    s_base = sig_raw.where(valid_pair, 0.0)
    sig_pair = s_base.div(s_base.abs().sum(axis=1).replace(0, np.nan), axis=0)

    w_u = map_pair_to_base(sig_pair, base_ccy=base_ccy).reindex(columns=secs)

    if cov_u is not None and target_vol is not None:
        daily_target = target_vol / np.sqrt(252.0)
        w_vals = w_u.values.copy()
        s_vals = sig_pair.values.copy()
        for t in range(len(w_u)):
            w_t = w_vals[t]
            S_u = cov_u[t]
            if not (np.isfinite(w_t).any() and np.isfinite(S_u).all()):
                w_vals[t] = np.nan
                s_vals[t] = np.nan
                continue
            w_clean = np.nan_to_num(w_t, nan=0.0)
            p_var = float(w_clean @ S_u @ w_clean)
            if p_var > 1e-16:
                scale = daily_target / np.sqrt(p_var)
                w_vals[t] = w_clean * scale
                s_vals[t] = np.nan_to_num(s_vals[t], nan=0.0) * scale
            else:
                w_vals[t] = np.nan
                s_vals[t] = np.nan
        w_u = pd.DataFrame(w_vals, index=w_u.index, columns=secs)
        sig_pair = pd.DataFrame(s_vals, index=sig_pair.index, columns=sig_pair.columns)

    return sig_pair, w_u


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
    cov_u: np.ndarray,
    secs_list: list[str],
    secs_u_list: list[str],
    vol_span: int = 60,
    vol_floor_ann: float = 0.04,
    hard_peg_ann: float = 0.005,
    target_vol: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Builds a strictly point-in-time single-base FX carry sub-signal for `base_ccy`.

    1. Trades all active spot pairs CCY/base_ccy for CCY != base_ccy.
    2. Projects the demeaned equal-vol carry sign orthogonal to Cov_t(r^{(B)}, f_B)
       so realized PnL is uncorrelated with `base_ccy`'s PC1 factor.
    3. Applies a causal `vol_floor_ann` floor and `hard_peg_ann` filter to prevent
       leverage explosions on pegged crosses (e.g. DEMEUR post-1999, EURCHF 2011-2015).
    4. Scales ex-ante portfolio volatility to `target_vol`.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (w_B_df, w_u_df, r_B_tot_df, vol_B_df)
    """
    pair_names, M_B = get_base_pair_map(base_ccy, secs_list, secs_u_list)

    r_spot_arr = rets_u_df[secs_list].fillna(0.0).values
    r_tot_arr = tot_u_df[secs_list].combine_first(rets_u_df[secs_list]).fillna(0.0).values
    u_valid = rets_u_df[secs_list].notna().values.astype(float)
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
    w_B_arr = np.full((T_len, N_p), np.nan)

    l_B_arr = fl_df[base_ccy][secs_list].values
    c_arr = carry_B_df.values
    v_arr = vol_B_df.values
    v_raw_arr = vol_raw_df.values

    for t in range(60, T_len):
        l_t = l_B_arr[t]
        S_u = cov_u[t]
        if not (np.isfinite(l_t).all() and np.isfinite(S_u).all()):
            continue

        c_vals = c_arr[t]
        active = np.isfinite(c_vals) & np.isfinite(v_raw_arr[t]) & (v_raw_arr[t] > hard_peg_daily)
        if active.sum() < 2:
            continue

        c_dm = c_vals[active] - np.mean(c_vals[active])
        s_act = np.sign(c_dm)
        s_act[s_act == 0] = 1.0
        sig_act = v_arr[t, active]

        M_B_act = M_B[:, active]
        c_B = M_B_act.T @ (S_u @ l_t)
        c_tilde = c_B / sig_act
        ct_norm2 = float(np.dot(c_tilde, c_tilde))
        if ct_norm2 <= 1e-18:
            continue

        u_orth = s_act - (np.dot(c_tilde, s_act) / ct_norm2) * c_tilde
        w_act = u_orth / sig_act

        w_u_b = M_B_act @ w_act
        p_var = float(w_u_b @ S_u @ w_u_b)
        if p_var > 1e-16:
            scale = daily_target / np.sqrt(p_var)
            w_B_arr[t, :] = 0.0
            w_B_arr[t, active] = w_act * scale

    w_B_df = pd.DataFrame(w_B_arr, index=tot_u_df.index, columns=pair_names)
    w_u_df = pd.DataFrame(w_B_df.fillna(0.0).values @ M_B.T, index=tot_u_df.index, columns=secs_list)
    w_u_df = w_u_df.where(w_B_df.notna().any(axis=1), np.nan)
    return w_B_df, w_u_df, r_B_tot_df, vol_B_df


def build_all_base_hedged_signals(
    rets_u_df: pd.DataFrame,
    tot_u_df: pd.DataFrame,
    carry_df: pd.DataFrame,
    fl_df: pd.DataFrame,
    cov_u: np.ndarray,
    secs_list: list[str],
    secs_u_list: list[str],
    vol_span: int = 60,
    vol_floor_ann: float = 0.04,
    hard_peg_ann: float = 0.005,
    target_vol: float = 0.10,
) -> dict:
    """Constructs PC1-hedged equal-vol FX carry sub-signals for every base currency in `secs_u_list`."""
    tot_u_cont = tot_u_df[secs_list].combine_first(rets_u_df[secs_list])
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
            'Active PairVol Mean (%)': round(float(pv_act.mean()), 2),
            'Active PairVol CV': round(float(pv_act.std(ddof=1) / pv_act.mean()), 3),
        })
    return pd.DataFrame(rows).set_index('Base')
