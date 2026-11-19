import pandas as pd
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import seaborn as sns
import plot

def _nonneg_pc1(
    cov: np.ndarray,
    v_init: np.ndarray | None = None,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> tuple[np.ndarray, float]:
    """Solves max_{v >= 0, ||v||_2 = 1} v^T cov v via SLSQP with fast unconstrained path."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    total_var = float(np.sum(eigvals))

    v_unc = eigvecs[:, -1]
    if np.sum(v_unc) < 0:
        v_unc = -v_unc

    if np.all(v_unc >= 0):
        ev_ratio = float(eigvals[-1] / total_var) if total_var > 0 else np.nan
        return v_unc, ev_ratio

    n = cov.shape[0]
    if (
        v_init is not None
        and v_init.shape == (n,)
        and np.all(v_init >= 0)
        and np.linalg.norm(v_init) > 1e-8
    ):
        v0 = v_init / np.linalg.norm(v_init)
    else:
        v0 = np.maximum(v_unc, 0.0)
        norm_v0 = np.linalg.norm(v0)
        v0 = (v0 / norm_v0) if norm_v0 > 1e-8 else (np.ones(n) / np.sqrt(n))

    res = minimize(
        fun=lambda x: -float(x @ cov @ x),
        x0=v0,
        jac=lambda x: -2.0 * (cov @ x),
        bounds=[(0.0, 1.0)] * n,
        constraints={
            'type': 'eq',
            'fun': lambda x: float(np.dot(x, x)) - 1.0,
            'jac': lambda x: 2.0 * x,
        },
        method='SLSQP',
        options={'ftol': tol, 'maxiter': max_iter},
    )

    v = np.maximum(res.x, 0.0)
    norm_v = np.linalg.norm(v)
    v = (v / norm_v) if norm_v > 1e-12 else v0

    lam1_nn = float(v @ cov @ v)
    ev_ratio = (lam1_nn / total_var) if total_var > 0 else np.nan
    return v, ev_ratio


def nonneg_pc1_fast(
    cov: np.ndarray,
    v_init: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fast spectral-shift projected power iteration for non-negative PC1."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    total_var = float(np.sum(eigvals))

    v_unc = eigvecs[:, -1]
    if np.sum(v_unc) < 0:
        v_unc = -v_unc
    if np.all(v_unc >= 0):
        return v_unc, total_var

    n = cov.shape[0]
    shift = max(0.0, -float(np.min(cov))) + 1e-8
    cov_s = cov + shift * np.eye(n)
    if v_init is not None and len(v_init) == n and np.all(v_init >= 0) and np.linalg.norm(v_init) > 1e-8:
        v = v_init / np.linalg.norm(v_init)
    else:
        v = np.maximum(v_unc, 0.0)
        v = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-8 else np.ones(n) / np.sqrt(n)

    for _ in range(150):
        v_next = np.maximum(cov_s @ v, 0.0)
        nm = np.linalg.norm(v_next)
        v_next = v_next / nm if nm > 1e-12 else np.ones(n) / np.sqrt(n)
        if np.linalg.norm(v_next - v) < 1e-10:
            return v_next, total_var
        v = v_next
    return v, total_var


def compute_pc1(
    rets_u: pd.DataFrame,
    window: int = 780,
    min_obs: int = 260,
    standardize: bool = True,
    vol_span: int = 260,
    min_vol_obs: int = 65,
    target_vol: float | None = 0.10,
    ewm: bool = True,
    z_clip: float = 5.0,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Computes point-in-time rolling PC1 on volatility-homogenized returns Z_t = r_t / vol_{t-1}."""
    clean_df = rets_u.dropna(axis=1, how='all')
    cols = clean_df.columns
    n_days, n_assets = clean_df.shape

    if standardize:
        vol_daily = clean_df.ewm(span=vol_span, min_periods=min_vol_obs).std()
        pca_input = (clean_df / vol_daily.shift(1)).clip(-z_clip, z_clip)
    else:
        vol_daily = None
        pca_input = clean_df

    v1_arr = np.full((n_days, n_assets), np.nan)
    ev_ratio_arr = np.full(n_days, np.nan)
    r_arr = pca_input.values

    alpha = 2.0 / (window + 1.0)
    full_weights = (1.0 - alpha) ** np.arange(window)[::-1] if ewm else np.ones(window)
    prev_v1_full = None

    for t in range(min_obs - 1, n_days):
        start = max(0, t - window + 1)
        win = r_arr[start : t + 1]
        w_vec = full_weights[-win.shape[0] :]

        col_counts = np.isfinite(win).sum(axis=0)
        active = col_counts >= min_obs
        if active.sum() < 2:
            continue

        x = win[:, active]
        valid_mask = np.isfinite(x)
        w_mat = np.where(valid_mask, w_vec[:, None], 0.0)
        w_sum = w_mat.sum(axis=0)

        mean_x = np.nansum(x * w_mat, axis=0) / w_sum
        x_centered = x - mean_x

        x_zero = np.where(valid_mask, x_centered, 0.0)
        valid_f = valid_mask.astype(float)
        w_pair_sum = (valid_f * w_vec[:, None]).T @ valid_f
        if (w_pair_sum <= 0).any():
            continue
        cov = ((x_zero * w_vec[:, None]).T @ x_zero) / w_pair_sum

        if standardize:
            d = np.sqrt(np.maximum(np.diag(cov), 1e-12))
            cov = cov / np.outer(d, d)
            np.fill_diagonal(cov, 1.0)

        v_prev_act = prev_v1_full[active] if prev_v1_full is not None else None
        v1, total_var = nonneg_pc1_fast(cov, v_init=v_prev_act)
        lam1_nn = float(v1 @ cov @ v1)
        ev_ratio = (lam1_nn / total_var) if total_var > 0 else np.nan

        v1_full = np.zeros(n_assets)
        v1_full[active] = v1
        prev_v1_full = v1_full
        v1_arr[t, :] = v1_full
        ev_ratio_arr[t] = ev_ratio

    raw_loadings_df = pd.DataFrame(v1_arr, index=clean_df.index, columns=cols)
    ev_ratio_s = pd.Series(ev_ratio_arr, index=clean_df.index, name='PC1_Explained_Var_Ratio')

    if standardize:
        scale = (target_vol / np.sqrt(252.0)) if target_vol is not None else 1.0
        loadings_df = raw_loadings_df.div(vol_daily.replace(0, np.nan), axis=1) * scale
    else:
        loadings_df = raw_loadings_df

    pc1_s = (loadings_df.shift(1) * clean_df).sum(axis=1, min_count=1)
    pc1_s.name = 'PC1'
    return pc1_s, loadings_df, raw_loadings_df, ev_ratio_s


def load_factor_loadings(
    path: str,
    target_index: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Cleanly loads the 2-level MultiIndex `factor_loadings.csv` without dropping row 0."""
    raw = pd.read_csv(path, header=[0, 1])
    df = raw.iloc[:, 1:].copy()
    df.index = pd.to_datetime(raw.iloc[:, 0])
    df.index.name = 'Date'
    if target_index is not None:
        df = df.reindex(target_index)
    return df


def compute_factor_returns(
    fl_df: pd.DataFrame,
    ret_u_df: pd.DataFrame,
    secs: list[str],
    secs_u: list[str],
) -> pd.DataFrame:
    """Computes point-in-time factor return series f_c(t) = l_{c, t-1}^T r_{u, t}."""
    return pd.DataFrame({
        c: (fl_df[c][secs].shift(1) * ret_u_df[secs]).sum(axis=1, min_count=1)
        for c in secs_u
    })


def decompose_to_factors(
    w_u_df: pd.DataFrame,
    fl_df: pd.DataFrame,
    secs: list[str],
    secs_u: list[str],
) -> pd.DataFrame:
    """Decomposes CCY/USD weights w_{u, t} into minimum-norm factor weights beta_t = pinv(L_t) @ w_{u, t}.

    Because rank(L_t) = N, L_t @ beta_t == w_{u, t} holds identically, guaranteeing
    100% daily PnL explanation: sum_c beta_{c, t-1} * f_{c, t} == PnL_t.
    """
    L_all = np.stack([fl_df[c][secs].values for c in secs_u], axis=2)  # (T, N, K)
    W_all = w_u_df[secs].values
    beta_arr = np.full((len(w_u_df), len(secs_u)), np.nan)

    for t in range(len(w_u_df)):
        w_t, L_t = W_all[t], L_all[t]
        if not np.isfinite(w_t).any():
            continue
        act = np.isfinite(w_t) & np.isfinite(L_t).any(axis=1)
        if act.sum() < 2:
            continue
        w_sub = np.nan_to_num(w_t[act], nan=0.0)
        L_sub = np.nan_to_num(L_t[act], nan=0.0)
        beta_arr[t] = np.linalg.pinv(L_sub, rcond=1e-10) @ w_sub

    return pd.DataFrame(beta_arr, index=w_u_df.index, columns=secs_u)


def compute_exante_factor_rc(
    w_u_df: pd.DataFrame,
    fl_df: pd.DataFrame,
    cov_u: np.ndarray,
    secs: list[str],
    secs_u: list[str],
    beta_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Computes daily point-in-time ex-ante PC1 factor variance share (%) for a strategy."""
    if beta_df is None:
        beta_df = decompose_to_factors(w_u_df, fl_df, secs, secs_u)

    L_all = np.stack([fl_df[c][secs].values for c in secs_u], axis=2)
    B_all = beta_df[secs_u].values
    rc_arr = np.full((len(w_u_df), len(secs_u)), np.nan)

    for t in range(len(w_u_df)):
        b_t, L_t, S_u = B_all[t], L_all[t], cov_u[t]
        if not (np.isfinite(b_t).all() and np.isfinite(L_t).all() and np.isfinite(S_u).all()):
            continue
        S_f = L_t.T @ S_u @ L_t
        rc = b_t * (S_f @ b_t)
        tot = float(np.sum(rc))
        if tot > 1e-18:
            rc_arr[t] = rc / tot * 100.0

    return pd.DataFrame(rc_arr, index=w_u_df.index, columns=secs_u)


def compute_factor_exposure_table(
    pnl_s: pd.Series,
    beta_df: pd.DataFrame,
    f_tot_df: pd.DataFrame,
    secs_u: list[str],
    bt_start: str = '1989-01-30',
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Computes exact factor PnL reconstruction diagnostics and realized Euler variance shares."""
    sub_pnl = pnl_s.loc[bt_start:].dropna()
    sub_contrib = (beta_df.shift(1) * f_tot_df[secs_u]).loc[sub_pnl.index]
    pnl_recon = sub_contrib.sum(axis=1, min_count=1)

    err_max = float((sub_pnl - pnl_recon).abs().max())
    r2_recon = float(
        1.0
        - ((sub_pnl - pnl_recon) ** 2).sum()
        / ((sub_pnl - sub_pnl.mean()) ** 2).sum()
    )

    sub_f = f_tot_df.loc[sub_pnl.index]
    tot_var = float(sub_pnl.var(ddof=1))

    rows = []
    for c in secs_u:
        c_pnl = sub_contrib[c].fillna(0.0)
        var_share = float(np.cov(c_pnl, sub_pnl, ddof=1)[0, 1] / tot_var * 100.0)
        corr_f = float(sub_pnl.corr(sub_f[c]))
        standalone_vol = float(c_pnl.std(ddof=1) * np.sqrt(252.0) * 100.0)
        cum_ret = float(c_pnl.sum() * 100.0)
        mean_beta = float(beta_df.loc[sub_pnl.index, c].mean())
        rows.append({
            'Factor': c,
            'Mean_Beta': round(mean_beta, 4),
            'Cum_PnL_Contrib (%)': round(cum_ret, 2),
            'Standalone_Vol (%)': round(standalone_vol, 2),
            'Realized_Var_Share (%)': round(var_share, 2),
            'Corr(PnL, Factor)': round(corr_f, 4),
        })

    table = pd.DataFrame(rows).set_index('Factor')
    diagnostics = {
        'max_recon_error': err_max,
        'r2_recon': r2_recon,
        'total_pnl_pct': float(sub_pnl.sum() * 100.0),
        'sum_contrib_pct': float(table['Cum_PnL_Contrib (%)'].sum()),
        'sum_var_share_pct': float(table['Realized_Var_Share (%)'].sum()),
    }
    return table, diagnostics


def compute_pnl_factor_corr_table(
    pnl_dict: dict[str, pd.Series],
    f_tot_df: pd.DataFrame,
    secs_u: list[str],
    bt_start: str = '1989-01-30',
) -> pd.DataFrame:
    """Computes realized PnL correlation of each strategy against every PC1 factor."""
    rows = []
    for strat_name, pnl_s in pnl_dict.items():
        p = pnl_s.loc[bt_start:].dropna()
        f_sub = f_tot_df.loc[p.index, secs_u]
        corrs = {c: round(float(p.corr(f_sub[c])), 4) for c in secs_u}
        vals = np.array(list(corrs.values()), dtype=float)
        corrs['Mean |Corr|'] = round(float(np.mean(np.abs(vals))), 4)
        corrs['Max |Corr|'] = round(float(np.max(np.abs(vals))), 4)
        row = {'Strategy': strat_name, **corrs}
        rows.append(row)
    return pd.DataFrame(rows).set_index('Strategy')


def solve_erc(
    cov: np.ndarray,
    reg: float = 1e-5,
    y_init: np.ndarray | None = None,
) -> np.ndarray:
    """Fast damped-Newton + L-BFGS-B solver for Spinu's strictly convex Risk Parity (ERC) problem."""
    K = cov.shape[0]
    S = 0.5 * (cov + cov.T)
    diag_scale = max(float(np.mean(np.diag(S))), 1e-12)
    S_reg = S + reg * diag_scale * np.eye(K)

    if y_init is not None and len(y_init) == K and np.all(y_init > 1e-7):
        y0 = y_init.copy()
    else:
        y0 = 1.0 / np.sqrt(np.maximum(np.diag(S_reg), 1e-12))
    y0 /= np.sqrt(float(y0 @ S_reg @ y0))
    inv_K = 1.0 / K

    y = y0
    for _ in range(25):
        Sy = S_reg @ y
        g = Sy - inv_K / y
        if np.linalg.norm(g, np.inf) < 1e-10:
            break
        H = S_reg + np.diag(inv_K / (y * y))
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break

        alpha_s = 1.0
        while np.any(y + alpha_s * step <= 1e-10) and alpha_s > 1e-6:
            alpha_s *= 0.5
        obj_curr = 0.5 * float(y @ Sy) - inv_K * float(np.sum(np.log(y)))
        while alpha_s > 1e-6:
            y_new = y + alpha_s * step
            obj_new = 0.5 * float(y_new @ (S_reg @ y_new)) - inv_K * float(np.sum(np.log(y_new)))
            if obj_new <= obj_curr + 1e-12:
                y = y_new
                break
            alpha_s *= 0.5
        else:
            break

    if np.linalg.norm(S_reg @ y - inv_K / y, np.inf) > 1e-6:
        res = minimize(
            fun=lambda x: 0.5 * float(x @ S_reg @ x) - inv_K * float(np.sum(np.log(x))),
            x0=y,
            jac=lambda x: (S_reg @ x) - inv_K / x,
            bounds=[(1e-8, None)] * K,
            method='L-BFGS-B',
            options={'ftol': 1e-13, 'maxiter': 200},
        )
        y = np.maximum(res.x, 1e-8)

    return y / np.sqrt(float(y @ S_reg @ y))


def build_multibase_and_factor_rp(
    sub_w_u: dict[str, pd.DataFrame],
    fl_df: pd.DataFrame,
    cov_u: np.ndarray,
    secs: list[str],
    secs_u: list[str],
    target_vol: float = 0.10,
    reg_sub: float = 1e-4,
    reg_fac: float = 1e-5,
) -> dict[str, pd.DataFrame]:
    """Combines all single-base sub-signals via two-layer causal Risk Parity (ERC).

    Layer 1 (Step 3A — Multi-Base ERC):
        Solves Spinu ERC across all active single-base sub-signals on day t so every
        active base currency sub-signal contributes identical ex-ante variance share.
    Layer 2 (Step 3B — PC1 Factor Risk Parity Overlay):
        Decomposes the Layer 1 portfolio into factor directions d_t = sign(pinv(L_t) w_3A)
        and solves signed Spinu ERC across all K PC1 factors in `fl_df`, returning
        w_3B = L_t @ beta_3B scaled to `target_vol` with exact 1/K ex-ante factor risk parity.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys:
        - 'w_erc_base': CCY/USD execution weights for Step 3A
        - 'w_factor_rp': CCY/USD execution weights for Step 3B
        - 'beta_erc_base': Exact factor weights for Step 3A (pinv(L_t) @ w_3A)
        - 'beta_factor_rp': Exact factor weights for Step 3B (L_t @ beta_3B == w_3B)
        - 'alpha_sub': Normalized Layer 1 sub-signal weights (%)
        - 'alpha_sub_raw': Scaled Layer 1 sub-signal weights (sum_B alpha_raw_B * w_sub_B == w_3A)
        - 'rc_sub_3a': Ex-ante base sub-signal risk share (%) for Step 3A
        - 'rc_fac_3a': Ex-ante PC1 factor risk share (%) for Step 3A
        - 'rc_fac_3b': Ex-ante PC1 factor risk share (%) for Step 3B
    """
    idx = next(iter(sub_w_u.values())).index
    T, N, K = len(idx), len(secs), len(secs_u)

    W_sub_all = np.stack([sub_w_u[B][secs].values for B in secs_u], axis=2)  # (T, N, K)
    L_all = np.stack([fl_df[c][secs].values for c in secs_u], axis=2)        # (T, N, K)

    w_erc_base = np.full((T, N), np.nan)
    w_fac_rp = np.full((T, N), np.nan)
    beta_3a_arr = np.full((T, K), np.nan)
    beta_3b_arr = np.full((T, K), np.nan)
    alpha_arr = np.full((T, K), np.nan)
    alpha_raw_arr = np.full((T, K), np.nan)
    rc_sub_3a = np.full((T, K), np.nan)
    rc_fac_3a = np.full((T, K), np.nan)
    rc_fac_3b = np.full((T, K), np.nan)

    daily_target = target_vol / np.sqrt(252.0)
    prev_alpha = None
    prev_y_fac = None

    for t in range(60, T):
        W_t, L_t, S_u = W_sub_all[t], L_all[t], cov_u[t]
        if not (np.isfinite(L_t).all() and np.isfinite(S_u).all()):
            continue

        # Identify active base sub-signals on day t (handles e.g. missing EUR carry pre-1999 or DEM 2002-2009)
        active_k = [
            k for k in range(K)
            if np.isfinite(W_t[:, k]).all() and float(np.sum(np.abs(W_t[:, k]))) > 1e-12
        ]
        if len(active_k) < 3:
            continue

        # --- Layer 1: Equal Risk Contribution across active base-currency sub-signals ---
        W_use = W_t[:, active_k]
        S_sub = W_use.T @ S_u @ W_use
        if np.any(np.diag(S_sub) <= 1e-16):
            continue

        y_init_a = prev_alpha if (prev_alpha is not None and len(prev_alpha) == len(active_k)) else None
        alpha_t = solve_erc(S_sub, reg=reg_sub, y_init=y_init_a)
        prev_alpha = alpha_t

        rc_sub = alpha_t * (S_sub @ alpha_t)
        rc_sub_3a[t, active_k] = rc_sub / float(np.sum(rc_sub)) * 100.0
        alpha_arr[t, active_k] = alpha_t / float(np.sum(alpha_t)) * 100.0

        w_comb = W_use @ alpha_t
        p_vol_comb = np.sqrt(max(float(w_comb @ S_u @ w_comb), 1e-16))
        scale_3a = daily_target / p_vol_comb
        w_comb *= scale_3a

        w_erc_base[t] = w_comb
        alpha_raw_arr[t, active_k] = alpha_t * scale_3a

        L_pinv = np.linalg.pinv(L_t, rcond=1e-10)
        S_f = L_t.T @ S_u @ L_t
        b3a = L_pinv @ w_comb
        beta_3a_arr[t] = b3a
        rc_f_3a = b3a * (S_f @ b3a)
        rc_fac_3a[t] = rc_f_3a / float(np.sum(rc_f_3a)) * 100.0

        # --- Layer 2: Equal Risk Exposure across all K PC1 factors in `fl_df` ---
        signs = np.where(b3a >= 0.0, 1.0, -1.0)
        if np.all(signs == signs[0]):
            signs[int(np.argmin(np.abs(b3a)))] *= -1.0

        S_f_signed = (signs[:, None] * S_f) * signs[None, :]
        y_init_f = prev_y_fac if (prev_y_fac is not None and len(prev_y_fac) == K) else None
        y_fac = solve_erc(S_f_signed, reg=reg_fac, y_init=y_init_f)
        prev_y_fac = y_fac

        b3b_raw = signs * y_fac
        w_rp = L_t @ b3b_raw
        p_var_rp = float(w_rp @ S_u @ w_rp)
        if p_var_rp > 1e-16:
            scale_rp = daily_target / np.sqrt(p_var_rp)
            w_rp *= scale_rp
            b3b = b3b_raw * scale_rp

            w_fac_rp[t] = w_rp
            beta_3b_arr[t] = b3b
            rc_f_3b = b3b * (S_f @ b3b)
            rc_fac_3b[t] = rc_f_3b / float(np.sum(rc_f_3b)) * 100.0

    return {
        'w_erc_base': pd.DataFrame(w_erc_base, index=idx, columns=secs),
        'w_factor_rp': pd.DataFrame(w_fac_rp, index=idx, columns=secs),
        'beta_erc_base': pd.DataFrame(beta_3a_arr, index=idx, columns=secs_u),
        'beta_factor_rp': pd.DataFrame(beta_3b_arr, index=idx, columns=secs_u),
        'alpha_sub': pd.DataFrame(alpha_arr, index=idx, columns=secs_u),
        'alpha_sub_raw': pd.DataFrame(alpha_raw_arr, index=idx, columns=secs_u),
        'rc_sub_3a': pd.DataFrame(rc_sub_3a, index=idx, columns=secs_u),
        'rc_fac_3a': pd.DataFrame(rc_fac_3a, index=idx, columns=secs_u),
        'rc_fac_3b': pd.DataFrame(rc_fac_3b, index=idx, columns=secs_u),
    }


# ==============================================================================
# Risk Decomposition, Factor Parity & Correlation Verification Dashboards
# ==============================================================================


def plot_factor_variance_bar(
    exposure_df: pd.DataFrame,
    title: str = 'Baseline Carry Strategy: Realized Variance Share by PC1 Factor (%)',
    figsize: tuple[float, float] = (12, 5.2),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Plots sorted realized Euler variance shares (%) across all PC1 factors vs. parity."""
    import matplotlib.ticker as mtick

    df_sorted = exposure_df.sort_values('Realized_Var_Share (%)', ascending=False)
    parity = 100.0 / len(df_sorted)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor('white')
    colors = [plot.CCY_COLORS.get(c, '#2e86c1') for c in df_sorted.index]
    bars = ax.bar(df_sorted.index, df_sorted['Realized_Var_Share (%)'], color=colors, edgecolor='white', alpha=0.92)
    ax.axhline(parity, color='black', linestyle='--', linewidth=1.2, label=f'Equal Risk Parity ({parity:.2f}%)')

    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.35, f'{h:.1f}%', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_ylim(0, max(df_sorted['Realized_Var_Share (%)'].max() * 1.18, parity * 1.5))
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_ylabel('Realized Share of Total Strategy Variance (%)')
    ax.legend(loc='upper right', frameon=True, facecolor='#f8f9fa')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if show:
        plt.show()
    return fig, ax


def plot_pnl_factor_corr_heatmap(
    corr_df: pd.DataFrame,
    secs_u: list[str] | None = None,
    title: str = 'Realized PnL Correlation with All 11 PC1 Factors (1989–2026)',
    figsize: tuple[float, float] = (14.5, 4.8),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Renders a diverging heatmap of strategy PnL correlations against all PC1 factors."""
    cols = secs_u if secs_u is not None else [c for c in corr_df.columns if c not in ('Mean |Corr|', 'Max |Corr|')]
    plot_data = corr_df[cols]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor('white')
    vmax = max(0.60, float(np.nanmax(np.abs(plot_data.values))))
    sns.heatmap(
        plot_data,
        annot=True,
        fmt='+.2f',
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        cmap=plot.CMAP,
        linewidths=0.6,
        linecolor='white',
        cbar_kws={'label': 'Realized Pearson Correlation', 'shrink': 0.85},
        annot_kws={'size': 9, 'weight': 'bold'},
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel('PC1 Factor')
    ax.set_ylabel('')
    ax.tick_params(axis='x', rotation=0, labelsize=9.5)
    ax.tick_params(axis='y', rotation=0, labelsize=9.5)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if show:
        plt.show()
    return fig, ax


def plot_exante_risk_evolution(
    rc_fac_1: pd.DataFrame,
    rc_fac_2_usd: pd.DataFrame,
    rc_sub_3a: pd.DataFrame,
    rc_fac_3b: pd.DataFrame,
    secs_u: list[str],
    bt_start: str = '1989-01-30',
    smooth_win: int = 21,
    title: str = 'Step-by-Step Ex-Ante Risk Exposure Evolution Across Time (11-CCY Incl. DEM, 1989–2026)',
    figsize: tuple[float, float] = (19, 11.2),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """Plots 2x2 time-series evolution of ex-ante risk shares across Steps 1, 2, 3A, and 3B."""
    import matplotlib.ticker as mtick

    parity = 100.0 / len(secs_u)
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=dpi, sharex=True)
    fig.patch.set_facecolor('white')

    panels = [
        (axes[0, 0], rc_fac_1,     'Step 1 (Baseline Carry): Ex-Ante PC1 Factor Risk Share (%)',       (-5, 45)),
        (axes[0, 1], rc_fac_2_usd, 'Step 2 (Base=USD Hedged): Ex-Ante PC1 Factor Risk Share (%)',     (-5, 45)),
        (axes[1, 0], rc_sub_3a,    'Step 3A (Multi-Base ERC): Ex-Ante Base Sub-Signal Risk Share (%)', (0, 20)),
        (axes[1, 1], rc_fac_3b,    'Step 3B (Factor RP): Ex-Ante PC1 Factor Risk Share (%)',           (0, 20)),
    ]

    legend_handles = [plt.Line2D([0], [0], color=CCY_COLORS.get(c, '#333333'), linewidth=2.2, label=c) for c in secs_u]
    legend_handles.append(plt.Line2D([0], [0], color='black', linestyle='--', linewidth=1.3, label=f'Parity ({parity:.1f}%)'))

    for ax, df_rc, p_title, ylims in panels:
        sub = df_rc.loc[bt_start:, secs_u].rolling(smooth_win, min_periods=5).mean()
        for c in secs_u:
            lw = 2.0 if (c == 'USD' and 'Step 2' in p_title) else 1.25
            ax.plot(sub.index, sub[c].values, color=CCY_COLORS.get(c, '#333333'), linewidth=lw, alpha=0.9)
        ax.axhline(parity, color='black', linestyle='--', linewidth=1.15)
        ax.axhline(0.0, color='gray', linestyle=':', linewidth=0.8)
        ax.set_ylim(*ylims)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.set_title(p_title, fontsize=11.5, fontweight='bold', pad=7)
        ax.set_ylabel('Ex-Ante Risk Share (%)')
        ax.grid(True, linestyle='--', alpha=0.35)
        sns.despine(ax=ax)

    axes[0, 1].annotate(
        'USD PC1 Risk = 0.00%\n(Exact Orthogonality)',
        xy=(pd.Timestamp('2012-01-01'), 0.2),
        xytext=(pd.Timestamp('2006-01-01'), 32),
        arrowprops=dict(arrowstyle='->', color='#1f4e78', lw=1.3),
        fontsize=9,
        fontweight='bold',
        color='#1f4e78',
        bbox=dict(boxstyle='round,pad=0.3', fc='#eef5fb', ec='#1f4e78', alpha=0.9),
    )
    axes[1, 0].text(
        pd.Timestamp('1991-01-01'),
        15.5,
        f'All Active Base Sub-Signals Pinned to Exact 1/K_active Parity ({parity:.1f}% when K=11)',
        fontsize=9.0,
        fontweight='bold',
        color='#1b4f72',
        bbox=dict(boxstyle='round,pad=0.35', fc='#eef5fb', ec='#2e86c1', alpha=0.9),
    )
    axes[1, 1].text(
        pd.Timestamp('1991-01-01'),
        15.5,
        f'All {len(secs_u)} PC1 Factors Pinned to Exact {parity:.2f}% Ex-Ante Risk Share',
        fontsize=9.0,
        fontweight='bold',
        color='#145a32',
        bbox=dict(boxstyle='round,pad=0.35', fc='#eafaf1', ec='#1b9e77', alpha=0.9),
    )

    fig.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(len(secs_u) + 1, 12),
        frameon=True,
        facecolor='#f8f9fa',
        edgecolor='#dddddd',
        fontsize=9.0,
    )
    fig.suptitle(title, fontsize=13.8, fontweight='bold', y=1.005)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    if save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if show:
        plt.show()
    return fig, axes


def plot_risk_verification_dashboard(
    pnl_dict: dict[str, pd.Series],
    beta_dict: dict[str, pd.DataFrame],
    f_tot: pd.DataFrame,
    usd_pair_pnls: pd.DataFrame,
    secs_u: list[str],
    bt_start: str = '1989-01-30',
    title: str = 'FX Carry Risk Parity Backtest: 4-Panel Verification Dashboard (11-CCY Incl. DEM, 1989–2026)',
    figsize: tuple[float, float] = (19, 11.8),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """Renders the 4-panel risk verification dashboard across Steps 1 → 3B.

    Panels:
    A. Step 2 Verification: Rolling 520D Correlation with USD PC1
    B. Step 2 Verification: Equal Realized Volatility Across CCY/USD Spot Pairs
    C. Step 1 → Step 3B: Realized Variance Share Across All PC1 Factors (%)
    D. Cumulative Total Return Comparison Across All 4 Stages (10% Target Vol)
    """
    import matplotlib.ticker as mtick

    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor('white')
    strat_keys = list(pnl_dict.keys())
    default_cols = plot.DEFAULT_COLS
    col_map = {
        k: default_cols[i % len(default_cols)]
        for i, k in enumerate(strat_keys)
    }

    # --- Panel A: Rolling 520D Correlation with USD PC1 ---
    ax = axes[0, 0]
    f_usd = f_tot.loc[bt_start:, 'USD']
    panel_a_keys = [k for k in strat_keys if not k.startswith('3A')]
    for s_name in panel_a_keys:
        p_s = pnl_dict[s_name].loc[bt_start:].dropna()
        rc = p_s.rolling(520).corr(f_usd.reindex(p_s.index))
        full_c = p_s.corr(f_usd.reindex(p_s.index))
        lw = 1.85 if s_name.startswith('2.') else 1.4
        ax.plot(rc.index, rc.values, color=col_map[s_name], linewidth=lw, alpha=0.9,
                label=f'{s_name} (Full r={full_c:+.3f})')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.9)
    ax.axhline(2.0 / np.sqrt(520.0), color='gray', linestyle=':', linewidth=0.85, label='95% Uncorrelated Band (±0.09)')
    ax.axhline(-2.0 / np.sqrt(520.0), color='gray', linestyle=':', linewidth=0.85)
    ax.set_ylim(-0.68, 0.68)
    ax.set_title('A. Step 2 Verification: Rolling 520D Correlation with USD PC1', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Rolling 520D Correlation')
    ax.legend(loc='upper right', fontsize=8.4, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel B: Equal Realized Volatility Across CCY/USD Spot Pairs ---
    ax = axes[0, 1]
    pv = usd_pair_pnls.loc[bt_start:].std(ddof=1) * np.sqrt(252.0) * 100.0
    pv = pv[pv > 0.1]
    bars = ax.bar(pv.index, pv.values, color='#1f4e78', edgecolor='white', alpha=0.9)
    cv_val = float(pv.std(ddof=1) / pv.mean())
    ax.axhline(
        float(pv.mean()),
        color='#d95f02',
        linestyle='--',
        linewidth=1.35,
        label=f'Mean = {pv.mean():.2f}% (Range: {pv.min():.2f}%–{pv.max():.2f}%, CV={cv_val:.3f})',
    )
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.08, f'{h:.2f}%', ha='center', va='bottom', fontsize=8)
    ax.set_ylim(0, max(pv.max() * 1.25, 5.2))
    ax.set_title('B. Step 2 Verification: Equal Realized Volatility Across CCY/USD Spot Pairs', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Realized Annualized Vol (%)')
    ax.tick_params(axis='x', rotation=35, labelsize=9)
    ax.legend(loc='upper right', fontsize=8.4, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel C: Step 1 -> Step 3B Realized PC1 Factor Variance Share (%) ---
    ax = axes[1, 0]
    vs_dict = {}
    for s_name in strat_keys:
        p = pnl_dict[s_name].loc[bt_start:].dropna()
        contrib = (beta_dict[s_name].shift(1) * f_tot[secs_u]).loc[p.index]
        tot_v = float(p.var(ddof=1))
        vs_dict[s_name] = [
            float(np.cov(contrib[c].fillna(0.0), p, ddof=1)[0, 1] / tot_v * 100.0)
            for c in secs_u
        ]
    vs_df = pd.DataFrame(vs_dict, index=secs_u)
    vs_df.plot.bar(ax=ax, color=[col_map[k] for k in vs_df.columns], edgecolor='white', width=0.80)
    parity = 100.0 / len(secs_u)
    ax.axhline(parity, color='black', linestyle='--', linewidth=1.2, label=f'Exact Factor Parity ({parity:.2f}%)')
    ax.set_ylim(0, max(float(vs_df.max().max()) * 1.18, 24.0))
    ax.set_title(f'C. Step 1 → Step 3B: Realized Variance Share Across All {len(secs_u)} PC1 Factors (%)', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Share of Total Strategy Variance (%)')
    ax.tick_params(axis='x', rotation=0, labelsize=9.5)
    ax.legend(loc='upper right', fontsize=8.0, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel D: Cumulative Total Return Curves (10% Target Vol) ---
    ax = axes[1, 1]
    for s_name in strat_keys:
        ps = pnl_dict[s_name].loc[bt_start:].dropna()
        sh = float(ps.mean() / ps.std(ddof=1) * np.sqrt(252.0))
        eq = np.exp(ps.cumsum())
        dd = float((eq / eq.cummax() - 1.0).min() * 100.0)
        lw = 2.2 if s_name.startswith('3B') else 1.55
        (ps.cumsum() * 100.0).plot(
            ax=ax,
            color=col_map[s_name],
            linewidth=lw,
            label=f'{s_name} (SR={sh:+.2f}, MaxDD={dd:.0f}%)',
        )
    ax.axhline(0, color='black', linestyle=':', linewidth=0.8)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title('D. Cumulative Total Return Across All 4 Stages (10% Target Vol)', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Cumulative Log Total Return (%)')
    ax.legend(loc='upper left', fontsize=8.3, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    fig.suptitle(title, fontsize=13.8, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if show:
        plt.show()
    return fig, axes
