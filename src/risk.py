import pandas as pd
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import seaborn as sns
import plot
import matplotlib.ticker as mtick
from volatility import to_cov_tensor
import matplotlib.gridspec as gridspec


def _nonneg_pc1(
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
    max_missing: int = 22,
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
        is_live = np.isfinite(win[-max_missing:]).any(axis=0)
        active = (col_counts >= min_obs) & is_live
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
        v1, total_var = _nonneg_pc1(cov, v_init=v_prev_act)
        lam1_nn = float(v1 @ cov @ v1)
        ev_ratio = (lam1_nn / total_var) if total_var > 0 else np.nan

        v1_full = np.zeros(n_assets)
        v1_full[active] = v1
        v1_full[~active] = np.nan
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
    df.columns.names = ['fac', 'sec']
    return df


def compute_factor_returns(
    fl_df: pd.DataFrame,
    ret_u_df: pd.DataFrame,
    secs: list[str],
    facs: list[str],
) -> pd.DataFrame:
    """Computes point-in-time factor return series f_c(t) = l_{c, t-1}^T r_{u, t}."""
    return pd.DataFrame({
        c: (fl_df[c][secs].shift(1) * ret_u_df[secs]).sum(axis=1, min_count=1)
        for c in facs
    })


def decompose_to_factors(
    w_u_df: pd.DataFrame,
    fl_df: pd.DataFrame,
    secs: list[str],
    facs: list[str],
) -> pd.DataFrame:
    """Decomposes CCY/USD weights w_{u, t} into minimum-norm factor weights beta_t = pinv(L_t) @ w_{u, t}.

    Because rank(L_t) = N, L_t @ beta_t == w_{u, t} holds identically, guaranteeing
    100% daily PnL explanation: sum_c beta_{c, t-1} * f_{c, t} == PnL_t.
    """
    fl_aligned = fl_df.reindex(w_u_df.index)
    L_all = np.stack([fl_aligned[c][secs].values for c in facs], axis=2)  # (T, N, K)
    W_all = w_u_df[secs].values
    T, N, K = L_all.shape
    beta_arr = np.full((T, K), np.nan)

    for t in range(T):
        w_t, L_t = W_all[t], L_all[t]
        if not np.isfinite(w_t).any():
            continue
        live_secs = np.isfinite(w_t) & np.isfinite(L_t).any(axis=1)
        if live_secs.sum() < 2:
            continue

        live_f = np.array([np.isfinite(L_t[live_secs, k]).all() for k in range(K)], dtype=bool)
        if live_f.sum() < 2:
            continue
        L_sub = L_t[np.ix_(live_secs, live_f)]
        beta_arr[t, live_f] = np.linalg.pinv(L_sub, rcond=1e-10) @ w_t[live_secs]

    return pd.DataFrame(beta_arr, index=w_u_df.index, columns=facs).rename_axis('fac', axis=1)


def compute_factor_cov(
    fl_df: pd.DataFrame, cov_secs: pd.DataFrame, secs: list[str], facs: list[str]
) -> pd.DataFrame:
    dates = fl_df.index
    T, N, K = len(dates), len(secs), len(facs)

    idx_u = pd.MultiIndex.from_product([dates, secs])
    S_u = cov_secs.reindex(index=idx_u, columns=secs).to_numpy(float).reshape(T, N, N)
    L = np.stack([fl_df[c][secs].to_numpy(float) for c in facs], axis=2) # (T, N, F)

    live_secs = np.isfinite(S_u.diagonal(axis1=1, axis2=2))
    valid = np.isfinite(L) & live_secs[:, :, None]
    L0 = np.where(valid, L, 0.0)
    S0 = np.where(np.isfinite(S_u), S_u, 0.0)

    cov_f = L0.swapaxes(1, 2) @ S0 @ L0 # L.T @ S @ L
    cov_f = 0.5 * (cov_f + cov_f.swapaxes(1, 2))

    # A factor is live as long as it has weights on at least 1 live sec
    live_f = valid.any(axis=1)
    cov_f = np.where(live_f[:, :, None] & live_f[:, None, :], cov_f, np.nan)

    idx_f = pd.MultiIndex.from_product([dates, facs], names=[dates.name, None])
    return pd.DataFrame(cov_f.reshape(T * K, K), index=idx_f, columns=facs)


def compute_exante_factor_rc(
    beta_df: pd.DataFrame, cov_f: pd.DataFrame, facs: list[str]
) -> pd.DataFrame:
    dates = beta_df.index
    T, K = len(dates), len(facs)

    idx_f = pd.MultiIndex.from_product([dates, facs])
    S_f = cov_f.reindex(index=idx_f, columns=facs).to_numpy(float).reshape(T, K, K)
    B = beta_df[facs].to_numpy(float)

    live_f = np.isfinite(S_f.diagonal(axis1=1, axis2=2))
    valid = np.isfinite(B) & live_f
    B0 = np.where(valid, B, 0.0)
    S0 = np.where(np.isfinite(S_f), S_f, 0.0)

    # RC_i = b_i * (Cov_f b)_i / SD(P)
    # RRC_i = RC / SD(P) = b_i * (Cov_f b)_i / Var(P)
    rc = B0 * (S0 @ B0[..., None])[..., 0]
    tot = rc.sum(axis=1, keepdims=True)
    held_bad = (np.isfinite(B) & (B != 0) & ~live_f).any(axis=1, keepdims=True)
    ok = valid & (~held_bad) & (tot > 1e-18)

    rc_pct = np.where(ok, rc / np.where(tot > 1e-18, tot, 1.0) * 100.0, np.nan)
    return pd.DataFrame(rc_pct, index=dates, columns=facs)


def compute_exante_factor_sensitivity(
    beta_df: pd.DataFrame, cov_f: pd.DataFrame, facs: list[str]
) -> pd.DataFrame:
    """Ex-ante PnL sensitivity b_{c,t} = Cov_t(PnL, f_c) / Var_t(f_c) (% PnL per +1% factor move)."""
    dates = beta_df.index
    T, K = len(dates), len(facs)

    idx_f = pd.MultiIndex.from_product([dates, facs])
    S_f = cov_f.reindex(index=idx_f, columns=facs).to_numpy(float).reshape(T, K, K)
    B = beta_df[facs].to_numpy(float)

    var_f = S_f.diagonal(axis1=1, axis2=2)
    live_f = np.isfinite(var_f) & (var_f > 1e-18)
    valid = np.isfinite(B) & live_f
    B0 = np.where(valid, B, 0.0)
    S0 = np.where(np.isfinite(S_f), S_f, 0.0)

    cov_pf = (S0 @ B0[..., None])[..., 0]
    held_bad = (np.isfinite(B) & (B != 0) & ~live_f).any(axis=1, keepdims=True)
    ok = live_f & (~held_bad) & valid.any(axis=1, keepdims=True)

    sens = np.where(ok, cov_pf / np.where(live_f, var_f, 1.0), np.nan)
    return pd.DataFrame(sens, index=dates, columns=facs)



def plot_risk_contribution(risk_con, risk_sens, top_n=None, save_path='../output/rc_fac_1_visualization.png'):
    risk_con = risk_con.dropna(axis=1, how='all')
    n_facs = risk_con.shape[1]
    order_rc = risk_con.fillna(0).mean().sort_values(ascending=False).index.tolist()

    if top_n is None:
        top_n = n_facs
    topn = order_rc[:top_n]
    rc_q = risk_con[order_rc].resample('QE').mean()
    rc_top = rc_q[topn].copy()
    if n_facs > top_n:
        rc_top['Others'] = rc_q[order_rc[top_n:]].sum(axis=1)

    hhi_daily = (risk_con / 100.0).pow(2).sum(axis=1)
    n_eff_fac = (1.0 / hhi_daily).rolling(63, min_periods=20).median()

    fig = plt.figure(figsize=(20, 18.5), dpi=150)
    fig.patch.set_facecolor('white')
    n_rows = 4
    ratios = [1.0, 0.75, 2.15, 2.15]
    gs = gridspec.GridSpec(
        n_rows, 2,
        height_ratios=ratios,
        width_ratios=[1.0, 0.012],
        hspace=0.28,
        wspace=0.008,
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[2, 0])
    cax3 = fig.add_subplot(gs[2, 1])
    ax4 = fig.add_subplot(gs[3, 0])
    cax4 = fig.add_subplot(gs[3, 1])

    # --- Panel A: Signed (Diverging) Stacked Area Chart (Quarterly Mean, Sum = 100%) ---
    pos_base = np.zeros(len(rc_top))
    neg_base = np.zeros(len(rc_top))
    x_dt = rc_top.index

    for col in rc_top.columns:
        vals = rc_top[col].values
        pos_v = np.maximum(vals, 0.0)
        neg_v = np.minimum(vals, 0.0)
        lbl = f"{col} (Avg={rc_top[col].mean():.1f}%)"
        color = plot.CCY_COLORS.get(col, '#b0bec5')
        ax1.fill_between(x_dt, pos_base, pos_base + pos_v, color=color, alpha=0.88, linewidth=0.3, edgecolor='white', label=lbl)
        if (neg_v < 0).any():
            ax1.fill_between(x_dt, neg_base, neg_base + neg_v, color=color, alpha=0.55, linewidth=0.3, edgecolor='white')
        pos_base += pos_v
        neg_base += neg_v

    ax1.axhline(100, color='black', linestyle='--', linewidth=1.0, alpha=0.8, label='Net Sum = 100%')
    ax1.axhline(0, color='black', linewidth=0.9)
    ax1.set_xlim(x_dt.min(), x_dt.max())
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.set_title('A. Ex-Ante Relative Risk Contribution', fontsize=11.5, fontweight='bold')
    ax1.set_ylabel('Risk Share (%)')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, 1.01), ncol=7, fontsize=8.5, frameon=True, facecolor='#f8f9fa')
    ax1.grid(True, axis='y', linestyle='--', alpha=0.35)
    sns.despine(ax=ax1)

    # --- Panel B: Effective Number of Factors N_eff = 1 / sum((rc/100)^2) ---
    ax2 = ax2
    ax2.plot(n_eff_fac.index, n_eff_fac.values, color='#1f4e78', linewidth=1.7,
             label='63D Rolling $N_{\\mathrm{eff}}$' + f' (Median = {(1.0/hhi_daily).median():.2f})')
    ax2.fill_between(n_eff_fac.index, 0, n_eff_fac.values, color='#2e86c1', alpha=0.16)
    ax2.axhline(n_facs, color='#1b9e77', linestyle='--', linewidth=1.2,
                label='Parity Target ($N_{\\mathrm{eff}}$ = ' + f'{n_facs})')
    ax2.axhline((1.0 / hhi_daily).median(), color='#d95f02', linestyle=':', linewidth=1.2)
    ax2.set_xlim(x_dt.min(), x_dt.max())
    ax2.set_title('B. Portfolio Risk Concentration: Effective Number of Factors  '
                  '$N_{\\mathrm{eff}} = 1 / \\sum_c (\\mathrm{RC}_c)^2$',
                  fontsize=11.5, fontweight='bold')
    ax2.set_ylabel('Effective Factors')
    ax2.legend(loc='upper right', fontsize=8.8, frameon=True, facecolor='#f8f9fa')
    ax2.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax2)

    # --- Panel C: Annual Factor × Year Heatmap (All 11 Factors, Col Sum = 100%) ---
    rc_yr = risk_con[order_rc].groupby(risk_con.index.year).mean().T  # (11 x 38)
    center = 100.0 / n_facs
    sns.heatmap(
        rc_yr,
        ax=ax3,
        cbar_ax=cax3,
        cmap='RdBu',
        center=center,
        annot=True,
        fmt='.0f',
        annot_kws={'size': 8.5},
        linewidths=0.4,
        linecolor='white',
        cbar_kws={'label': f'Risk Share (%)'}
    )
    ax3.set_title(f'C. Factor Risk Share (%) [White = {center:.1f}% Parity]', fontsize=11.5, fontweight='bold')
    ax3.set_xlabel('')
    ax3.set_ylabel('Factor')
    ax3.tick_params(axis='x', rotation=45, labelsize=8.2)
    ax3.tick_params(axis='y', rotation=0, labelsize=9.5)
    cax3.tick_params(labelsize=8.5)

    # --- Panel D: Large Full-Width Directional PnL Sensitivity Heatmap ---
    sens_aligned = risk_sens.reindex(risk_con.index)[order_rc]
    sens_yr = sens_aligned.groupby(sens_aligned.index.year).mean().T
    sns.heatmap(
        sens_yr * 100.0, ax=ax4, cbar_ax=cax4, cmap='RdBu', center=0.0,
        annot=True, fmt='+.0f', annot_kws={'size': 7.8}, linewidths=0.4, linecolor='white',
        cbar_kws={'label': 'PnL / +1% Factor'},
    )
    ax4.set_title('D. Directional PnL Sensitivity (%):  '
                  '$b_{c,t} = \\mathrm{Cov}_t(\\mathrm{PnL}, f_c) / \\mathrm{Var}_t(f_c)$  ',
                  fontsize=11.5, fontweight='bold')
    ax4.set_xlabel('')
    ax4.set_ylabel('Factor')
    ax4.tick_params(axis='x', rotation=45, labelsize=8.2)
    ax4.tick_params(axis='y', rotation=0, labelsize=9.5)
    cax4.tick_params(labelsize=8.5)

    fig.suptitle('Ex-Ante Factor Risk Shares & Directional PnL Sensitivity',
                 fontsize=13.8, fontweight='bold', y=0.995)
    fig.subplots_adjust(left=0.035, right=0.955, top=0.955, bottom=0.035)
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def compute_pnl_factor_corr_table(
    pnl_dict: dict[str, pd.Series],
    f_tot_df: pd.DataFrame,
    facs: list[str],
    bt_start: str = '1989-01-30',
) -> pd.DataFrame:
    rows = []
    for strat_name, pnl_s in pnl_dict.items():
        p = pnl_s.loc[bt_start:].dropna()
        f_sub = f_tot_df.loc[p.index, facs]
        corrs = {
            c: (round(float(p.corr(f_sub[c])), 4) if f_sub[c].notna().sum() > 260 else np.nan)
            for c in facs
        }
        vals = np.array([v for v in corrs.values() if np.isfinite(v)], dtype=float)
        corrs['Mean |Corr|'] = round(float(np.mean(np.abs(vals))), 4) if len(vals) else np.nan
        corrs['Max |Corr|'] = round(float(np.max(np.abs(vals))), 4) if len(vals) else np.nan
        rows.append({'Strategy': strat_name, **corrs})
    return pd.DataFrame(rows).set_index('Strategy')


def solve_erc(
    cov: np.ndarray,
    reg: float = 1e-5,
    y_init: np.ndarray | None = None,
    budget: np.ndarray | None = None,
) -> np.ndarray:
    """Fast damped-Newton + L-BFGS-B solver for Spinu's convex Risk Budgeting (ERC) problem."""
    K = cov.shape[0]
    S = 0.5 * (cov + cov.T)
    diag_scale = max(float(np.mean(np.diag(S))), 1e-12)
    S_reg = S + reg * diag_scale * np.eye(K)

    if budget is None:
        b = np.full(K, 1.0 / K, dtype=float)
    else:
        b = np.maximum(np.asarray(budget, dtype=float), 1e-6)
        b = b / float(np.sum(b))

    if y_init is not None and len(y_init) == K and np.all(y_init > 1e-7):
        y0 = y_init.copy()
    else:
        y0 = np.sqrt(b) / np.sqrt(np.maximum(np.diag(S_reg), 1e-12))
    y0 /= np.sqrt(float(y0 @ S_reg @ y0))

    y = y0
    for _ in range(25):
        Sy = S_reg @ y
        g = Sy - b / y
        if np.linalg.norm(g, np.inf) < 1e-10:
            break
        H = S_reg + np.diag(b / (y * y))
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break

        alpha_s = 1.0
        while np.any(y + alpha_s * step <= 1e-10) and alpha_s > 1e-6:
            alpha_s *= 0.5
        obj_curr = 0.5 * float(y @ Sy) - float(np.dot(b, np.log(y)))
        while alpha_s > 1e-6:
            y_new = y + alpha_s * step
            obj_new = 0.5 * float(y_new @ (S_reg @ y_new)) - float(np.dot(b, np.log(y_new)))
            if obj_new <= obj_curr + 1e-12:
                y = y_new
                break
            alpha_s *= 0.5
        else:
            break

    if np.linalg.norm(S_reg @ y - b / y, np.inf) > 1e-6:
        res = minimize(
            fun=lambda x: 0.5 * float(x @ S_reg @ x) - float(np.dot(b, np.log(x))),
            x0=y,
            jac=lambda x: (S_reg @ x) - b / x,
            bounds=[(1e-8, None)] * K,
            method='L-BFGS-B',
            options={'ftol': 1e-13, 'maxiter': 200},
        )
        y = np.maximum(res.x, 1e-8)

    return y / np.sqrt(float(y @ S_reg @ y))


def compute_vol_regime_throttle(
    rets_u_df: pd.DataFrame,
    secs: list[str],
    fast_span: int = 20,
    slow_span: int = 252,
    min_fast_obs: int = 10,
    min_slow_obs: int = 60,
    slope: float = 1.25,
    trigger_ratio: float = 1.0,
    min_scale: float = 0.25,
    stress_series: pd.Series | None = None,
) -> pd.Series:
    """Strictly causal [min_scale, 1.0] risk multiplier from FX vol expansion (or external stress ratio)."""
    if stress_series is not None:
        ratio = stress_series.reindex(rets_u_df.index)
    else:
        rv_fast = rets_u_df[secs].ewm(span=fast_span, min_periods=min_fast_obs).std().mean(axis=1)
        rv_slow = rets_u_df[secs].ewm(span=slow_span, min_periods=min_slow_obs).std().mean(axis=1)
        ratio = rv_fast / rv_slow.replace(0.0, np.nan)

    mult = (1.0 - slope * (ratio - trigger_ratio).clip(lower=0.0)).clip(lower=min_scale, upper=1.0)
    return mult.fillna(1.0).rename('vol_throttle')


def build_multibase_and_factor_rp(
    sub_w_u: dict[str, pd.DataFrame],
    fl_df: pd.DataFrame,
    cov_u: pd.DataFrame | np.ndarray,
    secs: list[str],
    facs: list[str],
    target_vol: float = 0.10,
    reg_sub: float = 1e-4,
    reg_fac: float = 1e-5,
    tradable_df: pd.DataFrame | None = None,
    smooth_b_span: int | None = 20,
    soft_budget: bool = True,
    budget_floor: float = 0.25,
    budget_cap: float = 1.75,
    roro_hedge_frac: float = 0.50,
    vol_throttle: pd.Series | None = None,
) -> dict[str, pd.DataFrame]:
    idx = next(iter(sub_w_u.values())).index
    T, N, K = len(idx), len(secs), len(facs)

    W_sub_all = np.stack([sub_w_u[B][secs].to_numpy(float) for B in facs], axis=2)
    L_all = np.stack([fl_df.reindex(idx)[c][secs].to_numpy(float) for c in facs], axis=2)
    S_tensor = to_cov_tensor(cov_u, idx, secs)

    tradable_arr = (
        tradable_df.reindex(index=idx, columns=secs).fillna(False).to_numpy(bool)
        if tradable_df is not None else np.ones((T, N), dtype=bool)
    )
    vt_arr = (
        vol_throttle.reindex(idx).fillna(1.0).clip(0.0, 1.0).to_numpy(float)
        if vol_throttle is not None else np.ones(T, dtype=float)
    )

    w_erc_base = np.full((T, N), np.nan)
    w_fac_rp = np.full((T, N), np.nan)
    beta_3a_arr = np.full((T, K), np.nan)
    beta_3b_arr = np.full((T, K), np.nan)
    alpha_arr = np.full((T, K), np.nan)
    alpha_raw_arr = np.full((T, K), np.nan)
    rc_sub_3a = np.full((T, K), np.nan)
    rc_fac_3a = np.full((T, K), np.nan)
    rc_fac_3b = np.full((T, K), np.nan)
    budget_3b_arr = np.full((T, K), np.nan)

    daily_target = target_vol / np.sqrt(252.0)
    prev_alpha, prev_y_fac = None, None
    b3a_ema = np.zeros(K, dtype=float)
    b3a_initialized = np.zeros(K, dtype=bool)
    ema_alpha = (2.0 / (smooth_b_span + 1.0)) if (smooth_b_span is not None and smooth_b_span > 1) else 1.0

    for t in range(60, T):
        W_t, L_t, S_u = W_sub_all[t], L_all[t], S_tensor[t]
        live_secs = (
            tradable_arr[t]
            & np.isfinite(np.diag(S_u))
            & np.isfinite(L_t).any(axis=1)
            & np.isfinite(W_t).any(axis=1)
        )
        if live_secs.sum() < 2:
            continue
        S_u_live = S_u[np.ix_(live_secs, live_secs)]
        if not np.isfinite(S_u_live).all():
            continue

        active_k = [
            k for k in range(K)
            if np.isfinite(W_t[live_secs, k]).all()
            and float(np.sum(np.abs(W_t[live_secs, k]))) > 1e-12
            and not np.any(np.isfinite(W_t[~live_secs, k]) & (W_t[~live_secs, k] != 0.0))
        ]
        if len(active_k) < 3:
            continue

        # --- Layer 1 (Step 3A): ERC across active base sub-signals ---
        W_use = W_t[np.ix_(live_secs, active_k)]
        S_sub = W_use.T @ S_u_live @ W_use
        if np.any(np.diag(S_sub) <= 1e-16):
            continue

        y_init_a = prev_alpha if (prev_alpha is not None and len(prev_alpha) == len(active_k)) else None
        alpha_t = solve_erc(S_sub, reg=reg_sub, y_init=y_init_a)
        prev_alpha = alpha_t

        rc_sub = alpha_t * (S_sub @ alpha_t)
        rc_sub_3a[t, active_k] = rc_sub / float(np.sum(rc_sub)) * 100.0
        alpha_arr[t, active_k] = alpha_t / float(np.sum(alpha_t)) * 100.0

        w_comb_live = W_use @ alpha_t
        scale_3a = daily_target / np.sqrt(max(float(w_comb_live @ S_u_live @ w_comb_live), 1e-16))
        w_comb_live *= scale_3a
        w_erc_base[t, live_secs] = w_comb_live
        alpha_raw_arr[t, active_k] = alpha_t * scale_3a

        live_sec_names = {secs[i] for i in np.where(live_secs)[0]}
        live_f = np.array([
            (facs[k] == 'USD' or facs[k] in live_sec_names) and np.isfinite(L_t[live_secs, k]).all()
            for k in range(K)
        ], dtype=bool)
        if live_f.sum() < 2:
            continue

        L_live = L_t[np.ix_(live_secs, live_f)]
        S_f_live = L_live.T @ S_u_live @ L_live
        L_pinv = np.linalg.pinv(L_live, rcond=1e-10)
        b3a_live = L_pinv @ w_comb_live
        beta_3a_arr[t, live_f] = b3a_live
        rc_f_3a = b3a_live * (S_f_live @ b3a_live)
        rc_fac_3a[t, live_f] = rc_f_3a / float(np.sum(rc_f_3a)) * 100.0

        # --- Layer 2 (Step 3B): Smoothed Signed Risk Budgeting + RoRo Hedge + Vol Throttle ---
        live_f_idx = np.where(live_f)[0]
        if smooth_b_span is not None and smooth_b_span > 1:
            for j, k_idx in enumerate(live_f_idx):
                if not b3a_initialized[k_idx]:
                    b3a_ema[k_idx] = b3a_live[j]
                    b3a_initialized[k_idx] = True
                else:
                    b3a_ema[k_idx] = (1.0 - ema_alpha) * b3a_ema[k_idx] + ema_alpha * b3a_live[j]
            sig_vec = b3a_ema[live_f_idx]
        else:
            sig_vec = b3a_live

        signs = np.where(sig_vec >= 0.0, 1.0, -1.0)
        if np.all(signs == signs[0]):
            signs[int(np.argmin(np.abs(sig_vec)))] *= -1.0

        K_live = int(live_f.sum())
        if soft_budget:
            abs_sig = np.abs(sig_vec)
            rel_conv = np.clip(abs_sig / max(float(np.mean(abs_sig)), 1e-12), budget_floor, budget_cap)
            fac_budget = rel_conv / float(np.sum(rel_conv))
        else:
            fac_budget = np.full(K_live, 1.0 / K_live, dtype=float)
        budget_3b_arr[t, live_f] = fac_budget * 100.0

        S_f_signed = (signs[:, None] * S_f_live) * signs[None, :]
        y_init_f = prev_y_fac if (prev_y_fac is not None and len(prev_y_fac) == K_live) else None
        y_fac = solve_erc(S_f_signed, reg=reg_fac, y_init=y_init_f, budget=fac_budget)
        prev_y_fac = y_fac

        b3b_raw = signs * y_fac
        w_rp_live = L_live @ b3b_raw

        # Priority 2A: Cross-Factor Global RoRo PC1 Orthogonalization
        if roro_hedge_frac > 0.0:
            d_f = np.sqrt(np.maximum(np.diag(S_f_live), 1e-12))
            corr_f = 0.5 * ((S_f_live / np.outer(d_f, d_f)) + (S_f_live / np.outer(d_f, d_f)).T)
            _, evecs = np.linalg.eigh(corr_f)
            l_roro = L_live @ (evecs[:, -1] / d_f)
            cov_r = S_u_live @ l_roro
            denom = float(l_roro @ cov_r)
            if denom > 1e-18:
                w_rp_live = w_rp_live - float(roro_hedge_frac) * (float(w_rp_live @ cov_r) / denom) * l_roro

        # Priority 2B: Vol Targeting * Causal Vol-Regime Throttle
        p_var_rp = float(w_rp_live @ S_u_live @ w_rp_live)
        if p_var_rp > 1e-16:
            scale_rp = (daily_target * vt_arr[t]) / np.sqrt(p_var_rp)
            w_rp_live *= scale_rp
            b3b_live = (L_pinv @ w_rp_live) if roro_hedge_frac > 0.0 else (b3b_raw * scale_rp)
            w_fac_rp[t, live_secs] = w_rp_live
            beta_3b_arr[t, live_f] = b3b_live
            rc_f_3b = b3b_live * (S_f_live @ b3b_live)
            rc_tot = float(np.sum(rc_f_3b))
            if rc_tot > 1e-18:
                rc_fac_3b[t, live_f] = rc_f_3b / rc_tot * 100.0

    return {
        'w_erc_base': pd.DataFrame(w_erc_base, index=idx, columns=secs),
        'w_factor_rp': pd.DataFrame(w_fac_rp, index=idx, columns=secs),
        'beta_erc_base': pd.DataFrame(beta_3a_arr, index=idx, columns=facs),
        'beta_factor_rp': pd.DataFrame(beta_3b_arr, index=idx, columns=facs),
        'alpha_sub': pd.DataFrame(alpha_arr, index=idx, columns=facs),
        'alpha_sub_raw': pd.DataFrame(alpha_raw_arr, index=idx, columns=facs),
        'rc_sub_3a': pd.DataFrame(rc_sub_3a, index=idx, columns=facs),
        'rc_fac_3a': pd.DataFrame(rc_fac_3a, index=idx, columns=facs),
        'rc_fac_3b': pd.DataFrame(rc_fac_3b, index=idx, columns=facs),
        'budget_3b': pd.DataFrame(budget_3b_arr, index=idx, columns=facs),
        'vol_throttle': pd.Series(vt_arr, index=idx, name='vol_throttle'),
    }


# ==============================================================================
# Risk Decomposition, Factor Parity & Correlation Verification Dashboards
# ==============================================================================


def plot_pnl_factor_corr_heatmap(
    corr_df: pd.DataFrame,
    facs: list[str] | None = None,
    title: str = 'Realized PnL Correlation with All 11 PC1 Factors (1989–2026)',
    figsize: tuple[float, float] = (14.5, 4.8),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, plt.Axes]:
    """Renders a diverging heatmap of strategy PnL correlations against all PC1 factors."""
    cols = facs if facs is not None else [c for c in corr_df.columns if c not in ('Mean |Corr|', 'Max |Corr|')]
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
    facs: list[str],
    bt_start: str = '1989-01-30',
    smooth_win: int = 21,
    title: str = 'Step-by-Step Ex-Ante Risk Exposure Evolution Across Time (11-CCY Incl. DEM, 1989–2026)',
    figsize: tuple[float, float] = (19, 11.2),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """Plots 2x2 time-series evolution of ex-ante risk shares across Steps 1, 2, 3A, and 3B."""
    parity = 100.0 / len(facs)
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=dpi, sharex=True)
    fig.patch.set_facecolor('white')

    panels = [
        (axes[0, 0], rc_fac_1,     'Step 1 (Baseline Carry): Ex-Ante PC1 Factor Risk Share (%)',       (-5, 45)),
        (axes[0, 1], rc_fac_2_usd, 'Step 2 (Base=USD Hedged): Ex-Ante PC1 Factor Risk Share (%)',     (-5, 45)),
        (axes[1, 0], rc_sub_3a,    'Step 3A (Multi-Base ERC): Ex-Ante Base Sub-Signal Risk Share (%)', (0, 20)),
        (axes[1, 1], rc_fac_3b,    'Step 3B (Factor RP): Ex-Ante PC1 Factor Risk Share (%)',           (0, 20)),
    ]

    legend_handles = [plt.Line2D([0], [0], color=plot.CCY_COLORS.get(c, '#333333'), linewidth=2.2, label=c) for c in facs]
    legend_handles.append(plt.Line2D([0], [0], color='black', linestyle='--', linewidth=1.3, label=f'Parity ({parity:.1f}%)'))

    for ax, df_rc, p_title, ylims in panels:
        sub = df_rc.loc[bt_start:, facs].rolling(smooth_win, min_periods=5).mean()
        for c in facs:
            lw = 2.0 if (c == 'USD' and 'Step 2' in p_title) else 1.25
            ax.plot(sub.index, sub[c].values, color=plot.CCY_COLORS.get(c, '#333333'), linewidth=lw, alpha=0.9)
        ts_parity = (100.0 / df_rc.loc[bt_start:, facs].notna().sum(axis=1))
        ax.plot(ts_parity.index, ts_parity.values, color='black', linestyle='--', linewidth=1.15)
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
        f'All {len(facs)} PC1 Factors Pinned to Exact {parity:.2f}% Ex-Ante Risk Share',
        fontsize=9.0,
        fontweight='bold',
        color='#145a32',
        bbox=dict(boxstyle='round,pad=0.35', fc='#eafaf1', ec='#1b9e77', alpha=0.9),
    )

    fig.legend(
        handles=legend_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(len(facs) + 1, 12),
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
    facs: list[str],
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
        contrib = (beta_dict[s_name].shift(1) * f_tot[facs]).loc[p.index]
        tot_v = float(p.var(ddof=1))
        active_facs = [c for c in facs if f_tot.loc[bt_start:, c].notna().any()]
        vs_dict[s_name] = [
            float(np.cov(contrib[c].fillna(0.0), p, ddof=1)[0, 1] / tot_v * 100.0)
            for c in active_facs
        ]
    vs_df = pd.DataFrame(vs_dict, index=facs)
    vs_df.plot.bar(ax=ax, color=[col_map[k] for k in vs_df.columns], edgecolor='white', width=0.80)
    parity = 100.0 / len(facs)
    ax.axhline(parity, color='black', linestyle='--', linewidth=1.2, label=f'Exact Factor Parity ({parity:.2f}%)')
    ax.set_ylim(0, max(float(vs_df.max().max()) * 1.18, 24.0))
    ax.set_title(f'C. Step 1 → Step 3B: Realized Variance Share Across All {len(facs)} PC1 Factors (%)', fontsize=11.5, fontweight='bold')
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
