import pandas as pd
import numpy as np
from scipy import stats
from fx_data import CONFIG
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import plot

BT_CFG = CONFIG['BACKTEST']


def portfolio_pnl(weights: pd.DataFrame, total_returns: pd.DataFrame) -> pd.Series:
    """Close-t leg weights earn t+1 returns. Missing portfolios stay missing."""
    return (weights.shift(1) * total_returns[weights.columns]).sum(axis=1, min_count=1)


def wealth_index(returns, compounding):
    if compounding == "simple":
        return (1 + returns).cumprod()
    if compounding == "log":
        return np.exp(returns.cumsum())
    raise ValueError(f"Unknown compounding convention: {compounding}")


def annualized(returns, periods=252):
    """Arithmetic return, sample volatility and Sharpe in decimal units."""
    mu = float(returns.mean() * periods)
    sigma = float(returns.std(ddof=1) * np.sqrt(periods))
    return mu, sigma, mu / sigma if sigma > 1e-12 else np.nan


def empirical_tail(returns, alpha):
    """Interpolated quantile and inclusive tail mean, both expressed as losses."""
    q = np.quantile(returns, alpha)
    return -float(q), -float(np.mean(returns[returns <= q]))


def realised_risk(returns, *, compounding="simple"):
    r = returns.dropna()
    eq = wealth_index(r, compounding)
    var95, es95 = empirical_tail(r, .05)
    var99, es99 = empirical_tail(r, .01)
    if compounding == "simple":
        weekly = (1 + r).resample("W-FRI").prod() - 1
        monthly = (1 + r).resample(pd.offsets.MonthEnd()).prod() - 1
    else:
        weekly = r.resample("W-FRI").sum()
        monthly = r.resample(pd.offsets.MonthEnd()).sum()
    return {"AnnVol (%)": annualized(r)[1] * 100, "MaxDD (%)": (eq / eq.cummax() - 1).min() * 100,
            "VaR95 (%)": var95 * 100, "ES95 (%)": es95 * 100, "VaR99 (%)": var99 * 100,
            "ES99 (%)": es99 * 100, "Skew": r.skew(), "ExKurt": r.kurt(), "Worst day (%)": r.min() * 100,
            "Worst week (%)": weekly.min() * 100, "Worst month (%)": monthly.min() * 100}


def evaluate_strategies(
    sig_dict: dict[str, pd.DataFrame],
    rets_df: pd.DataFrame,
    bt_start: str = BT_CFG['START_DATE'],
    target_vol: float | None = None,
    vol_span: int = BT_CFG['VOL_SPAN'],
    min_vol_obs: int = BT_CFG['MIN_VOL_OBS'],
    max_lev: float = 3.0,
    var_win: int = BT_CFG['VAR_WIN'],
    min_var_obs: int = BT_CFG['MIN_VAR_OBS'],
) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, dict]]:
    """Evaluates a dictionary of point-in-time signal weight DataFrames against `rets_df`.

    Matches the original Strategy.ipynb interface:
        res_table, pnl, stats = bt.evaluate_strategies(sig_dict, rets, bt_start)
    """
    pnl_dict: dict[str, pd.Series] = {}
    stats_dict: dict[str, dict] = {}
    rows = []

    for name, sig_df in sig_dict.items():
        raw_pnl = portfolio_pnl(sig_df, rets_df.reindex(columns=sig_df.columns))
        if target_vol is not None:
            scaled = scale_pnl(raw_pnl, target_vol, vol_span, min_vol_obs, max_lev)
            p_eval = scaled.loc[bt_start:].dropna()
        else:
            p_eval = raw_pnl.loc[bt_start:].dropna()

        pnl_dict[name] = p_eval
        m = _strategy_metrics(p_eval)
        pit_var, pit_es = _compute_pit_es_series(p_eval, window=var_win, min_obs=min_var_obs)
        stats_dict[name] = {**m, 'pit_var': pit_var, 'pit_es': pit_es}
        rows.append({'Strategy': name, **m})

    res_table = pd.DataFrame(rows).set_index('Strategy')
    return res_table, pnl_dict, stats_dict


def _strategy_metrics(
    r: pd.Series,
    alpha: float = 0.05,
    ann_factor: float = 252.0,
    min_obs: int = 10,
) -> dict[str, float]:
    """Computes annualized performance, drawdown, and tail-risk statistics for a daily PnL series."""
    r_clean = r.dropna()
    n_obs = len(r_clean)
    if n_obs < min_obs:
        return {'N_days': n_obs, **dict.fromkeys(('Ann Ret (%)', 'CAGR (%)', 'Ann Vol (%)',
                'Sharpe', 'Max DD (%)', 'Calmar', '95% VaR (%)', '95% ES (%)', 'Norm 95% ES (%)'), np.nan)}

    ann_ret, ann_vol, sharpe = annualized(r_clean, ann_factor)
    eq = wealth_index(r_clean, "simple")
    n_years = n_obs / ann_factor
    cagr = float(eq.iloc[-1] ** (1.0 / n_years) - 1.0) if eq.iloc[-1] > 0 else np.nan
    max_dd = float((eq / eq.cummax() - 1.0).min())
    calmar = (ann_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else np.nan

    var_emp, es_emp = empirical_tail(r_clean, alpha)
    z_alpha = stats.norm.ppf(alpha)
    mu_d, sig_d = float(r_clean.mean()), float(r_clean.std(ddof=1))
    es_norm = float(-mu_d + (stats.norm.pdf(z_alpha) / alpha) * sig_d)

    return {
        'N_days': int(n_obs),
        'Ann Ret (%)': round(ann_ret * 100.0, 2),
        'CAGR (%)': round(cagr * 100.0, 2),
        'Ann Vol (%)': round(ann_vol * 100.0, 2),
        'Sharpe': round(sharpe, 3),
        'Max DD (%)': round(max_dd * 100.0, 2),
        'Calmar': round(calmar, 3),
        '95% VaR (%)': round(var_emp * 100.0, 3),
        '95% ES (%)': round(es_emp * 100.0, 3),
        'Norm 95% ES (%)': round(es_norm * 100.0, 3),
    }


def _compute_pit_es_series(
    r: pd.Series, window: int = 252, min_obs: int = 60, alpha: float = 0.05
) -> tuple[pd.Series, pd.Series]:
    """Computes strictly point-in-time rolling historical VaR and Expected Shortfall (positive loss)."""
    r_clean = r.dropna()
    arr = r_clean.values
    n = len(arr)
    pit_var = np.full(n, np.nan)
    pit_es = np.full(n, np.nan)
    for t in range(min_obs, n):
        win = arr[max(0, t - window) : t]
        pit_var[t], pit_es[t] = empirical_tail(win, alpha)
    return (
        pd.Series(pit_var, index=r_clean.index),
        pd.Series(pit_es, index=r_clean.index),
    )


def scale_pnl(returns, target_vol, vol_span, min_vol_obs, max_lev=None):
    volatility = returns.ewm(span=vol_span, min_periods=min_vol_obs).std().shift(1) * np.sqrt(252)
    scale = target_vol / volatility
    if max_lev is not None:
        scale = scale.clip(upper=max_lev)
    return returns * scale


def norm_port(returns_dict, target_vol=BT_CFG["TARGET_VOL"],
              vol_span=BT_CFG["VOL_SPAN"], min_vol_obs=BT_CFG["MIN_VOL_OBS"]):
    # Dashboard scaling uses consecutive valid returns and uncapped leverage.
    return {name: scale_pnl(r.dropna(), target_vol, vol_span, min_vol_obs).dropna()
            for name, r in returns_dict.items()}


def plot_backtest_dashboard(
    returns_dict: dict[str, pd.Series] | pd.DataFrame,
    target_vol: float | None = BT_CFG['TARGET_VOL'],
    portfolio_vol_kwargs: dict | None = None,
    plot_kwargs: list[str | tuple] | None = None,
    bar_keys: list[str] | None = None,
    short_labels: dict[str, str] | list[str] | None = None,
    style_map: dict[str, tuple[str, str, float]] | None = None,
    title: str = 'Strategy Backtest & Tail-Risk Dashboard',
    log_scale: bool = True,
    es_window: int = BT_CFG["VAR_WIN"],
    es_min_obs: int = BT_CFG["MIN_VAR_OBS"],
    figsize: tuple[float, float] = (18, 11),
    dpi: int = 150,
    save_path: str | None = None,
    show: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """Renders a 2x2 backtest dashboard (Cumulative Wealth, Drawdowns, Rolling ES, Tail Risk Bars).

    Set target_vol=None for portfolios already scaled at the holdings level.
    """
    if isinstance(returns_dict, pd.DataFrame):
        returns_dict = {col: returns_dict[col].dropna() for col in returns_dict.columns}

    if target_vol is not None:
        returns_dict = norm_port(returns_dict, target_vol=target_vol, **(portfolio_vol_kwargs or {}))

    eq_dict = {k: wealth_index(r, "simple") for k, r in returns_dict.items()}

    res_table = pd.DataFrame({k: _strategy_metrics(r, min_obs=1) for k, r in returns_dict.items()}).T

    pit_es_dict = {
            k: _compute_pit_es_series(r, window=es_window, min_obs=es_min_obs)[1]
            for k, r in returns_dict.items()
    }

    all_keys = list(eq_dict.keys())
    default_palette = [
        '#1f4e78', '#d95f02', '#2ca02c', '#2e86c1', '#7f8c8d',
        '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d',
    ]
    resolved_styles: dict[str, tuple[str, str, float]] = {
        k: (default_palette[i % len(default_palette)], '-', 1.7)
        for i, k in enumerate(all_keys)
    }
    if style_map:
        resolved_styles.update(style_map)

    def _parse_series_specs(
        specs: list[str | tuple] | None, fallback: list[str]
    ) -> list[tuple[str, str, str, float]]:
        items = fallback if specs is None else specs
        parsed = []
        for item in items:
            if isinstance(item, tuple):
                k, col, ls, lw = item
                resolved_styles[k] = (col, ls, lw)
                parsed.append((k, col, ls, lw))
            else:
                col, ls, lw = resolved_styles.get(item, ('#1f4e78', '-', 1.7))
                parsed.append((item, col, ls, lw))
        return parsed

    plot_kwargs = _parse_series_specs(plot_kwargs, all_keys)
    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor('white')

    # --- Panel A: Cumulative Wealth ---
    ax = axes[0, 0]
    for k, col, ls, lw in plot_kwargs:
        eq = eq_dict[k]
        sh = res_table.loc[k, 'Sharpe'] if k in res_table.index and 'Sharpe' in res_table.columns else np.nan
        lbl = f'{k} (SR={sh:.2f})' if not np.isnan(sh) else k
        ax.plot(eq.index, eq.values, color=col, linestyle=ls, linewidth=lw, label=lbl)
    if log_scale:
        ax.set_yscale('log')
        ax.yaxis.set_minor_formatter(mtick.StrMethodFormatter('${x:,.1f}'))
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter('${x:,.1f}'))
    scale_txt = ', Log Scale' if log_scale else ''
    ax.set_title(f'A. Point-in-Time Cumulative Wealth ($1 Initial{scale_txt})', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Portfolio Value')
    ax.legend(loc='upper left', fontsize=8.5, frameon=True)
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel B: Underwater Drawdown Profile ---
    ax = axes[0, 1]
    for k, col, ls, lw in plot_kwargs:
        eq = eq_dict[k]
        dd = (eq / eq.cummax() - 1.0) * 100.0
        mdd = (
            res_table.loc[k, 'Max DD (%)']
            if k in res_table.index and 'Max DD (%)' in res_table.columns
            else float(dd.min())
        )
        ax.plot(dd.index, dd.values, color=col, linestyle=ls, linewidth=lw, label=f'{k} (MaxDD={mdd:.1f}%)')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title('B. Underwater Drawdown Profile (%)', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Drawdown (%)')
    ax.legend(loc='lower left', fontsize=8.5, frameon=True)
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel C: Rolling Point-in-Time Daily 95% Expected Shortfall ---
    ax = axes[1, 0]
    for k, col, ls, lw in plot_kwargs:
        pe = pit_es_dict[k] * 100.0
        ax.plot(pe.index, pe.values, color=col, linestyle=ls, linewidth=lw, label=f'{k} (Avg={pe.mean():.2f}%)')
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax.set_title(f'C. Point-in-Time Rolling {es_window}D Daily 95% Expected Shortfall (Loss %)', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Daily 95% ES (Loss %)')
    ax.legend(loc='upper right', fontsize=8.5, frameon=True)
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel D: Tail Loss Comparison (95% VaR vs Empirical & Normal 95% ES) ---
    ax = axes[1, 1]
    b_keys = list(res_table.index) if bar_keys is None else bar_keys
    x_pos = np.arange(len(b_keys))
    width = 0.27

    v_emp = [float(res_table.loc[k, '95% VaR (%)']) for k in b_keys]
    es_emp = [float(res_table.loc[k, '95% ES (%)']) for k in b_keys]
    es_nrm = [float(res_table.loc[k, 'Norm 95% ES (%)']) for k in b_keys]

    b1 = ax.bar(x_pos - width, v_emp, width, label='Realized 95% VaR', color='#2e86c1')
    b2 = ax.bar(x_pos, es_emp, width, label='Realized 95% ES (CVaR)', color='#d95f02')
    b3 = ax.bar(x_pos + width, es_nrm, width, label='Gaussian Normal 95% ES', color='#95a5a6')

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f'{h:.2f}%', ha='center', va='bottom', fontsize=7.5)

    if isinstance(short_labels, dict):
        tick_labels = [short_labels.get(k, k) for k in b_keys]
    elif isinstance(short_labels, list):
        tick_labels = short_labels
    else:
        tick_labels = [k.replace(' (', '\n(') for k in b_keys]

    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels, fontsize=8.5)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    positive_es = [v for v in es_emp if np.isfinite(v) and v > 0]
    if positive_es:
        ax.set_ylim(0, max(positive_es) * 1.18)
    ax.set_title('D. Daily Tail Risk: 95% VaR vs. Empirical & Gaussian 95% ES', fontsize=11.5, fontweight='bold')
    ax.set_ylabel('Daily Loss (%)')
    ax.legend(loc='upper left', fontsize=8.5, frameon=True)
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path is not None:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    if show:
        plt.show()
    return fig, axes


def evaluate_pnl_dict(
    pnl_dict: dict[str, pd.Series],
    bt_start: str = BT_CFG['START_DATE'],
    f_tot_df: pd.DataFrame | None = None,
    beta_dict: dict[str, pd.DataFrame] | None = None,
    facs: list[str] | None = None,
    correlation_factors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Computes performance, USD PC1 correlation, and factor variance dispersion for PnL series."""
    rows = []
    for name, p_raw in pnl_dict.items():
        p = p_raw.loc[bt_start:].dropna()
        m = _strategy_metrics(p)
        row = {
            'Strategy': name,
            'AnnRet (%)': m['Ann Ret (%)'],
            'AnnVol (%)': m['Ann Vol (%)'],
            'Sharpe': m['Sharpe'],
            'MaxDD (%)': m['Max DD (%)'],
            'Calmar': m['Calmar'],
        }
        corr_df = f_tot_df if correlation_factors is None else correlation_factors
        if corr_df is not None and 'USD' in corr_df:
            row['Corr(USD_PC1)'] = round(float(p.corr(corr_df['USD'])), 4)
        if f_tot_df is not None and beta_dict is not None and facs is not None and name in beta_dict:
            b = beta_dict[name]
            contrib = (b.shift(1) * f_tot_df[facs]).loc[p.index]
            recon = contrib.sum(axis=1, min_count=1)
            max_err = float((p - recon).abs().max())
            tot_v = float(p.var(ddof=1))
            active_facs = [c for c in facs if contrib[c].notna().any()]
            vs = pd.Series({
                c: float(np.cov(contrib[c].fillna(0.0), p, ddof=1)[0, 1] / tot_v * 100.0)
                for c in active_facs
            })
            row['ReconErr'] = f'{max_err:.1e}'
            row['FacVS_Range (%)'] = f'[{vs.min():.1f}, {vs.max():.1f}]'
            row['FacVS_Std (%)'] = round(float(vs.std(ddof=1)), 2)
        rows.append(row)
    return pd.DataFrame(rows).set_index('Strategy')


def compute_subperiod_sharpe(
    pnl_dict: dict[str, pd.Series],
    regimes: list[tuple[str, str, str]] | None = None,
) -> pd.DataFrame:
    """Computes annualized Sharpe ratios across macro FX regimes."""
    if regimes is None:
        regimes = [
            ('1989–1998 (Pre-Euro)', '1989', '1998'),
            ('1999–2007 (Pre-GFC)', '1999', '2007'),
            ('2008–2021 (ZIRP / QE)', '2008', '2021'),
            ('2022–2026 (Hiking Cycle)', '2022', '2026'),
        ]
    sub_rows = []
    for name, s in pnl_dict.items():
        row = {'Strategy': name}
        for r_name, y0, y1 in regimes:
            sub = s.loc[y0:y1].dropna()
            if len(sub) > 10 and sub.std(ddof=1) > 1e-12:
                sh = annualized(sub)[2]
                row[r_name] = round(float(sh), 2)
            else:
                row[r_name] = np.nan
        sub_rows.append(row)
    return pd.DataFrame(sub_rows).set_index('Strategy')


def plot_carry_spot_pnl(carry_pnl, spot_pnl, save_path='../output/factor_pnl_carry_vs_spot.png'):
    fac_tot_pnl = carry_pnl + spot_pnl
    fac_tot_pnl = fac_tot_pnl.dropna(how='all')
    bt_index = fac_tot_pnl.index

    order_pnl = fac_tot_pnl.sum().sort_values(ascending=False).index
    cum_carry = carry_pnl.loc[bt_index].fillna(0.0).cumsum() * 100
    cum_spot = spot_pnl.loc[bt_index].fillna(0.0).cumsum() * 100
    cum_tot = fac_tot_pnl.loc[bt_index].fillna(0.0).cumsum() * 100

    fig, axes = plt.subplots(2, 2, figsize=(19, 11.5), dpi=150)
    fig.patch.set_facecolor('white')

    # --- Panel A: Aggregate Carry vs. Spot vs. Total Strategy PnL ---
    ax = axes[0, 0]
    tot_carry_s = cum_carry.sum(axis=1)
    tot_spot_s = cum_spot.sum(axis=1)
    tot_net_s = cum_tot.sum(axis=1)

    ax.plot(tot_carry_s.index, tot_carry_s.values, color='#1b9e77', linewidth=2.2,
            label=f'Total Carry PnL ({tot_carry_s.iloc[-1]:+.1f}%)')
    ax.plot(tot_spot_s.index, tot_spot_s.values, color='#d62728', linewidth=1.8,
            label=f'Total Spot PnL ({tot_spot_s.iloc[-1]:+.1f}%)')
    ax.plot(tot_net_s.index, tot_net_s.values, color='#1f4e78', linewidth=2.3,
            label=f'Net Total PnL = Carry + Spot ({tot_net_s.iloc[-1]:+.1f}%)')
    ax.fill_between(tot_net_s.index, 0, tot_net_s.values, color='#1f4e78', alpha=0.08)
    ax.axhline(0, color='black', linestyle='--', linewidth=0.9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title('A. Aggregate Carry PnL = Sum of Carry + Spot', fontsize=11.5,
                 fontweight='bold')
    ax.set_ylabel('Cumulative Log Return (%)')
    ax.legend(loc='upper left', fontsize=9.0, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel B: Per-Factor Final Carry vs. Spot vs. Net Total Bar Chart ---
    ax = axes[0, 1]
    x_pos = np.arange(len(order_pnl))
    c_vals = [carry_pnl[c].sum() * 100.0 for c in order_pnl]
    s_vals = [spot_pnl[c].sum() * 100.0 for c in order_pnl]
    t_vals = [fac_tot_pnl[c].sum() * 100.0 for c in order_pnl]

    w = 0.38
    ax.bar(x_pos - w / 2, c_vals, width=w, color='#1b9e77', alpha=0.88, edgecolor='white', label='Cumulative Carry PnL')
    ax.bar(x_pos + w / 2, s_vals, width=w, color='#d62728', alpha=0.82, edgecolor='white', label='Cumulative Spot PnL')
    ax.scatter(x_pos, t_vals, color='#1f4e78', marker='D', s=52, zorder=5, label='Net Total PnL (Carry + Spot)')
    for i, tv in enumerate(t_vals):
        offset = 2.5 if tv >= 0 else -4.2
        ax.text(i, tv + offset, f'{tv:+.0f}%', ha='center', va='bottom' if tv >= 0 else 'top',
                fontsize=8.2, fontweight='bold', color='#1f4e78')

    ax.axhline(0, color='black', linewidth=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(order_pnl, fontsize=9.5)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title('B. Cumulative PnL Attribution: Carry vs. Spot vs. Net Total (1989–2026)', fontsize=11.5,
                 fontweight='bold')
    ax.set_ylabel('Cumulative Return (%)')
    ax.legend(loc='upper right', fontsize=8.8, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, axis='y', linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel C: Cumulative Factor Carry PnL Over Time ---
    ax = axes[1, 0]
    for c in order_pnl:
        ax.plot(cum_carry.index, cum_carry[c].values, color=plot.CCY_COLORS[c], linewidth=2.0,
                label=f'{c} ({cum_carry[c].iloc[-1]:+.1f}%)')
    ax.axhline(0, color='black', linestyle=':', linewidth=0.8)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title('C. Cumulative Carry PnL', fontsize=11.5,
                 fontweight='bold')
    ax.set_ylabel('Cumulative Carry PnL (%)')
    ax.legend(loc='upper left', ncol=3, fontsize=8.0, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    # --- Panel D: Cumulative Factor Spot PnL Over Time ---
    ax = axes[1, 1]
    for c in order_pnl:
        ax.plot(cum_spot.index, cum_spot[c].values, color=plot.CCY_COLORS[c], linewidth=2.0,
                label=f'{c} ({cum_spot[c].iloc[-1]:+.1f}%)')
    ax.axhline(0, color='black', linestyle='--', linewidth=0.9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_title('D. Cumulative Spot PnL', fontsize=11.5,
                 fontweight='bold')
    ax.set_ylabel('Cumulative Spot PnL (%)')
    ax.legend(loc='lower left', ncol=3, fontsize=8.0, frameon=True, facecolor='#f8f9fa')
    ax.grid(True, linestyle='--', alpha=0.35)
    sns.despine(ax=ax)

    fig.suptitle('Carry Strategy PnL Decomposition',
                 fontsize=13.8, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def turnover(sig, win=260):
    d = 0.5 * sig.diff().abs().sum(axis=1) / sig.abs().sum(axis=1)
    tov = d.rolling(win, min_periods=win//3).median()
    return tov

def holding_period(sig, win=260):
    return 1 / turnover(sig, win)