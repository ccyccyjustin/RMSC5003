import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
import pandas as pd
import statsmodels.api as sm
import scipy.stats as sp_stats
from typing import Any, Mapping, Sequence
import matplotlib.ticker as mtick

_BUCKET_LABELS = {
    'month': {
        1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
        7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec',
    },
    'dayofweek': {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri'},
    'week': {w: f'W{w}' for w in range(1, 54)},
}

CCY_COLORS = {
    'USD': '#1f4e78', 'EUR': '#2e86c1', 'DEM': '#85c1e9', 'JPY': '#d95f02',
    'GBP': '#1b9e77', 'CHF': '#e7298a', 'CAD': '#e6ab02', 'AUD': '#7570b3',
    'NZD': '#66a61e', 'NOK': '#a6761d', 'SEK': '#666666',
}

DEFAULT_COLS = ['#d62728', '#e67e22', '#2e86c1', '#1b9e77']


CMAP = sns.diverging_palette(20, 220, as_cmap=True)

def heatmap(df, figsize=(10, 5), title=None, annot=True, ax=None, cbar=False, **kwargs):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=figsize)
        if title is not None:
            fig.suptitle(title, y=1)
    elif title is not None:
        ax.set_title(title, fontweight='bold')

    sns.heatmap(df, annot=annot, cmap=CMAP, ax=ax, cbar=cbar, **kwargs)
    ax.tick_params(axis='y', rotation=0)

    if standalone:
        plt.tight_layout()
        plt.show()
    return ax


def corr_map(corr, cluster=True, method='complete', title=None, dist_mat=None, **kwargs):
    def is_diag(X):
        matrix = np.zeros(X.shape, dtype=bool)
        np.fill_diagonal(matrix, True)
        return matrix

    mask = is_diag(corr)
    kwargs = {**{"fmt": '.0f', 'center': 0, 'vmin': -100, 'vmax': 100}, **kwargs}

    if not cluster:
        return heatmap(corr.mask(mask) * 100, figsize=(10, 10), title=title,**kwargs)

    if dist_mat is None:
        dist_mat = 1 - abs(corr)
    Z = linkage(squareform(dist_mat), method)
    g = sns.clustermap(corr * 100, row_linkage=Z, col_linkage=Z,
                       mask=mask, annot=True, cmap=CMAP, **kwargs)
    if title is not None:
        g.ax_col_dendrogram.set_title(title)
    return g


def subplot_dict(d, ncols=3, kind='line'):
    n_plot = len(d)

    # 3. Initialize Matplotlib subplots dynamically
    nrows = int(np.ceil(n_plot / 3))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 2 * nrows))

    for i, (key, df) in enumerate(d.items()):
        ax = axes[i // ncols][i % ncols]
        df.plot(ax=ax, label=key, kind=kind)
        ax.set_title(f"{key}")
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    plt.tight_layout()
    plt.show()


def add_callout_box(
        ax: plt.Axes, text: str, xy: tuple[float, float] = (0.02, 0.04),
        ha: str = "left", va: str = "bottom", fc: str = "#fff8e7", ec: str = "#e67e22", fontsize: float = 8.0,
) -> None:
    ax.text(xy[0], xy[1], text, transform=ax.transAxes, fontsize=fontsize, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=fc, edgecolor=ec, alpha=0.95))


def plot_scatter_ols(
        x: pd.Series, y: pd.Series, ax: plt.Axes=None, *,
        title: str='', xlabel: str='', ylabel: str='', point_label: str = "Observations",
        color: str = "#1f4e78", line_color: str = "#c0392b", line_ls: str = "--",
        annotate_offsets: Mapping[str, tuple[int, int]] | None = None, annotate_color: str | None = None,
        highlight_mask: pd.Series | None = None, highlight_label: str | None = None,
        fit_label: str | None = None, callout: dict[str, Any] | None = None,
        y_pct: bool = False, legend_loc: str = "upper right", s: float = 100.0, alpha: float = 0.90,
) -> None:
    """Reusable scatter plot + OLS trendline + optional point labels, highlights, and callout."""
    x = pd.Series(x)
    y = pd.Series(y)
    j = pd.concat({"x": x, "y": y}, axis=1).dropna()
    if ax is None:
        fig, ax = plt.subplots()
    if highlight_mask is not None:
        hm = highlight_mask.reindex(j.index).fillna(False)
        ax.scatter(j.loc[~hm, "x"], j.loc[~hm, "y"], s=s, alpha=alpha, color=color, edgecolors="none",
                   label=point_label)
        ax.scatter(j.loc[hm, "x"], j.loc[hm, "y"], s=s * 1.9, alpha=0.80, color="#c0392b", edgecolors="white",
                   lw=0.4, label=highlight_label or "Highlight")
    else:
        ax.scatter(j["x"], j["y"], s=s, alpha=alpha, color=color, edgecolors="white", lw=0.5, zorder=5,
                   label=point_label)

    ols = sm.OLS(j["y"].to_numpy(), sm.add_constant(j["x"].to_numpy())).fit()
    lo, hi = (j["x"].quantile(0.002), j["x"].quantile(0.998)) if len(j) > 100 else (
    j["x"].min() - 0.3, j["x"].max() + 0.3)
    xl = np.linspace(lo, hi, 60)
    lbl = fit_label or f"OLS Fit: $r = {j['x'].corr(j['y']):+.3f}$ ($R^2 = {ols.rsquared:.2f}$)"
    ax.plot(xl, ols.params[0] + ols.params[1] * xl, color=line_color, ls=line_ls, lw=2.1, label=lbl)

    if annotate_offsets is not None:
        ac = annotate_color or color
        for idx_lbl, row in j.iterrows():
            key = str(idx_lbl)
            if key in annotate_offsets or len(j) <= 15:
                ax.annotate(key, (row["x"], row["y"]), textcoords="offset points",
                            xytext=annotate_offsets.get(key, (6, 4)), fontsize=9.1, fontweight="bold", color=ac)

    ax.axhline(0, color="black", ls=":", lw=0.9);
    ax.axvline(0, color="black", ls=":", lw=0.9)
    if y_pct:
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    if callout:
        add_callout_box(ax, **callout)
    ax.set_xlabel(xlabel);
    ax.set_ylabel(ylabel);
    ax.set_title(title, fontsize=10.9, fontweight="bold")
    ax.legend(loc=legend_loc, fontsize=8.2, frameon=True, facecolor="#f8f9fa")
    ax.grid(True, ls="--", alpha=0.35);
    sns.despine(ax=ax)


import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd


def plot_twin_ts_scatter(
    x: pd.Series,
    y: pd.Series,
    x_label: str | None = None,
    y_label: str | None = None,
    title: str | None = None,
    ts_title: str | None = None,
    scatter_title: str | None = None,
    x_color: str = '#1f4e78',
    y_color: str = '#c0392b',
    align_ts: bool = False,
    zero_lines: bool = False,
    figsize: tuple[float, float] = (16, 4.8),
    scatter_kws: dict | None = None,
    show: bool = True,
) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes, plt.Axes]]:
    """1x3 GridSpec plot: twin-axis time series of X & Y (cols 0-1) + OLS scatter (col 2)."""
    if isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise ValueError(f'x must be a 1D Series (got {x.shape[1]} columns).')
        x = x.iloc[:, 0]
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f'y must be a 1D Series (got {y.shape[1]} columns).')
        y = y.iloc[:, 0]

    x_lbl = x_label or (str(x.name) if x.name is not None else 'X')
    y_lbl = y_label or (str(y.name) if y.name is not None else 'Y')

    joint = pd.concat({'x': x.astype(float), 'y': y.astype(float)}, axis=1).sort_index()
    ts_df = joint.dropna() if align_ts else joint
    sc_df = joint.dropna()

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    fig.patch.set_facecolor('white')
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.10)

    # --- Cols 0..1: Dual-axis time series ---
    ax_l = fig.add_subplot(gs[0, :2])
    ax_r = ax_l.twinx()

    l1, = ax_l.plot(ts_df.index, ts_df['x'], color=x_color, lw=1.4, alpha=0.95, label=x_lbl)
    l2, = ax_r.plot(ts_df.index, ts_df['y'], color=y_color, lw=1.3, alpha=0.85, label=y_lbl)

    if zero_lines:
        ax_l.axhline(0, color=x_color, ls=':', lw=0.8, alpha=0.5)
        ax_r.axhline(0, color=y_color, ls=':', lw=0.8, alpha=0.5)

    ax_l.set_ylabel(x_lbl, color=x_color, fontweight='bold')
    ax_l.tick_params(axis='y', colors=x_color)
    ax_l.spines['left'].set_color(x_color)
    ax_l.spines['top'].set_visible(False)

    ax_r.set_ylabel(y_lbl, color=y_color, fontweight='bold')
    ax_r.tick_params(axis='y', colors=y_color)
    ax_r.spines['right'].set_color(y_color)
    ax_r.spines['top'].set_visible(False)

    ax_l.set_xlabel('Date')
    ax_l.set_title(ts_title or f'{x_lbl} vs. {y_lbl}', fontsize=11, fontweight='bold')
    ax_l.grid(True, ls='--', alpha=0.35)
    ax_l.legend([l1, l2], [x_lbl, y_lbl], loc='upper left', fontsize=8.5, frameon=True, facecolor='#f8f9fa')

    # --- Col 2: OLS scatter reusing plot_scatter_ols() ---
    ax_sc = fig.add_subplot(gs[0, 2])
    # If placing this in stats.py instead of plot.py, change to `plot.plot_scatter_ols(...)`
    plot_scatter_ols(sc_df['x'], sc_df['y'], ax=ax_sc, **(scatter_kws or {}))
    if not ax_sc.get_xlabel():
        ax_sc.set_xlabel(x_lbl)
    if not ax_sc.get_ylabel():
        ax_sc.set_ylabel(y_lbl)
    if scatter_title is not None:
        ax_sc.set_title(scatter_title, fontsize=11, fontweight='bold')

    if title:
        fig.suptitle(title, fontsize=13, fontweight='bold')

    if show:
        plt.show()
    return fig, (ax_l, ax_r, ax_sc)


def plot_grouped_bars_with_overlay(
        ax: plt.Axes, x_labels: Sequence[str], bars: Sequence[dict[str, Any]], *,
        title: str, ylabel: str, xlabel: str | None = None, ylim: tuple[float, float] | None = None,
        line_overlay: dict[str, Any] | None = None, callout: dict[str, Any] | None = None,
        legend_loc: str = "upper right",
) -> None:
    """Reusable grouped bar chart with optional 95% CI error bars and twin-axis line overlay."""
    x = np.arange(len(x_labels))
    w = min(0.72 / max(len(bars), 1), 0.36)
    offsets = (np.arange(len(bars)) - (len(bars) - 1) / 2.0) * w

    for off, cfg in zip(offsets, bars):
        yerr = 1.96 * np.asarray(cfg["se"]) if cfg.get("se") is not None else None
        ax.bar(x + off, cfg["values"], yerr=yerr, capsize=3.3 if yerr is not None else 0,
               width=w, color=cfg["color"], alpha=cfg.get("alpha", 0.88), edgecolor="white", label=cfg["label"])
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8);
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylim:
        ax.set_ylim(*ylim)

    handles, labels = ax.get_legend_handles_labels()
    if line_overlay is not None:
        ax2 = ax.twinx()
        ax2.plot(x + line_overlay.get("x_offset", 0.0), line_overlay["values"], line_overlay.get("fmt", "o-"),
                 color=line_overlay["color"], lw=2.2, ms=7.2, label=line_overlay["label"])
        ax2.set_ylabel(line_overlay["ylabel"], color=line_overlay["color"])
        if line_overlay.get("ylim"):
            ax2.set_ylim(*line_overlay["ylim"])
        if line_overlay.get("y_pct"):
            ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
        sns.despine(ax=ax, right=False)
    else:
        sns.despine(ax=ax)

    if callout:
        add_callout_box(ax, **callout)
    ax.set_title(title, fontsize=10.8, fontweight="bold")
    ax.legend(handles, labels, loc=legend_loc, fontsize=8.0, frameon=True, facecolor="#f8f9fa")
    ax.grid(True, axis="y", ls="--", alpha=0.35)


def plot_tstat_bars(
        ax: plt.Axes, x_labels: Sequence[str], series: Sequence[dict[str, Any]], *,
        title: str, ylabel: str, xlabel: str | None = None, ylim: tuple[float, float] | None = None,
        sig_level: float = 1.96, callout: dict[str, Any] | None = None,
        legend_loc: str = "upper right", legend_ncol: int = 1,
) -> None:
    """Reusable grouped t-statistic bar chart with ±1.96 thresholds and value annotations."""
    x = np.arange(len(x_labels))
    w = min(0.76 / max(len(series), 1), 0.56)
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w

    for off, cfg in zip(offsets, series):
        vals = cfg["values"]
        ax.bar(x + off, vals, width=w, color=cfg["color"], alpha=cfg.get("alpha", 0.90),
               edgecolor="white", label=cfg.get("label"))
        if cfg.get("annotate", True):
            fmt, pad = cfg.get("fmt", "{:+.2f}"), cfg.get("pad", 0.18)
            for i, v in enumerate(vals):
                ax.text(i + off, v + (pad if v >= 0 else -pad * 2.0), fmt.format(v),
                        ha="center", fontsize=8.0, fontweight="bold", color=cfg.get("text_color", "#222222"))

    ax.axhline(+sig_level, color="#444444", ls="--", lw=1.0, label=rf"5% Significance ($t = \pm {sig_level}$)")
    ax.axhline(-sig_level, color="#444444", ls="--", lw=1.0);
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x);
    ax.set_xticklabels(x_labels, fontsize=8.6);
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylim:
        ax.set_ylim(*ylim)
    if callout:
        add_callout_box(ax, **callout)
    ax.set_title(title, fontsize=10.7, fontweight="bold")
    ax.legend(loc=legend_loc, ncol=legend_ncol, fontsize=8.0, frameon=True, facecolor="#f8f9fa")
    ax.grid(True, axis="y", ls="--", alpha=0.35);
    sns.despine(ax=ax)


def plot_return_distribution(
        ax: plt.Axes, returns: pd.Series, *, ind_name: str = 'Weekly HML Carry',
        title: str, xlabel: str, crash_threshold: float = -3.0,
        clip_bounds: tuple[float, float] = (-8.0, 6.0), callout: dict[str, Any] | None = None,
) -> None:
    """Empirical histogram vs. Gaussian benchmark with shaded crash tail."""
    mu, sd = returns.mean(), returns.std()
    bins = np.linspace(clip_bounds[0], clip_bounds[1], 58)
    ax.hist(returns.clip(*clip_bounds).to_numpy(), bins=bins, density=True, color="#2e86c1", alpha=0.55,
            edgecolor="white", label=f"Empirical {ind_name} Returns (n={len(returns):,})")
    xg = np.linspace(clip_bounds[0], clip_bounds[1], 300)
    ax.plot(xg, sp_stats.norm.pdf(xg, mu, sd), color="#333333", ls="--", lw=2.0,
            label="Gaussian Benchmark (Same Mean & Vol)")
    n_emp = int((returns < crash_threshold).sum())
    n_nor = float(sp_stats.norm.cdf(crash_threshold, mu, sd) * len(returns))
    ax.axvspan(clip_bounds[0], crash_threshold, color="#c0392b", alpha=0.12,
               label=f"Crash Tail (< {crash_threshold:g}%/wk: {n_emp} actual vs. {n_nor:.1f} Normal = {n_emp / max(n_nor, 1e-6):.1f}×)")
    ax.axvline(0, color="black", lw=0.9)
    if callout:
        add_callout_box(ax, **callout)
    ax.set_xlim(*clip_bounds);
    ax.set_xlabel(xlabel);
    ax.set_ylabel("Probability Density")
    ax.set_title(title, fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.9, frameon=True, facecolor="#f8f9fa")
    ax.grid(True, ls="--", alpha=0.35);
    sns.despine(ax=ax)


