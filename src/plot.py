import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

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