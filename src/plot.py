import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

CMAP = sns.diverging_palette(20, 220, as_cmap=True)

def heatmap(df, figsize=(10, 5), title=None, annot=True, **kwargs):
    fig, ax = plt.subplots(figsize=figsize)
    fig.suptitle(title, y=1)
    sns.heatmap(df, annot=annot, cmap=CMAP, ax=ax, cbar=False, **kwargs)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()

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