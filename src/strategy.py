import pandas as pd

def create_pair_returns(df, base_ccy=None):
    df_pairs = pd.DataFrame()
    df2 = df.copy()

    if base_ccy is not None:
        df2[base_ccy] = 0.0

    cols = df2.columns
    cols_sort = sorted(cols)
    for (i, col1) in enumerate(cols_sort):
        for col2 in cols_sort[i+1:]:
            df_pairs[f'{col1}{col2}'] = df2[col1] - df2[col2]
    return df_pairs

def macd(df, win):
    fast = df.rolling(win, min_periods=win//3).mean()
    slow = df.rolling(win * 3, min_periods=win).mean()
    return fast - slow