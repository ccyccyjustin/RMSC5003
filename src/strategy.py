import pandas as pd

def create_pair_returns(df):
    df_pairs = pd.DataFrame()
    cols_sort = sorted(df.columns)
    for (i, col1) in enumerate(cols_sort):
        for col2 in cols_sort[i+1:]:
            df_pairs[f'{col1}{col2}'] = df[col1] - df[col2]
    return df_pairs