import pandas as pd
from fx_data import DATA_DIR
import clean_data as dat


def resolve_sec(s):
    for ccy in dat.DATASET_MAP.loc['Spot'].index:
        if ccy in s:
            return ccy
    return None

def clean_datasets(filenames):
    df_dict = {}
    for f in filenames:
        df = pd.read_csv(DATA_DIR / 'raw' / f'{f}Volume.csv', index_col=0)
        df_dict[f] = df.rename(columns=resolve_sec)
    df_dict = pd.concat(df_dict, names=['Sec', 'Curncy'], axis=1)
    (DATA_DIR / 'processed').mkdir(exist_ok=True)
    df_dict.to_csv(DATA_DIR / 'processed' / 'FXV.csv')
    return df_dict

if __name__ == '__main__':
    filenames = ['Ticker', 'Spot', 'Forward', 'NDF', 'FXSwap', 'CurrencySwap', 'Option']
    clean_datasets(filenames)