import numpy as np
import pandas as pd
import os
import utils as ut
import clean_data as dat

cfg = ut.load_yml(os.path.dirname(__file__) + '/../config.yml')

def resolve_sec(s):
    for ccy in dat.DATASET_MAP.loc['Spot'].index:
        if ccy in s:
            return ccy
    return None

def clean_datasets(filenames):
    df_dict = {}
    for f in filenames:
        df = pd.read_csv(f'../data/raw/{f}Volume.csv', index_col=0)
        df_dict[f] = df.rename(columns=resolve_sec)
    df_dict = pd.concat(df_dict, names=['Sec', 'Curncy'], axis=1)
    df_dict.to_csv(f'../data/processed/FXV.csv')
    return df_dict

if __name__ == '__main__':
    filenames = ['Ticker', 'Spot', 'Forward', 'NDF', 'FXSwap', 'CurrencySwap', 'Option']
    clean_datasets(filenames)