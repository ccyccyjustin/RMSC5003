import numpy as np
import pandas as pd
import os
import utils as ut
import pandas_market_calendars as mcal
import plot

cfg = ut.load_yml(os.path.dirname(__file__) + '/../config.yml')

CAL = mcal.get_calendar(cfg['CALENDAR']['EXCHANGE'])
TRADING_DAYS = CAL.valid_days(
    start_date=cfg['CALENDAR']['START_DATE'], end_date=cfg['CALENDAR']['END_DATE']
)
DATASET_MAP = pd.read_csv('../data/dataset_mapping.csv', index_col=0)

def cache_datasets():
    df_dict = {}
    years = ['1986_2006', '2006_2026']
    for i, year in enumerate(years):
        sheets_dict = pd.read_excel(f'../data/bloomberg_data_{year}.xlsx', sheet_name=None, index_col=0)
        for name, df in sheets_dict.items():
            is_wide_format = 'date' in df.index[0].lower()
            if is_wide_format:
                df = df.iloc[1:]
            else:
                df = df.reset_index()
                cols = df.columns
                id = cols[cols.str.lower().isin(['id', 'sec'])]
                date = cols[cols.str.lower().str.contains('date')]
                val = cols[cols.str.lower().str.contains('value')]
                assert max(len(id), len(date), len(val)) == 1
                df = df.pivot(index=date[0], columns=id[0], values=val[0])

            df.index.name = 'Date'
            df.index = pd.to_datetime(df.index)

            if name not in df_dict:
                df_dict[name] = df
            else:
                df_dict[name] = df_dict[name].combine_first(df)
            if i == len(years) - 1:
                df_dict[name].to_csv(f'../data/raw/{name}.csv')


def reindex_df(df):
    df.index = pd.to_datetime(df.index)
    df = df.asfreq('D')
    trading_days = TRADING_DAYS.tz_localize(None)

    df_reindexed = df.reindex(trading_days)
    future_date = df_reindexed.bfill().isna().all(axis=1)
    df_reindexed = df_reindexed.loc[~future_date, :]
    return df_reindexed


def resolve_sec(col_name: str, dataset_map, direction_map=cfg['DIRECTION']):
    """Resolves any column name to its underlying currency and net directional multiplier.

    Direction Logic:
    - Standard quote convention direction is defined by direction_map[ccy].
    - If a currency pair is quoted in reverse (e.g. 'USDEUR' vs 'EUR' / 'EURUSD',
    or 'JPYUSD' vs 'USDJPY'), the direction is flipped by -1.0.
    """

    for ccy, tickers in dataset_map.items():
        # 1. Direct match with mapped tickers
        if not isinstance(tickers, str):
            continue

        if tickers in col_name:
            base_dir = direction_map[ccy]  # USDCCY or CCYUSD?
            # 2. Check for explicit 6-letter currency pair flip
            if f'USD{ccy}' in col_name and (base_dir < 0):
                ccy = f'USD{ccy}'
            if f'{ccy}USD' in col_name and (base_dir > 0):
                ccy = f'{ccy}USD'
            return ccy
    return col_name

def ffill_by_sec(df, ffill_limit_by_sec):
    for col in df.columns:
        if col in ffill_limit_by_sec:
            df[col] = df[col].ffill(limit=ffill_limit_by_sec[col])
        else:
            df[col] = df[col].ffill(limit=ffill_limit_by_sec['DEFAULT'])
    return df


def clean_datasets(filenames):
    for f in filenames:
        df = pd.read_csv(f'../data/raw/{f}.csv', index_col=0)
        df = reindex_df(df)
        if f == 'USDSpot':
            continue
        if f != 'Liquidity':
            df = df.rename(columns=lambda s: resolve_sec(s, DATASET_MAP.loc[f]))

        if f in cfg['FFILL_LIMIT']:
            ffill_limit_by_sec = cfg['FFILL_LIMIT'][f]
            df = ffill_by_sec(df, ffill_limit_by_sec)
        else:
            df = df.ffill(limit=cfg['FFILL_LIMIT']['DEFAULT'])

        if f == 'Spot':
            for sec, sec_end in cfg['END_DATE'].items():
                df.loc[df.index > pd.Timestamp(sec_end), sec] = np.nan
        df.to_csv(f'../data/processed/{f}.csv')


def freq_check(df, **kwargs):
    orig_count = df.groupby(df.index.year).count()
    ffill_count = df.ffill(limit=260).groupby(df.index.year).count()
    freq_check = orig_count / ffill_count
    plot.heatmap(freq_check, vmin=-1, vmax=1, **kwargs)


if __name__ == '__main__':
    from pathlib import Path
    cache_datasets()
    filenames = list(DATASET_MAP.index)
    clean_datasets(filenames)