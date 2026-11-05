import pandas as pd

def cache_datasets():
    sheets_dict = pd.read_excel('../data/bloomberg_data.xlsx', sheet_name=None, index_col=0)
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
        df.to_csv(f'../data/raw/{name}.csv')

if __name__ == '__main__':
    cache_datasets()