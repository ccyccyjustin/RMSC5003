# RMSC5003 FX Carry

Run the research pipeline from the repository root with Python 3.10 or later.
The two Bloomberg workbooks and the ticker mapping are tracked in `data/`.
The daily research panels are generated locally.

## Rebuild the benchmark

```sh
python -m pip install -r requirements.txt
python src/clean_data.py
cd notebook
jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=1800 --output-dir=../output/runs EDA.ipynb
jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=1800 --output-dir=../output/runs PCA.ipynb
jupyter nbconvert --execute --to notebook --ExecutePreprocessor.timeout=1800 --output-dir=../output/runs BenchmarkStrategy.ipynb
```

EDA creates the spot returns and annualized 1M and 3M carry panels. PCA writes
the factor loadings used for attribution. BenchmarkStrategy compares S0 with
four MVO shrinkage choices and writes its figures to `output/benchmark/`.
For the separate FX volume study, run `python src/liquidity.py` from the root
after cleaning. Option Skew uses `linearmodels` for panel fixed-effects estimates.

## Portfolio and evaluation conventions

- `src/benchmark.py` owns input preparation and benchmark weights. S0 uses
  demeaned 1M carry, the configured spot EWMA covariance and a 10% ex-ante
  volatility target. MVO changes the signal construction. The archived
  all-pair strategy uses cross-sectional ranks.
- `backtest.portfolio_pnl` applies close-t weights to the next return. Carry
  accrues at the previous available annual rate times elapsed days (capped at
  five) divided by 360. An entirely missing portfolio remains missing.
- The benchmark table and dashboard use the same gross daily PnL, start date
  and simple-compounded wealth. Factor reconstruction uses total returns
  while USD correlation uses spot factors.
- Overlay multipliers have their own signal lag in addition to the position
  lag. Net PnL deducts the absolute change in leg weights at 1 bp per unit
  of turnover by default. Historical overlay smoothness tables report drawdown
  in cumulative log-return points. Group-deck drawdowns use simple wealth.
- The daily and weekly VaR studies rank nine currencies by 3M carry. The daily
  portfolio uses complete observations and elapsed days/365. The Friday
  portfolio accrues carry at 1/52. Their static estimators take positive losses
  and a confidence level. The rolling risk models in `var_backtest` take
  returns and a tail probability. Historical simulation uses fractional weight
  at the quantile boundary, while the benchmark performance table uses an
  interpolated quantile and inclusive tail average.

## Risk models and reports

Install `python -m pip install -r requirements-garch.txt` in addition to the
base dependencies. After EDA, execute either GARCH notebook from `notebook/`.
The simplified specification uses symmetric GARCH-t margins and filtered
historical innovations. The full specification selects between GARCH and GJR
by AIC. Both use the research-calendar S0 and compare their forecasts with
historical simulation and EWMA on common out-of-sample dates.

The earlier GARCH reports in the root of `output/` used observed spot dates,
later-workbook precedence and an observation-date DEM mask. To replay that
input series, pass `benchmark_source="workbook"` to
`garch_analysis.run_full_analysis`. From 1989-01-30 this yields 9,848 valid
daily returns versus 9,511 on the benchmark calendar. New model runs write to
`output/garch_dcc/` and `output/garch_dcc_simple/`. The 3M tail studies
write to `output/carry_var_weekly/` and `output/carry_var_daily/`.

From the root, run `python -m unittest discover -s src -v` for the execution
and risk-model checks. Run the Overlay notebooks after EDA. To rebuild the
presentation inputs, run `python slides/overlay_signals/make_figures.py`
followed by `python slides/overlay_signals/make_group_slides.py`.
`archive/` and the tracked files under `output/executed/` contain historical
research and execution snapshots.
