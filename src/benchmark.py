"""BenchmarkStrategy inputs, close-of-day positions and next-day gross returns."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

import strategy as st
from backtest import portfolio_pnl
from fx_data import CONFIG, DATA_DIR, RESEARCH_DIR, ROOT, legacy_spot_inputs, read_panel
from utils import load_yml
from volatility import ewm_cov

BT = CONFIG["BACKTEST"]


@dataclass
class BenchmarkInputs:
    """Daily CCY/USD panels. Carry is annualized and returns are in decimal units."""
    rets_u: pd.DataFrame
    carry: pd.DataFrame
    carry_returns: pd.DataFrame
    total_returns: pd.DataFrame
    cov_secs: pd.DataFrame
    signal: pd.DataFrame


def prepare_inputs(rets_u, annual_carry, *, cov_span=BT["COV_SPAN"],
                   min_cov_obs=BT["MIN_COV_OBS"], end_dates=None,
                   legacy_delisting=False):
    carry = annual_carry.ffill(limit=2)
    days = rets_u.index.to_series().diff().dt.days.fillna(1.0).clip(upper=5)
    carry_returns = carry.shift(1).mul(days / 360, axis=0)
    signal = st.remove_invalid_signal(carry, shift=0 if legacy_delisting else 1, end_dates=end_dates)
    return BenchmarkInputs(rets_u, carry, carry_returns, rets_u + carry_returns,
                           ewm_cov(rets_u, span=cov_span, min_periods=min_cov_obs),
                           signal.where(rets_u.notna()))


def load_inputs(data_dir: Path = RESEARCH_DIR, **kwargs) -> BenchmarkInputs:
    return prepare_inputs(read_panel("rets_u", data_dir), read_panel("ImpCarry1M_ann", data_dir), **kwargs)


def strategy_weights(inputs: BenchmarkInputs, variant="demeaned", target_vol=BT["TARGET_VOL"],
                     mvo_win=780, mvo_shrink=0.33) -> pd.DataFrame:
    signal = inputs.signal
    secs = list(inputs.rets_u.columns)
    if variant == "mvo":
        raw = st.rolling_mvo(signal, inputs.cov_secs, secs, win=mvo_win, mu_win=1,
                             shrink_off_diag=mvo_shrink,
                             tradable_df=signal.notna() & inputs.total_returns[secs].notna())
    elif variant == "demeaned":
        raw = signal.sub(signal.mean(axis=1), axis=0)
    elif variant == "ranked_pairs":
        ranks = signal.rank(pct=True, axis=1)
        pairs = st.create_pair_returns(ranks.sub(ranks.mean(axis=1), axis=0), base_ccy="USD")
        return st.build_baseline_carry_signal(pairs, secs, inputs.cov_secs, target_vol)
    else:
        raise ValueError(f"Unknown portfolio variant: {variant}")
    return st.norm_pt_vol(raw, inputs.cov_secs, secs, target_vol)


def build_benchmark_baseline(data_dir=RESEARCH_DIR, variant="demeaned", target_vol=BT["TARGET_VOL"],
                             cov_span=BT["COV_SPAN"], min_cov_obs=BT["MIN_COV_OBS"],
                             mvo_win=780, mvo_shrink=0.33) -> dict:
    """Return the established overlay record, with gross PnL before trading costs."""
    inputs = load_inputs(data_dir, cov_span=cov_span, min_cov_obs=min_cov_obs)
    w = strategy_weights(inputs, variant, target_vol, mvo_win, mvo_shrink)
    return {"rets_u": inputs.rets_u, "carry": inputs.carry, "tot": inputs.total_returns,
            "w": w, "pnl": portfolio_pnl(w, inputs.total_returns), "secs": list(w.columns)}


@dataclass
class BenchmarkData:
    spot: pd.DataFrame
    rets_u: pd.DataFrame
    carry: pd.DataFrame
    total_returns: pd.DataFrame
    weights: pd.DataFrame
    pnl: pd.Series
    cov_secs: pd.DataFrame


def build_benchmark_data(
    data_dir: str | Path = DATA_DIR,
    config_path: str | Path = ROOT / "config.yml",
    start: str = "1986-01-01",
    end: str | None = None,
    target_vol: float = BT["TARGET_VOL"],
    *, source: str = "research",
) -> BenchmarkData:
    """Build S0 from research inputs, or replay the historical observed-spot calendar."""
    cfg = load_yml(config_path)
    if source == "research":
        research = Path(data_dir) / "research"
        spot = read_panel("Spot", research).loc[start:end]
        rets_u = read_panel("rets_u", research).loc[start:end]
        carry = read_panel("ImpCarry1M_ann", research).loc[start:end]
    elif source == "workbook":
        spot, rets_u, carry = legacy_spot_inputs(data_dir, cfg, start, end)
    else:
        raise ValueError(f"Unknown benchmark source: {source}")
    inputs = prepare_inputs(rets_u, carry, cov_span=cfg["BACKTEST"].get("COV_SPAN", 120),
                            min_cov_obs=cfg["BACKTEST"].get("MIN_COV_OBS", 60),
                            end_dates=cfg.get("END_DATE", {}), legacy_delisting=(source == "workbook"))
    weights = strategy_weights(inputs, target_vol=target_vol)
    pnl = portfolio_pnl(weights, inputs.total_returns)
    return BenchmarkData(
        spot=spot,
        rets_u=rets_u,
        carry=inputs.carry,
        total_returns=inputs.total_returns,
        weights=weights,
        pnl=pnl.rename("BenchmarkStrategy"),
        cov_secs=inputs.cov_secs,
    )
