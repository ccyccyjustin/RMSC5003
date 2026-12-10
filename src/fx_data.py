"""Bloomberg workbook inputs and CCY/USD return conventions."""
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from utils import load_yml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESEARCH_DIR = DATA_DIR / "research"
CONFIG = load_yml(ROOT / "config.yml")


def read_panel(name: str, data_dir: Path = RESEARCH_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / f"{name}.csv", index_col=0, parse_dates=True)


def workbook_path(data_dir: Path, stem: str) -> Path:
    """Accepts both the clean and Windows-download duplicate file names."""
    candidates = [data_dir / f"{stem}.xlsx", data_dir / f"{stem}__1_.xlsx"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Bloomberg workbook not found: {stem}.xlsx in {data_dir}")


def wide_sheet(frame: pd.DataFrame, *, short_names: bool = False) -> pd.DataFrame:
    """Drop the Bloomberg description row and index observations by date."""
    frame = frame.iloc[1:].copy()
    frame.index = pd.to_datetime(frame.index, errors="coerce")
    frame = frame.loc[frame.index.notna()]
    frame.index.name = "Date"
    if short_names:
        frame.columns = [str(col).split()[0] for col in frame.columns]
        frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame


def read_bloomberg_sheet(path: Path, sheet: str) -> pd.DataFrame:
    frame = wide_sheet(pd.read_excel(path, sheet_name=sheet, index_col=0), short_names=True)
    return frame.loc[~frame.index.duplicated(keep="last")].sort_index()


def load_stitched_sheet(data_dir: str | Path, sheet: str, *, overlap: str = "last") -> pd.DataFrame:
    """Loads and stitches the 1986-2006 and 2006-2026 workbooks."""
    data_dir = Path(data_dir)
    first = read_bloomberg_sheet(
        workbook_path(data_dir, "bloomberg_data_1986_2006"), sheet
    )
    second = read_bloomberg_sheet(
        workbook_path(data_dir, "bloomberg_data_2006_2026"), sheet
    )
    return stitch_sheets(first, second, overlap)


def stitch_sheets(first, second, overlap):
    """Resolve overlapping workbook dates using the specified rule."""
    if overlap == "first_valid":
        return first.combine_first(second)
    if overlap == "cutover":
        first = first.loc[first.index < second.index.min()]
    elif overlap != "last":
        raise ValueError(f"Unknown overlap policy: {overlap}")
    joined = pd.concat([first, second], axis=0, sort=False)
    joined = joined[~joined.index.duplicated(keep="last")].sort_index()
    return joined


def normalize_fx_returns(
    spot: pd.DataFrame, direction: Mapping[str, float]
) -> pd.DataFrame:
    """Returns positive foreign-currency appreciation versus USD."""
    missing = set(spot.columns) - set(direction)
    if missing:
        raise KeyError(f"Missing quote directions for: {sorted(missing)}")
    dirs = pd.Series(direction).reindex(spot.columns)
    return np.log(spot).diff().mul(dirs, axis=1) * -1.0


def foreign_minus_usd_carry(
    spot: pd.DataFrame,
    forward_points: pd.DataFrame,
    multiplier: Mapping[str, float] | float,
    direction: Mapping[str, float],
    months: int,
) -> pd.DataFrame:
    """Converts forward points into annualized foreign-minus-USD log carry."""
    if months <= 0:
        raise ValueError("months must be positive")
    cols = spot.columns
    fwd = forward_points.reindex(index=spot.index, columns=cols)
    mult = (
        pd.Series(multiplier).reindex(cols)
        if isinstance(multiplier, Mapping)
        else pd.Series(float(multiplier), index=cols)
    )
    outright = spot + fwd.mul(mult, axis=1)
    dirs = pd.Series(direction).reindex(cols)
    return np.log(outright / spot).mul(dirs, axis=1) * (12.0 / months)


def three_month_inputs(data_dir, currencies):
    """Observed USD crosses and annual 3M carry for the nine-currency tail studies."""
    usd, spot, forward = (load_stitched_sheet(data_dir, sheet, overlap="cutover")
                          for sheet in ("USDSpot", "Spot", "ForwardRate3M"))
    crosses = usd[["USD" + sec for sec in currencies]].copy()
    crosses.columns = currencies
    forward = forward.rename(columns={sec + "3M": sec for sec in currencies})
    carry = foreign_minus_usd_carry(spot[currencies], forward, CONFIG["FR_MULTIPLIER"],
                                    CONFIG["DIRECTION"], months=3)
    return np.log(crosses), carry, usd.dropna(how="all").index.max()


def legacy_spot_inputs(data_dir, cfg, start, end):
    """Original observed-spot calendar and later-workbook precedence used by GARCH reports."""
    mapping_path = Path(data_dir) / "dataset_mapping.csv"
    mapping = pd.read_csv(mapping_path, index_col=0)
    forward_rename = {
        ticker: currency
        for currency, ticker in mapping.loc["ForwardRate1M"].dropna().items()
    }

    spot_raw = load_stitched_sheet(data_dir, "Spot")
    forward_raw = load_stitched_sheet(data_dir, "ForwardRate1M").rename(
        columns=forward_rename
    )
    trading_index = spot_raw.dropna(how="all").loc[start:end].index
    spot = spot_raw.reindex(trading_index).ffill(limit=2).loc[start:end]
    forward = forward_raw.reindex(trading_index).ffill(limit=2).loc[start:end]

    rets_u = normalize_fx_returns(spot, cfg["DIRECTION"])
    carry = foreign_minus_usd_carry(
        spot,
        forward,
        cfg["FR_MULTIPLIER"],
        cfg["DIRECTION"],
        months=1,
    )
    return spot, rets_u, carry
