"""Dynamic exchange-rate risk for the BenchmarkStrategy carry portfolio.

The module implements a reproducible pipeline from the two supplied Bloomberg
workbooks through AR-GARCH/GJR-GARCH calibration, DCC(1,1) joint dependence,
Monte Carlo VaR/ES, and an out-of-sample backtest.

Conventions
-----------
- Asset returns are decimal log returns.  The GARCH engine internally scales
  them by 100 for numerical stability.
- ``rets_u`` is the foreign-currency appreciation return versus USD.
- ``carry`` is the annualized foreign-minus-USD 1M forward-implied carry.
- Baseline weights are set at the close of day t and earn the day t+1 return.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from scipy.optimize import minimize
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

import var_backtest as vb
import volatility as vol


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
TRADING_DAYS = 252.0


# ---------------------------------------------------------------------------
# Bloomberg data and BenchmarkStrategy reconstruction
# ---------------------------------------------------------------------------


def _resolve_file(data_dir: Path, stem: str) -> Path:
    """Accepts both the clean and Windows-download duplicate file names."""
    candidates = [data_dir / f"{stem}.xlsx", data_dir / f"{stem}__1_.xlsx"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Bloomberg workbook not found: {stem}.xlsx in {data_dir}")


def read_bloomberg_sheet(path: Path, sheet: str) -> pd.DataFrame:
    """Reads a wide Bloomberg sheet with ticker row, description row, then dates."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    if raw.shape[0] < 3:
        raise ValueError(f"{path.name}:{sheet} does not contain a two-row header and data")

    columns = [str(value).split()[0] for value in raw.iloc[0, 1:]]
    frame = raw.iloc[2:, : 1 + len(columns)].copy()
    frame.index = pd.to_datetime(frame.iloc[:, 0], errors="coerce")
    frame = frame.loc[frame.index.notna(), frame.columns[1:]]
    frame.columns = columns
    frame.index.name = "Date"
    frame = frame.apply(pd.to_numeric, errors="coerce")
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def load_stitched_sheet(data_dir: str | Path, sheet: str) -> pd.DataFrame:
    """Loads and stitches the 1986-2006 and 2006-2026 workbooks."""
    data_dir = Path(data_dir)
    first = read_bloomberg_sheet(
        _resolve_file(data_dir, "bloomberg_data_1986_2006"), sheet
    )
    second = read_bloomberg_sheet(
        _resolve_file(data_dir, "bloomberg_data_2006_2026"), sheet
    )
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


def _apply_delisting_mask(
    signal: pd.DataFrame, end_dates: Mapping[str, str]
) -> pd.DataFrame:
    out = signal.copy()
    for sec, end_date in end_dates.items():
        if sec in out.columns:
            out.loc[out.index > pd.Timestamp(end_date), sec] = np.nan
    return out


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
    data_dir: str | Path = DEFAULT_DATA_DIR,
    config_path: str | Path = ROOT / "config.yml",
    start: str = "1986-01-01",
    end: str | None = None,
    target_vol: float = 0.10,
) -> BenchmarkData:
    """Rebuilds the continuous-carry baseline used by ``BenchmarkStrategy.ipynb``."""
    import yaml
    from strategy import norm_pt_vol

    with open(config_path, "r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)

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
    ).ffill(limit=2)

    carry_signal = _apply_delisting_mask(carry, cfg.get("END_DATE", {}))
    carry_signal = carry_signal.where(rets_u.notna())
    carry_signal = carry_signal.sub(carry_signal.mean(axis=1), axis=0)

    delta_d = rets_u.index.to_series().diff().dt.days.fillna(1.0).clip(upper=5.0)
    carry_return = carry.shift(1).mul(delta_d / 360.0, axis=0)
    total_returns = rets_u + carry_return

    cov_secs = vol.ewm_cov(
        rets_u,
        span=cfg["BACKTEST"].get("COV_SPAN", 120),
        min_periods=cfg["BACKTEST"].get("MIN_COV_OBS", 60),
    )
    weights = norm_pt_vol(carry_signal, cov_secs, list(rets_u.columns), target_vol)
    pnl = (weights.shift(1) * total_returns[weights.columns]).sum(
        axis=1, min_count=1
    )
    return BenchmarkData(
        spot=spot,
        rets_u=rets_u,
        carry=carry,
        total_returns=total_returns,
        weights=weights,
        pnl=pnl.rename("BenchmarkStrategy"),
        cov_secs=cov_secs,
    )


# ---------------------------------------------------------------------------
# Univariate AR-GARCH / GJR-GARCH
# ---------------------------------------------------------------------------


@dataclass
class UnivariateFit:
    params: pd.DataFrame
    diagnostics: pd.DataFrame
    conditional_variance: pd.DataFrame
    conditional_volatility: pd.DataFrame
    standardized_residuals: pd.DataFrame
    residuals: pd.DataFrame
    selected_models: pd.Series


def _safe_param(result, name: str, default: float = 0.0) -> float:
    value = result.params.get(name, default)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if np.isfinite(value) else float(default)


def _fit_asset(
    series: pd.Series,
    model_name: str,
    min_obs: int,
):
    y = (series.dropna() * 100.0).astype(float)
    if len(y) < min_obs:
        raise ValueError(f"{series.name}: only {len(y)} observations")

    order = {"o": 1 if model_name.upper().startswith("GJR") else 0}
    model = arch_model(
        y,
        mean="Constant",
        vol="GARCH",
        p=1,
        q=1,
        dist="t",
        rescale=False,
        **order,
    )
    result = model.fit(
        disp="off",
        show_warning=False,
        options={"maxiter": 1000, "ftol": 1e-8},
    )
    if not result.convergence_flag == 0:
        raise RuntimeError(f"{series.name} {model_name} did not converge")
    return result


def fit_univariate_models(
    returns: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
    model_candidates: Sequence[str] = ("GARCH", "GJR"),
    min_obs: int = 300,
) -> UnivariateFit:
    """Fits each currency independently and selects GARCH/GJR by AIC."""
    sample = returns.loc[start:end].dropna(axis=1, how="all").astype(float)
    params_rows: list[dict] = []
    diagnostics_rows: list[dict] = []
    var_data: dict[str, pd.Series] = {}
    vol_data: dict[str, pd.Series] = {}
    z_data: dict[str, pd.Series] = {}
    resid_data: dict[str, pd.Series] = {}
    selected: dict[str, str] = {}

    for col in sample.columns:
        y = sample[col].dropna()
        if len(y) < min_obs:
            continue
        fitted: list[tuple[float, str, object]] = []
        errors: list[str] = []
        for candidate in model_candidates:
            try:
                candidate_result = _fit_asset(y, candidate, min_obs)
                fitted.append((float(candidate_result.aic), candidate, candidate_result))
            except Exception as exc:  # pragma: no cover - defensive fallback
                errors.append(f"{candidate}: {exc}")
        if not fitted:
            raise RuntimeError(f"All GARCH models failed for {col}: {errors}")

        _, best_name, best = min(fitted, key=lambda item: item[0])
        alpha = _safe_param(best, "alpha[1]")
        beta = _safe_param(best, "beta[1]")
        gamma = _safe_param(best, "gamma[1]")
        nu = _safe_param(best, "nu", 8.0)
        params_rows.append(
            {
                "Currency": col,
                "Model": best_name,
                "mu_pct": _safe_param(best, "mu"),
                "omega": _safe_param(best, "omega"),
                "alpha": alpha,
                "gamma": gamma,
                "beta": beta,
                "nu": nu,
                "persistence": alpha + beta + 0.5 * gamma,
                "AIC": float(best.aic),
                "BIC": float(best.bic),
                "loglik": float(best.loglikelihood),
                "converged": bool(best.convergence_flag == 0),
            }
        )

        fitted_index = pd.to_datetime(best.conditional_volatility.index)
        if not isinstance(best.conditional_volatility, pd.Series):
            fitted_index = y.index[-len(best.conditional_volatility) :]
            cond_var = pd.Series(
                np.asarray(best.conditional_volatility).ravel() ** 2,
                index=fitted_index,
            )
            cond_vol = pd.Series(
                np.asarray(best.conditional_volatility).ravel(),
                index=fitted_index,
            )
            resid = pd.Series(np.asarray(best.resid).ravel(), index=fitted_index)
        else:
            cond_vol = pd.Series(best.conditional_volatility).set_axis(fitted_index)
            cond_var = cond_vol**2
            resid = pd.Series(best.resid).set_axis(fitted_index)
        z = (resid / cond_vol).replace([np.inf, -np.inf], np.nan).dropna()

        var_data[col] = cond_var
        vol_data[col] = cond_vol
        z_data[col] = z
        resid_data[col] = resid
        selected[col] = best_name

        lb_resid = acorr_ljungbox(z, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
        lb_sq = acorr_ljungbox(z**2, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
        arch_p = het_arch(z, nlags=10)[1]
        diagnostics_rows.append(
            {
                "Currency": col,
                "Model": best_name,
                "Mean z": float(z.mean()),
                "Std z": float(z.std(ddof=1)),
                "Skew z": float(stats.skew(z, bias=False)),
                "Excess kurt z": float(stats.kurtosis(z, bias=False)),
                "Ljung-Box p (z)": float(lb_resid),
                "Ljung-Box p (z²)": float(lb_sq),
                "ARCH-LM p": float(arch_p),
                "N": int(len(y)),
            }
        )

    if not params_rows:
        raise ValueError("No asset had enough observations to fit a GARCH model")

    params = pd.DataFrame(params_rows).set_index("Currency")
    diagnostics = pd.DataFrame(diagnostics_rows).set_index("Currency")
    ordered = list(params.index)
    return UnivariateFit(
        params=params,
        diagnostics=diagnostics,
        conditional_variance=pd.DataFrame(var_data)[ordered],
        conditional_volatility=pd.DataFrame(vol_data)[ordered],
        standardized_residuals=pd.DataFrame(z_data)[ordered].dropna(how="any"),
        residuals=pd.DataFrame(resid_data)[ordered],
        selected_models=pd.Series(selected).reindex(ordered),
    )


# ---------------------------------------------------------------------------
# DCC(1,1)
# ---------------------------------------------------------------------------


@dataclass
class DCCParams:
    alpha: float
    beta: float
    qbar: np.ndarray
    q_last: np.ndarray
    loglik: float
    converged: bool


def _nearest_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    sym = 0.5 * (np.asarray(matrix, float) + np.asarray(matrix, float).T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, floor)
    repaired = (vecs * vals) @ vecs.T
    scale = np.sqrt(np.clip(np.diag(repaired), floor, None))
    corr = repaired / np.outer(scale, scale)
    np.fill_diagonal(corr, 1.0)
    return 0.5 * (corr + corr.T)


def correlation_from_q(q: np.ndarray) -> np.ndarray:
    """Maps a DCC Q matrix to a valid correlation matrix."""
    q = np.asarray(q, dtype=float)
    scales = np.sqrt(np.clip(np.diag(q), 1e-18, None))
    corr = q / np.outer(scales, scales)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def _dcc_filter(
    z: np.ndarray, alpha: float, beta: float, qbar: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    q = qbar.copy()
    correlations: list[np.ndarray] = []
    states: list[np.ndarray] = []
    for row in z:
        correlations.append(correlation_from_q(q))
        states.append(q.copy())
        q = (1.0 - alpha - beta) * qbar + alpha * np.outer(row, row) + beta * q
    return correlations, states, q


def fit_dcc(
    z: pd.DataFrame,
    maxiter: int = 300,
    starts: Sequence[tuple[float, float]] = ((0.04, 0.94), (0.08, 0.88)),
) -> DCCParams:
    """Estimates DCC(1,1) by Gaussian composite likelihood."""
    clean = z.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(clean) < 100:
        raise ValueError("DCC requires at least 100 joint standardized residuals")
    values = clean.to_numpy(float)
    qbar = _nearest_correlation(np.corrcoef(values, rowvar=False))

    def objective(p):
        a, b = float(p[0]), float(p[1])
        if a < 0 or b < 0 or a + b >= 0.999:
            return 1e12
        q = qbar.copy()
        ll = 0.0
        for row in values:
            corr = correlation_from_q(q)
            sign, logdet = np.linalg.slogdet(corr)
            if sign <= 0:
                return 1e12
            try:
                quadratic = float(row @ np.linalg.solve(corr, row))
            except np.linalg.LinAlgError:
                return 1e12
            ll += logdet + quadratic
            q = (1.0 - a - b) * qbar + a * np.outer(row, row) + b * q
        return ll / len(values)

    bounds = ((1e-6, 0.40), (0.50, 0.999))
    constraint = {"type": "ineq", "fun": lambda p: 0.999 - p[0] - p[1]}
    best = None
    for start in starts:
        result = minimize(
            objective,
            np.asarray(start),
            method="SLSQP",
            bounds=bounds,
            constraints=constraint,
            options={"maxiter": maxiter, "ftol": 1e-10},
        )
        if best is None or result.fun < best.fun:
            best = result

    alpha, beta = map(float, best.x)
    _, _, q_last = _dcc_filter(values, alpha, beta, qbar)
    return DCCParams(
        alpha=alpha,
        beta=beta,
        qbar=qbar,
        q_last=q_last,
        loglik=float(-0.5 * best.fun),
        converged=bool(best.success),
    )


def augment_dcc_state(
    z_t: np.ndarray, dcc: DCCParams, q_state: np.ndarray
) -> np.ndarray:
    """Updates Q after observing a standardized residual at the forecast origin."""
    z_t = np.asarray(z_t, dtype=float)
    return (
        (1.0 - dcc.alpha - dcc.beta) * dcc.qbar
        + dcc.alpha * np.outer(z_t, z_t)
        + dcc.beta * q_state
    )


def dcc_correlation_series(z: pd.DataFrame, dcc: DCCParams) -> np.ndarray:
    correlations, _, _ = _dcc_filter(
        z.dropna(how="any").to_numpy(float),
        dcc.alpha,
        dcc.beta,
        dcc.qbar,
    )
    return np.asarray(correlations)


def build_innovation_pool(
    z: pd.DataFrame, dcc: DCCParams, tail: int = 1000
) -> np.ndarray:
    """Whitens historical standardized shocks with their DCC covariance.

    DCC-filtered historical simulation resamples these vectors and then applies
    the current DCC correlation.  It retains observed asymmetric and simultaneous
    FX shocks rather than imposing only a symmetric parametric tail.
    """
    clean = z.dropna(how="any").tail(tail)
    correlations = dcc_correlation_series(clean, dcc)
    values = clean.to_numpy(float)
    whitened = np.empty_like(values)
    for t, (row, corr) in enumerate(zip(values, correlations)):
        chol = np.linalg.cholesky(_nearest_correlation(corr))
        whitened[t] = np.linalg.solve(chol, row)
    whitened -= whitened.mean(axis=0, keepdims=True)
    scale = whitened.std(axis=0, keepdims=True)
    return whitened / np.where(scale > 1e-12, scale, 1.0)


# ---------------------------------------------------------------------------
# Joint simulation and VaR/ES
# ---------------------------------------------------------------------------


@dataclass
class SimulationPaths:
    asset_returns: np.ndarray
    total_asset_returns: np.ndarray
    portfolio_returns: np.ndarray
    correlations: np.ndarray


@dataclass
class LatestRiskResult:
    summary: pd.DataFrame
    paths_1d: SimulationPaths
    paths_10d: SimulationPaths
    fit: UnivariateFit
    dcc: DCCParams
    origin: pd.Timestamp


def _multivariate_t_shocks(
    corr: np.ndarray,
    nu: np.ndarray,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Unit-variance multivariate Student-t shocks with DCC correlation.

    Univariate fits estimate currency-specific tail degrees.  The joint DCC
    simulation uses their median as the common multivariate-t degree of freedom,
    preserving the coupling of simultaneous currency crashes.
    """
    corr = _nearest_correlation(corr)
    chol = np.linalg.cholesky(corr)
    common_nu = max(float(np.median(np.asarray(nu, dtype=float))), 2.05)
    normal = rng.standard_normal((n_sims, corr.shape[0])) @ chol.T
    scale = np.sqrt(rng.chisquare(common_nu, size=(n_sims, 1)) / common_nu)
    return normal / scale


def simulate_portfolio_paths(
    *,
    mean: np.ndarray,
    sigma2_first: np.ndarray,
    omega: np.ndarray,
    alpha: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    weights: np.ndarray,
    carry_daily: np.ndarray,
    dcc: DCCParams,
    nu: np.ndarray,
    horizon: int,
    n_sims: int,
    seed: int = 2026,
    innovation_pool: np.ndarray | None = None,
) -> SimulationPaths:
    """Simulates joint spot/carry P&L paths under GARCH margins and DCC dependence."""
    if horizon < 1 or n_sims < 2:
        raise ValueError("horizon must be >= 1 and n_sims must be >= 2")
    rng = np.random.default_rng(seed)
    n_assets = len(sigma2_first)
    arrays = [mean, sigma2_first, omega, alpha, gamma, beta, weights, carry_daily, nu]
    if any(len(arr) != n_assets for arr in arrays):
        raise ValueError("All asset vectors must have the same length")

    sigma2 = np.broadcast_to(np.asarray(sigma2_first, float), (n_sims, n_assets)).copy()
    q = np.broadcast_to(np.asarray(dcc.q_last, float), (n_sims, n_assets, n_assets)).copy()
    mean = np.asarray(mean, float)
    omega = np.asarray(omega, float)
    alpha = np.asarray(alpha, float)
    gamma = np.asarray(gamma, float)
    beta = np.asarray(beta, float)
    weights = np.asarray(weights, float)
    carry_daily = np.asarray(carry_daily, float)
    nu = np.asarray(nu, float)

    assets = np.empty((n_sims, horizon, n_assets), dtype=float)
    totals = np.empty_like(assets)
    portfolio = np.empty((n_sims, horizon), dtype=float)
    correlations = np.empty((horizon, n_assets, n_assets), dtype=float)

    for h in range(horizon):
        q_mean = q.mean(axis=0)
        corr_mean = correlation_from_q(q_mean)
        correlations[h] = corr_mean
        if innovation_pool is None:
            z = _multivariate_t_shocks(corr_mean, nu, n_sims, rng)
        else:
            pool = np.asarray(innovation_pool, dtype=float)
            if pool.ndim != 2 or pool.shape[1] != n_assets or len(pool) < 50:
                raise ValueError("innovation_pool must be a (>=50, n_assets) matrix")
            idx = rng.integers(0, len(pool), size=n_sims)
            latent = pool[idx]
            chol = np.linalg.cholesky(_nearest_correlation(corr_mean))
            z = latent @ chol.T
        eps = np.sqrt(np.maximum(sigma2, 1e-20)) * z
        assets[:, h, :] = mean[None, :] + eps
        totals[:, h, :] = assets[:, h, :] + carry_daily[None, :]
        portfolio[:, h] = totals[:, h, :] @ weights

        asym = alpha[None, :] + gamma[None, :] * (eps < 0)
        sigma2 = omega[None, :] + asym * eps**2 + beta[None, :] * sigma2
        outer = z[:, :, None] * z[:, None, :]
        q = (
            (1.0 - dcc.alpha - dcc.beta) * dcc.qbar[None, :, :]
            + dcc.alpha * outer
            + dcc.beta * q
        )
        q = 0.5 * (q + q.transpose(0, 2, 1))

    return SimulationPaths(
        asset_returns=assets,
        total_asset_returns=totals,
        portfolio_returns=portfolio,
        correlations=correlations,
    )


def monte_carlo_var_es(
    portfolio_returns: np.ndarray, levels: Iterable[float] = (0.95, 0.99)
) -> pd.DataFrame:
    """Returns positive-loss VaR and ES for one or more simulated horizons."""
    values = np.asarray(portfolio_returns, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    rows: dict[str, list[float]] = {}
    for q in levels:
        quantile = np.quantile(values, 1.0 - q, axis=0)
        rows.setdefault(f"VaR {q:.1%}", -quantile)
        es = []
        for j in range(values.shape[1]):
            tail = values[:, j][values[:, j] <= quantile[j]]
            es.append(-float(np.mean(tail)))
        rows.setdefault(f"ES {q:.1%}", es)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Dynamic out-of-sample backtest
# ---------------------------------------------------------------------------


def _garch_next_variance(
    *,
    params: pd.DataFrame,
    currency: str,
    epsilon_t: float,
    variance_t: float,
) -> float:
    row = params.loc[currency]
    asymmetric = float(row["gamma"]) if epsilon_t < 0 else 0.0
    return float(
        row["omega"]
        + (row["alpha"] + asymmetric) * epsilon_t**2
        + row["beta"] * variance_t
    )


def _forecast_states(
    *,
    spot_pct: pd.DataFrame,
    forecast_date: pd.Timestamp,
    fit: UnivariateFit,
    dcc: DCCParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds first-test-day variance and post-close DCC state without look-ahead."""
    assets = list(fit.params.index)
    variance_first = []
    for currency in assets:
        vol_path = fit.conditional_volatility[currency].dropna()
        eps_path = fit.residuals[currency].dropna()
        last_eps = float(eps_path.iloc[-1])
        last_var = float(vol_path.iloc[-1] ** 2)
        variance_first.append(
            _garch_next_variance(
                params=fit.params,
                currency=currency,
                epsilon_t=last_eps,
                variance_t=last_var,
            )
        )
    return (
        np.asarray(variance_first, dtype=float),
        np.asarray(fit.params.loc[assets, "mu_pct"], dtype=float),
        dcc.q_last.copy(),
    )


def run_dynamic_backtest(
    benchmark: BenchmarkData,
    *,
    currencies: Sequence[str] | None = None,
    fit_start: str = "1999-01-01",
    backtest_start: str = "2008-01-01",
    end: str | None = None,
    n_sims: int = 3000,
    ten_day_n_sims: int = 1500,
    ten_day_step: int = 10,
    seed: int = 2026,
    dcc_window: int = 1500,
    innovation_mode: str = "fhs",
    min_obs: int = 1000,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Runs annual-refit GARCH-DCC MC forecasts with daily variance recursion."""
    selected = (
        list(currencies)
        if currencies is not None
        else ["EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "NOK", "SEK"]
    )
    spot_pct = benchmark.rets_u.loc[fit_start:end, selected] * 100.0
    spot_pct = spot_pct.dropna(how="any")
    weights = benchmark.weights.reindex(index=spot_pct.index, columns=selected)
    carry_pct = benchmark.carry.reindex(index=spot_pct.index, columns=selected) * 100.0
    pnl = benchmark.pnl.reindex(spot_pct.index)

    test_dates = spot_pct.loc[backtest_start:end].index
    if len(test_dates) == 0:
        raise ValueError("No observations in the requested backtest interval")

    forecast_rows: list[dict] = []
    calibration_rows: list[dict] = []
    dcc_rows: list[dict] = []
    ten_day_rows: list[dict] = []
    current_fit: UnivariateFit | None = None
    current_dcc: DCCParams | None = None
    sigma2_state: np.ndarray | None = None
    q_state: np.ndarray | None = None
    innovation_pool: np.ndarray | None = None

    last_refit_year: int | None = None
    ten_day_count = 0
    for date in test_dates:
        if current_fit is None or date.year != last_refit_year:
            train = spot_pct.loc[: date - pd.Timedelta(days=1)]
            current_fit = fit_univariate_models(
                train / 100.0,
                model_candidates=("GARCH", "GJR"),
                min_obs=min_obs,
            )
            dcc_sample = current_fit.standardized_residuals.tail(dcc_window)
            current_dcc = fit_dcc(
                dcc_sample,
                starts=((0.04, 0.94),),
            )
            innovation_pool = build_innovation_pool(
                dcc_sample, current_dcc, tail=1000
            )
            sigma2_state, _, q_state = _forecast_states(
                spot_pct=spot_pct,
                forecast_date=date,
                fit=current_fit,
                dcc=current_dcc,
            )
            calibration_rows.extend(
                {
                    **row,
                    "Refit date": date,
                    "Refit year": date.year,
                }
                for row in current_fit.params.reset_index().to_dict(orient="records")
            )
            dcc_rows.append(
                {
                    "Refit date": date,
                    "DCC alpha": current_dcc.alpha,
                    "DCC beta": current_dcc.beta,
                    "DCC persistence": current_dcc.alpha + current_dcc.beta,
                    "Log likelihood": current_dcc.loglik,
                    "Converged": current_dcc.converged,
                }
            )
            last_refit_year = date.year

        assert current_fit is not None
        assert current_dcc is not None
        assert sigma2_state is not None
        assert q_state is not None
        assets = list(current_fit.params.index)
        if any(sec not in assets for sec in selected):
            raise RuntimeError(f"Refit did not produce all assets: {assets}")

        # Observe today's return, update standardized residual and DCC state.
        eps_today = spot_pct.loc[date, assets].to_numpy(float) - current_fit.params.loc[
            assets, "mu_pct"
        ].to_numpy(float)
        z_today = eps_today / np.sqrt(np.maximum(sigma2_state, 1e-20))
        q_state = augment_dcc_state(z_today, current_dcc, q_state)

        sigma2_next = np.array(
            [
                _garch_next_variance(
                    params=current_fit.params,
                    currency=sec,
                    epsilon_t=float(eps_today[j]),
                    variance_t=float(sigma2_state[j]),
                )
                for j, sec in enumerate(assets)
            ]
        )

        if date not in weights.index or not np.isfinite(weights.loc[date]).all():
            continue
        next_dates = spot_pct.index[spot_pct.index.get_loc(date) + 1 :]
        if len(next_dates) == 0:
            break
        next_date = next_dates[0]

        dt_days = float(
            pd.Series([date, next_date]).diff().dt.days.fillna(1.0).iloc[-1]
        )
        carry_daily = (
            carry_pct.loc[date, assets].to_numpy(float) / 360.0 * min(dt_days, 5.0)
        )
        dcc_for_origin = DCCParams(
            alpha=current_dcc.alpha,
            beta=current_dcc.beta,
            qbar=current_dcc.qbar,
            q_last=q_state,
            loglik=current_dcc.loglik,
            converged=current_dcc.converged,
        )
        paths = simulate_portfolio_paths(
            mean=current_fit.params.loc[assets, "mu_pct"].to_numpy(float),
            sigma2_first=sigma2_next,
            omega=current_fit.params.loc[assets, "omega"].to_numpy(float),
            alpha=current_fit.params.loc[assets, "alpha"].to_numpy(float),
            gamma=current_fit.params.loc[assets, "gamma"].to_numpy(float),
            beta=current_fit.params.loc[assets, "beta"].to_numpy(float),
            weights=weights.loc[date, assets].to_numpy(float),
            carry_daily=carry_daily,
            dcc=dcc_for_origin,
            nu=current_fit.params.loc[assets, "nu"].to_numpy(float),
            horizon=1,
            n_sims=n_sims,
            seed=seed + int(date.toordinal()),
            innovation_pool=innovation_pool if innovation_mode == "fhs" else None,
        )
        risk = monte_carlo_var_es(paths.portfolio_returns)
        forecast_rows.append(
            {
                "Date": next_date,
                "Realized return": float(pnl.loc[next_date]),
                "VaR 95%": float(risk["VaR 95.0%"].iloc[0]) / 100.0,
                "ES 95%": float(risk["ES 95.0%"].iloc[0]) / 100.0,
                "VaR 99%": float(risk["VaR 99.0%"].iloc[0]) / 100.0,
                "ES 99%": float(risk["ES 99.0%"].iloc[0]) / 100.0,
                "Avg corr": float(np.mean(paths.correlations[0][np.triu_indices(len(assets), 1)])),
            }
        )
        if ten_day_step > 0:
            loc = spot_pct.index.get_loc(date)
            future_dates = spot_pct.index[loc + 1 : loc + 11]
            if len(future_dates) == 10 and ten_day_count % ten_day_step == 0:
                paths_10d = simulate_portfolio_paths(
                    mean=current_fit.params.loc[assets, "mu_pct"].to_numpy(float),
                    sigma2_first=sigma2_next,
                    omega=current_fit.params.loc[assets, "omega"].to_numpy(float),
                    alpha=current_fit.params.loc[assets, "alpha"].to_numpy(float),
                    gamma=current_fit.params.loc[assets, "gamma"].to_numpy(float),
                    beta=current_fit.params.loc[assets, "beta"].to_numpy(float),
                    weights=weights.loc[date, assets].to_numpy(float),
                    carry_daily=carry_daily,
                    dcc=dcc_for_origin,
                    nu=current_fit.params.loc[assets, "nu"].to_numpy(float),
                    horizon=10,
                    n_sims=ten_day_n_sims,
                    seed=seed + int(date.toordinal()) + 1000,
                    innovation_pool=innovation_pool if innovation_mode == "fhs" else None,
                )
                cumulative = paths_10d.portfolio_returns.sum(axis=1)
                risk_10d = monte_carlo_var_es(cumulative)
                ten_day_rows.append(
                    {
                        "Origin": date,
                        "End date": future_dates[-1],
                        "Realized cumulative return": float(pnl.loc[future_dates].sum()),
                        "VaR 95%": float(risk_10d["VaR 95.0%"].iloc[0]) / 100.0,
                        "ES 95%": float(risk_10d["ES 95.0%"].iloc[0]) / 100.0,
                        "VaR 99%": float(risk_10d["VaR 99.0%"].iloc[0]) / 100.0,
                        "ES 99%": float(risk_10d["ES 99.0%"].iloc[0]) / 100.0,
                    }
                )
            ten_day_count += 1
        sigma2_state = sigma2_next
    forecasts = pd.DataFrame(forecast_rows).set_index("Date").sort_index()
    details = {
        "calibration": pd.DataFrame(calibration_rows),
        "dcc": pd.DataFrame(dcc_rows),
        "ten_day": pd.DataFrame(ten_day_rows),
        "fit": current_fit,
        "dcc_final": current_dcc,
    }
    return forecasts, details


def build_model_comparison_backtest(
    benchmark: BenchmarkData,
    forecasts: pd.DataFrame,
    start: str = "2008-01-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Backtests MC-GARCH/DCC against historical and EWMA-normal VaR."""
    pnl = benchmark.pnl.loc[start:end].dropna()
    rows: list[dict] = []
    for alpha in (0.05, 0.01):
        level = int(round((1.0 - alpha) * 100))
        hs = vb.var_hs(pnl, alpha, window=250, min_obs=250)
        parametric = vb.var_normal(pnl, alpha)
        mc = pd.DataFrame(
            {
                "VaR": forecasts[f"VaR {level}%"],
                "ES": forecasts[f"ES {level}%"],
            }
        )
        for model, fc in (
            ("GARCH-DCC Monte Carlo", mc),
            ("Historical simulation", hs),
            ("EWMA normal", parametric),
        ):
            result = vb.backtest_one(pnl, fc, alpha, start=start, end=end)
            rows.append(
                {
                    "Model": model,
                    "Level": f"{level}%",
                    "Alpha": alpha,
                    **result,
                }
            )
    return pd.DataFrame(rows).set_index(["Model", "Level"])


def latest_dynamic_risk(
    benchmark: BenchmarkData,
    *,
    currencies: Sequence[str] | None = None,
    fit_start: str = "1999-01-01",
    n_sims: int = 20000,
    seed: int = 2026,
    innovation_mode: str = "fhs",
) -> LatestRiskResult:
    """Fits through the final observation and forecasts 1-day/10-day risk."""
    selected = (
        list(currencies)
        if currencies is not None
        else ["EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "NOK", "SEK"]
    )
    returns = benchmark.rets_u.loc[fit_start:, selected].dropna(how="any") * 100.0
    fitted = fit_univariate_models(
        returns / 100.0,
        model_candidates=("GARCH", "GJR"),
        min_obs=1000,
    )
    dcc = fit_dcc(fitted.standardized_residuals)
    innovation_pool = (
        build_innovation_pool(
            fitted.standardized_residuals.tail(1000), dcc, tail=1000
        )
        if innovation_mode == "fhs"
        else None
    )
    variance_first, mean, q_state = _forecast_states(
        spot_pct=returns,
        forecast_date=returns.index[-1],
        fit=fitted,
        dcc=dcc,
    )
    assets = list(fitted.params.index)
    origin = returns.index[-1]
    weights = benchmark.weights.loc[origin, assets].to_numpy(float)
    carry_daily = benchmark.carry.loc[origin, assets].to_numpy(float) * 100.0 / 360.0
    dcc_origin = DCCParams(
        alpha=dcc.alpha,
        beta=dcc.beta,
        qbar=dcc.qbar,
        q_last=q_state,
        loglik=dcc.loglik,
        converged=dcc.converged,
    )
    rows = []
    path_store: dict[int, SimulationPaths] = {}
    for horizon in (1, 10):
        paths = simulate_portfolio_paths(
            mean=mean,
            sigma2_first=variance_first,
            omega=fitted.params.loc[assets, "omega"].to_numpy(float),
            alpha=fitted.params.loc[assets, "alpha"].to_numpy(float),
            gamma=fitted.params.loc[assets, "gamma"].to_numpy(float),
            beta=fitted.params.loc[assets, "beta"].to_numpy(float),
            weights=weights,
            carry_daily=carry_daily,
            dcc=dcc_origin,
            nu=fitted.params.loc[assets, "nu"].to_numpy(float),
            horizon=horizon,
            n_sims=n_sims,
            seed=seed + horizon,
            innovation_pool=innovation_pool,
        )
        cumulative = paths.portfolio_returns.sum(axis=1)
        risk = monte_carlo_var_es(cumulative)
        path_store[horizon] = paths
        rows.append(
            {
                "Horizon": f"{horizon}D",
                "N simulations": n_sims,
                **risk.iloc[0].to_dict(),
            }
        )
    return LatestRiskResult(
        summary=pd.DataFrame(rows),
        paths_1d=path_store[1],
        paths_10d=path_store[10],
        fit=fitted,
        dcc=dcc,
        origin=origin,
    )
