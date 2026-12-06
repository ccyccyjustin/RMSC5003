"""End-to-end orchestration and publication figures for GARCH-DCC risk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from backtest import BT_CFG, annualized, wealth_index
import garch_risk as gr
import var_backtest as vb


ROOT = Path(__file__).resolve().parents[1]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans"],
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    sns.set_palette("tab10")


def _despine(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _performance(pnl: pd.Series) -> dict[str, float]:
    r = pnl.dropna()
    ret, vol, sharpe = annualized(r)
    equity = wealth_index(r, "log")
    drawdown = equity / equity.cummax() - 1.0
    return {
        "Observations": float(len(r)),
        "Annualized return (%)": ret * 100,
        "Annualized volatility (%)": vol * 100,
        "Sharpe": sharpe,
        "Max drawdown (%)": float(drawdown.min() * 100.0),
        "Skewness": float(r.skew()),
        "Excess kurtosis": float(r.kurt()),
    }


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_conditional_volatility(fit: gr.UnivariateFit, path: Path) -> None:
    assets = list(fit.params.index)
    ncols = 3
    nrows = int(np.ceil(len(assets) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(15, 2.65 * nrows),
        sharex=True,
        constrained_layout=False,
    )
    for ax, sec in zip(axes.flat, assets):
        s = fit.conditional_volatility[sec].dropna() * np.sqrt(gr.TRADING_DAYS)
        ax.plot(s.index, s.values, lw=1.0, color="#1f4e78")
        ax.fill_between(s.index, 0, s.values, color="#1f4e78", alpha=0.10)
        row = fit.params.loc[sec]
        ax.set_title(
            f"{sec}: {row['Model']}, persistence={row['persistence']:.3f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_ylabel("Annualized vol (%)")
        ax.grid(alpha=0.20)
        _despine(ax)
    for ax in axes.flat[len(assets) :]:
        ax.axis("off")
    fig.suptitle(
        "Conditional FX volatility: GARCH/GJR-GARCH with Student-t innovations",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    _save_figure(fig, path)


def plot_dcc_correlation(
    fit: gr.UnivariateFit, dcc: gr.DCCParams, forecast: pd.DataFrame | None, path: Path
) -> None:
    corr = gr.dcc_correlation_series(fit.standardized_residuals, dcc)
    upper = np.triu_indices(corr.shape[1], 1)
    avg = corr[:, upper[0], upper[1]].mean(axis=1)
    idx = fit.standardized_residuals.index

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    ax = axes[0]
    ax.plot(idx, avg, color="#1f4e78", lw=1.1)
    ax.axhline(avg.mean(), color="#d95f02", ls="--", lw=1.0, label=f"Mean={avg.mean():.3f}")
    ax.set_title("Average conditional FX correlation")
    ax.set_ylabel("Correlation")
    ax.legend(frameon=False)
    _despine(ax)

    ax = axes[1]
    if forecast is not None and "Avg corr" in forecast:
        fc = forecast["Avg corr"].dropna()
        ax.plot(fc.index, fc.values, color="#1b9e77", lw=0.9)
        ax.axhline(fc.mean(), color="#d95f02", ls="--", lw=1.0, label=f"Mean={fc.mean():.3f}")
        ax.legend(frameon=False)
    ax.set_title("Out-of-sample one-day-ahead DCC correlation")
    ax.set_ylabel("Average pairwise correlation")
    _despine(ax)
    fig.suptitle(
        f"DCC(1,1): alpha={dcc.alpha:.4f}, beta={dcc.beta:.4f}, persistence={dcc.alpha + dcc.beta:.4f}",
        fontsize=13,
        fontweight="bold",
    )
    _save_figure(fig, path)


def plot_latest_distribution(latest: gr.LatestRiskResult, path: Path) -> None:
    one = latest.paths_1d.portfolio_returns[:, 0]
    ten = latest.paths_10d.portfolio_returns.sum(axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, values, horizon, title in (
        (axes[0], one, 1, "Next 1 trading day"),
        (axes[1], ten, 10, "Next 10 trading days"),
    ):
        ax.hist(values, bins=90, density=True, color="#9ecae1", edgecolor="white")
        var99 = -np.quantile(values, 0.01)
        es99 = -values[values <= np.quantile(values, 0.01)].mean()
        ax.axvline(-var99, color="#c0392b", lw=1.6, label=f"99% VaR = {var99:.2f}%")
        ax.axvline(-es99, color="#6c3483", lw=1.3, ls="--", label=f"99% ES = {es99:.2f}%")
        ax.set_title(title)
        ax.set_xlabel("Portfolio return (%)")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, loc="upper left")
        _despine(ax)
    fig.suptitle(
        "Monte Carlo distribution at the final data date",
        fontsize=13,
        fontweight="bold",
    )
    _save_figure(fig, path)


def plot_var_backtest(forecasts: pd.DataFrame, path: Path) -> None:
    loss = -forecasts["Realized return"] * 100.0
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    for ax, level, color in ((axes[0], "95%", "#2e86c1"), (axes[1], "99%", "#c0392b")):
        var = forecasts[f"VaR {level}"] * 100.0
        es = forecasts[f"ES {level}"] * 100.0
        exception = loss > var
        ax.plot(loss.index, loss.values, color="#7f8c8d", lw=0.45, alpha=0.75, label="Loss")
        ax.plot(var.index, var.values, color=color, lw=1.0, label=f"MC VaR {level}")
        ax.plot(es.index, es.values, color="#d95f02", lw=0.8, ls="--", label=f"MC ES {level}")
        ax.scatter(loss.index[exception], loss[exception], color="black", s=10, zorder=4)
        ax.set_ylabel("Loss (%)")
        ax.set_title(
            f"{level} GARCH-DCC Monte Carlo VaR/ES: {int(exception.sum())} exceptions",
            fontweight="bold",
        )
        ax.legend(loc="upper left", ncol=4, fontsize=8.5, frameon=False)
        _despine(ax)
    axes[1].set_xlabel("Realized return date")
    fig.suptitle(
        "Out-of-sample 1-day VaR and ES backtest",
        fontsize=13,
        fontweight="bold",
    )
    _save_figure(fig, path)


def plot_ten_day_backtest(ten_day: pd.DataFrame, path: Path) -> None:
    if ten_day.empty:
        return
    x = pd.to_datetime(ten_day["End date"])
    loss = -ten_day["Realized cumulative return"] * 100.0
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.plot(x, loss.values, color="#7f8c8d", lw=0.8, label="Realized 10D loss")
    ax.plot(x, ten_day["VaR 99%"] * 100.0, color="#c0392b", lw=1.2, label="MC VaR 99%")
    ax.plot(
        x,
        ten_day["ES 99%"] * 100.0,
        color="#6c3483",
        lw=1.0,
        ls="--",
        label="MC ES 99%",
    )
    exception = loss.to_numpy() > (ten_day["VaR 99%"] * 100.0).to_numpy()
    ax.scatter(x[exception], loss[exception], color="black", s=18, zorder=4)
    ax.set_title(
        f"Non-overlapping 10-day GARCH-DCC VaR: {int(exception.sum())} exceptions",
        fontweight="bold",
    )
    ax.set_ylabel("Cumulative loss (%)")
    ax.legend(frameon=False, ncol=3)
    _despine(ax)
    _save_figure(fig, path)


def run_full_analysis(
    output_dir: str | Path = ROOT / "output" / "garch_dcc",
    *,
    data_dir: str | Path = ROOT / "data",
    model_candidates: tuple[str, ...] = ("GARCH", "GJR"),
    benchmark_source: str = "research",
    n_sims_latest: int = 15000,
    n_sims_backtest: int = 2500,
    n_sims_10d: int = 1200,
    seed: int = 2026,
) -> dict[str, Any]:
    """Runs calibration, simulation, backtests, exports, and all figures."""
    _style()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    benchmark = gr.build_benchmark_data(data_dir=data_dir, source=benchmark_source)
    baseline_metrics = _performance(benchmark.pnl.loc[BT_CFG["START_DATE"]:])

    latest = gr.latest_dynamic_risk(
        benchmark,
        n_sims=n_sims_latest,
        seed=seed,
        model_candidates=model_candidates,
    )
    forecasts, details = gr.run_dynamic_backtest(
        benchmark,
        n_sims=n_sims_backtest,
        ten_day_n_sims=n_sims_10d,
        seed=seed,
        model_candidates=model_candidates,
    )
    comparison = gr.build_model_comparison_backtest(benchmark, forecasts)
    ten_day = details["ten_day"]

    latest.fit.params.to_csv(out / "model_parameters.csv", encoding="utf-8-sig")
    latest.fit.diagnostics.to_csv(out / "model_diagnostics.csv", encoding="utf-8-sig")
    latest.summary.to_csv(out / "latest_var_es.csv", index=False, encoding="utf-8-sig")
    forecasts.to_csv(out / "backtest_forecasts.csv", encoding="utf-8-sig")
    comparison.to_csv(out / "backtest_comparison.csv", encoding="utf-8-sig")
    ten_day.to_csv(out / "ten_day_backtest.csv", index=False, encoding="utf-8-sig")
    details["calibration"].to_csv(out / "refit_parameters.csv", index=False, encoding="utf-8-sig")
    details["dcc"].to_csv(out / "refit_dcc.csv", index=False, encoding="utf-8-sig")

    dcc_payload = {
        "alpha": latest.dcc.alpha,
        "beta": latest.dcc.beta,
        "persistence": latest.dcc.alpha + latest.dcc.beta,
        "loglik": latest.dcc.loglik,
        "converged": latest.dcc.converged,
    }
    (out / "dcc_parameters.json").write_text(
        json.dumps(dcc_payload, indent=2), encoding="utf-8"
    )

    ten_day_summary = {}
    if not ten_day.empty:
        for alpha in (0.05, 0.01):
            level = f"{int(round((1 - alpha) * 100))}%"
            exc = (
                -ten_day["Realized cumulative return"].to_numpy()
                > ten_day[f"VaR {level}"].to_numpy()
            )
            lr, pvalue = vb.kupiec(exc, alpha)
            ten_day_summary[level] = {
                "exceptions": int(exc.sum()),
                "expected": float(len(exc) * alpha),
                "kupiec_lr": float(lr),
                "kupiec_p": float(pvalue),
            }

    summary = {
        "benchmark_source": benchmark_source,
        "model_candidates": list(model_candidates),
        "baseline_metrics": baseline_metrics,
        "latest_risk": latest.summary.to_dict(orient="records"),
        "dcc": dcc_payload,
        "backtest_start": str(forecasts.index.min().date()),
        "backtest_end": str(forecasts.index.max().date()),
        "ten_day": ten_day_summary,
    }
    (out / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    plot_conditional_volatility(
        latest.fit, out / "garch_conditional_volatility.png"
    )
    plot_dcc_correlation(
        latest.fit, latest.dcc, forecasts, out / "dcc_correlation.png"
    )
    plot_latest_distribution(latest, out / "latest_mc_distribution.png")
    plot_var_backtest(forecasts, out / "var_backtest_exceptions.png")
    plot_ten_day_backtest(ten_day, out / "ten_day_var_backtest.png")

    return {
        "benchmark": benchmark,
        "latest": latest,
        "forecasts": forecasts,
        "details": details,
        "comparison": comparison,
        "summary": summary,
        "output_dir": out,
    }
