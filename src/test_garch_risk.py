"""Unit tests for the GARCH-DCC dynamic risk pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import garch_risk as gr


class TestCarrySigns(unittest.TestCase):
    def test_quote_normalization_makes_foreign_appreciation_positive(self):
        idx = pd.date_range("2020-01-01", periods=3, freq="B")
        spot = pd.DataFrame(
            {
                "EUR": [1.10, 1.11, 1.12],
                "JPY": [110.0, 109.0, 108.0],
            },
            index=idx,
        )
        direction = {"EUR": -1.0, "JPY": 1.0}
        one_percent_annual_1m = np.exp(0.01 / 12.0) - 1.0
        forward_points = pd.DataFrame(
            {
                "EUR": [-1.10 * one_percent_annual_1m / 1e-4] * 3,
                "JPY": [110.0 * one_percent_annual_1m / 1e-2] * 3,
            },
            index=idx,
        )

        returns = gr.normalize_fx_returns(spot, direction)
        carry = gr.foreign_minus_usd_carry(
            spot,
            forward_points,
            {"EUR": 1e-4, "JPY": 1e-2},
            direction,
            months=1,
        )

        self.assertGreater(returns.loc[idx[1], "EUR"], 0)
        self.assertGreater(returns.loc[idx[1], "JPY"], 0)
        self.assertAlmostEqual(carry.iloc[0]["EUR"], 0.01, places=4)
        self.assertAlmostEqual(carry.iloc[0]["JPY"], 0.01, places=4)


class TestGarchDcc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(17)
        n = 700
        z = rng.standard_normal(n)
        sigma2 = np.empty(n)
        sigma2[0] = 1.0
        for t in range(1, n):
            sigma2[t] = 0.03 + 0.07 * (z[t - 1] ** 2) + 0.90 * sigma2[t - 1]
        eps = np.sqrt(sigma2) * z * 0.01
        common = rng.standard_normal((n, 1))
        z2 = 0.7 * z[:, None] + 0.3 * common + 0.35 * rng.standard_normal((n, 1))
        eps2 = np.sqrt(sigma2)[:, None] * z2 * 0.01
        idx = pd.date_range("2000-01-03", periods=n, freq="B")
        cls.returns = pd.DataFrame(
            {"AUD": eps.ravel() * 100, "JPY": eps2.ravel() * 100},
            index=idx,
        )

    def test_garch_fit_is_stable(self):
        result = gr.fit_univariate_models(
            self.returns,
            model_candidates=("GARCH",),
            min_obs=300,
        )

        self.assertEqual(result.params.shape[0], 2)
        self.assertTrue(np.isfinite(result.params.select_dtypes("number").to_numpy()).all())
        self.assertTrue((result.conditional_volatility > 0).all().all())
        self.assertTrue((result.standardized_residuals.notna().sum() > 300).all())

    def test_dcc_correlation_is_positive_definite(self):
        fits = gr.fit_univariate_models(
            self.returns,
            model_candidates=("GARCH",),
            min_obs=300,
        )
        dcc = gr.fit_dcc(fits.standardized_residuals, maxiter=75)

        self.assertGreaterEqual(dcc.alpha, 0)
        self.assertGreaterEqual(dcc.beta, 0)
        self.assertLess(dcc.alpha + dcc.beta, 1)

        q = dcc.q_last
        corr = gr.correlation_from_q(q)
        np.linalg.cholesky(corr)
        self.assertTrue(np.allclose(np.diag(corr), 1.0))

        pool = gr.build_innovation_pool(
            fits.standardized_residuals.tail(400), dcc, tail=400
        )
        self.assertEqual(pool.shape[1], self.returns.shape[1])
        self.assertGreaterEqual(pool.shape[0], 100)
        self.assertTrue(np.isfinite(pool).all())

    def test_monte_carlo_is_reproducible_and_es_exceeds_var(self):
        omega = np.array([0.03, 0.03])
        alpha = np.array([0.07, 0.07])
        gamma = np.zeros(2)
        beta = np.array([0.90, 0.90])
        sigma2 = np.array([1.1, 0.9])
        mean = np.zeros(2)
        weights = np.array([0.35, -0.25])
        carry_daily = np.array([0.0001, -0.00007])
        corr = np.array([[1.0, 0.45], [0.45, 1.0]])
        qbar = (0.95 * corr + 0.05 * np.eye(2))
        q_state = qbar.copy()
        nu = np.array([7.0, 9.0])
        dcc = gr.DCCParams(
            alpha=0.04,
            beta=0.94,
            qbar=qbar,
            q_last=q_state.copy(),
            loglik=0.0,
            converged=True,
        )

        kwargs = dict(
            mean=mean,
            sigma2_first=sigma2,
            omega=omega,
            alpha=alpha,
            gamma=gamma,
            beta=beta,
            weights=weights,
            carry_daily=carry_daily,
            dcc=dcc,
            nu=nu,
            horizon=10,
            n_sims=4000,
            seed=19,
        )
        paths1 = gr.simulate_portfolio_paths(**kwargs)
        paths2 = gr.simulate_portfolio_paths(**kwargs)
        np.testing.assert_allclose(paths1.portfolio_returns, paths2.portfolio_returns)

        forecast = gr.monte_carlo_var_es(paths1.portfolio_returns, levels=(0.95, 0.99))
        for level in ("95.0%", "99.0%"):
            self.assertGreater(float(forecast[f"VaR {level}"].iloc[0]), 0)
            self.assertGreaterEqual(
                float(forecast[f"ES {level}"].iloc[0]),
                float(forecast[f"VaR {level}"].iloc[0]),
            )

    def test_one_day_simulation_uses_supplied_initial_variance(self):
        sigma2 = np.array([4.0, 1.0])
        dcc = gr.DCCParams(
            alpha=0.02,
            beta=0.97,
            qbar=np.eye(2),
            q_last=np.eye(2),
            loglik=0.0,
            converged=True,
        )
        paths = gr.simulate_portfolio_paths(
            mean=np.zeros(2),
            sigma2_first=sigma2,
            omega=np.zeros(2),
            alpha=np.zeros(2),
            gamma=np.zeros(2),
            beta=np.ones(2),
            weights=np.array([1.0, 0.0]),
            carry_daily=np.zeros(2),
            dcc=dcc,
            nu=np.array([1000.0, 1000.0]),
            horizon=1,
            n_sims=20000,
            seed=2,
        )
        realized_vol = float(paths.asset_returns[:, 0, 0].std())
        self.assertAlmostEqual(realized_vol, np.sqrt(4.0), delta=0.08)


if __name__ == "__main__":
    unittest.main()
