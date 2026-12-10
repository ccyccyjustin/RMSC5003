"""Regression checks for portfolio timing, risk conventions and compatibility."""
import unittest

import numpy as np
import pandas as pd

import backtest as bt
import benchmark
import overlay_opt as oo
import var_backtest as vb
from fx_data import stitch_sheets


class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.dates = pd.to_datetime(["2002-03-27", "2002-03-28", "2002-04-01", "2002-04-02"])
        self.spot = pd.DataFrame({"DEM": [.01, .02, .03, .04],
                                  "JPY": [.04, .03, -.02, .01]}, index=self.dates)
        self.carry = self.spot * 2

    def test_accrual_and_delisting_boundary(self):
        inputs = benchmark.prepare_inputs(self.spot, self.carry, cov_span=3, min_cov_obs=2)
        np.testing.assert_allclose(inputs.carry_returns.iloc[2], self.carry.iloc[1] * 4 / 360)
        self.assertTrue(np.isnan(inputs.signal.loc["2002-03-28", "DEM"]))
        self.assertTrue(np.isfinite(inputs.signal.loc["2002-03-27", "DEM"]))

    def test_ranked_pair_variant_returns_leg_weights(self):
        inputs = benchmark.prepare_inputs(self.spot, self.carry, cov_span=3, min_cov_obs=2,
                                          end_dates={})
        weights = benchmark.strategy_weights(inputs, "ranked_pairs")
        self.assertEqual(list(weights.columns), list(self.spot.columns))
        self.assertTrue(weights.notna().any().any())

    def test_execution_and_fast_overlay_costs(self):
        w = self.spot.copy()
        w.iloc[1, 0] = np.nan
        w.iloc[2] = np.nan
        pnl = bt.portfolio_pnl(w, self.spot)
        self.assertTrue(np.isnan(pnl.iloc[0]))
        self.assertAlmostEqual(pnl.iloc[1], float(w.iloc[0] @ self.spot.iloc[1]))
        self.assertTrue(np.isnan(pnl.iloc[3]))
        base = {"w": w, "tot": self.spot, "pnl": pnl}
        m = pd.Series([.5, np.nan, .25, .8], index=w.index)
        for lag in (0, 1, 2, 6):
            run = oo.net_overlay(base, m, lag=lag, cost_bps=2)
            np.testing.assert_allclose(run["pnl"], run["gross"] - run["turnover"] * .0002)
            fast = oo._FastEngine(base, lag, cost_bps=2)
            np.testing.assert_allclose(fast.net(m.to_numpy()), run["pnl"], equal_nan=True)

    def test_short_history_and_compounding(self):
        returns = self.spot["JPY"]
        result = bt.evaluate_pnl_dict({"S0": returns}, bt_start="2002")
        self.assertTrue(np.isnan(result.at["S0", "Sharpe"]))
        for mode, expected in [("simple", (1 + returns).prod()), ("log", np.exp(returns.sum()))]:
            self.assertAlmostEqual(bt.wealth_index(returns, mode).iloc[-1], expected)

    def test_distinct_tail_estimators_use_only_prior_returns(self):
        returns = pd.Series([-.10, -.02, .01, .03, -.80])
        var, es = bt._compute_pit_es_series(returns, window=4, min_obs=4, alpha=.4)
        self.assertAlmostEqual(var.iloc[-1], -np.quantile(returns.iloc[:4], .4))
        self.assertAlmostEqual(es.iloc[-1], .06)
        hs = vb.var_hs(returns, alpha=.4, window=4, min_obs=4)
        self.assertAlmostEqual(hs.ES.iloc[-1], (.10 + .6 * .02) / 1.6)

    def test_overlap_policies(self):
        old = pd.DataFrame({"x": [1., 2., 3.]}, index=[1, 2, 3])
        new = pd.DataFrame({"x": [np.nan, 4.]}, index=[2, 4])
        self.assertEqual(stitch_sheets(old, new, "first_valid").at[2, "x"], 2)
        self.assertTrue(np.isnan(stitch_sheets(old, new, "last").at[2, "x"]))
        self.assertEqual(stitch_sheets(old, new, "cutover").index.tolist(), [1, 2, 4])


if __name__ == "__main__":
    unittest.main()
