# Speaker script: Stress-signal overlay (7 slides, about 7 minutes)

Times in brackets are targets. Text in *italics* is a stage cue, not to be read out.

---

## Slide 1: Baseline and question [1:00]

This part of our project asks one question: can market stress signals make the carry strategy less risky?

Our starting point is the benchmark strategy, S-zero. We take one-month carry for the nine G10 currencies against the dollar, demean it across currencies, and scale the book to ten percent ex-ante volatility using a 120-day EWMA covariance.

*Point to the risk row.* Over the full sample S-zero runs at about ten percent volatility, but the tail is heavy: a daily ES99 of 2.5 percent, a 30 percent maximum drawdown, and losses of about 15 percent in both the 2008 crisis and COVID.

The problem is that the covariance is slow, while carry losses arrive in bursts. So we ask whether a stress signal can cut exposure *at the right time*.

There is a trap here, shown in the orange box. Volatility and expected shortfall are both proportional to position size. If you simply hold 80 percent of the position, both fall by exactly 20 percent. So beating the baseline proves nothing. The fair yardstick is a static portfolio with the *same average exposure* as the overlay. An overlay only adds value if it beats that.

## Slide 2: Two stress signals and the overlay rule [1:00]

We test two signals.

S1, in blue, comes from option markets: the 25-delta risk reversal, which is the price of crash insurance. We sign it by our own position, so a high score means protection against *our* side of the trade is getting expensive.

S2, in orange, is VIX. It measures global risk appetite and does not depend on our book. For each signal we try the level, the five-day change and their average, and S1S2 combines the two.

*Point to the right.* Every signal goes through the same rule. Above a threshold z-zero, the position multiplier m falls linearly with slope kappa, down to a floor. We only ever scale down, and we can re-lever gradually with a half-life.

The chart shows the two selected rules. S1 waits and then cuts hard to half the position. S2 is a gentle, continuous scaler driven by how fast VIX is rising.

## Slide 3: Method [1:00]

We optimise for risk only. The objective is the average of volatility and ES99 relative to the baseline. The constraint is that average exposure stays at least 0.8. Return and Sharpe are deliberately left out, because return-optimised rules did not hold up out of sample in our earlier work.

To avoid over-fitting, we fit on 2004 to 2014 and keep 2015 to 2026 untouched. The rule must meet the exposure budget in both halves of the in-sample period, and we score it by the worse half. We also average each rule's score with its neighbours on the grid, so we pick a stable plateau, not a lucky cell.

*Point to the right.* Then six tests. The key one is T3: is the overlay's risk below the same-leverage static portfolio? T4 shuffles the timing of the cuts to see whether the dates matter. T5 re-runs everything as a walk-forward, refitting every January. T6 checks costs, execution lag and a different baseline. A test passes at the five percent level.

## Slide 4: Out-of-sample risk, 2015–2026 [1:00]

These are the out-of-sample results.

*Point to the S2 row.* All three overlays hold about 83 to 85 percent of the position on average, so all of them beat the baseline. That part is expected.

The interesting comparison is against the static row, which has exactly the same average exposure. S2 has lower volatility, 8.1 against 8.4. Its ES99 is clearly lower, 1.90 against 2.07. And its maximum drawdown is much smaller, 18 percent against 23 percent.

Against the baseline, S2 cuts volatility by 19.5 percent, ES99 by 24 percent, and the worst drawdown from 28 to 18 percent. The last two columns show that S2 also has the most stable volatility of all.

## Slide 5: A smoother path [0:45]

This chart shows the same result over time. Black is the baseline, the dashed grey line is the static portfolio, and orange is S2. The shaded area is out of sample.

The bottom panel matters most. The static portfolio has the same volatility spikes as the baseline, just scaled down. S2 actually flattens the spikes, in 2008, 2020 and 2025. That is why its drawdowns are shallower in the middle panel.

## Slide 6: Is it more than holding less? [1:15]

Now the formal tests.

*Top table.* We divide each overlay's risk by the static portfolio's risk. S2's volatility is 2.8 percent lower and its ES99 is 8.1 percent lower. Both are significant, with p-values of 1 and 1.5 percent. Both stay significant in the walk-forward, which never uses future data.

S1 is different. Its p-values are 18 and 39 percent, so on average its risk reduction cannot be told apart from simply holding less. The combination S1S2 is significant for volatility but not for ES.

*Bottom table.* The scorecard summarises all six tests. S2 is the only signal that passes every one, including higher costs, a two-day execution lag and the alternative MVO baseline. S1 passes only the trivial tests, and adding RR to VIX does not improve on VIX alone.

## Slide 7: Conclusions [1:00]

Four take-aways.

First, a risk-only objective transfers out of sample, because volatility is persistent. But the right benchmark is the same-leverage static portfolio, not the baseline.

Second, VIX works. It cuts out-of-sample volatility by about 20 percent and ES99 by about 24 percent, and it passes all six tests.

Third, the risk-reversal signal has real but episodic information. In the 2024 yen unwind it reacted before VIX and lost only 5.5 percent, against 8.6 for S2. On average, though, it is not distinguishable from holding less.

Fourth, the caveats. Most of the risk cut still comes from lower exposure, and timing adds the extra 3 to 8 percent. Return falls roughly in line with exposure. And ES99 rests on a small number of tail days.

Our recommendation is to apply the S2 VIX-spike overlay at a 0.8 exposure budget on top of the benchmark carry strategy. Thank you.

---

## Backup: likely questions

- **"Isn't this just de-leveraging?"** Mostly, yes, and we say so on slide 7. That is why every test compares with the same-leverage static portfolio. The extra 2.8 percent on volatility and 8.1 percent on ES comes from timing. The permutation test, T4, confirms it: if we keep the same multipliers but shift them to random dates, risk is almost always higher.
- **"Why ignore return?"** Return-optimised rules did not hold up out of sample in our earlier work. Volatility is persistent, so a risk objective is much more stable. Return falls roughly in proportion to the 0.83 average exposure.
- **"Why 0.8?"** It is the deepest budget where timing still clearly adds value. At 0.9, S2 still passes T1 to T4 with a smaller cut. At 0.7 the extra cut is mechanical and T3 fails. (See the full deck, overlay_signals_full.pdf.)
- **"Could the S2 rule be a lucky choice?"** Three things argue against it. We score plateaus rather than single grid cells. The walk-forward picks a gentle VIX rule every single year. And the result survives 3bp costs, a two-day lag and the MVO baseline.
- **"Why not combine S1 and S2?"** We tried. S1S2 does not beat VIX alone, and it loses significance with a two-day lag and on the MVO baseline.
