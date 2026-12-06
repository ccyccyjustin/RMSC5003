"""1-day VaR / ES forecasting models and backtests for a daily P&L series.

Conventions
-----------
- Input `r` is a daily (log) return series; losses are L_t = -r_t.
- VaR/ES are reported as POSITIVE loss numbers (decimal). A forecast stamped at date t is made with data
  up to t-1 only, so `L_t > VaR_t` is a genuine out-of-sample exception.
- `alpha` is the tail probability (0.01 -> 99% VaR).

Models (Leon: benchmark HS / parametric; GARCH forecasts from Haocong can be plugged in via `from_sigma`)
- HS      : equal-weight historical simulation, 250D window
- BRW     : Boudoukh-Richardson-Whitelaw age-weighted (time-weighted) HS, lambda = 0.99, 500D window
- Normal  : RiskMetrics EWMA (lambda = 0.94) volatility x Gaussian quantile
- CF      : EWMA vol x Cornish-Fisher quantile (rolling 500D skew / kurtosis of EWMA-standardized returns)
- FHS     : filtered HS = EWMA vol x empirical quantile of EWMA-standardized returns (500D)

Backtests
- Kupiec (1995) POF unconditional coverage, Christoffersen (1998) independence & conditional coverage
- Basel traffic light (99% VaR, rolling 250D exception count)
- Acerbi-Szekely (2014) Z2 ES test (reject if Z2 < -0.70, approx. 5% critical value)
- McNeil-Frey (2000) exceedance-residual ES test (one-sided bootstrap p-value)
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy

ANN = 252.0


# ==============================================================================
# Volatility & helpers
# ==============================================================================

def ewma_sigma(r: pd.Series, lam: float = 0.94, init: int = 30) -> pd.Series:
    """One-step-ahead RiskMetrics vol: sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * r_{t-1}^2 (uses data <= t-1)."""
    x = r.to_numpy(float)
    s2 = np.full(len(x), np.nan)
    fin = np.where(np.isfinite(x))[0]
    if len(fin) < init + 1:
        return pd.Series(s2, index=r.index)
    start = fin[init]
    s2[start] = np.nanvar(x[fin[0]:start])
    for t in range(start + 1, len(x)):
        prev = x[t - 1] if np.isfinite(x[t - 1]) else 0.0
        s2[t] = lam * s2[t - 1] + (1.0 - lam) * prev * prev
    return pd.Series(np.sqrt(s2), index=r.index)


def _weighted_var_es(x: np.ndarray, w: np.ndarray, alpha: float) -> tuple[float, float]:
    """Weighted empirical VaR/ES of returns x (losses positive)."""
    o = np.argsort(x)
    xs, ws = x[o], w[o] / w.sum()
    cw = np.cumsum(ws)
    k = int(np.searchsorted(cw, alpha))
    var = -xs[k]
    # ES: weighted mean of the tail with total weight alpha (partial weight on the boundary obs)
    tail_w = ws[:k].sum()
    es_num = (xs[:k] * ws[:k]).sum() + xs[k] * (alpha - tail_w)
    return var, -es_num / alpha


def _rolling_forecast(x: np.ndarray, window: int, min_obs: int, fn) -> tuple[np.ndarray, np.ndarray]:
    T = len(x)
    var, es = np.full(T, np.nan), np.full(T, np.nan)
    for t in range(T):
        win = x[max(0, t - window):t]
        win = win[np.isfinite(win)]
        if len(win) >= min_obs:
            var[t], es[t] = fn(win)
    return var, es


# ==============================================================================
# VaR / ES models
# ==============================================================================

def var_hs(r: pd.Series, alpha: float, window: int = 250, min_obs: int = 250) -> pd.DataFrame:
    x = r.to_numpy(float)
    v, e = _rolling_forecast(x, window, min_obs, lambda w: _weighted_var_es(w, np.ones(len(w)), alpha))
    return pd.DataFrame({'VaR': v, 'ES': e}, index=r.index)


def var_brw(r: pd.Series, alpha: float, lam: float = 0.99, window: int = 500, min_obs: int = 250) -> pd.DataFrame:
    x = r.to_numpy(float)

    def fn(w):
        age = np.arange(len(w))[::-1]                    # 0 = most recent
        return _weighted_var_es(w, lam ** age, alpha)

    v, e = _rolling_forecast(x, window, min_obs, fn)
    return pd.DataFrame({'VaR': v, 'ES': e}, index=r.index)


def from_sigma(sigma: pd.Series, alpha: float, dist: str = 'normal', nu: float | None = None) -> pd.DataFrame:
    """Parametric VaR/ES from a one-step-ahead vol forecast (zero mean). Use for EWMA or GARCH sigmas."""
    if dist == 'normal':
        z = stats.norm.ppf(alpha)
        v, e = -z * sigma, sigma * stats.norm.pdf(z) / alpha
    elif dist == 't':
        q = stats.t.ppf(alpha, nu)
        scale = np.sqrt((nu - 2.0) / nu)                 # unit-variance Student-t
        v = -q * scale * sigma
        e = sigma * scale * stats.t.pdf(q, nu) / alpha * (nu + q * q) / (nu - 1.0)
    else:
        raise ValueError(dist)
    return pd.DataFrame({'VaR': v, 'ES': e}, index=sigma.index)


def var_normal(r: pd.Series, alpha: float, lam: float = 0.94) -> pd.DataFrame:
    return from_sigma(ewma_sigma(r, lam), alpha, 'normal')


def _cf_quantile(u, s, k):
    z = stats.norm.ppf(u)
    return z + (z ** 2 - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s ** 2 / 36


def var_cornish_fisher(r: pd.Series, alpha: float, lam: float = 0.94, window: int = 500, min_obs: int = 250) -> pd.DataFrame:
    sig = ewma_sigma(r, lam)
    eps = (r / sig).to_numpy(float)
    u = np.linspace(alpha / 200, alpha, 200)            # grid for ES = average CF quantile below alpha
    v, e = np.full(len(r), np.nan), np.full(len(r), np.nan)
    sg = sig.to_numpy(float)
    for t in range(len(r)):
        win = eps[max(0, t - window):t]
        win = win[np.isfinite(win)]
        if len(win) < min_obs or not np.isfinite(sg[t]):
            continue
        s, k = stats.skew(win, bias=False), stats.kurtosis(win, bias=False)
        v[t] = -_cf_quantile(alpha, s, k) * sg[t]
        e[t] = -np.mean(_cf_quantile(u, s, k)) * sg[t]
    return pd.DataFrame({'VaR': v, 'ES': e}, index=r.index)


def var_fhs(r: pd.Series, alpha: float, lam: float = 0.94, window: int = 500, min_obs: int = 250) -> pd.DataFrame:
    sig = ewma_sigma(r, lam)
    eps = (r / sig).to_numpy(float)
    sg = sig.to_numpy(float)
    v, e = _rolling_forecast(eps, window, min_obs, lambda w: _weighted_var_es(w, np.ones(len(w)), alpha))
    return pd.DataFrame({'VaR': v * sg, 'ES': e * sg}, index=r.index)


MODELS = {
    'HS (250D)': var_hs,
    'BRW (λ=0.99)': var_brw,
    'Normal-EWMA': var_normal,
    'Cornish-Fisher': var_cornish_fisher,
    'FHS': var_fhs,
}


def forecast_all(r: pd.Series, alphas=(0.05, 0.01), models: dict = MODELS) -> dict:
    """{(model, alpha): DataFrame[VaR, ES]}"""
    return {(m, a): f(r, a) for m, f in models.items() for a in alphas}


# ==============================================================================
# Backtests
# ==============================================================================

def kupiec(exc: np.ndarray, alpha: float) -> tuple[float, float]:
    n, x = len(exc), int(exc.sum())
    ph = x / n
    ll0 = xlogy(n - x, 1 - alpha) + xlogy(x, alpha)
    ll1 = xlogy(n - x, 1 - ph) + xlogy(x, ph)
    lr = -2.0 * (ll0 - ll1)
    return lr, 1.0 - stats.chi2.cdf(lr, 1)


def christoffersen(exc: np.ndarray) -> tuple[float, float]:
    e0, e1 = exc[:-1].astype(int), exc[1:].astype(int)
    n00 = int(((e0 == 0) & (e1 == 0)).sum()); n01 = int(((e0 == 0) & (e1 == 1)).sum())
    n10 = int(((e0 == 1) & (e1 == 0)).sum()); n11 = int(((e0 == 1) & (e1 == 1)).sum())
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    lr = -2.0 * (ll0 - ll1)
    return lr, 1.0 - stats.chi2.cdf(lr, 1)


def acerbi_z2(loss: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float) -> float:
    """Z2 = 1 - sum(L * 1{L > VaR} / ES) / (T * alpha). E[Z2] = 0 under H0; Z2 < 0 => ES too low."""
    exc = loss > var
    return 1.0 - np.sum(loss[exc] / es[exc]) / (len(loss) * alpha)


def mcneil_frey(loss: np.ndarray, var: np.ndarray, es: np.ndarray, sigma: np.ndarray,
                n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Mean of standardized exceedance residuals (L - ES)/sigma on exception days; H1: mean > 0 (ES too low)."""
    exc = loss > var
    res = (loss[exc] - es[exc]) / sigma[exc]
    if len(res) < 3:
        return np.nan, np.nan
    m = res.mean()
    rng = np.random.default_rng(seed)
    c = res - m
    boots = rng.choice(c, size=(n_boot, len(c)), replace=True).mean(axis=1)
    return m, float((boots >= m).mean())


def basel_zone(exc_99: pd.Series) -> pd.Series:
    """Rolling 250D count of 99% exceptions -> Basel zone (green <= 4, yellow 5-9, red >= 10)."""
    cnt = exc_99.astype(float).rolling(250, min_periods=250).sum()
    zone = pd.Series(np.where(cnt >= 10, 'red', np.where(cnt >= 5, 'yellow', 'green')), index=cnt.index)
    return zone.where(cnt.notna())


def backtest_one(r: pd.Series, fc: pd.DataFrame, alpha: float, start=None, end=None, sigma: pd.Series | None = None) -> dict:
    j = pd.concat({'r': r, 'VaR': fc['VaR'], 'ES': fc['ES']}, axis=1).loc[start:end].dropna()
    loss, var, es = -j['r'].to_numpy(), j['VaR'].to_numpy(), j['ES'].to_numpy()
    exc = loss > var
    n, x = len(exc), int(exc.sum())
    lr_uc, p_uc = kupiec(exc, alpha)
    lr_ind, p_ind = christoffersen(exc)
    lr_cc = lr_uc + lr_ind
    p_cc = 1.0 - stats.chi2.cdf(lr_cc, 2)
    sig = (sigma if sigma is not None else ewma_sigma(r)).reindex(j.index).to_numpy()
    mf_m, mf_p = mcneil_frey(loss, var, es, sig)
    exc_s = pd.Series(exc, index=j.index)
    max_250 = exc_s.astype(float).rolling(250, min_periods=250).sum().max()
    return {
        'N': n, 'Exceptions': x, 'Expected': n * alpha, 'Rate (%)': x / n * 100,
        'Kupiec p': p_uc, 'Christoffersen ind p': p_ind, 'Cond. coverage p': p_cc,
        'Exc. clusters (back-to-back)': int((exc[1:] & exc[:-1]).sum()),
        'Max exc. in 250D': max_250,
        'Avg VaR (%)': var.mean() * 100, 'Avg ES (%)': es.mean() * 100,
        'Avg excess loss (%)': (loss[exc] - var[exc]).mean() * 100 if x else 0.0,
        'Worst excess loss (%)': (loss[exc] - var[exc]).max() * 100 if x else 0.0,
        'AS Z2': acerbi_z2(loss, var, es, alpha), 'McNeil-Frey p': mf_p,
    }


def backtest_table(r: pd.Series, forecasts: dict, start=None, end=None) -> pd.DataFrame:
    rows = {}
    sig = ewma_sigma(r)
    for (m, a), fc in forecasts.items():
        rows[(m, f'{(1 - a) * 100:.0f}%')] = backtest_one(r, fc, a, start, end, sigma=sig)
    return pd.DataFrame(rows).T


def verdict(row: pd.Series, level: float = 0.05) -> str:
    """Compact pass/fail summary of one backtest row."""
    flags = []
    flags.append('UC ✓' if row['Kupiec p'] >= level else 'UC ✗')
    flags.append('IND ✓' if row['Christoffersen ind p'] >= level else 'IND ✗')
    flags.append('ES ✓' if (row['AS Z2'] >= -0.70 and (np.isnan(row['McNeil-Frey p']) or row['McNeil-Frey p'] >= level)) else 'ES ✗')
    return ' '.join(flags)

# Static estimators for loss samples. Here confidence=0.99 means a 1% tail.
def var_es_normal(loss, confidence):
    mu, sd = np.mean(loss), np.std(loss, ddof=1)
    z = stats.norm.ppf(confidence)
    return mu + sd * z, mu + sd * stats.norm.pdf(z) / (1 - confidence)


def var_es_t(loss, confidence, fit=None):
    nu, loc, scale = stats.t.fit(loss) if fit is None else fit
    q = stats.t.ppf(confidence, nu)
    es = stats.t.pdf(q, nu) * (nu + q*q) / ((1 - confidence) * (nu - 1))
    return loc + scale*q, loc + scale*es


def var_es_hs(loss, confidence):
    var = np.quantile(loss, confidence)
    return var, np.mean(loss[loss >= var])


def hill(loss, k):
    ordered = np.sort(loss)[::-1]
    return np.log(ordered[:k]).mean() - np.log(ordered[k])


def stationary_bootstrap_idx(n, B, avg_block, rng):
    jump = rng.random((B, n)) < 1.0 / avg_block
    start = rng.integers(0, n, (B, n))
    idx = np.empty((B, n), dtype=np.int32)
    idx[:, 0] = start[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(jump[:, t], start[:, t], (idx[:, t-1] + 1) % n)
    return idx


def bootstrap_var_es(loss, levels, B, avg_block, rng, chunk=None):
    """One batch preserves the weekly RNG sequence. Daily studies use smaller chunks."""
    chunk = B if chunk is None else chunk
    draws = {a: ([], []) for a in levels}
    for offset in range(0, B, chunk):
        sample = loss[stationary_bootstrap_idx(len(loss), min(chunk, B-offset), avg_block, rng)]
        for a in levels:
            var = np.quantile(sample, a, axis=1)
            mask = sample >= var[:, None]
            draws[a][0].append(var)
            draws[a][1].append((sample * mask).sum(axis=1) / mask.sum(axis=1))
    return {a: (np.concatenate(v), np.concatenate(e)) for a, (v, e) in draws.items()}


def gpd_fit(loss, q_u):
    threshold = np.quantile(loss, q_u)
    excess = loss[loss > threshold] - threshold
    xi, _, beta = stats.genpareto.fit(excess, floc=0)
    return dict(u=threshold, xi=xi, beta=beta, Nu=len(excess), n=len(loss))


def var_es_pot(loss, confidence, q_u=None, fit=None):
    fit = gpd_fit(loss, q_u) if fit is None else fit
    u, xi, beta = fit["u"], fit["xi"], fit["beta"]
    ratio = fit["n"] / fit["Nu"] * (1 - confidence)
    var = u - beta*np.log(ratio) if abs(xi) < 1e-8 else u + beta/xi * (ratio**(-xi) - 1)
    es = (var + beta - xi*u) / (1 - xi) if xi < 1 else np.nan
    return var, es


TAIL_METHODS = ("Normal", "Student-t", "Historical", "Block bootstrap", "POT-GPD (EVT)")


def rolling_loss_forecasts(loss, levels, window, refit, replications, avg_block, threshold, rng):
    """Forecast losses from the preceding window and hold until the next refit."""
    n = len(loss) - window
    var, es = ({m: {a: np.empty(n) for a in levels} for m in TAIL_METHODS} for _ in range(2))
    for j in range(0, n, refit):
        train = loss[j:j+window]
        fitted_t, fitted_gpd = stats.t.fit(train), gpd_fit(train, threshold)
        draws = bootstrap_var_es(train, levels, replications, avg_block, rng)
        for a in levels:
            estimates = (var_es_normal(train, a), var_es_t(train, a, fitted_t), var_es_hs(train, a),
                         tuple(x.mean() for x in draws[a]), var_es_pot(train, a, fit=fitted_gpd))
            for method, (v, e) in zip(TAIL_METHODS, estimates):
                var[method][a][j:j+refit] = v
                es[method][a][j:j+refit] = e
    return var, es
