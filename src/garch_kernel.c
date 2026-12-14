/*
 * RMSC5003 High-Precision C Econometric Kernel
 * Compiled with: gcc -O3 -shared -fPIC garch_kernel.c -lm -o libgarch_kernel.so
 *
 * Implements exact MLE for:
 *   1) Baseline GARCH(1,1) / GJR-GARCH(1,1) with Student-t (for original benchmark comparison)
 *   2) Upgraded AR(1)-GJR-GARCH-X(1,1) with strictly causal lagged 1M FX Implied Variance
 *      and Hansen (1994) Skewed-t(nu, lambda) innovations
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double sigmoid(double x) {
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static inline double softplus(double x) {
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

/* Hansen (1994) standardized Skewed-t log-density (exact zero mean, unit variance; lam=0 -> Student-t) */
static inline void skewt_constants(double nu, double lam, double *log_bc, double *a_out, double *b_out) {
    double log_c = lgamma(0.5 * (nu + 1.0)) - lgamma(0.5 * nu) - 0.5 * log(M_PI * (nu - 2.0));
    double c = exp(log_c);
    double a = 4.0 * lam * c * ((nu - 2.0) / (nu - 1.0));
    double b2 = 1.0 + 3.0 * lam * lam - a * a;
    if (b2 < 1e-12) b2 = 1e-12;
    double b = sqrt(b2);
    *log_bc = log(b) + log_c;
    *a_out = a;
    *b_out = b;
}

static inline double skewt_logpdf(double z, double nu, double lam, double log_bc, double a, double b) {
    double bza = b * z + a;
    double denom = (bza < 0.0) ? (1.0 - lam) : (1.0 + lam);
    double r = bza / denom;
    return log_bc - 0.5 * (nu + 1.0) * log1p((r * r) / (nu - 2.0));
}

static double compute_backcast(const double *eps, int n) {
    int m = n < 75 ? n : 75;
    double w = 0.06, bc = 0.0, wsum = 0.0, p = 1.0;
    for (int i = 0; i < m; ++i) {
        double wi = w * p;
        bc += wi * eps[i] * eps[i];
        wsum += wi;
        p *= 0.94;
    }
    if (wsum > 0.0) bc /= wsum;
    if (!(bc > 1e-12) || !isfinite(bc)) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += eps[i] * eps[i];
        bc = s / n;
    }
    return bc > 1e-12 ? bc : 1e-6;
}

/* Generic Nelder-Mead + BFGS optimizer */
static double nelder_mead(
    double (*fn)(const void *, const double *),
    const void *ctx,
    double *x,
    int d,
    double step_init,
    int max_iter,
    double tol
) {
    if (d <= 0 || d > 64) return 1e15;
    int nv = d + 1;
    double *V = (double *)malloc((size_t)(nv * d) * sizeof(double));
    double *f = (double *)malloc((size_t)nv * sizeof(double));
    double *xc = (double *)malloc((size_t)d * sizeof(double));
    double *xr = (double *)malloc((size_t)d * sizeof(double));
    double *xe = (double *)malloc((size_t)d * sizeof(double));
    double *xk = (double *)malloc((size_t)d * sizeof(double));

    memcpy(V, x, (size_t)d * sizeof(double));
    f[0] = fn(ctx, V);
    for (int i = 1; i < nv; ++i) {
        memcpy(V + i * d, x, (size_t)d * sizeof(double));
        double h = fabs(x[i - 1]) > 0.1 ? 0.14 * fabs(x[i - 1]) : step_init;
        V[i * d + (i - 1)] += h;
        f[i] = fn(ctx, V + i * d);
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        int best = 0, worst = 0, sworst = 0;
        for (int i = 1; i < nv; ++i) {
            if (f[i] < f[best]) best = i;
            if (f[i] > f[worst]) worst = i;
        }
        sworst = (worst == 0) ? 1 : 0;
        for (int i = 0; i < nv; ++i) {
            if (i != worst && f[i] > f[sworst]) sworst = i;
        }
        if (fabs(f[worst] - f[best]) < tol) {
            double max_dist = 0.0;
            for (int i = 0; i < nv; ++i) {
                for (int j = 0; j < d; ++j) {
                    double dist = fabs(V[i * d + j] - V[best * d + j]);
                    if (dist > max_dist) max_dist = dist;
                }
            }
            if (max_dist < 1e-6) break;
        }

        memset(xc, 0, (size_t)d * sizeof(double));
        for (int i = 0; i < nv; ++i) {
            if (i == worst) continue;
            for (int j = 0; j < d; ++j) xc[j] += V[i * d + j];
        }
        for (int j = 0; j < d; ++j) xc[j] /= (double)d;

        for (int j = 0; j < d; ++j) xr[j] = 2.0 * xc[j] - V[worst * d + j];
        double fr = fn(ctx, xr);
        if (fr < f[best]) {
            for (int j = 0; j < d; ++j) xe[j] = xc[j] + 2.0 * (xr[j] - xc[j]);
            double fe = fn(ctx, xe);
            if (fe < fr) { memcpy(V + worst * d, xe, (size_t)d * sizeof(double)); f[worst] = fe; }
            else         { memcpy(V + worst * d, xr, (size_t)d * sizeof(double)); f[worst] = fr; }
        } else if (fr < f[sworst]) {
            memcpy(V + worst * d, xr, (size_t)d * sizeof(double)); f[worst] = fr;
        } else {
            int outside = (fr < f[worst]);
            for (int j = 0; j < d; ++j)
                xk[j] = xc[j] + 0.5 * ((outside ? xr[j] : V[worst * d + j]) - xc[j]);
            double fk = fn(ctx, xk);
            if (fk < (outside ? fr : f[worst])) {
                memcpy(V + worst * d, xk, (size_t)d * sizeof(double)); f[worst] = fk;
            } else {
                for (int i = 0; i < nv; ++i) if (i != best) {
                    for (int j = 0; j < d; ++j)
                        V[i * d + j] = V[best * d + j] + 0.5 * (V[i * d + j] - V[best * d + j]);
                    f[i] = fn(ctx, V + i * d);
                }
            }
        }
    }

    int best = 0;
    for (int i = 1; i < nv; ++i) if (f[i] < f[best]) best = i;
    double fbest = f[best];
    memcpy(x, V + best * d, (size_t)d * sizeof(double));
    free(V); free(f); free(xc); free(xr); free(xe); free(xk);
    return fbest;
}

static double bfgs_polish(
    double (*fn)(const void *, const double *),
    const void *ctx,
    double *x,
    int d,
    int max_iter
) {
    double *g = (double *)malloc((size_t)d * sizeof(double));
    double *g_new = (double *)malloc((size_t)d * sizeof(double));
    double *p = (double *)malloc((size_t)d * sizeof(double));
    double *x_new = (double *)malloc((size_t)d * sizeof(double));
    double *s = (double *)malloc((size_t)d * sizeof(double));
    double *yk = (double *)malloc((size_t)d * sizeof(double));
    double *Hy = (double *)malloc((size_t)d * sizeof(double));
    double *H = (double *)calloc((size_t)(d * d), sizeof(double));
    for (int i = 0; i < d; ++i) H[i * d + i] = 1.0;

    double fx = fn(ctx, x);
    for (int i = 0; i < d; ++i) {
        double h = 1e-5 * (fabs(x[i]) + 1.0);
        double orig = x[i];
        x[i] = orig + h; double fp = fn(ctx, x);
        x[i] = orig - h; double fm = fn(ctx, x);
        x[i] = orig;
        g[i] = (fp - fm) / (2.0 * h);
    }

    for (int iter = 0; iter < max_iter; ++iter) {
        double gnorm = 0.0;
        for (int i = 0; i < d; ++i) gnorm += g[i] * g[i];
        if (sqrt(gnorm) < 1e-6) break;

        for (int i = 0; i < d; ++i) {
            double acc = 0.0;
            for (int j = 0; j < d; ++j) acc -= H[i * d + j] * g[j];
            p[i] = acc;
        }
        double dg = 0.0;
        for (int i = 0; i < d; ++i) dg += p[i] * g[i];
        if (dg >= 0.0) {
            memset(H, 0, (size_t)(d * d) * sizeof(double));
            for (int i = 0; i < d; ++i) { H[i * d + i] = 1.0; p[i] = -g[i]; }
            dg = -gnorm;
        }

        double step = 1.0, f_new = fx;
        int accepted = 0;
        for (int ls = 0; ls < 25; ++ls) {
            for (int i = 0; i < d; ++i) x_new[i] = x[i] + step * p[i];
            f_new = fn(ctx, x_new);
            if (isfinite(f_new) && f_new <= fx + 1e-4 * step * dg) { accepted = 1; break; }
            step *= 0.5;
        }
        if (!accepted) break;

        for (int i = 0; i < d; ++i) s[i] = x_new[i] - x[i];
        memcpy(x, x_new, (size_t)d * sizeof(double));
        double df = fx - f_new;
        fx = f_new;

        for (int i = 0; i < d; ++i) {
            double h = 1e-5 * (fabs(x[i]) + 1.0);
            double orig = x[i];
            x[i] = orig + h; double fp = fn(ctx, x);
            x[i] = orig - h; double fm = fn(ctx, x);
            x[i] = orig;
            g_new[i] = (fp - fm) / (2.0 * h);
            yk[i] = g_new[i] - g[i];
            g[i] = g_new[i];
        }

        double sy = 0.0;
        for (int i = 0; i < d; ++i) sy += s[i] * yk[i];
        if (sy > 1e-12) {
            double rho = 1.0 / sy;
            for (int i = 0; i < d; ++i) {
                double acc = 0.0;
                for (int j = 0; j < d; ++j) acc += H[i * d + j] * yk[j];
                Hy[i] = acc;
            }
            double yHy = 0.0;
            for (int i = 0; i < d; ++i) yHy += yk[i] * Hy[i];
            double fac = (1.0 + rho * yHy) * rho;
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    H[i * d + j] += fac * s[i] * s[j] - rho * (Hy[i] * s[j] + s[i] * Hy[j]);
        }
        if (df < 1e-10) break;
    }

    free(g); free(g_new); free(p); free(x_new); free(s); free(yk); free(Hy); free(H);
    return fx;
}

/* =========================================================================
 * Unified Univariate AR(0/1)-GARCH/GJR(-X) with Student-t / Hansen Skewed-t
 * =========================================================================
 * flags:
 *   ar_order:  0 = Constant mean, 1 = AR(1) mean
 *   use_gjr:   0 = symmetric GARCH(1,1), 1 = asymmetric GJR-GARCH(1,1)
 *   use_iv:    0 = pure return GARCH/GJR, 1 = GARCH-X with lagged daily IV^2/252
 *   use_skewt: 0 = symmetric Student-t(nu), 1 = Hansen Skewed-t(nu, lam)
 *
 * out_params layout (length 11):
 *   [0] mu, [1] phi, [2] omega, [3] alpha, [4] gamma, [5] beta, [6] delta,
 *   [7] nu, [8] lam, [9] garch_persistence (a + 0.5*g + b),
 *   [10] total_persistence (a + 0.5*g + b + delta)
 */

typedef struct {
    const double *y;
    const double *iv2;  /* lagged daily implied variance (IV_{t-1})^2 / 252, may be NULL if use_iv==0 */
    int n;
    int ar_order;
    int use_gjr;
    int use_iv;
    int use_skewt;
} UniProb;

static int uni_dim(const UniProb *pr) {
    return 1 + pr->ar_order + 3 + pr->use_gjr + pr->use_iv + 1 + pr->use_skewt;
}

static double eval_uni_nll(
    const UniProb *pr,
    const double *th,
    double *out_params,
    double *out_s2,
    double *out_resid,
    double *out_z
) {
    int idx = 0;
    double mu = th[idx++];
    double phi = pr->ar_order ? 0.85 * tanh(th[idx++]) : 0.0;
    double omega = 1e-8 + softplus(th[idx++]) * 0.05;

    double ea = exp(th[idx++]);
    double eg = pr->use_gjr ? exp(th[idx++]) : 0.0;
    double eb = exp(th[idx++]);
    double ed = pr->use_iv ? exp(th[idx++]) : 0.0;

    /* Enforce strict covariance stationarity: alpha + 0.5*gamma + beta + delta < 0.9995
     * (Wait: for GARCH-X, IV carries a small variance risk premium, so alpha + 0.5*gamma + beta < 0.9995
     *  and delta >= 0 is parameterized independently via softplus, while keeping s2 > 0 & stationary.)
     */
    double cap = 0.9995;
    double den = 1.0 + ea + 0.5 * eg + eb;
    double alpha = cap * ea / den;
    double gamma = pr->use_gjr ? cap * eg / den : 0.0;
    double beta  = cap * eb / den;
    double delta = pr->use_iv ? softplus(th[idx - 1]) * 0.25 : 0.0;
    /* Note: when use_iv==1, th[idx-1] was read into ed above; reuse it directly via softplus */
    (void)ed;

    double nu = 2.05 + 97.95 * sigmoid(th[idx++]);
    double lam = pr->use_skewt ? 0.85 * tanh(th[idx++]) : 0.0;

    if (!isfinite(mu) || !isfinite(omega) || !isfinite(alpha) || !isfinite(beta) || !isfinite(delta) || !isfinite(nu))
        return 1e15;

    double lbc, ask, bsk;
    skewt_constants(nu, lam, &lbc, &ask, &bsk);

    int n = pr->n;
    const double *y = pr->y;
    const double *iv2 = pr->iv2;
    int start = pr->ar_order;

    double *eps = (double *)malloc((size_t)n * sizeof(double));
    if (!eps) return 1e15;
    eps[0] = y[0] - mu;
    for (int t = 1; t < n; ++t) eps[t] = y[t] - mu - phi * y[t - 1];
    double bc = compute_backcast(eps + start, n - start);

    double s2 = bc;
    double ll = 0.0;
    for (int t = start; t < n; ++t) {
        if (t > start) {
            double ep = eps[t - 1];
            double ind = (ep < 0.0) ? 1.0 : 0.0;
            double iv_term = 0.0;
            if (pr->use_iv && iv2 != NULL) {
                iv_term = (iv2[t] > 0.0 && isfinite(iv2[t])) ? iv2[t] : s2;
            }
            s2 = omega + (alpha + gamma * ind) * ep * ep + beta * s2 + delta * iv_term;
        }
        if (!(s2 > 1e-12) || !isfinite(s2)) { free(eps); return 1e15; }
        double sd = sqrt(s2);
        double z = eps[t] / sd;
        double lp = skewt_logpdf(z, nu, lam, lbc, ask, bsk) - log(sd);
        if (!isfinite(lp)) { free(eps); return 1e15; }
        ll += lp;
        if (out_s2) out_s2[t] = s2;
        if (out_resid) out_resid[t] = eps[t];
        if (out_z) out_z[t] = z;
    }
    if (start == 1) {
        if (out_s2) out_s2[0] = bc;
        if (out_resid) out_resid[0] = eps[0];
        if (out_z) out_z[0] = eps[0] / sqrt(bc);
    }

    if (out_params) {
        out_params[0]  = mu;
        out_params[1]  = phi;
        out_params[2]  = omega;
        out_params[3]  = alpha;
        out_params[4]  = gamma;
        out_params[5]  = beta;
        out_params[6]  = delta;
        out_params[7]  = nu;
        out_params[8]  = lam;
        out_params[9]  = alpha + 0.5 * gamma + beta;
        out_params[10] = alpha + 0.5 * gamma + beta + delta;
    }
    free(eps);
    return -ll;
}

static double uni_obj_wrap(const void *ctx, const double *th) {
    return eval_uni_nll((const UniProb *)ctx, th, NULL, NULL, NULL, NULL);
}

int fit_univariate_model_c(
    const double *y,
    const double *iv2,
    int n,
    int ar_order,
    int use_gjr,
    int use_iv,
    int use_skewt,
    double *out_params,   /* length 11 */
    double *out_loglik,   /* length 1 */
    double *out_sigma2,   /* length n */
    double *out_resid,    /* length n */
    double *out_z         /* length n */
) {
    UniProb pr = {y, iv2, n, ar_order, use_gjr, use_iv, use_skewt};
    int d = uni_dim(&pr);
    double mean_y = 0.0;
    for (int i = 0; i < n; ++i) mean_y += y[i];
    mean_y /= n;

    double best_nll = 1e30;
    double best_th[16], th[16];

    for (int s = 0; s < 3; ++s) {
        int idx = 0;
        th[idx++] = mean_y;
        if (ar_order) th[idx++] = (s == 0 ? 0.0 : (s == 1 ? -0.04 : 0.04));
        th[idx++] = use_iv ? -3.0 : (-2.0 + 0.5 * s);
        th[idx++] = use_iv ? (0.0 + 0.6 * s) : (1.2 + 0.6 * s);
        if (use_gjr) th[idx++] = use_iv ? (0.3 + 0.4 * s) : (0.8 - 0.5 * s);
        th[idx++] = use_iv ? (2.0 + 0.8 * s) : (4.5 + 0.4 * s);
        if (use_iv) th[idx++] = -0.5 + 1.0 * s;
        th[idx++] = (s == 0 ? -2.3 : (s == 1 ? -1.7 : -3.0));
        if (use_skewt) th[idx++] = (s == 0 ? 0.0 : (s == 1 ? -0.08 : 0.08));

        double nll = nelder_mead(uni_obj_wrap, &pr, th, d, 0.25, 2200, 1e-8);
        nll = bfgs_polish(uni_obj_wrap, &pr, th, d, 140);
        if (nll < best_nll) {
            best_nll = nll;
            memcpy(best_th, th, (size_t)d * sizeof(double));
        }
    }

    double final_nll = eval_uni_nll(&pr, best_th, out_params, out_sigma2, out_resid, out_z);
    *out_loglik = -final_nll;
    return (isfinite(final_nll) && final_nll < 1e14) ? 0 : 1;
}

/* Warm-startable univariate MLE for fast exact sequential rolling/quarterly refits */
int fit_univariate_warm_c(
    const double *y,
    const double *iv2,
    int n,
    int ar_order,
    int use_gjr,
    int use_iv,
    int use_skewt,
    int has_warm,
    double *io_theta,     /* length 16: warm-start in (if has_warm=1), optimal theta out */
    double *out_params,   /* length 11 */
    double *out_loglik,   /* length 1 */
    double *out_sigma2,   /* length n */
    double *out_resid,    /* length n */
    double *out_z         /* length n */
) {
    UniProb pr = {y, iv2, n, ar_order, use_gjr, use_iv, use_skewt};
    int d = uni_dim(&pr);
    double best_nll = 1e30;
    double best_th[16], th[16];

    if (has_warm) {
        memcpy(th, io_theta, (size_t)d * sizeof(double));
        double nll = nelder_mead(uni_obj_wrap, &pr, th, d, 0.08, 300, 1e-7);
        nll = bfgs_polish(uni_obj_wrap, &pr, th, d, 65);
        best_nll = nll;
        memcpy(best_th, th, (size_t)d * sizeof(double));
    } else {
        double mean_y = 0.0;
        for (int i = 0; i < n; ++i) mean_y += y[i];
        mean_y /= n;
        for (int s = 0; s < 3; ++s) {
            int idx = 0;
            th[idx++] = mean_y;
            if (ar_order) th[idx++] = (s == 0 ? 0.0 : (s == 1 ? -0.04 : 0.04));
            th[idx++] = use_iv ? -3.0 : (-2.0 + 0.5 * s);
            th[idx++] = use_iv ? (0.0 + 0.6 * s) : (1.2 + 0.6 * s);
            if (use_gjr) th[idx++] = use_iv ? (0.3 + 0.4 * s) : (0.8 - 0.5 * s);
            th[idx++] = use_iv ? (2.0 + 0.8 * s) : (4.5 + 0.4 * s);
            if (use_iv) th[idx++] = -0.5 + 1.0 * s;
            th[idx++] = (s == 0 ? -2.3 : (s == 1 ? -1.7 : -3.0));
            if (use_skewt) th[idx++] = (s == 0 ? 0.0 : (s == 1 ? -0.08 : 0.08));

            double nll = nelder_mead(uni_obj_wrap, &pr, th, d, 0.25, 2200, 1e-8);
            nll = bfgs_polish(uni_obj_wrap, &pr, th, d, 140);
            if (nll < best_nll) {
                best_nll = nll;
                memcpy(best_th, th, (size_t)d * sizeof(double));
            }
        }
    }

    memcpy(io_theta, best_th, (size_t)d * sizeof(double));
    double final_nll = eval_uni_nll(&pr, best_th, out_params, out_sigma2, out_resid, out_z);
    *out_loglik = -final_nll;
    return (isfinite(final_nll) && final_nll < 1e14) ? 0 : 1;
}

/* =========================================================================
 * Engle (2002) DCC(1,1) & Robust Winsorized DCC(1,1) (Boudt et al. 2013)
 * ========================================================================= */

static int cholesky_k(const double *A, double *L, int K) {
    memset(L, 0, (size_t)(K * K) * sizeof(double));
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * K + j];
            for (int k = 0; k < j; ++k) s -= L[i * K + k] * L[j * K + k];
            if (i == j) {
                if (!(s > 1e-12) || !isfinite(s)) return 1;
                L[i * K + j] = sqrt(s);
            } else {
                L[i * K + j] = s / L[j * K + j];
            }
        }
    }
    return 0;
}

/* Solve L * u = z for lower-triangular L (K x K) */
static void solve_lower_k(const double *L, const double *z, double *u, int K) {
    for (int i = 0; i < K; ++i) {
        double s = z[i];
        for (int j = 0; j < i; ++j) s -= L[i * K + j] * u[j];
        u[i] = s / L[i * K + i];
    }
}

/* Convert Q (K x K) -> correlation R (K x K) with diagonal floor & ridge fallback */
static void q_to_corr_k(const double *Q, double *R, int K) {
    double inv_sd[32];
    for (int i = 0; i < K; ++i) {
        double d = Q[i * K + i];
        inv_sd[i] = (d > 1e-14) ? (1.0 / sqrt(d)) : 1.0;
    }
    for (int i = 0; i < K; ++i) {
        R[i * K + i] = 1.0;
        for (int j = i + 1; j < K; ++j) {
            double v = 0.5 * (Q[i * K + j] + Q[j * K + i]) * inv_sd[i] * inv_sd[j];
            if (v > 0.999999) v = 0.999999;
            if (v < -0.999999) v = -0.999999;
            R[i * K + j] = v;
            R[j * K + i] = v;
        }
    }
}

/* Ensure R is strictly positive definite via tiny diagonal shrinkage toward I if needed */
static int cholesky_corr_safe(const double *R_in, double *L, int K) {
    if (cholesky_k(R_in, L, K) == 0) return 0;
    double R_reg[32 * 32];
    for (double eps = 1e-6; eps <= 1e-1; eps *= 10.0) {
        double s = 1.0 - eps;
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                R_reg[i * K + j] = (i == j) ? 1.0 : s * R_in[i * K + j];
            }
        }
        if (cholesky_k(R_reg, L, K) == 0) return 0;
    }
    return 1;
}

typedef struct {
    const double *z_rob;  /* T x K Winsorized standardized residuals (for state & composite LL) */
    const double *qbar;   /* K x K unconditional correlation matrix */
    int T;
    int K;
} DccProb;

static double eval_dcc_obj(const void *ctx, const double *th) {
    const DccProb *pr = (const DccProb *)ctx;
    int T = pr->T, K = pr->K;
    /* Map unconstrained (th[0], th[1]) -> a > 0, b > 0, a + b < 0.999 */
    double ea = exp(th[0]), eb = exp(th[1]);
    double cap = 0.999;
    double a = cap * ea / (1.0 + ea + eb);
    double b = cap * eb / (1.0 + ea + eb);
    double c_bar = 1.0 - a - b;

    double Q[32 * 32], R[32 * 32], L[32 * 32], u[32];
    memcpy(Q, pr->qbar, (size_t)(K * K) * sizeof(double));

    double total = 0.0;
    for (int t = 0; t < T; ++t) {
        const double *zt = pr->z_rob + t * K;
        q_to_corr_k(Q, R, K);
        if (cholesky_k(R, L, K) != 0) return 1e12;
        double logdet = 0.0;
        for (int i = 0; i < K; ++i) logdet += log(L[i * K + i]);
        logdet *= 2.0;
        solve_lower_k(L, zt, u, K);
        double quad = 0.0;
        for (int i = 0; i < K; ++i) quad += u[i] * u[i];
        total += logdet + quad;

        /* Update Q_{t+1} = (1-a-b)*qbar + a*z_t*z_t' + b*Q_t */
        for (int i = 0; i < K; ++i) {
            double zi = zt[i];
            for (int j = i; j < K; ++j) {
                double qv = c_bar * pr->qbar[i * K + j] + a * zi * zt[j] + b * Q[i * K + j];
                Q[i * K + j] = qv;
                Q[j * K + i] = qv;
            }
        }
    }
    return isfinite(total) ? (total / (double)T) : 1e12;
}

/* Pakel, Shephard, Sheppard & Engle (2021, JBES) Pairwise Composite Likelihood objective */
static double eval_cl_dcc_obj(const void *ctx, const double *th) {
    const DccProb *pr = (const DccProb *)ctx;
    int T = pr->T, K = pr->K;
    double ea = exp(th[0]), eb = exp(th[1]);
    double cap = 0.999;
    double a = cap * ea / (1.0 + ea + eb);
    double b = cap * eb / (1.0 + ea + eb);
    double c_bar = 1.0 - a - b;

    double Q[32 * 32], isd[32];
    memcpy(Q, pr->qbar, (size_t)(K * K) * sizeof(double));
    double total = 0.0;

    for (int t = 0; t < T; ++t) {
        const double *zt = pr->z_rob + t * K;
        for (int i = 0; i < K; ++i) {
            double d = Q[i * K + i];
            isd[i] = (d > 1e-14) ? (1.0 / sqrt(d)) : 1.0;
        }
        for (int i = 0; i < K; ++i) {
            double zi = zt[i], zi2 = zi * zi, isdi = isd[i];
            for (int j = i + 1; j < K; ++j) {
                double r = 0.5 * (Q[i * K + j] + Q[j * K + i]) * isdi * isd[j];
                if (r > 0.9995) r = 0.9995;
                else if (r < -0.9995) r = -0.9995;
                double omr2 = 1.0 - r * r;
                double zj = zt[j];
                total += log(omr2) + (zi2 + zj * zj - 2.0 * r * zi * zj) / omr2;
            }
        }
        for (int i = 0; i < K; ++i) {
            double zi = zt[i];
            for (int j = i; j < K; ++j) {
                double qv = c_bar * pr->qbar[i * K + j] + a * zi * zt[j] + b * Q[i * K + j];
                Q[i * K + j] = qv;
                Q[j * K + i] = qv;
            }
        }
    }
    return isfinite(total) ? (total / (double)T) : 1e12;
}

/* Public API: Fit DCC(1,1) (full-matrix MLE or Pakel-Engle 2021 Pairwise CL-DCC) + CCC loglik */
int fit_dcc_c(
    const double *z_raw,   /* T x K row-major standardized residuals */
    int T,
    int K,
    double z_clip,         /* 0.0 = raw DCC; >0 = Robust Winsorized DCC at [-z_clip, +z_clip] */
    int use_pairwise_cl,   /* 0 = full-matrix MLE; 1 = Pairwise Composite Likelihood (PSSE 2021) */
    double *out_alpha,
    double *out_beta,
    double *out_ll_dcc,    /* total full-matrix Gaussian loglik at (a, b) for exact LR vs CCC */
    double *out_ll_ccc,    /* total CCC loglik (a=0, b=0, R_t = qbar) */
    double *out_qbar,      /* K x K */
    double *out_q_last     /* K x K state AFTER observing z_{T-1} (ready for day T forecast) */
) {
    if (K > 32 || T < 50) return 1;
    double *z_rob = (double *)malloc((size_t)(T * K) * sizeof(double));
    if (!z_rob) return 1;

    for (int i = 0; i < T * K; ++i) {
        double v = z_raw[i];
        if (z_clip > 0.0) {
            if (v > z_clip) v = z_clip;
            else if (v < -z_clip) v = -z_clip;
        }
        z_rob[i] = v;
    }

    /* Compute sample correlation qbar of z_rob */
    double mean[32], sd[32];
    for (int j = 0; j < K; ++j) {
        double s = 0.0;
        for (int t = 0; t < T; ++t) s += z_rob[t * K + j];
        mean[j] = s / T;
        double v = 0.0;
        for (int t = 0; t < T; ++t) {
            double d = z_rob[t * K + j] - mean[j];
            v += d * d;
        }
        sd[j] = sqrt(v / (T - 1));
        if (sd[j] < 1e-12) sd[j] = 1.0;
    }
    for (int i = 0; i < K; ++i) {
        out_qbar[i * K + i] = 1.0;
        for (int j = i + 1; j < K; ++j) {
            double cov = 0.0;
            for (int t = 0; t < T; ++t)
                cov += (z_rob[t * K + i] - mean[i]) * (z_rob[t * K + j] - mean[j]);
            double r = (cov / (T - 1)) / (sd[i] * sd[j]);
            if (r > 0.9999) r = 0.9999;
            if (r < -0.9999) r = -0.9999;
            out_qbar[i * K + j] = r;
            out_qbar[j * K + i] = r;
        }
    }

    /* Evaluate CCC log-likelihood (R_t = qbar for all t) */
    double L_ccc[32 * 32], u[32];
    if (cholesky_corr_safe(out_qbar, L_ccc, K) != 0) { free(z_rob); return 1; }
    double logdet_ccc = 0.0;
    for (int i = 0; i < K; ++i) logdet_ccc += log(L_ccc[i * K + i]);
    logdet_ccc *= 2.0;
    double sum_ccc = 0.0;
    for (int t = 0; t < T; ++t) {
        solve_lower_k(L_ccc, z_rob + t * K, u, K);
        double qv = 0.0;
        for (int i = 0; i < K; ++i) qv += u[i] * u[i];
        sum_ccc += logdet_ccc + qv;
    }
    *out_ll_ccc = -0.5 * sum_ccc;

    /* Multi-start Nelder-Mead + BFGS */
    DccProb pr = {z_rob, out_qbar, T, K};
    double (*obj_fn)(const void *, const double *) = use_pairwise_cl ? eval_cl_dcc_obj : eval_dcc_obj;
    double starts[3][2] = {
        {0.7, 3.8},   /* a ~ 0.04, b ~ 0.94 */
        {0.0, 3.5},   /* a ~ 0.03, b ~ 0.94 */
        {1.5, 3.0},   /* a ~ 0.17, b ~ 0.78 */
    };
    double best_val = 1e30, best_th[2] = {0.7, 3.8};
    for (int s = 0; s < 3; ++s) {
        double th[2] = {starts[s][0], starts[s][1]};
        double v = nelder_mead(obj_fn, &pr, th, 2, 0.3, 400, 1e-10);
        v = bfgs_polish(obj_fn, &pr, th, 2, 60);
        if (v < best_val) {
            best_val = v;
            best_th[0] = th[0];
            best_th[1] = th[1];
        }
    }

    double ea = exp(best_th[0]), eb = exp(best_th[1]);
    double a = 0.999 * ea / (1.0 + ea + eb);
    double b = 0.999 * eb / (1.0 + ea + eb);
    *out_alpha = a;
    *out_beta  = b;
    /* Report full-matrix Gaussian LL at estimated (a,b) so LR vs CCC is exact on common scale */
    double full_obj = eval_dcc_obj(&pr, best_th);
    *out_ll_dcc = -0.5 * full_obj * (double)T;

    /* Forward filter to compute final Q_last after observing z_{T-1} */
    double c_bar = 1.0 - a - b;
    memcpy(out_q_last, out_qbar, (size_t)(K * K) * sizeof(double));
    for (int t = 0; t < T; ++t) {
        const double *zt = z_rob + t * K;
        for (int i = 0; i < K; ++i) {
            double zi = zt[i];
            for (int j = i; j < K; ++j) {
                double qv = c_bar * out_qbar[i * K + j] + a * zi * zt[j] + b * out_q_last[i * K + j];
                out_q_last[i * K + j] = qv;
                out_q_last[j * K + i] = qv;
            }
        }
    }

    free(z_rob);
    return (isfinite(best_val) && best_val < 1e11) ? 0 : 1;
}

/* Full-history DCC filter & Cholesky whitening:
 *   Updates Q_t with Winsorized z_rob (so R_t is immune to 30-sigma SNB distortion),
 *   Whitens UNCLIPPED z_raw via u_t = L_t^{-1} z_raw_t (so true crash tails stay 100% intact!).
 */
int filter_and_whiten_dcc_c(
    const double *z_raw,    /* T x K */
    int T,
    int K,
    double alpha,
    double beta,
    const double *qbar,     /* K x K */
    double z_clip,
    double *out_whitened,   /* T x K */
    double *out_avg_corr,   /* T: average pairwise correlation per day */
    double *out_pair_corrs, /* T x 3: selected key pairs if pair_idx provided (may be NULL) */
    const int *pair_idx,    /* 6 ints: (i0,j0, i1,j1, i2,j2) */
    double *out_q_last      /* K x K */
) {
    if (K > 32) return 1;
    double Q[32 * 32], R[32 * 32], L[32 * 32], zt_rob[32];
    memcpy(Q, qbar, (size_t)(K * K) * sizeof(double));
    double c_bar = 1.0 - alpha - beta;
    double n_pairs = 0.5 * K * (K - 1);

    for (int t = 0; t < T; ++t) {
        const double *zt = z_raw + t * K;
        q_to_corr_k(Q, R, K);
        if (cholesky_corr_safe(R, L, K) != 0) return 1;

        /* Whiten UNCLIPPED z_raw_t */
        solve_lower_k(L, zt, out_whitened + t * K, K);

        /* Record average pairwise correlation & key pairs */
        if (out_avg_corr) {
            double s = 0.0;
            for (int i = 0; i < K; ++i)
                for (int j = i + 1; j < K; ++j)
                    s += R[i * K + j];
            out_avg_corr[t] = s / n_pairs;
        }
        if (out_pair_corrs && pair_idx) {
            for (int m = 0; m < 3; ++m) {
                int a = pair_idx[2 * m], b = pair_idx[2 * m + 1];
                out_pair_corrs[t * 3 + m] = R[a * K + b];
            }
        }

        /* Update Q_{t+1} with Winsorized z */
        for (int i = 0; i < K; ++i) {
            double v = zt[i];
            if (z_clip > 0.0) {
                if (v > z_clip) v = z_clip;
                else if (v < -z_clip) v = -z_clip;
            }
            zt_rob[i] = v;
        }
        for (int i = 0; i < K; ++i) {
            double zi = zt_rob[i];
            for (int j = i; j < K; ++j) {
                double qv = c_bar * qbar[i * K + j] + alpha * zi * zt_rob[j] + beta * Q[i * K + j];
                Q[i * K + j] = qv;
                Q[j * K + i] = qv;
            }
        }
    }
    if (out_q_last) memcpy(out_q_last, Q, (size_t)(K * K) * sizeof(double));
    return 0;
}

/* Compute Stage 1 portfolio standardized spot innovation e_{p,t} and optional unit carry-factor direction d_t = L_t' D_t w_{t-1} / sig_{p,t} */
int compute_stage1_ep_c(
    const double *z_raw,    /* T x K */
    const double *eps_raw,  /* T x K */
    const double *sd_raw,   /* T x K */
    const double *w_lag,    /* T x K: lagged portfolio weights known before day t */
    int T,
    int K,
    double alpha,
    double beta,
    const double *qbar,     /* K x K */
    double z_clip,
    double *out_ep,         /* T */
    double *out_d_dir       /* T x K (optional, may be NULL) */
) {
    if (K > 32) return 1;
    double Q[32 * 32], R[32 * 32], L[32 * 32], zt_rob[32];
    memcpy(Q, qbar, (size_t)(K * K) * sizeof(double));
    double c_bar = 1.0 - alpha - beta;

    for (int t = 0; t < T; ++t) {
        const double *zt = z_raw + t * K;
        const double *et = eps_raw + t * K;
        const double *st = sd_raw + t * K;
        const double *wt = w_lag + t * K;
        q_to_corr_k(Q, R, K);

        double pv = 0.0, num = 0.0;
        for (int i = 0; i < K; ++i) {
            double wi_sd = wt[i] * st[i];
            num += wt[i] * et[i];
            for (int j = 0; j < K; ++j) {
                pv += wi_sd * (wt[j] * st[j]) * R[i * K + j];
            }
        }
        double sig_p = sqrt(pv > 1e-12 ? pv : 1e-12);
        out_ep[t] = num / sig_p;

        if (out_d_dir) {
            if (cholesky_corr_safe(R, L, K) != 0) return 1;
            double *dt = out_d_dir + t * K;
            double n2 = 0.0;
            for (int j = 0; j < K; ++j) {
                double acc = 0.0;
                for (int i = j; i < K; ++i) acc += L[i * K + j] * (wt[i] * st[i]);
                dt[j] = acc;
                n2 += acc * acc;
            }
            double inv_n = (n2 > 1e-14) ? (1.0 / sqrt(n2)) : 0.0;
            for (int j = 0; j < K; ++j) dt[j] *= inv_n;
        }

        for (int i = 0; i < K; ++i) {
            double v = zt[i];
            if (z_clip > 0.0) {
                if (v > z_clip) v = z_clip;
                else if (v < -z_clip) v = -z_clip;
            }
            zt_rob[i] = v;
        }
        for (int i = 0; i < K; ++i) {
            double zi = zt_rob[i];
            for (int j = i; j < K; ++j) {
                double qv = c_bar * qbar[i * K + j] + alpha * zi * zt_rob[j] + beta * Q[i * K + j];
                Q[i * K + j] = qv;
                Q[j * K + i] = qv;
            }
        }
    }
    return 0;
}

/* =========================================================================
 * Stage 2: Variance-Targeted Portfolio Transitory GJR(1,1) — Gaussian QML
 *   (Bollerslev & Wooldridge 1992; Francq & Zakoian 2004)
 *   h_t = omega_p + (alpha_p + gamma_p * I{e_{t-1}<0}) * min(e_{t-1}^2, 36) + beta_p * h_{t-1}
 *   with omega_p = (1 - alpha_p - 0.5*gamma_p - beta_p) * v0, pers <= 0.80
 * ========================================================================= */

typedef struct {
    const double *e;
    int n;
    double v0;
} Stage2Prob;

static double eval_stage2_nll(
    const Stage2Prob *pr,
    const double *th,
    double *out_params,  /* omega, alpha, gamma, beta, 0, 0 */
    double *out_h,       /* length n (may be NULL) */
    double *out_h_next   /* length 1 (may be NULL) */
) {
    int n = pr->n;
    double ea = exp(th[0]), eg = exp(th[1]), eb = exp(th[2]);
    if (!isfinite(ea) || !isfinite(eg) || !isfinite(eb)) return 1e15;
    double den = 1.0 + ea + 0.5 * eg + eb;
    double cap = 0.75;
    double alpha = cap * ea / den;
    double gamma = cap * eg / den;
    double beta  = cap * eb / den;
    double pers  = alpha + 0.5 * gamma + beta;
    double omega = (1.0 - pers) * pr->v0;
    if (!(omega > 1e-10) || !(pers < 0.755)) return 1e15;

    double h = pr->v0;
    double nll = 0.0;
    const double half_log2pi = 0.5 * log(2.0 * M_PI);
    for (int t = 0; t < n; ++t) {
        if (t > 0) {
            double ep = pr->e[t - 1];
            double ep2 = ep * ep;
            if (ep2 > 36.0) ep2 = 36.0;
            double neg = (ep < 0.0) ? 1.0 : 0.0;
            h = omega + (alpha + gamma * neg) * ep2 + beta * h;
            if (!(h > 1e-8) || !isfinite(h)) return 1e15;
        }
        if (out_h) out_h[t] = h;
        double et = pr->e[t];
        double nll_t = half_log2pi + 0.5 * (log(h) + (et * et) / h);
        if (!isfinite(nll_t)) return 1e15;
        nll += nll_t;
    }
    if (out_h_next) {
        double ep = pr->e[n - 1];
        double ep2 = ep * ep;
        if (ep2 > 36.0) ep2 = 36.0;
        double neg = (ep < 0.0) ? 1.0 : 0.0;
        double hn = omega + (alpha + gamma * neg) * ep2 + beta * h;
        *out_h_next = (hn > 1e-8) ? hn : pr->v0;
    }
    if (out_params) {
        out_params[0] = omega;
        out_params[1] = alpha;
        out_params[2] = gamma;
        out_params[3] = beta;
        out_params[4] = 0.0;
        out_params[5] = 0.0;
    }
    return isfinite(nll) ? nll : 1e15;
}

static double stage2_obj_wrap(const void *ctx, const double *th) {
    return eval_stage2_nll((const Stage2Prob *)ctx, th, NULL, NULL, NULL);
}

int fit_stage2_vt_gjr_c(
    const double *e,     /* length n: zero-mean Stage 1 portfolio standardized spot innovations */
    int n,
    double *out_params,  /* length 6: omega, alpha, gamma, beta, 0, 0 */
    double *out_loglik,  /* length 1 */
    double *out_h,       /* length n */
    double *out_h_next   /* length 1: one-step-ahead h_{n} after observing e_{n-1} */
) {
    if (n < 100) return 1;
    double v0 = 0.0;
    for (int i = 0; i < n; ++i) v0 += e[i] * e[i];
    v0 /= (double)n;
    if (!(v0 > 1e-6)) v0 = 1.0;

    Stage2Prob pr = {e, n, v0};
    double starts[3][3] = {
        {-1.8, -0.3, 1.8},  /* a~0.02, g~0.08, b~0.68 */
        {-2.3, -0.7, 2.2},  /* a~0.01, g~0.04, b~0.75 */
        {-1.2,  0.0, 1.2},  /* a~0.05, g~0.14, b~0.54 */
    };
    double best_nll = 1e30, best_th[3] = {-1.8, -0.3, 1.8};
    for (int s = 0; s < 3; ++s) {
        double th[3];
        memcpy(th, starts[s], 3 * sizeof(double));
        double nll = nelder_mead(stage2_obj_wrap, &pr, th, 3, 0.25, 800, 1e-8);
        nll = bfgs_polish(stage2_obj_wrap, &pr, th, 3, 60);
        if (nll < best_nll) {
            best_nll = nll;
            memcpy(best_th, th, 3 * sizeof(double));
        }
    }
    double fnll = eval_stage2_nll(&pr, best_th, out_params, out_h, out_h_next);
    *out_loglik = -fnll;
    return (isfinite(fnll) && fnll < 1e14) ? 0 : 1;
}

/* =========================================================================
 * Per-Path Dynamic Cholesky DCC-FHS Monte Carlo Simulation Engine
 * (Supports optional Stage 2 Portfolio-Level Variance-Scale GJR h_{s,h})
 * ========================================================================= */

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t xoshiro_next(uint64_t s[4]) {
    const uint64_t result = rotl64(s[1] * 5, 7) * 9;
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

/*
 * Simulates n_sims independent H-day joint FX paths under:
 *   Stage 1: AR(1)-GARCH-X/GJR-X + Robust Pairwise CL-DCC(1,1) with per-path Cholesky L_{s,h}
 *   Stage 2 (optional, active when p_omega > 0): Portfolio-Level VT-GJR(1,1) variance-scale h_{s,h}
 *
 * Outputs (in % return units):
 *   out_cum_port        : length n_sims (cumulative H-day portfolio return in %)
 *   out_cum_contrib     : length n_sims * K (cumulative H-day weighted contribution w_i * tot_i in %, may be NULL)
 *   out_last_avg_corr   : length n_sims (path's pairwise avg corr at final step H-1, may be NULL)
 *   out_last_port_vol   : length n_sims (path's 1-day calibrated portfolio cond std at final step H-1 in %, may be NULL)
 */
int simulate_dcc_fhs_c(
    int K,
    int horizon,
    int n_sims,
    uint64_t seed,
    /* Univariate AR(1)-GJR-GARCH-X params (each length K) */
    const double *mu,
    const double *phi,
    const double *omega,
    const double *alpha,
    const double *gamma,
    const double *beta,
    const double *delta_iv,
    /* Coupled IV transition params (each length K) */
    const double *k0,
    const double *k1,
    const double *k2,
    const double *k3,
    /* Initial states for step h = 0 (each length K) */
    const double *y_prev_init,
    const double *sigma2_first,
    const double *iv2_first,       /* v_IV observed at close of forecast origin t */
    const double *weights,
    const double *carry_daily_pct, /* daily carry accrual per simulated day in % */
    /* DCC(1,1) params */
    double dcc_a,
    double dcc_b,
    double z_clip,
    const double *qbar,            /* K x K */
    const double *q_first,         /* K x K state ready for step h = 0 */
    /* Stage 2 Portfolio-Level Variance-Scale GJR params (set p_omega <= 0 to disable) */
    double p_omega,
    double p_alpha,
    double p_gamma,
    double p_beta,
    double h_first,
    /* FHS whitened innovation pool */
    const double *pool,            /* n_pool x K */
    const double *pool_d,          /* n_pool x K: historical unit carry-factor directions (optional, NULL disables alignment) */
    int n_pool,
    int standardize_pool,          /* 1 = demean & unit-var standardize inside C */
    /* Outputs */
    double *out_cum_port,          /* n_sims */
    double *out_cum_contrib,       /* n_sims x K (optional) */
    double *out_last_avg_corr,     /* n_sims (optional) */
    double *out_last_port_vol      /* n_sims (optional) */
) {
    if (K <= 0 || K > 32 || horizon < 1 || n_sims < 2 || n_pool < 20) return 1;

    int use_align = (pool_d != NULL) ? 1 : 0;

    /* Fast C-side standardization of the FHS innovation pool */
    double *pool_buf = NULL;
    const double *pool_use = pool;
    if (standardize_pool) {
        pool_buf = (double *)malloc((size_t)(n_pool * K) * sizeof(double));
        if (!pool_buf) return 1;
        if (use_align) {
            /* Recenter carry-factor projection z_{p,tau} = d_tau' u_tau to exact zero mean
             * while preserving full empirical tail scale of variance-targeted Stage 2 residuals */
            double m_z = 0.0;
            for (int t = 0; t < n_pool; ++t) {
                double acc = 0.0;
                const double *ur = pool + t * K;
                const double *dr = pool_d + t * K;
                for (int j = 0; j < K; ++j) acc += dr[j] * ur[j];
                m_z += acc;
            }
            m_z /= (double)n_pool;
            for (int t = 0; t < n_pool; ++t) {
                const double *ur = pool + t * K;
                const double *dr = pool_d + t * K;
                double *ob = pool_buf + t * K;
                for (int j = 0; j < K; ++j) ob[j] = ur[j] - m_z * dr[j];
            }
        } else {
            double mean[32], inv_sd[32];
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int t = 0; t < n_pool; ++t) s += pool[t * K + j];
                mean[j] = s / (double)n_pool;
                double v = 0.0;
                for (int t = 0; t < n_pool; ++t) {
                    double d = pool[t * K + j] - mean[j];
                    v += d * d;
                }
                double sd = sqrt(v / (double)(n_pool - 1));
                inv_sd[j] = (sd > 1e-12) ? (1.0 / sd) : 1.0;
            }
            for (int t = 0; t < n_pool; ++t) {
                for (int j = 0; j < K; ++j) {
                    pool_buf[t * K + j] = (pool[t * K + j] - mean[j]) * inv_sd[j];
                }
            }
        }
        pool_use = pool_buf;
    }

    /* Precompute step-0 correlation & Cholesky (identical across all paths at h=0) */
    double R0[32 * 32], L0[32 * 32];
    q_to_corr_k(q_first, R0, K);
    if (cholesky_corr_safe(R0, L0, K) != 0) {
        if (pool_buf) free(pool_buf);
        return 1;
    }

    int use_stage2 = (p_omega > 0.0) ? 1 : 0;
    double h0_init = (use_stage2 && h_first > 1e-6) ? h_first : 1.0;

    /* Precompute step-0 Stage 1 DCC portfolio volatility & unit carry-factor direction d0 */
    double sig_p_dcc_0 = 0.0;
    double d0[32];
    {
        double wsd0[32];
        for (int i = 0; i < K; ++i)
            wsd0[i] = weights[i] * sqrt(sigma2_first[i] > 1e-12 ? sigma2_first[i] : 1e-12);
        double pv0 = 0.0;
        for (int j = 0; j < K; ++j) {
            double acc = 0.0;
            for (int i = j; i < K; ++i) acc += L0[i * K + j] * wsd0[i];
            d0[j] = acc;
            pv0 += acc * acc;
        }
        sig_p_dcc_0 = sqrt(pv0 > 1e-12 ? pv0 : 1e-12);
        double inv_s0 = 1.0 / sig_p_dcc_0;
        for (int j = 0; j < K; ++j) d0[j] *= inv_s0;
    }

    uint64_t sm = seed;
    uint64_t rng[4] = {
        splitmix64(&sm), splitmix64(&sm), splitmix64(&sm), splitmix64(&sm)
    };
    double c_bar = 1.0 - dcc_a - dcc_b;
    double n_pairs = 0.5 * K * (K - 1);

    double s2[32], iv2[32], y_prev[32], z[32], z_rob[32], eps[32], contrib[32];
    double dh[32], v_vec[32], u_al[32];
    double Q[32 * 32], R[32 * 32], L[32 * 32];

    for (int s = 0; s < n_sims; ++s) {
        memcpy(s2, sigma2_first, (size_t)K * sizeof(double));
        memcpy(iv2, iv2_first, (size_t)K * sizeof(double));
        memcpy(y_prev, y_prev_init, (size_t)K * sizeof(double));
        if (horizon > 1) {
            memcpy(Q, q_first, (size_t)(K * K) * sizeof(double));
        }
        double h_cur = h0_init;
        double cum_p = 0.0;
        if (out_cum_contrib) memset(contrib, 0, (size_t)K * sizeof(double));

        for (int h = 0; h < horizon; ++h) {
            const double *Lh;
            const double *Rh;
            const double *d_cur;
            double sig_p_dcc;
            if (h == 0) {
                Lh = L0;
                Rh = R0;
                d_cur = d0;
                sig_p_dcc = sig_p_dcc_0;
            } else {
                q_to_corr_k(Q, R, K);
                if (cholesky_corr_safe(R, L, K) != 0) memcpy(L, L0, (size_t)(K * K) * sizeof(double));
                Lh = L;
                Rh = R;
                if (use_stage2 || use_align || (h == horizon - 1 && out_last_port_vol)) {
                    double wsd[32];
                    for (int i = 0; i < K; ++i)
                        wsd[i] = weights[i] * sqrt(s2[i] > 1e-12 ? s2[i] : 1e-12);
                    double pv = 0.0;
                    for (int j = 0; j < K; ++j) {
                        double acc = 0.0;
                        for (int i = j; i < K; ++i) acc += Lh[i * K + j] * wsd[i];
                        dh[j] = acc;
                        pv += acc * acc;
                    }
                    sig_p_dcc = sqrt(pv > 1e-12 ? pv : 1e-12);
                    double inv_sp = 1.0 / sig_p_dcc;
                    for (int j = 0; j < K; ++j) dh[j] *= inv_sp;
                    d_cur = dh;
                } else {
                    sig_p_dcc = sig_p_dcc_0;
                    d_cur = d0;
                }
            }

            double sqrt_h = use_stage2 ? sqrt(h_cur > 1e-6 ? h_cur : 1e-6) : 1.0;

            /* Record final-step path diagnostics before advancing */
            if (h == horizon - 1) {
                if (out_last_avg_corr) {
                    double ac = 0.0;
                    for (int i = 0; i < K; ++i)
                        for (int j = i + 1; j < K; ++j)
                            ac += Rh[i * K + j];
                    out_last_avg_corr[s] = ac / n_pairs;
                }
                if (out_last_port_vol) {
                    out_last_port_vol[s] = sqrt_h * sig_p_dcc;
                }
            }

            /* Joint FHS draw: uniform row from whitened pool */
            uint64_t r64 = xoshiro_next(rng);
            int p_idx = (int)(r64 % (uint64_t)n_pool);
            const double *u_row = pool_use + p_idx * K;
            const double *u_draw = u_row;

            /* Exact orthogonal Householder alignment H_{tau -> s,h}: maps d_tau -> d_{s,h} */
            if (use_align) {
                const double *d_tau = pool_d + p_idx * K;
                double vv = 0.0, vu = 0.0;
                for (int i = 0; i < K; ++i) {
                    double vi = d_tau[i] - d_cur[i];
                    v_vec[i] = vi;
                    vv += vi * vi;
                    vu += vi * u_row[i];
                }
                if (vv > 1e-14) {
                    double fac = 2.0 * vu / vv;
                    for (int i = 0; i < K; ++i) u_al[i] = u_row[i] - fac * v_vec[i];
                    u_draw = u_al;
                }
            }

            /* Re-correlate with path's own Cholesky factor & apply Stage 2 scale: z = sqrt(h) * L_{s,h} * u */
            for (int i = 0; i < K; ++i) {
                double acc = 0.0;
                for (int j = 0; j <= i; ++j) acc += Lh[i * K + j] * u_draw[j];
                z[i] = sqrt_h * acc;
            }

            /* Asset returns & portfolio PnL at step h */
            double step_p = 0.0;
            double step_spot_innov = 0.0;
            for (int i = 0; i < K; ++i) {
                double sd = sqrt(s2[i] > 1e-12 ? s2[i] : 1e-12);
                double ei = sd * z[i];
                eps[i] = ei;
                step_spot_innov += weights[i] * ei;
                double yi = mu[i] + phi[i] * y_prev[i] + ei;
                double tot_i = yi + carry_daily_pct[i];
                double ci = weights[i] * tot_i;
                step_p += ci;
                if (out_cum_contrib) contrib[i] += ci;
                y_prev[i] = yi;
            }
            cum_p += step_p;

            /* Advance coupled (iv2, sigma2, Q, h_cur) if more steps remain */
            if (h + 1 < horizon) {
                for (int i = 0; i < K; ++i) {
                    double ei = eps[i];
                    double e2 = ei * ei;
                    double e2_cap = e2 > 25.0 ? 25.0 : e2;
                    double neg = (ei < 0.0) ? 1.0 : 0.0;
                    double iv_next = k0[i] + k1[i] * iv2[i] + (k2[i] + k3[i] * neg) * e2_cap;
                    if (iv_next < 1e-6) iv_next = 1e-6;
                    double s2_next = omega[i] + (alpha[i] + gamma[i] * neg) * e2 + beta[i] * s2[i] + delta_iv[i] * iv_next;
                    if (s2_next < 1e-8) s2_next = 1e-8;
                    iv2[i] = iv_next;
                    s2[i] = s2_next;

                    double zv = z[i];
                    if (z_clip > 0.0) {
                        if (zv > z_clip) zv = z_clip;
                        else if (zv < -z_clip) zv = -z_clip;
                    }
                    z_rob[i] = zv;
                }
                for (int i = 0; i < K; ++i) {
                    double zi = z_rob[i];
                    for (int j = i; j < K; ++j) {
                        double qv = c_bar * qbar[i * K + j] + dcc_a * zi * z_rob[j] + dcc_b * Q[i * K + j];
                        Q[i * K + j] = qv;
                        Q[j * K + i] = qv;
                    }
                }
                if (use_stage2) {
                    double ep = step_spot_innov / sig_p_dcc;
                    double ep2 = ep * ep;
                    if (ep2 > 36.0) ep2 = 36.0;
                    double p_neg = (ep < 0.0) ? 1.0 : 0.0;
                    h_cur = p_omega + (p_alpha + p_gamma * p_neg) * ep2 + p_beta * h_cur;
                    if (h_cur < 0.05) h_cur = 0.05;
                }
            }
        }

        out_cum_port[s] = cum_p;
        if (out_cum_contrib) {
            memcpy(out_cum_contrib + s * K, contrib, (size_t)K * sizeof(double));
        }
    }
    if (pool_buf) free(pool_buf);
    return 0;
}


