/* Optional native C kernel for batched BLP share contractions (pyblp/bayes_batched.py).
 *
 * Build on macOS/Linux:
 *     clang -O3 -mcpu=native -shared -fPIC _bayes_kernel.c -o _bayes_kernel.dylib -lm
 *
 * Runs each market's exact SQUAREM or simple contraction in L1 cache and exits per market
 * as soon as it converges. Pure-NumPy fallback is used automatically if the library is absent.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static void compute_shares_one(
    int J, int I, int I_pad,
    const double *restrict x,
    const double *restrict exp_mu,
    const double *restrict mu_max,
    const double *restrict mu,
    const double *restrict weights,
    double *restrict shares,
    double *restrict exp_x,
    double *restrict denom
) {
    double x_max = x[0], x_min = x[0];
    for (int j = 1; j < J; j++) {
        double xj = x[j];
        if (xj > x_max) x_max = xj;
        if (xj < x_min) x_min = xj;
    }
    if (x_max - x_min < 300.0) {
        for (int j = 0; j < J; j++) {
            exp_x[j] = exp(x[j] - x_max);
        }
        for (int i = 0; i < I; i++) {
            denom[i] = exp(-(x_max + mu_max[i]));
        }
        for (int j = 0; j < J; j++) {
            double exj = exp_x[j];
            const double *restrict row = exp_mu + (size_t)j * I_pad;
            for (int i = 0; i < I; i++) {
                denom[i] += exj * row[i];
            }
        }
        for (int i = 0; i < I; i++) {
            denom[i] = weights[i] / denom[i];
        }
        for (int j = 0; j < J; j++) {
            const double *restrict row = exp_mu + (size_t)j * I_pad;
            double acc = 0.0;
            for (int i = 0; i < I; i++) {
                acc += row[i] * denom[i];
            }
            shares[j] = exp_x[j] * acc;
        }
    } else {
        for (int j = 0; j < J; j++) {
            shares[j] = 0.0;
        }
        for (int i = 0; i < I; i++) {
            double umax = 0.0;
            for (int j = 0; j < J; j++) {
                double u = x[j] + mu[(size_t)j * I_pad + i];
                if (u > umax) umax = u;
            }
            double sum = exp(-umax);
            for (int j = 0; j < J; j++) {
                double e = exp(x[j] + mu[(size_t)j * I_pad + i] - umax);
                exp_x[j] = e;
                sum += e;
            }
            double wi = weights[i] / sum;
            for (int j = 0; j < J; j++) {
                shares[j] += exp_x[j] * wi;
            }
        }
    }
}

static inline int contract_one(
    int J, int I, int I_pad,
    const double *restrict x_in,
    double *restrict x_out,
    const double *restrict log_shares,
    const double *restrict exp_mu,
    const double *restrict mu_max,
    const double *restrict mu,
    const double *restrict weights,
    double lower, double upper, int clip_lower, int clip_upper,
    double *restrict shares, double *restrict exp_x, double *restrict denom,
    uint8_t *restrict clipped
) {
    compute_shares_one(J, I, I_pad, x_in, exp_mu, mu_max, mu, weights, shares, exp_x, denom);
    int all_finite = 1;
    for (int j = 0; j < J; j++) {
        double s = shares[j];
        uint8_t c = 0;
        if (clip_lower && s < lower) { s = lower; c = 1; }
        if (clip_upper && s > upper) { s = upper; c = 1; }
        clipped[j] = c;
        double v = x_in[j] + log_shares[j] - log(s);
        x_out[j] = v;
        if (!isfinite(v)) all_finite = 0;
    }
    return all_finite;
}

static inline int terminated_one(
    int J, const double *restrict val, const double *restrict prev,
    int evals, int max_evals, double atol, double rtol
) {
    if (evals >= max_evals) return 1;
    double max_res = 0.0;
    double max_val = 0.0;
    for (int j = 0; j < J; j++) {
        double r = fabs(val[j] - prev[j]);
        if (r > max_res) max_res = r;
        if (rtol > 0.0) {
            double a = fabs(val[j]);
            if (a > max_val) max_val = a;
        }
    }
    return max_res < (atol + rtol * max_val);
}

void solve_contraction_all(
    int T, int J_pad, int I_pad,
    const int64_t *restrict J_arr, const int64_t *restrict I_arr,
    const double *restrict start, const double *restrict log_shares,
    const double *restrict exp_mu_all, const double *restrict mu_max_all, const double *restrict mu_all,
    const double *restrict weights_all, const uint8_t *restrict finite_mu,
    int use_squarem, int scheme, double step_min_init, double step_max_init, double step_factor,
    double atol, double rtol, int max_evals,
    double lower, double upper, int clip_lower, int clip_upper,
    double *restrict delta_out, uint8_t *restrict converged_out,
    int64_t *restrict iters_out, int64_t *restrict evals_out, uint8_t *restrict clipped_out,
    double *restrict work_buf
) {
    double *x0 = work_buf;
    double *x1 = x0 + J_pad;
    double *x2 = x1 + J_pad;
    double *x3 = x2 + J_pad;
    double *x4 = x3 + J_pad;
    double *shares = x4 + J_pad;
    double *exp_x = shares + J_pad;
    double *denom = exp_x + J_pad;

    for (int t = 0; t < T; t++) {
        int J = (int)J_arr[t];
        int I = (int)I_arr[t];
        const double *s_t = start + (size_t)t * J_pad;
        double *d_out = delta_out + (size_t)t * J_pad;
        uint8_t *c_out = clipped_out + (size_t)t * J_pad;

        for (int j = J; j < J_pad; j++) {
            d_out[j] = 0.0;
            c_out[j] = 0;
        }
        if (!finite_mu[t]) {
            for (int j = 0; j < J; j++) {
                d_out[j] = s_t[j];
                c_out[j] = 0;
            }
            converged_out[t] = 0;
            iters_out[t] = 0;
            evals_out[t] = 0;
            continue;
        }

        const double *em_t = exp_mu_all + (size_t)t * J_pad * I_pad;
        const double *m_t = mu_all + (size_t)t * J_pad * I_pad;
        const double *ls_t = log_shares + (size_t)t * J_pad;
        const double *mm_t = mu_max_all + (size_t)t * I_pad;
        const double *w_t = weights_all + (size_t)t * I_pad;

        for (int j = 0; j < J; j++) x0[j] = s_t[j];
        double step_min = step_min_init, step_max = step_max_init;
        int evals = 0, calls = 0, iters = 0, failed = 0;

        while (1) {
            calls++;
            if (!contract_one(J, I, I_pad, x0, x1, ls_t, em_t, mm_t, m_t, w_t,
                              lower, upper, clip_lower, clip_upper, shares, exp_x, denom, c_out)) {
                for (int j = 0; j < J; j++) d_out[j] = x0[j];
                failed = 1;
                break;
            }
            if (!use_squarem) iters++;
            evals++;
            if (terminated_one(J, x1, x0, evals, max_evals, atol, rtol)) {
                for (int j = 0; j < J; j++) d_out[j] = x1[j];
                break;
            }
            if (!use_squarem) {
                for (int j = 0; j < J; j++) x0[j] = x1[j];
                continue;
            }

            calls++;
            if (!contract_one(J, I, I_pad, x1, x2, ls_t, em_t, mm_t, m_t, w_t,
                              lower, upper, clip_lower, clip_upper, shares, exp_x, denom, c_out)) {
                for (int j = 0; j < J; j++) d_out[j] = x1[j];
                failed = 1;
                break;
            }
            evals++;
            if (terminated_one(J, x2, x1, evals, max_evals, atol, rtol)) {
                for (int j = 0; j < J; j++) d_out[j] = x2[j];
                break;
            }

            double rr = 0.0, rv = 0.0, vv = 0.0;
            for (int j = 0; j < J; j++) {
                double r = x1[j] - x0[j];
                double v = (x2[j] - x1[j]) - r;
                rr += r * r;
                rv += r * v;
                vv += v * v;
            }
            double alpha;
            if (scheme == 1) {
                alpha = rv / vv;
            } else if (scheme == 2) {
                alpha = rr / rv;
            } else {
                alpha = -sqrt(rr / vv);
            }
            double neg_a = -alpha;
            if (neg_a > step_max) neg_a = step_max;
            if (neg_a < step_min) neg_a = step_min;
            alpha = -neg_a;
            if (neg_a == step_max) step_max *= step_factor;
            if (neg_a == step_min && step_min < 0.0) step_min *= step_factor;

            for (int j = 0; j < J; j++) {
                double r = x1[j] - x0[j];
                double v = (x2[j] - x1[j]) - r;
                x3[j] = x0[j] - 2.0 * alpha * r + alpha * alpha * v;
            }
            calls++;
            if (!contract_one(J, I, I_pad, x3, x4, ls_t, em_t, mm_t, m_t, w_t,
                              lower, upper, clip_lower, clip_upper, shares, exp_x, denom, c_out)) {
                for (int j = 0; j < J; j++) d_out[j] = x2[j];
                failed = 1;
                break;
            }
            iters++;
            evals++;
            if (terminated_one(J, x4, x3, evals, max_evals, atol, rtol)) {
                for (int j = 0; j < J; j++) d_out[j] = x4[j];
                break;
            }
            for (int j = 0; j < J; j++) x0[j] = x4[j];
        }
        converged_out[t] = (!failed && evals < max_evals) ? 1 : 0;
        iters_out[t] = iters;
        evals_out[t] = calls;
    }
}
