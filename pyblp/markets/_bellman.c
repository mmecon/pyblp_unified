/*
Compiled kernel for the Bellman equations of holdings in DynamicProblem with repeat purchases (see
solve_holdings_bellman in dynamic_panel.py, which this replaces when it can be compiled; _native.py compiles and loads
it). Only the C standard library is used.

For each type c and holding h (a flow utility f on the grid of type c, or the flow utility of a product), it solves

    V = log(exp(g) + exp(f + beta P V))

on the type's S grid points g with the type's S x S transition matrix P, with Newton's method. The NumPy version solves
all holdings in batches and stops when the largest residual or Newton step of the batch is small. Here, each holding is
solved separately, so it stops on its own residuals and steps (see ROUNDING_RESIDUAL and CHORD_EXIT), and all work for
a holding stays in the cache.

A Newton step solves (I - beta K P) step = V - T(V), where K is the diagonal matrix of probabilities of keeping the
product. Its LU factorization is reused for later steps (a chord step) while each step is at most refactor_ratio times
the one before, which they are near the solution, where K barely changes: a chord step costs a matrix-vector product
instead of a factorization. With refactor_ratio = 0, the Jacobian is factorized at every step, as in Newton's method.

Derivatives with respect to f solve (I - beta K P) dV = K 1, with K at the last evaluation, as in the NumPy version.
If the factorization is of an earlier K, the solution is refined with it until the residual is at rounding level.
*/

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Each holding stops on its own tests, which are stricter than those of the NumPy version, where the largest residual or
   step of a batch decides: most holdings then end with a Newton step far below the tolerance, so their values are
   accurate to about machine precision, which finite differences of inclusive values need. Here, a holding stops
   without a step only once its residual is at rounding level, and after a chord step (whose error is a fraction of the
   step, not its square) only once the step is CHORD_EXIT times the tolerance. */
#define ROUNDING_RESIDUAL 8.0
#define CHORD_EXIT 1e-3

/* log(exp(x) + exp(y)) as in NumPy's logaddexp */
static double logaddexp(double x, double y) {
    if (x == y) {
        return x + M_LN2;
    }
    double difference = x - y;
    if (difference > 0) {
        return x + log1p(exp(-difference));
    }
    if (difference <= 0) {
        return y + log1p(exp(difference));
    }
    return difference;
}

/* largest of a running maximum and an absolute value, propagating NaN */
static double update_maximum(double maximum, double value) {
    double absolute = fabs(value);
    return (absolute <= maximum) ? maximum : absolute;
}

/* product = M x for the n x n matrix whose transpose MT is row-major (so the inner loop runs over contiguous memory) */
static void multiply_transposed(const double *MT, const double *x, double *product, int64_t n) {
    for (int64_t a = 0; a < n; a++) {
        product[a] = 0;
    }
    for (int64_t b = 0; b < n; b++) {
        const double *row = MT + b * n;
        double value = x[b];
        for (int64_t a = 0; a < n; a++) {
            product[a] += row[a] * value;
        }
    }
}

/* J = I - beta diag(keep) P, with P and J row-major */
static void build_jacobian(double *J, const double *P, const double *keep, double beta, int64_t n) {
    for (int64_t a = 0; a < n; a++) {
        const double *row = P + a * n;
        double *out = J + a * n;
        double factor = beta * keep[a];
        for (int64_t b = 0; b < n; b++) {
            out[b] = -(factor * row[b]);
        }
        out[a] += 1;
    }
}

/* LU factorization with partial pivoting of the row-major n x n matrix A in place; returns 0 unless a pivot is zero or
   not finite */
static int factorize(double *A, int64_t *pivots, int64_t n) {
    for (int64_t k = 0; k < n; k++) {
        int64_t pivot = k;
        double largest = fabs(A[k * n + k]);
        for (int64_t i = k + 1; i < n; i++) {
            double value = fabs(A[i * n + k]);
            if (value > largest) {
                largest = value;
                pivot = i;
            }
        }
        pivots[k] = pivot;
        if (!(largest > 0) || !isfinite(largest)) {
            return -1;
        }
        if (pivot != k) {
            double *first = A + k * n, *second = A + pivot * n;
            for (int64_t j = 0; j < n; j++) {
                double swap = first[j];
                first[j] = second[j];
                second[j] = swap;
            }
        }
        const double *row_k = A + k * n;
        double inverse = 1 / row_k[k];
        for (int64_t i = k + 1; i < n; i++) {
            double *row_i = A + i * n;
            double multiplier = row_i[k] * inverse;
            row_i[k] = multiplier;
            if (multiplier != 0) {
                for (int64_t j = k + 1; j < n; j++) {
                    row_i[j] -= multiplier * row_k[j];
                }
            }
        }
    }
    return 0;
}

/* solve A x = b in place given the factorization of factorize */
static void substitute(const double *A, const int64_t *pivots, double *b, int64_t n) {
    for (int64_t k = 0; k < n; k++) {
        int64_t pivot = pivots[k];
        if (pivot != k) {
            double swap = b[k];
            b[k] = b[pivot];
            b[pivot] = swap;
        }
    }
    for (int64_t i = 1; i < n; i++) {
        const double *row = A + i * n;
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int64_t j = 0;
        for (; j + 4 <= i; j += 4) {
            s0 += row[j] * b[j];
            s1 += row[j + 1] * b[j + 1];
            s2 += row[j + 2] * b[j + 2];
            s3 += row[j + 3] * b[j + 3];
        }
        for (; j < i; j++) {
            s0 += row[j] * b[j];
        }
        b[i] -= (s0 + s1) + (s2 + s3);
    }
    for (int64_t i = n - 1; i >= 0; i--) {
        const double *row = A + i * n;
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        int64_t j = i + 1;
        for (; j + 4 <= n; j += 4) {
            s0 += row[j] * b[j];
            s1 += row[j + 1] * b[j + 1];
            s2 += row[j + 2] * b[j + 2];
            s3 += row[j + 3] * b[j + 3];
        }
        for (; j < n; j++) {
            s0 += row[j] * b[j];
        }
        b[i] = (b[i] - ((s0 + s1) + (s2 + s3))) / row[i];
    }
}

typedef struct {
    double *PT, *J, *updated, *residual, *keep, *product, *correction;
    int64_t *pivots;
} Workspace;

/* Solve (I - beta K P) d = keep for the derivatives d, given the factorization in J, which is of the current K if
   fresh. Returns 0 on success. */
static int solve_slopes(
        int64_t S, const double *P, Workspace *w, int fresh, double beta, double *d) {
    memcpy(d, w->keep, S * sizeof(double));
    substitute(w->J, w->pivots, d, S);
    if (fresh) {
        return 0;
    }
    for (int refinement = 0; refinement < 30; refinement++) {
        multiply_transposed(w->PT, d, w->product, S);
        double largest_residual = 0, largest = 1;
        for (int64_t a = 0; a < S; a++) {
            w->correction[a] = w->keep[a] - (d[a] - beta * w->keep[a] * w->product[a]);
            largest_residual = update_maximum(largest_residual, w->correction[a]);
            largest = update_maximum(largest, d[a]);
        }
        if (largest_residual <= 1e-15 * largest) {
            return 0;
        }
        if (!isfinite(largest_residual)) {
            break;
        }
        substitute(w->J, w->pivots, w->correction, S);
        for (int64_t a = 0; a < S; a++) {
            d[a] += w->correction[a];
        }
    }

    /* the factorization is of a K too far from the current one, so factorize again */
    build_jacobian(w->J, P, w->keep, beta, S);
    if (factorize(w->J, w->pivots, S) != 0) {
        return -1;
    }
    memcpy(d, w->keep, S * sizeof(double));
    substitute(w->J, w->pivots, d, S);
    return 0;
}

/* Solve the Bellman equation of one holding, updating V in place (and setting d if it is not NULL). Returns the number
   of iterations and sets converged. */
static int64_t solve_holding(
        int64_t S, const double *g, double f, const double *shift, const double *P, double *V, double *d, double beta,
        double tol, int64_t max_iterations, double refactor_ratio, Workspace *w, int *converged) {
    int factorized = 0, refactor = 1;
    double last_step = INFINITY;
    *converged = 0;
    for (int64_t iteration = 1; iteration <= max_iterations; iteration++) {
        /* evaluate the Bellman operator */
        multiply_transposed(w->PT, V, w->product, S);
        double largest_updated = 0, largest_residual = 0;
        for (int64_t a = 0; a < S; a++) {
            double continuation = f + (shift != NULL ? shift[a] : 0.0) + beta * w->product[a];
            double updated = logaddexp(g[a], continuation);
            w->updated[a] = updated;
            w->residual[a] = V[a] - updated;
            w->keep[a] = exp(continuation - updated);
            largest_updated = update_maximum(largest_updated, updated);
            largest_residual = update_maximum(largest_residual, w->residual[a]);
        }
        double magnitude = (largest_updated > 1) ? largest_updated : 1;
        double scale = tol * magnitude;
        if (isnan(largest_updated)) {
            scale = NAN;
        }
        if (largest_residual < (1 - beta) * scale && largest_residual <= ROUNDING_RESIDUAL * DBL_EPSILON * magnitude) {
            memcpy(V, w->updated, S * sizeof(double));
            if (d != NULL) {
                /* without an earlier step, there is no factorization of this holding's matrix yet */
                int fresh = !factorized;
                if (fresh) {
                    build_jacobian(w->J, P, w->keep, beta, S);
                    if (factorize(w->J, w->pivots, S) != 0) {
                        return iteration;
                    }
                }
                if (solve_slopes(S, P, w, fresh, beta, d) != 0) {
                    return iteration;
                }
            }
            *converged = 1;
            return iteration;
        }

        /* take a Newton step, or a chord step with the last factorization */
        int fresh = 0;
        if (!factorized || refactor) {
            build_jacobian(w->J, P, w->keep, beta, S);
            if (factorize(w->J, w->pivots, S) != 0) {
                return iteration;
            }
            factorized = 1;
            fresh = 1;
        }
        memcpy(w->correction, w->residual, S * sizeof(double));
        substitute(w->J, w->pivots, w->correction, S);
        double largest_step = 0;
        for (int64_t a = 0; a < S; a++) {
            V[a] -= w->correction[a];
            largest_step = update_maximum(largest_step, w->correction[a]);
        }
        if (largest_step < (fresh ? 1 : CHORD_EXIT) * scale) {
            if (d != NULL && solve_slopes(S, P, w, fresh, beta, d) != 0) {
                return iteration;
            }
            *converged = 1;
            return iteration;
        }
        refactor = !(largest_step <= refactor_ratio * last_step);
        last_step = largest_step;
    }
    return max_iterations;
}

/*
Solve the Bellman equations of the C x H holdings, where grid is C x S, flows is C x H, transitions is C x S x S, and
values (on input, the starting values) and slopes (if not NULL) are C x H x S, all row-major. Sets iterations to the
largest number of iterations of a holding and returns the number of holdings that did not converge, whose values and
slopes are not finite.
*/
int64_t solve_holdings(
        int64_t C, int64_t H, int64_t S, const double *grid, const double *flows, const double *shift,
        const double *transitions, double *values, double *slopes, double beta, double tol, int64_t max_iterations,
        double refactor_ratio, int64_t *iterations) {
    Workspace w;
    double *memory = malloc((2 * S * S + 5 * S) * sizeof(double));
    w.pivots = malloc(S * sizeof(int64_t));
    if (memory == NULL || w.pivots == NULL) {
        free(memory);
        free(w.pivots);
        *iterations = 0;
        return -1;
    }
    w.PT = memory;
    w.J = w.PT + S * S;
    w.updated = w.J + S * S;
    w.residual = w.updated + S;
    w.keep = w.residual + S;
    w.product = w.keep + S;
    w.correction = w.product + S;

    int64_t failures = 0, most = 0;
    for (int64_t c = 0; c < C; c++) {
        const double *P = transitions + c * S * S;
        const double *sh_c = (shift != NULL) ? shift + c * S : NULL;
        for (int64_t a = 0; a < S; a++) {
            for (int64_t b = 0; b < S; b++) {
                w.PT[b * S + a] = P[a * S + b];
            }
        }
        for (int64_t h = 0; h < H; h++) {
            double *V = values + (c * H + h) * S;
            double *d = (slopes != NULL) ? slopes + (c * H + h) * S : NULL;
            int converged;
            int64_t used = solve_holding(
                S, grid + c * S, flows[c * H + h], sh_c, P, V, d, beta, tol, max_iterations, refactor_ratio, &w,
                &converged
            );
            if (used > most) {
                most = used;
            }
            if (!converged) {
                failures++;
                for (int64_t a = 0; a < S; a++) {
                    V[a] = NAN;
                    if (d != NULL) {
                        d[a] = NAN;
                    }
                }
            }
        }
    }
    free(memory);
    free(w.pivots);
    *iterations = most;
    return failures;
}

/* log(sum(exp(values))) of n values (-inf if all are -inf, and NaN if any is NaN) */
static double log_sum_exp(const double *values, int64_t n) {
    double maximum = -INFINITY;
    for (int64_t k = 0; k < n; k++) {
        if (values[k] > maximum) {
            maximum = values[k];
        }
    }
    if (!isfinite(maximum)) {
        return maximum;
    }
    double total = 0;
    for (int64_t k = 0; k < n; k++) {
        total += exp(values[k] - maximum);
    }
    return maximum + log(total);
}

/*
Recover mean utilities from observed sales given the paths of inclusive values and the expected values of holdings, as
in JointMap.recover_delta in dynamic_joint.py (the joint mapping of mean utilities, inclusive values, and value
functions), which this replaces when it can be compiled. There are T periods, I types, N products, and H = N + 1
holdings (no product, then the products in the order of the panel), and the products of period t are starts[t] to
starts[t + 1] - 1 (or N - 1 in the last period).

Inputs, all row-major: path (T x I) are the inclusive values that consumers use to form expectations, expected (T x I x
H) are the expected values of holdings, mu and purchase (N x I) are the type-specific parts of mean utilities and their
purchase-only parts, weights (I) are the weights of types, entrants (T) are the masses of consumers that enter in each
period, and log_sales (N) are the logarithms of observed sales. Outputs: delta (N) are the mean utilities, flows (I x H)
are the flow utilities of holdings (zero for no product), and implied (T x I) are the inclusive values implied by the
choice values. Returns 0, or -1 if the workspace could not be allocated.
*/
int64_t recover_delta(
        int64_t T, int64_t I, int64_t N, double beta, double exit_hazard, int64_t burn_in_periods,
        const double *flow_pre_in, const int64_t *starts, const double *path,
        const double *expected, const double *mu, const double *purchase, const double *weights,
        const double *entrants, const double *log_sales, double *delta, double *flows, double *implied) {
    const int64_t has_burn = (burn_in_periods > 0) ? 1 : 0;
    const int64_t H = N + 1 + has_burn;
    const int64_t pre_h = N + 1;
    const double keep_prob = 1.0 - exit_hazard;
    double *memory = malloc((2 * I * H + 3 * I + N * I + H) * sizeof(double));
    if (memory == NULL) {
        return -1;
    }
    double *mass = memory;
    double *held_scores = mass + I * H;
    double *exposure = held_scores + H;
    double *buying = exposure + I;
    double *type_scores = buying + I;
    double *choice = type_scores + I;
    double *product_scores = choice + N * I;

    for (int64_t k = 0; k < I * H; k++) {
        flows[k] = 0;
        mass[k] = 0;
    }
    for (int64_t i = 0; i < I; i++) {
        if (has_burn) {
            const double f_pre = flow_pre_in[i];
            flows[i * H + pre_h] = f_pre;
            const double ev0 = expected[i * H];
            const double ev_pre = (exit_hazard == 0.0)
                ? expected[i * H + pre_h]
                : (keep_prob * expected[i * H + pre_h] + exit_hazard * ev0);
            double d0 = beta * ev0 - path[i];
            if (d0 > 700.0) d0 = 700.0;
            if (d0 < -700.0) d0 = -700.0;
            double dp = f_pre + beta * ev_pre - path[i];
            if (dp > 700.0) dp = 700.0;
            if (dp < -700.0) dp = -700.0;
            const double p0 = 1.0 / (1.0 + exp(d0));
            const double pu = 1.0 / (1.0 + exp(dp));
            double m_out = 1.0, m_car = 0.0;
            for (int64_t b = 0; b < burn_in_periods; b++) {
                const double b_tot = m_out * p0 + m_car * pu;
                const double surv = m_car * (1.0 - pu);
                const double pre_exit_car = b_tot + surv;
                m_out = m_out * (1.0 - p0) + exit_hazard * pre_exit_car;
                m_car = keep_prob * pre_exit_car;
            }
            mass[i * H] = weights[i] * entrants[0] * m_out;
            mass[i * H + pre_h] = weights[i] * entrants[0] * m_car;
        } else {
            mass[i * H] = weights[i] * entrants[0];
        }
    }
    for (int64_t t = 0; t < T; t++) {
        const int64_t first = starts[t];
        const int64_t end = (t + 1 < T) ? starts[t + 1] : N;

        /* holders of no product, products sold earlier, and (if burn-in) pre-sample stock */
        for (int64_t i = 0; i < I; i++) {
            const int64_t base = i * H;
            const int64_t state = t * I + i;
            const double inclusive = path[state];
            const double ev0 = expected[state * H];
            for (int64_t h = 0; h <= first; h++) {
                const double exp_h = (h == 0 || exit_hazard == 0.0)
                    ? expected[state * H + h]
                    : (keep_prob * expected[state * H + h] + exit_hazard * ev0);
                const double keep = flows[base + h] + beta * exp_h;
                const double denominator = logaddexp(inclusive, keep);
                const double m_val = mass[base + h];
                held_scores[h] = (m_val > 1e-300 ? log(m_val) : log(1e-300)) - denominator;
                mass[base + h] *= exp(keep - denominator);
            }
            int64_t n_held = first + 1;
            if (has_burn) {
                const double exp_pre = (exit_hazard == 0.0)
                    ? expected[state * H + pre_h]
                    : (keep_prob * expected[state * H + pre_h] + exit_hazard * ev0);
                const double keep_pre = flows[base + pre_h] + beta * exp_pre;
                const double denom_pre = logaddexp(inclusive, keep_pre);
                const double m_pre = mass[base + pre_h];
                held_scores[n_held] = (m_pre > 1e-300 ? log(m_pre) : log(1e-300)) - denom_pre;
                mass[base + pre_h] *= exp(keep_pre - denom_pre);
                n_held++;
            }
            exposure[i] = log_sum_exp(held_scores, n_held);
            buying[i] = exp(inclusive + exposure[i]);
        }

        /* mean utilities equate predicted and observed sales of each product */
        for (int64_t j = first; j < end; j++) {
            for (int64_t i = 0; i < I; i++) {
                const int64_t index = j * I + i;
                const int64_t state = t * I + i;
                const double exp_new = (exit_hazard == 0.0)
                    ? expected[state * H + j + 1]
                    : (keep_prob * expected[state * H + j + 1] + exit_hazard * expected[state * H]);
                choice[index] = mu[index] + beta * exp_new;
                type_scores[i] = choice[index] + exposure[i];
            }
            const double mean = log_sales[j] - log_sum_exp(type_scores, I);
            delta[j] = mean;
            for (int64_t i = 0; i < I; i++) {
                const int64_t index = j * I + i;
                choice[index] += mean;
                flows[i * H + j + 1] = mean + mu[index] - purchase[index];
            }
        }
        /* at t = 0 with burn-in, update implied pre-2012 representative flow = mean(flows_0) after t = 0 step */
        if (has_burn && t == 0) {
            const double inv_j0 = 1.0 / (double)(end - first);
            for (int64_t i = 0; i < I; i++) {
                double s_f = 0.0;
                for (int64_t j = first; j < end; j++) {
                    s_f += flows[i * H + j + 1];
                }
                flows[i * H + pre_h] = s_f * inv_j0;
            }
        }

        /* buyers are allocated to products by the inclusive values implied by choice values */
        for (int64_t i = 0; i < I; i++) {
            for (int64_t j = first; j < end; j++) {
                product_scores[j - first] = choice[j * I + i];
            }
            const double next_value = log_sum_exp(product_scores, end - first);
            implied[t * I + i] = next_value;
            for (int64_t j = first; j < end; j++) {
                mass[i * H + j + 1] = exp(choice[j * I + i] - next_value) * buying[i];
            }
            if (exit_hazard > 0.0) {
                double exited = 0.0;
                const int64_t base = i * H;
                for (int64_t h = 1; h <= end; h++) {
                    exited += exit_hazard * mass[base + h];
                    mass[base + h] *= keep_prob;
                }
                if (has_burn) {
                    exited += exit_hazard * mass[base + pre_h];
                    mass[base + pre_h] *= keep_prob;
                }
                mass[base] += exited;
            }
            if (t + 1 < T) {
                mass[i * H] += weights[i] * entrants[t + 1];
            }
        }
    }
    free(memory);
    return 0;
}

/* Solve (I - beta diag(keep_h) P) X_h = B_h for each of H holdings with one factorization per holding, as in the
   factored derivatives of dynamic_factored.py. keep is H x S and rhs is H x S x R, both row-major, and rhs is
   overwritten with the solutions. Returns 0, -1 if the workspace could not be allocated, or 1 + the first holding whose
   matrix could not be factorized. */
int64_t solve_directions(int64_t H, int64_t S, int64_t R, double beta, const double *P, const double *keep,
                         double *rhs) {
    double *J = malloc((size_t)(S * S + S) * sizeof(double));
    int64_t *pivots = malloc((size_t)S * sizeof(int64_t));
    if (J == NULL || pivots == NULL) {
        free(J);
        free(pivots);
        return -1;
    }
    double *column = J + S * S;
    int64_t status = 0;
    for (int64_t h = 0; h < H && status == 0; h++) {
        build_jacobian(J, P, keep + h * S, beta, S);
        if (factorize(J, pivots, S) != 0) {
            status = 1 + h;
            break;
        }
        double *holding = rhs + h * S * R;
        for (int64_t k = 0; k < R; k++) {
            for (int64_t s = 0; s < S; s++) {
                column[s] = holding[s * R + k];
            }
            substitute(J, pivots, column, S);
            for (int64_t s = 0; s < S; s++) {
                holding[s * R + k] = column[s];
            }
        }
    }
    free(J);
    free(pivots);
    return status;
}
