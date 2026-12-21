"""Experimental sparse MPEC for the exact-holdings repurchase model.

Run the smoke benchmark with python -m pyblp.experiments.mpec --estimate.
Use --panels, --periods, --products, --types, --grid, and --nodes for larger
experiments. With --start bellman, solve the inner problem once at the initial
delta. With --reuse-inversion, seed GMM with the fixed-price MPEC solution.

The fixed-price benchmark solves the same equations as cold nested inversion.
With --estimate, both solvers also estimate one common mean price coefficient by
one-step demand GMM, holding the random coefficients fixed. This experiment uses
synthetic data and a two-characteristic flow specification. It does not change
DynamicProblem or use its numerical fallback to a hard cap on a failed Bellman solve.
"""

import argparse
from time import perf_counter

import casadi as ca
import numpy as np

import pyblp
from pyblp.markets.dynamic_panel import (CAP_TRANSITION, MIN_INNOVATION_SD, build_grids, fit_ar1,
                                         single_threaded_blas)


TRUE_BETA = np.array([0.01, 0.04, -3.0])
TRUE_SIGMA = np.array([0.015, 0.3])
FORMULATIONS = (
    pyblp.Formulation('1 + x + prices'), pyblp.Formulation('0 + x + prices'), pyblp.Formulation('1 + w')
)


def build_data(R, T, J, I, seed=0):
    """Build product and agent data with placeholder shares."""
    state = np.random.RandomState(seed)
    F = max(2, J // 4)
    x = (1 + 0.08 * np.arange(T))[:, None] + state.uniform(0, 1, size=(T, J))
    w = state.uniform(0, 1, size=(T, J))
    xi_national = 0.2 * state.normal(size=(T, J))
    prices = 0.6 + 0.4 * x + 0.3 * w + 0.1 * xi_national + 0.05 * state.normal(size=(T, J))
    sizes = np.exp(state.normal(8, 0.8, size=R))
    rows = {k: [] for k in ['market_ids', 'panel_ids', 'periods', 'market_sizes', 'pricing_ids', 'product_ids',
                            'firm_ids', 'x', 'w', 'prices', 'xi']}
    for r in range(R):
        local = 0.1 * state.normal(size=(T, J))
        for t in range(T):
            for j in range(J):
                rows['market_ids'].append(f'm{r:03d}-{t:02d}')
                rows['panel_ids'].append(r)
                rows['periods'].append(t)
                rows['market_sizes'].append(sizes[r] * 1.03**t)
                rows['pricing_ids'].append(t)
                rows['product_ids'].append(j)
                rows['firm_ids'].append(j % F)
                rows['x'].append(x[t, j])
                rows['w'].append(w[t, j])
                rows['prices'].append(prices[t, j])
                rows['xi'].append(0.01 * (xi_national[t, j] + local[t, j]))
    product_data = {k: np.array(v, np.object_ if k == 'market_ids' else None) for k, v in rows.items()}
    product_data['shares'] = np.full(product_data['x'].size, 1e-4)
    blp = pyblp.build_blp_instruments(pyblp.Formulation('0 + x'), product_data)
    product_data['demand_instruments'] = np.c_[blp, product_data['w'], product_data['w']**2]
    product_data['supply_instruments'] = np.c_[blp, product_data['x']**2]
    nodes = state.normal(size=(R, I, 2))
    agent_rows = {'market_ids': [], 'weights': [], 'nodes0': [], 'nodes1': []}
    for r in range(R):
        for t in range(T):
            for i in range(I):
                agent_rows['market_ids'].append(f'm{r:03d}-{t:02d}')
                agent_rows['weights'].append(1 / I)
                agent_rows['nodes0'].append(nodes[r, i, 0])
                agent_rows['nodes1'].append(nodes[r, i, 1])
    agent_data = {k: np.array(v, np.object_ if k == 'market_ids' else None) for k, v in agent_rows.items()}
    return product_data, agent_data

PRICE_START = 1.2 * TRUE_BETA[2]
SHARES_BOUNDS = (1e-300, float('inf'))


def as_vector(value):
    return np.asarray(value).ravel()


def logaddexp(left, right):
    maximum = ca.fmax(left, right)
    return maximum + ca.log1p(ca.exp(-ca.fabs(left - right)))


def grid_and_weights(path, settings):
    """Return the moving grid and quadrature weights for grid and observed states."""
    discount = settings.discount_factor
    nodes = settings.grid_points
    periods = path.size1()
    lagged, actual = path[:-1], path[1:]
    lag_mean = ca.sum1(lagged) / (periods - 1)
    actual_mean = ca.sum1(actual) / (periods - 1)
    centered_lagged = lagged - lag_mean
    variance_x = ca.sumsqr(centered_lagged)
    degenerate = variance_x <= 1e-14 * ca.fmax(1, ca.sumsqr(lagged))
    slope = ca.if_else(degenerate, 0, ca.dot(centered_lagged, actual - actual_mean) /
                       ca.if_else(degenerate, 1, variance_x))
    intercept = actual_mean - slope * lag_mean
    variance = ca.sumsqr(actual - intercept - slope * lagged) / max(periods - 3, 1)
    sd = ca.sqrt(ca.fmax(variance, MIN_INNOVATION_SD**2))
    low, high = ca.mmin(path), ca.mmax(path)
    image_a, image_b = intercept + slope * low, intercept + slope * high
    padding = settings.grid_sds * sd
    lower = ca.fmin(low, ca.fmin(image_a, image_b)) - padding
    upper = ca.fmax(high, ca.fmax(image_a, image_b)) + padding
    extension = settings.grid_extension * ca.fmax(high - low, sd)
    stationary = ca.fabs(slope) < 1
    center = intercept / ca.if_else(stationary, 1 - slope, 1)
    stationary_padding = padding / ca.sqrt(ca.if_else(stationary, 1 - slope**2, 1))
    lower = ca.fmin(lower, ca.if_else(stationary, ca.fmax(center - stationary_padding, low - extension),
                                   low - extension))
    upper = ca.fmax(upper, ca.if_else(stationary, ca.fmin(center + stationary_padding, high + extension),
                                   high + extension))
    step = (upper - lower) / (nodes - 1)
    grid_index = ca.DM(np.arange(nodes))
    grid = lower + step * grid_index
    states = ca.vertcat(grid, path)
    locations = (intercept + slope * states - lower) / step
    discounted_slope = discount * slope
    cap = (nodes - 1) * (1 + (1 - discounted_slope) /
                        ca.fmax(discounted_slope - 1 + CAP_TRANSITION, 1e-15))
    extrapolation = np.zeros(nodes)
    extrapolation[-2:] = (-1, 1)

    # Each row integrates a piecewise linear interpolant, with the same boundary
    # conventions as dynamic_panel.locate.
    integrated = 0
    for shock, weight in zip(settings.nodes, settings.node_weights):
        position = locations + (sd * float(shock)) / step
        position = ca.if_else(discounted_slope >= 1, ca.fmin(position, nodes - 1), position)
        position = ca.if_else((discounted_slope > 1 - CAP_TRANSITION) * (discounted_slope < 1),
                              ca.fmin(position, cap), position)
        position = ca.fmax(position, 0)
        inside = ca.fmin(position, nodes - 1)
        distance = ca.repmat(inside, 1, nodes) - ca.repmat(grid_index.T, nodes + periods, 1)
        weights = ca.fmax(1 - ca.fabs(distance), 0)
        weights += ca.fmax(position - (nodes - 1), 0) @ ca.DM(extrapolation).T
        integrated += float(weight) * weights
    return grid, integrated


def panel_constraints(panel, price, prices, start):
    """Create decision variables and residuals for one panel."""
    structure = panel.structure
    settings = panel.settings
    discount = settings.discount_factor
    flow_scale = 1 - discount
    periods, types = structure.T, panel.I
    products = prices.size
    grid_points = settings.grid_points
    delta0 = panel.initialize_delta().ravel()
    path0 = panel.initialize_inclusive_values(delta0)
    value_start = None
    if start == 'bellman':
        path0, converged, _, _ = panel.solve_inclusive_values(delta0, tol=1e-6)
        if not converged or panel._warm is None:
            raise RuntimeError(f'Initialization failed for panel {panel.panel_id}.')
        value_start = panel._warm[0]
    beliefs0 = fit_ar1(path0)
    low0, step0 = build_grids(path0, *beliefs0, settings)
    grid0 = low0[:, None] + step0[:, None] * np.arange(grid_points)
    mean_flow = ca.MX.sym('lifetime_mean_flows', products)
    variables = [mean_flow]
    starts = [(delta0 - PRICE_START * prices) / flow_scale]
    equations = []
    sales = [0] * periods
    ends = np.r_[structure.starts[1:], products]
    mu_flow = panel.mu - (panel.purchase - PRICE_START * prices[:, None])
    for i in range(types):
        path = ca.MX.sym(f'path_{i}', periods)
        value = ca.MX.sym(f'value_{i}', grid_points, products + 1)
        variables.extend([path, ca.vec(value)])
        flow = ca.vertcat(0, flow_scale * mean_flow + ca.DM(mu_flow[:, i]))
        utility = flow[1:] + price * ca.DM(prices) + ca.DM(panel.purchase[:, i] - PRICE_START * prices)
        flow0 = np.r_[0, delta0 + panel.mu[:, i] - panel.purchase[:, i]]
        value0 = (np.logaddexp(grid0[i, :, None], flow0 / flow_scale) if value_start is None
                  else value_start[i].T)
        starts.extend([path0[:, i], value0.ravel(order='F')])
        grid, weights = grid_and_weights(path, settings)
        expected = weights @ value
        keep = ca.repmat(flow.T, grid_points, 1) + discount * expected[:grid_points, :]
        equations.append(ca.vec(value - logaddexp(ca.repmat(grid, 1, products + 1), keep)))
        mass = ca.DM([structure.weights[i] * structure.entrants[0]])
        for t, (first, end) in enumerate(zip(structure.starts, ends)):
            row = grid_points + t
            choice = utility[first:end] + discount * expected[row, first + 1:end + 1].T
            inclusive = ca.logsumexp(choice)
            equations.append(path[t] - inclusive)
            keep = flow[:first + 1] + discount * expected[row, :first + 1].T
            log_total = logaddexp(inclusive, keep)
            buying = ca.dot(mass, ca.exp(inclusive - log_total))
            bought = ca.exp(choice - inclusive) * buying
            sales[t] += bought / structure.market_sizes[t]
            mass = ca.vertcat(mass * ca.exp(keep - log_total), bought)
            if t + 1 < periods:
                mass[0] += structure.weights[i] * structure.entrants[t + 1]
    equations.append(ca.log(ca.fmax(ca.vertcat(*sales), 1e-300)) - ca.DM(panel.log_shares))
    return ca.vertcat(*variables), ca.vertcat(*equations), np.concatenate(starts), flow_scale * mean_flow


def gmm_objective(problem, mean_flows):
    """Concentrate out the linear flow coefficients using one-step IV."""
    X = np.asarray(problem.products.X1[:, :2])
    Z = np.asarray(problem.products.ZD)
    N = problem.N
    weighting = np.linalg.inv(Z.T @ Z / N)
    ZX = Z.T @ X / N
    projection = np.linalg.solve(ZX.T @ weighting @ ZX, ZX.T @ weighting)
    moments = ca.DM(Z.T / N) @ mean_flows
    residual = moments - ca.DM(ZX @ projection) @ moments
    return N * ca.dot(residual, ca.DM(weighting) @ residual)


def solve_mpec(problem, sigma, prices, estimate, start, initial=None):
    clock = perf_counter()
    price = ca.MX.sym('mean_price')
    variables, equations, starts = [price], [], [np.array([PRICE_START])]
    flows = ca.MX.zeros(problem.N, 1)
    for panel in problem._build_panels(sigma, None, [np.nan, np.nan, PRICE_START]).values():
        rows = panel.structure.product_indices
        v, g, x0, f = panel_constraints(panel, price, prices[rows], start if initial is None else 'lifetime')
        variables.append(v)
        equations.append(g)
        starts.append(x0)
        flows[rows] = f
    g = ca.vertcat(*equations)
    x = ca.vertcat(*variables)
    f = gmm_objective(problem, flows) if estimate else ca.MX(0)
    solver = ca.nlpsol('repurchase', 'ipopt', {'x': x, 'g': g, 'f': f}, {
        'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'print_time': False, 'error_on_fail': False,
        'ipopt.max_iter': 150, 'ipopt.tol': 1e-9, 'ipopt.constr_viol_tol': 1e-10,
        'ipopt.acceptable_iter': 0, 'ipopt.hessian_approximation': 'limited-memory',
        'ipopt.bound_relax_factor': 0,
    })
    mean_utilities = ca.Function('mean_utilities', [x], [flows + price * ca.DM(prices)])
    setup = perf_counter() - clock
    bounds = np.full(x.size1(), np.inf)
    lower, upper = -bounds.copy(), bounds.copy()
    lower[0], upper[0] = (-4.5, -1.5) if estimate else (PRICE_START, PRICE_START)
    clock = perf_counter()
    result = solver(x0=np.concatenate(starts) if initial is None else initial, lbg=0, ubg=0, lbx=lower, ubx=upper)
    elapsed = perf_counter() - clock
    solution = as_vector(result['x'])
    maximum_residual = np.abs(as_vector(result['g'])).max()
    stats = solver.stats()
    print(f"MPEC {'GMM' if estimate else 'inversion'}: {setup:.3f}s setup, {elapsed:.3f}s solve, "
          f"{stats['iter_count']} iterations, {x.size1()} variables, "
          f"max constraint residual {maximum_residual:.2e}, {stats['return_status']}", flush=True)
    return as_vector(mean_utilities(solution)), solution, float(result['f']), stats['success']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in [('panels', 1), ('periods', 6), ('products', 2), ('types', 2), ('grid', 12), ('nodes', 5)]:
        parser.add_argument(f'--{name}', type=int, default=default)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--estimate', action='store_true')
    parser.add_argument('--reuse-inversion', action='store_true')
    parser.add_argument('--start', choices=['lifetime', 'bellman'], default='lifetime')
    args = parser.parse_args()
    pyblp.options.verbose = False
    pyblp.options.dynamic_threads = 1
    data, agents = build_data(args.panels, args.periods, args.products, args.types, args.seed)
    kwargs = dict(model='repurchase', share_inversion='nested', ar1_slope_bound=None, agent_data=agents, grid_points=args.grid, quadrature_nodes=args.nodes)
    # A very small assortment can give all-zero sums for the BLP instruments.
    instruments = data['demand_instruments']
    data['demand_instruments'] = instruments[:, np.any(instruments != 0, axis=0)]
    prices = data['prices']
    truth = TRUE_BETA[0] + data['x'] * TRUE_BETA[1] + prices * TRUE_BETA[2] + data['xi']
    sigma = np.diag(TRUE_SIGMA * 1.2)
    problem = pyblp.DynamicProblem(FORMULATIONS[:2], data, **kwargs)
    data['shares'] = problem.compute_shares(truth, np.diag(TRUE_SIGMA), beta=[np.nan, np.nan, TRUE_BETA[2]]).ravel()
    problem = pyblp.DynamicProblem(FORMULATIONS[:2], data, **kwargs)
    print(f"{args.panels} panels, {args.periods} periods, {args.products} products per period, "
          f"{args.types} types, grid {args.grid}, quadrature {args.nodes}", flush=True)
    clock = perf_counter()
    comparison = np.empty(problem.N)
    count = 0
    for panel_id, panel in problem._build_panels(sigma, None, [np.nan, np.nan, PRICE_START]).items():
        delta, _, stats, _, errors = panel.solve(None, pyblp.Iteration('squarem', {'atol': 1e-13}), SHARES_BOUNDS)
        if errors or not stats.converged:
            raise RuntimeError(f"Nested panel {panel_id} failed: {errors}")
        comparison[panel.structure.product_indices] = delta.ravel()
        count += stats.evaluations
    print(f"Nested inversion: {perf_counter() - clock:.3f}s, {count} share updates", flush=True)
    candidate, state, _, succeeded = solve_mpec(problem, sigma, prices, estimate=False, start=args.start)
    shares = problem.compute_shares(candidate, sigma, beta=[np.nan, np.nan, PRICE_START]).ravel()
    share_error = np.abs(np.log(shares / data['shares'])).max()
    delta_error = np.abs(candidate - comparison).max()
    print(f"Independent inversion check: max log-share error {share_error:.2e}, "
          f"max delta difference {delta_error:.2e}", flush=True)
    if not succeeded or share_error > 1e-7 or delta_error > 1e-7:
        raise RuntimeError("MPEC inversion failed verification.")
    if args.estimate:
        clock = perf_counter()
        results = problem.solve(
            sigma, beta=[np.nan, np.nan, PRICE_START], sigma_bounds=(sigma, sigma),
            beta_bounds=([np.nan, np.nan, -4.5], [np.nan, np.nan, -1.5]), method='1s',
            optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-7, 'ftol': 1e-13}),
            error_behavior='raise'
        )
        elapsed = perf_counter() - clock
        nested_price = float(results.beta[-1, 0])
        print(f"Nested GMM: {elapsed:.3f}s, {results.optimization_iterations} iterations, "
              f"price {nested_price:.9f}, objective {float(results.objective):.10g}", flush=True)
        candidate, estimate, objective, succeeded = solve_mpec(
            problem, sigma, prices, estimate=True, start=args.start, initial=state if args.reuse_inversion else None
        )
        shares = problem.compute_shares(candidate, sigma, beta=[np.nan, np.nan, estimate[0]]).ravel()
        share_error = np.abs(np.log(shares / data['shares'])).max()
        print(f"MPEC GMM check: price {estimate[0]:.9f}, objective {objective:.10g}, "
              f"independent log-share error {share_error:.2e}", flush=True)
        if (not succeeded or not results.converged or abs(estimate[0] - nested_price) > 1e-4
                or abs(objective - float(results.objective)) > 1e-8 or share_error > 1e-7):
            raise RuntimeError("MPEC estimation failed verification.")


if __name__ == '__main__':
    with single_threaded_blas():
        main()
