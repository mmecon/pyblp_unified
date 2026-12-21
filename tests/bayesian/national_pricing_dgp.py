"""Synthetic data in which demand is local (municipality-year markets) but firms set national prices (one price per
product and year). This mimics, e.g., car demand estimated at the municipality level with national list prices.

DGP
---
- Years y = 1..Y are pricing groups. Each year has M municipalities, so markets are municipality-years.
- J car models per year, owned by F firms. A model is available in a municipality with probability `availability`.
- Utility of consumer i in municipality m for model j in year y:
      u_ijm = b0 + bx * x_jy + (bp + pi / income_i) * p_jy + sx * nu_i * x_jy + xi_jm + eps_ijm
  in which income is drawn from a municipality-specific log-normal distribution (so price sensitivity, and hence
  optimal local markups, differ across municipalities) and xi_jm = xi_jy + e_jm, with xi_jy correlated with omega_jy.
- Marginal costs are national: c_jy = g0 + gx * x_jy + gw * w_jy + omega_jy.
- Firms choose national prices p_jy to maximize sum_m M_m sum_{k in f} (p_ky - c_ky) s_kmy(p).
"""



import numpy as np
import pyblp


TRUE = {
    'beta': [-2.0, 1.5, -1.0],      # constant, x, prices
    'sigma': [[1.0, 0.0], [0.0, 0.0]],  # random coefficient on x (prices column has no sigma)
    'pi': [[0.0], [-2.0]],          # prices x (1 / income): poorer consumers are more price sensitive
    'gamma': [1.0, 0.5, 1.0],       # constant, x, w
}

PRODUCT_FORMULATIONS = (
    pyblp.Formulation('1 + x + prices'),
    pyblp.Formulation('0 + x + prices'),
    pyblp.Formulation('1 + x + w'),
)
AGENT_FORMULATION = pyblp.Formulation('0 + inv_income')


def build_data(Y=8, M=25, J=12, F=4, I=60, availability=0.9, seed=0):
    """Build product and agent data, except for prices and shares, which are equilibrium outcomes."""
    state = np.random.RandomState(seed)

    # product-year characteristics and structural errors shared by all municipalities in a year
    x = state.uniform(0, 2, size=(Y, J))
    w = state.uniform(0, 1, size=(Y, J))
    common = state.multivariate_normal([0, 0], [[0.3**2, 0.5 * 0.3 * 0.2], [0.5 * 0.3 * 0.2, 0.2**2]], size=(Y, J))
    xi_common, omega = common[..., 0], common[..., 1]

    # municipality characteristics (constant over years): size and income distribution
    population = np.exp(state.normal(9, 1, size=M))
    mean_log_income = state.normal(0, 0.35, size=M)

    rows = []
    for y in range(Y):
        for m in range(M):
            available = np.flatnonzero(state.uniform(size=J) < availability)
            if available.size < 3:
                available = np.arange(J)
            for j in available:
                rows.append({
                    'market_ids': f'y{y}_m{m:02d}',
                    'pricing_ids': f'y{y}',
                    'year': y,
                    'municipality': m,
                    'product_ids': j,
                    'firm_ids': j % F,
                    'market_sizes': population[m],
                    'x': x[y, j],
                    'w': w[y, j],
                    'xi': xi_common[y, j] + state.normal(0, 0.2),
                    'omega': omega[y, j],
                })
    product_data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    product_data['market_ids'] = product_data['market_ids'].astype(object)
    product_data['pricing_ids'] = product_data['pricing_ids'].astype(object)
    product_data['clustering_ids'] = np.array(
        [f"y{y}_j{j}" for y, j in zip(product_data['year'], product_data['product_ids'])], dtype=object
    )

    # agents: equally weighted Monte Carlo draws, municipality-specific incomes
    market_ids = np.unique(product_data['market_ids'])
    agent_rows = []
    for t in market_ids:
        m = int(t.split('_m')[1])
        nodes = state.normal(size=(I, 2))
        income = np.exp(mean_log_income[m] + 0.3 * state.normal(size=I))
        for i in range(I):
            agent_rows.append((t, 1 / I, nodes[i, 0], nodes[i, 1], income[i]))
    agent_data = {
        'market_ids': np.array([r[0] for r in agent_rows], dtype=object),
        'weights': np.array([r[1] for r in agent_rows]),
        'nodes0': np.array([r[2] for r in agent_rows]),
        'nodes1': np.array([r[3] for r in agent_rows]),
        'income': np.array([r[4] for r in agent_rows]),
    }
    agent_data['inv_income'] = 1 / agent_data['income']
    return product_data, agent_data


def simulate(seed=0, **kwargs):
    """Solve for national equilibrium prices with the modified pyBLP Simulation."""
    product_data, agent_data = build_data(seed=seed, **kwargs)
    simulation = pyblp.Simulation(
        PRODUCT_FORMULATIONS,
        {k: v for k, v in product_data.items() if k not in {'xi', 'omega'}},
        beta=TRUE['beta'],
        sigma=TRUE['sigma'],
        pi=TRUE['pi'],
        gamma=TRUE['gamma'],
        agent_formulation=AGENT_FORMULATION,
        agent_data=agent_data,
        xi=product_data['xi'],
        omega=product_data['omega'],
    )
    results = simulation.replace_endogenous()
    return simulation, results, product_data, agent_data


def add_instruments(product_data, agent_data):
    """Construct excluded instruments.

    Demand: BLP sums of rival and own-firm x within markets, the cost shifter w, the number of products in the market,
    and the cost shifter interacted with the municipality's mean income (which helps identify the price-income
    interaction). Supply: BLP sums of x and the municipality's mean income (demand shifters).
    """
    data = {k: np.asarray(v)[:, 0] if np.ndim(v) == 2 and np.shape(v)[1] == 1 else v for k, v in product_data.items()}
    blp = pyblp.build_blp_instruments(pyblp.Formulation('0 + x'), data)
    market_ids = data['market_ids']
    unique, codes = np.unique(market_ids, return_inverse=True)
    counts = np.bincount(codes)
    J_t = counts[codes]
    mean_income = {}
    for t in unique:
        mean_income[t] = agent_data['income'][agent_data['market_ids'] == t].mean()
    income_t = np.array([mean_income[t] for t in market_ids])
    data['demand_instruments'] = np.c_[blp, data['w'], J_t, data['w'] * income_t, data['x'] * income_t]
    data['supply_instruments'] = np.c_[blp, income_t, J_t]
    return data
