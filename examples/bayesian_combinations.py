"""Run two Bayesian model specifications on one synthetic panel.

Run with an installed copy of this package, e.g. python examples/bayesian_combinations.py.
The default short chains exercise the API. Increase the chain lengths for inference.
"""
import numpy as np
import pyblp


def make_data():
    rng = np.random.default_rng(815)
    periods, products_per_period, types = 10, 3, 5
    rows = periods * products_per_period
    instruments = rng.normal(size=(rows, 3))
    prices = np.exp(.8 + .20 * instruments[:, 0] + .10 * instruments[:, 1] + .08 * rng.normal(size=rows))
    x = rng.normal(size=rows)
    products = dict(
        market_ids=np.repeat(np.arange(periods), products_per_period),
        panel_ids=np.zeros(rows, int),
        periods=np.repeat(np.arange(periods), products_per_period),
        product_ids=np.tile(np.arange(products_per_period), periods),
        firm_ids=np.tile(np.arange(products_per_period), periods),
        x=x, prices=prices, shares=np.full(rows, .01), demand_instruments=instruments,
    )
    agents = dict(
        market_ids=np.repeat(np.arange(periods), types),
        nodes0=np.tile(np.linspace(-1., 1., types), periods),
        weights=np.full(periods * types, 1 / types),
        income=np.tile(np.linspace(4., 9., types), periods),
    )
    mean_utility = -1. + .4 * x - .8 * prices + rng.normal(0, .1, rows)
    return products, agents, mean_utility


def main():
    pyblp.options.digits = 3
    pyblp.options.verbose = False
    products, agents, mean_utility = make_data()
    beliefs = pyblp.BayesianBeliefs(
        regimes=((-1., .2, .5), (-.2, .5, .8)), prior=.4, belief_points=9, value_bounds=(-6., 3.)
    )
    forms = (pyblp.Formulation('1 + x + prices'), pyblp.Formulation('0 + x'))
    settings = dict(agent_data=agents, model='one-time', discount_factor=.65, beliefs=beliefs,
                    grid_points=17, quadrature_nodes=9)
    generating_model = pyblp.DynamicProblem(forms, products, **settings)
    products['shares'] = generating_model.compute_shares(mean_utility, sigma=[[.3]]).ravel()
    dynamic = pyblp.DynamicProblem(forms, products, **settings)
    outcomes = dynamic.compute_dynamics(mean_utility, sigma=[[.3]])[0]
    print('Posterior regime probability by period for the first consumer type')
    print(outcomes['belief_probabilities'][:, 0].round(3))
    full_dynamic = pyblp.BayesianBLP(dynamic, sigma=[[.3]], priors={0: pyblp.bayes.HalfNormal(1.)})
    print('Dynamic profile log likelihood at sigma = 0.3', float(full_dynamic.evaluate([.3])['log_likelihood'][0]))

    # Compare two posterior targets using the same data, sieve, priors and starting increments.
    sieve = pyblp.IncomeSieveProblem(pyblp.Formulation('1 + x'), products, agents, basis='bernstein', degree=3)
    start = [1.1, 1.5, 1.7]
    priors = {k: pyblp.bayes.HalfNormal(3.) for k in range(sieve.degree)}
    Z = sieve.products.ZD
    W = np.linalg.inv(Z.T @ Z / sieve.N)  # fixed, first-step instrument weighting for the example
    samplers = {
        'Full likelihood': pyblp.BayesianBLP(sieve, increments=start, priors=priors),
        'Quasi-Bayesian GMM': pyblp.QuasiBayes(sieve, increments=start, W=W, priors=priors),
    }
    for name, sampler in samplers.items():
        posterior = sampler.sample(draws=12, warmup=12, chains=2, seed=5, progress=False)
        fit = posterior.results_at(chain=0, draw=0)
        print(name, 'draws (chains, draws, parameters)', posterior.theta.shape,
              'first draw of sieve increments', fit.pi[0, 1:].round(3))


if __name__ == '__main__':
    main()
