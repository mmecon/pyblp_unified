"""Recover a single set of firm prices from Box–Cox quantity demand in five local markets."""
import numpy as np
import pyblp


def main():
    pyblp.options.verbose = False
    local, goods = 5, 3
    x = np.random.default_rng(73).normal(size=(local, goods))
    prices = np.array([3., 1.8, 2.4])
    budgets = np.broadcast_to(np.linspace(3., 4., local)[:, None], x.shape)
    # Lambda = 1/2 gives a square-root price transformation and quantities proportional to sqrt(budget/price).
    utilities = -.4 + .25*x - 1.7*2*(np.sqrt(prices)-1)
    choices = np.exp(utilities) / (1 + np.exp(utilities).sum(axis=1, keepdims=True))
    quantities = choices * np.sqrt(budgets/prices)
    sizes = np.arange(1, local+1)
    products = dict(
        market_ids=np.repeat(np.arange(local), goods), pricing_ids=np.zeros(quantities.size),
        market_sizes=np.repeat(sizes, goods), product_ids=np.tile(np.arange(goods), local),
        firm_ids=np.tile([0, 0, 1], local), prices=np.tile(prices, local), x=x.ravel(),
        shares=quantities.ravel(), demand_instruments=np.tile(np.log(prices), local),
    )
    model = pyblp.BoxCoxProblem(pyblp.Formulation('1 + x + prices'), products, budgets.ravel())
    fit = model.solve(lambda_=.5, method='1s')
    costs = fit.compute_costs().reshape(local, goods)
    np.testing.assert_allclose(costs, np.tile(costs[0], (local, 1)), atol=1e-11, rtol=0)
    recovered = fit.compute_prices(market_id=1).ravel()
    np.testing.assert_allclose(recovered, prices, atol=1e-9, rtol=0)

    def profits(p):
        q = fit.compute_shares(prices=np.tile(p, local)).reshape(local, goods)
        return np.sum(sizes[:, None]*q[:, :2]*(p-costs[0])[None, :2])

    # The first firm owns goods 0 and 1. Verify stationarity of its total profit in both prices.
    for step in np.eye(goods)[:2]*1e-5:
        derivative = (profits(prices+step) - profits(prices-step)) / 2e-5
        np.testing.assert_allclose(derivative, 0., atol=1e-7)
    curvature = fit.compute_demand_curvature(market_id=1)
    if not np.isfinite(curvature).all():
        raise ValueError('Nonfinite curvature.')
    print('Common prices', recovered.round(5))
    print('Common marginal costs', costs[0].round(5))
    print('Demand curvature in local market 1', curvature.ravel().round(5))


if __name__ == '__main__':
    main()
