"""Numerical and specification checks for the Petrin adjoint."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import pyblp
from pyblp import petrin


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(pyblp.options, 'verbose', False)
    path = Path(__file__).resolve().parents[2] / 'benchmarks' / 'petrin.py'
    spec = importlib.util.spec_from_file_location('petrin_benchmark', path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver.build()


def test_joint_gradient_and_inference(model, monkeypatch):
    problem, moments, sigma, pi = model
    W = np.eye(problem.MD + problem.MS + 10)
    # Include demand/supply and both macro/survey cross-blocks in the chain rule.
    W += np.outer(np.linspace(-.08, .08, len(W)), np.linspace(-.08, .08, len(W)))
    actual = []
    calls = []
    original = petrin.Adjoint.gradient

    def counted(self, *args):
        calls.append(len(self.states))
        return original(self, *args)

    def evaluate(initial, bounds, objective, callback):
        for point in (initial, initial * 1.01):
            q, g, progress = objective(point)
            actual.append((q, g, progress.micro, progress.delta, progress.tilde_costs))
        return initial, True

    monkeypatch.setattr(petrin.Adjoint, 'gradient', counted)
    results = []
    for adjoint in (False, True):
        results.append(problem.solve(
            sigma=sigma, pi=pi, method='1s', initial_update=False, micro_moments=moments, W=W,
            optimization=pyblp.Optimization(evaluate), check_optimality='gradient', petrin_adjoint=adjoint,
            iteration=pyblp.Iteration('squarem', {'atol': 1e-13}), W_type='clustered', se_type='clustered',
        ))
    assert calls == [problem.T, problem.T]
    for fwd, adj in zip(actual[:2], actual[2:]):
        np.testing.assert_allclose(fwd[0], adj[0], rtol=1e-11, atol=1e-8)
        np.testing.assert_allclose(fwd[1], adj[1], rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(fwd[2], adj[2], rtol=0, atol=1e-11)
        np.testing.assert_array_equal(fwd[3], adj[3])
        np.testing.assert_array_equal(fwd[4], adj[4])
    for key in ('parameters', 'moments_jacobian', 'micro_by_theta_jacobian', 'omega_by_theta_jacobian',
                'xi_by_theta_jacobian', 'parameter_covariances', 'updated_W', 'gradient', 'objective'):
        np.testing.assert_array_equal(getattr(results[0], key), getattr(results[1], key))


def test_rejects_nonmatching_surveys(model):
    p, moments, sigma, pi = model
    kwargs = dict(sigma=sigma, pi=pi, petrin_adjoint=True, optimization=pyblp.Optimization('return'))
    with pytest.raises(ValueError, match='ten ratios'):
        p.solve(micro_moments=moments[:-1], **kwargs)
    with pytest.raises(ValueError, match='tutorial'):
        p.solve(micro_moments=moments, finite_differences=True, **kwargs)
    moments[0].parts[0].compute_values.func.demographic = 'fs'
    with pytest.raises(ValueError, match='ten ratios'):
        p.solve(micro_moments=moments, **kwargs)


def test_inexact_share_inversion_uses_forward(model, monkeypatch):
    p, moments, sigma, pi = model
    original = petrin.Adjoint.parts
    seen = []

    def mismatch(self, market, probabilities, moments):
        result = original(self, market, probabilities, moments)
        self.matched = False
        return result

    def evaluate(initial, bounds, objective, callback):
        q, g, info = objective(initial)
        seen.append((q, g))
        return initial, True

    monkeypatch.setattr(petrin.Adjoint, 'parts', mismatch)
    for enabled in (False, True):
        p.solve(sigma=sigma, pi=pi, optimization=pyblp.Optimization(evaluate), method='1s',
                check_optimality='gradient', micro_moments=moments, petrin_adjoint=enabled)
    np.testing.assert_array_equal(seen[0][1], seen[1][1])
    assert seen[0][0] == seen[1][0]


def test_parallel_option_validation(model):
    problem, moments, sigma, pi = model
    with pytest.raises(TypeError, match='petrin_parallel'):
        problem.solve(sigma=sigma, pi=pi, micro_moments=moments, petrin_parallel=2)
    with pytest.raises(ValueError, match='ten ratios'):
        problem.solve(sigma=sigma, pi=pi, micro_moments=moments[:-1], petrin_parallel=True)


def test_persistent_markets(model, monkeypatch):
    """Check both derivative paths, worker reuse, callback failure and a failed reverse solve."""
    from pyblp.utilities import basics
    from pyblp._petrin_parallel import Workers

    problem, moments, sigma, pi = model
    W = np.eye(problem.MD + problem.MS + 10)
    W += np.outer(np.linspace(-.08, .08, len(W)), np.linspace(-.08, .08, len(W)))
    count = []
    original = Workers.reverse

    def counted(self, *args):
        count.append(len(self.channels))
        return original(self, *args)

    def evaluate(adjoint, persistent=False, fail=False):
        values = []

        def probe(initial, bounds, objective, callback):
            for point in (initial, initial * 1.01, initial):
                q, g, info = objective(point)
                values.extend((q, g, info.delta, info.tilde_costs, info.micro))
                if fail:
                    raise RuntimeError('interrupted callback')
            return initial, True

        result = problem.solve(
            sigma=sigma, pi=pi, method='1s', initial_update=False, micro_moments=moments, W=W,
            optimization=pyblp.Optimization(probe), check_optimality='gradient', petrin_adjoint=adjoint,
            petrin_parallel=persistent, iteration=pyblp.Iteration('squarem', {'atol': 1e-13}),
            W_type='clustered', se_type='clustered', error_behavior='raise',
        )
        values.extend((result.parameters, result.parameter_covariances, result.moments_jacobian, result.updated_W))
        return [(v.dtype, v.shape, v.tobytes()) for v in map(np.asarray, values)]

    adjoint = evaluate(True)
    forward = evaluate(False)
    monkeypatch.setattr(Workers, 'reverse', counted)
    with pyblp.parallel(2):
        pool = basics.pool
        with pytest.raises(RuntimeError, match='interrupted callback'):
            evaluate(True, fail=True)
        assert basics.pool is pool
        assert evaluate(True) == adjoint
        assert count == [2] * 4
        assert evaluate(False, persistent=True) == forward

        def singular(self, *args):
            raise np.linalg.LinAlgError("simulated failed utility solve")

        monkeypatch.setattr(Workers, 'reverse', singular)
        assert evaluate(True) == forward
        assert pool.apply(abs, (-2,)) == 2
    assert basics.pool is None


def test_petrin_rust_guards(model, monkeypatch, tmp_path):
    """Invalid options fail before native code or an optimization is started."""
    from pyblp import _petrin_rust as rust
    problem, moments, sigma, pi = model
    settings = dict(sigma=sigma, pi=pi, micro_moments=moments)
    with pytest.raises(TypeError, match='petrin_rust'):
        problem.solve(**settings, petrin_rust=1)
    for count in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='petrin_threads'):
            problem.solve(**settings, petrin_rust=True, petrin_threads=count)
    with pytest.raises(ValueError, match='petrin_threads'):
        problem.solve(**settings, petrin_threads=2)
    with pytest.raises(ValueError, match='SQUAREM'):
        problem.solve(**settings, petrin_rust=True, iteration=pyblp.Iteration('simple'))
    with pytest.raises(ValueError, match='ten ratios'):
        problem.solve(sigma=sigma, pi=pi, micro_moments=moments[:-1], petrin_rust=True)
    for array in (np.ones(5), np.ones(6, np.float32), np.zeros(12)[::2]):
        with pytest.raises(ValueError, match='Invalid Petrin'):
            rust._ptr(array, (6,))
    monkeypatch.setenv('PYBLP_PETRIN_LIBRARY', str(tmp_path / 'missing.dylib'))
    monkeypatch.setattr(rust, '_check_system', lambda: None)
    rust.backend.cache_clear()
    with pytest.raises(RuntimeError, match='build_rust'):
        problem.solve(**settings, petrin_rust=True)


@pytest.fixture
def native_backend():
    from pyblp import _petrin_rust as rust
    if not rust.library_path().is_file():
        pytest.skip('Build the optional Petrin Rust library to run native parity tests.')
    rust.backend()
    return rust


def test_native_petrin_parity(model, native_backend, monkeypatch):
    """Check perturbed trials, reuse, price clipping and off-diagonal weights for all worker modes."""
    from threadpoolctl import threadpool_limits, threadpool_info

    problem, moments, sigma, pi = model
    W = np.eye(problem.MD + problem.MS + 10)
    r = np.linspace(-.08, .08, len(W))
    W += np.outer(r, r)
    calls = []
    original = petrin.Adjoint.gradient

    def counted(self, *args):
        calls.append(self.native_markets)
        return original(self, *args)

    monkeypatch.setattr(petrin.Adjoint, 'gradient', counted)

    def evaluate(rust, threads=1):
        values = []
        calls.clear()

        def probe(initial, bounds, objective, callback):
            for point in (initial, initial * 1.01, initial):
                q, g, info = objective(point)
                values.extend((q, g, info.micro, info.delta, info.tilde_costs))
            return initial, True

        result = problem.solve(
            sigma=sigma, pi=pi, micro_moments=moments, method='1s', initial_update=False, W=W,
            iteration=pyblp.Iteration('squarem', {'atol': 1e-13}), optimization=pyblp.Optimization(probe),
            check_optimality='gradient', error_behavior='raise', costs_bounds=(5., None),
            W_type='clustered', se_type='clustered', petrin_adjoint=not rust,
            petrin_rust=rust, petrin_threads=threads,
        )
        assert calls == ([problem.T] if rust else [0]) * 3
        assert result.clipped_costs.any()
        values.extend((result.parameters, result.parameter_covariances, result.updated_W, result.moments_jacobian))
        return [(x.dtype, x.shape, x.tobytes()) for x in map(np.asarray, values)]

    with threadpool_limits(limits=1, user_api='blas'):
        ref = evaluate(False)
        assert evaluate(True) == ref
        with threadpool_limits(limits=2):
            def counts():
                return [(p['filepath'], p['num_threads']) for p in threadpool_info()]
            before = counts()
            assert evaluate(True, 3) == ref
            assert counts() == before
            with pytest.raises(ValueError, match='SQUAREM'):
                problem.solve(sigma=sigma, pi=pi, micro_moments=moments, petrin_rust=True,
                              iteration=pyblp.Iteration('simple'))
            assert counts() == before
        with pyblp.parallel(2):
            assert evaluate(True) == ref
            with pytest.raises(ValueError, match='outside pyblp.parallel'):
                evaluate(True, 2)


def test_native_market_replay(model, native_backend, monkeypatch):
    """A rejected Rust trial must never supply a stale gradient or leave threads active."""
    problem, moments, sigma, pi = model
    W = np.eye(problem.MD + problem.MS + 10)
    original = native_backend.NativeMarket.forward
    count = []

    def reject_one(self, *args):
        record = original(self, *args)
        if self.j == problem._product_market_indices[problem.unique_market_ids[0]].size:
            count.append(self.j)
            return None
        return record

    monkeypatch.setattr(native_backend.NativeMarket, 'forward', reject_one)
    results = []

    def probe(initial, bounds, objective, callback):
        q, g, info = objective(initial)
        results.append((q, g.tobytes(), info.delta.tobytes(), info.tilde_costs.tobytes()))
        return initial, True

    for rust in (False, True):
        problem.solve(sigma=sigma, pi=pi, method='1s', initial_update=False, W=W, micro_moments=moments,
                      optimization=pyblp.Optimization(probe), iteration=pyblp.Iteration('squarem', {'atol': 1e-13}),
                      check_optimality='gradient', petrin_adjoint=True, petrin_rust=rust, petrin_threads=2 if rust else 1)
    assert count and len(results) == 2 and results[0] == results[1]
