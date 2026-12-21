"""Record a separate, untimed optimizer trace, including Hessian probes, for exact comparisons."""
import argparse
import contextlib
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import petrin


class TracedProblem(petrin.pyblp.Problem):
    """Fingerprint the actual progress objects returned by the solver before the next iteration."""

    def _compute_progress(self, *args, **kwargs):
        progress = super()._compute_progress(*args, **kwargs)
        scalar = kwargs.get('scalar_only', False)
        if progress.errors or progress.used_petrin_adjoint != (scalar and self.expect_adjoint):
            raise RuntimeError('Unexpected fallback, derivative mode or numerical error.')
        if self.expect_rust and progress.petrin_rust_markets != (self.T if scalar else 0):
            raise RuntimeError('Unexpected Rust market count or numerical fallback.')
        digest = sha256()
        for key in ('theta', 'W', 'objective', 'gradient', 'hessian', 'delta', 'tilde_costs', 'xi', 'omega',
                    'micro', 'micro_values', 'mean_g', 'beta', 'gamma', 'clipped_shares', 'clipped_costs',
                    'xi_jacobian', 'omega_jacobian', 'micro_jacobian', 'micro_covariances'):
            array = np.asarray(getattr(progress, key))
            digest.update(repr((key, array.dtype.str, array.shape)).encode())
            digest.update(array.tobytes())
        for market in self.unique_market_ids:
            stats = progress.iteration_stats[market]
            if not stats.converged:
                raise RuntimeError(f'Failed inversion at {market}.')
            digest.update(repr((stats.iterations, stats.evaluations)).encode())
        self.rows.append([len(self.rows)+1, 'scalar' if scalar else 'report', int(progress.used_petrin_adjoint),
                          progress.objective.item(), np.max(abs(progress.gradient)), digest.hexdigest()])
        return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--adjoint', action='store_true')
    parser.add_argument('--persistent', action='store_true')
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--rust', action='store_true', help='Use the native Petrin adjoint.')
    parser.add_argument('--threads', type=int, default=1, help='Shared-memory workers for --rust.')
    args = parser.parse_args()
    if args.threads < 1 or args.processes < 1 or (args.threads > 1 and (not args.rust or args.processes > 1)):
        parser.error('Choose positive worker counts and use --threads only with --rust in one process.')
    args.adjoint = args.adjoint or args.rust
    pyblp = petrin.pyblp
    pyblp.options.verbose = False
    inputs = petrin.build(TracedProblem)
    inputs[0].rows = []
    inputs[0].expect_adjoint = args.adjoint
    inputs[0].expect_rust = args.rust
    with pyblp.parallel(args.processes) if args.processes > 1 else contextlib.nullcontext():
        fit = petrin.solve(*inputs, 'estimate', adjoint=args.adjoint,
                           persistent=args.persistent, rust=args.rust, threads=args.threads)
    if not fit.cumulative_converged:
        raise RuntimeError('Failed optimization.')
    rows = inputs[0].rows
    with args.output.open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['call', 'type', 'adjoint', 'objective', 'max_abs_gradient', 'progress_sha256'])
        writer.writerows(rows)
    print(pyblp.__version__, args.output.name, len(rows), 'calls,', sum(r[2] for r in rows), 'adjoints')
    if args.compare:
        baseline = args.compare.read_bytes().splitlines()
        actual = args.output.read_bytes().splitlines()
        if len(actual) != len(baseline):
            raise ValueError(f'Trace lengths differ by {len(actual)-len(baseline)}.')
        for i, (x, y) in enumerate(zip(actual, baseline)):
            if x != y:
                raise ValueError(f'First trace difference at call {i}: {x!r} vs {y!r}')
        print('All objective, gradient, inversion and inference traces are byte-identical.')


if __name__ == '__main__':
    main()
