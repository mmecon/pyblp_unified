"""One complete Petrin fit in a fresh interpreter. Select the package with PYBLP_PATH."""
import argparse
import contextlib
from pathlib import Path
import time

import numpy as np
import petrin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--adjoint', action='store_true')
    parser.add_argument('--persistent', action='store_true', help='Keep forward markets on their workers.')
    parser.add_argument('--processes', type=int, default=1)
    parser.add_argument('--rust', action='store_true', help='Use the native Petrin adjoint.')
    parser.add_argument('--threads', type=int, default=1, help='Shared-memory workers for --rust.')
    args = parser.parse_args()
    if args.threads < 1 or args.processes < 1 or (args.threads > 1 and (not args.rust or args.processes > 1)):
        parser.error('Choose positive worker counts and use --threads only with --rust in one process.')
    args.adjoint = args.adjoint or args.rust
    if args.output.exists():
        parser.error('Choose a new output file.')
    pyblp = petrin.pyblp
    pyblp.options.verbose = False
    print(pyblp.__version__, pyblp.__file__, args, flush=True)
    inputs = petrin.build()
    start = time.perf_counter()
    with pyblp.parallel(args.processes) if args.processes > 1 else contextlib.nullcontext():
        fit = petrin.solve(*inputs, 'estimate', adjoint=args.adjoint,
                           persistent=args.persistent, rust=args.rust, threads=args.threads)
    elapsed = time.perf_counter() - start
    data = dict(elapsed=elapsed, version=pyblp.__version__, workers=max(args.processes, args.threads),
                processes=args.processes, threads=args.threads, adjoint=args.adjoint, rust=args.rust,
                persistent=args.processes > 1 and (args.persistent or args.adjoint))
    print(f'{elapsed:.4f}s', flush=True)
    for result in (fit.last_results, fit):
        print(result.step, result.converged, result.objective.item(), np.abs(result.gradient).max(),
              result.optimization_iterations, result.objective_evaluations, flush=True)
        prefix = f'step{result.step}_'
        for key in ('parameters', 'theta', 'sigma', 'pi', 'beta', 'gamma', 'objective', 'gradient', 'hessian',
                    'micro', 'micro_values', 'moments', 'delta', 'tilde_costs', 'xi', 'omega', 'W', 'updated_W',
                    'moments_jacobian', 'micro_by_theta_jacobian', 'xi_by_theta_jacobian', 'omega_by_theta_jacobian',
                    'parameter_covariances', 'converged', 'optimization_iterations', 'objective_evaluations'):
            value = getattr(result, key, None)
            if value is not None:
                data[prefix + key] = np.asarray(value)
        data[prefix+'fp_ok'] = result.fp_converged.all()
        if hasattr(result, 'parameter_covariances'):
            data[prefix+'se'] = np.sqrt(np.diag(result.parameter_covariances) / result.problem.N)
    with args.output.open('xb') as f:
        np.savez_compressed(f, **data)


if __name__ == '__main__':
    main()
