"""Audit the adjoint along a full forward fit. Keep this dual run out of the timings."""
import argparse
from pathlib import Path
import time

import numpy as np
import petrin


class AuditProblem(petrin.pyblp.Problem):
    """Return full forward results to the optimizer and independently verify every scalar derivative."""

    def _compute_progress(self, *args, **kwargs):
        if not kwargs.get('scalar_only'):
            return super()._compute_progress(*args, **kwargs)
        # Reuse only the inputs. Each call repeats share inversion, markup recovery and IV estimation.
        start = time.perf_counter()
        forward = super()._compute_progress(*args, **dict(kwargs, petrin_adjoint=False))
        mid = time.perf_counter()
        combined = super()._compute_progress(*args, **kwargs)
        end = time.perf_counter()
        if not combined.used_petrin_adjoint or combined.errors or forward.errors:
            raise RuntimeError("Expected two successful calculations without a forward fallback.")
        np.testing.assert_array_equal(forward.delta, combined.delta)
        np.testing.assert_array_equal(forward.tilde_costs, combined.tilde_costs)
        self.audit.append([mid-start, end-mid, abs(forward.objective.item()-combined.objective.item()),
                           np.max(abs(forward.gradient-combined.gradient)), np.max(abs(forward.micro-combined.micro))])
        if len(self.audit) % 20 == 0:
            print(len(self.audit), 'maximum gaps', np.max(self.audit, axis=0)[2:], flush=True)
        return forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    petrin.pyblp.options.verbose = False
    inputs = petrin.build(AuditProblem)
    inputs[0].audit = []
    fit = petrin.solve(*inputs, 'estimate', adjoint=True)
    records = np.asarray(inputs[0].audit)
    np.savetxt(args.output, records, delimiter=',', header='forward_s,adjoint_s,abs_objective,max_gradient,max_micro')
    print('Evaluations', len(records), 'median seconds', np.median(records, axis=0)[:2],
          'maximum differences', records.max(axis=0)[2:])
    np.testing.assert_array_less(records.max(axis=0)[2:], [1e-8, 5e-7, 2e-11])
    if not fit.cumulative_converged:
        raise RuntimeError('The forward audit fit failed to converge.')
    with np.load(args.reference) as a:
        checked = 0
        for result in (fit.last_results, fit):
            prefix = f'step{result.step}_'
            for key in a.files:
                if not key.startswith(prefix):
                    continue
                name = key[len(prefix):]
                if name == 'fp_ok':
                    actual = result.fp_converged.all()
                elif name == 'se':
                    actual = np.sqrt(np.diag(result.parameter_covariances) / result.problem.N)
                else:
                    actual = getattr(result, name)
                actual = np.asarray(actual)
                np.testing.assert_array_equal(actual, a[key], err_msg=key)
                if actual.dtype != a[key].dtype or actual.tobytes() != a[key].tobytes():
                    raise ValueError(f'Forward replay differs at {key}.')
                checked += 1
        print(checked, 'forward replay outputs identical byte for byte')


if __name__ == '__main__':
    main()
