"""Recheck the softest direction in a fitted Hessian at two larger step sizes."""
import argparse
from pathlib import Path

import numpy as np
from petrin_gradient import measure, petrin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path, help='Use the same stock fit for all three checks.')
    parser.add_argument('--adjoint', action='store_true')
    parser.add_argument('--matrix', action='store_true', help='Also recompute all Hessian columns at h=1e-4.')
    args = parser.parse_args()
    pyblp = petrin.pyblp
    pyblp.options.verbose = False
    problem, moments, _, _ = petrin.build()
    with np.load(args.reference) as a:
        theta, W, H = a['step2_theta'], a['step2_W'], a['step2_hessian']
        sigma, pi = a['step2_sigma'], a['step2_pi']
    eig, V = np.linalg.eigh(H)
    d = V[:, 0]
    print(pyblp.__version__, 'adjoint', args.adjoint, 'reference minimum eigenvalue', eig[0], flush=True)
    steps = (1e-3, 1e-4)
    points = [theta] + [theta + offset*d for h in steps for offset in (h, -h)]
    if args.matrix:
        points.extend(theta + offset*e for e in np.eye(theta.size) for offset in (steps[-1], -steps[-1]))
    probes = measure(problem, sigma, pi, moments, args.adjoint, W, points, 1)
    for i, h in enumerate(steps):
        plus, minus = probes[1+2*i:3+2*i]
        derivative = d @ (plus[1] - minus[1]).ravel() / (2*h)
        second = (plus[0] + minus[0] - 2*probes[0][0]) / (h*h)
        print(f'h={h} curvature from gradient {derivative:.12g} and objective {second:.12g}')
    if args.matrix:
        J = np.column_stack([(p[1]-m[1])/(2*steps[-1]) for p, m in zip(probes[5::2], probes[6::2])])
        curvature = (J + J.T) * 0.5
        print('h=0.0001 minimum eigenvalue', np.linalg.eigvalsh(curvature)[0],
              'projected curvature', d @ curvature @ d)


if __name__ == '__main__':
    main()
