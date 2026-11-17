"""Independent float64 active-set reference for tiny box/squared-hinge QPs.

This test helper does not import Torch or the production geometry implementation.
It enumerates every hinge region and lower/free/upper box pattern, solves each
region's free-variable KKT linear system, and checks the original objective's
gradient and hinge consistency. "Exact" means this finite active-set calculation
to stated floating-point tolerances, not symbolic arithmetic or a production
backend. The exponential enumeration is deliberately limited to tiny problems.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import logging

import numpy as np


@dataclass(frozen=True)
class QPSolution:
    weights: np.ndarray
    objective: float
    gradient: np.ndarray
    projected_residual: float
    feasible_candidates: int
    unique_candidates: int
    states_examined: int
    active_hinges: tuple[bool, ...]
    bound_states: tuple[int, ...]


def solve_box_hinge_qp(
    A, c, w0, proximal_strength, G, h, gamma, lower, upper,
    tolerance: float = 1e-9,
) -> QPSolution:
    """Minimize the following independently assembled per-example objective.

    F(w) = .5 ||A w + c||^2 + lambda/2 ||w-w0||^2
           + .5 sum_j gamma[j] * max(h[j] - G[j] @ w, 0)^2,
    lower <= w <= upper.

    Inputs use float64. G may have shape (0,n) when there are no hinges. A positive
    definite base Hessian is required; this certifies uniqueness and guarantees
    nonsingular principal free-variable systems. BMRGA comparisons use positive
    proximal strength. A semidefinite/singular objective is rejected explicitly,
    rather than silently choosing a least-squares solution from a continuum.

    Bound states are 0=lower, 1=free, 2=upper. The reported projected residual is
    ||w - clip(w-grad F(w), lower, upper)||_inf (unit-step KKT residual).
    """
    A, c, w0, G, h, gamma, lower, upper = (
        np.asarray(value, dtype=np.float64)
        for value in (A, c, w0, G, h, gamma, lower, upper)
    )
    lam = float(proximal_strength)
    if w0.ndim != 1 or not 1 <= w0.size <= 6:
        raise ValueError('Reference requires a one-dimensional weight vector with 1..6 variables')
    n = w0.size
    if A.ndim != 2 or A.shape[1] != n or c.shape != (A.shape[0],):
        raise ValueError('Reference A/c shapes must be [anchors,variables] and [anchors]')
    if G.ndim != 2 or G.shape[1] != n or G.shape[0] > 8:
        raise ValueError('Reference G must have shape [0..8 hinges,variables]')
    if h.shape != (G.shape[0],) or gamma.shape != h.shape:
        raise ValueError('Reference h/gamma must match the hinge count')
    if lower.shape != (n,) or upper.shape != (n,) or not np.all(lower < upper):
        raise ValueError('Reference box must have a strictly positive width in every coordinate')
    if not np.isfinite(lam) or lam < 0 or np.any(gamma < 0):
        raise ValueError('Reference requires nonnegative convex objective coefficients')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Reference tolerance must be finite and positive')
    if not all(np.isfinite(value).all() for value in (A, c, w0, G, h, gamma, lower, upper)):
        raise ValueError('Reference inputs must all be finite')
    base_hessian = A.T @ A + lam * np.eye(n)
    if np.linalg.eigvalsh(base_hessian).min() <= tolerance:
        raise ValueError('Reference requires a numerically positive-definite base Hessian')
    base_linear = A.T @ c - lam * w0

    def evaluate(w):
        residual = A @ w + c
        slack = np.maximum(h - G @ w, 0.0)
        objective = (0.5 * residual @ residual + 0.5 * lam * ((w-w0) @ (w-w0))
                     + 0.5 * (gamma * slack) @ slack)
        gradient = A.T @ residual + lam * (w-w0) - G.T @ (gamma * slack)
        return float(objective), gradient

    patterns = 2 ** G.shape[0] * 3 ** n
    logging.info('Independent exact-QP reference: %d variables, %d hinges, %d active-set patterns',
                 n, G.shape[0], patterns)
    candidates = []
    examined = 0
    for hinge_pattern in product((False, True), repeat=G.shape[0]):
        active = np.asarray(hinge_pattern, dtype=bool)
        active_G, active_gamma = G[active], gamma[active]
        hessian = base_hessian + active_G.T @ (active_gamma[:, None] * active_G)
        linear = base_linear - active_G.T @ (active_gamma * h[active])
        for bound_pattern in product((0, 1, 2), repeat=n):
            examined += 1
            states = np.asarray(bound_pattern)
            fixed, free = states != 1, states == 1
            w = np.where(states == 0, lower, upper).copy()
            if free.any():
                right = -linear[free] - hessian[np.ix_(free, fixed)] @ w[fixed]
                w[free] = np.linalg.solve(hessian[np.ix_(free, free)], right)
            if np.any(w < lower-tolerance) or np.any(w > upper+tolerance):
                continue
            slack = h - G @ w
            if np.any(slack[active] < -tolerance) or np.any(slack[~active] > tolerance):
                continue
            objective, gradient = evaluate(w)
            kkt_tolerance = tolerance * (1.0 + np.linalg.norm(linear, ord=np.inf)
                                         + np.linalg.norm(hessian, ord=np.inf) * np.linalg.norm(w, ord=np.inf))
            if (np.any(np.abs(gradient[free]) > kkt_tolerance)
                    or np.any(gradient[states == 0] < -kkt_tolerance)
                    or np.any(gradient[states == 2] > kkt_tolerance)):
                continue
            candidates.append((objective, w.copy(), gradient, tuple(bound_pattern)))
    if not candidates:
        raise RuntimeError(f'Independent reference found no feasible KKT point among {examined} patterns')
    objective, weights, gradient, states = min(candidates, key=lambda row: row[0])
    unique = []
    for _, weights_i, _, _ in candidates:
        if not any(np.max(np.abs(weights_i-other)) <= 10*tolerance for other in unique):
            unique.append(weights_i)
    if len(unique) != 1:
        raise RuntimeError(f'Strictly convex reference unexpectedly produced {len(unique)} distinct KKT points')
    residual = float(np.max(np.abs(weights-np.clip(weights-gradient, lower, upper))))
    logging.info('Independent exact-QP reference complete: objective=%.12g, projected KKT residual=%.3g',
                 objective, residual)
    return QPSolution(weights=weights, objective=objective, gradient=gradient,
                      projected_residual=residual, feasible_candidates=len(candidates),
                      unique_candidates=len(unique), states_examined=examined,
                      active_hinges=tuple((h-G @ weights > tolerance).tolist()),
                      bound_states=states)
