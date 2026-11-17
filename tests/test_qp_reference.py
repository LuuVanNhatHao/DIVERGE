"""Closed-form and KKT checks for the independent tiny exact-QP reference."""
from __future__ import annotations

import unittest
import numpy as np

from qp_reference import solve_box_hinge_qp


class ExactQPReferenceTests(unittest.TestCase):
    def test_box_active_closed_form_without_hinges(self):
        solution = solve_box_hinge_qp(
            np.eye(2), np.array([-3., 2.]), np.zeros(2), 1.,
            np.empty((0, 2)), np.empty(0), np.empty(0),
            -np.ones(2), np.ones(2),
        )
        np.testing.assert_allclose(solution.weights, [1., -1.], rtol=0, atol=1e-12)
        self.assertAlmostEqual(solution.objective, 3.5, places=12)
        self.assertLess(solution.projected_residual, 1e-12)
        self.assertEqual(solution.unique_candidates, 1)
        self.assertEqual(solution.states_examined, 9)

    def test_active_squared_hinge_closed_form(self):
        # .5*w^2 + .5*max(1-w,0)^2 attains .25 at w=.5.
        solution = solve_box_hinge_qp(
            np.ones((1, 1)), np.zeros(1), np.zeros(1), 0.,
            np.ones((1, 1)), np.ones(1), np.ones(1), np.zeros(1), np.full(1, 2.),
        )
        np.testing.assert_allclose(solution.weights, [.5], rtol=0, atol=1e-12)
        self.assertAlmostEqual(solution.objective, .25, places=12)
        self.assertEqual(solution.active_hinges, (True,))
        self.assertLess(solution.projected_residual, 1e-12)

    def test_four_variable_coupled_kkt_and_objective(self):
        rng = np.random.default_rng(20261117)
        A, c = rng.normal(size=(3, 4)), rng.normal(size=3)
        w0, lower, upper = np.ones(4), np.full(4, .55), np.full(4, 1.45)
        G = np.array([[1., -1., 0., 0.], [0., 0., 1., -1.]])
        h, gamma = np.array([.2, -.1]), np.array([.3, .7])
        solution = solve_box_hinge_qp(A, c, w0, 1.3, G, h, gamma, lower, upper)
        self.assertEqual(solution.states_examined, 4*81)
        self.assertEqual(solution.unique_candidates, 1)
        self.assertLess(solution.projected_residual, 1e-10)
        self.assertTrue(np.all(solution.weights >= lower-1e-12))
        self.assertTrue(np.all(solution.weights <= upper+1e-12))

        def objective(w):
            return (0.5*np.square(A @ w+c).sum() + .65*np.square(w-w0).sum()
                    + .5*(gamma*np.square(np.maximum(h-G @ w, 0.))).sum())

        self.assertAlmostEqual(solution.objective, objective(solution.weights), places=12)
        for candidate in rng.uniform(lower, upper, size=(40, 4)):
            self.assertGreaterEqual(objective(candidate)+1e-10, solution.objective)
        step = 1e-6
        numerical = np.empty(4)
        for j in range(4):
            delta = np.eye(4)[j] * step
            numerical[j] = (objective(solution.weights+delta)-objective(solution.weights-delta))/(2*step)
        np.testing.assert_allclose(solution.gradient, numerical, rtol=1e-7, atol=1e-8)

    def test_nonconvex_or_singular_reference_is_explicitly_rejected(self):
        arguments = dict(A=np.ones((1, 2)), c=np.zeros(1), w0=np.zeros(2),
                         proximal_strength=1., G=np.ones((1, 2)), h=np.ones(1),
                         gamma=np.ones(1), lower=-np.ones(2), upper=np.ones(2))
        with self.assertRaises(ValueError):
            solve_box_hinge_qp(**{**arguments, 'gamma': np.array([-1.])})
        with self.assertRaisesRegex(ValueError, 'positive-definite'):
            solve_box_hinge_qp(**{**arguments, 'proximal_strength': 0.})


if __name__ == '__main__':
    unittest.main(verbosity=2)
