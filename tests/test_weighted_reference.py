"""Independent small float64 witnesses for reliability-weighted optimization.

No model, pretrained encoder or dataset is constructed. These are mathematical
software checks, never benchmark measurements.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.utils.optimization import solve_reference, _objective_and_gradient


class WeightedReferenceTests(unittest.TestCase):
    def options(self):
        return {'max_iterations': 2000, 'gradient_tolerance': 1e-10,
                'function_tolerance': 1e-15, 'stationarity_tolerance': 5e-7,
                'max_line_search_steps': 50}

    def problem(self):
        base = np.array([[.2, .6, .4, .7], [.6, .3, .8, .2]])
        return {'A': np.array([np.diag([1., 2., .5, 1.5]),
                               np.diag([1.5, .7, 2., 1.])]),
                'c': np.array([[-.3, .5, -1., .4], [.4, -.6, .2, -.1]]),
                'base': base, 'lower': np.zeros_like(base), 'upper': np.ones_like(base),
                'G': np.zeros((2, 0, 4)), 'h': np.zeros((2, 0)),
                'gamma': np.zeros((2, 0))}

    def test_weighted_separable_box_minimizer_matches_closed_form(self):
        problem = self.problem()
        problem.update(omega=np.array([.65, .2]),
                       lambda_vector=np.array([[.4, .8, 1.2, .6], [.7, 1.3, .5, 1.1]]))
        result = solve_reference(problem, 1., self.options())
        diagonal = np.diagonal(problem['A'], axis1=1, axis2=2)
        expected = np.clip((problem['lambda_vector']*problem['base']
                           - problem['omega'][:, None]*diagonal*problem['c']) /
                          (problem['omega'][:, None]*diagonal**2+problem['lambda_vector']),
                          problem['lower'], problem['upper'])
        np.testing.assert_allclose(result['weights'], expected, atol=5e-7, rtol=1e-7)
        self.assertTrue(all(row['converged'] for row in result['records']))
        self.assertTrue(all(row['constraint_violation'] == 0 for row in result['records']))

    def test_coupled_four_variable_active_hinge_has_constructed_exact_minimizer(self):
        a = np.array([[1., .2, -.1, .3], [.1, 1.3, .2, -.1],
                      [.2, -.1, .8, .1], [-.1, .2, .1, 1.1]])
        g = np.array([[1., -.3, .1, .2], [-.2, .1, .8, -.1]])
        base = np.array([.6, .4, .5, .3])
        exact = np.array([.2, .6, .4, .7])
        lam = np.array([.5, 1.2, .8, 1.5]); gamma = np.array([.7, .3])
        omega = .6; active_violation = np.array([.4, .2])
        h = g@exact+active_violation
        residual = np.linalg.solve(omega*a.T,
            -lam*(exact-base)+g.T@(gamma*active_violation))
        c = residual-a@exact
        problem = {'A': a[None], 'c': c[None], 'G': g[None], 'h': h[None],
                   'gamma': gamma[None], 'base': base[None],
                   'lower': np.zeros((1, 4)), 'upper': np.ones((1, 4)),
                   'omega': np.array([omega]), 'lambda_vector': lam[None]}
        hessian = omega*a.T@a+np.diag(lam)+g.T@np.diag(gamma)@g
        self.assertGreater(float(np.linalg.eigvalsh(hessian).min()), 0.)
        result = solve_reference(problem, 1., self.options())
        np.testing.assert_allclose(result['weights'][0], exact, atol=5e-7, rtol=1e-7)
        self.assertTrue(result['records'][0]['converged'])
        independent_value = (.5*omega*np.square(a@exact+c).sum()
            + .5*np.dot(lam, np.square(exact-base))
            + .5*np.dot(gamma, np.maximum(h-g@exact, 0.)**2))
        self.assertAlmostEqual(result['records'][0]['objective'], independent_value, places=10)

    def test_weighted_analytic_derivative_matches_central_differences(self):
        rng = np.random.default_rng(314159)
        a, c = rng.normal(size=(3, 4)), rng.normal(size=3)
        g, h = rng.normal(size=(5, 4)), rng.normal(size=5)
        gamma = np.array([.2, 0., .5, .9, .1])
        base, x = rng.normal(size=4), rng.normal(size=4)
        lam = np.array([.2, 1.1, .7, 1.8]); omega = .37
        value, gradient = _objective_and_gradient(x, a, c, g, h, gamma, base, omega, lam)
        self.assertTrue(np.isfinite(value))
        numerical = np.empty(4)
        for coordinate in range(4):
            delta = np.eye(4)[coordinate]*1e-6
            def independent(y):
                return (.5*omega*np.square(a@y+c).sum()
                    + .5*np.dot(lam, np.square(y-base))
                    + .5*np.dot(gamma, np.maximum(h-g@y, 0.)**2))
            numerical[coordinate] = (independent(x+delta)-independent(x-delta))/(2e-6)
        np.testing.assert_allclose(gradient, numerical, atol=2e-8, rtol=2e-7)

    def test_legacy_coefficients_match_explicit_unit_alignment_and_uniform_proximal(self):
        legacy = self.problem(); strength = .9
        old = solve_reference(legacy, strength, self.options())
        explicit = copy.deepcopy(legacy)
        explicit.update(omega=np.ones(2), lambda_vector=np.full((2, 4), strength))
        new = solve_reference(explicit, strength, self.options())
        np.testing.assert_allclose(old['weights'], new['weights'], atol=1e-8, rtol=1e-8)
        for left, right in zip(old['records'], new['records']):
            self.assertAlmostEqual(left['objective'], right['objective'], places=12)
        # Nonnegative legacy scalar zero remains accepted without a strong-
        # convexity claim; this diagonal alignment itself is positive definite.
        self.assertTrue(all(row['converged'] for row in
            solve_reference(legacy, 0., self.options())['records']))

    def test_zero_alignment_and_fixed_boxes_have_valid_stationarity(self):
        problem = self.problem()
        problem.update(omega=np.zeros(2), lambda_vector=np.full((2, 4), .4))
        problem['lower'][1] = .15; problem['upper'][1] = .15
        result = solve_reference(problem, 0., self.options())
        np.testing.assert_array_equal(result['weights'][0], problem['base'][0])
        np.testing.assert_array_equal(result['weights'][1], np.full(4, .15))
        self.assertEqual(result['records'][1]['iterations'], 0)
        self.assertTrue(all(row['converged'] for row in result['records']))

    def test_optimizer_success_does_not_override_failed_stationarity(self):
        problem = self.problem()
        def pretend_success(objective, initial, **options):
            return SimpleNamespace(x=initial.copy(), success=True, nit=0, message='test-only forced success')
        with patch('scipy.optimize.minimize', side_effect=pretend_success):
            result = solve_reference(problem, 1., self.options())
        self.assertTrue(all(row['optimizer_success'] for row in result['records']))
        self.assertTrue(all(not row['converged'] for row in result['records']))
        self.assertTrue(all(row['status'] == 'not_converged' for row in result['records']))

    def test_invalid_weighted_coefficients_are_rejected_before_optimization(self):
        cases = [('omega', np.ones((2, 1))), ('omega', np.array([1., -.1])),
                 ('omega', np.array([1., np.inf])), ('omega', np.array([True, False])),
                 ('omega', np.array([1.+1j, 1.+0j])), ('lambda_vector', np.ones((1, 4))),
                 ('lambda_vector', np.zeros((2, 4))),
                 ('lambda_vector', np.full((2, 4), np.nan))]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                problem = self.problem(); problem[name] = value
                with self.assertRaises(ValueError):solve_reference(problem, 1., self.options())
        negative = self.problem()
        negative.update(G=np.zeros((2, 1, 4)), h=np.zeros((2, 1)), gamma=np.array([[-.1], [.1]]))
        with self.assertRaisesRegex(ValueError, 'squared-hinge'):
            solve_reference(negative, 1., self.options())
        for name, value in [('upper', np.full((2, 4), -.1)), ('lower', np.zeros((2, 3)))]:
            with self.subTest(name=name):
                problem = self.problem(); problem[name] = value
                with self.assertRaises(ValueError):solve_reference(problem, 1., self.options())


if __name__ == '__main__':
    unittest.main(verbosity=2)
