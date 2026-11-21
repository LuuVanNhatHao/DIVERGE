"""Tiny mathematical regressions; no encoder, dataset or benchmark execution."""
from __future__ import annotations

import copy
import inspect
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from bmrga.models.geometry import BMRGAGeometry
from bmrga.utils.config import read_config
from qp_reference import solve_box_hinge_qp


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(811)
        # Preserve the independent historical mean-distance derivation; the
        # revised weighted/drift formulation has its own verification module.
        self.params = copy.deepcopy(read_config(str(ROOT / 'config/archive/mirage_news_symmetric.yaml'))['geometry'])

    def module(self, classes=3, subprototypes=2, rank=8, dim=16, mode='bmrga', **settings):
        params = {**self.params, **settings}
        return BMRGAGeometry(dim, classes, subprototypes, rank, params, mode=mode)

    def embeddings(self, dim=16):
        return (torch.randn(2, dim, requires_grad=True), torch.randn(2, dim, requires_grad=True))

    def small_problem(self, model):
        dtype = torch.float64
        qt = torch.tensor([[[1., .5], [1.1, .5], [2., .5], [2.1, .5]]], dtype=dtype).repeat(2, 1, 1)
        qv = torch.tensor([[[.7, 1.1], [.8, 1.2], [1.7, 1.4], [1.8, 1.5]]], dtype=dtype).repeat(2, 1, 1)
        qt[1] += torch.tensor([.03, .01], dtype=dtype)
        qv[1] += torch.tensor([.01, .02], dtype=dtype)
        bt = torch.rand(2, 4, dtype=dtype) * .01
        bv = torch.rand(2, 4, dtype=dtype) * .01
        relation = torch.eye(4, dtype=dtype)[None].repeat(2, 1, 1) + .05 * torch.rand(2, 4, 4, dtype=dtype)
        bias = torch.rand(2, 4, dtype=dtype) * .03
        base_t = torch.tensor([1., 1.], dtype=dtype)
        base_v = torch.tensor([1.1, .9], dtype=dtype)
        args = (qt, bt, qv, bv, relation, bias, base_t, base_v)
        return model._build_problem(*args), args

    def independent_joint_objective(self, model, args, weights):
        qt, bt, qv, bv, relation, bias, base_t, base_v = args
        wt, wv = weights[:, :model.rank], weights[:, model.rank:]
        dt = torch.einsum('bar,br->ba', qt, wt) + bt
        dv = torch.einsum('bar,br->ba', qv, wv) + bv
        residual = dt - torch.einsum('bai,bi->ba', relation, dv) - bias
        objective = .5 * residual.square().sum(dim=-1)
        objective = objective + .5 * model.lam * ((wt - base_t).square().sum(dim=-1)
                                                 + (wv - base_v).square().sum(dim=-1))
        for q, offset, variable, base in ((qt, bt, wt, base_t), (qv, bv, wv, base_v)):
            cq = q.reshape(2, model.classes, model.k, model.rank).mean(dim=2)
            cb = offset.reshape(2, model.classes, model.k).mean(dim=2)
            before = torch.einsum('bcr,r->bc', cq, base) + cb
            after = torch.einsum('bcr,br->bc', cq, variable) + cb
            winner = before.argmin(dim=-1)
            same = F.one_hot(winner, model.classes).bool()
            old_margin = before - before.gather(1, winner[:, None])
            new_margin = after - after.gather(1, winner[:, None])
            selected = old_margin.masked_fill(same, float('inf')).min(dim=1).values >= model.stability_thresh
            violations = F.relu(old_margin - model.margin_tol - new_margin).masked_fill(same, 0.)
            objective = objective + .5 * model.beta * selected * violations.square().sum(dim=1) / (model.classes - 1)
        return objective

    def test_shapes_and_all_parameter_gradients_across_eighteen_configurations(self):
        for classes in (2, 3, 4):
            for subprototypes in (2, 3, 4):
                for rank in (8, 16):
                    with self.subTest(classes=classes, subprototypes=subprototypes, rank=rank):
                        model = self.module(classes, subprototypes, rank)
                        # Avoid expected zero early-layer gradients at the production
                        # zero output-layer initialization; this is test-only.
                        with torch.no_grad():
                            model.relation[-1].weight.normal_(0, .01)
                        text, vision = self.embeddings()
                        result = model(text, vision)
                        self.assertEqual(tuple(result['logits'].shape), (2, classes))
                        self.assertEqual(result['logits'].dtype, torch.float32)
                        self.assertTrue(torch.isfinite(result['logits']).all())
                        loss = F.cross_entropy(result['logits'], torch.tensor([0, classes - 1]))
                        (loss + result['relation_regularizer']).backward()
                        for name, parameter in model.named_parameters():
                            self.assertIsNotNone(parameter.grad, name)
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                            self.assertGreater(parameter.grad.norm().item(), 0., name)
                        for value in (text, vision):
                            self.assertIsNotNone(value.grad)
                            self.assertTrue(torch.isfinite(value.grad).all())
                            self.assertGreater(value.grad.norm().item(), 0.)

    def test_anchor_affinity_matches_explicit_psd_metric(self):
        model = self.module()
        z = F.normalize(torch.randn(2, 16), dim=-1)
        weights = torch.rand(2, 8) + .1
        q, offset = model._anchors(z, model.prototypes_t, model.basis_t)
        normalized_basis = F.normalize(model.basis_t, dim=0) * (model.dim / model.rank) ** .5
        metric = torch.einsum('dr,br,er->bde', normalized_basis, weights, normalized_basis)
        metric = metric + model.eps * torch.eye(model.dim)[None]
        eigenvalues = torch.linalg.eigvalsh(metric.double())
        self.assertGreaterEqual(eigenvalues.min().item(), model.eps - 1e-6)
        difference = z[:, None, None, :] - F.normalize(model.prototypes_t, dim=-1)[None]
        explicit = torch.einsum('bckd,bde,bcke->bck', difference, metric, difference)
        affine = torch.einsum('bar,br->ba', q, weights) + offset
        self.assertTrue(torch.allclose(affine, explicit.flatten(1, 2), atol=2e-6, rtol=2e-6))
        midpoint = torch.full_like(weights, .5)
        distance_midpoint = q @ midpoint[..., None] + offset[..., None]
        distance_zero = offset[..., None]
        distance_one = q @ torch.ones_like(weights)[..., None] + offset[..., None]
        self.assertTrue(torch.allclose(distance_midpoint, (distance_zero + distance_one) / 2,
                                       atol=1e-6, rtol=1e-6))

    def test_active_label_free_margin_gradient_matches_independent_objective(self):
        model = self.module(classes=4, subprototypes=2, rank=2, dim=4,
                            margin_stability_threshold=0., margin_tolerance=.03,
                            preservation_strength=3.)
        coefficients = torch.tensor([[[1., 1.], [1., 1.], [2., 1.], [2., 1.],
                                      [1., 2.], [1., 2.], [2., 2.], [2., 2.]]], dtype=torch.float64).repeat(2, 1, 1)
        offsets = torch.zeros(2, 8, dtype=torch.float64)
        base = torch.ones(2, dtype=torch.float64)
        weights = torch.tensor([[.2, .3], [.3, .1]], dtype=torch.float64, requires_grad=True)
        analytic, penalty, selected = model._margin_grad(coefficients, offsets, weights, base)
        class_q = coefficients.reshape(2, 4, 2, 2).mean(dim=2)
        class_b = offsets.reshape(2, 4, 2).mean(dim=2)
        d0 = class_q @ base + class_b
        winner = d0.argmin(dim=1)
        current = torch.einsum('bcr,br->bc', class_q, weights) + class_b
        baseline_margins = d0 - d0.gather(1, winner[:, None])
        current_margins = current - current.gather(1, winner[:, None])
        violation = F.relu(baseline_margins - model.margin_tol - current_margins)
        violation = violation.masked_fill(F.one_hot(winner, 4).bool(), 0.)
        independent = .5 * model.beta * violation.square().sum(dim=1) / 3
        automatic = torch.autograd.grad(independent.sum(), weights)[0]
        self.assertTrue(torch.all(selected == 1))
        self.assertTrue(torch.all(penalty > 0))
        self.assertTrue(torch.allclose(penalty, independent, atol=1e-12, rtol=1e-12))
        self.assertTrue(torch.allclose(analytic, automatic, atol=1e-12, rtol=1e-12))

    def test_inference_has_no_ground_truth_argument_and_keeps_fp32(self):
        model = self.module()
        parameters = inspect.signature(model.forward).parameters
        self.assertNotIn('labels', parameters)
        self.assertNotIn('y', parameters)
        text, vision = self.embeddings()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = model(text, vision)
        self.assertEqual(result['logits'].dtype, torch.float32)
        self.assertEqual(result['relation_regularizer'].dtype, torch.float32)
        self.assertTrue(torch.isfinite(result['logits']).all())
        with self.assertRaises(TypeError):
            model(text, vision, labels=torch.tensor([0, 1]))

    def test_nonconvex_nonfinite_and_unsupported_settings_are_rejected(self):
        for settings in (
            {'proximal_strength': -1.}, {'preservation_strength': -.1},
            {'metric_epsilon': 0.}, {'prototype_softmin_temperature': 0.},
            {'qp_step_size': float('nan')}, {'trust_radius': float('inf')},
            {'qp_steps': 0}, {'qp_step_policy': 'unknown'},
            {'qp_step_safety': 1.5}, {'qp_lipschitz_floor': 0.},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.module(**settings)
        with self.assertRaises(ValueError):
            self.module(mode='unknown')

    def test_geometry_rejects_bad_inputs_and_non_fp32_module_conversion(self):
        model = self.module()
        text, vision = self.embeddings()
        with self.assertRaises(ValueError):
            model(text[:, :8], vision)
        corrupted = text.detach().clone()
        corrupted[0, 0] = float('nan')
        with self.assertRaises((ValueError, FloatingPointError, RuntimeError)):
            model(corrupted, vision)
        model.double()
        with self.assertRaises((ValueError, RuntimeError, TypeError)):
            model(text, vision)

    def test_full_joint_objective_and_gradient_match_autograd_and_central_difference(self):
        model = self.module(classes=2, subprototypes=2, rank=2, dim=4,
                            margin_stability_threshold=0., margin_tolerance=.01,
                            preservation_strength=3.)
        problem, args = self.small_problem(model)
        weights = torch.tensor([[.7, .7, .8, .6], [.8, .6, .9, .5]],
                               dtype=torch.float64, requires_grad=True)
        objective, analytic = model._objective_and_grad(problem, weights)
        independent = self.independent_joint_objective(model, args, weights)
        automatic = torch.autograd.grad(independent.sum(), weights)[0]
        self.assertTrue(torch.allclose(objective, independent, atol=2e-12, rtol=2e-12))
        self.assertTrue(torch.allclose(analytic, automatic, atol=2e-12, rtol=2e-12))
        h = 1e-6
        differences = torch.zeros_like(weights)
        for i in range(weights.shape[0]):
            for j in range(weights.shape[1]):
                shift = torch.zeros_like(weights)
                shift[i, j] = h
                high = self.independent_joint_objective(model, args, weights.detach() + shift).sum()
                low = self.independent_joint_objective(model, args, weights.detach() - shift).sum()
                differences[i, j] = (high - low) / (2 * h)
        error = (differences - analytic).abs().max().item()
        self.assertLess(error, 2e-8)
        print(f'Joint analytic/autograd/finite-difference maximum error: {error:.3e}')

    def test_lipschitz_bound_dominates_actual_piecewise_hessian(self):
        model = self.module(classes=2, subprototypes=2, rank=2, dim=4,
                            margin_stability_threshold=0., preservation_strength=40.)
        problem, _ = self.small_problem(model)
        weights = problem['base'] - .3
        active = (problem['h'] - torch.bmm(problem['G'], weights[..., None]).squeeze(-1)) > 0
        for i in range(2):
            a, g = problem['A'][i], problem['G'][i]
            curvature = problem['gamma'][i] * active[i]
            hessian = a.T @ a + model.lam * torch.eye(4, dtype=torch.float64)
            hessian = hessian + g.T @ (curvature[:, None] * g)
            eigenvalues = torch.linalg.eigvalsh(hessian)
            self.assertGreaterEqual(eigenvalues.min().item(), model.lam - 1e-12)
            self.assertLessEqual(eigenvalues.max().item(), problem['lipschitz_bound'][i].item() + 1e-11)

    def test_static_mode_is_the_unchanged_global_metric_baseline(self):
        model = self.module(mode='static')
        text, vision = self.embeddings()
        result = model(text, vision, return_solver_state=True)
        state = result['solver_state']
        self.assertEqual(state['iterations'], 0)
        self.assertEqual(len(state['trace']), 1)
        self.assertTrue(torch.equal(state['weights'], state['problem']['base']))
        self.assertTrue(torch.equal(result['text_logits'], state['base_text_logits']))
        self.assertTrue(torch.equal(result['vision_logits'], state['base_vision_logits']))
        self.assertTrue(torch.equal(state['objective'], state['initial_objective']))
        self.assertEqual(result['diagnostics']['delta_t'].item(), 0.)
        self.assertEqual(result['diagnostics']['delta_v'].item(), 0.)

    def test_all_unrolled_iterates_remain_feasible_and_receive_gradients(self):
        model = self.module()
        with torch.no_grad():
            model.relation[-1].weight.normal_(0, .01)
        text, vision = self.embeddings()
        result = model(text, vision, return_solver_state=True)
        state = result['solver_state']
        problem = state['problem']
        self.assertEqual(len(state['trace']), model.steps + 1)
        self.assertEqual(len(state['objective_trace']), model.steps + 1)
        for iterate in state['trace']:
            self.assertTrue(iterate.requires_grad)
            iterate.retain_grad()
            self.assertTrue(torch.all(iterate >= 0))
            self.assertTrue(torch.all(iterate >= problem['lower'] - 1e-7))
            self.assertTrue(torch.all(iterate <= problem['upper'] + 1e-7))
        loss = F.cross_entropy(result['logits'], torch.tensor([0, 2])) + result['relation_regularizer']
        loss.backward()
        for step, iterate in enumerate(state['trace']):
            self.assertIsNotNone(iterate.grad, f'iteration {step}')
            self.assertTrue(torch.isfinite(iterate.grad).all(), f'iteration {step}')
            self.assertGreater(iterate.grad.norm().item(), 0., f'iteration {step}')
        self.assertTrue(torch.all(state['constraint_violation'] <= 1e-7))
        objectives = torch.stack(state['objective_trace'])
        self.assertTrue(torch.all(objectives[1:] <= objectives[:-1] + 2e-5))
        actual_gradient = state['gradient']
        x = state['weights']
        residual = (x - torch.maximum(torch.minimum(x - actual_gradient, problem['upper']), problem['lower'])).abs().amax(dim=-1)
        self.assertTrue(torch.allclose(state['projected_residual'], residual, atol=1e-7, rtol=1e-6))

    def test_positive_projection_allows_zero_and_stays_in_trust_region(self):
        model = self.module(classes=2, subprototypes=2, rank=2, dim=4,
                            margin_stability_threshold=0., qp_steps=40)
        q = torch.eye(2, dtype=torch.float64).repeat(2, 1)[None].repeat(2, 1, 1) * 10
        offsets = torch.ones(2, 4, dtype=torch.float64)
        zeros = torch.zeros_like(q)
        relation = torch.eye(4, dtype=torch.float64)[None].repeat(2, 1, 1)
        base = torch.full((2,), .05, dtype=torch.float64)
        problem = model._build_problem(q, offsets, zeros, torch.zeros_like(offsets), relation,
                                       torch.zeros_like(offsets), base, base)
        state = model._solve(problem, return_trace=True)
        for iterate in state['trace']:
            self.assertTrue(torch.all(iterate >= problem['lower']))
            self.assertTrue(torch.all(iterate <= problem['upper']))
        self.assertTrue(torch.all(problem['lower'] == 0))
        self.assertTrue(torch.all(state['weights'][:, :2] == 0))

    def test_lipschitz_policy_fixes_the_reproduced_aligned_basis_oscillation(self):
        stable = self.module(classes=2, subprototypes=2, rank=8, qp_step_policy='lipschitz')
        with torch.no_grad():
            stable.basis_t.zero_()
            stable.basis_t[0, :] = 1
            stable.basis_v.copy_(stable.basis_t)
            stable.prototypes_t.zero_()
            stable.prototypes_t[:, :, 0] = -1
            stable.prototypes_v.zero_()
            stable.prototypes_v[:, :, 0] = 1 - math.sqrt(2)
            stable.prototypes_v[:, :, 1] = math.sqrt(1 - (1 - math.sqrt(2)) ** 2)
        fixed = self.module(classes=2, subprototypes=2, rank=8, qp_step_policy='fixed')
        fixed.load_state_dict(stable.state_dict())
        text = torch.zeros(2, 16)
        text[:, 0] = 1
        stable_state = stable(text, text, return_solver_state=True)['solver_state']
        fixed_state = fixed(text, text, return_solver_state=True)['solver_state']
        history = torch.stack(stable_state['objective_trace']).detach()
        self.assertTrue(torch.all(history[1:] <= history[:-1] + 2e-4))
        self.assertTrue(torch.all(stable_state['objective'] < stable_state['initial_objective']))
        self.assertTrue(torch.all(fixed_state['objective'] > fixed_state['initial_objective']))
        self.assertTrue(torch.all(stable_state['step_size'] * stable_state['lipschitz_bound'] <= self.params['qp_step_safety'] + 1e-6))
        print('Aligned bases: initial/fixed/safe objective:',
              float(stable_state['initial_objective'].detach().mean()),
              float(fixed_state['objective'].detach().mean()), float(stable_state['objective'].detach().mean()))

    def test_projected_solver_matches_independent_active_set_qp_reference(self):
        model = self.module(classes=2, subprototypes=2, rank=2, dim=4,
                            margin_stability_threshold=0., margin_tolerance=.01,
                            preservation_strength=3., qp_steps=2500,
                            qp_step_policy='lipschitz')
        problem, _ = self.small_problem(model)
        solution = model._solve(problem)
        maximum_error = objective_gap = residual = 0.
        for i in range(2):
            def array(key):
                return problem[key][i].detach().numpy()
            reference = solve_box_hinge_qp(array('A'), array('c'), array('base'), model.lam,
                                           array('G'), array('h'), array('gamma'),
                                           array('lower'), array('upper'))
            actual = solution['weights'][i].detach().numpy()
            maximum_error = max(maximum_error, float(np.max(np.abs(actual - reference.weights))))
            objective_gap = max(objective_gap, abs(float(solution['objective'][i]) - reference.objective))
            residual = max(residual, float(solution['projected_residual'][i]))
        self.assertLess(maximum_error, 2e-7)
        self.assertLess(objective_gap, 2e-10)
        self.assertLess(residual, 2e-7)
        print(f'Independent tiny QP: weight error={maximum_error:.3e}, objective gap={objective_gap:.3e}, residual={residual:.3e}')

    def test_bidirectional_conditioning_exists_with_identity_relation(self):
        model = self.module()
        text, vision = self.embeddings()
        with torch.no_grad():
            baseline = model(text, vision)
            perturbed_text = text.clone()
            perturbed_text[0, 2] += .02
            perturbed_vision = vision.clone()
            perturbed_vision[0, 2] += .02
            text_change = model(perturbed_text, vision)
            vision_change = model(text, perturbed_vision)
        t_to_v = (text_change['weights_v'][0] - baseline['weights_v'][0]).abs().max().item()
        v_to_t = (vision_change['weights_t'][0] - baseline['weights_t'][0]).abs().max().item()
        self.assertGreater(t_to_v, 1e-8)
        self.assertGreater(v_to_t, 1e-8)
        self.assertTrue(torch.equal(text_change['weights_v'][1], baseline['weights_v'][1]))
        self.assertTrue(torch.equal(vision_change['weights_t'][1], baseline['weights_t'][1]))
        print(f'Identity-relation reciprocal weight changes: text->vision={t_to_v:.3e}, vision->text={v_to_t:.3e}')

    def test_binary_witness_changes_class_rank_and_nonproportional_metric(self):
        # A deterministic existence witness, not a binary-identifiability or
        # trained-behavior claim. Joint classification need not flip here.
        torch.manual_seed(21)
        model = self.module(classes=2, subprototypes=2, rank=8)
        text, vision = self.embeddings()
        with torch.no_grad():
            result = model(text, vision, return_solver_state=True)
            state = result['solver_state']
            base = state['problem']['base'][:, :model.rank]
            q, offset = model._anchors(F.normalize(text, dim=-1), model.prototypes_t, model.basis_t)
            before = torch.einsum('bar,br->ba', q, base) + offset
            independent_scores = model.temperature * torch.logsumexp(
                -before.reshape(2, 2, 2) / model.temperature, dim=-1)
            self.assertTrue(torch.allclose(independent_scores, state['base_text_logits'], atol=1e-6, rtol=1e-6))
            self.assertEqual(state['base_text_logits'][1].argmax().item(), 1)
            self.assertEqual(result['text_logits'][1].argmax().item(), 0)
            self.assertEqual(result['diagnostics']['relation_deviation_spectral_norm'].item(), 0.)
            self.assertEqual(result['diagnostics']['relation_bias_norm'].item(), 0.)
            basis = F.normalize(model.basis_t, dim=0) * (model.dim / model.rank) ** .5
            original_metric = (basis * base[1]) @ basis.T + model.eps * torch.eye(model.dim)
            adapted_metric = (basis * result['weights_t'][1]) @ basis.T + model.eps * torch.eye(model.dim)
            scale = (original_metric * adapted_metric).sum() / original_metric.square().sum()
            residual = (adapted_metric - scale * original_metric).norm() / adapted_metric.norm()
            self.assertGreater(scale.item(), 0.)
            self.assertGreater(residual.item(), .01)
            self.assertGreater(result['diagnostics']['class_rank_change_t'].item(), 0.)
            self.assertGreater(result['diagnostics']['anchor_rank_change_t'].item(), 0.)
        print(f'Binary identity-relation text-class flip: 1->0; best metric scalar-fit residual={residual.item():.6f}')

    def test_end_to_end_unrolled_input_derivative_matches_finite_difference(self):
        for cap in (.012, 1.):
            with self.subTest(step_cap=cap):
                torch.manual_seed(811)
                model = self.module(qp_step_size=cap, qp_step_policy='lipschitz')
                with torch.no_grad():
                    model.relation[-1].weight.normal_(0, .01)
                text, vision = self.embeddings()
                target = torch.tensor([0, 2])
                def loss(left, right):
                    result = model(left, right)
                    return F.cross_entropy(result['logits'], target) + result['relation_regularizer']
                result = model(text, vision, return_solver_state=True)
                if cap == 1.:
                    self.assertTrue(torch.all(result['solver_state']['step_size'] < cap))
                actual = F.cross_entropy(result['logits'], target) + result['relation_regularizer']
                actual.backward()
                step = .002
                with torch.no_grad():
                    high = text.clone()
                    low = text.clone()
                    high[0, 2] += step
                    low[0, 2] -= step
                    difference = (loss(high, vision) - loss(low, vision)) / (2 * step)
                error = abs(difference.item() - text.grad[0, 2].item())
                self.assertLess(error, 1e-4)
                print(f'FP32 unrolled derivative cap={cap}: absolute error={error:.3e}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
