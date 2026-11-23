"""Intervention isolation includes weights, trainability and solver settings."""
import copy
from pathlib import Path
import sys
import unittest
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from bmrga.engine.interventions import fixed_head_state


class InterventionStateTests(unittest.TestCase):
    def test_in_place_parameter_data_mutation_is_rejected_and_restored(self):
        head=nn.Linear(2,2);head.radius=.45
        before={key:value.clone() for key,value in head.state_dict().items()}
        identities={key:id(value) for key,value in head.named_parameters()}
        with self.assertRaisesRegex(RuntimeError,'original state restored'):
            with fixed_head_state(head):head.weight.data.add_(1.)
        for key,value in head.state_dict().items():torch.testing.assert_close(value,before[key])
        self.assertEqual(identities,{key:id(value) for key,value in head.named_parameters()})

    def test_scalar_setting_freeze_dtype_and_replaced_parameter_are_restored(self):
        for mutation in ('setting','freeze','dtype','replacement'):
            with self.subTest(mutation=mutation):
                head=nn.Linear(2,2);head.radius=.45;original=head.weight;before=head.weight.detach().clone()
                with self.assertRaisesRegex(RuntimeError,'original state restored'):
                    with fixed_head_state(head):
                        if mutation=='setting':head.radius=0.
                        elif mutation=='freeze':head.weight.requires_grad_(False)
                        elif mutation=='dtype':head.half()
                        else:head.weight=nn.Parameter(torch.ones_like(head.weight))
                self.assertIs(head.weight,original);self.assertTrue(head.weight.requires_grad)
                self.assertEqual(head.radius,.45);torch.testing.assert_close(head.weight,before)

    def test_ordinary_forward_and_unrelated_exception_preserve_head(self):
        head=nn.Linear(2,2)
        with fixed_head_state(head):self.assertEqual(tuple(head(torch.ones(2,2)).shape),(2,2))
        with self.assertRaisesRegex(ValueError,'original error'):
            with fixed_head_state(head):raise ValueError('original error')


if __name__=='__main__':unittest.main()
