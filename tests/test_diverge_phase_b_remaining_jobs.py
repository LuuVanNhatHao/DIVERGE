"""Eight-run command/approval checks: metadata only, no data or optimizer work."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import diverge_v2_phase_b as launcher
from diverge_v2.config import load
from diverge_v2 import phase_b,registry

JOBS=ROOT/'config/diverge_v2_phase_b_jobs'
EXPECTED=[f'{arm}__seed_{seed}' for arm in ('A0','A1','A10','A11') for seed in (7,42)]


def ids(argv):
    return [argv[i+1] for i,value in enumerate(argv) if value=='--run-id']


class RemainingJobsTests(unittest.TestCase):
    def setUp(self):
        self.cfg,self.base=load('config/diverge_v2_phase_b_compact_mirage_news.yaml')
        scratch=ROOT/'outputs/phase_b_local_tmp';scratch.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(prefix='remaining_jobs_',dir=scratch)
        self.addCleanup(temporary.cleanup);self.cfg['output_root']=temporary.name
        environment={'PHASE_B_CONFIG':'config/diverge_v2_phase_b_compact_mirage_news.yaml',
            'PHASE_B_DEVELOPMENT_APPROVAL':'unit_approval.json'}
        context=patch.dict('os.environ',environment);context.start();self.addCleanup(context.stop)

    def test_prepare_and_train_cover_exact_complement_of_geometry_runs(self):
        prepared=launcher.arguments(JOBS/'prepare_development_remaining.yaml')
        trained=launcher.arguments(JOBS/'train_development_remaining.yaml')
        self.assertEqual(prepared[0],'prepare-development');self.assertEqual(trained[0],'train')
        self.assertEqual(ids(prepared),EXPECTED);self.assertEqual(ids(trained),EXPECTED)
        self.assertIn('--resume',trained);self.assertNotIn('--accept',prepared)
        plan=registry.build_plan(self.cfg,self.base,'development')
        geometry={item['run_id'] for item in plan['runs'] if item['variant']['kind']=='geometry'}
        self.assertEqual(len(geometry),16);self.assertFalse(geometry&set(EXPECTED))
        self.assertEqual(geometry|set(EXPECTED),{item['run_id'] for item in plan['runs']})

    def test_missing_approval_variable_rejected_before_dispatch(self):
        with patch.dict('os.environ',{'PHASE_B_DEVELOPMENT_APPROVAL':''}):
            with self.assertRaisesRegex(ValueError,'PHASE_B_DEVELOPMENT_APPROVAL'):
                launcher.arguments(JOBS/'train_development_remaining.yaml')

    def test_original_sixteen_run_approval_rejected_before_training(self):
        proposal=phase_b.prepare_development(self.cfg,self.base)
        response=phase_b.record_approval(self.cfg,self.base,proposal['request_file'],
            'UNIT FIXTURE','Unit approval guard fixture; no experimental execution',True)
        with patch('diverge_v2.controller.execute',side_effect=AssertionError('No training allowed')):
            with self.assertRaisesRegex(ValueError,'Unapproved development rerun scope'):
                phase_b.execute(self.cfg,self.base,'development',run_ids=EXPECTED,
                    approval=response['approval_file'],resume=True)

    def test_exact_eight_run_approval_dispatches_only_those_ids_with_resume(self):
        proposal=phase_b.prepare_development(self.cfg,self.base,EXPECTED)
        self.assertEqual(proposal['request']['scope']['run_ids'],EXPECTED)
        self.assertFalse(proposal['request']['scope']['official_test_authorized'])
        response=phase_b.record_approval(self.cfg,self.base,proposal['request_file'],
            'UNIT FIXTURE','Unit scope dispatch fixture; controller mocked, no experiment',True)
        with patch('diverge_v2.controller.execute',return_value={'runs':[]}) as execute:
            phase_b.execute(self.cfg,self.base,'development',run_ids=EXPECTED,
                approval=response['approval_file'],resume=True)
        self.assertEqual(execute.call_args.kwargs['run_ids'],EXPECTED)
        self.assertTrue(execute.call_args.kwargs['resume'])
        self.assertFalse(execute.call_args.kwargs['evaluate'])

    def test_shipped_approval_template_still_requires_explicit_acceptance(self):
        from tools.diverge_core.common import read_yaml
        self.assertIs(read_yaml(JOBS/'approve.yaml')['options']['accept'],False)


if __name__=='__main__':unittest.main()
