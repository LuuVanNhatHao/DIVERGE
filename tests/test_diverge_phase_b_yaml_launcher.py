"""YAML command adapter checks; zero data samples or optimizer steps."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools import diverge_v2_phase_b as launcher


class YamlLauncherTests(unittest.TestCase):
    def setUp(self):
        scratch=ROOT/'outputs/phase_b_local_tmp';scratch.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(prefix='yaml_job_',dir=scratch)
        self.addCleanup(self.temporary.cleanup);self.path=Path(self.temporary.name)/'job.yaml'
        self.model='config/diverge_v2_phase_b_mirage_news.yaml'

    def job(self,action='plan',phase='development',**options):
        document={'schema_version':1,'mechanism':launcher.JOB_MECHANISM,'config':self.model,
            'action':action,'phase':phase,'options':options}
        self.path.write_text(json.dumps(document),encoding='utf8')
        return self.path

    def test_model_yaml_audits_once_without_training(self):
        with patch.object(launcher,'dispatch',return_value=0) as execute:
            self.assertEqual(launcher.main([self.model]),0)
        argv=execute.call_args.args[0]
        self.assertEqual(argv[0],'audit');self.assertEqual(execute.call_count,1)

    def test_training_scope_and_resume_are_forwarded_without_shell(self):
        argv=launcher.arguments(self.job('train',run_ids=['A6__seed_7'],seeds=[7],resume=True,approval='receipt.json'))
        self.assertEqual(argv[0],'train');self.assertIn('--resume',argv)
        self.assertEqual(argv[argv.index('--run-id')+1],'A6__seed_7')
        self.assertEqual(argv[argv.index('--approval')+1],'receipt.json')

    def test_unknown_keys_action_and_option_rejected(self):
        for options in ({'actions':['train','evaluate']},{'resume':'false'},{'run_ids':[]},{'seeds':[True]}):
            with self.subTest(options=options),self.assertRaises(ValueError):launcher.arguments(self.job('train',**options))
        with self.assertRaises(ValueError):launcher.arguments(self.job('run-evaluate'))

    def test_false_flags_never_enable_approval_or_remote_access(self):
        argv=launcher.arguments(self.job('approve',accept=False))
        self.assertNotIn('--accept',argv)
        with self.assertRaisesRegex(ValueError,'remote-only'):
            launcher.main([str(self.job('audit-phase-a',remote_verification=False))])

    def test_development_cannot_dispatch_official_evaluation(self):
        for action in ('evaluate','diagnostics','authorize-evaluation','prepare-evaluation'):
            with self.subTest(action=action),self.assertRaisesRegex(ValueError,'phase core'):
                launcher.arguments(self.job(action))

    def test_environment_variables_are_explicit_and_not_shell_expanded(self):
        path=self.job('train',approval='${PHASE_B_TEST_APPROVAL}')
        with patch.dict('os.environ',{},clear=True):
            with self.assertRaisesRegex(ValueError,'PHASE_B_TEST_APPROVAL'):launcher.arguments(path)
        with patch.dict('os.environ',{'PHASE_B_TEST_APPROVAL':'literal $(not-executed).json'}):
            argv=launcher.arguments(path)
        self.assertIn('literal $(not-executed).json',argv)

    def test_default_config_and_explicit_compact_profile(self):
        path=ROOT/'config/diverge_v2_phase_b_jobs/preflight_development.yaml'
        with patch.dict('os.environ',{'PHASE_B_CONFIG':''}):default=launcher.arguments(path)
        with patch.dict('os.environ',{'PHASE_B_CONFIG':'config/diverge_v2_phase_b_compact_mirage_news.yaml'}):
            compact=launcher.arguments(path)
        self.assertTrue(default[default.index('--config')+1].endswith('diverge_v2_phase_b_mirage_news.yaml'))
        self.assertTrue(compact[compact.index('--config')+1].endswith('diverge_v2_phase_b_compact_mirage_news.yaml'))
        self.assertEqual(default[0],compact[0]);self.assertNotIn('--accept',compact)

    def test_real_missing_development_approval_rejected_before_encoders(self):
        with patch('diverge_v2.model.DIVERGEv2.__init__',side_effect=AssertionError('No encoder initialization')):
            with self.assertRaisesRegex(ValueError,'approval is missing'):
                launcher.main([str(self.job('train',approval=str(Path(self.temporary.name)/'absent.json')))])

    def test_duplicate_yaml_keys_rejected(self):
        self.path.write_text('schema_version: 1\nschema_version: 2\n',encoding='utf8')
        with self.assertRaises(ValueError):launcher.arguments(self.path)

    def test_only_one_positional_yaml_argument(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):launcher.main([self.model,'--resume'])

    def test_all_shipped_jobs_parse_without_execution(self):
        environment={key:'fixture' for key in ('PHASE_A_RESULTS','PHASE_B_CANDIDATE','PHASE_B_REQUEST',
            'PHASE_B_RESEARCHER','PHASE_B_RATIONALE','PHASE_B_DEVELOPMENT_APPROVAL',
            'PHASE_B_REPLAY_APPROVAL','PHASE_B_SELECTION_APPROVAL','PHASE_B_EVALUATION_APPROVAL')}
        environment['PHASE_B_CANDIDATE']='A7'
        environment['PHASE_B_CORE_ARCHIVE_ROOT']='fixture_archive'
        with patch.dict('os.environ',environment),patch.object(launcher,'dispatch',side_effect=AssertionError('No execution')):
            paths=list((ROOT/'config/diverge_v2_phase_b_jobs').glob('*.yaml'))
            self.assertGreaterEqual(len(paths),15)
            for path in paths:
                with self.subTest(job=path.name):self.assertIn(launcher.arguments(path)[0],launcher.OPTIONS)


if __name__=='__main__':unittest.main()
