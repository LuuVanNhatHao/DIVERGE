"""Declarative research plans and uncertainty on tiny synthetic records only."""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from bmrga.experiments.suite import create_plan, load_plan, variants
from bmrga.experiments.seed_statistics import seed_contrasts, write_seed_statistics, compare_split_mean_predictions,stratified_seed_intervals
from bmrga.utils.config import read_config


class DesignStatisticsTests(unittest.TestCase):
    def test_stratum_intervals_use_seeds_and_preserve_empty_group_metrics(self):
        rows=[{'variant':'full','seed':seed,'split':'test','group':'both_wrong','support':2,
               'accuracy':value,'macro_f1':None} for seed,value in ((7,.5),(13,.75))]
        values=stratified_seed_intervals(rows,strata=('split','group'),metrics=('accuracy','macro_f1'),confidence=.95)
        measured,empty=values
        self.assertEqual(measured['seed_count'],2);self.assertEqual(measured['mean'],.625)
        self.assertLess(measured['ci_lower'],measured['mean']);self.assertGreater(measured['ci_upper'],measured['mean'])
        self.assertEqual(measured['uncertainty_unit'],'training_seed');self.assertIsNone(empty['mean'])
        self.assertEqual(empty['seed_count'],0);self.assertIsNone(empty['ci_lower'])
        with self.assertRaisesRegex(ValueError,'Repeated seed'):
            stratified_seed_intervals(rows+rows[:1],strata=('split','group'),metrics=('accuracy',),confidence=.95)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='.design-statistics-', dir=ROOT/'outputs')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def settings(self):
        return {'enabled': True, 'reference': 'full', 'scopes': ['ood_mean'],
                'metrics': ['macro_f1'], 'confidence': .95, 'primary_controls': ['static', 'gating']}

    def summary(self):
        rows = []
        for seed, full, gap in ((7,.8,.1),(13,.85,.2),(42,.9,.3)):
            for variant, value in [('full',full), ('static',full-gap), ('gating',full-gap/10)]:
                for split in ('test2_bbc_dalle','test3_cnn_dalle','test4_bbc_sdxl','test5_cnn_sdxl'):
                    rows.append({'dataset':'mirage_news','data_protocol':'official','variant':variant,
                                 'seed':seed,'split':split,'macro_f1':value})
        return rows

    def test_custom_plan_seals_frozen_and_capacity_control_without_dataset_mutation(self):
        definitions = {'full': {}, 'frozen_static': {'model.freeze_text':True,
                       'model.freeze_vision':True,'model.geometry_mode':'static'},
                       'capacity_mlp': {'model.fusion_mode':'concat_mlp','model.fusion_hidden_dim':160}}
        plan = create_plan('config/archive/mirage_news_alignment.yaml', self.root/'suite', seeds=[42],
                           preset='custom', custom_variants=definitions)
        root, loaded = load_plan(self.root/'suite')
        self.assertEqual(plan, loaded)
        self.assertEqual(loaded['declared_design']['variants'], definitions)
        cfg = read_config(str(root/loaded['runs'][2]['config']))
        self.assertEqual(cfg['model']['fusion_hidden_dim'],160)
        self.assertEqual(cfg['data'],read_config('config/archive/mirage_news_alignment.yaml')['data'])

    def test_custom_design_rejects_path_budget_and_unknown_overrides(self):
        cfg = read_config('config/archive/mirage_news_alignment.yaml')
        for dotted in ('project.output_dir','data.root','training.epochs','model.misspelled_field'):
            with self.subTest(dotted=dotted), self.assertRaises(ValueError):
                variants(cfg,'custom',custom_variants={'full':{},'bad':{dotted:1}})
        with self.assertRaises(ValueError):
            variants(cfg,'custom',custom_variants={'full':{'model.metric_rank':8}})

    def test_yaml_sensitivity_has_margin_and_relation_proximal_interaction(self):
        cfg = read_config('config/archive/mirage_news_alignment.yaml')
        grid = {'geometry.margin_tolerance':[.03,.06,.12],
                'geometry.margin_stability_threshold':[.06,.12,.24],
                'geometry.relational_scale':[.05,.10], 'geometry.proximal_strength':[.5,1.]}
        choices = variants(cfg,'sensitivity',sensitivity_grid=grid,
                           sensitivity_interactions=[['geometry.relational_scale','geometry.proximal_strength']])
        self.assertTrue(any(overrides=={'geometry.margin_tolerance':.03} for _,overrides in choices))
        self.assertTrue(any(overrides=={'geometry.margin_stability_threshold':.24} for _,overrides in choices))
        self.assertTrue(any(overrides=={'geometry.relational_scale':.05,'geometry.proximal_strength':.5}
                            for _,overrides in choices))
        self.assertEqual(len({json.dumps(overrides,sort_keys=True) for _,overrides in choices}),len(choices))

    def test_seed_t_interval_and_holm_use_paired_seed_not_split_replicates(self):
        result = seed_contrasts(self.summary(),self.settings())
        static = next(row for row in result if row['control']=='static')
        self.assertEqual(static['paired_seeds'],3)
        self.assertAlmostEqual(static['delta_reference_minus_control'],.2)
        self.assertAlmostEqual(static['delta_sample_sd'],.1)
        self.assertAlmostEqual(static['p_paired_t'],.07417990022744858)
        self.assertAlmostEqual(static['p_holm'],.14835980045489716)
        self.assertLess(static['ci_lower'],0)
        self.assertGreater(static['ci_upper'],0)

    def test_single_seed_is_unavailable_and_incomplete_holm_family_stays_explicit(self):
        rows = [row for row in self.summary() if row['variant']!='gating' or row['seed']==42]
        result = seed_contrasts(rows,self.settings())
        gating = next(row for row in result if row['control']=='gating')
        self.assertEqual(gating['paired_seeds'],1)
        self.assertIsNone(gating['p_paired_t']); self.assertIsNone(gating['ci_lower'])
        self.assertTrue(all(row['p_holm'] is None for row in result))
        self.assertTrue(all(row['holm_status']=='incomplete_or_undefined_primary_family' for row in result))

    def test_empty_statistics_make_no_files_and_duplicate_seed_rows_fail(self):
        self.assertEqual(write_seed_statistics([],self.root/'empty',self.settings()),[])
        self.assertFalse((self.root/'empty').exists())
        rows = self.summary()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            seed_contrasts(rows+[copy.deepcopy(rows[0])],self.settings())
        result = write_seed_statistics(rows,self.root/'stats',self.settings())
        self.assertTrue((self.root/'stats/seed_statistics.csv').is_file())
        self.assertEqual(len(result),2)

    def predictions(self, path, *, checkpoint, predictions):
        records = []
        for split, values in predictions.items():
            for index, prediction in enumerate(values):
                target=index%2
                records.append({'dataset':'mirage_news','data_protocol':'official','run_name':checkpoint,
                    'seed':42,'checkpoint_sha256':checkpoint*64,'evaluation_id':checkpoint*64,
                    'geometry_mode':'bmrga','label_mapping':json.dumps({0:'real',1:'fake'}),
                    'threshold':.5,'threshold_source':'validation','split':split,'id':f'{split}-{index}',
                    'target':target,'prediction':prediction,'prob_0':.8 if prediction==0 else .2,
                    'prob_1':.8 if prediction==1 else .2,
                    'group_pair_sha256':hashlib.sha256(f'pair-{index}'.encode()).hexdigest()})
        with path.open('w',encoding='utf8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
        return path

    def test_group_bootstrap_estimates_equal_split_mean_not_pooled_f1(self):
        left=self.predictions(self.root/'left.csv',checkpoint='a',predictions={'test2_bbc_dalle':[0,1],
                              'test3_cnn_dalle':[1,0,1,0]})
        right=self.predictions(self.root/'right.csv',checkpoint='b',predictions={'test2_bbc_dalle':[1,0],
                              'test3_cnn_dalle':[0,1,0,1]})
        options={'split_names':['test2_bbc_dalle','test3_cnn_dalle'],
                 'group_column':'group_pair_sha256','iterations':100,'rng_seed':42}
        with contextlib.redirect_stderr(io.StringIO()):
            result=compare_split_mean_predictions([left],[right],**options)
            repeated=compare_split_mean_predictions([left],[right],**options)
        self.assertEqual(result['scope'],'equal_weight_split_mean')
        self.assertEqual(result['metrics'],repeated['metrics'])
        self.assertEqual(result['groups'],4)
        for metric in result['metrics']:
            self.assertAlmostEqual(metric['left'],.5)
            self.assertAlmostEqual(metric['right'],.5)
            self.assertAlmostEqual(metric['delta_left_minus_right'],0.)
        self.assertFalse(result['mcnemar']['available'])
        self.assertEqual(sorted(result['bootstrap']['stratum_group_counts'].values()),[2,2])


if __name__=='__main__':
    unittest.main(verbosity=2)
