"""Offline canonical inference invariants; four tensors, zero optimizer steps."""
import copy
import tempfile
import unittest
from pathlib import Path
import torch

from diverge_v2_helpers import configuration,encoders,batch
from diverge_v2.model import DIVERGEv2,principal_variant
from diverge_v2 import canonical,checkpoint
from diverge_v2.provenance import config_identity,source_manifest,write_csv


class CanonicalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(7)
        self.cfg,self.base=configuration()
        self.settings={'fp32_atol':1e-6,'fp32_rtol':1e-5,'amp_atol':.002,'amp_rtol':.002,'boundary_distance':1e-4}
        self.cfg['phase_b']={'literal_target_mass':True,'parity':self.settings}
        self.model=DIVERGEv2(self.cfg,self.base,principal_variant(self.cfg),encoders=encoders(self.base))
        self.model.configure_support([2,2]);self.model.configure_stage('joint');self.model.eval()
        for name in ('class_available','car_available','utility_available'):getattr(self.model.calibration,name).fill_(True)
        self.inputs=[batch()]

    def capture(self):
        return canonical.capture(self.model,self.inputs,self.base,torch.device('cpu'),adapt=True,role='development',threshold=.5)

    def test_canonical_native_and_chunked_full_and_cross_chunk_donor(self):
        records=self.capture()
        with torch.no_grad():
            encoded={k:torch.cat([self.model.encode_modalities(**{n:b[n] for n in ('input_ids','attention_mask','pixel_values')})[k] for b in self.inputs]) for k in ('text','vision')}
            output=canonical.classify(self.model,encoded,self.base,adapt=True)
            for i,row in enumerate(records):self.assertAlmostEqual(row['prob_1'],float(output['logits'].softmax(-1)[i,1]),places=7)
            self.base['training']['eval_batch_size']=1
            permutation=torch.tensor([1,0])
            chunked=canonical.classify(self.model,encoded,self.base,adapt=True,donor_indices=permutation)
            whole=self.model.classify_embeddings(encoded,adapt=True,donor_indices=permutation)
            torch.testing.assert_close(chunked['logits'],whole['logits'],atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(chunked['evidence']['targets'],whole['evidence']['targets'],atol=1e-7,rtol=1e-5)

    def test_parity_strict_decisions_inputs_threshold_and_roles(self):
        rows=self.capture();self.assertEqual(canonical.parity(rows,rows,self.settings)['status'],'passed')
        for key,value in [('input_sha256','wrong-stress-realization'),('target',1-int(rows[0]['target'])),('threshold',.49)]:
            changed=copy.deepcopy(rows);changed[0][key]=value
            self.assertEqual(canonical.parity(rows,changed,self.settings)['status'],'failed')
        changed=copy.deepcopy(rows);changed[0]['role']='test'
        with self.assertRaises(ValueError):canonical.parity(rows,changed,self.settings)
        edge=copy.deepcopy(rows);edge[0].update(prob_1=.5-1e-8,prediction=0)
        other=copy.deepcopy(edge);other[0].update(prob_1=.5+1e-8,prediction=1)
        result=canonical.parity(edge,other,self.settings)
        self.assertEqual(result['decision_disagreements'],1);self.assertEqual(result['status'],'failed')
        wrong=copy.deepcopy(rows);wrong[0]['prediction']=1-int(rows[0]['prediction'])
        self.assertEqual(canonical.parity(wrong,wrong,self.settings)['status'],'failed')

    def test_bundle_strict_reload_buffers_and_binding_no_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);rows=self.capture();write_csv(root/'development_predictions.csv',rows)
            source=source_manifest()['numerical_sha256']
            binding={'config_sha256':config_identity(self.cfg,self.base),'numerical_sha256':source,'roles_sha256':'fixture','run_id':'fixture'}
            payload={'binding':binding,'execution_source_sha256':source,'auxiliary':{'main_snapshot_sha256':checkpoint.main_snapshot(self.model)}}
            metadata=canonical.write_bundle(root,self.model,payload,{'threshold':.5,'epoch':2},self.cfg,self.base)
            self.assertFalse(metadata['resumable'])
            with torch.no_grad():self.model.calibration.car_intercept.add_(1.)
            canonical.load_bundle(root,self.model,expected_binding=binding,cfg=self.cfg,base=self.base)
            self.assertEqual(canonical.state_hash(self.model.state_dict()),metadata['state_sha256'])
            self.assertEqual(canonical.parity(rows,self.capture(),self.settings)['status'],'passed')
            canonical.write_bundle(root,self.model,payload,{'threshold':.5,'epoch':2},self.cfg,self.base)
            with self.assertRaises(ValueError):canonical.load_bundle(root,self.model,expected_binding={**binding,'roles_sha256':'wrong'})
            with self.assertRaises(ValueError):checkpoint.inspect(canonical.bundle_path(root),binding)
            saved=torch.load(canonical.bundle_path(root),weights_only=False)
            saved['model']['calibration.car_intercept'].add_(.1);torch.save(saved,canonical.bundle_path(root))
            with self.assertRaises(ValueError):canonical.load_bundle(root,self.model,expected_binding=binding)


if __name__=='__main__':unittest.main()
