"""Real native coda numerics plus independent mathematical identities and failure cases."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_adqa_logit_decomposition import arguments,config,inputs,runtime,metrics,analyze
import test_samsone356m_loop_adqa_mmar_analysis as old
import test_samsone356m_s2_concat_gate_eval as gates
import test_samsone_eval as native_tests

ROOT=Path(__file__).resolve().parents[1]


def record(obj,choices=None):return inputs.describe(obj,[old.sample(choices)])[0]


class Mathematics(unittest.TestCase):
    def setUp(self):self.r=dict(candidate_token_ids=[0,1,2],gold_slots=[1])

    def check_algebra(self,tr):
        for e in tr['effects'].values():
            if e:
                self.assertAlmostEqual(e['radius_shapley']+e['direction_shapley'],e['actual_delta'],places=13)
                self.assertAlmostEqual(e['radius_only']+e['direction_only']+e['interaction'],e['actual_delta'],places=13)
                self.assertAlmostEqual(e['radius_shapley'],e['radius_only']+.5*e['interaction'],places=13)

    def test_offset_invariance_pure_scaling_and_positive_argmax(self):
        x=np.array([2.,-1.,-1.]);y=3*x
        tr=metrics.transition(x,y,self.r,1,2);shift=metrics.transition(x+100.,y-200.,self.r,1,2)
        self.assertEqual(tr['geometry'],shift['geometry']);self.check_algebra(tr)
        self.assertAlmostEqual(tr['geometry']['alpha'],3.);self.assertEqual(tr['geometry']['projection_group'],'projection_amplified_alpha_gt1')
        for key,e in tr['effects'].items():
            self.assertAlmostEqual(e['direction_shapley'],0.,places=13)
            self.assertAlmostEqual(e['interaction'],0.,places=13)
            self.assertAlmostEqual(e['radius_shapley'],e['actual_delta'],places=13)
        self.assertEqual(tr['corners']['ts']['predicted_slot'],tr['corners']['ss']['predicted_slot'])
        self.assertNotEqual(tr['vocabulary_geometry']['raw'],shift['vocabulary_geometry']['raw'])

    def test_rotation_interaction_and_signed_projection_counterexamples(self):
        tr=metrics.transition([2,-1,-1],[-1,2,-1],self.r,1,2);self.check_algebra(tr)
        for e in tr['effects'].values():self.assertAlmostEqual(e['radius_shapley'],0.)
        x=np.array([1,-1,0.])/math.sqrt(2);orth=np.array([1,1,-2.])/math.sqrt(6)
        y=2*(.4*x+math.sqrt(.84)*orth);g=metrics.geometry(x,y)
        self.assertAlmostEqual(g['alpha'],.8);self.assertAlmostEqual(g['radius_ratio'],2.)
        self.assertEqual(g['projection_group'],'positive_projection_alpha_le1');self.assertEqual(g['scale_group'],'expanded')
        a=metrics.geometry(x,math.cos(math.radians(10))*x+math.sin(math.radians(10))*orth)
        b=metrics.geometry(x,math.cos(math.radians(170))*x+math.sin(math.radians(170))*orth)
        self.assertAlmostEqual(a['relative_residual'],b['relative_residual']);self.assertGreater(a['alpha'],0);self.assertLess(b['alpha'],0)
        same=metrics.transition([2,1,-3],[2,-3,1],self.r,1,2)
        self.assertLess(same['geometry']['alpha'],0);self.assertFalse(same['top1_changed'])
        mixed=metrics.transition([2,1,-3],[-2,4,-2],self.r,1,2);self.check_algebra(mixed)
        self.assertGreater(abs(mixed['effects']['entropy_normalized']['interaction']),1e-3)

    def test_duplicate_gold_two_margins_empty_slots_and_vocab_leakage(self):
        r=dict(candidate_token_ids=[0,None,2,3],gold_slots=[0,2]);z=np.array([2.,-10.,2.,2.5,-10.])
        a=metrics.actual(z,r);self.assertFalse(a['correct']);self.assertLess(a['margin_top1'],0);self.assertGreater(a['margin_set'],0)
        self.assertAlmostEqual(a['gold_probability'],1/(1+math.exp(-a['margin_set'])))
        self.assertAlmostEqual(a['nll_conditional'],np.logaddexp(0,-a['margin_set']))
        self.assertNotIn(1,a['valid_slots']);z[4]=50.;b=metrics.actual(z,r)
        self.assertEqual(a['nll_conditional'],b['nll_conditional']);self.assertGreater(b['nll_full_vocab'],a['nll_full_vocab'])
        self.assertAlmostEqual(b['nll_full_vocab'],b['nll_conditional']-b['log_label_mass'])
        tr=metrics.transition(np.array([2.,-10.,2.,2.5,-10.]),z,r,1,2)
        self.assertAlmostEqual(tr['leakage']['nll_full_delta'],tr['leakage']['leakage_delta'])
        self.assertAlmostEqual(tr['leakage']['nll_conditional_delta'],0.)
        zero=metrics.actual(np.array([-1e5,0.,-2e5,1e5,3e5]),r)
        self.assertEqual(zero['gold_probability_full_vocab'],0.);self.assertTrue(math.isfinite(zero['nll_full_vocab']))

    def test_zero_norm_binary_degeneracy_and_no_epsilon_fabrication(self):
        for a,b in (([1,1,1],[1,2,3]),([1,2,3],[1,1,1]),([1,1,1],[2,2,2])):
            tr=metrics.transition(a,b,self.r,1,2)
            self.assertFalse(tr['geometry']['defined']);self.assertIsNone(tr['corners']['ts']);self.assertEqual(tr['effects'],{})
            json.dumps(tr,allow_nan=False)
        r=dict(candidate_token_ids=[0,1],gold_slots=[0])
        same=metrics.transition([1,0],[10,-1],r,1,2);reverse=metrics.transition([1,0],[-1,10],r,1,2)
        self.assertAlmostEqual(same['geometry']['cosine'],1.);self.assertAlmostEqual(reverse['geometry']['cosine'],-1.)
        self.assertEqual(metrics.conditional([0,0],r)['top1_ties'],[0,1])

    def test_joint_bootstrap_pairing_missing_geometry_and_default10000(self):
        x=np.array([[1,2,np.nan],[3,4,np.nan],[5,6,np.nan]],dtype=float)
        a=analyze.bootstrap(x,10000);b=analyze.bootstrap(x,10000);self.assertEqual(a,b)
        self.assertAlmostEqual(a[1]['mean']-a[0]['mean'],1.)
        np.testing.assert_allclose(np.array(a[1]['ci95'])-np.array(a[0]['ci95']),[1,1])
        self.assertEqual(a[2]['n'],0);self.assertIsNone(a[2]['mean']);self.assertIsNone(a[2]['ci95'])


class RealModel(unittest.TestCase):
    def test_all_three_postgate_exits_against_independent_original_training_and_codas(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
        torch.manual_seed(1234);obj=old.obj_for('loop');engine=runtime.Runtime(obj);r=record(obj)
        value=dict(inputs_embeds=torch.randn(1,r['readout']+1,engine.lm.config.hidden_size),attention_mask=torch.ones(1,r['readout']+1,dtype=torch.long))
        before=runtime.state_digest(obj.model);heads=[];norms=[];blocks=[];gates_seen=[]
        handles=[engine.lm.lm_head.register_forward_hook(lambda *_:heads.append(1)),engine.decoder.norm.register_forward_hook(lambda *_:norms.append(1)),
                 engine.decoder.shared_gate.register_forward_hook(lambda *_:gates_seen.append(1))]
        for i,layer in enumerate(engine.decoder.layers):handles.append(layer.register_forward_pre_hook(lambda _m,_v,i=i:blocks.append(i+1)))
        z,audit=engine.extract(value,r)
        for handle in handles:handle.remove()
        self.assertEqual((len(blocks),len(gates_seen),len(norms),len(heads)),(70,3,3,3));self.assertEqual(z.shape,(3,34111));self.assertEqual(z.dtype,np.float32)
        self.assertEqual(blocks,list(config.SCHEDULE)+list(range(26,33))*3)
        anchors=[];candidates=[]
        handle=engine.decoder.shared_gate.register_forward_hook(lambda _m,args,out:(anchors.append(out.clone()),candidates.append(args[0].clone())) and None)
        ref=copy.copy(engine.decoder);ref.__class__=RecurrentDecoder;ref.config=copy.deepcopy(ref.config);ref.config.use_cache=False
        with torch.inference_mode():native=engine.lm.lm_head(ref(**value,use_cache=False).last_hidden_state[:,-1])[0]
        handle.remove()
        tail=copy.copy(engine.decoder);tail.__class__=LlamaModel;tail._modules=dict(engine.decoder._modules)
        tail.layers=torch.nn.ModuleList(list(engine.decoder.layers)[25:]);tail.config=copy.deepcopy(engine.decoder.config);tail.config.num_hidden_layers=7;tail.config.use_cache=False
        with torch.inference_mode():
            for i,h in enumerate(anchors):
                want=engine.lm.lm_head(tail(inputs_embeds=h,attention_mask=value['attention_mask'],use_cache=False).last_hidden_state[:,-1])[0]
                np.testing.assert_allclose(z[i],want.numpy(),rtol=2e-5,atol=2e-6)
            candidate=engine.lm.lm_head(tail(inputs_embeds=candidates[0],attention_mask=value['attention_mask'],use_cache=False).last_hidden_state[:,-1])[0]
            self.assertGreater(float((candidate-torch.from_numpy(z[0])).abs().max()),1e-4)
        np.testing.assert_allclose(z[2],native.numpy(),rtol=2e-5,atol=2e-6)
        again,checks=engine.extract(value,dict(r,gold_slots=[0],answer='NOT_AN_INPUT'),controls=True)
        np.testing.assert_array_equal(z,again);self.assertEqual(checks['scientific_status'],'READY')
        self.assertEqual(before,runtime.state_digest(obj.model));engine.verify()
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_public_wav_once_native_prompt_and_exception_cleanup(self):
        import soundfile as sf
        obj=old.obj_for('loop');engine=runtime.Runtime(obj);r=record(obj,['','blue','rain'])
        with old.temporary() as temp:
            folder=Path(temp);sf.write(folder/'audio.wav',np.sin(np.arange(4000)/31),8000,subtype='PCM_16')
            a=types.SimpleNamespace(audio_root=folder);r=dict(r,audio_relative='audio.wav');calls=[]
            handle=obj.model.audio_encoder.register_forward_hook(lambda *_:calls.append(1))
            value=engine.prefix(a,r);handle.remove();self.assertEqual(len(calls),1)
            self.assertTrue(r['prompt_normalized'].endswith(' answer: '));self.assertIsNone(r['candidate_token_ids'][0]);self.assertNotIn('generate',engine.lm.__dict__)
            with patch.object(engine.decoder.layers[20],'forward',side_effect=RuntimeError('injected')):
                with self.assertRaises(RuntimeError):engine.extract(value,r)
            z,_=engine.extract(value,r);self.assertTrue(np.isfinite(z).all())
            self.assertTrue(all(not m._forward_hooks for m in obj.model.modules()))

    def test_new_strict_construct_restores_actual_schema2_payload(self):
        from samsone356m_s2_concat_gate_eval import runtime as backend
        from samsone356m_s2_l14_25x3_concat_gate import model
        base=old.obj_for('full');initial=copy.deepcopy(base);wrapped=model.TrainingModel(base.model);gates.learned_gate(base.model.text_model.model.model)
        payload=gates.actual_payload(wrapped,init_sha='original');a=arguments.parse(['adqa'])
        with old.temporary() as temp:
            path=Path(temp)/'model--step-12789.ckpt';torch.save(payload,path);a.checkpoint=path
            with patch.object(backend.native,'construct',return_value=(initial,dict(native_tests.MODEL,checkpoint_sha256='original'))),contextlib.redirect_stdout(io.StringIO()):
                engine,audit=runtime.construct(a,'cpu')
            self.assertTrue(audit['s2_restore']['strict_load']);self.assertEqual(audit['s2_restore']['step'],12789);self.assertFalse(audit['s2_restore']['optimizer_restored'])
            for n,v in engine.instance.model.state_dict().items():self.assertTrue(torch.equal(v,payload['state_dict']['audio_lm.'+n]))
            engine.verify()
