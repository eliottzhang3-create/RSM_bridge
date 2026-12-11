"""Independent original training boundaries/codas, true matched-waveform silence and gate entry."""
import contextlib
import copy
import io
from pathlib import Path
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_mmar_silence_restore import config,arguments,runtime,metrics,selection,analyze
import test_samsone356m_loop_adqa_mmar_analysis as old
import test_samsone356m_mmar_option_gate as gate_case
import test_samsone356m_s2_concat_gate_eval as gates
import test_samsone_eval as native_tests
ROOT=Path(__file__).resolve().parents[1]


def setup():
    torch.manual_seed(1234);obj=old.obj_for('loop');r=gate_case.record(obj);s=gate_case.value(obj,r)
    n={k:v.clone() for k,v in s.items()};n['inputs_embeds'][:,1:51]+=torch.randn_like(n['inputs_embeds'][:,1:51])*.7
    return obj,r,n,s


def independent(engine,v,r,c=None,donor=None):
    from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
    from transformers.models.llama.modeling_llama import LlamaModel
    ref=copy.copy(engine.decoder);ref.__class__=RecurrentDecoder;ref.config=copy.deepcopy(ref.config);ref.config.use_cache=False
    anchors={};calls=[]
    def front(_m,args,out):
        if c is not None and c['entry']==0:
            out=out.clone();out[:,1:51]=donor[0][:,1:51]
        anchors[0]=out.clone();return out
    def gate(_m,args,out):
        t=len(calls)+1;calls.append(t)
        if c is not None and c['entry']==t:
            out=out.clone();out[:,1:51]=donor[t][:,1:51]
        anchors[t]=out.clone();return out
    hooks=[ref.layers[12].register_forward_hook(front),ref.shared_gate.register_forward_hook(gate)]
    try:
        with torch.inference_mode():native=engine.lm.lm_head(ref(**v,use_cache=False).last_hidden_state[:,-1])[0]
    finally:
        for h in hooks:h.remove()
    tail=copy.copy(engine.decoder);tail.__class__=LlamaModel;tail._modules=dict(engine.decoder._modules)
    tail.layers=torch.nn.ModuleList(list(engine.decoder.layers)[25:]);tail.config=copy.deepcopy(ref.config);tail.config.num_hidden_layers=7
    names=config.EXITS if c is None else c['exits']
    with torch.inference_mode():
        z=torch.stack([engine.lm.lm_head(tail(inputs_embeds=anchors[int(e[1:])],attention_mask=v['attention_mask'],use_cache=False).last_hidden_state[:,-1])[0] for e in names])
    torch.testing.assert_close(z[-1],native,rtol=2e-5,atol=2e-6);return z.numpy(),anchors


class RealModel(unittest.TestCase):
    def test_both_baselines_all_four_restore_arms_all_exits_against_independent_training_codas(self):
        obj,r,nv,sv=setup();engine=runtime.Runtime(obj);before=runtime.state_digest(obj.model)
        normal=engine.clean(nv,r,controls=True);silent=engine.clean(sv,r,controls=True)
        nz,ns=independent(engine,nv,r);sz,ss=independent(engine,sv,r)
        np.testing.assert_allclose(normal['logits'],nz,rtol=2e-5,atol=2e-6);np.testing.assert_allclose(silent['logits'],sz,rtol=2e-5,atol=2e-6)
        for t in range(4):torch.testing.assert_close(normal['states'][t],ns[t],rtol=2e-5,atol=2e-6)
        for c in config.conditions():
            z,a=engine.restore(normal,silent,r,c,controls=True);want,states=independent(engine,sv,r,c,ns)
            np.testing.assert_allclose(z,want,rtol=2e-5,atol=2e-6);self.assertEqual(a['scientific_status'],'READY')
            self.assertEqual(a['entry']['positions'],list(range(1,51)));self.assertEqual(a['entry']['anchor'],'H'+str(c['entry']))
            for e in c['exits']:
                self.assertTrue(a['state_comparisons'][e]['audio_matches_donor']['exact'])
                if c['id']=='R_tail':self.assertEqual(a['state_comparisons'][e]['options']['relative_delta_to_silent'],0.)
                else:self.assertGreater(a['state_comparisons'][e]['options']['relative_delta_to_silent'],0.)
            other=[0,51,*range(52,r['readout']+1)]
            self.assertTrue(torch.equal(states[c['entry']][:,other],ss[c['entry']][:,other]))
        self.assertEqual(before,runtime.state_digest(obj.model));engine.verify()
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_patched_gate_previous_negative_control_and_total261_formal_blocks(self):
        obj,r,nv,sv=setup();engine=runtime.Runtime(obj);blocks=[];heads=[];gates_seen=[]
        hooks=[l.register_forward_pre_hook(lambda *_:blocks.append(1)) for l in engine.decoder.layers]
        hooks.extend([engine.lm.lm_head.register_forward_hook(lambda *_:heads.append(1)),engine.decoder.shared_gate.linear.register_forward_hook(lambda *_:gates_seen.append(1))])
        try:
            n=engine.clean(nv,r);s=engine.clean(sv,r)
            for c in config.conditions():engine.restore(n,s,r,c)
        finally:
            for h in hooks:h.remove()
        self.assertEqual((len(blocks),len(heads),len(gates_seen)),(261,13,12))
        entry=s['states'][1].clone();entry[:,1:51]=n['states'][1][:,1:51]
        with torch.inference_mode():
            candidate=entry
            for k in range(14,26):candidate=engine._block(candidate,k,s['context'])
            correct=engine.decoder.shared_gate(candidate,entry);wrong=engine.decoder.shared_gate(candidate,s['states'][1])
        self.assertTrue(torch.equal(correct[:,1:51],n['states'][2][:,1:51]));self.assertFalse(torch.equal(wrong[:,1:51],n['states'][2][:,1:51]))
        self.assertGreater(float((correct-wrong).abs().max()),1e-4)

    def test_GT_blindness_and_failure_hook_cleanup(self):
        obj,r,nv,sv=setup();engine=runtime.Runtime(obj);n=engine.clean(nv,r);s=engine.clean(sv,r)
        for c in config.conditions():
            z,_=engine.restore(n,s,r,c);blind,_=engine.restore(n,s,dict(r,gold_slots=[0],gold_index=0,answer='NEVER_FEED'),c)
            np.testing.assert_array_equal(z,blind)
        with patch.object(engine.decoder.layers[0],'forward',side_effect=RuntimeError('reference injected')):
            with self.assertRaises(RuntimeError):engine.restore(n,s,r,config.conditions()[1],controls=True)
        with patch.object(engine.decoder.shared_gate.linear,'forward',side_effect=RuntimeError('gate injected')):
            with self.assertRaises(RuntimeError):engine.restore(n,s,r,config.conditions()[1])
        engine.restore(n,s,r,config.conditions()[1],controls=True)
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_public_short_stereo_and_long_WAV_silence_preserves_exact_native_mask(self):
        import soundfile as sf
        obj,r,_,_=setup();engine=runtime.Runtime(obj)
        with old.temporary() as temp:
            folder=Path(temp)
            sf.write(folder/'short.wav',np.stack([np.sin(np.arange(800)/17),np.cos(np.arange(800)/11)],1),8000,subtype='PCM_16')
            sf.write(folder/'long.wav',np.sin(np.arange(500000)/41),16000,subtype='PCM_16')
            actual=[];original=obj.feature_extractor.forward
            def observed(x,mask):actual.append((x.clone(),mask.clone()));return original(x,mask)
            for filename in ('short.wav','long.wav'):
                record=dict(r,audio={'path':str(folder/filename)});calls=[];h=obj.model.audio_encoder.register_forward_hook(lambda *_:calls.append(1))
                try:
                    with patch.object(obj.feature_extractor,'forward',side_effect=observed):n,s,a=engine.prefix_pair(types.SimpleNamespace(audio_root=folder),record)
                finally:h.remove()
                x,m=actual[-2];zero,sm=actual[-1]
                self.assertTrue(bool((zero==0).all()));self.assertGreater(float(x.abs().sum()),0.);self.assertTrue(torch.equal(m,sm));self.assertEqual(len(calls),2)
                self.assertEqual(a['normal']['mask_sha256'],a['silent']['mask_sha256']);self.assertNotIn('frontend_mask',n)
                self.assertEqual(a['normal']['valid_samples'],1600 if filename=='short.wav' else 480000)
                other=[0,51,*range(52,r['readout']+1)];self.assertTrue(torch.equal(n['inputs_embeds'][:,other],s['inputs_embeds'][:,other]))
            with patch.object(obj.feature_extractor,'forward',side_effect=RuntimeError('frontend injected')):
                with self.assertRaises(RuntimeError):engine.prefix_pair(types.SimpleNamespace(audio_root=folder),record)
            self.assertNotIn('generate',engine.lm.__dict__);self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_strict_actual_schema2_restores_learned_gate_and_all_parameters(self):
        from samsone356m_s2_concat_gate_eval import runtime as backend
        from samsone356m_s2_l14_25x3_concat_gate import model
        base=old.obj_for('full');initial=copy.deepcopy(base);wrapped=model.TrainingModel(base.model);gates.learned_gate(base.model.text_model.model.model)
        payload=gates.actual_payload(wrapped,init_sha='original');a=arguments.parse(['mmar'])
        with old.temporary() as temp:
            path=Path(temp)/'model--step-12789.ckpt';torch.save(payload,path);a.checkpoint=path
            with patch.object(backend.native,'construct',return_value=(initial,dict(native_tests.MODEL,checkpoint_sha256='original'))),contextlib.redirect_stdout(io.StringIO()):engine,audit=runtime.construct(a,'cpu')
            self.assertTrue(audit['s2_restore']['strict_load']);self.assertFalse(audit['s2_restore']['optimizer_restored'])
            for name,v in engine.instance.model.state_dict().items():self.assertTrue(torch.equal(v,payload['state_dict']['audio_lm.'+name]))


class Statistics(unittest.TestCase):
    def test_selection_no_probability_gap_filter_and_true_early_repair_denominators(self):
        r=dict(candidate_token_ids=[0,1,2,3],gold_slots=[0])
        normal=metrics.actual(np.log([.26,.25,.25,.24]),r);silent=metrics.actual(np.log([.49,.51,1e-20,1e-20]),r)
        self.assertTrue(normal['correct']);self.assertFalse(silent['correct']);self.assertLess(normal['gold_probability'],silent['gold_probability'])
        self.assertTrue(selection.eligible(dict(normal_T3=normal,silent_T3=silent)))
        a=[dict(correct=x,predicted_slot=i) for i,x in enumerate((True,False,False,True))]
        b=[dict(correct=x,predicted_slot=i+1) for i,x in enumerate((True,True,False,False))]
        out=analyze.recovery(a,b);self.assertEqual((out['genuine_repair_denominator'],out['harm_denominator']),(2,2))
        self.assertEqual((out['fixed_cohort_accuracy'],out['genuine_repair_rate'],out['harm_rate']),(.5,.5,.5))
        self.assertIsNone(analyze.recovery(a[:1],a[:1])['genuine_repair_rate']);self.assertIsNone(analyze.recovery([],[])['fixed_cohort_accuracy'])
        empty=analyze.intervals({'empty':[]},0,10000);self.assertIsNone(empty['empty']['mean'])
        ci=analyze.intervals({'x':[1,2,3],'paired':[3,4,5],'undefined':[None]*3},3,10000)
        np.testing.assert_allclose(np.array(ci['paired']['ci95'])-ci['x']['ci95'],[2,2]);self.assertEqual(ci['undefined']['n'],0)


if __name__=='__main__':unittest.main()
