"""Real learned Loop32/56, independent original training/codas and selective boundary tests."""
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
from samsone356m_mmar_option_gate import config,arguments,runtime,metrics,analyze
import test_samsone356m_loop_mmar_knockout as previous
import test_samsone356m_loop_adqa_mmar_analysis as old
import test_samsone356m_s2_concat_gate_eval as gates
import test_samsone_eval as native_tests

ROOT=Path(__file__).resolve().parents[1]


def record(obj,index=0):
    r=previous.record(obj,index);r.update(row_index=index,gold_slots=[r['gold_index']])
    r['record_sha256']=common.sha({k:v for k,v in r.items() if k!='record_sha256'});return r


def value(obj,r):
    v=previous.value(obj,r);return dict(inputs_embeds=v['prefix'],attention_mask=v['mask'])


def original_exits(engine,v,r,condition):
    from transformers.models.llama.modeling_llama import LlamaModel
    from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
    ref=copy.copy(engine.decoder);ref.__class__=RecurrentDecoder;ref.config=copy.deepcopy(ref.config);ref.config.use_cache=False
    anchors=[]
    def clamp(_module,args,out):
        t=len(anchors)+1
        if t not in condition['kept_updates']:
            out=out.clone();out[:,r['option_union']]=args[1][:,r['option_union']]
        anchors.append(out.clone());return out
    hook=ref.shared_gate.register_forward_hook(clamp)
    try:
        with torch.inference_mode():native=engine.lm.lm_head(ref(**v,use_cache=False).last_hidden_state[:,-1])[0]
    finally:hook.remove()
    tail=copy.copy(engine.decoder);tail.__class__=LlamaModel;tail._modules=dict(engine.decoder._modules)
    tail.layers=torch.nn.ModuleList(list(engine.decoder.layers)[25:]);tail.config=copy.deepcopy(engine.decoder.config);tail.config.num_hidden_layers=7;tail.config.use_cache=False
    with torch.inference_mode():
        z=torch.stack([engine.lm.lm_head(tail(inputs_embeds=h,attention_mask=v['attention_mask'],use_cache=False).last_hidden_state[:,-1])[0] for h in anchors])
    torch.testing.assert_close(z[2],native,rtol=2e-5,atol=2e-6);return z.numpy(),anchors


class RealModel(unittest.TestCase):
    def test_all7_conditions_all3_codas_original_forward_and_boundary_semantics(self):
        torch.manual_seed(1234);obj=old.obj_for('loop');engine=runtime.Runtime(obj);r=record(obj);v=value(obj,r)
        before=runtime.state_digest(obj.model);p=engine.prepare(v,r);by={};saved=[]
        for c in config.conditions():
            native=[];anchors=[];blocks=[];heads=[];norms=[]
            hooks=[engine.decoder.shared_gate.register_forward_hook(lambda _m,args,out:native.append((args[0].clone(),args[1].clone(),out.clone()))),
                engine.decoder.layers[25].register_forward_pre_hook(lambda _m,args:anchors.append(args[0].clone())),
                engine.decoder.norm.register_forward_hook(lambda *_:norms.append(1)),engine.lm.lm_head.register_forward_hook(lambda *_:heads.append(1))]
            for k,layer in enumerate(engine.decoder.layers):hooks.append(layer.register_forward_pre_hook(lambda _m,_v,k=k:blocks.append(k+1)))
            try:z,audit=engine.extract(p,r,c)
            finally:
                for h in hooks:h.remove()
            self.assertEqual(blocks,list(range(14,26))*3+list(range(26,33))*3);self.assertEqual((len(native),len(norms),len(heads)),(3,3,3))
            self.assertEqual(z.shape,(3,34111));self.assertEqual(z.dtype,np.float32)
            wanted,refanchors=original_exits(engine,v,r,c);np.testing.assert_allclose(z,wanted,rtol=2e-5,atol=2e-6)
            opt=r['option_union'];other=[i for i in range(r['readout']+1) if i not in opt]
            for t,(candidate,entry,natural) in enumerate(native,1):
                anchor=anchors[t-1];torch.testing.assert_close(anchor,refanchors[t-1],rtol=2e-5,atol=2e-6)
                self.assertTrue(torch.equal(anchor[:,other],natural[:,other]))
                if t in c['kept_updates']:self.assertTrue(torch.equal(anchor,natural))
                else:self.assertTrue(torch.equal(anchor[:,opt],entry[:,opt]));self.assertEqual(audit['gate_audits'][t-1]['options_actual_delta_norm'],0.)
                self.assertFalse(torch.equal(candidate[:,opt],entry[:,opt])) # computation inside the pass stays active
            if c['id']=='keep_1':
                self.assertTrue(torch.equal(anchors[0][:,opt],anchors[1][:,opt]));self.assertTrue(torch.equal(anchors[0][:,opt],anchors[2][:,opt]))
            if c['id']=='keep_3':self.assertTrue(torch.equal(p['H0'][:,opt],anchors[1][:,opt]))
            by[c['id']]=z;saved.append(native)
        # Identical intervention prefixes give identical earlier exits.
        for cid in ('keep_1','keep_12','keep_13'):np.testing.assert_array_equal(by['baseline'][0],by[cid][0])
        np.testing.assert_array_equal(by['baseline'][1],by['keep_12'][1]);np.testing.assert_array_equal(by['keep_1'][1],by['keep_13'][1])
        np.testing.assert_array_equal(by['keep_2'][1],by['keep_23'][1])
        self.assertFalse(torch.equal(saved[0][1][0],saved[2][1][0])) # fresh second-pass candidates differ
        self.assertEqual(before,runtime.state_digest(obj.model));engine.verify()
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_controls_gt_blindness_failure_cleanup_and_all412_calls(self):
        obj=old.obj_for('loop');engine=runtime.Runtime(obj);r=record(obj);v=value(obj,r);blocks=[];gate=[]
        handles=[l.register_forward_pre_hook(lambda *_:blocks.append(1)) for l in engine.decoder.layers]
        handles.append(engine.decoder.shared_gate.linear.register_forward_hook(lambda *_:gate.append(1)))
        try:
            p=engine.prepare(v,r)
            for c in config.conditions():engine.extract(p,r,c)
        finally:
            for h in handles:h.remove()
        self.assertEqual((len(blocks),len(gate)),(412,21))
        for c in config.conditions():
            z,audit=engine.extract(p,r,c,controls=True);self.assertEqual(audit['scientific_status'],'READY')
            blind,_=engine.extract(p,dict(r,gold_slots=[0],gold_index=0,answer='DO_NOT_FEED'),c);np.testing.assert_array_equal(z,blind)
        with patch.object(engine.decoder.layers[19],'forward',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):engine.extract(p,r,config.conditions()[2])
        with patch.object(engine.decoder.layers[0],'forward',side_effect=RuntimeError('reference injected')):
            with self.assertRaises(RuntimeError):engine.reference(p,r,config.conditions()[2],z[2])
        engine.extract(p,r,config.conditions()[2],controls=True)
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_public_WAV_once_native_prompt_full_options_empty_slot(self):
        import soundfile as sf
        obj=old.obj_for('loop');engine=runtime.Runtime(obj);r=record(obj)
        with old.temporary() as temp:
            folder=Path(temp);sf.write(folder/'a.wav',np.sin(np.arange(1000)/17),8000,subtype='PCM_16');r['audio']={'path':str(folder/'a.wav')}
            calls=[];h=obj.model.audio_encoder.register_forward_hook(lambda *_:calls.append(1))
            try:v=engine.prefix(types.SimpleNamespace(audio_root=folder),r)
            finally:h.remove()
            p=engine.prepare(v,r)
            for c in config.conditions():engine.extract(p,r,c)
            self.assertEqual(len(calls),1);self.assertNotIn('generate',engine.lm.__dict__)
            self.assertTrue(r['prompt_normalized'].endswith(' answer: '));self.assertIsNone(r['candidate_token_ids'][1]);self.assertEqual(r['option_positions'][1],[])
            for i in r['option_union']:self.assertTrue(r['token_groups'][i-52].startswith('option:'))

    def test_new_construct_actual_schema2_full_payload(self):
        from samsone356m_s2_concat_gate_eval import runtime as backend
        from samsone356m_s2_l14_25x3_concat_gate import model
        base=old.obj_for('full');initial=copy.deepcopy(base);wrapped=model.TrainingModel(base.model);gates.learned_gate(base.model.text_model.model.model)
        payload=gates.actual_payload(wrapped,init_sha='original');a=arguments.parse(['mmar'])
        with old.temporary() as temp:
            path=Path(temp)/'model--step-12789.ckpt';torch.save(payload,path);a.checkpoint=path
            with patch.object(backend.native,'construct',return_value=(initial,dict(native_tests.MODEL,checkpoint_sha256='original'))),contextlib.redirect_stdout(io.StringIO()):
                engine,audit=runtime.construct(a,'cpu')
            self.assertTrue(audit['s2_restore']['strict_load']);self.assertFalse(audit['s2_restore']['optimizer_restored'])
            for name,v in engine.instance.model.state_dict().items():self.assertTrue(torch.equal(v,payload['state_dict']['audio_lm.'+name]))


class Statistics(unittest.TestCase):
    def test_conditions_late_interaction_flips_and_paired_CI(self):
        cs=config.conditions();self.assertEqual([c['kept_updates'] for c in cs],[[1,2,3],[1],[2],[3],[1,2],[1,3],[2,3]])
        for c in cs:self.assertEqual(sorted(c['kept_updates']+c['zeroed_updates']),[1,2,3])
        table={cid:{'T3':[{'correct':v}]} for cid,v in [('baseline',1),('keep_12',0),('keep_13',0),('keep_1',1)]}
        self.assertEqual(analyze.late_interaction(table,'T3','correct').tolist(),[2.])
        a=[dict(correct=x,predicted_slot=i) for i,x in enumerate([True,True,False,False])]
        b=[dict(correct=x,predicted_slot=i+1) for i,x in enumerate([True,False,True,False])]
        f=analyze.flips(a,b);self.assertEqual([f[k] for k in ('correct_to_correct','correct_to_wrong','wrong_to_correct','wrong_to_wrong')],[1]*4)
        x=np.array([[1,3],[2,4],[3,5]],dtype=float);ci=analyze.bootstrap(x,10000)
        np.testing.assert_allclose(np.array(ci[1]['ci95'])-ci[0]['ci95'],[2,2]);self.assertEqual(ci[0]['n'],3)
        r=dict(candidate_token_ids=[0,None,2,3],gold_slots=[2]);z=np.array([1.,3,2,0,20]);m=metrics.actual(z,r)
        self.assertTrue(m['correct']);self.assertAlmostEqual(m['nll_full_vocab'],m['nll_conditional']-m['log_label_mass'])


if __name__=='__main__':unittest.main()
