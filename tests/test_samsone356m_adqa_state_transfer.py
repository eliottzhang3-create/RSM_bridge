"""Real native models, independent full-forward hooked replacements and actual WAV/tokenizer."""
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
from samsone356m_adqa_state_transfer import config,arguments,inputs,runtime,metrics,admission,analyze
import test_samsone356m_loop_adqa_mmar_analysis as old
import test_samsone356m_adqa_eval as adqa
import test_samsone356m_s2_concat_gate_eval as gates
import test_samsone_eval as native_tests

ROOT=Path(__file__).resolve().parents[1]


def bundle():
    engines={m:runtime.Runtime(old.obj_for(m),m) for m in ('full','loop')}
    r=inputs.describe(engines['full'].instance,[old.sample()])[0]
    values={m:dict(inputs_embeds=torch.randn(1,r['readout']+1,e.lm.config.hidden_size),
                   attention_mask=torch.ones(1,r['readout']+1,dtype=torch.long)) for m,e in engines.items()}
    return engines,r,values


class Numerics(unittest.TestCase):
    def test_108_clean_donor_states_and_hooked_native_Full_forward(self):
        torch.manual_seed(1234);engines,r,values=bundle();f,l=engines['full'],engines['loop']
        before={m:runtime.state_digest(e.instance.model) for m,e in engines.items()}
        clean={m:e.clean(values[m]) for m,e in engines.items()};captured={};handles=[];counts={k:0 for k in config.LAYERS}
        for k in config.LAYERS:
            def capture(_m,_v,out,k=k):
                counts[k]+=1;captured[(counts[k],k)]=out.clone()
            handles.append(l.decoder.layers[k-1].register_forward_hook(capture))
        with torch.inference_mode():reference=l.reference(values['loop'])
        for h in handles:h.remove()
        self.assertEqual(set(captured),set(clean['loop']['anchors']))
        for key,z in captured.items():torch.testing.assert_close(z,clean['loop']['anchors'][key],rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(reference,clean['loop']['logits'],rtol=2e-5,atol=2e-6)
        self.assertEqual(clean['loop']['gates'],[25,37,49]);self.assertEqual(len(clean['loop']['trace']),56)
        seen=[]
        for c in config.conditions():
            t,k,region=c['donor_pass'],c['physical_layer'],c['region']
            # Independent reference: actual original Llama forward from its own prefix,
            # postblock hook overwrites only the selected rows; it reruns layers1..k.
            source=captured[(t,k)]
            handle=f.decoder.layers[k-1].register_forward_hook(lambda _m,_v,out:runtime.patch_rows(out,source,r['regions'][region]))
            try:
                with torch.inference_mode():want=f.reference(values['full'])
            finally:handle.remove()
            z,audit=f.transplant(clean['full'],clean['loop'],r,c)
            torch.testing.assert_close(z,want,rtol=3e-5,atol=3e-6)
            self.assertEqual(audit['recipient_suffix'],list(range(k+1,33)))
            self.assertEqual(audit['donor_logical_layer'],k+12*(t-1));seen.append(c['id'])
        self.assertEqual(len(set(seen)),108)
        for m,e in engines.items():
            self.assertEqual(before[m],runtime.state_digest(e.instance.model));e.verify()
            self.assertTrue(all(not x._forward_hooks and not x._forward_pre_hooks for x in e.instance.model.modules()))
        checks=runtime.controls(f,l,values['full'],values['loop'],clean['full'],clean['loop'],r)
        self.assertEqual(checks['status'],'PASS');self.assertEqual(len(checks['diagnostics']),15)
        self.assertTrue(all(v['label_top1_equal'] for v in checks['diagnostics'].values()))

    def test_row_patch_identity_no_alias_no_accumulation_gold_blindness_and_failure(self):
        e,r,v=bundle();clean={m:e[m].clean(v[m]) for m in e};c=config.conditions()[35]
        f=clean['full']['anchors'][(0,c['physical_layer'])];d=clean['loop']['anchors'][(1,c['physical_layer'])]
        for region in config.REGIONS:
            p=runtime.patch_rows(f,d,r['regions'][region]);indices=r['regions'][region]
            self.assertTrue(torch.equal(p[:,indices],d[:,indices]))
            other=[i for i in range(f.shape[1]) if i not in indices]
            self.assertTrue(torch.equal(p[:,other],f[:,other]));self.assertNotEqual(p.data_ptr(),f.data_ptr())
        z,_=e['full'].transplant(clean['full'],clean['loop'],r,c)
        changed=dict(r,gold_slots=[0],answer='FORBIDDEN_GOLD_TEXT')
        zz,_=e['full'].transplant(clean['full'],clean['loop'],changed,c);self.assertTrue(torch.equal(z,zz))
        with self.assertRaises(ValueError):runtime.patch_rows(f,d,[0,0])
        with patch.object(e['full'].decoder.layers[25],'forward',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):e['full'].transplant(clean['full'],clean['loop'],r,c)
        self.assertTrue(torch.equal(z,e['full'].transplant(clean['full'],clean['loop'],r,c)[0]))

    def test_actual_wav_own_projectors_one_encode_and_native_only_spans(self):
        import soundfile as sf
        e,r,_=bundle()
        # Independent trained projectors, same original text labels/token positions.
        with torch.no_grad():
            for n,p in e['loop'].instance.model.named_parameters():
                if 'projector' in n:p.add_(.07)
        with old.temporary() as temp:
            folder=Path(temp);p=folder/'audio.wav';sf.write(p,np.sin(np.arange(4000)/31),8000,subtype='PCM_16')
            a=types.SimpleNamespace(audio_root=folder);r=dict(r,audio_relative='audio.wav')
            values={m:engine.prefix(a,r) for m,engine in e.items()}
            self.assertTrue(torch.equal(values['full']['inputs_embeds'][:,52:],values['loop']['inputs_embeds'][:,52:]))
            self.assertFalse(torch.equal(values['full']['inputs_embeds'][:,1:51],values['loop']['inputs_embeds'][:,1:51]))
            for m in e:
                self.assertNotIn('generate',e[m].lm.__dict__)
                self.assertTrue(all(not x._forward_hooks for x in e[m].instance.model.modules()))
        for choices in (['','blue','rain'],['red','blue',''],['blue',' BLUE ','rain']):
            d=inputs.describe(e['full'].instance,[old.sample(choices)])[0]
            self.assertNotIn('Reply only',d['prompt']);self.assertTrue(d['prompt_normalized'].endswith(' answer: '))
            self.assertEqual(d['regions']['readout'],[d['readout']]);self.assertNotIn(0,d['regions']['audio']);self.assertNotIn(51,d['regions']['audio'])
            for i,choice in enumerate(choices):
                self.assertEqual(bool(d['option_positions'][i]),bool(choice.strip()))
                self.assertEqual(d['candidate_token_ids'][i] is not None,bool(choice.strip()))

    def test_real_schema1_and_schema2_strict_restore_via_new_construct(self):
        from samsone356m_s2_concat_gate_eval import runtime as looploader
        from samsone356m_s2_eval import runtime as fullloader
        a=arguments.parse(['adqa'])
        for m,loader in (('full',fullloader),('loop',looploader)):
            base=old.obj_for('full');initial=copy.deepcopy(base)
            if m=='full':saved=adqa.full_payload(base)
            else:
                from samsone356m_s2_l14_25x3_concat_gate import recurrent,model
                wrapped=model.TrainingModel(base.model);gates.learned_gate(base.model.text_model.model.model)
                saved=gates.actual_payload(wrapped,init_sha='original')
            with old.temporary() as temp:
                cp=Path(temp)/'model--step-12789.ckpt';torch.save(saved,cp)
                with patch.object(config,'checkpoint',return_value=cp),patch.object(loader.native,'construct',return_value=(initial,dict(native_tests.MODEL,checkpoint_sha256='original'))),contextlib.redirect_stdout(io.StringIO()):
                    engine,audit=runtime.construct(a,m,'cpu')
                self.assertEqual(audit['s2_restore']['step'],12789);self.assertTrue(audit['s2_restore']['strict_load'])
                self.assertFalse(audit['s2_restore']['optimizer_restored']);engine.verify()
                self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in engine.instance.model.state_dict().items()))


class Metrics(unittest.TestCase):
    def test_gold_set_entropy_margin_nll_and_extreme_stability(self):
        r=dict(candidate_token_ids=[0,None,2,3],gold_slots=[0,2]);z=np.array([1.,1000.,2.,3.])
        d=metrics.from_vector(z,r);metrics.validate(d,r)
        p=np.exp(np.array([1.,2.,3.])-3);p/=p.sum()
        self.assertEqual(d['predicted_slot'],3);self.assertFalse(d['correct'])
        self.assertAlmostEqual(d['gold_probability'],sum(p[:2]));self.assertEqual(d['gold_margin'],-1.)
        self.assertAlmostEqual(d['gold_nll'],-math.log(sum(p[:2])))
        self.assertAlmostEqual(d['option_entropy_normalized'],-float((p*np.log(p)).sum())/math.log(3))
        extreme=metrics.from_vector(np.array([-1e5,0.,-2e5,1e5]),r)
        self.assertTrue(math.isfinite(extreme['gold_nll']));self.assertEqual(extreme['gold_nll'],2e5)

    def test_bootstrap_preserves_pairing_seed_and_sign(self):
        x=np.array([[[1.,2.],[0.,3.]],[[0.,4.],[1.,5.]],[[1.,6.],[0.,7.]]])
        a=analyze.bootstrap(x,10000);b=analyze.bootstrap(x,10000)
        for left,right in zip(a,b):np.testing.assert_array_equal(left,right)
        p=x[:,1]-x[:,0];mean,lo,hi=analyze.bootstrap(p,10000)
        self.assertEqual(mean[1],1.);self.assertEqual(lo[1],1.);self.assertEqual(hi[1],1.)

    def test_json_identity_retains_integer_config_keys_and_all108(self):
        sample=dict(checkpoint_sha256='trained',initial_checkpoint_sha256='initial',state_sha256='state',
            tokenizer={},text_config=dict(id2label={0:'zero',1:'one'}),whisper_config={},feature_extractor_config={})
        manifest=dict(records=[{}],manifest_sha256='inputs');env=dict(checks=[])
        identity=admission.identity(manifest,dict(full=sample,loop=sample),env)
        admission.verify_identity(json.loads(json.dumps(identity)),identity)
        bad=copy.deepcopy(identity);bad['models']['full']['text_config']['id2label']['0']='changed'
        with self.assertRaises(admission.IdentityMismatch):admission.verify_identity(identity,bad)
        self.assertEqual(len(config.conditions()),108);self.assertEqual([c['donor_pass'] for c in config.conditions()],[1]*36+[2]*36+[3]*36)
