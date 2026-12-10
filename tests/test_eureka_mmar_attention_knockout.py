"""Real small Eureka/native tokenizer/WAV; production journal and explicit CPU fixtures."""
import copy
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F
from test_eureka_eval import processor,tiny_config,REFERENCE,ROOT
from eureka_audio import common
from eureka_audio.model import EurekaSDPA
from eureka_mmar_attention_knockout import (config,arguments,spans,audio,inputs,runtime,storage,metrics,
                                           worker,results,analyze,submit,evaluate,admission,gold)

REAL_INPUT_AUDIT={}


def small_engine(path,proc):
    cfg=tiny_config();cfg.num_hidden_layers=28;cfg.llm_config.update(num_hidden_layers=28,
        hidden_size=32,num_attention_heads=16,num_key_value_heads=8,head_dim=2)
    cfg.hidden_size=32
    torch.manual_seed(1234)
    model=EurekaSDPA(cfg).to(dtype=torch.bfloat16).eval().requires_grad_(False)
    return runtime.Runtime(dict(model=model,inputs=audio.Inputs(proc,REFERENCE),device='cpu'))


def record(proc,path,index=0):
    r=dict(index=index,id=f'fixture{index}',group='Signal Layer',source_index=index,
        question='Which sound is heard?',choices=['Violin','','Rain'],gold_index=0,audio=dict(path=str(path)))
    r.update(spans.build(r['question'],r['choices'],proc));r['record_sha256']=common.sha(r)
    return r


def manifest(records):
    body=dict(schema=config.SCHEMA,task='mmar',protocol=config.protocol(),sources={},audit=dict(fixture=True),records=records)
    return dict(body,manifest_sha256=common.sha(body))


class EurekaKnockout(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.proc=processor()

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='eureka-ko-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.path=self.folder/'real stereo.wav'
        t=np.arange(1600,dtype=np.float32)/8000
        sf.write(self.path,np.stack((np.sin(440*t)*.2,np.cos(220*t)*.1),-1),8000,subtype='FLOAT')
        self.r=record(self.proc,self.path)

    def test_full_real_mmar995_token_spans_same_prior_cohort(self):
        import hashlib
        from collections import Counter
        path=Path('C:/Xlance/assets/MMAR/MMAR-meta.json')
        rows=json.loads(path.read_text(encoding='utf-8-sig'));kept,audit=gold.audit_rows(rows)
        prior=json.loads((ROOT/'code/RSmol/samsone356m_loop_mmar_attention_knockout/reference_cohort.json').read_text())
        self.assertEqual([str(r['id']) for _,r,_ in kept],prior['ids']);self.assertEqual(len(kept),995)
        widths=[]
        for i,r,target in kept:
            value=spans.build(r['question'],r['choices'],self.proc)
            self.assertIsNotNone(value['candidate_token_ids'][target])
            for n in (1,13,387,782):
                e=spans.expand(value,n)
                self.assertTrue(set(e['audio_positions']).isdisjoint(e['option_union']))
                self.assertEqual(e['readout']+1,len(value['template_parts_ids'][0])+n+2+len(value['template_parts_ids'][1]))
            widths.append(len(value['option_after_union']))
        REAL_INPUT_AUDIT.update(status='PASS_REAL_METADATA_TOKENIZER_ONLY',source_rows=1000,rows=995,
            excluded=audit['excluded'],metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            groups=dict(Counter(r['category'] for _,r,_ in kept)),prior_full_ids_order_equal=True,
            option_token_range=[min(widths),max(widths)],audio_read=False,production_weights='NOT_LOADED')

    def test_native_full_recording_frontend_values_equal_no_hash(self):
        from eureka_audio.audio import process as original
        a,n,detail=audio.process(self.path,REFERENCE/'mel_filters.npz')
        b,m,other=original(self.path,REFERENCE/'mel_filters.npz')
        self.assertTrue(np.array_equal(a,b));self.assertEqual(n,m)
        self.assertFalse(any('sha' in k for k in detail))
        self.assertTrue(all(other[k]==v for k,v in detail.items()))
        long=self.folder/'long.wav';sf.write(long,np.zeros(16000*31+1,dtype=np.float32),16000)
        prepared,desc=audio.Inputs(self.proc,REFERENCE).prepare(long,self.r['prompt'])
        self.assertEqual(prepared['mels'].shape,(2,128,3000));self.assertGreater(desc['audio_tokens'],375)

    def test_native_audio_once_text_exact_last_readout_and_no_gold(self):
        rt=small_engine(self.path,self.proc)
        value=rt.prefix(self.r);r=value['record']
        self.assertEqual(self.proc.tokenizer.decode([self.r['readout_token_id']]),'\n\n')
        self.assertEqual(r['audio_tokens'],3);self.assertEqual(value['prefix'].dtype,torch.bfloat16)
        self.assertFalse(rt.lm._forward_pre_hooks)
        with patch.object(rt.model.audio_encoder,'forward',side_effect=AssertionError('audio repeated')):
            a,_=rt.forward(value,self.r,config.conditions()[0])
            b,_=rt.forward(value,dict(self.r,gold_index=2),config.conditions()[0])
        self.assertTrue(torch.equal(a,b));self.assertEqual(a.shape,(151936,))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in rt.model.parameters()))

    def test_mask_exact_directions_all_rows_causal_and_boundaries(self):
        r=spans.expand(self.r,17);length=r['readout']+1
        for path in config.PATHS:
            base,blocked,count=runtime.masks(length,r,path,'cpu')
            expected=torch.ones(length,length,dtype=torch.bool).tril()
            queries=r['option_union'] if path=='audio_to_options' else [r['readout']]
            keys=r['audio_positions'] if path=='audio_to_options' else r['option_union']
            for q in queries:
                for k in keys: expected[q,k]=False
            self.assertTrue(torch.equal(blocked[0,0].isfinite(),expected))
            self.assertEqual(count,len(queries)*len(keys));self.assertTrue(blocked.isfinite().any(-1).all())
            self.assertEqual(tuple(base.shape),(1,1,length,length))
        base,blocked,count=runtime.masks(length,r,'reverse_null','cpu')
        self.assertEqual(count,0);self.assertTrue(torch.equal(base,blocked))

    def test_57_conditions_28_layers_rope_final_norm_and_independent_masks(self):
        rt=small_engine(self.path,self.proc);value=rt.prefix(self.r);seen=[];norms=[];positions=[]
        hooks=[layer.self_attn.register_forward_hook(
            lambda m,a,kw,o,i=i:seen.append((i,kw['attention_mask'].clone())),with_kwargs=True)
            for i,layer in enumerate(rt.lm.model.layers,1)]
        hooks.append(rt.lm.model.norm.register_forward_pre_hook(lambda *_:norms.append(1)))
        hooks.append(rt.lm.model.rotary_emb.register_forward_pre_hook(lambda m,a:positions.append(a[1].clone())))
        try:
            conditions=config.conditions();self.assertEqual(len(conditions),57)
            baseline,_=rt.forward(value,self.r,conditions[0])
            for c in (conditions[1],conditions[14],conditions[28],conditions[29],conditions[-1]):
                seen.clear();base,blocked,_=runtime.masks(value['prefix'].shape[1],value['record'],c['path'],'cpu')
                rt.forward(value,self.r,c)
                self.assertEqual([i for i,_ in seen],list(range(1,29)))
                for i,mask in seen: self.assertTrue(torch.equal(mask,blocked if i in c['layers'] else base))
            after,_=rt.forward(value,self.r,conditions[0]);self.assertTrue(torch.equal(baseline,after))
        finally:
            for h in hooks: h.remove()
        self.assertEqual(len(norms),7)
        self.assertTrue(all(torch.equal(p,torch.arange(value['prefix'].shape[1])[None]) for p in positions))
        self.assertEqual(conditions[1]['layers'],[1,2,3,4,5]);self.assertEqual(conditions[28]['layers'],[24,25,26,27,28])

    def test_independent_fp32_qknorm_rope_softmax_ffn_formula(self):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        rt=small_engine(self.path,self.proc);r=spans.expand(self.r,2);length=r['sequence_length']
        rt.lm.float();x=torch.randn(1,length,32)*.3;model=rt.lm.model
        cos,sin=model.rotary_emb(x,torch.arange(length)[None]);chosen={3,4,5}
        def norm(m,v):return v*torch.rsqrt(v.square().mean(-1,keepdim=True)+m.variance_epsilon)*m.weight
        for path in config.PATHS:
            visible=torch.ones(length,length,dtype=torch.bool).tril();cut=visible.clone()
            qs=r['option_union'] if path=='audio_to_options' else [r['readout']]
            ks=r['audio_positions'] if path=='audio_to_options' else r['option_union']
            for q in qs:
                for k in ks:cut[q,k]=False
            base=torch.zeros(1,1,length,length).masked_fill(~visible,float('-inf'))
            blocked=torch.zeros_like(base).masked_fill(~cut,float('-inf'))
            with rt.route(base,blocked,sorted(chosen)),torch.inference_mode():
                got=model(inputs_embeds=x,attention_mask=base,use_cache=False).last_hidden_state
            h=x
            with torch.inference_mode():
                for i,layer in enumerate(model.layers,1):
                    a=layer.self_attn;z=norm(layer.input_layernorm,h)
                    q=norm(a.q_norm,a.q_proj(z).view(1,length,16,2)).transpose(1,2)
                    k=norm(a.k_norm,a.k_proj(z).view(1,length,8,2)).transpose(1,2)
                    v=a.v_proj(z).view(1,length,8,2).transpose(1,2)
                    q,k=apply_rotary_pos_emb(q,k,cos,sin);k=k.repeat_interleave(2,1);v=v.repeat_interleave(2,1)
                    p=((q@k.transpose(-1,-2))*2**-.5).masked_fill(~(cut if i in chosen else visible),float('-inf')).softmax(-1)
                    h=h+a.o_proj((p@v).transpose(1,2).reshape_as(h));z=norm(layer.post_attention_layernorm,h)
                    h=h+layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(z))*layer.mlp.up_proj(z))
                want=norm(model.norm,h)
            torch.testing.assert_close(got,want,rtol=2e-4,atol=3e-5)

    def test_controls_diagnostic_only_and_state_hooks_restore_on_exception(self):
        rt=small_engine(self.path,self.proc);value=rt.prefix(self.r);before=runtime.state_digest(rt.model)
        report=rt.controls(value,self.r);self.assertEqual(report['status'],'PASS')
        self.assertTrue(report['reverse_null_exact']);self.assertTrue(report['last28_audio_options_exact'])
        with patch.object(rt.lm.model,'forward',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):rt.forward(value,self.r,config.conditions()[1])
        self.assertFalse(rt.active);self.assertTrue(all(not b.self_attn._forward_pre_hooks for b in rt.lm.model.layers))
        self.assertEqual(runtime.state_digest(rt.model),before)
        self.assertEqual(config.protocol()['numeric_control_policy'],'diagnostic_only_no_thresholds')
        with patch.object(runtime.torch,'equal',return_value=False):
            diagnostic=rt.controls(value,self.r)
        self.assertEqual(diagnostic['status'],'PASS');self.assertFalse(diagnostic['repeat_exact'])

    def test_scoring_probabilities_null_slots_metrics_and_sign(self):
        z=np.zeros(151936);z[self.r['candidate_token_ids'][0]]=2;z[self.r['candidate_token_ids'][2]]=0
        d=metrics.decision(z,self.r);metrics.validate(d,self.r)
        self.assertIsNone(d['probabilities'][1]);self.assertAlmostEqual(d['gold_probability'],1/(1+np.exp(-2)))
        z[self.r['candidate_token_ids'][0]]=0;w=metrics.decision(z,self.r)
        summary,delta=results.statistics([self.r],[[d]+[w]*56],config.conditions(),30)
        self.assertTrue((delta<0).all());self.assertEqual(len(summary['conditions']),56)
        self.assertEqual(summary['baseline']['rows'],1)

    def test_real_cpu_run_samples_13_condition_resume_collect_analyze(self):
        rt=small_engine(self.path,self.proc);records=[self.r,record(self.proc,self.path,1)];m=manifest(records)
        a=arguments.parse(['mmar','--output-root',str(self.folder/'out'),'--manifest',str(self.folder/'input/manifest.json'),
                           '--bootstrap-repeats','30'])
        folder=a.output_dir/'ranks/rank00';folder.mkdir(parents=True)
        binding=dict(protocol=config.protocol(),model='original',task='mmar',workers=1,rows=2,
            manifest_sha256=m['manifest_sha256'],conditions=config.conditions())
        common.write_json(a.output_dir/'run_config.json',binding);common.write_json(a.output_dir/'input_manifest.json',m)
        original=rt.forward;calls=[0]
        def fail(value,record,c):
            if calls[0]==13:raise RuntimeError('intentional condition interruption')
            calls[0]+=1;return original(value,record,c)
        # Compute real controls first so the injected failure counts formal rows.
        controls=dict(rt.controls(rt.prefix(self.r),self.r),experiment_sha256=common.sha(binding),index=0)
        common.write_json(folder/'controls.json',controls)
        with patch.object(rt,'forward',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,'interruption'):worker.run_samples(a,0,rt,m,binding,folder)
        self.assertEqual(len(storage.recover(folder/'samples.jsonl')),13)
        with (folder/'samples.jsonl').open('ab') as stream:stream.write(b'{partial')
        report=worker.run_samples(a,0,rt,m,binding,folder)
        self.assertEqual((report['reused'],report['new_forwards'],report['rows']),(13,101,114))
        self.assertTrue(list(folder.glob('samples.jsonl.partial-*.bin')))
        complete=worker.run_samples(a,0,rt,m,binding,folder);self.assertEqual(complete['new_forwards'],0)
        common.write_json(folder/'worker_report.json',dict(report,status='PASS',rank=0,state_unchanged=True,
            experiment_sha256=common.sha(binding),gpu_uuid='CPU_FIXTURE_NOT_A_GPU'))
        binding2,_,decisions,uuids=results.collect(a.output_dir)
        self.assertEqual(binding,binding2);self.assertEqual(len(decisions),2)
        result=analyze.analyze(a);self.assertEqual(result['status'],'PASS');self.assertEqual(len(result['plots']['files']),6)
        self.assertEqual(result['score_scope'],'restricted first-label readout, not official free-generation MMAR accuracy')
        # Read-only collection rejects corruption rather than repairing it.
        rows=storage.read_complete(folder/'samples.jsonl',records,config.conditions(),0)
        bad=copy.deepcopy(rows[0]);bad['mask_audit']['audio_tokens']=99;bad['sha256']=common.sha({k:v for k,v in bad.items() if k!='sha256'})
        with self.assertRaises(ValueError):storage.validate_row(bad,records,config.conditions(),0)

    def test_native_spans_gold_filter_control_token_and_invalid_label_rejection(self):
        with self.assertRaises(ValueError):spans.build('bad <|im_start|>',self.r['choices'],self.proc)
        value=spans.build('Repeated A) in question?', ['A) original','B) value'],self.proc)
        self.assertEqual(value['choice_valid_mask'],[True,True])
        kept,audit=gold.audit_rows([dict(id='a',answer='Violin',choices=['Violin','Rain']),
                                  dict(id='b',answer='both',choices=['Violin','Rain'])])
        self.assertEqual(len(kept),1);self.assertEqual(audit['excluded_rows'],1)
        changed=dict(self.r,prompt='tampered')
        with self.assertRaises(ValueError):inputs.verify(manifest([changed]))

    def test_single_card_resource_args_roundtrip_failure_zero_submission(self):
        a=arguments.parse(['mmar','--output-root',str(self.folder/'out'),'--manifest',str(self.folder/'input/m.json')])
        b=arguments.parse(arguments.forwarded(a));self.assertEqual(arguments.forwarded(a),arguments.forwarded(b))
        cmd=submit.command(a,'fixture')
        for flag,val in (('-p','pdgpu-3090'),('-c','8'),('-m','32G'),('-g','1'),('-n','1')):
            self.assertEqual(cmd[cmd.index(flag)+1],val)
        self.assertNotIn('torchrun',evaluate.launch(a));self.assertEqual(worker.device_binding({'CUDA_VISIBLE_DEVICES':'GPU-fixture'}),(0,'GPU-fixture'))
        with self.assertRaises(ValueError):worker.device_binding({'CUDA_VISIBLE_DEVICES':'0,1'})
        with patch.object(admission,'check',side_effect=ValueError('fixture failed')),patch.object(submit.subprocess,'run') as vc,contextlib.redirect_stdout(io.StringIO()):
            code=submit.main(['mmar','--report',str(self.folder/'fail.json')])
        self.assertEqual(code,1);vc.assert_not_called()
        ready=dict(status='READY_FOR_GPU')
        with patch.object(admission,'check',return_value=(ready,dict(records=[self.r]))),patch.object(submit.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='fixture',stderr='')) as vc,contextlib.redirect_stdout(io.StringIO()):
            code=submit.main(['mmar','--report',str(self.folder/'submit.json')])
        self.assertEqual(code,0);self.assertEqual(vc.call_count,1);self.assertEqual(vc.call_args.args[0][0],'vc')

    def test_identity_json_roundtrip_and_bad_shards_protocol_rejected(self):
        a=arguments.parse(['mmar']);m=manifest([self.r])
        model=dict(state_sha256='fixture',small_files={'config':'hash'},shards={'model':{'sha256':'hash'}},
            text_config={'id2label':{0:'zero'}},attention={'qwen3':['sdpa']*28},head_aliases={'active_tied':True})
        env=dict(torch_cuda_build=None,versions={'transformers':'4.57.6'},libsndfile='fixture')
        identity=admission.identity(a,m,model,env);admission.verify_identity(identity,json.loads(json.dumps(identity)))
        wrong=copy.deepcopy(identity);wrong['model_shards']['model']['sha256']='changed'
        with self.assertRaises(admission.IdentityMismatch):admission.verify_identity(identity,wrong)

    def test_cpu_input_freeze_reuse_changed_prompt_rejected_with_diagnostics(self):
        from eureka_audio import assets
        a=arguments.parse(['mmar','--output-root',str(self.folder/'out'),'--manifest',str(self.folder/'input/m.json')])
        raw={k:self.r[k] for k in ('index','id','group','source_index','question','choices','gold_index','audio')}
        a.model_dir=REFERENCE
        with patch.object(assets,'processor_check',return_value=self.proc),patch.object(inputs,'raw_records',return_value=([copy.deepcopy(raw)],{'fixture':True},{})):
            first=inputs.ensure(a);original=a.manifest.read_bytes();second=inputs.ensure(a)
        self.assertEqual(first,second);self.assertEqual(original,a.manifest.read_bytes())
        raw['question']='A different question?'
        with patch.object(assets,'processor_check',return_value=self.proc),patch.object(inputs,'raw_records',return_value=([raw],{'fixture':True},{})):
            with self.assertRaises(inputs.InputMismatch):inputs.ensure(a)
        self.assertEqual(original,a.manifest.read_bytes());self.assertTrue(list(self.folder.glob('input.input-mismatch-*/diagnostics.json')))

    def test_cpu_preview_and_analysis_import_without_torch(self):
        program="""import sys,importlib.abc
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,*args):
  if name.split('.')[0] in ('torch','transformers','torchaudio'): raise RuntimeError('forbidden model import: '+name)
sys.meta_path.insert(0,Block())
from eureka_mmar_attention_knockout import submit,analyze
submit.main(['mmar','--check-args'])
"""
        env={**os.environ,'PYTHONPATH':str(ROOT/'code/RSmol')}
        p=subprocess.run([sys.executable,'-B','-c',program],env=env,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);self.assertIn('32G',p.stdout)

    def test_real_bash_entry_eureka_environment_and_preview(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = Eureka; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES"\n',newline='\n')
        (binaries/'python').chmod(0o755)
        cmd=[bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
             'test',binaries.as_posix(),(config.ROOT/'run_eureka_mmar_attention_knockout_3090.sh').as_posix(),'mmar','--check-args']
        p=subprocess.run(cmd,env={**os.environ,'EUREKA_CONDA_BASE':conda.parents[2].as_posix()},capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);self.assertIn('eureka_mmar_attention_knockout.submit',p.stdout);self.assertIn('CUDA=',p.stdout)
