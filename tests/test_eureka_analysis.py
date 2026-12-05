"""Native Qwen3 interventions, scientific statistics and actual worker recovery."""
import copy
import contextlib
import io
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
import torch
from eureka_audio.model import EurekaSDPA
from eureka_audio.inputs import NativeInputs
from eureka_analysis import config,inputs,audio,storage,runtime,arguments,submit,coordinator
from eureka_angular import config as ac,metrics,knees,results as ar,worker as aw
from eureka_tracing import results as tr,worker as tw
from test_eureka_eval import processor,tiny_config,REFERENCE,ROOT

def reason_row(index=0,category='audiocaps_mcq',path='unused.wav'):
    yesno=category=='clotho_aqa_yesno'
    return dict(id=f'R{index}',key=f'reason:{index}',category=category,gold_index=0,
        prompt='this legacy prompt was lowercased <|endoftext|>',
        original_record=dict(input='Is the Violin playing?' if yesno else
            'What does the Violin play? A) Jazz B) Blues C) Rock D) Silence',filepath2='',answer='yes' if yesno else 'A) Jazz'),
        audio_ref={'kind':'file','path':str(path)})

def record(processor,path,index=0):
    r=inputs.convert(reason_row(index,path=path),index,'reasonaqa',processor)
    r['audio_source_sha256']=storage.file_sha(path);return r

class NativeAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1234);cls.processor=processor()
        cfg=tiny_config();cfg.num_hidden_layers=28;cfg.llm_config['num_hidden_layers']=28
        cls.model=EurekaSDPA(cfg).to(dtype=torch.bfloat16).eval()
        cls.rt=runtime.Runtime(dict(model=cls.model,inputs=NativeInputs(cls.processor,REFERENCE),device='cpu'))
        cls.tmp=tempfile.TemporaryDirectory(prefix='eureka_analysis_native_');cls.path=Path(cls.tmp.name)/'stereo.wav'
        t=np.arange(1600,dtype=np.float32)/8000
        sf.write(cls.path,np.stack((.3*np.sin(2*np.pi*220*t),.2*np.cos(2*np.pi*440*t)),axis=1),8000,subtype='FLOAT')
        cls.record=record(cls.processor,cls.path)
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_native_prefill_capture_silence_28layer_controls(self):
        value=self.rt.prefix(self.record,reference=True)
        result=self.rt.controls(value,tracing=True)
        self.assertEqual(result['status'],'PASS');self.assertEqual(result['layers'],28)
        self.assertTrue(result['last_layer_full_vocab_equals_clean'])
        silent=self.rt.silence(value);text=value['text_positions'];positions=value['audio_positions']
        self.assertTrue(torch.equal(value['prefix'][:,text],silent['prefix'][:,text]))
        self.assertFalse(torch.equal(value['prefix'][:,positions],silent['prefix'][:,positions]))
        self.assertGreater(text[0].item(),-1);self.assertLess(text[0].item(),positions[0].item())
        self.assertFalse(self.model.backbone._forward_pre_hooks)

    def test_patch_matches_independent_qwen_hook_and_is_not_accumulated(self):
        value=self.rt.prefix(self.record);silent=self.rt.silence(value)
        clean,states=self.rt.forward(value,capture='text');reference=[]
        layer=7;text=silent['text_positions']
        def manual(_module,args,out):
            h=out[0] if isinstance(out,tuple) else out
            h=h.clone();h[:,text]=states[layer-1].unsqueeze(0)
            return (h,*out[1:]) if isinstance(out,tuple) else h
        hook=self.rt.blocks[layer-1].register_forward_hook(manual)
        try:
            with torch.inference_mode():
                out=self.rt.lm(inputs_embeds=silent['prefix'],attention_mask=silent['mask'],use_cache=False,output_hidden_states=True)
                expected=out.logits[0,-1]
        finally: hook.remove()
        actual,_=self.rt.forward(silent,patch_layer=layer,patch=states[layer-1].unsqueeze(0))
        self.assertTrue(torch.equal(expected,actual))
        baseline,_=self.rt.forward(silent)
        self.rt.forward(silent,patch_layer=20,patch=states[19].unsqueeze(0))
        again,_=self.rt.forward(silent);self.assertTrue(torch.equal(baseline,again))
        self.assertTrue(all(not b._forward_hooks for b in self.rt.blocks))

    def test_29_boundaries_match_independent_raw_layer_outputs(self):
        value=self.rt.prefix(self.record,reference=True);out,states=self.rt.boundaries(value)
        collected=[value['prefix'][0,-1].clone()];norm=[];hooks=[]
        for b in self.rt.blocks:
            hooks.append(b.register_forward_hook(lambda m,a,o:collected.append((o[0] if isinstance(o,tuple) else o)[0,-1].clone())))
        hooks.append(self.rt.lm.model.norm.register_forward_pre_hook(lambda m,a:norm.append(a[0][0,-1].clone())))
        try:
            with torch.inference_mode(): result=self.rt.lm(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=False,output_hidden_states=True)
        finally:
            for h in hooks:h.remove()
        self.assertEqual(states.shape,(29,16));self.assertTrue(torch.equal(states,torch.stack(collected)))
        self.assertTrue(torch.equal(states[-1],norm[0]));self.assertFalse(torch.equal(states[-1],result.hidden_states[-1][0,-1]))
        self.assertEqual(self.rt.controls(value)['status'],'PASS')

    def test_long_audio_is_not_cropped_and_silence_preserves_two_chunks(self):
        path=Path(self.tmp.name)/'long.wav'
        sf.write(path,np.zeros(250000,dtype=np.float32),8000,subtype='FLOAT')
        r=record(self.processor,path,1);v=self.rt.prefix(r);s=self.rt.silence(v)
        self.assertEqual(v['detail']['source_samples'],250000)
        self.assertGreater(v['detail']['audio_tokens'],375);self.assertEqual(v['detail']['mel_shape'][0],2)
        self.assertEqual(s['prefix'].shape,v['prefix'].shape)
        self.rt.silence(self.rt.prefix(self.record))
        self.assertEqual(len(self.rt.silent),2)

    def test_bad_context_candidate_and_corrupt_native_positions_are_rejected(self):
        bad=copy.deepcopy(self.record);bad['template_parts_ids'][1][0]+=1
        with self.assertRaisesRegex(ValueError,'frozen template'): self.rt.prefix(bad)
        with self.assertRaisesRegex(ValueError,'one prefix-preserving'): inputs.token_contract(self.processor,'Question?',['not a single token'])
        value=self.rt.prefix(self.record);value['position_ids']=torch.zeros((1,value['prefix'].shape[1]),dtype=torch.long)
        # A changed position tensor is explicit and reaches Qwen; native parity catches it.
        value['native_logits']=torch.zeros(151936,dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError,'RoPE positions'): self.rt.controls(value)

    def test_hf_none_mask_reproduces_cache_dispatch_difference_fixed_by_2d_mask(self):
        value=self.rt.prefix(self.record,reference=True)
        self.assertTrue(torch.equal(value['mask'],torch.ones_like(value['input_ids'])))
        routes=[]
        def observe(_m,args,kwargs):
            mask=kwargs['attention_mask']
            routes.append(None if mask is None else mask.detach().cpu().clone())
        h=self.rt.blocks[0].self_attn.register_forward_pre_hook(observe,with_kwargs=True)
        try:
            with torch.inference_mode():
                self.rt.lm(inputs_embeds=value['prefix'],attention_mask=None,use_cache=False)
                self.rt.lm(inputs_embeds=value['prefix'],attention_mask=None,use_cache=True)
                self.rt.lm(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=False)
                self.rt.lm(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=True)
        finally: h.remove()
        n=value['prefix'].shape[1]
        self.assertEqual(routes[0].shape,(1,1,n,n))
        self.assertTrue(torch.equal(routes[0][0,0],torch.ones(n,n,dtype=torch.bool).tril()))
        self.assertEqual(routes[1:],[None,None,None])
        report=self.rt.controls(value,tracing=True)
        self.assertTrue(report['checks']['attention_dispatch']['equal'])
        for route in report['first_layer_attention'].values():
            self.assertIsNone(route['attention_mask_shape']);self.assertTrue(route['effective_is_causal'])

    def test_controls_keep_exact_checks_and_save_named_cache_failure(self):
        value=self.rt.prefix(self.record,reference=True);original=self.rt.forward
        def changed(*args,**kwargs):
            logits,states=original(*args,**kwargs)
            if kwargs.get('use_cache'):
                logits=logits.clone();logits[0]+=1
            return logits,states
        with tempfile.TemporaryDirectory() as folder,patch.object(self.rt,'forward',side_effect=changed):
            path=Path(folder)/'controls.json'
            with self.assertRaisesRegex(runtime.AnalysisControlError,'cache_prefill_logits') as caught:
                runtime.write_controls(self.rt,value,path,tracing=True)
            report=storage.read_json(path)
            self.assertEqual(report['status'],'FAILED');self.assertEqual(report,caught.exception.report)
            check=report['checks']['cache_prefill_logits']
            self.assertFalse(check['equal']);self.assertGreater(check['max_abs_error'],0)
            self.assertTrue(report['checks']['capture_logits']['equal'])
            self.assertTrue(report['checks']['repeated_states']['equal'])
        self.assertFalse(self.rt.blocks[0].self_attn._forward_pre_hooks)

    def test_observer_state_repeat_and_native_mismatch_are_individually_rejected(self):
        value=self.rt.prefix(self.record,reference=True);original=self.rt.forward
        cases=('capture_logits','repeated_logits','repeated_states','native_prefill_logits')
        for target in cases:
            captured_calls=0
            def changed(*args,**kwargs):
                nonlocal captured_calls
                logits,states=original(*args,**kwargs)
                if kwargs.get('capture')=='text':
                    captured_calls+=1
                    if target=='capture_logits' and captured_calls==1 or target=='repeated_logits' and captured_calls==2:
                        logits=logits.clone();logits[0]+=1
                    if target=='repeated_states' and captured_calls==2:
                        states=states.clone();states[0,0,0]+=1
                return logits,states
            v=copy.deepcopy(value)
            if target=='native_prefill_logits': v['native_logits'][0]+=1
            with patch.object(self.rt,'forward',side_effect=changed):
                with self.assertRaises(runtime.AnalysisControlError) as caught:self.rt.controls(v,tracing=True)
            self.assertFalse(caught.exception.report['checks'][target]['equal'],target)

    def test_absent_or_padded_mask_is_rejected_instead_of_changing_visibility(self):
        value=self.rt.prefix(self.record)
        for mask in (None,torch.zeros_like(value['mask'])):
            with self.assertRaisesRegex(ValueError,'explicit all-valid 2D'):
                self.rt.forward({**value,'mask':mask})

class InputsAndMath(unittest.TestCase):
    def test_original_case_null_slots_yesno_and_no_gt_in_prompt(self):
        proc=processor();r=inputs.convert(reason_row(),0,'reasonaqa',proc)
        self.assertIn('Violin',r['prompt']);self.assertIn('a) Jazz',r['prompt']);self.assertNotIn('legacy',r['prompt'])
        changed=reason_row();changed['gold_index']=1;changed['original_record']['answer']='B) Blues'
        q=inputs.convert(changed,0,'reasonaqa',proc)
        self.assertEqual(r['prompt'],q['prompt']);self.assertEqual(r['template_parts_ids'],q['template_parts_ids'])
        y=inputs.convert(reason_row(category='clotho_aqa_yesno'),0,'reasonaqa',proc)
        self.assertEqual(y['candidate_labels'],['yes','no']);self.assertEqual(y['candidate_token_ids'],[9693,2152])
        row=dict(id='M',question_original='Which SOUND?',choices_original=['A) Violin','','C) Flute'],
            choice_valid_mask=[True,False,True],gold_index=None,category='Cultural Layer',audio_ref={'kind':'file','path':'none'})
        m=inputs.convert(row,0,'mmar',proc)
        self.assertIn('a) Violin b)  c) Flute',m['prompt']);self.assertIsNone(m['gold_index'])
        self.assertEqual(m['candidate_labels'],['a','b','c'])

    def test_full151936_softmax_invalid_slot_and_no_candidate_normalization(self):
        r=dict(candidate_token_ids=[64,65,66],choice_valid_mask=[True,False,True],gold_index=0)
        logits=torch.zeros(151936,dtype=torch.bfloat16);logits[64]=3;logits[65]=9;logits[-1]=10
        value=runtime.decision(r,logits);expected=logits.float().log_softmax(-1)
        self.assertEqual(value['predicted_index'],0);self.assertIsNone(value['probabilities'][1])
        self.assertEqual(value['gold_probability'],math.exp(float(expected[64])))
        self.assertLess(sum(x for x in value['probabilities'] if x is not None),.001)
        runtime.same_decision(value,copy.deepcopy(value))
        with self.assertRaises(ValueError): tr.rr(.2,.1,.1)
        self.assertLess(tr.rr(.05,.4,.1),0);self.assertGreater(tr.rr(.8,.4,.1),1)

    def test_selection_uses_global_shuffle_first500_and_insufficient_is_explicit(self):
        records=[dict(group='audiocaps_mcq',gold_index=0) for _ in range(5000)]
        order=list(range(5000));random.Random(1234).shuffle(order)
        screen=[dict(index=i,eligible=i%3!=0,reason='qualifying' if i%3 else 'clean_incorrect') for i in range(5000)]
        manifest=dict(records=records,task='reasonaqa',shuffle_order=order,manifest_sha256='fixture')
        selected=tr.select(manifest,screen)
        expected=sorted([i for i in order if i%3][:500])
        self.assertEqual(selected['selected_indices'],expected)
        for r in screen:r['eligible']=r['index']<499
        self.assertEqual(tr.select(manifest,screen)['status'],'INSUFFICIENT_QUALIFYING')

    def test_angular_question_angles_kneedle_28_mapping_and_bootstrap(self):
        rng=np.random.default_rng(1234);x=rng.normal(size=(29,16))
        d=metrics.distances(x)
        expected=math.acos(np.clip(np.dot(x[2],x[9])/(np.linalg.norm(x[2])*np.linalg.norm(x[9])),-1,1))/math.pi
        self.assertAlmostEqual(d['angles'][2,9],expected,places=14)
        self.assertEqual(knees.segments(5,4)['decoder'],[25,28]);self.assertEqual(knees.segments(5,4)['core'],[6,24])
        self.assertIsNone(knees.two_sided(np.ones(28))['ranges'])
        b=metrics.boot_means(np.ones((10,28)),2000,1234)
        self.assertTrue(np.allclose(b,1));self.assertEqual(b.shape,(2000,28))
        with self.assertRaises(ValueError): metrics.distances(np.zeros((29,16)))

    def test_sealed_tensor_and_partial_journal_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'journal.jsonl'
            storage.append(path,dict(index=0))
            with path.open('ab') as f:f.write(b'{partial')
            self.assertEqual(len(storage.read_rows(path)),1);self.assertEqual(len(list(root.glob('*.partial-*'))),1)
            storage.tensor_write(root/'x.pt',torch.ones(29,16),dict(run='test'))
            with self.assertRaises(ValueError):storage.tensor_read(root/'x.pt',dict(run='wrong'))
            (root/'x.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):storage.tensor_read(root/'x.pt',dict(run='test'))

    def test_mmau_parquet_bytes_and_array_sources_keep_exact_wave_and_id(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        array=np.linspace(-.25,.25,80,dtype=np.float32)
        stream=io.BytesIO();sf.write(stream,array,8000,format='WAV',subtype='FLOAT');raw=stream.getvalue()
        with tempfile.TemporaryDirectory(prefix='eureka_parquet_') as folder:
            path=Path(folder)/'mini.parquet'
            rows=[{'other_attributes':{'id':'bytes'},'context':{'sampling_rate':8000,'audio':{'bytes':raw,'array':None}}},
                  {'other_attributes':{'id':'array'},'context':{'sampling_rate':8000,'audio':{'bytes':None,'array':array.tolist()}}}]
            pq.write_table(pa.Table.from_pylist(rows),path,row_group_size=1)
            records=[dict(audio_ref=dict(kind='parquet',path=str(path),row_index=i,expected_id=label,
                format='mmau',base_dir=folder)) for i,label in enumerate(('bytes','array'))]
            with audio.prepared(records):
                for r in records:
                    _,r['audio_source_sha256']=audio.resolved(r)
                    with audio.paths(r) as wav:
                        data,sr=sf.read(wav,dtype='float32')
                        self.assertEqual(sr,8000);self.assertTrue(np.array_equal(data,array))
                bad=copy.deepcopy(records[0]);bad['audio_ref']['expected_id']='different'
                with self.assertRaisesRegex(ValueError,'ID differs'):audio.resolved(bad)
            self.assertFalse(audio._SELECTED_ROWS)
            with self.assertRaises(ValueError):audio.contained(folder,'../escape.wav')

    def test_four_resource_commands_device_binding_and_preview_no_torch(self):
        from eureka_analysis.device import device_binding
        for method,task in (('tracing','mmau'),('tracing','mmar'),('tracing','reasonaqa'),('angular','reasonaqa')):
            a=arguments.parse(['--method',method,'--task',task,'--check-args'])
            vc=submit.command(a,'fixture');cmd=shlex.split(vc[-1]);b=arguments.parse(cmd[3:])
            self.assertEqual(vars(a)|{'check_args':False},vars(b));self.assertEqual(vc[vc.index('-p')+1],'pdgpu-5090')
            self.assertEqual(vc[vc.index('-g')+1],'4');self.assertEqual(vc[vc.index('-m')+1],'128G')
            self.assertIn('--nproc_per_node=4',coordinator.launch(a))
            self.assertTrue(a.output_dir.name.endswith('_v2'))
            self.assertIn('all_valid_2D',config.protocol(method,task)['attention_mask'])
        value=device_binding(dict(RANK='2',LOCAL_RANK='2',WORLD_SIZE='4',LOCAL_WORLD_SIZE='4',CUDA_VISIBLE_DEVICES='7,4,2,5'))
        self.assertEqual(value['worker_cuda_visible_devices'],'2')
        with self.assertRaises(ValueError):device_binding(dict(RANK='0',LOCAL_RANK='0',WORLD_SIZE='8',LOCAL_WORLD_SIZE='8'))
        env={**os.environ,'PYTHONPATH':str(ROOT/'code/RSmol')}
        result=subprocess.run([sys.executable,'-B','-c',
            "from eureka_analysis.submit import main; import sys; assert 'torch' not in sys.modules; main(['--method','tracing','--task','mmau','--check-args']); assert 'torch' not in sys.modules"],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_targeted_four_process_worker_resume(self):
        with tempfile.TemporaryDirectory(prefix='eureka_four_cpu_') as folder:
            result=subprocess.run([sys.executable,'-B',str(ROOT/'tests/eureka_analysis_cpu_worker.py'),folder],
                capture_output=True,text=True,encoding='utf-8',timeout=240)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            report=json.loads((Path(folder)/'result.json').read_text())
            self.assertEqual(report['status'],'PASS');self.assertEqual(report['world'],4)
            self.assertEqual(report['layers'],28);self.assertTrue(report['resume_no_duplicate'])

    def test_prepare_full5000_context_contract_and_reject_audio_or_source_change(self):
        proc=processor()
        with tempfile.TemporaryDirectory(prefix='eureka_full5000_') as folder:
            root=Path(folder);wav=root/'audio.wav';sf.write(wav,np.zeros(40,dtype=np.float32),16000,subtype='FLOAT')
            source=root/'source.json';rs=[reason_row(i,config.REASON_GROUPS[i%3],wav) for i in range(5000)]
            storage.write_json(source,storage.seal(dict(records=rs),'manifest_sha256'))
            a=arguments.parse(['--method','angular','--task','reasonaqa','--source-manifest',str(source),
                '--manifest',str(root/'inputs/manifest.json'),'--output-dir',str(root/'outputs'),'--model-dir',str(REFERENCE)])
            before=storage.file_sha(source)
            with patch('eureka_audio.assets.processor_check',return_value=proc):value=inputs.ensure(a)
            self.assertEqual(len(value['records']),5000);self.assertEqual(storage.file_sha(source),before)
            self.assertIn('Violin',value['records'][-1]['prompt'])
            # Tracing and angular prepare precisely the same frozen input protocol.
            a.method='tracing'
            with patch('eureka_audio.assets.processor_check',return_value=proc):self.assertEqual(inputs.ensure(a),value)
            sf.write(wav,np.ones(40,dtype=np.float32),16000,subtype='FLOAT')
            with patch('eureka_audio.assets.processor_check',return_value=proc):
                with self.assertRaisesRegex(ValueError,'changed'):inputs.ensure(a)

    def test_cpu_preflight_failure_never_calls_vc(self):
        with tempfile.TemporaryDirectory() as folder:
            argv=['--method','tracing','--task','mmar']
            with patch.object(config,'ROOT',Path(folder)),\
                 patch('eureka_audio.environment.preflight',return_value={'status':'FAILED'}),\
                 patch.object(submit.subprocess,'run') as execute:
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(argv),1)
                execute.assert_not_called()

    def test_successful_cpu_preflight_submits_once_and_preflight_only_zero(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(config,'ROOT',Path(folder)),\
                 patch('eureka_audio.environment.preflight',return_value={'status':'READY_FOR_GPU'}),\
                 patch.object(inputs,'ensure',return_value={'manifest_sha256':'fixture','records':[{}]}),\
                 patch.object(submit.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='fixture',stderr='')) as execute:
                argv=['--method','angular','--task','reasonaqa']
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(argv),0)
                self.assertEqual(execute.call_count,1)
                self.assertEqual(execute.call_args.args[0][0],'vc')
                execute.reset_mock()
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(argv+['--preflight-only']),0)
                execute.assert_not_called()

    def test_real_four_bash_wrappers_activate_eureka_preserve_quoted_paths(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe');self.assertTrue(bash.is_file())
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);base=root/'conda';(base/'etc/profile.d').mkdir(parents=True)
            capture=root/'capture.txt';bin_dir=root/'bin';bin_dir.mkdir()
            (base/'etc/profile.d/conda.sh').write_text('conda() { printf "CONDA:%s\\n" "$*" >> "$EUREKA_CAPTURE"; }\n')
            (bin_dir/'python').write_text('#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@" >> "$EUREKA_CAPTURE"\n')
            def unix(p):return subprocess.run([str(bash),'-c','cygpath -u "$1"','_',str(p)],capture_output=True,text=True,check=True).stdout.strip()
            env={**os.environ,'EUREKA_CONDA_BASE':unix(base),'EUREKA_CAPTURE':unix(capture)}
            for name in ('mmar_tracing','mmau_tracing','reasonaqa_tracing500','angular_reasonaqa5000'):
                script=config.ROOT/f'run_eureka_{name}_4gpu_5090.sh'
                result=subprocess.run([str(bash),'-c',
                    'chmod +x "$1/python"; export PATH="$1:$PATH"; bash "$2" --check-args --model-dir "/space model/Eureka"',
                    '_',unix(bin_dir),unix(script)],env=env,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                text=capture.read_text();self.assertIn('CONDA:activate Eureka',text)
                self.assertIn('ARG:/space model/Eureka',text);self.assertIn('ARG:eureka_analysis.submit',text)
                capture.unlink()

if __name__=='__main__':unittest.main()
