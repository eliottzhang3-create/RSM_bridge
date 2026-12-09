"""Real masks/native math/tokenizer; explicit fixtures for unavailable GPU assets."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_adqa_attention_knockout import config,arguments,inputs,spans,runtime,metrics,storage,worker,admission,results,analyze,compare,finalize,submit,dispatch,evaluate,paths
import test_samsone356m_eval as native_tests
import test_samsone356m_s2_eval as s2_tests
import test_samsone_eval as original_tests
from test_samsone356m_attention_knockout import tokens

ROOT=Path(__file__).resolve().parents[1]


def record(index=0):
    r=dict(index=index,id=f'id{index}',source_index=index,groups=['original_slots_3','valid_slots_2','single_gold'],
        audio={'path':'same.wav','scope':'ADQA_dataset_relative'},question='sound?',choices=['red','','blue'],
        candidate_token_ids=[1,None,2],choice_valid_mask=[True,False,True],gold_slots=[0],
        question_positions=[52,53],option_union=[54,55,58,59],option_positions=[[54,55],[],[58,59]],readout=66)
    r['record_sha256']=common.sha(r);return r


def fixture(folder,model='original',path='question_to_options',rows=12):
    dataset=folder/'dataset';dataset.mkdir(parents=True,exist_ok=True);(dataset/'same.wav').write_bytes(b'explicit audio fixture')
    argv=[model,path,'--dataset-dir',str(dataset),'--output-root',str(folder/'out'),
          '--manifest',str(folder/'inputs/manifest.json'),'--bootstrap-repeats','32']
    a=arguments.parse(argv);records=[record(i) for i in range(rows)]
    records[1]['gold_slots']=[0,2];records[1]['groups']=['multi_gold']
    records[1]['record_sha256']=common.sha({k:v for k,v in records[1].items() if k!='record_sha256'})
    body=dict(schema='adqa_knockout_inputs_v1',task='adqa',protocol=config.protocol(),sources={},records=records,audit={'included':rows,'excluded':[]})
    manifest=dict(body,manifest_sha256=common.sha(body))
    from transformers import LlamaConfig,WhisperConfig
    model_audit=dict(original_tests.MODEL,checkpoint_sha256=model+'_checkpoint',initial_checkpoint_sha256='released',state_sha256=model+'_state',
        text_config=LlamaConfig().to_dict(),whisper_config=WhisperConfig().to_dict())
    env=dict(status='ENVIRONMENT_READY',checks=[dict(component='torch',version='fixture')],torch_cuda_build='fixture')
    binding=admission.identity(a,manifest,model_audit,env)
    with storage.output_lock(a.output_dir):storage.claim_output(a.output_dir,binding)
    common.write_json(a.output_dir/'input_manifest.json',manifest)
    payload=folder/f'{model}-{path}.fixture.json';common.write_json(payload,dict(argv=argv,model=model_audit,env=env))
    return a,argv,manifest,binding,model_audit,payload


class InputsAndScoring(unittest.TestCase):
    def test_full3000_real_adqa_metadata_tokenizer_empty_slots_and_multiple_gold(self):
        metadata=Path('C:/Xlance/assets/ADQA/eval.jsonl')
        with tempfile.TemporaryDirectory() as temp:
            a=arguments.parse(['original',config.PATHS[0],'--metadata-json',str(metadata),'--manifest',str(Path(temp)/'inputs/manifest.json')])
            real_sha=common.file_sha
            def no_audio(path):
                if Path(path).suffix.lower() in ('.wav','.flac','.ogg','.mp3'):raise AssertionError('audio hashing prohibited')
                return real_sha(path)
            with patch.object(inputs,'audio_path',return_value=Path('metadata_only_no_audio_read')),patch.object(common,'file_sha',side_effect=no_audio):
                manifest=inputs.ensure(a)
                self.assertEqual(inputs.ensure(a),manifest);inputs.verify_sources(manifest)
        records=manifest['records'];self.assertEqual(len(records),3000)
        self.assertEqual(manifest['audit']['original_slot_counts'],{'2':44,'3':5,'4':2944,'5':7})
        self.assertEqual(len(manifest['audit']['multiple_gold']),4)
        byid={r['id']:r for r in records}
        self.assertEqual(byid['eval_0371']['candidate_token_ids'],[None,56,57])
        for id,gold in [('eval_0413',[0,3]),('eval_1599',[0,3]),('eval_1605',[2,3]),('eval_2681',[0,2])]:self.assertEqual(byid[id]['gold_slots'],gold)
        for r in records:
            for path in config.PATHS:
                q,k=config.edges(r,path);self.assertLess(max(k),min(q))
            self.assertNotIn('sha256',r['audio']);self.assertFalse(Path(r['audio']['path']).is_absolute())
        common.write_json(ROOT/'audit_reports/samsone356m_adqa_attention_knockout_real_inputs.json',dict(
            status='PASS_METADATA_AND_FULL_BPE',rows=3000,audit=manifest['audit'],
            prompt_groups_sha256=common.sha([{k:r[k] for k in ('id','prompt_ids','question_positions','option_union','gold_slots','readout')} for r in records]),
            prefix_min=min(r['readout']+1 for r in records),prefix_max=max(r['readout']+1 for r in records),
            audio_content_read=False,audio_exists_check='explicit_mock_for_this_metadata_audit',production_weights_or_cuda=False))

    def test_bad_gt_only_filtered_and_structural_errors_not_filtered(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);dataset=folder/'data';dataset.mkdir();(dataset/'x.wav').write_bytes(b'not decoded')
            rows=[dict(id=f'x{i}',audio_path='x.wav',question_text='Which?',multi_choice=['red','red','','blue'],answer='red') for i in range(3000)]
            metadata=dataset/'eval.jsonl'
            def save():metadata.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            rows[1]['answer']='unknown';save()
            a=arguments.parse(['original',config.PATHS[0],'--dataset-dir',str(dataset)])
            rs,audit,_=inputs.raw_records(a);self.assertEqual(len(rs),2999);self.assertEqual(rs[0]['gold_slots'],[0,1])
            self.assertEqual(audit['excluded'][0]['source_index'],1)
            rows[1]['id']='x0';save()
            with self.assertRaisesRegex(ValueError,'duplicate'):inputs.raw_records(a)
            rows[1]['id']='x1';rows[1]['audio_path']='../escape.wav';save()
            with self.assertRaisesRegex(ValueError,'unsafe'):inputs.raw_records(a)
            rows[1]['audio_path']='missing.wav';rows[1]['answer']='red';save()
            with self.assertRaisesRegex(ValueError,'missing'):inputs.raw_records(a)

    def test_full_bpe_provenance_gt_independent_prompt_and_original_slot_labels(self):
        tokenizer,mapping,normalize=tokens()
        built=spans.build('Why CAFÉ?    Check ### ---.',['red','','blue','red'],tokenizer,mapping,normalize)
        self.assertEqual(built['candidate_token_ids'],[55,None,57,58]);self.assertEqual(built['option_positions'][1],[])
        self.assertEqual(built['prompt_normalized'],normalize(built['prompt'])+' answer: ')
        self.assertEqual(built['prompt_original_ids'],tokenizer.encode(built['prompt_normalized']))
        self.assertTrue(all(built['token_groups'][i-52]=='question' for i in built['question_positions']))
        self.assertFalse(set(built['question_positions'])&set(built['option_union']))

    def test_gold_set_probability_margin_full_vocab_and_corruption_detection(self):
        r=dict(record(),candidate_token_ids=[1,2,None,3],gold_slots=[0,3])
        d=metrics.decision(np.array([0.,2.,1.,2.]),r);metrics.validate(d,r)
        expected=2*np.exp(2)/(2*np.exp(2)+np.exp(1));self.assertAlmostEqual(d['gold_probability'],expected)
        self.assertTrue(d['correct']);self.assertEqual(d['margin'],1.);self.assertIsNone(d['probabilities'][2])
        allgold=dict(r,gold_slots=[0,1,3]);all_decision=metrics.decision(np.array([0.,2.,1.,2.]),allgold)
        self.assertAlmostEqual(all_decision['gold_probability'],1);self.assertIsNone(all_decision['margin']);metrics.validate(all_decision,allgold)
        bad=copy.deepcopy(d);bad['gold_probability']/=2
        with self.assertRaises(ValueError):metrics.validate(bad,r)
        ci=metrics.bootstrap(np.tile([[-25.,10.]],(8,1)),64);self.assertEqual(ci['low'],[-25.,10.])
        self.assertEqual(metrics.bootstrap(np.tile([[-25.,10.]],(8,1)),64,clusters=['same']*8)['high'],[-25.,10.])

    def test_manifest_mismatch_diagnostics_keep_old_manifest_and_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_,manifest,*_=fixture(Path(temp));inputs.freeze(a,manifest)
            before=(a.manifest.read_bytes(),(a.manifest.parent/'run_config.json').read_bytes())
            changed=copy.deepcopy(manifest);changed['records'][0]['gold_slots']=[2]
            r=changed['records'][0];r['record_sha256']=common.sha({k:v for k,v in r.items() if k!='record_sha256'})
            changed['manifest_sha256']=common.sha({k:v for k,v in changed.items() if k!='manifest_sha256'})
            with self.assertRaises(inputs.InputMismatch) as exc:inputs.freeze(a,changed)
            self.assertTrue(any('/gold_slots/' in d['path'] for d in exc.exception.input_mismatch['differences']))
            self.assertEqual((a.manifest.read_bytes(),(a.manifest.parent/'run_config.json').read_bytes()),before)


class NativeMath(unittest.TestCase):
    def test_four_mask_directions_all_heads_causality_and_centers(self):
        r=record();wanted=[(r['option_union'],r['question_positions']),([66],r['question_positions']),([66],list(range(1,51))),(r['question_positions'],list(range(1,51)))]
        for path,(q,k) in zip(config.PATHS,wanted):
            base,blocked,n=runtime.masks(67,r,path,'cpu');self.assertEqual(n,len(q)*len(k))
            removed=torch.isfinite(base)&~torch.isfinite(blocked)
            expected=torch.zeros_like(removed);expected[0,0,torch.tensor(q)[:,None],torch.tensor(k)[None,:]]=True
            self.assertTrue(torch.equal(removed,expected))
            probabilities=(torch.randn(1,15,67,67)+blocked).softmax(-1)
            self.assertEqual(float(probabilities[:,:,q][:,:,:,k].abs().max()),0.)
            torch.testing.assert_close(probabilities.sum(-1),torch.ones(1,15,67))
            changed=dict(r,gold_slots=[2]);self.assertTrue(torch.equal(runtime.masks(67,changed,path,'cpu')[1],blocked))
            cs=config.conditions(9,path);self.assertEqual(len(cs),33);self.assertEqual(cs[1]['layers'],list(range(1,6)));self.assertEqual(cs[-1]['layers'],list(range(28,33)))
        base,rev,count=runtime.masks(67,r,'reverse_null','cpu');self.assertEqual(count,0);self.assertTrue(torch.equal(base,rev))

    def test_real_native32_eager_reference_last_layer_properties_restore_and_exception_cleanup(self):
        engine=runtime.Runtime(native_tests.instance());r=record();value=dict(prefix=torch.randn(1,67,16),mask=torch.ones(1,67,dtype=torch.long))
        digest=runtime.state_digest(engine.instance.model);baseline,_=engine.forward(value,r,config.conditions()[0])
        for path in config.PATHS:
            condition=config.conditions(9,path)[16];reference=copy.deepcopy(engine.lm);reference.set_attn_implementation('eager')
            base,blocked,_=runtime.masks(67,r,path,'cpu');handles=[];weights=[]
            for i,layer in enumerate(reference.model.layers,1):
                def before(_m,args,kw,index=i):return args,dict(kw,attention_mask=blocked if index in condition['layers'] else base)
                handles.append(layer.self_attn.register_forward_pre_hook(before,with_kwargs=True))
                if i==condition['layers'][0]:handles.append(layer.self_attn.register_forward_hook(lambda m,a,o:weights.append(o[1])))
            with torch.inference_mode():expected=reference(inputs_embeds=value['prefix'],attention_mask=base,use_cache=False).logits[0,-1]
            for h in handles:h.remove()
            actual,_=engine.forward(value,r,condition);torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
            q,k=config.edges(r,path);self.assertEqual(float(weights[0][:,:,q][:,:,:,k].abs().max()),0.)
            last,_=engine.forward(value,r,config.conditions(1,path)[32])
            if path in ('question_to_options','audio_to_question'):self.assertTrue(torch.equal(baseline,last))
            else:self.assertGreater(float((baseline-last).abs().max()),0.)
        with patch.object(engine.lm.model.layers[11].self_attn,'forward',side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError):engine.forward(value,r,config.conditions()[1])
        self.assertFalse(engine.active);self.assertEqual(runtime.state_digest(engine.instance.model),digest)
        self.assertTrue(all(not m._forward_pre_hooks and not m._forward_hooks for m in engine.instance.model.modules()))

    def test_real960_gqa_independent_qkv_rope_softmax_four_paths(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
        lm=LlamaForCausalLM(LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=1,num_attention_heads=15,num_key_value_heads=5,vocab_size=32,attention_dropout=0.)).float().eval()
        lm.set_attn_implementation('sdpa');attention=lm.model.layers[0].self_attn;x=torch.randn(1,67,960)
        with torch.inference_mode():
            c,s=lm.model.rotary_emb(x,torch.arange(67)[None,:])
            q=attention.q_proj(x).view(1,67,15,64).transpose(1,2);k=attention.k_proj(x).view(1,67,5,64).transpose(1,2);v=attention.v_proj(x).view(1,67,5,64).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,c,s)
            for path in config.PATHS:
                _,mask,_=runtime.masks(67,record(),path,'cpu')
                actual,_=attention(x,position_embeddings=(c,s),attention_mask=mask)
                weights=(q@repeat_kv(k,3).transpose(-2,-1)/8+mask).softmax(-1)
                expected=attention.o_proj((weights@repeat_kv(v,3)).transpose(1,2).reshape(1,67,960))
                torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)

    def test_native_numeric_difference_over_point04_top1_never_blocks(self):
        engine=runtime.Runtime(native_tests.instance());r=record();value=dict(prefix=torch.randn(1,67,16),mask=torch.ones(1,67,dtype=torch.long))
        baseline,_=engine.forward(value,r,config.conditions()[0]);native=engine.lm.forward
        def shifted(*a,**kw):
            out=native(*a,**kw);out.logits+=.04169142246246338
            out.logits[0,-1,(int(baseline.argmax())+1)%len(baseline)]=baseline.max()+10;return out
        with patch.object(engine.lm,'forward',side_effect=shifted):d=engine.controls(value,r)
        self.assertEqual(d['status'],'PASS');self.assertGreater(d['native_max_abs_error'],.04);self.assertFalse(d['native_top1_equal'])
        self.assertEqual(set(d['last32_diagnostics']),set(config.PATHS))
        with patch.object(engine.lm,'forward',side_effect=RuntimeError('reference unavailable')):self.assertEqual(engine.controls(value,r)['native_reference_status'],'ERROR_RECORDED')

    def test_real_schema1_strict_full_restore_and_original_fp32(self):
        from samsone356m_s2_full_finetune.model import TrainingModel
        obj=native_tests.instance();wrapped=TrainingModel(obj.model)
        with torch.no_grad():
            for p in wrapped.parameters():
                if p.requires_grad:p.add_(.01)
        saved=s2_tests.actual_payload(wrapped,'full')
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/'full.ckpt';torch.save(saved,file)
            a=arguments.parse(['full_s2',config.PATHS[0],'--checkpoint',str(file)])
            from samsone356m_eval import runtime as original
            def released(*args,**kwargs):return native_tests.instance(),dict(original_tests.MODEL,checkpoint_sha256='initial356')
            with patch.object(original,'construct',side_effect=released):engine,audit=runtime.construct(a)
            self.assertTrue(all(torch.equal(v,engine.instance.model.state_dict()[n]) for n,v in obj.model.state_dict().items()))
            self.assertEqual(audit['state_sha256'],runtime.state_digest(engine.instance.model))
            saved['route']='wrong';torch.save(saved,file)
            with patch.object(original,'construct',side_effect=released),self.assertRaises(ValueError):runtime.construct(a)

    def test_real_wav_native_prefix_one_audio_call_no_hash(self):
        import soundfile as sf
        engine=runtime.Runtime(native_tests.instance())
        with tempfile.TemporaryDirectory() as temp:
            file=Path(temp)/'clip.wav';sf.write(file,np.sin(np.arange(1600)/17),8000)
            prompt='which sound? a) red b) blue '+config.INSTRUCTION
            text=engine.instance._normalise_prompt(prompt)+' answer: ';ids=engine.instance._tokenize(text)['input_ids'][0].tolist()
            r=dict(record(),prompt=prompt,prompt_normalized=text,prompt_ids=ids,readout=52+len(ids)-1,audio={'path':str(file)})
            with patch.object(common,'file_sha',side_effect=AssertionError('audio hashing forbidden')):value=engine.prefix(r)
            self.assertEqual(value['prefix'].shape,(1,r['readout']+1,16));self.assertNotIn('generate',engine.lm.__dict__)


class Execution(unittest.TestCase):
    def test_eight_single_gpu_process_tasks_resume_partial_complete_pair_and_four_figures(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);script=ROOT/'tests/samsone356m_adqa_attention_knockout_fixture.py';fixtures=[]
            for path in config.PATHS:
                for model in config.MODELS:
                    f=fixture(folder,model,path);fixtures.append(f);a,argv,manifest,binding,audit,payload=f
                    for repeat in (0,1,2):
                        run=subprocess.run([sys.executable,'-I','-B',str(script),str(payload),'0',str(13 if repeat==0 else 0)],capture_output=True,text=True,timeout=120)
                        self.assertEqual(run.returncode,1 if repeat==0 else 0,run.stdout[-5000:]+run.stderr[-5000:])
                        if repeat==0:
                            with (a.output_dir/'ranks/rank00/samples.jsonl').open('ab') as stream:stream.write(b'{"partial":')
                        if repeat==2:self.assertEqual(inputs.read(a.output_dir/'ranks/rank00/fixture_calls.json')['calls'],0)
                    bound,frozen,decisions,uuids=results.collect(a.output_dir)
                    self.assertEqual(len(decisions[0]),33);self.assertEqual(len(uuids),1)
                    common.write_json(a.output_dir/'raw_complete.json',dict(status='PASS',experiment_sha256=common.sha(bound),rows=len(frozen['records']),conditions=33,gpu_uuids=uuids))
                    self.assertEqual(analyze.analyze(a)['status'],'PASS')
                pair=compare.compare(a);self.assertEqual(pair['status'],'PASS');self.assertEqual(len(pair['plots']['files']),2)
            report=finalize.finalize(fixtures[0][0]);self.assertEqual(report['status'],'PASS');self.assertEqual(len(report['files']),8)
            output=inputs.read(Path(report['directory'])/'four_experiments_report.json')
            self.assertEqual(len(output['figures']),4)
            for figure in output['figures']:
                self.assertEqual(figure['figures'][0]['curves'],2);self.assertEqual(figure['figures'][0]['ylim'],list(output['shared_ylim']))
            demo=ROOT/'.cache/samsone356m_adqa_attention_knockout_validation';demo.mkdir(parents=True,exist_ok=True)
            import shutil
            for f in report['files']:shutil.copyfile(f,demo/Path(f).name)
            code="import sys,importlib.abc;sys.path[:0]="+repr([str(common.ROOT),str(ROOT/'.codex_audio_cutoff_deps')])+"\n"+\
                "class Guard(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*a):\n  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise AssertionError(name)\n"+\
                "sys.meta_path.insert(0,Guard());from samsone356m_adqa_attention_knockout.analyze import main;raise SystemExit(main("+repr(fixtures[0][1])+"))"
            run=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            wrong=copy.copy(a);wrong.intervention=config.PATHS[0]
            with self.assertRaisesRegex(ValueError,'analysis request'):analyze.analyze(wrong)
            # All data are already durable: coordinator completion launches no worker.
            ready=dict(status='READY_FOR_GPU',binding=fixtures[0][3],model_audit=fixtures[0][4])
            with patch.object(admission,'check',return_value=(ready,fixtures[0][2])),patch.object(evaluate.subprocess,'run') as called,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(fixtures[0][1]),0);self.assertEqual(called.call_count,0)

    def test_single_card_resources_forwarding_dispatch_and_no_ml_bash_preview(self):
        for model in config.MODELS:
            for path in config.PATHS:
                a=arguments.parse([model,path]);cmd=submit.command(a,'test')
                self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
                self.assertNotIn('torch.distributed.run',evaluate.launch(a));self.assertEqual(len(config.conditions(a.window_width,a.intervention)),33)
                self.assertEqual(arguments.forwarded(a),arguments.forwarded(arguments.parse(shlex.split(cmd[-1])[3:])))
        with patch.object(submit,'main',side_effect=[1,0]) as call:
            self.assertEqual(dispatch.main([config.PATHS[0],'--check-args']),1);self.assertEqual(call.call_count,2)
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            guard=folder/'guard';guard.mkdir();(guard/'sitecustomize.py').write_text("import sys,importlib.abc\nclass G(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*a):\n  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise AssertionError(name)\nsys.meta_path.insert(0,G())\n")
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join([str(guard),*sys.path]),'MSYS_NO_PATHCONV':'1'}
            for path in config.PATHS:
                run=subprocess.run([str(bash),str(common.ROOT/'run_samsone356m_adqa_attention_knockout_3090.sh'),path,'--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stderr);lines=[json.loads(x) for x in run.stdout.splitlines()]
                self.assertEqual(len(lines),2);self.assertEqual({r['arguments']['model'] for r in lines},set(config.MODELS))
                self.assertTrue(all(r['vc_args'][r['vc_args'].index('-g')+1]=='1' for r in lines))

    def test_admission_failure_zero_submit_true_identity_mismatch_zero_forward(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a,argv,manifest,binding,audit,payload=fixture(folder)
            with patch.object(admission,'check',side_effect=ValueError('bad model')),patch.object(submit.subprocess,'run') as vc,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main([*argv,'--report',str(folder/'submission.json')]),1);self.assertEqual(vc.call_count,0)
            body=inputs.read(payload);body['mismatch']=True;common.write_json(payload,body)
            run=subprocess.run([sys.executable,'-I','-B',str(ROOT/'tests/samsone356m_adqa_attention_knockout_fixture.py'),str(payload),'0','0'],capture_output=True,text=True)
            self.assertEqual(run.returncode,1,run.stdout+run.stderr)
            report=inputs.read(a.output_dir/'ranks/rank00/worker_report.json')
            self.assertEqual(report['identity_mismatches'][0]['path'],'/checkpoint_sha256')
            self.assertEqual(inputs.read(a.output_dir/'ranks/rank00/fixture_calls.json')['calls'],0)

    def test_coordinator_masks_cuda_for_cpu_and_identity_collision_keeps_existing_report(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a,argv,manifest,binding,audit,payload=fixture(folder)
            ready=dict(status='READY_FOR_GPU',binding=binding,model_audit=audit)
            def check(_a):
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'');return ready,manifest
            def launch(cmd,**kwargs):
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'GPU-7');self.assertEqual(cmd,evaluate.launch(a))
                return types.SimpleNamespace(returncode=7)
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'GPU-7'}),patch.object(admission,'check',side_effect=check),patch.object(evaluate.subprocess,'run',side_effect=launch) as calls,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(argv),1);before=(a.output_dir/'experiment_report.json').read_bytes()
                ready['binding']=dict(binding,checkpoint_sha256='wrong')
                self.assertEqual(evaluate.main(argv),1);self.assertEqual(calls.call_count,1)
                self.assertEqual((a.output_dir/'experiment_report.json').read_bytes(),before)

    def test_single_device_binding_aliases_and_parent_preservation(self):
        self.assertEqual(worker.device_binding({'CUDA_VISIBLE_DEVICES':'GPU-7'}),(0,'GPU-7'))
        for env in ({'CUDA_VISIBLE_DEVICES':'0,1'},{'CUDA_VISIBLE_DEVICES':''},{'WORLD_SIZE':'8'},{'LOCAL_RANK':'1'}):
            with self.assertRaises(ValueError):worker.device_binding(env)
        alias='/mnt/cloudstorfs/sjtu_home/jinwei.zhang'
        self.assertEqual(paths.canonical(alias+'/data/x'),paths.HOME+'/data/x')
        import hashlib
        for name,sha in inputs.read(config.PACKAGE/'parent_sources.json')['files'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha,name)
