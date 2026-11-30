"""Real FP32 cached recurrent Llama, strict S2 restoration, four full fixtures."""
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

import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone_s2_eval import arguments,registry,runtime,comparison,submit,benchmark
from samsone_eval import data,scoring,storage,arguments as old_arguments
import test_samsone_stage1 as stage_tests
import test_samsone_eval as old_tests

fixture_generation,ENV,MODEL=old_tests.generation,old_tests.ENV,old_tests.MODEL

ROOT=Path(__file__).resolve().parents[1]


def instance_fixture():
    from samsone.inference.models import Samsone134M
    from samsone.data.preprocessing.audio import ToMono,CropOrPad
    stage_tests.TensorTests.setUpClass();torch.manual_seed(1234)
    obj=Samsone134M.__new__(Samsone134M);obj.model=stage_tests.TensorTests().model().float().eval()
    obj.device=torch.device('cpu');obj.dtype=torch.float32;obj.max_new_tokens=100
    obj._original_to_pruned_token_id={i:i for i in range(32)}
    class Features(torch.nn.Module):
        def forward(self,wave,mask):return {'input_features':torch.ones(1,50,384)*(wave.abs().mean()+.1)}
    obj.feature_extractor=Features();obj.to_mono=ToMono();obj.crop_or_pad=CropOrPad(480000)
    return obj


def payload(audio_lm,model):
    from importlib import import_module
    c=import_module(registry.MODELS[model]['package']+'.contract')
    return dict(schema_version=registry.MODELS[model]['schema'],route=registry.MODELS[model]['route'],
                total_step=4264,cursor=[2,0],epochs=2,precision='float32',autocast=False,grad_scaler=None,
                contract=dict(recipe=copy.deepcopy(c.RECIPE),geometry=c.geometry(272824),code='changed_training_code_is_metadata_only'),
                contract_sha256='recorded_only',state_dict={'audio_lm.'+k:v.detach().clone() for k,v in audio_lm.state_dict().items()},
                optimizer='explicitly_unused_fixture',random_state_by_rank='explicitly_unused_fixture')


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def recurrent(self,attention='sdpa'):
        obj=instance_fixture()
        from samsone_s2_l11_14x3_concat_gate.recurrent import install
        from samsone_s2_eval.recurrent import enable
        lm=obj.model.text_model.model;lm.set_attn_implementation(attention);install(lm)
        with torch.no_grad():
            lm.model.shared_gate.linear.weight.normal_(0,.03);lm.model.shared_gate.linear.bias.fill_(-.7)
        # Reference class is the original training forward, with the same
        # learned nonconstant gate (not a newly initialized gate).
        reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
        enable(lm);obj.model.eval().requires_grad_(False);obj._s2_eval_model='l11_14x3'
        return obj,reference

    def test_all_cached_tokens_match_training_recompute_eager_sdpa_dynamic_lengths(self):
        from samsone_s2_l11_14x3_concat_gate.contract import SCHEDULE
        for attention in ('eager','sdpa'):
            obj,reference=self.recurrent(attention);lm=obj.model.text_model.model
            for length in (3,17,55):
                with torch.inference_mode():
                    prefix=torch.randn(1,length,16);whole=prefix;mask=torch.ones(1,length,dtype=torch.long);cache=None
                    for step in range(6):
                        x=prefix if step==0 else embed
                        out=lm(inputs_embeds=x,attention_mask=mask,past_key_values=cache,use_cache=True)
                        cache=out.past_key_values
                        expected=lm.lm_head(reference(inputs_embeds=whole,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])
                        torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))
                        self.assertEqual(len(cache),38);self.assertEqual([cache.get_seq_length(i) for i in range(38)],[length+step]*38)
                        self.assertEqual(lm.model.last_layer_trace,SCHEDULE);self.assertEqual(lm.model.last_gate_trace,(1,2,3))
                        self.assertEqual(lm.model.last_final_norm_calls,1)
                        embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1).unsqueeze(-1));whole=torch.cat((whole,embed),1)
                        mask=torch.cat((mask,torch.ones(1,1,dtype=torch.long)),1)
                self.assertEqual([layer.self_attn.layer_idx for layer in lm.model.layers],list(range(30)))
                # Same physical layer, different logical passes, different K.
                self.assertNotEqual(cache.layers[10].keys.data_ptr(),cache.layers[14].keys.data_ptr())
                self.assertFalse(torch.equal(cache.layers[10].keys,cache.layers[14].keys))

    def test_cache_adaptation_preserves_all_parameter_objects_and_trained_values(self):
        from samsone_s2_l11_14x3_concat_gate.recurrent import install
        from samsone_s2_eval.recurrent import enable
        obj=instance_fixture();lm=obj.model.text_model.model;install(lm)
        with torch.no_grad():lm.model.shared_gate.linear.bias.fill_(.8125)
        ids={n:id(p) for n,p in lm.named_parameters()};state={n:p.clone() for n,p in lm.state_dict().items()}
        enable(lm)
        self.assertEqual(ids,{n:id(p) for n,p in lm.named_parameters()})
        self.assertTrue(all(torch.equal(v,state[n]) for n,v in lm.state_dict().items()))
        self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
        with self.assertRaises(ValueError):enable(lm)

    def test_production_width576_gate_shape_and_cached_continuation(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from samsone_s2_l11_14x3_concat_gate.recurrent import install
        from samsone_s2_eval.recurrent import enable
        # Production width/heads/gate dimensions, smaller FFN/vocab only to
        # bound this real numerical CPU fixture's memory and runtime.
        lm=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=32,num_hidden_layers=30,vocab_size=32,
            num_attention_heads=9,num_key_value_heads=3,tie_word_embeddings=True,use_cache=True)).eval()
        install(lm);lm.model.eval();lm.config.use_cache=False
        with torch.no_grad():
            lm.model.shared_gate.linear.weight.normal_(0,.002);lm.model.shared_gate.linear.bias.fill_(.25)
        reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config)
        self.assertEqual(sum(p.numel() for p in lm.model.shared_gate.parameters()),664128)
        enable(lm);lm.eval().requires_grad_(False)
        with torch.inference_mode():
            x=torch.randn(1,3,576);out=lm(inputs_embeds=x,attention_mask=torch.ones(1,3,dtype=torch.long),use_cache=True)
            expected=lm.lm_head(reference(inputs_embeds=x,attention_mask=torch.ones(1,3,dtype=torch.long),use_cache=False).last_hidden_state)
            torch.testing.assert_close(out.logits,expected,rtol=1e-4,atol=1e-4)
            token=out.logits[:,-1].argmax(-1).unsqueeze(-1);embed=lm.get_input_embeddings()(token)
            next_out=lm(inputs_embeds=embed,attention_mask=torch.ones(1,4,dtype=torch.long),past_key_values=out.past_key_values,use_cache=True)
            expected=lm.lm_head(reference(inputs_embeds=torch.cat((x,embed),1),attention_mask=torch.ones(1,4,dtype=torch.long),use_cache=False).last_hidden_state[:,-1])
            torch.testing.assert_close(next_out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
            self.assertTrue(torch.equal(next_out.logits[:,-1].argmax(-1),expected.argmax(-1)))

    def test_native_hf_generation_cache_controls_eos100_no_eot_and_public_parity(self):
        for force_eos in (True,False):
            obj,reference=self.recurrent();lm=obj.model.text_model.model
            with torch.no_grad():
                # Deterministically choose EOS or a non-EOS id through the
                # original tied head and genuine 38-step decoder.
                for p in lm.parameters():p.zero_()
                if not force_eos:
                    lm.model.norm.weight.fill_(1)
                    lm.get_input_embeddings().weight[3].fill_(1)
            with tempfile.TemporaryDirectory() as temp:
                import soundfile as sf
                path=Path(temp)/'real.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[path],'WHAT? a) one b) two',verify_cache=True)
                plain=runtime.generate(obj,[path],'WHAT? a) one b) two',observers=False)
            self.assertEqual(observed['generated_token_ids'],plain['generated_token_ids'])
            self.assertEqual(observed['prefix'],plain['prefix']);self.assertEqual(observed['generated_text'],plain['generated_text'])
            self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ')
            self.assertNotIn(0,observed['prompt_token_ids']);self.assertEqual(observed['audio_encoder_calls'],1)
            self.assertEqual(observed['cache_reference']['status'],'PASS')
            self.assertEqual(observed['generated_token_ids'],[0] if force_eos else [3]*100)
            self.assertEqual(observed['checked_forwards'],1 if force_eos else 100)

    def test_single_pass_generation_delegates_original_unchanged(self):
        obj=instance_fixture();obj._s2_eval_model='full';obj.model.eval().requires_grad_(False)
        with torch.no_grad():
            for p in obj.model.text_model.model.parameters():p.zero_()
        with tempfile.TemporaryDirectory() as temp:
            import soundfile as sf
            path=Path(temp)/'real.wav';sf.write(path,torch.zeros(1600).numpy(),16000)
            new=runtime.generate(obj,[path],'QUESTION?');old=runtime.native.generate(obj,[path],'QUESTION?')
        for k in ('prefix','prompt_token_ids','generated_token_ids','generated_text','audio'):self.assertEqual(new[k],old[k])

    def test_model_only_real_full_checkpoints_both_routes_fp32_strict_and_gate_preserved(self):
        from importlib import import_module
        for name in registry.MODELS:
            base=instance_fixture();trained=copy.deepcopy(base.model)
            if name!='full':
                from samsone_s2_l11_14x3_concat_gate.recurrent import install
                install(trained.text_model.model)
            is_trainable=import_module(registry.MODELS[name]['package']+'.model').trainable_name
            with torch.no_grad():
                for n,p in trained.named_parameters():
                    if is_trainable('audio_lm.'+n):p.add_(.03125)
            saved=payload(trained,name)
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);file=folder/'model--step-4264.ckpt';torch.save(saved,file)
                initial=folder/'original.ckpt';initial.write_bytes(b'explicit_fixture_initial_identity')
                args=arguments.parse(['--model',name,'--benchmark','mmau','--checkpoint',str(file),'--initial-checkpoint',str(initial)])
                audit=dict(checkpoint_sha256=common.file_sha(initial),tokenizer={},whisper_config={},feature_extractor_config={})
                with patch.object(runtime.native,'construct',return_value=(base,audit)),patch.object(torch.optim,'AdamW',side_effect=AssertionError('optimizer constructed')):
                    loaded,report=runtime.construct(args)
                self.assertTrue(all(torch.equal(v,loaded.model.state_dict()[n]) for n,v in trained.state_dict().items()))
                self.assertEqual(report['logical_layers'],30 if name=='full' else 38)
                self.assertFalse(report['s2_restore']['training_sha_gate']);self.assertFalse(report['s2_restore']['optimizer_restored'])
                self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in loaded.model.parameters()))
                self.assertTrue(all(not m.training for m in loaded.model.modules()))

    def test_wrong_model_missing_gate_bad_shape_dtype_nan_frozen_or_alias_rejected(self):
        from samsone_s2_l11_14x3_concat_gate.recurrent import install
        for name in registry.MODELS:
            obj=instance_fixture()
            if name!='full':install(obj.model.text_model.model)
            good=payload(obj.model,name);runtime.checkpoint_contract(good,name)
            for key,value in (('route','wrong'),('total_step',2132),('cursor',[1,0]),('schema_version',99)):
                bad=copy.deepcopy(good);bad[key]=value
                with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,name)
            for kind in ('missing','extra','shape','dtype','nan','frozen','alias'):
                bad=copy.deepcopy(good);key='audio_lm.projector.linear1.weight'
                if kind=='missing':bad['state_dict'].pop(next(iter(bad['state_dict'])))
                elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.zeros(1)
                elif kind=='shape':bad['state_dict'][key]=torch.zeros(1)
                elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
                elif kind=='nan':bad['state_dict'][key][0,0]=float('nan')
                elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
                else:bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
                with self.assertRaises(ValueError,msg=(name,kind)):runtime.restore_state(obj.model,bad,name)
            if name!='full':
                bad=copy.deepcopy(good);bad['state_dict'].pop('audio_lm.text_model.model.model.shared_gate.linear.bias')
                with self.assertRaises(ValueError):runtime.restore_state(obj.model,bad,name)


def reference_artifacts(a,folder,model_initial='fixture_initial'):
    records,audit,catalog=data.prepare(a);key=scoring.prediction_key(a.evaluation_script)
    folder.mkdir(parents=True,exist_ok=True)
    common.write_json(folder/'run_config.json',dict(benchmark=a.benchmark,protocol=old_arguments.protocol('float32'),
        checkpoint_sha256=model_initial,metadata_sha256=common.file_sha(a.metadata_json),scorer_sha256=common.file_sha(a.evaluation_script),prediction_key=key))
    common.write_json(folder/'input_catalog.json',catalog)
    common.write_json(folder/'evaluation_report.json',dict(status='PASS',rows_completed=1000,official_evaluation=dict(status='PASS',reported_rows=1000)))
    a.reference_dir=folder
    return records,catalog,key


class Pipeline(unittest.TestCase):
    def fixtures(self,folder,model,task):
        old,records=old_tests.FullEvaluation().fixtures(folder,task)
        a=arguments.parse(['--model',model,'--benchmark',task,'--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
                          '--evaluation-script',str(old.evaluation_script),'--output-dir',str(folder/'new_out'),
                          '--reference-root',str(folder/'reference'),*(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return a,records

    @contextlib.contextmanager
    def admitted(self,a,generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers()
        module,name=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        model=dict(MODEL,initial_checkpoint_sha256='fixture_initial',execution=dict(schedule=list(registry.MODELS[a.model]['schedule'])))
        real=common.file_sha
        with patch.object(module,name,return_value={'status':'PASS','fixture':True}),patch.object(benchmark.environment,'check',return_value=ENV),\
             patch.object(benchmark.runtime,'construct',return_value=(object(),model)),patch.object(benchmark.runtime,'generate',side_effect=generate),\
             patch.object(comparison.common,'file_sha',wraps=common.file_sha) as sha,contextlib.redirect_stdout(io.StringIO()):
            sha.side_effect=lambda p:'fixture_initial' if Path(p)==a.initial_checkpoint else real(p)
            # Child official scorers import only their existing dependencies.
            with patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}):yield

    def test_four_full1000_original_scorers_reference_parity_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for model in registry.MODELS:
                for task in ('mmau','mmar'):
                    a,records=self.fixtures(Path(temp)/model/task,model,task);calls=[]
                    def generate(_m,_paths,prompt,observers=True,verify_cache=False):
                        calls.append(prompt);out=fixture_generation(prompt)
                        if verify_cache:out['cache_reference']={'status':'PASS'}
                        return out
                    with self.admitted(a,generate):
                        reference_artifacts(a,a.reference_dir)
                        result=benchmark.run(a)
                    self.assertEqual(result['status'],'PASS',result);self.assertEqual(result['rows_completed'],1000)
                    self.assertEqual(len(calls),1001);self.assertEqual(result['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(result['official_evaluation']['total_accuracy_percent'],25)
                    self.assertTrue(result['comparison']['prompt_order_audio_content_equal'])
                    rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                    self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                    self.assertEqual(sum(not r['generation']['generated_text'] for r in rows),250)
                    raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(a,lambda *x,**k:self.fail('completed rows regenerated')):resumed=benchmark.run(a)
                    self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],1000)
                    self.assertEqual((a.output_dir/'raw_generations.jsonl').read_bytes(),raw)

    def test_interruption13_then987_partial_backup_and_original_comparison_change_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixtures(Path(temp)/'case','l11_14x3','mmar');count=0
            def generate(_m,_p,prompt,observers=True,verify_cache=False):
                nonlocal count
                if observers:
                    count+=1
                    if count==14:raise RuntimeError('fixture interruption')
                out=fixture_generation(prompt)
                if verify_cache:out['cache_reference']={'status':'PASS'}
                return out
            with self.admitted(a,generate):
                reference_artifacts(a,a.reference_dir);first=benchmark.run(a)
            self.assertEqual(first['rows_completed'],13)
            with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
            calls=[]
            def finish(_m,_p,prompt,**kw):calls.append(prompt);return fixture_generation(prompt)
            with self.admitted(a,finish):final=benchmark.run(a)
            self.assertEqual(final['status'],'PASS',final);self.assertEqual(len(calls),987)
            self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
            original=json.loads((a.reference_dir/'input_catalog.json').read_text());original[0]['prompt']='different'
            common.write_json(a.reference_dir/'input_catalog.json',original)
            with self.admitted(a,lambda *x,**kw:self.fail('comparison failed but generated')):bad=benchmark.run(a)
            self.assertEqual(bad['failed_phase'],'compare_original_evaluation')

    def test_comparison_rejects_protocol_scorer_audio_checkpoint_and_missing_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixtures(Path(temp)/'compare','full','mmar')
            with self.admitted(a,lambda *x,**kw:self.fail('read-only comparison generated')):
                _,catalog,key=reference_artifacts(a,a.reference_dir)
                self.assertEqual(comparison.check(a,catalog,key)['status'],'PASS')
                config_path=a.reference_dir/'run_config.json';config=json.loads(config_path.read_text(encoding='utf-8'))
                for field,value in (('protocol',dict(config['protocol'],max_new_tokens=300)),('scorer_sha256','different'),('checkpoint_sha256','another_model')):
                    common.write_json(config_path,dict(config,**{field:value}))
                    with self.assertRaises(ValueError):comparison.check(a,catalog,key)
                common.write_json(config_path,config)
                changed=copy.deepcopy(catalog);changed[7]['audio_source_sha256']='changed'
                with self.assertRaisesRegex(ValueError,'row7'):comparison.check(a,changed,key)
                a.reference_dir=Path(temp)/'missing'
                with self.assertRaises(FileNotFoundError):comparison.check(a,catalog,key)


class EntryTests(unittest.TestCase):
    def test_exact_registered_four_jobs_fp32_4090_and_no_ambiguous_overrides(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.model,j.benchmark) for j in jobs],[('full','mmau'),('full','mmar'),('l11_14x3','mmau'),('l11_14x3','mmar')])
        self.assertEqual(len({str(j.output_dir) for j in jobs}),4)
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.model).absolute());cmd=submit.command(j,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-c','-m','-g','-n')],['pdgpu-4090','8','32G','1','1'])
            self.assertEqual(arguments.protocol(j.dtype),old_arguments.protocol('float32'))
            rebound=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(rebound.output_dir,j.output_dir)
        for argv in (['all','--checkpoint','/one.ckpt'],['all','--output-dir','/one'],['all','--dtype','bfloat16']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)
        with self.assertRaises(ValueError):arguments.parse(['--model','full','--benchmark','mmau','--output-dir',str(jobs[0].reference_root/'other')])

    def test_preflight_once_per_model_failure_independent_and_four_submit_attempts(self):
        ready=dict(status='READY_FOR_GPU',model=dict(initial_checkpoint_sha256='fixture_initial'))
        with tempfile.TemporaryDirectory() as temp:
            for fail_preflight in (False,True):
                path=Path(temp)/f'{fail_preflight}.json'
                def check(a):return {'status':'FAILED'} if fail_preflight and a.model=='full' else ready
                with patch.object(submit.preflight,'check',side_effect=check) as pre,patch.object(submit.data,'prepare',return_value=([],{},[])),\
                     patch.object(submit.scoring,'prediction_key',return_value='model_output'),patch.object(submit.comparison,'check',return_value={'status':'PASS'}),\
                     patch.object(submit.subprocess,'run',side_effect=lambda *x,**k:types.SimpleNamespace(returncode=0,stdout='fixture',stderr='')) as vc,contextlib.redirect_stdout(io.StringIO()):
                    code=submit.main(['all','--report',str(path)])
                self.assertEqual(pre.call_count,2);self.assertEqual(vc.call_count,2 if fail_preflight else 4)
                self.assertEqual(code,1 if fail_preflight else 0)

    def test_real_bash_public_modes_preview_and_quoted_paths(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'
                +f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            cmd=[str(bash),str(registry.ROOT/'run_samsone_s2_eval_4090.sh'),'all','--check-args','--output-root',str(folder/'space root')]
            completed=subprocess.run(cmd,env=env,capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr);rows=[json.loads(s) for s in completed.stdout.splitlines()]
            self.assertEqual(len(rows),4)
            for r in rows:self.assertIn('space root',r['binding']['output_dir'])
            for mode in ('env','benchmark','submit'):
                r=subprocess.run([str(bash),str(registry.PACKAGE/'run.sh'),mode,'--help'],env=env,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)
