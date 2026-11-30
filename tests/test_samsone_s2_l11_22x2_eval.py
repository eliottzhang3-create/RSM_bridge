"""Real FP32 two-pass decoder/cache numerics and full1000 benchmark fixtures."""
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
from samsone_s2_l11_22x2_eval import arguments,registry,runtime,comparison,submit,benchmark
from samsone_s2_l11_22x2_concat_gate import recurrent as training,contract
from samsone_eval import data,scoring,storage,arguments as original_arguments
import test_samsone_s2_eval as parent_tests
import test_samsone_eval as original_tests

ROOT=Path(__file__).resolve().parents[1]
NAME='l11_22x2'


def model(attention='sdpa'):
    obj=parent_tests.instance_fixture();lm=obj.model.text_model.model;lm.set_attn_implementation(attention)
    training.install(lm)
    with torch.no_grad():
        lm.model.shared_gate.linear.weight.normal_(0,.03);lm.model.shared_gate.linear.bias.fill_(-.625)
    reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
    from samsone_s2_l11_22x2_eval.recurrent import enable
    enable(lm,NAME);obj.model.eval().requires_grad_(False);obj._s2_eval_model=NAME
    return obj,reference


def payload(native):
    return dict(schema_version=2,route=contract.ROUTE,total_step=4264,cursor=[2,0],epochs=2,precision='float32',autocast=False,grad_scaler=None,
        contract=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(272824),code='recorded_training_code_differs'),
        contract_sha256='recorded_only',state_dict={'audio_lm.'+k:v.detach().clone() for k,v in native.state_dict().items()},
        optimizer='unused_fixture',random_state_by_rank='unused_fixture')


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_eager_sdpa_three_prefix_lengths_six_steps_42_independent_cache_slots(self):
        for attention in ('eager','sdpa'):
            obj,reference=model(attention);lm=obj.model.text_model.model
            for length in (3,17,55):
                with torch.inference_mode():
                    prefix=torch.randn(1,length,16);whole=prefix;mask=torch.ones(1,length,dtype=torch.long);cache=None
                    for step in range(6):
                        out=lm(inputs_embeds=prefix if step==0 else embed,attention_mask=mask,past_key_values=cache,use_cache=True)
                        cache=out.past_key_values
                        expected=lm.lm_head(reference(inputs_embeds=whole,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])
                        torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))
                        self.assertEqual(lm.model.last_layer_trace,contract.SCHEDULE);self.assertEqual(lm.model.last_gate_trace,(1,2))
                        self.assertEqual(lm.model.last_cache_trace,tuple(range(42)));self.assertEqual(lm.model.last_final_norm_calls,1)
                        self.assertEqual(len(cache),42);self.assertEqual([cache.get_seq_length(i) for i in range(42)],[length+step]*42)
                        embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1).unsqueeze(-1));whole=torch.cat((whole,embed),1)
                        mask=torch.cat((mask,torch.ones(1,1,dtype=torch.long)),1)
                for first in range(10,22):
                    self.assertNotEqual(cache.layers[first].keys.data_ptr(),cache.layers[first+12].keys.data_ptr())
                    self.assertFalse(torch.equal(cache.layers[first].keys,cache.layers[first+12].keys))
            self.assertEqual([l.self_attn.layer_idx for l in lm.model.layers],list(range(30)))

    def test_each_loop_layer_twice_gate_positions22_34_and_parameter_objects_preserved(self):
        from collections import Counter
        from samsone_s2_l11_22x2_eval.recurrent import enable
        obj=parent_tests.instance_fixture();lm=obj.model.text_model.model;training.install(lm)
        with torch.no_grad():lm.model.shared_gate.linear.weight.normal_(0,.02);lm.model.shared_gate.linear.bias.fill_(.8125)
        ids={n:id(p) for n,p in lm.named_parameters()};state={n:p.clone() for n,p in lm.state_dict().items()}
        enable(lm,NAME);lm.eval().requires_grad_(False)
        self.assertEqual(ids,{n:id(p) for n,p in lm.named_parameters()})
        self.assertTrue(all(torch.equal(v,state[n]) for n,v in lm.state_dict().items()))
        trace=[];gates=[];norms=[];handles=[]
        for i,l in enumerate(lm.model.layers):handles.append(l.register_forward_pre_hook(lambda _m,_v,i=i:trace.append(i)))
        handles += [lm.model.shared_gate.register_forward_hook(lambda *_:gates.append(len(trace))),lm.model.norm.register_forward_hook(lambda *_:norms.append(1))]
        try:
            with torch.inference_mode():lm(inputs_embeds=torch.randn(1,3,16),use_cache=True)
        finally:
            for h in handles:h.remove()
        self.assertEqual(trace,list(contract.SCHEDULE));self.assertEqual(gates,[22,34]);self.assertEqual(len(norms),1)
        self.assertEqual(Counter(trace),Counter({i:2 if 10<=i<22 else 1 for i in range(30)}))
        self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
        with self.assertRaises(ValueError):enable(lm,NAME)

    def test_wrong_training_decoder_rejected_even_with_identical_state_shapes(self):
        from samsone_s2_l11_14x3_concat_gate.recurrent import install
        from samsone_s2_l11_22x2_eval.recurrent import enable
        obj=parent_tests.instance_fixture();install(obj.model.text_model.model)
        with self.assertRaisesRegex(ValueError,'corresponding'):enable(obj.model.text_model.model,NAME)

    def test_complete_fp32_checkpoint_restores_all_trained_values_and_gate_without_optimizer(self):
        from samsone_s2_l11_22x2_concat_gate.model import trainable_name
        obj=parent_tests.instance_fixture();trained=copy.deepcopy(obj.model);training.install(trained.text_model.model)
        with torch.no_grad():
            for name,p in trained.named_parameters():
                if trainable_name('audio_lm.'+name):p.add_(.03125)
            trained.text_model.model.model.shared_gate.linear.weight.normal_(0,.02)
            trained.text_model.model.model.shared_gate.linear.bias.fill_(.75)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);file=folder/'model--step-4264.ckpt';torch.save(payload(trained),file)
            initial=folder/'initial.ckpt';initial.write_bytes(b'fixture_initial_identity')
            a=arguments.parse(['--benchmark','mmau','--checkpoint',str(file),'--initial-checkpoint',str(initial)])
            audit=dict(checkpoint_sha256=common.file_sha(initial),tokenizer={},whisper_config={},feature_extractor_config={})
            with patch.object(runtime.native,'construct',return_value=(obj,audit)),patch.object(torch.optim,'AdamW',side_effect=AssertionError):
                restored,report=runtime.construct(a)
            self.assertTrue(all(torch.equal(v,restored.model.state_dict()[k]) for k,v in trained.state_dict().items()))
            self.assertEqual(report['logical_layers'],42);self.assertEqual(report['execution']['gate_calls'],2)
            self.assertEqual(report['execution']['recurrent_layers_one_based'],list(range(11,23)))
            self.assertTrue(report['s2_restore']['trained_gate_loaded']);self.assertFalse(report['s2_restore']['optimizer_restored'])
            self.assertFalse(report['s2_restore']['training_sha_gate']);self.assertFalse(report['s2_restore']['training_dataset_checked'])
            self.assertTrue(all(p.dtype==torch.float32 and not p.requires_grad for p in restored.model.parameters()))
            self.assertTrue(all(not m.training for m in restored.model.modules()))

    def test_wrong_route_step_38layers_third_pass_and_two_gate_metadata_rejected(self):
        obj=parent_tests.instance_fixture();training.install(obj.model.text_model.model);good=payload(obj.model)
        runtime.checkpoint_contract(good,NAME)
        for key,value in (('route','wrong'),('total_step',2132),('cursor',[1,0]),('schema_version',1),('precision','bfloat16')):
            bad=copy.deepcopy(good);bad[key]=value
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,NAME)
        for key,value in (('passes',3),('logical_layers',38),('gate_calls',3),('layers_one_based',[11,12,13,14]),('gate_first_pass',False)):
            bad=copy.deepcopy(good);bad['contract']['recipe']['recurrence'][key]=value
            with self.assertRaisesRegex(ValueError,'architecture'):runtime.checkpoint_contract(bad,NAME)

    def test_missing_gate_shape_dtype_nonfinite_frozen_and_alias_rejected(self):
        obj=parent_tests.instance_fixture();training.install(obj.model.text_model.model);good=payload(obj.model)
        for kind in ('missing','shape','dtype','nan','frozen','alias','extra'):
            bad=copy.deepcopy(good);key='audio_lm.text_model.model.model.shared_gate.linear.weight'
            if kind=='missing':bad['state_dict'].pop(key)
            elif kind=='shape':bad['state_dict'][key]=torch.zeros(1)
            elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
            elif kind=='nan':bad['state_dict'][key][0,0]=float('nan')
            elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
            elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
            else:bad['state_dict']['audio_lm.extra']=torch.zeros(1)
            with self.assertRaises(ValueError,msg=kind):runtime.restore_state(obj.model,bad,NAME)

    def test_native_generation_eos100_no_eot_observation_parity_and_new_sample_cache(self):
        for eos in (True,False):
            obj,_=model();lm=obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
            with tempfile.TemporaryDirectory() as temp:
                import soundfile as sf
                path=Path(temp)/'real.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[path],'WHAT? a) one b) two',verify_cache=True)
                public=runtime.generate(obj,[path],'WHAT? a) one b) two',observers=False)
            self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
            for key in ('prefix','generated_token_ids','generated_text','prompt_token_ids'):self.assertEqual(observed[key],public[key])
            self.assertEqual(observed['cache_reference']['status'],'PASS');self.assertIn(contract.PACKAGE.name,observed['cache_reference']['reference'])
            self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ');self.assertNotIn(0,observed['prompt_token_ids'])
            self.assertEqual(observed['checked_forwards'],1 if eos else 100);self.assertEqual(observed['audio_encoder_calls'],1)
            self.assertEqual(observed['cache_slots'],42)

    def test_production_width576_heads9_kv3_gate664128_cached_prefill_and_next_token(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from samsone_s2_l11_22x2_eval.recurrent import enable
        lm=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=32,num_hidden_layers=30,vocab_size=32,
            num_attention_heads=9,num_key_value_heads=3,tie_word_embeddings=True,use_cache=True)).eval()
        training.install(lm);lm.model.eval();lm.config.use_cache=False
        with torch.no_grad():lm.model.shared_gate.linear.weight.normal_(0,.002);lm.model.shared_gate.linear.bias.fill_(.3)
        reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config)
        self.assertEqual(sum(p.numel() for p in lm.model.shared_gate.parameters()),664128)
        enable(lm,NAME);lm.eval().requires_grad_(False)
        with torch.inference_mode():
            prefix=torch.randn(1,3,576);mask=torch.ones(1,3,dtype=torch.long);out=lm(inputs_embeds=prefix,attention_mask=mask,use_cache=True)
            expected=lm.lm_head(reference(inputs_embeds=prefix,attention_mask=mask,use_cache=False).last_hidden_state)
            torch.testing.assert_close(out.logits,expected,rtol=1e-4,atol=1e-4)
            embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1).unsqueeze(-1));mask=torch.ones(1,4,dtype=torch.long)
            out=lm(inputs_embeds=embed,attention_mask=mask,past_key_values=out.past_key_values,use_cache=True)
            expected=lm.lm_head(reference(inputs_embeds=torch.cat((prefix,embed),1),attention_mask=mask,use_cache=False).last_hidden_state[:,-1])
            torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
            self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))


class Pipeline(unittest.TestCase):
    def fixture(self,folder,task):
        old,records=original_tests.FullEvaluation().fixtures(folder,task)
        a=arguments.parse(['--benchmark',task,'--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
            '--evaluation-script',str(old.evaluation_script),'--output-dir',str(folder/'two_out'),'--reference-root',str(folder/'reference'),
            *(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return a,records

    @contextlib.contextmanager
    def admitted(self,a,generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers();module,method=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        audit=dict(original_tests.MODEL,initial_checkpoint_sha256='fixture_initial',execution={'schedule':list(contract.SCHEDULE)})
        real_sha=common.file_sha
        with patch.object(module,method,return_value={'status':'PASS','fixture':True}),patch.object(benchmark.environment,'check',return_value=original_tests.ENV),\
             patch.object(benchmark.runtime,'construct',return_value=(object(),audit)),patch.object(benchmark.runtime,'generate',side_effect=generate),\
             patch.object(comparison.common,'file_sha',side_effect=lambda p:'fixture_initial' if Path(p)==a.initial_checkpoint else real_sha(p)),\
             contextlib.redirect_stdout(io.StringIO()),patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}):yield

    def test_both_full1000_original_scorers_parquet_order_mmar_slots_empty_denominator_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                a,records=self.fixture(Path(temp)/task,task);calls=[]
                def generate(_m,_p,prompt,observers=True,verify_cache=False):
                    calls.append(prompt);out=original_tests.generation(prompt)
                    if verify_cache:out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):
                    parent_tests.reference_artifacts(a,a.reference_dir);report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report);self.assertEqual(report['rows_completed'],1000)
                self.assertEqual(report['official_evaluation']['reported_rows'],1000);self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                self.assertEqual(len(calls),1001);self.assertTrue(report['comparison']['prompt_order_audio_content_equal'])
                rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                self.assertEqual(sum(not r['generation']['generated_text'] for r in rows),250)
                if task=='mmar':self.assertIn('b)  c) blue',rows[0]['sample']['prompt'])
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admitted(a,lambda *x,**kw:self.fail('completed rows regenerated')):again=benchmark.run(a)
                self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],1000)
                self.assertEqual((a.output_dir/'raw_generations.jsonl').read_bytes(),raw)

    def test_interruption13_resume987_partial_backup_and_original_audio_mismatch_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'case','mmar');count=0
            def generate(_m,_p,prompt,observers=True,verify_cache=False):
                nonlocal count
                if observers:
                    count+=1
                    if count==14:raise RuntimeError('fixture interruption')
                out=original_tests.generation(prompt)
                if verify_cache:out['cache_reference']={'status':'PASS'}
                return out
            with self.admitted(a,generate):
                parent_tests.reference_artifacts(a,a.reference_dir);first=benchmark.run(a)
            self.assertEqual(first['rows_completed'],13);self.assertEqual(first['official_evaluation']['status'],'NOT_RUN')
            with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
            calls=[]
            def finish(_m,_p,prompt,**kw):calls.append(prompt);return original_tests.generation(prompt)
            with self.admitted(a,finish):last=benchmark.run(a)
            self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),987)
            self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
            ref=json.loads((a.reference_dir/'input_catalog.json').read_text(encoding='utf-8'));ref[0]['audio_source_sha256']='changed'
            common.write_json(a.reference_dir/'input_catalog.json',ref)
            with self.admitted(a,lambda *x,**kw:self.fail('mismatching inputs generated')):bad=benchmark.run(a)
            self.assertEqual(bad['failed_phase'],'compare_original_evaluation')


class EntryTests(unittest.TestCase):
    def test_default_two_jobs_exact_checkpoint_fp32_resources_and_previous_entry_unchanged(self):
        from samsone_s2_eval import submit as previous
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.model,j.benchmark) for j in jobs],[(NAME,'mmau'),(NAME,'mmar')])
        expected='/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l11_22x2_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_145348165513732/formal/checkpoints/model--step-4264.ckpt'
        self.assertEqual(jobs[0].checkpoint,Path(expected).absolute());self.assertEqual(len({str(j.output_dir) for j in jobs}),2)
        for job in jobs:
            self.assertIn(registry.NAMESPACE,str(job.output_dir));cmd=submit.command(job,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-4090','1','8','32G','1'])
            self.assertEqual(arguments.protocol('float32'),original_arguments.protocol('float32'))
            self.assertEqual(arguments.parse(shlex.split(cmd[-1])[3:]).checkpoint,job.checkpoint)
        self.assertEqual(len(previous.planned(previous.parse_args(['all','--check-args']))),4)
        for argv in (['all','--model','l11_14x3'],['all','--dtype','bfloat16'],['all','--output-dir','/one']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)

    def test_cpu_once_blocks_both_on_failure_and_single_vc_failure_continues(self):
        ready={'status':'READY_FOR_GPU','model':{'initial_checkpoint_sha256':'fixture_initial'}}
        with tempfile.TemporaryDirectory() as temp:
            for scenario in ('pass','cpu_failure','first_vc_failure','cpu_only'):
                calls=[]
                def vc(*x,**kw):
                    calls.append(x);return types.SimpleNamespace(returncode=1 if scenario=='first_vc_failure' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(submit.preflight,'check',return_value={'status':'FAILED'} if scenario=='cpu_failure' else ready) as pre,\
                     patch.object(submit.data,'prepare',return_value=([],{},[])),patch.object(submit.scoring,'prediction_key',return_value='model_output'),\
                     patch.object(submit.comparison,'check',return_value={'status':'PASS'}),patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/(scenario+'.json')),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(pre.call_count,1);self.assertEqual(len(calls),0 if scenario in ('cpu_failure','cpu_only') else 2)
                self.assertEqual(status,1 if scenario in ('cpu_failure','first_vc_failure') else 0)

    def test_real_bash_two_job_preview_help_quoted_paths_and_asset_free_import(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            r=subprocess.run([str(bash),str(registry.ROOT/'run_samsone_s2_l11_22x2_eval_4090.sh'),'all','--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);rows=[json.loads(line) for line in r.stdout.splitlines()]
            self.assertEqual(len(rows),2)
            for row in rows:self.assertIn('space root',row['binding']['output_dir'])
            for mode in ('env','benchmark','submit'):
                r=subprocess.run([str(bash),str(registry.PACKAGE/'run.sh'),mode,'--help'],env=env,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)

    def test_copied_mother_and_existing_training_sources_unchanged(self):
        value=json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
        for key,digest in value['files'].items():self.assertEqual(common.file_sha(ROOT/key),digest,key)
        for name in ('comparison.py','preflight.py'):
            self.assertEqual((registry.PACKAGE/name).read_text(encoding='utf-8'),(registry.ROOT/'samsone_s2_late_eval'/name).read_text(encoding='utf-8'))
