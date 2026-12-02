"""Real LoopRes cache/restore numerics; full benchmark inputs are fixtures."""
import contextlib
import copy
import importlib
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
from samsone_loopres_eval import arguments,registry,runtime,comparison,submit,benchmark
from samsone_eval import data,scoring,storage,arguments as original_arguments
import test_samsone_s2_eval as parent_tests
import test_samsone_eval as original_tests

ROOT=Path(__file__).resolve().parents[1]


def instance(attention='sdpa'):
    from samsone_s2_l11_22x3_loopres import recurrent as training
    obj=parent_tests.instance_fixture();lm=obj.model.text_model.model
    lm.set_attn_implementation(attention);training.install(lm)
    with torch.no_grad():
        for n,p in lm.model.named_parameters():
            if training.is_adapter_name(n) and 'query' in n:p.normal_(std=.13)
            elif training.is_adapter_name(n) and 'norm.weight' in n:p.uniform_(.8,1.2)
    reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
    from samsone_loopres_eval.recurrent import enable
    enable(lm);obj.model.eval().requires_grad_(False);obj._loopres_eval_model=registry.MODEL
    return obj,reference


def payload(native,initial='fixture_initial'):
    from samsone_s2_l11_22x3_loopres import contract
    from mizar_s3_data_prepare.io_utils import digest
    saved=dict(schema_version=3,route=contract.ROUTE,total_step=12336,cursor=[2,0],epochs=2,precision='float32',
        autocast=False,grad_scaler=None,contract=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(789456),
        code='recorded_training_sha_not_current_source_gate',initialization={'sha256':initial},dataset_seal='fixture_seal'),
        state_dict={'audio_lm.'+k:v.detach().clone() for k,v in native.state_dict().items()},optimizer='must_not_restore')
    saved['contract_sha256']=digest(saved['contract'])
    return saved


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_eager_sdpa_six_steps_vs_unchanged_training_with_padding(self):
        for backend in ('eager','sdpa'):
            obj,reference=instance(backend);lm=obj.model.text_model.model
            for length in (3,17,55):
                with torch.inference_mode():
                    prefix=torch.randn(2,length,16);whole=prefix;mask=torch.ones(2,length,dtype=torch.long)
                    mask[1,-2:]=0;cache=None
                    for step in range(6):
                        out=lm(inputs_embeds=prefix if step==0 else embed,attention_mask=mask,past_key_values=cache,use_cache=True)
                        cache=out.past_key_values
                        expected=lm.lm_head(reference(inputs_embeds=whole,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])
                        torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))
                        self.assertEqual(lm.model.last_layer_trace,registry.SCHEDULE)
                        self.assertEqual(lm.model.last_read_trace,registry.READ_TRACE)
                        self.assertEqual(lm.model.last_block_trace,registry.BLOCK_TRACE)
                        self.assertEqual(lm.model.last_cache_trace,tuple(range(54)))
                        self.assertEqual([cache.get_seq_length(i) for i in range(54)],[length+step]*54)
                        embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1)[:,None])
                        whole=torch.cat((whole,embed),1);mask=torch.cat((mask,torch.ones(2,1,dtype=torch.long)),1)
                    self.assertNotEqual(cache.layers[10].keys.data_ptr(),cache.layers[22].keys.data_ptr())
                    self.assertFalse(torch.equal(cache.layers[10].keys,cache.layers[22].keys))
            self.assertEqual([x.self_attn.layer_idx for x in lm.model.layers],list(range(30)))

    def test_cache_enable_preserves_every_parameter_value_and_full_source_trace(self):
        from samsone_s2_l11_22x3_loopres.recurrent import install,is_adapter_name
        from samsone_loopres_eval.recurrent import enable
        obj=parent_tests.instance_fixture();lm=obj.model.text_model.model;install(lm)
        with torch.no_grad():
            for n,p in lm.model.named_parameters():
                if is_adapter_name(n):p.uniform_(-.3,.3)
        ids={n:id(p) for n,p in lm.named_parameters()};state={n:v.clone() for n,v in lm.state_dict().items()}
        enable(lm);obj.model.eval().requires_grad_(False)
        self.assertEqual(ids,{n:id(p) for n,p in lm.named_parameters()})
        self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in state.items()))
        trace=[];reads=[];norms=[];handles=[]
        for i,layer in enumerate(lm.model.layers):handles.append(layer.register_forward_pre_hook(lambda _m,_v,i=i:trace.append(i)))
        handles.append(lm.model.loopres.reader.register_forward_pre_hook(lambda _m,v:reads.append(tuple(pair[2] for pair in v[0]))))
        handles.append(lm.model.norm.register_forward_hook(lambda *_:norms.append(1)))
        try:
            with torch.inference_mode():lm(inputs_embeds=torch.randn(1,5,16),use_cache=True)
        finally:
            for h in handles:h.remove()
        self.assertEqual(trace,list(registry.SCHEDULE));self.assertEqual(norms,[1])
        self.assertEqual(reads,[r[-1] for r in registry.READ_TRACE]);self.assertEqual(len(reads),73)
        self.assertFalse(any('shared_gate' in n for n in lm.state_dict()))
        self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
        with self.assertRaises(ValueError):enable(lm)
        with self.assertRaises(ValueError):enable(parent_tests.instance_fixture().model.text_model.model)

    def test_production576_width_nine_three_gqa_prefill_and_incremental(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from samsone_s2_l11_22x3_loopres.recurrent import install,is_adapter_name
        from samsone_loopres_eval.recurrent import enable
        lm=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=32,num_hidden_layers=30,vocab_size=32,
            num_attention_heads=9,num_key_value_heads=3,tie_word_embeddings=True,use_cache=False)).float().eval()
        install(lm)
        with torch.no_grad():
            for n,p in lm.model.named_parameters():
                if is_adapter_name(n) and 'query' in n:p.normal_(std=.015)
        reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config)
        self.assertEqual(sum(p.numel() for n,p in lm.model.named_parameters() if is_adapter_name(n)),105984)
        enable(lm);lm.eval().requires_grad_(False)
        with torch.inference_mode():
            x=torch.randn(1,3,576);mask=torch.ones(1,3,dtype=torch.long)
            out=lm(inputs_embeds=x,attention_mask=mask,use_cache=True)
            full=lm.lm_head(reference(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state)
            torch.testing.assert_close(out.logits,full,rtol=1e-4,atol=1e-4)
            embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1)[:,None]);mask=torch.ones(1,4,dtype=torch.long)
            next_out=lm(inputs_embeds=embed,attention_mask=mask,past_key_values=out.past_key_values,use_cache=True)
            full=lm.lm_head(reference(inputs_embeds=torch.cat((x,embed),1),attention_mask=mask,use_cache=False).last_hidden_state[:,-1])
            torch.testing.assert_close(next_out.logits[:,-1],full,rtol=1e-4,atol=1e-4)
            self.assertTrue(torch.equal(next_out.logits[:,-1].argmax(-1),full.argmax(-1)))

    def test_production_schema3_checkpoint_serializer_strict_model_only_restore(self):
        from samsone_s2_l11_22x3_loopres import checkpoint,model as training_model
        from samsone_s2_l11_22x3_loopres.recurrent import install
        obj=parent_tests.instance_fixture();trained=copy.deepcopy(obj.model);install(trained.text_model.model)
        wrapper=torch.nn.Module();wrapper.audio_lm=trained
        optimizer=torch.optim.AdamW([p for n,p in wrapper.named_parameters() if training_model.trainable_name(n)])
        for group in optimizer.param_groups:
            for p in group['params']:p.grad=torch.ones_like(p)*.01
        optimizer.step();optimizer.zero_grad(set_to_none=True)
        with tempfile.TemporaryDirectory() as temp:
            initial=Path(temp)/'original.ckpt';initial.write_bytes(b'initial_sha_fixture')
            saved=payload(trained,common.file_sha(initial))
            # Real production serialization and nonempty AdamW; final step
            # and cohort metadata are fixtures, not 12336 training updates.
            saved=checkpoint.payload(wrapper,optimizer,saved['contract'],12336,[],checkpoint.frozen_digest(wrapper))
            path=Path(temp)/'model--step-12336.ckpt';checkpoint.save(path,saved)
            a=arguments.parse(['--benchmark','mmau','--checkpoint',str(path),'--initial-checkpoint',str(initial)])
            with patch.object(runtime.native,'construct',return_value=(obj,{'checkpoint_sha256':common.file_sha(initial)})),\
                 patch.object(torch.optim,'AdamW',side_effect=AssertionError('must not restore optimizer')):
                loaded,audit=runtime.construct(a)
            self.assertTrue(all(torch.equal(v,loaded.model.state_dict()[n]) for n,v in trained.state_dict().items()))
            self.assertTrue(audit['s2_restore']['trained_loopres_loaded']);self.assertFalse(audit['s2_restore']['trained_gate_loaded'])
            self.assertFalse(audit['s2_restore']['optimizer_restored']);self.assertFalse(audit['s2_restore']['training_sha_gate'])
            self.assertEqual(audit['execution']['cache_slots'],54);self.assertEqual(audit['execution']['read_calls'],73)
            self.assertTrue(all(p.dtype==torch.float32 and not p.requires_grad for p in loaded.model.parameters()))
            self.assertTrue(all(not m.training for m in loaded.model.modules()))

    def test_wrong_contract_old_gate_architecture_format_cursor_and_checksum_rejected(self):
        from mizar_s3_data_prepare.io_utils import digest
        obj,_=instance();good=payload(obj.model);runtime.checkpoint_contract(good,registry.MODEL)
        for key,value in (('schema_version',2),('route','old_concat_gate'),('total_step',4264),('cursor',[1,0]),('precision','bfloat16')):
            bad=copy.deepcopy(good);bad[key]=value
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,registry.MODEL)
        for section,key,value in (('recipe','training_data_format','old_s2_only'),('geometry','rows',272824),
                ('geometry','steps_per_epoch',2132),('recipe','max_sequence_tokens',8192)):
            bad=copy.deepcopy(good);bad['contract'][section][key]=value;bad['contract_sha256']=digest(bad['contract'])
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,registry.MODEL)
        for key,value in (('architecture','concat_gate'),('previous_step',2),('attn_res_blocks',1),('passes',2),
                ('readout_sources',['P','B1.1','B1.2','B3.1','B3.2']),('gate','sigmoid'),('read_calls',72)):
            bad=copy.deepcopy(good);bad['contract']['recipe']['recurrence'][key]=value
            bad['contract_sha256']=digest(bad['contract'])
            with self.assertRaisesRegex(ValueError,'LoopRes'):runtime.checkpoint_contract(bad,registry.MODEL)
        bad=copy.deepcopy(good);bad['contract_sha256']='bad'
        with self.assertRaisesRegex(ValueError,'checksum'):runtime.checkpoint_contract(bad,registry.MODEL)

    def test_missing_adapter_dtype_nan_frozen_alias_and_extra_gate_rejected(self):
        obj,_=instance();good=payload(obj.model)
        for kind in ('missing','shape','dtype','nan','frozen','alias','gate'):
            bad=copy.deepcopy(good);key='audio_lm.text_model.model.model.loopres.output_query'
            if kind=='missing':bad['state_dict'].pop(key)
            elif kind=='shape':bad['state_dict'][key]=torch.zeros(1)
            elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
            elif kind=='nan':bad['state_dict'][key][0]=float('nan')
            elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
            elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
            else:bad['state_dict']['audio_lm.text_model.model.model.shared_gate.linear.bias']=torch.zeros(16)
            with self.assertRaises(ValueError,msg=kind):runtime.restore_state(obj.model,bad,registry.MODEL)

    def test_initialization_mismatch_rejected_before_restore(self):
        obj,_=instance();saved=payload(obj.model)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.ckpt';torch.save(saved,path)
            a=arguments.parse(['--benchmark','mmau','--checkpoint',str(path)])
            with patch.object(runtime.native,'construct',return_value=(parent_tests.instance_fixture(),{'checkpoint_sha256':'wrong'})),\
                 patch.object(runtime,'restore_state',side_effect=AssertionError('must not load')):
                with self.assertRaisesRegex(ValueError,'initialization'):runtime.construct(a)

    def test_native_public_eos100_cache_probe_no_eot_and_no_hook_leak(self):
        for eos in (True,False):
            obj,_=instance();lm=obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
            with tempfile.TemporaryDirectory() as temp:
                import soundfile as sf
                path=Path(temp)/'actual.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[path],'WHAT? a) one b) two',verify_cache=True)
                reference=runtime.generate(obj,[path],'WHAT? a) one b) two',observers=False)
            self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
            for key in ('prefix','prompt_token_ids','generated_token_ids','generated_text'):self.assertEqual(observed[key],reference[key])
            self.assertEqual(observed['cache_reference']['status'],'PASS');self.assertEqual(observed['cache_reference']['steps'],3)
            self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ')
            self.assertNotIn(0,observed['prompt_token_ids']);self.assertEqual(observed['checked_forwards'],1 if eos else 100)
            self.assertEqual(observed['audio_encoder_calls'],1)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_bad_cache_precision_and_positions_rejected(self):
        from transformers.cache_utils import DynamicCache
        obj,_=instance();decoder=obj.model.text_model.model.model;x=torch.randn(1,3,16)
        with torch.inference_mode():out=decoder(inputs_embeds=x,use_cache=True)
        with self.assertRaises(ValueError):decoder(inputs_embeds=x.bfloat16())
        with self.assertRaises(ValueError):decoder(inputs_embeds=x,use_cache=False,past_key_values=out.past_key_values)
        with self.assertRaises(ValueError):decoder(inputs_embeds=x,cache_position=torch.arange(3)+1)
        bad=DynamicCache();bad.update(torch.randn(1,1,3,8),torch.randn(1,1,3,8),0)
        with self.assertRaisesRegex(ValueError,'54'):decoder(inputs_embeds=x,past_key_values=bad,use_cache=True)
        with self.assertRaises(ValueError):decoder(inputs_embeds=x,past_key_values=(),use_cache=True)

class Pipeline(unittest.TestCase):
    def fixture(self,folder,name,task):
        old,records=original_tests.FullEvaluation().fixtures(folder,task)
        a=arguments.parse(['--model',name,'--benchmark',task,'--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
            '--evaluation-script',str(old.evaluation_script),'--output-dir',str(folder/'late_out'),'--reference-root',str(folder/'reference'),
            *(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return a,records

    @contextlib.contextmanager
    def admitted(self,a,generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers();module,method=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        audit=dict(original_tests.MODEL,initial_checkpoint_sha256='fixture_initial',execution={'schedule':list(registry.MODELS[a.model]['schedule'])})
        real_sha=common.file_sha
        with patch.object(module,method,return_value={'status':'PASS','fixture':True}),patch.object(benchmark.environment,'check',return_value=original_tests.ENV),\
             patch.object(benchmark.runtime,'construct',return_value=(object(),audit)),patch.object(benchmark.runtime,'generate',side_effect=generate),\
             patch.object(comparison.common,'file_sha',side_effect=lambda p:'fixture_initial' if Path(p)==a.initial_checkpoint else real_sha(p)),\
             contextlib.redirect_stdout(io.StringIO()),patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}):yield

    def test_both_full1000_original_scorers_input_comparison_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for name in registry.MODELS:
                for task in ('mmau','mmar'):
                    a,records=self.fixture(Path(temp)/name/task,name,task);calls=[]
                    def generate(_m,_p,prompt,observers=True,verify_cache=False):
                        calls.append(prompt);out=original_tests.generation(prompt)
                        if verify_cache:out['cache_reference']={'status':'PASS'}
                        return out
                    with self.admitted(a,generate):
                        parent_tests.reference_artifacts(a,a.reference_dir);result=benchmark.run(a)
                    self.assertEqual(result['status'],'PASS',result);self.assertEqual(len(calls),1001)
                    self.assertEqual(result['rows_completed'],1000);self.assertEqual(result['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(result['official_evaluation']['total_accuracy_percent'],25.)
                    rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                    self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                    self.assertEqual(sum(not r['generation']['generated_text'] for r in rows),250)
                    self.assertTrue(result['comparison']['prompt_order_audio_content_equal'])
                    if task=='mmar':self.assertIn('b)  c) blue',rows[0]['sample']['prompt'])
                    raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(a,lambda *x,**k:self.fail('completed rows regenerated')):again=benchmark.run(a)
                    self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],1000)
                    self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_both_tasks_interruption13_then987_partial_backup_and_reference_change_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                name=registry.MODEL
                a,_=self.fixture(Path(temp)/name/task,name,task);count=0
                def generate(_m,_p,prompt,observers=True,verify_cache=False):
                    nonlocal count
                    if observers:
                        count+=1
                        if count==14:raise RuntimeError('explicit fixture interruption')
                    out=original_tests.generation(prompt)
                    if verify_cache:out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):
                    parent_tests.reference_artifacts(a,a.reference_dir);first=benchmark.run(a)
                self.assertEqual(first['status'],'FAILED');self.assertEqual(first['rows_completed'],13)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(_m,_p,prompt,**kw):calls.append(prompt);return original_tests.generation(prompt)
                with self.admitted(a,finish):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),987)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                old=json.loads((a.reference_dir/'input_catalog.json').read_text(encoding='utf-8'));old[0]['audio_source_sha256']='different'
                common.write_json(a.reference_dir/'input_catalog.json',old)
                with self.admitted(a,lambda *x,**kw:self.fail('reference mismatch generated')):bad=benchmark.run(a)
                self.assertEqual(bad['failed_phase'],'compare_original_evaluation')


class EntryTests(unittest.TestCase):
    def test_preflight_only_checks_each_model_once_and_never_submits(self):
        ready={'status':'READY_FOR_GPU','model':{'initial_checkpoint_sha256':'fixture_initial'}}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'cpu.json'
            with patch.object(submit.preflight,'check',return_value=ready) as pre,\
                 patch.object(submit.data,'prepare',return_value=([],{},[])),\
                 patch.object(submit.scoring,'prediction_key',return_value='model_output'),\
                 patch.object(submit.comparison,'check',return_value={'status':'PASS'}) as compared,\
                 patch.object(submit.subprocess,'run',side_effect=AssertionError('CPU preflight cannot submit')),\
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['all','--preflight-only','--report',str(path)]),0)
            self.assertEqual(pre.call_count,1);self.assertEqual(compared.call_count,2)
            report=json.loads(path.read_text());self.assertEqual(report['status'],'READY_FOR_GPU')
            self.assertTrue(all(not job['vc_attempted'] for job in report['jobs']))

    def test_exact_paths_two_only_resources_protocol_independent_previous_default(self):
        from samsone_s2_eval import submit as previous
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.model,j.benchmark) for j in jobs],[(n,t) for n in registry.MODELS for t in ('mmau','mmar')])
        self.assertEqual(len(jobs),2);self.assertEqual(len({str(j.output_dir) for j in jobs}),2)
        expected_runs={registry.MODEL:'formal_20261201_162639566531639'}
        for job in jobs:
            self.assertIn(expected_runs[job.model],str(job.checkpoint));self.assertEqual(job.checkpoint.name,'model--step-12336.ckpt')
            self.assertIn('samsone134m_ac_full_avqa_l11_22x3_loopres_eval_fp32_step12336_v1',str(job.output_dir))
            cmd=submit.command(job,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            self.assertEqual(arguments.protocol('float32'),original_arguments.protocol('float32'))
            self.assertEqual(arguments.parse(shlex.split(cmd[-1])[3:]).checkpoint,job.checkpoint)
        self.assertEqual({j.model for j in previous.planned(previous.parse_args(['all','--check-args']))},{'full','l11_14x3'})
        for argv in (['all','--model','l11_22x2'],['all','--model','l11_14x3'],['all','--checkpoint','/one.ckpt'],['all','--dtype','bfloat16']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)

    def test_per_model_cpu_preflight_once_independent_failures_and_vc_failure_continues(self):
        ready={'status':'READY_FOR_GPU','model':{'initial_checkpoint_sha256':'fixture_initial'}}
        with tempfile.TemporaryDirectory() as temp:
            for scenario in ('all_pass','first_model_fails','one_vc_fails'):
                def check(a):return {'status':'FAILED'} if scenario=='first_model_fails' and a.model==registry.MODEL else ready
                calls=[]
                def vc(*x,**kw):
                    calls.append(x);return types.SimpleNamespace(returncode=1 if scenario=='one_vc_fails' and len(calls)==1 else 0,stdout='fixture',stderr='')
                path=Path(temp)/(scenario+'.json')
                with patch.object(submit.preflight,'check',side_effect=check) as pre,patch.object(submit.data,'prepare',return_value=([],{},[])),\
                     patch.object(submit.scoring,'prediction_key',return_value='model_output'),patch.object(submit.comparison,'check',return_value={'status':'PASS'}),\
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):status=submit.main(['all','--report',str(path)])
                self.assertEqual(pre.call_count,1);self.assertEqual(len(calls),0 if scenario=='first_model_fails' else 2)
                self.assertEqual(status,0 if scenario=='all_pass' else 1)

    def test_real_bash_new_entry_help_preview_quoting_and_no_asset_access(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            r=subprocess.run([str(bash),str(registry.ROOT/'run_samsone_loopres_eval_3090.sh'),'all','--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);rows=[json.loads(line) for line in r.stdout.splitlines()]
            self.assertEqual(len(rows),2);self.assertEqual({r['binding']['model'] for r in rows},set(registry.MODELS))
            for row in rows:self.assertIn('space root',row['binding']['output_dir'])
            for mode in ('env','benchmark','submit'):
                r=subprocess.run([str(bash),str(registry.PACKAGE/'run.sh'),mode,'--help'],env=env,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)

    def test_mother_files_and_native_protocol_helpers_unchanged(self):
        value=json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
        for key,digest in value['files'].items():self.assertEqual(__import__('hashlib').sha256((ROOT/key).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),digest,key)
        for name in ('comparison.py',):
            self.assertEqual((registry.PACKAGE/name).read_text(encoding='utf-8'),(registry.ROOT/'samsone_s2_eval'/name).read_text(encoding='utf-8'))
