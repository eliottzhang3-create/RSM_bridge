"""Real L11-25/L11-22 three-pass model/cache numerics; full benchmark inputs are fixtures."""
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
from samsone_ac_full_avqa_eval import arguments,registry,runtime,comparison,submit,benchmark
from samsone_eval import data,scoring,storage,arguments as original_arguments
import test_samsone_s2_eval as parent_tests
import test_samsone_eval as original_tests

ROOT=Path(__file__).resolve().parents[1]
RECURRENT={k:v for k,v in registry.MODELS.items() if k!='full'}


def training_modules(name):
    package=registry.MODELS[name]['package']
    return (importlib.import_module(package+'.recurrent'),importlib.import_module(package+'.contract'))


def instance(name,attention='sdpa'):
    obj=parent_tests.instance_fixture();lm=obj.model.text_model.model
    lm.set_attn_implementation(attention)
    training,_=training_modules(name);training.install(lm)
    with torch.no_grad():
        lm.model.shared_gate.linear.weight.normal_(0,.03)
        lm.model.shared_gate.linear.bias.fill_(-.625 if name=='l11_25x3' else .375)
    reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
    from samsone_ac_full_avqa_eval.recurrent import enable
    enable(lm,name);obj.model.eval().requires_grad_(False);obj._s2_eval_model=name
    return obj,reference


def saved_payload(native,name):
    contract=importlib.import_module(registry.MODELS[name]['package']+'.contract')
    value=dict(schema_version=registry.MODELS[name]['schema'],route=registry.MODELS[name]['route'],total_step=12336,cursor=[2,0],epochs=2,
        precision='float32',autocast=False,grad_scaler=None,
        contract=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(789456),code='training_sha_metadata_only'),
        contract_sha256='metadata_only',state_dict={'audio_lm.'+k:v.detach().clone() for k,v in native.state_dict().items()},
        optimizer='must_not_restore',random_state_by_rank='must_not_restore')
    from mizar_s3_data_prepare.io_utils import digest
    value['contract']['initialization']={'sha256':'fixture_initial'}
    value['contract_sha256']=digest(value['contract'])
    return value


class Models(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_both_ranges_eager_sdpa_60_54slot_sixstep_cache_vs_original_training(self):
        for name,spec in RECURRENT.items():
            for attention in ('eager','sdpa'):
                obj,reference=instance(name,attention);lm=obj.model.text_model.model
                for length in (3,17,55):
                    with torch.inference_mode():
                        prefix=torch.randn(1,length,16);whole=prefix;mask=torch.ones(1,length,dtype=torch.long);cache=None
                        for step in range(6):
                            out=lm(inputs_embeds=prefix if step==0 else embed,attention_mask=mask,past_key_values=cache,use_cache=True)
                            cache=out.past_key_values
                            expected=lm.lm_head(reference(inputs_embeds=whole,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])
                            torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                            self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))
                            self.assertEqual(lm.model.last_layer_trace,spec['schedule']);self.assertEqual(lm.model.last_gate_trace,(1,2,3))
                            self.assertEqual(lm.model.last_cache_trace,tuple(range(len(spec['schedule']))));self.assertEqual(lm.model.last_final_norm_calls,1)
                            self.assertEqual([cache.get_seq_length(i) for i in range(len(spec['schedule']))],[length+step]*len(spec['schedule']))
                            embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1).unsqueeze(-1))
                            whole=torch.cat((whole,embed),1);mask=torch.cat((mask,torch.ones(1,1,dtype=torch.long)),1)
                    start=spec['core'][0]
                    self.assertNotEqual(cache.layers[start].keys.data_ptr(),cache.layers[start+len(spec['core'])].keys.data_ptr())
                    self.assertFalse(torch.equal(cache.layers[start].keys,cache.layers[start+len(spec['core'])].keys))
                self.assertEqual([l.self_attn.layer_idx for l in lm.model.layers],list(range(30)))

    def test_physical_layers_gate_positions_parameters_and_nonconstant_trained_gate_preserved(self):
        from samsone_ac_full_avqa_eval.recurrent import enable
        from collections import Counter
        for name,spec in RECURRENT.items():
            obj=parent_tests.instance_fixture();lm=obj.model.text_model.model;training,_=training_modules(name);training.install(lm)
            with torch.no_grad():lm.model.shared_gate.linear.weight.normal_(0,.02);lm.model.shared_gate.linear.bias.fill_(.8125)
            ids={n:id(p) for n,p in lm.named_parameters()};before={n:p.clone() for n,p in lm.state_dict().items()}
            enable(lm,name);obj.model.eval().requires_grad_(False)
            self.assertEqual(ids,{n:id(p) for n,p in lm.named_parameters()})
            self.assertTrue(all(torch.equal(v,before[n]) for n,v in lm.state_dict().items()))
            trace=[];gates=[];handles=[]
            for i,layer in enumerate(lm.model.layers):handles.append(layer.register_forward_pre_hook(lambda _m,_v,i=i:trace.append(i)))
            handles.append(lm.model.shared_gate.register_forward_hook(lambda *_:gates.append(len(trace))))
            try:
                with torch.inference_mode():lm(inputs_embeds=torch.randn(1,3,16),use_cache=True)
            finally:
                for h in handles:h.remove()
            self.assertEqual(trace,list(spec['schedule']))
            self.assertEqual(gates,[25,40,55] if name=='l11_25x3' else [22,34,46])
            self.assertEqual(Counter(trace),Counter({i:3 if i in spec['core'] else 1 for i in range(30)}))
            self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
            with self.assertRaises(ValueError):enable(lm,name)

    def test_wrong_decoder_range_rejected_before_cache_adaptation(self):
        from samsone_ac_full_avqa_eval.recurrent import enable
        for name in RECURRENT:
            obj=parent_tests.instance_fixture();training,_=training_modules(name);training.install(obj.model.text_model.model)
            other=next(n for n in RECURRENT if n!=name)
            with self.assertRaisesRegex(ValueError,'corresponding'):enable(obj.model.text_model.model,other)

    def test_actual_production_checkpoint_payload_restore_all_three_models_no_optimizer(self):
        for name,spec in registry.MODELS.items():
            obj=parent_tests.instance_fixture();initial_native=copy.deepcopy(obj.model);trained=copy.deepcopy(initial_native)
            if name!='full':
                training,_=training_modules(name);training.install(trained.text_model.model)
            is_trainable=importlib.import_module(spec['package']+'.model').trainable_name
            with torch.no_grad():
                for key,p in trained.named_parameters():
                    if is_trainable('audio_lm.'+key):p.add_(.03125)
                if name!='full':
                    trained.text_model.model.model.shared_gate.linear.weight.normal_(0,.02)
                    trained.text_model.model.model.shared_gate.linear.bias.fill_(.75)
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);file=folder/'model--step-12336.ckpt'
                initial=folder/'original.ckpt';initial.write_bytes(b'fixture_initial_identity')
                saved=saved_payload(trained,name);saved['contract']['initialization']['sha256']=common.file_sha(initial)
                wrapper=torch.nn.Module();wrapper.audio_lm=trained
                optimizer=torch.optim.AdamW([p for n,p in wrapper.named_parameters() if is_trainable(n)])
                for group in optimizer.param_groups:
                    for p in group['params']:p.grad=torch.ones_like(p)*.0001
                optimizer.step();optimizer.zero_grad(set_to_none=True)
                checkpoint=importlib.import_module(spec['package']+'.checkpoint')
                # Production serializer, real nonempty AdamW state; the large
                # final step/data are explicit metadata fixtures, not training.
                saved=checkpoint.payload(wrapper,optimizer,saved['contract'],registry.STEP,[],checkpoint.frozen_digest(wrapper))
                checkpoint.save(file,saved)
                a=arguments.parse(['--model',name,'--benchmark','mmau','--checkpoint',str(file),'--initial-checkpoint',str(initial)])
                audit=dict(checkpoint_sha256=common.file_sha(initial),tokenizer={},whisper_config={},feature_extractor_config={})
                with patch.object(runtime.native,'construct',return_value=(obj,audit)),patch.object(torch.optim,'AdamW',side_effect=AssertionError):
                    loaded,report=runtime.construct(a)
                self.assertTrue(all(torch.equal(v,loaded.model.state_dict()[n]) for n,v in trained.state_dict().items()))
                self.assertEqual(report['s2_restore']['trained_gate_loaded'],name!='full');self.assertFalse(report['s2_restore']['optimizer_restored'])
                self.assertFalse(report['s2_restore']['training_sha_gate']);self.assertEqual(report['execution']['recurrent_layers_one_based'],[i+1 for i in spec['core']])
                self.assertTrue(all(p.dtype==torch.float32 and not p.requires_grad for p in loaded.model.parameters()))
                self.assertTrue(all(not m.training for m in loaded.model.modules()))

    def test_training_format_geometry_checksum_and_single_pass_recurrence_rejected(self):
        from mizar_s3_data_prepare.io_utils import digest
        for name in registry.MODELS:
            obj=parent_tests.instance_fixture();good=saved_payload(obj.model,name)
            runtime.checkpoint_contract(good,name)
            for section,key,value in (('recipe','training_data_format','old_s2_only'),('recipe','max_sequence_tokens',8192),
                    ('geometry','steps_per_epoch',2132),('geometry','rows',272824),('geometry','global_batch_size',256),
                    ('recipe','recurrence',{'passes':2})):
                bad=copy.deepcopy(good);bad['contract'][section][key]=value;bad['contract_sha256']=digest(bad['contract'])
                with self.assertRaises(ValueError,msg=(name,section,key)):runtime.checkpoint_contract(bad,name)
            bad=copy.deepcopy(good);bad['contract_sha256']='forged'
            with self.assertRaisesRegex(ValueError,'checksum'):runtime.checkpoint_contract(bad,name)

    def test_original_initialization_mismatch_rejected_before_state_load(self):
        name='full';obj=parent_tests.instance_fixture();saved=saved_payload(obj.model,name)
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'model.ckpt';torch.save(saved,p)
            a=arguments.parse(['--model',name,'--benchmark','mmau','--checkpoint',str(p)])
            with patch.object(runtime.native,'construct',return_value=(obj,{'checkpoint_sha256':'wrong_original'})),\
                 patch.object(runtime,'restore_state',side_effect=AssertionError('must not load mismatched initialization')):
                with self.assertRaisesRegex(ValueError,'initialization'):runtime.construct(a)

    def test_full_native_cache_and_public_eos100_without_recurrent_adapter(self):
        for eos in (True,False):
            obj=parent_tests.instance_fixture();obj._s2_eval_model='full';obj.model.eval().requires_grad_(False)
            lm=obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters():p.zero_()
                if not eos:lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
            with tempfile.TemporaryDirectory() as temp:
                import soundfile as sf
                p=Path(temp)/'real.wav';sf.write(p,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                observed=runtime.generate(obj,[p],'WHAT? a) one b) two')
                reference=runtime.native.generate(obj,[p],'WHAT? a) one b) two',observers=False)
            self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
            for key in ('prefix','prompt_token_ids','generated_token_ids','generated_text'):self.assertEqual(observed[key],reference[key])
            self.assertEqual(observed['checked_forwards'],1 if eos else 100)
            self.assertEqual(observed['audio_encoder_calls'],1);self.assertFalse(hasattr(lm.model,'shared_gate'))
            self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ')

    def test_identical_state_names_cross_route_contracts_and_wrong_step_rejected(self):
        saved={}
        for name in RECURRENT:
            obj=parent_tests.instance_fixture();training,_=training_modules(name);training.install(obj.model.text_model.model)
            saved[name]=saved_payload(obj.model,name);runtime.checkpoint_contract(saved[name],name)
        a,b=RECURRENT
        self.assertEqual(set(saved[a]['state_dict']),set(saved[b]['state_dict']))
        for name in RECURRENT:
            other=next(n for n in RECURRENT if n!=name)
            with self.assertRaises(ValueError):runtime.checkpoint_contract(saved[name],other)
            forged=copy.deepcopy(saved[name]);forged['route']=registry.MODELS[other]['route'];forged['contract']['recipe']['route']=forged['route']
            from mizar_s3_data_prepare.io_utils import digest
            forged['contract_sha256']=digest(forged['contract'])
            with self.assertRaisesRegex(ValueError,'architecture'):runtime.checkpoint_contract(forged,other)
            for key,value in (('total_step',2132),('cursor',[1,0]),('schema_version',1),('precision','bfloat16')):
                wrong=copy.deepcopy(saved[name]);wrong[key]=value
                with self.assertRaises(ValueError):runtime.checkpoint_contract(wrong,name)

    def test_missing_gate_dtype_nan_alias_frozen_and_extra_tensor_rejected(self):
        for name in RECURRENT:
            obj=parent_tests.instance_fixture();training,_=training_modules(name);training.install(obj.model.text_model.model)
            good=saved_payload(obj.model,name)
            for kind in ('missing_gate','shape','dtype','nan','frozen','alias','extra'):
                bad=copy.deepcopy(good);key='audio_lm.text_model.model.model.shared_gate.linear.weight'
                if kind=='missing_gate':bad['state_dict'].pop(key)
                elif kind=='shape':bad['state_dict'][key]=torch.zeros(1)
                elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
                elif kind=='nan':bad['state_dict'][key][0,0]=float('nan')
                elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
                elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
                else:bad['state_dict']['audio_lm.extra']=torch.zeros(1)
                with self.assertRaises(ValueError,msg=(name,kind)):runtime.restore_state(obj.model,bad,name)

    def test_native_public_generation_both_routes_eos_and100_reference_and_reset(self):
        for name in RECURRENT:
            for eos in (True,False):
                obj,_=instance(name);lm=obj.model.text_model.model
                with torch.no_grad():
                    for p in lm.parameters():p.zero_()
                    if not eos:
                        lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[3].fill_(1)
                with tempfile.TemporaryDirectory() as temp:
                    import soundfile as sf
                    path=Path(temp)/'real.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                    observed=runtime.generate(obj,[path],'WHAT? a) one b) two',verify_cache=True)
                    reference=runtime.generate(obj,[path],'WHAT? a) one b) two',observers=False)
                self.assertEqual(observed['generated_token_ids'],[0] if eos else [3]*100)
                for key in ('prefix','prompt_token_ids','generated_token_ids','generated_text'):self.assertEqual(observed[key],reference[key])
                self.assertEqual(observed['cache_reference']['status'],'PASS')
                self.assertIn(registry.MODELS[name]['package'],observed['cache_reference']['reference'])
                self.assertEqual(observed['prompt_normalized'],'what? a) one b) two answer: ');self.assertNotIn(0,observed['prompt_token_ids'])
                self.assertEqual(observed['checked_forwards'],1 if eos else 100);self.assertEqual(observed['audio_encoder_calls'],1)

    def test_production576_width_gate_both_ranges_prefill_and_incremental(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from samsone_ac_full_avqa_eval.recurrent import enable
        for name in RECURRENT:
            lm=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=32,num_hidden_layers=30,vocab_size=32,
                num_attention_heads=9,num_key_value_heads=3,tie_word_embeddings=True,use_cache=True)).eval()
            training,_=training_modules(name);training.install(lm);lm.config.use_cache=False;lm.model.eval()
            with torch.no_grad():lm.model.shared_gate.linear.weight.normal_(0,.002);lm.model.shared_gate.linear.bias.fill_(.3)
            reference=copy.deepcopy(lm.model).eval();reference.config=copy.deepcopy(reference.config)
            self.assertEqual(sum(p.numel() for p in lm.model.shared_gate.parameters()),664128)
            enable(lm,name);lm.eval().requires_grad_(False)
            with torch.inference_mode():
                prefix=torch.randn(1,3,576);out=lm(inputs_embeds=prefix,attention_mask=torch.ones(1,3,dtype=torch.long),use_cache=True)
                expected=lm.lm_head(reference(inputs_embeds=prefix,attention_mask=torch.ones(1,3,dtype=torch.long),use_cache=False).last_hidden_state)
                torch.testing.assert_close(out.logits,expected,rtol=1e-4,atol=1e-4)
                embed=lm.get_input_embeddings()(out.logits[:,-1].argmax(-1).unsqueeze(-1));whole=torch.cat((prefix,embed),1)
                out=lm(inputs_embeds=embed,attention_mask=torch.ones(1,4,dtype=torch.long),past_key_values=out.past_key_values,use_cache=True)
                expected=lm.lm_head(reference(inputs_embeds=whole,attention_mask=torch.ones(1,4,dtype=torch.long),use_cache=False).last_hidden_state[:,-1])
                torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))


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

    def test_all_six_full1000_original_scorers_input_comparison_and_completed_resume(self):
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

    def test_all_three_models_interruption13_then987_partial_backup_and_reference_change_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for name,task in zip(registry.MODELS,('mmau','mmar','mmau')):
                a,_=self.fixture(Path(temp)/name,name,task);count=0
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
            self.assertEqual(pre.call_count,3);self.assertEqual(compared.call_count,6)
            report=json.loads(path.read_text());self.assertEqual(report['status'],'READY_FOR_GPU')
            self.assertTrue(all(not job['vc_attempted'] for job in report['jobs']))

    def test_exact_paths_six_only_resources_protocol_independent_previous_default(self):
        from samsone_s2_eval import submit as previous
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.model,j.benchmark) for j in jobs],[(n,t) for n in registry.MODELS for t in ('mmau','mmar')])
        self.assertEqual(len(jobs),6);self.assertEqual(len({str(j.output_dir) for j in jobs}),6)
        expected_runs={'l11_25x3':'formal_20261201_085427850546290','l11_22x3':'formal_20261201_092517276599273','full':'formal_20261201_105252303734358'}
        for job in jobs:
            self.assertIn(expected_runs[job.model],str(job.checkpoint));self.assertEqual(job.checkpoint.name,'model--step-12336.ckpt')
            self.assertIn('samsone134m_ac_full_avqa_eval_fp32_step12336_v1',str(job.output_dir))
            cmd=submit.command(job,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-4090','1','8','32G','1'])
            self.assertEqual(arguments.protocol('float32'),original_arguments.protocol('float32'))
            self.assertEqual(arguments.parse(shlex.split(cmd[-1])[3:]).checkpoint,job.checkpoint)
        self.assertEqual({j.model for j in previous.planned(previous.parse_args(['all','--check-args']))},{'full','l11_14x3'})
        for argv in (['all','--model','l11_22x2'],['all','--model','l11_14x3'],['all','--checkpoint','/one.ckpt'],['all','--dtype','bfloat16']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)

    def test_per_model_cpu_preflight_once_independent_failures_and_vc_failure_continues(self):
        ready={'status':'READY_FOR_GPU','model':{'initial_checkpoint_sha256':'fixture_initial'}}
        with tempfile.TemporaryDirectory() as temp:
            for scenario in ('all_pass','first_model_fails','one_vc_fails'):
                def check(a):return {'status':'FAILED'} if scenario=='first_model_fails' and a.model=='l11_25x3' else ready
                calls=[]
                def vc(*x,**kw):
                    calls.append(x);return types.SimpleNamespace(returncode=1 if scenario=='one_vc_fails' and len(calls)==1 else 0,stdout='fixture',stderr='')
                path=Path(temp)/(scenario+'.json')
                with patch.object(submit.preflight,'check',side_effect=check) as pre,patch.object(submit.data,'prepare',return_value=([],{},[])),\
                     patch.object(submit.scoring,'prediction_key',return_value='model_output'),patch.object(submit.comparison,'check',return_value={'status':'PASS'}),\
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):status=submit.main(['all','--report',str(path)])
                self.assertEqual(pre.call_count,3);self.assertEqual(len(calls),4 if scenario=='first_model_fails' else 6)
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
            r=subprocess.run([str(bash),str(registry.ROOT/'run_samsone_ac_full_avqa_eval_4090.sh'),'all','--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);rows=[json.loads(line) for line in r.stdout.splitlines()]
            self.assertEqual(len(rows),6);self.assertEqual({r['binding']['model'] for r in rows},set(registry.MODELS))
            for row in rows:self.assertIn('space root',row['binding']['output_dir'])
            for mode in ('env','benchmark','submit'):
                r=subprocess.run([str(bash),str(registry.PACKAGE/'run.sh'),mode,'--help'],env=env,capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)

    def test_mother_files_and_native_protocol_helpers_unchanged(self):
        value=json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
        for key,digest in value['files'].items():self.assertEqual(common.file_sha(ROOT/key),digest,key)
        for name in ('comparison.py',):
            self.assertEqual((registry.PACKAGE/name).read_text(encoding='utf-8'),(registry.ROOT/'samsone_s2_eval'/name).read_text(encoding='utf-8'))
