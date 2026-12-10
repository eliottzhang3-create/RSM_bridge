"""Schema10/11 nested restore/cache numerics and full5000 reader/scorer/resume controls."""
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_hybrid_attn2_eval import arguments, benchmark, data, decoder, preflight, registry, runtime, submit
import importlib
from samsone356m_adqa_eval import scoring as adqa_score
from samsone_eval import storage
import test_samsone356m_eval as native_tests
import test_samsone356m_suffix_kv_eval as suffix_tests
import test_samsone356m_adqa_eval as adqa_tests
import test_samsone_eval as old_tests

ROOT = Path(__file__).resolve().parents[1]
TEMP_ROOT = ROOT/'.nested_eval_test_runtime'
TEMP_ROOT.mkdir(exist_ok=True)


def temporary():
    return tempfile.TemporaryDirectory(prefix='run_', dir=TEMP_ROOT)


def native(backend='sdpa'):
    from transformers import LlamaForCausalLM
    obj = native_tests.instance(backend)
    cfg = copy.deepcopy(obj.model.text_model.model.config); cfg.vocab_size=34111; cfg.max_position_embeddings=8192
    obj.model.text_model.model = LlamaForCausalLM(cfg).float().eval().requires_grad_(False)
    obj.model.text_model.embedding_layer = obj.model.text_model.model.get_input_embeddings()
    tokenizer, reverse, _ = suffix_tests.real_tokens(); tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    obj.model.text_model.tokenizer = tokenizer
    obj.model.text_model.tokens_map = {v:k for k,v in reverse.items()}
    obj._original_to_pruned_token_id = reverse
    return obj


ACTIVE_MODEL='hybrid_attn2'


def parse(values):
    return arguments.parse(['--model',ACTIVE_MODEL,*values])


def modules(key):
    name=registry.MODELS[key]['package']
    return types.SimpleNamespace(**{n:importlib.import_module(name+'.'+n) for n in ('adapters','checkpoint','contract','model','recurrent','preflight')})


def learned(obj,key):
    m=modules(key); wrapped=m.model.TrainingModel(obj.model).eval()
    with torch.no_grad():
        for name,p in wrapped.named_parameters():
            if name.endswith('.lora_b'):p.normal_(0,.015)
            if name.startswith('audio_lm.projector.'):p.add_(torch.randn_like(p)*.002)
        a=obj.model.text_model.model.model.adapters
        a.reentry.weight.add_(torch.randn_like(a.reentry.weight)*.01)
        a.norm.weight.uniform_(.8,1.2);a.beta_logits.normal_(.1,.4);a.step_embeddings.normal_(0,.015)
        for p in a.inner_gate_logits.values():p.normal_(-.4,.5)
    obj._s2_eval_model=key
    return wrapped


def payload(wrapped,key):
    m=modules(key);c=dict(recipe=copy.deepcopy(m.contract.RECIPE),geometry=m.contract.geometry(272824),
        code='historical_not_gate',dataset_seal='not_read',initialization={'sha256':'original'})
    opt=m.preflight.build_optimizer(wrapped,c['geometry'])
    return m.checkpoint.payload(wrapped,opt,c,8526,[],m.model.frozen_digest(wrapped))


def generation(text='red'):
    return dict(generated_text=text,generated_token_ids=[3,0],prompt_token_ids=[7,8],prefix={'fixture':True},stop_reason='eos_token')


class PipelineTests(unittest.TestCase):
    key='hybrid_attn2'
    def setUp(self):
        global ACTIVE_MODEL
        ACTIVE_MODEL=self.key

    def fixture(self,folder,task):
        if task=='adqa':
            adqa_tests.fixture(folder)
            return parse(['--benchmark',task,'--dataset-dir',str(folder),'--output-dir',str(folder.parent/'out')])
        a,records=old_tests.FullEvaluation().fixtures(folder,task)
        values=['--benchmark',task,'--dataset-dir',str(folder),'--metadata-json',str(a.metadata_json),
            '--audio-root',str(a.audio_root),'--evaluation-script',str(a.evaluation_script),'--output-dir',str(folder.parent/'out')]
        if task=='mmau':values+=['--parquet',str(a.parquet)]
        return parse(values)

    @contextlib.contextmanager
    def admission(self,task,generator):
        stack=contextlib.ExitStack()
        if task!='adqa':
            mmau,mmar=common_dataset_helpers()
            stack.enter_context(patch.object(mmau if task=='mmau' else mmar,
                'audit_mmau_v051525' if task=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
            stack.enter_context(patch.object(data.comparison,'check',return_value={'status':'PASS','fixture':True}))
        stack.enter_context(patch.object(benchmark.environment,'check',return_value=old_tests.ENV))
        stack.enter_context(patch.object(runtime,'construct',return_value=(object(),{**old_tests.MODEL,'s2_restore':{'fixture':True}})))
        stack.enter_context(patch.object(runtime,'audit_inputs',return_value={'status':'PASS','native_prompt_sha256':'tokens'}))
        stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        with stack:yield

    def test_all5000_actual_reader_scorer_raw_denominator_completed_resume(self):
        with temporary() as temp:
            for task in registry.ROWS:
                a=self.fixture(Path(temp)/task/'data',task); calls=[]
                def generate(_m,_paths,prompt,**kw):
                    calls.append(prompt)
                    out=adqa_tests.raw_generation(prompt) if task=='adqa' else old_tests.generation(prompt)
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                    return out
                with self.admission(task,generate):report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report)
                self.assertEqual(report['rows_completed'],registry.ROWS[task]);self.assertEqual(len(calls),registry.ROWS[task]+1)
                if task=='adqa':
                    self.assertEqual(report['scoring']['accuracy_percent'],60.)
                    self.assertEqual(report['scoring']['total'],3000);self.assertEqual(report['scoring']['policy'],adqa_score.POLICY)
                else:
                    self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(report['official_evaluation']['reported_rows'],1000)
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admission(task,lambda *x,**kw:self.fail('regenerated completed rows')):
                    resumed=benchmark.run(a)
                self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],registry.ROWS[task])
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                if task!='adqa':
                    rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                    records=json.loads(a.metadata_json.read_text())
                    self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])

    def test_interrupted13_partial_backup_resume_all_datasets(self):
        with temporary() as temp:
            for task in registry.ROWS:
                a=self.fixture(Path(temp)/task/'data',task); count=0
                def generate(_m,_p,prompt,**kw):
                    nonlocal count
                    if kw.get('observers',True):
                        count+=1
                        if count==14:raise RuntimeError('interrupted')
                    out=generation('red')
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS','fixture':True}
                    return out
                with self.admission(task,generate):first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],13,first);self.assertEqual(first['scoring']['status'],'NOT_RUN')
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(*x,**kw):calls.append(1);return generation('red')
                with self.admission(task,finish):result=benchmark.run(a)
                self.assertEqual(result['status'],'PASS',result);self.assertEqual(len(calls),registry.ROWS[task]-13)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)

    def test_submission_bindings_block_changed_data_tokens_checkpoint_and_source(self):
        with temporary() as temp:
            a=self.fixture(Path(temp)/'data','adqa')
            for key in arguments.BINDINGS:
                b=copy.copy(a);setattr(b,'expected_'+key+'_sha256','wrong')
                with self.admission('adqa',lambda *x,**kw:self.fail('generated mismatched identity')):
                    result=benchmark.run(b)
                self.assertEqual(result['status'],'FAILED')
                self.assertIn('changed since CPU',result['error'])

    def test_actual_successful_reference_and_mismatches_not_bypassed(self):
        from samsone356m_eval.arguments import protocol
        with temporary() as temp:
            a=self.fixture(Path(temp)/'data','mmar')
            a.reference_root=Path(temp)/'reference';a.reference_dir=a.reference_root/'mmar';a.reference_dir.mkdir(parents=True)
            mmau,mmar=common_dataset_helpers()
            with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}):
                records,_,catalog=data.official_data.prepare(a)
            key=data.official_score.prediction_key(a.evaluation_script)
            c=dict(benchmark='mmar',protocol=protocol(),metadata_sha256=common.file_sha(a.metadata_json),
                scorer_sha256=common.file_sha(a.evaluation_script),prediction_key=key)
            for name,value in [('run_config.json',c),('input_catalog.json',catalog),('evaluation_report.json',
                {'status':'PASS','rows_completed':1000,'official_evaluation':{'status':'PASS','reported_rows':1000}})]:
                common.write_json(a.reference_dir/name,value)
            self.assertEqual(data.comparison.check(a,catalog,key)['status'],'PASS')
            bad=copy.deepcopy(catalog);bad[0]['prompt']+=' changed'
            with self.assertRaises(ValueError):data.comparison.check(a,bad,key)
            (a.reference_dir/'evaluation_report.json').unlink()
            with self.assertRaises(FileNotFoundError):data.comparison.check(a,catalog,key)


def common_dataset_helpers():
    from samsone_stage1.dataset import helpers
    return helpers()


class MountAliasTests(unittest.TestCase):
    key='hybrid_attn2'
    def setUp(self):
        global ACTIVE_MODEL
        ACTIVE_MODEL=self.key

    def roots(self, temp, task):
        fixture=PipelineTests()
        left=fixture.fixture(Path(temp)/'login'/'data',task)
        # Exercise MMAU's real official-ID-file branch together with embedded
        # byte fallbacks. MMAR already resolves every file to an absolute path.
        if task=='mmau':
            shutil.copyfile(left.audio_root/'shared.wav',left.audio_root/'id-0.wav')
        right_root=Path(temp)/'compute'/'data'
        shutil.copytree(left.dataset_dir,right_root)
        right=copy.copy(left)
        for key in ('dataset_dir','metadata_json','parquet','audio_root','evaluation_script'):
            value=getattr(left,key)
            if value is not None:
                setattr(right,key,right_root/value.relative_to(left.dataset_dir))
        return left,right

    @contextlib.contextmanager
    def official_admission(self, task):
        mmau,mmar=common_dataset_helpers()
        with patch.object(mmau if task=='mmau' else mmar,
            'audit_mmau_v051525' if task=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS'}):
            yield

    def reference(self,a,catalog,folder):
        from samsone356m_eval.arguments import protocol
        a.reference_root=folder;a.reference_dir=folder/a.benchmark;a.reference_dir.mkdir(parents=True)
        key=data.official_score.prediction_key(a.evaluation_script)
        config=dict(benchmark=a.benchmark,protocol=protocol(),metadata_sha256=common.file_sha(a.metadata_json),
            scorer_sha256=common.file_sha(a.evaluation_script),prediction_key=key)
        for name,value in [('run_config.json',config),('input_catalog.json',catalog),('evaluation_report.json',
            dict(status='PASS',rows_completed=1000,official_evaluation={'status':'PASS','reported_rows':1000}))]:
            common.write_json(a.reference_dir/name,value)

    def test_real_readers_two_roots_same_hash_reference_pass_and_transient_paths(self):
        with temporary() as temp:
            for task in ('mmau','mmar'):
                left,right=self.roots(Path(temp)/task,task)
                with self.official_admission(task):
                    _,_,old=data.official_data.prepare(left)
                    self.reference(left,old,Path(temp)/task/'reference')
                    right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                    # This was the exact defect: the old reference compares
                    # content/metadata and passes, but raw absolute catalogs vary.
                    _,_,old_right=data.official_data.prepare(right)
                    self.assertNotEqual(common.sha(old),common.sha(old_right))
                    key=data.official_score.prediction_key(right.evaluation_script)
                    self.assertEqual(data.comparison.check(right,old_right,key)['status'],'PASS')
                    _,la,lc=data.prepare(left);_,ra,rc=data.prepare(right)
                    self.assertEqual(lc,rc);self.assertEqual(la['catalog_sha256'],ra['catalog_sha256'])
                    self.assertEqual(la['assets_sha256'],ra['assets_sha256'])
                    self.assertNotEqual(la['legacy_absolute_catalog_sha256'],ra['legacy_absolute_catalog_sha256'])
                    self.assertEqual(la['catalog_path_policy'],data.CATALOG_PATH_POLICY)
                    ls=next(data.iterate(left,data.official_data.official(left)[0]))
                    rs=next(data.iterate(right,data.official_data.official(right)[0]))
                    self.assertNotEqual(ls['audio']['path'],rs['audio']['path'])
                    self.assertEqual(data.describe(left,ls),data.describe(right,rs))
                    self.assertEqual(data.describe(left,ls),lc[0])
                    self.assertEqual(lc[0]['audio_path_scope'],'audio_root')

    def test_actual_mmar_cross_root_binding_generation_and_completed_resume(self):
        with temporary() as temp:
            left,right=self.roots(temp,'mmar')
            with self.official_admission('mmar'):
                _,_,old=data.official_data.prepare(left)
                self.reference(left,old,Path(temp)/'reference')
                right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                _,audit,catalog=data.prepare(left)
            for a in (left,right):
                a.output_dir=Path(temp)/'same_output'
                a.expected_catalog_sha256=audit['catalog_sha256']
                a.expected_assets_sha256=audit['assets_sha256']
                a.expected_native_prompt_sha256='tokens'
                a.expected_checkpoint_sha256=old_tests.MODEL['checkpoint_sha256']
                a.expected_source_sha256=arguments.source_identity()
            calls=[]
            def generate(_m,_paths,prompt,**kw):
                calls.append(_paths[0]);result=old_tests.generation(prompt)
                if kw.get('verify_cache'):result['cache_reference']={'status':'PASS','fixture':True}
                return result
            with PipelineTests().admission('mmar',generate):result=benchmark.run(right)
            self.assertEqual(result['status'],'PASS',result)
            self.assertEqual(len(calls),1001);self.assertTrue(all(Path(p).is_relative_to(right.audio_root) for p in calls))
            raw=(right.output_dir/'raw_generations.jsonl').read_bytes()
            with PipelineTests().admission('mmar',lambda *x,**kw:self.fail('regenerated on alternate mount')):
                resumed=benchmark.run(left)
            self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],1000)
            self.assertEqual(raw,(left.output_dir/'raw_generations.jsonl').read_bytes())

    def test_changed_audio_or_metadata_still_fails_original_reference(self):
        with temporary() as temp:
            left,right=self.roots(temp,'mmar')
            with self.official_admission('mmar'):
                _,_,old=data.official_data.prepare(left);self.reference(left,old,Path(temp)/'reference')
                right.reference_root=left.reference_root;right.reference_dir=left.reference_dir
                audio=right.audio_root/'shared.wav';before=audio.read_bytes();audio.write_bytes(before+b'changed')
                with self.assertRaisesRegex(ValueError,'audio_source_sha256'):data.prepare(right)
                audio.write_bytes(before)
                rows=json.loads(right.metadata_json.read_text());rows[0]['question']+='changed'
                right.metadata_json.write_text(json.dumps(rows))
                with self.assertRaisesRegex(ValueError,'metadata_sha256'):data.prepare(right)

    def test_full_relative_path_source_kind_and_external_identity_are_preserved(self):
        a=types.SimpleNamespace(benchmark='mmar',audio_root=Path('one/audio').absolute(),dataset_dir=Path('one').absolute())
        record=dict(audio_source_kind='file',audio_path=str(a.audio_root/'nested'/'clip.wav'),audio_source_sha256='same')
        normalized=data.portable_record(a,record)
        self.assertEqual(normalized['audio_path'],'nested/clip.wav');self.assertEqual(normalized['audio_path_scope'],'audio_root')
        other=data.portable_record(a,{**record,'audio_path':str(a.audio_root/'other'/'clip.wav')})
        self.assertNotEqual(common.sha(normalized),common.sha(other))
        changed={**normalized,'audio_source_kind':'embedded_encoded_bytes'}
        self.assertNotEqual(common.sha(normalized),common.sha(changed))
        # Sharing a basename or a string prefix is never enough for containment.
        outside={**record,'audio_path':str(a.audio_root.parent/'audio_other'/'clip.wav')}
        outside=data.portable_record(a,outside)
        self.assertEqual(outside['audio_path_scope'],'dataset_dir')
        absolute=data.portable_record(a,{**record,'audio_path':str(a.dataset_dir.parent/'external'/'clip.wav')})
        self.assertEqual(absolute['audio_path_scope'],'external_absolute')
        self.assertTrue(Path(absolute['audio_path']).is_absolute())
        embedded={'audio_source_kind':'embedded_encoded_bytes','audio_source_sha256':'same'}
        self.assertEqual(data.portable_record(a,embedded),embedded)
        a.benchmark='adqa'
        adqa={**record,'audio_path':'eval_audios/eval_0371.wav'}
        self.assertEqual(data.portable_record(a,adqa),adqa)

    def test_binding_failure_reports_expected_and_actual_without_ignoring_changes(self):
        a=types.SimpleNamespace(expected_catalog_sha256='before')
        with self.assertRaisesRegex(ValueError,'expected=before, actual=after'):
            benchmark.binding_check(a,'catalog','after')


class DualPipelineTests(PipelineTests):
    key='attn2_dual_prefix'


class DualMountAliasTests(MountAliasTests):
    key='attn2_dual_prefix'


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_actual_schema10_11_serialization_strict_restore_all_learned_values(self):
        for key,spec in registry.MODELS.items():
            obj=native();saved=payload(learned(obj,key),key)
            with temporary() as temp:
                path=Path(temp)/'model.ckpt';torch.save(saved,path)
                args=arguments.parse(['--model',key,'--benchmark','mmar','--checkpoint',str(path)])
                with patch.object(runtime.native,'construct',side_effect=lambda *x,**kw:(native(),dict(old_tests.MODEL,checkpoint_sha256='original'))):
                    out,audit=runtime.construct(args)
            self.assertEqual(audit['s2_restore']['schema_version'],spec['schema']);self.assertEqual(audit['s2_restore']['cursor'],[2,0])
            self.assertFalse(audit['s2_restore']['optimizer_restored']);self.assertFalse(audit['s2_restore']['rng_restored'])
            self.assertEqual(audit['execution']['cache_slots'],len(spec['attentions']));self.assertEqual(audit['execution']['inner_gates'],len(spec['inner_paths']))
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in out.model.state_dict().items()))
            self.assertIs(out.model.text_model.embedding_layer.weight,out.model.text_model.model.lm_head.weight)
            self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in out.model.parameters()))
            self.assertTrue(all(not m.training for m in out.model.modules()))

    def test_wrong_schema_route_recipe_rank_gate_bank_frozen_alias_and_state_rejected(self):
        for key in registry.MODELS:
            saved=payload(learned(native(),key),key)
            other=next(k for k in registry.MODELS if k!=key)
            for field,value in (('schema_version',registry.MODELS[other]['schema']),('route','wrong'),('cursor',[1,0]),('total_step',4263),('precision','bfloat16')):
                with self.assertRaises(ValueError):runtime.checkpoint_contract({**saved,field:value},key)
            with self.assertRaises(ValueError):runtime.checkpoint_contract(saved,other)
            for mode in ('recipe','geometry','rank','checksum'):
                bad=copy.deepcopy(saved)
                if mode=='recipe':bad['contract']['recipe']['recurrence']['outer_passes']=3
                elif mode=='geometry':bad['contract']['geometry']['rows']=1
                elif mode=='rank':bad['adapter_config']['outer_rank']=8
                else:bad['contract_sha256']='bad'
                with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,key)
            for mode in ('missing','extra','bank','gate','nan','dtype','frozen','alias'):
                obj=native();learned(obj,key);bad=copy.deepcopy(saved);state=bad['state_dict']
                name=next(n for n in state if '.outer_g2.' in n and n.endswith('.lora_b'))
                if mode=='missing':state.pop(name)
                elif mode=='extra':state['audio_lm.extra']=torch.zeros(1)
                elif mode=='bank':state[name.replace('outer_g2','loop_t2')]=state.pop(name)
                elif mode=='gate':
                    n=next(n for n in state if '.inner_gate_logits.' in n);state[n]=state[n][:,:,:1]
                elif mode=='nan':state[name][0,0]=float('nan')
                elif mode=='dtype':state[name]=state[name].bfloat16()
                elif mode=='frozen':state['audio_lm.sep_token'][0]+=1
                else:state['audio_lm.text_model.model.lm_head.weight']=state['audio_lm.text_model.model.lm_head.weight'].clone()+1
                with self.assertRaises(ValueError,msg=(key,mode)):runtime.restore_state(obj.model,bad,key)

    def test_learned_eager_sdpa_six_incremental_and_three_token_chunk_vs_training(self):
        for key in registry.MODELS:
            for backend in ('eager','sdpa'):
                obj=native(backend);learned(obj,key);lm=obj.model.text_model.model
                ref=copy.copy(lm.model);ref.config=copy.deepcopy(lm.config)
                before={n:id(p) for n,p in lm.named_parameters()};state={n:v.clone() for n,v in lm.state_dict().items()}
                decoder.enable(lm,key);obj.model.eval().requires_grad_(False)
                self.assertEqual(before,{n:id(p) for n,p in lm.named_parameters()})
                self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in state.items()))
                for length in (61,93):
                    p=length-1;whole=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long);past=None
                    with torch.inference_mode():
                        for step in range(6):
                            out=lm.model(inputs_embeds=whole if step==0 else embed,attention_mask=mask,past_key_values=past,use_cache=True,answer_prefix_length=p)
                            expected=ref(inputs_embeds=whole,attention_mask=mask,use_cache=False,answer_prefix_length=p).last_hidden_state
                            torch.testing.assert_close(out.last_hidden_state,expected if step==0 else expected[:,-1:],rtol=1e-4,atol=1e-4)
                            got=lm.lm_head(out.last_hidden_state[:,-1]);want=lm.lm_head(expected[:,-1])
                            self.assertTrue(torch.equal(got.argmax(-1),want.argmax(-1)))
                            past=out.past_key_values;past.audit(whole.shape[1])
                            if step:self.assertEqual(lm.model.last_query_lengths,(1,)*len(past))
                            embed=lm.get_input_embeddings()(want.argmax(-1)[:,None]);whole=torch.cat((whole,embed),1)
                            mask=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
                        chunk=torch.randn(1,3,16);whole=torch.cat((whole[:,:-1],chunk),1);mask=torch.ones(1,whole.shape[1],dtype=torch.long)
                        out=lm.model(inputs_embeds=chunk,attention_mask=mask,past_key_values=past,use_cache=True,answer_prefix_length=p)
                        expected=ref(inputs_embeds=whole,attention_mask=mask,use_cache=False,answer_prefix_length=p).last_hidden_state[:,-3:]
                        torch.testing.assert_close(out.last_hidden_state,expected,rtol=1e-4,atol=1e-4)
                        self.assertEqual(runtime.cache_reference(obj,whole,mask,p)['status'],'PASS')

    def test_independent_literal_formula_and_nonzero_banks_gate_delta_effects(self):
        for key in registry.MODELS:
            obj=native('sdpa');learned(obj,key);lm=obj.model.text_model.model;decoder.enable(lm,key);obj.model.eval()
            literal=importlib.import_module('test_samsone356m_hybrid_attn2' if key=='hybrid_attn2' else 'test_samsone356m_dual_prefix_attn2').literal_reference
            x=torch.randn(1,68,16);mask=torch.ones(1,68,dtype=torch.long);p=66
            with torch.inference_mode():
                actual=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True,answer_prefix_length=p).last_hidden_state
                expected=literal(lm.model,x,mask,p)
                torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
                a=lm.model.adapters
                for name in ('beta_logits','reentry','inner'):
                    if name=='beta_logits':saved=a.beta_logits.clone();a.beta_logits.fill_(-100)
                    elif name=='reentry':saved=a.reentry.weight.clone();a.reentry.weight.zero_()
                    else:saved={n:v.clone() for n,v in a.inner_gate_logits.items()};[v.fill_(-100) for v in a.inner_gate_logits.values()]
                    changed=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True,answer_prefix_length=p).last_hidden_state
                    self.assertGreater(float((actual[:,-1]-changed[:,-1]).abs().max()),1e-5)
                    if name=='beta_logits':a.beta_logits.copy_(saved)
                    elif name=='reentry':a.reentry.weight.copy_(saved)
                    else:
                        for n,v in a.inner_gate_logits.items():v.copy_(saved[n])
                for bank in ('primary','outer_g2',*({'inner_g1','inner_g2'} if key=='hybrid_attn2' else {'inner'})):
                    saved=[]
                    for m in lm.modules():
                        if isinstance(m,modules(key).adapters.MultiLoRALinear) and bank in m.banks:
                            v=m.banks[bank].lora_b;saved.append((v,v.clone()));v.zero_()
                    changed=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True,answer_prefix_length=p).last_hidden_state
                    self.assertGreater(float((actual-changed).abs().max()),1e-6)
                    for v,old in saved:v.copy_(old)

    def test_provenance_audio52_current_outer2_context_and_upper_own_layer(self):
        for key,spec in registry.MODELS.items():
            obj=native();learned(obj,key);lm=obj.model.text_model.model;decoder.enable(lm,key);obj.model.eval()
            x=torch.randn(1,75,16);p=74;mask=torch.ones(1,75,dtype=torch.long)
            with torch.inference_mode():cache=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True,answer_prefix_length=p).past_key_values
            cache.audit(75)
            self.assertEqual(len(cache),69 if key=='hybrid_attn2' else 56)
            slots={v:i for i,v in enumerate(spec['attentions'])}
            for i in range(17,28):
                main=cache.layers[slots[(i,2,1)]]
                self.assertEqual(main.start,52);self.assertEqual(main.source,slots[(i,1,1)])
                self.assertEqual(main.keys.shape[-2],23)
            for i,g in spec['inner_paths']:
                inner=cache.layers[slots[(i,g,2)]];self.assertEqual(inner.source,slots[(i,g,1)])
                self.assertEqual(inner.start,p if i in spec['late'] else 52)
                source=cache[inner.source]
                self.assertTrue(torch.equal(inner.prefix[0],source[0][:,:,:inner.start]))
            if key=='hybrid_attn2':
                inner=cache.layers[slots[(24,2,2)]];first=cache[slots[(24,1,1)]][0]
                self.assertTrue(torch.equal(inner.prefix[0][:,:,:52],first[:,:,:52]))
                self.assertGreater(float((inner.prefix[0][:,:,52:]-first[:,:,52:p]).abs().max()),1e-5)
            self.assertFalse(any(isinstance(v,decoder.NestedCache) for v in vars(lm.model).values()))

    def test_late_space_predictor_and_future_causality(self):
        for key,spec in registry.MODELS.items():
            obj=native();learned(obj,key);lm=obj.model.text_model.model;decoder.enable(lm,key);obj.model.eval()
            x=torch.randn(1,72,16);p=70;mask=torch.ones(1,72)
            with torch.inference_mode():
                original=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True,answer_prefix_length=p).last_hidden_state
                future=x.clone();future[:,p+1:]+=9
                changed=lm.model(inputs_embeds=future,attention_mask=mask,use_cache=True,answer_prefix_length=p).last_hidden_state
                torch.testing.assert_close(original[:,:p+1],changed[:,:p+1],rtol=0,atol=0)
                for i,g in spec['inner_paths']:
                    if i in spec['late']:lm.model.adapters.inner_gate_logits[f'layer{i}_g{g}'].fill_(-100)
                disabled=lm.model(inputs_embeds=x,attention_mask=mask,use_cache=True,answer_prefix_length=p).last_hidden_state
                torch.testing.assert_close(original[:,:p],disabled[:,:p],rtol=0,atol=0)
                self.assertGreater(float((original[:,p]-disabled[:,p]).abs().max()),1e-5)

    def test_bad_cache_boundaries_provenance_and_exception_cleanup(self):
        for key in registry.MODELS:
            obj=native();learned(obj,key);lm=obj.model.text_model.model;decoder.enable(lm,key);obj.model.eval()
            x=torch.randn(1,66,16);mask=torch.ones(1,66)
            base=dict(inputs_embeds=x,attention_mask=mask,use_cache=True,answer_prefix_length=65)
            for extra in (dict(use_cache=False),dict(past_key_values=object()),dict(answer_prefix_length=52),dict(position_ids=torch.arange(66)[None]+1),dict(cache_position=torch.arange(66)+1),dict(attention_mask=torch.zeros(1,66))):
                with self.assertRaises(ValueError):lm.model(**(base|extra))
            with torch.inference_mode():cache=lm.model(**base).past_key_values
            dep=next(i for i,v in enumerate(cache.layers) if v.start)
            layer=cache.layers[dep];old=layer.source;layer.source=dep
            with self.assertRaises(ValueError):cache.audit(66)
            layer.source=old
            with torch.inference_mode():layer.prefix[0].add_(1)
            with self.assertRaises(ValueError):cache.audit(66)
            att=lm.model.layers[17].self_attn;original=att.forward
            def fail_outer(*args,**kw):
                if att.q_proj.active_bank=='outer_g2':raise RuntimeError('injected outer2')
                return original(*args,**kw)
            with patch.object(att,'forward',side_effect=fail_outer):
                with self.assertRaises(RuntimeError):lm.model(**base)
            self.assertTrue(all(m.active_bank=='primary' for m in lm.modules() if isinstance(m,modules(key).adapters.MultiLoRALinear)))

    def test_public_hf_eos_max100_original_frontend_hooks_and_observer_parity(self):
        for key in registry.MODELS:
            for eos in (True,False):
                obj=native();learned(obj,key);lm=obj.model.text_model.model;decoder.enable(lm,key);obj.model.eval().requires_grad_(False)
                with torch.no_grad():
                    for p in lm.parameters():p.zero_()
                    if not eos:
                        lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight.fill_(.01);lm.get_input_embeddings().weight[3].fill_(1)
                with temporary() as temp:
                    import soundfile as sf
                    path=Path(temp)/'sound.wav';sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                    got=runtime.generate(obj,[path],'WHY? a) red b) blue',question='WHY?',verify_cache=True)
                    raw=runtime.generate(obj,[path],'WHY? a) red b) blue',observers=False)
                    self.assertEqual(got['generated_token_ids'],[0] if eos else [3]*100)
                    self.assertEqual(got['cache_reference']['status'],'PASS');self.assertEqual(got['audio_encoder_calls'],1)
                    for name in benchmark.PARITY_KEYS:self.assertEqual(got[name],raw[name])
                    self.assertEqual(got['answer_colon_space_split']['answer_prompt_tokens'],1)
                    with patch.object(lm,'forward',side_effect=RuntimeError('injected failure')):
                        with self.assertRaises(RuntimeError):runtime.generate(obj,[path],'WHY? a) red b) blue')
                self.assertNotIn('generate',lm.__dict__)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_production_meta_and_real960_gqa_projection_banks_delta(self):
        from transformers import AutoConfig,LlamaForCausalLM
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRotaryEmbedding
        config=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True);config.vocab_size=34111
        for key,spec in registry.MODELS.items():
            m=modules(key)
            with torch.device('meta'):
                lm=LlamaForCausalLM(config);lm.requires_grad_(False);m.recurrent.install(lm)
            self.assertEqual(sum(p.numel() for n,p in lm.named_parameters() if '.banks.primary.' in n),8683520)
            self.assertEqual(sum(p.numel() for n,p in lm.named_parameters() if '.banks.outer_g2.' in n),2984960)
            self.assertEqual(sum(p.numel() for n,p in lm.named_parameters() if '.banks.inner' in n),1331200 if key=='hybrid_attn2' else 665600)
            decoder.enable(lm,key);self.assertIs(lm.get_input_embeddings().weight,lm.lm_head.weight)
            cfg=m.adapters.AdapterConfig();layer=LlamaDecoderLayer(config,24 if key=='hybrid_attn2' else 28).float().eval().requires_grad_(False)
            for parent,name in m.adapters.LORA_TARGETS:
                owner=getattr(layer,parent);module=m.adapters.MultiLoRALinear(getattr(owner,name),cfg)
                if key=='hybrid_attn2':module.add_bank('outer_g2',16,32,0.)
                if parent=='self_attn':module.add_bank(decoder.bank_name(key,2 if key=='hybrid_attn2' else 1,2),8,16,.05)
                setattr(owner,name,module)
            layer.eval();a=m.adapters.HybridAdapters(960,cfg).eval()
            from samsone.models.projectors import NonLinearProjector
            projector=NonLinearProjector(384,960,dropout_p=.5).eval()
            with torch.inference_mode():
                x,_=projector(torch.randn(1,6,384),torch.ones(1,6));pos=torch.arange(6);rope=LlamaRotaryEmbedding(config)(x,pos[None])
                slot=m.recurrent.CaptureSlot(layer.self_attn.layer_idx,0)
                with m.adapters.lora_context(layer.self_attn,'primary'):
                    main,_=layer.self_attn(layer.input_layernorm(x),attention_mask=decoder.causal_mask(pos,6,x.dtype),position_ids=pos[None],past_key_value=slot,cache_position=pos,position_embeddings=rope)
                z=x+main;inner=m.recurrent.CaptureSlot(layer.self_attn.layer_idx,5,slot.prefix(5))
                with m.adapters.lora_context(layer.self_attn,decoder.bank_name(key,2 if key=='hybrid_attn2' else 1,2)):
                    extra,_=layer.self_attn(layer.input_layernorm(z[:,5:]),attention_mask=decoder.causal_mask(pos[5:],6,x.dtype),position_ids=pos[None,5:],past_key_value=inner,cache_position=pos[5:],position_embeddings=tuple(v[:,5:] for v in rope))
                out=a.enter(x,z);self.assertTrue(torch.isfinite(out).all());self.assertEqual(extra.shape,(1,1,960))

    def test_whole_native_colon_boundary_no_gt_and_context_above_training500(self):
        from samsone356m_hybrid_attn2_eval import split
        for key in registry.MODELS:
            obj=native();learned(obj,key);lm=obj.model.text_model.model;decoder.enable(lm,key);obj.model.eval()
            value=split.describe(obj,'Question: contains answer: text? a) A b) B')
            self.assertEqual(value['answer_prefix_length'],value['full_prompt_length']-1)
            self.assertEqual(value['prompt_token_ids'][-1],87)
            with torch.inference_mode():
                out=lm.model(inputs_embeds=torch.randn(1,501,16),attention_mask=torch.ones(1,501),answer_prefix_length=500,use_cache=True)
                out.past_key_values.audit(501)


class EntryTests(unittest.TestCase):
    def test_six_exact_checkpoints_protocols_resources_and_single_selection(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),6);self.assertEqual(len({j.output_dir for j in jobs}),6)
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.model).absolute())
            cmd=submit.command(j,'fixture');back=arguments.parse(shlex.split(cmd[-1])[3:])
            self.assertEqual(back.model,j.model);self.assertEqual(back.checkpoint,j.checkpoint)
            self.assertEqual([cmd[cmd.index(n)+1] for n in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            from samsone356m_eval.arguments import protocol as native_protocol
            from samsone356m_adqa_eval.arguments import protocol as adqa_protocol
            self.assertEqual(arguments.protocol(j.benchmark),adqa_protocol() if j.benchmark=='adqa' else native_protocol())
        for key in registry.MODELS:
            self.assertEqual(len(submit.planned(submit.parse_args(['all','--model',key,'--check-args']))),3)
            self.assertEqual(len(submit.planned(submit.parse_args(['mmar','--model',key,'--check-args']))),1)
        for args in (['all','--checkpoint','x'],['all','--output-dir','x'],['all','--dataset-dir','x'],['all','--preflight-only','--check-args']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(args)

    def test_shared_datasets_sequential_model_release_bindings_and_failure_isolation(self):
        import weakref,gc
        class Model:pass
        for scenario in ('pass','cpu_only','hybrid_fail','dataset_fail','vc_fail','tokens_fail'):
            with temporary() as temp:
                calls=[];data_calls=[];loads=[];refs=[]
                def prepare(j):
                    data_calls.append(j.benchmark)
                    if scenario=='dataset_fail' and j.benchmark=='mmar':raise ValueError('MMAR fails')
                    return [],dict(catalog_sha256='catalog',assets_sha256='assets'),[{}]
                def load(j):
                    gc.collect();self.assertTrue(all(r() is None for r in refs),'previous CPU model still alive')
                    loads.append(j.model)
                    if scenario=='hybrid_fail' and j.model=='hybrid_attn2':raise ValueError('hybrid fails')
                    model=Model();refs.append(weakref.ref(model))
                    return model,dict(status='READY_FOR_GPU',model={'checkpoint_sha256':j.model})
                def audit(_i,j,_c):return {'native_prompt_sha256':'different' if scenario=='tokens_fail' and j.model=='attn2_dual_prefix' else 'tokens'}
                def vc(command,**kw):
                    calls.append(command);return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                # A recording Mock keeps its model arguments alive. Use the
                # callable itself so weakrefs test production ownership only.
                with patch.object(data,'prepare',side_effect=prepare),patch.object(preflight,'load',side_effect=load),patch.object(runtime,'audit_inputs',new=audit),patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    result=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(data_calls,list(registry.ROWS));self.assertEqual(loads,list(registry.MODELS))
                expected=0 if scenario=='cpu_only' else 4 if scenario=='dataset_fail' else 3 if scenario in ('hybrid_fail','tokens_fail') else 6
                self.assertEqual(len(calls),expected);self.assertEqual(result,0 if scenario in ('pass','cpu_only') else 1)
                for c in calls:
                    j=arguments.parse(shlex.split(c[-1])[3:]);self.assertEqual(j.expected_checkpoint_sha256,j.model)

    def test_fresh_no_ml_preview_bash_and_preserved_sources(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','transformers','soundfile','torchaudio'):raise RuntimeError('preview imported ML')
sys.meta_path.insert(0,Block());sys.argv=['submit','all','--check-args','--text-model-dir','/missing']
runpy.run_module('samsone356m_hybrid_attn2_eval.submit',run_name='__main__')
'''
        out=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
        self.assertEqual(out.returncode,0,out.stderr);self.assertEqual(len(out.stdout.splitlines()),6)
        with temporary() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            out=subprocess.run([bash,str(common.ROOT/'run_samsone356m_hybrid_attn2_eval_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(out.returncode,0,out.stderr);self.assertEqual(len(out.stdout.splitlines()),6)
        parents=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
        for name,sha in parents.items():self.assertEqual(common.file_sha(ROOT/name),sha,name)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])


if __name__=='__main__':unittest.main()


