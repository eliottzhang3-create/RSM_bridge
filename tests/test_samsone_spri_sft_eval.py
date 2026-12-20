"""Two SFT identities: learned loop50/native30 restoration, KV, raw scoring and six jobs."""
import contextlib
import copy
import hashlib
import importlib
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
import weakref
from unittest.mock import patch
import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone_spri_sft_eval import arguments,registry,runtime,restoration,moe,recurrent,benchmark,submit,data,preflight
from samsone_eval import storage,arguments as native_arguments
from samsone356m_adqa_eval import scoring as adqa_scoring,arguments as adqa_arguments
from test_samsone_s2_eval import instance_fixture
from test_samsone_s2_full_finetune import tokenizer_files,tiny_bundle as dense_bundle
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT = Path(__file__).resolve().parents[1]


def job_args(model,task,*extra):
    return arguments.parse(['--model',model,'--benchmark',task,*extra])


def instance(model='loop',attention='sdpa',trained=True):
    obj = instance_fixture(); lm = obj.model.text_model.model
    lm.set_attn_implementation(attention)
    moe.replace_ffns(obj.model,initialize=False)
    if model == 'loop': recurrent.install(obj.model)
    if trained:
        with torch.no_grad():
            for layer in lm.model.layers[5:25]:
                layer.mlp.router.weight.normal_(0,.15)
                for expert in layer.mlp.experts: expert.down_proj.weight.normal_(0,.04)
            if model == 'loop':
                lm.model.loop_step_emb.normal_(0,.03)
                for adapter in lm.model.loop_adapters:
                    adapter.attn_norm.weight.fill_(1.03); adapter.moe_norm.weight.fill_(.97)
                    adapter.attn_gate.weight.normal_(0,.03); adapter.attn_gate.bias.fill_(-.6)
                    adapter.moe_gate.weight.normal_(0,.02); adapter.moe_gate.bias.fill_(-.4)
    obj.model.eval().requires_grad_(False)
    return obj


def actual_payload(obj,model,initial_sha='fixture_released_sha'):
    contract,roles = restoration.training_modules(model)
    # Actual production serializer/optimizer inventory, no production-sized model.
    wrapped = torch.nn.Module(); wrapped.add_module('audio_lm',obj.model)
    for name,param in wrapped.named_parameters(): param.requires_grad_(roles.trainable_name(name))
    c = dict(recipe=copy.deepcopy(contract.RECIPE),geometry=contract.geometry(272824),
        context_limit=obj.model.text_model.model.config.max_position_embeddings,
        initialization={'sha256':'historical_stage1_model_not_needed'},released_initialization={'sha256':initial_sha},
        dataset_seal='historical_sealed_S2',code='historical_training_source_is_provenance')
    optimization = importlib.import_module(registry.MODELS[model]['package']+'.optimization')
    checkpoint = importlib.import_module(registry.MODELS[model]['package']+'.checkpoint')
    saved = checkpoint.payload(wrapped,optimization.build_optimizer(wrapped,c['geometry']),c,4264,[],roles.frozen_digest(wrapped))
    saved['state_dict'] = {n:v.detach().clone() for n,v in saved['state_dict'].items()}
    obj.model.eval().requires_grad_(False)
    return saved


class LoopNumerics(unittest.TestCase):
    model = 'loop'

    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_six_cached_increments_and_chunk_against_full_training_recompute(self):
        for backend in ('eager','sdpa'):
            obj = instance(self.model,backend); lm = obj.model.text_model.model
            # Independent original training decoder namespace with identical learned values.
            reference = instance_fixture().model.text_model.model
            reference.set_attn_implementation(backend)
            training_moe = importlib.import_module(registry.MODELS[self.model]['package']+'.moe')
            shell = types.SimpleNamespace(text_model=types.SimpleNamespace(model=reference))
            training_moe.replace_ffns(shell,initialize=False)
            if self.model == 'loop':
                importlib.import_module('samsone_spri_loop_sft.recurrent').install(shell)
            reference.load_state_dict(lm.state_dict(),strict=True); reference.eval().requires_grad_(False)
            slots = registry.MODELS[self.model]['slots']
            for length in (3,55,501):
                x = torch.randn(1,length,16); whole = x; mask = torch.ones(1,length,dtype=torch.long); past = None
                with runtime.MaskBridge(lm) as bridge,torch.inference_mode():
                    for step in range(6):
                        out = lm(inputs_embeds=whole if step==0 else embed,attention_mask=mask,past_key_values=past,use_cache=True)
                        past = out.past_key_values
                        if self.model=='nonloop':
                            for layer in reference.model.layers[5:25]: layer.mlp.valid_mask = mask.bool()
                        expected = reference(inputs_embeds=whole,attention_mask=mask,use_cache=False).logits[:,-1]
                        torch.testing.assert_close(out.logits[:,-1],expected,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected.argmax(-1)))
                        self.assertEqual(len(past),slots)
                        self.assertEqual([past.get_seq_length(i) for i in range(slots)],[length+step]*slots)
                        self.assertEqual(len({past[i][0].data_ptr() for i in range(slots)}),slots)
                        self.assertEqual(bridge.records[-1]['query_tokens'],length if step==0 else 1)
                        self.assertEqual(bridge.records[-1]['moe_calls'],registry.MODELS[self.model]['moe_calls'])
                        embed = lm.get_input_embeddings()(expected.argmax(-1)[:,None])
                        whole = torch.cat((whole,embed),1); mask = torch.cat((mask,torch.ones(1,1,dtype=torch.long)),1)
                    chunk = torch.randn(1,2,16); seq = torch.cat((whole[:,:-1],chunk),1)
                    nextmask = torch.ones(1,seq.shape[1],dtype=torch.long)
                    got = lm(inputs_embeds=chunk,attention_mask=nextmask,past_key_values=past,use_cache=True)
                    if self.model=='nonloop':
                        for layer in reference.model.layers[5:25]: layer.mlp.valid_mask = nextmask.bool()
                    expected = reference(inputs_embeds=seq,attention_mask=nextmask,use_cache=False).logits[:,-2:]
                    torch.testing.assert_close(got.logits,expected,rtol=1e-4,atol=1e-4)
                self.assertTrue(all(layer.mlp.valid_mask is None and layer.mlp.last is None for layer in lm.model.layers[5:25]))
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_public_greedy_eos_cap100_parity_and_cross_question_exception_cleanup(self):
        import soundfile as sf
        for eos in (True,False):
            obj = instance(self.model); lm = obj.model.text_model.model
            with torch.no_grad():
                for p in lm.parameters(): p.zero_()
                if not eos: lm.model.norm.weight.fill_(1); lm.get_input_embeddings().weight[3].fill_(1)
            before = {n:v.clone() for n,v in obj.model.state_dict().items()}
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/'clip.wav'; sf.write(path,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                first = runtime.generate(obj,[path],'WHAT? a) car b) train',verify_cache=True)
                plain = runtime.generate(obj,[path],'WHAT? a) car b) train',observers=False)
                second = runtime.generate(obj,[path],'NEXT? a) rain b) wind')
                for key in benchmark.PARITY_KEYS: self.assertEqual(first[key],plain[key])
                self.assertEqual(first['generated_token_ids'],[0] if eos else [3]*100)
                self.assertEqual(first['audio_encoder_calls'],1)
                self.assertEqual(first['cache_reference']['status'],'PASS')
                self.assertEqual(first['moe_forwards'][0]['query_tokens'],55)
                self.assertEqual(second['moe_forwards'][0]['past_tokens'],0)
                self.assertTrue(all(x['query_tokens']==1 for x in first['moe_forwards'][1:]))
                with patch.object(lm.model.layers[8].mlp,'forward',side_effect=RuntimeError('expert failure fixture')):
                    with self.assertRaisesRegex(RuntimeError,'expert failure'): runtime.generate(obj,[path],'next')
            self.assertNotIn('generate',lm.__dict__); self.assertFalse(hasattr(lm.model,'_spri_eval_bridge'))
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in before.items()))
            self.assertTrue(all(layer.mlp.last is None and layer.mlp.valid_mask is None for layer in lm.model.layers[5:25]))
            if self.model=='loop': self.assertEqual(lm.model.records,[])

    def test_causality_query_masks_and_corrupt_history_are_rejected(self):
        obj = instance(self.model); lm = obj.model.text_model.model; x = torch.randn(1,61,16); mask = torch.ones(1,61,dtype=torch.long)
        with runtime.mask_session(lm),torch.inference_mode():
            whole = lm(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
            changed = x.clone(); changed[:,40:] = 0
            future = lm(inputs_embeds=changed,attention_mask=mask,use_cache=False).logits
            torch.testing.assert_close(whole[:,:40],future[:,:40],rtol=1e-4,atol=1e-4)
            for wrong in (torch.zeros(1,61),torch.ones(1,60),torch.ones(2,61)):
                with self.assertRaises(ValueError): lm(inputs_embeds=x,attention_mask=wrong,use_cache=True)
            with self.assertRaises(ValueError):
                lm(inputs_embeds=x,attention_mask=mask,use_cache=True,cache_position=torch.arange(1,62))
            cache = lm(inputs_embeds=x,attention_mask=mask,use_cache=True).past_key_values
            if hasattr(cache,'layers'):
                cache.layers[1].keys = cache.layers[1].keys[:,:,:-1]; cache.layers[1].values = cache.layers[1].values[:,:,:-1]
            else:
                cache.key_cache[1] = cache.key_cache[1][:,:,:-1]; cache.value_cache[1] = cache.value_cache[1][:,:,:-1]
            with self.assertRaises(ValueError):
                lm(inputs_embeds=x[:,:1],attention_mask=torch.ones(1,62),past_key_values=cache,use_cache=True)

    def test_complete_34111_tokenizer_public_api_and_context_no_truncation(self):
        from samsone.inference.models import Samsone134M
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); tokens = folder/'tokens'; tokenizer_files(tokens)
            _,bundle,_ = dense_bundle(tokens)
            obj = Samsone134M.__new__(Samsone134M); obj.__dict__.update(vars(bundle))
            obj.device=torch.device('cpu'); obj.dtype=torch.float32; obj.max_new_tokens=100
            obj.model.text_model.tokens_map={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
            obj._original_to_pruned_token_id={v:k for k,v in obj.model.text_model.tokens_map.items()}
            features=obj.feature_extractor
            class Features(torch.nn.Module):
                def forward(self,*values): return features(*values)
            obj.feature_extractor=Features(); moe.replace_ffns(obj.model,initialize=False)
            if self.model=='loop': recurrent.install(obj.model)
            # dense_bundle intentionally includes a training wrapper hook; evaluation must not carry it.
            obj.model.text_model.model._forward_pre_hooks.clear(); obj.model.text_model.model._forward_pre_hooks_with_kwargs.clear()
            obj.model.text_model.model.config.use_cache=True
            obj.model.eval().requires_grad_(False)
            path=folder/'clip.wav'; sf.write(path,torch.ones(1600).numpy()*.2,16000,subtype='PCM_16')
            out=runtime.generate(obj,[path],'Which sound? a) car b) train',verify_cache=True)
            self.assertEqual(out['cache_reference']['status'],'PASS'); self.assertNotIn(0,out['prompt_token_ids'])
            catalog=[dict(id='long',row_index=0,prompt='sound '*510)]
            self.assertGreater(runtime.audit_inputs(obj,None,catalog)['prompt_width_max'],500)
            obj.model.text_model.model.config.max_position_embeddings=100
            with self.assertRaisesRegex(ValueError,'context'): runtime.audit_inputs(obj,None,catalog)


class NonloopNumerics(LoopNumerics):
    model = 'nonloop'


class Restoration(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_both_actual_payloads_exact_model_only_restore_and_learned_adapters(self):
        for model in registry.MODELS:
            source = instance(model); saved=actual_payload(source,model)
            self.assertEqual(restoration.checkpoint_contract(saved,model)['step'],4264)
            target=instance(model,trained=False)
            with patch('torch.optim.AdamW',side_effect=AssertionError('evaluation cannot build optimizer')):
                audit=restoration.restore_state(target.model,saved,model)
            self.assertTrue(audit['loaded_values_exact'])
            for name,value in target.model.state_dict().items(): self.assertTrue(torch.equal(value,saved['state_dict']['audio_lm.'+name]),name)
            other='nonloop' if model=='loop' else 'loop'
            with self.assertRaises(ValueError): restoration.checkpoint_contract(saved,other)
            with self.assertRaises(ValueError): restoration.restore_state(instance(other,trained=False).model,saved,other)

    def test_schema_recipe_cursor_geometry_checksum_and_state_corruption_rejected(self):
        for model in registry.MODELS:
            saved=actual_payload(instance(model),model); target=instance(model,trained=False)
            for key,value in (('schema_version',42),('route','other'),('total_step',2132),('cursor',[1,0]),('epochs',1),
                              ('precision','bfloat16'),('stage','LOOP'),('contract_sha256','bad')):
                with self.subTest(model=model,key=key),self.assertRaises(ValueError): restoration.checkpoint_contract(dict(saved,**{key:value}),model)
            for key,value in (('lb_coefficient',.01),('experts',8),('top_k',1)):
                bad=copy.deepcopy(saved); bad['contract']['recipe'][key]=value
                bad['contract_sha256']=common.sha(bad['contract'])
                with self.assertRaises(ValueError): restoration.checkpoint_contract(bad,model)
            bad=copy.deepcopy(saved); bad['contract']['geometry']['rows']=1477384
            bad['contract_sha256']=common.sha(bad['contract'])
            with self.assertRaises(ValueError): restoration.checkpoint_contract(bad,model)
            key='audio_lm.text_model.model.model.layers.5.mlp.router.weight'
            for kind in ('missing','extra','shape','dtype','nan','frozen','alias','digest','inventory'):
                bad=dict(saved,state_dict=dict(saved['state_dict']))
                if kind=='missing': bad['state_dict'].pop(key)
                elif kind=='extra': bad['state_dict']['audio_lm.extra']=torch.ones(1)
                elif kind=='shape': bad['state_dict'][key]=torch.ones(1)
                elif kind=='dtype': bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
                elif kind=='nan': bad['state_dict'][key]=torch.full_like(bad['state_dict'][key],float('nan'))
                elif kind=='frozen': bad['state_dict']['audio_lm.sep_token']=bad['state_dict']['audio_lm.sep_token']+.1
                elif kind=='alias': bad['state_dict']['audio_lm.text_model.model.lm_head.weight']=bad['state_dict']['audio_lm.text_model.model.lm_head.weight']+.1
                elif kind=='inventory': bad['optimizer_inventory']=[]
                else: bad['frozen_sha256']='bad'
                with self.subTest(model=model,kind=kind),self.assertRaises(ValueError): restoration.restore_state(target.model,bad,model)

    def test_construct_directly_from_released_fixture_and_final_sft_without_parents(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp); initial=folder/'released'; initial.write_bytes(b'released constructor interface fixture')
            for model in registry.MODELS:
                saved=actual_payload(instance(model),model,common.file_sha(initial)); path=folder/(model+'.ckpt'); torch.save(saved,path)
                args=job_args(model,'adqa','--checkpoint',str(path),'--initial-checkpoint',str(initial))
                fresh=instance_fixture()
                with patch.object(restoration.native,'construct',return_value=(fresh,dict(original_tests.MODEL,checkpoint_sha256=common.file_sha(initial)))), \
                     patch.object(moe,'residual_weights',side_effect=AssertionError('no evaluation SVD')), \
                     patch('torch.optim.AdamW',side_effect=AssertionError('no evaluation optimizer')):
                    obj,audit=runtime.construct(args)
                self.assertEqual(audit['s2_restore']['model'],model)
                self.assertEqual(audit['s2_restore']['learned_loop_adapters_restored'],model=='loop')
                self.assertFalse(audit['s2_restore']['training_dataset_checked'])
                self.assertEqual(audit['execution']['cache_slots'],registry.MODELS[model]['slots'])
                for name,value in obj.model.state_dict().items(): self.assertTrue(torch.equal(value,saved['state_dict']['audio_lm.'+name]),name)
                self.assertTrue(all(not p.requires_grad for p in obj.model.parameters()))
                self.assertEqual(runtime.cache_reference(obj,torch.randn(1,7,16),torch.ones(1,7,dtype=torch.long))['status'],'PASS')


class Pipeline(unittest.TestCase):
    def fixture(self,folder,model,task):
        if task=='adqa':
            records=adqa_tests.fixture(folder)
            return job_args(model,task,'--dataset-dir',str(folder),'--output-dir',str(folder.parent/'out')),records
        a,records=original_tests.FullEvaluation().fixtures(folder,task)
        extra=['--dataset-dir',str(folder),'--metadata-json',str(a.metadata_json),'--audio-root',str(a.audio_root),
               '--evaluation-script',str(a.evaluation_script),'--output-dir',str(folder.parent/'out'),
               '--reference-root',str(folder.parent/'reference')]
        if task=='mmau': extra+=['--parquet',str(a.parquet)]
        return job_args(model,task,*extra),records

    @contextlib.contextmanager
    def admitted(self,a,generator):
        stack=contextlib.ExitStack()
        if a.benchmark!='adqa':
            mmau,mmar=common_dataset_helpers()
            stack.enter_context(patch.object(mmau if a.benchmark=='mmau' else mmar,
                'audit_mmau_v051525' if a.benchmark=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
        stack.enter_context(patch.object(benchmark.environment,'check',return_value=original_tests.ENV))
        stack.enter_context(patch.object(runtime,'construct',return_value=(object(),{**original_tests.MODEL,
            'checkpoint_sha256':str(a.checkpoint),'s2_restore':{'model':a.model,'step':a.step,'fixture':True}})))
        stack.enter_context(patch.object(runtime,'audit_inputs',return_value={'native_prompt_sha256':'tokens'}))
        stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
        stack.enter_context(patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        with stack: yield

    def test_six_full10000_original_scorers_direct_raw_text_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for key,(model,step,task) in registry.TARGETS.items():
                a,records=self.fixture(Path(temp)/key/'data',model,task); calls=[]
                def generate(_obj,_paths,prompt,**kw):
                    calls.append(prompt)
                    result=adqa_tests.raw_generation(prompt) if task=='adqa' else original_tests.generation(prompt)
                    if kw.get('verify_cache'): result['cache_reference']={'status':'PASS','fixture':True}
                    return result
                with self.admitted(a,generate):
                    if task!='adqa': parent_tests.reference_artifacts(a,a.reference_dir)
                    report=benchmark.run(a)
                count=registry.ROWS[task]
                self.assertEqual(report['status'],'PASS',report); self.assertEqual(report['rows_completed'],count)
                self.assertEqual(report['model'],model); self.assertEqual(report['checkpoint_step'],step)
                self.assertEqual(len(calls),count+1)
                if task=='adqa':
                    self.assertEqual(report['scoring']['policy'],adqa_scoring.POLICY)
                    self.assertEqual(report['scoring']['total'],3000); self.assertEqual(report['scoring']['accuracy_percent'],60.)
                    self.assertEqual(report['empty_answers'],600); self.assertFalse(report['official_script'])
                else:
                    self.assertEqual(report['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(report['empty_answers'],250)
                rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with self.admitted(a,lambda *x,**kw:self.fail('completed result regenerated')):
                    resumed=benchmark.run(a)
                self.assertEqual(resumed['status'],'PASS',resumed); self.assertEqual(resumed['rows_reused'],count)
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_ADQA13_partial_tail_resume_and_cross_model_checkpoint_output_isolation(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'data','loop','adqa'); count=0
            def generate(_m,_p,prompt,**kw):
                nonlocal count
                if kw.get('observers',True):
                    count+=1
                    if count==14: raise RuntimeError('interruption fixture')
                result=adqa_tests.raw_generation(prompt)
                if kw.get('verify_cache'): result['cache_reference']={'status':'PASS','fixture':True}
                return result
            with self.admitted(a,generate): first=benchmark.run(a)
            self.assertEqual(first['rows_completed'],13,first)
            with (a.output_dir/'raw_generations.jsonl').open('ab') as handle: handle.write(b'{"partial":')
            calls=[]
            def finish(_m,_p,prompt,**kw): calls.append(prompt); return adqa_tests.raw_generation(prompt)
            with self.admitted(a,finish): last=benchmark.run(a)
            self.assertEqual(last['status'],'PASS',last); self.assertEqual(len(calls),2987)
            self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
            for kind in ('model','checkpoint'):
                bad=copy.copy(a)
                if kind=='model': bad.model='nonloop'; bad.checkpoint=registry.checkpoint('nonloop')
                else: bad.checkpoint=a.checkpoint.with_name('different.ckpt')
                with self.admitted(bad,lambda *x,**kw:self.fail('wrong checkpoint reused output')): report=benchmark.run(bad)
                self.assertEqual(report['status'],'FAILED'); self.assertEqual(report['failed_phase'],'claim_output')

    def test_binding_changes_and_reference_input_changes_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'data','loop','mmar')
            with self.admitted(a,None): parent_tests.reference_artifacts(a,a.reference_dir)
            for key in arguments.BINDINGS:
                bad=copy.copy(a); setattr(bad,'expected_'+key+'_sha256','changed')
                with self.admitted(bad,lambda *x,**kw:self.fail('changed input generated')): report=benchmark.run(bad)
                self.assertEqual(report['status'],'FAILED'); self.assertIn('changed since CPU',report['error'])
            catalog=json.loads((a.reference_dir/'input_catalog.json').read_text()); catalog[0]['audio_source_sha256']='changed'
            common.write_json(a.reference_dir/'input_catalog.json',catalog)
            with self.admitted(a,None): report=benchmark.run(a)
            self.assertEqual(report['failed_phase'],'validate_complete_dataset')
        self.assertEqual(adqa_scoring.parse('D',['G','D','E','A#'])['choice_indices'],[1])
        self.assertEqual(adqa_scoring.parse('d)',['G','D','E','A#'])['choice_indices'],[3])
        self.assertEqual(adqa_scoring.parse('a)',['','Entered','Did not enter'])['reason'],'empty_choice_slot')
        self.assertEqual(adqa_scoring.parse('none',['None','None','Music'])['choice_indices'],[0,1])


def common_dataset_helpers():
    from samsone_stage1.dataset import helpers
    return helpers()


class Entries(unittest.TestCase):
    def test_training_forward_copy_and_production576_shape_cached_numerics(self):
        self.assertEqual((registry.PACKAGE/'moe.py').read_bytes().replace(b'\r\n',b'\n'),
                         (common.ROOT/'samsone_spri_loop_sft/moe.py').read_bytes().replace(b'\r\n',b'\n'))
        source=(common.ROOT/'samsone_spri_loop_sft/recurrent.py').read_text(encoding='utf-8')
        self.assertEqual((registry.PACKAGE/'recurrent.py').read_text(encoding='utf-8'),
                         source.replace('from .contract import TRACE','from .registry import LOOP_TRACE as TRACE'))
        from transformers import LlamaConfig,LlamaForCausalLM
        from samsone.models.projectors import NonLinearProjector
        torch.set_num_threads(1)
        for model in registry.MODELS:
            obj=instance_fixture()
            lm=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=32,num_hidden_layers=30,
                num_attention_heads=9,num_key_value_heads=3,vocab_size=32,tie_word_embeddings=True,use_cache=True,
                bos_token_id=0,eos_token_id=0,pad_token_id=0)).float().eval()
            obj.model.text_model.model=lm; obj.model.text_model.embedding_layer=lm.get_input_embeddings()
            obj.model.projector=NonLinearProjector(384,576); obj.model.sep_token=torch.nn.Parameter(torch.zeros(576))
            moe.replace_ffns(obj.model,initialize=False)
            if model=='loop':
                decoder=recurrent.install(obj.model)
                self.assertEqual(sum(p.numel() for p in decoder.loop_adapters.parameters())+decoder.loop_step_emb.numel(),46696)
                with torch.no_grad(): decoder.loop_step_emb.normal_(0,.001)
            obj.model.eval().requires_grad_(False)
            self.assertEqual(runtime.cache_reference(obj,torch.randn(1,3,576),torch.ones(1,3,dtype=torch.long))['status'],'PASS')
        with torch.device('meta'):
            full=LlamaForCausalLM(LlamaConfig(hidden_size=576,intermediate_size=1536,num_hidden_layers=30,
                num_attention_heads=9,num_key_value_heads=3,vocab_size=34111,tie_word_embeddings=True))
            shell=types.SimpleNamespace(text_model=types.SimpleNamespace(model=full))
            moe.replace_ffns(shell,initialize=False); decoder=recurrent.install(shell)
        self.assertEqual(sum(p.numel() for layer in full.model.layers[5:25] for p in layer.mlp.experts.parameters()),
                         20*4*3*576*1536)
        self.assertEqual(full.model.layers[5].mlp.router.weight.shape,(4,576))
        self.assertIs(full.get_input_embeddings().weight,full.lm_head.weight)

    def test_six_exact_targets_paths_roundtrip_and_three_job_selectors(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual([(j.model,j.step,j.benchmark) for j in jobs],list(registry.TARGETS.values()))
        self.assertEqual(len({j.output_dir for j in jobs}),6)
        self.assertEqual(len({str(j.checkpoint) for j in jobs}),2)
        for model in registry.MODELS:
            self.assertEqual([j.model for j in submit.planned(submit.parse_args([model,'--check-args']))],[model]*3)
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.model).absolute())
            self.assertIn(registry.MODELS[j.model]['run'],str(j.output_dir))
            self.assertEqual(arguments.protocol(j.benchmark),dict(adqa_arguments.protocol(),model='Samsone134M') if j.benchmark=='adqa' else native_arguments.protocol())
            cmd=submit.command(j,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            parsed=arguments.parse(shlex.split(cmd[-1])[3:])
            self.assertEqual(parsed.model,j.model); self.assertEqual(parsed.checkpoint,j.checkpoint)
            self.assertEqual(parsed.output_dir,j.output_dir)
        for target in ('all','loop','nonloop'):
            for extra in (['--checkpoint','wrong'],['--output-dir','bad'],['--metadata-json','bad'],['--check-args','--preflight-only']):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit): submit.parse_args([target,*extra])
        for protected in (registry.checkpoint('loop').parent,registry.checkpoint('nonloop').parent.parent):
            with self.assertRaises(ValueError): job_args('loop','adqa','--output-dir',str(protected/'bad'))

    def test_two_sequential_CPU_loads_not_step_dedup_and_independent_failures(self):
        for scenario in ('pass','cpu_only','loop_fail','both_fail','mmar_fail','vc_fail','prompt_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                loads=[]; datasets=[]; calls=[]; models=[]
                class Shell: pass
                def load(j):
                    self.assertTrue(all(ref() is None for ref in models),'previous CPU model still alive')
                    loads.append((j.model,str(j.checkpoint)))
                    if scenario=='both_fail' or scenario=='loop_fail' and j.model=='loop': raise ValueError('model fixture failure')
                    obj=Shell(); obj.model=j.model; models.append(weakref.ref(obj))
                    return obj,dict(model=dict(checkpoint_sha256=str(j.checkpoint)))
                def prepare(j):
                    datasets.append(j.benchmark)
                    if scenario=='mmar_fail' and j.benchmark=='mmar': raise ValueError('dataset fixture failure')
                    return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(data.assets(j))),[{}]
                def text(obj,j,catalog):
                    self.assertEqual(obj.model,j.model)
                    return dict(native_prompt_sha256='different' if scenario=='prompt_mismatch' and j.model=='nonloop' else 'tokens')
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in models),'GPU submit before CPU models released')
                    calls.append(cmd)
                    return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',side_effect=lambda j:{'fixture':j.benchmark}),patch.object(runtime,'audit_inputs',new=text), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual([m for m,_ in loads],['loop','nonloop'])
                self.assertNotEqual(loads[0][1],loads[1][1])
                expected={'pass':6,'cpu_only':0,'loop_fail':3,'both_fail':0,'mmar_fail':4,'vc_fail':6,'prompt_mismatch':3}[scenario]
                self.assertEqual(len(calls),expected,scenario)
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                for cmd in calls:
                    parsed=arguments.parse(shlex.split(cmd[-1])[3:])
                    self.assertEqual(parsed.expected_checkpoint_sha256,str(parsed.checkpoint))
                if scenario=='pass': self.assertEqual(datasets,['mmau','mmar','adqa'])

    def test_stdlib_preview_actual_bash_entry_and_noML_CPU_ADQA_rescore(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('numpy','torch','transformers','soundfile','torchaudio','pyarrow'): raise RuntimeError('unexpected numeric import')
sys.meta_path.insert(0,Block())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets']
runpy.run_module('samsone_spri_sft_eval.submit',run_name='__main__')
'''
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)}
        child=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True,env=env)
        self.assertEqual(child.returncode,0,child.stderr); self.assertEqual(len(child.stdout.splitlines()),6)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp); (folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            result=subprocess.run([bash,str(common.ROOT/'run_samsone_spri_sft_eval_3090.sh'),'all','--check-args'],
                env={**env,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1'},capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr); self.assertEqual(len(result.stdout.splitlines()),6)
            a,_=Pipeline().fixture(folder/'data','loop','adqa')
            with contextlib.redirect_stdout(io.StringIO()): _,_,catalog=data.prepare(a)
            a.output_dir.mkdir()
            common.write_json(a.output_dir/'input_catalog.json',catalog)
            common.write_json(a.output_dir/'run_config.json',dict(benchmark='adqa',input_catalog_sha256=common.sha(catalog),scoring_policy=adqa_scoring.POLICY))
            rows=adqa_tests.rows_for(catalog)
            (a.output_dir/'raw_generations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            rescore=script[:script.index("sys.argv=['submit'")]+f"sys.argv=['score','--source-output-dir',{str(a.output_dir)!r}]\nrunpy.run_module('samsone_spri_sft_eval.score',run_name='__main__')\n"
            child=subprocess.run([sys.executable,'-B','-c',rescore],capture_output=True,text=True,env=env)
            self.assertEqual(child.returncode,0,child.stderr); self.assertEqual(json.loads(child.stdout)['total'],3000)

    def test_delivery_syntax_sync_closure_parent_sources_and_rm_history(self):
        import ast,re
        for file in [*registry.PACKAGE.glob('*.py'),Path(__file__),ROOT/'tests/validate_samsone_spri_sft_eval.py']:
            ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        for file in (registry.PACKAGE/'run.sh',common.ROOT/'run_samsone_spri_sft_eval_3090.sh'):
            subprocess.run([bash,'-n',str(file)],check=True)
        for block in re.findall(r'```bash\n(.*?)```',(registry.PACKAGE/'README.md').read_text(encoding='utf-8'),re.S):
            subprocess.run([bash,'-n'],input=block,text=True,check=True)
        paths=(registry.PACKAGE/'sync_files.txt').read_text().splitlines()
        self.assertEqual(len(paths),len(set(paths)))
        self.assertTrue(all((ROOT/path).is_file() for path in paths))
        ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(paths)+'\n',text=True,capture_output=True)
        self.assertEqual(ignored.returncode,1,ignored.stdout+ignored.stderr)
        for path,sha in json.loads((registry.PACKAGE/'parent_sources.json').read_text())['protected_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha,path)
        before=json.loads((registry.PACKAGE/'rm_before.json').read_text())
        self.assertEqual(hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest(),before['sha256'])


class MountAliasTests(unittest.TestCase):
    def roots(self, temp, task):
        fixture=Pipeline()
        left,_=fixture.fixture(Path(temp)/'login'/'data','loop',task)
        left.dataset_dir=Path(temp)/'login'/'data'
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
        with tempfile.TemporaryDirectory() as temp:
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
        with tempfile.TemporaryDirectory() as temp:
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
                a.expected_checkpoint_sha256=str(a.checkpoint)
                a.expected_source_sha256=arguments.source_identity()
            calls=[]
            def generate(_m,_paths,prompt,**kw):
                calls.append(_paths[0]);result=original_tests.generation(prompt)
                if kw.get('verify_cache'):result['cache_reference']={'status':'PASS','fixture':True}
                return result
            with Pipeline().admitted(right,generate):result=benchmark.run(right)
            self.assertEqual(result['status'],'PASS',result)
            self.assertEqual(len(calls),1001);self.assertTrue(all(Path(p).is_relative_to(right.audio_root) for p in calls))
            raw=(right.output_dir/'raw_generations.jsonl').read_bytes()
            with Pipeline().admitted(left,lambda *x,**kw:self.fail('regenerated on alternate mount')):
                resumed=benchmark.run(left)
            self.assertEqual(resumed['status'],'PASS',resumed);self.assertEqual(resumed['rows_reused'],1000)
            self.assertEqual(raw,(left.output_dir/'raw_generations.jsonl').read_bytes())

    def test_changed_audio_or_metadata_still_fails_original_reference(self):
        with tempfile.TemporaryDirectory() as temp:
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

    def test_binding_failure_reports_expected_and_actual_without_ignoring_changes(self):
        a=types.SimpleNamespace(expected_catalog_sha256='before')
        with self.assertRaisesRegex(ValueError,'expected=before, actual=after'):
            benchmark.binding_check(a,'catalog','after')


