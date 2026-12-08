"""Real split-cache numerics; remote production assets and submissions are fixtures."""
import contextlib
import copy
import hashlib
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
from samsone_stage1 import common, dataset
common.offline(); common.vendor()
from samsone356m_suffix_kv_eval import arguments, benchmark, comparison, preflight, recurrent, registry, runtime, split, submit
from samsone_eval import storage
from mizar_s3_data_prepare.io_utils import digest
import test_samsone356m_eval as native_tests
import test_samsone_s2_eval as parent_tests
import test_samsone_eval as original_tests

ROOT = Path(__file__).resolve().parents[1]
KEYS = tuple(registry.MODELS)


def training(key, name):
    return importlib.import_module(registry.MODELS[key]['package']+'.'+name)


def perturb(decoder, key):
    with torch.no_grad():
        for name, value in decoder.named_parameters():
            if name.endswith('.lora_b'):
                value.normal_(std=.025)
        a = decoder.adapters
        a.reentry.weight.normal_(std=.02)
        a.norm.weight.uniform_(.8, 1.2)
        a.step_embeddings.normal_(std=.02)
        if registry.MODELS[key]['delta']:
            a.reentry.weight.add_(torch.eye(a.reentry.weight.shape[0]))
            a.beta_logits[0].fill_(.2); a.beta_logits[1].fill_(-.7)
        else:
            a.exit_alpha.uniform_(-.3, .7)


def bundle(key, backend='sdpa', cached=False):
    obj = native_tests.instance(backend)
    wrapped = training(key, 'model').TrainingModel(obj.model)
    wrapped.eval(); perturb(obj.model.text_model.model.model, key)
    obj._s2_eval_model = key
    if cached:
        recurrent.enable(obj.model.text_model.model, key)
        obj.model.eval().requires_grad_(False)
    return wrapped, obj


def payload(key, wrapped):
    c = training(key, 'contract')
    contract = dict(recipe=copy.deepcopy(c.RECIPE), geometry=c.geometry(272824),
                    initialization={'sha256':'original'}, code='historical_metadata_only', dataset_seal='sealed')
    opt = training(key, 'preflight').build_optimizer(wrapped, contract['geometry'])
    return training(key, 'checkpoint').payload(wrapped, opt, contract, 8526, [], training(key, 'model').frozen_digest(wrapped))


def real_tokens():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m', local_files_only=True)
    mapping = {int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    from samsone.inference.models import Samsone356M
    return tokenizer, {v:k for k,v in mapping.items()}, Samsone356M._normalise_prompt


def public_bundle(key):
    from transformers import LlamaConfig, LlamaForCausalLM
    _, obj = bundle(key)
    # Keep the genuine full34111 head and official BPE while the decoder is tiny.
    tokenizer, reverse, _ = real_tokens()
    tokenizer.add_special_tokens({'pad_token':tokenizer.eos_token})
    cfg = copy.deepcopy(obj.model.text_model.model.config); cfg.vocab_size = 34111
    obj.model.text_model.model = LlamaForCausalLM(cfg).float().eval().requires_grad_(False)
    obj.model.text_model.embedding_layer = obj.model.text_model.model.get_input_embeddings()
    obj.model.text_model.tokenizer = tokenizer
    obj.model.text_model.tokens_map = {v:k for k,v in reverse.items()}
    obj._original_to_pruned_token_id = reverse
    wrapped = training(key, 'model').TrainingModel(obj.model).eval()
    perturb(obj.model.text_model.model.model, key)
    recurrent.enable(obj.model.text_model.model, key)
    obj.model.eval().requires_grad_(False)
    return obj


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_two_routes_eager_sdpa_six_increments_and_chunks_match_original_training(self):
        for key in KEYS:
            for backend in ('eager', 'sdpa'):
                _, obj = bundle(key, backend)
                lm = obj.model.text_model.model
                ref = copy.deepcopy(lm.model).eval(); ref.config = copy.deepcopy(ref.config); ref.config.use_cache = False
                before = {n:id(p) for n,p in lm.named_parameters()}
                state = {n:p.clone() for n,p in lm.state_dict().items()}
                recurrent.enable(lm, key); obj.model.eval().requires_grad_(False)
                for p, length in ((53,57), (57,80), (60,121)):
                    whole = torch.randn(1,length,16); cache = recurrent.SuffixCache(p,key)
                    chunk = whole
                    with torch.inference_mode():
                        for step in range(6):
                            mask = torch.ones(1,whole.shape[1],dtype=torch.long)
                            got = lm.model(inputs_embeds=chunk, attention_mask=mask, past_key_values=cache, use_cache=True)
                            cache = got.past_key_values
                            expected = ref(inputs_embeds=whole, attention_mask=mask, prefix_length=p, use_cache=False).last_hidden_state
                            torch.testing.assert_close(got.last_hidden_state, expected[:, -chunk.shape[1]:], rtol=1e-4, atol=1e-4)
                            a = lm.lm_head(got.last_hidden_state[:,-1]); b = lm.lm_head(expected[:,-1])
                            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-4)
                            self.assertTrue(torch.equal(a.argmax(-1),b.argmax(-1)))
                            cache.audit(whole.shape[1])
                            self.assertEqual(lm.model.last_layer_trace,registry.SCHEDULE)
                            chunk = torch.randn(1,3 if step==2 else 1,16)
                            whole = torch.cat((whole,chunk),1)
                self.assertEqual(before,{n:id(p) for n,p in lm.named_parameters()})
                self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in state.items()))
                self.assertEqual([x.self_attn.layer_idx for x in lm.model.layers],list(range(32)))

    def test_original_prefix_shared_unchanged_three_suffix_histories_independent(self):
        for key in KEYS:
            _,obj=bundle(key,cached=True);d=obj.model.text_model.model.model
            with torch.inference_mode():
                out=d(inputs_embeds=torch.randn(1,59,16),attention_mask=torch.ones(1,59),prefix_length=54,use_cache=True)
                cache=out.past_key_values
                original={i:tuple(v.clone() for v in kv) for i,kv in cache.prefixes.items()}
                for j,i in enumerate(range(17,28)):
                    a,b=cache.layers[28+j],cache.layers[39+j]
                    self.assertIs(a.prefix,cache.prefixes[i]);self.assertIs(b.prefix,a.prefix)
                    self.assertEqual(a.keys.shape[-2],5)
                    self.assertNotEqual(a.keys.data_ptr(),b.keys.data_ptr())
                    self.assertFalse(torch.equal(a.keys,b.keys))
                d(inputs_embeds=torch.randn(1,2,16),attention_mask=torch.ones(1,61),past_key_values=cache,use_cache=True)
                for i,kv in cache.prefixes.items():
                    for actual,expected in zip(kv,original[i]):self.assertTrue(torch.equal(actual,expected))
                cache.audit(61)

    def test_actual_lora_context_rope_and_suffix_only_shapes(self):
        for key in KEYS:
            _,obj=bundle(key,cached=True);d=obj.model.text_model.model.model
            calls=[];handles=[]
            for i,layer in enumerate(d.layers):
                handles.append(layer.register_forward_pre_hook(lambda m,v,kw,i=i:calls.append(
                    (i,m.self_attn.q_proj.active_bank,v[0].shape[1],kw['position_ids'].clone())),with_kwargs=True))
            with torch.inference_mode():
                out=d(inputs_embeds=torch.randn(1,60,16),attention_mask=torch.ones(1,60),prefix_length=55,use_cache=True)
                self.assertEqual([x[0] for x in calls],list(registry.SCHEDULE))
                for logical,(i,bank,width,pos) in enumerate(calls):
                    loop=28<=logical<50
                    self.assertEqual(width,5 if loop else 60)
                    self.assertTrue(torch.equal(pos,torch.arange(55 if loop else 0,60)[None]))
                    self.assertEqual(bank,'loop_t2' if 28<=logical<39 else 'loop_t3' if 39<=logical<50 else 'primary')
                calls.clear()
                d(inputs_embeds=torch.randn(1,1,16),attention_mask=torch.ones(1,61),past_key_values=out.past_key_values,use_cache=True)
                self.assertTrue(all(x[2]==1 and x[3].item()==60 for x in calls))
            for h in handles:h.remove()

    def test_both_formulas_reuse_learned_values_and_no_future_leak(self):
        for key in KEYS:
            _,obj=bundle(key,cached=True);d=obj.model.text_model.model.model
            x=torch.randn(1,60,16);mask=torch.ones(1,60)
            with torch.inference_mode():
                first=d(inputs_embeds=x,attention_mask=mask,prefix_length=55,use_cache=True).last_hidden_state
                changed=x.clone();changed[:,58:]=torch.randn_like(changed[:,58:])*5
                second=d(inputs_embeds=changed,attention_mask=mask,prefix_length=55,use_cache=True).last_hidden_state
            torch.testing.assert_close(first[:,:58],second[:,:58],rtol=0,atol=0)
            for field in ('reentry','norm','step_embeddings','beta_logits' if registry.MODELS[key]['delta'] else 'exit_alpha'):
                a=getattr(d.adapters,field);param=next(a.parameters()) if isinstance(a,torch.nn.Module) else a
                saved=param.detach().clone()
                with torch.no_grad():param.add_(.08)
                with torch.inference_mode():altered=d(inputs_embeds=x,attention_mask=mask,prefix_length=55,use_cache=True).last_hidden_state
                self.assertFalse(torch.equal(altered,first),field)
                with torch.no_grad():param.copy_(saved)

    def test_invalid_cross_model_split_positions_cache_and_context_cleanup(self):
        for key in KEYS:
            _,obj=bundle(key,cached=True);d=obj.model.text_model.model.model
            x=torch.randn(1,57,16);base=dict(inputs_embeds=x,attention_mask=torch.ones(1,57),prefix_length=53,use_cache=True)
            for edit in ({'prefix_length':57},{'use_cache':False},{'position_ids':torch.arange(1,58)[None]},
                         {'cache_position':torch.arange(1,58)},{'attention_mask':torch.zeros(1,57)}, {'num_passes':1},
                         {'past_key_values':recurrent.SuffixCache(53,KEYS[1] if key==KEYS[0] else KEYS[0])}):
                with self.assertRaises(ValueError):d(**{**base,**edit})
            with torch.inference_mode():
                cache=d(**base).past_key_values
                cache.layers[1].keys=cache.layers[1].keys[:,:,:-1]
                with self.assertRaises(ValueError):d(inputs_embeds=x[:,:1],attention_mask=torch.ones(1,58),past_key_values=cache,use_cache=True)
            with patch.object(d.layers[17].self_attn.q_proj,'forward',side_effect=RuntimeError('injected')):
                with self.assertRaises(RuntimeError):d(**base)
            cls=training(key,'adapters').MultiLoRALinear
            self.assertTrue(all(m.active_bank=='primary' for m in d.modules() if isinstance(m,cls)))
            with self.assertRaises(ValueError):recurrent.enable(obj.model.text_model.model,key)

    def test_native_public_generation_complete_bpe_cache_reference_and_hook_cleanup(self):
        import soundfile as sf
        for key in KEYS:
            obj=public_bundle(key);lm=obj.model.text_model.model
            before={n:id(p) for n,p in obj.model.named_parameters()}
            with tempfile.TemporaryDirectory() as temp:
                wave=Path(temp)/'wave.wav';sf.write(wave,torch.sin(torch.arange(8000)/37).numpy(),8000,subtype='PCM_16')
                got=runtime.generate(obj,[wave],'Which SOUND? a) rain b) wind',question='Which SOUND?',verify_cache=True)
                plain=runtime.generate(obj,[wave],'Which SOUND? a) rain b) wind',question='Which SOUND?',observers=False)
                for k in ('prefix','prompt_token_ids','generated_token_ids','generated_text'):self.assertEqual(got[k],plain[k])
                self.assertEqual(got['cache_reference']['status'],'PASS');self.assertEqual(got['cache_reference']['steps'],3)
                self.assertEqual(got['audio_encoder_calls'],1)
                self.assertEqual(got['checked_forwards'],len(got['generated_token_ids']))
                self.assertNotIn(0,got['prompt_token_ids'])
                with patch.object(lm.model.layers[17].self_attn.q_proj,'forward',side_effect=RuntimeError('generation failure')):
                    with self.assertRaises(RuntimeError):runtime.generate(obj,[wave],'Which SOUND? a) rain b) wind',question='Which SOUND?')
            self.assertEqual(before,{n:id(p) for n,p in obj.model.named_parameters()})
            self.assertNotIn('generate',lm.__dict__)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_public_eos_and_max100_boundaries(self):
        import soundfile as sf
        for key in KEYS:
            for eos in (True,False):
                obj=public_bundle(key);lm=obj.model.text_model.model
                with torch.no_grad():
                    for param in lm.parameters():param.zero_()
                    if not eos:
                        lm.model.norm.weight.fill_(1)
                        lm.get_input_embeddings().weight.fill_(1)
                        lm.get_input_embeddings().weight[3].fill_(2)
                with tempfile.TemporaryDirectory() as temp:
                    p=Path(temp)/'a.wav';sf.write(p,torch.ones(1600).numpy(),16000)
                    got=runtime.generate(obj,[p],'What? a) red b) blue',question='What?',verify_cache=True)
                self.assertEqual(got['generated_token_ids'],[0] if eos else [3]*100)
                self.assertEqual(got['stop_reason'],'eos_token' if eos else 'max_new_tokens')

    def test_production_meta_inventory_and_real960_gqa_shared_prefix_attention(self):
        from transformers import AutoConfig,LlamaForCausalLM,LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRotaryEmbedding
        for key in KEYS:
            cfg=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True);cfg.vocab_size=34111
            with torch.device('meta'):
                lm=LlamaForCausalLM(cfg).requires_grad_(False)
                dec=training(key,'recurrent').RecurrentDecoder(lm.model,training(key,'adapters').AdapterConfig())
                lm.set_decoder(dec);recurrent.enable(lm,key)
            self.assertEqual(sum(p.numel() for p in dec.parameters() if p.requires_grad),12594880 if registry.MODELS[key]['delta'] else 12593920)
            self.assertEqual(len(dec.layers),32)
        cfg=LlamaConfig(hidden_size=960,intermediate_size=32,num_hidden_layers=32,num_attention_heads=15,num_key_value_heads=5)
        cfg._attn_implementation='sdpa';layer=LlamaDecoderLayer(cfg,layer_idx=17).float().eval().requires_grad_(False)
        rope=LlamaRotaryEmbedding(cfg);cache=recurrent.SuffixCache(53,KEYS[0])
        with torch.inference_mode():
            x=torch.randn(1,56,960);pos=torch.arange(56)
            primary=recurrent.CacheSlot(cache,17,17,True)
            layer(x,attention_mask=recurrent.causal_mask(pos,56,x.dtype),position_embeddings=rope(x,pos[None]),past_key_value=primary)
            self.assertEqual(cache.prefixes[17][0].shape,(1,5,53,64))
            for logical in (28,39):
                s=x[:,53:];positions=pos[53:]
                slot=recurrent.CacheSlot(cache,logical,17,True)
                out=layer(s,attention_mask=recurrent.causal_mask(positions,56,s.dtype),position_embeddings=rope(s,positions[None]),past_key_value=slot)
                reference_slot=training(KEYS[0],'recurrent').PrefixSlot(17,53,cache.prefixes[17])
                expected=layer(s,attention_mask=recurrent.causal_mask(positions,56,s.dtype),position_embeddings=rope(s,positions[None]),past_key_value=reference_slot)
                torch.testing.assert_close(out,expected,rtol=0,atol=0)
                self.assertEqual(cache.layers[logical].keys.shape,(1,5,3,64))


class Restoration(unittest.TestCase):
    def test_real_schema5_6_serialization_complete_model_only_restore(self):
        for key in KEYS:
            wrapped,obj=bundle(key);saved=payload(key,wrapped)
            saved.pop('optimizer');saved.pop('random_state_by_rank')
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'trained.ckpt';torch.save(saved,p)
                loaded=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
                audit=runtime.checkpoint_contract(loaded,key)
                result=runtime.restore_state(obj.model,loaded,key)
            self.assertEqual(audit['step'],8526);self.assertEqual(audit['cursor'],[2,0])
            self.assertFalse(audit['optimizer_restored']);self.assertFalse(audit['rng_restored']);self.assertFalse(audit['training_dataset_checked'])
            self.assertEqual(audit['training_code_recorded'],'historical_metadata_only')
            self.assertTrue(result['loaded_values_exact'])

    def test_wrong_schema_cross_route_formula_cursor_geometry_config_rejected(self):
        for key in KEYS:
            wrapped,_=bundle(key);saved=payload(key,wrapped)
            for k,v in (('schema_version',4),('route','other'),('total_step',4263),('cursor',[1,0]),('precision','bfloat16'),('contract_sha256','bad')):
                with self.assertRaises(ValueError):runtime.checkpoint_contract({**saved,k:v},key)
            for kind in ('recipe','geometry','config'):
                bad=copy.deepcopy(saved)
                if kind=='recipe':bad['contract']['recipe']['recurrence']['exit']='wrong'
                elif kind=='geometry':bad['contract']['geometry']['rows']=1
                else:bad['adapter_config']['passes']=1
                bad['contract_sha256']=digest(bad['contract'])
                with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,key)
            with self.assertRaises(ValueError):runtime.checkpoint_contract(saved,KEYS[1] if key==KEYS[0] else KEYS[0])
            for n in (272769,272832):
                saved['contract']['geometry']=training(key,'contract').geometry(n);saved['contract_sha256']=digest(saved['contract'])
                self.assertEqual(runtime.checkpoint_contract(saved,key)['geometry']['rows'],n)

    def test_state_lora_reentry_projector_frozen_tie_dtype_corruption_rejected(self):
        for key in KEYS:
            wrapped,obj=bundle(key);saved=payload(key,wrapped)
            for kind in ('missing','shape','nan','dtype','frozen','alias','extra','frozen_checksum'):
                bad={**saved,'state_dict':{n:v.clone() for n,v in saved['state_dict'].items()}}
                name=next(n for n in bad['state_dict'] if n.endswith('.lora_b'))
                if kind=='missing':bad['state_dict'].pop(name)
                elif kind=='shape':bad['state_dict'][name]=torch.ones(1)
                elif kind=='nan':bad['state_dict'][name].flatten()[0]=float('nan')
                elif kind=='dtype':bad['state_dict'][name]=bad['state_dict'][name].half()
                elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
                elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
                elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.zeros(1)
                else:bad['frozen_sha256']='wrong'
                with self.assertRaises(ValueError):runtime.restore_state(obj.model,bad,key)

    def test_construct_restores_original_frozen_state_then_installs_cache(self):
        for key in KEYS:
            wrapped,obj=bundle(key);saved=payload(key,wrapped)
            # Rebuild native initialization with identical original frozen values.
            native=native_tests.instance()
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'final.ckpt';torch.save(saved,p)
                a=arguments.parse(['--model',key,'--benchmark','mmar','--checkpoint',str(p)])
                audit={**original_tests.MODEL,'checkpoint_sha256':'original'}
                with patch.object(runtime.native,'construct',return_value=(native,audit)):
                    got,report=runtime.construct(a)
                self.assertIsInstance(got.model.text_model.model.model,recurrent.CachedDecoder)
                self.assertTrue(report['s2_restore']['loaded_values_exact'])
                for n,v in got.model.state_dict().items():self.assertTrue(torch.equal(v,saved['state_dict']['audio_lm.'+n]))
                self.assertTrue(all(not m.training for m in got.model.modules()))
                self.assertTrue(all(not x.requires_grad for x in got.model.parameters()))
                with patch.object(runtime.native,'construct',return_value=(native_tests.instance(),{**audit,'checkpoint_sha256':'bad'})):
                    with self.assertRaises(ValueError):runtime.construct(a)


class TextSplit(unittest.TestCase):
    def test_full_native_bpe_question_boundary_spaces_unicode_options_and_no_gold(self):
        tokenizer,reverse,normalize=real_tokens()
        for q,choices in [('Which sound?',['rain','wind']),('Is a) written in the question?',['yes','','no']),
                          ('WHAT\t SOUND — happens?',['beep','alarm']),('What    sound?',['one','two'])]:
            prompt=dataset.helpers()[0].build_fixed_order_prompt(q,choices)
            got=split.describe(tokenizer,reverse,normalize,prompt,q)
            expected=[reverse[x] for x in tokenizer(normalize(prompt)+' answer: ')['input_ids']]
            self.assertEqual(got['prompt_token_ids'],expected)
            self.assertEqual(got['prefix_length'],52+got['question_tokens'])
            self.assertEqual(got['full_prompt_length'],52+len(expected))
            self.assertTrue(0<got['question_tokens']<len(expected))
            self.assertNotIn(0,expected)

    def test_bad_boundary_crossing_token_and_no_silent_truncation(self):
        tokenizer,reverse,normalize=real_tokens()
        with self.assertRaises(ValueError):split.describe(tokenizer,reverse,normalize,'what? a) red','different?')
        class Crossing:
            def __call__(self,*a,**kw):return {'input_ids':[1,2],'offset_mapping':[(0,6),(6,12)]}
        with self.assertRaisesRegex(ValueError,'crosses'):split.describe(Crossing(),{1:1,2:2},str,'what? a) red','what?')
        long=' '.join(['sound']*1100)+'?'
        with self.assertRaisesRegex(ValueError,'no truncation'):split.describe(tokenizer,reverse,normalize,long+' a) one b) two',long)

    def test_complete_catalog_split_and_specific_failure_diagnostic(self):
        a=arguments.parse(['--benchmark','mmar'])
        rows=[dict(id=str(i),row_index=i,question=f'what {i}?',prompt=f'what {i}? a) red b) blue') for i in range(1000)]
        audit=split.audit_catalog(a,rows)
        self.assertEqual(audit['rows'],1000);self.assertFalse(audit['gold_used']);self.assertFalse(audit['truncation'])
        rows[19]['question']='different?'
        with self.assertRaisesRegex(ValueError,'row19, id=19'):split.audit_catalog(a,rows)


class Pipeline(unittest.TestCase):
    def fixture(self,key,folder,task):
        old,records=original_tests.FullEvaluation().fixtures(folder,task)
        a=arguments.parse(['--model',key,'--benchmark',task,'--metadata-json',str(old.metadata_json),
            '--audio-root',str(old.audio_root),'--evaluation-script',str(old.evaluation_script),
            '--output-dir',str(folder/'new'),'--reference-root',str(folder/'reference'),
            *(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return a,records

    @contextlib.contextmanager
    def admitted(self,a,generate):
        mmau,mmar=dataset.helpers();mod,method=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        with patch.object(mod,method,return_value={'status':'PASS','fixture':True}),\
             patch.object(benchmark.environment,'check',return_value=original_tests.ENV),\
             patch.object(runtime,'construct',return_value=(object(),dict(original_tests.MODEL))),\
             patch.object(runtime,'generate',side_effect=generate),\
             patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}),contextlib.redirect_stdout(io.StringIO()):yield

    def test_four_full1000_real_official_scorers_empty_denominator_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for key in KEYS:
                for task in ('mmau','mmar'):
                    a,records=self.fixture(key,Path(temp)/key/task,task);calls=[]
                    def generate(_m,_p,prompt,*,question,observers=True,verify_cache=False):
                        calls.append((prompt,question));out=original_tests.generation(prompt)
                        if verify_cache:out['cache_reference']={'status':'PASS'}
                        return out
                    with self.admitted(a,generate):parent_tests.reference_artifacts(a,a.reference_dir);report=benchmark.run(a)
                    self.assertEqual(report['status'],'PASS',report);self.assertEqual(len(calls),1001)
                    self.assertEqual(report['text_split_audit']['rows'],1000)
                    self.assertEqual(report['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(report['empty_answers'],250)
                    rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                    self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                    if task=='mmar':self.assertIn('b)  c) blue',rows[0]['sample']['prompt'])
                    raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(a,lambda *args,**kw:self.fail('completed row regenerated')):again=benchmark.run(a)
                    self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],1000)
                    self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_13_rows_interruption_partial_tail_resume_and_reference_audio_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            for key in KEYS:
                a,_=self.fixture(key,Path(temp)/key,'mmar');count=0
                def generate(_m,_p,prompt,**kw):
                    nonlocal count
                    if kw.get('observers',True):
                        count+=1
                        if count==14:raise RuntimeError('interrupted')
                    out=original_tests.generation(prompt)
                    if kw.get('verify_cache'):out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):parent_tests.reference_artifacts(a,a.reference_dir);first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],13,first)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(_m,_p,prompt,**kw):calls.append(prompt);return original_tests.generation(prompt)
                with self.admitted(a,finish):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),987)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                old=json.loads((a.reference_dir/'input_catalog.json').read_text());old[0]['audio_source_sha256']='changed'
                common.write_json(a.reference_dir/'input_catalog.json',old)
                with self.admitted(a,finish):bad=benchmark.run(a)
                self.assertEqual(bad['failed_phase'],'compare_original_evaluation')

    def test_json_identity_roundtrip_and_checkpoint_change_rejection(self):
        from transformers import LlamaConfig,WhisperConfig
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);meta=folder/'meta';meta.write_text('{}');scorer=folder/'scorer';scorer.write_text('')
            a=arguments.parse(['--benchmark','mmar','--metadata-json',str(meta),'--evaluation-script',str(scorer)])
            model={**original_tests.MODEL,'text_config':LlamaConfig().to_dict(),'whisper_config':WhisperConfig().to_dict()}
            binding=benchmark.identity(a,model,[],'model_output',original_tests.ENV)
            self.assertEqual(binding,json.loads(json.dumps(binding)))
            out=folder/'owned'
            with storage.output_lock(out):
                storage.claim_output(out,binding);storage.claim_output(out,binding)
                with self.assertRaises(ValueError):storage.claim_output(out,{**binding,'checkpoint_sha256':'changed'})


class Entries(unittest.TestCase):
    def test_four_exact_registrations_4090_resources_protocol_and_argument_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),4);self.assertEqual(len({str(j.output_dir) for j in jobs}),4)
        from samsone356m_eval.arguments import protocol
        self.assertEqual(arguments.protocol(),protocol())
        for j in jobs:
            self.assertEqual(j.checkpoint,registry.checkpoint(j.model).absolute());self.assertEqual(j.checkpoint.name,'model--step-8526.ckpt')
            self.assertIn(registry.MODELS[j.model]['run'],str(j.checkpoint))
            cmd=submit.command(j,'test')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-4090','1','8','32G','1'])
            self.assertLess(len(cmd[cmd.index('-j')+1]),60)
            a=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(a.checkpoint,j.checkpoint);self.assertEqual(a.output_dir,j.output_dir)
        for argv in (['all','--checkpoint','/bad'],['all','--output-dir','/bad'],['all','--dtype','bfloat16'],['all','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)

    def test_cpu_once_per_model_failures_independent_and_split_failure_zero_vc(self):
        for scenario in ('pass','cpu_fail','vc_fail','cpu_only','split_fail'):
            with tempfile.TemporaryDirectory() as temp:
                calls=[]
                def vc(*args,**kw):calls.append(args);return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(preflight,'check',return_value={'status':'FAILED' if scenario=='cpu_fail' else 'READY_FOR_GPU'}) as pre,\
                     patch.object(submit.data,'prepare',return_value=([],{},[])),patch.object(submit.scoring,'prediction_key',return_value='model_output'),\
                     patch.object(comparison,'check',return_value={'status':'PASS'}),\
                     patch.object(split,'audit_catalog',side_effect=ValueError('bad boundary') if scenario=='split_fail' else None,return_value={'status':'PASS'}),\
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    code=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(pre.call_count,2)
                self.assertEqual(len(calls),0 if scenario in ('cpu_fail','cpu_only','split_fail') else 4)
                self.assertEqual(code,0 if scenario in ('pass','cpu_only') else 1)

    def test_preservation_actual_bash_preview_and_no_torch_or_assets_import(self):
        before=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
        for n,sha in before.items():self.assertEqual(hashlib.sha256((ROOT/n).read_bytes()).hexdigest(),sha,n)
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            child=subprocess.run([bash,str(common.ROOT/'run_samsone356m_suffix_kv_eval_4090.sh'),'all','--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),4)
        script="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='torch' or name.startswith('torch.'):raise RuntimeError('preview imported Torch')
sys.meta_path.insert(0,Block())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets']
runpy.run_module('samsone356m_suffix_kv_eval.submit',run_name='__main__')
"""
        child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),4)
