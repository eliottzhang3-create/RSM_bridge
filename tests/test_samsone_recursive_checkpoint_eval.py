"""Two schema4 routes: real Llama/cache numerics, fixtures only for remote I/O."""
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
from samsone_stage1 import common
from samsone_eval import storage
common.offline();common.vendor()
import test_samsone356m_eval as native_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
from mizar_s3_data_prepare.io_utils import digest

ROOT=Path(__file__).resolve().parents[1]
SPECS=(('samsone356m_loopedqwen_eval','samsone356m_s2_l14_25x3_loopedqwen',32,56,12789,272824),
       ('samsone134m_cot3_eval','samsone_cot3_l11_25x4_lora',30,75,8912,570300))


def modules(spec):
    pkg,train,*_=spec
    return types.SimpleNamespace(**{k:importlib.import_module(pkg+'.'+k) for k in
        ('runtime','recurrent','arguments','registry','benchmark','submit','comparison')},
        training=importlib.import_module(train+'.model'),contract=importlib.import_module(train+'.contract'),
        train_recurrent=importlib.import_module(train+'.recurrent'),
        checkpoint=importlib.import_module(train+'.checkpoint'),preflight=importlib.import_module(train+'.preflight'))


def perturb(decoder,looped):
    with torch.no_grad():
        if looped:
            for n,p in decoder.named_parameters():
                if any(k in n for k in ('g_state','g_mix','gamma','kappa','pass_delta','rem_delta')):p.normal_(std=.03)
                elif n.endswith('.lora_b'):p.normal_(std=.02)
        else:
            decoder.shared_gate.linear.weight.normal_(std=.03);decoder.shared_gate.linear.bias.fill_(-.3)
            for n,p in decoder.named_parameters():
                if n.startswith(('loop_loras.','step_loras.')) and n.endswith('.b'):p.normal_(std=.02)


def bundle(spec,backend='sdpa',cached=False):
    m=modules(spec);obj=native_tests.instance(backend,layers=spec[2])
    if spec[2]==30:
        from samsone.inference.models import Samsone134M
        obj.__class__=Samsone134M
    wrapped=m.training.TrainingModel(obj.model)
    perturb(obj.model.text_model.model.model,spec[2]==32)
    wrapped.eval();obj.model.eval()
    obj._s2_eval_model=next(iter(m.registry.MODELS))
    if cached:m.recurrent.enable(obj.model.text_model.model);obj.model.requires_grad_(False)
    return m,wrapped,obj


def payload(spec,wrapped):
    m=modules(spec)
    c=dict(recipe=copy.deepcopy(m.contract.RECIPE),geometry=m.contract.geometry(spec[5]),
           initialization={'sha256':'initial_checkpoint'},code='historical_sha_not_a_gate',dataset_seal='historical_seal')
    opt=m.preflight.build_optimizer(wrapped,c['geometry'])
    return m.checkpoint.payload(wrapped,opt,c,spec[4],[],m.training.frozen_digest(wrapped))


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_both_eager_sdpa_open_learned_branches_six_increments_three_lengths_and_chunk(self):
        for spec in SPECS:
            for backend in ('eager','sdpa'):
                m,wrapped,obj=bundle(spec,backend);lm=obj.model.text_model.model
                ref=copy.deepcopy(lm.model).eval();ref.config=copy.deepcopy(ref.config);ref.config.use_cache=False
                parameters={n:id(p) for n,p in lm.named_parameters()};state={n:v.clone() for n,v in lm.state_dict().items()}
                m.recurrent.enable(lm);obj.model.eval().requires_grad_(False)
                for length in (3,55,107):
                    prefix=torch.randn(1,length,16);whole=prefix;mask=torch.ones(1,length,dtype=torch.long);past=None
                    with torch.inference_mode():
                        for step in range(6):
                            out=lm.model(inputs_embeds=prefix if step==0 else embed,attention_mask=mask,past_key_values=past,use_cache=True)
                            past=out.past_key_values
                            expected=ref(inputs_embeds=whole,attention_mask=mask,use_cache=False)
                            torch.testing.assert_close(out.last_hidden_state,expected.last_hidden_state[:,-out.last_hidden_state.shape[1]:],rtol=1e-4,atol=1e-4)
                            got=lm.lm_head(out.last_hidden_state[:,-1]);want=lm.lm_head(expected.last_hidden_state[:,-1])
                            torch.testing.assert_close(got,want,rtol=1e-4,atol=1e-4)
                            self.assertTrue(torch.equal(got.argmax(-1),want.argmax(-1)))
                            self.assertEqual(lm.model.last_layer_trace,m.contract.SCHEDULE)
                            self.assertEqual([past.get_seq_length(i) for i in range(spec[3])],[whole.shape[1]]*spec[3])
                            embed=torch.randn(1,2 if step==3 else 1,16);whole=torch.cat((whole,embed),1)
                            mask=torch.ones(1,whole.shape[1],dtype=torch.long)
                    a,b=(13,25) if spec[2]==32 else (10,25)
                    self.assertNotEqual(past.layers[a].keys.data_ptr(),past.layers[b].keys.data_ptr())
                    self.assertFalse(torch.equal(past.layers[a].keys,past.layers[b].keys))
                self.assertEqual(parameters,{n:id(p) for n,p in lm.named_parameters()})
                self.assertTrue(all(torch.equal(v,lm.state_dict()[n]) for n,v in state.items()))
                self.assertEqual([l.self_attn.layer_idx for l in lm.model.layers],list(range(spec[2])))

    def test_loopqwen_actual_module_context_entries_mixers_previous_final_and_cleanup(self):
        spec=SPECS[0];m,_,obj=bundle(spec,cached=True);decoder=obj.model.text_model.model.model
        entry=[];mixes=[];contexts=[];finals=[];hs=[]
        hs.append(decoder.adapters.workspace_entry.register_forward_pre_hook(lambda _m,v:entry.append(v)))
        for j,mix in enumerate(decoder.adapters.mixers):
            hs.append(mix.register_forward_pre_hook(lambda _m,v,j=j:mixes.append((j,v))))
        for i,layer in enumerate(decoder.layers):
            if i>=13:
                hs.append(layer.register_forward_pre_hook(lambda mm,v,i=i:contexts.append((i,mm.self_attn.q_proj._context))))
            if i==24:hs.append(layer.register_forward_hook(lambda _m,_v,o:finals.append(o.clone())))
        with torch.inference_mode():decoder(inputs_embeds=torch.randn(1,55,16),use_cache=True)
        for h in hs:h.remove()
        self.assertEqual([(v[2],v[3]) for v in entry],[(0,1),(1,0)])
        self.assertEqual(len(mixes),24)
        for k,(j,v) in enumerate(mixes):
            self.assertEqual(j,k%12);self.assertTrue(torch.equal(v[1],finals[k//12]))
            self.assertEqual(v[0].shape,(1,55,16))
        self.assertEqual(contexts,[(i,(False,None,None)) for i in range(13,25)]+
            [(i,(True,0,1)) for i in range(13,25)]+[(i,(True,1,0)) for i in range(13,25)]+
            [(i,(True,None,None)) for i in range(25,32)])
        target=decoder.layers[13].self_attn.q_proj
        with patch.object(target,'forward',side_effect=RuntimeError('context failure')):
            with torch.inference_mode(),self.assertRaises(RuntimeError):decoder(inputs_embeds=torch.randn(1,3,16),use_cache=True)
        self.assertTrue(all(mod._context==(False,None,None) for mod in decoder.modules() if hasattr(mod,'_context')))

    def test_cot_four_banks_gates_answer_tail_off_and_joint_answer_reference(self):
        spec=SPECS[1];m,_,obj=bundle(spec);decoder=obj.model.text_model.model.model
        x=torch.randn(1,55,16);mask=torch.ones(1,55,dtype=torch.long)
        with torch.inference_mode():
            original=decoder(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
            joint=decoder.forward_joint(x.repeat(4,1,1),mask.repeat(4,1),1)[3]
        torch.testing.assert_close(original,joint,rtol=1e-4,atol=1e-4)
        m.recurrent.enable(obj.model.text_model.model);obj.model.eval().requires_grad_(False)
        banks=[];steps=[];gate=[];norm=[];hs=[]
        for phase,bank in enumerate(decoder.loop_loras):
            hs.append(bank[0]['self_attn__q_proj'].register_forward_pre_hook(lambda _m,v,p=phase:banks.append(p)))
        for bank in decoder.step_loras:
            for lowrank in bank.values():hs.append(lowrank.register_forward_pre_hook(lambda *_:steps.append(1)))
        hs.append(decoder.shared_gate.register_forward_hook(lambda *_:gate.append(1)))
        hs.append(decoder.norm.register_forward_hook(lambda *_:norm.append(1)))
        with torch.inference_mode():out=decoder(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
        for h in hs:h.remove()
        torch.testing.assert_close(out,original,rtol=1e-4,atol=1e-4)
        self.assertEqual(banks,[0,1,2,3]);self.assertFalse(steps);self.assertEqual(len(gate),4);self.assertEqual(len(norm),1)
        with torch.no_grad():
            for p in decoder.step_loras.parameters():p.add_(.7)
        with torch.inference_mode():after=decoder(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
        torch.testing.assert_close(after,out,rtol=0,atol=0)
        for phase in range(4):
            bank=decoder.loop_loras[phase][0]['self_attn__q_proj'];before=bank.b.clone()
            with torch.no_grad():bank.b.add_(.2)
            with torch.inference_mode():changed=decoder(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state
            self.assertFalse(torch.equal(changed,out),phase)
            with torch.no_grad():bank.b.copy_(before)

    def test_public_generation_eos100_parity_and_exception_hook_cleanup_both_routes(self):
        import soundfile as sf
        for spec in SPECS:
            m,_,obj=bundle(spec,cached=True);lm=obj.model.text_model.model
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'audio.wav';sf.write(p,torch.sin(torch.arange(8000)/31).numpy(),8000,subtype='PCM_16')
                # Real head/open learned branches, then forced EOS and max100 boundary.
                real=m.runtime.generate(obj,[p],'What? a) one b) two',verify_cache=True)
                plain=m.runtime.generate(obj,[p],'What? a) one b) two',observers=False)
                for k in ('generated_token_ids','generated_text','prefix','prompt_token_ids'):self.assertEqual(real[k],plain[k])
                self.assertEqual(real['cache_reference']['status'],'PASS')
                for token in (0,3):
                    def fixed(x):
                        out=torch.zeros(*x.shape[:-1],32);out[...,token]=1;return out
                    with patch.object(lm.lm_head,'forward',side_effect=fixed):got=m.runtime.generate(obj,[p],'WHAT? a) one b) two')
                    self.assertEqual(got['generated_token_ids'],[0] if token==0 else [3]*100)
                    self.assertEqual(got['checked_forwards'],len(got['generated_token_ids']));self.assertEqual(got['audio_encoder_calls'],1)
                    self.assertEqual(got['prompt_normalized'],'what? a) one b) two answer: ');self.assertNotIn(0,got['prompt_token_ids'])
                with patch.object(lm,'forward',side_effect=RuntimeError('generation failure')):
                    with self.assertRaises(RuntimeError):m.runtime.generate(obj,[p],'question')
            self.assertNotIn('generate',lm.__dict__)
            self.assertTrue(all(not mod._forward_hooks and not mod._forward_pre_hooks for mod in obj.model.modules()))

    def test_complete_official_tokenizer_and_real_head_native_generation(self):
        from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle,tokenizer_files
        from samsone.inference.models import Samsone356M,Samsone134M
        import soundfile as sf
        for spec in SPECS:
            m=modules(spec)
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);tokens=folder/'tokens';tokenizer_files(tokens)
                native,bundle,_=tiny_bundle(tokens,layers=spec[2],wrap=False)
                obj=(Samsone356M if spec[2]==32 else Samsone134M).__new__(Samsone356M if spec[2]==32 else Samsone134M)
                obj.__dict__.update(vars(bundle));obj.device=torch.device('cpu');obj.dtype=torch.float32;obj.max_new_tokens=100
                obj.model.text_model.tokens_map={int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
                obj._original_to_pruned_token_id={v:k for k,v in obj.model.text_model.tokens_map.items()}
                features=obj.feature_extractor
                class Features(torch.nn.Module):
                    def forward(self,*args):return features(*args)
                obj.feature_extractor=Features();wrapped=m.training.TrainingModel(native);wrapped.eval()
                perturb(native.text_model.model.model,spec[2]==32);m.recurrent.enable(native.text_model.model);native.requires_grad_(False)
                obj._s2_eval_model=next(iter(m.registry.MODELS))
                p=folder/'wave.wav';sf.write(p,torch.ones(1600).numpy()*.3,16000,subtype='PCM_16')
                got=m.runtime.generate(obj,[p],'Which sound? a) rain b) wind',verify_cache=True)
                self.assertEqual(got['cache_reference']['status'],'PASS');self.assertTrue(all(i<34111 for i in got['generated_token_ids']))

    def test_production_meta_inventories_and_bad_cache_positions_rejection(self):
        from transformers import AutoConfig,LlamaForCausalLM
        for spec in SPECS:
            m=modules(spec)
            if spec[2]==32:
                cfg=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True)
            else:
                from transformers import LlamaConfig
                cfg=LlamaConfig(hidden_size=576,intermediate_size=1536,num_hidden_layers=30,num_attention_heads=9,num_key_value_heads=3,tie_word_embeddings=True)
            cfg.vocab_size=34111
            with torch.device('meta'):
                lm=LlamaForCausalLM(cfg).requires_grad_(False)
                if spec[2]==32:
                    from samsone356m_s2_l14_25x3_loopedqwen.adapters import AdapterConfig
                    decoder=m.train_recurrent.RecurrentDecoder(lm.model,AdapterConfig())
                else:decoder=m.train_recurrent.RecurrentDecoder(lm.model)
            if spec[2]==32:
                self.assertEqual(sum(p.numel() for n,p in decoder.named_parameters() if n.startswith('adapters.') or n.endswith(('.lora_a','.lora_b','.pass_delta','.rem_delta'))),7807488)
            else:
                self.assertEqual(sum(p.numel() for p in decoder.loop_loras.parameters()),4884480)
                self.assertEqual(sum(p.numel() for p in decoder.step_loras.parameters()),407040)
                self.assertEqual(sum(p.numel() for p in decoder.shared_gate.parameters()),664128)
            m,_,obj=bundle(spec,cached=True);dec=obj.model.text_model.model.model;x=torch.randn(1,3,16)
            with torch.inference_mode():
                with self.assertRaisesRegex(ValueError,'positions'):dec(inputs_embeds=x,use_cache=True,cache_position=torch.arange(1,4))
                out=dec(inputs_embeds=x,use_cache=True);out.past_key_values.layers[1].keys=out.past_key_values.layers[1].keys[:,:,:-1]
                with self.assertRaisesRegex(ValueError,'equal lengths'):dec(inputs_embeds=x[:,:1],past_key_values=out.past_key_values,use_cache=True)


class Restoration(unittest.TestCase):
    def test_real_schema4_serialization_strict_state_and_actual_geometry(self):
        for spec in SPECS:
            m,wrapped,obj=bundle(spec);saved=payload(spec,wrapped)
            saved.pop('optimizer');saved.pop('random_state_by_rank')
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'trained.ckpt';torch.save(saved,p);loaded=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
                audit=m.runtime.checkpoint_contract(loaded,obj._s2_eval_model)
                result=m.runtime.restore_state(obj.model,loaded,obj._s2_eval_model)
            self.assertEqual(audit['step'],spec[4]);self.assertFalse(audit['optimizer_restored']);self.assertFalse(audit['training_dataset_checked'])
            self.assertEqual(audit['training_code_recorded'],'historical_sha_not_a_gate');self.assertTrue(result['loaded_values_exact'])
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))
            if spec[2]==30:self.assertEqual(audit['geometry']['steps_per_epoch'],4456)

    def test_routes_schema4_cannot_crossload_and_recipe_config_lambda_geometry_rejected(self):
        for spec in SPECS:
            m,wrapped,obj=bundle(spec);saved=payload(spec,wrapped);key=obj._s2_eval_model
            variants=[{**saved,k:v} for k,v in (('route','other_schema4'),('schema_version',3),('total_step',1),('cursor',[0,1]),('precision','bfloat16'),('contract_sha256','bad'))]
            for field,value in (('physical_layers',1),('process_supervision_weight',.1),('training_data_format','wrong')):
                bad={**saved,'contract':copy.deepcopy(saved['contract'])};bad['contract']['recipe'][field]=value;bad['contract_sha256']=digest(bad['contract']);variants.append(bad)
            bad={**saved,'contract':copy.deepcopy(saved['contract'])};bad['contract']['geometry']['rows']=1;bad['contract_sha256']=digest(bad['contract']);variants.append(bad)
            if spec[2]==32:
                bad={**saved,'adapter_config':dict(saved['adapter_config'],max_passes=3)};variants.append(bad)
            for bad in variants:
                with self.assertRaises(ValueError):m.runtime.checkpoint_contract(bad,key)
            other=modules(SPECS[1] if spec[2]==32 else SPECS[0]);other_key=next(iter(other.registry.MODELS))
            with self.assertRaises(ValueError):other.runtime.checkpoint_contract(saved,other_key)
        # The exact retained N is read from the checkpoint; do not hard-code old N.
        spec=SPECS[1];m,wrapped,obj=bundle(spec);saved=payload(spec,wrapped)
        for rows in (570241,570368):
            saved['contract']['geometry']=m.contract.geometry(rows);saved['contract_sha256']=digest(saved['contract'])
            self.assertEqual(m.runtime.checkpoint_contract(saved,obj._s2_eval_model)['geometry']['rows'],rows)

    def test_state_gate_lora_slots_tail_inventory_and_frozen_corruption_rejected(self):
        for spec in SPECS:
            m,wrapped,obj=bundle(spec);saved=payload(spec,wrapped)
            key=next(n for n in saved['state_dict'] if '.lora_b' in n) if spec[2]==32 else next(n for n in saved['state_dict'] if '.step_loras.' in n)
            for kind in ('missing','shape','dtype','nan','extra','frozen','alias','digest'):
                bad={**saved,'state_dict':dict(saved['state_dict'])}
                if kind=='missing':bad['state_dict'].pop(key)
                elif kind=='shape':bad['state_dict'][key]=torch.ones(1)
                elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
                elif kind=='nan':bad['state_dict'][key]=torch.full_like(bad['state_dict'][key],float('nan'))
                elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.zeros(1)
                elif kind=='frozen':bad['state_dict']['audio_lm.sep_token']=bad['state_dict']['audio_lm.sep_token']+.1
                elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight']=bad['state_dict']['audio_lm.text_model.model.lm_head.weight']+.1
                else:bad['frozen_sha256']='bad'
                with self.assertRaises(ValueError):m.runtime.restore_state(obj.model,bad,obj._s2_eval_model)

    def test_construct_restores_before_cache_enabling_and_initialization_mismatch_rejected(self):
        for spec in SPECS:
            m,wrapped,obj=bundle(spec);saved=payload(spec,wrapped);saved.pop('optimizer');saved.pop('random_state_by_rank')
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'trained.ckpt';torch.save(saved,p)
                a=m.arguments.parse(['--benchmark','mmau','--checkpoint',str(p)])
                initial=native_tests.instance(layers=spec[2])
                with patch.object(m.runtime.native,'construct',return_value=(initial,{**original_tests.MODEL,'checkpoint_sha256':'initial_checkpoint'})):
                    loaded,audit=m.runtime.construct(a)
                self.assertEqual(audit['logical_layers'],spec[3]);self.assertEqual(type(loaded.model.text_model.model.model),m.recurrent.CachedDecoder)
                self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in loaded.model.state_dict().items()))
                self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in loaded.model.parameters()))
                saved['contract']['initialization']['sha256']='different';saved['contract_sha256']=digest(saved['contract']);torch.save(saved,p)
                with patch.object(m.runtime.native,'construct',return_value=(native_tests.instance(layers=spec[2]),{**original_tests.MODEL,'checkpoint_sha256':'initial_checkpoint'})):
                    with self.assertRaisesRegex(ValueError,'initialization differs'):m.runtime.construct(a)


class Pipeline(unittest.TestCase):
    def fixture(self,spec,folder,task):
        m=modules(spec);old,records=original_tests.FullEvaluation().fixtures(folder,task)
        a=m.arguments.parse(['--benchmark',task,'--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
            '--evaluation-script',str(old.evaluation_script),'--output-dir',str(folder/'new_out'),'--reference-root',str(folder/'reference'),
            *(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return m,a,records

    @contextlib.contextmanager
    def admitted(self,m,a,generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers();module,method=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        with patch.object(module,method,return_value={'status':'PASS','fixture':True}),\
             patch.object(m.benchmark.environment,'check',return_value=original_tests.ENV),\
             patch.object(m.runtime,'construct',return_value=(object(),dict(original_tests.MODEL))),\
             patch.object(m.runtime,'generate',side_effect=generate),contextlib.redirect_stdout(io.StringIO()),\
             patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}):yield

    def test_four_complete1000_official_scorers_empty_denominator_and_completed_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for spec in SPECS:
                for task in ('mmau','mmar'):
                    m,a,records=self.fixture(spec,Path(temp)/spec[0]/task,task);calls=[]
                    def gen(_m,_p,prompt,observers=True,verify_cache=False):
                        calls.append(prompt);out=original_tests.generation(prompt)
                        if verify_cache:out['cache_reference']={'status':'PASS'}
                        return out
                    with self.admitted(m,a,gen):parent_tests.reference_artifacts(a,a.reference_dir);report=m.benchmark.run(a)
                    self.assertEqual(report['status'],'PASS',report);self.assertEqual(len(calls),1001)
                    self.assertEqual(report['official_evaluation']['reported_rows'],1000);self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(report['empty_answers'],250)
                    rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                    self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                    if task=='mmar':self.assertIn('b)  c) blue',rows[0]['sample']['prompt'])
                    raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(m,a,lambda *args,**kw:self.fail('completed rows regenerated')):again=m.benchmark.run(a)
                    self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],1000)
                    self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_both_routes_13plus987_partial_tail_and_reference_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            for spec in SPECS:
                m,a,_=self.fixture(spec,Path(temp)/spec[0],'mmar');count=0
                def gen(_m,_p,prompt,observers=True,verify_cache=False):
                    nonlocal count
                    if observers:
                        count+=1
                        if count==14:raise RuntimeError('fixture interruption')
                    out=original_tests.generation(prompt)
                    if verify_cache:out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(m,a,gen):parent_tests.reference_artifacts(a,a.reference_dir);first=m.benchmark.run(a)
                self.assertEqual(first['rows_completed'],13,first)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                calls=[]
                def finish(_m,_p,prompt,**kw):calls.append(prompt);return original_tests.generation(prompt)
                with self.admitted(m,a,finish):last=m.benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(len(calls),987)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                catalog=json.loads((a.reference_dir/'input_catalog.json').read_text());catalog[0]['audio_source_sha256']='changed'
                common.write_json(a.reference_dir/'input_catalog.json',catalog)
                with self.admitted(m,a,finish):bad=m.benchmark.run(a)
                self.assertEqual(bad['failed_phase'],'compare_original_evaluation')


class Entries(unittest.TestCase):
    def test_real_hf_config_json_roundtrip_output_ownership_and_true_change_rejected(self):
        from transformers import LlamaConfig,WhisperConfig
        for spec in SPECS:
            m=modules(spec)
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);meta=folder/'metadata.json';meta.write_text('{}');scorer=folder/'scorer.py';scorer.write_text('')
                a=m.arguments.parse(['--benchmark','mmar','--metadata-json',str(meta),'--evaluation-script',str(scorer)])
                model={**original_tests.MODEL,'text_config':LlamaConfig().to_dict(),'whisper_config':WhisperConfig().to_dict(),
                       'execution':{'schedule':m.contract.SCHEDULE}}
                self.assertIn(0,model['text_config']['id2label'])
                binding=m.benchmark.identity(a,model,[], 'model_output',original_tests.ENV)
                self.assertEqual(binding,json.loads(json.dumps(binding)))
                out=folder/'owned'
                with storage.output_lock(out):
                    storage.claim_output(out,binding);storage.claim_output(out,binding)
                    changed=copy.deepcopy(binding);changed['checkpoint_sha256']='different'
                    with self.assertRaises(ValueError):storage.claim_output(out,changed)

    def test_four_exact_checkpoint_registrations_resources_and_protocol_roundtrip(self):
        all_outputs=[]
        for spec in SPECS:
            m=modules(spec);jobs=m.submit.planned(m.submit.parse_args(['all','--check-args']))
            self.assertEqual(len(jobs),2);self.assertEqual([j.benchmark for j in jobs],['mmau','mmar'])
            expected=importlib.import_module('samsone356m_eval.arguments' if spec[2]==32 else 'samsone_eval.arguments').protocol()
            self.assertEqual(m.arguments.protocol(),expected)
            for j in jobs:
                self.assertEqual(j.checkpoint,m.registry.checkpoint(j.model).absolute());self.assertEqual(j.checkpoint.name,f'model--step-{spec[4]}.ckpt')
                cmd=m.submit.command(j,'fixture');self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
                parsed=m.arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(parsed.checkpoint,j.checkpoint);self.assertEqual(parsed.output_dir,j.output_dir)
                all_outputs.append(str(j.output_dir))
            for argv in (['all','--output-dir','/bad'],['all','--dtype','bfloat16'],['all','--preflight-only','--check-args']):
                with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):m.submit.parse_args(argv)
        self.assertEqual(len(set(all_outputs)),4)

    def test_cpu_once_per_route_failure_zero_vc_and_two_independent_jobs(self):
        for spec in SPECS:
            m=modules(spec)
            for scenario in ('pass','cpu_fail','vc_fail','cpu_only'):
                with tempfile.TemporaryDirectory() as temp:
                    calls=[]
                    def vc(*args,**kw):
                        calls.append(args);return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                    with patch.object(m.submit.preflight,'check',return_value={'status':'FAILED' if scenario=='cpu_fail' else 'READY_FOR_GPU'}) as pre,\
                         patch.object(m.submit.data,'prepare',return_value=([],{},[])),patch.object(m.submit.scoring,'prediction_key',return_value='model_output'),\
                         patch.object(m.comparison,'check',return_value={'status':'PASS'}),patch.object(m.submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                        status=m.submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                    self.assertEqual(pre.call_count,1);self.assertEqual(len(calls),0 if scenario in ('cpu_only','cpu_fail') else 2)
                    self.assertEqual(status,0 if scenario in ('cpu_only','pass') else 1)

    def test_parents_preserved_and_fresh_actual_bash_preview_no_torch_or_assets(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        for spec in SPECS:
            m=modules(spec)
            for name,sha in json.loads((m.registry.PACKAGE/'parent_sources.json').read_text()).items():
                self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha,name)
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
                (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                    f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
                env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
                child=subprocess.run([str(bash),str(common.ROOT/f'run_{spec[0]}_3090.sh'),'all','--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
                self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),2)
            script="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name=='torch' or name.startswith('torch.'):raise RuntimeError('preview imported Torch')
sys.meta_path.insert(0,Block())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_preview_assets']
runpy.run_module('%s.submit',run_name='__main__')
"""%spec[0]
            child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),2)


if __name__=='__main__':unittest.main()
