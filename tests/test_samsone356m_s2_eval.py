"""Real Whisper4/native32/56-slot numerics; remote assets and vc are fixtures."""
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
common.offline(); common.vendor()
from samsone356m_s2_eval import arguments, registry, runtime, recurrent, benchmark, submit, comparison
from samsone_eval import storage
from samsone356m_eval import arguments as native_arguments
import test_samsone356m_eval as native_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
from samsone356m_frozen_adapter_fixture import tiny_bundle, tokenizer_files

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = 'l14_25x3_frozen_adapter'


def open_branches(decoder):
    with torch.no_grad():
        for name, p in decoder.named_parameters():
            if '.g_' in name or name.endswith('.gate'): p.fill_(.25)
            elif name.endswith('.lora_b.weight'): p.normal_(0, .015)
        decoder.adapters.audio_input.weight.add_(torch.randn_like(decoder.adapters.audio_input.weight)*.02)
        decoder.adapters.audio_loop.weight.add_(torch.randn_like(decoder.adapters.audio_loop.weight)*.02)


def adapter_instance(folder, attention='sdpa'):
    token_dir = folder/'tokens'
    if not token_dir.exists(): tokenizer_files(token_dir)
    wrapped, bundle, audit = tiny_bundle(token_dir, attention=attention)
    from samsone.inference.models import Samsone356M
    obj = Samsone356M.__new__(Samsone356M)
    obj.__dict__.update(vars(bundle)); obj.device=torch.device('cpu'); obj.dtype=torch.float32; obj.max_new_tokens=100
    obj.model.text_model.tokens_map = {int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    obj._original_to_pruned_token_id = {v:k for k,v in obj.model.text_model.tokens_map.items()}
    feature = obj.feature_extractor
    class Features(torch.nn.Module):
        def forward(self, *values): return feature(*values)
    obj.feature_extractor = Features()
    wrapped.eval(); open_branches(obj.model.text_model.model.model)
    obj._s2_eval_model = ADAPTER
    return wrapped, obj, audit


def actual_payload(wrapped, model, init_sha='initial356'):
    package = registry.MODELS[model]['package']
    c = importlib.import_module(package+'.contract')
    cp = importlib.import_module(package+'.checkpoint')
    pre = importlib.import_module(package+'.preflight')
    m = importlib.import_module(package+'.model')
    contract = dict(recipe=copy.deepcopy(c.RECIPE), geometry=c.geometry(272824),
                    code='historical_training_code', dataset_seal='recorded_only_no_scan',
                    initialization={'sha256':init_sha})
    optimizer = pre.build_optimizer(wrapped, contract['geometry'])
    return cp.payload(wrapped, optimizer, contract, registry.STEP, [], m.frozen_digest(wrapped))


class AdapterNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_open_learned_branches_prefill_six_increments_and_chunk_vs_original_training(self):
        for backend in ('eager', 'sdpa'):
            with tempfile.TemporaryDirectory() as temp:
                _, obj, _ = adapter_instance(Path(temp), backend); lm=obj.model.text_model.model
                reference=copy.deepcopy(lm.model).eval(); reference.config=copy.deepcopy(reference.config); reference.config.use_cache=False
                parameter_ids={n:id(p) for n,p in lm.named_parameters()}
                recurrent.enable(lm); obj.model.eval().requires_grad_(False)
                self.assertEqual(parameter_ids,{n:id(p) for n,p in lm.named_parameters()})
                for length in (53, 69, 107):
                    prefix=torch.randn(1,length,16); memory=torch.randn(1,4,5,8)
                    whole=prefix; mask=torch.ones(1,length,dtype=torch.long); past=None
                    with torch.inference_mode():
                        for step in range(6):
                            out=lm.model(inputs_embeds=prefix if step==0 else embed, attention_mask=mask,
                                past_key_values=past,use_cache=True,whisper_memory=memory)
                            past=out.past_key_values
                            expected=reference(inputs_embeds=whole,attention_mask=mask,use_cache=False,whisper_memory=memory)
                            # All newly evaluated positions, not just chosen token or head.
                            torch.testing.assert_close(out.last_hidden_state,expected.last_hidden_state[:,-out.last_hidden_state.shape[1]:],rtol=1e-4,atol=1e-4)
                            got=lm.lm_head(out.last_hidden_state[:,-1]); want=lm.lm_head(expected.last_hidden_state[:,-1])
                            torch.testing.assert_close(got,want,rtol=1e-4,atol=1e-4)
                            self.assertTrue(torch.equal(got.argmax(-1),want.argmax(-1)))
                            self.assertEqual([past.get_seq_length(i) for i in range(56)],[whole.shape[1]]*56)
                            self.assertEqual(lm.model.last_audio_trace,(1,2,3) if step==0 else ())
                            self.assertEqual(lm.model.last_layer_trace,registry.MODELS[ADAPTER]['schedule'])
                            self.assertEqual(lm.model.last_entry_trace,(2,3)); self.assertEqual(len(lm.model.last_mixer_trace),24)
                            # Also exercise an incremental multi-token chunk.
                            embed=torch.randn(1,2 if step==3 else 1,16)
                            whole=torch.cat((whole,embed),1);mask=torch.ones(1,whole.shape[1],dtype=torch.long)
                    self.assertNotEqual(past.layers[13].keys.data_ptr(),past.layers[25].keys.data_ptr())
                    self.assertFalse(torch.equal(past.layers[13].keys,past.layers[25].keys))
                self.assertEqual([l.self_attn.layer_idx for l in lm.model.layers],list(range(32)))
                self.assertFalse(hasattr(lm.model,'_eval_memory_kv'))

    def test_real_whisper_public_api_eos100_memory_raw_before_ln_and_cleanup(self):
        import soundfile as sf
        for token in (0, 3):
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp); _,obj,_=adapter_instance(folder);lm=obj.model.text_model.model
                recurrent.enable(lm); obj.model.eval().requires_grad_(False)
                p=folder/'actual.wav';sf.write(p,torch.sin(torch.arange(1600)/17).numpy(),8000,subtype='PCM_16')
                raw=[];last_norm=[]
                h= obj.model.audio_encoder.encoder.encoder.layers[-1].register_forward_hook(lambda _m,_v,o:raw.append(o[0].detach().clone()))
                n= obj.model.audio_encoder.encoder.encoder.layer_norm.register_forward_hook(lambda _m,_v,o:last_norm.append(o.detach().clone()))
                def fixed(x):
                    out=torch.zeros(*x.shape[:-1],34111);out[...,token]=1;return out
                with patch.object(lm.lm_head,'forward',side_effect=fixed):
                    got=runtime.generate(obj,[p],'WHAT? a) one b) two',verify_cache=True)
                    other=runtime.generate(obj,[p],'WHAT? a) one b) two',observers=False)
                h.remove();n.remove()
                self.assertEqual(got['generated_token_ids'],[token] if token==0 else [token]*100)
                for k in ('prefix','prompt_token_ids','generated_token_ids','generated_text','whisper_memory'):
                    self.assertEqual(got[k],other[k])
                self.assertEqual(got['whisper_raw_blocks'][-1],runtime.tensor_fingerprint(raw[0]))
                self.assertNotEqual(runtime.tensor_fingerprint(raw[0]),runtime.tensor_fingerprint(last_norm[0]))
                self.assertEqual(got['checked_forwards'],1 if token==0 else 100)
                self.assertEqual(got['audio_encoder_calls'],1);self.assertEqual(got['cache_reference']['status'],'PASS')
                self.assertEqual(got['prompt_normalized'],'what? a) one b) two answer: ')
                self.assertNotIn(0,got['prompt_token_ids'])
                self.assertFalse(hasattr(lm.model,'_eval_memory_kv'))
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
                # A failed generation also releases every hook and context.
                with patch.object(lm,'forward',side_effect=RuntimeError('explicit generation failure')):
                    with self.assertRaises(RuntimeError):runtime.generate(obj,[p],'question')
                self.assertFalse(hasattr(lm.model,'_eval_memory_kv'))
                self.assertNotIn('generate',lm.__dict__)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
                # New source audio creates new memory (no cross-sample reuse).
                sf.write(p,torch.ones(1600).numpy()*.7,8000,subtype='PCM_16')
                with patch.object(lm.lm_head,'forward',side_effect=fixed):fresh=runtime.generate(obj,[p],'question')
                self.assertNotEqual(got['whisper_memory'],fresh['whisper_memory'])

    def test_public_generation_real_fp32_head_and_learned_branches_cache_reference(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);_,obj,_=adapter_instance(folder)
            recurrent.enable(obj.model.text_model.model);obj.model.eval().requires_grad_(False)
            p=folder/'real.wav';sf.write(p,torch.sin(torch.arange(1600)/13).numpy(),16000,subtype='PCM_16')
            observed=runtime.generate(obj,[p],'Which sound? a) rain b) wind',verify_cache=True)
            plain=runtime.generate(obj,[p],'Which sound? a) rain b) wind',observers=False)
            for key in ('generated_token_ids','generated_text','prompt_token_ids','prefix','whisper_memory'):
                self.assertEqual(observed[key],plain[key])
            self.assertEqual(observed['cache_reference']['status'],'PASS')
            self.assertEqual(observed['checked_forwards'],len(observed['generated_token_ids']))
            self.assertLessEqual(observed['cache_reference']['max_abs_logit_error'],1e-4)

    def test_missing_memory_bad_prefill_positions_and_stale_cache_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            _,obj,_=adapter_instance(Path(temp));lm=obj.model.text_model.model
            recurrent.enable(lm);obj.model.eval().requires_grad_(False);x=torch.randn(1,53,16);mem=torch.randn(1,4,5,8)
            with torch.inference_mode():
                with self.assertRaisesRegex(ValueError,'memory'):lm.model(inputs_embeds=x,use_cache=True)
                with self.assertRaisesRegex(ValueError,'prefill'):lm.model(inputs_embeds=x[:,:1],use_cache=True,whisper_memory=mem)
                with self.assertRaisesRegex(ValueError,'positions'):lm.model(inputs_embeds=x,use_cache=True,whisper_memory=mem,cache_position=torch.arange(1,54))
                out=lm.model(inputs_embeds=x,use_cache=True,whisper_memory=mem)
                out.past_key_values.layers[1].keys=out.past_key_values.layers[1].keys[:,:,:-1]
                with self.assertRaisesRegex(ValueError,'equal lengths'):lm.model(inputs_embeds=x[:,:1],past_key_values=out.past_key_values,use_cache=True,whisper_memory=mem)

    def test_production960_meta_adapter_inventory_and_physical_gqa(self):
        from transformers import AutoConfig,LlamaForCausalLM
        from samsone356m_s2_l14_25x3_frozen_adapter.adapters import expected_parameters
        from samsone356m_s2_l14_25x3_frozen_adapter.recurrent import install
        config=AutoConfig.from_pretrained(native_arguments.PACKAGE/'assets/smollm2-360m',local_files_only=True)
        config.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(config).requires_grad_(False)
            decoder=install(lm)
        expected=expected_parameters()
        self.assertEqual(sum(expected.values()),11561477)
        self.assertEqual(sum(p.numel() for n,p in decoder.named_parameters() if n.startswith('adapters.') or '.lora_' in n),11561477)
        self.assertEqual(expected['lora'],3256320)
        self.assertEqual(decoder.layers[13].self_attn.k_proj.out_features,320)
        self.assertEqual(decoder.adapters.entry.g_audio.shape,(2,960))
        self.assertEqual(decoder.adapters.audio_input.weight.shape,(960,960))


class Restoration(unittest.TestCase):
    def fixtures(self,folder,model):
        if model==ADAPTER:
            wrapped,obj,_=adapter_instance(folder)
        else:
            from samsone356m_s2_full_finetune.model import TrainingModel
            obj=native_tests.instance();wrapped=TrainingModel(obj.model)
        saved=actual_payload(wrapped,model)
        return wrapped,obj,saved

    def test_real_schema1_schema3_serialization_strict_restore_trained_values_and_contract(self):
        for model in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);wrapped,obj,saved=self.fixtures(folder,model)
                # Modify trainable weights in payload while original frozen values remain fixed.
                trainable=importlib.import_module(registry.MODELS[model]['package']+'.model').trainable_name
                saved['state_dict']={n:v.clone()+(0.03 if trainable(n) else 0) for n,v in saved['state_dict'].items()}
                path=folder/'checkpoint.ckpt';torch.save(saved,path)
                loaded=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
                audit=runtime.checkpoint_contract(loaded,model);self.assertFalse(audit['optimizer_restored'])
                result=runtime.restore_state(obj.model,loaded,model)
                self.assertTrue(result['loaded_values_exact'])
                self.assertTrue(all(torch.equal(v,loaded['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))
                self.assertIs(obj.model.text_model.embedding_layer.weight,obj.model.text_model.model.lm_head.weight)
                # Historical source identity is provenance, not a source-code gate.
                self.assertEqual(audit['training_code_recorded'],'historical_training_code')

    def test_wrong_route_schema_schedule_recipe_contract_and_cursor_rejected(self):
        from mizar_s3_data_prepare.io_utils import digest
        for model in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                _,_,saved=self.fixtures(Path(temp),model)
                variants=[]
                for key,value in (('route','wrong'),('schema_version',2),('total_step',12788),('cursor',[2,0]),('precision','bfloat16'),('contract_sha256','wrong')):
                    variants.append({**saved,key:value})
                for key,value in (('physical_layers',30),('training_data_format','merged'),('projector_dropout',.2)):
                    bad={**saved,'contract':copy.deepcopy(saved['contract'])};bad['contract']['recipe'][key]=value
                    bad['contract_sha256']=digest(bad['contract']);variants.append(bad)
                if model==ADAPTER:
                    bad={**saved,'contract':copy.deepcopy(saved['contract'])};bad['contract']['recipe']['recurrence']['passes']=2
                    bad['contract_sha256']=digest(bad['contract']);variants.append(bad)
                for bad in variants:
                    with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,model)

    def test_missing_extra_dtype_shape_nan_alias_frozen_lora_and_digest_rejected(self):
        for model in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                _,obj,saved=self.fixtures(Path(temp),model)
                frozen='audio_lm.sep_token'
                learned=next(n for n in saved['state_dict'] if '.lora_b.' in n) if model==ADAPTER else 'audio_lm.projector.projector.0.weight'
                for kind in ('missing','extra','shape','dtype','nan','alias','frozen','digest'):
                    bad={**saved,'state_dict':dict(saved['state_dict'])}
                    key=learned if model==ADAPTER else frozen
                    if kind=='missing':bad['state_dict'].pop(key)
                    elif kind=='extra':bad['state_dict']['audio_lm.extra']=torch.zeros(1)
                    elif kind=='shape':bad['state_dict'][key]=torch.ones(1)
                    elif kind=='dtype':bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
                    elif kind=='nan':bad['state_dict'][key]=torch.full_like(bad['state_dict'][key],float('nan'))
                    elif kind=='alias':bad['state_dict']['audio_lm.text_model.model.lm_head.weight']=bad['state_dict']['audio_lm.text_model.model.lm_head.weight']+.1
                    elif kind=='frozen':bad['state_dict'][frozen]=bad['state_dict'][frozen]+.1
                    else:bad['frozen_sha256']='wrong'
                    with self.assertRaises(ValueError,msg=f'{model}:{kind}'):runtime.restore_state(obj.model,bad,model)

    def test_construct_restores_model_only_without_training_state_or_dataset(self):
        # Exercise production construct with a real schema1 payload; only native
        # initial model admission is a fixture (no production weights locally).
        from samsone356m_s2_full_finetune.model import TrainingModel
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);base=native_tests.instance();trained=copy.deepcopy(base)
            wrapped=TrainingModel(trained.model);saved=actual_payload(wrapped,'full')
            with torch.no_grad():trained.model.projector.requires_grad_(True)
            key=next(n for n in saved['state_dict'] if n.startswith('audio_lm.projector.'))
            saved['state_dict'][key]=saved['state_dict'][key]+.5
            saved.pop('optimizer');saved.pop('random_state_by_rank')
            path=folder/'trained.ckpt';torch.save(saved,path)
            a=arguments.parse(['--model','full','--benchmark','mmau','--checkpoint',str(path)])
            audit={**original_tests.MODEL,'checkpoint_sha256':'initial356'}
            with patch.object(runtime.native,'construct',return_value=(base,audit)):
                obj,result=runtime.construct(a)
            self.assertFalse(result['s2_restore']['optimizer_restored']);self.assertEqual(result['logical_layers'],32)
            self.assertTrue(obj.model.text_model.model.config.use_cache)
            self.assertTrue(all(not p.requires_grad and p.dtype==torch.float32 for p in obj.model.parameters()))
            self.assertTrue(torch.equal(obj.model.state_dict()[key.removeprefix('audio_lm.')],saved['state_dict'][key]))

    def test_adapter_construct_installs_exact_modules_restores_then_enables_cache_and_rejects_initialization(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        from samsone356m_s2_l14_25x3_frozen_adapter import recurrent as training
        from samsone356m_s2_l14_25x3_frozen_adapter.adapters import LORA_TARGETS
        from mizar_s3_data_prepare.io_utils import digest
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);wrapped,obj,_=adapter_instance(folder);saved=actual_payload(wrapped,ADAPTER)
            # Recover the original native modules for the initialization fixture.
            initial=copy.deepcopy(obj);decoder=initial.model.text_model.model.model
            cfg=decoder.adapter_config
            for layer in decoder.layers[13:25]:
                for parent,name in LORA_TARGETS:
                    target=getattr(layer,parent);setattr(target,name,getattr(target,name).base)
            del decoder.adapters
            decoder.__class__=LlamaModel;decoder.config.use_cache=True
            saved.pop('optimizer');saved.pop('random_state_by_rank')
            path=folder/'trained.ckpt';torch.save(saved,path)
            a=arguments.parse(['--model',ADAPTER,'--benchmark','mmar','--checkpoint',str(path)])
            original_install=training.install
            def install(lm):return original_install(lm,cfg)
            with patch.object(runtime.native,'construct',return_value=(initial,{**original_tests.MODEL,'checkpoint_sha256':'initial356'})),\
                 patch.object(training,'install',side_effect=install):loaded,audit=runtime.construct(a)
            self.assertEqual(audit['logical_layers'],56);self.assertEqual(type(loaded.model.text_model.model.model),recurrent.CachedDecoder)
            self.assertTrue(audit['s2_restore']['trained_adapters_and_lora_loaded'])
            self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in loaded.model.state_dict().items()))
            saved['contract']['initialization']['sha256']='different';saved['contract_sha256']=digest(saved['contract']);torch.save(saved,path)
            # The initialization gate is checked before any learned-state load.
            clean=copy.deepcopy(initial);clean.model.text_model.model.model.__class__=LlamaModel
            # Return a fresh native instance made by unwrapping the loaded model.
            dd=clean.model.text_model.model.model
            for layer in dd.layers[13:25]:
                for parent,name in LORA_TARGETS:
                    target=getattr(layer,parent);setattr(target,name,getattr(target,name).base)
            del dd.adapters
            with patch.object(runtime.native,'construct',return_value=(clean,{**original_tests.MODEL,'checkpoint_sha256':'initial356'})),\
                 patch.object(training,'install',side_effect=install):
                with self.assertRaisesRegex(ValueError,'initialization differs'):runtime.construct(a)


class Pipeline(unittest.TestCase):
    def fixture(self,folder,model,task):
        old,records=original_tests.FullEvaluation().fixtures(folder,task)
        a=arguments.parse(['--model',model,'--benchmark',task,'--metadata-json',str(old.metadata_json),
            '--audio-root',str(old.audio_root),'--evaluation-script',str(old.evaluation_script),
            '--output-dir',str(folder/'new_out'),'--reference-root',str(folder/'reference'),
            *(['--parquet',str(old.parquet)] if task=='mmau' else [])])
        return a,records

    @contextlib.contextmanager
    def admitted(self,a,generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers();module,method=(mmau,'audit_mmau_v051525') if a.benchmark=='mmau' else (mmar,'audit_mmar_artifacts')
        with patch.object(module,method,return_value={'status':'PASS','fixture':True}),\
             patch.object(benchmark.environment,'check',return_value=original_tests.ENV),\
             patch.object(benchmark.runtime,'construct',return_value=(object(),dict(original_tests.MODEL))),\
             patch.object(benchmark.runtime,'generate',side_effect=generate),\
             contextlib.redirect_stdout(io.StringIO()),patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}):yield

    def test_four_full1000_real_official_scorers_empty_denominator_and_no_repeat_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            for model in registry.MODELS:
                for task in ('mmau','mmar'):
                    a,records=self.fixture(Path(temp)/model/task,model,task);calls=[]
                    def generate(_m,_p,prompt,observers=True,verify_cache=False):
                        calls.append(prompt);out=original_tests.generation(prompt);out['whisper_memory']='explicit_fixture_memory'
                        if verify_cache:out['cache_reference']={'status':'PASS'}
                        return out
                    with self.admitted(a,generate):
                        parent_tests.reference_artifacts(a,a.reference_dir);result=benchmark.run(a)
                    self.assertEqual(result['status'],'PASS',result);self.assertEqual(len(calls),1001)
                    self.assertEqual(result['official_evaluation']['reported_rows'],1000)
                    self.assertEqual(result['official_evaluation']['total_accuracy_percent'],25.)
                    self.assertEqual(result['empty_answers'],250)
                    raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(a,lambda *x,**kw:self.fail('completed rows regenerated')):again=benchmark.run(a)
                    self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],1000)
                    self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())

    def test_resume13_then987_partial_backup_and_both_reference_models(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                a,_=self.fixture(Path(temp)/task,ADAPTER,task);count=0
                def generate(_m,_p,prompt,observers=True,verify_cache=False):
                    nonlocal count
                    if observers:
                        count+=1
                        if count==14:raise RuntimeError('fixture interruption')
                    out=original_tests.generation(prompt);out['whisper_memory']='explicit_fixture_memory'
                    if verify_cache:out['cache_reference']={'status':'PASS'}
                    return out
                with self.admitted(a,generate):
                    parent_tests.reference_artifacts(a,a.reference_dir)
                    config=a.reference_dir/'run_config.json';c=json.loads(config.read_text());c['protocol']=native_arguments.protocol()
                    common.write_json(config,c);first=benchmark.run(a)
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


class Entries(unittest.TestCase):
    def test_parent_sources_preserved_and_fresh_preview_without_torch_or_assets(self):
        import hashlib
        guard=json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8-sig'))
        for name,sha in guard.items():
            path=ROOT/name;raw=path.read_bytes()
            if path.suffix!='.json':raw=raw.replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(raw).hexdigest(),sha,name)
        script="""import importlib.abc,runpy,sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='torch' or fullname.startswith('torch.'):
            raise RuntimeError('preview attempted to import Torch')
sys.meta_path.insert(0,BlockTorch())
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets_for_preview']
runpy.run_module('samsone356m_s2_eval.submit',run_name='__main__')
"""
        child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},
                             capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr)
        self.assertEqual(len(child.stdout.splitlines()),4)

    def test_exact_four_registrations_fp32_protocol_one3090_and_command_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),4);self.assertEqual(len({str(j.output_dir) for j in jobs}),4)
        self.assertEqual(arguments.protocol(),native_arguments.protocol())
        for job in jobs:
            self.assertEqual(job.checkpoint,registry.checkpoint(job.model).absolute())
            self.assertEqual(job.checkpoint.name,'model--step-12789.ckpt')
            self.assertEqual(Path(job.text_model_dir),native_arguments.PACKAGE/'assets/smollm2-360m')
            self.assertEqual(job.initial_checkpoint.name,'samsone_356m_model_bf16.ckpt')
            cmd=submit.command(job,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
            parsed=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(parsed.model,job.model);self.assertEqual(parsed.output_dir,job.output_dir)
        for argv in (['all','--checkpoint','/bad'],['all','--output-dir','/bad'],['all','--dtype','bfloat16'],['all','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(argv)

    def test_per_model_cpu_once_four_vc_partial_model_failure_and_preflight_only(self):
        for scenario in ('pass','one_model_fail','vc_fail','cpu_only'):
            with tempfile.TemporaryDirectory() as temp:
                calls=[]
                def cpu(a):return {'status':'FAILED' if scenario=='one_model_fail' and a.model==ADAPTER else 'READY_FOR_GPU'}
                def vc(*args,**kw):
                    calls.append(args);return types.SimpleNamespace(returncode=1 if scenario=='vc_fail' and len(calls)==1 else 0,stdout='fixture',stderr='')
                with patch.object(submit.preflight,'check',side_effect=cpu) as pre,\
                     patch.object(submit.data,'prepare',return_value=([],{},[])),\
                     patch.object(submit.scoring,'prediction_key',return_value='model_output'),\
                     patch.object(submit.comparison,'check',return_value={'status':'PASS'}),\
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(pre.call_count,2)
                self.assertEqual(len(calls),0 if scenario=='cpu_only' else 2 if scenario=='one_model_fail' else 4)
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)

    def test_bash_preview_offline_no_model_load_and_paths_with_spaces(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            r=subprocess.run([str(bash),str(common.ROOT/'run_samsone356m_s2_eval_3090.sh'),'all','--check-args',
                '--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);rows=[json.loads(line) for line in r.stdout.splitlines()]
            self.assertEqual(len(rows),4);self.assertTrue(all('space root' in r['binding']['output_dir'] for r in rows))


if __name__=='__main__':unittest.main()
