"""Real small-model/native-input controls and explicitly simulated full evaluations."""
import contextlib
import copy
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
import numpy as np
import soundfile as sf
import torch

from eureka_audio import common, assets, audio, data, runtime
from eureka_audio.model import EurekaAudioConfig, EurekaSDPA, attention_audit
from eureka_audio.inputs import NativeInputs
from eureka_eval import benchmark, storage
from eureka_eval import prompt as eval_prompt, comparison
from eureka_stage1 import submit
from eureka_audio.cache_diagnostics import CacheReferenceError, metrics, POLICY, assess

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path('C:/Xlance/assets/Eureka')

def tiny_config():
    return EurekaAudioConfig(vocab_size=common.VOCAB, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
        max_position_embeddings=4096,
        llm_config=dict(model_type='qwen3', hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
            vocab_size=common.VOCAB, max_position_embeddings=4096, tie_word_embeddings=True),
        audio_encoder_config=dict(d_model=8, encoder_layers=2, decoder_layers=2,
            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16,
            decoder_ffn_dim=16, num_mel_bins=128, max_source_positions=1500,
            dropout=0.0, attention_dropout=0.0),
        audio_config={'nano_expert':dict(input_dim=32, expert_dim=8, num_experts=4,
                         num_shared_experts=2, k=1, proj_hidden=24)})

def processor():
    # Local CPU runtime has no torchvision. Use the real Omni template method,
    # full tokenizer/template and real Whisper feature extractor; image/video
    # components alone are absent. Production loads the complete processor.
    from transformers import AutoTokenizer, Qwen3OmniMoeProcessor, WhisperFeatureExtractor
    proc = Qwen3OmniMoeProcessor.__new__(Qwen3OmniMoeProcessor)
    proc.tokenizer = AutoTokenizer.from_pretrained(REFERENCE, local_files_only=True, use_fast=True)
    assets.validate_tokenizer(proc.tokenizer)
    proc.chat_template = json.loads((REFERENCE/'chat_template.json').read_text())['chat_template']
    proc.image_processor = None; proc.video_processor = None
    proc.feature_extractor = WhisperFeatureExtractor.from_pretrained(REFERENCE, local_files_only=True)
    proc.audio_tokenizer = None
    return proc

def fake_generation(prompt, limit=100, **_):
    index = int(prompt.split('question ')[1].split('?')[0]) if 'question ' in prompt else 0
    text = ('a) red', '', 'red blue', 'b) blue')[index % 4]
    return dict(generated_text=text, generated_token_ids=[32, common.EOS],
        decoded_token_ids=[32, common.EOS], filtered_token_count=0, max_new_tokens=limit,
        stop_reason='eos_token', audio_encoder_calls=1, cache_lengths=[3, 4],
        input=dict(prompt_token_ids=[151669, 151675, 151670], token_type_ids=[0, 3, 0],
                   audio_positions=[1], audio_tokens=1),
        cache_reference={'status':'PASS', 'validation_policy':POLICY, 'fixture':True}, _first_logits=torch.zeros(1, 2))

class NativeControls(unittest.TestCase):
    def test_bf16_diagnostic_exception_is_not_classified_as_numeric_success(self):
        from eureka_audio import cache_diagnostics as diagnostic
        model=EurekaSDPA(tiny_config()).to(dtype=torch.bfloat16).eval()
        with torch.inference_mode():
            prefix=model.backbone.model.embed_tokens(torch.tensor([[10,20,30,40]])).clone()
        original=diagnostic.run_reference
        def unavailable(backbone,prefix,**kwargs):
            if prefix.dtype==torch.bfloat16:raise RuntimeError('explicit BF16 math diagnostic failure')
            return original(backbone,prefix,**kwargs)
        with patch.object(diagnostic,'run_reference',side_effect=unavailable):
            report=diagnostic.diagnose(model,prefix,dict(continuation_token_ids=[10,20]))
        self.assertEqual(report['bf16_math']['status'],'ERROR')
        self.assertEqual(report['fp32_math']['status'],'PASS',report)
        self.assertEqual(report['diagnosis'],'FP32_REFERENCE_PASSES_BF16_DIAGNOSTIC_UNRESOLVED')
        self.assertTrue(report['original_parameter_and_buffer_objects_restored'])

    def test_bf16_drift_requires_fp32_reference_and_retains_original_numerical_failure(self):
        torch.manual_seed(1234)
        model=EurekaSDPA(tiny_config()).to(dtype=torch.bfloat16).eval()
        with torch.inference_mode():
            prefix=model.backbone.model.embed_tokens(torch.tensor([[10,20,30,40]])).clone()
            first=model.backbone(inputs_embeds=prefix,use_cache=False).logits[:,-1].float()
        state={n:p.detach().clone() for n,p in model.backbone.state_dict().items()}
        objects={n:p for n,p in model.backbone.named_parameters()}
        original=model.backbone.forward
        def altered(*args,**kwargs):
            incremental=kwargs.get('past_key_values') is not None
            out=original(*args,**kwargs)
            # Explicit numerical fixture: an additive shift preserves rankings
            # and softmax. Only independent FP32/cache controls can approve it.
            if incremental and next(model.backbone.parameters()).dtype==torch.bfloat16:
                out.logits=out.logits.float()+.375
            return out
        with patch.object(model.backbone,'forward',side_effect=altered):
            report=runtime.cache_reference(model,prefix,first,'cpu')
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['strict_bf16_status'],'FAILED')
        self.assertEqual(report['validation_route'],'STRICT_FP32_WITH_NATIVE_BF16_TOP1')
        self.assertTrue(report['numerical_drift_recorded'])
        self.assertFalse(report['bf16_logits_equivalent_within_original_tolerance'])
        self.assertEqual(len(report['checks']),3)
        self.assertTrue(report['checks'][1]['argmax_equal'])
        self.assertFalse(report['checks'][1]['allclose'])
        self.assertGreater(report['checks'][1]['violation_count'],0)
        self.assertTrue(report['checks'][1]['actual_position_ids_equal'])
        self.assertEqual(report['diagnostics']['bf16_math']['status'],'FAILED')
        self.assertEqual(report['diagnostics']['fp32_math']['status'],'PASS',report)
        self.assertFalse(report['diagnostics']['generation_protocol_changed'])
        self.assertTrue(report['diagnostics']['original_parameter_and_buffer_objects_restored'])
        for name,p in model.backbone.named_parameters():self.assertIs(p,objects[name])
        for name,value in model.backbone.state_dict().items():self.assertTrue(torch.equal(value,state[name]),name)
        self.assertFalse(model.backbone.model.rotary_emb._forward_pre_hooks)
        self.assertFalse(model.backbone.model.layers[0].self_attn._forward_pre_hooks)

    def test_real_fp32_cache_error_cannot_be_approved_as_bf16_drift(self):
        torch.manual_seed(1234)
        model=EurekaSDPA(tiny_config()).to(dtype=torch.bfloat16).eval()
        with torch.inference_mode():
            prefix=model.backbone.model.embed_tokens(torch.tensor([[10,20,30,40]])).clone()
            first=model.backbone(inputs_embeds=prefix,use_cache=False).logits[:,-1].float()
        original=model.backbone.forward
        def always_wrong(*args,**kwargs):
            incremental=kwargs.get('past_key_values') is not None
            out=original(*args,**kwargs)
            if incremental:out.logits=out.logits.float()+.375
            return out
        with patch.object(model.backbone,'forward',side_effect=always_wrong):
            with self.assertRaises(CacheReferenceError) as caught:
                runtime.cache_reference(model,prefix,first,'cpu')
        report=caught.exception.report
        self.assertEqual(report['status'],'FAILED')
        self.assertEqual(report['diagnostics']['fp32_math']['status'],'FAILED')
        self.assertEqual(report['validation_route'],'REJECTED')

    def test_evidence_based_route_rejects_each_missing_or_failed_control(self):
        good_check=dict(finite=True,argmax_equal=True,actual_position_ids_equal=True,
                        cache_structure_equal=True,allclose=True)
        checks=[dict(good_check,step=i) for i in range(3)]
        checks[0]['generation_prefill']=dict(finite=True,argmax_equal=True,allclose=True)
        checks[1]['allclose']=False
        original=dict(status='FAILED',checks=checks,continuation_token_ids=[10,20],
            diagnostics=dict(original_parameter_and_buffer_objects_restored=True,
                fixed_continuation_token_ids=[10,20],
                bf16_math=dict(status='FAILED',checks=copy.deepcopy(checks)),
                fp32_math=dict(status='PASS',checks=[dict(good_check,step=i) for i in range(3)])))
        self.assertEqual(assess(copy.deepcopy(original))['status'],'PASS')
        bad=[]
        for field in ('finite','argmax_equal','actual_position_ids_equal','cache_structure_equal'):
            value=copy.deepcopy(original);value['checks'][1][field]=False;bad.append(value)
        value=copy.deepcopy(original);value['checks'][0]['generation_prefill']['allclose']=False;bad.append(value)
        value=copy.deepcopy(original);value['checks'][0]['allclose']=False;bad.append(value)
        value=copy.deepcopy(original);value['diagnostics']['fp32_math']['status']='ERROR';bad.append(value)
        value=copy.deepcopy(original);value['diagnostics']['fp32_math']['checks'][1]['allclose']=False;bad.append(value)
        value=copy.deepcopy(original);value['diagnostics']['bf16_math']['checks'][1]['argmax_equal']=False;bad.append(value)
        value=copy.deepcopy(original);value['diagnostics']['bf16_math']={'status':'ERROR'};bad.append(value)
        value=copy.deepcopy(original);value['diagnostics']['original_parameter_and_buffer_objects_restored']=False;bad.append(value)
        value=copy.deepcopy(original);value['diagnostics']['fixed_continuation_token_ids']=[99,20];bad.append(value)
        value=copy.deepcopy(original);value['checks']=[];bad.append(value)
        for i,value in enumerate(bad):
            with self.subTest(failed_control=i):self.assertEqual(assess(value)['status'],'FAILED')

    def test_cache_bad_actual_rope_positions_remain_structural_failure(self):
        torch.manual_seed(1234)
        model=EurekaSDPA(tiny_config()).to(dtype=torch.bfloat16).eval()
        with torch.inference_mode():
            prefix=model.backbone.model.embed_tokens(torch.tensor([[10,20,30,40]])).clone()
            first=model.backbone(inputs_embeds=prefix,use_cache=False).logits[:,-1].float()
        original=model.backbone.forward
        def wrong_position(*args,**kwargs):
            if kwargs.get('past_key_values') is not None:
                kwargs['position_ids']=torch.zeros((1,1),dtype=torch.long)
            return original(*args,**kwargs)
        with patch.object(model.backbone,'forward',side_effect=wrong_position):
            with self.assertRaises(CacheReferenceError) as caught:
                runtime.cache_reference(model,prefix,first,'cpu')
        report=caught.exception.report
        self.assertEqual(report['status'],'FAILED')
        self.assertFalse(report['checks'][1]['actual_position_ids_equal'])
        self.assertEqual(report['diagnosis'],'STRUCTURAL_OR_NONFINITE_FAILURE_UNRESOLVED')
        self.assertFalse(model.backbone.model.rotary_emb._forward_pre_hooks)

    def test_small_real_eager_sdpa_and_causal_prefix(self):
        torch.manual_seed(910)
        model = EurekaSDPA(tiny_config()).float().eval()
        with torch.inference_mode():
            ids = torch.tensor([[10,20,30,40,50]])
            sdpa = model.backbone(input_ids=ids,use_cache=False).logits
            for layer in model.backbone.model.layers: layer.self_attn.config._attn_implementation='eager'
            eager = model.backbone(input_ids=ids,use_cache=False).logits
            self.assertTrue(torch.allclose(sdpa,eager,atol=1e-5,rtol=1e-5))
            prefix = model.backbone(input_ids=ids[:,:3],use_cache=False).logits
            self.assertTrue(torch.allclose(prefix,eager[:,:3],atol=1e-5,rtol=1e-5))
            mel = torch.randn(1,128,3000)
            enc = model.audio_encoder.speech_encoder
            sdpa_audio = enc(mel).last_hidden_state
            for layer in enc.layers: layer.self_attn.config._attn_implementation='eager'
            eager_audio = enc(mel).last_hidden_state
            self.assertTrue(torch.allclose(sdpa_audio,eager_audio,atol=1e-5,rtol=1e-5))

    def test_empty_and_nonfinite_audio_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'invalid.wav'
            sf.write(str(path),np.empty((0,1),dtype=np.float32),16000)
            with self.assertRaises(ValueError): audio.load_audio(path)
            sf.write(str(path),np.array([0,np.nan],dtype=np.float32),16000,subtype='FLOAT')
            with self.assertRaises(ValueError): audio.load_audio(path)

    def test_full_reference_assets_headers_and_active_inventory(self):
        with patch.object(assets,'processor_check',side_effect=lambda _:processor()):
            report = assets.check(REFERENCE)
        self.assertEqual(report['tensor_count'], 870)
        self.assertEqual(len(report['coverage']['allowed_unused_keys']), 17)
        self.assertEqual(len(report['attention']['qwen3']), 28)
        self.assertEqual(len(report['attention']['whisper']), 32)

    def test_native_template_token_ids_short_stereo_and_long_chunking(self):
        proc = processor()
        from eureka_audio.reference_api import EurekaAudio
        from eureka_audio import reference_api
        with tempfile.TemporaryDirectory() as temp:
            for rate, seconds in ((8000, .123), (16000, 30.08), (44100, .1)):
                path = Path(temp)/'stereo.wav'
                values = np.sin(np.arange(int(rate*seconds), dtype=np.float32)*.01)
                sf.write(str(path), np.stack([values, values*.3], axis=1), rate, subtype='PCM_16')
                builder = NativeInputs(proc, REFERENCE)
                result, detail = builder.prepare(path, 'Which SOUND? a) Red b) Blue')
                raw = EurekaAudio.__new__(EurekaAudio)
                raw.__dict__.update(builder.__dict__)
                messages = [{'role':'user','content':[{'type':'audio_url','audio_url':{'url':str(path)}},
                            {'type':'text','text':'Which SOUND? a) Red b) Blue'}]}]
                with patch.object(reference_api, 'load_audio_data', audio.load_audio):
                    native = raw._prepare_inputs(messages)
                for key in ('input_ids','token_type_ids','mels'):
                    self.assertTrue(torch.equal(result[key],native[key]),key)
                self.assertEqual(len(detail['audio_positions']), detail['padded_samples']//1280)
                self.assertEqual(result['mels'].shape[0], (detail['padded_samples']//160+2999)//3000)
                self.assertIn('Which SOUND?', detail['template_text'])
                self.assertIn('<think>', detail['template_text'])
                self.assertNotIn(' answer: ', detail['template_text'])
                self.assertEqual(detail['audio_positions'], list(range(detail['audio_positions'][0],
                                            detail['audio_positions'][0]+detail['audio_tokens'])))

    def test_native_small_sdpa_model_generate_and_real_audio_cache_parity(self):
        torch.manual_seed(1234)
        model = EurekaSDPA(tiny_config()).to(dtype=torch.bfloat16).eval()
        self.assertEqual(attention_audit(model), {'whisper':['sdpa']*2,'qwen3':['sdpa']*2})
        builder = NativeInputs(processor(), REFERENCE)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'test.wav'
            sf.write(str(path), np.sin(np.arange(1600)*.02).astype(np.float32), 16000)
            instance = dict(model=model, inputs=builder, device='cpu')
            observed = runtime.generate(instance,path,'What sound?',limit=2,controls=True)
            plain = runtime.generate(instance,path,'What sound?',limit=2,observers=False)
            self.assertEqual(observed['generated_token_ids'],plain['generated_token_ids'])
            self.assertEqual(observed['input'],plain['input'])
            self.assertEqual(observed['audio_encoder_calls'],1)
            self.assertEqual(observed['cache_reference']['status'],'PASS')
            self.assertEqual(len(observed['cache_reference']['checks']),3)
            self.assertFalse(model.backbone._forward_hooks)
            self.assertFalse(model.backbone._forward_pre_hooks)
            self.assertFalse(model.audio_encoder._forward_hooks)
            with patch.object(model,'generate',side_effect=RuntimeError('intentional generate failure')):
                with self.assertRaises(RuntimeError):
                    runtime.generate(instance,path,'What sound?',limit=2)
            self.assertFalse(model.backbone._forward_hooks)
            self.assertFalse(model.backbone._forward_pre_hooks)
            self.assertFalse(model.audio_encoder._forward_hooks)

    def test_inventory_missing_active_and_unexplained_extra_rejected(self):
        expected = {'required':torch.empty(2,3,device='meta')}
        tensors = {'required':{'shape':[2,3]}}
        self.assertEqual(assets.validate_inventory(expected,tensors)['required_keys'],1)
        for bad in ({}, {'required':{'shape':[3,2]}}, dict(tensors, alien={'shape':[1]})):
            with self.assertRaises(ValueError): assets.validate_inventory(expected,bad)

    def test_tied_head_checkpoint_roundtrip_and_conflict_rejected(self):
        from safetensors.torch import save_file
        cfg = tiny_config(); model = EurekaSDPA(cfg).to(dtype=torch.bfloat16).eval()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            cfg.save_pretrained(folder)
            state = {k:v.detach().clone().contiguous() for k,v in model.state_dict().items()}
            path = folder/'model-00001-of-00001.safetensors'
            save_file(state,str(path),metadata={'format':'pt'})
            size = sum(v.numel()*v.element_size() for v in state.values())
            common.write_json(folder/'model.safetensors.index.json',
                dict(metadata={'total_size':size},weight_map={k:path.name for k in state}))
            loaded, info = EurekaSDPA.from_pretrained(folder, config=cfg, torch_dtype=torch.bfloat16,
                                                     output_loading_info=True,local_files_only=True)
            self.assertFalse(info['missing_keys']); self.assertFalse(info['unexpected_keys'])
            assets.compare_heads(folder,loaded)
            for key,value in state.items(): self.assertTrue(torch.equal(loaded.state_dict()[key],value),key)
            state['backbone.lm_head.weight'][0,0] += 1
            save_file(state,str(path),metadata={'format':'pt'})
            with self.assertRaises(ValueError): assets.compare_heads(folder,loaded)

class PersistenceControls(unittest.TestCase):
    def test_top1_same_does_not_override_full_logit_check(self):
        cached=torch.tensor([[.4,.2,0.,-.2]])
        full=cached+.375
        value=metrics(cached,full,.125,.02)
        self.assertTrue(value['argmax_equal'])
        self.assertFalse(value['allclose'])
        self.assertEqual(value['violation_count'],4)
        self.assertAlmostEqual(value['cached']['top1_top2_margin'],.2,places=6)
        self.assertLess(abs(value['kl_cached_to_full']),1e-6)

    def test_eureka_ids_filter_eos_and_stop_contract(self):
        good = fake_generation('question 0?'); good.pop('_first_logits')
        storage.validate_generation(good,100)
        changed = copy.deepcopy(good)
        changed['generated_token_ids'] = [common.TOKENIZER_SIZE,common.EOS]
        changed['decoded_token_ids'] = [common.EOS]; changed['filtered_token_count']=1
        storage.validate_generation(changed,100)
        for ids in ([32,0], [common.VOCAB,common.EOS], [common.EOS,32], []):
            bad=copy.deepcopy(good);bad['generated_token_ids']=ids
            with self.assertRaises(ValueError): storage.validate_generation(bad,100)

    def test_journal_partial_tail_repair_conflict_and_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp); catalog=[dict(id=str(i),row_index=i) for i in range(3)]
            g=fake_generation('question 0?');g.pop('_first_logits')
            with storage.output_lock(folder):
                storage.claim(folder,{'protocol':'fixture'})
                journal=storage.Journal(folder,catalog,100);journal.append(catalog[0],g)
                journal.progress.write_bytes(b'')
                with journal.path.open('ab') as f:f.write(b'{partial')
                recovered=storage.Journal(folder,catalog,100)
                self.assertEqual(len(recovered.rows),1)
                self.assertTrue(list(folder.glob('*.partial-*.bin')))
                self.assertEqual(len(storage.recover(journal.progress)),1)
                with self.assertRaises(ValueError):storage.claim(folder,{'protocol':'changed'})
                rows=storage.recover(journal.path);rows[0]['generation']['generated_text']='tampered'
                journal.path.write_text(json.dumps(rows[0])+'\n')
                with self.assertRaises(ValueError):storage.Journal(folder,catalog,100)

class EvaluationPromptControls(unittest.TestCase):
    def test_exact_user_instruction_after_unchanged_question_options_and_no_gold(self):
        instruction="Reply only with the correct option's letter and exact text, without any explanation or discussion of other options."
        self.assertEqual(eval_prompt.INSTRUCTION,instruction)
        base='Which SOUND? a) A Violin b)  c) A Flute'
        original=dict(id='fixture',row_index=0,question='Which SOUND?',choices=['A Violin','','A Flute'],
                      answer='A Violin',prompt=base,audio_source_sha256='fixture')
        changed=eval_prompt.sample(original)
        self.assertEqual(changed['prompt'],base+'\n'+instruction)
        self.assertEqual(changed['benchmark_prompt'],base)
        self.assertEqual(original['prompt'],base)
        for key in ('id','row_index','question','choices','answer','audio_source_sha256'):
            self.assertEqual(changed[key],original[key])
        alternative={**original,'answer':'A Flute'}
        self.assertEqual(eval_prompt.sample(alternative)['prompt'],changed['prompt'])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'test.wav';sf.write(path,np.zeros(1600,dtype=np.float32),16000)
            builder=NativeInputs(processor(),REFERENCE)
            before,old_detail=builder.prepare(path,base)
            after,new_detail=builder.prepare(path,changed['prompt'])
            self.assertEqual(new_detail['audio_positions'],old_detail['audio_positions'])
            self.assertEqual(new_detail['mel_sha256'],old_detail['mel_sha256'])
            self.assertTrue(torch.equal(before['mels'],after['mels']))
            text=new_detail['template_text']
            self.assertEqual(text.count(instruction),1)
            self.assertLess(text.index(base),text.index(instruction))
            self.assertLess(text.index(instruction),text.index('<|im_start|>assistant'))

    def test_prepare_iteration_and_default_eval_namespace_agree_for_both_benchmarks(self):
        from samsone_eval import data as original
        for task in ('mmau','mmar'):
            a=benchmark.parse_args(['--benchmark',task])
            row=dict(id='fixture',row_index=0,prompt='Which? a) Red b) Blue',answer='Red')
            with patch.object(data,'prepare',return_value=([],{'status':'PASS'},[row])),\
                 patch.object(data,'iterate',return_value=iter([row])):
                _,_,catalog=eval_prompt.prepare(a)
                generated=list(eval_prompt.iterate(a,'eval',[]))
            self.assertEqual(catalog,generated)
            self.assertIn('t512_reply_only_v1',str(a.output_dir))
            self.assertEqual(eval_prompt.protocol()['answer_instruction'],eval_prompt.INSTRUCTION)
            infer=benchmark.parse_args(['--benchmark',task],mode='infer')
            self.assertIn('t512_v2',str(infer.output_dir))
            self.assertNotIn('answer_instruction',benchmark.run_protocol('infer',512))
            self.assertEqual(common.protocol(512)['schema'],2)

    def test_old_prompt_protocol_cannot_resume_in_new_eval(self):
        with tempfile.TemporaryDirectory() as temp:
            a,records=FullEvaluation().fixture(Path(temp)/'mmar','mmar')
            catalog=[dict(id=str(i),row_index=i,prompt='Question? a) Red b) Blue') for i in range(1000)]
            env=dict(versions={'fixture':'test'},libsndfile='fixture',torch_cuda_build=None)
            binding=benchmark.binding(a,'eval',{'fixture':True},env,catalog,records)
            binding['protocol']=common.protocol(a.max_new_tokens)
            common.write_json(a.output_dir/'run_config.json',binding)
            common.write_json(a.output_dir/'input_catalog.json',catalog)
            common.write_json(a.output_dir/'official_records.json',records)
            with self.assertRaisesRegex(ValueError,'identity'):benchmark.stored(a)

    def test_reference_compares_original_prompt_and_records_instruction_as_difference(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);metadata=root/'metadata.json';scorer=root/'evaluation.py'
            metadata.write_text('fixture');scorer.write_text('fixture')
            folder=root/'reference/mmar'
            rows=[dict(id=str(i),row_index=i,question='Question?',choices=['Red','Blue'],answer='Red',
                official_record={'fixture':i},prompt='Question? a) Red b) Blue',audio_source_sha256='fixture') for i in range(1000)]
            common.write_json(folder/'run_config.json',dict(protocol={'dtype':'float32'},
                metadata_sha256=common.file_sha(metadata),scorer_sha256=common.file_sha(scorer)))
            common.write_json(folder/'input_catalog.json',rows)
            common.write_json(folder/'evaluation_report.json',dict(status='PASS',rows_completed=1000,
                official_evaluation={'reported_rows':1000,'status':'PASS'}))
            a=types.SimpleNamespace(reference_root=folder.parent,benchmark='mmar',metadata_json=metadata,evaluation_script=scorer)
            catalog=[eval_prompt.sample(r) for r in rows]
            result=comparison.check(a,catalog)
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(result['known_protocol_differences']['answer_instruction'],eval_prompt.INSTRUCTION)
            catalog[0]['prompt']+=' changed'
            with self.assertRaisesRegex(ValueError,'prompt'):comparison.check(a,catalog)

class FullEvaluation(unittest.TestCase):
    def test_failed_cache_control_saves_generated_text_and_diagnostics_without_journal_row(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'mmar','mmar')
            error=CacheReferenceError(dict(status='FAILED',checks=[],diagnosis='EXPLICIT_TEST_FAILURE'))
            generation=fake_generation('question 0?');first=generation.pop('_first_logits')
            error.generation=generation;error.first_logits=first
            with self.admitted('mmar',lambda *args,**kwargs: (_ for _ in ()).throw(error)):
                report=benchmark.run(a)
            self.assertEqual(report['status'],'FAILED',report)
            self.assertEqual(report['rows_completed'],0)
            self.assertEqual(storage.recover(a.output_dir/'raw_generations.jsonl'),[])
            saved=json.loads((a.output_dir/'cache_reference_failure.json').read_text())
            self.assertFalse(saved['completed_eval_row'])
            self.assertEqual(saved['generation_before_failed_control']['generated_text'],'a) red')
            self.assertEqual(saved['cache_reference']['status'],'FAILED')
            self.assertTrue((a.output_dir/'failed_control_first_logits.pt').is_file())

    def fixture(self, folder, task):
        from test_samsone_eval import FullEvaluation as ExistingFixtures
        old, records = ExistingFixtures().fixtures(folder,task)
        argv=['--benchmark',task,'--max-new-tokens','100','--model-dir',str(folder/'model'),
              '--metadata-json',str(old.metadata_json),'--audio-root',str(old.audio_root),
              '--evaluation-script',str(old.evaluation_script),'--output-dir',str(folder.parent/(folder.name+'_out'))]
        if task=='mmau':argv+=['--parquet',str(old.parquet)]
        return benchmark.parse_args(argv),records

    @contextlib.contextmanager
    def admitted(self, task, generate):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers()
        module,name=(mmau,'audit_mmau_v051525') if task=='mmau' else (mmar,'audit_mmar_artifacts')
        env=dict(versions={'fixture':'explicit'},libsndfile='fixture',torch_cuda_build=None)
        with patch.object(module,name,return_value={'status':'PASS','fixture':'synthetic1000'}), \
             patch.object(benchmark.environment,'check',return_value=env), \
             patch.object(benchmark.runtime,'construct',return_value=(object(),{'fixture':'explicit_model'})), \
             patch.object(benchmark.runtime,'generate',side_effect=generate), \
             patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}), \
             contextlib.redirect_stdout(io.StringIO()):
            yield

    def test_full_1000_both_original_scorers_and_raw_text_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau','mmar'):
                a,records=self.fixture(Path(temp)/task,task)
                calls=[]
                def generate(_m,_path,prompt,**kwargs):
                    calls.append(prompt)
                    g=fake_generation(prompt,**kwargs)
                    if not kwargs.get('controls'):g.pop('_first_logits')
                    return g
                with self.admitted(task,generate): report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report)
                self.assertEqual(report['rows_completed'],1000)
                self.assertEqual(report['official_evaluation']['reported_rows'],1000)
                self.assertEqual(report['official_evaluation']['total_accuracy_percent'],25.)
                self.assertEqual(report['empty_answers'],250)
                self.assertEqual(len(calls),1001)
                self.assertTrue(all(p.endswith('\n'+eval_prompt.INSTRUCTION) for p in calls))
                rows=storage.recover(a.output_dir/'raw_generations.jsonl')
                self.assertEqual(rows[0]['sample']['prompt'],eval_prompt.build(rows[0]['sample']['benchmark_prompt']))
                self.assertEqual(report['protocol']['answer_instruction'],eval_prompt.INSTRUCTION)
                self.assertEqual(rows[0]['sample']['id'],records[-1 if task=='mmau' else 0]['id'])
                with (patch.object(runtime,'construct',side_effect=AssertionError('must not load')),
                      patch.object(benchmark.environment,'check',side_effect=AssertionError('must not probe')),
                      patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)})):
                    rescored=benchmark.run(a)
                self.assertEqual(rescored['status'],'PASS',rescored)
                self.assertTrue(rescored['cpu_rescore'])
                script=("from eureka_eval.benchmark import main; import sys; "
                        "rc=main(sys.argv[1:]); assert 'torch' not in sys.modules; raise SystemExit(rc)")
                argv=['--benchmark',task,'--max-new-tokens','100','--output-dir',str(a.output_dir),
                      '--evaluation-script',str(a.evaluation_script), '--score-only',
                      '--model-dir',str(Path(temp)/'absent_model'),
                      '--metadata-json',str(Path(temp)/'absent_metadata.json'),
                      '--audio-root',str(Path(temp)/'absent_audio')]
                env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path))
                fresh=subprocess.run([sys.executable,'-B','-c',script,*argv],env=env,
                                      capture_output=True,text=True)
                self.assertEqual(fresh.returncode,0,fresh.stderr+fresh.stdout[-2000:])

    def test_interrupt_13_then_resume_only_missing_987(self):
        with tempfile.TemporaryDirectory() as temp:
            a,_=self.fixture(Path(temp)/'mmar','mmar')
            count=0
            def fail(_m,_path,prompt,**kw):
                nonlocal count
                if count==14:raise RuntimeError('intentional interruption after13')
                count+=1;g=fake_generation(prompt,**kw)
                if not kw.get('controls'):g.pop('_first_logits')
                return g
            with self.admitted('mmar',fail):report=benchmark.run(a)
            self.assertEqual(report['status'],'FAILED');self.assertEqual(report['rows_completed'],13)
            calls=[]
            def finish(_m,_path,prompt,**kw):
                calls.append(prompt);g=fake_generation(prompt,**kw);g.pop('_first_logits');return g
            with self.admitted('mmar',finish):report=benchmark.run(a)
            self.assertEqual(report['status'],'PASS',report)
            self.assertEqual(report['rows_reused'],13);self.assertEqual(len(calls),987)

class SubmissionControls(unittest.TestCase):
    def test_pinned_source_substitution_and_target_source_preservation(self):
        upstream=common.PACKAGE/'upstream'
        original=(upstream/'official_api.py').read_text(encoding='utf-8')
        adapted=(common.PACKAGE/'reference_api.py').read_text(encoding='utf-8')
        self.assertEqual(adapted,original.replace('from eureka_infer.utils.audio import (',
                                                 'from .upstream.official_audio import ('))
        # The delivery audit independently checked these LF digests against Git
        # HEAD. The numerical test process need not inherit Git configuration.
        import hashlib
        preserved=json.loads((ROOT/'audit_reports/eureka_eval_delivery.json').read_text())['shared_sources_unchanged']
        for relative in common.SHARED:
            file=common.ROOT/relative
            digest=hashlib.sha256(file.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            self.assertEqual(digest,preserved[relative],relative)

    def test_full_submission_two_jobs_and_compute_argument_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            report=Path(temp)/'submit.json'
            completed=types.SimpleNamespace(returncode=0,stdout='fixture submission',stderr='')
            with patch.object(submit.environment,'preflight',return_value={'status':'READY_FOR_GPU'}), \
                 patch.object(submit.data,'prepare',return_value=([],{'status':'PASS'},[])), \
                 patch.object(submit.subprocess,'run',return_value=completed) as vc, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['all','--report',str(report)],mode='eval'),0)
            self.assertEqual(vc.call_count,2)
            for call in vc.call_args_list:
                cmd=call.args[0]
                self.assertEqual(cmd[0],'vc')
                a=benchmark.parse_args(shlex.split(cmd[-1])[3:])
                self.assertEqual(a.max_new_tokens,512)
                self.assertIn('t512_reply_only_v1',str(a.output_dir))
                self.assertIn(a.benchmark,('mmau','mmar'))

    def test_real_bash_wrappers_activate_eureka_and_preserve_arguments(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        self.assertTrue(bash.is_file())
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);base=root/'conda';(base/'etc/profile.d').mkdir(parents=True)
            capture=root/'capture.txt'
            (base/'etc/profile.d/conda.sh').write_text(
                'conda() { printf "CONDA:%s\\n" "$*" >> "$EUREKA_CAPTURE"; }\n'
                'python() { printf "ARG:%s\\n" "$@" >> "$EUREKA_CAPTURE"; }\n'
                'export -f python\n',encoding='utf-8')
            for script in ('run_eureka_infer_3090.sh','run_eureka_eval_3090.sh'):
                # exec cannot invoke a shell function: use a real executable shim.
                bin_dir=root/'bin';bin_dir.mkdir(exist_ok=True)
                (bin_dir/'python').write_text('#!/usr/bin/env bash\nprintf "ARG:%s\\n" "$@" >> "$EUREKA_CAPTURE"\n')
                conda=base/'etc/profile.d/conda.sh'
                conda.write_text('conda() { printf "CONDA:%s\\n" "$*" >> "$EUREKA_CAPTURE"; }\n')
                unix=lambda p:subprocess.run([str(bash),'-c','cygpath -u "$1"','_',str(p)],
                      capture_output=True,text=True,check=True).stdout.strip()
                env=dict(os.environ,EUREKA_CONDA_BASE=unix(base),EUREKA_CAPTURE=unix(capture))
                command='chmod +x "$1/python"; export PATH="$1:$PATH"; bash "$2" all --check-args --model-dir "/space model/Eureka"'
                p=subprocess.run([str(bash),'-c',command,'_',unix(bin_dir),unix(common.ROOT/script)],
                                  env=env,capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stderr)
                text=capture.read_text();self.assertIn('CONDA:activate Eureka',text)
                self.assertIn('ARG:/space model/Eureka',text)
                self.assertIn('ARG:all',text)
                capture.unlink()

    def test_preview_no_torch_or_assets_and_real_resource_quoting(self):
        script="from eureka_stage1.submit import main; import sys; main(['all','--check-args']); assert 'torch' not in sys.modules"
        env=dict(os.environ,PYTHONPATH=str(ROOT/'code/RSmol'))
        p=subprocess.run([sys.executable,'-B','-c',script],env=env,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        jobs=[json.loads(line) for line in p.stdout.splitlines()]
        self.assertEqual(len(jobs),2)
        for job in jobs:
            cmd=job['vc_args']
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m')],['pdgpu-3090','1','8','32G'])
            self.assertEqual(job['protocol']['max_new_tokens'],512)
        a=submit.parse_args(['audio','--audio','/a space/test.wav','--question','What SOUND?','--check-args'])
        job=submit.planned(a)[0]
        command=submit.command(job,'fixture')
        rebuilt=benchmark.parse_args(shlex.split(command[-1])[3:],mode='infer')
        self.assertEqual(rebuilt.question,'What SOUND?')
        self.assertEqual(rebuilt.audio,job.audio)

    def test_preflight_failure_zero_submissions(self):
        with tempfile.TemporaryDirectory() as temp:
            report=Path(temp)/'submission.json'
            with patch.object(submit.environment,'preflight',return_value={'status':'FAILED'}), \
                 patch.object(submit.subprocess,'run',side_effect=AssertionError('vc must not run')), \
                 contextlib.redirect_stdout(io.StringIO()):
                result=submit.main(['all','--report',str(report)])
            self.assertEqual(result,1)
            self.assertTrue(all(not x['vc_attempted'] for x in json.loads(report.read_text())['jobs']))

if __name__=='__main__':unittest.main()
