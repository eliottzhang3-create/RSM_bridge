"""Tiny producer/source214 fixtures plus real32 decoder, audio and full eight-task workflow."""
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
import weakref
from unittest.mock import patch
import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_v2a_l5_t3_eval import registry, arguments, runtime, loading, source, data, storage, benchmark, scoring, submit, preflight, summarize, query, repool, repool_query
import test_samsone356m_eval as native_tests
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests
import test_samsone356m_mesh_t12_eval as audio_fixtures

ROOT = Path(__file__).resolve().parents[1]
NAME = 'samsone356m_v2a_l5_t3_eval'
L5, T3 = registry.L5, registry.T3


def instance(key, backend='sdpa', learned=True):
    obj = audio_fixtures.native_instance(backend)
    lm = obj.model.text_model.model; spec = registry.MODELS[key]
    core = importlib.import_module(spec['package']+'.recurrent').install(lm, obj.model.projector)
    if spec['lora']: importlib.import_module(spec['package']+'.lora').install(core)
    if learned:
        with torch.no_grad():
            for r in core.routers.values(): r.weight.normal_(0., .02)
            m = core.repool
            m.projector2.linear1.weight.add_(.007); m.gamma_logit.fill_(.43); m.query_norm.weight.fill_(.73)
            m.fusion_scale.copy_(torch.tensor([.3, -.4, .7, .2]))
            m.window_gate_scale.copy_(torch.tensor([.9, -.5, .4, 1.1])); m.window_gate_bias.copy_(torch.tensor([.2, -.3, .7, -.4]))
            for m in core.modules():
                if hasattr(m, 'lora_B'): m.lora_B.normal_(0., .03)
    lm.config.use_cache = lm.generation_config.use_cache = False
    obj._v2a_l5_t3_eval_model = key
    obj._encoder_weight_sha256 = loading.encoder_identity(obj.model)
    obj.model.eval().requires_grad_(False)
    return obj


def context_for(obj, length):
    raw = torch.randn(1, 1500, 384)
    ctx, _ = repool.context(raw, [3216], raw.reshape(1, 50, 30, 384).mean(2))
    ctx['query_regions'] = torch.full((1, length), -2, dtype=torch.long)
    ctx['query_regions'][:, 51:53] = -1
    if length > 53: ctx['query_regions'][:, 53:] = 0
    return ctx


def real_instance(key, backend='sdpa'):
    from transformers import LlamaForCausalLM
    from test_samsone356m_suffix_kv_eval import real_tokens
    obj = instance(key, backend); config = copy.deepcopy(obj.model.text_model.model.config); config.vocab_size = 34111
    lm = LlamaForCausalLM(config).float().eval(); lm.set_attn_implementation(backend); lm.generation_config.use_cache = False
    obj.model.text_model.model = lm; obj.model.text_model.embedding_layer = lm.get_input_embeddings()
    core = importlib.import_module(registry.MODELS[key]['package']+'.recurrent').install(lm, obj.model.projector)
    if registry.MODELS[key]['lora']: importlib.import_module(registry.MODELS[key]['package']+'.lora').install(core)
    tokenizer, reverse, _ = real_tokens(); tokenizer.pad_token = tokenizer.eos_token
    obj.model.text_model.tokenizer = tokenizer; obj._original_to_pruned_token_id = reverse
    obj.model.text_model.tokens_map = {v: k for k, v in reverse.items()}
    obj.model.eval().requires_grad_(False)
    return obj


def structured(question, choices):
    from samsone_stage1.dataset import helpers
    mmau, _ = helpers()
    return dict(id='structured_fixture', row_index=0, question=question, choices=choices, prompt=mmau.build_fixed_order_prompt(question, choices))


def make_producer(key):
    c, m = runtime.training_modules(key)
    obj = instance(key)
    wrapped = m.TrainingModel(obj.model).eval()
    opt = importlib.import_module(registry.MODELS[key]['package']+'.optimization').build_optimizer(wrapped, c.geometry(272824))
    return obj, wrapped, opt


def update_fixture(wrapped, optimizer, contract, step):
    optimizer.zero_grad(set_to_none=True)
    sum(p.square().mean() for p in wrapped.parameters() if p.requires_grad).backward(); optimizer.step()
    importlib.import_module(contract.PACKAGE.name+'.optimization').set_lrs(optimizer, step, contract.geometry(272824))
    for item in optimizer.state.values(): item['step'].fill_(step)


def fixture(key, folder):
    """One/two actual tiny updates;214/4264 metadata is explicitly synthetic."""
    folder.mkdir(parents=True, exist_ok=True)
    c, m = runtime.training_modules(key); cp = importlib.import_module(c.PACKAGE.name+'.checkpoint')
    obj, wrapped, opt = make_producer(key)
    initial = folder/'initial.ckpt'; preparation = None
    if key == L5:
        initial.write_bytes(b'explicit published constructor fixture')
        # The caller patches only the published file identity; the actual
        # model values come from deterministic native_instance in construct.
        initial_id = dict(bytes=initial.stat().st_size, sha256=common.file_sha(initial))
    else:
        original = importlib.import_module('samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4.contract')
        impl = importlib.import_module(original.PACKAGE.name+'.model')
        native = audio_fixtures.native_instance()
        importlib.import_module(original.PACKAGE.name+'.recurrent').install(native.model.text_model.model, native.model.projector)
        w = impl.TrainingModel(native.model).eval()
        opt0 = importlib.import_module(original.PACKAGE.name+'.optimization').build_optimizer(w, original.geometry(272824))
        update_fixture(w, opt0, original, 214)
        b = dict(recipe=copy.deepcopy(registry.SOURCE['recipe']), code=registry.SOURCE['code'], geometry=registry.SOURCE['geometry'],
            context_limit=8192, dataset_seal='a'*64, initialization=dict(bytes=123, sha256=registry.PUBLISHED_SHA256))
        cp0 = importlib.import_module(original.PACKAGE.name+'.checkpoint')
        s = cp0.payload(w, opt0, b, 214, [cp0.rng_state(torch.device('cpu')) for _ in range(8)], impl.frozen_digest(w))
        cp0.validate(s, w, opt0, b, allow_complete=True)
        torch.save(s, initial); initial_id = c.identity(initial)
    b = dict(recipe=copy.deepcopy(c.RECIPE), geometry=c.geometry(272824), code=registry.CONTRACTS[key]['training_code'],
        context_limit=8192, dataset_seal='a'*64, initialization=initial_id)
    states = [cp.rng_state(torch.device('cpu')) for _ in range(8)]
    update_fixture(wrapped, opt, c, 214)
    if key == L5:
        preparation = folder/'preparation214.ckpt'
        prepared = cp.payload(wrapped, opt, b, 214, states, m.frozen_digest(wrapped), training_stage='prepare')
        cp.validate(prepared, wrapped, opt, b, allow_complete=True)
        torch.save(prepared, preparation)
        wrapped.preparation_receipt = dict(steps=214, checkpoint=str(registry.preparation(key)), checkpoint_identity=c.identity(preparation),
            model_sha256=source.state_digest(prepared['state_dict']), reset_seed=1234, optimizer_reset=True, rng_reset=True, data_cursor_reset=True)
    update_fixture(wrapped, opt, c, 4264)
    saved = cp.payload(wrapped, opt, b, 4264, states, m.frozen_digest(wrapped))
    cp.validate(saved, wrapped, opt, b, allow_complete=True)
    target = folder/'model--step-4264.ckpt'; torch.save(saved, target)
    argv = ['--model', key, '--benchmark', 'mmau', '--checkpoint', str(target), '--initial-checkpoint', str(initial)]
    if preparation is not None: argv += ['--preparation-checkpoint', str(preparation)]
    args = arguments.parse(argv)
    obj.model.eval().requires_grad_(False)
    return obj, saved, args


class RestoreChecks:
    key = None

    def test_producer_strict_restore_model_only_and_lineage(self):
        with tempfile.TemporaryDirectory() as temp:
            key = self.key
            if key == L5:
                # Identity patch is limited to the explicit local publication
                # fixture, never to the frozen producer recipe/code snapshot.
                import hashlib
                initial_sha = hashlib.sha256(b'explicit published constructor fixture').hexdigest()
                self.enterContext(patch.object(registry, 'PUBLISHED_SHA256', initial_sha))
            _, saved, a = fixture(key, Path(temp))
            model_only=copy.deepcopy(saved);model_only.pop('optimizer');model_only.pop('random_state_by_rank')
            torch.save(model_only,a.checkpoint)
            immutable = {p: p.read_bytes() for p in (a.initial_checkpoint, a.preparation_checkpoint) if p is not None}
            def native_construct(args, **kw):
                return audio_fixtures.native_instance(), dict(original_tests.MODEL, checkpoint_sha256=common.file_sha(args.checkpoint))
            constructor = importlib.import_module(registry.MODELS[key]['package']+'.initialization')
            def source_construct(args, **kw):
                obj = audio_fixtures.native_instance()
                audit = constructor.load_checkpoint(obj.model, args.checkpoint)
                return obj, dict(original_tests.MODEL, **audit)
            implementation = runtime.training_modules(key)[1]
            with patch.object(loading.native, 'construct', side_effect=native_construct), \
                 patch.object(constructor, 'construct', side_effect=source_construct), \
                 patch.object(implementation, 'TrainingModel', side_effect=AssertionError('training wrapper called')), \
                 patch.object(implementation, 'build', side_effect=AssertionError('training build called')), \
                 patch.object(torch.optim, 'AdamW', side_effect=AssertionError('eval created optimizer')):
                restored, audit = runtime.construct(a)
            registry.validate_restored(audit['s2_restore'], key)
            self.assertEqual(audit['s2_restore']['named_groups'], 11 if key == L5 else 12)
            self.assertEqual(audit['logical_layers'], 56 if key == L5 else 47)
            self.assertTrue(all(torch.equal(v, saved['state_dict']['audio_lm.'+n]) for n, v in restored.model.state_dict().items()))
            self.assertTrue(all(not p.requires_grad for p in restored.model.parameters()))
            self.assertTrue(all(not m.training for m in restored.model.modules()))
            for p, value in immutable.items(): self.assertEqual(p.read_bytes(), value)

    def test_wrong_contract_state_and_source_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            key = self.key
            if key == L5:
                import hashlib
                self.enterContext(patch.object(registry, 'PUBLISHED_SHA256', hashlib.sha256(b'explicit published constructor fixture').hexdigest()))
            _, saved, a = fixture(key, Path(temp)); c, _ = runtime.training_modules(key)
            runtime.checkpoint_contract(saved, key); source.verify(a, saved)
            for name, value in [('schema_version', 505), ('route', 'wrong'), ('stage', 'old T3'), ('epochs', 4), ('text_epochs', [3, 4]),
                                ('cursor', [4, 0]), ('total_step', 8528), ('training_phase', {'phase_id': 2, 'phase_step': 0}), ('scheduler', {})]:
                bad = copy.deepcopy(saved); bad[name] = value
                with self.assertRaises(ValueError, msg=name): runtime.checkpoint_contract(bad, key)
            for name, value in [('code', '0'*64), ('recipe', {}), ('geometry', {}), ('initialization', {'bytes': 1, 'sha256': 'bad'})]:
                bad = copy.deepcopy(saved); bad['contract'][name] = value; bad['contract_sha256'] = c.digest(bad['contract'])
                with self.assertRaises(ValueError, msg=name): runtime.checkpoint_contract(bad, key)
            obj = instance(key, learned=False); before = {n: v.clone() for n, v in obj.model.state_dict().items()}
            for kind in ('missing', 'shape', 'dtype', 'nan', 'frozen', 'inventory', 'digest', 'tie'):
                bad = copy.deepcopy(saved); name = 'audio_lm.projector.linear1.weight'
                if kind == 'missing': bad['state_dict'].pop(name)
                elif kind == 'shape': bad['state_dict'][name] = torch.ones(1)
                elif kind == 'dtype': bad['state_dict'][name] = bad['state_dict'][name].bfloat16()
                elif kind == 'nan': bad['state_dict'][name][0, 0] = float('nan')
                elif kind == 'frozen': bad['state_dict']['audio_lm.sep_token'][0] += 1
                elif kind == 'inventory': bad['optimizer_inventory'][0].pop()
                elif kind == 'digest': bad['frozen_sha256'] = 'wrong'
                else: bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0, 0] += 1
                with self.assertRaises(ValueError, msg=kind): runtime.restore_state(obj.model, bad, key)
                self.assertTrue(all(torch.equal(v, obj.model.state_dict()[n]) for n, v in before.items()))
            source_path = a.preparation_checkpoint if key == L5 else a.initial_checkpoint
            original = source_path.read_bytes(); s = torch.load(source_path, weights_only=True, mmap=True)
            s['schema_version'] = 520 if key == L5 else 505
            # Save a separate corrupted source and rebind only its byte identity
            # so semantic validation, not just a SHA mismatch, must reject it.
            changed = Path(temp)/'corrupt-source.ckpt'; torch.save(s, changed)
            bad = copy.deepcopy(saved); b = copy.copy(a)
            if key == L5:
                b.preparation_checkpoint = changed; bad['preparation_receipt']['checkpoint_identity'] = c.identity(changed)
            else:
                b.initial_checkpoint = changed; bad['contract']['initialization'] = c.identity(changed)
            with self.assertRaises(ValueError): source.verify(b, bad)
            self.assertEqual(source_path.read_bytes(), original)

    def test_independent_range_v2a_effective_lora_eager_sdpa(self):
        for backend in ('eager', 'sdpa'):
            obj = instance(self.key, backend); runtime.audit_architecture(obj.model.text_model.model, self.key)
            for length in (55, 73, 155):
                with torch.inference_mode():
                    result = runtime.full_prefix_reference(obj, torch.randn(1, length, 16), torch.ones(1, length, dtype=torch.long), context=context_for(obj, length))
                self.assertTrue(result['argmax_equal'])


class L5Restore(RestoreChecks, unittest.TestCase): key = L5
class T3Restore(RestoreChecks, unittest.TestCase): key = T3


class SourceAndLoRA(unittest.TestCase):
    def test_l5_receipt_progress_model_digest_and_original_history_rejected(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp, patch.object(registry, 'PUBLISHED_SHA256', hashlib.sha256(b'explicit published constructor fixture').hexdigest()):
            _, saved, args = fixture(L5, Path(temp))
            for field, value in [('steps', 213), ('checkpoint', '/wrong/run/preparation/checkpoints/model--step-214.ckpt'),
                                 ('reset_seed', 2026), ('optimizer_reset', False), ('rng_reset', False), ('data_cursor_reset', False)]:
                bad = copy.deepcopy(saved); bad['preparation_receipt'][field] = value
                with self.assertRaises(ValueError, msg=field): runtime.checkpoint_contract(bad, L5)
            for value in (dict(training_stage='prepare', stage_step=4264, physical_updates=4264),
                          dict(training_stage='formal', stage_step=4264, physical_updates=4264)):
                bad = copy.deepcopy(saved); bad['progress'] = value
                with self.assertRaises(ValueError): runtime.checkpoint_contract(bad, L5)
            bad = copy.deepcopy(saved); bad['preparation_receipt']['model_sha256'] = '0'*64
            with self.assertRaisesRegex(ValueError, 'continuity digest'): source.verify(args, bad)
            c, _ = runtime.training_modules(L5)
            cp = importlib.import_module(c.PACKAGE.name+'.checkpoint')
            self.assertEqual(source.state_digest(saved['state_dict']), cp.state_digest(saved['state_dict']))
            self.assertEqual(saved['state_dict']['audio_lm.text_model.model.model.repool.gamma_logit'].shape, torch.Size([]))

    def test_t3_lora_changes_only_second_core_and_finally_cleans_exception(self):
        obj = instance(T3); lm = obj.model.text_model.model; core = lm.model; core.audit_mode = True
        x = torch.randn(1, 73, 16); mask = torch.ones(1, 73, dtype=torch.long); ctx = context_for(obj, 73)
        with torch.inference_mode():
            lm(inputs_embeds=x, attention_mask=mask, use_cache=False, **ctx)
            before = {n: v.clone() for n, v in core.last_audit.items()}
            for m in core.modules():
                if hasattr(m, 'lora_B'): m.lora_B.add_(.1)
            lm(inputs_embeds=x, attention_mask=mask, use_cache=False, **ctx)
        for name in ('core0_input', 'core0_output', 'core1_input', 'repool_delta'):
            self.assertTrue(torch.equal(before[name], core.last_audit[name]), name)
        self.assertFalse(torch.equal(before['core1_output'], core.last_audit['core1_output']))
        projection = core.layers[13].self_attn.q_proj; previous = projection.forward
        def fail(x):
            if projection.active: raise RuntimeError('explicit second-Core exception')
            return previous(x)
        with patch.object(projection, 'forward', side_effect=fail), self.assertRaises(RuntimeError):
            lm(inputs_embeds=x, attention_mask=mask, use_cache=False, **ctx)
        self.assertTrue(all(not m.active for m in core.modules() if hasattr(m, 'active')))

    def test_outputs_overrides_and_source_runs_are_protected(self):
        for key in registry.MODELS:
            a = arguments.parse(['--model', key, '--benchmark', 'mmau'])
            for folder in (a.checkpoint.parent.parent.parent, a.initial_checkpoint.parent):
                with self.assertRaises(ValueError):
                    arguments.parse(['--model', key, '--benchmark', 'mmau', '--output-dir', str(folder/'bad-eval')])
        with self.assertRaises(ValueError):
            arguments.parse(['--model', T3, '--benchmark', 'mmau', '--preparation-checkpoint', 'wrong.ckpt'])
        for target in ('all', L5, T3):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                submit.parse_args([target, '--initial-checkpoint', 'ambiguous.ckpt'])


class BranchInputs(unittest.TestCase):
    def test_uniform_local_weights_keep_native_padding_and_empty_windows_unchanged(self):
        obj=instance(L5);m=obj.model.text_model.model.model.repool
        ctx=context_for(obj,73);h=torch.randn(1,73,16);entry=torch.randn_like(h)
        with torch.inference_mode():
            m.force_uniform=True
            delta,_=m(h,entry,ctx['audio_raw'],ctx['audio_valid_frames'],ctx['audio_average'],ctx['audio_assignment'],ctx['audio_positions'],ctx['query_regions'],audit=True)
            torch.testing.assert_close(delta,torch.zeros_like(delta),rtol=0,atol=2e-6)
            torch.testing.assert_close(m.last_audit['conditioned'],ctx['audio_average'],rtol=0,atol=2e-6)
            m.force_uniform=False
        self.assertNotIn('v',dict(m.named_children()));self.assertNotIn('o',dict(m.named_children()))
        self.assertFalse(hasattr(m,'relevance_vector'));self.assertFalse(hasattr(m,'relevance_gamma_logit'))
    def test_original_body_question_whole_bpe_query_empty_unicode_gold_blind_and_suffix(self):
        for key in registry.MODELS:
            obj=real_instance(key)
            for choices in (['red','blue'],['same word.','same word.','','中文','nested a) marker'],['中文','   '],['q']*11):
                sample=structured('Q a) question 中 ---?',choices);description=repool_query.describe(obj,sample)
                value=obj._normalise_prompt(sample['prompt'])+' answer: '
                tokens=obj._tokenize(value)['input_ids'][0].tolist();repool_query.validate(description,sample,tokens)
                self.assertIn(-1,description['option_ids']);self.assertEqual(description['option_ids'][-1],-2)
                self.assertEqual(description,repool_query.describe(obj,dict(sample,answer='GOLD',transcription='NO',gold_option_index=1)))
                offsets=obj.model.text_model.tokenizer(value,return_offsets_mapping=True)['offset_mapping'];prefix=sample['question'].strip()
                for i,choice in enumerate(choices):
                    left=len(obj._normalise_prompt(prefix+' '));right=len(obj._normalise_prompt(prefix+' '+chr(97+i)+') '))
                    for t,(a,b) in enumerate(offsets):
                        if left<=a<b<=right:self.assertEqual(description['option_ids'][t],-2)
                    if not obj._normalise_prompt(choice.strip()).strip():self.assertNotIn(i,description['option_ids'])
                    prefix+=' '+chr(97+i)+') '+choice.strip()
                length=52+len(tokens);ctx=context_for(obj,length);ctx['query_regions']=repool.regions(description,length,torch.device('cpu'))
                later=repool.extend(ctx,length+100)
                self.assertTrue(bool((later['query_regions'][:,:52]==-2).all()))
                self.assertTrue(bool((later['query_regions'][:,length:]==-2).all()))
                self.assertIs(later['audio_raw'],ctx['audio_raw'])
            sample=structured('sound '*1000+'?', ['red','blue']);sample['audio_paths']=['a','b','c']
            a=arguments.parse(['--model',key,'--benchmark',registry.BENCHMARK])
            with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
                audit=runtime.audit_inputs(obj,a,[sample]);self.assertGreater(audit['prompt_width_min'],500)
                obj.model.text_model.model.config.max_position_embeddings=audit['prompt_width_min']+99
                with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,[sample])

    def test_three_segment_learned_dense_reference_audio_only_delta_original_x2_and_empty_query(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;core=lm.model;core.audit_mode=True
            raw=torch.randn(3,1500,384);ctx,receipt=repool.context(raw,[1,3216,480000],raw.reshape(3,50,30,384).mean(2))
            length=235;ctx['query_regions']=torch.full((1,length),-2,dtype=torch.long)
            ctx['query_regions'][:,154:170]=-1;ctx['query_regions'][:,170:172]=0;ctx['query_regions'][:,172:230]=2
            x=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long)
            with torch.inference_mode():
                actual=lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**ctx).logits[:,-1]
                audit=core.last_audit
                delta=repool.reference_delta(core.repool,audit['core0_output'],audit['core1_input'],ctx,registry.MODELS[key]['variant'])
                torch.testing.assert_close(delta,audit['repool_delta'],rtol=1e-5,atol=1e-5)
                torch.testing.assert_close(actual,runtime.reference_logits(obj,x,mask,context=ctx),rtol=1e-4,atol=1e-4)
                self.assertTrue(torch.equal(audit['write_1_query'],audit['core1_input']))
                self.assertTrue(torch.equal(audit['read_final_query'],audit['core1_input']))
                selected=torch.zeros(1,length,dtype=torch.bool);selected[:,ctx['audio_positions'].flatten()]=True
                self.assertEqual(int(delta[~selected].count_nonzero()),0);self.assertGreater(float(delta.abs().max()),0)
                self.assertEqual(receipt['valid_frames_per_segment'],[1,11,1500])
                empty=dict(ctx,query_regions=torch.full_like(ctx['query_regions'],-2))
                lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**empty)
                self.assertEqual(int(core.last_audit['repool_delta'].count_nonzero()),0)

    def test_full_prompt_first_prediction_and_weights_do_not_read_teacherforced_target(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;core=lm.model;core.audit_mode=True
            x=torch.randn(1,71,16);ctx=context_for(obj,71);mask=torch.ones(1,71,dtype=torch.long)
            with torch.inference_mode():
                original=lm(inputs_embeds=x,attention_mask=mask,use_cache=False,**ctx).logits[:,-1].clone()
                weights=core.repool.last_audit['weights'].clone();delta=core.last_audit['repool_delta'].clone()
                for _ in range(2):
                    out=lm(inputs_embeds=torch.cat([x,torch.randn(1,6,16)],1),attention_mask=torch.ones(1,77),use_cache=False,**repool.extend(ctx,77))
                    torch.testing.assert_close(out.logits[:,70],original,rtol=1e-5,atol=1e-5)
                    torch.testing.assert_close(core.repool.last_audit['weights'],weights,rtol=1e-5,atol=1e-5)
                    torch.testing.assert_close(core.last_audit['repool_delta'][:,:71],delta,rtol=1e-5,atol=1e-5)
                    self.assertEqual(int(core.last_audit['repool_delta'][:,71:].count_nonzero()),0)

    def test_real_audio_single_raw_p1_p2_counts_receipts_multiclip_parity_and_cleanup(self):
        import soundfile as sf
        for key in registry.MODELS:
            obj=real_instance(key);sample=structured('Which sound?', ['red','blue']);paths=[]
            with torch.no_grad():obj.model.text_model.model.lm_head.weight.zero_()
            with tempfile.TemporaryDirectory() as temp:
                for i,(rate,length,channels) in enumerate(((8000,31.,2),(16000,.07,1),(16000,.201,1))):
                    signal=torch.full((int(rate*length),channels),.1*(i+1));path=Path(temp)/f'{i}.wav'
                    if channels==2:signal[:,1]*=2
                    if length>30:signal[30*rate:]=.9
                    sf.write(path,signal.numpy(),rate,subtype='FLOAT');paths.append(path)
                for n in (1,2,3):
                    calls=[];handles=[obj.model.projector.register_forward_hook(lambda *_:calls.append('P1')),
                        obj.model.text_model.model.model.repool.projector2.register_forward_hook(lambda *_:calls.append('P2'))]
                    try:g=runtime.generate(obj,paths[:n],sample['prompt'],sample=sample,verify_reference=True)
                    finally:
                        for handle in handles:handle.remove()
                    self.assertEqual(calls.count('P1'),1);self.assertEqual(calls.count('P2'),8)
                    self.assertEqual(g['acoustic_context']['valid_samples'],[480000,1120,3216][:n])
                    self.assertEqual(g['full_prefix_reference']['status'],'PASS')
                    plain=runtime.generate(obj,paths[:n],sample['prompt'],sample=sample,observers=False)
                    for k in benchmark.PARITY_KEYS:self.assertEqual(g[k],plain[k])
                    stored=dict(sample,audio_paths=['x']*n);storage.validate_inputs(g,stored,key);storage.validate_inputs(g,stored)
                    for other in registry.MODELS:
                        if key!=other:
                            with self.assertRaises(ValueError):storage.validate_inputs(g,stored,other)
                    bad=copy.deepcopy(g);bad['acoustic_context']['audio_raw']['sha256']='invalid'
                    with self.assertRaises(ValueError):storage.validate_inputs(bad,stored,key)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
                with patch.object(obj.model.audio_encoder.encoder,'forward',side_effect=RuntimeError('encoder failed')),self.assertRaises(RuntimeError):
                    runtime.generate(obj,paths[:1],sample['prompt'],sample=sample)
                self.assertNotIn('generate',obj.model.text_model.model.__dict__)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_learned_all_v2a_parameters_p2_gate_restored_without_reset_and_alias_rejected(self):
        for key in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                _,saved,_=fixture(key,Path(temp))
            obj=instance(key);spec=registry.MODELS[key]
            prefix='audio_lm.text_model.model.model.repool.'
            names=['gamma_logit','fusion_scale','window_gate_scale','window_gate_bias','projector2.linear1.weight']
            for i,name in enumerate(names):saved['state_dict'][prefix+name].add_(.1+i*.02)
            result=runtime.restore_state(obj.model,saved,key);self.assertTrue(result['loaded_values_exact'])
            for name in names:self.assertTrue(torch.equal(obj.model.state_dict()[(prefix+name).removeprefix('audio_lm.')],saved['state_dict'][prefix+name]))
            core=obj.model.text_model.model.model
            self.assertFalse(torch.equal(core.repool.projector2.linear1.weight,obj.model.projector.linear1.weight))
            core.repool.projector2=obj.model.projector
            with self.assertRaises(ValueError):runtime.restore_state(obj.model,saved,key)

    def test_real_greedy100_budget_eos_and_query_suffix_never_selected(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;ctx=context_for(obj,55)
            x=torch.randn(1,55,16);mask=torch.ones(1,55,dtype=torch.long);lengths=[]
            def check(_m,_v,kw):
                regions=kw['query_regions'];lengths.append(regions.shape[1])
                self.assertTrue(bool((regions[:,55:]==-2).all()))
                self.assertFalse(kw['use_cache']);self.assertIsNone(kw.get('past_key_values'))
            def force_one(_m,_v,out):
                changed=torch.zeros_like(out);changed[...,1]=1.;return changed
            hook=lm.model.register_forward_pre_hook(check,with_kwargs=True)
            output=lm.lm_head.register_forward_hook(force_one)
            try:
                with torch.inference_mode():ids=runtime.greedy_full_prefix(obj,x,mask,context=ctx)
            finally:hook.remove();output.remove()
            self.assertEqual(ids,[1]*100);self.assertEqual(lengths,list(range(55,155)))
            with self.assertRaises(ValueError):runtime.greedy_full_prefix(obj,x,mask,101,context=ctx)
            with torch.no_grad():lm.lm_head.weight.zero_()
            with torch.inference_mode():self.assertEqual(runtime.greedy_full_prefix(obj,x,mask,context=ctx),[0])

    def test_diagnostic_switches_and_wrong_variant_classes_rejected(self):
        for key in registry.MODELS:
            obj=instance(key);lm=obj.model.text_model.model;m=lm.model.repool
            switches=['force_uniform','force_prior','force_unit_window_gate']
            for name in switches:
                setattr(m,name,True)
                with self.assertRaises(ValueError,msg=(key,name)):runtime.audit_architecture(lm,key)
                setattr(m,name,False)
            original=m.query_norm
            m.query_norm=torch.nn.LayerNorm(16)
            with self.assertRaises(ValueError):runtime.audit_architecture(lm,key)
            m.query_norm=original




def pro_fixture(folder, full=True):
    original, changes = pro_tests.fixture(folder, full)
    changes['ROWS'] = {**registry.ROWS, registry.BENCHMARK: changes['ROWS'][registry.BENCHMARK]}
    a = arguments.parse(['--model', L5, '--benchmark', registry.BENCHMARK, '--dataset-dir', str(original.dataset_dir),
        '--evaluation-script', str(original.evaluation_script), '--output-root', str(folder/'outputs')])
    return a, changes


def legacy_fixture(folder, task, root):
    if task == 'adqa':
        adqa_tests.fixture(folder); extra = ['--dataset-dir', str(folder)]
    else:
        original, _ = original_tests.FullEvaluation().fixtures(folder, task)
        extra = ['--dataset-dir', str(folder), '--metadata-json', str(original.metadata_json), '--audio-root', str(original.audio_root),
            '--evaluation-script', str(original.evaluation_script), '--reference-root', str(folder.parent/'reference')]
        if task == 'mmau': extra += ['--parquet', str(original.parquet)]
    return arguments.parse(['--model', L5, '--benchmark', task, '--output-root', str(root), *extra])


def fixture_query(sample):
    ids = [-1,*range(len(sample['choices'])),-2]
    return dict(policy=repool_query.POLICY,option_ids=ids,sha256=common.sha(ids))


def text_audit(_obj,a,catalog):
    prompts=[dict(id=s['id'],prompt_normalized=storage.normalized_prompt(s['prompt']),prompt_token_ids=[7]*(len(s['choices'])+2)) for s in catalog]
    return dict(status='PASS',native_prompt_sha256=common.sha(prompts),option_mask_sha256=query.fingerprint([(s['id'],fixture_query(s)) for s in catalog]))


def model_audit(key):
    spec=registry.MODELS[key];identity=dict(bytes=123,sha256=registry.PUBLISHED_SHA256 if key==L5 else common.sha('source504'))
    r=dict(route=spec['route'],schema_version=spec['schema'],stage=spec['stage'],step=4264,cursor=[2,0],
        scheduler_recorded=registry.CONTRACTS[key]['scheduler'],geometry=registry.CONTRACTS[key]['geometry'],
        training_code_recorded=registry.CONTRACTS[key]['training_code'],training_dataset_seal_recorded='a'*64,
        initial_checkpoint_sha256=identity['sha256'],target_only_for_inference=True,
        optimizer_restored=False,scheduler_restored=False,rng_restored=False,training_cursor_restored=False,
        **registry.source_fields(key,identity),**registry.training_fields(key))
    if key==L5:
        receipt=dict(steps=214,checkpoint=str(registry.preparation(key)),checkpoint_identity=dict(bytes=456,sha256=common.sha('own214')),
            model_sha256=common.sha('preparedmodel'),reset_seed=1234,optimizer_reset=True,rng_reset=True,data_cursor_reset=True)
        r.update(progress=dict(training_stage='formal',stage_step=4264,physical_updates=4478),preparation_receipt=receipt,
            source_admission=dict(status='PASS',kind='own_preparation214',source_identity=receipt['checkpoint_identity'],
            source_model_sha256=receipt['model_sha256'],source_dataset_seal='a'*64,source_training_state_restored=False))
    else:
        r['source_admission']=dict(status='PASS',kind='original504_step214',source_schema=504,source_step=214,
            source_identity=identity,source_route=registry.SOURCE['route'],source_code=registry.SOURCE['code'],
            source_contract_snapshot_sha256=common.sha(registry.SOURCE),source_dataset_seal='a'*64,
            published_ancestor_sha256=registry.PUBLISHED_SHA256,source_training_state_restored=False)
    return dict(original_tests.MODEL,checkpoint_sha256=common.sha(key),s2_restore=r,encoder_weight_sha256=common.sha('sharedfrozenencoder'))


@contextlib.contextmanager
def admitted(a, generator):
    stack = contextlib.ExitStack()
    if a.benchmark in ('mmau', 'mmar'):
        from samsone_stage1.dataset import helpers
        mmau, mmar = helpers()
        stack.enter_context(patch.object(mmau if a.benchmark == 'mmau' else mmar,
            'audit_mmau_v051525' if a.benchmark == 'mmau' else 'audit_mmar_artifacts', return_value={'status': 'PASS', 'fixture': True}))
    stack.enter_context(patch.object(runtime, 'validate_gpu', return_value={'fixture': 'CPU worker'}))
    stack.enter_context(patch.object(benchmark.environment, 'check', return_value=original_tests.ENV))
    stack.enter_context(patch.object(runtime, 'construct', return_value=(types.SimpleNamespace(key=a.model), model_audit(a.model))))
    stack.enter_context(patch.object(runtime, 'audit_inputs', new=text_audit))
    stack.enter_context(patch.object(runtime, 'generate', side_effect=generator))
    original_run = subprocess.run
    def child(*values, **kw):
        kw.setdefault('env', dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
        return original_run(*values, **kw)
    stack.enter_context(patch.object(subprocess, 'run', side_effect=child))
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    with stack: yield


def generator(catalog, task, calls, interrupt=None):
    by_prompt = {s['prompt']: s for s in catalog}
    def generate(obj, paths, prompt, **kw):
        sample = by_prompt[prompt]; i = sample['row_index']
        if interrupt is not None and i == interrupt: raise RuntimeError('explicit interruption')
        calls.append(i)
        adapted = sample if task == registry.BENCHMARK else dict(sample, audio_paths=['fixture'], audio=[dict(channels=2)])
        value = pro_tests.generated(adapted, kw.get('verify_reference', False))
        key = obj.key; n = len(adapted['audio_paths'])
        value.update(model_variant=key,checkpoint_step=4264,model_policy_sha256=registry.policy_sha(key),
            branch_policy_sha256=common.sha(registry.MODELS[key]['repool']),encoder_weight_sha256=model_audit(key)['encoder_weight_sha256'],
            logical_layers=len(registry.MODELS[key]['schedule']),projector_calls=1,
            projector_output=dict(shape=[n,50,16],dtype='torch.float32',sha256=common.sha(key+'P1')),
            lora_trace=dict(off=105,on=105,restored_inactive=True) if key==T3 else None)
        value['prompt_token_ids']=[7]*(len(sample['choices'])+2)
        value['prefix']['shape'][1]=1+51*n+len(value['prompt_token_ids'])
        value['option_query']=fixture_query(sample)
        ctx=dict(version='native_single_whisper_local30_repool_v1',raw_encoder_calls=1,valid_samples=[320]*n,valid_frames_per_segment=[1]*n)
        for name,shape,dtype in [('audio_raw',[n,1500,384],'torch.float32'),('audio_valid_frames',[n,1500],'torch.bool'),
            ('audio_average',[n,50,384],'torch.float32'),('audio_assignment',[n],'torch.int64'),('audio_positions',[n,50],'torch.int64')]:
            ctx[name]=dict(shape=shape,dtype=dtype,sha256='4'*64)
        value['acoustic_context']=ctx
        # P1 and prefix deliberately differ; the frozen encoder, query and
        # input features remain identical for paired summary validation.
        value['prefix']['sha256'] = common.sha(key+'prefix')
        if kw.get('sample') != sample: raise AssertionError('original structured sample missing')
        if task == 'adqa': value['generated_text'] = adqa_tests.raw_generation(prompt)['generated_text']
        elif task in ('mmau', 'mmar'): value['generated_text'] = original_tests.generation(prompt)['generated_text']
        return value
    return generate


class Workflow(unittest.TestCase):
    def test_eight_full19184_results_scores_resume_and_cpu_summaries(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); root = folder/'results'
            pro, changes = pro_fixture(folder/'pro')
            with patch.multiple(registry, **changes):
                for task in registry.ROWS:
                    a = copy.copy(pro) if task == registry.BENCHMARK else legacy_fixture(folder/task/'data', task, root)
                    a.output_root = root
                    for key in registry.MODELS:
                        a.model = key; a.step = 4264; a.checkpoint = registry.checkpoint(key).absolute(); a.output_dir = registry.output(key, task, root)
                        with admitted(a, None):
                            if task in ('mmau', 'mmar') and not a.reference_dir.exists(): parent_tests.reference_artifacts(a, a.reference_dir)
                            _, _, catalog = data.prepare(a)
                        calls = []
                        with admitted(a, generator(catalog, task, calls)): report = benchmark.run(a)
                        self.assertEqual(report['status'], 'PASS', report)
                        self.assertEqual(report['rows_completed'], registry.ROWS[task])
                        self.assertEqual(len(calls), registry.ROWS[task]+(3 if task == registry.BENCHMARK else 1))
                        self.assertAlmostEqual(report['scoring']['total_accuracy_percent' if task in ('mmau', 'mmar') else 'accuracy_percent'], 60. if task == 'adqa' else 25.)
                        raw = (a.output_dir/'raw_generations.jsonl').read_bytes()
                        with admitted(a, lambda *x, **kw: self.fail('completed run regenerated')): again = benchmark.run(a)
                        self.assertEqual(again['status'], 'PASS', again)
                        self.assertEqual(again['rows_reused'], registry.ROWS[task])
                        self.assertEqual(raw, (a.output_dir/'raw_generations.jsonl').read_bytes())
                        self.assertEqual(scoring.read_completed(a.output_dir)[0]['model'], key)
                for key in registry.MODELS:
                    self.assertEqual(summarize.collect(root, key)['complete_tasks_verified'], 4)
                combined = summarize.collect(root)
                self.assertEqual(combined['complete_tasks_verified'], 8)
                self.assertTrue(combined['paired_inputs_verified'])
                self.assertTrue(combined['frozen_encoder_outputs_compared_for_equality'])
                script = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_v2a_l5_t3_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry as parent
parent.EXPECTED_SEAL=registry.EXPECTED_SEAL
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module, argv in [('score', ['--source-output-dir', str(registry.output(L5, 'adqa', root))]),
                                     ('score', ['--source-output-dir', str(registry.output(T3, registry.BENCHMARK, root))]),
                                     ('summarize', ['all', '--output-root', str(root)])]:
                    child = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', script, str(common.ROOT), registry.EXPECTED_SEAL, NAME+'.'+module, *argv], capture_output=True, text=True, encoding='utf-8')
                    self.assertEqual(child.returncode, 0, child.stderr)
                directory = registry.output(T3, 'adqa', root)
                path = directory/'run_config.json'; good = json.loads(path.read_text())
                for field, value in [('model', L5), ('training_seed', 999), ('encoder_weight_sha256', '0'*64)]:
                    bad = copy.deepcopy(good); bad[field] = value; common.write_json(path, bad)
                    with self.assertRaises(ValueError): scoring.read_completed(directory)
                common.write_json(path, good)
                # Legitimate learned encoder differences pass above; changing
                # a paired input feature must still be caught by the summary.
                path = directory/'raw_generations.jsonl'; original = path.read_bytes()
                lines = original.splitlines(); row = json.loads(lines[0])
                row['generation']['audio'][0]['features']['input_features']['sha256'] = '0'*64
                row['record_sha256'] = common.sha({k: v for k, v in row.items() if k != 'record_sha256'})
                lines[0] = json.dumps(row).encode(); path.write_bytes(b'\n'.join(lines)+b'\n')
                with self.assertRaisesRegex(ValueError, 'processed waveform/acoustic input'): summarize.collect(root)
                path.write_bytes(original)

    def test_interruption_tail_backup_cross_model_and_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            a, changes = pro_fixture(Path(temp), full=False)
            with patch.multiple(registry, **changes):
                with admitted(a, None): _, _, catalog = data.prepare(a)
                with admitted(a, generator(catalog, a.benchmark, [], interrupt=2)): first = benchmark.run(a)
                self.assertEqual(first['rows_completed'], 2)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f: f.write(b'{"partial":')
                with admitted(a, generator(catalog, a.benchmark, [])): last = benchmark.run(a)
                self.assertEqual(last['status'], 'PASS', last); self.assertEqual(last['rows_reused'], 2)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))), 1)
                raw = (a.output_dir/'raw_generations.jsonl').read_bytes()
                b = copy.copy(a); b.model = T3; b.checkpoint = registry.checkpoint(T3)
                with admitted(b, generator(catalog, b.benchmark, [])): rejected = benchmark.run(b)
                self.assertEqual(rejected['failed_phase'], 'claim_output')
                self.assertEqual(raw, (a.output_dir/'raw_generations.jsonl').read_bytes())
                for binding in arguments.BINDINGS:
                    b = copy.copy(a); setattr(b, 'expected_'+binding+'_sha256', 'wrong')
                    with admitted(b, None): bad = benchmark.run(b)
                    self.assertEqual(bad['status'], 'FAILED'); self.assertIn('changed since CPU', bad['error'])


class Entries(unittest.TestCase):
    def test_eight_exact_routes_resources_and_argument_roundtrip(self):
        jobs = submit.planned(submit.parse_args(['all', '--check-args']))
        self.assertEqual(len(jobs), 8)
        self.assertEqual(len({j.checkpoint for j in jobs}), 2)
        self.assertEqual(len({j.output_dir for j in jobs}), 8)
        self.assertEqual([registry.MODELS[k]['schema'] for k in registry.MODELS], [521, 511])
        for job in jobs:
            cmd = submit.command(job, 'fixture')
            back = arguments.parse(shlex.split(cmd[-1])[3:])
            self.assertEqual((back.model, back.benchmark, back.checkpoint, back.output_dir), (job.model, job.benchmark, job.checkpoint, job.output_dir))
            self.assertEqual(cmd[cmd.index('-g')+1], '1'); self.assertEqual(cmd[cmd.index('-p')+1], 'pdgpu-3090')
        for key in registry.MODELS: self.assertEqual(len(submit.planned(submit.parse_args([key, '--check-args']))), 4)
        for key in registry.ROWS: self.assertEqual(len(submit.planned(submit.parse_args([key, '--check-args']))), 2)
        for key in registry.TARGETS: self.assertEqual(len(submit.planned(submit.parse_args([key, '--check-args']))), 1)

    def test_sequential_cpu_release_before_mock_vc_and_failure_isolation(self):
        for scenario in ('pass', 'cpu_only', 'first_model_fail', 'all_fail', 'pro_fail', 'vc_fail', 'prompt_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                refs, loads, prepared, calls = [], [], [], []
                class Model: pass
                def load(job):
                    loads.append(job.model)
                    if scenario == 'all_fail' or scenario == 'first_model_fail' and job.model == L5: raise ValueError('fixture model failure')
                    obj = Model(); obj.key = job.model; refs.append(weakref.ref(obj))
                    return obj, dict(model=dict(checkpoint_sha256=job.model))
                def prepare(job):
                    prepared.append(job.benchmark)
                    if scenario == 'pro_fail' and job.benchmark == registry.BENCHMARK: raise ValueError('fixture dataset failure')
                    assets = {'task': job.benchmark}
                    return [], dict(catalog_sha256=job.benchmark, assets_sha256=common.sha(assets)), []
                def audit(obj, job, catalog):
                    return dict(native_prompt_sha256='mismatch' if scenario == 'prompt_mismatch' and obj.key == T3 else 'tokens', option_mask_sha256='none')
                def vc(cmd, **kw):
                    self.assertTrue(all(ref() is None for ref in refs)); calls.append(cmd)
                    return types.SimpleNamespace(returncode=int(scenario == 'vc_fail' and len(calls) == 1), stdout='fixture', stderr='')
                with patch.object(preflight, 'load', side_effect=load), patch.object(data, 'prepare', side_effect=prepare), \
                     patch.object(data, 'assets', new=lambda j: {'task': j.benchmark}), patch.object(runtime, 'audit_inputs', new=audit), \
                     patch.object(submit.subprocess, 'run', side_effect=vc), contextlib.redirect_stdout(io.StringIO()):
                    status = submit.main(['all', '--report', str(Path(temp)/'submission.json'), *(['--preflight-only'] if scenario == 'cpu_only' else [])])
                self.assertEqual(loads, list(registry.MODELS))
                self.assertEqual(len(calls), {'pass': 8, 'cpu_only': 0, 'first_model_fail': 4, 'all_fail': 0, 'pro_fail': 6, 'vc_fail': 8, 'prompt_mismatch': 4}[scenario])
                self.assertEqual(status, 0 if scenario in ('pass', 'cpu_only') else 1)
                if scenario != 'all_fail': self.assertEqual(len(prepared), 4)

    def test_stdlib_preview_actual_bash_and_gpu_isolation(self):
        script = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1]);sys.argv=['submit','all','--check-args']
runpy.run_module('samsone356m_v2a_l5_t3_eval.submit',run_name='__main__')
'''
        child = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', script, str(common.ROOT)], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr); self.assertEqual(len(child.stdout.splitlines()), 8)
        with tempfile.TemporaryDirectory(prefix='t12 space ') as temp:
            folder = Path(temp); (folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92), chr(47))}" "$@"; }}\n')
            env = {**os.environ, 'RSMOL_CONDA_BASE': folder.as_posix(), 'MSYS_NO_PATHCONV': '1', 'PYTHONPATH': os.pathsep.join(sys.path)}
            bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
            child = subprocess.run([bash, str(common.ROOT/f'run_{NAME}_3090.sh'), 'all', '--check-args'], env=env, capture_output=True, text=True)
            self.assertEqual(child.returncode, 0, child.stderr); self.assertEqual(len(child.stdout.splitlines()), 8)
        for variables, want in [({}, None), ({'NVIDIA_VISIBLE_DEVICES': 'GPU-host'}, None), ({'GPU_DEVICE_ORDINAL': '2'}, '2'),
                                ({'CUDA_VISIBLE_DEVICES': 'GPU-explicit', 'GPU_DEVICE_ORDINAL': '2'}, 'GPU-explicit')]:
            with patch.object(os, 'environ', dict(variables)):
                runtime.bind_gpu_environment(); self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), want)
        for available, count in ((False, 0), (True, 2)):
            with patch.object(torch.cuda, 'is_available', return_value=available), patch.object(torch.cuda, 'device_count', return_value=count), self.assertRaises(RuntimeError): runtime.validate_gpu()
