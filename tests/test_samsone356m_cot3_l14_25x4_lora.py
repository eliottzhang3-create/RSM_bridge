"""Joint four-exit CE, native causality, gradient routing and real DDP resume."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from samsone356m_cot3_l14_25x4_lora import checkpoint, contract, data, model, preflight, train
from samsone356m_cot3_l14_25x4_lora.recurrent import RecurrentDecoder, TARGETS
from audiomcq_cot3 import common as c
from audiomcq_cot3.samsone_text import SamsoneText
from samsone_ac_avqa_training_fixture import training_fixture
from samsone356m_cot3_training_fixture import tokenizer_files, tiny_bundle

ROOT = Path(__file__).resolve().parents[1]


def write_generation(generation, rows):
    manifest = generation / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    c.write_json(generation / 'manifest.seal.json', c.seal(dict(status='COMPLETED_WITH_FAILURES',
        counts={'OK': len(rows), 'FAILED': 1}, artifacts={'manifest.jsonl': {
            'bytes': manifest.stat().st_size, 'sha256': c.file_sha(manifest)}})))


def generated_fixture(folder, token_dir, count=9, unmapped_indices=()):
    (folder / 'reference').mkdir(parents=True)
    reference = training_fixture(folder / 'reference', 2)
    path = next(iter(data.audio_lookup(reference.output)))[1]
    codec = SamsoneText(token_dir)
    generation = folder / 'generation'
    generation.mkdir()
    rows = []
    for i in range(count):
        rows.append(dict(source_dataset='AudioCaps', id=str(i), question_type='sound', audio_path=path,
            question=f'Which sound is present {i}?', choices=['Car', 'Train', 'Bird', 'Rain'], answer='Car',
            unstructured_cot='The question asks about a sound. A car engine is audible. It runs steadily. The answer is Car.',
            audio_contribution='strong', cot3_status='OK',
            removed_final_sentence='informational only', origin={'source': {'sample_key': f'AudioCaps:{i+1}'}},
            cot_steps=[dict(stage=stage, **codec.truncate(text)) for stage, text in zip(c.STAGES,
                ('The question asks about a sound.', 'A car engine is audible.', 'It runs steadily.'))]))
    for i in unmapped_indices:
        rows[i]['audio_path'] = f'audiocaps_audios/unmapped_{i}.wav'
    write_generation(generation, rows)
    return reference, generation, rows


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cot3-train-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.token_dir = self.folder / 'tokenizer'
        self.tokenizer = tokenizer_files(self.token_dir)

    def fixture(self, rows=2, unmapped_indices=()):
        f, generation, raw = generated_fixture(self.folder, self.token_dir, rows, unmapped_indices)
        index = data.build_index(generation, self.token_dir, self.folder / 'cache', f.output)
        return f, generation, raw, index

    def batch(self):
        f, generation, raw, index = self.fixture()
        records = data.Records(index)
        self.addCleanup(records.close)
        wrapped, instance, audit = tiny_bundle(self.token_dir)
        dataset = data.AudioDataset(records, instance)
        return wrapped, data.collate([dataset[0], dataset[1]], self.tokenizer)

    def test_tokens_three_no_eos_answer_full_single_eos_and_tamper_rejection(self):
        _, _, rows, _ = self.fixture()
        codec = SamsoneText(self.token_dir)
        row = rows[0]
        value = data.encode_record(row, codec)
        for view, step in zip(value['views'], row['cot_steps']):
            ids = [t for t, supervised in zip(view['post'], view['response']) if supervised]
            self.assertEqual(ids, step['token_ids'])
            self.assertNotIn(0, ids)
        self.assertEqual(value['views'][3]['post'].count(0), 1)
        self.assertEqual(value['views'][3]['post'][-1], 0)
        row = copy.deepcopy(row)
        row['choices'][0] = row['answer'] = 'Car ' * 75
        long_answer = data.encode_record(row, codec)
        self.assertGreater(long_answer['target_lengths'][3], 60)
        row['cot_steps'][1] = dict(stage=c.STAGES[1], **codec.truncate('engine ' * 90))
        self.assertEqual(data.encode_record(row, codec)['target_lengths'][1], 60)
        for kind in ('token', 'stage', 'eos', 'status', 'length'):
            bad = copy.deepcopy(rows[0])
            if kind == 'token': bad['cot_steps'][0]['token_ids'][0] += 1
            if kind == 'stage': bad['cot_steps'][0]['stage'] = 'answer'
            if kind == 'eos': bad['cot_steps'][0]['token_ids'].append(0)
            if kind == 'status': bad['cot3_status'] = 'FAILED'
            if kind == 'length': bad['question'] = 'verylong ' * 600
            with self.subTest(kind=kind), self.assertRaises(ValueError): data.encode_record(bad, codec)

    def test_seals_stat_only_cache_and_original_audio_mapping(self):
        f, generation, raw, index = self.fixture()
        seal = data.verify_index(index)
        self.assertEqual(seal['rows'], 2)
        with patch('samsone_stage1.audio.load_audio', side_effect=AssertionError('CPU indexing must not decode')):
            self.assertEqual(data.build_index(generation, self.token_dir, self.folder / 'cache', f.output), index)
        records = data.Records(index)
        try: self.assertEqual(records[0]['path'], next(iter(data.audio_lookup(f.output).values())))
        finally: records.close()
        (index / 'records.jsonl').write_bytes((index / 'records.jsonl').read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, 'artifact changed'): data.verify_index(index)
        with (generation / 'manifest.jsonl').open('ab') as stream: stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'manifest changed'): data.build_index(generation, self.token_dir, self.folder / 'other-cache', f.output)

    def test_all_unmapped_refused_and_modified_mapped_audio_fails_with_context(self):
        f, generation, raw, index = self.fixture()
        records = data.Records(index)
        self.addCleanup(records.close)
        wrapped, instance, _ = tiny_bundle(self.token_dir)
        path = Path(records[0]['path'])
        with patch.object(data,'audio_lookup',return_value={}),patch.object(data,'historical_audio_lookup',return_value={}):
            with self.assertRaisesRegex(ValueError,'no trainable rows remain after filtering unmapped audio'):
                data.build_index(generation,self.token_dir,self.folder/'missing-map-cache',f.output)
        path.write_bytes(path.read_bytes() + b'changed')
        with self.assertRaisesRegex(RuntimeError, 'sample_key=AudioCaps:1'): data.AudioDataset(records, instance)[0]
        # Mapping lookup must use the original relative path, never basename guessing.
        from samsone356m_cot3_l14_25x4_lora.dataset_source import audio_lookup
        self.assertNotIn(('AudioCaps', 'unknown/' + path.name), audio_lookup(f.output))

    def test_drop_unmapped_audited_preserves_order_source_and_retained_geometry(self):
        f, generation, raw = generated_fixture(self.folder, self.token_dir, 129, unmapped_indices=(0,128))
        raw[128]['source_dataset'] = 'Clotho'
        write_generation(generation, raw)
        before = {p.name:p.read_bytes() for p in generation.iterdir()}
        with patch('samsone_stage1.audio.load_audio', side_effect=AssertionError('index must not decode')):
            index = data.build_index(generation,self.token_dir,self.folder/'filtered-cache',f.output)
        seal = data.verify_index(index)
        summary=seal['audio_mapping']
        self.assertEqual({k:summary[k] for k in ('input_rows','retained_rows','dropped_unmapped_rows','dropped_source_counts')},
            dict(input_rows=129,retained_rows=127,dropped_unmapped_rows=2,dropped_source_counts={'AudioCaps':1,'Clotho':1}))
        self.assertEqual(summary['retained_by_mapping'],{'sealed_provenance':127})
        self.assertEqual(seal['source_counts'],{'AudioCaps':127})
        self.assertEqual(seal['probe_rows'],{'AudioCaps':0})
        records = data.Records(index)
        try:
            self.assertEqual([records[i]['sample_key'] for i in range(len(records))],[f'AudioCaps:{i+1}' for i in range(1,128)])
            self.assertEqual([records[i]['row_index'] for i in range(len(records))],list(range(127)))
        finally:records.close()
        dropped = [json.loads(line) for line in (index/'dropped_unmapped.jsonl').read_text().splitlines()]
        self.assertEqual([r['source_manifest_index'] for r in dropped],[0,128])
        self.assertEqual([r['sample_key'] for r in dropped],['AudioCaps:1','AudioCaps:129'])
        for item,original in zip(dropped,(raw[0],raw[128])):
            self.assertEqual(item['reason'],'no_exact_sealed_audio_mapping')
            self.assertEqual(item['audio_path'],original['audio_path'])
            self.assertEqual(item['metadata_sha256'],contract.digest(original))
        self.assertEqual(contract.geometry(seal['rows'])['total_steps'],4)
        self.assertEqual(contract.geometry(seal['audio_mapping']['input_rows'])['total_steps'],6)
        self.assertEqual(before,{p.name:p.read_bytes() for p in generation.iterdir()})
        with patch.object(data,'audio_lookup',side_effect=AssertionError('reuse sealed index')):
            self.assertEqual(data.build_index(generation,self.token_dir,self.folder/'filtered-cache',f.output),index)
        (index/'dropped_unmapped.jsonl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'index artifact changed: dropped_unmapped.jsonl'):data.verify_index(index)

    def test_mapped_target_damage_is_not_silently_filtered(self):
        f,generation,raw = generated_fixture(self.folder,self.token_dir,2,unmapped_indices=(0,))
        raw[1]['cot_steps'][0]['token_ids'][0] += 1
        write_generation(generation,raw)
        with self.assertRaisesRegex(ValueError,'saved step differs'):
            data.build_index(generation,self.token_dir,self.folder/'bad-target-cache',f.output)
        self.assertFalse(list((self.folder/'bad-target-cache').glob('*/index.json')))

    def test_reuses_verified_historical_audio_mapping_before_dropping(self):
        import csv
        from test_samsone_ac_avqa_data_prepare import Fixture
        _,generation,raw=generated_fixture(self.folder,self.token_dir,4)
        history_root=self.folder/'history-reference'
        history_root.mkdir()
        reference=Fixture(history_root)
        reference.rows=reference.rows[:2]
        reference.save()
        with reference.audit.open(encoding='utf-8-sig',newline='') as handle:
            fields=csv.DictReader(handle,delimiter='\t').fieldnames
        with reference.audit.open('a',encoding='utf-8',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t',lineterminator='\n')
            for relative,status,target in (
                    ('audiocaps_audios/historical_extra.wav','exists',reference.s2.mcqwav),
                    ('audiocaps_audios/ambiguous.wav','exists',reference.s2.mcqwav),
                    ('audiocaps_audios/ambiguous.wav','exists',reference.s2.avwav),
                    ('audiocaps_audios/unsuccessful.wav','missing','')):
                writer.writerow(dict(field='audio_path',raw_path=relative,status=status,resolved_path=str(target)))
        reference.run()
        for i,name in enumerate(('historical_extra','ambiguous','unsuccessful')):
            raw[i]['audio_path']=f'audiocaps_audios/{name}.wav'
        write_generation(generation,raw)
        index=data.build_index(generation,self.token_dir,self.folder/'historical-cache',reference.output)
        seal=data.verify_index(index)
        self.assertEqual(seal['audio_mapping']['retained_by_mapping'],{'sealed_provenance':1,'historical_audit':1})
        self.assertEqual(seal['audio_mapping']['dropped_unmapped_rows'],2)
        self.assertEqual(seal['audio_mapping']['historical_audit']['status'],'VERIFIED')
        records=data.Records(index)
        try:
            self.assertEqual(records[0]['sample_key'],'AudioCaps:1')
            self.assertEqual(records[0]['path'],str(reference.s2.mcqwav.resolve()))
            self.assertEqual(records[0]['audio_mapping_method'],'historical_audit')
            self.assertEqual(records[1]['sample_key'],'AudioCaps:4')
            self.assertEqual(records[1]['audio_mapping_method'],'sealed_provenance')
        finally:records.close()
        # Changed old tables cannot silently supply different recordings.
        with reference.audit.open('a') as handle:handle.write('changed\n')
        with self.assertRaisesRegex(ValueError,'historical audio audit changed'):
            data.build_index(generation,self.token_dir,self.folder/'changed-historical-cache',reference.output)
        # If the old audit is unavailable, keep using the sealed provenance.
        reference.audit.unlink()
        fallback=data.build_index(generation,self.token_dir,self.folder/'missing-historical-cache',reference.output)
        missing=data.verify_index(fallback)
        self.assertEqual(missing['rows'],1)
        self.assertEqual(missing['audio_mapping']['historical_audit']['status'],'NOT_AVAILABLE')
        self.assertEqual(missing['audio_mapping']['dropped_unmapped_rows'],3)

    def test_joint_losses_native_layout_and_answer_causality(self):
        wrapped, batch = self.batch()
        wrapped.eval()
        calls={'audio':0,'projector':0}
        def count(name):
            def hook(*args): calls[name]+=1
            return hook
        handles=[wrapped.audio_lm.audio_encoder.register_forward_hook(count('audio')),
                 wrapped.audio_lm.projector.register_forward_hook(count('projector'))]
        wrapped.losses(batch)
        for handle in handles:handle.remove()
        self.assertEqual(calls,{'audio':1,'projector':1})
        probe = model.source_probe(wrapped, batch)
        self.assertEqual(probe['joint_views'], 4)
        values, streams, outputs = wrapped.losses(batch, details=True)
        self.assertEqual(wrapped.audio_lm.text_model.model.model.last_final_norm_calls, 4)
        self.assertEqual(contract.RECIPE['process_supervision_weight'], .01)
        torch.testing.assert_close(values['total'], values['La'] + .01 * (values['Lc1']+values['Lc2']+values['Lc3'])/3)
        # Independently compute each branch's whole-vocabulary shifted CE.
        from torch.nn import functional as F
        for label, hidden, (_, _, labels) in zip(('Lc1', 'Lc2', 'Lc3', 'La'), outputs, streams):
            logits = wrapped.audio_lm.text_model.model.lm_head(hidden[:, :labels.shape[1]-1])
            oracle = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
            torch.testing.assert_close(values[label], oracle)
        other = copy.deepcopy(batch)
        other['views'][0]['post_audio_tokens_batch']['input_ids'][:, -1] = 8
        other['views'][1]['post_audio_tokens_batch']['input_ids'][:, -1] = 9
        other['views'][2]['post_audio_tokens_batch']['input_ids'][:, -1] = 10
        changed = wrapped.losses(other, details=True)
        torch.testing.assert_close(outputs[3], changed[2][3], rtol=0, atol=0)

    def test_gradient_routing_total_loss_and_step_lora_absent_from_answer(self):
        wrapped, batch = self.batch()
        wrapped.eval()
        named = [(name, p) for name, p in wrapped.named_parameters() if p.requires_grad]
        values = wrapped.losses(batch)
        ga = torch.autograd.grad(values['La'], [p for _, p in named], retain_graph=True, allow_unused=True)
        gc = torch.autograd.grad(values['Lc'], [p for _, p in named], retain_graph=True, allow_unused=True)
        values['total'].backward()
        for (name, p), a, cgrad in zip(named, ga, gc):
            expected = (a if a is not None else torch.zeros_like(p)) + .01*(cgrad if cgrad is not None else torch.zeros_like(p))
            torch.testing.assert_close(p.grad, expected, rtol=3e-4, atol=2e-6, msg=name)
            if '.step_loras.' in name: self.assertIsNone(a, name)
            if '.loop_loras.3.' in name: self.assertIsNone(cgrad, name)
        roles = model.gradient_audit(wrapped, detailed=True)['roles']
        self.assertTrue(all(v > 0 for v in roles.values()))
        for name, cgrad in zip((n for n, _ in named), gc):
            if '.model.layers.29.' in name or '.model.norm.' in name:
                self.assertIsNotNone(cgrad, name)
                self.assertGreater(float(cgrad.abs().sum()), 0, name)
        decoder = wrapped.audio_lm.text_model.model.model
        before = wrapped.losses(batch)
        with torch.no_grad():
            for p in decoder.step_loras.parameters(): p.add_(.02)
        after = wrapped.losses(batch)
        torch.testing.assert_close(before['La'], after['La'], rtol=0, atol=0)
        self.assertNotEqual(float(before['Lc'].detach()), float(after['Lc'].detach()))

    def test_four_banks_and_independent_native_recurrence_oracle(self):
        wrapped, _ = self.batch()
        decoder = wrapped.audio_lm.text_model.model.model
        decoder.eval()
        with torch.no_grad():
            # Nonzero banks distinguish four passes and step-vs-answer tails.
            for name, p in decoder.named_parameters():
                if name.endswith('.b'): p.normal_(std=.004)
        hidden = torch.randn(8, 7, 16, requires_grad=True)
        mask = torch.tensor([[1,1,1,1,1,0,0]]*8)
        joint = decoder.forward_joint(hidden, mask, 2)
        self.assertEqual(len(decoder.last_trace), 89)
        self.assertEqual(decoder.last_gate_trace, (1, 2, 3, 4))
        all_a = [p for n,p in decoder.named_parameters() if n.endswith('.a')]
        self.assertEqual(len({p.data_ptr() for p in all_a}), 385)
        self.assertFalse(torch.equal(all_a[0], all_a[84]))
        for phase in range(4):
            x = hidden[2*phase:2*phase+2]
            kw = decoder.setup(x, mask[2*phase:2*phase+2])
            for index in range(13): x = decoder.layers[index](x, **kw)
            def explicit(index, x, adapters):
                # Independent effective-weight construction, no production block().
                weights = {}
                for part, name in TARGETS:
                    adapter = adapters[part+'__'+name]
                    weights[part+'.'+name+'.weight'] = getattr(getattr(decoder.layers[index],part),name).weight + 2*adapter.b@adapter.a
                return torch.func.functional_call(decoder.layers[index], weights, (x,), kw)
            for round_id in range(phase+1):
                previous = x
                for index in range(13,25): x = explicit(index, x, decoder.loop_loras[round_id][index-13])
                g = torch.sigmoid(torch.nn.functional.linear(torch.cat([x,previous],-1),decoder.shared_gate.linear.weight,decoder.shared_gate.linear.bias))
                x = g*x + (1-g)*previous
            for index in range(25,32):
                x = explicit(index,x,decoder.step_loras[index-25]) if phase<3 else decoder.layers[index](x,**kw)
            oracle = decoder.norm(x)
            torch.testing.assert_close(joint[phase], oracle, rtol=2e-5, atol=2e-6)
            gj = torch.autograd.grad(joint[phase][:,:5].square().sum(), hidden, retain_graph=True)[0]
            go = torch.autograd.grad(oracle[:,:5].square().sum(), hidden, retain_graph=True)[0]
            torch.testing.assert_close(gj, go, rtol=3e-4, atol=2e-6)
        # Later/future/padding tokens cannot change earlier causal outputs.
        altered = hidden.detach().clone()
        altered[:,4:] += 5
        changed = decoder.forward_joint(altered,mask,2)
        for a,b in zip(joint,changed): torch.testing.assert_close(a[:,:4],b[:,:4],rtol=2e-5,atol=2e-6)

    def test_eager_and_sdpa_joint_loss_and_all_parameter_gradients_agree(self):
        wrapped,batch=self.batch()
        wrapped.eval()
        wrapped.audio_lm.text_model.model.config._attn_implementation='eager'
        eager=wrapped(batch)
        eager.backward()
        gradients={n:p.grad.clone() for n,p in wrapped.named_parameters() if p.requires_grad}
        wrapped.zero_grad(set_to_none=True)
        wrapped.audio_lm.text_model.model.config._attn_implementation='sdpa'
        sdpa=wrapped(batch)
        sdpa.backward()
        torch.testing.assert_close(eager,sdpa,atol=1e-6,rtol=1e-5)
        for name,p in wrapped.named_parameters():
            if p.requires_grad:torch.testing.assert_close(p.grad,gradients[name],atol=2e-6,rtol=3e-4,msg=name)

    def test_zero_init_native_parameters_and_production_adapter_inventory(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        config = LlamaConfig(hidden_size=960, intermediate_size=2560,num_hidden_layers=32,vocab_size=34111,
            num_attention_heads=15,num_key_value_heads=5,use_cache=False,tie_word_embeddings=True)
        config._attn_implementation='eager'
        with torch.device('meta'): native=LlamaForCausalLM(config)
        # Meta inventory avoids allocating production weights, and checks shapes.
        decoder=RecurrentDecoder(native.model)
        self.assertEqual(sum(p.numel() for p in decoder.loop_loras.parameters()),6512640)
        self.assertEqual(sum(p.numel() for p in decoder.step_loras.parameters()),949760)
        self.assertEqual(sum(p.numel() for p in decoder.shared_gate.parameters()),1844160)
        small,_ = self.batch()
        d=small.audio_lm.text_model.model.model
        self.assertTrue(all(torch.count_nonzero(p)==0 for n,p in d.named_parameters() if n.endswith('.b')))
        for bank in d.loop_loras:
            for index, adapters in enumerate(bank,13):
                for part,name in TARGETS:
                    self.assertIsNot(getattr(getattr(d.layers[index],part),name).weight, adapters[part+'__'+name].a)

    def test_real_production_width_15_by_5_gqa_lora_forward_backward(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRotaryEmbedding
        from samsone356m_cot3_l14_25x4_lora.recurrent import bank
        config=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=32,vocab_size=34111,
            num_attention_heads=15,num_key_value_heads=5,use_cache=False,tie_word_embeddings=True)
        config._attn_implementation='sdpa'
        with torch.device('meta'): native=LlamaForCausalLM(config)
        decoder=RecurrentDecoder(native.model)
        decoder.layers[13]=LlamaDecoderLayer(config,layer_idx=13)
        decoder.rotary_emb=LlamaRotaryEmbedding(config)
        adapters=bank(decoder.layers[13])
        with torch.no_grad():
            for name,p in adapters.named_parameters():
                if name.endswith('.b'):p.normal_(std=.001)
        hidden=torch.randn(2,7,960,requires_grad=True)
        mask=torch.ones(2,7)
        kw=decoder.setup(hidden,mask)
        got=decoder.block(13,hidden,kw,adapters)
        weights={part+'.'+name+'.weight':getattr(getattr(decoder.layers[13],part),name).weight+
                 2*adapters[part+'__'+name].b@adapters[part+'__'+name].a for part,name in TARGETS}
        expected=torch.func.functional_call(decoder.layers[13],weights,(hidden,),kw)
        torch.testing.assert_close(got,expected,atol=1e-6,rtol=1e-5)
        got.square().mean().backward()
        for name,p in [*decoder.layers[13].named_parameters(),*adapters.named_parameters()]:
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
            self.assertGreater(float(p.grad.abs().sum()),0,name)

    def test_adamw_second_step_lora_a_learns_checkpoint_and_rejections(self):
        wrapped,batch=self.batch()
        wrapped.eval()
        g=contract.geometry(5,2,1,2)
        optimizer=preflight.build_optimizer(wrapped,g)
        contract_value={'recipe':contract.RECIPE,'geometry':g,'code':contract.code_identity()}
        frozen=model.frozen_digest(wrapped)
        wrapped(batch).backward()
        first_a=[p.grad.clone() for n,p in wrapped.named_parameters() if '.loop_loras.' in n and n.endswith('.a')]
        self.assertTrue(all(torch.count_nonzero(x)==0 for x in first_a))
        optimizer.step()
        for group in optimizer.param_groups: group['lr']=contract.lr_at(1,g,group['lr_group'])
        saved=copy.deepcopy(checkpoint.payload(wrapped,optimizer,contract_value,1,[checkpoint.rng_state(torch.device('cpu'))]*2,frozen))
        path=self.folder/'model.ckpt'
        checkpoint.save(path,saved)
        self.assertEqual(checkpoint.validate(torch.load(path,weights_only=True),wrapped,optimizer,contract_value),1)
        for kind in ('schema','route','lambda','inventory','nan','frozen','moment','bank'):
            bad=copy.deepcopy(saved)
            if kind=='schema': bad['schema_version']=3
            if kind=='route': bad['route']='old'
            if kind=='lambda':
                bad['contract']['recipe']['process_supervision_weight']=.1
                bad['contract_sha256']=contract.digest(bad['contract'])
            if kind=='inventory': bad['optimizer_inventory'][0][0]['name']='wrong'
            if kind=='nan': next(iter(bad['state_dict'].values())).flatten()[0]=float('nan')
            if kind=='frozen': bad['state_dict']['audio_lm.sep_token'].add_(1)
            if kind=='moment': next(iter(bad['optimizer']['state'].values()))['exp_avg'].add_(float('nan'))
            if kind=='bank': del bad['state_dict'][next(n for n in bad['state_dict'] if '.loop_loras.3.' in n)]
            with self.subTest(kind=kind),self.assertRaises(ValueError): checkpoint.validate(bad,wrapped,optimizer,contract_value)
        optimizer.zero_grad(set_to_none=True)
        wrapped(batch).backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for n,p in wrapped.named_parameters() if '.loop_loras.' in n and n.endswith('.a')),0)
        self.assertEqual(model.frozen_digest(wrapped),frozen)

    def test_geometry_lr_full_coverage_and_parent_unchanged(self):
        g=contract.geometry(570701)
        self.assertEqual((g['steps_per_epoch'],g['total_steps'],g['warmup_steps'],g['last_update_rows']),(8918,17836,892,13))
        self.assertEqual(g['checkpoint_steps'],[4459,8918,13377,17836])
        for name,limits in contract.LR_GROUPS.items():
            self.assertEqual(contract.lr_at(0,g,name),limits['min_lr'])
            self.assertEqual(contract.lr_at(891,g,name),limits['max_lr'])
            self.assertEqual(contract.lr_at(17835,g,name),limits['min_lr'])
        for count in (1,7,8,9,127,128,129,570701):
            geometry=contract.geometry(count)
            order=train.epoch_order(count,0)
            ids=[i for u in range(geometry['steps_per_epoch']) for r in range(8)
                 for batch in train.update_indices(order,u,r,geometry) for i in batch]
            self.assertEqual(sorted(ids),list(range(count)))
        parents=json.loads((contract.PACKAGE/'parent_sources.json').read_text())['files']
        for name,expected in parents.items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),expected,name)

    def test_cpu_preflight_index_and_config_real_tiny_constructor(self):
        f,generation,_,index=self.fixture(129,unmapped_indices=(0,128))
        from transformers import LlamaConfig
        init=self.folder/'initial.ckpt'
        bundle=tiny_bundle(self.token_dir)
        torch.save({'state_dict':bundle[0].state_dict()},init)
        bundle[2]['checkpoint_sha256']=contract.identity(init)['sha256']
        args=SimpleNamespace(data_dir=generation,audio_reference_dir=f.output,text_model_dir=str(self.token_dir),
            checkpoint=init,whisper_dir=str(ROOT/'code/RSmol/samsone_stage1/assets/whisper-tiny'),
            index_cache_root=self.folder/'preflight-cache',output_root=self.folder/'new-output',
            config_output=self.folder/'admission.json',resume_checkpoint=None,stage_workers=2,loader_workers=2)
        with patch.object(model,'build',return_value=bundle),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no preflight decode')):
            result=preflight.prepare(args)
        self.assertEqual(result['status'],'READY_FOR_GPU')
        self.assertEqual(result['contract']['geometry']['rows'],127)
        self.assertEqual(result['contract']['geometry']['total_steps'],4)
        self.assertEqual(result['audio_mapping']['input_rows'],129)
        self.assertEqual(result['audio_mapping']['dropped_unmapped_rows'],2)
        self.assertEqual(result['contract']['geometry']['accumulation'],8)
        self.assertEqual(contract.load_sealed(args.config_output)['audio_reference_dir'],str(f.output.resolve()))

    def test_two_real_gloo_ranks_joint_updates_mid_epoch_and_boundary_resume(self):
        f,generation,_,index=self.fixture(11,unmapped_indices=(0,10))
        seal=data.verify_index(index)
        g=contract.geometry(9,2,2,2) # eight rows then one; second rank empty in tail.
        ct={'recipe':contract.RECIPE,'code':contract.code_identity(),'geometry':g,
            'index_seal':seal['seal_sha256'],'dataset_seal':seal['binding']['dataset_seal']}
        config={'contract':ct,'index_dir':str(index),'data_dir':str(generation),'audio_reference_dir':str(f.output),
            'text_model_dir':str(self.token_dir),'output_root':str(self.folder/'uninterrupted'),
            'resume_checkpoint':None,'resume_step':0,'loader_workers':2,'stage_workers':2}
        def launch(value,stop=None):
            path=self.folder/'worker_config.json'
            path.write_text(json.dumps(value),encoding='utf-8')
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
                'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
            processes,streams=[],[]
            try:
                for rank in range(2):
                    log=self.folder/f'worker_{time.time_ns()}_{rank}.log'
                    stream=log.open('wb');streams.append((stream,log))
                    command=[sys.executable,'-B','-u',str(ROOT/'tests/samsone356m_cot3_l14_25x4_lora_cpu_worker.py'),str(path)]
                    if stop is not None: command.append(str(stop))
                    processes.append(subprocess.Popen(command,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
                deadline=time.monotonic()+180
                while any(p.poll() is None for p in processes):
                    if any(p.poll() not in (None,0) for p in processes) or time.monotonic()>deadline:
                        logs='\n'.join(f'RANK {rank}:\n'+log.read_text(encoding='utf-8',errors='replace')[-18000:]
                            for rank,(_,log) in enumerate(streams))
                        self.fail('CPU worker failure/timeout; all-rank diagnostics:\n'+logs)
                    time.sleep(.1)
                for process,(_,log) in zip(processes,streams):
                    self.assertEqual(process.returncode,0,log.read_text(encoding='utf-8',errors='replace')[-18000:])
            finally:
                for process in processes:
                    if process.poll() is None: process.kill()
                    process.wait()
                for stream,_ in streams: stream.close()
        launch(config)
        final=[]
        baseline=Path(config['output_root'])/'formal'
        expected=torch.load(baseline/'checkpoints/model--step-4.ckpt',weights_only=True)
        for stop in (1,2):
            resumed=dict(config,output_root=str(self.folder/f'resumed{stop}'))
            launch(resumed,stop)
            resumed.update(resume_checkpoint=str(Path(resumed['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'),resume_step=stop)
            launch(resumed)
            run=Path(resumed['output_root'])/'formal'
            report=json.loads((run/'training_report.json').read_text())
            self.assertEqual(report['total_training_rows'],18)
            self.assertEqual(report['audio_mapping']['input_rows'],11)
            self.assertEqual(report['audio_mapping']['retained_rows'],9)
            self.assertEqual(report['audio_mapping']['dropped_unmapped_rows'],2)
            got=torch.load(run/'checkpoints/model--step-4.ckpt',weights_only=True)
            for name,tensor in expected['state_dict'].items():
                self.assertTrue(torch.equal(tensor,got['state_dict'][name]),name)
            for index,states in expected['optimizer']['state'].items():
                for name,tensor in states.items():
                    self.assertTrue(torch.equal(tensor,got['optimizer']['state'][index][name]),name)
            for a,b in zip(expected['random_state_by_rank'],got['random_state_by_rank']):
                self.assertEqual(a['python'],b['python'])
                self.assertTrue(torch.equal(a['torch'],b['torch']))
                self.assertTrue(torch.equal(a['numpy'][1],b['numpy'][1]))
            metrics=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(metrics),4)
            for row in metrics:
                v=row['losses']
                self.assertAlmostEqual(v['total'],v['La']+.01*v['Lc'],places=5)
                self.assertEqual(row['lr_used_by_group'],contract.lrs_at(row['step']-1,g))

    def test_real_bash_preview_and_single_submission_cpu_fail_zero_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=ROOT/'code/RSmol/run_samsone356m_cot3_l14_25x4_lora_3090.sh'
        preview=subprocess.run([bash,str(wrapper),'--check-args'],capture_output=True,text=True)
        self.assertEqual(preview.returncode,0,preview.stderr)
        for value in ('gpus=8','micro1 GA8','epochs2 GBS64','no_step_EOS','LoRA8_alpha16','audio_reference_dir=',
                      'La+0.01meanLc','lambda0p01_v1'):
            self.assertIn(value,preview.stdout)
        conda=self.folder/'conda with spaces/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES" > "$CPU_CAPTURE"\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for path in binaries.iterdir(): path.chmod(0o755)
        cpu,vc=self.folder/'cpu.txt',self.folder/'vc.txt'
        env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'CPU_CAPTURE':cpu.as_posix(),'VC_CAPTURE':vc.as_posix()}
        def call(*options,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),wrapper.as_posix(),'--data-dir','data with spaces','--audio-reference-dir','reference with spaces',
                '--output-dir','output with spaces',*options],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0)
        self.assertFalse(vc.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        submitted=vc.read_text().splitlines()
        self.assertEqual(submitted.count('submit'),1)
        self.assertEqual(submitted[submitted.index('-g')+1],'8')
        self.assertEqual(submitted[submitted.index('-m')+1],'256G')
        self.assertIn('reference with spaces',cpu.read_text().splitlines())
        self.assertIn('CUDA=',cpu.read_text().splitlines())
        vc.unlink()
        self.assertNotEqual(call(fail='7').returncode,0)
        self.assertFalse(vc.exists())

    def test_gpu_bash_failure_owned_cleanup(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        binaries=self.folder/'bin';binaries.mkdir()
        activate=self.folder/'conda/etc/profile.d/conda.sh';activate.parent.mkdir(parents=True)
        activate.write_text('conda() { return 0; }\n',newline='\n')
        (binaries/'python').write_text('#!/usr/bin/env bash\nif [[ "$*" == *"print(load_sealed"* ]]; then printf "%s\\n" "$OUT_ROOT"; fi\nprintf "%s\\n" "$@" >> "$CAPTURE"\n',newline='\n')
        (binaries/'torchrun').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$CAPTURE"\nexit 7\n',newline='\n')
        (binaries/'flock').write_text('#!/usr/bin/env bash\nexit 0\n',newline='\n')
        for path in binaries.iterdir():path.chmod(0o755)
        capture=self.folder/'calls'
        env={**os.environ,'RSMOL_CONDA_BASE':activate.parents[2].as_posix(),'CAPTURE':capture.as_posix(),
            'OUT_ROOT':(self.folder/'outer with spaces').as_posix()}
        result=subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
            'test',binaries.as_posix(),(contract.PACKAGE/'run.sh').as_posix(),'config with spaces'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,7,result.stderr)
        calls=capture.read_text().splitlines()
        self.assertIn('--nproc_per_node=8',calls)
        self.assertIn('samsone356m_cot3_l14_25x4_lora.train',calls)
        self.assertIn('--cleanup',calls)
        self.assertIn('--token',calls)
