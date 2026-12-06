"""One source record, three EOS-free step targets and a complete answer target."""
from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import struct
import tempfile

from mizar_s3_data_prepare.io_utils import canonical, digest, identity, iter_rows, publish, sha256_file, sync
from samsone_s2_data_prepare.audio import AudioAuditor
from audiomcq_cot3 import common as c
from audiomcq_cot3.audit import validate
from audiomcq_cot3.samsone_text import SamsoneText, normalize
from .contract import FORMAT, MAPPING_POLICY, MAX_TOKENS, code_identity, load_sealed, seal_json
from .dataset_source import verify_dataset, audio_lookup, historical_audio_lookup


def native_tokenizer(path):
    from transformers import AutoTokenizer
    from types import SimpleNamespace
    from .initialization import validate_assets
    validate_assets(SimpleNamespace(text_model_dir=str(path)))
    from samsone_stage1.runtime import tokenizer_contract
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer_contract(tokenizer)
    if tokenizer.chat_template or tokenizer.encode('', add_special_tokens=True):
        raise ValueError('native base tokenizer required')
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id != 0 or tokenizer.eos_token_id != 0 or tokenizer.padding_side != 'right':
        raise ValueError('native EOS/PAD0 and right padding required')
    return tokenizer


def encode_record(row, codec):
    validate(row, row.get('source_dataset'))
    if row.get('cot3_status') != 'OK' or len(row.get('cot_steps', [])) != 3:
        raise ValueError('only OK rows with three steps enter training')
    key = row['origin']['source']['sample_key']
    question = row['question'] + ' ' + ' '.join(f'{letter}) {option}' for letter, option in zip('abcd', row['choices']))
    first = codec.tokenizer.encode(normalize(question) + ' answer: ', add_special_tokens=False).ids
    prompt = [codec.reverse[token] for token in first]
    if not prompt or 0 in prompt:
        raise ValueError('invalid native question/options tokens: ' + key)
    targets = []
    for stage, step in zip(c.STAGES, row['cot_steps']):
        expected = dict(stage=stage, **codec.truncate(step['original_generated_text']))
        if step != expected or not 1 <= step['tokens'] <= 60 or 0 in step['token_ids']:
            raise ValueError('saved step differs from native tokenizer/60-token contract: ' + key)
        targets.append(step['token_ids'])
    answer = codec.truncate(row['answer'])  # Mapping/normalization validation only; do not cap the answer.
    ids = codec.tokenizer.encode(answer['normalized_full_text'], add_special_tokens=False).ids
    answer_ids = [codec.reverse[token] for token in ids] + [0]
    targets.append(answer_ids)
    views = [dict(post=prompt + target, response=[0] * len(prompt) + [1] * len(target)) for target in targets]
    if any(52 + len(view['post']) > MAX_TOKENS for view in views):
        raise ValueError('native 500-token bound exceeded; no truncation: ' + key)
    return dict(sample_key=key, source_dataset=row['source_dataset'], metadata_sha256=digest(row),
                pre=[], views=views, target_lengths=[len(t) for t in targets])


def verify_index(root, binding=None):
    root = Path(root)
    seal = load_sealed(root / 'index.json')
    if (seal.get('status') != 'PASS' or seal.get('binding', {}).get('training_data_format') != FORMAT or
            (binding is not None and seal['binding'] != binding)):
        raise ValueError('index belongs to another data/tokenizer/code contract')
    if set(seal['files']) != {'records.jsonl', 'offsets.u64', 'audio_audit.jsonl', 'dropped_unmapped.jsonl'}:
        raise ValueError('invalid index inventory')
    summary = seal.get('audio_mapping', {})
    counts = [summary.get(key) for key in ('input_rows', 'retained_rows', 'dropped_unmapped_rows')]
    if (seal['binding'].get('audio_mapping_policy') != MAPPING_POLICY or
            any(type(n) is not int or n < 0 for n in counts) or
            counts[1] <= 0 or counts[0] != counts[1] + counts[2] or seal['rows'] != counts[1] or
            sum(seal['source_counts'].values()) != counts[1] or
            sum(summary.get('retained_by_mapping', {}).values()) != counts[1] or
            sum(summary.get('dropped_source_counts', {}).values()) != counts[2]):
        raise ValueError('invalid audio mapping filter coverage')
    for name, expected in seal['files'].items():
        path = root / name
        if path.stat().st_size != expected['bytes'] or sha256_file(path) != expected['sha256']:
            raise ValueError('index artifact changed: ' + name)
    if (root / 'offsets.u64').stat().st_size != (seal['rows'] + 1) * 8:
        raise ValueError('wrong index offset count')
    return seal


def build_index(data_dir, text_dir, cache_root, audio_reference_dir):
    native_tokenizer(text_dir)  # Strict full360M config/BPE before consuming saved step IDs.
    source = verify_dataset(data_dir, audio_reference_dir)
    codec = SamsoneText(text_dir)
    tokens = {p.name: sha256_file(p) for p in sorted(Path(text_dir).glob('*.json'))}
    binding = dict(training_data_format=FORMAT, audio_mapping_policy=MAPPING_POLICY, dataset_seal=source['seal_sha256'],
                   dataset_dir=str(Path(data_dir).resolve()), audio_reference_dir=str(Path(audio_reference_dir).resolve()),
                   tokenizer_files=tokens, code=code_identity())
    cache = Path(cache_root).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / digest(binding)
    if target.exists():
        cached = verify_index(target, binding)
        print(json.dumps(dict(event='COT3_INDEX_REUSED', index_dir=str(target), **cached['audio_mapping'])), flush=True)
        return target
    lock = target.with_suffix('.lock')
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    stage = Path(tempfile.mkdtemp(prefix=target.name + '.building-', dir=cache))
    try:
        mapping, auditor = audio_lookup(audio_reference_dir), AudioAuditor()
        historical = historical_audio_lookup(source['historical_audio_audit'])
        methods = {}
        count, scanned, dropped, sources, dropped_sources, probes, longest, seen = 0, 0, 0, {}, {}, {}, 0, set()
        with (stage / 'records.jsonl').open('wb') as records, (stage / 'offsets.u64').open('wb') as offsets, \
                (stage / 'dropped_unmapped.jsonl').open('w', encoding='utf-8', newline='\n') as exclusions:
            for source_index, row in enumerate(iter_rows(Path(data_dir) / 'manifest.jsonl')):
                item = encode_record(row, codec)
                if item['sample_key'] in seen:
                    raise ValueError('duplicate generated source row: ' + item['sample_key'])
                seen.add(item['sample_key'])
                scanned += 1
                key = row['source_dataset'], row['audio_path']
                resolved = mapping.get(key)
                method = 'sealed_provenance'
                if resolved is None:
                    resolved = historical.get(key[1])
                    method = 'historical_audit'
                if resolved is None:
                    dropped += 1
                    dropped_sources[key[0]] = dropped_sources.get(key[0], 0) + 1
                    exclusions.write(canonical(dict(sample_key=item['sample_key'], source_manifest_index=source_index,
                        source_dataset=key[0], id=row['id'], audio_path=key[1],
                        reason='no_exact_sealed_audio_mapping', metadata_sha256=item['metadata_sha256'])) + '\n')
                else:
                    audio = auditor.check(resolved)
                    item.update(row_index=count, path=audio['resolved_path'], stat=audio['stat'], audio_mapping_method=method)
                    methods[method] = methods.get(method, 0) + 1
                    offsets.write(struct.pack('<Q', records.tell()))
                    records.write((canonical(item) + '\n').encode('utf-8'))
                    sources[item['source_dataset']] = sources.get(item['source_dataset'], 0) + 1
                    probes.setdefault(item['source_dataset'], count)
                    longest = max(longest, *(52 + len(v['post']) for v in item['views']))
                    count += 1
                if scanned % 10000 == 0:
                    print(f'[cot3-index] scanned={scanned}/{source["rows"]} retained={count} dropped_unmapped={dropped}; audio stat only', flush=True)
            offsets.write(struct.pack('<Q', records.tell()))
            sync(records)
            sync(offsets)
            sync(exclusions)
        with (stage / 'audio_audit.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
            for entry in auditor.cache.values():
                handle.write(canonical(entry) + '\n')
            sync(handle)
        if scanned != source['rows'] or scanned != count + dropped or verify_dataset(data_dir, audio_reference_dir)['seal_sha256'] != source['seal_sha256']:
            raise ValueError('generated dataset changed or count mismatch')
        summary = dict(input_rows=scanned, retained_rows=count, dropped_unmapped_rows=dropped,
                       dropped_source_counts=dropped_sources, retained_by_mapping=methods,
                       historical_audit=source['historical_audio_audit'])
        if not count:
            print(json.dumps(dict(event='COT3_INDEX_EMPTY', **summary)), flush=True)
            raise ValueError('no trainable rows remain after filtering unmapped audio; see ' + str(stage / 'dropped_unmapped.jsonl'))
        auditor.recheck()
        if codec.identity != SamsoneText(text_dir).identity or binding['code'] != code_identity():
            raise ValueError('tokenizer/code changed during indexing')
        seal_json(stage / 'index.json', dict(status='PASS', binding=binding, rows=count, source_counts=sources,
            audio_mapping=summary,
            probe_rows=probes, max_sequence_tokens=longest, step_eos=False, answer_eos=True,
            decode_status='NOT_CHECKED', files={name: dict(bytes=(stage / name).stat().st_size, sha256=sha256_file(stage / name))
            for name in ('records.jsonl', 'offsets.u64', 'audio_audit.jsonl', 'dropped_unmapped.jsonl')}))
        verify_index(stage, binding)
        publish(stage, target)
        print(json.dumps(dict(event='COT3_INDEX_COMPLETE', index_dir=str(target), **summary)), flush=True)
        return target
    finally:
        lock.unlink()


class Records:
    def __init__(self, root):
        root = Path(root)
        self.seal = load_sealed(root / 'index.json')
        self.offsets = (root / 'offsets.u64').read_bytes()
        self.handle = (root / 'records.jsonl').open('rb')
        self.mapping = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)

    def __len__(self):
        return self.seal['rows']

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        start, end = struct.unpack_from('<QQ', self.offsets, index * 8)
        return json.loads(self.mapping[start:end])

    def close(self):
        self.mapping.close()
        self.handle.close()


class AudioDataset:
    def __init__(self, records, instance, stage_root=None):
        self.records, self.instance = records, instance
        self.stage_root, self.local = Path(stage_root) if stage_root else None, False

    def __getitem__(self, index):
        import torch
        from samsone_stage1.audio import load_audio
        from .staging import local_name
        item = self.records[index]
        path = self.stage_root / local_name(item['path']) if self.local else Path(item['path'])
        try:
            before = AudioAuditor.stat(path)[1] if self.local else AudioAuditor.verify_saved_stat(path, item['stat'])
            if before['bytes'] != item['stat']['bytes']:
                raise ValueError('local staged file length differs')
            wave = load_audio(path, sample_rate=16000)
            after = AudioAuditor.stat(path)[1] if self.local else AudioAuditor.verify_saved_stat(path, item['stat'])
            if before != after:
                raise ValueError('audio replaced during decoding')
            wave, mask = self.instance.to_mono(wave, torch.ones_like(wave))
            wave, mask = self.instance.crop_or_pad(wave, mask)
            return item, self.instance.feature_extractor(wave, mask)
        except Exception as error:
            raise RuntimeError(f'audio load failed: sample_key={item["sample_key"]} row={index} path={path}: {error}') from error


def collate(items, tokenizer):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
    rows, features = zip(*items)
    views = []
    for phase in range(4):
        views.append(dict(post_audio_tokens_batch=tokenizer.pad([dict(input_ids=r['views'][phase]['post']) for r in rows],
                          padding=True, return_tensors='pt'), response_mask_batch=pad_sequence(
                          [torch.tensor(r['views'][phase]['response']) for r in rows], batch_first=True, padding_value=0)))
    return dict(audio_features_batch={k: torch.cat([x[k] for x in features]) for k in features[0]},
                metadata_batch={AUDIO_TO_SAMPLE_ASSIGNMENT_KEY: torch.arange(len(rows))},
                pre_audio_tokens_batch=dict(input_ids=torch.empty(len(rows), 0, dtype=torch.long),
                    attention_mask=torch.empty(len(rows), 0, dtype=torch.long)), views=views)
