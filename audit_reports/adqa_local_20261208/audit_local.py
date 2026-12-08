"""Read-only audit of the real local ADQA corpus; never constructs a model.

Outputs are audit artifacts only. Existing evaluation code and dataset files
are not modified. Local installed torchaudio uses the existing CPU test shim
for its unavailable compiled extension; the functional resampler is unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import sysconfig
import time
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def describe(values):
    ordered = sorted(values)
    def percentile(q):
        p = (len(ordered) - 1) * q
        lo, hi = math.floor(p), math.ceil(p)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (p - lo)
    return dict(min=ordered[0], p50=percentile(.5), p95=percentile(.95),
                max=ordered[-1]) if ordered else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=Path(r'C:\Xlance\assets\ADQA'))
    args = parser.parse_args()
    output = Path(__file__).resolve().parent
    started = time.monotonic()
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    sys.path[:0] = [str(ROOT / '.hrm_test_runtime/audio_packages'), str(ROOT / 'code/RSmol')]
    # Prevent this repository's code/ directory from shadowing stdlib code.
    spec = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib')) / 'code.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['code'] = module
    original_find_spec = importlib.util.find_spec
    with patch('importlib.util.find_spec', lambda name, *a, **kw:
               None if name == 'torchaudio.lib._torchaudio' else original_find_spec(name, *a, **kw)):
        import torchaudio
    import torch
    import numpy as np
    import soundfile as sf
    import transformers
    from transformers import AutoTokenizer
    from samsone_stage1 import common, audio
    common.offline()
    common.vendor()
    from samsone.inference.models import Samsone356M, _build_pruned_token_map
    from samsone.data.preprocessing.audio import CropOrPad, ToMono
    from samsone356m_adqa_eval import data, runtime, scoring
    from samsone356m_suffix_kv_eval import split
    torch.set_num_threads(1)

    tracked = []
    for directory in ('samsone356m_adqa_eval', 'samsone356m_suffix_kv_eval',
                      'samsone356m_eval', 'samsone356m_s2_eval', 'samsone_stage1'):
        tracked.extend(p for p in (ROOT / 'code/RSmol' / directory).rglob('*')
                       if p.is_file() and p.suffix in ('.py', '.json', '.sh'))
    tracked += [ROOT / 'code/RSmol/scripts' / name for name in
                ('evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py',
                 'evaluate_mmar_5_10x2_5_mesh_mellow.py')]
    source_before = {p.relative_to(ROOT).as_posix(): digest(p) for p in tracked}
    root = args.dataset_dir.resolve()
    metadata = root / 'eval.jsonl'
    before_metadata = digest(metadata)
    raw = metadata.read_bytes()
    records, json_errors = [], []
    for line, text in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        try:
            records.append((line, json.loads(text)))
        except Exception as exc:
            json_errors.append(dict(line=line, error=repr(exc)))
    report = dict(scope='Real local corpus, CPU only, unchanged production functions; no weights/model/generation/GPU/jobs',
                  dataset_root=str(root), metadata_sha256=before_metadata,
                  metadata_bytes=len(raw), versions=dict(python=sys.version,
                    numpy=np.__version__, torch=str(torch.__version__),
                    soundfile=sf.__version__, libsndfile=sf.__libsndfile_version__,
                    transformers=transformers.__version__, torchaudio=torchaudio.__version__),
                  local_dependency_adapter='Disable unavailable torchaudio compiled extension detection only; functional resampling unchanged',
                  production_source_before_sha256=source_before)
    errors, empty, duplicates, gold_duplicates = [], [], [], []
    types_seen, fields, count_choices = Counter(), Counter(), Counter()
    nonfinite = []
    for line, row in records:
        try:
            data.validate_record(row)
        except Exception as exc:
            errors.append(dict(line=line, id=row.get('id'), error=str(exc), record=row))
        try:
            json.dumps(row, allow_nan=False)
        except Exception as exc:
            nonfinite.append(dict(line=line, error=repr(exc)))
        fields.update(row.keys())
        choices = row['multi_choice']
        count_choices[len(choices)] += 1
        types_seen.update(type(c).__name__ for c in choices)
        values = [data.normalized(c) for c in choices]
        blanks = [i for i, value in enumerate(values) if not value]
        if blanks:
            empty.append(dict(line=line, id=row['id'], empty_choice_indices=blanks,
                              record=row, gold_choice_indices=[i for i, v in enumerate(values)
                                if v == data.normalized(row['answer'])]))
        groups = defaultdict(list)
        for i, value in enumerate(values):
            groups[value].append(i)
        repeats = [dict(text=v, choice_indices=ii) for v, ii in groups.items() if len(ii) > 1]
        if repeats:
            duplicates.append(dict(line=line, id=row['id'], groups=repeats))
        indices = groups.get(data.normalized(row['answer']), [])
        if len(indices) > 1:
            gold_duplicates.append(dict(line=line, id=row['id'], gold_choice_indices=indices,
                                        answer=row['answer']))
    ids = [r['id'] for _, r in records]
    report['metadata'] = dict(rows=len(records), json_errors=json_errors,
        duplicate_ids=[v for v, n in Counter(ids).items() if n > 1],
        field_rows=dict(fields), nonfinite_json=nonfinite,
        choice_count_histogram=dict(sorted(count_choices.items())), choice_value_types=dict(types_seen),
        empty_slot_rows=empty, duplicate_choice_rows=len(duplicates), duplicate_choice_details=duplicates,
        duplicate_gold_rows=len(gold_duplicates), duplicate_gold_details=gold_duplicates,
        ground_truth_not_in_choices=[dict(line=line, id=r['id']) for line, r in records
            if data.normalized(r['answer']) not in [data.normalized(x) for x in r['multi_choice']]],
        current_validate_record_failures=errors)
    write(output / 'report.json', report)
    print(json.dumps(dict(phase='metadata', rows=len(records), current_failures=len(errors),
                          duplicate_choice_rows=len(duplicates), duplicate_gold_rows=len(gold_duplicates))), flush=True)

    # Deliberately do not call fail-fast data.load(): inspect all original rows,
    # including the currently rejected empty slot. iterate() uses the unchanged
    # production prompt builder, path checks and encoded-content fingerprinting.
    dataset_args = types.SimpleNamespace(dataset_dir=root, metadata_json=metadata)
    catalog, catalog_errors = [], []
    for index, (line, row) in enumerate(records):
        try:
            sample = next(data.iterate(dataset_args, [row]))
            sample['row_index'] = index
            catalog.append(data.describe(sample))
        except Exception as exc:
            catalog_errors.append(dict(line=line, id=row['id'], error=repr(exc)))
    actual_paths = {p.relative_to(root).as_posix() for p in (root / 'eval_audios').rglob('*') if p.is_file()}
    referenced_paths = {row['audio_path'] for _, row in records}
    write(output / 'encoded_audio_catalog.json',
          [dict(id=s['id'], row_index=s['row_index'], audio_path=s['audio_path'],
                audio_bytes=s['audio_bytes'], audio_source_sha256=s['audio_source_sha256']) for s in catalog])
    report['audio_catalog'] = dict(rows=len(catalog), errors=catalog_errors,
        referenced_unique_paths=len(referenced_paths), actual_files=len(actual_paths),
        missing=sorted(referenced_paths - actual_paths), unreferenced=sorted(actual_paths - referenced_paths),
        total_encoded_bytes=sum(s['audio_bytes'] for s in catalog),
        catalog_sha256=common.sha(catalog), encoded_audio_catalog_file='encoded_audio_catalog.json')

    tokenizer_path = ROOT / 'code/RSmol/samsone356m_eval/assets/smollm2-360m'
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})
    prune = {int(k): int(v) for k, v in json.loads((common.PACKAGE / 'prune_map.json').read_text()).items()}
    if _build_pruned_token_map(tokenizer) != prune:
        raise ValueError('bundled tokenizer/prune map mismatch')
    # Bind the original native functions to an uninitialized shell. This never
    # constructs or loads model parameters. Only tokenizer and config are used.
    instance = Samsone356M.__new__(Samsone356M)
    instance.device = torch.device('cpu')
    instance._original_to_pruned_token_id = {v: k for k, v in prune.items()}
    cfg = json.loads((tokenizer_path / 'config.json').read_text())
    instance.model = types.SimpleNamespace(text_model=types.SimpleNamespace(
        tokenizer=tokenizer, model=types.SimpleNamespace(config=types.SimpleNamespace(**cfg))))
    text_errors, split_errors, widths, question_tokens, token_rows = [], [], [], [], []
    unicode_rows, collapsed_choice_rows = [], []
    for row in catalog:
        try:
            norm_prompt = instance._normalise_prompt(row['prompt']) + ' answer: '
            token_ids = instance._tokenize(norm_prompt)['input_ids'][0].tolist()
            length = 52 + len(token_ids)
            if not token_ids or 0 in token_ids or length + 100 > cfg['max_position_embeddings']:
                raise ValueError('empty/EOS/context overflow')
            widths.append(length)
            token_rows.append(dict(id=row['id'], prompt_normalized=norm_prompt, prompt_token_ids=token_ids))
        except Exception as exc:
            text_errors.append(dict(id=row['id'], error=repr(exc)))
        try:
            desc = split.for_instance(instance, row['prompt'], row['question'])
            question_tokens.append(desc['question_tokens'])
        except Exception as exc:
            split_errors.append(dict(id=row['id'], error=repr(exc)))
        if any(ord(c) > 127 for c in row['prompt']):
            unicode_rows.append(row['id'])
        old = [data.normalized(c) for c in row['choices']]
        new = [data.normalized(instance._normalise_prompt(c)) for c in row['choices']]
        if len(set(new)) < len(set(old)):
            collapsed_choice_rows.append(dict(id=row['id'], choices=row['choices'], normalized_choices=new))
    runtime_audits = {}
    for key in ('delta_reentry_sigmoid0', 'full', 'original'):
        try:
            runtime_audits[key] = runtime.audit_inputs(instance, types.SimpleNamespace(model=key), catalog)
        except Exception as exc:
            runtime_audits[key] = dict(status='FAILED', error=repr(exc))
    report['text'] = dict(rows=len(catalog), tokenizer_path=str(tokenizer_path),
        tokenizer_files_sha256={p.name: digest(p) for p in tokenizer_path.iterdir() if p.is_file()},
        prune_map_sha256=digest(common.PACKAGE / 'prune_map.json'),
        context_limit=cfg['max_position_embeddings'], audio_prefix_tokens=52,
        max_new_tokens=100, text_errors=text_errors, delta_split_errors=split_errors,
        full_prompt_width=describe(widths), question_tokens=describe(question_tokens),
        native_prompt_sha256=common.sha(token_rows), runtime_audit_inputs=runtime_audits,
        non_ascii_prompt_rows=len(unicode_rows), non_ascii_prompt_ids=unicode_rows,
        newly_collapsed_choices=collapsed_choice_rows,
        probe='Real native functions/tokenizer with parameter-free shell; no generation/model load')
    print(json.dumps(dict(phase='text', rows=len(catalog), errors=len(text_errors),
        split_errors=len(split_errors), max_prompt=max(widths) if widths else None)), flush=True)

    parse_counts, parse_failures = Counter(), []
    native_gold_failures = []
    for row in catalog:
        choices = row['choices']
        cases = [('gold_text', row['answer'], data.normalized(row['answer']))]
        for i, c in enumerate(choices):
            if data.normalized(c):
                cases += [('choice_text', c, data.normalized(c)),
                          ('choice_label', chr(ord('a') + i), data.normalized(c)),
                          ('choice_label_text', f'{chr(ord("a") + i)}) {c}', data.normalized(c))]
        for kind, response, expected in cases:
            try:
                parsed = scoring.parse(response, choices)
                ok = parsed['status'] == 'RESOLVED' and data.normalized(parsed['answer']) == expected
                parse_counts[kind + ('_pass' if ok else '_mismatch')] += 1
                if not ok:
                    parse_failures.append(dict(id=row['id'], kind=kind, response=response, parsed=parsed))
            except Exception as exc:
                parse_counts[kind + '_exception'] += 1
                parse_failures.append(dict(id=row['id'], kind=kind, response=response, error=repr(exc)))
        native_gold = instance._normalise_prompt(row['answer'])
        try:
            parsed = scoring.parse(native_gold, choices)
            if parsed['status'] != 'RESOLVED' or data.normalized(parsed['answer']) != data.normalized(row['answer']):
                native_gold_failures.append(dict(id=row['id'], gold=row['answer'],
                    native_normalized_gold=native_gold, choices=choices, parsed=parsed))
        except Exception as exc:
            native_gold_failures.append(dict(id=row['id'], error=repr(exc)))
    report['scoring'] = dict(version=scoring.VERSION, synthetic_response_probe=True,
        real_model_responses=False, description='Feed real gold/all nonempty choice texts and labels to unchanged gold-blind parser; not an accuracy score',
        counts=dict(parse_counts), failures=parse_failures,
        native_normalized_gold_failures=native_gold_failures)
    write(output / 'report.json', report)
    print(json.dumps(dict(phase='scoring', counts=dict(parse_counts),
        native_normalized_gold_failures=len(native_gold_failures))), flush=True)

    # Full decoding and actual channel-wise sinc resampling, native mono and
    # crop/pad for every recording. No Whisper encoder or checkpoint is loaded.
    audio_rows, audio_errors, header_warnings = [], [], []
    to_mono, crop_pad = ToMono(), CropOrPad(480000)
    for index, row in enumerate(catalog):
        path = root / row['audio_path']
        try:
            before = path.stat()
            info = sf.info(str(path))
            # Compressed audio headers can estimate frame counts. Observe the
            # unchanged sf.read return, rather than treating estimates as exact.
            observed = {}
            original_read = sf.read
            def observe_read(*a, **kw):
                samples, rate = original_read(*a, **kw)
                observed.update(frames=len(samples), channels=samples.shape[1], rate=rate)
                return samples, rate
            with patch('soundfile.read', side_effect=observe_read):
                waveform = audio.load_audio(path, sample_rate=16000)
            expected_frames = (observed['frames'] * 16000 + observed['rate'] - 1) // observed['rate']
            if waveform.shape[0] != observed['channels'] or abs(waveform.shape[1] - expected_frames) > 1:
                raise ValueError(f'decoded/resampled shape {tuple(waveform.shape)} vs decoded source {observed}')
            actual_resampled_frames = waveform.shape[1]
            if observed['frames'] != info.frames or actual_resampled_frames != expected_frames:
                header_warnings.append(dict(id=row['id'], format=info.format, subtype=info.subtype,
                    header_frames=info.frames, decoded_frames=observed['frames'],
                    expected_resampled_frames=expected_frames,
                    actual_resampled_frames=actual_resampled_frames))
            mono, mask = to_mono(waveform, torch.ones_like(waveform))
            fixed, fixed_mask = crop_pad(mono, mask)
            if tuple(fixed.shape) != (1, 480000) or not torch.isfinite(fixed).all():
                raise ValueError('native mono/crop/pad bad shape or nonfinite')
            active = min(actual_resampled_frames, 480000)
            if fixed_mask.sum().item() != active or not torch.equal(fixed[:, :active], mono[:, :active]):
                raise ValueError('native mono/crop/pad mask/content mismatch')
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError('audio changed during audit')
            audio_rows.append(dict(id=row['id'], audio_path=row['audio_path'],
                format=info.format, subtype=info.subtype, sample_rate=info.samplerate,
                channels=info.channels, frames=info.frames, duration=info.duration,
                decoded_frames=observed['frames'], decoded_duration=observed['frames'] / observed['rate'],
                resampled_frames=actual_resampled_frames,
                peak_after_resample=float(waveform.abs().max()),
                all_zero=not bool(torch.count_nonzero(waveform)),
                rms_after_mono=float(mono.double().square().mean().sqrt()),
                cropped_samples=max(0, actual_resampled_frames - 480000),
                padded_samples=max(0, 480000 - actual_resampled_frames)))
        except Exception as exc:
            audio_errors.append(dict(id=row['id'], audio_path=row['audio_path'], error=repr(exc)))
        if (index + 1) % 250 == 0:
            print(json.dumps(dict(phase='audio', checked=index + 1,
                errors=len(audio_errors), seconds=round(time.monotonic() - started, 2))), flush=True)
    write(output / 'decoded_audio_details.json', audio_rows)
    report['audio_decode'] = dict(checked=len(catalog), passed=len(audio_rows), errors=audio_errors,
        header_only=False, full_decode=True, native_channel_resample=True,
        native_mono_crop_pad=True, whisper_features_or_model=False,
        header_or_rounding_diagnostics=header_warnings,
        header_diagnostic_policy='Use actual SoundFile decoded frames, not compressed header estimates; <=1 resampled frame rounding is diagnostic',
        sample_rate_histogram=dict(sorted(Counter(r['sample_rate'] for r in audio_rows).items())),
        channels_histogram=dict(sorted(Counter(r['channels'] for r in audio_rows).items())),
        formats=dict(Counter(r['format'] + '/' + r['subtype'] for r in audio_rows)),
        decoded_duration_seconds=describe([r['decoded_duration'] for r in audio_rows]),
        total_decoded_duration_seconds=sum(r['decoded_duration'] for r in audio_rows),
        longer_than_30s=sum(r['cropped_samples'] > 0 for r in audio_rows),
        shorter_than_30s=sum(r['padded_samples'] > 0 for r in audio_rows),
        exactly_30s=sum(r['resampled_frames'] == 480000 for r in audio_rows),
        all_zero_ids=[r['id'] for r in audio_rows if r['all_zero']],
        details_file='decoded_audio_details.json')
    source_after = {p.relative_to(ROOT).as_posix(): digest(p) for p in tracked}
    report.update(production_source_unchanged=source_before == source_after,
                  metadata_unchanged=before_metadata == digest(metadata),
                  seconds=time.monotonic() - started, dataset_modified=False,
                  model_checkpoints_loaded=False, remote_submission=False,
                  audit_status='COMPLETED_WITH_CURRENT_IMPLEMENTATION_FINDINGS')
    write(output / 'report.json', report)
    print(json.dumps(dict(status=report['audit_status'], rows=len(records),
        audio_passed=len(audio_rows), audio_errors=len(audio_errors),
        production_source_unchanged=report['production_source_unchanged'],
        seconds=round(report['seconds'], 2))), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
