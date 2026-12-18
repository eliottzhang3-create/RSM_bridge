"""Full2000 real native tokenizer offsets/regions; no audio or weights."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir', type=Path)
    parser.add_argument('--mmau', type=Path, default=Path(r'C:\Xlance\assets\MMAU-main\MMAU-main\mmau-test-mini.json'))
    parser.add_argument('--mmar', type=Path, default=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'))
    parser.add_argument('--tokenizer', type=Path, default=Path(r'C:\Xlance\assets\Mizar\Mizar159M\assets\smollm2-135m'))
    args = parser.parse_args()
    if args.dependency_dir:
        sys.path.insert(0, str(args.dependency_dir.resolve()))
    sys.path.insert(0, str(ROOT/'code/RSmol'))
    from transformers import AutoTokenizer
    from mizar_ced_loop_exit_analysis import dataset, storage
    from mizar_ced_native_slots_analysis import regions, config, artifacts, worker
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.add_special_tokens({'pad_token': '!'})
    tokenizer.padding_side = tokenizer.truncation_side = 'right'
    assert len(tokenizer) == 49152 and tokenizer.pad_token_id == 17 and tokenizer.eos_token_id == 0
    tasks, all_records = {}, {}
    for benchmark, path in (('mmau', args.mmau), ('mmar', args.mmar)):
        identity = storage.file_identity(path)
        raw = storage.read_json(path)
        if benchmark == 'mmau':
            assert identity['sha256'] == dataset.reference().mmau.MMAU_METADATA_SHA256
        assert len(raw) == 1000
        counts, underlying, boundary, eos, truncated, payload, normalized = Counter(), Counter(), 0, 0, 0, [], []
        for i, item in enumerate(raw):
            record = dataset.normalize(benchmark, item, i, i)
            text = record['prompt']+' <|endoftext|>'
            native = tokenizer.encode_plus(text=text, add_special_tokens=True,
                max_length=256, padding='max_length', truncation=True, return_tensors='pt')
            ids, mask = native['input_ids'].reshape(-1).tolist(), native['attention_mask'].reshape(-1).tolist()
            full = tokenizer.encode(text, add_special_tokens=True)
            record.update(prompt_original_token_count=len(full), prompt_truncated=len(full) > 256)
            arrays, audit = regions.build(tokenizer, record, ids, mask)
            assert audit['counts']['audio'] == 126 and audit['counts']['sep'] == 1
            assert sum(audit['counts'][name] for name in config.REGIONS[:-1]) == 383
            assert audit['counts']['decision'] == 1 and audit['counts']['options'] > 0
            if i == 731 and benchmark == 'mmau':
                assert set(arrays['option_slot_indices'][arrays['option_slot_indices'] >= 0]) == set(range(8))
            counts.update(audit['counts'])
            underlying[audit['decision_underlying_region']] += 1
            boundary += audit['counts']['boundary'] > 0
            eos += audit['eos_retained']
            truncated += audit['prompt_truncated']
            normalized.append(record)
            payload.append({'key': record['key'], 'ids': ids, 'labels': arrays['region_labels'].tolist(),
                            'option_slots': arrays['option_slot_indices'].tolist(), 'audit': audit})
        storage.verify_file(identity, full=True)
        tasks[benchmark] = {'metadata': identity, 'questions': 1000, 'region_token_counts': dict(counts),
            'decision_underlying_regions': dict(underlying), 'boundary_rows': boundary,
            'eos_retained_rows': eos, 'truncated_rows': truncated, 'regions_sha256': storage.digest(payload)}
        all_records[benchmark] = normalized
    protected = artifacts.protected_sources()
    sources = {str(p.relative_to(ROOT)): storage.file_sha(p) for p in (Path(__file__), config.PACKAGE/'regions.py')}
    report = {'status': 'PASS_LOCAL_FULL2000_NATIVE_REGIONS', 'tasks': tasks,
        'trace_keys': worker.trace_selection({'records': all_records}), 'sources': sources,
        'protected_parent_files': len(protected), 'checkpoint_audio_CUDA': 'NOT_RUN',
        'scope': 'official_metadata_order_and_real_native_tokenizer_only_no_parquet_audio_or_weights'}
    storage.write_json(ROOT/'audit_reports/mizar_ced_native_slots_inputs.json', report)
    print(report['status'], {key: item['decision_underlying_regions'] for key, item in tasks.items()}, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
