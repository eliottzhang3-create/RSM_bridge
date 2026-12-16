"""Read-only full2000 metadata/native tokenizer audit; no weights or audio."""
import argparse
import ast
from collections import Counter
import hashlib
import json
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
    from mizar_ced_loop_exit_analysis import config, dataset, scoring, storage, training_sources
    training_sources.verify()
    source_path = config.binding('base')['route_root']/'data/audiotext_dataset.py'
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    original_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'AudioTextDataset')
    method = next(node for node in original_class.body if isinstance(node, ast.FunctionDef) and node.name == 'tokenize')
    namespace = {}
    # Execute the exact pinned tokenize method without importing any audio loader.
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source_path), 'exec'), namespace)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tokenizer.add_special_tokens({'pad_token': '!'})
    tokenizer.padding_side = tokenizer.truncation_side = 'right'
    shell = type('TokenizerOnly', (), {'tokenize': namespace['tokenize']})()
    shell.tokenizer = tokenizer
    assert len(tokenizer) == 49152 and tokenizer.pad_token_id == 17 and tokenizer.eos_token_id == 0
    helper = dataset.reference()
    expected_mmau = helper.mmau.MMAU_METADATA_SHA256
    expected_mmar = helper.mmar.MMAR_HF_METADATA_SHA256 if hasattr(helper.mmar, 'MMAR_HF_METADATA_SHA256') else None
    tasks = {}
    fingerprints = []
    for benchmark, path in (('mmau', args.mmau), ('mmar', args.mmar)):
        before = storage.file_identity(path)
        if benchmark == 'mmau':
            assert before['sha256'] == expected_mmau
        if benchmark == 'mmar' and expected_mmar:
            assert before['sha256'] == expected_mmar
        rows = storage.read_json(path)
        assert len(rows) == 1000 and len({r['id'] for r in rows}) == 1000
        normalized = []
        tokens = []
        for i, raw in enumerate(rows):
            record = dataset.normalize(benchmark, raw, i, i)
            assert record['choices'] == raw['choices'] and record['original_record'] == raw
            labels, candidate_ids = dataset.candidate_tokens(tokenizer, len(record['choices']))
            actual = shell.tokenize(record['prompt'], 256)
            expected = tokenizer.encode_plus(record['prompt']+' <|endoftext|>', add_special_tokens=True,
                max_length=256, padding='max_length', truncation=True, return_tensors='pt')
            ids = actual['input_ids'].reshape(-1).tolist()
            mask = actual['attention_mask'].reshape(-1).tolist()
            assert ids == expected['input_ids'].reshape(-1).tolist() and len(ids) == len(mask) == 256
            assert len(labels) == len(candidate_ids) == len(raw['choices'])
            value = scoring.selected(record, [0. if enabled else None for enabled in record['choice_valid_mask']], 10., 4.)
            assert len(value['option_probabilities_choice']) == len(raw['choices'])
            assert (value['nll_choice'] is None) == (record['gold_index'] is None)
            normalized.append(record)
            tokens.append({'id': record['id'], 'prompt_token_ids': ids, 'candidate_labels': labels,
                           'candidate_token_ids': candidate_ids, 'prompt_attention_mask_audit_only': mask})
        assert Counter(r['group'] for r in normalized) == Counter(config.GROUPS[benchmark])
        storage.verify_file(before, full=True)
        task = {'metadata': before, 'scope': 'official_metadata_order_only_no_parquet_audio_or_checkpoint',
            'layout': dataset.option_layout(normalized), 'group_counts': dict(Counter(r['group'] for r in normalized)),
            'normalized_metadata_sha256': storage.digest(normalized), 'tokenized_inputs_sha256': storage.digest(tokens),
            'candidate_ids_by_slot_count': {str(n): dataset.candidate_tokens(tokenizer, n)[1]
                                          for n in sorted({len(r['choices']) for r in normalized})}}
        if benchmark == 'mmau':
            assert task['layout']['original_option_counts'] == {'2': 27, '4': 948, '5': 24, '8': 1}
            assert normalized[731]['id'] == '7a1dcecc-d303-4759-940b-5d02d2a8c77e'
            assert normalized[731]['gold_index'] == 3
            assert tokens[731]['candidate_labels'] == list('abcdefgh')
            task['row731'] = {'record': normalized[731], 'tokenization': tokens[731]}
        else:
            assert task['layout']['original_option_counts'] == {'2': 171, '3': 10, '4': 815, '5': 3, '6': 1}
            assert task['layout']['unmapped_gold_rows'] == 5
        tasks[benchmark] = task
        fingerprints.extend(tokens)
    source_paths = [config.PACKAGE/'dataset.py', Path(__file__), source_path]
    report = {'status': 'PASS_LOCAL_FULL2000_TEXT_INPUTS', 'questions': 2000, 'tasks': tasks,
              'tokenizer_files': [storage.file_identity(p) for p in sorted(args.tokenizer.iterdir())
                                  if p.is_file() and p.name in ('tokenizer.json', 'tokenizer_config.json',
                                                              'special_tokens_map.json', 'merges.txt', 'vocab.json')],
              'native_tokenize_method_sha256': hashlib.sha256(ast.dump(method, include_attributes=False).encode()).hexdigest(),
              'source_sha256': {p.relative_to(ROOT).as_posix(): storage.file_sha(p) for p in source_paths},
              'all_tokenized_inputs_sha256': storage.digest(fingerprints),
              'checkpoint_audio_decode_CUDA': 'NOT_RUN'}
    storage.write_json(ROOT/'audit_reports/mizar_ced_loop_exit_analysis_official_inputs.json', report)
    print(json.dumps({'status': report['status'], 'questions': 2000,
        'option_counts': {task: item['layout']['original_option_counts'] for task, item in tasks.items()},
        'unmapped': {task: item['layout']['unmapped_gold_rows'] for task, item in tasks.items()}}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
