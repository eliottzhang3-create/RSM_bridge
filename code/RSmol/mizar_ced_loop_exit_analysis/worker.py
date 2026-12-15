"""One GPU, one exact checkpoint, all 2000 questions and its approved branches."""
import argparse
from collections import Counter
import importlib
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from . import config, dataset, engine, reports, scoring, storage, training_sources


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--target', required=True, choices=tuple(config.TARGETS))
    result.add_argument('--output-root', type=Path, default=config.OUTPUT)
    result.add_argument('--route-base', type=Path)
    result.add_argument('--mmau-dir', type=Path, default=config.REMOTE/'data/MMAU_test_mini')
    result.add_argument('--mmar-dir', type=Path, default=config.REMOTE/'data/MMAR')
    for name in ('mmau-metadata', 'mmau-parquet', 'mmau-audio-root', 'mmau-scorer',
                 'mmar-metadata', 'mmar-audio-root', 'mmar-scorer'):
        result.add_argument('--'+name, type=Path)
    result.add_argument('--check-args', action='store_true')
    return result


def preflight(args):
    spec = config.binding(args.target, args.route_base)
    required = [spec['checkpoint'], spec['runtime_config'], spec['route_root']/'contract.py',
                spec['route_root']/'models/mellow.py', spec['route_root']/'data/fixed20.py',
                spec['route_root']/'data/audiotext_dataset.py']
    for benchmark in ('mmau', 'mmar'):
        a = dataset.paths(args, benchmark)
        required.extend((a.metadata_json, a.evaluation_script))
        if benchmark == 'mmau':
            required.append(a.parquet)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing required checkpoint/runtime/bundled source or dataset. '
            'Sync the complete analysis package listed in sync_files.txt:\n'+'\n'.join(missing))
    spec['training_sources_audit'] = training_sources.validate_runtime(spec)
    return spec


def sources(spec):
    # LF-normalized text identity survives Git checkout newline conversion.
    names = ('evaluate_mizar_s1_ced_benchmark.py', 'evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py',
        'evaluate_mmar_5_10x2_5_mesh_mellow.py', 'mizar_s1_ced_eval_runtime.py',
        'mizar_s1_ced_recursive_eval_runtime.py', 'mizar_s1_ced_recursive_mesh_eval_runtime.py')
    paths = [config.ROOT/'scripts'/name for name in names]
    paths.extend((config.ROOT/'recursive_model_5_10_5.py', config.ROOT/'recursive_model_5_10x2_5_mesh.py',
                  config.ROOT/'run_mizar_ced_loop_exit_analysis_3090.sh'))
    paths.extend(p for p in config.PACKAGE.iterdir() if p.suffix in ('.py', '.sh', '.json'))
    # All three exact routes belong to the shared analysis delivery. Include the
    # complete snapshot for every target so cross-model source identity agrees.
    paths.extend(training_sources.source_paths())
    paths.extend(spec['route_root'].rglob('*.py'))
    result = {}
    import hashlib
    for path in sorted(set(paths)):
        result[path.relative_to(config.ROOT).as_posix() if path.is_relative_to(config.ROOT) else str(path)] = (
            hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest())
    return result


def load_runtime(spec):
    dataset.reference()  # Add the established scripts import root, without patching it.
    training_sources.activate()
    adapter = importlib.import_module(spec['adapter'])
    args = SimpleNamespace(checkpoint=spec['checkpoint'], runtime_config=spec['runtime_config'],
        route_root=spec['route_root'], expected_step=17313, expected_geometry=(8, 8, 4),
        eval_variant=spec['variant'])
    if spec['family'] != 'base':
        return adapter.load_runtime(args)
    # Original baseline adapter copied into model dtype before .float(). Build
    # FP32 destinations first, just like the existing recurrent strict loaders.
    import random
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('this worker requires one scheduler-assigned CUDA GPU')
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    torch.cuda.manual_seed_all(config.SEED)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    modules = adapter.import_training_route(args.route_root)
    route = modules['contract']
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    contract = adapter.validate_checkpoint(saved, storage.read_json(args.runtime_config), route, 17313, (8, 8, 4))
    assets = adapter.audit_assets(contract)
    model = modules['models.mellow'].Mellow(audioenc_name='CEDSmall', d_in=384, d_out=576,
        text_decoder=contract['text_model_dir'], prefix_length=383, freeze_text_decoder_weights=False,
        use_pretrained_audioencoder=True, freeze_audio_encoder_weights=True,
        pretrained_audioencoder_path=contract['ced_model_dir'])
    model.float()
    state = saved['state_dict']
    ddp = all(str(k).startswith('module.') for k in state)
    if ddp:
        state = {str(k)[7:]: v for k, v in state.items()}
    elif any(str(k).startswith('module.') for k in state):
        raise ValueError('mixed DDP checkpoint key prefixes')
    model.load_state_dict(state, strict=True)
    model.to('cuda:0').eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(contract['text_model_dir'], local_files_only=True)
    tokenizer.add_special_tokens({'pad_token': '!'})
    tokenizer.padding_side = tokenizer.truncation_side = 'right'
    token_audit = route.validate_tokenizer_contract(tokenizer, tokenizer.encode(tokenizer.pad_token)[0],
        model.caption_decoder.lm.get_input_embeddings().num_embeddings)
    text = modules['data.audiotext_dataset'].AudioTextDataset.__new__(modules['data.audiotext_dataset'].AudioTextDataset)
    text.tokenizer = tokenizer
    audit = {'status': 'PASS', 'strict_state_dict': True, 'contract_sha256': saved['contract_sha256'],
        'training_route': saved['route_variant'], 'checkpoint_step': saved['total_step'],
        'training_geometry': contract['geometry'], 'assets': assets, 'tokenizer': token_audit,
        'float32_destinations_before_strict_load': True, 'ddp_prefix_normalized': ddp}
    return model, tokenizer, torch.device('cuda:0'), text, modules['data.fixed20'], audit, modules


def model_digest(model):
    import hashlib
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        result.update(name.encode())
        result.update(str((tuple(value.shape), str(value.dtype))).encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def environment():
    import importlib.metadata
    import torch
    versions = {}
    for name in ('torch', 'transformers', 'numpy', 'torchaudio', 'soundfile', 'pyarrow'):
        versions[name] = importlib.metadata.version(name)
    return {'python': sys.version, 'packages': versions, 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0),
        'attention': 'recorded_loaded_LM_config', 'tf32': False}


def run(args):
    import os
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    started, claimed = time.monotonic(), False
    output = args.output_root/args.target
    report = {'status': 'FAILED', 'schema': config.SCHEMA, 'target': args.target,
              'expected_questions': 2000, 'expected_readouts': config.TARGETS[args.target]['readouts']}
    with storage.lock(output):
        try:
            spec = preflight(args)
            original_sources = sources(spec)
            checkpoint = storage.file_identity(spec['checkpoint'])
            runtime_identity = storage.file_identity(spec['runtime_config'])
            data = dataset.prepare(args)
            runtime = load_runtime(spec)
            runtime[5]['training_sources'] = spec['training_sources_audit']
            import torch
            model, lm = runtime[0], runtime[0].caption_decoder.lm
            if (any(m.training for m in model.modules()) or any(p.dtype != torch.float32 for p in model.parameters())
                    or lm.config.hidden_size != 576 or lm.config.vocab_size != 49152
                    or len(lm.model.layers) != (30 if spec['family'] == 'base' else 20)):
                raise ValueError('loaded production model shape/eval/dtype mismatch')
            if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
                raise ValueError('TF32 must remain disabled')
            identity = {'schema': config.SCHEMA, 'target': args.target, 'binding': {k: str(v) if isinstance(v, Path) else v for k, v in spec.items()},
                'protocol': config.PROTOCOL, 'checkpoint': checkpoint, 'runtime_config': runtime_identity,
                'dataset_sha256': data['dataset_sha256'], 'input_files': data['files'],
                'sources': original_sources, 'environment': environment(),
                'attention_implementation': getattr(lm.config, '_attn_implementation', None)}
            storage.claim(output, identity)
            claimed = True
            storage.write_json(output/'analysis_report.json', {**report, 'status': 'RUNNING'})
            manifest_path = output/'input_manifest.json'
            if manifest_path.exists() and storage.read_json(manifest_path) != data:
                raise ValueError('saved input manifest changed')
            storage.write_json(manifest_path, data)
            rows = storage.journal(output/'questions.jsonl', recover=True)
            completed = reports.coverage(rows, args.target, data)
            before = model_digest(model)
            report.update(model_audit=runtime[5], parameter_buffer_sha256_before=before,
                          resumed_questions=len(completed), native_equivalence_checks=[])
            new_rows = 0
            for benchmark in ('mmau', 'mmar'):
                for record, sample in dataset.samples(args, benchmark, runtime, data['records'][benchmark], completed):
                    report['current_question'] = record['key']
                    prefix, enriched = dataset.prefix(runtime, record, sample)
                    with torch.inference_mode():
                        logits, evidence = engine.readouts(lm, prefix, spec['family'])
                        # Verify the native full path at startup, the first 3 and final row of each benchmark.
                        check = None
                        if spec['family'] != 'base' and (new_rows == 0 or record['row_index'] < 3 or record['row_index'] == 999):
                            name = 'mesh_t2' if spec['family'] == 'mesh' else 'recursive_t2'
                            check = engine.check_native(lm, prefix, logits[name], spec['family'])
                        values = {name: {**scoring.from_logits(enriched, vector), 'execution': evidence[name]}
                                  for name, vector in logits.items()}
                    row = {**enriched, 'schema': config.SCHEMA, 'target': args.target,
                           'readouts': values, 'native_equivalence': check}
                    reports.validate_row(row, args.target)
                    storage.append(output/'questions.jsonl', row)
                    rows.append(row)
                    completed.add(row['key'])
                    new_rows += 1
                    if new_rows % 10 == 0 or len(completed) == 2000:
                        print(json.dumps({'event': 'LOOP_EXIT_PROGRESS', 'target': args.target,
                            'completed': len(completed), 'last_key': row['key']}), flush=True)
                    del prefix, logits
            if len(completed) != 2000:
                raise ValueError(f'incomplete question coverage: {len(completed)}/2000')
            reports.coverage(rows, args.target, data)
            if sources(spec) != original_sources:
                raise ValueError('analysis/training source changed during execution')
            for item in [checkpoint, runtime_identity, *data['files']]:
                storage.verify_file(item)
            after = model_digest(model)
            if after != before:
                raise ValueError('model parameters or persistent buffers changed during analysis')
            reports.write_target(output, rows, args.target)
            if sources(spec) != original_sources:
                raise ValueError('source changed during final summarization')
            report.update(status='PASS', questions=2000, readout_decisions=2000*len(spec['readouts']),
                questions_by_benchmark=dict(Counter(r['benchmark'] for r in rows)),
                unmapped_gold_by_benchmark={b: sum(r['benchmark'] == b and r['gold_index'] is None for r in rows) for b in ('mmau', 'mmar')},
                native_equivalence_checks=[{'key': r['key'], **r['native_equivalence']} for r in rows if r['native_equivalence']],
                parameter_buffer_sha256_after=after, source_and_input_recheck='PASS',
                score_kind=config.PROTOCOL['score'])
            print(json.dumps({'event': 'LOOP_EXIT_COMPLETE', 'target': args.target,
                              'questions': 2000, 'output': str(output)}), flush=True)
        except Exception as exc:
            report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
            print(json.dumps({'event': 'LOOP_EXIT_FAILURE', **report}, default=str, ensure_ascii=False), file=sys.stderr, flush=True)
        finally:
            report['elapsed_seconds'] = time.monotonic()-started
            if claimed:
                storage.write_json(output/'analysis_report.json', report)
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    if args.check_args:
        print(json.dumps({'arguments': vars(args), 'binding': config.binding(args.target, args.route_base),
                          'protocol': config.PROTOCOL}, default=str, ensure_ascii=False, indent=2))
        return 0
    return 0 if run(args)['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
