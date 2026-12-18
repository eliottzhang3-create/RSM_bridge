"""One model per process; native two-pass observation on the allocated GPU."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from mizar_ced_loop_exit_analysis import config as parent_config, dataset, engine as parent_engine
from mizar_ced_loop_exit_analysis import reports as parent_reports, scoring, storage, worker as parent
from . import artifacts, config, observer, regions


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--target', choices=('all', *config.TARGETS), default='all')
    result.add_argument('--output-root', type=Path, default=config.OUTPUT)
    template = parent.parser()
    for action in template._actions:
        if action.dest in ('help', 'target', 'output_root', 'check_args'):
            continue
        result.add_argument(*action.option_strings, type=action.type, default=action.default)
    result.add_argument('--check-args', action='store_true')
    return result


def forwarded(args, target):
    values = ['--target', target]
    for key, value in vars(args).items():
        if key not in ('target', 'check_args') and value is not None:
            values.extend(['--'+key.replace('_', '-'), str(value)])
    return values


def preflight(args):
    if args.target not in config.TARGETS:
        raise ValueError('preflight requires one exact target')
    artifacts.protected_sources()
    return parent.preflight(args)


def source_identity(spec):
    values = parent.sources(spec)
    for path in list(config.PACKAGE.glob('*.py'))+list(config.PACKAGE.glob('*.sh'))+list(config.PACKAGE.glob('*.json'))+[
            config.ROOT/'run_mizar_ced_native_slots_analysis_3090.sh']:
        values[path.relative_to(config.ROOT).as_posix()] = hashlib.sha256(
            path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return values


def trace_selection(manifest):
    keys = []
    for benchmark in ('mmau', 'mmar'):
        records = manifest['records'][benchmark]
        ranked = sorted(records, key=lambda r: hashlib.sha256(f'{config.SEED}:{r["key"]}'.encode()).hexdigest())
        keys.extend(r['key'] for r in ranked[:config.TRACE_PER_BENCHMARK])
    return keys


class SilencePrefix:
    def __init__(self, runtime):
        self.runtime, self.audio, self.encoder_calls = runtime, None, 0

    def native(self, record):
        import torch
        model, _tokenizer, device, text = self.runtime[:4]
        inputs = text.tokenize(record['prompt'], 256)
        zeros = torch.zeros((1, 320000), device=device, dtype=torch.float32)
        with torch.inference_mode():
            prefix, _, _ = model.generate_prefix_inference({'audio1': zeros, 'audio2': zeros,
                'input': {k: v.to(device) for k, v in inputs.items()}})
        self.encoder_calls += 1
        return prefix

    def build(self, clean, record, validate=False):
        import torch
        if self.audio is None:
            self.audio = self.native(record)[:, :126].detach().clone()
        silence = clean.clone()
        silence[:, :126] = self.audio
        error = None
        if validate:
            expected = self.native(record)
            error = float((expected-silence).abs().max())
            if not torch.equal(expected, silence):
                raise ValueError('cached silence prefix differs from full native zero-waveform construction')
        if not torch.equal(silence[:, 126:], clean[:, 126:]):
            raise ValueError('silence construction modified SEP/text/padding embeddings')
        return silence, error


def behavior(lm, prefix, family, native_logits, checked):
    import torch
    # Keep the already validated old early-exit definitions in isolated calls.
    outputs, traces = parent_engine.readouts(lm, prefix, family)
    full = parent_config.TARGETS[family]['readouts'][-1]
    if not torch.allclose(outputs[full], native_logits, atol=2e-5, rtol=2e-5):
        raise ValueError('observed native full logits differ from original complete exit')
    audit = None
    if checked:
        baseline = lm(inputs_embeds=prefix, attention_mask=None, labels=None, use_cache=False)
        expected = baseline.logits[0, -1]
        if not torch.equal(expected, native_logits):
            raise ValueError('read-only observer changed native logits')
        audit = {'status': 'PASS', 'compared_vocabulary_logits': int(native_logits.numel()),
                 'observer_vs_unobserved_max_abs': float((expected-native_logits).abs().max()),
                 'old_full_exit_max_abs': float((outputs[full]-native_logits).abs().max())}
    outputs[full] = native_logits
    return outputs, traces, audit


def validate_row(row, target):
    if row['schema'] != config.SCHEMA or row['target'] != target or set(row['conditions']) != set(config.CONDITIONS):
        raise ValueError('native observation record identity differs')
    for condition in config.CONDITIONS:
        item = row['conditions'][condition]
        proxy = {**row, 'schema': parent_config.SCHEMA, 'readouts': item['readouts'],
                 **item['input_audit']}
        parent_reports.validate_row(proxy, target)
        if item['execution']['physical_schedule'] != list(parent_config.SCHEDULE):
            raise ValueError('native full physical schedule differs')
        if target == 'mesh' and (set(item['lenses']) != set(config.PHASES)
                or item['observation']['native_reconstruction']['status'] != 'PASS'):
            raise ValueError('missing MeSH memory reconstruction/lenses')
        for phase in item['lenses'].values():
            if set(phase) != {*(f'slot{b}' for b in range(5)), 'native_read'}:
                raise ValueError('decision lens requires all five slots and native read')
            for lens in phase.values():
                expected = scoring.selected(row, lens['option_logits'], lens['vocabulary_logsumexp'],
                                            lens['vocabulary_entropy'], lens['vocabulary_argmax_id'])
                if any(lens[key] != value for key, value in expected.items()):
                    raise ValueError('lens metrics do not reproduce')


def coverage(rows, target, manifest, directory):
    proxies = []
    for row in rows:
        validate_row(row, target)
        artifacts.verify(directory, row)
        proxies.append({**row, 'schema': parent_config.SCHEMA,
                        'readouts': row['conditions']['clean']['readouts']})
    return parent_reports.coverage(proxies, target, manifest)


def run(args):
    from . import diagnostics
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    directory = args.output_root/args.target
    started, claimed = time.monotonic(), False
    report = {'schema': config.SCHEMA, 'status': 'FAILED', 'target': args.target,
              'expected_questions': 2000, 'conditions': list(config.CONDITIONS)}
    with storage.lock(directory):
        try:
            spec = preflight(args)
            sources = source_identity(spec)
            checkpoint, runtime_file = storage.file_identity(spec['checkpoint']), storage.file_identity(spec['runtime_config'])
            manifest = dataset.prepare(args)
            selection = trace_selection(manifest)
            runtime = parent.load_runtime(spec)
            runtime[5]['training_sources'] = spec['training_sources_audit']
            import numpy as np
            import torch
            model, lm = runtime[0], runtime[0].caption_decoder.lm
            if (any(m.training for m in model.modules()) or any(p.dtype != torch.float32 for p in model.parameters())
                    or lm.config.hidden_size != 576 or lm.config.vocab_size != 49152
                    or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32):
                raise ValueError('production model must remain eval/FP32/native576/full49152/noTF32')
            identity = {'schema': config.SCHEMA, 'target': args.target, 'protocol': config.PROTOCOL,
                'binding': {k: str(v) if isinstance(v, Path) else v for k, v in spec.items()},
                'checkpoint': checkpoint, 'runtime_config': runtime_file, 'sources': sources,
                'dataset_sha256': manifest['dataset_sha256'], 'input_files': manifest['files'],
                'environment': parent.environment(), 'trace_keys': selection,
                'attention_implementation': getattr(lm.config, '_attn_implementation', None)}
            storage.claim(directory, identity)
            claimed = True
            storage.write_json(directory/'analysis_report.json', {**report, 'status': 'RUNNING'})
            path = directory/'input_manifest.json'
            if path.exists() and storage.read_json(path) != manifest:
                raise ValueError('native observation input manifest changed')
            storage.write_json(path, manifest)
            rows = storage.journal(directory/'questions.jsonl', recover=True)
            completed = coverage(rows, args.target, manifest, directory)
            before = parent.model_digest(model)
            silence_builder = SilencePrefix(runtime)
            zero_hash = hashlib.sha256(np.zeros(640000, dtype=np.float32).tobytes()).hexdigest()
            report.update(resumed_questions=len(completed), model_audit=runtime[5], parameter_buffer_sha256_before=before)
            new_count = 0
            for benchmark in ('mmau', 'mmar'):
                for record, sample in dataset.samples(args, benchmark, runtime, manifest['records'][benchmark], completed):
                    report['current_question'] = record['key']
                    clean, enriched = dataset.prefix(runtime, record, sample)
                    region_arrays, region_audit = regions.build(runtime[1], enriched,
                        enriched['prompt_token_ids'], enriched['prompt_attention_mask_audit_only'])
                    checked = new_count == 0 or record['row_index'] < 3 or record['row_index'] == 999
                    silence, silence_error = silence_builder.build(clean, enriched, validate=checked)
                    arrays, conditions, intermediate = dict(region_arrays), {}, {}
                    for condition, prefix in (('clean', clean), ('silence', silence)):
                        with torch.inference_mode():
                            with observer.NativeObserver(lm, args.target) as seen:
                                native = lm(inputs_embeds=prefix, attention_mask=None, labels=None, use_cache=False)
                                if native.past_key_values is not None:
                                    raise ValueError('unexpected KV cache in native observation')
                                logits = native.logits[0, -1].clone()
                                del native
                            seen.validate()
                            payload, observation, lenses = diagnostics.observe(seen, enriched,
                                region_arrays['region_masks'], full_trace=record['key'] in selection)
                            for items in lenses.values():
                                for item in items.values():
                                    item['top10_vocab_tokens'] = runtime[1].convert_ids_to_tokens(item['top10_vocab_ids'])
                            exits, traces, native_audit = behavior(lm, prefix, args.target, logits, checked)
                            scores = {name: {**scoring.from_logits(enriched, value), 'execution': traces[name]}
                                      for name, value in exits.items()}
                        input_audit = {key: enriched[key] for key in ('prompt_token_ids', 'candidate_token_ids',
                            'waveform_sha256', 'prefix_sha256', 'comparison_input_sha256')}
                        if condition == 'silence':
                            input_audit['waveform_sha256'] = zero_hash
                            input_audit['prefix_sha256'] = hashlib.sha256(prefix.detach().cpu().numpy().tobytes()).hexdigest()
                            binding = {key: input_audit[key] for key in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
                            binding['metadata_input_sha256'] = enriched['metadata_input_sha256']
                            input_audit['comparison_input_sha256'] = storage.digest(binding)
                        conditions[condition] = {'input_audit': input_audit, 'readouts': scores,
                            'observation': observation, 'lenses': lenses, 'native_equivalence': native_audit,
                            'execution': {'physical_schedule': seen.trace, 'use_cache': False}}
                        intermediate[condition] = payload
                        arrays.update({condition+'/'+key: value for key, value in payload.items()})
                        del seen, logits, exits
                    row = {**enriched, 'schema': config.SCHEMA, 'target': args.target,
                        'regions': region_audit, 'full_source_trace': record['key'] in selection,
                        'conditions': conditions, 'clean_silence_observation': diagnostics.condition_differences(
                            intermediate['clean'], intermediate['silence'], region_arrays['region_masks']),
                        'silence_prefix_equivalence_max_abs': silence_error}
                    row['array_artifact'] = artifacts.write(directory, enriched, arrays)
                    validate_row(row, args.target)
                    storage.append(directory/'questions.jsonl', row)
                    rows.append(row)
                    completed.add(row['key'])
                    new_count += 1
                    if new_count % 10 == 0 or len(completed) == 2000:
                        print(json.dumps({'event': 'NATIVE_SLOTS_PROGRESS', 'target': args.target,
                            'completed': len(completed), 'last_key': row['key']}), flush=True)
                    del clean, silence, arrays, intermediate, payload, prefix
            if len(completed) != 2000:
                raise ValueError('incomplete native observation coverage')
            coverage(rows, args.target, manifest, directory)
            for item in (checkpoint, runtime_file, *manifest['files']):
                storage.verify_file(item)
            if source_identity(spec) != sources:
                raise ValueError('native observation or reused source changed during execution')
            after = parent.model_digest(model)
            if before != after:
                raise ValueError('model parameters/persistent buffers changed')
            from . import analysis
            analysis.target(directory, rows, args.target)
            if source_identity(spec) != sources:
                raise ValueError('source changed during summarization')
            report.update(status='PASS', questions=2000, native_trajectories=4000,
                behavior_decisions=4000*len(parent_config.TARGETS[args.target]['readouts']),
                questions_by_benchmark=dict(Counter(r['benchmark'] for r in rows)),
                full_source_trace_questions=sum(r['full_source_trace'] for r in rows),
                parameter_buffer_sha256_after=after, source_and_input_recheck='PASS',
                observer_anchors={c: [{'key': r['key'], **r['conditions'][c]['native_equivalence']}
                    for r in rows if r['conditions'][c]['native_equivalence']] for c in config.CONDITIONS},
                silence_encoder_calls_this_process=silence_builder.encoder_calls,
                score_kind='diagnostic_letter_accuracy_and_native_route_geometry_not_official_generation')
            print(json.dumps({'event': 'NATIVE_SLOTS_COMPLETE', 'target': args.target,
                              'questions': 2000, 'output': str(directory)}), flush=True)
        except Exception as exc:
            report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
            print(json.dumps({'event': 'NATIVE_SLOTS_FAILURE', **report}, default=str, ensure_ascii=False), file=sys.stderr, flush=True)
        finally:
            report['elapsed_seconds'] = time.monotonic()-started
            if claimed:
                storage.write_json(directory/'analysis_report.json', report)
    return report


def main(argv=None):
    args = parser().parse_args(argv)
    if args.check_args:
        print(json.dumps({'arguments': vars(args), 'protocol': config.PROTOCOL}, default=str, indent=2))
        return 0
    if args.target == 'all':
        failures = 0
        for name in config.TARGETS:
            result = subprocess.run([sys.executable, '-B', '-u', '-m', 'mizar_ced_native_slots_analysis.worker',
                *forwarded(args, name)], cwd=config.ROOT)
            failures += result.returncode != 0
        return 1 if failures else 0
    return 0 if run(args)['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
