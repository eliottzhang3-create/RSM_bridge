"""Recompute eight V2-A results and pair original inputs/query/raw-audio evidence."""
import argparse
import csv
import io
import json
from pathlib import Path
from samsone_stage1 import common
from . import registry, scoring


def collect(root, target='all'):
    models = list(registry.MODELS) if target == 'all' else [target]
    if any(k not in registry.MODELS for k in models):
        raise ValueError('unknown summary target')
    rows, bindings, inputs = [], {}, {}
    for model in models:
        identity = None
        spec = registry.MODELS[model]
        for task in registry.ROWS:
            directory = registry.output(model, task, root)
            config, catalog, raw = scoring.read_completed(directory)
            if (config['model'], config['benchmark']) != (model, task):
                raise ValueError('cross-model/task directory mix')
            report = json.loads((directory/'evaluation_report.json').read_text(encoding='utf-8'))
            metric = scoring.calculate(task, catalog, raw)
            scoring.validate_report(config, report, metric)
            current = {k: config[k] for k in ('checkpoint_sha256', 'source_sha256', 's2_restore', 'encoder_weight_sha256')}
            if identity is None:
                identity = current
            elif identity != current:
                raise ValueError('four tasks used different checkpoint/source/encoder identity')
            shared = {k: config.get(k) for k in ('input_catalog_sha256', 'native_prompt_sha256', 'option_mask_sha256',
                'source_sha256', 'metadata_sha256', 'scorer_sha256', 'scoring_policy', 'source_parquet_sha256',
                'manifest_seal_sha256', 'manifest_jsonl_sha256')}
            if bindings.setdefault(task, shared) != shared:
                raise ValueError('cross-model original input/prompt/scorer differs')
            # Both versions froze the complete Whisper encoder. P1, RePool
            # outputs and LM prefixes remain model-specific and are not paired.
            digest = common.sha([dict(prompt_token_ids=r['generation']['prompt_token_ids'], audio=r['generation']['audio'],
                query=r['generation']['option_query'],context=r['generation']['acoustic_context']) for r in raw])
            if inputs.setdefault(task, digest) != digest:
                raise ValueError('cross-model processed waveform/acoustic input features differ')
            rows.append(dict(model=model, model_run=spec['run'], schema_version=spec['schema'], checkpoint_step=4264,
                **registry.training_fields(model), logical_layers=len(spec['schedule']), memory_slots=5, router_count=6,
                added_parameters=spec['added_parameters'], benchmark=task, total=metric['total'], correct=metric['correct'],
                accuracy_percent=metric['accuracy_percent'], checkpoint_sha256=config['checkpoint_sha256'],
                encoder_weight_sha256=config['encoder_weight_sha256'], report=str(directory/'evaluation_report.json')))
    return dict(status='PASS', target=target, results=rows, complete_tasks_verified=len(rows), paired_inputs_verified=True,
        paired_input_scope='encoded source audio, processed waveform, frontend features, prompt, GT, options, scorer',
        frozen_encoder_outputs_compared_for_equality=True,
        scoring=dict(mmau='original_scorer', mmar='original_scorer', adqa='local_v3', mmau_pro_mcq='transferred_string_match_NOT_official'),
        limitations=['native_per_clip_first30s', 'native_channel_mean_mono', 'greedy100_noKV',
                    'different_Core_range_LoRA_and214_history_not_single_factor_or_equal_compute'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('target', choices=('all', *registry.MODELS), nargs='?', default='all')
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/registry.NAMESPACE)
    a = p.parse_args(argv)
    value = collect(a.output_root, a.target)
    directory = a.output_root if a.target == 'all' else registry.output(a.target, 'mmau', a.output_root).parent
    stem = 'comparison_summary' if a.target == 'all' else 'evaluation_summary'
    common.write_json(directory/(stem+'.json'), value)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(value['results'][0]))
    writer.writeheader(); writer.writerows(value['results'])
    (directory/(stem+'.csv')).write_text(buffer.getvalue(), encoding='utf-8', newline='')
    print(json.dumps(value, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
