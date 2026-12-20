"""CPU-only complete-six-run comparison; never fills missing or failed results."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
from samsone_stage1 import common
from samsone_eval import storage
from . import registry, arguments


def collect(root):
    rows, bindings = [], {}
    checkpoint_shas = {}
    for model in registry.MODELS:
        for task, count in registry.ROWS.items():
            directory = registry.output(model, task, root)
            report = json.loads((directory/'evaluation_report.json').read_text(encoding='utf-8'))
            config = json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
            catalog = json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
            scoring = report['scoring']
            spec = registry.MODELS[model]
            restored = config.get('s2_restore', {})
            if (report.get('status') != 'PASS' or report.get('model') != model or report.get('benchmark') != task
                    or report.get('checkpoint_step') != registry.STEP or report.get('rows_completed') != count
                    or scoring.get('status') != 'PASS' or config.get('model') != model
                    or config.get('model_run') != registry.MODELS[model]['run']
                    or config.get('checkpoint_step') != registry.STEP or config.get('protocol') != arguments.protocol(task)
                    or restored.get('route') != spec['route'] or restored.get('schema_version') != spec['schema']
                    or restored.get('stage') != spec['stage'] or restored.get('step') != registry.STEP or restored.get('cursor') != [2, 0]
                    or len(catalog) != count or common.sha(catalog) != config.get('input_catalog_sha256')):
                raise ValueError('incomplete or mismatched evaluation: '+str(directory))
            if task == 'adqa':
                from samsone356m_adqa_eval.scoring import POLICY
                if scoring.get('total') != count or scoring.get('policy') != POLICY or scoring.get('official_script') is not False:
                    raise ValueError('ADQA full3000/v3 local scoring required')
                accuracy = scoring['accuracy_percent']
            else:
                if scoring.get('reported_rows') != count or report.get('official_evaluation') != scoring:
                    raise ValueError('official full1000 scoring required')
                accuracy = scoring['total_accuracy_percent']
            if not isinstance(accuracy, (float, int)) or not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
                raise ValueError('invalid accuracy: '+str(directory))
            raw_count = 0
            # Read-only: do not repair journal tails during summary.
            with (directory/'raw_generations.jsonl').open('rb') as stream:
                for i, line in enumerate(stream):
                    raw = json.loads(line)
                    if (not line.endswith(b'\n') or i >= count or raw.get('row_index') != i
                            or raw.get('sample') != catalog[i]
                            or raw.get('record_sha256') != common.sha({k: v for k, v in raw.items() if k != 'record_sha256'})):
                        raise ValueError('invalid durable raw generation: '+str(directory))
                    storage.validate_generation(raw['generation'])
                    if i == 0 and (raw['generation'].get('full_prefix_reference', {}).get('status') != 'PASS'
                            or not all(raw['generation'].get('native_repeat_parity', {}).get(k) is True
                                       for k in ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix'))):
                        raise ValueError('first-sample verification missing: '+str(directory))
                    raw_count += 1
            if raw_count != count:
                raise ValueError('missing raw generations: '+str(directory))
            keys = ('input_catalog_sha256', 'native_prompt_sha256', 'source_sha256', 'metadata_sha256', 'scorer_sha256', 'scoring_policy')
            current = {key: config.get(key) for key in keys}
            if bindings.setdefault(task, current) != current:
                raise ValueError('cross-model inputs/prompts/scorer/source differ: '+task)
            if checkpoint_shas.setdefault(model, config['checkpoint_sha256']) != config['checkpoint_sha256']:
                raise ValueError('three tasks used different model weights: '+model)
            rows.append(dict(model=model, benchmark=task, total=count, accuracy_percent=accuracy,
                             checkpoint_sha256=config['checkpoint_sha256'], report=str(directory/'evaluation_report.json')))
    delta = {task: next(r['accuracy_percent'] for r in rows if r['model'] == 'mesh' and r['benchmark'] == task)
                  - next(r['accuracy_percent'] for r in rows if r['model'] == 'baseline' and r['benchmark'] == task)
             for task in registry.ROWS}
    return dict(status='PASS', checkpoint_step=registry.STEP, results=rows, mesh_minus_baseline_percentage_points=delta,
                paired_inputs_verified=True, protocol='FP32_batch1_full_prefix_no_cache_greedy100',
                adqa_scoring='local_v3_not_official_script')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/registry.NAMESPACE)
    a = p.parse_args(argv)
    result = collect(a.output_root)
    common.write_json(a.output_root/'comparison_summary.json', result)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(result['results'][0]))
    writer.writeheader()
    writer.writerows(result['results'])
    (a.output_root/'comparison_summary.csv').write_text(buffer.getvalue(), encoding='utf-8', newline='')
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
