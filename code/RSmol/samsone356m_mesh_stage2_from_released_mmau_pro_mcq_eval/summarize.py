"""CPU-only complete4592 summary for the single direct-S2 schema457 model."""
import argparse
import csv
import io
import json
from pathlib import Path
from samsone_stage1 import common
from . import registry, scoring


def collect(root):
    directory = registry.output(root=root)
    config, catalog, rows, _, score = scoring.read_completed(directory)
    report = json.loads((directory/'evaluation_report.json').read_text(encoding='utf-8'))
    spec = registry.MODELS[registry.KEY]
    if (config['model'] != registry.KEY or config['model_run'] != spec['run']
            or report.get('status') != 'PASS' or report.get('model') != registry.KEY
            or report.get('model_run') != spec['run'] or report.get('checkpoint_step') != registry.STEP
            or report.get('benchmark') != registry.BENCHMARK
            or report.get('rows_completed') != registry.ROWS[registry.BENCHMARK] or report.get('scoring') != score):
        raise ValueError('incomplete/mixed/stale schema457 evaluation report')
    result = dict(model=registry.KEY, model_run=spec['run'], schema_version=spec['schema'],
        checkpoint_step=registry.STEP, checkpoint_sha256=config['checkpoint_sha256'],
        total=score['total'], correct=score['correct'], accuracy_percent=score['accuracy_percent'],
        groups=score['groups'], empty_answers=score['empty_answers'], max_new_tokens_stops=score['max_new_tokens_stops'],
        report=str(directory/'evaluation_report.json'))
    return dict(status='PASS', benchmark=registry.BENCHMARK, policy=scoring.POLICY,
        official_mmau_pro_score=False, results=[result], complete_mcq_coverage_verified=True,
        manifest_seal_sha256=registry.EXPECTED_SEAL,
        input_catalog_sha256=config['input_catalog_sha256'], native_prompt_sha256=config['native_prompt_sha256'],
        source_sha256=config['source_sha256'],
        limitations=['native_per_clip_first30s','native_channel_mean_mono','max100_new_tokens','transferred_not_official_scoring'])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/registry.NAMESPACE)
    a = p.parse_args(argv)
    result = collect(a.output_root)
    common.write_json(a.output_root/'evaluation_summary.json', result)
    fields = ['model','model_run','schema_version','checkpoint_step','checkpoint_sha256','total','correct','accuracy_percent','report']
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=fields);writer.writeheader()
    writer.writerows({key:row[key] for key in fields} for row in result['results'])
    (a.output_root/'evaluation_summary.csv').write_text(buffer.getvalue(),encoding='utf-8',newline='')
    print(json.dumps(result,ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
