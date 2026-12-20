"""Read-only validation and comparison of the two separate complete MCQ runs."""
import argparse
import csv
import io
import json
from pathlib import Path
from samsone_stage1 import common
from . import registry, scoring


def collect(root):
    results, reference, generations = [], None, None
    for model in registry.MODELS:
        directory = registry.output(model,root=root)
        config,catalog,rows,_,score = scoring.read_completed(directory)
        report = json.loads((directory/'evaluation_report.json').read_text(encoding='utf-8'))
        if (config['model'] != model or report.get('status') != 'PASS' or report.get('model') != model
                or report.get('model_run') != registry.MODELS[model]['run'] or report.get('checkpoint_step') != registry.STEP
                or report.get('rows_completed') != registry.ROWS[registry.BENCHMARK] or report.get('scoring') != score):
            raise ValueError('incomplete/mixed/stale model evaluation report: '+model)
        shared = {key:config.get(key) for key in ('manifest_seal_sha256','input_catalog_sha256','native_prompt_sha256',
            'scorer_sha256','scoring_policy','source_sha256','source_parquet_sha256','manifest_jsonl_sha256')}
        if reference is None:
            reference = shared
            generations = [dict(prompt_token_ids=r['generation']['prompt_token_ids'],audio=r['generation']['audio']) for r in rows]
        elif shared != reference or generations != [dict(prompt_token_ids=r['generation']['prompt_token_ids'],audio=r['generation']['audio']) for r in rows]:
            raise ValueError('two models used different inputs/prompt tokens/processed audio/features/scorer/source')
        results.append(dict(model=model,model_run=config['model_run'],checkpoint_step=registry.STEP,
            checkpoint_sha256=config['checkpoint_sha256'],total=score['total'],correct=score['correct'],
            accuracy_percent=score['accuracy_percent'],groups=score['groups'],report=str(directory/'evaluation_report.json')))
    delta = results[0]['accuracy_percent']-results[1]['accuracy_percent']
    return dict(status='PASS',benchmark=registry.BENCHMARK,policy=scoring.POLICY,official_mmau_pro_score=False,
        results=results,mesh_minus_baseline_percentage_points=delta,paired_inputs_verified=True,
        manifest_seal_sha256=registry.EXPECTED_SEAL,
        limitations=['native_per_clip_first30s','native_channel_mean_mono','max100_new_tokens','transferred_not_official_scoring'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/registry.NAMESPACE)
    a=p.parse_args(argv);result=collect(a.output_root)
    common.write_json(a.output_root/'comparison_summary.json',result)
    buffer=io.StringIO(newline='')
    fields=['model','model_run','checkpoint_step','checkpoint_sha256','total','correct','accuracy_percent','report']
    writer=csv.DictWriter(buffer,fieldnames=fields);writer.writeheader()
    writer.writerows({k:r[k] for k in fields} for r in result['results'])
    (a.output_root/'comparison_summary.csv').write_text(buffer.getvalue(),encoding='utf-8',newline='')
    print(json.dumps(result,ensure_ascii=False));return 0


if __name__ == '__main__':
    raise SystemExit(main())
