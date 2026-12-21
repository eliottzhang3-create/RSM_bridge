"""Per-model four-task summaries or verified eight-task cross-model comparison."""
import argparse
import csv
import io
import json
from pathlib import Path
from samsone_stage1 import common
from . import registry,scoring


def collect(root,target='all'):
    results,bindings,inputs={}, {}, {}
    models=list(registry.MODELS) if target=='all' else [target]
    if any(m not in registry.MODELS for m in models):raise ValueError('unknown summary model')
    rows=[]
    for model in models:
        checkpoint_sha=None
        for task in registry.ROWS:
            directory=registry.output(model,task,root)
            config,catalog,raw=scoring.read_completed(directory)
            if config['model']!=model or config['benchmark']!=task:raise ValueError('cross-model/task output directory mix')
            report=json.loads((directory/'evaluation_report.json').read_text(encoding='utf-8'))
            metric=scoring.calculate(task,catalog,raw);scoring.validate_report(config,report,metric)
            if checkpoint_sha is None:checkpoint_sha=config['checkpoint_sha256']
            elif checkpoint_sha!=config['checkpoint_sha256']:raise ValueError('four tasks used different weights')
            shared={k:config.get(k) for k in ('input_catalog_sha256','native_prompt_sha256','source_sha256','metadata_sha256',
                'scorer_sha256','scoring_policy','source_parquet_sha256','manifest_seal_sha256','manifest_jsonl_sha256')}
            if bindings.setdefault(task,shared)!=shared:raise ValueError('cross-model dataset/prompt/scorer/source differs')
            fingerprints=[dict(prompt_token_ids=r['generation']['prompt_token_ids'],audio=r['generation']['audio']) for r in raw]
            fingerprint_sha=common.sha(fingerprints)
            if inputs.setdefault(task,fingerprint_sha)!=fingerprint_sha:raise ValueError('cross-model processed waveform/features/prompt differ')
            rows.append(dict(model=model,schema_version=registry.MODELS[model]['schema'],model_run=registry.MODELS[model]['run'],
                checkpoint_step=registry.STEP,benchmark=task,total=metric['total'],correct=metric['correct'],
                accuracy_percent=metric['accuracy_percent'],checkpoint_sha256=config['checkpoint_sha256'],report=str(directory/'evaluation_report.json')))
    value=dict(status='PASS',target=target,results=rows,complete_tasks_verified=len(rows),
        scoring=dict(mmau='original_scorer',mmar='original_scorer',mmau_pro_mcq='transferred_string_match_NOT_official',adqa='local_v3'),
        limitations=['native_per_clip_first30s','native_channel_mean_mono','greedy100_noKV','62_and47_calls_not_equal_FLOPs',
            'comparison_changes_both_loop_count_and_MeSH_not_single_factor_ablation'])
    if target=='all':
        value['paired_inputs_verified']=True
        value['mesh_l3_b6_minus_loop_l2_percentage_points']={t:next(r['accuracy_percent'] for r in rows if r['model']=='mesh_l3_b6' and r['benchmark']==t)
            -next(r['accuracy_percent'] for r in rows if r['model']=='loop_l2' and r['benchmark']==t) for t in registry.ROWS}
    return value


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target',choices=('all',*registry.MODELS),nargs='?',default='all')
    p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/registry.NAMESPACE)
    a=p.parse_args(argv);value=collect(a.output_root,a.target)
    directory=a.output_root if a.target=='all' else a.output_root/a.target
    stem='comparison_summary' if a.target=='all' else 'evaluation_summary'
    common.write_json(directory/(stem+'.json'),value)
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=list(value['results'][0]));writer.writeheader();writer.writerows(value['results'])
    (directory/(stem+'.csv')).write_text(buffer.getvalue(),encoding='utf-8',newline='')
    print(json.dumps(value,ensure_ascii=False));return 0


if __name__=='__main__':raise SystemExit(main())
