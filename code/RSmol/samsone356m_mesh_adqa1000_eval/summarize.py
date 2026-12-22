"""Four-task summary with nonselected2000 as primary ADQA metric."""
import argparse
import csv
import io
import json
from pathlib import Path
from samsone_stage1 import common
from . import registry,scoring,adqa_partition


def collect(root,target='all'):
    bindings,inputs={}, {}
    models=list(registry.MODELS) if target=='all' else [target]
    if any(m not in registry.MODELS for m in models):raise ValueError('unknown summary model')
    rows=[]
    for model in models:
        model_identity=None
        for task in registry.ROWS:
            directory=registry.output(model,task,root)
            config,catalog,raw=scoring.read_completed(directory)
            if config['model']!=model or config['benchmark']!=task:raise ValueError('cross-model/task output directory mix')
            report=json.loads((directory/'evaluation_report.json').read_text(encoding='utf-8'))
            partition=adqa_partition.read(directory,catalog,config) if task=='adqa' else None
            metric=scoring.calculate(task,catalog,raw,partition);scoring.validate_report(config,report,metric)
            full_metric=metric
            if task=='adqa':metric=metric['adqa_partition']['groups'][adqa_partition.NONSELECTED]
            current={k:config[k] for k in ('checkpoint_sha256','source_sha256','s2_restore')}
            if model_identity is None:model_identity=current
            elif model_identity!=current:raise ValueError('four tasks used different weights/source/restore contract')
            shared={k:config.get(k) for k in ('input_catalog_sha256','native_prompt_sha256','source_sha256','metadata_sha256',
                'scorer_sha256','scoring_policy','source_parquet_sha256','manifest_seal_sha256','manifest_jsonl_sha256')}
            if bindings.setdefault(task,shared)!=shared:raise ValueError('cross-model dataset/prompt/scorer/source differs')
            fingerprints=[dict(prompt_token_ids=r['generation']['prompt_token_ids'],audio=r['generation']['audio']) for r in raw]
            fingerprint_sha=common.sha(fingerprints)
            if inputs.setdefault(task,fingerprint_sha)!=fingerprint_sha:raise ValueError('cross-model processed waveform/features/prompt differ')
            spec=registry.MODELS[model]
            rows.append(dict(model=model,schema_version=spec['schema'],model_run=spec['run'],
                initialization_kind=spec['initialization_kind'],choice_weight=spec['choice_weight'],
                core_start_layer=spec['core'][0]+1 if spec['core'] else None,core_end_layer=spec['core'][1] if spec['core'] else None,
                logical_layers=len(spec['schedule']),memory_slots=spec['slots'],router_count=len(spec['routers']),
                output_projection=spec['output_projection'],
                checkpoint_step=registry.STEP,benchmark=task,generated_total=len(raw),
                metric_scope=adqa_partition.NONSELECTED if task=='adqa' else 'full_benchmark',
                selected_train_1000_accuracy_percent=full_metric['adqa_partition']['groups'][adqa_partition.SELECTED]['accuracy_percent'] if task=='adqa' else None,
                full_3000_reference_accuracy_percent=full_metric['accuracy_percent'] if task=='adqa' else None,
                total=metric['total'],correct=metric['correct'],
                accuracy_percent=metric['accuracy_percent'],checkpoint_sha256=config['checkpoint_sha256'],report=str(directory/'evaluation_report.json')))
    value=dict(status='PASS',target=target,results=rows,complete_tasks_verified=len(rows),
        scoring=dict(mmau='original_scorer',mmar='original_scorer',mmau_pro_mcq='transferred_string_match_NOT_official',adqa='local_v3_nonselected2000_primary'),
        limitations=['native_per_clip_first30s','native_channel_mean_mono','greedy100_noKV','logical_layer_calls_not_equal_FLOPs',
            'ADQA_full3000_contains1000_training_questions_reference_only','nonselected_questions_not_automatically_audio_disjoint','compare_ADQA_checkpoints_on_same2000_subset'])
    value['generated_total']=sum(row['generated_total'] for row in rows)
    value['adqa_scopes']={'primary':'nonselected_2000','training_diagnostic':'selected_train_1000','reference_only':'full_3000_reference'}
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
