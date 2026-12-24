"""Verify four-checkpoint metrics and paired progress/architecture differences."""
import argparse
import csv
import io
import json
from pathlib import Path
from samsone_stage1 import common
from . import registry,scoring


def collect(root,target='all'):
    models=[k for k,s in registry.MODELS.items() if target in ('all',k,s['variant'])]
    if not models:raise ValueError('unknown summary target')
    rows=[];bindings={};inputs={}
    for model in models:
        identity=None;spec=registry.MODELS[model]
        for task in registry.ROWS:
            directory=registry.output(model,task,root)
            config,catalog,raw=scoring.read_completed(directory)
            if (config['model'],config['benchmark'])!=(model,task):raise ValueError('cross-checkpoint/task directory mix')
            report=json.loads((directory/'evaluation_report.json').read_text(encoding='utf-8'))
            metric=scoring.calculate(task,catalog,raw);scoring.validate_report(config,report,metric)
            current={k:config[k] for k in ('checkpoint_sha256','source_sha256','s2_restore')}
            if identity is None:identity=current
            elif identity!=current:raise ValueError('four tasks used different checkpoint/source/restore identity')
            shared={k:config.get(k) for k in ('input_catalog_sha256','native_prompt_sha256','option_mask_sha256','source_sha256',
                'metadata_sha256','scorer_sha256','scoring_policy','source_parquet_sha256','manifest_seal_sha256','manifest_jsonl_sha256')}
            if bindings.setdefault(task,shared)!=shared:raise ValueError('cross-checkpoint original input/prompt/query/scorer differs')
            fingerprints=[dict(prompt_token_ids=r['generation']['prompt_token_ids'],audio=r['generation']['audio'],
                query=r['generation']['option_query'],context=r['generation']['acoustic_context']) for r in raw]
            digest=common.sha(fingerprints)
            if inputs.setdefault(task,digest)!=digest:raise ValueError('cross-checkpoint waveform/features/raw1500/native50/query/mapping differs')
            rows.append(dict(model=model,model_run=spec['run'],schema_version=spec['schema'],checkpoint_step=spec['step'],
                **registry.training_fields(model),logical_layers=47,memory_slots=5,router_count=6,
                added_parameters=spec['added_parameters'],repool_parameters=spec['repool']['parameters'],benchmark=task,
                total=metric['total'],correct=metric['correct'],accuracy_percent=metric['accuracy_percent'],
                checkpoint_sha256=config['checkpoint_sha256'],report=str(directory/'evaluation_report.json')))
    indexed={(r['model'],r['benchmark']):r for r in rows}
    progress={v:{t:indexed[v+'_step8528',t]['accuracy_percent']-indexed[v+'_step4264',t]['accuracy_percent'] for t in registry.ROWS}
        for v in registry.VARIANTS if all(v+'_step'+str(s) in models for s in (4264,8528))}
    architecture={str(s):{t:indexed['v2c_step'+str(s),t]['accuracy_percent']-indexed['v2b_step'+str(s),t]['accuracy_percent'] for t in registry.ROWS}
        for s in (4264,8528) if all(v+'_step'+str(s) in models for v in registry.VARIANTS)}
    return dict(status='PASS',target=target,results=rows,complete_tasks_verified=len(rows),paired_inputs_verified=True,
        progress_8528_minus4264_percentage_points=progress,v2c_minus_v2b_same_step_percentage_points=architecture,
        scoring=dict(mmau='original_scorer',mmar='original_scorer',adqa='local_v3',mmau_pro_mcq='transferred_string_match_NOT_official'),
        limitations=['native_per_clip_first30s','native_channel_mean_mono','greedy100_noKV','unequal_branch_parameters_and_compute',
            '4264_completed_E1_E2_but_saved_phase2_local0','8528_completed_E1_E4','full_prompt_cross_loop_feedback_not_single_pass_prefix_causality'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target',choices=('all',*registry.VARIANTS,*registry.MODELS),nargs='?',default='all')
    p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/registry.NAMESPACE)
    a=p.parse_args(argv);value=collect(a.output_root,a.target)
    spec=registry.MODELS.get(a.target)
    directory=a.output_root/(spec['variant']+'/'+spec['run']+'/step-'+str(spec['step']) if spec else a.target) if a.target!='all' else a.output_root
    stem='evaluation_summary' if spec else 'comparison_summary'
    common.write_json(directory/(stem+'.json'),value)
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=list(value['results'][0]));writer.writeheader();writer.writerows(value['results'])
    (directory/(stem+'.csv')).write_text(buffer.getvalue(),encoding='utf-8',newline='')
    print(json.dumps(value,ensure_ascii=False));return 0


if __name__=='__main__':raise SystemExit(main())
