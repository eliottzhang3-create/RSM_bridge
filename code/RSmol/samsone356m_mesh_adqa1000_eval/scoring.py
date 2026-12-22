"""Read complete saved tasks and rederive metrics without loading models or audio."""
import json
import re
from pathlib import Path
from samsone_stage1 import common
from samsone356m_adqa_eval import scoring as adqa_score
from . import registry,arguments,pro_scoring,storage,adqa_partition

OFFICIAL_SHAS={
    'mmau':{'85480e1c0dfe8ee1406e9c6e598eff0dca9e0216701f076faf69081c6aab1558'},
    'mmar':set(pro_scoring.REFERENCE_SHAS),
}


def read_completed(directory):
    config=json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    catalog=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
    model,task=config.get('model'),config.get('benchmark')
    if model not in registry.MODELS or task not in registry.ROWS:raise ValueError('unregistered model/task')
    spec=registry.MODELS[model];restored=config.get('s2_restore',{})
    registry.dataset_fields(restored)
    initial=restored.get('initialization_recorded',{})
    source=registry.source_fields(model,initial,restored.get('base_initialization_recorded'))
    if (any(restored.get(k)!=v for k,v in source.items()) or 'stage1_initialization_recorded' in restored
            or spec['initialization_kind']==registry.DIRECT and 'base_initialization_recorded' in restored):
        raise ValueError('saved registered initialization provenance differs')
    if (config.get('model_run')!=spec['run'] or config.get('checkpoint_step')!=registry.STEP
            or config.get('protocol')!=arguments.protocol(task) or restored.get('route')!=spec['route']
            or restored.get('schema_version')!=spec['schema'] or restored.get('stage')!=spec['stage']
            or restored.get('step')!=registry.STEP or restored.get('cursor')!=[2,0]
            or len(catalog)!=registry.ROWS[task] or common.sha(catalog)!=config.get('input_catalog_sha256')
            or any(not re.fullmatch('[0-9a-f]{64}',str(config.get(k))) for k in ('checkpoint_sha256','source_sha256','native_prompt_sha256'))):
        raise ValueError('saved model/run/schema/initialization/manifest/protocol/catalog identity differs')
    if task==registry.BENCHMARK:
        if config.get('manifest_seal_sha256')!=registry.EXPECTED_SEAL or config.get('scoring_policy')!=pro_scoring.POLICY:
            raise ValueError('MMAU-Pro sealed4592/transferred scoring identity differs')
    elif task=='adqa':
        if config.get('scoring_policy')!=adqa_score.POLICY:raise ValueError('ADQA v3 identity differs')
        adqa_partition.read(directory,catalog,config)
    elif config.get('scorer_sha256') not in OFFICIAL_SHAS[task]:raise ValueError('official scorer identity differs')
    rows=[]
    with (directory/'raw_generations.jsonl').open('rb') as stream:
        for raw in stream:
            if not raw.endswith(b'\n'):raise ValueError('incomplete raw tail; resume worker before scoring')
            row=json.loads(raw);i=len(rows)
            if (i>=len(catalog) or row.get('row_index')!=i or row.get('sample')!=catalog[i]
                    or row.get('record_sha256')!=common.sha({k:v for k,v in row.items() if k!='record_sha256'})):
                raise ValueError('saved raw record/order/checksum differs')
            storage.validate_inputs(row['generation'],catalog[i]);rows.append(row)
    if len(rows)!=registry.ROWS[task] or len({s['id'] for s in catalog})!=len(catalog):raise ValueError('complete unique task required')
    prompts=[dict(id=s['id'],prompt_normalized=r['generation']['prompt_normalized'],prompt_token_ids=r['generation']['prompt_token_ids']) for s,r in zip(catalog,rows)]
    if common.sha(prompts)!=config['native_prompt_sha256']:raise ValueError('saved native prompts differ from CPU admission')
    anchors={0}
    for n in (2,3):
        index=next((i for i,s in enumerate(catalog) if len(s.get('audio_paths',[None]))==n),None)
        if index is not None:anchors.add(index)
    for i in anchors:
        g=rows[i]['generation']
        if (g.get('full_prefix_reference',{}).get('status')!='PASS' or not all(g.get('native_repeat_parity',{}).get(k) is True
                for k in ('generated_token_ids','generated_text','prompt_token_ids','prefix'))):raise ValueError('reference/parity anchor missing')
    return config,catalog,rows


def calculate(task,catalog,rows,partition=None):
    if task==registry.BENCHMARK:return pro_scoring.calculate(catalog,rows)[1]
    if task=='adqa':
        if partition is None:raise ValueError('sealed ADQA partition required for split metrics')
        metric,predictions=adqa_score.evaluate(catalog,rows)
        metric['adqa_partition']=adqa_partition.aggregate(partition,catalog,predictions)
        return metric
    correct=sum(pro_scoring.string_match(s['answer'],r['generation']['generated_text'],s['choices']) for s,r in zip(catalog,rows))
    return dict(status='PASS',correct=correct,total=len(rows),accuracy_percent=100*correct/len(rows))


def validate_report(config,report,metric):
    model,task=config['model'],config['benchmark']
    if (report.get('status')!='PASS' or report.get('model')!=model or report.get('model_run')!=registry.MODELS[model]['run']
            or report.get('benchmark')!=task or report.get('checkpoint_step')!=registry.STEP
            or report.get('protocol')!=arguments.protocol(task) or report.get('rows_completed')!=registry.ROWS[task]):
        raise ValueError('incomplete/mismatched task report')
    score=report.get('scoring',{})
    if task in ('mmau','mmar'):
        value=score.get('total_accuracy_percent')
        if (score.get('status')!='PASS' or score.get('reported_rows')!=registry.ROWS[task]
                or report.get('official_evaluation')!=score or type(value) not in (int,float)
                or not 0<=value<=100 or abs(value-metric['accuracy_percent'])>.00500001):
            raise ValueError('official score/full1000 differs from raw matcher recomputation')
    else:
        # ADQA run() decorates its pure evaluate result with paths and policy.
        for key,value in metric.items():
            if score.get(key)!=value:raise ValueError('saved CPU score differs from recomputed metric: '+key)
        if task=='adqa':
            if score.get('policy')!=adqa_score.POLICY:raise ValueError('ADQA v3 policy differs')
            if report.get('primary_metric')!=metric['adqa_partition']['groups'][adqa_partition.NONSELECTED]:
                raise ValueError('ADQA primary nonselected2000 metric differs')


def rescore(directory,evaluation_script=None):
    config,catalog,rows=read_completed(directory);task=config['benchmark']
    if task==registry.BENCHMARK:return pro_scoring.run(directory,catalog,rows)
    if task=='adqa':
        partition=adqa_partition.read(directory,catalog,config)
        metric=adqa_score.run(directory,catalog,rows)
        metric.update(adqa_partition=calculate(task,catalog,rows,partition)['adqa_partition'])
        common.write_json(directory/'adqa_split_metrics.json',metric['adqa_partition'])
        return metric
    from samsone_eval import scoring as official
    from types import SimpleNamespace
    path=evaluation_script or common.REMOTE/('data/MMAU_test_mini/evaluation.py' if task=='mmau' else 'data/MMAR/code/evaluation.py')
    if common.file_sha(path)!=config['scorer_sha256']:raise ValueError('official scorer differs from generating run')
    if pro_scoring.function_ast(path.read_text(encoding='utf-8-sig'))!=pro_scoring.function_ast(Path(pro_scoring.__file__).read_text(encoding='utf-8')):
        raise ValueError('official original string_match AST differs')
    records=[s['official_record'] for s in catalog]
    return official.run(SimpleNamespace(benchmark=task,evaluation_script=path,output_dir=directory),records,rows)
