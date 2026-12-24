"""Three exact E3/E4 targets; stdlib-only immutable benchmark dispatch."""
import copy
import json
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
NAMESPACE='samsone356m_e3e4_eval_fp32_step4264_v1'
STEP=4264
EVALUATION_SEED=1234
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256='8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
CONTRACTS=json.loads((PACKAGE/'contracts.json').read_text(encoding='utf-8'))
MODELS={key:dict(package=s['package'],route=s['route'],run=s['run'],schema=s['schema'],stage=s['stage'],mode=s['mode'],
    experiment_id=s['recipe']['experiment_id'],training_seed=1234,training_text_view_policy=s['recipe']['text_view_policy'],
    kind='mesh',slots=5,loops=2,core=(13,28),schedule=tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32)),
    routers=ROUTERS,added_parameters=s['recipe']['added_parameters'],output_projection=False,choice_weight=0.,
    initialization_kind='trained495_step4264_model_only_then_new_E3_E4_two_epochs',
    acoustic=s['recipe'].get('acoustic') or None,repool=s['recipe'].get('repool'),provenance_checkpoint=s['provenance_checkpoint'])
    for key,s in CONTRACTS.items()}
BENCHMARK='mmau_pro_mcq'
ROWS=dict(mmau=1000,mmar=1000,adqa=3000,mmau_pro_mcq=4592)
SOURCE_ROWS,EXCLUDED_ROWS,UNIQUE_AUDIO=5305,713,5039
EXPECTED_SEAL='ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS={f'{m}-{t}':(m,t) for m in MODELS for t in ROWS}


def checkpoint(model):
    s=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    if benchmark not in ROWS:raise ValueError('unknown benchmark')
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark


def training_fields(model,recipe=None):
    s=MODELS[model]
    if recipe is not None and recipe!=CONTRACTS[model]['recipe']:raise ValueError('registered exact E3/E4 training recipe differs')
    return dict(experiment_id=s['experiment_id'],training_seed=1234,training_text_epochs=[3,4],
        training_text_view_policy=copy.deepcopy(s['training_text_view_policy']),
        evaluation_seed=EVALUATION_SEED,evaluation_option_order='original_benchmark_order',
        acoustic_policy=copy.deepcopy(s['acoustic']),repool_policy=copy.deepcopy(s['repool']),
        evaluation_query_policy={'baseline':None,'acoustic':'original_prompt_all_option_label_body_native_bpe_v1',
            'repool':'original_prompt_question_option_bodies_native_bpe_v1'}[s['mode']])


def source_fields(model,initialization,base=None):
    if (model not in MODELS or not isinstance(initialization,dict) or set(initialization)!={'bytes','sha256'}
            or type(initialization['bytes']) is not int or initialization['bytes']<=0
            or not re.fullmatch('[0-9a-f]{64}',str(initialization['sha256'])) or base is not None):
        raise ValueError('trained495 checkpoint byte identity required')
    return dict(initialization_kind=MODELS[model]['initialization_kind'],initialization_recorded=initialization)
