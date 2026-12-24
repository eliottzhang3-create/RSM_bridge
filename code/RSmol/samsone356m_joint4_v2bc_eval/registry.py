"""Exact506/507 variants and independent4264/8528 checkpoint identities; stdlib."""
import copy
import json
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
NAMESPACE='samsone356m_joint4_v2bc_eval_fp32_v1'
EVALUATION_SEED=1234
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256='8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
CONTRACTS=json.loads((PACKAGE/'contracts.json').read_text(encoding='utf-8'))
VARIANTS=tuple(CONTRACTS)
MODELS={f'{variant}_step{step}':dict(variant=variant,step=step,package=s['package'],route=s['route'],run=s['run'],
    schema=s['schema'],stage=s['stage'],mode='repool',experiment_id=s['recipe']['experiment_id'],
    training_seed=1234,training_text_view_policy=s['recipe']['text_view_policy'],kind='mesh',slots=5,loops=2,
    core=(13,28),schedule=tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32)),routers=ROUTERS,
    added_parameters=s['recipe']['added_parameters'],output_projection=False,choice_weight=0.,
    initialization_kind='published_model_only_joint_four_epochs_two_optimizer_cycles',acoustic=None,repool=s['recipe']['repool'])
    for variant,s in CONTRACTS.items() for step in (4264,8528)}
BENCHMARK='mmau_pro_mcq'
ROWS=dict(mmau=1000,mmar=1000,adqa=3000,mmau_pro_mcq=4592)
SOURCE_ROWS,EXCLUDED_ROWS,UNIQUE_AUDIO=5305,713,5039
EXPECTED_SEAL='ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS={f'{m}-{t}':(m,t) for m in MODELS for t in ROWS}


def checkpoint(model):
    s=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f"formal/checkpoints/model--step-{s['step']}.ckpt"


def output(model,benchmark,root=None):
    if benchmark not in ROWS:raise ValueError('unknown benchmark')
    s=MODELS[model]
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/s['variant']/s['run']/f"step-{s['step']}"/benchmark


def phase(model):
    return dict(phase_id=2,phase_step=MODELS[model]['step']-4264)


def scheduler(model):
    spec=MODELS[model];recipe=CONTRACTS[spec['variant']]['recipe']
    return dict(**phase(model),next_lrs={role:recipe['initial_lr'] if spec['step']==4264 else peak*recipe['final_lr_fraction']
        for role,peak in recipe['peak_lr_by_phase']['2'].items()})


def training_fields(model,recipe=None):
    s=MODELS[model];expected=CONTRACTS[s['variant']]['recipe']
    if recipe is not None and recipe!=expected:raise ValueError('registered exact four-epoch/two-cycle training recipe differs')
    completed=s['step']//2132
    return dict(experiment_id=s['experiment_id'],model_variant=s['variant'],training_seed=1234,
        training_text_epochs=[1,2,3,4],completed_training_text_epochs=list(range(1,completed+1)),
        completed_training_epochs=completed,completed_training_rows=272824*completed,
        checkpoint_training_phase=phase(model),training_text_view_policy=copy.deepcopy(s['training_text_view_policy']),
        evaluation_seed=1234,evaluation_option_order='original_benchmark_order',acoustic_policy=None,
        repool_policy=copy.deepcopy(s['repool']),evaluation_query_policy='original_prompt_question_option_bodies_native_bpe_v1')


def source_fields(model,initialization,base=None):
    if (model not in MODELS or not isinstance(initialization,dict) or set(initialization)!={'bytes','sha256'}
            or type(initialization['bytes']) is not int or initialization['bytes']<=0
            or not re.fullmatch('[0-9a-f]{64}',str(initialization['sha256']))
            or initialization['sha256']!=PUBLISHED_SHA256 or base is not None):
        raise ValueError('registered original published356M initialization required')
    return dict(initialization_kind=MODELS[model]['initialization_kind'],initialization_recorded=initialization)


def validate_restored(restored,model):
    """Model-free CPU score/summary verifies the saved admission against snapshots."""
    s=MODELS[model];contract=CONTRACTS[s['variant']]
    source=source_fields(model,restored.get('initialization_recorded'),restored.get('base_initialization_recorded'))
    if (any(restored.get(k)!=v for k,v in source.items()) or restored.get('geometry')!=contract['geometry']
            or restored.get('training_code_recorded')!=contract['training_code']
            or not re.fullmatch('[0-9a-f]{64}',str(restored.get('training_dataset_seal_recorded')))
            or restored.get('training_phase')!=phase(model) or restored.get('cursor')!=[s['step']//2132,0]
            or restored.get('scheduler_recorded')!=scheduler(model)
            or restored.get('step')!=s['step'] or restored.get('published_initialization_verified') is not True
            or restored.get('initial_checkpoint_sha256')!=PUBLISHED_SHA256
            or any(restored.get(k) is not False for k in ('optimizer_restored','scheduler_restored','rng_restored','training_cursor_restored'))
            or any(k in restored for k in ('provenance_admission','continuation_recorded','base_initialization_recorded'))):
        raise ValueError('saved exact checkpoint/phase/published admission differs')
