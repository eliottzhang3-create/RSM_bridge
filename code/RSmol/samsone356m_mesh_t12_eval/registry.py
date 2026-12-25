"""Two exact released-initialized two-epoch checkpoints; standard library only."""
import copy
import json
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
NAMESPACE = 'samsone356m_mesh_t12_eval_fp32_v1'
STEP = 4264
EVALUATION_SEED = 1234
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
DIRECT = 'published_model_only_fresh_modules_E1_E2'
ROUTERS = ('write_pre', 'read_pre', 'write_0', 'read_0', 'write_1', 'read_final')
CONTRACTS = json.loads((PACKAGE/'contracts.json').read_text(encoding='utf-8'))
MODELS = {key: dict(variant=key, step=STEP, package=s['package'], route=s['route'], run=s['run'],
    schema=s['schema'], stage=s['stage'], experiment_id=s['recipe']['experiment_id'],
    training_seed=1234, kind='mesh', slots=5, loops=2, core=(13, 28), routers=ROUTERS,
    schedule=tuple(range(13))+tuple(range(13, 28))*2+tuple(range(28, 32)),
    added_parameters=s['recipe']['added_parameters'], lora=s['recipe']['lora'],
    audio_last1=s['recipe']['audio_last1'], acoustic=False, repool=False,
    output_projection=False, choice_weight=0., initialization_kind=DIRECT)
    for key, s in CONTRACTS.items()}
ROWS = dict(mmau=1000, mmar=1000, adqa=3000, mmau_pro_mcq=4592)
BENCHMARK = 'mmau_pro_mcq'
SOURCE_ROWS, EXCLUDED_ROWS, UNIQUE_AUDIO = 5305, 713, 5039
EXPECTED_SEAL = 'ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS = {f'{m}-{t}': (m, t) for m in MODELS for t in ROWS}


def checkpoint(model):
    s = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    if benchmark not in ROWS:
        raise ValueError('unknown benchmark')
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark


def training_fields(model, recipe=None):
    s = MODELS[model]
    expected = CONTRACTS[model]['recipe']
    if recipe is not None and recipe != expected:
        raise ValueError('registered exact T1/T2 two-epoch training recipe differs')
    return dict(experiment_id=s['experiment_id'], model_variant=model, training_seed=1234,
        training_text_epochs=[1, 2], completed_training_text_epochs=[1, 2], completed_training_epochs=2,
        completed_training_rows=545648, training_text_view_policy=copy.deepcopy(expected['text_view_policy']),
        evaluation_seed=1234, evaluation_option_order='original_benchmark_order', acoustic_policy=None,
        repool_policy=None, evaluation_query_policy=None, lora_policy=copy.deepcopy(s['lora']),
        audio_last1_policy=copy.deepcopy(s['audio_last1']))


def source_fields(model, initialization, base=None):
    if (model not in MODELS or not isinstance(initialization, dict) or set(initialization) != {'bytes', 'sha256'}
            or type(initialization.get('bytes')) is not int or initialization['bytes'] <= 0
            or initialization.get('sha256') != PUBLISHED_SHA256 or base is not None):
        raise ValueError('exact published356M initialization bytes/SHA required; no Stage1/214 ancestor')
    return dict(initialization_kind=DIRECT, initialization_recorded=initialization)


def policy_sha(model):
    s = MODELS[model]
    return common.sha(dict(lora=s['lora'], audio_last1=s['audio_last1'], schedule=list(s['schedule'])))


def validate_restored(restored, model):
    s = MODELS[model]
    contract = CONTRACTS[model]
    source = source_fields(model, restored.get('initialization_recorded'), restored.get('base_initialization_recorded'))
    expected = dict(route=s['route'], schema_version=s['schema'], stage=s['stage'], step=STEP, cursor=[2, 0],
        geometry=contract['geometry'], scheduler_recorded=contract['scheduler'],
        training_code_recorded=contract['training_code'], published_initialization_verified=True,
        initial_checkpoint_sha256=PUBLISHED_SHA256, optimizer_restored=False, scheduler_restored=False,
        rng_restored=False, training_cursor_restored=False, **source, **training_fields(model))
    if (any(restored.get(k) != v for k, v in expected.items())
            or not re.fullmatch('[0-9a-f]{64}', str(restored.get('training_dataset_seal_recorded')))
            or any(k in restored for k in ('training_phase', 'continuation_recorded', 'provenance_admission', 'base_initialization_recorded'))):
        raise ValueError('saved exact T1/T2 final4264 model-only admission differs')
