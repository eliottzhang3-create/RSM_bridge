"""Exact schema521 own-preparation and revised schema511 init504 identities; stdlib."""
import copy
import json
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
NAMESPACE = 'samsone356m_v2a_l5_t3_eval_fp32_v1'
STEP, EVALUATION_SEED = 4264, 1234
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
ROUTERS = ('write_pre', 'read_pre', 'write_0', 'read_0', 'write_1', 'read_final')
CONTRACTS = json.loads((PACKAGE/'contracts.json').read_text(encoding='utf-8'))
SOURCE = json.loads((PACKAGE/'source_contract_504_step214.json').read_text(encoding='utf-8'))
L5, T3 = tuple(CONTRACTS)
MODELS = {key: dict(variant=key, step=4264, package=s['package'], route=s['route'], run=s['run'], schema=s['schema'],
    stage=s['stage'], experiment_id=s['recipe']['experiment_id'], kind='mesh', slots=5, loops=2, routers=ROUTERS,
    core=(s['recipe']['core_start_layer']-1, 28), schedule=tuple(s['recipe']['layer_trace']),
    lora=s['recipe']['lora'], repool=s['recipe']['repool'], acoustic=False, output_projection=False, choice_weight=0.,
    added_parameters=s['recipe']['added_parameters'], initialization_kind='released_own214_reset_E1_E2' if key == L5 else 'original504_step214_model_only_E1_E2')
    for key, s in CONTRACTS.items()}
VARIANTS = tuple(MODELS)
ROWS = dict(mmau=1000, mmar=1000, adqa=3000, mmau_pro_mcq=4592)
BENCHMARK = 'mmau_pro_mcq'
SOURCE_ROWS, EXCLUDED_ROWS, UNIQUE_AUDIO = 5305, 713, 5039
EXPECTED_SEAL = 'ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS = {f'{m}-{t}': (m, t) for m in MODELS for t in ROWS}


def checkpoint(model):
    s = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/'formal/checkpoints/model--step-4264.ckpt'


def initial(model): return Path(CONTRACTS[model]['initial_checkpoint'])


def preparation(model):
    if model != L5: raise ValueError('only L5 has its own preparation')
    return checkpoint(model).parent.parent.parent/'preparation/checkpoints/model--step-214.ckpt'


def output(model, benchmark, root=None):
    if benchmark not in ROWS: raise ValueError('unknown task')
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/'step-4264'/benchmark


def stamp(value):
    return (isinstance(value, dict) and set(value) == {'bytes', 'sha256'} and type(value['bytes']) is int and value['bytes'] > 0
            and bool(re.fullmatch('[0-9a-f]{64}', str(value['sha256']))))


def source_fields(model, initialization, base=None):
    if (model not in MODELS or not stamp(initialization) or base is not None
            or model == L5 and initialization['sha256'] != PUBLISHED_SHA256):
        raise ValueError('model-specific initialization bytes/SHA required')
    return dict(initialization_kind=MODELS[model]['initialization_kind'], initialization_recorded=initialization)


def training_fields(model, recipe=None):
    s, c = MODELS[model], CONTRACTS[model]
    if recipe is not None and recipe != c['recipe']: raise ValueError('exact registered producer recipe differs')
    return dict(experiment_id=s['experiment_id'], model_variant=model, training_seed=1234, training_text_epochs=[1, 2],
        completed_training_text_epochs=[1, 2], completed_training_epochs=2, completed_training_rows=545648,
        inherited_source_step=214, inherited_source_rows=27392, total_training_rows_with_inherited_source=573040,
        source_history='own_L5_V2A_preparation' if model == L5 else 'original504_L14_28_preparation',
        training_text_view_policy=copy.deepcopy(c['recipe']['text_view_policy']), evaluation_seed=1234,
        evaluation_option_order='original_benchmark_order', acoustic_policy=None, repool_policy=copy.deepcopy(s['repool']),
        lora_policy=copy.deepcopy(s['lora']), evaluation_query_policy='original_prompt_question_option_bodies_native_bpe_v1')


def policy_sha(model):
    s = MODELS[model]
    return common.sha(dict(repool=s['repool'], lora=s['lora'], schedule=list(s['schedule'])))


def validate_receipt(receipt):
    keys = {'steps', 'checkpoint', 'checkpoint_identity', 'model_sha256', 'reset_seed', 'optimizer_reset', 'rng_reset', 'data_cursor_reset'}
    if (not isinstance(receipt, dict) or set(receipt) != keys or receipt['steps'] != 214 or receipt['reset_seed'] != 1234
            or not isinstance(receipt['checkpoint'], str) or not stamp(receipt['checkpoint_identity'])
            or Path(receipt['checkpoint']).as_posix()!=preparation(L5).as_posix()
            or not re.fullmatch('[0-9a-f]{64}', str(receipt['model_sha256']))
            or any(receipt[k] is not True for k in ('optimizer_reset', 'rng_reset', 'data_cursor_reset'))):
        raise ValueError('exact own214 model-continuity/reset receipt required')


def validate_restored(r, model):
    s, c = MODELS[model], CONTRACTS[model]
    expected = dict(route=s['route'], schema_version=s['schema'], stage=s['stage'], step=4264, cursor=[2, 0],
        geometry=c['geometry'], scheduler_recorded=c['scheduler'], training_code_recorded=c['training_code'],
        target_only_for_inference=True, optimizer_restored=False, scheduler_restored=False, rng_restored=False,
        training_cursor_restored=False, **source_fields(model, r.get('initialization_recorded')), **training_fields(model))
    a = r.get('source_admission', {})
    if (any(r.get(k) != v for k, v in expected.items())
            or not re.fullmatch('[0-9a-f]{64}', str(r.get('training_dataset_seal_recorded')))
            or a.get('status') != 'PASS' or a.get('source_training_state_restored') is not False
            or a.get('source_dataset_seal') != r['training_dataset_seal_recorded']
            or any(k in r for k in ('training_phase', 'base_initialization_recorded', 'continuation_recorded'))):
        raise ValueError('saved target/source/two-epoch model-only admission differs')
    if model == L5:
        receipt = r.get('preparation_receipt')
        validate_receipt(receipt)
        if (r.get('progress') != dict(training_stage='formal', stage_step=4264, physical_updates=4478)
                or a.get('kind') != 'own_preparation214' or a.get('source_identity') != receipt['checkpoint_identity']
                or a.get('source_model_sha256') != receipt['model_sha256']
                or r.get('initial_checkpoint_sha256') != PUBLISHED_SHA256):
            raise ValueError('saved own214 preparation/progress/published admission differs')
    elif (a.get('kind') != 'original504_step214' or a.get('source_schema') != 504 or a.get('source_step') != 214
            or a.get('source_identity') != r['initialization_recorded'] or a.get('source_route') != SOURCE['route']
            or a.get('source_code') != SOURCE['code'] or a.get('source_contract_snapshot_sha256') != common.sha(SOURCE)
            or a.get('published_ancestor_sha256') != PUBLISHED_SHA256
            or r.get('initial_checkpoint_sha256') != r['initialization_recorded']['sha256']
            or 'progress' in r or 'preparation_receipt' in r):
        raise ValueError('saved original504 step214 lineage differs')
