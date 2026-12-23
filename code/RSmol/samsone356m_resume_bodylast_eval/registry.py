"""Exact schema499/498 checkpoints; training identity never changes benchmark order or eval seed."""
import copy
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
NAMESPACE='samsone356m_resume_bodylast_eval_fp32_step4264_v1'
STEP=4264
EVALUATION_SEED=1234
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256='8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
MODELS={'t1_resume3000_original': {'package': 'samsone356m_t1_resume3000_original',
                            'route': 'samsone356m_t1_resume3000_original_fp32_2epochs_gbs128_s1lr_v1',
                            'run': 'formal_20261223_170333200377444',
                            'schema': 499,
                            'stage': 'T1_RESUME3000_ORIGINAL_S2',
                            'experiment_id': 'T1_RESUME3000_ORIGINAL',
                            'training_seed': 1234,
                            'training_text_view_policy': {'version': 't1_step3000_original_continuation_v1',
                                                          'source_step': 3000,
                                                          'inherited_history': 'original T1: epoch1 original, epoch2 '
                                                                               'prefix uniform24',
                                                          'continuation': 'original manifest question/choices/answer; '
                                                                          'no option permutation',
                                                          'sample_order': 'retain source randperm(seed+epoch) and '
                                                                          'exact update cursor',
                                                          'supervision': 'original complete answer label/body/EOS'},
                            'kind': 'native',
                            'slots': 0,
                            'loops': 1,
                            'core': None,
                            'schedule': (0,
                                         1,
                                         2,
                                         3,
                                         4,
                                         5,
                                         6,
                                         7,
                                         8,
                                         9,
                                         10,
                                         11,
                                         12,
                                         13,
                                         14,
                                         15,
                                         16,
                                         17,
                                         18,
                                         19,
                                         20,
                                         21,
                                         22,
                                         23,
                                         24,
                                         25,
                                         26,
                                         27,
                                         28,
                                         29,
                                         30,
                                         31),
                            'routers': (),
                            'added_parameters': 0,
                            'output_projection': False,
                            'choice_weight': 0.0,
                            'initialization_kind': 'original491_step3000_full_state_continuation',
                            'acoustic': None,
                            'provenance_checkpoint': '/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1/formal_20261222_145903033622755/formal/checkpoints/model--step-3000.ckpt'},
 'acoustic_bodylast_qnorm': {'package': 'samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm',
                             'route': 'samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1',
                             'run': 'formal_20261223_154945359977161',
                             'schema': 498,
                             'stage': 'MESH_L14_28_ACOUSTIC_BODYLAST_QNORM_DIRECT_S2',
                             'experiment_id': 'ACOUSTIC_BODYLAST_QNORM',
                             'training_seed': 1234,
                             'training_text_view_policy': {'version': 's2_epoch2_uniform24_v1',
                                                           'permutation_seed': 1234,
                                                           'epoch1': 'original',
                                                           'epoch2': 'uniform_all24_including_identity',
                                                           'key': 'dataset_seal+sample_key+epoch2+permutation_seed',
                                                           'gold': 'inverse original slot index; preserve original '
                                                                   'answer body',
                                                           'rng': 'SHA256 rejection sampling; no global/rank/worker '
                                                                  'RNG'},
                             'kind': 'mesh',
                             'slots': 5,
                             'loops': 2,
                             'core': (13, 28),
                             'schedule': (0,
                                          1,
                                          2,
                                          3,
                                          4,
                                          5,
                                          6,
                                          7,
                                          8,
                                          9,
                                          10,
                                          11,
                                          12,
                                          13,
                                          14,
                                          15,
                                          16,
                                          17,
                                          18,
                                          19,
                                          20,
                                          21,
                                          22,
                                          23,
                                          24,
                                          25,
                                          26,
                                          27,
                                          13,
                                          14,
                                          15,
                                          16,
                                          17,
                                          18,
                                          19,
                                          20,
                                          21,
                                          22,
                                          23,
                                          24,
                                          25,
                                          26,
                                          27,
                                          28,
                                          29,
                                          30,
                                          31),
                             'routers': ('write_pre', 'read_pre', 'write_0', 'read_0', 'write_1', 'read_final'),
                             'added_parameters': 373854,
                             'output_projection': False,
                             'choice_weight': 0.0,
                             'initialization_kind': 'original498_step214_model_only_new_two_epochs',
                             'acoustic': {'version': 'option_body_last_acoustic_qnorm_v1',
                                          'heads': 4,
                                          'head_dim': 32,
                                          'audio_width': 384,
                                          'query': 'first Core direct output at the last nonblank BODY token per '
                                                   'option; learned RMSNorm hidden-axis eps1e-5',
                                          'kv': 'one frozen Whisper final1500; masked mean pool10 ->150 per segment; '
                                                'ordered segments',
                                          'injection': 'post-read0 original X2 plus delta only at each same BODY-last '
                                                       'position -> Core2; no broadcast',
                                          'second_router_query': 'unmodified original X2 for write1/read_final; no '
                                                                 'detach',
                                          'mask': 'ceil(valid_samples/320) encoder frames; masked partial-bin mean; '
                                                  'exclude empty bins',
                                          'original_audio': 'native pool30 ->50; original all-valid native mask '
                                                            'unchanged',
                                          'empty_body': 'no query/no injection; keep row and supervision; no label '
                                                        'fallback',
                                          'norm_init': 'ones',
                                          'qkv_init': 'xavier_uniform',
                                          'output_init': 'zeros',
                                          'bias': False,
                                          'parameters': 345024,
                                          'extra_position_encoding': False,
                                          'gate': False,
                                          'dropout': 0.0},
                             'provenance_checkpoint': '/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_015051626117189/formal/checkpoints/model--step-214.ckpt'}}
BENCHMARK='mmau_pro_mcq'
ROWS=dict(mmau=1000,mmar=1000,mmau_pro_mcq=4592,adqa=3000)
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
    """Stdlib-only recorded training provenance, distinct from fixed evaluation."""
    s=MODELS[model]
    value=dict(experiment_id=s['experiment_id'],training_seed=s['training_seed'],
        training_text_view_policy=copy.deepcopy(s['training_text_view_policy']),
        evaluation_seed=EVALUATION_SEED,evaluation_option_order='original_benchmark_order',
        acoustic_policy=copy.deepcopy(s['acoustic']),
        evaluation_query_policy='original_prompt_body_last_nonblank_native_bpe_v1' if s['acoustic'] else None)
    if recipe is not None and (recipe.get('experiment_id')!=value['experiment_id']
            or recipe.get('seed')!=value['training_seed'] or recipe.get('text_view_policy')!=value['training_text_view_policy']
            or recipe.get('acoustic')!=value['acoustic_policy']):
        raise ValueError('registered experiment/training seed/text-view policy differs')
    return value


def source_fields(model,initialization,base=None):
    if (model not in MODELS or not isinstance(initialization,dict) or set(initialization)!={'bytes','sha256'}
            or type(initialization['bytes']) is not int or initialization['bytes']<=0
            or not re.fullmatch('[0-9a-f]{64}',str(initialization['sha256'])) or base is not None
            or MODELS[model]['schema']==499 and initialization['sha256']!=PUBLISHED_SHA256):
        raise ValueError('registered initialization identity differs; 499 published ancestor or498 step214 source required')
    return dict(initialization_kind=MODELS[model]['initialization_kind'],initialization_recorded=initialization)
