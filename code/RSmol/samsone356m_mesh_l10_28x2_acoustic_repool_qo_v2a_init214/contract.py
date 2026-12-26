"""Isolated native356M / five-slot MeSH training contract (stdlib only)."""
from __future__ import annotations
import math
import json
from pathlib import Path
from samsone_spri_stage1_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
ROUTE = 'samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_5slot_fp32_prep214_2epochs_gbs128_v1'
SCHEMA = 520
STAGE = 'MESH_REPOOL_V2A_L10_28_PREP214_TWO_EPOCHS'
DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'
DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_TEXT = str(PACKAGE/'assets/smollm2-360m')
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 2, 1234
TEXT_EPOCHS = (1, 2)
PREPARE_STEPS = 214
PREPARE_LR = 1e-6
CORE_START, CORE_STOP = 9, 28  # zero-based half-open physical layer range
LOGICAL_LAYERS = 51
TRACE = tuple(range(CORE_START))+tuple(range(CORE_START,CORE_STOP))*2+tuple(range(CORE_STOP,32))
ROUTER_INIT_BIAS = {
    'write_pre': [0.,5.,0.,0.,0.], 'read_pre': [0.,4.8,-2.5,-2.5,-2.5],
    'write_0': [0.,0.,5.,0.,0.], 'read_0': [0.,4.8,1.85,-2.,-2.],
    'write_1': [0.,0.,0.,5.,0.], 'read_final': [-.5,-.5,4.,1.5,-.5],
}
BASE_ROLES=('projector_decay','projector_no_decay','core_decay','core_no_decay','other_lm_decay','other_lm_no_decay')
EXTRA_ROLES=('router','repool_decay','repool_no_decay','repool_projector_decay','repool_projector_no_decay')
PEAKS={'projector_decay': 3e-05, 'projector_no_decay': 3e-05, 'core_decay': 5e-05, 'core_no_decay': 5e-05, 'other_lm_decay': 5e-05, 'other_lm_no_decay': 5e-05, 'router': 0.0001, 'repool_decay': 0.0002, 'repool_no_decay': 0.0002, 'repool_projector_decay': 6e-05, 'repool_projector_no_decay': 6e-05}
DECAYS={role:0. if role.endswith('_no_decay') or role=='router' else .01 for role in PEAKS}
from .epoch_views import POLICY

REPOOL = {'version': 'question_options_local30_dynamic_fusion_window_gate_v2a', 'heads': 4, 'head_dim': 32, 'audio_width': 384, 'query_chunk': 32, 'temperature': 1.0, 'question_weight': 0.5, 'query': 'first Core direct output; token probability mean per region/head; dynamic region fusion with original prior; final head mean; exact BPE provenance', 'keys_values': 'one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window', 'padding': 'Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames', 'projector': 'independent P2 deep copy of initially loaded published P1; P2(Cnew)-P2(Cnative); both branches differentiable', 'injection': 'original X2 Audio only plus sigmoid(gamma_logit)*window_gate*projector_difference; original X2 second-router query', 'dynamic_fusion': 's=mean_projected_region_query dot mean_valid_projected_window_key /sqrt32; beta=softmax_region(log_prior+fusion_scale[head]*s)', 'window_gate': 'mean_head sum_region beta*2sigmoid(window_gate_scale[head]*s+window_gate_bias[head]); after P2 difference', 'v2a_parameters': 12, 'v2a_init': 'three four-head vectors all zero; prior fusion and unit gate', 'gamma_logit_init': -2.0, 'norm_eps': 1e-05, 'qk_init': 'xavier_uniform', 'norm_init': 'ones', 'bias': False, 'dropout': 0.0, 'retrieval_parameters': 173005, 'projector_parameters': 1292160, 'parameters': 1465165, 'original_audio': 'native pool30 ->50 all-valid mask unchanged', 'extra_position_encoding': False, 'feedback': 'full prompt two-pass conditioning; query never includes answer cue, target or generation; no claim of prompt-internal single-pass prefix causality'}
RECIPE = {'repool': {'version': 'question_options_local30_dynamic_fusion_window_gate_v2a', 'heads': 4, 'head_dim': 32, 'audio_width': 384, 'query_chunk': 32, 'temperature': 1.0, 'question_weight': 0.5, 'query': 'first Core direct output; token probability mean per region/head; dynamic region fusion with original prior; final head mean; exact BPE provenance', 'keys_values': 'one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window', 'padding': 'Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames', 'projector': 'independent P2 deep copy of initially loaded published P1; P2(Cnew)-P2(Cnative); both branches differentiable', 'injection': 'original X2 Audio only plus sigmoid(gamma_logit)*window_gate*projector_difference; original X2 second-router query', 'dynamic_fusion': 's=mean_projected_region_query dot mean_valid_projected_window_key /sqrt32; beta=softmax_region(log_prior+fusion_scale[head]*s)', 'window_gate': 'mean_head sum_region beta*2sigmoid(window_gate_scale[head]*s+window_gate_bias[head]); after P2 difference', 'v2a_parameters': 12, 'v2a_init': 'three four-head vectors all zero; prior fusion and unit gate', 'gamma_logit_init': -2.0, 'norm_eps': 1e-05, 'qk_init': 'xavier_uniform', 'norm_init': 'ones', 'bias': False, 'dropout': 0.0, 'retrieval_parameters': 173005, 'projector_parameters': 1292160, 'parameters': 1465165, 'original_audio': 'native pool30 ->50 all-valid mask unchanged', 'extra_position_encoding': False, 'feedback': 'full prompt two-pass conditioning; query never includes answer cue, target or generation; no claim of prompt-internal single-pass prefix causality'}, 'lora': False, 'text_epochs': [1, 2], 'text_view_policy': {'version': 'joint_four_epochs_exact_495_502_views_v1', 'text_epochs': [1, 2, 3, 4], 'legacy': {'version': 'four_epochs_legacy2_unused_gold_v1', 'seed': 1234, 'epoch1': 'original', 'epoch2': 's2_epoch2_uniform24_v1', 'epoch3': 'choose uniform permutation with gold position unused in epochs1-2', 'epoch4': 'choose uniform permutation with gold position unused in epochs1-3', 'key': 'original dataset seal/sample_key/epoch/seed; independent of rank/worker/global RNG', 'gold': 'inverse original slot identity; preserve full original answer body', 'maximum_distinct': '4 if first two gold positions differ, otherwise3'}, 'sample_order': 'randperm(seed+0),randperm(seed+1),randperm(seed+2),randperm(seed+3)', 'historical_views': 'all four trained once'}, 'experiment_id': 'REPOOL_V2A_L10_28_PREP214', 'route': 'samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214_5slot_fp32_prep214_2epochs_gbs128_v1', 'training_data_format': 'samsone_s2_original_recording_paths_filtered_v2', 'epochs': 2, 'seed': 1234, 'world_size': 8, 'microbatch': 4, 'accumulation': 4, 'dtype': 'float32', 'autocast': False, 'tf32': False, 'grad_scaler': False, 'dropout': 0.0, 'gradient_clipping': 1.0, 'use_cache': False, 'gradient_checkpointing': False, 'hidden_size': 960, 'physical_layers': 32, 'logical_layers': 51, 'layer_trace': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31], 'core_indices': [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 'core_start_layer': 10, 'core_end_layer': 28, 'loops': 2, 'memory_slots': 5, 'router_count': 6, 'added_parameters': 1493995, 'initialization': 'strict published356M; fresh routers/RePool/P2; own214 updates then model-only continuity and full training-state reset', 'revision': 'released_own214_model_only_two_epochs_v1', 'router_weight_init': 'zeros', 'router_bias_init': {'write_pre': [0.0, 5.0, 0.0, 0.0, 0.0], 'read_pre': [0.0, 4.8, -2.5, -2.5, -2.5], 'write_0': [0.0, 0.0, 5.0, 0.0, 0.0], 'read_0': [0.0, 4.8, 1.85, -2.0, -2.0], 'write_1': [0.0, 0.0, 0.0, 5.0, 0.0], 'read_final': [-0.5, -0.5, 4.0, 1.5, -0.5]}, 'memory': 'per-forward [B,5,T,960]; slot0 raw multimodal embeddings before Prelude; remaining slots zero', 'write': 'M_s += softmax(W(query)+bias)_s * value; all five slots writable', 'read': 'sum_s softmax(R(query)+bias)_s * M_s', 'query': 'Prelude output for pre pair; corresponding core INPUT for loop write/read pairs', 'trainable': ['from first update: projector/all32 decoder layers/final norm/all six routers/repool/copied P2'], 'frozen': ['Whisper/pooler eval', 'SEP', 'tied embedding/head'], 'adamw': {'betas': [0.9, 0.999], 'eps': 1e-08, 'weight_decay_by_role': {'projector_decay': 0.01, 'projector_no_decay': 0.0, 'core_decay': 0.01, 'core_no_decay': 0.0, 'other_lm_decay': 0.01, 'other_lm_no_decay': 0.0, 'router': 0.0, 'repool_decay': 0.01, 'repool_no_decay': 0.0, 'repool_projector_decay': 0.01, 'repool_projector_no_decay': 0.0}, 'foreach': False, 'fused': False}, 'initial_lr': 1e-06, 'final_lr_fraction': 0.1, 'warmup_ratio': 0.05, 'schedule': 'same original V2A phase1 two-epoch curve for preparation prefix and independent formal two-epoch cycle', 'loss': 'native HF shifted answer+EOS token mean per microbatch; actual microbatch mean and active-rank mean; one final exit; CE only', 'sequence': 'SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0', 'max_sequence_tokens': 8192, 'truncation': 'forbidden', 'sampling': 'preparation first214 E1 updates; formal restart E1 original/E2 exact495 uniform24; seed+0/1', 'audio': 'native SoundFile FP32/per-channel16k/mono/first30/right-pad480000/Whisper; encode once; original P1 once; independent P2 twice for reference/delta', 'staging': 'complete raw staging before preparation/probe/training; reuse once for both stages', 'prepare_steps': 214, 'reset': 'preserve ALL model tensors/Parameter identities; new Adam/schedule/seed+rank/RNG/data cursor/formal step0', 'peak_lr_by_role': {'projector_decay': 3e-05, 'projector_no_decay': 3e-05, 'core_decay': 5e-05, 'core_no_decay': 5e-05, 'other_lm_decay': 5e-05, 'other_lm_no_decay': 5e-05, 'router': 0.0001, 'repool_decay': 0.0002, 'repool_no_decay': 0.0002, 'repool_projector_decay': 6e-05, 'repool_projector_no_decay': 6e-05}}
RECIPE["text_view_policy"]=POLICY
RECIPE.update(revision='released_own214_constant1e6_model_only_two_epochs_v2',
    prepare_lr=PREPARE_LR,
    schedule='prepare214 all groups constant1e-6; reset all training state; independent original V2A phase1 formal two-epoch warmup+cosine unchanged')

def identity(path):
    path=Path(path)
    before=path.stat()
    result={'bytes':before.st_size,'sha256':sha256_file(path)}
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('file changed while hashing: '+str(path))
    return result

def geometry(rows,world=WORLD_SIZE,micro=MICRO_BATCH,accumulation=ACCUMULATION):
    if any(type(x) is not int or x<=0 for x in (rows,world,micro,accumulation)):raise ValueError('positive geometry required')
    batch=world*micro*accumulation;steps=math.ceil(rows/batch);total=2*steps
    warm=min(math.ceil(total*.05),total-1)
    return dict(rows=rows,world_size=world,microbatch=micro,accumulation=accumulation,global_batch_size=batch,
        epochs=2,text_epochs=[1,2],steps_per_epoch=steps,total_steps=total,warmup_steps=warm,
        prepare_steps=PREPARE_STEPS,prepare_checkpoint_steps=[100,200,214],
        checkpoint_steps=sorted({*range(1000,total,1000),warm,steps,total}-{0}),
        protected_checkpoint_steps=sorted({0,*range(1000,total,1000),warm,steps,total}-{0}),last_update_rows=rows%batch or batch)

def text_epoch(epoch):
    if type(epoch) is not int or epoch not in (0,1):raise ValueError('epoch must be0..1')
    return epoch+1

def cursor(step,g):
    if type(step) is not int or not 0<=step<=g['total_steps']:raise ValueError('invalid formal cursor')
    return divmod(step,g['steps_per_epoch'])

def lr_at(completed,g,role='core_decay'):
    if type(completed) is not int or not 0<=completed<=g['total_steps']:raise ValueError('invalid LR cursor')
    index=min(completed,g['total_steps']-1);start=1e-6;peak=PEAKS[role];end=peak*.1
    warm=g['warmup_steps'];length=g['total_steps']
    if index<warm:return start+(peak-start)*(index/(warm-1) if warm>1 else 0.)
    progress=(index-warm+1)/(length-warm)
    return end+(peak-end)*.5*(1+math.cos(math.pi*progress))

def lrs_at(completed,g):return {role:lr_at(completed,g,role) for role in PEAKS}
def stage_lr_at(completed,g,role,training_stage):
    if role not in PEAKS:raise ValueError('unknown optimizer role')
    if training_stage=='formal':return lr_at(completed,g,role)
    if training_stage!='prepare' or type(completed) is not int or not 0<=completed<=g['prepare_steps']:
        raise ValueError('invalid preparation LR stage/cursor')
    return PREPARE_LR

def stage_lrs_at(completed,g,training_stage):
    return {role:stage_lr_at(completed,g,role,training_stage) for role in PEAKS}

def moment_steps(completed,g,role):return completed

def code_identity():
    paths=[*PACKAGE.rglob('*.py'),*PACKAGE.rglob('*.json'),PACKAGE/'run.sh',ROOT/('run_'+PACKAGE.name+'_3090.sh')]
    paths += [ROOT/'samsone_stage1'/n for n in ('runtime.py','common.py','audio.py','__init__.py','prune_map.json','upstream_manifest.json')]
    paths += list((ROOT/'samsone_stage1/vendor').rglob('*.py'))
    paths += list((ROOT/'samsone_stage1/assets/whisper-tiny').glob('*.json'))
    for package in ('samsone_spri_stage1_manifest_merge','samsone_spri_stage1_manifest_filter',
                    'samsone_spri_stage1_data_prepare','samsone_s2_data_prepare','mizar_s3_data_prepare'):
        paths += list((ROOT/package).glob('*.py'))
    paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py']
    return digest({p.relative_to(ROOT).as_posix():digest(p.read_bytes().replace(b'\r\n',b'\n').hex()) for p in sorted(set(paths))})

def seal_json(path,value):
    value=dict(value);value['seal_sha256']=digest(value);write_json(path,value);return value

def load_sealed(path):
    import json
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('seal_sha256')!=digest({k:v for k,v in value.items() if k!='seal_sha256'}):
        raise ValueError('invalid seal: '+str(path))
    return value
