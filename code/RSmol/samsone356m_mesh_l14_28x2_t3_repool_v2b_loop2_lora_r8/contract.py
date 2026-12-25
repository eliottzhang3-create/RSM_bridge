"""Isolated native356M / five-slot MeSH training contract (stdlib only)."""
from __future__ import annotations
import math
from pathlib import Path
from samsone_spri_stage1_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
ROUTE = 'samsone356m_mesh_l14_28x2_t3_repool_v2a_loop2_lora_r8_5slot_fp32_2epochs_gbs128_init504_step214_v2'
SCHEMA = 511
STAGE = 'MESH_T3_V2A_INIT504_STEP214_TWO_EPOCHS'
DEFAULT_CHECKPOINT = '/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt'
DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_TEXT = str(PACKAGE/'assets/smollm2-360m')
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 2, 1234
CORE_START, CORE_STOP = 13, 28  # zero-based half-open physical layer range
LOGICAL_LAYERS = 47
TRACE = tuple(range(CORE_START))+tuple(range(CORE_START,CORE_STOP))*2+tuple(range(CORE_STOP,32))
ROUTER_INIT_BIAS = {
    'write_pre': [0.,5.,0.,0.,0.], 'read_pre': [0.,4.8,-2.5,-2.5,-2.5],
    'write_0': [0.,0.,5.,0.,0.], 'read_0': [0.,4.8,1.85,-2.,-2.],
    'write_1': [0.,0.,0.,5.,0.], 'read_final': [-.5,-.5,4.,1.5,-.5],
}
EXPERIMENT = 3
TEXT_EPOCHS = (1,2)
PEAKS = {'projector_decay': 3e-05, 'projector_no_decay': 3e-05, 'core_decay': 5e-05, 'core_no_decay': 5e-05, 'other_lm_decay': 5e-05, 'other_lm_no_decay': 5e-05, 'router': 0.0001, 'repool_decay': 0.0002, 'repool_no_decay': 0.0002, 'repool_projector_decay': 6e-05, 'repool_projector_no_decay': 6e-05, 'lora': 0.0001}
DECAYS = {'projector_decay': 0.01, 'projector_no_decay': 0.0, 'core_decay': 0.01, 'core_no_decay': 0.0, 'other_lm_decay': 0.01, 'other_lm_no_decay': 0.0, 'router': 0.0, 'repool_decay': 0.01, 'repool_no_decay': 0.0, 'repool_projector_decay': 0.01, 'repool_projector_no_decay': 0.0, 'lora': 0.01}
INITIALS = {'projector_decay': 1e-06, 'projector_no_decay': 1e-06, 'core_decay': 1e-06, 'core_no_decay': 1e-06, 'other_lm_decay': 1e-06, 'other_lm_no_decay': 1e-06, 'router': 1e-06, 'repool_decay': 1e-06, 'repool_no_decay': 1e-06, 'repool_projector_decay': 1e-06, 'repool_projector_no_decay': 1e-06, 'lora': 1e-06}
LORA = {'rank': 8, 'alpha': 16, 'scaling': 2.0, 'dropout': 0.0, 'enabled_loop': 1, 'layers': [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 'targets': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'], 'A_init': 'independent Kaiming in isolated CPU RNG seed1234; same T2/T3', 'B_init': 'zeros', 'parameters': 2035200, 'base_trainable': True, 'scope': 'all sequence positions in second core pass only'}
REPOOL = {'version': 'question_options_local30_dynamic_fusion_window_gate_v2a', 'heads': 4, 'head_dim': 32, 'audio_width': 384, 'query_chunk': 32, 'temperature': 1.0, 'question_weight': 0.5, 'query': 'first Core direct output; token probability mean per region/head; dynamic region fusion with original prior; final head mean; exact BPE provenance', 'keys_values': 'one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window', 'padding': 'Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames', 'projector': 'inherit learned independent504 P2 including LayerNorm; no post-load P1 copy; both P2 terms differentiable', 'injection': 'original X2 Audio only plus sigmoid(gamma_logit)*window_gate*projector_difference; original X2 second-router query', 'gamma_logit_init': -2.0, 'norm_eps': 1e-05, 'qk_init': 'xavier_uniform', 'norm_init': 'ones', 'bias': False, 'dropout': 0.0, 'retrieval_parameters': 173005, 'projector_parameters': 1292160, 'parameters': 1465165, 'original_audio': 'native pool30 ->50 all-valid mask unchanged', 'extra_position_encoding': False, 'feedback': 'full prompt two-pass conditioning; query never includes answer cue, target or generation; no claim of prompt-internal single-pass prefix causality', 'dynamic_fusion': 's=mean_projected_region_query dot mean_valid_projected_window_key /sqrt32; beta=softmax_region(log_prior+fusion_scale[head]*s)', 'window_gate': 'mean_head sum_region beta*2sigmoid(window_gate_scale[head]*s+window_gate_bias[head]); after P2 difference', 'v2a_parameters': 12, 'v2a_init': 'three new4-dim vectors zero; original504 prior and unit window gate', 'common_initialization': 'inherit learned504 Q/K/Norm/gamma/P1/P2/routers; constructor Xavier/ones/-2 are overwritten'}
from .epoch_views import POLICY
import json
SOURCE_CONTRACT=json.loads((PACKAGE/'source_contract_504_step214.json').read_text(encoding='utf-8'))
RECIPE = {'text_view_policy': {'version': 's2_epoch2_uniform24_v1', 'permutation_seed': 1234, 'epoch1': 'original', 'epoch2': 'uniform_all24_including_identity', 'key': 'dataset_seal+sample_key+epoch2+permutation_seed', 'gold': 'inverse original slot index; preserve original answer body', 'rng': 'SHA256 rejection sampling; no global/rank/worker RNG'}, 'experiment_id': 'MESH_T3_V2A_INIT504_STEP214', 'route': 'samsone356m_mesh_l14_28x2_t3_repool_v2a_loop2_lora_r8_5slot_fp32_2epochs_gbs128_init504_step214_v2', 'training_data_format': 'samsone_s2_original_recording_paths_filtered_v2', 'epochs': 2, 'seed': 1234, 'world_size': 8, 'microbatch': 4, 'accumulation': 4, 'dtype': 'float32', 'autocast': False, 'tf32': False, 'grad_scaler': False, 'dropout': 0.0, 'gradient_clipping': 1.0, 'use_cache': False, 'gradient_checkpointing': False, 'hidden_size': 960, 'physical_layers': 32, 'logical_layers': 47, 'layer_trace': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31], 'core_indices': [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 'core_start_layer': 14, 'core_end_layer': 28, 'loops': 2, 'memory_slots': 5, 'router_count': 6, 'added_parameters': 3529195, 'initialization': 'complete original504 step214 model-only; new12 V2A zeros and Loop2 r8 B0; new Adam/RNG/schedule/cursor0; full two epochs', 'router_weight_init': 'inherit learned504 step214', 'router_bias_init': 'inherit learned504 step214', 'memory': 'per-forward [B,5,T,960]; slot0 raw multimodal embeddings before Prelude; remaining slots zero', 'write': 'M_s += softmax(W(query)+bias)_s * value; all five slots writable', 'read': 'sum_s softmax(R(query)+bias)_s * M_s', 'query': 'Prelude output for pre pair; corresponding core INPUT for loop write/read pairs', 'trainable': ['P1/all32 LM/FinalNorm/six routers/inherited RePool/P2/new12 V2A', 'new second-loop LoRA; shared base also trained'], 'frozen': ['Whisper/pooler eval', 'SEP', 'tied embedding/head'], 'adamw': {'betas': [0.9, 0.999], 'eps': 1e-08, 'weight_decay_by_role': {'projector_decay': 0.01, 'projector_no_decay': 0.0, 'core_decay': 0.01, 'core_no_decay': 0.0, 'other_lm_decay': 0.01, 'other_lm_no_decay': 0.0, 'router': 0.0, 'repool_decay': 0.01, 'repool_no_decay': 0.0, 'repool_projector_decay': 0.01, 'repool_projector_no_decay': 0.0, 'lora': 0.01}, 'foreach': False, 'fused': False}, 'peak_lr_by_role': {'projector_decay': 3e-05, 'projector_no_decay': 3e-05, 'core_decay': 5e-05, 'core_no_decay': 5e-05, 'other_lm_decay': 5e-05, 'other_lm_no_decay': 5e-05, 'router': 0.0001, 'repool_decay': 0.0002, 'repool_no_decay': 0.0002, 'repool_projector_decay': 6e-05, 'repool_projector_no_decay': 6e-05, 'lora': 0.0001}, 'initial_lr': 1e-06, 'final_lr_fraction': 0.1, 'warmup_ratio': 0.05, 'schedule': 'ceil5% linear warmup then cosine across both epochs; first/peak/final actual-update endpoints', 'loss': 'native HF shifted answer+EOS token mean per microbatch; actual microbatch mean and active-rank mean; one final exit; CE only', 'sequence': 'SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0', 'max_sequence_tokens': 8192, 'truncation': 'forbidden', 'sampling': 'randperm(seed+epoch); no replacement/padding/dropped tail', 'audio': 'native SoundFile FP32/per-channel16k/mono/first30/right-pad480000/Whisper; encode and project once', 'staging': 'complete raw-byte staging and all-rank barrier before model/probe/training', 'text_epochs': [1, 2], 'experiment': 3, 'comparison': 'same504 step214 model and two fresh views asT4; T1/T2 released-init history differs', 'initial_lr_by_role': {'projector_decay': 1e-06, 'projector_no_decay': 1e-06, 'core_decay': 1e-06, 'core_no_decay': 1e-06, 'other_lm_decay': 1e-06, 'other_lm_no_decay': 1e-06, 'router': 1e-06, 'repool_decay': 1e-06, 'repool_no_decay': 1e-06, 'repool_projector_decay': 1e-06, 'repool_projector_no_decay': 1e-06, 'lora': 1e-06}, 'lora': {'rank': 8, 'alpha': 16, 'scaling': 2.0, 'dropout': 0.0, 'enabled_loop': 1, 'layers': [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27], 'targets': ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'], 'A_init': 'independent Kaiming in isolated CPU RNG seed1234; same T2/T3', 'B_init': 'zeros', 'parameters': 2035200, 'base_trainable': True, 'scope': 'all sequence positions in second core pass only'}, 'acoustic': False, 'audio_last1': False, 'repool': {'version': 'question_options_local30_dynamic_fusion_window_gate_v2a', 'heads': 4, 'head_dim': 32, 'audio_width': 384, 'query_chunk': 32, 'temperature': 1.0, 'question_weight': 0.5, 'query': 'first Core direct output; token probability mean per region/head; dynamic region fusion with original prior; final head mean; exact BPE provenance', 'keys_values': 'one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window', 'padding': 'Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames', 'projector': 'inherit learned independent504 P2 including LayerNorm; no post-load P1 copy; both P2 terms differentiable', 'injection': 'original X2 Audio only plus sigmoid(gamma_logit)*window_gate*projector_difference; original X2 second-router query', 'gamma_logit_init': -2.0, 'norm_eps': 1e-05, 'qk_init': 'xavier_uniform', 'norm_init': 'ones', 'bias': False, 'dropout': 0.0, 'retrieval_parameters': 173005, 'projector_parameters': 1292160, 'parameters': 1465165, 'original_audio': 'native pool30 ->50 all-valid mask unchanged', 'extra_position_encoding': False, 'feedback': 'full prompt two-pass conditioning; query never includes answer cue, target or generation; no claim of prompt-internal single-pass prefix causality', 'dynamic_fusion': 's=mean_projected_region_query dot mean_valid_projected_window_key /sqrt32; beta=softmax_region(log_prior+fusion_scale[head]*s)', 'window_gate': 'mean_head sum_region beta*2sigmoid(window_gate_scale[head]*s+window_gate_bias[head]); after P2 difference', 'v2a_parameters': 12, 'v2a_init': 'three new4-dim vectors zero; original504 prior and unit window gate', 'common_initialization': 'inherit learned504 Q/K/Norm/gamma/P1/P2/routers; constructor Xavier/ones/-2 are overwritten'}, 'revision': 'v2a_init504_step214_two_epochs_v2', 'source_model_step': 214, 'source_model_contract_sha256': '4693fd5efcceaf1cbf1e93ed7acd7657a52fc8c13d6aaf71e8933c17a05d383c'}
RECIPE['text_view_policy']=POLICY


def identity(path):
    path=Path(path)
    before=path.stat()
    result={'bytes':before.st_size,'sha256':sha256_file(path)}
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('file changed while hashing: '+str(path))
    return result

def geometry(rows,world=WORLD_SIZE,micro=MICRO_BATCH,accumulation=ACCUMULATION):
    if any(type(x) is not int or x<=0 for x in (rows,world,micro,accumulation)):
        raise ValueError('positive integer geometry required')
    batch=world*micro*accumulation
    steps=math.ceil(rows/batch);total=EPOCHS*steps
    warm=min(math.ceil(total*.05),total-1)
    return dict(rows=rows,world_size=world,microbatch=micro,accumulation=accumulation,
        global_batch_size=batch,epochs=EPOCHS,steps_per_epoch=steps,total_steps=total,
        warmup_steps=warm,last_update_rows=rows%batch or batch,
        checkpoint_steps=sorted({*range(1000,total,1000),warm,steps,total}-{0}))

def lr_at(completed,g,role='lm_decay'):
    peak=PEAKS[role];index=min(completed,g['total_steps']-1);warm=g['warmup_steps']
    if index<warm:
        return INITIALS[role]+(peak-INITIALS[role])*(index/(warm-1) if warm>1 else 1.)
    progress=(index-warm+1)/(g['total_steps']-warm)
    # Keep the parent's exact floating evaluation order for the RePool/P2
    # curves; shared baseline roles retain495's original expression below.
    if role.startswith('repool'):
        end=peak*.1
        return end+(peak-end)*.5*(1+math.cos(math.pi*progress))
    return .1*peak+.9*peak*.5*(1+math.cos(math.pi*progress))

def lrs_at(completed,g):
    return {role:lr_at(completed,g,role) for role in PEAKS}

def cursor(step,g):
    if type(step) is not int or not 0<=step<=g['total_steps']:
        raise ValueError('invalid update cursor')
    return divmod(step,g['steps_per_epoch'])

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


def text_epoch(epoch):
    if type(epoch) is not int or epoch not in (0,1):raise ValueError('epoch must be0..1')
    return TEXT_EPOCHS[epoch]

def moment_steps(completed,g,role):return completed
