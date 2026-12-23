"""Isolated native356M / five-slot MeSH training contract (stdlib only)."""
from __future__ import annotations
import math
from pathlib import Path
from samsone_spri_stage1_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
ROUTE = 'samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_5slot_fp32_4epochs_gbs128_two_phase_v1'
SCHEMA = 500
STAGE = 'MESH_ACOUSTIC_LOOP2_LORA_FOUR_EPOCHS'
DEFAULT_CHECKPOINT = '/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt'
DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_TEXT = str(PACKAGE/'assets/smollm2-360m')
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 4, 1234
CORE_START, CORE_STOP = 13, 28  # zero-based half-open physical layer range
LOGICAL_LAYERS = 47
TRACE = tuple(range(CORE_START))+tuple(range(CORE_START,CORE_STOP))*2+tuple(range(CORE_STOP,32))
ROUTER_INIT_BIAS = {
    'write_pre': [0.,5.,0.,0.,0.], 'read_pre': [0.,4.8,-2.5,-2.5,-2.5],
    'write_0': [0.,0.,5.,0.,0.], 'read_0': [0.,4.8,1.85,-2.,-2.],
    'write_1': [0.,0.,0.,5.,0.], 'read_final': [-.5,-.5,4.,1.5,-.5],
}
BASE_ROLES=('projector_decay','projector_no_decay','core_decay','core_no_decay','other_lm_decay','other_lm_no_decay')
EXTRA_ROLES=('router','acoustic_decay','acoustic_no_decay','lora')
PEAKS={**{role:2e-5 if role.startswith('core') else 1e-5 for role in BASE_ROLES},
    'router':6e-5,'acoustic_decay':6e-5,'acoustic_no_decay':6e-5,'lora':6e-5}
DECAYS={role:0. if role.endswith('_no_decay') or role=='router' else .01 for role in PEAKS}
LORA=dict(rank=8,alpha=16,scaling=2.,dropout=0.,enabled_loop=1,
    targets=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
        'mlp.gate_proj','mlp.up_proj','mlp.down_proj'],layers=list(range(13,28)),
    A_init='kaiming_uniform',B_init='zeros',parameters=2035200)
PHASES=dict(boundary_epoch=2,warmup_ratio=.05,optimizer='retain extra moments; base lazy Adam starts at phaseB',
    A=dict(acoustic=[1e-6,2e-4,2e-5],lora=[1e-6,1e-4,1e-5],router=[5e-6,5e-6,5e-6],base='frozen'),
    B=dict(core=[1e-6,2e-5,2e-6],other=[1e-6,1e-5,1e-6],extras=[5e-6,6e-5,6e-6]))
from .epoch_views import POLICY

ACOUSTIC = dict(version='option_token_acoustic_qnorm_v1',heads=4,head_dim=32,audio_width=384,
    query='first Core direct output at every option-label/body token; learned RMSNorm hidden-axis eps1e-5',
    kv='one frozen Whisper final1500; masked mean pool10 ->150 per segment; ordered segments',
    injection='post-read0 original X2 plus delta at option positions -> Core2',
    second_router_query='unmodified original X2 for write1/read_final; no detach',
    mask='ceil(valid_samples/320) encoder frames; masked partial-bin mean; exclude empty bins',
    original_audio='native pool30 ->50; original all-valid native mask unchanged',
    norm_init='ones',qkv_init='xavier_uniform',output_init='zeros',bias=False,
    parameters=345024,extra_position_encoding=False,gate=False,dropout=0.)

RECIPE = dict(acoustic=ACOUSTIC,lora=LORA,phases=PHASES,text_view_policy=POLICY,experiment_id="ACOUSTIC_LOOP2_LORA4",route=ROUTE, training_data_format=FORMAT, epochs=EPOCHS, seed=SEED,
    world_size=WORLD_SIZE,microbatch=MICRO_BATCH,accumulation=ACCUMULATION,
    dtype='float32',autocast=False,tf32=False,grad_scaler=False,dropout=0.,
    gradient_clipping=1.,use_cache=False,gradient_checkpointing=False,
    hidden_size=960,physical_layers=32,logical_layers=LOGICAL_LAYERS,layer_trace=list(TRACE),
    core_indices=list(range(CORE_START,CORE_STOP)),core_start_layer=14,core_end_layer=28,loops=2,memory_slots=5,router_count=6,added_parameters=2409054,
    initialization='complete trained495 step4264 model and routers; new acoustic/second-loop LoRA; fresh optimizer/schedule/RNG/cursor; four additional epochs',
    router_weight_init='inherit complete trained495 values',router_bias_init='inherit complete trained495 values',
    memory='per-forward [B,5,T,960]; slot0 raw multimodal embeddings before Prelude; remaining slots zero',
    write='M_s += softmax(W(query)+bias)_s * value; all five slots writable',
    read='sum_s softmax(R(query)+bias)_s * M_s',
    query='Prelude output for pre pair; corresponding core INPUT for loop write/read pairs',
    trainable=['phaseA: acoustic/LoRA/all six routers only','phaseB: add projector/all32 decoder layers/final norm'],
    frozen=['Whisper/pooler eval','SEP','tied embedding/head'],
    adamw=dict(betas=[.9,.999],eps=1e-8,weight_decay_by_role=DECAYS,foreach=False,fused=False),
    peak_lr_by_role=PEAKS,initial_lr=1e-6,final_lr_fraction=.1,warmup_ratio=.05,
    schedule='independent 5% warmup+cosine per two-epoch phase; phaseA router constant; phaseB extras start5e-6',
    loss='native HF shifted answer+EOS token mean per microbatch; actual microbatch mean and active-rank mean; one final exit; CE only',
    sequence='SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0',
    max_sequence_tokens=8192,truncation='forbidden',sampling='randperm(seed+epoch); no replacement/padding/dropped tail',
    audio='native SoundFile FP32/per-channel16k/mono/first30/right-pad480000/Whisper; encode and project once',
    staging='complete raw-byte staging on node before any model/gradient; one private tmpfs for four epochs')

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
    phase_steps=2*steps;warm=min(math.ceil(phase_steps*.05),phase_steps-1)
    return dict(rows=rows,world_size=world,microbatch=micro,accumulation=accumulation,
        global_batch_size=batch,epochs=EPOCHS,steps_per_epoch=steps,total_steps=total,
        phase_steps=phase_steps,warmup_steps=warm,last_update_rows=rows%batch or batch,
        checkpoint_steps=sorted({*range(1000,total,1000),warm,steps,phase_steps,phase_steps+warm,3*steps,total}-{0}))

def phase_at(completed,g):return 1 if completed<g['phase_steps'] else 2

def moment_steps(completed,g,role):
    return max(0,completed-g['phase_steps']) if role in BASE_ROLES else completed

def lr_at(completed,g,role='core_decay'):
    index=min(completed,g['total_steps']-1);phase=phase_at(index,g)
    if phase==1:
        if role in BASE_ROLES:return 0.
        if role=='router':return 5e-6
        start=1e-6;peak=1e-4 if role=='lora' else 2e-4;end=peak*.1
    else:
        index-=g['phase_steps'];start=5e-6 if role in EXTRA_ROLES else 1e-6
        peak=PEAKS[role];end=peak*.1
    warm=g['warmup_steps'];length=g['phase_steps']
    if index<warm:return start+(peak-start)*(index/(warm-1) if warm>1 else 0.)
    progress=(index-warm+1)/(length-warm)
    return end+(peak-end)*.5*(1+math.cos(math.pi*progress))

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
