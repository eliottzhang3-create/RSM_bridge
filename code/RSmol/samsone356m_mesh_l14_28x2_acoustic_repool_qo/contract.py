"""Isolated native356M / five-slot MeSH training contract (stdlib only)."""
from __future__ import annotations
import math
from pathlib import Path
from samsone_spri_stage1_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
ROUTE = 'samsone356m_mesh_l14_28x2_acoustic_repool_qo_5slot_fp32_e3e4_2epochs_gbs128_v1'
SCHEMA = 502
STAGE = 'MESH_ACOUSTIC_REPOOL_QO_E3E4'
DEFAULT_CHECKPOINT = '/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt'
DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_TEXT = str(PACKAGE/'assets/smollm2-360m')
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 2, 1234
TEXT_EPOCHS = (3, 4)
CORE_START, CORE_STOP = 13, 28  # zero-based half-open physical layer range
LOGICAL_LAYERS = 47
TRACE = tuple(range(CORE_START))+tuple(range(CORE_START,CORE_STOP))*2+tuple(range(CORE_STOP,32))
ROUTER_INIT_BIAS = {
    'write_pre': [0.,5.,0.,0.,0.], 'read_pre': [0.,4.8,-2.5,-2.5,-2.5],
    'write_0': [0.,0.,5.,0.,0.], 'read_0': [0.,4.8,1.85,-2.,-2.],
    'write_1': [0.,0.,0.,5.,0.], 'read_final': [-.5,-.5,4.,1.5,-.5],
}
BASE_ROLES=('projector_decay','projector_no_decay','core_decay','core_no_decay','other_lm_decay','other_lm_no_decay')
EXTRA_ROLES=('router','repool_decay','repool_no_decay','repool_projector_decay','repool_projector_no_decay')
PEAKS={**{role:2e-5 if role.startswith('core') else 1e-5 for role in BASE_ROLES},
    'router':4e-5,'repool_decay':8e-5,'repool_no_decay':8e-5,
    'repool_projector_decay':4e-5,'repool_projector_no_decay':4e-5}
DECAYS={role:0. if role.endswith('_no_decay') or role=='router' else .01 for role in PEAKS}
from .epoch_views import POLICY

REPOOL = dict(version='question_options_local30_independent_projector_sigmoid_v1',
    heads=4,head_dim=32,audio_width=384,query_chunk=32,temperature=1.,question_weight=.5,
    query='first Core direct output; question/body token mean; equal nonempty choices; probability/head mean; exact BPE provenance',
    keys_values='one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window',
    padding='Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames',
    projector='independent P2 deep copy of loaded learned P1; P2(Cnew)-P2(Cnative); both branches differentiable',
    injection='original X2 Audio only plus sigmoid(gamma_logit)*projector_difference; original X2 second-router query',
    gamma_logit_init=-2.,norm_eps=1e-5,qk_init='xavier_uniform',norm_init='ones',bias=False,dropout=0.,
    retrieval_parameters=172993,projector_parameters=1292160,parameters=1465153,
    original_audio='native pool30 ->50 all-valid mask unchanged',extra_position_encoding=False,
    feedback='full prompt two-pass conditioning; query never includes answer cue, target or generation; no claim of prompt-internal single-pass prefix causality')

RECIPE = dict(repool=REPOOL,lora=False,text_epochs=list(TEXT_EPOCHS),text_view_policy=POLICY,experiment_id="ACOUSTIC_REPOOL_QO",route=ROUTE, training_data_format=FORMAT, epochs=EPOCHS, seed=SEED,
    world_size=WORLD_SIZE,microbatch=MICRO_BATCH,accumulation=ACCUMULATION,
    dtype='float32',autocast=False,tf32=False,grad_scaler=False,dropout=0.,
    gradient_clipping=1.,use_cache=False,gradient_checkpointing=False,
    hidden_size=960,physical_layers=32,logical_layers=LOGICAL_LAYERS,layer_trace=list(TRACE),
    core_indices=list(range(CORE_START,CORE_STOP)),core_start_layer=14,core_end_layer=28,loops=2,memory_slots=5,router_count=6,added_parameters=1493983,
    initialization='complete trained495 step4264 model and routers; new Q/K/gamma and independent copied P2; fresh optimizer/schedule/RNG/cursor; two additional epochs using exact old views3,4',
    router_weight_init='inherit complete trained495 values',router_bias_init='inherit complete trained495 values',
    memory='per-forward [B,5,T,960]; slot0 raw multimodal embeddings before Prelude; remaining slots zero',
    write='M_s += softmax(W(query)+bias)_s * value; all five slots writable',
    read='sum_s softmax(R(query)+bias)_s * M_s',
    query='Prelude output for pre pair; corresponding core INPUT for loop write/read pairs',
    trainable=['from first update: projector/all32 decoder layers/final norm/all six routers/repool/copied P2'],
    frozen=['Whisper/pooler eval','SEP','tied embedding/head'],
    adamw=dict(betas=[.9,.999],eps=1e-8,weight_decay_by_role=DECAYS,foreach=False,fused=False),
    peak_lr_by_role=PEAKS,initial_lr=1e-6,final_lr_fraction=.1,warmup_ratio=.05,
    schedule='one two-epoch 5% warmup+cosine; all roles start1e-6 and end0.1peak',
    loss='native HF shifted answer+EOS token mean per microbatch; actual microbatch mean and active-rank mean; one final exit; CE only',
    sequence='SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0',
    max_sequence_tokens=8192,truncation='forbidden',sampling='exact old E3/E4 randperm(seed+2),randperm(seed+3); no replacement/padding/dropped tail',
    audio='native SoundFile FP32/per-channel16k/mono/first30/right-pad480000/Whisper; encode once; original P1 once; independent P2 twice for reference/delta',
    staging='complete raw-byte staging on node before any model/gradient; one private tmpfs for both E3/E4 epochs')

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
        global_batch_size=batch,epochs=EPOCHS,text_epochs=list(TEXT_EPOCHS),steps_per_epoch=steps,total_steps=total,
        warmup_steps=warm,last_update_rows=rows%batch or batch,
        checkpoint_steps=sorted({*range(1000,total,1000),warm,steps,total}-{0}))

def text_epoch(epoch):
    if type(epoch) is not int or not 0<=epoch<EPOCHS:raise ValueError('training epoch must be0..1')
    return TEXT_EPOCHS[epoch]

def moment_steps(completed,g,role):
    return completed

def lr_at(completed,g,role='core_decay'):
    if type(completed) is not int or not 0<=completed<=g['total_steps']:raise ValueError('invalid LR cursor')
    index=min(completed,g['total_steps']-1)
    start=1e-6;peak=PEAKS[role];end=peak*.1
    warm=g['warmup_steps'];length=g['total_steps']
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
