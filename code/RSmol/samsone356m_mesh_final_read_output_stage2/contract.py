"""Isolated native356M / five-slot MeSH training contract (stdlib only)."""
from __future__ import annotations
import math
from pathlib import Path
from samsone_spri_stage1_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
ROUTE = 'samsone356m_mesh_final_read_output_stage2_5slot_fp32_2epochs_gbs128_rf6e5_v1'
SCHEMA = 469
STAGE = 'MESH_FINAL_READ_OUTPUT_STAGE2'
OUTPUT_NORM_EPS = 1e-5
DEFAULT_CHECKPOINT = BASE+'/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt'
DEFAULT_BASE_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'
DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_TEXT = str(PACKAGE/'assets/smollm2-360m')
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 2, 1234
TRACE = tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32))
ROUTER_INIT_BIAS = {
    'write_pre': [0.,5.,0.,0.,0.], 'read_pre': [0.,4.8,-2.5,-2.5,-2.5],
    'write_0': [0.,0.,5.,0.,0.], 'read_0': [0.,4.8,1.85,-2.,-2.],
    'write_1': [0.,0.,0.,5.,0.], 'read_final': [-.5,-.5,4.,1.5,-.5],
}
PEAKS = {'projector_decay':1e-5,'projector_no_decay':1e-5,
         'lm_decay':2e-5,'lm_no_decay':2e-5,'router':4e-5,'read_final':6e-5}
DECAYS = {'projector_decay':.01,'projector_no_decay':0.,'lm_decay':.01,'lm_no_decay':0.,'router':0.,'read_final':0.}
RECIPE = dict(route=ROUTE, training_data_format=FORMAT, epochs=EPOCHS, seed=SEED,
    world_size=WORLD_SIZE,microbatch=MICRO_BATCH,accumulation=ACCUMULATION,
    dtype='float32',autocast=False,tf32=False,grad_scaler=False,dropout=0.,
    gradient_clipping=1.,use_cache=False,gradient_checkpointing=False,
    hidden_size=960,physical_layers=32,logical_layers=47,layer_trace=list(TRACE),
    core_indices=list(range(13,28)),loops=2,memory_slots=5,router_count=6,added_parameters=33630,output_projection_parameters=4800,
    initialization='completed original MeSH schema451/step23086 model only; inherit all learned routers then add zero U; new Stage2 optimizer/schedule/RNG',
    memory='per-forward [B,5,T,960]; slot0 raw multimodal embeddings before Prelude; remaining slots zero',
    write='M_s += softmax(W(query)+bias)_s * value; all five slots writable',
    read='sum_s softmax(R(query)+bias)_s * M_s',
    query='Prelude output for pre pair; core INPUT for loop pairs; final read additionally conditions logits on normalized second core OUTPUT',
    final_read=dict(formula='softmax(W*x2+b+U*RMSNorm(v2))',U_shape=[5,960],U_bias=False,U_init='zeros',
        norm='FP32 per-token hidden-axis RMS; no learned scale or bias',epsilon=OUTPUT_NORM_EPS,
        final_group='read_final: inherited W,b and new U; zero weight decay',
        source_load_order='strict complete original Stage1 before installing U'),
    trainable=['projector','all32 decoder layers and final norm','six independent MeSH routers','final-read output projection U'],
    frozen=['Whisper/pooler eval','SEP','tied embedding/head'],
    adamw=dict(betas=[.9,.999],eps=1e-8,weight_decay_by_role=DECAYS,foreach=False,fused=False),
    peak_lr_by_role=PEAKS,initial_lr=1e-6,final_lr_fraction=.1,warmup_ratio=.05,
    schedule='ceil5% linear warmup then cosine across both epochs; first/peak/final actual-update endpoints',
    loss='native HF shifted answer+EOS token mean per microbatch; actual microbatch mean and active-rank mean; one final exit; CE only',
    sequence='SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0',
    max_sequence_tokens=8192,truncation='forbidden',sampling='randperm(seed+epoch); no replacement/padding/dropped tail',
    audio='native SoundFile FP32/per-channel16k/mono/first30/right-pad480000/Whisper; encode and project once',
    staging='shared-first background raw bytes; all-rank optimizer-boundary switch; one private tmpfs for both epochs')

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
        return 1e-6+(peak-1e-6)*(index/(warm-1) if warm>1 else 1.)
    progress=(index-warm+1)/(g['total_steps']-warm)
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
    paths += [ROOT/'samsone356m_mesh_l14_28x2/contract.py']
    return digest({p.relative_to(ROOT).as_posix():digest(p.read_bytes().replace(b'\r\n',b'\n').hex()) for p in sorted(set(paths))})

def seal_json(path,value):
    value=dict(value);value['seal_sha256']=digest(value);write_json(path,value);return value

def load_sealed(path):
    import json
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('seal_sha256')!=digest({k:v for k,v in value.items() if k!='seal_sha256'}):
        raise ValueError('invalid seal: '+str(path))
    return value
