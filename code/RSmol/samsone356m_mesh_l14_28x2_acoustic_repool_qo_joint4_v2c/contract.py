"""Isolated native356M / five-slot MeSH training contract (stdlib only)."""
from __future__ import annotations
import math
from pathlib import Path
from samsone_spri_stage1_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
ROUTE = 'samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_5slot_fp32_4epochs_gbs128_two_cycles_v1'
SCHEMA = 507
STAGE = 'MESH_REPOOL_QO_JOINT4_V2C'
DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'
DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_TEXT = str(PACKAGE/'assets/smollm2-360m')
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 4, 1234
TEXT_EPOCHS = (1, 2, 3, 4)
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
PHASE2_PEAKS={**{role:2e-5 if role.startswith('core') else 1e-5 for role in BASE_ROLES},
    'router':4e-5,'repool_decay':8e-5,'repool_no_decay':8e-5,
    'repool_projector_decay':4e-5,'repool_projector_no_decay':4e-5}
PHASE1_PEAKS={**{role:3e-5 if role.startswith('projector') else 5e-5 for role in BASE_ROLES},
    'router':1e-4,'repool_decay':2e-4,'repool_no_decay':2e-4,
    'repool_projector_decay':6e-5,'repool_projector_no_decay':6e-5}
PHASE_PEAKS={1:PHASE1_PEAKS,2:PHASE2_PEAKS}
PEAKS=PHASE1_PEAKS  # fixed eleven roles; actual LR always uses phase cursor
DECAYS={role:0. if role.endswith('_no_decay') or role=='router' else .01 for role in PEAKS}
from .epoch_views import POLICY

REPOOL = dict(version='question_options_local30_dynamic_fusion_relevance_feedback_v2c',
    heads=4,head_dim=32,audio_width=384,query_chunk=32,temperature=1.,question_weight=.5,
    query='first Core direct output; token probability mean per region/head; dynamic region fusion with original prior; final head mean; exact BPE provenance',
    keys_values='one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window',
    padding='Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames',
    projector='independent P2 deep copy of initially loaded published P1; P2(Cnew)-P2(Cnative); both branches differentiable',
    injection='original X2 Audio only plus detail and relevance; detail=sigmoid(gamma_logit)*g*P2_difference; relevance=sigmoid(relevance_gamma_logit)*centered_g*u; original X2 second-router query',
    dynamic_fusion='s=mean_projected_region_query dot mean_valid_projected_window_key /sqrt32; beta=softmax_region(log_prior+fusion_scale[head]*s)',
    window_gate='mean_head sum_region beta*2sigmoid(window_gate_scale[head]*s+window_gate_bias[head]); after P2 difference',
    v2a_parameters=12,v2a_init='three four-head vectors all zero; prior fusion and unit gate',
    gamma_logit_init=-2.,norm_eps=1e-5,qk_init='xavier_uniform',norm_init='ones',bias=False,dropout=0.,
    retrieval_parameters=173966,projector_parameters=1292160,parameters=1466126,
    relevance_parameters=961,relevance_width=960,relevance_gamma_logit_init=-2.,
    relevance_vector_init_std=.02,relevance_init_seed=1234,
    relevance_centering='per audio segment; equally weighted nonempty valid windows with active prompt Query; differentiable masked mean; no cross-segment/sample mean',
    relevance_init='u normal(0,.02^2) via independent CPU generator seed1234, after common parameters; initial unit window gate gives zero centered feedback',
    relevance_lr='repool_no_decay; WD0; phase1 peak2e-4 and phase2 peak8e-5',
    relevance_path='direct hidden-space direction; no P2, extra g or detail gamma; empty query/window and single window zero',
    original_audio='native pool30 ->50 all-valid mask unchanged',extra_position_encoding=False,
    feedback='full prompt two-pass conditioning; query never includes answer cue, target or generation; no claim of prompt-internal single-pass prefix causality')

RECIPE = dict(repool=REPOOL,lora=False,text_epochs=list(TEXT_EPOCHS),text_view_policy=POLICY,experiment_id="REPOOL_QO_JOINT4_V2C",route=ROUTE, training_data_format=FORMAT, epochs=EPOCHS, seed=SEED,
    world_size=WORLD_SIZE,microbatch=MICRO_BATCH,accumulation=ACCUMULATION,
    dtype='float32',autocast=False,tf32=False,grad_scaler=False,dropout=0.,
    gradient_clipping=1.,use_cache=False,gradient_checkpointing=False,
    hidden_size=960,physical_layers=32,logical_layers=LOGICAL_LAYERS,layer_trace=list(TRACE),
    core_indices=list(range(CORE_START,CORE_STOP)),core_start_layer=14,core_end_layer=28,loops=2,memory_slots=5,router_count=6,added_parameters=1494956,
    initialization='complete published Samsone356M model; fresh MeSH routers and Q/K/gamma; P2 copied once from loaded initial P1; all modules trained E1-E4; two fresh two-epoch optimizers/schedules',
    router_weight_init='zeros',router_bias_init=ROUTER_INIT_BIAS,
    memory='per-forward [B,5,T,960]; slot0 raw multimodal embeddings before Prelude; remaining slots zero',
    write='M_s += softmax(W(query)+bias)_s * value; all five slots writable',
    read='sum_s softmax(R(query)+bias)_s * M_s',
    query='Prelude output for pre pair; corresponding core INPUT for loop write/read pairs',
    trainable=['from first update: projector/all32 decoder layers/final norm/all six routers/repool/copied P2'],
    frozen=['Whisper/pooler eval','SEP','tied embedding/head'],
    adamw=dict(betas=[.9,.999],eps=1e-8,weight_decay_by_role=DECAYS,foreach=False,fused=False),
    peak_lr_by_phase={str(phase):peaks for phase,peaks in PHASE_PEAKS.items()},initial_lr=1e-6,final_lr_fraction=.1,warmup_ratio=.05,
    schedule='two separate two-epoch 5% warmup+cosine cycles; all roles start1e-6 and end0.1peak; clear every Adam moment at E2-E3 without model/RNG reset',
    loss='native HF shifted answer+EOS token mean per microbatch; actual microbatch mean and active-rank mean; one final exit; CE only',
    sequence='SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0',
    max_sequence_tokens=8192,truncation='forbidden',sampling='exact495 E1/E2 and502 E3/E4; randperm(seed+0/1/2/3); no replacement/padding/dropped tail',
    audio='native SoundFile FP32/per-channel16k/mono/first30/right-pad480000/Whisper; encode once; original P1 once; independent P2 twice for reference/delta',
    staging='complete raw-byte staging on node before any model/gradient; one private tmpfs for all four epochs')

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
    steps=math.ceil(rows/batch);phase_steps=2*steps;total=2*phase_steps
    warm=min(math.ceil(phase_steps*.05),phase_steps-1)
    local=sorted({*range(1000,phase_steps,1000),warm,steps,phase_steps}-{0})
    protected=sorted({warm,steps,phase_steps,phase_steps+warm,phase_steps+steps,total})
    return dict(rows=rows,world_size=world,microbatch=micro,accumulation=accumulation,
        global_batch_size=batch,epochs=EPOCHS,text_epochs=list(TEXT_EPOCHS),steps_per_epoch=steps,
        phase_steps=phase_steps,total_steps=total,warmup_steps=warm,last_update_rows=rows%batch or batch,
        checkpoint_steps=sorted({*local,*[phase_steps+i for i in local]}),protected_checkpoint_steps=protected)


def text_epoch(epoch):
    if type(epoch) is not int or not 0<=epoch<EPOCHS:raise ValueError('training epoch must be0..3')
    return TEXT_EPOCHS[epoch]


def phase_state(completed,g):
    if type(completed) is not int or not 0<=completed<=g['total_steps']:
        raise ValueError('invalid global update cursor')
    phase=1 if completed<g['phase_steps'] else 2
    return dict(phase_id=phase,phase_step=completed-(phase-1)*g['phase_steps'])


def moment_steps(completed,g,role):
    return phase_state(completed,g)['phase_step']


def lr_in_phase(completed,g,role,phase):
    if type(phase) is not int or phase not in PHASE_PEAKS:raise ValueError('invalid phase')
    if type(completed) is not int or not 0<=completed<=g['phase_steps']:raise ValueError('invalid phase update cursor')
    index=min(completed,g['phase_steps']-1)
    start=1e-6;peak=PHASE_PEAKS[phase][role];end=peak*.1
    warm=g['warmup_steps'];length=g['phase_steps']
    if index<warm:return start+(peak-start)*(index/(warm-1) if warm>1 else 0.)
    progress=(index-warm+1)/(length-warm)
    return end+(peak-end)*.5*(1+math.cos(math.pi*progress))


def lr_at(completed,g,role='core_decay'):
    state=phase_state(completed,g)
    return lr_in_phase(state['phase_step'],g,role,state['phase_id'])


def lrs_at(completed,g):
    return {role:lr_at(completed,g,role) for role in PEAKS}


def cursor(step,g):
    phase_state(step,g)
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
