"""Fixed Eureka recipe and durable, newline-independent launch identities."""
from __future__ import annotations
import json
import math
from pathlib import Path
from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
ROUTE = 'eureka_instruct_s2_l9_15attn2_l18_26x2_options_answer_bf16_2epochs_gbs32_8gpu3090_v1'
DEFAULT_DATA = BASE + '/data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_MODEL = BASE + '/models/Eureka'
DEFAULT_OUTPUT = BASE + '/outputs/RSmol/' + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 1, 4, 2, 1234
GLOBAL_BATCH = 32
PASSES, PHYSICAL_LAYERS = 2, 28
INNER_LAYERS = tuple(range(8,15))
CORE_START,CORE_END = 17,26
BLOCK_SCHEDULE = tuple((i,1) for i in range(CORE_END))+tuple((i,2) for i in range(CORE_START,CORE_END))+tuple((i,1) for i in range(CORE_END,28))
ATTENTION_SCHEDULE = tuple(v for i,g in BLOCK_SCHEDULE for v in ([(i,g,'main'),(i,g,'inner')] if i in INNER_LAYERS else [(i,g,'main')]))
SCHEDULE = tuple(i for i,g in BLOCK_SCHEDULE)
START_LR, MAX_LR, MIN_LR, WARMUP_RATIO = 1e-6, 1e-4, 1e-5, .05
LR_GROUPS = {name:dict(start_lr=START_LR,max_lr=MAX_LR,min_lr=MIN_LR,weight_decay=decay)
             for name,decay in (('other',.01),('no_decay',0.))}
RECIPE = dict(route=ROUTE,training_data_format=FORMAT,epochs=EPOCHS,seed=SEED,
    world_size=WORLD_SIZE,microbatch=MICRO_BATCH,accumulation=ACCUMULATION,global_batch_size=32,
    model='cslys1999/Eureka-Audio-Instruct',transformers='4.57.6',attention='sdpa_whisper_and_qwen3',
    base_dtype='bfloat16',autocast=True,autocast_dtype='bfloat16',
    new_parameter_gradient_optimizer_dtype='float32',loss_dtype='float32',tf32=False,
    grad_scaler=False,gradient_clipping=1.,use_cache=False,gradient_checkpointing=False,
    original_trainable_parameters=0,new_trainable_parameters=28856320,
    original_modules_eval=True,audio_moe_adaptor_trainable=False,enable_thinking=False,
    trainable=['all28 primary LoRA','L9-15 inner qkvo LoRA+gates','L18-26 outer_g2 seven-target LoRA',
               'identity W/RMSNorm/beta0/step0 delta reentry'],
    hybrid=dict(inner_layers_one_based=list(range(9,16)),core_layers_one_based=list(range(18,27)),
        outer_passes=2,inner_attention_passes=2,block_schedule=list(BLOCK_SCHEDULE),
        attention_schedule=list(ATTENTION_SCHEDULE),block_calls=37,attention_calls=44,ffn_calls=37,final_norm_calls=1,
        primary_rank=16,primary_alpha=32.,primary_dropout=0.,inner_rank=16,inner_alpha=32.,inner_dropout=.05,
        outer_rank=16,outer_alpha=32.,outer_dropout=.05,inner_logit=-2.,outer_logit=0.,
        inner_scope='options+native_template+readout+answer+EOS',
        outer_scope='options+native_template+readout+answer+EOS',
        outer_boundary='exact same first-option BPE token as inner; fixed prefix contains audio+question only',
        options_boundary='full native segment offsets at first option; include leading BPE whitespace',
        answer_boundary='first supervised token minus one; readout remains label=-100',
        cache='first MAIN per physical layer, prefix only, post-QKnorm/RoPE, cloned, autograd attached, forward-local',
        prefix_exit='first outer L26 audio/question prefix plus second outer L26 options+answer suffix',
        positions='same original global positions on all paths; causal visibility',
        reentry='U2=U1+sigmoid(beta)*RMSNorm(W*(Y1-U1))+e; W identity, beta0, e0, eps1e-5',
        banks='exclusive Base+current bank, never sum primary and repeat',
        initialization='primary and post-init CPU RNG exactly match baseline; extras fork CPU RNG'),
    adamw=dict(betas=[.9,.999],eps=1e-8),lr_groups=LR_GROUPS,warmup_ratio=WARMUP_RATIO,
    lr='ceil5pct warmup first1e-6 to1e-4; cosine last1e-5',
    loss='final hybrid complete answer+single EOS shifted CE; token mean/micro, actual GA mean, active rank mean',
    audio='native SoundFile FP32/mono/16k/pad1280/numpy mel128/chunk3000/full recording',
    text='original S2 input/answer; native audio-first chat; thinking=False; native assistant prefix',
    eos=151645,pad=151643,truncation='forbidden',
    sampling='exact epoch permutation; no padding, replacement or dropped tail')

RECIPE = json.loads(json.dumps(RECIPE))


def geometry(rows, world=WORLD_SIZE, micro=MICRO_BATCH, accumulation=ACCUMULATION):
    if any(type(x) is not int or x <= 0 for x in (rows,world,micro,accumulation)):
        raise ValueError('positive integer geometry required')
    batch = world*micro*accumulation
    per_epoch = math.ceil(rows/batch)
    total = EPOCHS*per_epoch
    return dict(rows=rows, world_size=world, microbatch=micro, accumulation=accumulation,
        global_batch_size=batch, epochs=EPOCHS, steps_per_epoch=per_epoch, total_steps=total,
        warmup_steps=min(math.ceil(total*WARMUP_RATIO),total-1),
        last_update_rows=rows % batch or batch,
        checkpoint_steps=sorted({math.ceil(per_epoch*half/2) for half in range(1,EPOCHS*2+1)}))


def lr_at(completed, g, group='other'):
    i = min(completed,g['total_steps']-1)
    cfg = LR_GROUPS[group]
    warm = g['warmup_steps']
    if i < warm:
        return cfg['max_lr'] if i == warm-1 else cfg['start_lr']+(cfg['max_lr']-cfg['start_lr'])*i/(warm-1)
    if i == g['total_steps']-1:
        return cfg['min_lr']
    progress = (i-warm+1)/(g['total_steps']-warm)
    return cfg['min_lr']+(cfg['max_lr']-cfg['min_lr'])*.5*(1+math.cos(math.pi*progress))


def lrs_at(completed, g):
    return {name:lr_at(completed,g,name) for name in LR_GROUPS}


def cursor(step,g):
    if type(step) is not int or not 0 <= step <= g['total_steps']:
        raise ValueError('invalid optimizer cursor')
    return divmod(step,g['steps_per_epoch'])


def source_paths():
    paths = list(PACKAGE.glob('*.py')) + [PACKAGE/n for n in
        ('run.sh','parent_sources.json')]
    paths += [ROOT/'run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh']
    for name in ('eureka_audio','samsone_s2_data_prepare','mizar_s3_data_prepare'):
        paths += list((ROOT/name).rglob('*.py'))
    paths += list((ROOT/'eureka_audio/upstream').glob('*.json'))
    paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py']
    return sorted(set(paths))


def code_identity():
    import hashlib
    return digest({p.relative_to(ROOT).as_posix():hashlib.sha256(
        p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_paths()})


def seal_json(path,value):
    value = dict(value)
    value['seal_sha256'] = digest(value)
    write_json(path,value)
    return value


def load_sealed(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('seal_sha256') != digest({k:v for k,v in value.items() if k != 'seal_sha256'}):
        raise ValueError(f'invalid seal: {path}')
    return value
