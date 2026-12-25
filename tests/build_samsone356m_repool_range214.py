"""Sequential isolated V2-A range ablations; no production source is overwritten."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a'
RELEASE='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b'
TWO='samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8'
DELIVERY=CODE/'samsone356m_repool_range214_delivery'
NAMES={10:'samsone356m_mesh_l10_28x2_acoustic_repool_qo_v2a_init214',5:'samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214'}

def write(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')
def read(n,f):return (CODE/n/f).read_text(encoding='utf-8')

def prepare():
    if DELIVERY.exists():return
    protected=set(json.loads((CODE/'samsone356m_mesh_t123_delivery/parent_sources.json').read_text(encoding='utf-8'))['files'])
    for name in (PARENT,RELEASE,TWO,'samsone356m_mesh_l14_28x2_t1_whisper_last1','samsone356m_mesh_l14_28x2_t2_loop2_lora_r8'):
        protected.update(p.relative_to(ROOT).as_posix() for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        protected.add('code/RSmol/run_'+name+'_3090.sh')
    protected.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob('tests/*mesh_t123*.py'))
    raw=(ROOT/'RM.md').read_bytes()
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(protected)}),indent=2)+'\n')
    write(DELIVERY/'rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')

def create(start):
    prepare();name=NAMES[start];package=CODE/name;schema=520 if start==10 else 521
    if package.exists():raise ValueError('destination exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*'+str(schema)+r'\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema occupied')
    for p in (CODE/PARENT).rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name in ('README.md','source_contract_505_step214.json'):continue
        out=package/p.relative_to(CODE/PARENT);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    sys.path.insert(0,str(CODE));old=importlib.import_module(PARENT+'.contract')
    route=name+'_5slot_fp32_prep214_2epochs_gbs128_v1'
    s=read(PARENT,'contract.py').replace(old.ROUTE,route).replace('SCHEMA = 505',f'SCHEMA = {schema}').replace(old.STAGE,f'MESH_REPOOL_V2A_L{start}_28_PREP214_TWO_EPOCHS')
    s=s.replace("DEFAULT_CHECKPOINT = "+repr(old.DEFAULT_CHECKPOINT),"DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'")
    # The parent writes its default as BASE plus a literal suffix.
    s=re.sub(r'^DEFAULT_CHECKPOINT = .*$',"DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'",s,flags=re.M)
    s=re.sub(r'^SOURCE_CONTRACT = .*\n','',s,flags=re.M)
    s=s.replace('8, 4, 4, 4, 1234','8, 4, 4, 2, 1234').replace('TEXT_EPOCHS = (1, 2, 3, 4)','TEXT_EPOCHS = (1, 2)\nPREPARE_STEPS = 214')
    s=s.replace('CORE_START, CORE_STOP = 13, 28',f'CORE_START, CORE_STOP = {start-1}, 28').replace('LOGICAL_LAYERS = 47',f'LOGICAL_LAYERS = {61-start}')
    a=s.index('PHASE2_PEAKS=');b=s.index('DECAYS=',a)
    s=s[:a]+"PEAKS="+repr(old.PHASE1_PEAKS)+'\n'+s[b:]
    a=s.index('REPOOL = dict(');b=s.index('\ndef identity(',a)
    spec=json.loads((CODE/PARENT/'source_contract_505_step214.json').read_text(encoding='utf-8'))
    repool=spec['recipe']['repool'];recipe=dict(old.RECIPE)
    recipe.update(repool=repool,route=route,experiment_id=f'REPOOL_V2A_L{start}_28_PREP214',epochs=2,text_epochs=[1,2],
        core_start_layer=start,core_indices=list(range(start-1,28)),logical_layers=61-start,
        layer_trace=list(range(start-1))+list(range(start-1,28))*2+list(range(28,32)),
        initialization='strict published356M; fresh routers/RePool/P2; own214 updates then model-only continuity and full training-state reset',
        revision='released_own214_model_only_two_epochs_v1',router_weight_init='zeros',router_bias_init=old.ROUTER_INIT_BIAS,
        schedule='same original V2A phase1 two-epoch curve for preparation prefix and independent formal two-epoch cycle',
        sampling='preparation first214 E1 updates; formal restart E1 original/E2 exact495 uniform24; seed+0/1',
        staging='complete raw staging before preparation/probe/training; reuse once for both stages',
        prepare_steps=214,reset='preserve ALL model tensors/Parameter identities; new Adam/schedule/seed+rank/RNG/data cursor/formal step0',
        peak_lr_by_role=old.PHASE1_PEAKS)
    for key in ('source_model_contract_sha256','source_model_step','peak_lr_by_phase'):recipe.pop(key,None)
    s=s[:a]+f'REPOOL = {repool!r}\nRECIPE = {recipe!r}\nRECIPE["text_view_policy"]=POLICY\n'+s[b:]
    a=s.index('def geometry(');b=s.index('\ndef code_identity(',a)
    s=s[:a]+'''def geometry(rows,world=WORLD_SIZE,micro=MICRO_BATCH,accumulation=ACCUMULATION):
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
def moment_steps(completed,g,role):return completed
''' +s[b:];write(package/'contract.py',s)
    # Published native weights first, then fresh copied P2 and zero router matrices.
    write(package/'initialization.py',read(RELEASE,'initialization.py'))
    views=read(TWO,'epoch_views.py');write(package/'epoch_views.py',views)
    s=read(TWO,'data.py');write(package/'data.py',s)
    s=read(PARENT,'model.py').replace('LOGICAL_LAYERS','LOGICAL_LAYERS,CORE_START,CORE_STOP',1)
    s=s.replace('step214 source changed','published source changed').replace('trained_V2A_step214_model_only_restart_E1_E4_two_cycles_v2','published_own214_reset_then_E1_E2')
    s=s.replace('fresh_original_routers_initialized=False','fresh_original_routers_initialized=True').replace('13<=int(match[1])<28','CORE_START<=int(match[1])<CORE_STOP')
    s=s.replace('MeSH l14_28 trajectory differs',f'MeSH l{start}_28 trajectory differs');write(package/'model.py',s)
    s=read(PARENT,'recurrent.py').replace('MeSH l14_28 trajectory mismatch',f'MeSH l{start}_28 trajectory mismatch');write(package/'recurrent.py',s)
    s=read(PARENT,'optimization.py').replace(',phase_state','')
    s=s.replace(",phase_id=phase_state(completed,g)['phase_id']",'')
    a=s.index('def set_lrs(');b=s.index('\ndef move(',a)
    s=s[:a]+"def set_lrs(optimizer,completed,g):\n    for group in optimizer.param_groups:group['lr']=lr_at(completed,g,group['role'])\n\n"+s[b:];write(package/'optimization.py',s)
    for n in ('train.py','checkpoint.py','smoke.py','preflight.py'):
        write(package/n,(ROOT/'tests/repool_range214_templates'/n).read_text(encoding='utf-8'))
    prefix=f'samsone356m_repool_v2a_l{start}_28_'
    for n in ('staging.py','run.sh'):
        s=read(PARENT,n).replace(PARENT,name).replace('samsone356m_repool_qo_joint4_v2a_',prefix)
        if n=='run.sh':
            s=s.replace('r["epochs"]==4','r["epochs"]==2').replace('==4*r["dataset_rows"]','==2*r["dataset_rows"]')
            s=s.replace('and r["optimizer_steps"]==r["geometry"]["total_steps"]','and r["optimizer_steps"]==r["geometry"]["total_steps"] and r["prepare_optimizer_steps"]==214 and r["physical_optimizer_updates"]==r["optimizer_steps"]+214')
        write(package/n,s)
    s=(CODE/('run_'+PARENT+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT,name).replace(old.ROUTE,route)
    # replacement above changes prefix of route; normalize every old route suffix.
    s=s.replace(name+'_5slot_fp32_4epochs_gbs128_two_cycles_init214_restart_v2',route)
    s=re.sub(r'^CHECKPOINT=.*$', 'CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"',s,flags=re.M)
    s=s.replace('ORIGINAL_V2A_STEP214_MODEL_INIT','PUBLISHED_356M')
    a=s.index('  printf \'experiment=');b=s.index('  exit 0',a)
    s=s[:a]+f'''  printf 'experiment=REPOOL_V2A_L{start}_28_PREP214 schema={schema} seed=1234 text_epochs=1,2\\n'
  printf 'queue=%s cpus=64 memory=%sG gpus=8 nodes=1\\nrecipe=published356M freshRouters copiedP2 V2A_dynamicFusion_WindowGate L{start}-28x2 logical{61-start} physical32 slots5 routers6 added1493995 repool1465165 gammaMinus2 FP32 GBS128 micro4 GA4\\n' "$QUEUE" "$MEMORY_GIB"
  printf 'data_dir=%s\\ncheckpoint=%s\\ntext_model_dir=%s\\nwhisper_dir=%s\\noutput_root=%s\\nresume=%s\\nprepare=214_actual_updates_original_E1_schedule_prefix; preserve_model_reset_ALL_Adam_LR_RNG_cursor_step; formal_epochs2 E1_original_E2_uniform24; final_step4264; physical_updates4478_at_N272824; LM1e-6/5e-5/5e-6 P11e-6/3e-5/3e-6 router1e-6/1e-4/1e-5 QK_Norm_Gate1e-6/2e-4/2e-5 P21e-6/6e-5/6e-6; eleven_named_groups; no_E3_E4; stage_all_before_training\\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
''' +s[b:]
    s=s.replace('s356-rpv2a-i214-',f's356-rpa-l{start}-')
    write(CODE/('run_'+name+'_3090.sh'),s)
    print(json.dumps(dict(created=name,schema=schema,logical_layers=61-start)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,choices=(10,5),required=True);create(p.parse_args().start)
