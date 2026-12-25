"""Record the old T3 identity and prepare its in-place504->V2A revision once."""
import hashlib
import importlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
SOURCE='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4'
V2A='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a'
T3='samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8'
T4='samsone356m_mesh_l14_28x2_t4_repool_v2a_whisper_last1'
NAMES={3:T3,4:T4}
DELIVERY=CODE/'samsone356m_mesh_t34_v2a_init214_delivery'
CHECKPOINT='/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt'


def write(p,s):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8',newline='\n')


def prepare():
    if DELIVERY.exists():raise ValueError('revision already prepared; never overwrite the historical snapshot')
    if (CODE/T4).exists():raise ValueError('T4 already exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*512\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema512 occupied')
    sys.path.insert(0,str(CODE));source=importlib.import_module(SOURCE+'.contract');t3=importlib.import_module(T3+'.contract')
    protected=set(json.loads((CODE/'samsone356m_mesh_t123_delivery/parent_sources.json').read_text(encoding='utf-8'))['files'])
    for name in ('samsone356m_mesh_l14_28x2_t1_whisper_last1','samsone356m_mesh_l14_28x2_t2_loop2_lora_r8'):
        protected.update(p.relative_to(ROOT).as_posix() for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        protected.add((CODE/('run_'+name+'_3090.sh')).relative_to(ROOT).as_posix())
    protected.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob('tests/*samsone356m_mesh_t123*.py')
        if not p.name.startswith('check_'))
    paths=[p for p in (CODE/T3).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths+=[CODE/('run_'+T3+'_3090.sh'),ROOT/'tests/check_samsone356m_mesh_t123_delivery.py']
    raw=(ROOT/'RM.md').read_bytes()
    write(DELIVERY/'before.json',json.dumps(dict(rm=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
        files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        old_t3_recipe=t3.RECIPE,old_t3_route=t3.ROUTE,old_t3_code=t3.code_identity(),
        request='T3 in-place V2A+Loop2 LoRA; newT4 V2A+Whisper block3; inherit original504 step214 then two fresh epochs'),ensure_ascii=False,indent=2)+'\n')
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(protected)}),indent=2)+'\n')
    g=source.geometry(272824);step=214
    spec=dict(schema=source.SCHEMA,route=source.ROUTE,stage=source.STAGE,step=step,recipe=source.RECIPE,code=source.code_identity(),
        published_sha256=source.PUBLISHED_SHA256,geometry=g,cursor=list(source.cursor(step,g)),training_phase=source.phase_state(step,g),
        scheduler={**source.phase_state(step,g),'next_lrs':source.lrs_at(step,g)},epochs=source.EPOCHS,text_epochs=list(source.TEXT_EPOCHS),precision='float32')
    write(DELIVERY/'source_contract_504_step214.json',json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
    shutil.copyfile(DELIVERY/'source_contract_504_step214.json',CODE/T3/'source_contract_504_step214.json')
    print(json.dumps(dict(prepared=True,source_code=spec['code'],protected_files=len(protected))))


def revise_t3():
    sys.path.insert(0,str(CODE));old=importlib.import_module(T3+'.contract');a=importlib.import_module(V2A+'.contract')
    package=CODE/T3;route='samsone356m_mesh_l14_28x2_t3_repool_v2a_loop2_lora_r8_5slot_fp32_2epochs_gbs128_init504_step214_v2'
    source=json.loads((DELIVERY/'source_contract_504_step214.json').read_text(encoding='utf-8'))
    repool=dict(source['recipe']['repool'])
    repool.update(version='question_options_local30_dynamic_fusion_window_gate_v2a',
        query=a.REPOOL['query'],dynamic_fusion=a.REPOOL['dynamic_fusion'],window_gate=a.REPOOL['window_gate'],
        injection=a.REPOOL['injection'],v2a_parameters=12,v2a_init='three new4-dim vectors zero; original504 prior and unit window gate',
        retrieval_parameters=173005,parameters=1465165,
        projector='inherit learned independent504 P2 including LayerNorm; no post-load P1 copy; both P2 terms differentiable',
        common_initialization='inherit learned504 Q/K/Norm/gamma/P1/P2/routers; constructor Xavier/ones/-2 are overwritten')
    recipe=dict(old.RECIPE,route=route,experiment_id='MESH_T3_V2A_INIT504_STEP214',revision='v2a_init504_step214_two_epochs_v2',
        comparison='same504 step214 model and two fresh views asT4; T1/T2 released-init history differs',
        repool=repool,added_parameters=3529195,
        initialization='complete original504 step214 model-only; new12 V2A zeros and Loop2 r8 B0; new Adam/RNG/schedule/cursor0; full two epochs',
        source_model_step=214,source_model_contract_sha256=old.digest(source),
        router_weight_init='inherit learned504 step214',router_bias_init='inherit learned504 step214',
        trainable=['P1/all32 LM/FinalNorm/six routers/inherited RePool/P2/new12 V2A','new second-loop LoRA; shared base also trained'])
    s=(package/'contract.py').read_text(encoding='utf-8')
    s=s.replace(old.ROUTE,route).replace(old.STAGE,'MESH_T3_V2A_INIT504_STEP214_TWO_EPOCHS')
    s=s.replace("DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'",f'DEFAULT_CHECKPOINT = {CHECKPOINT!r}')
    start=s.index('REPOOL = ');end=s.index("RECIPE['text_view_policy']=POLICY",start)
    s=s[:start]+f"REPOOL = {repool!r}\nfrom .epoch_views import POLICY\nimport json\nSOURCE_CONTRACT=json.loads((PACKAGE/'source_contract_504_step214.json').read_text(encoding='utf-8'))\nRECIPE = {recipe!r}\n"+s[end:]
    write(package/'contract.py',s)
    shutil.copyfile(CODE/V2A/'repool.py',package/'repool.py')
    s=(package/'model.py').read_text(encoding='utf-8').replace('!=1760077','!=1465165')
    s=s.replace("'repool_v','repool_o',",'').replace(",'repool_v','repool_o'",'')
    s=s.replace('fresh_original_routers_initialized=True,source_step=0','fresh_original_routers_initialized=False,source_step=214')
    s=s.replace('published_model_only_fresh_modules_E1_E2','trained504_step214_model_only_newV2A12_LoRA_fullE1_E2')
    write(package/'model.py',s)
    s=(package/'optimization.py').read_text(encoding='utf-8').replace('torch.zeros(35,','torch.zeros(25,')
    start=s.index("        audit['repool']['v2b']=");end=s.index('        summary={}',start);s=s[:start]+s[end:]
    write(package/'optimization.py',s)
    p=CODE/('run_'+T3+'_3090.sh');s=p.read_text(encoding='utf-8').replace(old.ROUTE,route)
    s=s.replace('CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"',f'CHECKPOINT="{CHECKPOINT}"')
    s=s.replace('RELEASED_356M','ORIGINAL_504_STEP214_MODEL_INIT').replace('experiment=MESH_T3 ','experiment=MESH_T3_V2A_INIT504_STEP214 ')
    s=s.replace('released_init fresh_original_routers','original504_step214_modelOnly learned_routers fresh_V2A12_zero fresh_LoRA_B0')
    s=s.replace('declared_added_params3824107','declared_added_params3529195').replace('frozen_Whisper_V2B','frozen_Whisper_V2A')
    s=s.replace('s356-mesh-t3-','s356-mesh-t3a-i214-');write(p,s)
    p=package/'preflight.py';s=p.read_text(encoding='utf-8').replace('published initialization; T3','original504 step214 model-only initialization; V2A+Loop2 LoRA T3')
    s=s.replace("    output=args.output_root.resolve();step=0;resume_identity=None", "    output=args.output_root.resolve();step=0;resume_identity=None\n    parent=Path(args.checkpoint).resolve().parent\n    if parent.name=='checkpoints' and parent.parent.name=='formal':\n        source_outer=parent.parent.parent\n        if output==source_outer or output.is_relative_to(source_outer):raise ValueError('source run must remain read-only; choose new output root')")
    s=s.replace("    if model.context_limit!=index", "    if audit['source_dataset_seal']!=index['binding']['dataset_seal']:raise ValueError('source504 dataset differs from current S2')\n    if model.context_limit!=index")
    write(p,s)
    print(json.dumps(dict(revised=T3,architecture='V2A+Loop2LoRA',schema=old.SCHEMA,route=route)))


def copy_t4():
    target=CODE/T4
    if target.exists():raise ValueError('T4 exists; never overwrite')
    for p in (CODE/T3).rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name=='README.md':continue
        out=target/p.relative_to(CODE/T3);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    for p in (target/'contract.py',target/'preflight.py',target/'run.sh',target/'staging.py'):
        write(p,p.read_text(encoding='utf-8').replace(T3,T4).replace('samsone356m_mesh_t3_','samsone356m_mesh_t4_'))
    p=CODE/('run_'+T4+'_3090.sh');write(p,(CODE/('run_'+T3+'_3090.sh')).read_text(encoding='utf-8').replace(T3,T4).replace('samsone356m_mesh_t3_','samsone356m_mesh_t4_'))
    print(json.dumps(dict(copied=T4,parent=T3)))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','revise_t3','copy_t4'));a=p.parse_args()
    globals()[a.action]()
