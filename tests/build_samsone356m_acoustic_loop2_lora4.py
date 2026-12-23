"""Copy496 acoustic architecture; inherit trained495 for a new four-epoch run."""
import hashlib
import importlib
import json
from pathlib import Path
import re
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT='samsone356m_mesh_l14_28x2_acoustic_qnorm'
SOURCE='samsone356m_mesh_l14_28x2_epoch2_permute'
NAME='samsone356m_mesh_l14_28x2_acoustic_loop2_lora4'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
PREFIX='samsone356m_acoustic_loop2_lora4_'
SCHEMA=500
STAGE='MESH_ACOUSTIC_LOOP2_LORA_FOUR_EPOCHS'


def main():
    if any(p.exists() for p in (PACKAGE,DELIVERY,WRAPPER)):raise ValueError('destination exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*500\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema500 occupied')
    sys.path.insert(0,str(CODE));source=importlib.import_module(SOURCE+'.contract')
    paths={ROOT/n for n in json.loads((CODE/(PARENT+'_delivery')/'parent_sources.json').read_text(encoding='utf-8'))['files']}
    for name in (PARENT,SOURCE):
        paths.update(p for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.add(CODE/('run_'+name+'_3090.sh'))
    paths.update(ROOT/'tests'/n for n in ('test_samsone356m_acoustic_qnorm.py','build_samsone356m_acoustic_qnorm.py','test_samsone356m_s2_full_finetune.py'))
    DELIVERY.mkdir();PACKAGE.mkdir()
    files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(paths)}
    (DELIVERY/'parent_sources.json').write_text(json.dumps(dict(files=files),indent=2)+'\n',encoding='utf-8',newline='\n')
    raw=(ROOT/'RM.md').read_bytes();(DELIVERY/'rm_before.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    for p in (CODE/PARENT).rglob('*'):
        rel=p.relative_to(CODE/PARENT)
        if not p.is_file() or '__pycache__' in rel.parts or p.name in ('README.md','sync_files.txt'):continue
        out=PACKAGE/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    spec=dict(schema=source.SCHEMA,route=source.ROUTE,stage=source.STAGE,step=4264,
        recipe=source.RECIPE,code=source.code_identity(),published_sha256=source.PUBLISHED_SHA256)
    (PACKAGE/'source_contract_495.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf-8',newline='\n')
    p=PACKAGE/'contract.py';s=p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('SCHEMA = 496','SCHEMA = 500').replace("STAGE = 'MESH_L14_28_ACOUSTIC_QNORM_DIRECT_S2'","STAGE = '"+STAGE+"'")
    s=s.replace('2epochs_gbs128_s1lr_v1','4epochs_gbs128_two_phase_v1').replace('8, 4, 4, 2, 1234','8, 4, 4, 4, 1234')
    checkpoint=source.BASE+'/outputs/RSmol/'+source.ROUTE+'/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt'
    s=s.replace("DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'","DEFAULT_CHECKPOINT = '"+checkpoint+"'")
    s=s.replace('experiment_id="ACOUSTIC_QNORM"','experiment_id="ACOUSTIC_LOOP2_LORA4"')
    s=s.replace('added_parameters=373854','added_parameters=2409054')
    s=s.replace("initialization='complete published Samsone356M model only; skip project Stage1; fresh original MeSH routers; new S2 optimizer/schedule/RNG'","initialization='complete trained495 step4264 model and routers; new acoustic/second-loop LoRA; fresh optimizer/schedule/RNG/cursor; four additional epochs'")
    s=s.replace("staging='shared-first background raw bytes; all-rank optimizer-boundary switch; one private tmpfs for both epochs'","staging='complete raw-byte staging on node before any model/gradient; one private tmpfs for four epochs'")
    p.write_text(s,encoding='utf-8',newline='\n')
    for n in ('run.sh','staging.py'):
        p=PACKAGE/n;s=p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('samsone356m_acoustic_qnorm_s2_',PREFIX)
        s=s.replace('r["epochs"]==2','r["epochs"]==4').replace('==2*r["dataset_rows"]','==4*r["dataset_rows"]')
        p.write_text(s,encoding='utf-8',newline='\n')
    wrapper=(CODE/('run_'+PARENT+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT,NAME).replace('2epochs_gbs128_s1lr_v1','4epochs_gbs128_two_phase_v1')
    wrapper=wrapper.replace('CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"','CHECKPOINT="'+checkpoint+'"')
    wrapper=wrapper.replace('experiment=ACOUSTIC_QNORM schema=496 seed=1234 text_epochs=original,uniform24','experiment=ACOUSTIC_LOOP2_LORA4 schema=500 seed=1234 text_epochs=original,legacy_uniform24,unused_gold3,unused_gold4')
    wrapper=wrapper.replace('released_init fresh_original_routers skip_project_stage1','trained495_step4264_model_only learned_routers')
    wrapper=wrapper.replace('params373854 acoustic345024','params2409054 acoustic345024 loop2_only_LoRA2035200 r8 alpha16 seven_projections')
    wrapper=wrapper.replace('epochs2','epochs4').replace('updates2*ceil(N/128)','updates4*ceil(N/128)').replace('steps=2*ceil(S2_rows/128)','steps=4*ceil(S2_rows/128)')
    wrapper=wrapper.replace('LR peaks projector3e-5 LM5e-5 routers1e-4 acoustic2e-4 seven_named_groups; all initial1e-6 final0.1peak','phaseA epochs1-2 acoustic1e-6/2e-4/2e-5 LoRA1e-6/1e-4/1e-5 routers_constant5e-6 base_frozen; phaseB epochs3-4 core1e-6/2e-5/2e-6 other1e-6/1e-5/1e-6 extras5e-6/6e-5/6e-6; ten_named_groups; each_phase_5pct_warmup_cosine retain_extra_moments stage_all_before_training')
    wrapper=wrapper.replace('s356-aqn-s2-','s356-aql4-').replace('RELEASED_356M','TRAINED_495_STEP4264')
    WRAPPER.write_text(wrapper,encoding='utf-8',newline='\n')
    print(json.dumps(dict(created=NAME,schema=SCHEMA,protected=len(files))))


if __name__=='__main__':main()
