"""Copy T1 without changing its historical producer or evaluation contracts."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
SOURCE='samsone356m_t1_nonloop_epoch2_permute'
NAME='samsone356m_t1_resume3000_original'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
PREFIX='samsone356m_t1_resume3000_s2_'
SCHEMA=499
STAGE='T1_RESUME3000_ORIGINAL_S2'


def main():
    if any(p.exists() for p in (PACKAGE,DELIVERY,WRAPPER)):raise ValueError('destination exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*499\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema499 occupied')
    sys.path.insert(0,str(CODE));old=__import__(SOURCE+'.contract',fromlist=['contract'])
    paths={ROOT/n for n in json.loads((CODE/'samsone356m_epoch2_permute_seed_ablation/parent_sources.json').read_text(encoding='utf-8'))['files']}
    for name in ('samsone356m_t1_nonloop_epoch2_permute','samsone356m_t2_mesh_l14_24_epoch2_permute',
            'samsone356m_t3_mesh_l14_24_seed2026','samsone356m_t4_nonloop_seed2026'):
        paths.update(p for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.add(CODE/('run_'+name+'_3090.sh'))
    paths.update(ROOT/'tests'/n for n in ('test_samsone356m_epoch2_ablation.py','samsone356m_epoch2_cpu_worker.py',
        'build_samsone356m_epoch2_ablation.py','test_samsone356m_direct_s2_ablation.py','test_samsone356m_s2_full_finetune.py'))
    DELIVERY.mkdir();PACKAGE.mkdir()
    inventory={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(paths)}
    (DELIVERY/'parent_sources.json').write_text(json.dumps(dict(files=inventory),indent=2)+'\n',encoding='utf-8',newline='\n')
    raw=(ROOT/'RM.md').read_bytes()
    (DELIVERY/'rm_before.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    for p in (CODE/SOURCE).rglob('*'):
        rel=p.relative_to(CODE/SOURCE)
        if not p.is_file() or '__pycache__' in rel.parts or p.name in ('README.md','sync_files.txt'):continue
        out=PACKAGE/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    source=dict(schema=old.SCHEMA,stage=old.STAGE,route=old.ROUTE,recipe=old.RECIPE,code=old.code_identity(),step=3000)
    (PACKAGE/'source_contract_491.json').write_text(json.dumps(source,indent=2)+'\n',encoding='utf-8',newline='\n')
    p=PACKAGE/'contract.py';s=p.read_text(encoding='utf-8').replace(SOURCE,NAME).replace('SCHEMA = 491','SCHEMA = 499').replace("STAGE = 'T1_DIRECT_S2'","STAGE = '"+STAGE+"'")
    s=s.replace('experiment_id="T1"','experiment_id="T1_RESUME3000_ORIGINAL"')
    s=s.replace("initialization='complete published Samsone356M model only; skip project Stage1; new S2 optimizer/schedule/RNG'",
        "initialization='full-state continuation of original T1 step3000; preserve model/Adam/schedule/RNG/cursor; original options after source step'")
    s=s.replace("staging='shared-first background raw bytes; all-rank optimizer-boundary switch; one private tmpfs for both epochs'",
        "staging='complete raw-byte staging before any training; all ranks use private node tmpfs; no shared-data training fallback'")
    s=s.replace("    paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py']", "    paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py']\n    source=ROOT/'"+SOURCE+"'\n    paths += list(source.rglob('*.py'))+list(source.rglob('*.json'))+[ROOT/'run_"+SOURCE+"_3090.sh']")
    s=s.replace('from .epoch_views import POLICY',"from .epoch_views import POLICY\nSOURCE_PACKAGE = ROOT/'"+SOURCE+"'\nSOURCE_STEP = 3000\nDEFAULT_SOURCE = BASE+'/outputs/RSmol/"+old.ROUTE+"/formal_20261222_145903033622755/formal/checkpoints/model--step-3000.ckpt'\nDEFAULT_SOURCE_CACHE = BASE+'/outputs/RSmol/"+old.ROUTE+"/index_cache'")
    p.write_text(s,encoding='utf-8',newline='\n')
    for n in ('run.sh','staging.py'):
        p=PACKAGE/n;p.write_text(p.read_text(encoding='utf-8').replace(SOURCE,NAME).replace('samsone356m_t1_s2_',PREFIX),encoding='utf-8',newline='\n')
    s=(CODE/('run_'+SOURCE+'_3090.sh')).read_text(encoding='utf-8').replace(SOURCE,NAME).replace('experiment=T1 schema=491','experiment=T1_RESUME3000_ORIGINAL schema=499').replace('text_epochs=original,uniform24','continuation_options=original source_step=3000').replace('s356-t1-s2-','s356-t1-r3000-')
    s=s.replace('released_init skip_project_stage1','full_state_resume3000 preserve_Adam_LR_RNG_cursor stage_all_before_training')
    s=s.replace('RESUME=""',"RESUME=\"\"\nSOURCE_CHECKPOINT=\"$BASE/outputs/RSmol/"+old.ROUTE+"/formal_20261222_145903033622755/formal/checkpoints/model--step-3000.ckpt\"\nSOURCE_CACHE=\"$BASE/outputs/RSmol/"+old.ROUTE+"/index_cache\"")
    s=s.replace('[--resume-checkpoint FILE]','[--source-checkpoint ORIGINAL_T1_STEP3000] [--source-index-cache-root DIR] [--resume-checkpoint NEW_RUN_FILE]')
    s=s.replace('    --checkpoint) CHECKPOINT=$2 ;;','    --checkpoint) CHECKPOINT=$2 ;;\n    --source-checkpoint) SOURCE_CHECKPOINT=$2 ;;\n    --source-index-cache-root) SOURCE_CACHE=$2 ;;')
    s=s.replace('  exit 0\nfi\nCONDA_BASE',"  printf 'source_checkpoint=%s\\nsource_index_cache=%s\\n' \"$SOURCE_CHECKPOINT\" \"$SOURCE_CACHE\"\n  exit 0\nfi\nCONDA_BASE")
    s=s.replace('ARGS=(--data-dir', 'ARGS=(--source-checkpoint "$SOURCE_CHECKPOINT" --source-index-cache-root "$SOURCE_CACHE" --data-dir')
    WRAPPER.write_text(s,encoding='utf-8',newline='\n')
    print(json.dumps(dict(package=NAME,schema=SCHEMA,protected=len(inventory))))


if __name__=='__main__':main()
