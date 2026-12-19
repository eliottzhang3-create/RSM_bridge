"""Create native32 baseline Stage2, preserving all existing route files."""
from pathlib import Path
import hashlib
import json
import shutil
ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
OLD='samsone356m_nonloop_baseline';MESH='samsone356m_mesh_l14_28x2_stage2';NEW=OLD+'_stage2'
SOURCE=CODE/OLD;DEST=CODE/NEW
assert not DEST.exists(),DEST
protected=set(json.loads((CODE/MESH/'parent_sources.json').read_text(encoding='utf-8'))['files'])
for name in (OLD,MESH):
    protected.update(p.relative_to(ROOT).as_posix() for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    protected.add('code/RSmol/run_'+name+'_3090.sh')
for tag in ('nonloop','mesh_stage2'):
    protected.update('tests/'+n for n in ('test_samsone356m_'+tag+'.py','samsone356m_'+tag+'_cpu_worker.py','validate_samsone356m_'+tag+'.py'))
snapshot={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in sorted(protected)}
DEST.mkdir()
for p in SOURCE.iterdir():
    if p.is_file() and p.name not in ('README.md','parent_sources.json','sync_files.txt'):
        shutil.copyfile(p,DEST/p.name)
shutil.copytree(SOURCE/'assets',DEST/'assets',ignore=shutil.ignore_patterns('__pycache__'))
for name in ('data.py','preflight.py','stage1_source.py'):
    shutil.copyfile(CODE/MESH/name,DEST/name)
def put(name,text):
    (DEST/name).write_text(text.replace('\r\n','\n'),encoding='utf-8',newline='\n')
def change(name,replacements):
    text=(DEST/name).read_text(encoding='utf-8')
    for before,after in replacements:
        assert before in text,(name,before)
        text=text.replace(before,after)
    put(name,text)
put('parent_sources.json',json.dumps({'description':'Original baseline/MeSH Stage1-2 and shared dependencies protected by exact bytes','files':snapshot},ensure_ascii=False,indent=2)+'\n')
change('contract.py',[
    ('from samsone_spri_stage1_manifest_merge.merge import FORMAT','from samsone_s2_data_prepare.schema import FORMAT'),
    ('samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1','samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1'),
    ('SCHEMA = 452','SCHEMA = 455'),
    ("DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'",
     "DEFAULT_CHECKPOINT = BASE+'/outputs/RSmol/samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/formal_20261218_125241320883722/formal/checkpoints/model--step-23086.ckpt'\nDEFAULT_BASE_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'"),
    ("DEFAULT_DATA = BASE+'/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4'","DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'"),
    ("'projector_decay':3e-5,'projector_no_decay':3e-5","'projector_decay':1e-5,'projector_no_decay':1e-5"),
    ("'lm_decay':5e-5,'lm_no_decay':5e-5","'lm_decay':2e-5,'lm_no_decay':2e-5"),
    ("added_parameters=0,architecture=", "initialization='completed baseline schema452/step23086 model only; new Stage2 optimizer/schedule/RNG',\n    added_parameters=0,architecture="),
    ("sequence='SEP/audio50/SEP/native lowercase prompt + exact answer cue/full original target including CoT/EOS0'",
     "sequence='SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0'")
])
text=(DEST/'contract.py').read_text(encoding='utf-8')
start=text.index('EXPECTED_ROWS =');end=text.index('PEAKS =',start)
text=text[:start]+text[end:]
text=text.replace("    paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py']",
    "    paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py',ROOT/'samsone356m_nonloop_baseline/contract.py']")
put('contract.py',text)
change('checkpoint.py',[("\"stage\": \"NONLOOP\"","\"stage\": \"NONLOOP_STAGE2\""),
    ('saved.get("stage") != "NONLOOP"','saved.get("stage") != "NONLOOP_STAGE2"'),
    ('checkpoint native nonloop stage differs','checkpoint native nonloop Stage2 differs')])
change('staging.py',[('samsone356m_nonloop_','samsone356m_nonloop_stage2_')])
change('run.sh',[(OLD,NEW),('/dev/shm/samsone356m_nonloop_','/dev/shm/samsone356m_nonloop_stage2_')])
change('train.py',[
    ('Samsone356M native nonloop DDP trainer','Samsone356M native nonloop Stage2 DDP trainer'),
    ('if environment_identity() != contract["environment"] or identity(config["checkpoint"]) != contract["initialization"]:',
     'if (environment_identity() != contract["environment"] or identity(config["checkpoint"]) != contract["initialization"]\n                            or identity(config["base_checkpoint"]) != contract["base_initialization"]):')
])
change('stage1_source.py',[
    ('original MeSH final23086','native baseline final23086'),
    ('from samsone356m_mesh_l14_28x2.contract import','from samsone356m_nonloop_baseline.contract import'),
    ("saved.get('stage')!='MESH'","saved.get('stage')!='NONLOOP'"),
    ('original MeSH schema451','native baseline schema452'),
    ('all_values_exact=True,learned_routers_inherited=True','all_values_exact=True,native32_state_inherited=True')
])
change('preflight.py',[('[356M-MeSH-Stage2]','[356M-baseline-Stage2]'),
    ('inherit learned routers','inherit learned native32/projector')])
launcher=(CODE/('run_'+MESH+'_3090.sh')).read_text(encoding='utf-8')
launcher=launcher.replace('samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1','samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1')
launcher=launcher.replace(MESH,NEW)
launcher=launcher.replace('samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990',
    'samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/formal_20261218_125241320883722')
launcher=launcher.replace('MeSH Stage2 model_only23086 L14-28x2 physical32 logical47 slots5 routers6 params28830',
    'native_baseline Stage2 model_only23086 physical32 logical32 new_params0')
launcher=launcher.replace(' LM2e-5 routers4e-5',' LM2e-5').replace('s356-mesh-s2-','s356-base-s2-')
(CODE/('run_'+NEW+'_3090.sh')).write_text(launcher,encoding='utf-8',newline='\n')
print('Created',DEST,'protected',len(snapshot),'existing files')
