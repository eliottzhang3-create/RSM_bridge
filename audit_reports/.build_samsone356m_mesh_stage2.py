"""Create isolated Stage2 from original MeSH training and sealed S2 data readers."""
from pathlib import Path
import hashlib
import json
import shutil
ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol';OLD='samsone356m_mesh_l14_28x2';NEW=OLD+'_stage2'
SOURCE=CODE/OLD;DEST=CODE/NEW
assert not DEST.exists(),DEST
protected=set(json.loads((CODE/(OLD+'_aggressive_init')/'parent_sources.json').read_text(encoding='utf-8'))['files'])
for name in (OLD,OLD+'_aggressive_init','samsone356m_s2_full_finetune','samsone356m_speech_stage2_cot'):
    protected.update(p.relative_to(ROOT).as_posix() for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    protected.add('code/RSmol/run_'+name+'_3090.sh')
snapshot={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in sorted(protected)}
DEST.mkdir()
for p in SOURCE.iterdir():
    if p.is_file() and p.name not in ('README.md','parent_sources.json','sync_files.txt'):
        shutil.copyfile(p,DEST/p.name)
shutil.copytree(SOURCE/'assets',DEST/'assets',ignore=shutil.ignore_patterns('__pycache__'))
shutil.copyfile(CODE/'samsone356m_s2_full_finetune/data.py',DEST/'data.py')
def put(name,text):
    (DEST/name).write_text(text.replace('\r\n','\n'),encoding='utf-8',newline='\n')
def change(name,replacements):
    text=(DEST/name).read_text(encoding='utf-8')
    for before,after in replacements:
        assert before in text,(name,before)
        text=text.replace(before,after)
    put(name,text)
put('parent_sources.json',json.dumps({'description':'Original MeSH/aggressive/native baseline/S2/Speech source and shared dependencies protected by bytes','files':snapshot},ensure_ascii=False,indent=2)+'\n')
change('contract.py',[
    ('from samsone_spri_stage1_manifest_merge.merge import FORMAT','from samsone_s2_data_prepare.schema import FORMAT'),
    (OLD+'_5slot_fp32',NEW+'_5slot_fp32'),('SCHEMA = 451','SCHEMA = 454'),
    ("DEFAULT_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'",
     "DEFAULT_CHECKPOINT = BASE+'/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt'\nDEFAULT_BASE_CHECKPOINT = BASE+'/models/Samsone/samsone_356m_model_bf16.ckpt'"),
    ("DEFAULT_DATA = BASE+'/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4'",
     "DEFAULT_DATA = BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'"),
    ("'projector_decay':3e-5,'projector_no_decay':3e-5","'projector_decay':1e-5,'projector_no_decay':1e-5"),
    ("'lm_decay':5e-5,'lm_no_decay':5e-5,'router':1e-4","'lm_decay':2e-5,'lm_no_decay':2e-5,'router':4e-5"),
    ("router_weight_init='zeros',router_bias_init=ROUTER_INIT_BIAS,",
     "initialization='completed original MeSH schema451/step23086 model only; inherit all learned routers; new Stage2 optimizer/schedule/RNG',"),
    ("sequence='SEP/audio50/SEP/native lowercase prompt + exact answer cue/full original target including CoT/EOS0'",
     "sequence='SEP/audio50/SEP/native lowercase S2 prompt + exact answer cue/full original direct answer/EOS0'"),
])
text=(DEST/'contract.py').read_text(encoding='utf-8')
start=text.index('EXPECTED_ROWS =');end=text.index('ROUTER_INIT_BIAS =',start)
text=text[:start]+text[end:]
# Source contract is an operational dependency; bind precisely without reading source data.
anchor="    paths += [ROOT/'scripts/audit_mizar_s1_raw_audio.py']"
text=text.replace(anchor,anchor+"\n    paths += [ROOT/'samsone356m_mesh_l14_28x2/contract.py']")
put('contract.py',text)
change('checkpoint.py',[("\"stage\": \"MESH\"","\"stage\": \"MESH_STAGE2\""),
    ('saved.get("stage") != "MESH"','saved.get("stage") != "MESH_STAGE2"'),
    ('checkpoint MeSH stage differs','checkpoint MeSH Stage2 differs')])
change('staging.py',[('samsone356m_mesh_','samsone356m_mesh_stage2_')])
change('run.sh',[(OLD,NEW),('/dev/shm/samsone356m_mesh_','/dev/shm/samsone356m_mesh_stage2_')])
change('train.py',[
    ('Samsone356M MeSH DDP trainer','Samsone356M MeSH Stage2 DDP trainer'),
    ('or identity(config["checkpoint"]) != contract["initialization"]:',
     'or identity(config["checkpoint"]) != contract["initialization"]\n                            or identity(config["base_checkpoint"]) != contract["base_initialization"]):'),
])
# The changed multiline if needs explicit grouping.
change('train.py',[
    ('if environment_identity() != contract["environment"] or identity(config["checkpoint"]) != contract["initialization"]',
     'if (environment_identity() != contract["environment"] or identity(config["checkpoint"]) != contract["initialization"]'),
])
launcher=(CODE/('run_'+OLD+'_3090.sh')).read_text(encoding='utf-8').replace(OLD,NEW)
launcher=launcher.replace('DATA_DIR="$BASE/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4"',
    'DATA_DIR="$BASE/data/Mizar/s2_samsone_paths_filtered_v2"')
launcher=launcher.replace('CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"',
    'CHECKPOINT="$BASE/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt"\nBASE_CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"')
launcher=launcher.replace('--checkpoint RELEASED_356M','--checkpoint STAGE1_FINAL] [--base-checkpoint RELEASED_356M')
launcher=launcher.replace('    --checkpoint) CHECKPOINT=$2 ;;','    --checkpoint) CHECKPOINT=$2 ;;\n    --base-checkpoint) BASE_CHECKPOINT=$2 ;;')
launcher=launcher.replace('ARGS=(--data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT"',
    'ARGS=(--data-dir "$DATA_DIR" --checkpoint "$CHECKPOINT" --base-checkpoint "$BASE_CHECKPOINT"')
launcher=launcher.replace('s356-mesh-','s356-mesh-s2-')
launcher=launcher.replace('recipe=Samsone356M MeSH ', 'recipe=Samsone356M MeSH Stage2 model_only23086 ')
launcher=launcher.replace('full_v4 updates23086 warmup1155','sealed_S2 updates2*ceil(N/128) warmupceil5pct')
launcher=launcher.replace('steps=2*ceil(1477384/128)=23086; tail8_each_epoch; LR peaks projector3e-5 LM5e-5 routers1e-4',
    'steps=2*ceil(S2_rows/128); keep_tail; LR peaks projector1e-5 LM2e-5 routers4e-5')
(CODE/('run_'+NEW+'_3090.sh')).write_text(launcher,encoding='utf-8',newline='\n')
print('Created',DEST,'protected',len(snapshot),'existing files')
