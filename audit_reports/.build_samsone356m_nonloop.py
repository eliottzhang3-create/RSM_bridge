"""Create isolated baseline from the validated356M MeSH infrastructure."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
SOURCE=CODE/'samsone356m_mesh_l14_28x2'
NAME='samsone356m_nonloop_baseline'
DEST=CODE/NAME
assert not DEST.exists(),DEST
protected=set(json.loads((SOURCE/'parent_sources.json').read_text())['files'])
protected.update(p.relative_to(ROOT).as_posix() for p in SOURCE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
protected.update(['code/RSmol/run_samsone356m_mesh_l14_28x2_3090.sh',
    'tests/test_samsone356m_mesh.py','tests/samsone356m_mesh_cpu_worker.py','tests/validate_samsone356m_mesh.py'])
snapshot={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sorted(protected)}
DEST.mkdir()
for source in SOURCE.iterdir():
    if source.is_file() and source.name not in ('recurrent.py','README.md','parent_sources.json','sync_files.txt'):
        shutil.copyfile(source,DEST/source.name)
shutil.copytree(SOURCE/'assets',DEST/'assets',ignore=shutil.ignore_patterns('__pycache__'))
def put(name,text):
    (DEST/name).write_text(text.replace('\r\n','\n'),encoding='utf-8',newline='\n')
def modify(name,replacements):
    text=(DEST/name).read_text(encoding='utf-8')
    for before,after in replacements:
        assert before in text,(name,before)
        text=text.replace(before,after)
    put(name,text)
put('parent_sources.json',json.dumps({'description':'Original byte protection for MeSH, native356M and shared dependencies','files':snapshot},ensure_ascii=False,indent=2)+'\n')
modify('checkpoint.py',[("\"MESH\"","\"NONLOOP\""),('checkpoint MeSH stage differs','checkpoint native nonloop stage differs')])
modify('staging.py',[('samsone356m_mesh_','samsone356m_nonloop_')])
modify('run.sh',[('samsone356m_mesh_l14_28x2',NAME),('samsone356m_mesh_','samsone356m_nonloop_')])
modify('train.py',[
    ('Samsone356M MeSH','Samsone356M native nonloop'),
    ('loss, gradients, routing = optimizer_update','loss, gradients = optimizer_update'),
    ('"gradient_after_clip_l2": gradients["after_clip_l2"], "routing": routing,','"gradient_after_clip_l2": gradients["after_clip_l2"],'),
])
modify('preflight.py',[('six-router installation','native32 single-pass trainability setup'),('[356M-MeSH]','[356M-nonloop]')])
modify('smoke.py',[
    ('loss,grads,routing=optimizer_update','loss,grads=optimizer_update'),
    ('peak_allocated_bytes_all_rank_max=int(peak),routing=routing)','peak_allocated_bytes_all_rank_max=int(peak))'),
    ('        model.audio_lm.text_model.model.model.last_router_stats=None\n',''),
])
launcher=(CODE/'run_samsone356m_mesh_l14_28x2_3090.sh').read_text()
launcher=launcher.replace('samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1','samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1')
launcher=launcher.replace('samsone356m_mesh_l14_28x2',NAME)
launcher=launcher.replace('MeSH L14-28x2 physical32 logical47 slots5 routers6 params28830','native_singlepass physical32 logical32 new_params0')
launcher=launcher.replace(' LM5e-5 routers1e-4',' LM5e-5').replace('s356-mesh-','s356-base-')
(CODE/('run_'+NAME+'_3090.sh')).write_text(launcher,encoding='utf-8',newline='\n')
print('Created',DEST,'protected',len(snapshot),'existing files')
