"""Create a fully isolated two-bias initialization ablation; preserve all parents."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
OLD='samsone356m_mesh_l14_28x2'
NEW=OLD+'_aggressive_init'
SOURCE=CODE/OLD
DEST=CODE/NEW
assert not DEST.exists(),DEST
protected=set(json.loads((SOURCE/'parent_sources.json').read_text())['files'])
for package in (OLD,'samsone356m_nonloop_baseline'):
    protected.update(p.relative_to(ROOT).as_posix() for p in (CODE/package).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    protected.add('code/RSmol/run_'+package+'_3090.sh')
for tag in ('mesh','nonloop'):
    protected.update('tests/'+n for n in ('test_samsone356m_'+tag+'.py',
        'samsone356m_'+tag+'_cpu_worker.py','validate_samsone356m_'+tag+'.py'))
snapshot={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in sorted(protected)}
DEST.mkdir()
for source in SOURCE.iterdir():
    if source.is_file() and source.name not in ('README.md','parent_sources.json','sync_files.txt'):
        shutil.copyfile(source,DEST/source.name)
shutil.copytree(SOURCE/'assets',DEST/'assets',ignore=shutil.ignore_patterns('__pycache__'))
def put(name,text):
    (DEST/name).write_text(text.replace('\r\n','\n'),encoding='utf-8',newline='\n')
def change(name,replacements):
    text=(DEST/name).read_text(encoding='utf-8')
    for before,after in replacements:
        assert before in text,(name,before)
        text=text.replace(before,after)
    put(name,text)
put('parent_sources.json',json.dumps({'description':'Original MeSH/native356M/nonloop/shared dependencies; exact byte protection','files':snapshot},ensure_ascii=False,indent=2)+'\n')
change('contract.py',[(OLD+'_5slot_fp32',NEW+'_5slot_fp32'),('SCHEMA = 451','SCHEMA = 453'),
    ("'read_0': [0.,4.8,1.85,-2.,-2.]","'read_0': [-.55,2.,.35,-3.,-3.]"),
    ("'read_final': [-.5,-.5,4.,1.5,-.5]","'read_final': [-1.5,-1.5,4.,2.65,-1.5]")])
change('staging.py',[('samsone356m_mesh_','samsone356m_mesh_aggressive_')])
change('run.sh',[(OLD,NEW),('/dev/shm/samsone356m_mesh_','/dev/shm/samsone356m_mesh_aggressive_')])
launcher=(CODE/('run_'+OLD+'_3090.sh')).read_text()
launcher=launcher.replace(OLD,NEW).replace('s356-mesh-','s356-mesh-aggr-')
launcher=launcher.replace('recipe=Samsone356M MeSH ', 'recipe=Samsone356M MeSH aggressive_init ')
anchor='  exit 0\nfi\nCONDA_BASE='
assert anchor in launcher
launcher=launcher.replace(anchor,"  printf 'read_0_bias=[-0.55,2.0,0.35,-3.0,-3.0]; read_final_bias=[-1.5,-1.5,4.0,2.65,-1.5]; all_router_weights_zero\\n'\n"+anchor)
(CODE/('run_'+NEW+'_3090.sh')).write_text(launcher,encoding='utf-8',newline='\n')
for source,target in (
    ('test_samsone356m_mesh.py','test_samsone356m_mesh_aggressive.py'),
    ('samsone356m_mesh_cpu_worker.py','samsone356m_mesh_aggressive_cpu_worker.py'),
    ('validate_samsone356m_mesh.py','validate_samsone356m_mesh_aggressive.py')):
    text=(ROOT/'tests'/source).read_text()
    text=text.replace(OLD,NEW)
    for old,new in [('test_samsone356m_mesh','test_samsone356m_mesh_aggressive'),
                    ('samsone356m_mesh_cpu_worker','samsone356m_mesh_aggressive_cpu_worker'),
                    ('validate_samsone356m_mesh','validate_samsone356m_mesh_aggressive'),
                    ('audit_reports/samsone356m_mesh_validation.json','audit_reports/samsone356m_mesh_aggressive_validation.json')]:
        text=text.replace(old,new)
    text=text.replace("prefix='s356-mesh-'","prefix='s356-mesh-aggressive-'")
    if target.startswith('test_'):
        text=text.replace('lambda x:x.update(schema_version=432)','lambda x:x.update(schema_version=451)')
        text=text.replace('fixture(self.folder,17)','fixture(self.folder,33)').replace('geometry(17,2,2,4)','geometry(33,2,4,4)')
        text=text.replace("report['total_training_rows'],34","report['total_training_rows'],66")
    if target.startswith('validate_'):
        text=text.replace("scope='Tiny native32", "scope='Aggressive two-bias initialization; only read_0.bias/read_final.bias differ from original; actual softmax and additive-memory coefficient references; learned router full-resume, original-route rejection and matched complete data/LR/WD/sampling; tiny native32")
        text=text.replace('real two Gloo ranks/GA4/one-row','real two Gloo ranks/micro4/GA4/one-row')
    (ROOT/'tests'/target).write_text(text,encoding='utf-8',newline='\n')
print('Created',DEST,'protected',len(snapshot),'existing files')
