"""Copy the existing MeSH47 epoch2 route before isolated acoustic changes."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT=CODE/'samsone356m_mesh_l14_28x2_epoch2_permute'
NAME='samsone356m_mesh_l14_28x2_acoustic_qnorm'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
SCHEMA=496
STAGE='MESH_L14_28_ACOUSTIC_QNORM_DIRECT_S2'
PREFIX='samsone356m_acoustic_qnorm_s2_'


def main():
    if PACKAGE.exists() or DELIVERY.exists() or WRAPPER.exists():raise ValueError('destination already exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*496\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema496 occupied')
    sources=json.loads((CODE/'samsone356m_mesh_l14_28x2_epoch2_permute_delivery/parent_sources.json').read_text(encoding='utf-8'))['files']
    paths={ROOT/name for name in sources}
    paths.update(p for p in PARENT.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.add(CODE/('run_'+PARENT.name+'_3090.sh'))
    for name in ('test_samsone356m_mesh_l14_28_epoch2_permute.py','validate_samsone356m_mesh_l14_28_epoch2_permute.py',
        'samsone356m_mesh_l14_28_epoch2_permute_cpu_worker.py','test_samsone356m_s2_full_finetune.py'):
        paths.add(ROOT/'tests'/name)
    DELIVERY.mkdir()
    inventory={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(paths)}
    (DELIVERY/'parent_sources.json').write_text(json.dumps({'description':'Unmodified MeSH47 epoch2/T1-T4/eval/vendor and test dependencies; normalized LF','files':inventory},indent=2)+'\n',encoding='utf-8',newline='\n')
    raw=(ROOT/'RM.md').read_bytes()
    (DELIVERY/'rm_before.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    PACKAGE.mkdir()
    for p in PARENT.rglob('*'):
        rel=p.relative_to(PARENT)
        if not p.is_file() or '__pycache__' in rel.parts or p.name in ('README.md','PLAN.md','parent_sources.json','sync_files.txt'):continue
        out=PACKAGE/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    def put(name,text):(PACKAGE/name).write_text(text,encoding='utf-8',newline='\n')
    text=(PACKAGE/'contract.py').read_text(encoding='utf-8').replace(PARENT.name,NAME)
    text=text.replace('SCHEMA = 495','SCHEMA = 496').replace('MESH_L14_28_EPOCH2_PERMUTE_DIRECT_S2',STAGE)
    text=text.replace('experiment_id="MESH_L14_28_EPOCH2_PERMUTE"','experiment_id="ACOUSTIC_QNORM"')
    text=text.replace("'lm_decay':5e-5,'lm_no_decay':5e-5,'router':1e-4}","'lm_decay':5e-5,'lm_no_decay':5e-5,'router':1e-4,'acoustic_decay':2e-4,'acoustic_no_decay':2e-4}")
    text=text.replace("'lm_no_decay':0.,'router':0.}","'lm_no_decay':0.,'router':0.,'acoustic_decay':.01,'acoustic_no_decay':0.}")
    text=text.replace('router_count=6,added_parameters=28830','router_count=6,added_parameters=373854')
    text=text.replace("'six independent MeSH routers']","'six independent MeSH routers','acoustic Q/K/V/O and query RMSNorm']")
    text=text.replace('RECIPE = dict(','''ACOUSTIC = dict(version='option_token_acoustic_qnorm_v1',heads=4,head_dim=32,audio_width=384,
    query='first Core direct output at every option-label/body token; learned RMSNorm hidden-axis eps1e-5',
    kv='one frozen Whisper final1500; masked mean pool10 ->150 per segment; ordered segments',
    injection='post-read0 original X2 plus delta at option positions -> Core2',
    second_router_query='unmodified original X2 for write1/read_final; no detach',
    mask='ceil(valid_samples/320) encoder frames; masked partial-bin mean; exclude empty bins',
    original_audio='native pool30 ->50; original all-valid native mask unchanged',
    norm_init='ones',qkv_init='xavier_uniform',output_init='zeros',bias=False,
    parameters=345024,extra_position_encoding=False,gate=False,dropout=0.)

RECIPE = dict(acoustic=ACOUSTIC,''')
    put('contract.py',text)
    for name in ('staging.py','run.sh'):
        put(name,(PACKAGE/name).read_text(encoding='utf-8').replace(PARENT.name,NAME).replace('samsone356m_mesh_l14_28_epoch2_s2_',PREFIX))
    put('preflight.py',(PACKAGE/'preflight.py').read_text(encoding='utf-8').replace('[MeSH-L14-28-Epoch2-Permute]','[MeSH-L14-28-Acoustic-QNorm]'))
    text=(CODE/('run_'+PARENT.name+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT.name,NAME)
    text=text.replace('experiment=MESH_L14_28_EPOCH2_PERMUTE schema=495','experiment=ACOUSTIC_QNORM schema=496')
    text=text.replace('params28830','params373854 acoustic345024 heads4x32 queryRMSNorm outputZero native50 acoustic150')
    text=text.replace('routers1e-4;','routers1e-4 acoustic2e-4 seven_named_groups;')
    text=text.replace('s356-l14-28-e2p-','s356-aqn-s2-')
    WRAPPER.write_text(text,encoding='utf-8',newline='\n')
    print(json.dumps(dict(package=NAME,schema=496,protected=len(inventory))))


if __name__=='__main__':main()
