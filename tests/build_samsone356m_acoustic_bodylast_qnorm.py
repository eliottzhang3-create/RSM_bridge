"""Copy the all-option-token acoustic route into a body-last-token experiment."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT=CODE/'samsone356m_mesh_l14_28x2_acoustic_qnorm'
NAME='samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
SCHEMA=498
STAGE='MESH_L14_28_ACOUSTIC_BODYLAST_QNORM_DIRECT_S2'
PREFIX='samsone356m_acoustic_bodylast_qnorm_s2_'


def main():
    if PACKAGE.exists() or DELIVERY.exists() or WRAPPER.exists():raise ValueError('refusing an existing destination')
    for path in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*498\b',path.read_text(encoding='utf-8'),re.M):raise ValueError('schema498 occupied')
    previous=json.loads((CODE/(PARENT.name+'_delivery')/'parent_sources.json').read_text(encoding='utf-8'))['files']
    paths={ROOT/name for name in previous}
    paths.update(p for p in PARENT.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.add(CODE/('run_'+PARENT.name+'_3090.sh'))
    paths.update(ROOT/'tests'/n for n in ('test_samsone356m_acoustic_qnorm.py','samsone356m_acoustic_qnorm_cpu_worker.py',
        'validate_samsone356m_acoustic_qnorm.py','build_samsone356m_acoustic_qnorm.py'))
    DELIVERY.mkdir()
    inventory={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(paths)}
    (DELIVERY/'parent_sources.json').write_text(json.dumps(dict(description='Existing all-token acoustic496, earlier trainers/eval/vendor/tests; normalized LF',files=inventory),indent=2)+'\n',encoding='utf-8',newline='\n')
    raw=(ROOT/'RM.md').read_bytes()
    (DELIVERY/'rm_before.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    PACKAGE.mkdir()
    for path in PARENT.rglob('*'):
        rel=path.relative_to(PARENT)
        if not path.is_file() or '__pycache__' in rel.parts or path.name in ('README.md','PLAN.md','parent_sources.json','sync_files.txt'):continue
        out=PACKAGE/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
    def put(name,text):(PACKAGE/name).write_text(text,encoding='utf-8',newline='\n')
    text=(PACKAGE/'contract.py').read_text(encoding='utf-8').replace(PARENT.name,NAME)
    text=text.replace('SCHEMA = 496','SCHEMA = 498').replace('MESH_L14_28_ACOUSTIC_QNORM_DIRECT_S2',STAGE)
    text=text.replace('experiment_id="ACOUSTIC_QNORM"','experiment_id="ACOUSTIC_BODYLAST_QNORM"')
    text=text.replace("version='option_token_acoustic_qnorm_v1'","version='option_body_last_acoustic_qnorm_v1'")
    text=text.replace('first Core direct output at every option-label/body token; learned RMSNorm hidden-axis eps1e-5',
        'first Core direct output at the last nonblank BODY token per option; learned RMSNorm hidden-axis eps1e-5')
    text=text.replace('post-read0 original X2 plus delta at option positions -> Core2',
        'post-read0 original X2 plus delta only at each same BODY-last position -> Core2; no broadcast')
    text=text.replace("norm_init='ones',", "empty_body='no query/no injection; keep row and supervision; no label fallback',\n    norm_init='ones',")
    put('contract.py',text)
    for name in ('run.sh','staging.py'):
        put(name,(PACKAGE/name).read_text(encoding='utf-8').replace(PARENT.name,NAME).replace('samsone356m_acoustic_qnorm_s2_',PREFIX))
    put('preflight.py',(PACKAGE/'preflight.py').read_text(encoding='utf-8').replace('[MeSH-L14-28-Acoustic-QNorm]','[MeSH-L14-28-Acoustic-BodyLast-QNorm]'))
    text=(CODE/('run_'+PARENT.name+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT.name,NAME)
    text=text.replace('experiment=ACOUSTIC_QNORM schema=496','experiment=ACOUSTIC_BODYLAST_QNORM schema=498')
    text=text.replace('queryRMSNorm outputZero','queryRMSNorm BODY_LAST_ONLY same_position_injection outputZero')
    text=text.replace('s356-aqn-s2-','s356-ablast-s2-')
    WRAPPER.write_text(text,encoding='utf-8',newline='\n')
    print(json.dumps(dict(created=NAME,schema=SCHEMA,protected=len(inventory))))


if __name__=='__main__':main()
