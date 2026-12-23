"""Isolate current501 E3/E4 trainer; trained495 source stays model-only."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT='samsone356m_mesh_l14_28x2_acoustic_loop2_lora4'
SOURCE='samsone356m_mesh_l14_28x2_epoch2_permute'
NAME='samsone356m_mesh_l14_28x2_acoustic_repool_qo'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
PREFIX='samsone356m_acoustic_repool_qo_'
SCHEMA=502
STAGE='MESH_ACOUSTIC_REPOOL_QO_E3E4'
OLD_ROUTE='samsone356m_mesh_l14_28x2_acoustic_e3e4_5slot_fp32_2epochs_gbs128_v2'
ROUTE='samsone356m_mesh_l14_28x2_acoustic_repool_qo_5slot_fp32_e3e4_2epochs_gbs128_v1'


def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')


def main():
    if any(p.exists() for p in (PACKAGE,DELIVERY,WRAPPER)):raise ValueError('destination already exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*502\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema502 occupied')
    original=CODE/PARENT;delivery=CODE/(PARENT+'_delivery')
    protected={ROOT/p for p in json.loads((delivery/'parent_sources.json').read_text(encoding='utf-8'))['files']}
    protected.update(p for p in original.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    protected.add(CODE/('run_'+PARENT+'_3090.sh'))
    protected.update(p for p in ROOT.glob('tests/*samsone356m_acoustic_loop2_lora4*.py') if p.is_file())
    protected.update(p for p in delivery.glob('*') if p.is_file())
    DELIVERY.mkdir();PACKAGE.mkdir()
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(protected)}),indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes();write(DELIVERY/'rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')
    for p in original.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name in ('README.md','sync_files.txt','acoustic.py'):continue
        out=PACKAGE/p.relative_to(original);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    p=PACKAGE/'contract.py';s=p.read_text(encoding='utf-8').replace(PARENT,NAME).replace(OLD_ROUTE,ROUTE)
    s=s.replace('SCHEMA = 501','SCHEMA = 502').replace("STAGE = 'MESH_ACOUSTIC_E3E4_DIRECT_S2'","STAGE = '"+STAGE+"'")
    s=s.replace("EXTRA_ROLES=('router','acoustic_decay','acoustic_no_decay')","EXTRA_ROLES=('router','repool_decay','repool_no_decay','repool_projector_decay','repool_projector_no_decay')")
    s=s.replace("'router':4e-5,'acoustic_decay':8e-5,'acoustic_no_decay':8e-5}","'router':4e-5,'repool_decay':8e-5,'repool_no_decay':8e-5,\n    'repool_projector_decay':4e-5,'repool_projector_no_decay':4e-5}")
    start=s.index('ACOUSTIC = dict(');end=s.index('\nRECIPE =',start)
    s=s[:start]+'''REPOOL = dict(version='question_options_local30_independent_projector_sigmoid_v1',
    heads=4,head_dim=32,audio_width=384,query_chunk=32,temperature=1.,question_weight=.5,
    query='first Core direct output; question/body token mean; equal nonempty choices; probability/head mean; exact BPE provenance',
    keys_values='one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window',
    padding='Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames',
    projector='independent P2 deep copy of loaded learned P1; P2(Cnew)-P2(Cnative); both branches differentiable',
    injection='original X2 Audio only plus sigmoid(gamma_logit)*projector_difference; original X2 second-router query',
    gamma_logit_init=-2.,norm_eps=1e-5,qk_init='xavier_uniform',norm_init='ones',bias=False,dropout=0.,
    retrieval_parameters=172993,projector_parameters=1292160,parameters=1465153,
    original_audio='native pool30 ->50 all-valid mask unchanged',extra_position_encoding=False,
    feedback='full prompt two-pass conditioning; query never includes answer cue, target or generation; no claim of prompt-internal single-pass prefix causality')
''' +s[end:]
    s=s.replace('acoustic=ACOUSTIC,','repool=REPOOL,').replace('experiment_id="ACOUSTIC_E3E4_NO_LORA"','experiment_id="ACOUSTIC_REPOOL_QO"')
    s=s.replace('added_parameters=373854','added_parameters=1493983').replace('new acoustic only','new Q/K/gamma and independent copied P2')
    s=s.replace('all six routers/acoustic','all six routers/repool/copied P2')
    s=s.replace('encode and project once','encode once; original P1 once; independent P2 twice for reference/delta')
    write(p,s)
    for n in ('run.sh','staging.py'):
        p=PACKAGE/n;write(p,p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('samsone356m_acoustic_loop2_lora4_',PREFIX))
    s=(CODE/('run_'+PARENT+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT,NAME).replace(OLD_ROUTE,ROUTE)
    s=s.replace('experiment=ACOUSTIC_E3E4_NO_LORA schema=501','experiment=ACOUSTIC_REPOOL_QO schema=502')
    s=s.replace('params373854 acoustic345024','params1493983 repool1465153 copiedP21292160')
    s=s.replace('queryRMSNorm outputZero native50 acoustic150','queryRMSNorm sigmoidGammaLogitInitMinus2 independentP2 local30 raw1500 native50')
    s=s.replace('acoustic1e-6/8e-5/8e-6; nine_named_groups','repool1e-6/8e-5/8e-6 P21e-6/4e-5/4e-6; eleven_named_groups')
    s=s.replace('s356-ae34-','s356-rpqo-');write(WRAPPER,s)
    print(json.dumps(dict(created=NAME,schema=SCHEMA,protected_files=len(protected))))


if __name__=='__main__':main()
