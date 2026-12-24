"""One-time isolated V2-A copy for independent four-head Value retrieval."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a'
NAME=PARENT.removesuffix('v2a')+'v2b'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
ROUTE=NAME+'_5slot_fp32_4epochs_gbs128_two_cycles_v1'
PREFIX='samsone356m_repool_qo_joint4_v2b_'
SCHEMA=506


def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')


def main():
    if any(p.exists() for p in (PACKAGE,DELIVERY,WRAPPER)):raise ValueError('destination exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*506\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema506 occupied')
    original=CODE/PARENT
    protected=set(json.loads((CODE/(PARENT+'_delivery')/'parent_sources.json').read_text(encoding='utf-8'))['files'])
    protected.update(p.relative_to(ROOT).as_posix() for p in original.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    protected.add((CODE/('run_'+PARENT+'_3090.sh')).relative_to(ROOT).as_posix())
    protected.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob('tests/*samsone356m_repool_joint4_v2a*.py'))
    PACKAGE.mkdir();DELIVERY.mkdir()
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(protected)}),indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes();write(DELIVERY/'rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')
    for p in original.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name=='README.md':continue
        out=PACKAGE/p.relative_to(original);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    for n in ('run.sh','staging.py'):
        p=PACKAGE/n;write(p,p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('samsone356m_repool_qo_joint4_v2a_',PREFIX))
    p=PACKAGE/'contract.py';s=p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('SCHEMA = 505','SCHEMA = 506')
    s=s.replace('MESH_REPOOL_QO_JOINT4_V2A','MESH_REPOOL_QO_JOINT4_V2B').replace('REPOOL_QO_JOINT4_V2A','REPOOL_QO_JOINT4_V2B')
    s=s.replace('question_options_local30_dynamic_fusion_window_gate_v2a','question_options_local30_dynamic_fusion_multihead_value_v2b')
    s=s.replace('final head mean; exact BPE provenance','preserve four heads for independent96-dim Value reads; exact BPE provenance')
    s=s.replace("keys_values='one frozen Whisper final raw1500; no new V/O; independent local30 softmax per segment/window'", "keys_values='one frozen Whisper final raw1500; Q/K heads4x32; learned V384->384 split4x96; O384->384 after concat; local30 softmax'")
    s=s.replace("padding='Cnew=Cnative+n_valid/30*(attention_valid-mean_valid); empty windows unchanged; never compact frames'", "padding='Cnew=Cnative+n_valid/30*O(concat_h sum_valid(A_h-1/n_valid)*V_h); empty query/windows unchanged; original padding retained'")
    s=s.replace('retrieval_parameters=173005,projector_parameters=1292160,parameters=1465165','retrieval_parameters=467917,projector_parameters=1292160,parameters=1760077,\n    value_head_dim=96,value_output_parameters=294912,vo_bias=False,vo_init=\'identity matrices; preserve common initialization and RNG; train from first update\'')
    s=s.replace('added_parameters=1493995','added_parameters=1788907')
    write(p,s)
    p=PACKAGE/'model.py';s=p.read_text(encoding='utf-8').replace('!=1465165','!=1760077');write(p,s)
    s=(CODE/('run_'+PARENT+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT,NAME).replace('schema=505','schema=506')
    s=s.replace('REPOOL_QO_JOINT4_V2A','REPOOL_QO_JOINT4_V2B').replace('params1493995 repool1465165','params1788907 repool1760077 VO294912 identityVO QK4x32 Value4x96 concat384')
    s=s.replace('s356-rpv2a-','s356-rpv2b-');write(WRAPPER,s)
    p=PACKAGE/'preflight.py';s=p.read_text(encoding='utf-8').replace('[RePool-Joint4-V2A]','[RePool-Joint4-V2B]').replace('zero-init dynamic region fusion and unit window gate','zero-init dynamic region fusion and unit window gate; independent Value4x96 and identity V/O');write(p,s)
    print(json.dumps(dict(created=NAME,schema=SCHEMA,protected_files=len(protected))))


if __name__=='__main__':main()
