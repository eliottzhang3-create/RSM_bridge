"""Create an isolated504 copy for dynamic regional fusion and window gating."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4'
NAME=PARENT+'_v2a'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
ROUTE=NAME+'_5slot_fp32_4epochs_gbs128_two_cycles_v1'
PREFIX='samsone356m_repool_qo_joint4_v2a_'
SCHEMA=505


def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')


def main():
    if any(p.exists() for p in (PACKAGE,DELIVERY,WRAPPER)):raise ValueError('destination exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*505\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema505 occupied')
    original=CODE/PARENT
    protected=set(json.loads((CODE/(PARENT+'_delivery')/'parent_sources.json').read_text(encoding='utf-8'))['files'])
    protected.update(p.relative_to(ROOT).as_posix() for p in original.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    protected.add((CODE/('run_'+PARENT+'_3090.sh')).relative_to(ROOT).as_posix())
    protected.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob('tests/*samsone356m_repool_joint4*.py'))
    PACKAGE.mkdir();DELIVERY.mkdir()
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(protected)}),indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes();write(DELIVERY/'rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')
    for p in original.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name=='README.md':continue
        out=PACKAGE/p.relative_to(original);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    for n in ('run.sh','staging.py'):
        p=PACKAGE/n;write(p,p.read_text(encoding='utf-8').replace('samsone356m_repool_qo_joint4_',PREFIX).replace(PARENT,NAME))
    p=PACKAGE/'contract.py';s=p.read_text(encoding='utf-8').replace(PARENT+'_5slot_fp32_4epochs_gbs128_two_cycles_v1',ROUTE)
    s=s.replace('SCHEMA = 504','SCHEMA = 505').replace('MESH_REPOOL_QO_JOINT_FOUR_EPOCHS','MESH_REPOOL_QO_JOINT4_V2A')
    s=s.replace('REPOOL_QO_JOINT4"','REPOOL_QO_JOINT4_V2A"').replace('question_options_local30_independent_projector_sigmoid_v1','question_options_local30_dynamic_fusion_window_gate_v2a')
    s=s.replace('retrieval_parameters=172993','retrieval_parameters=173005').replace('parameters=1465153','parameters=1465165').replace('added_parameters=1493983','added_parameters=1493995')
    s=s.replace("query='first Core direct output; question/body token mean; equal nonempty choices; probability/head mean; exact BPE provenance'", "query='first Core direct output; token probability mean per region/head; dynamic region fusion with original prior; final head mean; exact BPE provenance'")
    s=s.replace("    gamma_logit_init=-2.,", "    dynamic_fusion='s=mean_projected_region_query dot mean_valid_projected_window_key /sqrt32; beta=softmax_region(log_prior+fusion_scale[head]*s)',\n    window_gate='mean_head sum_region beta*2sigmoid(window_gate_scale[head]*s+window_gate_bias[head]); after P2 difference',\n    v2a_parameters=12,v2a_init='three four-head vectors all zero; prior fusion and unit gate',\n    gamma_logit_init=-2.,")
    s=s.replace('plus sigmoid(gamma_logit)*projector_difference','plus sigmoid(gamma_logit)*window_gate*projector_difference')
    write(p,s)
    p=PACKAGE/'model.py';s=p.read_text(encoding='utf-8').replace('!=1465153','!=1465165');write(p,s)
    s=(CODE/('run_'+PARENT+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT,NAME)
    s=s.replace('schema=504','schema=505').replace('experiment=REPOOL_QO_JOINT4 ','experiment=REPOOL_QO_JOINT4_V2A ')
    s=s.replace('params1493983 repool1465153','params1493995 repool1465165 v2a12 dynamicRegionFusion zeroInitUnitWindowGate')
    s=s.replace('s356-rpj4-','s356-rpv2a-');write(WRAPPER,s)
    p=PACKAGE/'preflight.py';s=p.read_text(encoding='utf-8').replace('[RePool-Joint4]','[RePool-Joint4-V2A]').replace('P2 phase1 peak6e-5','P2 phase1 peak6e-5; zero-init dynamic region fusion and unit window gate');write(p,s)
    print(json.dumps(dict(created=NAME,schema=SCHEMA,protected_files=len(protected))))


if __name__=='__main__':main()
