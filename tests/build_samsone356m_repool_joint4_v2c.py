"""One-time isolated V2-A copy for centered window relevance feedback."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a'
NAME=PARENT.removesuffix('v2a')+'v2c'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
ROUTE=NAME+'_5slot_fp32_4epochs_gbs128_two_cycles_v1'
PREFIX='samsone356m_repool_qo_joint4_v2c_'
SCHEMA=507


def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')


def main():
    if any(p.exists() for p in (PACKAGE,DELIVERY,WRAPPER)):raise ValueError('destination exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*507\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema507 occupied')
    original=CODE/PARENT
    sibling=PARENT.removesuffix('v2a')+'v2b'
    protected=set(json.loads((CODE/(sibling+'_delivery')/'parent_sources.json').read_text(encoding='utf-8'))['files'])
    for name in (PARENT,sibling):
        for directory in (CODE/name,CODE/(name+'_delivery')):
            protected.update(p.relative_to(ROOT).as_posix() for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        protected.add((CODE/('run_'+name+'_3090.sh')).relative_to(ROOT).as_posix())
    for variant in ('v2a','v2b'):
        protected.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob('tests/*samsone356m_repool_joint4_'+variant+'*.py'))
    PACKAGE.mkdir();DELIVERY.mkdir()
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(protected)}),indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes();write(DELIVERY/'rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')
    for p in original.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name=='README.md':continue
        out=PACKAGE/p.relative_to(original);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    for n in ('run.sh','staging.py'):
        p=PACKAGE/n;write(p,p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('samsone356m_repool_qo_joint4_v2a_',PREFIX))
    p=PACKAGE/'contract.py';s=p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('SCHEMA = 505','SCHEMA = 507')
    s=s.replace('MESH_REPOOL_QO_JOINT4_V2A','MESH_REPOOL_QO_JOINT4_V2C').replace('REPOOL_QO_JOINT4_V2A','REPOOL_QO_JOINT4_V2C')
    s=s.replace('question_options_local30_dynamic_fusion_window_gate_v2a','question_options_local30_dynamic_fusion_relevance_feedback_v2c')
    s=s.replace('original X2 Audio only plus sigmoid(gamma_logit)*window_gate*projector_difference; original X2 second-router query',
        'original X2 Audio only plus detail and relevance; detail=sigmoid(gamma_logit)*g*P2_difference; relevance=sigmoid(relevance_gamma_logit)*centered_g*u; original X2 second-router query')
    s=s.replace('retrieval_parameters=173005,projector_parameters=1292160,parameters=1465165',
        "retrieval_parameters=173966,projector_parameters=1292160,parameters=1466126,\n    relevance_parameters=961,relevance_width=960,relevance_gamma_logit_init=-2.,\n    relevance_vector_init_std=.02,relevance_init_seed=1234,\n    relevance_centering='per audio segment; equally weighted nonempty valid windows with active prompt Query; differentiable masked mean; no cross-segment/sample mean',\n    relevance_init='u normal(0,.02^2) via independent CPU generator seed1234, after common parameters; initial unit window gate gives zero centered feedback',\n    relevance_lr='repool_no_decay; WD0; phase1 peak2e-4 and phase2 peak8e-5',\n    relevance_path='direct hidden-space direction; no P2, extra g or detail gamma; empty query/window and single window zero'")
    s=s.replace('added_parameters=1493995','added_parameters=1494956')
    write(p,s)
    p=PACKAGE/'model.py';s=p.read_text(encoding='utf-8').replace('!=1465165','!=1466126');write(p,s)
    s=(CODE/('run_'+PARENT+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT,NAME).replace('schema=505','schema=507')
    s=s.replace('REPOOL_QO_JOINT4_V2A','REPOOL_QO_JOINT4_V2C').replace('params1493995 repool1465165','params1494956 repool1466126 relevance961 centeredValidWindows uNormalStd0.02 independentRelGateMinus2')
    s=s.replace('QK_Norm_Gate2e-4','QK_Norm_Gate_Relevance2e-4').replace('QK_Norm_Gate8e-5','QK_Norm_Gate_Relevance8e-5')
    s=s.replace('s356-rpv2a-','s356-rpv2c-');write(WRAPPER,s)
    p=PACKAGE/'preflight.py';s=p.read_text(encoding='utf-8').replace('[RePool-Joint4-V2A]','[RePool-Joint4-V2C]').replace('zero-init dynamic region fusion and unit window gate','dynamic region fusion and unit window gate; per-segment centered relevance feedback and independent sigmoid gate');write(p,s)
    print(json.dumps(dict(created=NAME,schema=SCHEMA,protected_files=len(protected))))


if __name__=='__main__':main()
