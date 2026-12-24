"""One-time isolated copy of502 for published initialization and two LR cycles."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT='samsone356m_mesh_l14_28x2_acoustic_repool_qo'
NAME=PARENT+'_joint4'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
ROUTE=NAME+'_5slot_fp32_4epochs_gbs128_two_cycles_v1'
PREFIX='samsone356m_repool_qo_joint4_'
SCHEMA=504


def write(p,s):p.write_text(s,encoding='utf-8',newline='\n')


def main():
    if any(p.exists() for p in (PACKAGE,DELIVERY,WRAPPER)):raise ValueError('destination exists')
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*504\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema504 occupied')
    original=CODE/PARENT
    protected=set(json.loads((CODE/(PARENT+'_delivery')/'parent_sources.json').read_text(encoding='utf-8'))['files'])
    for name in (PARENT,'samsone356m_mesh_l14_28x2_e3e4_baseline'):
        protected.update(p.relative_to(ROOT).as_posix() for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        protected.add((CODE/('run_'+name+'_3090.sh')).relative_to(ROOT).as_posix())
    protected.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob('tests/*samsone356m_acoustic_repool_qo*.py'))
    PACKAGE.mkdir();DELIVERY.mkdir()
    write(DELIVERY/'parent_sources.json',json.dumps(dict(files={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(protected)}),indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes();write(DELIVERY/'rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')
    for p in original.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.name in ('README.md','source_contract_495.json'):continue
        out=PACKAGE/p.relative_to(original);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    for n in ('run.sh','staging.py'):
        p=PACKAGE/n;write(p,p.read_text(encoding='utf-8').replace(PARENT,NAME).replace('samsone356m_acoustic_repool_qo_',PREFIX))
    p=PACKAGE/'run.sh';s=p.read_text(encoding='utf-8').replace('r["epochs"]==2','r["epochs"]==4 and r["optimizer_cycles"]==2').replace('r["total_training_rows"]==2*r["dataset_rows"]','r["total_training_rows"]==4*r["dataset_rows"]')
    write(p,s)
    s=(CODE/('run_'+PARENT+'_3090.sh')).read_text(encoding='utf-8')
    s=s.replace(PARENT,NAME).replace(NAME+'_5slot_fp32_e3e4_2epochs_gbs128_v1',ROUTE)
    s=re.sub(r'^CHECKPOINT=.*$', 'CHECKPOINT="$BASE/models/Samsone/samsone_356m_model_bf16.ckpt"',s,flags=re.M)
    s=s.replace('TRAINED_495_STEP4264','PUBLISHED_SAMSONE_356M')
    start=s.index('  printf \'experiment=');end=s.index('  exit 0',start)
    s=s[:start]+'''  printf 'experiment=REPOOL_QO_JOINT4 schema=504 seed=1234 text_epochs=1,2,3,4 sample_shuffle=seed+0,1,2,3\\n'
  printf 'queue=%s cpus=64 memory=%sG gpus=8 nodes=1\\nrecipe=publishedSamsone356M MeSH+RePool from_first_update L14-28x2 physical32 logical47 slots5 routers6 params1493983 repool1465153 initialP2copiedFromLoadedP1 gateLogitMinus2 local30 raw1500 native50 FP32 epochs4 GBS128 micro4 GA4\\n' "$QUEUE" "$MEMORY_GIB"
  printf 'data_dir=%s\\ncheckpoint=%s\\ntext_model_dir=%s\\nwhisper_dir=%s\\noutput_root=%s\\nresume=%s\\nsteps=4*ceil(N/128); phase_steps=2*ceil(N/128); independent_two_epoch_5pct_warmup_cosine_cycles; phase1 LM5e-5 P13e-5 router1e-4 QK_Norm_Gate2e-4 P2_including_LayerNorm6e-5; phase2 exact502 core2e-5 otherLM_P11e-5 router4e-5 QK_Norm_Gate8e-5 P24e-5; all_start1e-6 end0.1peak; eleven_named_groups; E2_to_E3_newAdam_only_no_model_or_rng_reset; stage_all_before_training\\n' "$DATA_DIR" "$CHECKPOINT" "$TEXT_DIR" "$WHISPER_DIR" "$OUTPUT_ROOT" "$RESUME"
''' +s[end:]
    s=s.replace('s356-rpqo-','s356-rpj4-');write(WRAPPER,s)
    print(json.dumps(dict(created=NAME,schema=SCHEMA,protected_files=len(protected))))


if __name__=='__main__':main()
