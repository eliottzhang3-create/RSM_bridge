"""Offline local validation; never accesses production assets or submits jobs."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--dependency-dir',type=Path,action='append',default=[]);p.add_argument('--test',action='append',default=[]);p.add_argument('--delivery-only',action='store_true');args=p.parse_args()
    sys.path[:0]=[str(x.resolve()) for x in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    find=importlib.util.find_spec
    glob=Path.glob
    def audio_glob(path,pattern,*a,**kw):
        if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):return iter(())
        return glob(path,pattern,*a,**kw)
    with patch.object(Path,'glob',audio_glob),patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000.contract import code_identity,RECIPE,geometry
    package=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000'
    tests=[ROOT/'tests'/n for n in ('test_samsone356m_mesh_adqa1000.py','samsone356m_mesh_adqa1000_cpu_worker.py','validate_samsone356m_mesh_adqa1000.py','samsone356m_mesh_adqa1000_fixture.py')]
    sources=[*package.glob('*.py'),*tests,package/'run.sh',ROOT/'code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_3090.sh']
    def hashes():return {str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources}
    before=hashes();identity=code_identity();start=time.monotonic()
    path=ROOT/'audit_reports/samsone356m_mesh_adqa1000_validation.json'
    evidence=json.loads(path.read_text()) if path.exists() else {'validation_runs':[]}
    previous=evidence.get('latest',{})
    if args.delivery_only:
        if (previous.get('code_identity')!=identity or previous.get('source_raw_sha256')!=before
                or previous.get('failures') or previous.get('skipped') or previous.get('tests',0)<23):
            raise ValueError('delivery-only requires successful behavioral tests of identical sources')
        result=type('SavedResult',(),{'testsRun':previous['tests'],'skipped':[], 'errors':[],'failures':[],
                                    'wasSuccessful':lambda self:True})()
    else:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in (args.test or ['test_samsone356m_mesh_adqa1000'])))
    for x in sources:
        if x.suffix=='.py':ast.parse(x.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for x in (package/'run.sh',ROOT/'code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_3090.sh'):
        subprocess.run([bash,'-n',str(x)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    parent=json.loads((package/'parent_sources.json').read_text())['files']
    changed=[n for n,h in parent.items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    entries=(package/'sync_files.txt').read_text().splitlines()
    # This report is written below, so its first-run absence is expected.
    missing=[n for n in entries if ROOT/n!=path and not (ROOT/n).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    stable=before==hashes() and identity==code_identity()
    ok=result.wasSuccessful() and not result.skipped and not changed and not missing and ignored.returncode==1 and stable
    report=dict(status='PASS_LOCAL_CPU' if ok else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),
        seconds=round(time.monotonic()-start,3),test_seconds=previous.get('test_seconds',previous.get('seconds')) if args.delivery_only else round(time.monotonic()-start,3),failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures],
        source_stable_during_tests=stable,code_identity=code_identity(),source_raw_sha256=hashes(),
        protected_files=len(parent),protected_changed=changed,missing_sync_files=missing,ignored_sync_files=ignored.stdout,
        python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),sync_paths=len(entries),recipe=RECIPE,
        historical_geometry_example=geometry(272824),versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__),
        scope='Isolated schema484 S2-v3 ADQA1000 replacing AVQA; published356M fresh MeSH47 Stage1 LR; sealed v3 verifier without parent reopen or audio scan; variable original slots.  no project Stage1 checkpoint. Actual BF16 tiny native32 full-state serialization/strict load and fresh original routers; initial forward/gradients equal original Stage1 with the same weights; published identity/race/tensor/tie rejection; production constructor is an explicit fixture, no source optimizer/scheduler/RNG restore. Real sealed S2 original-recording metadata/text index with complete direct answers and8192/no500; full34111 tokenizer/real WAV/labels/causality/all32+six router gradients and independent memory/gradient/CE references; production960/2560/15:5 meta inventory; every4264 LR position/two-epoch sampling and unchanged old S2 records agree; real two Gloo micro4/GA4/33row explicit reduced ADQA fixture, two epochs/one-row empty-rank tail with actual shared-first raw staging, mid-epoch and epoch-boundary model/Adam/RNG restore; longest-probe restore, raw staging, real Bash with conda-vc fixtures',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN')
    evidence.setdefault('validation_runs',[]).append(report);evidence['latest']=report; evidence['status']=report['status']
    path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)

if __name__=='__main__':raise SystemExit(main())
