"""Offline CPU/Gloo checks; no downloads, remote weights, CUDA or real vc jobs."""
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
INDEX=ROOT/'code/RSmol/samsone356m_mesh_slot_ablation'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--slots',type=int,choices=(4,6),required=True)
    p.add_argument('--stage',type=int,choices=(1,2),required=True)
    p.add_argument('--test',action='append',default=[])
    args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(x.resolve()) for x in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    import torch
    find=importlib.util.find_spec;glob=Path.glob
    def audio_glob(path,pattern,*a,**kw):
        if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):
            return iter(())
        return glob(path,pattern,*a,**kw)
    # Exclude only the existing ABI-incompatible native extension in this
    # offline test launcher. Production Linux audio code remains unchanged.
    with patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)),patch.object(Path,'glob',audio_glob):
        import torchaudio
    import transformers,soundfile
    torch.set_num_threads(1)
    name=f'samsone356m_mesh_l14_28x2_{args.slots}slot'+('_stage2' if args.stage==2 else '')
    contract=__import__(name+'.contract',fromlist=['contract'])
    package=contract.PACKAGE
    test_name=f'test_samsone356m_mesh_b{args.slots}_stage{args.stage}'
    test_files=[ROOT/'tests'/n for n in (test_name+'.py',test_name.removeprefix('test_')+'_cpu_worker.py','validate_samsone356m_mesh_slots.py')]
    sources=[*package.glob('*.py'),*test_files,package/'run.sh',ROOT/'code/RSmol'/('run_'+name+'_3090.sh')]
    def hashes():return {x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in sources}
    before=hashes();identity=contract.code_identity();started=time.monotonic()
    selected=args.test or [test_name]
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in selected))
    for x in sources:
        if x.suffix=='.py':ast.parse(x.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for x in (package/'run.sh',ROOT/'code/RSmol'/('run_'+name+'_3090.sh')):
        subprocess.run([bash,'-n',str(x)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    parent=json.loads((INDEX/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in parent.items() if not (ROOT/n).is_file() or hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    baseline=json.loads((INDEX/'rm_before.json').read_text(encoding='utf-8'))
    rm_preserved=hashlib.sha256((ROOT/'RM.md').read_bytes()[-baseline['bytes']:]).hexdigest()==baseline['sha256']
    stable=before==hashes() and identity==contract.code_identity()
    gates=dict(tests=result.wasSuccessful(),zero_skips=not result.skipped,protected_unchanged=not changed,
               source_stable=stable,rm_preserved=rm_preserved)
    ok=all(gates.values())
    run=dict(status='PASS_LOCAL_CPU' if ok else 'FAILED',package=name,tests=result.testsRun,skipped=len(result.skipped),
        seconds=round(time.monotonic()-started,3),selected_tests=selected,
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures],
        gate_results=gates,code_identity=contract.code_identity(),source_raw_sha256=hashes(),
        protected_files=len(parent),protected_changed=changed,rm_original_bytes_preserved=rm_preserved,
        python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks))
    path=ROOT/f'audit_reports/samsone356m_mesh_b{args.slots}_stage{args.stage}_validation.json'
    evidence=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    evidence['validation_runs'].append(run)
    evidence.update(latest=run,recipe=contract.RECIPE,geometry_example=contract.geometry(1477384 if args.stage==1 else 272824),
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),
        scope='Actual tiny native32/MeSH47 math and independent gradients, full labels and causal masks, optimizer micro means, production960 meta shapes; real sealed data/WAV; CPU/Gloo full trainer and resume; explicit synthetic source completion metadata and Bash/conda-vc interface fixtures.',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k!='source_raw_sha256'}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
