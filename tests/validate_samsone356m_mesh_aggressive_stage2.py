"""Offline CPU/Gloo validation of aggressive-source MeSH Stage2; no production jobs."""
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--dll-dir',type=Path,action='append',default=[])
    p.add_argument('--test',action='append',default=[])
    args=p.parse_args()
    dll_handles=[os.add_dll_directory(str(d.resolve())) for d in args.dll_dir] if os.name=='nt' else []
    os.environ['RSMOL_TEST_DLL_DIRS']=os.pathsep.join(str(d.resolve()) for d in args.dll_dir)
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
    # Existing local native IO extension is ABI-incompatible. Exclude only that
    # extension in this test launcher; real pure-Torch resampling remains used.
    with patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)),patch.object(Path,'glob',audio_glob):
        import torchaudio
    import transformers,soundfile
    torch.set_num_threads(1)
    from samsone356m_mesh_l14_28x2_aggressive_init_stage2 import contract
    package=contract.PACKAGE
    test_files=[ROOT/'tests'/n for n in ('test_samsone356m_mesh_aggressive_stage2.py','samsone356m_mesh_aggressive_stage2_cpu_worker.py','validate_samsone356m_mesh_aggressive_stage2.py')]
    sources=[*package.glob('*.py'),*test_files,package/'run.sh',ROOT/'code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh']
    def hashes():return {x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in sources}
    before=hashes();identity=contract.code_identity();started=time.monotonic()
    selected=args.test or ['test_samsone356m_mesh_aggressive_stage2']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in selected))
    for x in sources:
        if x.suffix=='.py':ast.parse(x.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for x in (package/'run.sh',ROOT/'code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh'):
        subprocess.run([bash,'-n',str(x)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    parent=json.loads((package/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in parent.items() if not (ROOT/n).is_file() or hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    entries=(package/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    missing=[n for n in entries if not (ROOT/n).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    baseline=json.loads((package/'rm_before.json').read_text(encoding='utf-8'))
    rm_preserved=hashlib.sha256((ROOT/'RM.md').read_bytes()[-baseline['bytes']:]).hexdigest()==baseline['sha256']
    stable=before==hashes() and identity==contract.code_identity()
    gates=dict(tests=result.wasSuccessful(),zero_skips=not result.skipped,protected_unchanged=not changed,
               sync_complete=not missing,git_ignore=ignored.returncode==1,source_stable=stable,rm_preserved=rm_preserved)
    ok=all(gates.values())
    run=dict(status='PASS_LOCAL_CPU' if ok else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),
        seconds=round(time.monotonic()-started,3),selected_tests=selected,
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures],
        gate_results=gates,source_stable_during_tests=stable,code_identity=contract.code_identity(),source_raw_sha256=hashes(),
        protected_files=len(parent),protected_changed=changed,missing_sync_files=missing,
        git_ignore_returncode=ignored.returncode,ignored_sync_files=ignored.stdout,git_ignore_stderr=ignored.stderr,
        rm_original_bytes_preserved=rm_preserved,python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),sync_paths=len(entries))
    path=ROOT/'audit_reports/samsone356m_mesh_aggressive_stage2_validation.json'
    evidence=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    evidence['validation_runs'].append(run)
    evidence.update(latest=run,recipe=contract.RECIPE,historical_geometry_example=contract.geometry(272824),
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),
        scope='Aggressive Stage1 schema453 actual tiny trained model and synthetic complete23086 producer metadata; strict Stage2 model-only inheritance including learned routers and frozen/tied inventory; original451/wrong recipe rejected; Stage2 math/gradients/sampling/all4264 LR-WD alignment with original454; real sealed S2/direct full target and WAV, independent five-slot CE/gradients and production960:15:5 meta inventory; two-rank Gloo unequal-target/empty-rank micro means, full trainer two epochs33rows micro4/GA4 and exact model/Adam/RNG restore plus resumed continuation; staging and Bash/conda-vc explicit interface fixtures.',
        local_audio_extension='excluded_in_test_launchers_only; real pure_Torch_resampling_and_SoundFile',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN')
    path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k!='source_raw_sha256'}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
