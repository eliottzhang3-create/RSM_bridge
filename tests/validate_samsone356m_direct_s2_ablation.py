"""Local offline CPU validation of the isolated native32 / pure-loop47 controls."""
import argparse
import ast
import hashlib
import importlib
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
PACKAGES={'native':'samsone356m_nonloop_stage2_from_released',
          'loop':'samsone356m_loop_l14_28x2_stage2_from_released'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=('native','loop'),required=True)
    parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    parser.add_argument('--test',action='append',default=[])
    args=parser.parse_args()
    sys.path[:0]=[str(p.resolve()) for p in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    find=importlib.util.find_spec;glob=Path.glob
    def audio_glob(path,pattern,*a,**kw):
        if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):return iter(())
        return glob(path,pattern,*a,**kw)
    # Existing Windows offline dependencies: only the optional native audio
    # extension is excluded in this test launcher. Linux production is unchanged.
    with patch.object(Path,'glob',audio_glob),patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    package=ROOT/'code/RSmol'/PACKAGES[args.variant]
    contract=importlib.import_module(PACKAGES[args.variant]+'.contract')
    test_files=[ROOT/'tests'/p for p in ('test_samsone356m_direct_s2_ablation.py',
        'samsone356m_direct_s2_ablation_cpu_worker.py','validate_samsone356m_direct_s2_ablation.py')]
    sources=[*package.rglob('*.py'),*package.rglob('*.json'),package/'run.sh',
             ROOT/'code/RSmol'/('run_'+package.name+'_3090.sh'),*test_files]
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before=hashes();identity=contract.code_identity();started=time.monotonic()
    cls='NativeTests' if args.variant=='native' else 'LoopTests'
    names=args.test or ['test_samsone356m_direct_s2_ablation.'+cls]
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromName(name) for name in names))
    for path in sources:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (package/'run.sh',ROOT/'code/RSmol'/('run_'+package.name+'_3090.sh')):
        subprocess.run([bash,'-n',str(path)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    parents=json.loads((ROOT/'code/RSmol/samsone356m_direct_s2_ablation/parent_sources.json').read_text())['files']
    changed=[name for name,value in parents.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    stable=before==hashes() and identity==contract.code_identity()
    ok=result.wasSuccessful() and not result.skipped and not changed and stable
    report=dict(status=('PASS_LOCAL_SELECTED' if args.test else 'PASS_LOCAL_CPU') if ok else 'FAILED',
        variant=args.variant,package=package.name,schema=contract.SCHEMA,stage=contract.STAGE,
        tests=result.testsRun,skipped=len(result.skipped),selected_tests=args.test,
        seconds=round(time.monotonic()-started,3),
        failures=[dict(test=str(t),traceback=error) for t,error in result.failures+result.errors],
        source_stable_during_tests=stable,source_raw_sha256=hashes(),code_identity=contract.code_identity(),
        protected_files=len(parents),protected_changed=changed,python310_ast='PASS',bash_syntax='PASS',
        readme_bash_blocks=len(blocks),recipe=contract.RECIPE,historical_geometry_example=contract.geometry(272824),
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__),
        scope='Real tiny-width native32 LM and shared pure-loop47 when selected; published BF16 full-state load with tiny constructor/encoder/features fixtures; full tokenizer and real WAV/sealed S2 text, original recordings/no500/context8192, labels/causality/gradients/frozen tie; shared LR/WD/sampling and independent micro-mean objective; real two-process Gloo including empty-rank tail and complete trainer mid-epoch/epoch-boundary model/four-group Adam/RNG resume; raw staging and actual Bash with explicit conda/vc fixtures. Selected-test runs cover only the named cases.',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN')
    path=ROOT/'audit_reports'/('samsone356m_direct_s2_'+args.variant+'_validation.json')
    history=json.loads(path.read_text()) if path.exists() else {'validation_runs':[]}
    history['validation_runs'].append(report);history['latest']=report
    path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({key:report[key] for key in ('status','variant','tests','skipped','seconds','protected_changed','source_stable_during_tests')}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
