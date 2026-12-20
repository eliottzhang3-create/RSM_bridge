"""Offline CPU/Gloo validation of the three existing launchers' direct-S2 flow."""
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
from build_samsone356m_mesh_direct_variants import VARIANTS

ROOT=Path(__file__).resolve().parents[1]
INDEX=ROOT/'code/RSmol/samsone356m_mesh_direct_s2_variants'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--variant',choices=VARIANTS,required=True);p.add_argument('--test',action='append',default=[])
    args=p.parse_args();v=VARIANTS[args.variant];os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(x.resolve()) for x in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
    import torch
    find=importlib.util.find_spec;glob=Path.glob
    def audio_glob(path,pattern,*a,**kw):
        if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):return iter(())
        return glob(path,pattern,*a,**kw)
    # Only exclude the existing incompatible Windows native extension in this
    # test launcher. Production IO and real pure-Torch resampling stay intact.
    with patch('importlib.util.find_spec',lambda n,*a,**k:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**k)),patch.object(Path,'glob',audio_glob):
        import torchaudio
    import transformers,soundfile
    torch.set_num_threads(1)
    c=__import__(v['package']+'.contract',fromlist=['contract']);package=c.PACKAGE
    name='test_samsone356m_mesh_direct_s2_'+args.variant;selected=args.test or [name]
    files=[ROOT/'tests'/n for n in (name+'.py',f'samsone356m_mesh_direct_s2_{args.variant}_cpu_worker.py','validate_samsone356m_mesh_direct_variants.py')]
    files += [ROOT/'tests'/(n.split('.')[0]+'.py') for n in selected]
    sources=sorted(set([*package.glob('*.py'),*files,package/'run.sh',c.ROOT/c.ENTRYPOINT]))
    def hashes():return {x.relative_to(ROOT).as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in sources}
    before=hashes();identity=c.code_identity();started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in selected))
    for x in sources:
        if x.suffix=='.py':ast.parse(x.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for x in (package/'run.sh',c.ROOT/c.ENTRYPOINT):subprocess.run([bash,'-n',str(x)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    parent=json.loads((INDEX/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in parent.items() if not (ROOT/n).is_file() or hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    baseline=json.loads((INDEX/'rm_before.json').read_text(encoding='utf-8'))
    preserved=hashlib.sha256((ROOT/'RM.md').read_bytes()[-baseline['bytes']:]).hexdigest()==baseline['sha256']
    gates=dict(tests=result.wasSuccessful(),zero_skips=not result.skipped,protected_unchanged=not changed,
               source_stable=before==hashes() and identity==c.code_identity(),rm_preserved=preserved)
    ok=all(gates.values())
    run=dict(status='PASS_LOCAL_CPU' if ok else 'FAILED',variant=args.variant,tests=result.testsRun,skipped=len(result.skipped),
        seconds=round(time.monotonic()-started,3),selected_tests=selected,
        failures=[dict(test=str(t),traceback=trace) for t,trace in result.errors+result.failures],gates=gates,
        code_identity=c.code_identity(),source_sha256=hashes(),protected_files=len(parent),protected_changed=changed,
        python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks))
    path=ROOT/f'audit_reports/samsone356m_mesh_direct_{args.variant}_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    report['validation_runs'].append(run)
    report.update(latest=run,recipe=c.RECIPE,geometry=c.geometry(272824),
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,torchaudio=torchaudio.__version__,soundfile=soundfile.__version__),
        scope='Tiny native32 and 47/62-call MeSH, real CPU/Gloo, published BF16 tensor fixture to FP32, exact fresh routers and source SHA races, sealed S2/WAV, full two-epoch trainer/resume and launcher interface fixtures.',
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:value for k,value in run.items() if k!='source_sha256'}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
