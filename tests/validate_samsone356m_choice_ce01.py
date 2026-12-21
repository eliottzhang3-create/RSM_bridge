"""Offline CPU/Gloo validation; no production weights, audio inventory or submissions."""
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
from build_samsone356m_choice_ce01 import VARIANTS

ROOT=Path(__file__).resolve().parents[1];INDEX=ROOT/'code/RSmol/samsone356m_choice_ce01'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=VARIANTS,required=True)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[]);p.add_argument('--test',action='append',default=[])
    args=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(x.resolve()) for x in args.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    stdlib_code=importlib.util.module_from_spec(spec);spec.loader.exec_module(stdlib_code);sys.modules['code']=stdlib_code
    find=importlib.util.find_spec;glob=Path.glob
    def audio_glob(path,pattern,*a,**kw):
        if path.name=='lib' and path.parent.name=='torchaudio' and pattern.startswith('_torchaudio'):return iter(())
        return glob(path,pattern,*a,**kw)
    # Existing incompatible Windows extension is excluded only in test
    # launchers; SoundFile and pure-Torch resampling/production IO unchanged.
    with patch('importlib.util.find_spec',lambda n,*a,**kw:None if n=='torchaudio.lib._torchaudio' else find(n,*a,**kw)),patch.object(Path,'glob',audio_glob):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    v=VARIANTS[args.variant];c=__import__(v['package']+'.contract',fromlist=['contract'])
    selected=args.test or ['test_samsone356m_choice_ce01.'+('BaselineTests' if args.variant=='baseline' else 'MeshTests')]
    sources=sorted(set([*c.PACKAGE.glob('*.py'),c.PACKAGE/'run.sh',c.ROOT/('run_'+v['package']+'_3090.sh'),
        *[ROOT/'tests'/n for n in ('test_samsone356m_choice_ce01.py','samsone356m_choice_ce01_fixture.py','samsone356m_choice_ce01_cpu_worker.py','validate_samsone356m_choice_ce01.py')],
        *[ROOT/'tests'/(name.split('.')[0]+'.py') for name in selected]]))
    def hashes():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    before=hashes();identity=c.code_identity();started=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in selected))
    for path in sources:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (c.PACKAGE/'run.sh',c.ROOT/('run_'+v['package']+'_3090.sh')):subprocess.run([bash,'-n',str(path)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(c.PACKAGE/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    parent=json.loads((INDEX/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[name for name,sha in parent.items() if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    old=json.loads((INDEX/'rm_before.json').read_text(encoding='utf-8'))
    preserved=hashlib.sha256((ROOT/'RM.md').read_bytes()[-old['bytes']:]).hexdigest()==old['sha256']
    gates=dict(tests=result.wasSuccessful(),zero_skips=not result.skipped,source_stable=before==hashes() and identity==c.code_identity(),protected_unchanged=not changed,rm_preserved=preserved)
    ok=all(gates.values())
    run=dict(status='PASS_LOCAL_CPU' if ok else 'FAILED',variant=args.variant,tests=result.testsRun,skipped=len(result.skipped),seconds=round(time.monotonic()-started,3),selected_tests=selected,
        failures=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures],gates=gates,code_identity=c.code_identity(),source_sha256=hashes(),
        protected_files=len(parent),protected_changed=changed,python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks))
    path=ROOT/f'audit_reports/samsone356m_choice_ce01_{args.variant}_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    report['validation_runs'].append(run)
    report.update(latest=run,recipe=c.RECIPE,geometry=c.geometry(272824),versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,soundfile=soundfile.__version__),
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN',
        scope='Independent gen/choice values and gradients, alpha0/native equivalence, first target previous logits/explicit gold, BF16 published tiny state, real sealed S2/WAV, CPU/Gloo unequal targets and empty ranks, two epochs/tail/full model-Adam-RNG restore. Tiny encoder/features and conda/vc are explicit fixtures.')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k!='source_sha256'}),flush=True)
    return int(not ok)


if __name__=='__main__':raise SystemExit(main())
