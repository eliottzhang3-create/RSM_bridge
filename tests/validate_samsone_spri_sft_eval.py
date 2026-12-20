"""Local offline SFT eval validation: no remote models, CUDA jobs or dependency installs."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir',type=Path,action='append',default=[])
    p.add_argument('--test',action='append',default=[])
    a=p.parse_args(); os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[:0]=[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    sys.path.extend(str(d.resolve()) for d in a.dependency_dir)
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module); sys.modules['code']=module
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*x,**kw)):
        import torchaudio
    import torch,transformers,soundfile
    torch.set_num_threads(1)
    from samsone_spri_sft_eval import arguments,registry
    files=[*registry.PACKAGE.glob('*.py'),registry.PACKAGE/'run.sh',ROOT/'code/RSmol/run_samsone_spri_sft_eval_3090.sh',
           ROOT/'tests/test_samsone_spri_sft_eval.py',Path(__file__)]
    def hashes(): return {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    before=hashes(); identity=arguments.source_identity(); start=time.monotonic()
    names=a.test or ['test_samsone_spri_sft_eval']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names))
    for file in files:
        if file.suffix=='.py': ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    parent=json.loads((registry.PACKAGE/'parent_sources.json').read_text())['protected_sha256']
    changed=[name for name,sha in parent.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=sha]
    stable=hashes()==before and arguments.source_identity()==identity
    passed=result.wasSuccessful() and not result.skipped and stable and not changed
    run=dict(status='PASS_LOCAL_CPU' if passed else 'FAILED',tests=result.testsRun,skipped=len(result.skipped),
        seconds=round(time.monotonic()-start,3),selected_tests=names,
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures],
        source_raw_sha256=hashes(),source_unchanged_during_run=stable,source_identity=identity,
        protected_files=len(parent),protected_changed=changed)
    path=ROOT/'audit_reports/samsone_spri_sft_eval_validation.json'
    evidence=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'validation_runs':[]}
    evidence['validation_runs'].append(run)
    evidence.update(latest=run,versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__,
        soundfile=soundfile.__version__,torchaudio=torchaudio.__version__),
        scope='Two real SFT producer payloads with tiny native30 models; original training loop50/native30 no-cache reference vs local KV; public HF greedy EOS100/34111 tokenizer/WAV; full10000 synthetic metadata reader/scorer/journal controls; no production checkpoint/audio/GPU. Native released constructor, audio encoder/features, full-catalog output generation and vc are explicit fixtures. Test-only torchaudio ABI adapter.',
        production=dict(checkpoints='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',remote_submission='NOT_RUN'))
    path.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in run.items() if k not in ('source_raw_sha256','failures')}),flush=True)
    return int(not passed)


if __name__=='__main__': raise SystemExit(main())
