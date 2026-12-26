"""Run offline CPU checks; retain selected and complete-run evidence separately."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest
from validate_samsone356m_mesh_core_range import bootstrap

ROOT = Path(__file__).resolve().parents[1]
NAME = 'samsone356m_v2a_l5_t3_eval'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir', type=Path, action='append', default=[])
    p.add_argument('--test', action='append', default=[])
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    bootstrap(a.dependency_dir)
    import torch, transformers, soundfile, pyarrow
    from samsone356m_v2a_l5_t3_eval import arguments, registry
    package = registry.PACKAGE
    files = [*package.glob('*.py'), *package.glob('*.json'), package/'README.md', package/'run.sh',
        ROOT/'code/RSmol'/f'run_{NAME}_3090.sh', *ROOT.glob(f'tests/*{NAME}*.py')]
    def hashes():
        return {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    before = hashes(); source = arguments.source_identity(); start = time.monotonic()
    names = a.test or ['test_'+NAME]
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    for f in files:
        if f.suffix == '.py': ast.parse(f.read_text(encoding='utf-8'), feature_version=(3, 10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    for f in (package/'run.sh', ROOT/'code/RSmol'/f'run_{NAME}_3090.sh'):
        subprocess.run([bash, '-n', str(f)], check=True)
    for block in re.findall(r'```bash\n(.*?)```', (package/'README.md').read_text(encoding='utf-8'), re.S):
        subprocess.run([bash, '-n'], input=block, text=True, check=True)
    protected = arguments.verify_parents()
    stable = before == hashes() and source == arguments.source_identity()
    success = result.wasSuccessful() and not result.skipped and stable
    record = dict(status=('PASS_LOCAL_SELECTED' if a.test else 'PASS_LOCAL_CPU') if success else 'FAILED',
        tests=result.testsRun, skipped=len(result.skipped), seconds=round(time.monotonic()-start, 3), selected_tests=names,
        failures=[dict(test=str(t), traceback=v) for t, v in result.errors+result.failures],
        source_stable_during_tests=stable, source_identity=source, source_raw_sha256=hashes(), protected_sources=protected,
        python310_ast='PASS', bash_syntax='PASS', local_cuda_available=torch.cuda.is_available())
    path = ROOT/f'audit_reports/{NAME}_validation.json'
    evidence = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    evidence['validation_runs'].append(record)
    evidence.update(status=record['status'], latest=record,
        versions=dict(python=sys.version, torch=str(torch.__version__), transformers=transformers.__version__, soundfile=soundfile.__version__, pyarrow=pyarrow.__version__),
        scope='Tiny native32 producers with explicit synthetic214/4264 metadata; exact own214 receipt or original504 lineage; independent56/47 MeSH + dense V2-A + effective-W LoRA; native WAV/BPE; full19184 eight-task result fixtures; mock vc only.',
        production=dict(checkpoints='REMOTE_ONLY_NOT_READ', full_audio='REMOTE_ONLY_NOT_READ', cuda='NOT_RUN', vc='NOT_SUBMITTED'),
        local_audio_extension='Optional incompatible TorchAudio native extension excluded by test bootstrap; SoundFile and pure-Torch sinc kernels used.')
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in record.items() if k != 'source_raw_sha256'}), flush=True)
    return int(not success)


if __name__ == '__main__': raise SystemExit(main())
