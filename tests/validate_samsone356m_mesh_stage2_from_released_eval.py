"""Offline CPU evidence, source protection and deployable-entry checks; no installs."""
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

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir', type=Path, action='append', default=[])
    p.add_argument('--dll-dir', type=Path, action='append', default=[])
    p.add_argument('--test', action='append', default=[])
    a = p.parse_args()
    dll_handles = [os.add_dll_directory(str(d.resolve())) for d in a.dll_dir] if os.name == 'nt' else []
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path[:0] = [str(d.resolve()) for d in a.dependency_dir]+[str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    spec = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); sys.modules['code'] = module
    import torch
    find = importlib.util.find_spec
    glob = Path.glob
    # Existing local audio extension is unavailable; exercise real pure-Torch
    # resampling kernels, without loading its unrelated native IO extension.
    def audio_glob(path, pattern, *x, **kw):
        if path.name == 'lib' and path.parent.name == 'torchaudio' and pattern.startswith('_torchaudio'):
            return iter(())
        return glob(path, pattern, *x, **kw)
    with patch('importlib.util.find_spec', lambda n, *x, **kw: None if n == 'torchaudio.lib._torchaudio' else find(n, *x, **kw)), \
         patch.object(Path, 'glob', audio_glob):
        import torchaudio
    import transformers, soundfile, pyarrow
    torch.set_num_threads(1)
    from samsone356m_mesh_stage2_from_released_eval import arguments, registry
    package = registry.PACKAGE
    sources = [*package.glob('*.py'), package/'run.sh', ROOT/'code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh',
               ROOT/'tests/test_samsone356m_mesh_stage2_from_released_eval.py', Path(__file__)]
    def hashes():
        return {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    before = hashes(); identity = arguments.source_identity(); started = time.monotonic()
    selected = a.test or ['test_samsone356m_mesh_stage2_from_released_eval']
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in selected))
    for file in sources:
        if file.suffix == '.py': ast.parse(file.read_text(encoding='utf-8'), feature_version=(3, 10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    scripts = [package/'run.sh', ROOT/'code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh']
    for file in scripts: subprocess.run([bash, '-n', str(file)], check=True)
    blocks = re.findall(r'```bash\n(.*?)```', (package/'README.md').read_text(encoding='utf-8'), re.S)
    for block in blocks: subprocess.run([bash, '-n'], input=block, text=True, check=True)
    protected = arguments.verify_parents()
    rm_before = json.loads((package/'rm_before.json').read_text(encoding='utf-8'))
    rm_preserved = hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm_before['bytes']:]).hexdigest() == rm_before['sha256']
    sync = (package/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    missing = [n for n in sync if not (ROOT/n).is_file()]
    ignored = subprocess.run(['git', 'check-ignore', '--stdin'], input='\n'.join(sync)+'\n', text=True, capture_output=True, cwd=ROOT)
    stable = before == hashes() and identity == arguments.source_identity()
    gates = dict(tests=result.wasSuccessful(), zero_skips=not result.skipped, sync_complete=not missing,
                 git_ignore=ignored.returncode == 1, stable=stable, rm_preserved=rm_preserved)
    success = all(gates.values())
    run = dict(status='PASS_LOCAL_CPU' if success else 'FAILED', tests=result.testsRun, skipped=len(result.skipped),
        seconds=round(time.monotonic()-started, 3), failures=[dict(test=str(t), traceback=v) for t, v in result.errors+result.failures],
        selected_tests=selected, source_stable_during_tests=stable, source_identity=identity, source_raw_sha256=hashes(),
        protected_sources=protected, missing_sync_files=missing, ignored_sync_files=ignored.stdout,
        gate_results=gates, git_ignore_returncode=ignored.returncode, git_ignore_stderr=ignored.stderr,
        rm_original_bytes_preserved=rm_preserved, python310_ast='PASS', bash_syntax='PASS', readme_bash_blocks=len(blocks), sync_paths=len(sync))
    path = ROOT/'audit_reports/samsone356m_mesh_stage2_from_released_eval_validation.json'
    evidence = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(validation_runs=[])
    evidence['validation_runs'].append(run)
    evidence.update(latest=run, versions=dict(python=sys.version, torch=str(torch.__version__), transformers=transformers.__version__,
        torchaudio=torchaudio.__version__, soundfile=soundfile.__version__, pyarrow=pyarrow.__version__),
        scope='Actual direct-from-published S2 schema457 checkpoint producer with small native32/MeSH47 model after real FP32 update and explicitly synthetic final4264 completion metadata; producer validator passes before model-only restore. Published initialization field semantics, exact S1 learning-rate recipe metadata, and schema454/456/457 mutual rejection. Generation functions and protocols match previous evaluators; independent five-slot/no-cache equations, native generation with real WAV and fixture encoder/features, complete BPE/meta960:15:5; complete5000 three-run data/scoring/journal/resume/summary fixtures with original cached official scorers and ADQA v3. CPU admission and vc interfaces use explicit fixtures.',
        local_audio_extension='native_torchaudio_extension_excluded_due_ABI; real pure_Torch_resample_and_SoundFile_used',
        production=dict(checkpoints='REMOTE_ONLY_NOT_RUN', datasets='REMOTE_ONLY_NOT_RUN', cuda='NOT_RUN', vc_submission='NOT_RUN'))
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in run.items() if k != 'source_raw_sha256'}), flush=True)
    return int(not success)


if __name__ == '__main__':
    raise SystemExit(main())
