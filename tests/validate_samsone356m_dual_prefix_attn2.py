"""Offline CPU acceptance; explicit small-model/GPU-interface fixtures only."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import time
import unittest
import re
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def prepare_isolation():
    """One-time capture before RM changes; never refresh preservation on rerun."""
    package = ROOT/'code/RSmol/samsone356m_s2_l18_28x2_attn2_dual_prefix'
    source = package.parent/'samsone356m_s2_l18_28x3_delta_reentry_sigmoid0'
    old = json.loads((package/'parent_sources.json').read_text())
    if old.get('source_route') == source.name:
        raise ValueError('isolation was already captured; refusing to reset protected hashes')
    paths = set((source/'sync_files.txt').read_text().splitlines()) - {'RM.md'}
    paths |= set(json.loads((source/'parent_sources.json').read_text())['sources_lf_sha256'])
    secondary = package.parent/'samsone356m_s2_layer_attn2_suffix_kv_gate_m2'
    paths |= set((secondary/'sync_files.txt').read_text().splitlines())
    paths |= set(json.loads((secondary/'parent_sources.json').read_text())['sources_lf_sha256'])
    paths.discard('RM.md')
    protected = {n: hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(paths)}
    (package/'parent_sources.json').write_text(json.dumps(dict(source_route=source.name,
        secondary_source=secondary.name, sources_lf_sha256=protected), indent=2)+'\n', encoding='utf-8')
    raw = (ROOT/'RM.md').read_bytes()
    (package/'rm_before.json').write_text(json.dumps(dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()),
        indent=2)+'\n', encoding='utf-8')
    sync = paths | {'RM.md', 'audit_reports/samsone356m_dual_prefix_attn2_validation.json',
        'audit_reports/samsone356m_dual_prefix_attn2_delivery.json',
        'code/RSmol/run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh'}
    sync |= {p.relative_to(ROOT).as_posix() for p in package.rglob('*') if p.is_file()}
    sync |= {f'tests/{n}' for n in ('test_samsone356m_dual_prefix_attn2.py','validate_samsone356m_dual_prefix_attn2.py',
        'samsone356m_dual_prefix_attn2_fixture.py','samsone356m_dual_prefix_attn2_cpu_worker.py')}
    (package/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(protected=len(protected), sync=len(sync), original_rm_bytes=len(raw))))


def delivery_checks():
    sys.path.insert(0, str(ROOT/'code/RSmol'))
    from samsone356m_s2_l18_28x2_attn2_dual_prefix import contract
    package = contract.PACKAGE
    report_path = ROOT/'audit_reports/samsone356m_dual_prefix_attn2_validation.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    runs = [*report.get('previous_runs', []), {k: v for k, v in report.items() if k != 'previous_runs'}]
    cpu_runs = [r for r in runs if r['latest']['status'] == 'PASS_LOCAL_CPU'
                and r['tested_code_identity'] == contract.code_identity()]
    complete = [r for r in cpu_runs if r['latest']['tests'] == 28 and r['latest']['selected_tests'] == ['test_samsone356m_dual_prefix_attn2']]
    if not complete:
        raise ValueError('this delivery requires a complete successful 28-check CPU run')
    cpu_runs = complete[-1:]
    if len(cpu_runs[0].get('resume_comparisons', [])) != 2 or not all(
            x.get('rank_rng_equal') for x in cpu_runs[0]['resume_comparisons']):
        raise ValueError('both resume positions require explicit per-rank RNG equality')
    report['acceptance'] = dict(status='PASS_LOCAL_CPU', tests_unique=28, skipped=0,
        execution='complete disjoint core2/attention2 dual-prefix suite with identical runtime code identity',
        runs=[r['latest'] for r in cpu_runs],
        resume_comparisons=[x for r in cpu_runs for x in r.get('resume_comparisons', [])])
    files = [*package.glob('*.py'), ROOT/'tests/test_samsone356m_dual_prefix_attn2.py',
             ROOT/'tests/samsone356m_dual_prefix_attn2_fixture.py', ROOT/'tests/samsone356m_dual_prefix_attn2_cpu_worker.py', Path(__file__)]
    for path in files:
        ast.parse(path.read_text(encoding='utf-8'), feature_version=(3, 10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    scripts = [package/'run.sh', contract.ROOT/'run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh']
    for path in scripts:
        subprocess.run([bash, '-n', str(path)], check=True)
    blocks = re.findall(r'```bash\n(.*?)```', (package/'README.md').read_text(encoding='utf-8'), re.S)
    for block in blocks:
        subprocess.run([bash, '-n'], input=block, text=True, check=True)
    parents = json.loads((package/'parent_sources.json').read_text())
    changed = [n for n, sha in parents['sources_lf_sha256'].items()
               if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != sha]
    if changed:
        raise ValueError('protected files changed: '+repr(changed))
    source = package.parent/parents['source_route']
    copied = ['initialization.py', 'preflight.py', 'native_text.py',
              'native_preprocessing.py', 'native_sources.json', 'native_template.json', 'upstream_assets.json',
              'assets/smollm2-360m/config.json', 'assets/smollm2-360m/tokenizer.json',
              'assets/smollm2-360m/tokenizer_config.json']
    for name in copied:
        if (source/name).read_bytes().replace(b'\r\n', b'\n') != (package/name).read_bytes().replace(b'\r\n', b'\n'):
            raise ValueError('reused source changed beyond isolation scope: '+name)
    def trainer_ast(path):
        content = path.read_text(encoding='utf-8').replace('dual_prefix_diagnostics_rank0_last_micro',
                                                       'loop_diagnostics_rank0_last_micro')
        tree = ast.parse(content)
        if isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant):
            tree.body.pop(0)
        return ast.dump(tree, include_attributes=False)
    if trainer_ast(source/'train.py') != trainer_ast(package/'train.py'):
        raise ValueError('shared trainer changed beyond isolated diagnostics label/docstring')
    for name in ('run.sh', 'staging.py'):
        content = (package/name).read_text(encoding='utf-8').replace(package.name,source.name).replace(
            'samsone_s2_dual_prefix_attn2_356m_', 'samsone_s2_deltareentry_356m_l18_28x3_')
        if content != (source/name).read_text(encoding='utf-8'):
            raise ValueError('runtime/staging changed beyond route/prefix: '+name)
    before = json.loads((package/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest() != before['sha256']:
        raise ValueError('original RM suffix changed')
    sync = (package/'sync_files.txt').read_text().splitlines()
    missing = [p for p in sync if not (ROOT/p).is_file()]
    ignored = subprocess.run(['git', 'check-ignore', '--stdin'], input='\n'.join(sync)+'\n',
        capture_output=True, text=True, cwd=ROOT)
    if missing or ignored.returncode not in (0, 1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored sync files: {missing}; {ignored.stdout}')
    whitespace = [str(p) for p in [*files, *scripts, package/'README.md', package/'sync_files.txt']
                  if b'\r\n' in p.read_bytes() or any(x.rstrip() != x for x in p.read_text(encoding='utf-8').splitlines())]
    if whitespace:
        raise ValueError('LF/whitespace error: '+repr(whitespace))
    subprocess.run(['git', 'diff', '--check', '--', str(package), str(scripts[-1]), 'RM.md',
                    *[str(p) for p in files if p.is_relative_to(ROOT/'tests')]], cwd=ROOT, check=True)
    preview = subprocess.run([bash, str(scripts[-1]), '--check-args'], capture_output=True, text=True, check=True).stdout
    for value in ('dual_prefix_outer_T2_inner_T2', 'attention56', 'ffn43', 'predictor_space_included',
                  'trainable_expected=14563200', 'epochs2 GBS64 micro2 GA4',
                  'projector_lr=cosine_2e-5_to_2e-6', 'other_lr=warmup_1e-6_to_1e-4_then_cosine_1e-5'):
        if value not in preview:
            raise ValueError('missing dual-prefix CLI preview field: '+value)
    report['delivery'] = dict(status='PASS', python310_ast=len(files), bash_scripts=2, readme_bash_blocks=len(blocks),
        sync_paths=len(sync), protected_lf_sources=len(parents['sources_lf_sha256']), original_rm_suffix='PASS',
        missing=[], ignored=[], lf_whitespace='PASS', diff_check='PASS', preview=preview, unchanged_copied_lf=copied,
        trainer_ast='same except diagnostic key/docstring', runtime_staging='same except route/prefix',
        secondary_source='samsone356m_s2_layer_attn2_suffix_kv_gate_m2', rank_rng='both resume positions PASS')
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    output = ROOT/'audit_reports/samsone356m_dual_prefix_attn2_delivery.json'
    new_files = [p for p in sync if p.startswith(package.relative_to(ROOT).as_posix()+'/') or
        p.startswith('tests/') and 'dual_prefix_attn2' in p or p == scripts[-1].relative_to(ROOT).as_posix()]
    delivery = dict(status='CODE_READY_CPU_VALIDATED', route=contract.ROUTE, recipe=contract.RECIPE,
        source_route=parents['source_route'], preservation=report['preservation'], acceptance=report['acceptance'],
        checks=report['delivery'], runtime_code_identity=contract.code_identity(),
        files_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in new_files},
        original_rm=before, production=dict(checkpoint='REMOTE_ONLY_NOT_RUN', cuda='NOT_RUN',
        nccl='NOT_RUN', gpu_memory_throughput_convergence='NOT_RUN', remote_submission='NOT_RUN'),
        constraints='Local Windows code -> GitHub -> remote Linux assets/execution; no automatic stage/commit/push/install/submission.')
    output.write_text(json.dumps(delivery, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(acceptance=report['acceptance']['status'], tests_unique=28, checks=report['delivery'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dependency-dir', type=Path, action='append', default=[])
    p.add_argument('--test', action='append', default=[])
    p.add_argument('--delivery-only', action='store_true')
    p.add_argument('--prepare-isolation', action='store_true')
    args = p.parse_args()
    if args.prepare_isolation:
        prepare_isolation()
        return 0
    if args.delivery_only:
        delivery_checks()
        return 0
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path[:0] = [str(x.resolve()) for x in args.dependency_dir] + [str(ROOT/'tests'), str(ROOT/'code/RSmol')]
    spec = importlib.util.spec_from_file_location('code', Path(sysconfig.get_path('stdlib'))/'code.py')
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); sys.modules['code'] = mod
    original = importlib.util.find_spec
    with patch('importlib.util.find_spec', lambda name, *a, **kw: None if name == 'torchaudio.lib._torchaudio' else original(name, *a, **kw)):
        import torchaudio  # Existing local ABI adaptation, test-only.
    import torch, transformers, soundfile
    started = time.monotonic()
    names = args.test or ['test_samsone356m_dual_prefix_attn2']
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    from samsone356m_s2_l18_28x2_attn2_dual_prefix import contract
    import test_samsone356m_dual_prefix_attn2 as tests
    files = [*contract.PACKAGE.glob('*.py'), ROOT/'tests/test_samsone356m_dual_prefix_attn2.py',
             ROOT/'tests/samsone356m_dual_prefix_attn2_fixture.py', ROOT/'tests/samsone356m_dual_prefix_attn2_cpu_worker.py', Path(__file__)]
    for file in files:
        ast.parse(file.read_text(encoding='utf-8'), feature_version=(3, 10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    for file in (contract.PACKAGE/'run.sh', contract.ROOT/'run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh'):
        subprocess.run([bash, '-n', str(file)], check=True)
    parents = json.loads((contract.PACKAGE/'parent_sources.json').read_text())
    changed = [n for n, sha in parents['sources_lf_sha256'].items()
               if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != sha]
    if changed:
        raise ValueError('protected source changed: '+repr(changed))
    before = json.loads((contract.PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest() != before['sha256']:
        raise ValueError('original RM suffix changed')
    report = dict(latest=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',
        tests=result.testsRun, skipped=len(result.skipped), seconds=time.monotonic()-started, selected_tests=names,
        failures=[dict(test=str(t), traceback=v) for t, v in result.errors+result.failures]),
        versions=dict(python=sys.version, torch=str(torch.__version__), transformers=transformers.__version__,
            torchaudio=torchaudio.__version__, soundfile=soundfile.__version__),
        recipe=contract.RECIPE, tested_code_identity=contract.code_identity(),
        preservation=dict(files=len(parents['sources_lf_sha256']), changed=changed, original_rm_suffix='PASS'),
        resume_comparisons=tests.LAST_RESUME_COMPARISONS,
        scope='Real small native32 Llama/Whisper4, complete original BPE and WAV frontend; synthetic mel/S2 and GPU/vc/conda fixtures. Independent explicit QKV/RoPE/causal attention/delta/seven-projection LoRA formulas and all gradients; primary/state/RNG parity with original delta source; disjoint L8-17/L29-31 inner paths and L18-28 outer2, 56 attention/43 FFN, own-layer primary prefix KV, post-colon predictor, attached/read-only cache, wrong-layer/detached negative controls, original positions; real960 15:5 GQA/separate core and upper banks/reentry/projector backward, meta production inventory and two-rank production trainer full-state/RNG resume. No remote production weights/CUDA/NCCL/3090.',
        production_checkpoint='REMOTE_ONLY_NOT_RUN', cuda='NOT_RUN', remote_submission='NOT_RUN')
    path = ROOT/'audit_reports/samsone356m_dual_prefix_attn2_validation.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        report['previous_runs'] = old.get('previous_runs', []) + [{k: v for k, v in old.items() if k != 'previous_runs'}]
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report['latest']), flush=True)
    return int(report['latest']['status'] != 'PASS_LOCAL_CPU')


if __name__ == '__main__':
    raise SystemExit(main())
