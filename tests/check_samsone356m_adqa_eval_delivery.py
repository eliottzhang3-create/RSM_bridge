"""Verify stable CPU regression, real-corpus acceptance, preservation and sync."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'code/RSmol/samsone356m_adqa_eval'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation = ROOT/'audit_reports/samsone356m_adqa_eval_validation.json'
    real_path = ROOT/'audit_reports/samsone356m_adqa_real_corpus_validation.json'
    preservation_path = ROOT/'audit_reports/samsone356m_adqa_eval_fix_preservation.json'
    fix_note = ROOT/'audit_reports/samsone356m_adqa_eval_fix_note.md'
    evidence = json.loads(validation.read_text(encoding='utf-8'))
    latest = evidence['latest']
    if (latest['status'] != 'PASS_LOCAL_CPU' or latest['tests'] != 34 or latest['skipped']
            or latest['selected_tests'] != ['test_samsone356m_adqa_eval']
            or not latest.get('source_unchanged_during_run')):
        raise ValueError('requires stable complete34 CPU checks with no skips')
    real = json.loads(real_path.read_text(encoding='utf-8'))
    if (real['status'] != 'PASS_LOCAL_REAL_CORPUS_CPU'
            or not real['production_source_unchanged']
            or not real['original_audit_metadata_and_catalog_unchanged']
            or real['dataset_audit']['rows'] != 3000
            or len(real['pipeline']) != 3
            or any(x['rows'] != 3000 or x['rows_reused'] != 3000 for x in real['pipeline'].values())):
        raise ValueError('complete real3000 corpus acceptance missing')
    for name, expected in latest['source_lf_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
            raise ValueError('source changed after CPU validation: '+name)
    for name, expected in real['source_raw_sha256'].items():
        if sha(ROOT/name) != expected:
            raise ValueError('source changed after real-corpus validation: '+name)
    previous = json.loads((ROOT/'audit_reports/adqa_local_20261208/report.json').read_text(encoding='utf-8'))
    if (real['metadata_sha256'] != previous['metadata_sha256']
            or real['dataset_audit']['catalog_sha256'] != previous['audio_catalog']['catalog_sha256']
            or previous['audio_decode']['passed'] != 3000):
        raise ValueError('original real-corpus/audio audit binding differs')
    parents = json.loads((PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
    changed = [name for name, expected in parents.items() if sha(ROOT/name) != expected]
    if changed:
        raise ValueError('protected source changed: '+repr(changed))
    before = json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest() != before['sha256']:
        raise ValueError('old RM bytes changed')
    preservation = json.loads(preservation_path.read_text(encoding='utf-8'))
    old_rm = preservation['rm_before']
    if (preservation['status'] != 'PASS' or not preservation['all_parent_bytes_preserved']
            or hashlib.sha256((ROOT/'RM.md').read_bytes()[-old_rm['bytes']:]).hexdigest() != old_rm['sha256']):
        raise ValueError('this fix did not preserve the complete previous RM')
    pyfiles = [*PACKAGE.glob('*.py'), ROOT/'tests/test_samsone356m_adqa_eval.py',
               ROOT/'tests/validate_samsone356m_adqa_eval.py',
               ROOT/'tests/validate_samsone356m_adqa_real_corpus.py', Path(__file__)]
    for file in pyfiles:
        ast.parse(file.read_text(encoding='utf-8'), feature_version=(3,10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    scripts = [PACKAGE/'run.sh', ROOT/'code/RSmol/run_samsone356m_adqa_eval_3090.sh',
               ROOT/'code/RSmol/run_samsone356m_adqa_eval_4090.sh']
    for file in scripts:
        subprocess.run([bash, '-n', str(file)], check=True)
    readme = PACKAGE/'README.md'
    blocks = re.findall(r'```bash\n(.*?)```', readme.read_text(encoding='utf-8'), re.S)
    for block in blocks:
        subprocess.run([bash, '-n'], input=block, text=True, check=True)
    delivery = ROOT/'audit_reports/samsone356m_adqa_eval_delivery.json'
    sync = set(parents)
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    sync.update(p.relative_to(ROOT).as_posix() for p in
                [*pyfiles, *scripts, validation, real_path, preservation_path, fix_note, delivery, ROOT/'RM.md', PACKAGE/'sync_files.txt'])
    sync.update(p.relative_to(ROOT).as_posix() for p in
                (ROOT/'audit_reports/adqa_local_20261208').iterdir() if p.is_file())
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n', encoding='utf-8', newline='\n')
    files = [*pyfiles, *scripts, readme, PACKAGE/'parent_sources.json', PACKAGE/'rm_before.json', PACKAGE/'sync_files.txt']
    for file in files:
        if b'\r\n' in file.read_bytes() or any(line.rstrip() != line for line in file.read_text(encoding='utf-8').splitlines()):
            raise ValueError('LF/whitespace error: '+str(file))
    checks = dict(status='PASS', python310_ast_files=len(pyfiles), bash_scripts=len(scripts),
        readme_bash_blocks=len(blocks), protected_files=len(parents), old_rm_bytes=before['bytes'],
        sync_paths=len(sync), real_rows=3000, real_audio_catalog_matches_initial_audit=True)
    result = dict(status='CODE_READY_REAL_CORPUS_CPU_VALIDATED', checks=checks,
        acceptance={k:v for k,v in latest.items() if k != 'source_lf_sha256'},
        preservation=preservation,
        real_corpus_acceptance=dict(status=real['status'], metadata_sha256=real['metadata_sha256'],
            parser_probes=real['parser_probes'], pipeline=real['pipeline'], seconds=real['seconds']),
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        production=dict(dataset='LOCAL_REAL3000_AUDITED_NOT_REMOTE_ENVIRONMENT',
            checkpoints='REMOTE_ONLY_NOT_RUN', cuda='NOT_RUN', remote_submission='NOT_RUN'),
        constraints='Windows code -> GitHub -> Linux assets/execution. No automatic stage/commit/push/install/submission.')
    delivery.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    missing = [name for name in sync if not (ROOT/name).is_file()]
    ignored = subprocess.run(['git','check-ignore','--stdin'], input='\n'.join(sorted(sync))+'\n',
                             capture_output=True, text=True, cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored sync: {missing}; {ignored.stdout}')
    subprocess.run(['git','diff','--check','--','RM.md',*[str(p.relative_to(ROOT)) for p in files]], check=True, cwd=ROOT)
    print(json.dumps(checks), flush=True)


if __name__ == '__main__':
    main()
