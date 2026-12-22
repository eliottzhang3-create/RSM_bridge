"""Reproducible CPU acceptance + protected-source and delivery checks."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'code/RSmol/samsone_s2_adqa_upgrade'
sys.path[:0] = [str(ROOT/'code/RSmol'), str(ROOT/'tests')]
from mizar_s3_data_prepare.io_utils import digest, sha256_file, write_json
from samsone_s2_adqa_upgrade.prepare import load_adqa, source_identity
from samsone_s2_adqa_upgrade.schema import adapt_adqa, validate_adqa


def delivery_checks():
    protected = json.loads((PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
    for name, expected in protected['files'].items():
        if sha256_file(ROOT/name) != expected:
            raise ValueError(f'protected original source changed: {name}')
    listing = (PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    if len(listing) != len(set(listing)) or any(not (ROOT/name).is_file() for name in listing):
        raise ValueError('duplicate/missing synchronization paths')
    ignored = subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(listing)+'\n',
                             text=True,capture_output=True,cwd=ROOT)
    if ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError('synchronization paths ignored or Git check failed: '+ignored.stdout+ignored.stderr)
    python_files = [ROOT/name for name in listing if name.endswith('.py')]
    for path in python_files:
        ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    subprocess.run([bash,'-n',str(ROOT/'code/RSmol/prepare_samsone_s2_adqa_upgrade.sh')],check=True,cwd=ROOT)
    readme = (PACKAGE/'README.md').read_text(encoding='utf-8')
    blocks = re.findall(r'```bash\n(.*?)```',readme,re.S)
    for block in blocks:
        subprocess.run([bash,'-n'],input=block,text=True,check=True,cwd=ROOT)
    new_files = [*PACKAGE.glob('*.py'),PACKAGE/'README.md',ROOT/'code/RSmol/prepare_samsone_s2_adqa_upgrade.py',
                 ROOT/'code/RSmol/prepare_samsone_s2_adqa_upgrade.sh',ROOT/'tests/test_samsone_s2_adqa_upgrade.py',Path(__file__)]
    for path in new_files:
        data = path.read_bytes()
        if b'\r\n' in data or any(line.rstrip(b' \t') != line for line in data.splitlines()):
            raise ValueError(f'new source LF/whitespace check failed: {path}')
    diff = subprocess.run(['git','diff','--check','--',*[str(p.relative_to(ROOT)) for p in new_files]],
                          capture_output=True,text=True,cwd=ROOT)
    if diff.returncode:
        raise ValueError(diff.stdout+diff.stderr)
    return dict(protected_original_files=len(protected['files']), sync_paths=len(listing),
                python310_ast_files=len(python_files), bash_syntax='PASS',readme_bash_blocks=len(blocks),
                sync_missing=[],sync_ignored=[],new_source_whitespace='PASS',git_diff_check='PASS')


def real_metadata(path):
    if not path.exists():
        return dict(status='NOT_AVAILABLE',scope='optional local ADQA metadata only')
    rows, source = load_adqa(path)
    counts, duplicate_gold, empty = Counter(), 0, 0
    for i,row in enumerate(rows):
        gold,_ = validate_adqa(row)
        converted = adapt_adqa(row,i,path.parent,digest)
        if converted['choices'] != row['multi_choice'] or converted['original_metadata'] != row:
            raise ValueError('real ADQA original metadata changed during adaptation')
        counts[len(row['multi_choice'])] += 1
        duplicate_gold += len(gold)>1
        empty += not all(converted['option_valid_mask'])
    return dict(status='PASS_LOCAL_METADATA_ONLY',rows=len(rows),sha256=source['sha256'],
                original_slot_histogram=dict(counts),multiple_gold_rows=duplicate_gold,
                empty_slot_rows=empty,audio_opened=False,audio_stat_run=False,
                remote_source_equivalence='NOT_CHECKED',tokenization='NOT_RUN')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery-only',action='store_true')
    parser.add_argument('--local-adqa',type=Path,default=Path('C:/Xlance/assets/ADQA/eval.jsonl'))
    args = parser.parse_args()
    report_path = ROOT/'audit_reports/samsone_s2_adqa_upgrade_validation.json'
    before = source_identity()
    started = time.monotonic()
    previous = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else None
    report = dict(status='FAILED',source_identity=before,python=sys.version,
                  scope='Standard-library CPU synthetic parent producer/validator and full 3000/1000 replacement; optional real local metadata only',
                  remote_production_execution='NOT_RUN',audio_decoding='NOT_RUN_BY_DESIGN',gpu='NOT_RUN',
                  development_history=[
                    'Initial sandbox test could not access newly created Windows temp directory; no behavior tests ran.',
                    'First outside-sandbox suite exposed overly broad annotation-parent output protection; changed protection to exact metadata file and sealed audio directories.',
                    'Following complete outside-sandbox suite passed 21/21, 0 skipped, 115.449 seconds.',
                    'Sandbox Git Bash signal-pipe error; standalone wrapper syntax passed outside sandbox.'])
    try:
        if args.delivery_only:
            if not previous or previous.get('status') != 'PASS_LOCAL_CPU' or previous['source_identity'] != before:
                raise ValueError('delivery-only requires successful tests of identical current source')
            report.update({k:previous[k] for k in ('tests_run','skipped','test_seconds','real_local_adqa_metadata')})
        else:
            suite = unittest.defaultTestLoader.loadTestsFromName('test_samsone_s2_adqa_upgrade')
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            report.update(tests_run=result.testsRun,skipped=len(result.skipped),test_seconds=time.monotonic()-started,
                          errors=[dict(test=str(t),traceback=trace) for t,trace in result.errors+result.failures])
            if not result.wasSuccessful() or result.skipped:
                raise ValueError('CPU behavioral acceptance failed or skipped')
            report['real_local_adqa_metadata'] = real_metadata(args.local_adqa)
        report['delivery'] = delivery_checks()
        forbidden = {'numpy','torch','torchaudio','soundfile','transformers','tokenizers','pyarrow','openai','samsone'}
        report['forbidden_imports'] = sorted(x for x in forbidden if x in sys.modules)
        if report['forbidden_imports'] or source_identity() != before:
            raise ValueError('forbidden import or tested source changed')
        report['status'] = 'PASS_LOCAL_CPU'
    except Exception as exc:
        import traceback
        report.update(error=str(exc),traceback=traceback.format_exc())
    report['seconds'] = time.monotonic()-started
    if previous:
        report['previous_runs'] = previous.get('previous_runs',[])+[{k:v for k,v in previous.items() if k != 'previous_runs'}]
    write_json(report_path,report)
    print(json.dumps({k:report.get(k) for k in ('status','tests_run','skipped','seconds','error')},ensure_ascii=False))
    return int(report['status'] != 'PASS_LOCAL_CPU')


if __name__ == '__main__':
    raise SystemExit(main())
