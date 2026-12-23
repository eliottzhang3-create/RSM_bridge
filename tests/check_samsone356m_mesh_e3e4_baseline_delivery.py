"""Bind the baseline delivery to completed local validation and unchanged parents."""
import ast
import hashlib
import json
from pathlib import Path
import sys

from build_samsone356m_mesh_e3e4_baseline import ROOT, CODE, PACKAGE, DELIVERY, WRAPPER, NAME


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sys.path.insert(0, str(CODE))
    from samsone356m_mesh_l14_28x2_e3e4_baseline import contract
    evidence = ROOT / 'audit_reports/samsone356m_mesh_e3e4_baseline_validation.json'
    latest = json.loads(evidence.read_text(encoding='utf-8'))['latest']
    if latest['status'] != 'PASS_LOCAL_CPU' or latest['skipped'] or not latest['source_stable_during_tests']:
        raise ValueError('requires completed full local CPU validation without skips or source drift')
    if latest['code_identity'] != contract.code_identity():
        raise ValueError('validated production code has changed')
    if any(sha(ROOT / n) != h for n, h in latest['source_raw_sha256'].items()):
        raise ValueError('validated source/test file changed')
    protected = json.loads((DELIVERY / 'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed = [n for n, h in protected.items()
               if hashlib.sha256((ROOT / n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != h]
    if changed:
        raise ValueError('existing sources changed: ' + repr(changed))
    parent = CODE / 'samsone356m_mesh_l14_28x2_acoustic_loop2_lora4'
    identical = ['epoch_views.py', 'train.py', 'checkpoint.py', 'smoke.py', 'native_text.py',
                 'native_preprocessing.py', 'native_template.json', 'source_contract_495.json']
    if any((PACKAGE / n).read_bytes() != (parent / n).read_bytes() for n in identical):
        raise ValueError('expected unchanged common training/data/checkpoint implementation')
    assert contract.SCHEMA == 503 and contract.RECIPE['acoustic'] is False and contract.RECIPE['lora'] is False
    assert len(contract.PEAKS) == 7 and contract.TEXT_EPOCHS == (3, 4)
    assert contract.RECIPE['source_added_parameters'] == 0
    assert contract.DEFAULT_DATA.endswith('/data/Mizar/s2_samsone_paths_filtered_v2')
    assert not (PACKAGE / 'acoustic.py').exists() and not (PACKAGE / 'option_spans.py').exists()
    for p in PACKAGE.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'), feature_version=(3, 10))
    rm = (ROOT / 'RM.md').read_bytes()
    prior = json.loads((DELIVERY / 'rm_before.json').read_text(encoding='utf-8'))
    historical = rm[-prior['bytes']:]
    # A separate chat may append project history while this implementation is
    # in progress. Our own entry must still preserve the initial history suffix.
    if hashlib.sha256(historical).hexdigest() != prior['sha256']:
        raise ValueError('pre-existing RM history suffix changed')
    report = dict(status='PASS_DELIVERY', schema=contract.SCHEMA, route=contract.ROUTE,
                  code_identity=contract.code_identity(), tests=latest['tests'], skipped=latest['skipped'],
                  protected_files=len(protected), protected_changed=changed,
                  identical_parent_files=identical, validation_sha256=sha(evidence),
                  rm_history_preserved=True, remote_submission='NOT_PERFORMED',
                  production_checkpoint='NOT_READ', production_audio='NOT_READ', cuda_nccl='NOT_RUN')
    output = ROOT / 'audit_reports/samsone356m_mesh_e3e4_baseline_delivery.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    own = [p for p in PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    own += [p for p in DELIVERY.rglob('*') if p.is_file()]
    own += list((ROOT / 'tests').glob('*mesh_e3e4_baseline*.py'))
    own += [WRAPPER, evidence, output, ROOT / 'RM.md', DELIVERY / 'sync_files.txt']
    paths = sorted({p.relative_to(ROOT).as_posix() for p in own})
    (DELIVERY / 'sync_files.txt').write_text('\n'.join(paths) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(status=report['status'], tests=report['tests'],
                          protected_files=len(protected), sync_paths=len(paths))))


if __name__ == '__main__':
    main()
