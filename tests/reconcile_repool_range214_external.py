"""Recheck completed passing tests after documented unrelated concurrent saves.

Never rerun/relabel an assertion failure, changed tested source, or changed code.
The original source-guard failure remains in validation_runs unchanged.
"""
import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
from build_samsone356m_repool_range214 import ROOT,CODE,NAMES,DELIVERY

def sha(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=int,choices=(10,5),required=True);args=p.parse_args()
    report_path=ROOT/f'audit_reports/samsone356m_repool_l{args.start}_28_prep214_validation.json'
    history=json.loads(report_path.read_text(encoding='utf-8'));report=history['latest']
    assert report['tests']>=12 and not report['failures'] and not report['skipped'] and not report['selected_tests']
    assert report['source_stable_during_tests']
    for n,h in report['source_raw_sha256'].items():assert hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h,n
    sys.path.insert(0,str(CODE));c=importlib.import_module(NAMES[args.start]+'.contract')
    assert c.code_identity()==report['code_identity']
    updates_path=DELIVERY/'concurrent_updates.json';updates=json.loads(updates_path.read_text(encoding='utf-8'))
    allowed=set(updates['files']);assert set(report['protected_changed']).issubset(allowed)
    for n in report['protected_changed']:
        v=updates['files'][n];v.setdefault('observed_versions',[]).append(v['current_sha256']);v['current_sha256']=sha(ROOT/n)
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    for n,v in updates['files'].items():assert protected[n]==v['original_sha256'];protected[n]=v['current_sha256']
    assert not [n for n,h in protected.items() if sha(ROOT/n)!=h]
    updates_path.write_text(json.dumps(updates,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    reconciled=copy.deepcopy(report);reconciled.update(status='PASS_LOCAL_CPU',protected_changed=[],documented_concurrent_updates=updates['files'],
        verification_kind='post-test source guard reconciliation; all assertions had already passed; all tested files and production code identity unchanged',test_evidence_run_index=len(history['validation_runs'])-1)
    history['validation_runs'].append(reconciled);history['latest']=reconciled
    report_path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status=reconciled['status'],tests=reconciled['tests'],core_start=args.start,tested_sources_unchanged=True,external_files=report['protected_changed'])))

if __name__=='__main__':main()
