"""Check final code delivery, retained sources, Bash examples and real-input evidence."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_loop_adqa_mmar_analysis import config,source_compat


def main():
    package=config.PACKAGE
    evidence=ROOT/'audit_reports/samsone356m_loop_adqa_mmar_analysis_validation.json'
    tests=json.loads(evidence.read_text(encoding='utf-8'))['latest']
    assert tests['status']=='PASS_LOCAL_CPU' and tests['tests']>=17 and tests['skipped']==0,tests
    for name,digest in tests['source_raw_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,('source changed after validation',name)
    real=json.loads((ROOT/'audit_reports/samsone356m_loop_adqa_mmar_real_inputs.json').read_text(encoding='utf-8'))
    assert real['status']=='PASS_REAL_INPUTS_CPU' and real['source_sha256']==config.source_identity()
    before=json.loads((ROOT/'audit_reports/samsone356m_loop_adqa_mmar_before.json').read_text())
    for name,digest in before['protected_raw_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,('existing dependency changed',name)
    old=before['rm_before'];raw=(ROOT/'RM.md').read_bytes()
    assert len(raw)>=old['bytes'] and hashlib.sha256(raw[-old['bytes']:]).hexdigest()==old['sha256']
    python=[*package.glob('*.py'),*ROOT.glob('tests/*samsone356m_loop_adqa_mmar*.py'),ROOT/'tests/test_samsone356m_loop_native_reuse_fix.py']
    for file in python:ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe'
    scripts=[package/'run.sh',ROOT/'code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh']
    for file in scripts:
        result=subprocess.run([bash,'-n',str(file)],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    blocks=re.findall(r'```bash\n(.*?)```',(package/'README.md').read_text(encoding='utf-8'),re.S)
    for body in blocks:
        result=subprocess.run([bash,'-n'],input=body,capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    paths=(package/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert paths and len(paths)==len(set(paths))
    for name in paths:
        assert (ROOT/name).is_file(),('sync path missing',name)
        assert not Path(name).is_absolute() and '..' not in Path(name).parts
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(paths)+'\n',cwd=ROOT,capture_output=True,text=True)
    assert ignored.returncode==1 and not ignored.stdout,('ignored sync files',ignored.stdout,ignored.stderr)
    compatibility=source_compat.check({'loop':source_compat.LEGACY_SOURCE,'full':config.source_identity()})
    matrix=json.loads((ROOT/'audit_reports/samsone356m_loop_native_reuse_fix_runtime_matrix.json').read_text())
    assert matrix['status']=='PASS_OFFLINE_CROSS_PYTHON_SOURCE_COMPAT'
    assert all(r['source_sha256']==config.source_identity() for r in matrix['cases'])
    report=dict(status='CODE_READY_LOCAL_CPU_VALIDATED',validation={k:tests[k] for k in ('status','tests','skipped','seconds')},
        python310_files=len(python),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),sync_paths=len(paths),
        protected_existing_files=len(before['protected_raw_sha256']),previous_rm_bytes_preserved=old['bytes'],
        real_inputs=dict(status=real['status'],adqa_rows=real['adqa']['rows'],mmar_rows=real['mmar']['rows'],
            mmar_gold_available=real['mmar']['gold_available'],mmar_local_audio='not unpacked; path admission is remote'),
        source_sha256=config.source_identity(),scope='boundary states/gate and real-final-layer T0-T3 only; no per-layer lens',
        native_reuse_fix=dict(config_policy='JSON roundtrip; integer object keys become strings; all semantic fields retained',
            known_legacy_pairing=compatibility,cross_python_runtime_checks=matrix,failed_jobs_before_claim_output=True,
            retry_only=['adqa/full','mmar/loop','mmar/full'],running_loop_action='wait for old ADQA loop EXTRACTION_PASS before git pull'),
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        command='bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh all')
    path=ROOT/'audit_reports/samsone356m_loop_adqa_mmar_delivery.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
