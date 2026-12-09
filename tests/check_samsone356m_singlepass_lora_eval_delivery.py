"""Finalize isolated delivery only after stable full and real-corpus validation."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'code/RSmol/samsone356m_singlepass_lora_eval'


def main():
    validation=ROOT/'audit_reports/samsone356m_singlepass_lora_eval_validation.json'
    real_path=ROOT/'audit_reports/samsone356m_singlepass_lora_eval_real_adqa.json'
    prompts_path=ROOT/'audit_reports/samsone356m_singlepass_lora_eval_local_prompts.json'
    mount_fix_path=ROOT/'audit_reports/samsone356m_singlepass_lora_eval_mount_fix_before.json'
    latest=json.loads(validation.read_text(encoding='utf-8'))['latest']
    if (latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=19 or latest['skipped']
            or latest['selected_tests']!=['test_samsone356m_singlepass_lora_eval']
            or not latest['source_unchanged_during_run']):
        raise ValueError('requires complete stable19 CPU checks, zero skips')
    real=json.loads(real_path.read_text(encoding='utf-8'))
    prompts=json.loads(prompts_path.read_text(encoding='utf-8'))
    if (real['status']!='PASS_LOCAL_REAL_ADQA_CPU' or real['rows']!=3000
            or not real['source_unchanged_during_run']
            or not real['original_metadata_audio_catalog_and_prompt_tokens_unchanged']
            or prompts['status']!='PASS_LOCAL_OFFICIAL_METADATA_PROMPTS'):
        raise ValueError('real metadata/corpus evidence missing')
    for evidence in (latest,real):
        for name,sha in evidence['source_raw_sha256'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
                raise ValueError('source changed after stable validation: '+name)
    parents=json.loads((PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
    for name,sha in parents.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('protected prior source changed: '+name)
    rm=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm['bytes']:]).hexdigest()!=rm['sha256']:
        raise ValueError('previous RM bytes changed')
    mount_fix=json.loads(mount_fix_path.read_text(encoding='utf-8'))
    allowed={'code/RSmol/samsone356m_singlepass_lora_eval/data.py',
             'code/RSmol/samsone356m_singlepass_lora_eval/benchmark.py'}
    changed=[name for name,sha in mount_fix['before_sources'].items()
             if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha]
    if set(changed)-allowed:
        raise ValueError('mount fix changed unrelated production code: '+repr(changed))
    prior=mount_fix['rm_before']
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-prior['bytes']:]).hexdigest()!=prior['sha256']:
        raise ValueError('mount fix did not preserve complete prior RM')
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_singlepass_lora_eval.py',
        ROOT/'tests/validate_samsone356m_singlepass_lora_eval.py',
        ROOT/'tests/validate_samsone356m_singlepass_lora_eval_real_adqa.py',
        ROOT/'tests/audit_samsone356m_singlepass_lora_eval_local_prompts.py',Path(__file__)]
    for file in pyfiles:ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    scripts=[PACKAGE/'run.sh',ROOT/'code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in scripts:subprocess.run([bash,'-n',str(file)],check=True)
    readme=PACKAGE/'README.md'
    blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    sync=set(parents)
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    report_path=ROOT/'audit_reports/samsone356m_singlepass_lora_eval_delivery.json'
    sync.update(p.relative_to(ROOT).as_posix() for p in [*pyfiles,*scripts,validation,real_path,prompts_path,
        report_path,mount_fix_path,ROOT/'RM.md',PACKAGE/'sync_files.txt'])
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n',encoding='utf-8',newline='\n')
    files=[*pyfiles,*scripts,*PACKAGE.glob('*.json'),readme,PACKAGE/'sync_files.txt']
    for file in files:
        raw=file.read_bytes()
        if b'\r\n' in raw or any(line.rstrip()!=line for line in file.read_text(encoding='utf-8').splitlines()):
            raise ValueError('LF/whitespace error: '+str(file))
    missing=[name for name in sync if ROOT/name != report_path and not (ROOT/name).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sorted(sync))+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored synchronization paths: {missing}; {ignored.stdout}')
    checks=dict(status='PASS',python310_ast=len(pyfiles),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),
        protected_existing_files=len(parents),sync_paths=len(sync),previous_rm_bytes_preserved=rm['bytes'],
        old_eval_registries_unchanged=True,adqa_v3_unchanged=True)
    checks.update(mount_fix_production_files=changed,model_runtime_and_resource_code_unchanged=True)
    report=dict(status='CODE_READY_CPU_AND_REAL_METADATA_VALIDATED',checks=checks,
        validation={k:v for k,v in latest.items() if k!='source_raw_sha256'},
        real_adqa={k:real[k] for k in ('status','rows','metadata_sha256','catalog_sha256','parser_probes','seconds')},
        local_official_metadata_prompts=prompts,
        files_raw_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        constraints='Windows local code -> GitHub -> remote Linux assets and execution; no install/network/automatic stage/commit/push/submission')
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    subprocess.run(['git','diff','--check'],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':
    main()
