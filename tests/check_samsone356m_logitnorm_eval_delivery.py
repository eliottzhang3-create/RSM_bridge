"""Verify stable CPU evidence, unchanged original algorithms and delivery files."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'code/RSmol'
PACKAGE=BASE/'samsone356m_logitnorm_eval'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation=ROOT/'audit_reports/samsone356m_logitnorm_eval_validation.json'
    prompts_path=ROOT/'audit_reports/samsone356m_logitnorm_eval_local_prompts.json'
    delivery=ROOT/'audit_reports/samsone356m_logitnorm_eval_delivery.json'
    latest=json.loads(validation.read_text(encoding='utf-8'))['latest']
    if (latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=24 or latest['skipped']
            or latest['selected_tests']!=['test_samsone356m_logitnorm_eval']
            or not latest['source_unchanged_during_run']):
        raise ValueError('complete stable24 CPU checks, zero skips required')
    for name,expected in latest['source_raw_sha256'].items():
        if sha(ROOT/name)!=expected:raise ValueError('source changed after validation: '+name)
    parents=json.loads((PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
    for name,expected in parents.items():
        if sha(ROOT/name)!=expected:raise ValueError('existing source changed: '+name)
    prompts=json.loads(prompts_path.read_text(encoding='utf-8'))
    previous=json.loads((ROOT/'audit_reports/samsone356m_dual_delta_eval_local_prompts.json').read_text())
    if prompts['status']!='PASS_LOCAL_OFFICIAL_METADATA_PROMPTS':raise ValueError('real prompt evidence missing')
    for task in ('mmau','mmar'):
        actual=prompts['tasks'][task]
        if (actual['rows']!=1000 or actual['text']['question_options_split']
                or actual['text']['native_prompt_sha256']!=previous['tasks'][task]['text']['native_prompt_sha256']
                or actual['text']['context_limit']!=8192 or actual['text']['truncation']):
            raise ValueError('original1000 native prompt tokens differ: '+task)
    mother=BASE/'samsone356m_s2_concat_gate_eval'
    if (PACKAGE/'recurrent.py').read_text()!=(mother/'recurrent.py').read_text().replace(
            'samsone356m_s2_l14_25x3_concat_gate','samsone356m_s2_multipass_option_logitnorm'):
        raise ValueError('cached56-slot algorithm changed beyond training namespace')
    def function(path,name):
        return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    for name in ('cache_reference','generate'):
        if function(PACKAGE/'runtime.py',name)!=function(mother/'runtime.py',name):
            raise ValueError('original cached reference/public generation changed: '+name)
    rm=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm['bytes']:]).hexdigest()!=rm['sha256']:
        raise ValueError('previous complete RM bytes changed')
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_logitnorm_eval.py',
        ROOT/'tests/validate_samsone356m_logitnorm_eval.py',
        ROOT/'tests/audit_samsone356m_logitnorm_eval_local_prompts.py',Path(__file__)]
    for file in pyfiles:ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    scripts=[PACKAGE/'run.sh',BASE/'run_samsone356m_logitnorm_eval_3090.sh']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in scripts:subprocess.run([bash,'-n',str(file)],check=True)
    readme=PACKAGE/'README.md'
    blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    # Existing complete manifests supply shared dependencies and test fixtures.
    # Keep unchanged files explicit so a selective GitHub sync is reproducible.
    sync=set()
    for parent in (mother,BASE/'samsone356m_s2_multipass_option_logitnorm'):
        sync.update((parent/'sync_files.txt').read_text().splitlines())
    sync.update(parents)
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    sync.update(p.relative_to(ROOT).as_posix() for p in [*pyfiles,*scripts,validation,prompts_path,
        delivery,ROOT/'RM.md',PACKAGE/'sync_files.txt'])
    # Only the new delivery's audit reports are needed to run/review this task.
    sync={p for p in sync if not p.startswith('audit_reports/') or 'samsone356m_logitnorm_eval_' in p}
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n',encoding='utf-8',newline='\n')
    files=[*pyfiles,*scripts,*PACKAGE.glob('*.json'),readme,PACKAGE/'sync_files.txt']
    for file in files:
        raw=file.read_bytes()
        if b'\r\n' in raw or any(line.rstrip()!=line for line in raw.decode('utf-8').splitlines()):
            raise ValueError('LF/whitespace error: '+str(file))
    missing=[name for name in sync if ROOT/name!=delivery and not (ROOT/name).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sorted(sync))+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored sync paths: {missing}; {ignored.stdout}')
    checks=dict(status='PASS',python310_ast=len(pyfiles),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),
        protected_existing_files=len(parents),sync_paths=len(sync),previous_rm_bytes_preserved=rm['bytes'],
        resources='pdgpu-3090/1GPU/8CPU/32G/1node',
        original_cached56_algorithm_unchanged_except_schema101_namespace=True,
        original_generate_and_training_cache_reference_AST_unchanged=True,
        both_official1000_native_prompt_IDs_identical_to_previous=True)
    report=dict(status='CODE_READY_CPU_AND_OFFICIAL_PROMPTS_VALIDATED',checks=checks,
        validation={k:v for k,v in latest.items() if k!='source_raw_sha256'},local_metadata_prompts=prompts,
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        constraints='Windows local code -> user GitHub sync -> remote Linux assets/execution; no automatic stage/commit/push/install/submission')
    delivery.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    subprocess.run(['git','diff','--check'],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':
    main()
