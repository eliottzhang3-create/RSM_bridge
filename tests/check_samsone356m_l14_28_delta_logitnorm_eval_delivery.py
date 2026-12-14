"""Verify CPU evidence, real inputs, preserved sources and reviewable sync list."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'code/RSmol'
NAME='samsone356m_l14_28_delta_logitnorm_eval'
PACKAGE=BASE/NAME


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function(path,name):
    return ast.dump(next(n for n in ast.parse(path.read_text(encoding='utf8')).body
        if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)


def main():
    validation=ROOT/f'audit_reports/{NAME}_validation.json'
    input_path=ROOT/f'audit_reports/{NAME}_inputs.json'
    delivery=ROOT/f'audit_reports/{NAME}_delivery.json'
    latest=json.loads(validation.read_text(encoding='utf8'))['latest']
    inputs=json.loads(input_path.read_text(encoding='utf8'))
    if (latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=30 or latest['skipped']
            or latest['selected_tests']!=[f'test_{NAME}'] or not latest['source_unchanged_during_run']):
        raise ValueError('requires complete stable30 CPU checks, zero skips')
    if inputs['status']!='PASS_LOCAL_OFFICIAL_INPUTS' or not inputs['source_unchanged_during_run']:
        raise ValueError('real input evidence missing')
    for evidence in (latest,inputs):
        for name,expected in evidence['source_raw_sha256'].items():
            if sha(ROOT/name)!=expected:raise ValueError('source changed after validation: '+name)
    parents=json.loads((PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
    for name,expected in parents.items():
        if sha(ROOT/name)!=expected:raise ValueError('existing source changed: '+name)
    for task,n in (('mmau',1000),('mmar',1000),('adqa',3000)):
        if inputs['tasks'][task]['rows']!=n:raise ValueError('full input coverage missing')
    adqa=inputs['tasks']['adqa']
    if not adqa['original_metadata_audio_catalog_and_prompt_tokens_unchanged']:
        raise ValueError('ADQA inputs changed')
    if set(adqa['texts_by_step'])!={'12789'}:raise ValueError('only requested final snapshot')
    if adqa['parser_probes']!={'text':11913,'alias':11913,'label':11913,'label_text':11913,'label_alias':11913,'empty_slot_invalid':1}:
        raise ValueError('full actual option parsing probes missing')
    mother=BASE/'samsone356m_logitnorm_lora_stepbias_eval'
    for name in ('data.py','score.py','preflight.py'):
        if (PACKAGE/name).read_bytes()!=(mother/name).read_bytes():
            raise ValueError('original reader/scorer/preflight changed: '+name)
    for name in ('cache_reference','audit_inputs'):
        if function(PACKAGE/'runtime.py',name)!=function(mother/'runtime.py',name):
            raise ValueError('original reference/text calculation changed: '+name)
    if function(PACKAGE/'arguments.py','protocol')!=function(mother/'arguments.py','protocol'):
        raise ValueError('original three benchmark protocols changed')
    if function(PACKAGE/'benchmark.py','execute')!=function(mother/'benchmark.py','execute'):
        raise ValueError('original inference/scoring/resume orchestration changed')
    before=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest()!=before['sha256']:
        raise ValueError('previous full RM changed')
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/f'tests/test_{NAME}.py',ROOT/f'tests/validate_{NAME}.py',
        ROOT/f'tests/audit_{NAME}_inputs.py',Path(__file__)]
    for file in pyfiles:ast.parse(file.read_text(encoding='utf8'),feature_version=(3,10))
    scripts=[PACKAGE/'run.sh',BASE/f'run_{NAME}_3090.sh']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in scripts:subprocess.run([bash,'-n',str(file)],check=True)
    readme=PACKAGE/'README.md'
    blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    sync=set(parents)
    for folder in (mother,BASE/'samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8'):
        sync.update((folder/'sync_files.txt').read_text().splitlines())
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    sync.update(p.relative_to(ROOT).as_posix() for p in [*pyfiles,*scripts,validation,input_path,delivery,ROOT/'RM.md',PACKAGE/'sync_files.txt'])
    sync={p for p in sync if p and (not p.startswith('audit_reports/') or NAME+'_' in p)}
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n',encoding='utf8',newline='\n')
    files=[*pyfiles,*scripts,*PACKAGE.glob('*.json'),readme,PACKAGE/'sync_files.txt']
    for file in files:
        raw=file.read_bytes()
        if b'\r\n' in raw or any(x.rstrip()!=x for x in raw.decode('utf8').splitlines()):
            raise ValueError('LF/whitespace: '+str(file))
    missing=[p for p in sync if ROOT/p!=delivery and not (ROOT/p).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sorted(sync))+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored files: {missing}; {ignored.stdout}')
    checks=dict(status='PASS',python310_ast=len(pyfiles),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),
        protected_existing_files=len(parents),sync_paths=len(sync),previous_rm_bytes_preserved=before['bytes'],
        resources='each pdgpu-3090/1GPU/8CPU/32G/1node',three_requested_targets_only=True,
        schema103_model_only_restore_nonzero_delta_lora_learned_SEP_and62_slot_cache_validated=True,
        original_generation_data_ADQA_v3_and_resume_protocols_preserved=True)
    report=dict(status='CODE_READY_CPU_AND_REAL_INPUTS_VALIDATED',checks=checks,
        validation={k:v for k,v in latest.items() if k!='source_raw_sha256'},
        inputs={k:inputs[k] for k in ('status','seconds','source_sha256')},
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',submission='NOT_RUN'),
        constraints='local Windows code -> user GitHub sync -> remote Linux weights/data/GPU; no automatic stage/commit/push/install/submission')
    delivery.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    subprocess.run(['git','diff','--check'],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':
    main()
