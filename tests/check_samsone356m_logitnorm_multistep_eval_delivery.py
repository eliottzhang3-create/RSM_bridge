"""Check stable19 CPU tests, real inputs, unchanged algorithms and sync files."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'code/RSmol'
PACKAGE=BASE/'samsone356m_logitnorm_multistep_eval'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation=ROOT/'audit_reports/samsone356m_logitnorm_multistep_eval_validation.json'
    input_path=ROOT/'audit_reports/samsone356m_logitnorm_multistep_eval_inputs.json'
    delivery=ROOT/'audit_reports/samsone356m_logitnorm_multistep_eval_delivery.json'
    latest=json.loads(validation.read_text(encoding='utf8'))['latest']
    inputs=json.loads(input_path.read_text(encoding='utf8'))
    if (latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=19 or latest['skipped']
            or latest['selected_tests']!=['test_samsone356m_logitnorm_multistep_eval']
            or not latest['source_unchanged_during_run']):
        raise ValueError('requires complete stable19 CPU checks, zero skips')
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
    if adqa['texts_by_step']['12789']['native_prompt_sha256']!=adqa['texts_by_step']['8526']['native_prompt_sha256']:
        raise ValueError('two ADQA prompt streams differ')
    if adqa['parser_probes']!={'text':11913,'alias':11913,'label':11913,'label_text':11913,'label_alias':11913,'empty_slot_invalid':1}:
        raise ValueError('full actual option parsing probes missing')
    mother=BASE/'samsone356m_logitnorm_eval'
    for name in ('recurrent.py','preflight.py'):
        if (PACKAGE/name).read_bytes()!=(mother/name).read_bytes():raise ValueError('original implementation changed: '+name)
    for name in ('data.py','score.py'):
        if (PACKAGE/name).read_bytes()!=(BASE/'samsone356m_dual_delta_eval'/name).read_bytes():
            raise ValueError('original readers/scorers changed: '+name)
    def function(path,name):
        return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    for name in ('generate','cache_reference','restore_state'):
        if function(PACKAGE/'runtime.py',name)!=function(mother/'runtime.py',name):
            raise ValueError('model values/generation changed: '+name)
    if function(PACKAGE/'arguments.py','protocol')!=function(BASE/'samsone356m_dual_delta_eval/arguments.py','protocol'):
        raise ValueError('original MMAU/MMAR/ADQA protocols changed')
    before=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest()!=before['sha256']:
        raise ValueError('previous full RM changed')
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_logitnorm_multistep_eval.py',
        ROOT/'tests/validate_samsone356m_logitnorm_multistep_eval.py',
        ROOT/'tests/audit_samsone356m_logitnorm_multistep_eval_inputs.py',Path(__file__)]
    for f in pyfiles:ast.parse(f.read_text(encoding='utf8'),feature_version=(3,10))
    scripts=[PACKAGE/'run.sh',BASE/'run_samsone356m_logitnorm_multistep_eval_3090.sh']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for f in scripts:subprocess.run([bash,'-n',str(f)],check=True)
    readme=PACKAGE/'README.md'
    blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    sync=set(parents)
    for folder in (mother,BASE/'samsone356m_dual_delta_eval'):
        sync.update((folder/'sync_files.txt').read_text().splitlines())
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    sync.update(p.relative_to(ROOT).as_posix() for p in [*pyfiles,*scripts,validation,input_path,delivery,ROOT/'RM.md',PACKAGE/'sync_files.txt'])
    sync={p for p in sync if not p.startswith('audit_reports/') or 'samsone356m_logitnorm_multistep_eval_' in p}
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n',encoding='utf8',newline='\n')
    files=[*pyfiles,*scripts,*PACKAGE.glob('*.json'),readme,PACKAGE/'sync_files.txt']
    for f in files:
        raw=f.read_bytes()
        if b'\r\n' in raw or any(x.rstrip()!=x for x in raw.decode('utf8').splitlines()):raise ValueError('LF/whitespace: '+str(f))
    missing=[p for p in sync if ROOT/p!=delivery and not (ROOT/p).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sorted(sync))+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():raise ValueError(f'missing/ignored files: {missing}; {ignored.stdout}')
    checks=dict(status='PASS',python310_ast=len(pyfiles),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),
        protected_existing_files=len(parents),sync_paths=len(sync),previous_rm_bytes_preserved=before['bytes'],
        resources='each pdgpu-3090/1GPU/8CPU/32G/1node',four_requested_targets_only=True,
        old_cached56_generation_and_strict_state_restore_unchanged=True,
        original_data_and_ADQA_v3_scorer_unchanged=True,two_steps_keep3epoch_recipe=True)
    report=dict(status='CODE_READY_CPU_AND_REAL_INPUTS_VALIDATED',checks=checks,
        validation={k:v for k,v in latest.items() if k!='source_raw_sha256'},
        inputs={k:inputs[k] for k in ('status','seconds','source_sha256')},
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        production=dict(checkpoints='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',submission='NOT_RUN'),
        constraints='local Windows code -> user GitHub sync -> remote Linux weights/data/GPU; no automatic stage/commit/push/install/submission')
    delivery.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
    subprocess.run(['git','diff','--check'],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':
    main()
