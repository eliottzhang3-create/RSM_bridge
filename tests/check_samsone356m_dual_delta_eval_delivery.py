"""Check stable schema12 CPU/real-input evidence, preserved sources and sync files."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'code/RSmol/samsone356m_dual_delta_eval'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation=ROOT/'audit_reports/samsone356m_dual_delta_eval_validation.json'
    real_path=ROOT/'audit_reports/samsone356m_dual_delta_eval_real_adqa.json'
    prompts_path=ROOT/'audit_reports/samsone356m_dual_delta_eval_local_prompts.json'
    latest=json.loads(validation.read_text(encoding='utf-8'))['latest']
    if (latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=22 or latest['skipped']
            or latest['selected_tests']!=['test_samsone356m_dual_delta_eval']
            or not latest['source_unchanged_during_run']):
        raise ValueError('requires complete stable22 CPU checks, zero skips')
    real=json.loads(real_path.read_text(encoding='utf-8'))
    prompts=json.loads(prompts_path.read_text(encoding='utf-8'))
    if (real['status']!='PASS_LOCAL_REAL_ADQA_CPU' or real['rows']!=3000
            or not real['source_unchanged_during_run']
            or not real['original_metadata_audio_catalog_and_prompt_tokens_unchanged']
            or prompts['status']!='PASS_LOCAL_OFFICIAL_METADATA_PROMPTS'):
        raise ValueError('complete real input evidence missing')
    for evidence in (latest,real):
        for name,expected in evidence['source_raw_sha256'].items():
            if sha(ROOT/name)!=expected:
                raise ValueError('source changed after stable validation: '+name)
    parents=json.loads((PACKAGE/'parent_sources.json').read_text())['sources_raw_sha256']
    for name,expected in parents.items():
        if sha(ROOT/name)!=expected:
            raise ValueError('existing source changed: '+name)
    old=ROOT/'code/RSmol/samsone356m_fullseq_delta_eval'
    identical=['data.py','benchmark.py','preflight.py','score.py']
    for name in identical:
        if (PACKAGE/name).read_bytes()!=(old/name).read_bytes():raise ValueError('unchanged control flow differs: '+name)
    for name in ('arguments.py','submit.py','run.sh'):
        reference=(old/name).read_text().replace('samsone356m_fullseq_delta_eval','samsone356m_dual_delta_eval')
        reference=reference.replace('samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0','samsone356m_s2_l10_18x2_l20_28x2_delta').replace('356m-fullseq-','356m-dualdelta-')
        if reference!=(PACKAGE/name).read_text():raise ValueError('submission/protocol differs beyond package identity: '+name)
    def function(path,name):
        return ast.dump(next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    if function(old/'runtime.py','restore_state')!=function(PACKAGE/'runtime.py','restore_state'):raise ValueError('strict model restoration changed')
    baseline=json.loads((ROOT/'audit_reports/samsone356m_fullseq_delta_eval_local_prompts.json').read_text())
    for task in ('mmau','mmar'):
        actual=prompts['tasks'][task]
        if (actual['rows']!=1000 or not actual['all_possible_first_reference_rows_pass']
                or actual['text']['native_prompt_sha256']!=baseline['tasks'][task]['text']['native_prompt_sha256']
                or actual['text']['question_options_split'] is not True):
            raise ValueError('full official prompt identity/split check missing: '+task)
    rm=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm['bytes']:]).hexdigest()!=rm['sha256']:
        raise ValueError('previous complete RM bytes changed')
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_dual_delta_eval.py',
        ROOT/'tests/validate_samsone356m_dual_delta_eval.py',
        ROOT/'tests/validate_samsone356m_dual_delta_eval_real_adqa.py',
        ROOT/'tests/audit_samsone356m_dual_delta_eval_local_prompts.py',Path(__file__)]
    for file in pyfiles:ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    scripts=[PACKAGE/'run.sh',ROOT/'code/RSmol/run_samsone356m_dual_delta_eval_3090.sh']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in scripts:subprocess.run([bash,'-n',str(file)],check=True)
    readme=PACKAGE/'README.md'
    blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    sync=set(parents)
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    delivery=ROOT/'audit_reports/samsone356m_dual_delta_eval_delivery.json'
    sync.update(p.relative_to(ROOT).as_posix() for p in [*pyfiles,*scripts,validation,real_path,prompts_path,
        delivery,ROOT/'RM.md',PACKAGE/'sync_files.txt'])
    (PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(sync))+'\n',encoding='utf-8',newline='\n')
    files=[*pyfiles,*scripts,*PACKAGE.glob('*.json'),readme,PACKAGE/'sync_files.txt']
    for file in files:
        if b'\r\n' in file.read_bytes() or any(line.rstrip()!=line for line in file.read_text(encoding='utf-8').splitlines()):
            raise ValueError('LF/whitespace error: '+str(file))
    missing=[name for name in sync if ROOT/name!=delivery and not (ROOT/name).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sorted(sync))+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():
        raise ValueError(f'missing/ignored sync paths: {missing}; {ignored.stdout}')
    checks=dict(status='PASS',python310_ast=len(pyfiles),bash_scripts=len(scripts),readme_bash_blocks=len(blocks),
        protected_existing_files=len(parents),sync_paths=len(sync),previous_rm_bytes_preserved=rm['bytes'],
        original_runtime_registries_and_adqa_v3_unchanged=True,identical_parent_control_files=identical,
        submission_and_protocol_same_except_package_identity=True,strict_model_restore_ast_unchanged=True)
    report=dict(status='CODE_READY_CPU_AND_REAL_INPUT_VALIDATED',checks=checks,
        validation={k:v for k,v in latest.items() if k!='source_raw_sha256'},
        real_adqa={k:real[k] for k in ('status','rows','metadata_sha256','catalog_sha256','parser_probes','seconds')},
        local_metadata_prompts=prompts,
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        constraints='Windows local code -> GitHub -> remote Linux assets/execution; no automatic stage/commit/push/install/submission')
    delivery.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    subprocess.run(['git','diff','--check'],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':
    main()
