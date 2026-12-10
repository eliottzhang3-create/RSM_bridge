"""Check stable schema10/11 CPU/real-input evidence, preserved sources and sync files."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'code/RSmol/samsone356m_hybrid_attn2_eval'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    validation=ROOT/'audit_reports/samsone356m_hybrid_attn2_eval_validation.json'
    real_path=ROOT/'audit_reports/samsone356m_hybrid_attn2_eval_real_adqa.json'
    prompts_path=ROOT/'audit_reports/samsone356m_hybrid_attn2_eval_local_prompts.json'
    latest=json.loads(validation.read_text(encoding='utf-8'))['latest']
    if (latest['status']!='PASS_LOCAL_CPU' or latest['tests']!=31 or latest['skipped']
            or latest['selected_tests']!=['test_samsone356m_hybrid_attn2_eval']
            or not latest['source_unchanged_during_run']):
        raise ValueError('requires complete stable31 CPU checks, zero skips')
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
    identical=['data.py','preflight.py','score.py']
    for name in identical:
        if (PACKAGE/name).read_bytes()!=(old/name).read_bytes():
            raise ValueError('reader/scorer/control flow copy differs: '+name)
    expected=(old/'benchmark.py').read_text().replace('model=registry.KEY','model=a.model')
    if expected!=(PACKAGE/'benchmark.py').read_text():
        raise ValueError('benchmark control flow differs beyond selected model identity')
    expected=(old/'run.sh').read_text().replace('samsone356m_fullseq_delta_eval','samsone356m_hybrid_attn2_eval')
    if expected!=(PACKAGE/'run.sh').read_text():raise ValueError('environment Bash flow changed')
    def function_ast(path,name):
        tree=ast.parse(path.read_text(encoding='utf-8'))
        return ast.dump(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    if function_ast(old/'runtime.py','restore_state')!=function_ast(PACKAGE/'runtime.py','restore_state'):
        raise ValueError('model-only strict restoration strength changed')
    if function_ast(old/'arguments.py','protocol')!=function_ast(PACKAGE/'arguments.py','protocol'):
        raise ValueError('previous evaluation protocol changed')
    if set(real['models'])!={'hybrid_attn2','attn2_dual_prefix'} or any(v['status']!='PASS' or v['rows']!=3000 or not v['completed_resume'] for v in real['models'].values()):
        raise ValueError('both complete real ADQA3000 pipelines required')
    baseline=json.loads((ROOT/'audit_reports/samsone356m_fullseq_delta_eval_local_prompts.json').read_text())
    for task in ('mmau','mmar'):
        item=prompts['tasks'][task]
        if item['text']['native_prompt_sha256']!=baseline['tasks'][task]['text']['native_prompt_sha256'] or not item['both_models_same_prompt_and_boundary']:
            raise ValueError('official prompt identity/boundary differs')
    rm=json.loads((PACKAGE/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm['bytes']:]).hexdigest()!=rm['sha256']:
        raise ValueError('previous complete RM bytes changed')
    pyfiles=[*PACKAGE.glob('*.py'),ROOT/'tests/test_samsone356m_hybrid_attn2_eval.py',
        ROOT/'tests/validate_samsone356m_hybrid_attn2_eval.py',
        ROOT/'tests/validate_samsone356m_hybrid_attn2_eval_real_adqa.py',
        ROOT/'tests/audit_samsone356m_hybrid_attn2_eval_local_prompts.py',Path(__file__)]
    for file in pyfiles:ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
    scripts=[PACKAGE/'run.sh',ROOT/'code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in scripts:subprocess.run([bash,'-n',str(file)],check=True)
    readme=PACKAGE/'README.md'
    blocks=re.findall(r'```bash\n(.*?)```',readme.read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    sync=set(parents)
    sync.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.iterdir() if p.is_file())
    delivery=ROOT/'audit_reports/samsone356m_hybrid_attn2_eval_delivery.json'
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
        strict_restoration_and_protocol_ast_unchanged=True,benchmark_same_except_model_selection=True)
    report=dict(status='CODE_READY_CPU_AND_REAL_INPUT_VALIDATED',checks=checks,
        validation={k:v for k,v in latest.items() if k!='source_raw_sha256'},
        real_adqa={k:real[k] for k in ('status','rows','metadata_sha256','catalog_sha256','parser_probes','models','seconds')},
        local_metadata_prompts=prompts,
        files_raw_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',remote_submission='NOT_RUN'),
        constraints='Windows local code -> GitHub -> remote Linux assets/execution; no automatic stage/commit/push/install/submission')
    delivery.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    subprocess.run(['git','diff','--check'],check=True,cwd=ROOT)
    print(json.dumps(checks),flush=True)


if __name__=='__main__':
    main()
