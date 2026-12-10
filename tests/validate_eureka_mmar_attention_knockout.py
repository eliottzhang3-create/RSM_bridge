"""Offline CPU acceptance for isolated Eureka/MMAR single-card edge knockout."""
import ast
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
import re
ROOT=Path(__file__).resolve().parents[1]


def delivery_checks():
    sys.path.insert(0,str(ROOT/'code/RSmol'))
    from eureka_mmar_attention_knockout import config,arguments
    p=config.PACKAGE;report_path=ROOT/'audit_reports/eureka_mmar_attention_knockout_validation.json'
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if (report['status']!='PASS_LOCAL_CPU' or report['tests']!=15 or report['skipped']
            or report['selected_tests']!=['test_eureka_mmar_attention_knockout']
            or report['runtime_source_identity']!=arguments.source_identity()):
        raise ValueError('complete successful suite with current runtime identity required')
    parents=json.loads((p/'parent_sources.json').read_text())
    changed=[n for n,h in parents.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    if changed:raise ValueError('protected sources changed: '+repr(changed))
    before=json.loads((p/'rm_before.json').read_text());raw=(ROOT/'RM.md').read_bytes()
    if hashlib.sha256(raw[-before['bytes']:]).hexdigest()!=before['sha256']:raise ValueError('original RM suffix changed')
    files=[*p.glob('*.py'),ROOT/'tests/test_eureka_mmar_attention_knockout.py',Path(__file__)]
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    scripts=[p/'run.sh',config.ROOT/'run_eureka_mmar_attention_knockout_3090.sh']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for f in scripts:subprocess.run([bash,'-n',str(f)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(p/'README.md').read_text(encoding='utf-8'),re.S)
    for b in blocks:subprocess.run([bash,'-n'],input=b,text=True,check=True)
    sync=(p/'sync_files.txt').read_text().splitlines()
    missing=[n for n in sync if not (ROOT/n).is_file() and n!='audit_reports/eureka_mmar_attention_knockout_delivery.json']
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():raise ValueError('missing/ignored sync paths: '+repr(missing)+ignored.stdout)
    for f in [*files,*scripts,p/'README.md',p/'sync_files.txt']:
        if b'\r\n' in f.read_bytes() or any(s.rstrip()!=s for s in f.read_text(encoding='utf-8').splitlines()):raise ValueError('LF/whitespace error: '+str(f))
    subprocess.run(['git','diff','--check','--','RM.md',str(p),str(scripts[-1]),str(ROOT/'tests/test_eureka_mmar_attention_knockout.py'),str(Path(__file__))],cwd=ROOT,check=True)
    report['delivery_checks']=dict(status='PASS',python310_sources=len(files),bash_scripts=2,readme_commands=len(blocks),
        sync_paths=len(sync),protected_sources=len(parents),original_rm_preserved=True,missing=[],ignored=[],lf_whitespace='PASS')
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    delivered=[n for n in sync if n.startswith(p.relative_to(ROOT).as_posix()+'/')
        or n=='code/RSmol/run_eureka_mmar_attention_knockout_3090.sh' or n.startswith('tests/') and 'eureka_mmar_attention_knockout' in n]
    delivery=dict(status='CODE_READY_CPU_VALIDATED',route=config.namespace(),protocol=config.protocol(),
        tests=report['tests'],skipped=0,real_inputs=report['real_inputs'],checks=report['delivery_checks'],
        runtime_source_identity=arguments.source_identity(),files_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in delivered},
        production=dict(weights='REMOTE_ONLY_NOT_LOADED',cuda='NOT_RUN',memory_throughput='NOT_RUN',submission='NOT_RUN'),
        fixtures=report['fixtures'])
    (ROOT/'audit_reports/eureka_mmar_attention_knockout_delivery.json').write_text(json.dumps(delivery,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status=delivery['status'],checks=delivery['checks'])),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tests',nargs='*');parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    parser.add_argument('--delivery-only',action='store_true');a=parser.parse_args()
    if a.delivery_only:delivery_checks();return 0
    sys.path.insert(0,str(ROOT/'tests'))
    from validate_eureka_analysis import setup
    setup();os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path[3:3]=[str(v.resolve()) for v in a.dependency_dir]
    os.environ['MPLCONFIGDIR']=str(ROOT/'.cache/eureka_mmar_knockout_mpl')
    started=time.monotonic();names=a.tests or ['test_eureka_mmar_attention_knockout']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    from eureka_mmar_attention_knockout import config,arguments
    import test_eureka_mmar_attention_knockout as tests
    files=[*config.PACKAGE.glob('*.py'),Path(__file__),ROOT/'tests/test_eureka_mmar_attention_knockout.py']
    for p in files:ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for p in (config.PACKAGE/'run.sh',config.ROOT/'run_eureka_mmar_attention_knockout_3090.sh'):
        subprocess.run([bash,'-n',str(p)],check=True)
    protected=json.loads((config.PACKAGE/'parent_sources.json').read_text())
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    if changed:raise ValueError('protected sources changed: '+repr(changed))
    import torch,transformers
    report=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped else 'FAILED',tests=result.testsRun,
        skipped=len(result.skipped),seconds=time.monotonic()-started,selected_tests=names,
        errors=[dict(test=str(t),traceback=s) for t,s in result.errors+result.failures],
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__),
        runtime_source_identity=arguments.source_identity(),protocol=config.protocol(),conditions=len(config.conditions()),
        real_inputs=tests.REAL_INPUT_AUDIT,protected_sources=len(protected),protected_changed=changed,
        production_weights='NOT_LOADED',cuda='NOT_RUN',remote_submission='NOT_RUN',
        fixtures='Real small Qwen3-28/Whisper2/MoE, full native tokenizer/template and WAV. CPU production run_samples journal/13-condition resume; GPU identity/environment/vc explicit fixtures, test-only audio ABI and absent image/video components.')
    out=ROOT/'audit_reports/eureka_mmar_attention_knockout_validation.json'
    if out.exists():
        old=json.loads(out.read_text(encoding='utf-8'));report['previous_runs']=old.get('previous_runs',[])+[{k:v for k,v in old.items() if k!='previous_runs'}]
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','seconds','errors')},ensure_ascii=False),flush=True)
    return int(report['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
