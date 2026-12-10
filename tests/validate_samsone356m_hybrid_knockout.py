"""Offline native32/schema10 grouped-attention acceptance with existing dependencies."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import time
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]


def delivery():
    sys.path.insert(0,str(ROOT/'code/RSmol'))
    from samsone356m_hybrid_mmar_attention_knockout import arguments,config
    p=config.PACKAGE;report=json.loads((ROOT/'audit_reports/samsone356m_hybrid_knockout_validation.json').read_text(encoding='utf-8'))
    if (report['latest']['status']!='PASS_LOCAL_CPU' or report['latest']['selected_tests']!=['test_samsone356m_hybrid_knockout']
            or report['latest']['source_sha256']!=arguments.source_identity()):raise ValueError('current complete successful suite required')
    protected=json.loads((p/'parent_sources.json').read_text())
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    if changed:raise ValueError('protected source changed: '+repr(changed))
    before=json.loads((p/'rm_before.json').read_text())
    if hashlib.sha256((ROOT/'RM.md').read_bytes()[-before['bytes']:]).hexdigest()!=before['sha256']:raise ValueError('original RM suffix changed')
    files=[*p.glob('*.py'),*ROOT.glob('tests/*samsone356m_hybrid_knockout*.py')]
    for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    scripts=[p/'run.sh',config.ROOT/'run_samsone356m_hybrid_mmar_attention_knockout_3090.sh']
    for f in scripts:subprocess.run([bash,'-n',str(f)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(p/'README.md').read_text(encoding='utf-8'),re.S)
    for b in blocks:subprocess.run([bash,'-n'],input=b,text=True,check=True)
    sync=(p/'sync_files.txt').read_text().splitlines()
    missing=[n for n in sync if not (ROOT/n).is_file() and n!='audit_reports/samsone356m_hybrid_knockout_delivery.json']
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',capture_output=True,text=True,cwd=ROOT)
    if missing or ignored.returncode not in (0,1) or ignored.stdout.strip():raise ValueError('sync missing/ignored: '+repr(missing)+ignored.stdout)
    for f in [*files,*scripts,p/'README.md',p/'sync_files.txt']:
        if b'\r\n' in f.read_bytes() or any(v.rstrip()!=v for v in f.read_text(encoding='utf-8').splitlines()):raise ValueError('LF/whitespace: '+str(f))
    subprocess.run(['git','diff','--check','--','RM.md',str(p),str(scripts[-1]),*[str(f) for f in files if f.parent==ROOT/'tests']],cwd=ROOT,check=True)
    checks=dict(status='PASS',python310_sources=len(files),bash_scripts=2,readme_commands=len(blocks),
        protected_sources=len(protected),original_rm_preserved=True,sync_paths=len(sync),missing=[],ignored=[],lf_whitespace='PASS')
    report['delivery_checks']=checks
    (ROOT/'audit_reports/samsone356m_hybrid_knockout_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    new=[n for n in sync if n.startswith(p.relative_to(ROOT).as_posix()+'/') or n=='code/RSmol/run_samsone356m_hybrid_mmar_attention_knockout_3090.sh'
         or n.startswith('tests/') and 'samsone356m_hybrid_knockout' in n]
    value=dict(status='CODE_READY_CPU_VALIDATED',checkpoint=str(config.TRAINED),logical_blocks=43,attention_calls=69,doubled=list(config.DOUBLED),
        four_experiments=[config.protocol(k,path) for k in (5,9) for path in config.PATHS],checks=checks,latest=report['latest'],
        real_inputs=report['real_inputs'],runtime_source_identity=arguments.source_identity(),
        files_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in new},
        production=dict(checkpoint='REMOTE_ONLY_NOT_RUN',cuda='NOT_RUN',vc='NOT_RUN',memory_throughput='NOT_RUN'),scope=report['scope'])
    (ROOT/'audit_reports/samsone356m_hybrid_knockout_delivery.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status=value['status'],checks=checks)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--dependency-dir',type=Path,action='append',default=[])
    parser.add_argument('--test',action='append',default=[]);parser.add_argument('--delivery-only',action='store_true');a=parser.parse_args()
    if a.delivery_only:delivery();return 0
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'.cache/hybrid_knockout_mpl'))
    sys.path[:0]=[str(d.resolve()) for d in a.dependency_dir]+[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
    spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);sys.modules['code']=m
    find=importlib.util.find_spec
    with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*x,**kw)):import torchaudio
    import torch,transformers
    torch.set_num_threads(1)
    from samsone356m_hybrid_mmar_attention_knockout import arguments,config
    before=arguments.source_identity();started=time.monotonic();names=a.test or ['test_samsone356m_hybrid_knockout']
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n) for n in names))
    import test_samsone356m_hybrid_knockout as tests
    for f in [*config.PACKAGE.glob('*.py'),*ROOT.glob('tests/*samsone356m_hybrid_knockout*.py')]:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
    latest=dict(status='PASS_LOCAL_CPU' if result.wasSuccessful() and not result.skipped and before==arguments.source_identity() else 'FAILED',
        tests=result.testsRun,skipped=len(result.skipped),seconds=time.monotonic()-started,selected_tests=names,
        source_sha256=arguments.source_identity(),source_unchanged=before==arguments.source_identity(),
        failures=[dict(test=str(t),traceback=v) for t,v in result.errors+result.failures])
    path=ROOT/'audit_reports/samsone356m_hybrid_knockout_validation.json'
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'runs':[]}
    report['runs'].append(latest);report.update(latest=latest,real_inputs=tests.REAL_INPUT_AUDIT,
        versions=dict(python=sys.version,torch=str(torch.__version__),transformers=transformers.__version__),
        scope='Real tiny native32, complete BPE34111, learned schema10 multi-bank/delta/gates, independent QKV/RoPE/causal/FFN formula, original no-cache69/43 branch masks; actual checkpoint serialization and real WAV frontend with small encoder fixture. GPU/vc/env/cohort startup explicitly mocked; no remote weights/CUDA/3090.')
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(latest),flush=True);return int(latest['status']!='PASS_LOCAL_CPU')


if __name__=='__main__':raise SystemExit(main())
