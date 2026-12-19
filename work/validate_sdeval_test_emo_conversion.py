"""One-off local validation runner; writes user-reviewable test evidence."""
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest

import numpy
sys.path.append(str(Path('.hrm_test_runtime/Lib/site-packages').resolve()))
import pyarrow

root = Path.cwd()
paths = ['code/RSmol/prepare_sdeval_test_emo_audio.py',
         'code/RSmol/audit_sdeval_test_emo.py', 'tests/test_sdeval_test_emo_audio_prepare.py']
def inventory():
    return {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in paths}
before = inventory()
for name in paths:
    ast.parse((root/name).read_text(encoding='utf-8'),feature_version=(3,10))
spec = importlib.util.spec_from_file_location('test_sdeval_audio',root/paths[-1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
started = time.monotonic()
log = io.StringIO()
result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(module))
cli = []
for args in [['--help'],['--check-args'],['verify','--check-args']]:
    proc = subprocess.run([sys.executable,'-B',str(root/paths[0]),*args],text=True,capture_output=True)
    cli.append(dict(arguments=args,returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr))
report = dict(status='PASS' if result.wasSuccessful() and all(x['returncode']==0 for x in cli) and inventory()==before else 'FAIL',
    tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
    elapsed_seconds=round(time.monotonic()-started,3),source_sha256=before,source_stable=inventory()==before,
    python310_syntax='PASS',cli=cli,log=log.getvalue(),
    dependencies=dict(numpy=numpy.__version__,pyarrow=pyarrow.__version__),
    actual_io=['PyArrow Parquet writing/row-group reading','TAR member exact lookup','disk PCM16/FLOAT RIFF WAV writing/reading',
               'OS file lock','fsync conversion journal','full1289 synthetic dataset with80/384/825 counts'],
    explicit_fixtures=['SoundFile interface implemented by independent RIFF reader/writer',
                       'FFmpeg/ffprobe M4A decode mapped to fixed nontrivial stereo FP32 array'],
    limitations=['No production media/checkpoint or remote filesystem was accessed.',
                 'No actual FFmpeg AAC decoding or libsndfile FLOAT WAV compatibility was executed locally.',
                 'Remote prepare/verify is required for real conversion readiness.'],
    production_media_tested=False,production_gpu_tested=False,network_used=False,environment_modified=False)
output=root/'audit_reports/sdeval_test_emo_audio_prepare_validation.json'
if output.exists():
    old=json.loads(output.read_text(encoding='utf-8'))
    report['previous_runs']=old.get('previous_runs',[])+[{k:v for k,v in old.items() if k!='previous_runs'}]
output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(log.getvalue())
print(json.dumps({k:report[k] for k in ['status','tests_run','failures','errors','skipped','elapsed_seconds','source_stable']}))
raise SystemExit(0 if report['status']=='PASS' else 1)
