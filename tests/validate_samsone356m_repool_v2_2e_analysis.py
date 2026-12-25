"""Installed offline CPU acceptance; production assets/GPU are not used."""
import ast,faulthandler,hashlib,json,os,sys,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'code/RSmol'),str(ROOT/'tests')];sys.dont_write_bytecode=True
for k,v in dict(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1').items():os.environ[k]=v
faulthandler.enable();faulthandler.dump_traceback_later(180,repeat=True)
from samsone356m_repool_v2_2e_analysis import config
for f in config.PACKAGE.glob('*.py'):ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
source=config.source_identity();guard=json.loads((config.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files'];started=time.monotonic()
suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n)for n in ('test_samsone356m_repool_v2_2e_analysis','test_samsone356m_repool_v2_2e_additions'));result=unittest.TextTestRunner(verbosity=2).run(suite)
changed=[r for r,h in guard.items()if hashlib.sha256((ROOT/r).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h];stable=source==config.source_identity()
report=dict(status='PASS'if result.wasSuccessful()and not changed and stable and not result.skipped else'FAILED',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),seconds=time.monotonic()-started,source_identity=source,source_stable_during_tests=stable,protected_files=len(guard),changed_protected=changed,production_checkpoint_loaded=False,production_gpu_executed=False,real_vc_submitted=False)
path=ROOT/'audit_reports'/('samsone356m_repool_v2_2e_analysis_validation.json');path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report),flush=True);raise SystemExit(report['status']!='PASS')
