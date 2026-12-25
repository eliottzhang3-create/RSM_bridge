"""Offline CPU acceptance runner. No production checkpoint/GPU/vc execution."""
import ast,faulthandler,hashlib,json,os,sys,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code/RSmol'),str(ROOT/'tests')]
sys.dont_write_bytecode=True
for key,value in dict(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1').items():os.environ[key]=value
faulthandler.enable();faulthandler.dump_traceback_later(120,repeat=True)
from samsone356m_repool_v2_internal_analysis import config
for path in config.PACKAGE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
source=config.source_identity();guard=json.loads((config.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files'];started=time.monotonic()
suite=unittest.defaultTestLoader.loadTestsFromName('test_samsone356m_repool_v2_internal_analysis');result=unittest.TextTestRunner(verbosity=2).run(suite)
changed=[name for name,digest in guard.items()if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=digest]
stable=config.source_identity()==source
report=dict(status='PASS'if result.wasSuccessful()and not changed and stable else'FAILED',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),seconds=time.monotonic()-started,source_identity=source,source_stable_during_tests=stable,protected_files=len(guard),changed_protected=changed,
 production_checkpoint_loaded=False,production_gpu_executed=False,real_vc_submitted=False,native_text_test='actual tokenizer and unchanged native method AST, avoiding unrelated unavailable local TorchAudio import',audio_test='actual native ToMono/CropOrPad; decoded waveform and encoder/features are explicit fixtures',scientific_scores_from_fixtures=False)
path=ROOT/'audit_reports/samsone356m_repool_v2_internal_analysis_validation.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False),flush=True)
raise SystemExit(report['status']!='PASS')
