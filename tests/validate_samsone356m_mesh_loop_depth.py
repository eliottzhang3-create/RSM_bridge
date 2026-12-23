"""Offline CPU numerical/entry validation, using installed dependencies only."""
import argparse,ast,hashlib,importlib.util,json,os,subprocess,sys,sysconfig,tempfile,time,unittest
from pathlib import Path
from unittest.mock import patch
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--implementation-root',type=Path);p.add_argument('--output-dir',type=Path);p.add_argument('--test',action='append');a=p.parse_args();repo=a.repo;implementation=a.implementation_root or repo;out=a.output_dir or repo/'audit_reports'
 os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
 sys.path[:0]=[str(repo/'.hrm_test_runtime/audio_packages'),str(repo/'.hrm_test_runtime/Lib/site-packages'),str(implementation/'tests'),str(repo/'tests'),str(implementation/'code/RSmol'),str(repo/'code/RSmol')]
 tmp=out/'.loop_depth_test_tmp';tmp.mkdir(parents=True,exist_ok=True);tempfile.tempdir=str(tmp)
 spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
 import torch
 find,glob=importlib.util.find_spec,Path.glob
 def audio_glob(path,pattern,*args,**kw):
  if path.name=='lib'and path.parent.name=='torchaudio'and pattern.startswith('_torchaudio'):return iter(())
  return glob(path,pattern,*args,**kw)
 with patch('importlib.util.find_spec',lambda name,*x,**kw:None if name=='torchaudio.lib._torchaudio'else find(name,*x,**kw)),patch.object(Path,'glob',audio_glob):import torchaudio
 import transformers
 torch.set_num_threads(1)
 from samsone356m_mesh_loop_depth import config
 config.parents();before=config.source_identity();started=time.monotonic()
 tests=a.test or['test_samsone356m_mesh_loop_depth','test_samsone356m_mesh_permute_acoustic_eval.L2Restore','test_samsone356m_mesh_permute_acoustic_eval.L3Restore','test_samsone356m_direct_s2_loop_variants_eval.MeshL3B6Restore']
 result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(n)for n in tests))
 files=[*config.PACKAGE.glob('*.py'),implementation/'tests/test_samsone356m_mesh_loop_depth.py',Path(__file__)]
 for file in files:ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
 bash='C:/Program Files/Git/bin/bash.exe'if os.name=='nt'else'bash';shells=[]
 for file in(config.PACKAGE/'run.sh',config.PACKAGE.parent/'run_samsone356m_mesh_loop_depth_3090.sh'):
  r=subprocess.run([bash,'-n',str(file)],capture_output=True,text=True);shells.append(dict(file=str(file),returncode=r.returncode,stderr=r.stderr))
 config.parents();report=dict(status='PASS_LOCAL_CPU'if result.wasSuccessful()and not result.skipped and before==config.source_identity()and all(r['returncode']==0 for r in shells)else'FAILED',tests=result.testsRun,skips=len(result.skipped),seconds=time.monotonic()-started,source_stable=before==config.source_identity(),source_sha256=config.source_identity(),protected_files=len(config.parents()),versions=dict(torch=str(torch.__version__),transformers=transformers.__version__,torchaudio=torchaudio.__version__),failures=[dict(test=str(t),traceback=tb)for t,tb in result.failures+result.errors],shells=shells,
  scope='Actual tiny32 FP32 R2/R3, BPE/WAV, real historical A decisions, mock submissions/producer metadata; production checkpoints/full audio/CUDA/vc NOT_RUN',test_only_audio_extension_adaptation=True)
 out.mkdir(parents=True,exist_ok=True);path=out/'samsone356m_mesh_loop_depth_validation.json';history=json.loads(path.read_text(encoding='utf-8'))if path.exists()else dict(runs=[]);history['runs'].append(report);history['latest']=report;path.write_text(json.dumps(history,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False),flush=True);return int(report['status']!='PASS_LOCAL_CPU')
if __name__=='__main__':raise SystemExit(main())
