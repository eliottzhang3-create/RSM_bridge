"""Standard-library deployment, source, LF shell and real zero-asset CLI checks."""
import argparse,ast,hashlib,json,os,re,subprocess,sys,tempfile
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--implementation-root',type=Path);p.add_argument('--output-dir',type=Path);a=p.parse_args();repo=a.repo;impl=a.implementation_root or repo;out=a.output_dir or repo/'audit_reports';out.mkdir(exist_ok=True,parents=True)
 sys.path[:0]=[str(impl/'code/RSmol'),str(repo/'code/RSmol')]
 from samsone356m_mesh_loop_depth import config
 config.parents();files=[*config.PACKAGE.glob('*.py'),*list((impl/'tests').glob('*samsone356m_mesh_loop_depth*.py'))]
 for f in files:ast.parse(f.read_text(encoding='utf-8'),feature_version=(3,10))
 bash='C:/Program Files/Git/bin/bash.exe'if os.name=='nt'else'bash'
 scripts=[config.PACKAGE/'run.sh',config.PACKAGE.parent/'run_samsone356m_mesh_loop_depth_3090.sh']
 for f in scripts:
  assert b'\r'not in f.read_bytes(),str(f);subprocess.run([bash,'-n',str(f)],check=True)
 for block in re.findall(r'```bash\n(.*?)```',(config.PACKAGE/'README.md').read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
 guard="import builtins,runpy,sys;orig=builtins.__import__;blocked={'torch','transformers','numpy','soundfile','torchaudio'};builtins.__import__=lambda n,*a,**k:(_ for _ in ()).throw(AssertionError('preview imported '+n)) if n.split('.')[0]in blocked else orig(n,*a,**k);sys.path[:0]=sys.argv[1:3];sys.argv=['submit',sys.argv[3],'--check-args'];runpy.run_module('samsone356m_mesh_loop_depth.submit',run_name='__main__')"
 cli={}
 for target in('all',*config.MODELS,*config.TASKS):
  r=subprocess.run([sys.executable,'-B','-c',guard,str(impl/'code/RSmol'),str(repo/'code/RSmol'),target],capture_output=True,text=True)
  if r.returncode:raise RuntimeError(r.stderr)
  d=json.loads(r.stdout);expected=9 if target=='all'else 3 if target in config.MODELS else 1
  assert d['total_gpu_jobs']==expected and d['gpus_per_job']==1
  for cmd in d['commands'].values():assert cmd[:2]==['vc','submit']and cmd[cmd.index('-g')+1]=='1'and cmd[cmd.index('-p')+1]=='pdgpu-3090'
  cli[target]=dict(jobs=expected,zero_assets_no_ML=True)
 # Real Bash wrapper/conda activation chain, with a local no-op conda fixture and preview only.
 with tempfile.TemporaryDirectory(dir=out)as temp:
  td=Path(temp);profile=td/'etc/profile.d/conda.sh';profile.parent.mkdir(parents=True);profile.write_text('conda() { return 0; }\n',encoding='utf-8',newline='\n')
  env=dict(os.environ,RSMOL_CONDA_BASE=str(td),PYTHONPATH=os.pathsep.join([str(impl/'code/RSmol'),str(repo/'code/RSmol')]),PYTHONDONTWRITEBYTECODE='1')
  r=subprocess.run([bash,str(scripts[1]),'all','--check-args'],env=env,capture_output=True,text=True)
  if r.returncode:raise RuntimeError(r.stderr)
  assert json.loads(r.stdout)['total_gpu_jobs']==9
 validation=out/'samsone356m_mesh_loop_depth_validation.json';v=json.loads(validation.read_text(encoding='utf-8'))['latest']
 assert v['status']=='PASS_LOCAL_CPU'and v['source_stable']and v['source_sha256']==config.source_identity(),'full CPU validation must match current source'
 before=json.loads((config.PACKAGE/'rm_before.json').read_text(encoding='utf-8'));rm=(repo/'RM.md').read_bytes();assert hashlib.sha256(rm[-before['bytes']:]).hexdigest()==before['sha256'],'prior RM history changed'
 sync=(config.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines();pending='audit_reports/samsone356m_mesh_loop_depth_delivery.json'
 missing=[n for n in sync if n!=pending and not((impl/n).is_file()or(repo/n).is_file()or(n.startswith('audit_reports/')and(out/Path(n).name).is_file()))];assert not missing,missing
 report=dict(status='PASS_DELIVERY',source_sha256=config.source_identity(),protected_files=len(config.parents()),sync_files=len(sync),python310_AST=len(files),LF_shells=True,CLI=cli,real_bash_conda_fixture_preview=True,RM_history_preserved=True,CPU_tests=v['tests'],remote_GPU='NOT_RUN')
 path=out/'samsone356m_mesh_loop_depth_delivery.json';path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
