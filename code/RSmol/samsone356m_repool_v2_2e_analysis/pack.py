"""Model-free diagnosis and exact compact-only transfer packaging."""
import argparse,json,tarfile
from pathlib import Path
from samsone_stage1 import common
from . import config,storage,util

def tasks(target):return [t for t,(v,b,p)in config.TASKS.items()if target in ('all',t,v,b,p)]
def directory(root,task):
 spec=config.task_spec(task);return root/'formal'/task/spec['run']/('step-'+str(spec['step']))
def main(argv=None):
 p=argparse.ArgumentParser(__doc__);p.add_argument('target',nargs='?',default='all',choices=config.TARGETS);p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE);p.add_argument('--diagnose',action='store_true');p.add_argument('--verify-only',action='store_true');a=p.parse_args(argv);root=a.output_root.absolute();selected=tasks(a.target)
 inventory={};reports={};bindings={};diagnosis={}
 for task in selected:
  d=directory(root,task)
  try:
   cfg,r,rows=storage.complete(d,task);reports[task]=r
   v,b,_=config.TASKS[task];inputkey=(cfg['bindings']['catalog'],cfg['bindings']['views'],cfg['bindings']['plan'])
   if b in bindings and bindings[b]!=inputkey:raise ValueError('cross-model benchmark inputs changed')
   bindings[b]=inputkey
   names=[*storage.FILES,*[x['relative']for row in rows for x in row.get('artifacts',[])]]
   for name in names:
    f=d/name;rel=f.relative_to(root).as_posix()
    if any(part.startswith('_')for part in Path(name).parts):raise ValueError('private cache in transfer inventory')
    inventory[rel]=dict(bytes=f.stat().st_size,sha256=common.file_sha(f))
   diagnosis[task]=dict(status='PASS',rows=r['rows_completed'],decisions=r['decisions_completed'])
  except Exception as exc:
   failed=util.read(d/'analysis_report.json')if(d/'analysis_report.json').exists()else{}
   diagnosis[task]=dict(status='FAILED',error=repr(exc),worker_report=failed)
 if a.diagnose:print(json.dumps(dict(status='DIAGNOSED',tasks=diagnosis),ensure_ascii=False));return int(any(x['status']!='PASS'for x in diagnosis.values()))
 if any(x['status']!='PASS'for x in diagnosis.values()):raise ValueError('cannot pack incomplete tasks; use pack '+a.target+' --diagnose: '+repr(diagnosis))
 summary=root/'analysis_summary'/a.target
 if (summary/'statistics.json').exists():
  doc=util.read(summary/'statistics.json')
  for task,binding in doc.get('input_bindings',{}).items():
   cfg,_,_=storage.complete(directory(root,task),task)
   if cfg['binding_hash']!=binding:raise ValueError('CPU summary bound to changed inference')
  for name in ('statistics.json','summary.csv','paired_effects.csv','order.csv','interactions.csv','temperatures.csv'):
   f=summary/name
   if f.is_file():inventory[f.relative_to(root).as_posix()]=dict(bytes=f.stat().st_size,sha256=common.file_sha(f))
 # Include only bound CPU comparison products, never their source caches.
 if a.target=='all'and(root/'cross_analysis').exists():
  for statpath in sorted((root/'cross_analysis').glob('*/statistics.json')):
   doc=util.read(statpath)
   if doc.get('protocol')!=util.clean(config.protocol()):raise ValueError('cross analysis protocol differs')
   for task,binding in doc['input_bindings'].items():
    cfg,_,_=storage.complete(directory(root,task),task)
    if cfg['binding_hash']!=binding:raise ValueError('cross analysis input binding changed')
   for f in statpath.parent.iterdir():
    if f.is_file()and(f.suffix=='.csv'or f.name=='statistics.json'):
     inventory[f.relative_to(root).as_posix()]=dict(bytes=f.stat().st_size,sha256=common.file_sha(f))
 manifest=dict(schema=1,status='PASS',experiment=config.NAME,protocol=config.protocol(),tasks=selected,files=inventory,decisions=sum(x['decisions_completed']for x in reports.values()),full_hidden_prefix_audio_weights_included=False,numerical_review_required=any(x['numerical_review_required']for x in reports.values()))
 path=root/('transfer_manifest_'+a.target+'.json');util.write(path,manifest)
 if a.verify_only:print(json.dumps(dict(status='VERIFIED',manifest=str(path))));return 0
 archive=root/(config.NAME+'_'+a.target+'_results.tar.gz');temporary=archive.with_suffix(archive.suffix+'.tmp')
 with tarfile.open(temporary,'w:gz')as tar:
  for rel in sorted(inventory):tar.add(root/rel,arcname=rel,recursive=False)
  tar.add(path,arcname='transfer_manifest.json')
 temporary.replace(archive);print(json.dumps(dict(status='PACKED',archive=str(archive),bytes=archive.stat().st_size)));return 0
if __name__=='__main__':raise SystemExit(main())
