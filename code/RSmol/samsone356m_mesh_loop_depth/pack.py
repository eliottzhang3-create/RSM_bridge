"""Standard-library result audit and compact transfer, never imports model libraries."""
import argparse
import json
from pathlib import Path
import tarfile
from samsone_stage1 import common
from . import config,storage,reference

def audit(root,target):
 tasks=[t for t,(v,p) in config.TASKS.items() if target=='all' or target==t or target==v];results={}
 for task in tasks:
  v,_=config.TASKS[task];directory=root/task/config.MODELS[v]['run']/'step-4264'
  results[task]=(directory,*storage.complete(directory,task,keep_questions=False))
 input_reference=None;model_sha={};frontend_reference={}
 ref=reference.validate(root)
 for audio in config.AUDIOS:
  with(root/'reference'/('a_'+audio+'.jsonl')).open(encoding='utf-8')as stream:
   for line in stream:
    q=json.loads(line);meta=q['input_provenance'];frontend_reference[(q['row_index'],audio)]={k:meta[k]for k in('encoded_sha256','valid_samples','source_fold','processed_waveform','processed_mask','features','encoder_sha256')}
 for task,(directory,cfg,rows,prompts,plan,questions,report) in results.items():
  b=cfg['bindings'];inputs=tuple(b[k] for k in ('catalog','prompts','rotations','audio_plan'))
  if input_reference is not None and inputs!=input_reference:raise ValueError('cross-task scientific input identity differs')
  input_reference=inputs;variant=config.TASKS[task][0]
  if variant in model_sha and model_sha[variant]!=b['checkpoint']:raise ValueError('same variant tasks used different checkpoint')
  model_sha[variant]=b['checkpoint']
  with(directory/'questions.jsonl').open(encoding='utf-8')as stream:
   for line in stream:
    q=json.loads(line)
    key=(q['row_index'],q['audio']);meta=q['input_provenance']
    value={k:meta[k] for k in ('encoded_sha256','valid_samples','source_fold','processed_waveform','processed_mask','features','encoder_sha256')}
    if key in frontend_reference and frontend_reference[key]!=value:raise ValueError('cross-task/model actual audio frontend differs')
    frontend_reference[key]=value
 for _,cfg,rows,prompts,plan,questions,report in results.values():
  if cfg['bindings']['reference']!=config.sha(ref):raise ValueError('A reference binding differs')
 return results

def main(argv=None):
 p=argparse.ArgumentParser(__doc__);p.add_argument('target',choices=('all',*config.MODELS,*config.TASKS),default='all',nargs='?')
 p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE);p.add_argument('--verify-only',action='store_true');a=p.parse_args(argv)
 root=a.output_root.expanduser().absolute();results=audit(root,a.target);inventory={}
 for task,values in results.items():
  directory=values[0]
  for name in ('run_config.json','input_catalog.json','prompts.json','audio_plan.json','model_audit.json','analysis_report.json','questions.jsonl','progress.jsonl'):
   path=directory/name;inventory[path.relative_to(root).as_posix()]=dict(bytes=path.stat().st_size,sha256=config.file_sha(path))
 for name in reference.FILES:
  path=root/'reference'/name;inventory[path.relative_to(root).as_posix()]=dict(bytes=path.stat().st_size,sha256=config.file_sha(path))
 manifest=dict(schema=1,status='PASS',tasks=list(results),files=inventory,protocol=config.protocol(),decisions=sum(v[-1]['decisions_completed'] for v in results.values()),
  decisions_reused=sum(v[-1]['decisions_reused'] for v in results.values()),numerical_review_required=any(v[-1]['numerical_review_required'] for v in results.values()),
  reference_decisions_reused=reference.identity(root)['decisions'],weights_audio_frontend_cache_prefix_cache_full_traces_included=False)
 path=root/('transfer_manifest_'+a.target+'.json');common.write_json(path,manifest)
 if not a.verify_only:
  archive=root/(config.NAME+'_'+a.target+'_results.tar.gz');temporary=archive.with_name(archive.name+'.tmp')
  with tarfile.open(temporary,'w:gz') as tar:
   for name in sorted(inventory):tar.add(root/name,arcname=name,recursive=False)
   tar.add(path,arcname='transfer_manifest.json',recursive=False)
  temporary.replace(archive);print(json.dumps(dict(status='PACKED',archive=str(archive),bytes=archive.stat().st_size)),flush=True)
 else:print(json.dumps(dict(status='VERIFIED',manifest=str(path))),flush=True)
 return 0
if __name__=='__main__':raise SystemExit(main())
