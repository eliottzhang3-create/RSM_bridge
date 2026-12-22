"""Standard-library result audit and compact transfer, never imports model libraries."""
import argparse
import json
from pathlib import Path
import tarfile
from samsone_stage1 import common
from . import config,storage

def audit(root,target):
 tasks=[t for t,(v,p) in config.TASKS.items() if target=='all' or target==t or target==v];results={}
 for task in tasks:
  v,_=config.TASKS[task];directory=root/task/config.MODELS[v]['run']/'step-4264'
  results[task]=(directory,*storage.complete(directory,task))
 reference=None;model_sha={};frontend_reference={}
 for task,(directory,cfg,rows,prompts,plan,questions,report) in results.items():
  b=cfg['bindings'];inputs=tuple(b[k] for k in ('catalog','prompts','rotations','audio_plan'))
  if reference is not None and inputs!=reference:raise ValueError('cross-task scientific input identity differs')
  reference=inputs;variant=config.TASKS[task][0]
  if variant in model_sha and model_sha[variant]!=b['checkpoint']:raise ValueError('same variant tasks used different checkpoint')
  model_sha[variant]=b['checkpoint']
  for q in questions:
   for audio,meta in q['input_provenance'].items():
    key=(q['row_index'],audio)
    value={k:meta[k] for k in ('encoded_sha256','valid_samples','source_fold','processed_waveform','processed_mask','features','encoder_sha256')}
    if key in frontend_reference and frontend_reference[key]!=value:raise ValueError('cross-task/model actual audio frontend differs')
    frontend_reference[key]=value
 # Compare new panel anchors to joint results, without re-inference or forcing zero floating tolerance.
 anchor=[]
 if 'joint_mesh' in results:
  base=results['joint_mesh'][5]
  for task in ('sep','path','coda'):
   if task not in results:continue
   rows=results[task][5];diff=0.;changed=0
   for a,b in zip(base,rows):
    for exit in ('full','early'):
     left=a['decisions']['correct/r00/'+exit];right=b['decisions'][exit]
     diff=max(diff,max(abs(x-y) for x,y in zip(left['candidate_logits'],right['candidate_logits'])))
     changed+=left['predicted_slot']!=right['predicted_slot']
   anchor.append(dict(task=task,max_candidate_logit_abs=diff,prediction_mismatches=changed))
 return results,anchor
def main(argv=None):
 p=argparse.ArgumentParser(__doc__);p.add_argument('target',choices=('all','mesh','baseline',*config.TASKS),default='all',nargs='?')
 p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE);p.add_argument('--verify-only',action='store_true');a=p.parse_args(argv)
 root=a.output_root.expanduser().absolute();results,anchors=audit(root,a.target);inventory={}
 for task,values in results.items():
  directory=values[0]
  paths=[directory/n for n in ('run_config.json','input_catalog.json','prompts.json','audio_plan.json','model_audit.json','analysis_report.json','questions.jsonl','progress.jsonl')]
  if task=='sep':paths += [directory/r['sep_vectors']['path'] for r in values[5]]
  for path in paths:inventory[path.relative_to(root).as_posix()]=dict(bytes=path.stat().st_size,sha256=config.file_sha(path))
 manifest=dict(schema=1,status='PASS',tasks=list(results),files=inventory,anchor_diagnostics=anchors,
  numerical_review_required=any(r['prediction_mismatches'] for r in anchors),protocol=config.protocol(),
  weights_audio_frontend_cache_prefix_cache_full_traces_included=False,compact_SEP_vectors_included='sep' in results)
 manifest_path=root/('transfer_manifest_'+a.target+'.json');common.write_json(manifest_path,manifest)
 if not a.verify_only:
  archive=root/(config.NAME+'_'+a.target+'_results.tar.gz');temporary=archive.with_name(archive.name+'.tmp')
  with tarfile.open(temporary,'w:gz') as tar:
   for name in sorted(inventory):tar.add(root/name,arcname=name,recursive=False)
   tar.add(manifest_path,arcname='transfer_manifest.json',recursive=False)
  temporary.replace(archive);print(json.dumps(dict(status='PACKED',archive=str(archive),bytes=archive.stat().st_size,anchors=anchors)),flush=True)
 else:print(json.dumps(dict(status='VERIFIED',manifest=str(manifest_path),anchors=anchors)),flush=True)
 return 0
if __name__=='__main__':raise SystemExit(main())
