"""CPU-only complete-result audit and compact transfer archive; no model imports."""
import argparse
import json
from pathlib import Path
import tarfile
from samsone_stage1 import common
from . import config,storage

FILES=('run_config.json','input_catalog.json','prompts.json','reuse_provenance.json','model_audit.json',
       'analysis_report.json','questions.jsonl','progress.jsonl')

def audit(root,target):
    results={}
    for variant,spec in config.MODELS.items():
        if target not in ('all',variant): continue
        directory=root/variant/spec['run']/'step-4264'
        results[variant]=(directory,*storage.complete(directory,variant))
    if len(results)==2:
        left,right=results.values()
        if any(left[1]['bindings'][k]!=right[1]['bindings'][k] for k in ('catalog','prompts','rotations')):
            raise ValueError('models used different catalogs or prompt tokens')
        for x,y in zip(left[4],right[4]):
            for key in ('encoded_sha256','encoded_bytes','valid_samples','processed_waveform','features'):
                if x['audio'][key]!=y['audio'][key]: raise ValueError('cross-model audio input differs: '+key)
            for key in ('processed_waveform','processed_mask','features'):
                if x['views']['silence']['audio'][key]!=y['views']['silence']['audio'][key]:
                    raise ValueError('cross-model silence differs: '+key)
    return results

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('target',choices=('all',*config.MODELS),nargs='?',default='all')
    p.add_argument('--output-root',type=Path,default=config.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    p.add_argument('--verify-only',action='store_true');a=p.parse_args(argv)
    root=a.output_root.expanduser().absolute();results=audit(root,a.target)
    inventory={}
    for variant,values in results.items():
        directory=values[0]
        for name in FILES:
            path=directory/name
            inventory[path.relative_to(root).as_posix()]=dict(bytes=path.stat().st_size,sha256=config.file_sha(path))
    manifest=dict(status='PASS',schema=1,target=a.target,files=inventory,models=list(results),
        model_weights_audio_prefix_cache_traces_included=False,
        protocol=config.protocol(),questions_per_model=config.ROWS)
    manifest_path=root/('transfer_manifest_'+a.target+'.json');common.write_json(manifest_path,manifest)
    if not a.verify_only:
        archive=root/('samsone356m_mesh_second_loop_'+a.target+'_results.tar.gz')
        temporary=archive.with_name(archive.name+'.tmp')
        with tarfile.open(temporary,'w:gz') as tar:
            for name in sorted(inventory): tar.add(root/name,arcname=name,recursive=False)
            tar.add(manifest_path,arcname='transfer_manifest.json',recursive=False)
        temporary.replace(archive)
        print(json.dumps(dict(status='PACKED',archive=str(archive),bytes=archive.stat().st_size)),flush=True)
    else: print(json.dumps(dict(status='VERIFIED',manifest=str(manifest_path))),flush=True)
    return 0

if __name__=='__main__': raise SystemExit(main())
