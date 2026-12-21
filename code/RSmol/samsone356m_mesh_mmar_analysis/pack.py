"""CPU integrity check and transfer bundle; no scientific aggregation on server."""
import argparse
import json
import os
from pathlib import Path
import tarfile
from samsone_stage1 import common
from . import config, storage, compatibility


def pack(root):
    root = Path(root).absolute()
    loaded = {}
    folders = dict(mesh=root/config.MESH_DIRECTORY if (root/config.MESH_DIRECTORY).exists() else root/'mesh',
                   baseline=root/'baseline')
    for model,folder in folders.items():
        with storage.output_lock(folder):
            loaded[model] = storage.complete(folder,model)
    mesh,base = loaded['mesh'],loaded['baseline']
    if (mesh[0]['catalog_sha256'] != base[0]['catalog_sha256'] or mesh[0]['prompts_sha256'] != base[0]['prompts_sha256']
        or mesh[1] != base[1] or mesh[2] != base[2]):
        raise ValueError('cross-model input/prompt identity differs')
    source_compatibility = compatibility.source_pair(mesh[0],base[0])
    for left,right in zip(mesh[3],base[3]):
        for key in ('encoded_sha256','processed_waveform','features'):
            if left['audio'][key] != right['audio'][key]:
                raise ValueError('cross-model native audio identity differs: '+key)
    paths = []
    for model in config.MODELS:
        folder = folders[model]
        paths.extend(folder/n for n in ('run_config.json','input_catalog.json','prompts.json','questions.jsonl',
            'model_audit.json','analysis_report.json','progress.jsonl') if (folder/n).is_file())
        if model == 'mesh':
            paths.append(folder/'calibration.json')
            paths.extend(folder/q['trace_artifact']['path'] for q in mesh[3])
    paths = sorted(set(paths))
    # Canonical transfer layout remains mesh/baseline, even when the repaired
    # MeSH is stored in mesh_v2 on the server. Original files remain untouched.
    archive_names = {}
    for path in paths:
        for model,folder in folders.items():
            if path.is_relative_to(folder):
                archive_names[path] = (Path(model)/path.relative_to(folder)).as_posix()
                break
    inventory = {archive_names[p]:dict(bytes=p.stat().st_size,sha256=config.file_sha(p)) for p in paths}
    manifest = dict(schema=1,status='TRANSFER_READY',rows_per_model=config.ROWS,decisions_per_question=24,
        source_sha256=mesh[0]['source_sha256'],source_compatibility=source_compatibility,
        execution_by_model={m:loaded[m][0]['execution'] for m in loaded},
        files=inventory,weights_audio_prefix_cache_included=False)
    common.write_json(root/'transfer_manifest.json',manifest)
    paths.append(root/'transfer_manifest.json')
    archive_names[root/'transfer_manifest.json'] = 'transfer_manifest.json'
    output = root/'samsone356m_mesh_mmar_results.tar.gz'
    temporary = output.with_suffix(output.suffix+'.tmp')
    with tarfile.open(temporary,'w:gz') as archive:
        for path in paths:
            archive.add(path,arcname=(Path(root.name)/archive_names[path]).as_posix(),recursive=False)
    for path in paths[:-1]:
        if config.file_sha(path) != inventory[archive_names[path]]['sha256']:
            raise ValueError('artifact changed while packing')
    os.replace(temporary,output)
    return dict(status='TRANSFER_READY',archive=str(output),sha256=config.file_sha(output),bytes=output.stat().st_size)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=config.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    a = p.parse_args(argv)
    print(json.dumps(pack(a.output_root)),flush=True)


if __name__ == '__main__':
    main()
