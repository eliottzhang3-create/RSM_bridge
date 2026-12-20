"""CPU integrity check and transfer bundle; no scientific aggregation on server."""
import argparse
import json
import os
from pathlib import Path
import tarfile
from samsone_stage1 import common
from . import config, storage


def pack(root):
    root = Path(root).absolute()
    loaded = {}
    for model in config.MODELS:
        with storage.output_lock(root/model):
            loaded[model] = storage.complete(root/model,model)
    mesh,base = loaded['mesh'],loaded['baseline']
    if (mesh[0]['catalog_sha256'] != base[0]['catalog_sha256'] or mesh[0]['prompts_sha256'] != base[0]['prompts_sha256']
        or mesh[0]['source_sha256'] != base[0]['source_sha256'] or mesh[1] != base[1] or mesh[2] != base[2]):
        raise ValueError('cross-model input/prompt/source identity differs')
    for left,right in zip(mesh[3],base[3]):
        for key in ('encoded_sha256','processed_waveform','features'):
            if left['audio'][key] != right['audio'][key]:
                raise ValueError('cross-model native audio identity differs: '+key)
    paths = []
    for model in config.MODELS:
        folder = root/model
        paths.extend(folder/n for n in ('run_config.json','input_catalog.json','prompts.json','questions.jsonl',
            'model_audit.json','analysis_report.json','progress.jsonl') if (folder/n).is_file())
        if model == 'mesh':
            paths.append(folder/'calibration.json')
            paths.extend(folder/q['trace_artifact']['path'] for q in mesh[3])
    paths = sorted(set(paths))
    inventory = {p.relative_to(root).as_posix():dict(bytes=p.stat().st_size,sha256=config.file_sha(p)) for p in paths}
    manifest = dict(schema=1,status='TRANSFER_READY',rows_per_model=config.ROWS,decisions_per_question=24,
        source_sha256=mesh[0]['source_sha256'],files=inventory,weights_audio_prefix_cache_included=False)
    common.write_json(root/'transfer_manifest.json',manifest)
    paths.append(root/'transfer_manifest.json')
    output = root/'samsone356m_mesh_mmar_results.tar.gz'
    temporary = output.with_suffix(output.suffix+'.tmp')
    with tarfile.open(temporary,'w:gz') as archive:
        for path in paths:
            archive.add(path,arcname=(Path(root.name)/path.relative_to(root)).as_posix(),recursive=False)
    for name,identity in inventory.items():
        if config.file_sha(root/name) != identity['sha256']:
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
