"""Lightweight CLI; analysis and previews never import model libraries."""
import argparse
import hashlib
from pathlib import Path
from eureka_audio import common
from . import config, paths


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task', choices=('mmar',))
    defaults=dict(model_dir=config.REMOTE/'models/Eureka',
        metadata_json=config.REMOTE/'data/MMAR/MMAR-meta.json',
        audio_root=config.REMOTE/'data/MMAR/mmar-audio',
        evaluation_script=config.REMOTE/'data/MMAR/code/evaluation.py')
    for name, value in defaults.items(): p.add_argument('--'+name.replace('_','-'),type=Path,default=value)
    for name in ('output-root','output-dir','manifest','report'): p.add_argument('--'+name,type=Path)
    p.add_argument('--window-width',type=int,choices=(9,),default=9)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true');p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv);a.model='original'
    if a.check_args and a.preflight_only: p.error('choose preview or CPU admission')
    if a.bootstrap_repeats<1: p.error('positive bootstrap repeats required')
    a.output_root=a.output_root or config.REMOTE/'outputs/RSmol'/config.namespace()
    a.output_dir=a.output_dir or a.output_root/'original/mmar'
    a.manifest=a.manifest or config.REMOTE/'data'/config.namespace()/'mmar/manifest.json'
    for key, value in vars(a).items():
        if isinstance(value,Path): setattr(a,key,Path(paths.canonical(value.expanduser().absolute())))
    protected=(a.model_dir,a.metadata_json.parent,a.audio_root,a.evaluation_script.parent,a.manifest.parent,config.ROOT)
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('output must be separate from code/model/data/manifest')
    if any(a.manifest.parent==d or a.manifest.parent.is_relative_to(d) or d.is_relative_to(a.manifest.parent)
           for d in (a.model_dir,a.audio_root,config.ROOT)):
        raise ValueError('manifest must be separate from code/model/audio')
    return a


def forwarded(a):
    values=['mmar','--window-width','9','--bootstrap-repeats',str(a.bootstrap_repeats)]
    for key in ('model_dir','metadata_json','audio_root','evaluation_script','output_root','output_dir','manifest'):
        values.extend(('--'+key.replace('_','-'),str(getattr(a,key))))
    return values


def source_files():
    files=set(config.PACKAGE.glob('*.py'))|set((config.ROOT/'eureka_audio').rglob('*.py'))
    files.update((config.ROOT/'eureka_audio/upstream').glob('*.json'))
    files.update((config.PACKAGE/'run.sh',config.ROOT/'run_eureka_mmar_attention_knockout_3090.sh'))
    for folder in ('samsone_stage1','samsone_eval','mizar_s1_ced_reasonaqa5000_eval'):
        files.update((config.ROOT/folder).glob('*.py'))
    files.update(config.ROOT/'scripts'/name for name in (
        'evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py','evaluate_mmar_5_10x2_5_mesh_mellow.py'))
    return sorted(files)


def source_inventory():
    return {p.relative_to(config.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            for p in source_files()}


def source_identity(): return common.sha(source_inventory())
