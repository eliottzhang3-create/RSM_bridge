"""CPU-only data/model admission in a short-lived process before vc submission."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from . import config as c


def environment():
    import numpy, torch, transformers, soundfile, torchaudio
    return dict(python=sys.version, **{m.__name__: str(m.__version__) for m in (numpy, torch, transformers, soundfile, torchaudio)},
        libsndfile=soundfile.__libsndfile_version__)


def assets(args):
    files = [*Path(args.text_model_dir).glob('*.json'), *Path(args.whisper_dir).glob('*.json')]
    return {('text/' if p.parent == Path(args.text_model_dir) else 'whisper/')+p.name: c.identity(p) for p in sorted(files)}


def binding(args, dataset, audit):
    return dict(format=1, model=args.model, checkpoint=dict(bytes=audit['checkpoint_bytes'], sha256=audit['checkpoint_sha256']),
        base_checkpoint_sha256=audit['base_checkpoint_sha256'], dataset=dataset, protocol=c.PROTOCOL,
        source=c.source_identity(), assets=assets(args), environment=environment())


def prepare(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU preflight must launch with CUDA_VISIBLE_DEVICES empty before importing Torch')
    from samsone_stage1.common import offline
    offline()
    from . import data, model, generation
    source_before, assets_before = c.source_identity(), assets(args)
    print('[sdeval] validating sealed1289 prepared audio on CPU', flush=True)
    catalog, dataset = data.prepare(args)
    print('[sdeval] strict final model-only load on CPU: '+args.model, flush=True)
    instance, audit = model.construct(args)
    prompt = generation.prompt_audit(instance)
    result = dict(status='READY_FOR_GPU', args=c.serial_args(args), binding=binding(args, dataset, audit),
        model_audit=audit, prompt=prompt, rows=len(catalog), gpu_used=False, judge='NOT_RUN')
    if result['binding']['source'] != source_before or result['binding']['assets'] != assets_before:
        raise ValueError('source/assets changed during CPU preflight')
    result['seal_sha256'] = c.sha(result)
    del instance
    return result


def load(path):
    value = c.read_json(path)
    if value.get('status') != 'READY_FOR_GPU' or value.get('seal_sha256') != c.sha({k: v for k, v in value.items() if k != 'seal_sha256'}):
        raise ValueError('invalid CPU preflight config')
    args = SimpleNamespace(**value['args'])
    for name in ('root', 'prepared_dir', 'output_root', 'output_dir', 'checkpoint', 'base_checkpoint', 'text_model_dir', 'whisper_dir'):
        setattr(args, name, Path(getattr(args, name)))
    return args, value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request', type=Path, required=True); p.add_argument('--config', type=Path, required=True)
    a = p.parse_args(argv)
    args = SimpleNamespace(**c.read_json(a.request))
    for key, value in vars(args).items():
        if key.endswith(('_dir', '_root', 'checkpoint')) or key == 'root':
            setattr(args, key, Path(value))
    result = prepare(args)
    c.write_json(a.config, result)
    print(__import__('json').dumps(dict(status=result['status'], config=str(a.config), model=args.model)), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
