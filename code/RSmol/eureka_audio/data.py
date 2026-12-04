"""Original benchmark I/O only; Eureka template construction happens in inputs."""
import itertools
from . import common

def prepare(args, mode):
    from samsone_eval import data as original
    from samsone_stage1 import dataset
    if args.benchmark == 'audio':
        audio, detail = dataset.audio_source(args.audio, base_dir=args.audio.parent)
        sample = dict(id=common.sha(dict(path=str(args.audio), question=args.question))[:20], row_index=0,
                      question=args.question, choices=[], prompt=args.question, audio=audio, **detail)
        return [], {'status': 'SINGLE_AUDIO'}, [original.describe(sample)]
    if mode == 'eval':
        return original.prepare(args)
    records, audit = original.official(args)
    rows = list(itertools.islice(original.iterate(args, records), args.samples))
    if len(rows) != args.samples:
        raise ValueError('not enough original probe rows')
    return records, audit, [original.describe(row) for row in rows]

def iterate(args, mode, records):
    from samsone_eval import data as original
    from samsone_stage1 import dataset
    if args.benchmark == 'audio':
        _, _, rows = prepare(args, mode)
        audio, _ = dataset.audio_source(args.audio, base_dir=args.audio.parent)
        yield dict(rows[0], audio=audio)
    elif mode == 'eval':
        yield from original.iterate(args, records)
    else:
        yield from itertools.islice(original.iterate(args, records), args.samples)

def paths(sample):
    from samsone_stage1.dataset import paths as original
    return original(sample)
