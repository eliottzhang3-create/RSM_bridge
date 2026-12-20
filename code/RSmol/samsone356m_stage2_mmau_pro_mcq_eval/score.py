"""Rescore ONE saved model with standard library only; never load models/audio."""
import argparse
import json
from pathlib import Path
from . import scoring, storage


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-output-dir', type=Path, required=True)
    a = p.parse_args(argv)
    directory = a.source_output_dir.expanduser().absolute()
    with storage.output_lock(directory):
        config, catalog, rows, _, _ = scoring.read_completed(directory)
        result = scoring.run(directory, catalog, rows)
    print(json.dumps(dict(result, model=config['model']), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
