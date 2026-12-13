"""Small admission/report checks used by the isolated job shell."""
import argparse
import importlib
import json
from pathlib import Path
from .protocol import EXPERIMENTS, UPDATES, INTERVAL, execution, code_identity
from mizar_s3_data_prepare.io_utils import digest


def check(path):
    config = json.loads(Path(path).read_text(encoding='utf8'))
    if config.get('seal_sha256') != digest({k: v for k, v in config.items() if k != 'seal_sha256'}):
        raise ValueError('invalid admission seal')
    contract = config['contract']
    key = contract['execution']['experiment']
    entry = EXPERIMENTS[key]
    module = importlib.import_module(entry['package'] + '.contract')
    if (config.get('status') != 'READY_FOR_GPU' or contract['execution'] != execution(key)
            or config.get('resume_checkpoint') or config.get('resume_step') != 0
            or config['source_checkpoint'] != entry['source_checkpoint']
            or contract['recipe'] != module.RECIPE or contract['code'] != code_identity()
            or contract['geometry'] != module.geometry(contract['geometry']['rows'])):
        raise ValueError('invalid diagnostic launch contract')
    return config, entry


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config', type=Path)
    p.add_argument('--field', choices=('output_root', 'package'))
    p.add_argument('--fresh', action='store_true')
    p.add_argument('--final', action='store_true')
    args = p.parse_args()
    config, entry = check(args.config)
    run = Path(config['output_root']) / 'formal'
    if args.fresh and run.exists() and any(run.iterdir()):
        raise ValueError('fresh diagnostic directory must be empty')
    if args.field:
        print(config['output_root'] if args.field == 'output_root' else entry['package'])
    if args.final:
        report = json.loads((run/'training_report.json').read_text(encoding='utf8'))
        if (report.get('status') != 'PASS' or report.get('optimizer_steps') != UPDATES
                or report.get('checkpoint_saved') is not False
                or report.get('diagnostic_records') != UPDATES//INTERVAL
                or report.get('contract_sha256') != digest(config['contract'])
                or any(run.rglob('*.ckpt'))):
            raise ValueError('diagnostic did not complete the exact no-checkpoint budget')
        print('DIAGNOSTIC_PASS', run/'metrics.jsonl')


if __name__ == '__main__':
    main()
