"""CPU check in the current environment, without constructing training state."""
from __future__ import annotations

import json
import traceback
from . import common, environment


def check(args):
    report = dict(status='FAILED', environment=environment.check(), model=None)
    if report['environment']['status'] != 'ENVIRONMENT_READY':
        return report
    try:
        from .runtime import construct
        model, report['model'] = construct(args, device='cpu', dtype='float32')
        del model
        report['status'] = 'READY_FOR_GPU'
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    return report


def main(argv=None):
    args = common.parser(__doc__).parse_args(argv)
    report = check(args)
    if args.report:
        common.write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False))
    return int(report['status'] != 'READY_FOR_GPU')


if __name__ == '__main__':
    raise SystemExit(main())
