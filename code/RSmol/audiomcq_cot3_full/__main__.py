"""Full CPU preparation, eight-GPU generation, merge, verification and failed-only repair."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

from audiomcq_cot3 import common as b
from . import common as c


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    for mode in ('prepare', 'submit', 'launch', 'worker', 'merge', 'verify'):
        s = sub.add_parser(mode)
        s.add_argument('--run-dir', type=Path)
        s.add_argument('--data-dir', type=Path, default=b.DATA)
        s.add_argument('--audit-dir', type=Path)
        s.add_argument('--model-dir', type=Path, default=b.MODEL)
        s.add_argument('--tokenizer-dir', type=Path, default=b.TOKENIZER)
        s.add_argument('--repair-from', type=Path)
        s.add_argument('--batch-size', type=int, default=8)
        s.add_argument('--max-input-tokens', type=int, default=4096)
        s.add_argument('--max-new-tokens', type=int, default=1024)
        s.add_argument('--max-attempts', type=int, choices=(1, 2, 3), default=2)
        s.add_argument('--seed', type=int, default=1234)
        s.add_argument('--startup-timeout', type=int, default=1800)
        s.add_argument('--report', type=Path)
        s.add_argument('--check-args', action='store_true')
        s.add_argument('--preflight-only', action='store_true')
        if mode == 'worker':
            s.add_argument('--rank', type=int, required=True, choices=range(c.WORLD))
            s.add_argument('--wait-for-continue', action='store_true')
    return p


def parse_args(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.run_dir is None:
        if args.mode not in ('prepare', 'submit'):
            p.error('--run-dir is required for this mode')
        args.run_dir = c.OUTPUT / datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S%fZ')
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().absolute())
    args.audit_dir = args.audit_dir or args.run_dir / 'source_audit'
    if not (1 <= args.batch_size <= 64 and 64 <= args.max_input_tokens <= 32768 and
            64 <= args.max_new_tokens <= 4096 and args.startup_timeout >= 10):
        p.error('batch 1..64; input 64..32768; output 64..4096; startup timeout >=10s')
    if args.repair_from is not None and args.repair_from == args.run_dir:
        p.error('repair must write to a new run directory')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.mode not in ('launch', 'worker'):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    b.offline()
    try:
        if args.check_args and args.mode != 'submit':
            result = dict(status='PREVIEW', arguments=b.printable(args))
        elif args.mode == 'prepare':
            from .prepare import run
            result = run(args)
        elif args.mode == 'submit':
            from .submit import run
            result = run(args)
        elif args.mode == 'launch':
            from .launch import run
            result = run(args)
        elif args.mode == 'worker':
            from .worker import run
            result = run(args.run_dir, args.rank, wait_for_continue=args.wait_for_continue)
        else:
            from . import merge
            result = merge.verify(args.run_dir) if args.mode == 'verify' else merge.run(args.run_dir)
        if args.report and args.mode != 'submit':
            b.write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return int(result['status'] not in ('PREVIEW', 'PREPARED', 'SUBMITTED', 'WORKER_COMPLETE', 'FULL_PASS', 'COMPLETED_WITH_FAILURES'))
    except Exception as exc:
        result = dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc(), run_dir=str(args.run_dir))
        if args.report:
            b.write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
