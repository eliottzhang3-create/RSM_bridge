"""CPU audit/env and a fixed twenty-row single-GPU pilot."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from . import common as c


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='mode', required=True)
    for mode in ('audit', 'verify', 'env', 'pilot', 'submit'):
        s = sub.add_parser(mode)
        s.add_argument('--data-dir', type=Path, default=c.DATA)
        s.add_argument('--audit-dir', type=Path, default=c.OUTPUT / 'source_audit')
        s.add_argument('--model-dir', type=Path, default=c.MODEL)
        s.add_argument('--tokenizer-dir', type=Path, default=c.TOKENIZER)
        s.add_argument('--output-dir', type=Path, default=c.OUTPUT / 'pilot20')
        s.add_argument('--seed', type=int, default=1234)
        s.add_argument('--report', type=Path)
        s.add_argument('--check-args', action='store_true')
        if mode == 'audit':
            s.add_argument('--progress-every', type=int, default=10000)
        if mode in ('pilot', 'submit'):
            s.add_argument('--max-input-tokens', type=int, default=4096)
            s.add_argument('--max-new-tokens', type=int, default=1024)
            s.add_argument('--max-attempts', type=int, choices=(1, 2, 3), default=2)
        if mode == 'submit':
            s.add_argument('--queue', choices=('pdgpu-3090', 'pdgpu-5090'), default='pdgpu-3090')
            s.add_argument('--preflight-only', action='store_true')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().absolute())
    if args.mode in ('pilot', 'submit') and not (64 <= args.max_input_tokens <= 32768 and 64 <= args.max_new_tokens <= 4096):
        p.error('input tokens must be 64..32768; output tokens 64..4096; this pilot is always twenty rows')
    if args.check_args and args.mode != 'submit':
        print(json.dumps(dict(status='PREVIEW', arguments=c.printable(args), samples=20, step_body_limit=60)))
        return 0
    # CPU commands cannot inspect or reserve CUDA devices, even when called directly.
    if args.mode != 'pilot':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    c.offline()
    try:
        if args.mode == 'audit':
            from .audit import prepare
            result = prepare(args.data_dir, args.audit_dir, args.seed, args.progress_every)
        elif args.mode == 'verify':
            from .audit import verify
            manifest, _ = verify(args.audit_dir, args.data_dir)
            result = dict(status='AUDIT_VERIFIED', audit_sha256=manifest['sha256'], rows=manifest['rows'])
        elif args.mode == 'env':
            from .environment import check
            result = check(args.model_dir, args.tokenizer_dir)
        elif args.mode == 'pilot':
            from .pilot import run
            result = run(args)
        else:
            from .submit import run
            result = run(args)
        if args.report and args.mode != 'submit':
            c.write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False))
        return int(result['status'] not in ('AUDIT_PASS', 'AUDIT_VERIFIED', 'CPU_READY', 'PILOT_PASS', 'PREVIEW', 'SUBMITTED'))
    except Exception as exc:
        result = dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        if args.report:
            c.write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
