"""check -> pilot -> judge -> summarize; API calls only in explicit pilot/judge modes."""
import os
from . import admission, common as io, config as c, engine, protocol, transport


def main(argv=None):
    args = c.parse(argv)
    if args.check_args:
        print(io.canonical(dict(args=c.printable(args), cpu_only=True, sdk_required=False,
            network_used=False, mode_would_call_api=args.mode in {'pilot', 'judge'}, expected_rows_per_model=c.ROWS,
            generation_dirs={n: str(c.generation_dir(args, n)) for n in c.names(args)},
            judge_dirs={n: str(c.output_dir(args, n)) for n in c.names(args)})).decode())
        return 0
    key = ''
    try:
        spec = protocol.specification(args.model, args.expected_response_model)
        admissions = admission.prepare(args)
        for a in admissions.values():
            print(io.canonical(dict(status='INPUT_VERIFIED', **admission.brief(a))).decode(), flush=True)
        if args.mode == 'check':
            print(io.canonical(dict(status='READY_FOR_JUDGE', models=list(admissions), rows_per_model=c.ROWS,
                network_used=False, checkpoint_loaded=False, audio_read=False)).decode(), flush=True)
            return 0
        if args.mode == 'summarize':
            print(io.canonical(engine.summarize(args, admissions, spec)).decode(), flush=True)
            return 0
        key = os.environ.get('SD_EVAL_API_KEY', '').strip()
        if not key or any(ch.isspace() for ch in key):
            raise ValueError('set a nonempty SD_EVAL_API_KEY environment variable; never pass a key on CLI or put it in source')
        success = True
        for a in admissions.values():
            try:
                result = engine.execute(args, a, spec, key)
                print(io.canonical(result).decode(), flush=True)
                success &= result['status'] in {'PILOT_PASS', 'SD_EVAL_JUDGE_PASS'}
            except Exception as exc:
                print(io.canonical(dict(status='JUDGE_FAILED', model=a['model'], error=transport.redact(exc, key))).decode(), flush=True)
                success = False
        return int(not success)
    except KeyboardInterrupt:
        print('Interrupted; completed scores retained. An unfinished request may already have been charged.', flush=True)
        return 130
    except Exception as exc:
        print(io.canonical(dict(status='FAILED', error=transport.redact(exc, key))).decode(), flush=True)
        return 2
