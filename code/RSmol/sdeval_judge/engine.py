"""Durable per-request judging and reuse across representative pilot/full runs."""
from collections import Counter
import csv
import os
import time
from . import admission as inputs, common as io, config as c, protocol, transport


def make_binding(args, admission, spec):
    return dict(format=1, model=admission['model'], generation_artifacts=admission['artifact_files'],
        generation_binding_sha256=admission['generation_binding_sha256'], checkpoint=admission['checkpoint'],
        prepared_files=admission['prepared_files'], input_fingerprints_sha256=admission['input_fingerprints_sha256'],
        judge_catalog_sha256=io.sha(admission['rows']), protocol=spec, base_url=args.base_url,
        judge_source=c.source_identity(), transport=dict(timeout=args.timeout, max_attempts=args.max_attempts,
            min_interval=args.min_interval, redirects=False, concurrency=1, retry_statuses=sorted(transport.RETRYABLE_HTTP)))


def bind(folder, binding, rows):
    path = folder/'judge_config.json'
    if path.exists():
        if io.read(path) != binding:
            raise ValueError('judge output belongs to different generation/data/prompt/API/model/code/transport settings')
        if not (folder/'input_catalog.json').exists():
            io.write(folder/'input_catalog.json', rows)
        elif io.read(folder/'input_catalog.json') != rows:
            raise ValueError('judge input catalog changed')
    else:
        if any(p.name not in {'.judge.lock', 'input_catalog.json'} for p in folder.iterdir()):
            raise ValueError('unbound judge output is not empty')
        if (folder/'input_catalog.json').exists() and io.read(folder/'input_catalog.json') != rows:
            raise ValueError('partial judge input catalog differs')
        io.write(folder/'input_catalog.json', rows)
        io.write(path, binding)


def replay(events, rows, spec):
    states = {r['row_index']: dict(attempts=[], score=None) for r in rows}
    for event in events:
        index = event.get('row_index')
        if type(index) is not int or index not in states or event.get('utt_id') != rows[index]['utt_id']:
            raise ValueError('judge journal unknown/reordered input ID')
        if event.get('request_sha256') != io.sha(protocol.payload(rows[index], spec)):
            raise ValueError('judge request payload changed')
        state = states[index]
        number = event.get('attempt')
        if type(number) is not int or number < 1:
            raise ValueError('invalid journal attempt number')
        if event.get('kind') == 'request_started':
            if number != len(state['attempts'])+1 or state['score'] is not None:
                raise ValueError('duplicate scored question or nonsequential judge attempt')
            state['attempts'].append(dict(start=event, end=None))
        elif event.get('kind') == 'request_finished':
            if number != len(state['attempts']) or not state['attempts'] or state['attempts'][-1]['end'] is not None:
                raise ValueError('judge response without matching unfinished request')
            result = event.get('result', {})
            if result.get('status') not in {'scored', 'http_retryable', 'http_fatal', 'network_error', 'invalid_response'}:
                raise ValueError('unknown judge result status')
            if result['status'] == 'scored':
                expected = protocol.response(result['body'], spec)
                if result.get('evaluation') != expected:
                    raise ValueError('saved score differs from official parser/model/response')
                state['score'] = expected
            state['attempts'][-1]['end'] = event
        else:
            raise ValueError('unknown judge journal event')
    return states


def selected(rows, mode):
    if mode != 'pilot':
        return [r['row_index'] for r in rows]
    first = {}
    for row in rows:
        first.setdefault(row['source'], row['row_index'])
    return sorted(first.values())


def report(folder, rows, states, binding, mode, selected_indices, error=None):
    scores = {i: s['score'] for i, s in states.items() if s['score'] is not None}
    full = len(scores) == c.ROWS and error is None
    chosen_ok = all(i in scores for i in selected_indices)
    status = 'SD_EVAL_JUDGE_PASS' if full else 'PILOT_PASS' if mode == 'pilot' and chosen_ok and error is None else 'JUDGE_INCOMPLETE'
    by_source = {}
    for source, count in c.COUNTS.items():
        values = [v['score'] for i, v in scores.items() if rows[i]['source'] == source]
        by_source[source] = dict(expected_rows=count, scored_rows=len(values),
            mean=sum(values)/len(values) if len(values) == count else None)
    usage = Counter(); fingerprints = Counter(); models = Counter(); attempts = 0; ambiguous = 0
    for state in states.values():
        attempts += len(state['attempts'])
        for attempt in state['attempts']:
            if attempt['end'] is None:
                ambiguous += 1
                continue
            result = attempt['end']['result']
            body = result.get('body')
            if isinstance(body, dict):
                reported_usage = body.get('usage') if isinstance(body.get('usage'), dict) else {}
                for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                    value = reported_usage.get(k)
                    if type(value) is int and value >= 0:
                        usage[k] += value
                if body.get('model'):
                    models[str(body['model'])] += 1
                fingerprints[str(body.get('system_fingerprint'))] += 1
    unresolved = []
    for i in selected_indices:
        if i in scores:
            continue
        state = states[i]; last = state['attempts'][-1] if state['attempts'] else None
        reason = 'not_requested' if not last else 'ambiguous_interruption' if last['end'] is None else last['end']['result']['status']
        unresolved.append(dict(utt_id=rows[i]['utt_id'], row_index=i, status=reason))
    result = dict(status=status, model=binding['model'], expected_rows=c.ROWS, scored_rows=len(scores),
        selected_rows=len(selected_indices), selected_unresolved=unresolved, denominator=c.ROWS,
        sd_eval_score=sum(v['score'] for v in scores.values())/c.ROWS if full else None,
        pilot_mean=sum(scores[i]['score'] for i in selected_indices)/len(selected_indices) if mode == 'pilot' and chosen_ok else None,
        scores_by_source=by_source, empty_generated_replies=sum(r['reply'] == '' for r in rows),
        empty_replies_scored=sum(rows[i]['reply'] == '' for i in scores), api_attempts=attempts,
        interrupted_ambiguous_requests=ambiguous, usage_reported=dict(usage), response_models=dict(models),
        system_fingerprints=dict(fingerprints), binding_sha256=io.sha(binding), base_url=binding['base_url'],
        request_model=binding['protocol']['request_model'], expected_response_model=binding['protocol']['expected_response_model'],
        official_prompt_and_parser=True, official_transport_replaced_with='stdlib_urllib_relay',
        upstream_model_identity='reported_by_relay_not_independently_verified', metadata_origin_verified=False,
        sample_equivalence_to_original_release='NOT_PROVEN', error=error)
    # Official-compatible entries; incomplete runs remain explicitly marked in report.
    temp = folder/'scores.jsonl.partial'
    with temp.open('wb') as f:
        for i in sorted(scores):
            f.write(io.canonical(dict(utt_id=rows[i]['utt_id'], score=scores[i]['score'], rate_details=scores[i]['rate_details']))+b'\n')
        f.flush(); os.fsync(f.fileno())
    io.replace(temp, folder/'scores.jsonl')
    temp = folder/'per_utterance.csv.partial'
    with temp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['row_index', 'utt_id', 'source', 'generation_answer_status', 'empty_reply', 'score', 'status'])
        writer.writeheader()
        for row in rows:
            i = row['row_index']
            writer.writerow(dict(row_index=i, utt_id=row['utt_id'], source=row['source'],
                generation_answer_status=row['answer_status'], empty_reply=row['reply'] == '',
                score=scores[i]['score'] if i in scores else '', status='scored' if i in scores else 'unresolved'))
        f.flush(); os.fsync(f.fileno())
    io.replace(temp, folder/'per_utterance.csv')
    io.write(folder/'evaluation_report.json', result)
    io.write(folder/'progress.json', dict(status=status, scored_rows=len(scores), total=c.ROWS, api_attempts=attempts))
    return result


def execute(args, admission, spec, key, *, send=None, sleep=None):
    send = send or transport.request; sleep = sleep or time.sleep
    folder = c.output_dir(args, admission['model']); rows = admission['rows']
    binding = make_binding(args, admission, spec); digest = io.sha(binding)
    indices = selected(rows, args.mode)
    with io.lock(folder/'.judge.lock'):
        bind(folder, binding, rows)
        path = folder/'request_journal.jsonl'
        events = io.journal(path, digest, repair=True)
        states = replay(events, rows, spec)
        reused = sum(states[i]['score'] is not None for i in indices)
        print(io.canonical(dict(event='JUDGE_START', model=admission['model'], mode=args.mode,
            selected=len(indices), reused=reused, output=str(folder))).decode(), flush=True)
        error = None
        try:
            for index in indices:
                state = states[index]; row = rows[index]
                if state['score'] is not None:
                    continue
                if state['attempts'] and not args.retry_failed:
                    error = 'prior unsuccessful/ambiguous request retained; inspect journal, then explicitly use --retry-failed if a new paid attempt is intended'
                    break
                payload = protocol.payload(row, spec)
                success = False
                for offset in range(args.max_attempts):
                    number = len(state['attempts'])+1
                    start = dict(kind='request_started', row_index=index, utt_id=row['utt_id'], attempt=number,
                        request_sha256=io.sha(payload), started_unix=time.time())
                    # Durable intent before sending distinguishes interrupted requests.
                    io.append(path, digest, start); state['attempts'].append(dict(start=start, end=None))
                    began = time.monotonic()
                    result = send(args.base_url, payload, key, args.timeout)
                    if result.get('status') == 'http_ok':
                        try:
                            if result['http_status'] != 200:
                                raise ValueError('expected HTTP200')
                            evaluated = protocol.response(result['body'], spec)
                            result.update(status='scored', evaluation=evaluated)
                        except (ValueError, KeyError, TypeError, AttributeError) as exc:
                            result.update(status='invalid_response', error=transport.redact(exc, key), retryable=False)
                    end = dict(kind='request_finished', row_index=index, utt_id=row['utt_id'], attempt=number,
                        request_sha256=start['request_sha256'], result=result, seconds=time.monotonic()-began)
                    io.append(path, digest, end); state['attempts'][-1]['end'] = end
                    if result['status'] == 'scored':
                        state['score'] = result['evaluation']; success = True
                    io.write(folder/'progress.json', dict(status='JUDGING', model=admission['model'],
                        scored_rows=sum(s['score'] is not None for s in states.values()), total=c.ROWS,
                        last_utt_id=row['utt_id'], last_result=result['status']))
                    print(io.canonical(dict(event='JUDGE_RESULT', model=admission['model'], row_index=index,
                        utt_id=row['utt_id'], result=result['status'], score=state['score']['score'] if success else None)).decode(), flush=True)
                    if success:
                        sleep(args.min_interval)
                        break
                    if not result.get('retryable') or offset+1 == args.max_attempts:
                        error = result.get('error', result['status'])
                        break
                    sleep(max(args.min_interval, min(30., max(2.**(offset+1), result.get('retry_after', 0.)))))
                if not success:
                    break
            if binding['judge_source'] != c.source_identity():
                raise ValueError('judge source changed during scoring')
            inputs.unchanged(args, admission)
        except BaseException as exc:
            error = transport.redact(exc, key)
            # Retain pending intent. Do not silently send again after interruption.
            report(folder, rows, states, binding, args.mode, indices, error=error)
            raise
        result = report(folder, rows, states, binding, args.mode, indices, error=error)
        result.update(reused_selected_rows=reused, newly_scored_selected_rows=sum(states[i]['score'] is not None for i in indices)-reused)
        return result


def completed(args, admission, spec):
    folder = c.output_dir(args, admission['model'])
    binding = make_binding(args, admission, spec)
    if io.read(folder/'judge_config.json') != binding or io.read(folder/'input_catalog.json') != admission['rows']:
        raise ValueError('saved judge configuration/input catalog differs')
    states = replay(io.journal(folder/'request_journal.jsonl', io.sha(binding)), admission['rows'], spec)
    if any(s['score'] is None for s in states.values()):
        raise ValueError('comparison requires all1289 valid scores per model')
    return states, binding


def summarize(args, admissions, spec):
    loaded = {name: completed(args, a, spec) for name, a in admissions.items()}
    if set(loaded) != set(c.MODELS):
        raise ValueError('both models required for comparison')
    a, ab = loaded['cot']; b, bb = loaded['token_gate']
    for key in ('protocol', 'base_url', 'judge_source', 'transport', 'prepared_files', 'input_fingerprints_sha256'):
        if ab[key] != bb[key]:
            raise ValueError('incompatible judge comparison settings: '+key)
    deltas = [b[i]['score']['score']-a[i]['score']['score'] for i in range(c.ROWS)]
    means = {name: sum(s['score']['score'] for s in states.values())/c.ROWS for name, (states, _) in loaded.items()}
    result = dict(status='SD_EVAL_COMPARISON_PASS', rows_per_model=c.ROWS, scores=means,
        token_gate_minus_cot=sum(deltas)/c.ROWS, units='1_to_10_rating_points_not_accuracy_percent',
        model=spec['expected_response_model'], request_model=spec['request_model'], base_url=args.base_url,
        empty_replies={name: a['empty_replies'] for name, a in admissions.items()},
        bindings={name: io.sha(binding) for name, (_, binding) in loaded.items()})
    with io.lock(args.output_root/'.comparison.lock'):
        io.write(args.output_root/'comparison_summary.json', result)
        temp = args.output_root/'paired_scores.csv.partial'
        with temp.open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f); writer.writerow(['utt_id', 'source', 'cot', 'token_gate', 'token_gate_minus_cot'])
            for row in admissions['cot']['rows']:
                i = row['row_index']
                writer.writerow([row['utt_id'], row['source'], a[i]['score']['score'], b[i]['score']['score'], deltas[i]])
            f.flush(); os.fsync(f.fileno())
        io.replace(temp, args.output_root/'paired_scores.csv')
    return result
