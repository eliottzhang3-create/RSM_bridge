"""MMAR first20: actual generated answers, token gates and learned loop biases."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics
import time
import traceback

from . import arguments, benchmark, runtime
from mizar_s1_ced_reasonaqa5000_eval import storage

SAMPLE_COUNT = 20
REGIONS = ('audio', 'question_text', 'answer')
POLICY = dict(
    selection='first20_in_original_metadata_order', answer='model_generated_non_eos_tokens',
    statistics='one_final_causal_forward_each_position_once',
    question_text='effective_question_and_options_excluding_padding_and_special_tokens',
    first_pass='ordinary_ungated_no_loop_bias', gated_passes=[2, 3],
    median='arithmetic_midpoint_for_even_count', empty='count_zero_and_null_statistics',
    parity_atol=1e-4, parity_rtol=1e-4,
)


def describe(values):
    values = [float(x) for x in values]
    if any(not math.isfinite(x) for x in values):
        raise ValueError('nonfinite diagnostic values')
    if not values:
        return dict(count=0, mean=None, median=None, min=None, max=None)
    return dict(count=len(values), mean=math.fsum(values)/len(values),
                median=statistics.median(values), min=min(values), max=max(values))


def loop_bias_report(core):
    vectors = core.loop_bias.detach().float().cpu().tolist()
    if len(vectors) != 2:
        raise ValueError('expected two learned repeat biases')
    repeats = []
    for repeat, values in enumerate(vectors, 2):
        stats = describe(values)
        repeats.append(dict(repeat=repeat, **stats,
            mean_abs=math.fsum(abs(v) for v in values)/len(values),
            max_abs=max(abs(v) for v in values),
            l2=math.sqrt(math.fsum(v*v for v in values)),
            rms=math.sqrt(math.fsum(v*v for v in values)/len(values)), values=values))
    return dict(first_pass=dict(repeat=1, learned_gate=False, loop_bias=None),
                scope='static_checkpoint_vectors_applied_to_all_tokens', repeats=repeats)


class GateObserver:
    """Observe sigmoid outputs only; never return a replacement from a hook."""
    def __init__(self, core):
        self.last = {}
        self.reference = {2: {}, 3: {}}
        self.track_generation = True
        self.handles = [gate.register_forward_hook(self._hook(repeat))
                        for repeat, gate in enumerate(core.repeat_gates, 2)]
        if len(self.handles) != 2:
            self.close()
            raise ValueError('expected two independent residual gates')

    def _hook(self, repeat):
        def observe(module, inputs, output):
            import torch
            if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != 1:
                raise ValueError('gate output must be [1, sequence, 1]')
            values = output.detach().float().cpu()[0, :, 0].tolist()
            if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                raise ValueError('invalid sigmoid gate values')
            self.last[repeat] = values
            if self.track_generation:
                # Prefix once; then each newly fed-back answer token once.
                positions = range(383) if len(values) == 383 else (len(values)-1,)
                for pos in positions:
                    self.reference[repeat][pos] = values[pos]
        return observe

    def close(self):
        for handle in self.handles:
            handle.remove()


def region_positions(prompt_ids, prompt_mask, answer_count, special_ids):
    if len(prompt_ids) != 256 or len(prompt_mask) != 256 or any(v not in (0, 1) for v in prompt_mask):
        raise ValueError('expected original prompt256 ids and mask')
    result = dict(audio=list(range(126)), separator=[126], question_text=[],
                  prompt_special=[], prompt_padding=[], answer=list(range(383, 383+answer_count)))
    for index, (token, valid) in enumerate(zip(prompt_ids, prompt_mask)):
        key = 'prompt_padding' if not valid else 'prompt_special' if token in special_ids else 'question_text'
        result[key].append(127+index)
    flattened = [p for positions in result.values() for p in positions]
    if sorted(flattened) != list(range(383+answer_count)):
        raise ValueError('diagnostic regions must partition all input positions exactly once')
    return result


def diagnose_prefix(model, tokenizer, prefix, text_input, target):
    """Keep the original greedy decoder; add one observational causal forward."""
    import torch
    lm = model.caption_decoder.lm
    observer = GateObserver(lm.model)
    try:
        generated = runtime.greedy_decode(model, tokenizer, prefix, eval_variant=target, context={})
        ids = generated['generated_token_ids']
        eos = int(tokenizer.eos_token_id)
        answer_ids = ids[:-1] if ids and ids[-1] == eos else ids[:]
        if eos in answer_ids:
            raise ValueError('unexpected EOS before generation ended')
        observer.track_generation = False
        full = prefix
        if answer_ids:
            answer = torch.tensor([answer_ids], dtype=torch.long, device=prefix.device)
            full = torch.cat((prefix, lm.get_input_embeddings()(answer)), dim=1)
        # Includes the last generated non-EOS token, even at the 300-token cap.
        # This pass cannot change the saved generated IDs or the official answer.
        output = lm(inputs_embeds=full, attention_mask=None, labels=None, use_cache=False)
        del output
        regions = region_positions(text_input['input_ids'][0].tolist(),
            text_input['attention_mask'][0].tolist(), len(answer_ids), set(tokenizer.all_special_ids))
        repeats = []
        for repeat in (2, 3):
            values = observer.last[repeat]
            if len(values) != full.shape[1]:
                raise ValueError('incomplete final gate capture')
            differences = [abs(values[p]-v) for p, v in observer.reference[repeat].items()]
            parity = all(abs(values[p]-v) <= POLICY['parity_atol']+POLICY['parity_rtol']*abs(v)
                         for p, v in observer.reference[repeat].items())
            repeats.append(dict(repeat=repeat, gate_values=values,
                regions={key: describe(values[p] for p in positions) for key, positions in regions.items()},
                causal_parity=dict(status='PASS' if parity else 'DIFFERENT',
                    compared_positions=len(differences), max_abs_difference=max(differences, default=0.))))
        generated.update(answer_token_ids_for_statistics=answer_ids,
            diagnostic_sequence_tokens=int(full.shape[1]), region_positions=regions, repeats=repeats,
            first_pass=dict(repeat=1, learned_gate=False, loop_bias=None),
            answer_statistics_policy='non_eos_generated_tokens_in_additional_causal_forward')
        return generated
    finally:
        observer.close()


def generate_diagnostic(loaded, sample):
    import torch
    model, tokenizer, device, text_encoder, _, audit, _ = loaded
    prompt = str(sample['prompt']).lower()
    text_input = text_encoder.tokenize(prompt, runtime.PROMPT_TOKENS)
    first, second = benchmark._fixed20_pair(loaded, sample)
    if (first.numel(), second.numel()) != (320000, 320000):
        raise ValueError('fixed20 audio halves differ')
    started = time.monotonic()
    with torch.inference_mode():
        device_text = {key: value.to(device) for key, value in text_input.items()}
        prefix, _, _ = runtime.generate_prefix_inference(model, dict(
            audio1=first.unsqueeze(0).to(device), audio2=second.unsqueeze(0).to(device), input=device_text),
            eval_variant=audit['eval_variant'], audit=audit)
        generated = diagnose_prefix(model, tokenizer, prefix, text_input, audit['eval_variant'])
    actual_input = dict(prompt_token_ids=text_input['input_ids'][0].tolist(),
        prompt_attention_mask=text_input['attention_mask'][0].tolist(),
        audio_half_sha256=[runtime.waveform_sha(first), runtime.waveform_sha(second)])
    generated.update(**actual_input, input_fingerprint_sha256=storage.object_sha(actual_input),
        prefix_shape=list(prefix.shape), prompt=prompt, generation_contract=runtime.protocol_for(audit['eval_variant']),
        audio_policy='fixed20_center_crop_or_right_pad_then_split10', generation_seconds=time.monotonic()-started)
    return generated


def aggregate(rows):
    result = []
    for repeat in (2, 3):
        for region in REGIONS:
            pooled, means = [], []
            for row in rows:
                generation = row['generation']
                entry = next(r for r in generation['repeats'] if r['repeat'] == repeat)
                values = [entry['gate_values'][p] for p in generation['region_positions'][region]]
                pooled.extend(values)
                if values:
                    means.append(describe(values)['mean'])
            result.append(dict(repeat=repeat, region=region, pooled_tokens=describe(pooled),
                per_question_means=describe(means), questions_total=len(rows), questions_nonempty=len(means)))
    return result


def write_csv(path, rows, fields):
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def export(args, rows, bias):
    summary = dict(target=args.eval_variant, checkpoint=str(args.checkpoint), samples=len(rows),
        policy=POLICY, first_pass=bias['first_pass'], gate_summary=aggregate(rows), loop_bias=bias)
    storage.write_json(args.output_dir/'gate_summary.json', summary)
    flat = [dict(target=args.eval_variant, repeat=r['repeat'], region=r['region'],
        **r['pooled_tokens'], questions_nonempty=r['questions_nonempty'],
        equal_question_mean=r['per_question_means']['mean']) for r in summary['gate_summary']]
    write_csv(args.output_dir/'gate_summary.csv', flat,
        ['target', 'repeat', 'region', 'count', 'mean', 'median', 'min', 'max', 'questions_nonempty', 'equal_question_mean'])
    per_sample = [dict(row_index=row['row_index'], id=row['id'], repeat=r['repeat'], region=region,
                      **r['regions'][region])
                  for row in rows for r in row['generation']['repeats'] for region in REGIONS]
    write_csv(args.output_dir/'per_sample_gates.csv', per_sample,
              ['row_index', 'id', 'repeat', 'region', 'count', 'mean', 'median', 'min', 'max'])
    storage.write_json(args.output_dir/'loop_bias.json', bias)
    write_csv(args.output_dir/'loop_bias.csv', [{k: v for k, v in r.items() if k != 'values'} for r in bias['repeats']],
              ['repeat', 'count', 'mean', 'median', 'min', 'max', 'mean_abs', 'max_abs', 'l2', 'rms'])
    return summary


def run(args):
    records = benchmark.mmar.load_mmar_records(args.metadata_json)
    if len(records) < SAMPLE_COUNT:
        raise ValueError('MMAR metadata contains fewer than20 records')
    selected = records[:SAMPLE_COUNT]
    samples = [benchmark._prepare_mmar(r, i, args.audio_root) for i, r in enumerate(selected)]
    if any(not Path(s['audio_path_resolved']).is_file() for s in samples):
        raise FileNotFoundError('missing audio in MMAR first20')
    # These fingerprints identify diagnostic output only. No training SHA admission.
    runtime.read_checkpoint(args)
    identity = dict(task='mmar20_gate_diagnostics', target=args.eval_variant, checkpoint=str(args.checkpoint),
        checkpoint_sha256=runtime.sha256_file(args.checkpoint), runtime_sha256=runtime.sha256_file(args.runtime_config),
        model_dir=str(args.model_dir), metadata=str(args.metadata_json), selected_records=selected,
        audio_root=str(args.audio_root), code=runtime.evaluation_sources(args.eval_variant),
        policy=POLICY, generation=runtime.protocol_for(args.eval_variant), training_sha_gate=False)
    with storage.output_lock(args.output_dir):
        storage.claim_output(args.output_dir, identity)
        path = args.output_dir/'samples.jsonl'
        rows = storage.recover_jsonl(path)
        if len(rows) > SAMPLE_COUNT:
            raise ValueError('too many saved diagnostic rows')
        for i, row in enumerate(rows):
            content = {k: v for k, v in row.items() if k != 'content_sha256'}
            if (row.get('row_index') != i or row.get('official_record') != selected[i]
                    or row.get('content_sha256') != storage.object_sha(content)):
                raise ValueError(f'saved diagnostic row differs: {i}')
        loaded = runtime.load_runtime(args)
        bias = loop_bias_report(loaded[0].caption_decoder.lm.model)
        report = dict(status='RUNNING', target=args.eval_variant, checkpoint=str(args.checkpoint),
                      expected_rows=SAMPLE_COUNT, completed_rows=len(rows), policy=POLICY)
        storage.write_json(args.output_dir/'diagnostic_report.json', report)
        try:
            for i in range(len(rows), SAMPLE_COUNT):
                sample = samples[i]
                generation = generate_diagnostic(loaded, sample)
                row = dict(row_index=i, id=sample['id'], official_record=selected[i],
                    audio_path=sample['audio_path_resolved'], question=sample['question'], choices=sample['choices'],
                    ground_truth_answer=sample['answer'], generation=generation)
                row['content_sha256'] = storage.object_sha(row)
                storage.GenerationStore.append_line(path, row)
                rows.append(row)
                report['completed_rows'] = len(rows)
                storage.write_json(args.output_dir/'diagnostic_report.json', report)
                print(json.dumps(dict(target=args.eval_variant, completed=len(rows), total=SAMPLE_COUNT)), flush=True)
            export(args, rows, bias)
            differences = [dict(row_index=row['row_index'], repeat=r['repeat'], **r['causal_parity'])
                           for row in rows for r in row['generation']['repeats'] if r['causal_parity']['status'] != 'PASS']
            report.update(status='PASS', causal_parity=dict(status='PASS' if not differences else 'DIFFERENT',
                differences=differences), model_audit=loaded[5], official_scoring='NOT_RUN_DIAGNOSTIC_SUBSET')
        except Exception:
            report.update(status='FAILED', error=traceback.format_exc(), model_audit=loaded[5])
            raise
        finally:
            storage.write_json(args.output_dir/'diagnostic_report.json', report)
        return report


def main(argv=None):
    args = arguments.parse_args('diagnostic', argv)
    if args.check_args:
        print(json.dumps(arguments.printable(args)))
        return 0
    report = run(args)
    print(json.dumps(dict(status=report['status'], output_dir=str(args.output_dir))), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
