"""Independent metrics, complete condition inventories, checked arrays and durable resume."""
import json
import math
from pathlib import Path
from samsone_stage1 import common
from samsone_eval.storage import recover, append_line, output_lock, claim_output
from samsone356m_mesh_mmar_analysis.storage import immutable_json, save_arrays, load_arrays
from samsone356m_mesh_second_loop.storage import validate_decision, logsumexp
from .configuration import ROUTERS

FILES = ('run_config.json', 'input_catalog.json', 'prompts.json', 'query_plan.json', 'view_plan.json',
         'audio_plan.json', 'model_audit.json', 'analysis_report.json', 'questions.jsonl', 'progress.jsonl')


def finite_tree(v):
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError('nonfinite serialized diagnostic')
    if isinstance(v, dict):
        for value in v.values():
            finite_tree(value)
    if isinstance(v, (list, tuple)):
        for value in v:
            finite_tree(value)


def validate(config, item, row, task, directory=None):
    if (item.get('id') != row['id'] or item.get('row_index') != row['row_index'] or item.get('sample_sha256') != common.sha(row)
            or item.get('record_sha256') != common.sha({k: v for k, v in item.items() if k != 'record_sha256'})):
        raise ValueError('question identity/checksum differs')
    variant, audio = config.TASKS[task]
    inventory = config.inventory(task, row)
    if set(item.get('decisions', {})) != set(inventory):
        raise ValueError('missing/extra experiment conditions')
    for name, d in item['decisions'].items():
        meta = inventory[name]
        order = meta['order']
        validate_decision(d, row, order)
        z = d['candidate_logits']
        lse = logsumexp(z)
        if (abs(d['candidate_logsumexp']-lse) > 1e-9
                or abs(d['log_letter_mass']-lse+d['vocab_logsumexp']) > 1e-9
                or abs(d['letter_mass']-math.exp(d['log_letter_mass'])) > 1e-10
                or d['content_aligned_logits'] != [z[order.index(j)] for j in range(len(order))]):
            raise ValueError('full-vocabulary normalization/content alignment differs')
        if meta['kind'] == 'baseline':
            layers = list(range(32))
        elif meta['kind'] in ('attention', 'ca'):
            layers = list(range(13, 32))
        else:
            layers = list(range(28, 32))
        expected = dict(branch_layers=layers, logical_blocks=meta['logical'], kind=meta['kind'],
                        final_norm_calls=1, full_sequence=True, cache_slots=0)
        if d.get('trajectory') != expected:
            raise ValueError('branch/exit trajectory differs')
    shifts = [0] if config.BENCHMARK == 'mmar' else range(len(row['choices']))
    if set(item.get('views', {})) != {f'r{s:02d}' for s in shifts}:
        raise ValueError('input view inventory differs')
    for shift in shifts:
        view = item['views'][f'r{shift:02d}']
        n = len(row['choices'])
        if view['order'] != list(range(shift, n))+list(range(shift)) or not view['prefix_sha256'] or not view['description_sha256']:
            raise ValueError('view input proof missing')
        audit = view['audit']
        if config.BENCHMARK == 'mmar' or variant == 'mesh':
            expected = dict(block_calls=28, layer_trace=list(range(28)), router_trace=list(ROUTERS),
                            final_norm_calls=0, cache_slots=0, full_sequence_coda=True)
            if audit.get('first_trace') != expected:
                raise ValueError('first-Core/router actual execution differs')
        if config.BENCHMARK == 'mmar':
            aliases = config.protocol()['aliases'].get(variant, {})
            for alias, base in aliases.items():
                original = item['decisions']['r00/'+base]
                saved = dict(item['decisions']['r00/'+alias])
                if saved.pop('alias_of', None) != base or saved != original:
                    raise ValueError('body-last injection-support alias differs')
            if set(audit['branches']) != set(config.CONDITIONS)-{'Early'}:
                raise ValueError('CA branch audit incomplete')
            for name, branch in audit['branches'].items():
                if name not in aliases:
                    if not branch.get('native50_unchanged') or not branch.get('router_weights_shared') or not branch.get('first_core_reused'):
                        raise ValueError('CA branch violated fixed-native-path contract')
        elif variant == 'mesh':
            primary = audio == 'correct' and shift == 0
            if set(audit['mechanisms']) != (set(config.EDGES) if primary else set()):
                raise ValueError('MMAU mechanism coverage differs')
            for name, detail in audit['mechanisms'].items():
                if (detail['query'], detail['key']) != tuple(config.EDGES[name]) or detail['blocked_edges'] <= 0 or not detail['all_heads'] or detail['loop'] != 2:
                    raise ValueError('attention edge direction/scope differs')
    if item.get('audio') != audio or item['input_provenance'].get('silence') != (audio == 'silence'):
        raise ValueError('whole-audio condition provenance differs')
    artifacts = item.get('artifacts', [])
    requires_routers = config.BENCHMARK == 'mmar' or (variant == 'mesh' and audio == 'correct')
    if bool(artifacts) != requires_routers:
        raise ValueError('router artifact inventory differs')
    if directory is not None:
        for artifact in artifacts:
            arrays = load_arrays(directory, artifact)
            import numpy as np
            probabilities = arrays['router_probabilities']
            geometry = item['views']['r00']['audit'].get('normal_geometry', item['views']['r00']['audit'].get('geometry'))
            length = sum(len(geometry['region_positions'][r]) for r in ('sep1', 'audio', 'sep2', 'question', 'options', 'answer', 'format'))
            if probabilities.shape != (6, length, 5):
                raise ValueError('router token array dimensions differ')
            if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(-1), 1, atol=2e-6, rtol=2e-6):
                raise ValueError('invalid serialized router probabilities')
            for array in arrays.values():
                if not np.isfinite(array).all():
                    raise ValueError('nonfinite returned array')
    finite_tree(item)
    json.dumps(item, allow_nan=False)


class Journal:
    def __init__(self, config, directory, rows, task):
        self.config, self.directory, self.catalog, self.task = config, directory, rows, task
        self.path, self.progress = directory/'questions.jsonl', directory/'progress.jsonl'
        self.rows = recover(self.path)
        if len(self.rows) > len(rows):
            raise ValueError('too many resumed rows')
        for q, r in zip(self.rows, rows):
            validate(config, q, r, task, directory)
        events = recover(self.progress)
        wanted = [self.event(q) for q in self.rows]
        if events != wanted[:len(events)] or len(events) > len(wanted):
            raise ValueError('progress conflicts with durable rows')
        for e in wanted[len(events):]:
            append_line(self.progress, e)

    @staticmethod
    def event(q):
        return dict(row_index=q['row_index'], id=q['id'], record_sha256=q['record_sha256'])

    def append(self, item):
        if len(self.rows) >= len(self.catalog):
            raise ValueError('journal complete')
        item = {k: v for k, v in item.items() if k != 'record_sha256'}
        item['record_sha256'] = common.sha(item)
        validate(self.config, item, self.catalog[len(self.rows)], self.task, self.directory)
        append_line(self.path, item)
        self.rows.append(item)
        append_line(self.progress, self.event(item))


def complete(config, directory, task):
    directory = Path(directory)
    docs = {name: json.loads((directory/name).read_text(encoding='utf-8')) for name in FILES if name.endswith('.json')}
    cfg, report = docs['run_config.json'], docs['analysis_report.json']
    rows = docs['input_catalog.json']
    b = cfg['bindings']
    if (cfg['task'] != task or cfg['protocol'] != json.loads(json.dumps(config.protocol()))
            or cfg['model_spec'] != json.loads(json.dumps(config.MODELS[config.TASKS[task][0]]))
            or b != docs['model_audit.json']['bindings'] or b['checkpoint'] != docs['model_audit.json']['model']['checkpoint_sha256']
            or b['catalog'] != common.sha(rows)
            or b['prompts'] != common.sha(docs['prompts.json']) or b['views'] != common.sha(docs['view_plan.json'])
            or b['audio_plan'] != common.sha(docs['audio_plan.json']) or len(rows) != 1000
            or report.get('status') != 'PASS' or report['identity_sha256'] != common.sha(cfg)
            or cfg['execution'].get('smoke_rows', 0) != 0 or report.get('smoke_only') is not False
            or report.get('requested_rows') != 1000
            or report.get('model_state_unchanged') is not True
            or report.get('questions_sha256') != common.file_sha(directory/'questions.jsonl')):
        raise ValueError('incomplete/changed output binding')
    if config.BENCHMARK == 'mmar':
        queries = docs['query_plan.json']
        expected = [dict(row_index=r['row_index'], shift=0, description=common.sha(d), query=common.sha(q))
                    for r, d, q in zip(rows, docs['prompts.json'], queries)]
        if len(queries) != len(rows) or expected != docs['view_plan.json']:
            raise ValueError('saved CA query plan differs')
    events, count, artifact_paths = [], 0, []
    planned_views = {(v['row_index'], v['shift']): v for v in docs['view_plan.json']}
    variant, audio = config.TASKS[task]
    plan = docs['audio_plan.json']
    with (directory/'questions.jsonl').open(encoding='utf-8') as stream:
        for i, row in enumerate(rows):
            line = stream.readline()
            if not line.endswith('\n'):
                raise ValueError('missing/partial completed question')
            q = json.loads(line)
            validate(config, q, row, task, directory)
            expected_index = plan[i]['donor_row'] if audio == 'donor' else i
            provenance = q['input_provenance']
            for key in ('encoded_sha256', 'valid_samples', 'audio_relative', 'source_group', 'source_fold'):
                if provenance.get(key) != plan[expected_index][key]:
                    raise ValueError('actual audio differs from sealed plan: '+key)
            if provenance.get('input_row') != expected_index or provenance.get('target_row') != i:
                raise ValueError('actual target/donor row differs')
            if config.BENCHMARK == 'mmar':
                donor_index = plan[i]['donor_row']
                donor = provenance.get('CA_donor', {})
                if (donor.get('donor_row') != donor_index or donor.get('native50_replaced') is not False
                        or donor.get('encoded_sha256') != plan[donor_index]['encoded_sha256']
                        or donor.get('valid_samples') != plan[donor_index]['valid_samples']):
                    raise ValueError('CA-only donor branch provenance differs')
            for view_name, view in q['views'].items():
                shift = int(view_name[1:])
                expected_view = planned_views.get((i, shift))
                if expected_view is None or view['description_sha256'] != expected_view['description']:
                    raise ValueError('actual view differs from CPU-admitted BPE')
                if config.BENCHMARK == 'mmar' and view.get('query_sha256') != docs['query_plan.json'][i]['sha256']:
                    raise ValueError('actual CA query differs from CPU admission')
            events.append(Journal.event(q))
            count += len(q['decisions'])
            artifact_paths += [a['path'] for a in q.get('artifacts', [])]
            if i in (0, 1, 2, len(rows)-1) and 'native_full' not in q['views']['r00']['audit']['validation']:
                raise ValueError('required native reference missing')
        if stream.readline():
            raise ValueError('extra question rows')
    if ([json.loads(l) for l in (directory/'progress.jsonl').read_text(encoding='utf-8').splitlines()] != events
            or report['rows_completed'] != len(rows) or report['decisions_completed'] != count
            or report['expected_decisions'] != sum(len(config.inventory(task, r)) for r in rows)):
        raise ValueError('final progress/decision coverage differs')
    return cfg, report, artifact_paths
