"""Read-only, model-free explanations of saved output binding failures."""
import json
from pathlib import Path
from samsone_stage1 import common

JSON_FILES = ('run_config.json', 'input_catalog.json', 'prompts.json', 'query_plan.json',
              'view_plan.json', 'audio_plan.json', 'model_audit.json', 'analysis_report.json')


def json_value(value):
    return json.loads(json.dumps(value))


def difference_paths(saved, current, path='', limit=24):
    if saved == current:
        return []
    if isinstance(saved, dict) and isinstance(current, dict):
        out = []
        for key in sorted(set(saved)|set(current)):
            location = path+'.'+key if path else key
            if key not in saved:
                out.append(dict(field=location, reason='missing_in_saved'))
            elif key not in current:
                out.append(dict(field=location, reason='extra_in_saved'))
            else:
                out.extend(difference_paths(saved[key], current[key], location, limit-len(out)))
            if len(out) >= limit:
                break
        return out[:limit]
    return [dict(field=path, saved=saved, expected=current)]


def header_issues(config, directory, task, docs):
    """Same formal header predicates as the inherited pack, with field names.

    Additional completion/coverage findings are diagnostics; no record is
    edited or promoted to PASS by this function.
    """
    directory = Path(directory)
    cfg, report = docs['run_config.json'], docs['analysis_report.json']
    audit = docs['model_audit.json']
    rows = docs['input_catalog.json']
    bindings = cfg.get('bindings', {})
    issues = []

    def check(field, saved, expected, identity=False):
        if identity:
            equal = saved is expected
        else:
            equal = saved == expected
        if not equal:
            if isinstance(saved, dict) and isinstance(expected, dict):
                issues.extend(difference_paths(saved, expected, field))
            else:
                issues.append(dict(field=field, saved=saved, expected=expected))

    check('run_config.task', cfg.get('task'), task)
    check('run_config.protocol', cfg.get('protocol'), json_value(config.protocol()))
    check('run_config.model_spec', cfg.get('model_spec'), json_value(config.MODELS[config.TASKS[task][0]]))
    check('model_audit.bindings', audit.get('bindings'), bindings)
    check('bindings.checkpoint', bindings.get('checkpoint'), audit.get('model', {}).get('checkpoint_sha256'))
    for key, name in (('catalog', 'input_catalog.json'), ('prompts', 'prompts.json'),
                      ('views', 'view_plan.json'), ('audio_plan', 'audio_plan.json')):
        check('bindings.'+key, bindings.get(key), common.sha(docs[name]))
    check('input_catalog.rows', len(rows), 1000)
    check('analysis_report.status', report.get('status'), 'PASS')
    check('analysis_report.identity_sha256', report.get('identity_sha256'), common.sha(cfg))
    check('run_config.execution.smoke_rows', cfg.get('execution', {}).get('smoke_rows', 0), 0)
    check('analysis_report.smoke_only', report.get('smoke_only'), False, identity=True)
    check('analysis_report.requested_rows', report.get('requested_rows'), 1000)
    check('analysis_report.model_state_unchanged', report.get('model_state_unchanged'), True, identity=True)
    questions = directory/'questions.jsonl'
    if questions.is_file():
        check('analysis_report.questions_sha256', report.get('questions_sha256'), common.file_sha(questions))
    else:
        issues.append(dict(field='questions.jsonl', reason='missing_file', path=str(questions)))
    return issues


def diagnose(config, root, tasks):
    result = dict(status='HEADERS_PASS', read_only=True, inference_executed=False,
                  scope='header identity plus counts and recorded worker errors; full row/array audit remains in pack', tasks={})
    for task in tasks:
        variant, _ = config.TASKS[task]
        directory = Path(root)/task/config.MODELS[variant]['run']/'step-4264'
        entry = dict(directory=str(directory), issues=[])
        docs = {}
        for name in JSON_FILES:
            try:
                docs[name] = json.loads((directory/name).read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                entry['issues'].append(dict(field=name, error=repr(exc)))
        if len(docs) == len(JSON_FILES):
            try:
                entry['issues'].extend(header_issues(config, directory, task, docs))
                cfg, report = docs['run_config.json'], docs['analysis_report.json']
                rows = docs['input_catalog.json']
                expected_decisions = sum(len(config.inventory(task, row)) for row in rows)
                for key, expected in (('rows_completed', len(rows)), ('decisions_completed', expected_decisions),
                                      ('expected_decisions', expected_decisions)):
                    if report.get(key) != expected:
                        entry['issues'].append(dict(field='analysis_report.'+key, saved=report.get(key), expected=expected))
                entry['summary'] = {key: report.get(key) for key in ('status', 'rows_completed', 'requested_rows',
                    'decisions_completed', 'expected_decisions', 'model_state_unchanged', 'numerical_review_required')}
                entry['summary']['runtime'] = cfg.get('model_spec', {}).get('runtime')
                entry['summary']['saved_source_sha256'] = cfg.get('bindings', {}).get('source')
                for key in ('error', 'traceback', 'seconds'):
                    if key in report:
                        entry[key] = report[key]
            except (KeyError, TypeError, ValueError) as exc:
                entry['issues'].append(dict(field='diagnostic', error=repr(exc)))
        entry['status'] = 'MISMATCH' if entry['issues'] else 'HEADERS_PASS'
        result['tasks'][task] = entry
        if entry['issues']:
            result['status'] = 'MISMATCH'
    return result
