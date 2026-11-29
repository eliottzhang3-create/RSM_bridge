"""Pass unchanged generated strings to the original benchmark CLI scorer."""
import ast
import copy
import math
import re
import subprocess
import sys

from samsone_stage1 import common
from .arguments import ROWS


def prediction_key(path):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    keys = {n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'output_key' for t in n.targets)
            and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)}
    if len(keys) != 1 or not keys <= {'model_output', 'model_prediction', 'answer_prediction'}:
        raise ValueError(f'cannot identify official scorer output_key: {keys}')
    return next(iter(keys))


def materialize(records, rows, key, benchmark):
    from samsone_stage1.dataset import helpers
    mmau, _ = helpers()
    if len(rows) != ROWS or len(records) != ROWS:
        raise ValueError('official scoring requires 1000 completed generations')
    by_id = {row['sample']['id']: row['generation']['generated_text'] for row in rows}
    if len(by_id) != ROWS:
        raise ValueError('duplicate generated IDs')
    result = []
    for record in records:
        sample_id = mmau._official_id(record) if benchmark == 'mmau' else str(record['id'])
        if sample_id not in by_id:
            raise ValueError(f'missing generated ID: {sample_id}')
        item = copy.deepcopy(record)
        item[key] = by_id[sample_id]  # No label stripping, rewriting, or answer substitution.
        result.append(item)
    return result


def run(args, records, rows):
    key = prediction_key(args.evaluation_script)
    predictions = materialize(records, rows, key, args.benchmark)
    path = args.output_dir/('predictions_fixed_order.json' if args.benchmark == 'mmau' else 'predictions_official.json')
    common.write_json(path, predictions)
    command = [sys.executable, str(args.evaluation_script), '--input', str(path)]
    completed = subprocess.run(command, cwd=str(args.evaluation_script.parent),
                               capture_output=True, text=True, encoding='utf-8', errors='replace', check=False)
    log = args.output_dir/'official_evaluation.txt'
    log.write_text(f'command: {command!r}\nreturncode: {completed.returncode}\n\n'
                   f'STDOUT\n{completed.stdout}\nSTDERR\n{completed.stderr}', encoding='utf-8')
    scores = re.findall(r'Total Accuracy:\s*([0-9]+(?:\.[0-9]+)?)%\s+over\s+(\d+)\s+samples', completed.stdout)
    totals = re.findall(r'\bover\s+(\d+)\s+samples\b', completed.stdout)
    score = float(scores[-1][0]) if scores else None
    reported = int(scores[-1][1]) if scores else None
    passed = (completed.returncode == 0 and reported == ROWS and totals and int(totals[-1]) == ROWS
              and score is not None and math.isfinite(score) and 0 <= score <= 100)
    metrics = [dict(name=name.strip(), accuracy_percent=float(value), total=int(total))
               for name, value, total in re.findall(r'^([^\n]+?)\s*:\s*([0-9.]+)%\s+over\s+(\d+)\s+samples',
                                                    completed.stdout, re.MULTILINE)]
    return dict(status='PASS' if passed else 'FAILED', returncode=completed.returncode,
                prediction_key=key, prediction_path=str(path), official_scorer=str(args.evaluation_script),
                expected_rows=ROWS, reported_rows=reported, total_accuracy_percent=score,
                metrics=metrics, log_path=str(log), official_only=True,
                error=None if passed else 'Scorer failed or did not report valid accuracy over exactly 1000 samples')
