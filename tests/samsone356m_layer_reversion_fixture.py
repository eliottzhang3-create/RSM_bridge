"""Explicit CPU process fixture; NEVER used by production entry points."""
import contextlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch


class FixtureBank:
    def __init__(self, audit):
        self.audit, self.current = audit, None

    @contextlib.contextmanager
    def condition(self, condition):
        if self.current is not None:
            raise AssertionError('condition leaked across experiments')
        self.current = condition
        try:
            yield dict(self.audit, condition=condition, selected_equal_donor=True,
                       unselected_equal_trained=True, protected_unchanged=True)
        finally:
            self.current = None


def generation(prompt, condition='baseline'):
    index = int(prompt.split('question ')[1].split('?')[0])
    text = ('a) red', '', 'red blue', 'b) blue')[index % 4]
    if condition == 'w4_L01_04' and index % 4 == 0:
        text = ''
    if condition == 'w8_L25_32' and index % 4 == 1:
        text = 'red'
    return dict(generated_text=text, generated_token_ids=[3,0], prompt_token_ids=[7,8],
                prefix={'shape':[1,60,16], 'sha256':'explicit_fixture_prefix'}, stop_reason='eos_token')


def main():
    from validate_samsone356m_layer_reversion import bootstrap
    bootstrap()
    from samsone_stage1 import common
    common.offline(); common.vendor()
    from samsone356m_layer_reversion import arguments, benchmark, worker
    path, rank, repeat = Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3]))
    fixture = json.loads(path.read_text(encoding='utf-8'))
    a = arguments.parse(fixture['argv'])
    bank = FixtureBank(fixture['binding']['layer_bank'])
    calls = 0
    def generate(_instance, _paths, prompt, observers=True, verify_cache=False):
        nonlocal calls
        calls += 1
        if repeat:
            raise AssertionError('completed condition regenerated')
        value = generation(prompt, bank.current['id'])
        if verify_cache:
            value['cache_reference'] = {'status':'PASS', 'fixture':True}
        return value
    prepared = (fixture['records'], {}, fixture['catalog'], fixture['key'], {}, {})
    # Durability is tested separately with real fsync; skip 110000 fsyncs in the bulk fixture.
    with patch.object(benchmark.runtime, 'generate', side_effect=generate), patch('os.fsync'):
        conditions = worker.run_conditions(a, rank, object(), {}, bank, prepared, fixture['binding'])
    if bank.current is not None:
        raise AssertionError('baseline not restored')
    common.write_json(a.output_dir/'ranks'/f'rank{rank:02d}'/'worker_report.json',
                      dict(status='PASS', rank=rank, gpu_uuid=f'EXPLICIT_CPU_GPU_FIXTURE_{rank}',
                           conditions=conditions, experiment_sha256=common.sha(fixture['binding']), calls=calls))


if __name__ == '__main__':
    main()
