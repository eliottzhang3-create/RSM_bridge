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


def startup_main():
    """Exercise real worker.main and disk identity gate, with explicit GPU/model stubs."""
    import builtins
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'code/RSmol'))
    from samsone_stage1 import common
    from samsone356m_layer_reversion import arguments, admission, runtime, worker, config
    path, rank, changed = Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == 'changed'
    fixture = json.loads(path.read_text(encoding='utf-8'))
    a = arguments.parse(fixture['argv'])
    model = fixture['model']
    # Re-create the actual in-memory HF config representation after transport.
    for name in ('text_config', 'whisper_config'):
        model[name]['id2label'] = {int(k): v for k,v in model[name]['id2label'].items()}
    if changed:
        model['checkpoint_sha256'] = 'explicit_wrong_checkpoint'
    marker = a.output_dir/'ranks'/f'rank{rank:02d}'/'conditions_entered.json'
    def conditions(*args):
        common.write_json(marker, dict(explicit_fixture=True))
        return [dict(condition=c['id'],status='PASS') for c in config.conditions(a.target)[rank::4]]
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
        device_count=lambda:1, get_device_properties=lambda i:types.SimpleNamespace(uuid=f'FIXTURE_GPU_{rank}')))
    original = builtins.__import__
    def importing(name, *args, **kw):
        return fake_torch if name == 'torch' else original(name, *args, **kw)
    import os
    def construct(_a, device):
        if os.environ['CUDA_VISIBLE_DEVICES'] != str(rank) or device != 'cuda:0':
            raise AssertionError('binding order/device differs')
        return object(),model,object()
    with patch.dict(os.environ,dict(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='4',
                                   LOCAL_WORLD_SIZE='4',CUDA_VISIBLE_DEVICES='0,1,2,3')), \
         patch.object(admission,'prepare',return_value=fixture['prepared']), \
         patch.object(runtime,'construct',side_effect=construct), \
         patch.object(worker,'run_conditions',side_effect=conditions), \
         patch('builtins.__import__',side_effect=importing):
        return worker.main(fixture['argv'])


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
    if len(sys.argv) > 1 and sys.argv[1] == 'startup':
        raise SystemExit(startup_main())
    main()
