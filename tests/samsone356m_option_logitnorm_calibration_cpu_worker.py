"""Fresh startup boundary only; CUDA/model interfaces are explicit fixtures."""
import builtins
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root/'code/RSmol'))
    from samsone356m_s2_option_logitnorm_calibration import admission, inputs, io, runtime, worker
    config = io.read(sys.argv[1]); binding = config['binding']
    folder = Path(config['arguments']['output_dir'])
    env = SimpleNamespace(status='fixture')
    fake = SimpleNamespace(set_num_threads=lambda _: None, manual_seed=lambda _: None,
        cuda=SimpleNamespace(manual_seed_all=lambda _:None, is_available=lambda:True, device_count=lambda:1,
            get_device_properties=lambda _:SimpleNamespace(uuid='EXPLICIT_GPU_STARTUP_FIXTURE'),
            max_memory_allocated=lambda _:0),
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace()),cudnn=SimpleNamespace()))
    imported = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'torch':
            assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-startup-fixture'
            (folder/'fixture_bound_before_torch').write_text('PASS')
            return fake
        return imported(name, *args, **kwargs)
    class Engine:
        instance = SimpleNamespace(model=object())
        def verify(self): pass
    def construct(a, device):
        assert device == 'cuda:0' and 'torch' not in sys.modules
        return Engine(), {'state_sha256':'model_fixture'}
    from samsone_stage1 import environment
    result = dict(rows=1000, exits=3000, scientific_status='READY', questions_sha256='fixture',
        progress_sha256='fixture', artifact_inventory_sha256='fixture')
    with patch('builtins.__import__',side_effect=importing), patch.object(runtime,'construct',side_effect=construct), \
         patch.object(runtime,'state_digest',return_value='model_fixture'), \
         patch.object(admission,'identity',return_value=binding), \
         patch.object(inputs,'verify_sources'), patch.object(environment,'check',return_value={'status':'ENVIRONMENT_READY'}), \
         patch.object(worker,'run_samples',return_value=result):
        return worker.main(['--config',sys.argv[1]])


if __name__ == '__main__': raise SystemExit(main())
