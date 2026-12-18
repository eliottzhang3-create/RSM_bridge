"""Login-node regressions in isolated Python without any site-packages.

Production assets and vc are never accessed: runtime metadata/file-existence
fixtures exercise the real preflight; only the final vc process is mocked.
"""
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = '''
import importlib.abc
import sys
class NoNumericalPackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'numpy', 'torch', 'transformers', 'torchaudio', 'soundfile',
            'pyarrow', 'safetensors', 'pandas'
        }:
            raise AssertionError('login node attempted numerical import: '+fullname)
sys.meta_path.insert(0, NoNumericalPackages())
sys.path.insert(0, sys.argv.pop(1))
'''


class StdlibSubmissionTests(unittest.TestCase):
    def isolated(self, script, *args):
        result = subprocess.run([sys.executable, '-X', 'utf8', '-I', '-S', '-B', '-c',
            textwrap.dedent(BOOTSTRAP)+textwrap.dedent(script), str(ROOT/'code/RSmol'), *args],
            cwd=ROOT/'tests', capture_output=True, text=True, encoding='utf-8', timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout+'\n'+result.stderr)
        return result.stdout

    def test_real_module_help_and_check_args_without_site_packages(self):
        script = '''
        import runpy
        sys.argv = sys.argv[1:]
        runpy.run_module(sys.argv[0], run_name='__main__')
        '''
        for module in ('mizar_ced_native_slots_analysis.submit', 'mizar_ced_native_slots_analysis.worker'):
            with self.subTest(module=module, mode='help'):
                self.assertIn('--target', self.isolated(script, module, '--help'))
            with self.subTest(module=module, mode='check'):
                data = json.loads(self.isolated(script, module, '--check-args'))
                if module.endswith('.submit'):
                    self.assertEqual(data['targets_sequential'], ['mesh', 'recursive'])
                    cmd = data['vc_args']
                    self.assertEqual(cmd[cmd.index('-p')+1], 'pdgpu-3090')
                    self.assertEqual(cmd[cmd.index('-g')+1], '1')
                else:
                    self.assertEqual(data['arguments']['target'], 'all')

    def test_real_preflight_and_one_mocked_vc_without_numerical_imports(self):
        script = '''
        import contextlib, io, json, tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from mizar_ced_native_slots_analysis import config, submit, worker
        from mizar_ced_loop_exit_analysis import config as parent, dataset, storage, training_sources

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kwargs = ['--mmau-dir', str(root/'mmau'), '--mmar-dir', str(root/'mmar')]
            with patch.object(parent, 'REMOTE', root):
                sources = training_sources.manifest()
                for target in config.TARGETS:
                    spec = parent.binding(target)
                    spec['checkpoint'].parent.mkdir(parents=True, exist_ok=True)
                    spec['checkpoint'].write_bytes(b'EXISTENCE_ONLY_NOT_MODEL_WEIGHTS')
                    profile = sources['targets'][target]
                    name = 'recursive_model_5_10x2_5_mesh' if target == 'mesh' else 'recursive_model_5_10_5'
                    contract = {'route': profile['route_variant'], 'code_sha256': profile['training_code_sha256'],
                        'recursive_model_source_sha256': sources['files']['code/RSmol/'+name+'.py']['sha256']}
                    storage.write_json(spec['runtime_config'], {'mode': 'formal', 'route': profile['route_variant'],
                        'contract': contract, 'contract_sha256': storage.digest(contract)})
                args = worker.parser().parse_args(kwargs)
                for benchmark in ('mmau', 'mmar'):
                    paths = dataset.paths(args, benchmark)
                    for path in [paths.metadata_json, paths.evaluation_script,
                                 *([paths.parquet] if benchmark == 'mmau' else [])]:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(b'EXISTENCE_ONLY_NOT_DATASET')

                # Keep worker's genuine protected source root; redirect only
                # submit's log location to this temporary delivery fixture.
                submit_config = SimpleNamespace(ROOT=root/'submit', TARGETS=config.TARGETS,
                                                PROTOCOL=config.PROTOCOL)
                with patch.object(submit, 'config', submit_config), \
                        patch.object(submit.subprocess, 'run', return_value=SimpleNamespace(
                            returncode=0, stdout='explicit mock vc', stderr='')) as vc, \
                        contextlib.redirect_stdout(io.StringIO()):
                    assert submit.main(kwargs) == 0
                    assert vc.call_count == 1
                    invocation = vc.call_args.args[0]
                    assert invocation[invocation.index('-g')+1] == '1'
                    assert invocation[invocation.index('-p')+1] == 'pdgpu-3090'
                    report = storage.read_json(next((submit_config.ROOT/'log').glob('*.submission.json')))
                    assert report['status'] == 'SUBMITTED'
                    assert report['targets_sequential'] == ['mesh', 'recursive']

                    # Strict file checks still reject a missing target before vc.
                    parent.binding('mesh')['checkpoint'].unlink()
                    vc.reset_mock()
                    try:
                        submit.main(kwargs)
                    except FileNotFoundError:
                        pass
                    else:
                        raise AssertionError('missing checkpoint should fail preflight')
                    vc.assert_not_called()
            assert not any(name.split('.')[0] in {'numpy','torch','transformers','pyarrow'} for name in sys.modules)
        print('PASS_STDLIB_REAL_PREFLIGHT_MOCKED_SINGLE3090_VC')
        '''
        self.assertIn('PASS_STDLIB', self.isolated(script))


if __name__ == '__main__':
    unittest.main(verbosity=2)
