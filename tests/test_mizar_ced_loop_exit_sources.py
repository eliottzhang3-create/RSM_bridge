"""Regression for deleted live training routes: exact bundled source restoration."""
import copy
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mizar_ced_loop_exit_analysis import config, dataset, storage, training_sources, worker


def contract_module(target):
    path = config.binding(target)['route_root']/'contract.py'
    definition = importlib.util.spec_from_file_location('_bundled_contract_test_'+target, path)
    module = importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    return module


class BundledSourceTests(unittest.TestCase):
    def test_all94_files_and_original_contract_digests_match(self):
        value = training_sources.verify()
        self.assertEqual(len(value['files']), 94)
        for target in config.TARGETS:
            contract = contract_module(target)
            profile = value['targets'][target]
            self.assertEqual(contract.code_digest(), profile['training_code_sha256'])
            self.assertEqual(contract.ROUTE, profile['route_variant'])
            if target != 'base':
                name = 'recursive_model_5_10x2_5_mesh' if target == 'mesh' else 'recursive_model_5_10_5'
                self.assertEqual(contract.recursive_model_source_sha256(),
                                 value['files']['code/RSmol/'+name+'.py']['sha256'])

    def test_new_default_is_bundled_and_all_targets_have_identical_analysis_sources(self):
        values = []
        for name in config.TARGETS:
            spec = config.binding(name)
            self.assertTrue(spec['route_root'].is_relative_to(config.PACKAGE/'training_snapshot'))
            values.append(worker.sources(spec))
        self.assertEqual(values[0], values[1])
        self.assertEqual(values[0], values[2])

    def fake_server(self, root, target):
        args = worker.parser().parse_args(['--target', target, '--mmau-dir', str(root/'mmau'),
                                         '--mmar-dir', str(root/'mmar')])
        spec = config.binding(target)
        spec['checkpoint'].parent.mkdir(parents=True, exist_ok=True)
        spec['checkpoint'].write_bytes(b'not-a-real-checkpoint-preflight-existence-only')
        profile = training_sources.manifest()['targets'][target]
        contract = {'route': profile['route_variant'], 'code_sha256': profile['training_code_sha256']}
        if target != 'base':
            name = 'recursive_model_5_10x2_5_mesh' if target == 'mesh' else 'recursive_model_5_10_5'
            contract['recursive_model_source_sha256'] = training_sources.manifest()['files']['code/RSmol/'+name+'.py']['sha256']
        runtime = {'mode': 'formal', 'route': profile['route_variant'], 'contract': contract,
                   'contract_sha256': storage.digest(contract)}
        storage.write_json(spec['runtime_config'], runtime)
        for benchmark in ('mmau', 'mmar'):
            a = dataset.paths(args, benchmark)
            for path in [a.metadata_json, a.evaluation_script, *([a.parquet] if benchmark == 'mmau' else [])]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'preflight-only-fixture')
        return args, spec, runtime

    def test_user_missing_live_route_case_passes_cpu_preflight_without_git(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, 'REMOTE', Path(tmp)), \
                patch('subprocess.run', side_effect=AssertionError('server must not need Git history')), \
                patch('subprocess.check_output', side_effect=AssertionError('server must not need Git history')):
            for target in config.TARGETS:
                args, spec, _ = self.fake_server(Path(tmp), target)
                actual = worker.preflight(args)
                self.assertEqual(actual['route_root'], spec['route_root'])
                self.assertTrue((actual['route_root']/'models/mellow.py').is_file())

    def test_runtime_and_source_identity_still_reject_wrong_hashes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, 'REMOTE', Path(tmp)):
            for target in config.TARGETS:
                args, spec, runtime = self.fake_server(Path(tmp), target)
                broken = copy.deepcopy(runtime)
                broken['contract']['code_sha256'] = '0'*64
                broken['contract_sha256'] = storage.digest(broken['contract'])
                storage.write_json(spec['runtime_config'], broken)
                with self.assertRaisesRegex(ValueError, 'training source identity mismatch'):
                    worker.preflight(args)
                if target != 'base':
                    broken = copy.deepcopy(runtime)
                    broken['contract']['recursive_model_source_sha256'] = '0'*64
                    broken['contract_sha256'] = storage.digest(broken['contract'])
                    storage.write_json(spec['runtime_config'], broken)
                    with self.assertRaisesRegex(ValueError, 'shared decoder differs'):
                        worker.preflight(args)

    def test_snapshot_tampering_extra_files_and_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = Path(tmp)/'training_snapshot'
            shutil.copytree(training_sources.SNAPSHOT, snapshot, ignore=shutil.ignore_patterns('__pycache__'))
            with patch.object(training_sources, 'SNAPSHOT', snapshot):
                manifest = training_sources.verify()
                target = manifest['targets']['base']
                path = snapshot/target['route_relative']/'contract.py'
                original = path.read_bytes()
                path.write_bytes(original.replace(b'\n', b'\r\n'))
                training_sources.verify()
                path.write_bytes(original+b'\n# changed source\n')
                with self.assertRaisesRegex(ValueError, 'bundled training source differs'):
                    training_sources.verify()
                path.write_bytes(original)
                (path.parent/'unexpected.py').write_text('# unexpected executable source\n')
                with self.assertRaisesRegex(ValueError, 'missing or extra files'):
                    training_sources.verify()


if __name__ == '__main__':
    unittest.main()
