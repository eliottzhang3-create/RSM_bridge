"""Stage-one controls; model/codec fixtures are explicitly identified."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from samsone_stage1 import common, dataset, environment, preflight, probe, submit


class Controls(unittest.TestCase):
    def test_preview_is_asset_free_fp32_two_short_4090_jobs_and_quoted_paths(self):
        args = submit.parse_args(['all', '--check-args'])
        jobs = submit.planned(args)
        self.assertEqual([j.benchmark for j in jobs], ['mmau', 'mmar'])
        for j in jobs:
            self.assertEqual(j.dtype, 'float32')
            self.assertEqual(j.samples, 5)
            self.assertEqual(j.checkpoint.name, 'samsone_134m_model_bf16.ckpt')
            cmd = submit.command(j, 'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p', '-g', '-c', '-m', '-n')],
                             ['pdgpu-4090', '1', '8', '32G', '1'])
            self.assertLess(len(cmd[cmd.index('-j')+1]), 60)
        argv = submit.probe_argv(jobs[0])
        resolved = probe.parse_args(argv)
        self.assertEqual(resolved.output_dir, jobs[0].output_dir)
        one = submit.planned(submit.parse_args(['mmar', '--output-root', '/space dir/out',
                                              '--whisper-dir', '/space dir/whisper']))[0]
        import shlex
        self.assertIn('/space dir/whisper', shlex.split(submit.command(one, 'x')[-1]))
        with contextlib.redirect_stdout(io.StringIO()), patch.object(preflight, 'check', side_effect=AssertionError):
            self.assertEqual(submit.main(['all', '--check-args']), 0)

    def test_stage_one_rejects_full_size_and_ambiguous_all_overrides(self):
        for argv in (['--samples', '1000'], ['--samples', '0']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                probe.parse_args(argv)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            submit.parse_args(['all', '--metadata-json', '/one-task.json'])

    def test_missing_custom_whisper_configuration_reports_both_required_files(self):
        common.validate_whisper_reference(str(common.WHISPER_CONFIG_DIR))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'whisper-tiny-config'
            with self.assertRaises(FileNotFoundError) as caught:
                common.validate_whisper_reference(str(path))
            for text in ('config.json', 'preprocessor_config.json', 'Omit --whisper-dir'):
                self.assertIn(text, str(caught.exception))
            path.mkdir()
            (path/'config.json').write_text('{}')
            with self.assertRaises(FileNotFoundError) as caught:
                common.validate_whisper_reference(str(path))
            self.assertIn('preprocessor_config.json', str(caught.exception))

    def test_environment_reports_failed_soundfile_without_install_or_version_gate(self):
        real_import = environment.importlib.import_module
        def fake(name):
            if name == 'soundfile':
                raise ImportError('fixture: soundfile absent')
            if name in ('torch', 'transformers', 'numpy', 'torchaudio'):
                return types.SimpleNamespace(__version__='4.54.1', __file__='fixture')
            return real_import(name)
        with patch.object(environment.importlib, 'import_module', fake), \
             patch.object(environment.platform, 'platform', return_value='fixture platform'), \
             patch('subprocess.run', side_effect=AssertionError):
            report = environment.check()
        self.assertEqual(report['status'], 'FAILED')
        self.assertEqual([r['status'] for r in report['checks']], ['PASS']*4+['FAILED'])
        self.assertIn('Nothing was installed', report['action'])

    def test_submission_cpu_failure_never_calls_vc_and_single_vc_failure_continues(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'submission.json'
            with patch.object(preflight, 'check', return_value={'status': 'FAILED'}), \
                 patch.object(submit.subprocess, 'run', side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['all', '--report', str(path)]), 1)
            saved = json.loads(path.read_text())
            self.assertFalse(any(j['vc_attempted'] for j in saved['jobs']))
            with patch.object(preflight, 'check', return_value={'status': 'READY_FOR_GPU'}), \
                 patch.object(dataset, 'select', return_value=[{'id':'fixture'}]), \
                 patch.object(dataset, 'identity', return_value='fixture'), \
                 patch.object(submit.subprocess, 'run', side_effect=[
                     types.SimpleNamespace(returncode=1, stdout='', stderr='fixture rejection'),
                     types.SimpleNamespace(returncode=0, stdout='fixture submitted', stderr='')]) as vc, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['all', '--report', str(Path(temp)/'second.json')]), 1)
            self.assertEqual(vc.call_count, 2)

    def test_native_sources_preserved_and_no_training_import_required(self):
        manifest = json.loads((common.PACKAGE/'upstream_manifest.json').read_text())
        upstream = Path(manifest['local_reference'])
        for item in manifest['files']:
            relative = Path(item['source']) if 'source' in item else Path(item['path'])
            self.assertEqual(common.file_sha(common.PACKAGE/item['destination']), item.get('adapted_sha256', item['sha256']))
            if upstream.exists():
                self.assertEqual(common.file_sha(upstream/relative), item['sha256'])
                original = (upstream/relative).read_bytes()
                for edit in item.get('source_edits', []):
                    self.assertEqual(original.count(edit['old'].encode()), 1)
                    original = original.replace(edit['old'].encode(), edit['new'].encode())
                self.assertEqual((common.PACKAGE/item['destination']).read_bytes(), original)
        self.assertNotIn('lightning', (common.PACKAGE/'vendor/samsone/__init__.py').read_text())

    def test_audio_source_preserves_encoded_bytes_and_rejects_arrays(self):
        source, info = dataset.audio_source({'bytes': b'fixture encoded bytes'}, base_dir=Path('.'))
        with dataset.paths({'audio': source}) as paths:
            self.assertEqual(paths[0].read_bytes(), b'fixture encoded bytes')
        self.assertEqual(info['audio_source_kind'], 'embedded_encoded_bytes')
        with self.assertRaises(ValueError):
            dataset.audio_source({'array': [0.0], 'sampling_rate': 32000}, base_dir=Path('.'))

    def test_first_mmar_rows_preserve_empty_slots_and_never_inject_gold(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            audio = folder/'source.wav'
            audio.write_bytes(b'explicit encoded audio fixture; no decoder used here')
            records = [dict(id=str(1000-i), audio_path='source.wav', question=f'question {i}?',
                            choices=['first', '', 'third'], answer='GOLD_ONLY_METADATA') for i in range(1000)]
            metadata = folder/'meta.json'
            metadata.write_text(json.dumps(records))
            args = probe.parse_args(['--benchmark', 'mmar', '--metadata-json', str(metadata),
                                     '--audio-root', str(folder)])
            selected = dataset.select(args)
            self.assertEqual([s['id'] for s in selected], ['1000', '999', '998', '997', '996'])
            self.assertIn('b)  c) third', selected[0]['prompt'])
            self.assertNotIn('GOLD_ONLY_METADATA', selected[0]['prompt'])

    def test_first_mmau_rows_follow_real_parquet_physical_order_and_bytes(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            records=[dict(id=str(i),question=f'q{i}',choices=['first','second'],answer='first',
                          task='sound',difficulty='easy') for i in range(1000)]
            metadata=folder/'meta.json'
            metadata.write_text(json.dumps(records))
            rows=[dict(id=str(i),question=f'q{i}',choices=['first','second'],answer='first',
                       audio={'bytes':b'encoded-fixture','path':None}) for i in reversed(range(1000))]
            parquet=folder/'mini.parquet'
            pq.write_table(pa.Table.from_pylist(rows),parquet)
            args=probe.parse_args(['--benchmark','mmau','--metadata-json',str(metadata),
                                   '--parquet',str(parquet),'--audio-root',str(folder/'absent')])
            selected=dataset.select(args)
            self.assertEqual([s['id'] for s in selected],['999','998','997','996','995'])
            self.assertTrue(all(s['audio']['bytes']==b'encoded-fixture' for s in selected))

    def test_real_bash_entrypoint_uses_existing_environment_and_forwards_preview(self):
        import os
        import subprocess
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            (folder/'etc/profile.d').mkdir(parents=True)
            python=sys.executable.replace('\\','/')
            (folder/'etc/profile.d/conda.sh').write_text(
                'conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'
                f'python() {{ "{python}" "$@"; }}\n')
            env=os.environ.copy()
            env['RSMOL_CONDA_BASE']=folder.as_posix()
            env.pop('SAMSONE_CONDA_ENV',None)
            result=subprocess.run([str(bash),str(common.ROOT/'run_samsone_stage1_4090.sh'),
                                   'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            rows=[json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(rows),2)
            self.assertTrue(all(r['binding']['dtype']=='float32' for r in rows))

    def test_real_bash_env_report_and_all_public_mode_help(self):
        import os
        import shutil
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory(prefix='samsone env command ') as temp:
            folder=Path(temp)
            (folder/'etc/profile.d').mkdir(parents=True)
            python=sys.executable.replace('\\','/')
            (folder/'etc/profile.d/conda.sh').write_text(
                'conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'
                f'python() {{ "{python}" "$@"; }}\n')
            env=os.environ.copy()
            env['RSMOL_CONDA_BASE']=folder.as_posix()
            env.pop('SAMSONE_CONDA_ENV',None)
            entry=str(common.PACKAGE/'run.sh')
            for mode in ('env','preflight','probe','submit'):
                result=subprocess.run([str(bash),entry,mode,'--help'],env=env,
                                      capture_output=True,text=True)
                self.assertEqual(result.returncode,0,f'{mode}: {result.stderr}')
                self.assertIn('--report',result.stdout)
            path=folder/'actual environment report.json'
            result=subprocess.run([str(bash),entry,'env','--report',str(path)],env=env,
                                  capture_output=True,text=True)
            self.assertTrue(path.is_file(),result.stderr)
            report=json.loads(path.read_text(encoding='utf-8'))
            self.assertIn(report['status'],('ENVIRONMENT_READY','FAILED'))
            self.assertEqual(result.returncode,int(report['status']!='ENVIRONMENT_READY'))
            self.assertEqual([c['component'] for c in report['checks'][:5]],
                             ['numpy','torch','transformers','torchaudio','soundfile'])

    def test_probe_journal_resume_and_conflicting_complete_rows_rejected(self):
        from samsone_stage1 import runtime
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            metadata = folder/'meta.json'
            metadata.write_text('fixture')
            args = probe.parse_args(['--benchmark', 'mmar', '--metadata-json', str(metadata),
                                     '--output-dir', str(folder/'output')])
            args.output_dir.mkdir()
            samples = [dict(id=str(i), row_index=i, question='q', choices=['x','y'], answer='x',
                            official_record={'id':str(i)}, prompt='q a) x b) y',
                            audio={'path':'fixture'}, audio_source_sha256='fixture') for i in range(5)]
            model_audit = dict(checkpoint_sha256='fixture', tokenizer={}, whisper_config={})
            calls = []
            def generate(_model, _paths, _prompt, observers=True):
                calls.append(observers)
                return dict(generated_token_ids=[3,0], generated_text='x', prompt_token_ids=[1],
                            prefix={'shape':[1,55,576]}, generation_seconds=0.0, stop_reason='eos_token')
            patches = [patch.object(environment, 'check', return_value={'status':'ENVIRONMENT_READY','checks':[]}),
                       patch.object(dataset, 'select', return_value=samples),
                       patch.object(runtime, 'construct', return_value=(object(),model_audit)),
                       patch.object(runtime, 'generate', generate)]
            import contextlib
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
                for p in patches: stack.enter_context(p)
                first = probe.execute(args)
                self.assertEqual(first['status'], 'INFERENCE_ONLY_PASS', first)
                self.assertEqual(calls, [True,False]+[True]*4)
                calls.clear()
                second = probe.execute(args)
                self.assertEqual(second['status'], 'INFERENCE_ONLY_PASS', second)
                self.assertEqual(calls, [])
                self.assertEqual(second['rows_reused'], 5)
                journal = args.output_dir/'samples.jsonl'
                journal.write_bytes(journal.read_bytes()+b'{"unfinished":')
                failed = probe.execute(args)
                self.assertEqual(failed['status'], 'FAILED')
                self.assertIn('unfinished', failed['error'])


class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        common.vendor()
        from transformers import LlamaConfig, LlamaForCausalLM
        from samsone.models.text.lm import HuggingFaceLM, GenerationConfig
        from samsone.models.multimodal.audio_lm import AudioLM
        from samsone.models.projectors import NonLinearProjector
        cls.torch, cls.Config, cls.Llama = torch, LlamaConfig, LlamaForCausalLM
        cls.Text, cls.Generation, cls.Audio, cls.Projector = HuggingFaceLM, GenerationConfig, AudioLM, NonLinearProjector
        torch.set_num_threads(1)

    def upstream_tokenizer(self):
        from transformers import PreTrainedTokenizerFast
        manifest = json.loads((common.PACKAGE/'upstream_manifest.json').read_text())
        source = Path(manifest['local_reference'])/'android/app/src/main/assets/tokenizer.json'
        self.assertTrue(source.is_file(), f'Local acceptance requires upstream tokenizer: {source}')
        definition = json.loads(source.read_text(encoding='utf-8'))
        # The complete upstream BPE, pre-tokenizer, decoder and token IDs are real.
        # These role declarations match the official SmolLM2 tokenizer_config.json.
        return PreTrainedTokenizerFast(
            tokenizer_file=str(source), bos_token='<|endoftext|>',
            eos_token='<|endoftext|>', unk_token='<|endoftext|>',
            additional_special_tokens=[t['content'] for t in definition['added_tokens'] if t['special']],
            clean_up_tokenization_spaces=False)

    def test_audio_soundfile_environment_and_real_native_frontend_without_torchcodec(self):
        import numpy as np
        import soundfile as sf
        from transformers import WhisperFeatureExtractor as HFExtractor
        from samsone_stage1 import audio
        torch = self.torch
        # A broken or absent TorchCodec must not affect imports or inference.
        with patch.dict(sys.modules, {'torchcodec': None, 'torchcodec.decoders': None}):
            checked = environment.check()
            self.assertEqual(checked['status'], 'ENVIRONMENT_READY', checked)
            self.assertEqual(checked['checks'][-1]['output_shape'], [2, 1600])
            from samsone.inference.models import Samsone134M
            from samsone.data.preprocessing.audio import WhisperFeatureExtractor, ToMono, CropOrPad
            native = Samsone134M.__new__(Samsone134M)
            native.device, native.dtype = torch.device('cpu'), torch.float32
            native.to_mono, native.crop_or_pad = ToMono(), CropOrPad(480000)
            native.feature_extractor = WhisperFeatureExtractor(str(common.WHISPER_CONFIG_DIR), sample_rate=16000)
            before_mono, cropped = [], []
            native.to_mono.register_forward_pre_hook(lambda _m, v: before_mono.append(v[0].clone()))
            native.crop_or_pad.register_forward_hook(lambda _m, _v, out: cropped.append(out[0].clone()))
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/'long stereo.wav'
                t = np.arange(248000, dtype=np.float32)
                sf.write(path, np.stack((np.sin(t/31)*0.5, np.cos(t/41)*0.25), axis=1),
                         8000, subtype='PCM_16')
                encoded = io.BytesIO()
                sf.write(encoded, np.linspace(-0.2, 0.2, 2000, dtype=np.float32),
                         16000, format='FLAC', subtype='PCM_16')
                with dataset.paths({'audio': {'bytes': encoded.getvalue()}}) as embedded:
                    from torchaudio.functional import resample
                    with patch('torchaudio.functional.resample', wraps=resample) as called:
                        features = native._prepare_audio([path, *embedded])
                    self.assertEqual(called.call_count, 1)  # Native-rate FLAC bypasses resampling.
                    self.assertEqual(called.call_args.kwargs['new_freq'], 16000)
                self.assertEqual([tuple(w.shape) for w in before_mono], [(2, 496000), (1, 2000)])
                self.assertTrue(torch.equal(cropped[0], before_mono[0].mean(0, keepdim=True)[:, :480000]))
                self.assertTrue(torch.equal(cropped[1][:, :2000], before_mono[1]))
                self.assertEqual(cropped[1][:, 2000:].count_nonzero(), 0)
                self.assertEqual(tuple(features['input_features'].shape), (2, 80, 3000))
                self.assertEqual(features['input_features'].dtype, torch.float32)
                hf = HFExtractor.from_pretrained(str(common.WHISPER_CONFIG_DIR), local_files_only=True)
                for i, waveform in enumerate(cropped):
                    expected = hf(waveform.numpy(), sampling_rate=16000, return_tensors='pt')['input_features']
                    self.assertTrue(torch.equal(features['input_features'][i:i+1], expected))
                self.assertEqual(features['attention_mask'][1, 13:].count_nonzero(), 0)
            self.assertEqual(audio.BACKEND, common.protocol()['audio_backend'])

    def test_audio_soundfile_rejects_empty_nonfinite_and_invalid_target_rate(self):
        import numpy as np
        import soundfile as sf
        from samsone_stage1.audio import load_audio
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'input.wav'
            for values in (np.empty((0, 2), dtype=np.float32),
                           np.array([[float('nan')]], dtype=np.float32)):
                sf.write(path, values, 16000, subtype='FLOAT')
                with self.assertRaisesRegex(ValueError, 'empty or nonfinite'):
                    load_audio(path)
            sf.write(path, np.zeros(100, dtype=np.float32), 16000)
            with self.assertRaisesRegex(ValueError, 'sample rate'):
                load_audio(path, sample_rate=0)

    def test_real_full_upstream_tokenizer_contract_and_native_prune_mapping(self):
        from samsone_stage1 import runtime
        tokenizer = self.upstream_tokenizer()
        audit = runtime.tokenizer_contract(tokenizer)
        self.assertEqual(audit['vocab_size'], 49152)
        self.assertEqual(audit['special_ids'], list(range(17)))
        from samsone.inference.models import _build_pruned_token_map
        native = _build_pruned_token_map(tokenizer)
        bundled = {int(k): int(v) for k, v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
        self.assertEqual(len(native), 34111)
        self.assertEqual(native, bundled)
        self.assertEqual(tokenizer.eos_token_id, 0)
        self.assertIsNone(tokenizer.pad_token_id)

    def test_tokenizer_contract_rejects_real_id_changes_and_reports_actual_values(self):
        from samsone_stage1 import runtime
        tokenizer = self.upstream_tokenizer()
        original = tokenizer.get_vocab()
        changed = dict(original)
        changed['!'], changed['"'] = changed['"'], changed['!']
        with patch.object(tokenizer, 'get_vocab', return_value=changed):
            with self.assertRaises(ValueError) as caught:
                runtime.tokenizer_contract(tokenizer)
        self.assertIn('expected_sha256=', str(caught.exception))
        self.assertIn(common.sha(changed), str(caught.exception))
        self.assertIn('tokenizer_path', str(caught.exception))
        tokenizer.add_special_tokens({'pad_token': '!'})
        self.assertEqual(tokenizer.get_vocab(), original)
        with self.assertRaisesRegex(ValueError, 'special IDs differ'):
            runtime.tokenizer_contract(tokenizer)

    def model(self):
        torch = self.torch
        lm = self.Llama(self.Config(hidden_size=16, intermediate_size=32, num_hidden_layers=30,
                                   num_attention_heads=2, num_key_value_heads=1, vocab_size=32,
                                   bos_token_id=0, eos_token_id=0, pad_token_id=0,
                                   tie_word_embeddings=True, use_cache=True))
        text = self.Text.__new__(self.Text)
        torch.nn.Module.__init__(text)
        text.model, text.embedding_layer = lm, lm.get_input_embeddings()
        text.generation_config = self.Generation()
        text.tokens_map = {i:i for i in range(32)}
        class Tokenizer:
            eos_token_id = 0
            def __call__(self, strings, **kw):
                size = 0 if strings[0] == '' else 3
                return {'input_ids':torch.full((1,size),3,dtype=torch.long),
                        'attention_mask':torch.ones((1,size),dtype=torch.long)}
            def decode(self, ids, skip_special_tokens=False, **kw):
                return ''.join('x' if int(i) else ('' if skip_special_tokens else '<eos>') for i in ids)
            def batch_decode(self, ids, **kw):
                return [self.decode(row, **kw) for row in ids]
        text.tokenizer = Tokenizer()
        class Encoder(torch.nn.Module):
            def forward(self, features):
                x = features['input_features']
                return x, torch.ones(x.shape[:2])
        return self.Audio(Encoder(), self.Projector(384,16), text)

    def test_bf16_real_checkpoint_fp32_exact_all_values_and_aliases(self):
        from samsone_stage1 import runtime
        torch = self.torch
        source = self.model().to(torch.bfloat16)
        state = {'audio_lm.'+k:v.clone() for k,v in source.state_dict().items()}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'weights.ckpt'
            torch.save({'state_dict':state}, path)
            target = self.model()
            self.assertEqual(runtime.load_checkpoint(target,path), ['torch.bfloat16'])
            for k,v in target.state_dict().items():
                self.assertEqual(v.dtype,torch.float32)
                self.assertTrue(torch.equal(v,state['audio_lm.'+k].float()),k)
            self.assertIs(target.text_model.model.lm_head.weight,target.text_model.embedding_layer.weight)
            for kind in ('missing','extra','shape','nan','dtype','alias'):
                bad = {k:v.clone() for k,v in state.items()}
                key = 'audio_lm.sep_token'
                if kind=='missing': bad.pop(key)
                elif kind=='extra': bad['audio_lm.extra']=torch.ones(1)
                elif kind=='shape': bad[key]=torch.ones(2)
                elif kind=='nan': bad[key][0]=float('nan')
                elif kind=='dtype': bad[key]=bad[key].half()
                else: bad['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
                torch.save({'state_dict':bad},path)
                with self.assertRaises(ValueError,msg=kind):runtime.load_checkpoint(self.model(),path)

    def test_real_native_hf_cache_generation_and_readonly_hooks_fp32(self):
        from samsone_stage1 import runtime
        torch = self.torch
        from samsone.inference.models import Samsone134M
        instance = Samsone134M.__new__(Samsone134M)
        instance.model = self.model().float().eval()
        instance.device,instance.dtype,instance.max_new_tokens = torch.device('cpu'),torch.float32,100
        instance._original_to_pruned_token_id={i:i for i in range(32)}
        class Features(torch.nn.Module):
            def forward(self,waveform,mask):return {'input_features':torch.ones(1,50,384)}
        instance.feature_extractor=Features()
        # Real decode/resample/mono/crop/public generation; only the encoder,
        # features and tokenizer are tiny model fixtures.
        from samsone.data.preprocessing.audio.augmentation.wav_augmentations import CropOrPad, ToMono
        instance.crop_or_pad=CropOrPad(480000)
        instance.to_mono=ToMono()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        import soundfile as sf
        path = Path(temp.name)/'real stereo.wav'
        signal = torch.sin(torch.arange(248000)/37).numpy()
        sf.write(path, __import__('numpy').stack((signal, signal*0.5), axis=1), 8000, subtype='PCM_16')
        with torch.no_grad():
            for p in instance.model.text_model.model.parameters():p.zero_()
        observed=runtime.generate(instance,[path],'WHAT? a) x b) y')
        native=runtime.generate(instance,[path],'WHAT? a) x b) y',observers=False)
        self.assertEqual(observed['generated_token_ids'],[0])
        self.assertEqual(observed['prefix'],native['prefix'])
        self.assertEqual(observed['generated_text'],native['generated_text'])
        self.assertEqual(observed['checked_forwards'],1)
        self.assertEqual(observed['prompt_normalized'],'what? a) x b) y answer: ')
        self.assertEqual(observed['audio'][0]['resampled_channels'], 2)
        self.assertEqual(observed['audio'][0]['resampled_samples'], 496000)
        self.assertEqual(observed['audio_backend']['decoder'], 'soundfile_libsndfile')
        with torch.no_grad():
            instance.model.text_model.model.model.norm.weight.fill_(1)
            for layer in instance.model.text_model.model.model.layers:
                layer.input_layernorm.weight.fill_(1)
                layer.post_attention_layernorm.weight.fill_(1)
            instance.model.text_model.model.get_input_embeddings().weight[3].fill_(1)
        capped=runtime.generate(instance,[path],'question')
        self.assertEqual(len(capped['generated_token_ids']),100)
        self.assertEqual(capped['checked_forwards'],100)
        self.assertEqual(capped['stop_reason'],'max_new_tokens')

    def test_actual_first30_crop_short_padding_and_mono(self):
        from samsone.data.preprocessing.audio.augmentation.wav_augmentations import CropOrPad, ToMono
        torch=self.torch
        waveform=torch.stack((torch.arange(640000,dtype=torch.float32),torch.arange(640000,dtype=torch.float32)+2))
        mono,mask=ToMono()(waveform,torch.ones_like(waveform))
        cropped,cmask=CropOrPad(480000)(mono,mask)
        self.assertTrue(torch.equal(cropped,mono[:,:480000]))
        padded,pmask=CropOrPad(480000)(mono[:,:200],mask[:,:200])
        self.assertEqual(tuple(padded.shape),(1,480000))
        self.assertEqual(padded[:,200:].count_nonzero(),0)
        self.assertEqual(pmask.sum(),200)

    def test_bundled_official_whisper_builds_native_encoder_without_weights_or_network(self):
        from transformers import AutoConfig
        from samsone.models.audio import WhisperAudioEncoder
        common.offline()
        args = common.parser('bundled configs').parse_args([])
        source = args.whisper_dir
        self.assertEqual(Path(source), common.WHISPER_CONFIG_DIR)
        manifest = json.loads((common.PACKAGE/'upstream_manifest.json').read_text())['whisper_configuration_assets']
        for item in manifest['files']:
            self.assertEqual(common.file_sha(common.PACKAGE/item['destination']), item['sha256'])
        with patch('transformers.utils.hub.hf_hub_download', side_effect=AssertionError('network forbidden')), \
             patch('transformers.AutoModel.from_pretrained', side_effect=AssertionError('base weights forbidden')):
            config = AutoConfig.from_pretrained(source, local_files_only=True)
            native = WhisperAudioEncoder(source, load_pretrained_weights=False)
        self.assertEqual(config.model_type, 'whisper')
        self.assertEqual((config.d_model, config.encoder_layers, config.encoder_attention_heads,
                          config.encoder_ffn_dim, config.num_mel_bins, config.max_source_positions),
                         (384, 4, 6, 1536, 80, 1500))
        self.assertEqual(len(native.encoder.layers), 4)
        self.assertEqual(tuple(native.encoder.conv1.weight.shape), (384, 80, 3))

    def test_native_whisper_frontend_real_features_on_existing_transformers(self):
        from transformers import WhisperFeatureExtractor as HFExtractor
        from samsone.data.preprocessing.audio.feature_extractors import WhisperFeatureExtractor
        torch=self.torch
        source = str(common.WHISPER_CONFIG_DIR)
        with patch('transformers.utils.hub.hf_hub_download', side_effect=AssertionError('network forbidden')):
            hf=HFExtractor.from_pretrained(source,local_files_only=True)
            native=WhisperFeatureExtractor(source,sample_rate=16000)
            waveform=torch.sin(torch.arange(480000,dtype=torch.float32)/37).reshape(1,-1)
            features=native(waveform,torch.ones_like(waveform))
            reference=hf(waveform.numpy(),sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
            self.assertEqual(tuple(features['input_features'].shape),(1,80,3000))
            self.assertTrue(torch.equal(features['input_features'],reference['input_features']))
            self.assertTrue(torch.isfinite(features['input_features']).all())
            self.assertEqual(tuple(features['attention_mask'].shape),(1,3000))
            json.dumps(native.feature_extractor.to_dict())


if __name__=='__main__':unittest.main()
