"""Real native32 interventions plus explicit synthetic benchmark/process fixtures."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from samsone_stage1 import common, dataset
common.offline(); common.vendor()
from samsone_eval import data, scoring, storage
from samsone356m_layer_reversion import arguments, config, runtime, admission, benchmark, submit, worker, results, analyze, evaluate
import test_samsone356m_eval as native_tests
import test_samsone356m_s2_eval as s2_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
from samsone356m_layer_reversion_fixture import FixtureBank, generation

ROOT = Path(__file__).resolve().parents[1]


def learned(backend='sdpa'):
    obj = native_tests.instance(backend)
    donor = runtime.snapshot_blocks(obj.model)
    from samsone356m_s2_full_finetune.model import TrainingModel
    wrapped = TrainingModel(obj.model)
    with torch.no_grad():
        for name, p in wrapped.named_parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p)*.015)
    obj.model.eval().requires_grad_(False)
    obj.model.text_model.model.config.use_cache = True
    return obj, donor


def fixture(folder, target='all'):
    old, records = original_tests.FullEvaluation().fixtures(folder/'inputs', 'mmar')
    argv = [target, '--dataset-dir', str(folder/'inputs'), '--metadata-json', str(old.metadata_json),
            '--audio-root', str(old.audio_root), '--evaluation-script', str(old.evaluation_script),
            '--output-dir', str(folder/'results'), '--reference-root', str(folder/'reference')]
    a = arguments.parse(argv)
    _, mmar = dataset.helpers()
    with patch.object(mmar, 'audit_mmar_artifacts', return_value={'status':'PASS', 'fixture':True}):
        records, audit, catalog = data.prepare(a)
        parent_tests.reference_artifacts(a, a.reference_dir)
    model = dict(original_tests.MODEL, initial_checkpoint_sha256='fixture_donor',
                 layer_bank=dict(donor_blocks_sha256='donor', trained_blocks_sha256='trained',
                                 protected_sha256='protected', physical_layers=32,
                                 block_state_entries=288, baseline_verified=True))
    prepared = (records, audit, catalog, scoring.prediction_key(a.evaluation_script), original_tests.ENV, {})
    binding = admission.identity(a, model, prepared)
    return a, argv, prepared, binding, model


class NativeInterventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_all54_windows_exact_complete_blocks_protected_values_ids_and_exception_restore(self):
        obj, donor = learned()
        bank = runtime.LayerBank(obj.model, donor)
        before = {n:v.clone() for n,v in obj.model.state_dict().items()}
        ids = {n:id(p) for n,p in obj.model.named_parameters()}
        norms = [n for n in donor if n.endswith('layernorm.weight')]
        self.assertEqual(len(norms),64)
        self.assertTrue(all(not torch.equal(donor[n], before[n]) for n in donor))
        for condition in config.conditions('all'):
            with bank.condition(condition):
                for index, layer in enumerate(obj.model.text_model.model.model.layers, 1):
                    source = donor if index in condition['layers'] else before
                    for key, value in layer.state_dict().items():
                        self.assertTrue(torch.equal(value, source[f'{config.BLOCK_PREFIX}{index-1}.{key}']))
                self.assertEqual(ids,{n:id(p) for n,p in obj.model.named_parameters()})
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in before.items()))
        with self.assertRaisesRegex(RuntimeError,'interrupted'):
            with bank.condition(config.conditions('8')[-1]):
                raise RuntimeError('interrupted')
        bank.validate([])
        self.assertIs(obj.model.text_model.embedding_layer.weight,obj.model.text_model.model.lm_head.weight)

    def test_independent_layer_load_reference_eager_sdpa_cache6steps_and_chunk(self):
        for backend in ('eager','sdpa'):
            obj, donor = learned(backend)
            bank = runtime.LayerBank(obj.model, donor)
            lm = obj.model.text_model.model
            for condition in (config.conditions('4')[1], config.conditions('4')[-1], config.conditions('8')[13]):
                reference = copy.deepcopy(lm).eval()
                # Independent mapping: load each original donor block through the layer API.
                donor_lm = native_tests.instance(backend).model.text_model.model
                for number in condition['layers']:
                    reference.model.layers[number-1].load_state_dict(donor_lm.model.layers[number-1].state_dict(),strict=True)
                with bank.condition(condition), torch.inference_mode():
                    whole = torch.randn(1,13,16); past=None
                    for step in range(6):
                        mask = torch.ones(1,whole.shape[1],dtype=torch.long)
                        out = lm(inputs_embeds=whole if step==0 else embed, attention_mask=mask,
                                 past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        expected = reference(inputs_embeds=whole, attention_mask=mask,use_cache=False).logits[:,-out.logits.shape[1]:]
                        torch.testing.assert_close(out.logits,expected,rtol=1e-4,atol=1e-4)
                        self.assertTrue(torch.equal(out.logits[:,-1].argmax(-1),expected[:,-1].argmax(-1)))
                        self.assertEqual([past.get_seq_length(i) for i in range(32)],[whole.shape[1]]*32)
                        embed = torch.randn(1,2 if step==3 else 1,16); whole=torch.cat((whole,embed),1)
            bank.validate([])

    def test_intervened_public_api_cache_controls_parity_and_hook_cleanup(self):
        obj, donor = learned(); bank=runtime.LayerBank(obj.model,donor)
        with tempfile.TemporaryDirectory() as temp:
            import soundfile as sf
            path=Path(temp)/'real.wav';sf.write(path,torch.sin(torch.arange(1600)/13).numpy(),8000,subtype='PCM_16')
            with bank.condition(config.conditions('8')[-1]):
                observed=runtime.generate(obj,[path],'WHAT? a) one b) two',verify_cache=True)
                plain=runtime.generate(obj,[path],'WHAT? a) one b) two',observers=False)
                for key in benchmark.PARITY:self.assertEqual(observed[key],plain[key])
                self.assertEqual(observed['cache_reference']['status'],'PASS')
                self.assertEqual(observed['checked_forwards'],len(observed['generated_token_ids']))
                self.assertEqual(observed['audio_encoder_calls'],1)
        bank.validate([])
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_donor_inventory_shapes_fp32_finite_and_nonnative_refused(self):
        obj, donor=learned()
        for kind in ('missing','extra','shape','dtype','nan'):
            bad={n:v.clone() for n,v in donor.items()};key=next(iter(bad))
            if kind=='missing':bad.pop(key)
            if kind=='extra':bad['text_model.model.model.layers.32.input_layernorm.weight']=torch.ones(16)
            if kind=='shape':bad[key]=bad[key].flatten()[:1]
            if kind=='dtype':bad[key]=bad[key].bfloat16()
            if kind=='nan':bad[key].flatten()[0]=float('nan')
            with self.assertRaises(ValueError):runtime.LayerBank(obj.model,bad)
        short=native_tests.instance(layers=31)
        with self.assertRaises(ValueError):runtime.LayerBank(short.model,runtime.snapshot_blocks(short.model))

    def test_actual_schema1_serialization_donor_captured_before_strict_full_restore(self):
        from samsone356m_s2_full_finetune.model import TrainingModel
        obj, donor=learned();wrapped=TrainingModel(obj.model)
        saved=s2_tests.actual_payload(wrapped,'full')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'full.ckpt';torch.save(saved,path)
            a=arguments.parse(['4','--checkpoint',str(path)])
            def initial(*args,**kw):
                return native_tests.instance(),dict(original_tests.MODEL,checkpoint_sha256='initial356')
            with patch.object(runtime.native,'construct',side_effect=initial):
                restored,audit,bank=runtime.construct(a)
            self.assertEqual(audit['checkpoint_sha256'],common.file_sha(path))
            self.assertEqual(audit['initial_checkpoint_sha256'],'initial356')
            self.assertTrue(all(torch.equal(v,bank.donor[n]) for n,v in donor.items()))
            self.assertTrue(all(torch.equal(v,restored.model.state_dict()[n]) for n,v in obj.model.state_dict().items()))
            for kind in ('initial','route','state_dtype'):
                bad=copy.deepcopy(saved)
                if kind=='initial':
                    from mizar_s3_data_prepare.io_utils import digest
                    bad['contract']['initialization']['sha256']='wrong'
                    bad['contract_sha256']=digest(bad['contract'])
                elif kind=='route':bad['schema_version']=3
                else:
                    key=next(iter(bad['state_dict']));bad['state_dict'][key]=bad['state_dict'][key].bfloat16()
                torch.save(bad,path)
                with patch.object(runtime.native,'construct',side_effect=initial),self.assertRaises((ValueError,KeyError)):
                    runtime.construct(a)


class BenchmarkFlow(unittest.TestCase):
    def test_real_four_cpu_processes55x1000_official_scores_paired_plots_and_no_regeneration(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a,argv,prepared,binding,model=fixture(folder)
            a.output_dir.mkdir();common.write_json(a.output_dir/'run_config.json',binding)
            common.write_json(a.output_dir/'input_catalog.json',prepared[2])
            (a.output_dir/'official_scorer.py').write_bytes(a.evaluation_script.read_bytes())
            payload=folder/'process_fixture.json'
            common.write_json(payload,dict(argv=argv,records=prepared[0],catalog=prepared[2],key=prepared[3],binding=binding))
            env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)}
            for repeat in (0,1):
                children=[]
                for rank in range(4):
                    log=(folder/f'fixture{repeat}-{rank}.log').open('w',encoding='utf-8')
                    child=subprocess.Popen([sys.executable,'-B',str(ROOT/'tests/samsone356m_layer_reversion_fixture.py'),str(payload),str(rank),str(repeat)],
                                           env=env,stdout=log,stderr=subprocess.STDOUT)
                    children.append((child,log))
                for rank,(child,log) in enumerate(children):
                    code=child.wait(timeout=240);log.close()
                    self.assertEqual(code,0,(folder/f'fixture{repeat}-{rank}.log').read_text(encoding='utf-8')[-7000:])
                calls=sum(results.read(a.output_dir/'ranks'/f'rank{r:02d}'/'worker_report.json')['calls'] for r in range(4))
                self.assertEqual(calls,0 if repeat else 55055)
            summary=analyze.analyze(a.output_dir)
            self.assertEqual(summary['status'],'PASS',summary.get('plots'))
            self.assertEqual(summary['baseline_accuracy_percent'],25.)
            lookup={c['id']:c for c in summary['conditions']}
            self.assertEqual((lookup['w4_L01_04']['drop_pp'],lookup['w4_L01_04']['baseline_correct_to_wrong']),(25.,250))
            self.assertEqual((lookup['w8_L25_32']['drop_pp'],lookup['w8_L25_32']['baseline_wrong_to_correct']),(-25.,250))
            self.assertEqual(len(summary['plots']['files']),4)
            for path in summary['plots']['files']:self.assertGreater(Path(path).stat().st_size,1000)
            demo=ROOT/'.cache/samsone356m_layer_reversion_validation';demo.mkdir(parents=True,exist_ok=True)
            for path in summary['plots']['files']:shutil.copyfile(path,demo/Path(path).name)
            common.write_json(demo/'fixture.json',dict(synthetic=True,production_accuracy=False,summary=summary))
            # Fresh CPU process analysis imports neither Torch nor audio and needs no weights.
            code="import sys,importlib.abc; sys.path[:0]="+repr([str(common.ROOT),str(ROOT/'.codex_audio_cutoff_deps')])+"\n"+\
                 "class Guard(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*a):\n  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'): raise AssertionError(name)\n"+\
                 "sys.meta_path.insert(0,Guard()); from samsone356m_layer_reversion.analyze import analyze; print(analyze("+repr(str(a.output_dir))+")[\"status\"])"
            fresh=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True,env=env)
            self.assertEqual(fresh.returncode,0,fresh.stderr);self.assertIn('PASS',fresh.stdout)
            directory=a.output_dir/'conditions/w4_L01_04'
            report=results.read(directory/'evaluation_report.json');report['intervention']['donor_blocks_sha256']='tampered'
            common.write_json(directory/'evaluation_report.json',report)
            with self.assertRaisesRegex(ValueError,'intervention audit'):results.summarize(a.output_dir)
            report['intervention']['donor_blocks_sha256']=binding['layer_bank']['donor_blocks_sha256']
            common.write_json(directory/'evaluation_report.json',report)
            # Read-only analysis refuses tampering without repairing the raw stream.
            raw=directory/'raw_generations.jsonl'
            before=raw.read_bytes();raw.write_bytes(before+b'{')
            with self.assertRaises(ValueError):results.summarize(a.output_dir)
            self.assertEqual(raw.read_bytes(),before+b'{')

    def test_interruption13_partial_tail_then987_resume_real_fsync_and_conflict_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            a,argv,prepared,binding,model=fixture(Path(temp),'4');bank=FixtureBank(model['layer_bank']);calls=0
            def generate(_obj,_paths,prompt,observers=True,verify_cache=False):
                nonlocal calls
                if observers:
                    calls+=1
                    if calls==14:raise RuntimeError('fixture interruption')
                out=generation(prompt)
                if verify_cache:out['cache_reference']={'status':'PASS'}
                return out
            with patch.object(benchmark.runtime,'generate',side_effect=generate),contextlib.redirect_stdout(io.StringIO()):
                first=benchmark.run(a,config.conditions('4')[0],object(),model,bank,prepared,binding)
            self.assertEqual(first['status'],'FAILED');self.assertEqual(first['rows_completed'],13);self.assertIsNone(bank.current)
            directory=a.output_dir/'conditions/baseline';raw=directory/'raw_generations.jsonl';prefix=raw.read_bytes()
            with raw.open('ab') as stream:stream.write(b'{"partial":')
            calls=0
            def finish(_obj,_paths,prompt,**kw):
                nonlocal calls
                calls+=1;return generation(prompt)
            with patch.object(benchmark.runtime,'generate',side_effect=finish),patch.dict(os.environ,{'PYTHONPATH':os.pathsep.join(sys.path)}),contextlib.redirect_stdout(io.StringIO()):
                final=benchmark.run(a,config.conditions('4')[0],object(),model,bank,prepared,binding)
            self.assertEqual(final['status'],'PASS',final);self.assertEqual(calls,987);self.assertTrue(raw.read_bytes().startswith(prefix))
            self.assertEqual(len(list(directory.glob('*.partial-*.bin'))),1)
            before=raw.read_bytes();different=dict(binding,checkpoint_sha256='wrong')
            with patch.object(benchmark.runtime,'generate',side_effect=AssertionError('must not generate')):
                bad=benchmark.run(a,config.conditions('4')[0],object(),model,bank,prepared,different)
            self.assertEqual(bad['status'],'FAILED');self.assertEqual(before,raw.read_bytes())
            progress=directory/'progress.jsonl';progress.write_bytes(b'{"bad": true}\n')
            with self.assertRaises(ValueError):storage.Journal(directory,prepared[2])
            self.assertEqual(before,raw.read_bytes())

    def test_existing_success_reference_compared_and_changed_audio_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            a,argv,prepared,binding,model=fixture(Path(temp),'8')
            _,mmar=dataset.helpers()
            with patch.object(mmar,'audit_mmar_artifacts',return_value={'status':'PASS'}),patch.object(admission.environment,'check',return_value=original_tests.ENV):
                self.assertEqual(admission.prepare(a)[-1]['status'],'PASS')
                old=results.read(a.reference_dir/'input_catalog.json');old[0]['audio_source_sha256']='changed'
                common.write_json(a.reference_dir/'input_catalog.json',old)
                with self.assertRaisesRegex(ValueError,'input changed'):admission.prepare(a)


class Submission(unittest.TestCase):
    def test_all32_windows_coverage_exact_checkpoint_sharding_and_four3090(self):
        for target,count,last in (('4',30,'w4_L29_32'),('8',26,'w8_L25_32'),('all',55,'w8_L25_32')):
            a=arguments.parse([target]);conditions=config.conditions(target)
            self.assertEqual((len(conditions),conditions[-1]['id']),(count,last))
            self.assertEqual(conditions[0]['id'],'baseline')
            self.assertIn('samsone356m_s2_full_projector_lm_frozen_embed',str(a.checkpoint))
            self.assertIn('formal_20261203_171653358432114',str(a.checkpoint))
            self.assertTrue(a.initial_checkpoint.as_posix().endswith('models/Samsone/samsone_356m_model_bf16.ckpt'))
            cmd=submit.command(a,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','4','32','128G','1'])
            self.assertEqual(arguments.forwarded(arguments.parse(shlex.split(cmd[-1])[3:])),arguments.forwarded(a))
            shards=[conditions[r::4] for r in range(4)]
            self.assertEqual(len({c['id'] for shard in shards for c in shard}),count)
        for rank,device in enumerate(('6','4','2','0')):
            env=dict(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='4',LOCAL_WORLD_SIZE='4',CUDA_VISIBLE_DEVICES='6,4,2,0')
            self.assertEqual(worker.binding(env),(rank,device))
        env['CUDA_VISIBLE_DEVICES']='0,0,2,3'
        with self.assertRaises(ValueError):worker.binding(env)
        with self.assertRaises(ValueError):arguments.parse(['all','--output-dir','/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAR/bad'])

    def test_cpu_admission_failure_zero_vc_ready_once_and_preflight_zero(self):
        for scenario in ('pass','failed_status','exception','preflight'):
            with tempfile.TemporaryDirectory() as temp:
                ready={'status':'FAILED' if scenario=='failed_status' else 'READY_FOR_GPU'}
                with patch.object(admission,'check',return_value=(ready,None),side_effect=RuntimeError('bad input') if scenario=='exception' else None),\
                     patch.object(submit.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='fixture',stderr='')) as vc,\
                     contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'report.json'),*(['--preflight-only'] if scenario=='preflight' else [])])
                self.assertEqual(vc.call_count,1 if scenario=='pass' else 0)
                self.assertEqual(status,0 if scenario in ('pass','preflight') else 1)

    def test_coordinator_hides_cuda_restores_mask_torchrun_failure_and_ownership_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            a,argv,prepared,binding,model=fixture(Path(temp),'4')
            ready=dict(status='READY_FOR_GPU',binding=binding,model_audit=model)
            def check(_a):
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'')
                return ready,prepared
            def launch(cmd,**kw):
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'],'6,4,2,0')
                self.assertEqual(cmd,evaluate.launch(a))
                self.assertIn('--nproc-per-node=4',cmd)
                return types.SimpleNamespace(returncode=7)
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'6,4,2,0'}),patch.object(admission,'check',side_effect=check),\
                 patch.object(evaluate.subprocess,'run',side_effect=launch) as process,contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(argv),1)
                self.assertEqual(process.call_count,1)
                saved=(a.output_dir/'experiment_report.json').read_bytes()
                ready['binding']=dict(binding,checkpoint_sha256='different')
                self.assertEqual(evaluate.main(argv),1)
                self.assertEqual(process.call_count,1)
                self.assertEqual((a.output_dir/'experiment_report.json').read_bytes(),saved)
            self.assertEqual(len(list(a.output_dir.parent.glob('results.failure-*.json'))),1)

    def test_missing_matplotlib_records_numeric_only_status(self):
        from samsone356m_layer_reversion import plot
        with patch.dict(sys.modules,{'matplotlib':None}):
            self.assertEqual(plot.render(Path('.'),{})['status'],'UNAVAILABLE')

    def test_real_bash_three_targets_preview_spaces_and_no_torch_or_assets(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            guard=folder/'guard';guard.mkdir()
            (guard/'sitecustomize.py').write_text("import sys,importlib.abc\nclass Guard(importlib.abc.MetaPathFinder):\n def find_spec(self,name,*a):\n  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'): raise AssertionError(name)\nsys.meta_path.insert(0,Guard())\n")
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join([str(guard),*sys.path]),'MSYS_NO_PATHCONV':'1'}
            for target in ('4','8','all'):
                run=subprocess.run([str(bash),str(common.ROOT/'run_samsone356m_layer_reversion_4gpu_3090.sh'),target,
                                    '--check-args','--output-root',str(folder/'space root')],env=env,capture_output=True,text=True)
                self.assertEqual(run.returncode,0,run.stderr)
                preview=json.loads(run.stdout)
                self.assertIn('space root',preview['arguments']['output_dir'])
                self.assertEqual(len(preview['conditions']),len(config.conditions(target)))

    def test_parent_source_hashes_unchanged(self):
        import hashlib
        guard=results.read(config.PACKAGE/'parent_sources.json')
        for name,sha in guard['files'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha,name)


class IdentityRoundtrip(unittest.TestCase):
    def real_configs(self, model):
        from transformers import LlamaConfig, WhisperConfig, WhisperFeatureExtractor
        return dict(model, text_config=LlamaConfig(hidden_size=960,num_hidden_layers=32,
                    intermediate_size=2560,num_attention_heads=15,num_key_value_heads=5).to_dict(),
                    whisper_config=WhisperConfig().to_dict(),
                    feature_extractor_config=WhisperFeatureExtractor().to_dict())

    def test_real_configs_reproduce_old_failure_fixed_identity_survives_write_read_and_claim(self):
        with tempfile.TemporaryDirectory() as temp:
            a,argv,prepared,_,model=fixture(Path(temp),'4');model=self.real_configs(model)
            raw=dict(text_config=model['text_config'],whisper_config=model['whisper_config'])
            written=json.loads(json.dumps(raw))
            self.assertNotEqual(raw,written)
            self.assertIn(0,raw['text_config']['id2label'])
            self.assertIn('0',written['text_config']['id2label'])
            original=copy.deepcopy(model)
            identity=admission.identity(a,model,prepared)
            common.write_json(Path(temp)/'identity.json',identity)
            restored=results.read(Path(temp)/'identity.json')
            admission.verify_identity(restored,admission.identity(a,model,prepared))
            self.assertEqual(identity,restored)
            self.assertEqual(model,original)
            self.assertIn('0',identity['text_config']['id2label'])
            self.assertEqual(common.sha(identity),common.sha(restored))
            with storage.output_lock(a.output_dir):storage.claim_output(a.output_dir,identity)
            with storage.output_lock(a.output_dir):storage.claim_output(a.output_dir,admission.identity(a,model,prepared))
            # Even a label value difference remains an admission failure.
            changed=copy.deepcopy(model);changed['text_config']['id2label'][0]='CHANGED'
            with self.assertRaises(admission.IdentityMismatch) as caught:
                admission.verify_identity(restored,admission.identity(a,changed,prepared))
            self.assertEqual(caught.exception.differences[0]['path'],'/text_config/id2label/0')

    def test_all_bound_fields_still_strict_and_leaf_diagnostics_include_types_missing_and_null(self):
        with tempfile.TemporaryDirectory() as temp:
            a,argv,prepared,identity,model=fixture(Path(temp),'8')
            for field in ('checkpoint_sha256','initial_checkpoint_sha256','layer_bank','source_sha256',
                          'metadata_sha256','scorer_sha256','input_catalog_sha256','tokenizer','text_config',
                          'whisper_config','feature_extractor_config','versions','torch_cuda_build','conditions','protocol'):
                changed=copy.deepcopy(identity);changed[field]={'different':True}
                with self.assertRaises(admission.IdentityMismatch) as caught:admission.verify_identity(identity,changed)
                self.assertTrue(all(d['path'].startswith('/'+field) for d in caught.exception.differences),field)
            values=admission.identity_differences({'list':[1],'null':None,'a/b':{'~':True}},
                                                 {'list':[1,2],'extra':None,'a/b':{'~':1}})
            self.assertEqual({d['path'] for d in values},{'/list','/null','/extra','/a~1b/~0'})
            self.assertEqual(next(d for d in values if d['path']=='/null')['actual_present'],False)
            self.assertEqual(next(d for d in values if d['path']=='/a~1b/~0')['actual_type'],'int')

    def test_real_worker_main_four_processes_crosses_json_gate_and_saves_precise_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);a,argv,prepared,_,model=fixture(folder,'all');model=self.real_configs(model)
            # Real CPU admission identity is serialized by the same ownership path as evaluate.
            with patch.object(admission,'prepare',return_value=prepared),patch.object(runtime,'construct',return_value=(object(),model,object())):
                ready,_=admission.check(a)
            with storage.output_lock(a.output_dir):storage.claim_output(a.output_dir,ready['binding'])
            payload=folder/'startup_fixture.json'
            common.write_json(payload,dict(argv=argv,model=model,prepared=prepared))
            script=ROOT/'tests/samsone356m_layer_reversion_fixture.py'
            children=[subprocess.Popen([sys.executable,'-I','-B',str(script),'startup',str(payload),str(rank),'same'],
                                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for rank in range(4)]
            for rank,child in enumerate(children):
                stdout,stderr=child.communicate(timeout=120)
                self.assertEqual(child.returncode,0,stdout+stderr)
                report=results.read(a.output_dir/'ranks'/f'rank{rank:02d}'/'worker_report.json')
                self.assertEqual(report['status'],'PASS',report)
                self.assertTrue((a.output_dir/'ranks'/f'rank{rank:02d}'/'conditions_entered.json').is_file())
            # Different checkpoint fails before entering inference and saves actual identity+leaf values.
            marker=a.output_dir/'ranks/rank00/conditions_entered.json';marker.unlink()
            changed=subprocess.run([sys.executable,'-I','-B',str(script),'startup',str(payload),'0','changed'],
                                   capture_output=True,text=True,timeout=120)
            self.assertEqual(changed.returncode,1,changed.stdout+changed.stderr)
            report=results.read(a.output_dir/'ranks/rank00/worker_report.json')
            self.assertEqual(report['identity_mismatches'],[dict(path='/checkpoint_sha256',
                expected=model['checkpoint_sha256'],actual='explicit_wrong_checkpoint')])
            self.assertFalse(marker.exists())
            self.assertEqual(results.read(Path(report['identity_actual']))['checkpoint_sha256'],'explicit_wrong_checkpoint')


if __name__ == '__main__':
    unittest.main()
