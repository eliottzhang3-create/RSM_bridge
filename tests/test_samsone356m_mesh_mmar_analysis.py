"""Real native32/MeSH47, numerical interventions, full metadata and durable IO."""
import contextlib
import copy
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from samsone356m_mesh_mmar_analysis import config,data,metrics,engine,storage,calibration,submit,frontend


def tiny(model='mesh',backend='sdpa'):
    torch.manual_seed(35)
    c = LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=32,num_attention_heads=4,
        num_key_value_heads=2,vocab_size=128,max_position_embeddings=8192,tie_word_embeddings=True,
        use_cache=False,attention_dropout=0.,bos_token_id=0,eos_token_id=0)
    c._attn_implementation = backend
    lm = LlamaForCausalLM(c).float().eval()
    if model == 'mesh':
        from samsone356m_mesh_l14_28x2_stage2.recurrent import install
        core = install(lm)
        with torch.no_grad():
            for router in core.routers.values():
                router.weight.normal_(0,.2); router.bias.normal_(0,.2)
    lm.requires_grad_(False)
    return types.SimpleNamespace(model=lm, text_model=None), types.SimpleNamespace(
        model=types.SimpleNamespace(text_model=types.SimpleNamespace(model=lm),
                                    named_parameters=lm.named_parameters))


def fixture_engine(model='mesh',backend='sdpa'):
    outer,obj = tiny(model,backend)
    return engine.Engine(obj,model),outer.model


def sample(i=0,fold=0):
    return dict(row_index=i,id=str(i),choices=['one','two','','four'],gold_slot=1,
        audio_relative=str(i)+'.wav',fold=fold)


class Numerics(unittest.TestCase):
    def test_full_native_three_prefixes_both_backends_all_twenty_natural_decisions(self):
        for model in config.MODELS:
            for backend in ('eager','sdpa'):
                e,lm = fixture_engine(model,backend)
                state = {n:t.clone() for n,t in lm.state_dict().items()}
                for length in (3,9,55):
                    prefix = torch.randn(1,length,16);mask = torch.ones(1,length,dtype=torch.long)
                    description = dict(candidate_ids=[3,4,5,6],regions=['audio']*(length-1)+['readout'])
                    result,arrays,audit = e.collect(prefix,mask,sample(),description,True)
                    self.assertEqual(set(result),set(config.conditions(model,False)))
                    self.assertEqual(audit['status'],'RECORDED')
                    if model == 'mesh':
                        self.assertEqual(arrays['router_probabilities'].shape,(6,length,5))
                        self.assertEqual(arrays['readout_memories'].shape,(3,5,16))
                        self.assertTrue(np.all(arrays['source_coefficients'][0,:,2:] == 0))
                        self.assertLess(max(audit['decomposition']['source_reconstruction_max_abs']),2e-5)
                        self.assertEqual(result['read_block_t0_s0']['trajectory']['block_calls'],34)
                        self.assertEqual(result['read_block_t1_s0']['trajectory']['block_calls'],19)
                        self.assertEqual(result['read_block_t2_s0']['trajectory']['block_calls'],4)
                    self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in lm.modules()))
                for n,t in lm.state_dict().items():
                    self.assertTrue(torch.equal(t,state[n]),n)

    def test_early_has_no_second_loop_dependency_static_natural_equivalence_and_endpoint_identity(self):
        e,lm = fixture_engine();prefix = torch.randn(1,3,16);mask = torch.ones(1,3,dtype=torch.long)
        e.prepare(prefix,mask)
        with e.observed(),torch.inference_mode():
            full,trace = e.natural(prefix)
            expected = e.early(dict(snapshots=trace['snapshots'][:2]))
            corrupt = dict(trace,snapshots=[*trace['snapshots'][:2],dict(memory=torch.full_like(trace['snapshots'][2]['memory'],1000))])
            self.assertTrue(torch.equal(e.early(corrupt),expected))
            torch.testing.assert_close(e.strength(trace,0),expected)
            torch.testing.assert_close(e.strength(trace,1),full,rtol=1e-4,atol=1e-4)
            regions = ['audio','question','readout']
            table = np.ones((6,len(config.REGIONS),5),dtype=np.float32)/5
            for ri,w in enumerate([v for pair in zip(trace['writes'],trace['reads']) for v in pair]):
                for token,region in enumerate(regions):
                    table[ri,config.REGIONS.index(region)] = w[0,token].numpy()
            for kind in config.STATIC:
                torch.testing.assert_close(e.static(prefix,regions,table,kind),full,rtol=1e-4,atol=1e-4)
            lm.model.routers['read_final'].weight.zero_()
            lm.model.routers['read_final'].bias.copy_(torch.tensor([1000.,-1000.,-1000.,-1000.,-1000.]))
            w = e.route('read_final',prefix,blocked=0)
            self.assertTrue(torch.isfinite(w).all());self.assertTrue((w[:,:,0] == 0).all())
            torch.testing.assert_close(w[:,:,1:],torch.full((1,3,4),.25))

    def test_static_recomputes_branches_and_all_coda_positions_matter(self):
        e,lm = fixture_engine();p = torch.randn(1,7,16);mask = torch.ones(1,7,dtype=torch.long)
        d = dict(candidate_ids=[3,4,5,6],regions=['audio']*6+['readout'])
        table = np.ones((6,len(config.REGIONS),5),dtype=np.float32)/5
        before = copy.deepcopy(lm.state_dict())
        actual = e.collect_static(p,mask,sample(),d,table)
        self.assertEqual(set(actual),set(config.STATIC))
        self.assertTrue(all(v['trajectory']['block_calls'] == 47 for v in actual.values()))
        for n,t in lm.state_dict().items():
            self.assertTrue(torch.equal(before[n],t))
        e.prepare(p,mask)
        with e.observed(),torch.inference_mode():
            _,trace = e.natural(p)
            y = e.read(trace['snapshots'][1]['memory'],e.route('read_final',trace['snapshots'][1]['read']))
            full = e.coda(y)
            changed = y.clone();changed[:,:-1] += torch.randn_like(changed[:,:-1])*3
            self.assertGreater(float((e.coda(changed)-full).abs().max()),1e-6)

    def test_failure_hooks_cleanup_and_forbidden_prefix(self):
        e,lm = fixture_engine();p = torch.randn(1,3,16);m = torch.ones(1,3,dtype=torch.long)
        with patch.object(lm.model.layers[15],'forward',side_effect=RuntimeError('explicit failure')):
            with self.assertRaises(RuntimeError):
                e.collect(p,m,sample(),dict(candidate_ids=[3,4,5,6],regions=['audio']*3))
        self.assertTrue(all(not x._forward_hooks and not x._forward_pre_hooks for x in lm.modules()))
        for prefix,mask in ((p.half(),m),(p,m*2),(p,m*0)):
            with self.assertRaises(ValueError):e.prepare(prefix,mask)

    def test_large_anchor_fp32_cancellation_is_recorded_without_any_tolerance_gate(self):
        # Synthetic high-scale source reconstructs the reported failure class:
        # the exact real identity need not be elementwise-close in FP32.
        shape=(1,3,16)
        embedding=torch.zeros(shape);embedding[0,1,2]=65536.
        values=[embedding,torch.zeros(shape),torch.zeros(shape),torch.full(shape,.9265)]
        weights=[torch.full((1,3,5),.2) for _ in range(3)]
        memory=torch.stack([embedding,*[torch.zeros(shape) for _ in range(4)]],1)
        snapshots=[]
        for i in range(3):
            memory=engine.Engine.write(memory,values[i+1],weights[i])
            snapshots.append(dict(memory=memory,read=engine.Engine.read(memory,weights[i])))
        trace=dict(values=values,writes=weights,reads=weights,queries=[embedding]*3,snapshots=snapshots)
        arrays,diagnostic=engine.geometry_arrays(trace)
        self.assertGreater(diagnostic['loop1_effective_update_identity_max_abs'],2e-5)
        self.assertEqual(diagnostic['loop1_effective_update_diagnostic']['policy'],'record_only_no_atol_rtol_gate')
        self.assertLess(diagnostic['fp64_loop1_algebra_diagnostic']['max_abs'],1e-10)
        self.assertTrue(all(np.isfinite(value).all() for value in arrays.values()))
        with self.assertRaises(ValueError):engine.comparison_diagnostic(torch.tensor([float('nan')]),torch.ones(1))
        with self.assertRaises(ValueError):engine.comparison_diagnostic(torch.ones(2),torch.ones(3))

    def test_native_and_endpoint_numeric_mismatch_is_diagnostic_not_inference_failure(self):
        e,lm=fixture_engine('mesh');p=torch.randn(1,3,16);m=torch.ones(1,3,dtype=torch.long)
        actual_native=e.native_logits
        def shifted(*args):
            value=actual_native(*args).clone()
            value[(int(value.argmax())+1)%value.numel()]+=100
            return value
        with patch.object(e,'native_logits',side_effect=shifted):
            result,arrays,audit=e.collect(p,m,sample(),dict(candidate_ids=[3,4,5,6],regions=['audio']*3),True)
        self.assertEqual(audit['status'],'RECORDED');self.assertFalse(audit['full_vocab_argmax_equal'])
        self.assertGreater(audit['full_vocab_max_abs'],1.)
        self.assertEqual(len(result),20)


class InputsAndMetrics(unittest.TestCase):
    def test_exact_stable_nll_entropy_brier_empty_gold_and_ties(self):
        z = torch.tensor([10000.,9999.,9998.,9997.,9996.,9995.])
        row = sample();a = metrics.decision(z,row,[0,1,2,3])
        self.assertAlmostEqual(a['nll_vocab']-a['nll_choice'],-a['log_letter_mass'],places=10)
        self.assertLess(abs(a['nll_identity_residual']),1e-10)
        self.assertTrue(0 <= a['brier'] <= 2)
        self.assertEqual(a['correct_rank'],2)
        row['gold_slot'] = None;b = metrics.decision(z,row,[0,1,2,3])
        self.assertIsNone(b['nll_choice']);self.assertFalse(b['correct'])
        c = metrics.decision(torch.zeros(6),sample(),[0,1,2,3])
        self.assertEqual(c['ties'],[0,1,2,3]);self.assertEqual(c['predicted_slot'],0)
        self.assertAlmostEqual(c['entropy_normalized'],1.)

    def test_real_full_mmar_metadata_and_full_bpe_region_offsets(self):
        from test_samsone356m_adqa_eval import native_public
        obj = native_public('original')
        obj.model.text_model.model.config.max_position_embeddings = 8192
        a = types.SimpleNamespace(metadata_json=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'),
                                audio_root=Path(r'C:\nonexistent_mmar_audio'))
        rows,audit = data.catalog(a)
        self.assertEqual(audit['rows'],1000);self.assertEqual(audit['gold_status'],{'unique':995,'unmapped':5})
        self.assertEqual(audit['empty_slot_rows'],4)
        descriptions,digest = data.prompts(obj,rows)
        self.assertEqual(len(descriptions),1000);self.assertEqual(len(digest),64)
        for d in descriptions:
            self.assertEqual(d['regions'][-1],'readout')
            self.assertEqual(d['regions'].count('audio'),50)
            self.assertEqual(len(d['regions']),52+len(d['token_ids']))
        row = dict(rows[0],question='What '+('word '*600)+'?',choices=['Ä sound','A. scale','','D'])
        row['prompt'] = row['question'].strip()+' a) Ä sound b) A. scale c)  d) D'
        d = data.describe(obj,row)
        self.assertGreater(len(d['token_ids']),500)
        self.assertEqual(d['candidate_ids'],[55,56,57,58])

    def test_real_wav_native_prefix_once_and_cleanup(self):
        from test_samsone356m_stage2_compare_eval import instance
        import soundfile as sf
        obj = instance('mesh')
        # Tiny fixture tokenizer replaces text with a stand-in; exact token API
        # is independently exercised by the full BPE test above.
        prompt = 'What sound? a) rain b) wind'
        normalized = obj._normalise_prompt(prompt)+' answer: '
        ids = obj._tokenize(normalized)['input_ids'][0].tolist()
        d = dict(_prompt=prompt,token_ids=ids,regions=['audio']*(52+len(ids)))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'audio.wav';sf.write(path,np.zeros(800,dtype=np.float32),8000)
            p,m,a = frontend.capture(obj,path,d)
            self.assertEqual(p.shape[1],len(d['regions']));self.assertEqual(a['encoder_calls'],1)
            self.assertEqual(a['projector_calls'],1);self.assertEqual(m.shape,p.shape[:2])
            self.assertNotIn('generate',obj.model.text_model.model.__dict__)
            self.assertTrue(all(not x._forward_hooks and not x._forward_pre_hooks for x in obj.model.modules()))
            with patch.object(obj.model.projector,'forward',side_effect=RuntimeError('explicit frontend failure')):
                with self.assertRaises(RuntimeError):frontend.capture(obj,path,d)
            self.assertNotIn('generate',obj.model.text_model.model.__dict__)


class DurableAndCalibration(unittest.TestCase):
    def test_crossfit_question_equal_regions_fold_exclusion_and_group_leak_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp);rows,descs,obs = [],[],[]
            for i in range(10):
                rows.append(sample(i,i%5));regions = ['audio']*(i+1)+['readout'];descs.append(dict(regions=regions))
                w = np.zeros((6,len(regions),5),dtype=np.float32);w[:,:,i%5] = 1
                artifact = storage.save_arrays(folder,f'traces/{i}.npz',dict(router_probabilities=w))
                obs.append(dict(trace_artifact=artifact,record_sha256=str(i)))
            result = calibration.build(folder,rows,descs,obs)
            for fold,table in enumerate(result['profiles']):
                self.assertEqual(table[0][0][fold],0.)
                np.testing.assert_allclose(table[0][0],[0. if j==fold else .25 for j in range(5)])
                np.testing.assert_allclose(table[0][0],table[0][config.REGIONS.index('readout')])
            rows[1]['audio_relative'] = rows[0]['audio_relative']
            with self.assertRaises(ValueError):calibration.build(folder,rows,descs,obs)

    def test_journal_arrays_partial_tail_corrupt_complete_and_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp);rows = [sample()]
            e,_ = fixture_engine('baseline');p = torch.randn(1,3,16)
            decisions,_,audit = e.collect(p,torch.ones(1,3,dtype=torch.long),rows[0],dict(candidate_ids=[3,4,5,6]))
            item = dict(row_index=0,id='0',sample_sha256=config.sha(rows[0]),decisions=decisions)
            j = storage.Journal(folder,rows,'baseline',True);j.append(item)
            with j.path.open('ab') as handle:handle.write(b'{"unfinished":')
            restored = storage.Journal(folder,rows,'baseline',True)
            self.assertEqual(len(restored.rows),1);self.assertEqual(len(list(folder.glob('*.partial-*'))),1)
            changed = dict(rows[0],id='wrong')
            with self.assertRaises(ValueError):storage.Journal(folder,[changed],'baseline',True)
            with j.path.open('ab') as handle:handle.write(b'{bad}\n')
            with self.assertRaises(ValueError):storage.Journal(folder,rows,'baseline',True)
            artifact = storage.save_arrays(folder,'traces/state.npz',dict(x=np.ones((3,5),dtype=np.float32)))
            np.testing.assert_array_equal(storage.load_arrays(folder,artifact)['x'],np.ones((3,5)))
            (folder/artifact['path']).write_bytes(b'changed')
            with self.assertRaises(ValueError):storage.load_arrays(folder,artifact)


class Entries(unittest.TestCase):
    def test_one_job_one3090_all_targets_no_gpu_preview_and_argument_binding(self):
        a = submit.parse(['all','--check-args']);jobs = submit.jobs(a)
        self.assertEqual([j.model for j in jobs],['mesh','baseline'])
        args = submit.command('all',Path('/absolute/sealed.json'),'fixture')
        self.assertEqual(args[:2],['vc','submit'])
        self.assertEqual(args[args.index('-g')+1],'1');self.assertEqual(args[args.index('-p')+1],'pdgpu-3090')
        self.assertLess(len(args[args.index('-j')+1]),60)
        for job in jobs:
            parsed = config.resolve(config.parser().parse_args(config.forwarded(job)))
            self.assertEqual(job.checkpoint,parsed.checkpoint)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(submit.main(['all','--check-args']),0)
        self.assertEqual(json.loads(output.getvalue())['total_gpu_jobs'],1)

    def test_actual_cpu_subprocesses_finish_before_exactly_one_mock_vc_and_failures(self):
        for scenario in ('pass','cpu_only','mesh_fail','both_fail','vc_fail'):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp);events = []
                def admit(job,path):
                    events.append('cpu_end_'+job.model)
                    if scenario == 'both_fail' or scenario == 'mesh_fail' and job.model == 'mesh':
                        return dict(status='FAILED')
                    return dict(status='READY_FOR_GPU',bindings=dict(catalog='same',prompts='same',
                        assets='assets',checkpoint=job.model,source=config.source_identity()))
                def vc(args,**kw):
                    self.assertEqual(events[:2],['cpu_end_mesh','cpu_end_baseline'])
                    events.append('vc')
                    return types.SimpleNamespace(returncode=int(scenario == 'vc_fail'),stdout='fixture',stderr='')
                with patch.object(submit,'admit',side_effect=admit),patch.object(submit.subprocess,'run',side_effect=vc),\
                     patch.object(config,'root',return_value=root),patch.object(config,'parents'),\
                     patch.object(config,'source_identity',return_value='source'),contextlib.redirect_stdout(io.StringIO()):
                    result = submit.main(['all','--report',str(root/'submission.json'),*(['--preflight-only'] if scenario == 'cpu_only' else [])])
                self.assertEqual(events.count('vc'),int(scenario not in ('cpu_only','both_fail')))
                self.assertEqual(result,0 if scenario in ('pass','cpu_only') else 1)

    def test_gpu_actual_visibility_and_host_identifiers_not_used_as_ordinals(self):
        with patch.dict('os.environ',{'NVIDIA_VISIBLE_DEVICES':'GPU-host-uuid'},clear=True):
            frontend.bind_gpu_environment()
            self.assertNotIn('CUDA_VISIBLE_DEVICES',__import__('os').environ)
        for count in (0,2):
            with patch.object(torch.cuda,'is_available',return_value=bool(count)),patch.object(torch.cuda,'device_count',return_value=count):
                with self.assertRaises(RuntimeError):frontend.gpu()
        with patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.cuda,'device_count',return_value=1),\
             patch.object(torch.cuda,'set_device'),patch.object(torch.cuda,'get_device_name',return_value='fixture3090'):
            self.assertEqual(frontend.gpu()['device'],'cuda:0')


class ProducerRestore(unittest.TestCase):
    def test_real_stage2_producer_restore_and_named_frozen_trained_router_inventory(self):
        from test_samsone356m_stage2_compare_eval import Restore
        Restore().test_both_actual_payload_formats_complete_model_restore_without_optimizer_or_stage1()

    def test_wrong_stage1_or_stage2_schema_recipe_frozen_alias_and_inventory_rejection(self):
        from test_samsone356m_stage2_compare_eval import Restore
        Restore().test_wrong_route_stage_recipe_geometry_and_base_vs_stage1_identity_rejected()
        Restore().test_partial_nonfinite_dtype_frozen_alias_and_named_inventory_rejected()


class CompletePipeline(unittest.TestCase):
    def fixture(self,root,model,n=10):
        from test_samsone356m_stage2_compare_eval import instance
        from samsone356m_mesh_mmar_analysis import worker,preflight
        rows = [dict(sample(i,i%5),question='question',answer='two',gold_status='unique',
            prompt='question a) one b) two c)  d) four',official_record=dict(category='Semantic Layer')) for i in range(n)]
        descriptions = [dict(regions=['audio','question','readout'],base_regions=['audio','question','answer_cue'],
            token_ids=[3,4,5],token_text=['<AUDIO>','question','answer: '],candidate_ids=[3,4,5,6]) for i in range(n)]
        path = root/'metadata.json';path.write_text(json.dumps(rows),encoding='utf-8')
        a = types.SimpleNamespace(model=model,output_dir=root/model,audio_root=root/'audio',metadata_json=path)
        def admitted(*_args,**_kw):
            torch.manual_seed(1234);obj = instance(model)
            info = dict(bindings=dict(checkpoint=model,source='fixture_source',catalog=config.sha(rows),prompts=config.sha(descriptions),assets='fixture_assets'),
                model=dict(checkpoint_bytes=123),dataset_audit=dict(metadata_sha256=config.file_sha(path)),
                fixture='explicit_cpu_constructor_and_catalog_no_production_admission')
            return obj,rows,descriptions,info
        return a,rows,descriptions,admitted

    def run_fixture(self,a,rows,descriptions,admitted,*,fail_capture=None,fail_static=None):
        from samsone356m_mesh_mmar_analysis import worker,preflight
        captures,statics = [],[];original_static = engine.Engine.collect_static
        def capture(instance,path,description):
            if fail_capture is not None and len(captures) == fail_capture:
                raise RuntimeError('explicit natural-pass interruption')
            captures.append(path.name)
            # All fixture prefixes intentionally identical, allowing cached real
            # small-model outputs in the separate full1000 IO test below.
            prefix = torch.arange(48,dtype=torch.float32).reshape(1,3,16)/100
            mask = torch.ones(1,3,dtype=torch.long)
            return prefix,mask,dict(prefix_sha256=frontend.tensor_sha(prefix),mask_sha256=frontend.tensor_sha(mask),
                encoded_sha256='fixture_encoded',processed_waveform='fixture_waveform',features={'fixture':'same'},
                encoder_calls=1,projector_calls=1)
        def static(*args,**kw):
            if fail_static is not None and len(statics) == fail_static:
                raise RuntimeError('explicit static-pass interruption')
            statics.append(1);return original_static(*args,**kw)
        with patch.object(preflight,'admission',side_effect=admitted),patch.object(frontend,'capture',side_effect=capture),\
             patch.object(config,'source_identity',return_value='fixture_source'),patch.object(torch.cuda,'max_memory_allocated',return_value=0),\
             patch.object(engine.Engine,'collect_static',new=static),contextlib.redirect_stdout(io.StringIO()):
            worker.run_model(a,dict(name='CPU_tiny_fixture',count=0),device='cpu',execution_mode='direct_current_node')
        return captures,statics

    def test_real_two_pass_worker_resume_both_phases_completed_reuse_and_pack(self):
        from samsone356m_mesh_mmar_analysis import pack
        with tempfile.TemporaryDirectory() as temp,patch.object(config,'ROWS',10):
            root = Path(temp);a,rows,d,admitted = self.fixture(root,'mesh')
            with self.assertRaisesRegex(RuntimeError,'natural-pass'):
                self.run_fixture(a,rows,d,admitted,fail_capture=2)
            self.assertEqual(len(storage.recover(root/'mesh/observations.jsonl')),2)
            with (root/'mesh/observations.jsonl').open('ab') as f:f.write(b'{"partial":')
            with self.assertRaisesRegex(RuntimeError,'static-pass'):
                self.run_fixture(a,rows,d,admitted,fail_static=3)
            self.assertEqual(len(storage.recover(root/'mesh/questions.jsonl')),3)
            captures,statics = self.run_fixture(a,rows,d,admitted)
            self.assertEqual(captures,[]);self.assertEqual(len(statics),7)
            saved = (root/'mesh/questions.jsonl').read_bytes()
            captures,statics = self.run_fixture(a,rows,d,admitted)
            self.assertEqual(captures+statics,[])
            self.assertEqual(saved,(root/'mesh/questions.jsonl').read_bytes())
            b,rows,d,admitted = self.fixture(root,'baseline')
            captures,statics = self.run_fixture(b,rows,d,admitted)
            self.assertEqual(len(captures),10);self.assertEqual(statics,[])
            result = pack.pack(root);self.assertEqual(result['status'],'TRANSFER_READY')
            import tarfile
            with tarfile.open(result['archive']) as archive:
                names = archive.getnames()
                self.assertFalse(any('prefix_cache/' in name or 'observations.jsonl' in name for name in names))
                self.assertTrue(any(name.endswith('questions.jsonl') for name in names))
            data = json.loads((root/'mesh/questions.jsonl').read_text().splitlines()[0])
            self.assertEqual(set(data['decisions']),set(config.conditions('mesh')))
            # Test local scientific tables and actual static plotting from the
            # returned-format files; synthetic fixture titles stay explicit.
            spec = __import__('importlib.util',fromlist=['spec_from_file_location'])
            path = Path(__file__).resolve().parents[2]/'analyze_results.py'
            if not path.exists():path = Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis\analyze_results.py')
            s = spec.spec_from_file_location('local_mesh_analysis',path);module = spec.module_from_spec(s);s.loader.exec_module(module)
            output = root/'local_reports';output.mkdir()
            loaded = {m:storage.complete(root/m,m) for m in config.MODELS};loaded['mesh_directory'] = root/'mesh'
            conditions,summary,paired = module.behavioral(loaded,output,100,1234)
            routers,sources = module.routing(loaded,output,conditions,config,storage)
            module.figures(output,summary,paired,routers,sources,'SYNTHETIC CPU FIXTURE: ')
            self.assertEqual(len(conditions),24)
            self.assertEqual(len(list((output/'figures').glob('*.svg'))),12)
            self.assertGreater((output/'router_statistics.csv').stat().st_size,100)
            bad = json.loads((root/'mesh/calibration.json').read_text());bad['gold_used'] = True
            storage.write_json(root/'mesh/calibration.json',bad)
            with self.assertRaises(ValueError):storage.complete(root/'mesh','mesh')

    def test_direct_cpu_default_explicit_cuda_no_scheduler_and_new_output_directory(self):
        from samsone356m_mesh_mmar_analysis import direct,worker
        calls=[]
        def run(a,audit,**kwargs):
            calls.append((a,audit,kwargs))
        with patch.object(worker,'run_model',side_effect=run),\
             patch.object(torch.cuda,'max_memory_allocated',side_effect=AssertionError('CPU mode queried CUDA memory')),\
             patch.object(submit.subprocess,'run',side_effect=AssertionError('direct mode called a subprocess/scheduler')),\
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(direct.main([]),0)
        self.assertEqual(len(calls),1)
        a,audit,kwargs=calls[0]
        self.assertEqual(a.model,'mesh');self.assertEqual(a.output_dir.name,'mesh_v2')
        self.assertEqual(kwargs['device'],'cpu');self.assertEqual(audit['count'],0)
        self.assertFalse(audit['scheduler_used'])
        with patch.object(worker,'run_model',side_effect=run),patch.object(frontend,'gpu',return_value=dict(device='cuda:0',name='fixture3090',count=1)),\
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(direct.main(['--device','cuda:0']),0)
        self.assertEqual(calls[-1][2]['device'],'cuda:0')
        with patch.object(worker,'run_model',side_effect=AssertionError('preview loaded a model')),contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(direct.main(['--check-args']),0)
        self.assertEqual(json.loads(output.getvalue())['vc_calls'],0)

    def test_recorded_legacy_baseline_source_compatibility_rejects_scientific_changes(self):
        from samsone356m_mesh_mmar_analysis import compatibility
        old=json.loads((config.PACKAGE/'legacy_source_v1.json').read_text())
        current=config.source_manifest();protocol=storage.protocol_json()
        mesh=dict(source_sha256=config.sha(current),protocol=protocol)
        base=dict(source_sha256=old['source_sha256'],protocol=protocol)
        proof=compatibility.source_pair(mesh,base)
        self.assertEqual(proof['status'],'RECORDED_DIAGNOSTIC_REVISION_COMPATIBLE')
        self.assertFalse(proof['baseline_files_rewritten']);self.assertFalse(proof['baseline_rerun'])
        for kind in ('metrics','dependency','protocol','unknown_old'):
            manifest=copy.deepcopy(current);left=copy.deepcopy(mesh);right=copy.deepcopy(base)
            if kind=='metrics':manifest['collector']['metrics.py']='changed'
            elif kind=='dependency':manifest['dependencies'][next(iter(manifest['dependencies']))]='changed'
            elif kind=='protocol':right['protocol']['dtype']='float16'
            else:right['source_sha256']='unregistered'
            left['source_sha256']=config.sha(manifest)
            with patch.object(config,'source_manifest',return_value=manifest):
                with self.assertRaises(ValueError,msg=kind):compatibility.source_pair(left,right)

    def test_repaired_mesh_v2_pack_reuses_completed_legacy_baseline_without_rewriting(self):
        from samsone356m_mesh_mmar_analysis import pack,compatibility
        import tarfile
        production_protocol=config.protocol()
        # Small IO fixture count, but preserve the exact production protocol
        # metadata whose identity is the object of this compatibility test.
        with tempfile.TemporaryDirectory() as temp,patch.object(config,'ROWS',5),\
             patch.object(config,'protocol',return_value=production_protocol):
            root=Path(temp)/'remote_results';root.mkdir()
            for model in config.MODELS:
                a,rows,d,admitted=self.fixture(root,model,n=5)
                self.run_fixture(a,rows,d,admitted)
            old=json.loads((config.PACKAGE/'legacy_source_v1.json').read_text())
            # Explicitly synthesize old-vs-new source metadata around real tiny
            # results. No production report or source identity is fabricated.
            for model,source in (('mesh',config.source_identity()),('baseline',old['source_sha256'])):
                folder=root/model
                identity=json.loads((folder/'run_config.json').read_text());identity['source_sha256']=source
                if model=='baseline':
                    for key in ('device_type','execution_mode','cpu_threads'):
                        identity['execution'].pop(key,None)
                storage.write_json(folder/'run_config.json',identity)
                report=json.loads((folder/'analysis_report.json').read_text())
                report['identity_sha256']=config.sha(identity)
                storage.write_json(folder/'analysis_report.json',report)
            (root/'mesh').rename(root/'mesh_v2')
            baseline_before={p.name:p.read_bytes() for p in (root/'baseline').iterdir() if p.is_file()}
            result=pack.pack(root)
            manifest=json.loads((root/'transfer_manifest.json').read_text())
            self.assertEqual(manifest['source_compatibility']['status'],'RECORDED_DIAGNOSTIC_REVISION_COMPATIBLE')
            self.assertFalse(manifest['source_compatibility']['baseline_files_rewritten'])
            self.assertEqual(baseline_before,{p.name:p.read_bytes() for p in (root/'baseline').iterdir() if p.is_file()})
            self.assertFalse(any('mesh_v2' in name for name in manifest['files']))
            extracted=Path(temp)/'returned';extracted.mkdir()
            with tarfile.open(result['archive']) as archive:
                archive.extractall(extracted,filter='data')
            returned=extracted/root.name
            mesh=storage.complete(returned/'mesh','mesh');base=storage.complete(returned/'baseline','baseline')
            self.assertEqual(compatibility.source_pair(mesh[0],base[0]),manifest['source_compatibility'])
            spec=__import__('importlib.util',fromlist=['spec_from_file_location'])
            path=Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis\analyze_results.py')
            s=spec.spec_from_file_location('local_mesh_analysis_compatibility',path)
            module=spec.module_from_spec(s);s.loader.exec_module(module)
            with contextlib.redirect_stdout(io.StringIO()):
                module.main(['--results',str(returned),'--output',str(Path(temp)/'local_report'),
                    '--collector-code',str(config.PACKAGE.parent),'--bootstrap','100','--no-plots'])
            report=json.loads((Path(temp)/'local_report/analysis_report.json').read_text())
            self.assertEqual(report['source_compatibility']['status'],'RECORDED_DIAGNOSTIC_REVISION_COMPATIBLE')

    def test_stdlib_preview_blocks_ml_imports_and_real_bash_chain(self):
        script = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('torch','numpy','transformers','soundfile','torchaudio','pyarrow'):
            raise RuntimeError('unexpected ML import: '+name)
sys.meta_path.insert(0,Block())
sys.path[:0]=sys.argv[1:3]
sys.argv=['submit','all','--check-args']
runpy.run_module('samsone356m_mesh_mmar_analysis.submit',run_name='__main__')
'''
        child = subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(config.PACKAGE.parent),str(config.root())],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr)
        self.assertEqual(json.loads(child.stdout)['total_simultaneous_gpus'],1)
        direct_script=script.replace("['submit','all','--check-args']","['direct','--check-args']").replace(
            'samsone356m_mesh_mmar_analysis.submit','samsone356m_mesh_mmar_analysis.direct')
        child=subprocess.run([sys.executable,'-I','-S','-B','-c',direct_script,str(config.PACKAGE.parent),str(config.root())],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr)
        self.assertEqual(json.loads(child.stdout)['device'],'cpu');self.assertEqual(json.loads(child.stdout)['vc_calls'],0)
        with tempfile.TemporaryDirectory() as temp:
            import os
            folder = Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            entry = config.PACKAGE.parent/'run_samsone356m_mesh_mmar_analysis_3090.sh'
            env = dict(os.environ,RSMOL_CONDA_BASE=folder.as_posix(),MSYS_NO_PATHCONV='1',
                PYTHONPATH=os.pathsep.join([str(config.PACKAGE.parent),str(config.root()),*sys.path]))
            child = subprocess.run(['C:/Program Files/Git/bin/bash.exe',str(entry),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr)
            self.assertEqual(json.loads(child.stdout)['total_gpu_jobs'],1)


if __name__ == '__main__':
    unittest.main()
