"""Real CPU BF16 layer capture; explicit synthetic data/GPU fixtures elsewhere."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import shlex
import socket
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
from samsone356m_angular import native_inputs, native_config, model, device
from samsone356m_angular import arguments, config, inputs, runtime, metrics, knees, storage, results, worker, submit, evaluate

ROOT=Path(__file__).resolve().parents[1]


def synthetic_records(task='reasonaqa', n=None):
    groups=[('audiocaps_mcq',2000),('clotho_mcq',2000),('clotho_aqa_yesno',1000)]
    records=[]
    for group,count in groups:
        for _ in range(count):
            i=len(records);records.append(dict(index=i,key=f'{task}:{i}',id=str(i),dataset=task,group=group,category=group,
                base_prompt='fixture a) one b) two',prompt_normalized='fixture a) one b) two answer: ',prompt_ids=[3],prompt_original_ids=[3],
                candidate_labels=['a','b'],candidate_token_ids=[55,56],choice_bodies=['one','two'],choice_valid_mask=[True,True],gold_index=i%2,
                audio_ref=dict(kind='file',path='explicit_fixture_not_production_audio.wav'),audio_source_sha256='fixture_audio'))
    return records if n is None else records[:n]


def synthetic_manifest(records,task='reasonaqa'):
    return storage.seal(dict(schema=config.SCHEMA,task=task,protocol=config.protocol(task),records=records,
        source_path='explicit_fixture',source_file_sha256='fixture_source',source_manifest_sha256='fixture_native',tokenizer={},
        record_inventory_sha256=storage.object_sha(records)),'manifest_sha256')


class NumericTests(unittest.TestCase):
    def test_true_angles_not_cosine_distance_or_angle_of_mean(self):
        states=np.ones((33,2));states[0]=[1,0];states[1]=[0,3];states[2]=[-2,0]
        value=metrics.distances(states)
        self.assertAlmostEqual(value['adjacent'][0],.5)
        self.assertAlmostEqual(value['angles'][0,2],1.)
        self.assertAlmostEqual(value['norms'][1],3.)
        self.assertAlmostEqual(value['relative_update'][0],np.sqrt(10))
        np.testing.assert_allclose(value['angles'],value['angles'].T,atol=1e-15)
        np.testing.assert_array_equal(np.diag(value['angles']),np.zeros(33))
        a=np.tile([1.,0],(33,1));b=a.copy();b[1]=[0,1]
        c=a.copy();c[1]=[1,1]
        # Scaling one example changes angle-of-average, not the equal-question angular statistic.
        independent=(metrics.distances(b)['adjacent'][0]+metrics.distances(c*100)['adjacent'][0])/2
        pooled=metrics.distances((b+c*100)/2)['adjacent'][0]
        self.assertAlmostEqual(independent,.375);self.assertGreater(abs(independent-pooled),.1)
        for bad in (np.zeros((33,3)),np.full((33,3),np.nan),np.ones((32,3))):
            with self.assertRaises(ValueError):metrics.distances(bad)

    def test_bootstrap_whole_question_preserves_correlations_and_single_row(self):
        x=np.array([[1.,2.,-1.],[3.,6.,-3.],[9.,18.,-9.]])
        b=metrics.boot_means(x,251,1234)
        np.testing.assert_array_equal(b,metrics.boot_means(x,251,1234))
        np.testing.assert_allclose(b[:,1],2*b[:,0]);np.testing.assert_allclose(b[:,2],-b[:,0])
        np.testing.assert_allclose(metrics.boot_means(x[:1],5,1),np.repeat(x[:1],5,axis=0))

    def test_upstream_085_license_and_only_import_adaptation(self):
        import hashlib
        folder=config.PACKAGE/'vendor';p=storage.read_json(folder/'provenance.json')
        self.assertEqual(p['version'],'0.8.5');self.assertEqual(p['license'],'BSD-3-Clause')
        for r in p['files']:
            data=(folder/r['path']).read_bytes();self.assertEqual(hashlib.sha256(data).hexdigest(),r['adapted_sha256'])
            if r['path'].endswith('.py'):
                upstream=data.replace(b'from .numpy_compat import interpolate, argrelextrema',
                                     b'from scipy import interpolate\nfrom scipy.signal import argrelextrema')
                self.assertEqual(hashlib.sha256(upstream).hexdigest(),r['upstream_sha256'])
        from samsone356m_angular.vendor.numpy_compat import argrelextrema, Linear
        x=np.array([3.,2.,2.,4.,1.])
        # Independent clipped-neighbor definition, including equal plateaus and endpoints.
        expected=[i for i in range(len(x)) if x[i]>=x[max(i-1,0)] and x[i]>=x[min(i+1,len(x)-1)]]
        self.assertEqual(argrelextrema(x,np.greater_equal)[0].tolist(),expected)
        np.testing.assert_array_equal(Linear([1,2,4],[3,9,7])([1,2,4]),[3,9,7])
        self.assertEqual(Linear([1,2,4],[3,9,7])([1.5])[0],6.)

    def test_pinned_kneedle_reference_example_and_explicit_layers(self):
        # Public kneed example: convex decreasing [60,50,40,35,32,20,15,10,5,1].
        y=np.array([60,50,40,35,32,20,15,10,5,1],float)
        from samsone356m_angular.vendor.knee_locator import KneeLocator
        direct=KneeLocator(range(1,11),y,**knees.BASE)
        ours=knees.locate(y)
        self.assertEqual(ours['knee'],direct.knee)
        np.testing.assert_array_equal(ours['difference'],direct.y_difference)
        self.assertEqual(ours['parameters']['polynomial_degree'],2);self.assertTrue(ours['parameters']['online'])
        self.assertIsNone(knees.locate(np.ones(32))['knee'])
        self.assertIsNone(knees.locate([3,2,1])['knee'])
        mapped=knees.segments(7,5)
        self.assertEqual((mapped['encoder'],mapped['core'],mapped['decoder']),([1,7],[8,27],[28,32]))
        for e,d in ((7,None),(27,5),(0,5),(7,26)):
            self.assertEqual(knees.segments(e,d)['status'],'INVALID_BOUNDARIES')
        # Fully exercise reverse indexing with controlled knee detections.
        adjacent=np.linspace(.5,.01,32)
        with patch.object(knees,'locate',side_effect=[dict(knee=7,status='DETECTED'),dict(knee=5,status='DETECTED')]) as loc:
            value=knees.two_sided(adjacent)
        np.testing.assert_array_equal(loc.call_args_list[1].args[0],adjacent[7:][::-1])
        self.assertEqual(value['ranges']['decoder'],[28,32]);self.assertEqual(value['decoder_original_layers'],list(range(32,7,-1)))

    def test_stability_keeps_missing_cases_and_does_not_force_valid_core(self):
        sample=np.ones((3,32));summary,rows=knees.stability(sample)
        self.assertEqual(summary['valid_joint_fraction'],0)
        self.assertEqual(summary['frequencies']['encoder_end']['None']['count'],3)
        self.assertIsNone(summary['conditional_quantiles']['encoder_end']);self.assertEqual(len(rows),3)
        allvariants=knees.sensitivity(np.exp(-np.arange(32)/5))
        self.assertEqual(set(allvariants),{'primary','S_0.5','S_2.0','no_polynomial','exclude_L1','front_L1_15','front_L1_20','front_L1_25'})


class NativeCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_samsone356m_tracing import Numerics
        Numerics.setUpClass();cls.helper=Numerics()

    def test_real_32block_bf16_input_boundaries_eager_sdpa_and_final_norm(self):
        for attention in ('eager','sdpa'):
            base,r=self.helper.make(attention);rt=runtime.Runtime(base.instance);value=rt.prefix(r)
            before={k:t.clone() for k,t in rt.lm.state_dict().items()};params=[id(p) for p in rt.lm.parameters()]
            report=rt.controls_boundaries(value);self.assertTrue(report['cache_prefill_equal'])
            # Reference actual pre-block inputs; hook output differs from HF final normalized hidden state.
            expected=[];outputs=[];handles=[]
            for block in rt.original:
                handles.append(block.register_forward_pre_hook(lambda _m,args:expected.append(args[0][0,-1].detach().cpu().clone())))
                handles.append(block.register_forward_hook(lambda _m,_args,out:outputs.append((out[0] if isinstance(out,tuple) else out)[0,-1].detach().cpu().clone())))
            try:reference,_=base.forward(value)
            finally:
                for h in handles:h.remove()
            logits,states=rt.boundaries(value)
            self.assertEqual(states.shape,(33,16));self.assertEqual(states.dtype,torch.bfloat16)
            self.assertTrue(torch.equal(states,torch.stack([*expected,outputs[-1]])))
            for l in range(1,32):self.assertTrue(torch.equal(states[l],outputs[l-1]))
            self.assertTrue(torch.equal(logits,reference));self.assertTrue(torch.equal(states[0],value['prefix'][0,-1]))
            self.assertFalse(torch.equal(states[-1],rt.lm.model.norm(states[-1])))
            self.assertEqual(params,[id(p) for p in rt.lm.parameters()]);self.assertTrue(all(torch.equal(v,before[k]) for k,v in rt.lm.state_dict().items()))
            self.assertTrue(all(not b._forward_hooks and not b._forward_pre_hooks for b in rt.original))
            self.assertTrue(np.isfinite(metrics.distances(states.float().numpy())['adjacent']).all())
        self.helper.doCleanups()

    def test_capture_exception_removes_all_hooks(self):
        base,r=self.helper.make();rt=runtime.Runtime(base.instance);v=rt.prefix(r)
        with patch.object(rt,'forward',side_effect=RuntimeError('forced forward failure')):
            with self.assertRaises(RuntimeError):rt.boundaries(v)
        self.assertTrue(all(not b._forward_hooks and not b._forward_pre_hooks for b in rt.original))
        self.assertFalse(rt.lm.model.norm._forward_pre_hooks)
        self.helper.doCleanups()


class InputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.offline();common.vendor()
        from test_samsone_analysis import CohortTests
        CohortTests.setUpClass();cls.tokenizer=CohortTests.tokenizer;cls.mapping=CohortTests.mapping;cls.normalize=staticmethod(CohortTests.normalize)

    def full_native(self,task):
        records=[]
        for row in synthetic_records(task):
            g=row['group'];source=dict(id=row['id'],key=row['key'],dataset=task,category=g,
                prompt='why? a) one b) two <|endoftext|>',choice_bodies=['one','two'],gold_index=0,audio_ref=row['audio_ref'])
            if g=='clotho_aqa_yesno':source.update(prompt='is it sounding? a) yes b) no <|endoftext|>',choice_bodies=['yes','no'])
            r=native_inputs.convert(source,row['index'],task,self.tokenizer,self.mapping,self.normalize);r['audio_source_sha256']='fixture_audio';records.append(r)
        from samsone_stage1.runtime import tokenizer_contract
        order=list(range(len(records)));random.Random(1234).shuffle(order)
        return storage.seal(dict(schema=native_config.SCHEMA,task=task,protocol=native_config.protocol('tracing',task),
            records=records,shuffle_order=order,tokenizer=tokenizer_contract(self.tokenizer)),'manifest_sha256')

    def test_real_tokenizer_full5000_and1000_source_preserved_no_filter_no_old_eot(self):
        for task in config.TASKS:
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);source=self.full_native(task);path=folder/'source.json';storage.write_json(path,source);original=path.read_bytes()
                a=arguments.parse(['--task',task,'--source-manifest',str(path),'--manifest',str(folder/'new/manifest.json'),
                    '--text-model-dir',str(config.TEXT_ASSETS),'--output-dir',str(folder/'out')])
                with patch.object(native_inputs,'prepared',side_effect=lambda _:contextlib.nullcontext()),patch.object(native_inputs,'payload',return_value=(None,'fixture_audio')):
                    m=inputs.ensure(a);again=inputs.ensure(a)
                self.assertEqual(m,again);self.assertEqual(m['records'],source['records']);self.assertEqual(len(m['records']),config.rows(task))
                self.assertEqual(path.read_bytes(),original);self.assertEqual(m['record_inventory_sha256'],storage.object_sha(source['records']))
                self.assertFalse(m['protocol']['question_EOT']);self.assertFalse(m['protocol']['silence'])
                self.assertEqual(m['protocol']['partition'],'pdgpu-3090')
                if task=='reasonaqa':self.assertEqual(m['records'][-1]['candidate_labels'],['yes','no'])
                bad=copy.deepcopy(m);bad['records']=bad['records'][:500];bad=storage.seal({k:v for k,v in bad.items() if k!='manifest_sha256'},'manifest_sha256')
                with self.assertRaises(ValueError):inputs.validate(bad)
                with patch.object(native_inputs,'prepared',side_effect=lambda _:contextlib.nullcontext()),patch.object(native_inputs,'payload',return_value=(None,'changed_audio')):
                    with self.assertRaisesRegex(ValueError,'audio changed'):inputs.ensure(a)


class InfrastructureTests(unittest.TestCase):
    def test_preview_resource_source_and_quoted_paths_no_assets(self):
        for task in config.TASKS:
            a=arguments.parse(['--task',task,'--output-dir','/space dir/out','--whisper-dir','/space dir/config'])
            cmd=submit.command(a,'fixture')
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','4','32','128G','1'])
            self.assertIn(str(a.output_dir),shlex.split(cmd[-1]));self.assertIn('/space dir/config',shlex.split(cmd[-1]))
            self.assertEqual(a.source_manifest.name,'manifest.json');self.assertIn('tracing',str(a.source_manifest));self.assertNotIn('selected',str(a.source_manifest))
            self.assertEqual(evaluate.launch(a)[-len(arguments.forwarded(a)):],arguments.forwarded(a))
            with patch.object(submit.environment,'check',side_effect=AssertionError),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['--task',task,'--check-args']),0)
        for extra in (['--bootstrap-repeats','0'],['--output-dir','/out','--manifest','/out/input.json'],['--output-dir','/out','--analysis-dir','/elsewhere']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):arguments.parse(['--task','reasonaqa',*extra])

    def test_real_bash_wrappers_env_prepare_analyze_help(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1'}
            wrappers=list(config.ROOT.glob('run_samsone356m_angular_*3090.sh'));self.assertEqual(len(wrappers),1)
            for p in wrappers:
                c=subprocess.run([str(bash),p.as_posix(),'--check-args'],env=env,capture_output=True,text=True,encoding='utf-8')
                self.assertEqual(c.returncode,0,c.stderr);self.assertEqual(json.loads(c.stdout)['protocol']['partition'],'pdgpu-3090')
            for mode in ('prepare','analyze','plot','evaluate','worker','submit'):
                # worker binds before parse and is intentionally a torchrun-only internal mode.
                if mode=='worker':continue
                c=subprocess.run([str(bash),(config.PACKAGE/'run.sh').as_posix(),mode,'--help'],env=env,capture_output=True,text=True,encoding='utf-8')
                self.assertEqual(c.returncode,0,c.stderr)

    def test_submit_preflight_failure_and_preflight_only_never_vc(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);checkpoint=folder/'checkpoint';checkpoint.write_bytes(b'fixture')
            with patch.object(submit.environment,'check',return_value=dict(status='FAILED')),patch.object(submit.subprocess,'run',side_effect=AssertionError),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['--task','reasonaqa','--report',str(folder/'failed.json')]),1)
            self.assertFalse(storage.read_json(folder/'failed.json')['vc_attempted'])
            with patch.object(submit.environment,'check',return_value=dict(status='ENVIRONMENT_READY')),patch.object(submit.model if hasattr(submit,'model') else model,'validate_assets',return_value={}),patch.object(submit.inputs,'ensure',return_value=dict(manifest_sha256='fixture',records=[1]*5000)),patch.object(submit.subprocess,'run',side_effect=AssertionError),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['--task','reasonaqa','--checkpoint',str(checkpoint),'--preflight-only','--report',str(folder/'ready.json')]),0)
            self.assertEqual(storage.read_json(folder/'ready.json')['status'],'READY_FOR_GPU')

    def test_coordinator_torchrun_failure_and_unowned_output_untouched(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);argv=['--task','reasonaqa','--output-dir',str(folder/'out')]
            ident=storage.seal(dict(protocol=config.protocol('reasonaqa'),fixture=True))
            with patch.object(evaluate.environment,'check',return_value=dict(status='ENVIRONMENT_READY')),patch.object(evaluate.inputs,'ensure',return_value={}),patch.object(evaluate,'identity',return_value=ident),patch.object(evaluate.subprocess,'run',return_value=types.SimpleNamespace(returncode=7)),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(argv),1)
            r=storage.read_json(folder/'out/analysis_report.json');self.assertEqual(r['failed_phase'],'torchrun');self.assertIn('exited 7',r['error'])
            before=(folder/'out/analysis_report.json').read_bytes()
            with patch.object(evaluate.environment,'check',return_value=dict(status='ENVIRONMENT_READY')),patch.object(evaluate.inputs,'ensure',return_value={}),patch.object(evaluate,'identity',return_value=storage.seal(dict(other_identity=True))),patch.object(evaluate.subprocess,'run',side_effect=AssertionError),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(argv),1)
            self.assertEqual((folder/'out/analysis_report.json').read_bytes(),before)

    def test_interrupted13_questions_resumes_only_remaining7(self):
        records=synthetic_records(n=20)
        class SmallRuntime:
            calls=0
            stop=True
            def prefix(self,_):return dict(prefix=torch.ones(1,53,960,dtype=torch.bfloat16),mask=torch.ones(1,53))
            def controls_boundaries(self,_):return dict(status='PASS',fixture=True)
            def boundaries(self,_):
                if self.stop and self.calls==13:raise RuntimeError('fixture interruption')
                self.calls+=1
                logits=torch.zeros(34111,dtype=torch.bfloat16);logits[55]=2
                state=torch.ones(33,960,dtype=torch.bfloat16);state[:,0]=torch.arange(33)+1
                return logits,state
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);root=folder/'ranks/rank00';root.mkdir(parents=True)
            rt=SmallRuntime();a=types.SimpleNamespace(output_dir=folder);identity={'sha256':'run'}
            with self.assertRaisesRegex(RuntimeError,'interruption'):worker.process(a,rt,identity,records,list(range(20)),root)
            self.assertEqual(len(storage.read_rows(root/'samples.jsonl')),13)
            rt.stop=False;rt.calls=0
            p=worker.process(a,rt,identity,records,list(range(20)),root)
            self.assertEqual(rt.calls,7);self.assertEqual(p,dict(completed=20,total=20))
            self.assertEqual([r['index'] for r in storage.read_rows(root/'samples.jsonl')],list(range(20)))

    def test_durable_partial_bad_row_mismatched_cache_and_progress(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);r=synthetic_records(n=1)[0];identity={'sha256':'run'};root=folder/'ranks/rank00';root.mkdir(parents=True)
            states=torch.randn(33,960).bfloat16();m=metrics.distances(states.float().numpy());d={'logprobs':[-1.,-2.],'probabilities':[np.exp(-1.),np.exp(-2.)],'predicted_index':0,'correct':True,'gold_probability':np.exp(-1.)}
            storage.tensor_write(worker.feature_path(folder,0),states,worker.expected(identity,r))
            path=root/'samples.jsonl';storage.append(path,dict(index=0,key=r['key'],run_sha256='run',record_sha256=storage.object_sha(r),decision=d,
                **{k:m[k].tolist() for k in ('adjacent','norms','relative_update')}))
            with path.open('ab') as f:f.write(b'{"partial":')
            self.assertEqual(worker.journal(path,identity,[r],{0})[1],{0});self.assertEqual(len(list(root.glob('*.partial-*.bin'))),1)
            storage.write_json(root/'progress.json',dict(run_sha256='run',completed=2,total=1))
            with self.assertRaisesRegex(ValueError,'progress'):worker.journal(path,identity,[r],{0})
            with self.assertRaises(ValueError):worker.journal(path,{'sha256':'other'},[r],{0})
            with worker.feature_path(folder,0).open('ab') as f:f.write(b'bad')
            with self.assertRaisesRegex(ValueError,'cache'):worker.read_feature(folder,identity,r)
            with path.open('ab') as f:f.write(b'bad complete\n')
            with self.assertRaisesRegex(ValueError,'complete'):storage.read_rows(path)

    def test_real_four_process_gloo_extraction_full5000_resume_cpu_finalize(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);records=synthetic_records();manifest=synthetic_manifest(records)
            path=folder/'manifest.json';storage.write_json(path,manifest);output=folder/'output';output.mkdir()
            identity=storage.seal(dict(manifest_sha256=manifest['manifest_sha256'],checkpoint_sha256='fixture_checkpoint',protocol=config.protocol('reasonaqa')))
            storage.write_json(output/'run_config.json',identity)
            a=arguments.parse(['--task','reasonaqa','--manifest',str(path),'--output-dir',str(output),'--bootstrap-repeats','5'])
            env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'CUDA_VISIBLE_DEVICES':','.join(map(str,range(4))),
                 'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','USE_LIBUV':'0'}
            cmd=[sys.executable,'-B',str(ROOT/'tests/samsone356m_angular_cpu_worker.py'),*arguments.forwarded(a)]
            for invocation in range(2):
                with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
                processes=[];logs=[]
                try:
                    for rank in range(4):
                        stream=(folder/f'gloo{invocation}_{rank}.log').open('wb');logs.append(stream)
                        rank_env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank),'WORLD_SIZE':'4','LOCAL_WORLD_SIZE':'4','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),'FIXTURE_RESUMED':str(invocation)}
                        processes.append(subprocess.Popen(cmd,env=rank_env,stdout=stream,stderr=subprocess.STDOUT))
                    for rank,proc in enumerate(processes):
                        self.assertEqual(proc.wait(timeout=150),0,(folder/f'gloo{invocation}_{rank}.log').read_text(encoding='utf-8',errors='replace')[-10000:])
                finally:
                    for proc in processes:
                        if proc.poll() is None:proc.terminate()
                    for proc in processes:proc.wait(timeout=15)
                    for stream in logs:stream.close()
                self.assertEqual(sum(len(storage.read_rows(output/f'ranks/rank{r:02d}/samples.jsonl')) for r in range(4)),5000)
            complete=results.merge(a,manifest,identity);self.assertEqual(complete['feature_shape'],[5000,33,960])
            report=results.analyze(output,a.analysis_dir,5,1234)
            self.assertEqual(report['n'],5000);self.assertIn(report['status'],('PASS','PASS_NUMERIC_PLOTS_UNAVAILABLE'))
            curves=list(__import__('csv').DictReader((a.analysis_dir/'curves.csv').open(encoding='utf-8-sig')))
            self.assertEqual(sum(r['group']=='all' and r['span']=='1' for r in curves),32)
            self.assertEqual(sum(r['group']=='all' and r['span']=='15' for r in curves),18)
            b=storage.read_json(a.analysis_dir/'boundaries.json');self.assertEqual(b['all']['n'],5000)
            self.assertEqual(b['audiocaps_mcq']['n'],2000);self.assertEqual(b['clotho_mcq']['n'],2000);self.assertEqual(b['clotho_aqa_yesno']['n'],1000)
            # CPU replay requires only merged output, never models, original audio or manifests.
            with patch.object(runtime,'load',side_effect=AssertionError):results.analyze(output,output/'cpu_replay',2,3)
            with (output/'last_token_states.npz').open('ab') as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'):results.load_raw(output)


class AdaptationTests(unittest.TestCase):
    def test_binding_four_distinct_devices_and_complete5000_shards(self):
        env=dict(RANK='0',LOCAL_RANK='0',WORLD_SIZE='4',LOCAL_WORLD_SIZE='4',CUDA_VISIBLE_DEVICES='3,2,1,0')
        all_indices=[]
        for rank in range(4):
            binding=device.device_binding(dict(env,RANK=str(rank),LOCAL_RANK=str(rank)))
            self.assertEqual(binding['worker_cuda_visible_devices'],str(3-rank))
            own=list(range(rank,5000,4));self.assertEqual(len(own),1250);all_indices+=own
        self.assertEqual(sorted(all_indices),list(range(5000)))
        for change in (dict(WORLD_SIZE='8'),dict(LOCAL_WORLD_SIZE='8'),dict(CUDA_VISIBLE_DEVICES='0,0,1,2'),dict(LOCAL_RANK='4')):
            with self.assertRaises(ValueError):device.device_binding(dict(env,**change))
        self.assertEqual(evaluate.launch(arguments.parse(['--task','reasonaqa']))[7],'--nproc_per_node=4')

    def test_missing_default_source_cpu_prepares_same_pool_custom_missing_refused(self):
        helper=InputsTests();helper.setUpClass();source=helper.full_native('reasonaqa')
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);native=folder/'source/manifest.json'
            a=arguments.parse(['--task','reasonaqa','--source-manifest',str(native),'--manifest',str(folder/'angular/manifest.json'),'--output-dir',str(folder/'out')])
            seen=[]
            def prepare(args):
                seen.append(copy.copy(args));storage.write_json(args.manifest,source)
                return source
            with patch.object(config,'source',return_value=native),patch.object(native_inputs,'ensure',side_effect=prepare),patch.object(native_inputs,'prepared',side_effect=lambda _:contextlib.nullcontext()),patch.object(native_inputs,'payload',return_value=(None,'fixture_audio')):
                m=inputs.ensure(a);inputs.ensure(a)
            self.assertEqual(len(seen),1);self.assertEqual(seen[0].method,'tracing')
            self.assertEqual(seen[0].source_manifest,native_config.source('tracing','reasonaqa'))
            self.assertEqual(seen[0].text_model_dir,str(config.ROOT/'samsone356m_tracing/assets/smollm2-360m'))
            self.assertEqual(len(m['records']),5000)
            a.source_manifest=folder/'missing_custom.json'
            with patch.object(native_inputs,'ensure',side_effect=AssertionError):
                with self.assertRaises(FileNotFoundError):inputs.ensure(a)

    def test_original360_meta_inventory_and_wrong135_rejected(self):
        a=arguments.parse(['--task','reasonaqa']);audit=model.validate_assets(a)
        self.assertEqual((audit['text_config']['num_hidden_layers'],audit['text_config']['hidden_size']),(32,960))
        from transformers import AutoConfig,AutoModelForCausalLM
        definition=AutoConfig.from_pretrained(config.TEXT_ASSETS,local_files_only=True);definition.vocab_size=34111
        with torch.device('meta'):lm=AutoModelForCausalLM.from_config(definition)
        self.assertEqual(len(lm.model.layers),32);self.assertEqual(lm.model.layers[-1].mlp.up_proj.out_features,2560)
        self.assertEqual(lm.model.layers[0].self_attn.k_proj.out_features,320)
        self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
        a.text_model_dir=str(ROOT/'.cache/samsone_tokenizer_reference')
        with self.assertRaises((ValueError,OSError)):model.validate_assets(a)

    def test_same_vocab_altered_bpe_and_wrong_compute_config_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for p in config.TEXT_ASSETS.glob('*.json'):(folder/p.name).write_bytes(p.read_bytes())
            a=arguments.parse(['--task','reasonaqa','--text-model-dir',str(folder)])
            p=folder/'config.json';original=json.loads(p.read_text())
            for key,value in (('hidden_act','relu'),('attention_bias',True),('rope_theta',10000),('use_cache',False)):
                p.write_text(json.dumps(dict(original,**{key:value})))
                with self.assertRaisesRegex(ValueError,'original SmolLM2-360M config'):model.validate_assets(a)
            p.write_text(json.dumps(original))
            p=folder/'tokenizer.json';data=json.loads(p.read_text(encoding='utf-8'))
            data['model']['merges'][0],data['model']['merges'][1]=data['model']['merges'][1],data['model']['merges'][0]
            p.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'complete tokenizer BPE'):model.validate_assets(a)

    def test_real960_gqa15_5_short_capture(self):
        from test_samsone356m_tracing import Numerics
        Numerics.setUpClass();helper=Numerics()
        try:
            base,r=helper.make(width=960,layers=2);rt=runtime.Runtime(base.instance)
            with patch.object(config,'LAYERS',2),patch.object(config,'BOUNDARIES',3):
                value=rt.prefix(r);self.assertTrue(rt.controls_boundaries(value)['capture_logits_equal'])
                _,states=rt.boundaries(value);self.assertEqual(states.shape,(3,960))
        finally:helper.doCleanups()


if __name__=='__main__':unittest.main()
