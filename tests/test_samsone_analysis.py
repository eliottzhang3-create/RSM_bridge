"""Offline real BF16 thirty-block controls plus explicitly synthetic cohort fixtures."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
from samsone_analysis import arguments,config,storage,inputs,results,runtime,submit,evaluate,device

ROOT=Path(__file__).resolve().parents[1]


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.offline();common.vendor();torch.set_num_threads(1)
        from test_samsone_stage1 import TensorTests
        TensorTests.setUpClass();cls.fixture=TensorTests()

    def make(self,attention='sdpa'):
        from samsone.inference.models import Samsone134M
        from samsone.data.preprocessing.audio import ToMono,CropOrPad
        instance=Samsone134M.__new__(Samsone134M)
        torch.manual_seed(1234)
        instance.model=self.fixture.model().to(torch.bfloat16).eval().requires_grad_(False)
        instance.model.text_model.model.set_attn_implementation(attention)
        instance.device=torch.device('cpu');instance.dtype=torch.bfloat16;instance.max_new_tokens=100
        instance._original_to_pruned_token_id={i:i for i in range(32)}
        class Features(torch.nn.Module):
            def forward(self,wave,mask):
                # Explicit tiny frontend/encoder fixture, sensitive to zero waveform.
                return {'input_features':torch.ones(1,50,384)*(wave.abs().mean()+.125)}
        instance.feature_extractor=Features();instance.to_mono=ToMono();instance.crop_or_pad=CropOrPad(480000)
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        path=Path(temp.name)/'stereo.wav'
        import soundfile as sf
        sf.write(path,np.stack((np.sin(np.arange(32000)/17),np.cos(np.arange(32000)/29)),1),8000,subtype='PCM_16')
        r=dict(index=0,key='fixture',base_prompt='WHAT? a) one b) two',prompt_normalized='what? a) one b) two answer: ',
               prompt_ids=[3,3,3],audio_ref=dict(kind='file',path=str(path)),candidate_token_ids=[4,5],choice_valid_mask=[True,True],gold_index=0)
        r['audio_source_sha256']=inputs.payload(r)[1]
        return runtime.Runtime(instance),r

    def test_real_bf16_native_prefix_cache_prefill_and_capture_eager_sdpa(self):
        for attention in ('eager','sdpa'):
            rt,r=self.make(attention);v=rt.prefix(r)
            self.assertEqual(v['prefix'].shape,(1,55,16));self.assertEqual(v['prefix'].dtype,torch.bfloat16)
            self.assertTrue(all(p.dtype==torch.bfloat16 for p in rt.instance.model.parameters()))
            report=rt.controls(v)
            self.assertTrue(report['cache_prefill_equal']);self.assertTrue(report['capture_equal'])
            self.assertFalse('generate' in rt.lm.__dict__)
            self.assertTrue(torch.equal(v['prefix'][0,0],v['prefix'][0,51]))
            bad=copy.deepcopy(r);bad['prompt_ids']=[4,4,4]
            with self.assertRaisesRegex(ValueError,'IDs differ'):rt.prefix(bad)

    def test_all_28_single_and_20_triplet_routes_independent_identity_exact(self):
        for attention in ('eager','sdpa'):
            rt,r=self.make(attention);v=rt.prefix(r)
            before={k:t.clone() for k,t in rt.instance.model.state_dict().items()}
            baseline,_=rt.forward(v)
            for method in ('ablation','triplet'):
                for dropped in config.conditions(method)[1:]:
                    a,_=rt.forward(v,drop=dropped);b,_=rt.forward(v,drop=dropped,identity_reference=True)
                    self.assertTrue(torch.equal(a,b),(attention,dropped))
                    self.assertEqual(tuple(rt.lm.model.layers),rt.original)
            after,_=rt.forward(v);self.assertTrue(torch.equal(baseline,after))
            self.assertTrue(all(torch.equal(t,before[k]) for k,t in rt.instance.model.state_dict().items()))
            self.assertEqual([layer.self_attn.layer_idx for layer in rt.original],list(range(30)))

    def test_raw_post_block_three_views_exclude_sep_and_final_norm(self):
        rt,r=self.make();v=rt.prefix(r);logits,pooled=rt.forward(v,capture='pooled')
        raw=[]
        handles=[layer.register_forward_hook(lambda _m,_a,out:raw.append((out[0] if isinstance(out,tuple) else out).float().cpu().clone())) for layer in rt.original]
        try:reference,_=rt.forward(v)
        finally:
            for h in handles:h.remove()
        self.assertTrue(torch.equal(logits,reference));self.assertEqual(pooled.shape,(30,3,16))
        for i,h in enumerate(raw):
            self.assertTrue(torch.equal(pooled[i,0],h[0,1:51].mean(0)))
            self.assertTrue(torch.equal(pooled[i,1],h[0,52:].mean(0)))
            self.assertTrue(torch.equal(pooled[i,2],h[0,-1]))
        self.assertFalse(torch.equal(pooled[-1,2],rt.lm.model.norm(raw[-1].to(torch.bfloat16))[0,-1].float()))

    def test_silence_raw_state_layer0_layer30_and_all_patches(self):
        for attention in ('eager','sdpa'):
            rt,r=self.make(attention);v=rt.prefix(r);silence=rt.silence(v)
            self.assertTrue(torch.equal(v['prefix'][:,[0,51]],silence['prefix'][:,[0,51]]))
            self.assertTrue(torch.equal(v['prefix'][:,52:],silence['prefix'][:,52:]))
            self.assertFalse(torch.equal(v['prefix'][:,1:51],silence['prefix'][:,1:51]))
            self.assertTrue(bool((silence['prefix'][:,1:51]!=0).any())) # silence features still pass through the encoder/projector
            report=rt.controls(v,tracing=True);self.assertTrue(report['layer30_full_vocab_equals_clean'])
            clean,states=rt.forward(v,capture='text');self.assertEqual(states.dtype,torch.bfloat16)
            self.assertEqual(states.shape,(30,3,16))
            for layer in range(1,31):
                patched,_=rt.forward(silence,patch_layer=layer,patch=states[layer-1].unsqueeze(0))
                self.assertEqual(patched.dtype,torch.bfloat16)
                if layer==30:self.assertTrue(torch.equal(clean,patched))


class CohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.offline();common.vendor()
        from transformers import AutoTokenizer
        from samsone.inference.models import Samsone134M
        cls.tokenizer=AutoTokenizer.from_pretrained(ROOT/'.cache/samsone_tokenizer_reference',local_files_only=True)
        cls.mapping={int(v):int(k) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
        cls.normalize=staticmethod(Samsone134M._normalise_prompt)

    def source(self,**extra):
        return dict(id='id',key='fixture:id',dataset='mmar',category='Semantic Layer',prompt='WHY? a) One b) two <|endoftext|>',
                    choice_bodies=['one','two'],gold_index=1,audio_ref={'kind':'file','path':'fixture.wav'},**extra)

    def test_real_full_tokenizer_no_eot_letters_and_yesno_preserve_blank_slots(self):
        row=self.source();r=inputs.convert(row,0,'mmar',self.tokenizer,self.mapping,self.normalize)
        self.assertEqual(r['prompt_normalized'],'why? a) one b) two answer: ')
        self.assertNotIn(0,r['prompt_ids']);self.assertEqual(r['candidate_token_ids'],[55,56])
        row.update(choice_bodies=['one','','three','four','five','six'],choice_valid_mask=[True,False,True,True,True,True],gold_index=None)
        r=inputs.convert(row,0,'mmar',self.tokenizer,self.mapping,self.normalize)
        self.assertEqual(r['candidate_token_ids'],list(range(55,61)));self.assertIsNone(r['gold_index'])
        row.update(category='clotho_aqa_yesno',choice_bodies=['yes','no'],choice_valid_mask=[True,True],gold_index=0)
        r=inputs.convert(row,0,'reasonaqa',self.tokenizer,self.mapping,self.normalize)
        self.assertEqual(r['candidate_token_ids'],[8535,3940]);self.assertEqual(r['candidate_labels'],['yes','no'])
        row['prompt']='unexpected <|endoftext|> in middle'
        with self.assertRaises(ValueError):inputs.convert(row,0,'reasonaqa',self.tokenizer,self.mapping,self.normalize)

    def test_native_source_prompt_used_and_calibration_same_cohort_metadata(self):
        for group in config.GROUPS['calibration']:
            row=self.source();row.update(dataset=group,source_prompt='Full ORIGINAL question a) one b) two',prompt='truncated <|endoftext|>')
            r=inputs.convert(row,5,'calibration',self.tokenizer,self.mapping,self.normalize)
            self.assertEqual(r['group'],group);self.assertIn('full original',r['prompt_normalized'])
            self.assertEqual(r['audio_ref'],row['audio_ref']);self.assertEqual(r['index'],5)
        self.assertEqual(len(inputs.mapping_groups()),27)

    def test_full_vocab_probabilities_not_candidate_softmax_and_ties_nulls(self):
        r=dict(candidate_token_ids=[1,2,3,4,5,6],choice_valid_mask=[True,False,True,True,True,True],gold_index=5)
        x=torch.zeros(34111,dtype=torch.bfloat16);x[2]=100;x[5]=2;x[6]=2
        d=runtime.decision(r,x)
        self.assertEqual(d['predicted_index'],4);self.assertIsNone(d['logprobs'][1]);self.assertIsNone(d['probabilities'][1])
        self.assertLess(d['gold_probability'],1e-30)
        self.assertEqual(d['logprobs'][5],float(x.float().log_softmax(-1)[6]))
        saved=copy.deepcopy(d);saved['gold_probability']=np.nextafter(saved['gold_probability'],1.).item();runtime.same_decision(d,saved)
        saved['logprobs'][5]+=1e-5
        with self.assertRaises(ValueError):runtime.same_decision(d,saved)

    def test_reason_first500_global_shuffle_not_rank_order_and_shortage(self):
        order=list(range(5000));random.Random(1234).shuffle(order)
        manifest=dict(task='reasonaqa',manifest_sha256='fixture',records=[dict(group=config.REASON_GROUPS[i%3]) for i in range(5000)],shuffle_order=order)
        screen=[dict(index=i,eligible=i%2==0,reason='qualifying' if i%2==0 else 'clean_incorrect') for i in range(5000)]
        ranked=[r for rank in range(8) for r in screen[rank::8]]
        selection=results.select(manifest,ranked)
        self.assertEqual(selection['selected_indices'],sorted([i for i in order if i%2==0][:500]));self.assertEqual(selection['qualifying'],2500)
        for r in screen:r.update(eligible=r['index']<499,reason='qualifying' if r['index']<499 else 'clean_incorrect')
        selection=results.select(manifest,screen);self.assertEqual(selection['status'],'INSUFFICIENT_QUALIFYING');self.assertEqual(selection['selected_indices'],[])

    def test_benchmark_trace_all_qualifying_zero_and_empty_rank(self):
        manifest=dict(task='mmau',manifest_sha256='fixture',records=[dict(group='perception') for i in range(1000)],shuffle_order=list(reversed(range(1000))))
        for count in (0,3,693,1000):
            rows=[dict(index=i,eligible=i<count,reason='qualifying' if i<count else 'clean_incorrect') for i in range(1000)]
            result=results.select(manifest,rows)
            self.assertEqual(len(result['selected_indices']),count)
            self.assertEqual(result['status'],'SELECTED' if count else 'NO_QUALIFYING')
        r={'gold_index':None};self.assertEqual(results.eligible(r,{},{}),(False,'unmapped_gold'))
        with self.assertRaises(ValueError):results.merge([[dict(index=0),dict(index=0)]],[0])

    def test_rr_unclipped_no_epsilon_bootstrap_question_weighted(self):
        self.assertEqual(results.rr(.1,.4,.2),-.5);self.assertAlmostEqual(results.rr(.8,.4,.2),3)
        self.assertAlmostEqual(results.rr(2e-20,1e-20,0),2.)
        with self.assertRaises(ValueError):results.rr(1,.1,.1)
        stats=results.rr_stats([dict(rr=-1),dict(rr=3)])
        self.assertEqual(stats['mean'],1);self.assertEqual(stats['negative'],1);self.assertEqual(stats['above_one'],1)
        self.assertEqual(stats,results.rr_stats([dict(rr=-1),dict(rr=3)]));self.assertIsNone(results.rr_stats([])['mean'])

    def test_original_ckas_metrics_copied_exact_and_global_100(self):
        from samsone_analysis import metrics
        self.assertEqual((config.PACKAGE/'metrics.py').read_bytes(),(config.ROOT/'mizar_layer_cka/metrics.py').read_bytes())
        self.assertEqual((config.PACKAGE/'mmau_mapping.json').read_bytes(),(config.ROOT/'mizar_benchmark_tracing/mmau_mapping.json').read_bytes())
        rng=np.random.default_rng(3);features=rng.normal(size=(30,100,24))
        standard=metrics.matrix(features);debiased=metrics.matrix(features,True)
        self.assertEqual(standard.shape,(30,30));self.assertTrue(np.any(debiased<0))
        np.testing.assert_allclose(np.diag(standard),1,atol=1e-12)
        means,stds=metrics.permutation_null(features,True,3,1234);self.assertEqual(means.shape,(30,30));self.assertTrue((stds>=0).all())

    def test_freeze_real_tokenizer_original100_and_reject_changed_audio(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);audio=folder/'source.wav'
            import soundfile as sf
            sf.write(audio,np.zeros(1600),16000,subtype='PCM_16')
            rows=[]
            for group in config.GROUPS['calibration']:
                for i in range(25):
                    row=self.source();row.update(id=f'{group}-{i}',key=f'{group}:{i}',dataset=group,audio_ref=dict(kind='file',path=str(audio)))
                    rows.append(row)
            source=folder/'original.json';storage.write_json(source,storage.seal(dict(records=rows,training_sha='irrelevant_old_training_source'),'manifest_sha256'))
            a=arguments.parse(['--method','cka','--task','calibration','--source-manifest',str(source),
                               '--manifest',str(folder/'native/manifest.json'),'--output-dir',str(folder/'output'),
                               '--text-model-dir',str(ROOT/'.cache/samsone_tokenizer_reference')])
            frozen=inputs.ensure(a);self.assertEqual([r['key'] for r in frozen['records']],[r['key'] for r in rows])
            self.assertTrue(all(0 not in r['prompt_ids'] for r in frozen['records']));self.assertEqual(inputs.ensure(a),frozen)
            self.assertEqual(storage.read_json(source)['training_sha'],'irrelevant_old_training_source')
            with audio.open('ab') as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError,'audio changed'):inputs.ensure(a)


class InfrastructureTests(unittest.TestCase):
    def plots(self,directory,method,expected):
        from samsone_analysis.plot import render
        report=render(directory,method)
        if report['status']=='UNAVAILABLE':
            self.assertIn('matplotlib',report['error'])
            self.assertTrue((directory/('restoration.csv' if method=='tracing' else 'cka.csv')).exists())
        else:
            self.assertEqual(report['status'],'PASS');self.assertEqual(len(report['files']),expected)

    def test_eight_gpu_binding_and_argument_contracts(self):
        env=dict(RANK='5',LOCAL_RANK='5',WORLD_SIZE='8',LOCAL_WORLD_SIZE='8',CUDA_VISIBLE_DEVICES='7,6,5,4,3,2,1,0')
        self.assertEqual(device.device_binding(env)['worker_cuda_visible_devices'],'2')
        env['WORLD_SIZE']='4'
        with self.assertRaises(ValueError):device.device_binding(env)
        for method,task in config.TASKS:
            a=arguments.parse(['--method',method,'--task',task,'--check-args'])
            self.assertFalse(config.protocol(method,task)['question_EOT']);self.assertEqual(config.protocol(method,task)['parameters'],'bfloat16')
            self.assertEqual([evaluate.launch(a)[evaluate.launch(a).index('--nproc_per_node=8')]],['--nproc_per_node=8'])
        self.assertEqual(len(config.conditions('ablation'))*1000*2,58000);self.assertEqual(len(config.conditions('triplet'))*1000*2,42000)

    def test_real_bash_all_eight_entrypoints_and_vc_quoted_arguments(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'
                +f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1'}
            output=folder/'output with spaces'
            wrappers=list(config.ROOT.glob('run_samsone_*3090.sh'));self.assertEqual(len(wrappers),8)
            for path in wrappers:
                completed=subprocess.run([str(bash),path.as_posix(),'--check-args','--output-dir',output.as_posix()],env=env,capture_output=True,text=True)
                self.assertEqual(completed.returncode,0,completed.stderr)
                report=json.loads(completed.stdout);cmd=report['vc_args']
                self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','8','64','256G','1'])
                self.assertIn(str(output.absolute()),shlex.split(cmd[-1]));self.assertLess(len(cmd[cmd.index('-j')+1]),60)
                syntax=subprocess.run([str(bash),'-n',path.as_posix()],capture_output=True,text=True);self.assertEqual(syntax.returncode,0,syntax.stderr)

    def test_partial_journal_backup_bad_complete_identity_and_atomic_bf16_cache(self):
        from samsone_analysis.worker import journal
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);r={'index':0,'key':'fixture'};identity={'sha256':'run'}
            path=folder/'raw.jsonl';storage.append(path,dict(index=0,run_sha256='run',record_sha256=storage.object_sha(r)))
            with path.open('ab') as f:f.write(b'{"partial":')
            rows,done=journal(path,identity,[r],{0});self.assertEqual(done,{0});self.assertEqual(len(list(folder.glob('*.partial-*.bin'))),1)
            storage.write_json(folder/'progress.json',dict(phase='raw',completed=2,total=1))
            with self.assertRaisesRegex(ValueError,'progress'):journal(path,identity,[r],{0})
            storage.write_json(folder/'progress.json',dict(phase='raw',completed=0,total=1))
            with self.assertRaises(ValueError):journal(path,{'sha256':'different'},[r],{0})
            with path.open('ab') as f:f.write(b'bad\n')
            with self.assertRaises(ValueError):storage.read_rows(path)
            tensor=torch.randn(30,3,16).bfloat16();file=folder/'states.pt';storage.tensor_write(file,tensor,dict(kind='raw'))
            loaded,_=storage.tensor_read(file,dict(kind='raw'));self.assertTrue(torch.equal(loaded,tensor));self.assertEqual(loaded.dtype,torch.bfloat16)
            with file.open('ab') as f:f.write(b'bad')
            with self.assertRaises(ValueError):storage.tensor_read(file,dict(kind='raw'))

    def test_full1000_ablation_aggregates_all_groups_unmapped_gold_and_changes(self):
        for method,task in (('ablation','mmau'),('triplet','mmar')):
            records=[]
            for group,count in config.GROUPS[task].items():records.extend(dict(group=group,gold_index=None if i<5 and task=='mmar' else 0) for i in range(count))
            by_condition={config.condition_name(c):[dict(index=i,decision=dict(correct=records[i]['gold_index'] is not None and (i+len(c))%3==0,predicted_index=i%2)) for i in range(1000)] for c in config.conditions(method)}
            with tempfile.TemporaryDirectory() as temp:
                report=results.ablation(Path(temp),dict(records=records),by_condition)
                self.assertEqual(report['total_forward_decisions'],1000*len(config.conditions(method)))
                allrows=[r for r in report['summaries'] if r['group']=='all'];self.assertTrue(all(r['n']==1000 for r in allrows))
                self.assertTrue((Path(temp)/'accuracy.csv').exists())

    def test_submit_failure_no_vc_and_torchrun_nonzero_report(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            with patch.object(submit.environment,'check',return_value={'status':'FAILED'}),patch.object(submit.subprocess,'run',side_effect=AssertionError),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['--method','cka','--task','calibration','--report',str(folder/'submit.json')]),1)
            self.assertFalse(storage.read_json(folder/'submit.json')['vc_attempted'])
            a=['--method','cka','--task','calibration','--output-dir',str(folder/'out')]
            with patch.object(evaluate.environment,'check',return_value={'status':'ENVIRONMENT_READY'}),patch.object(evaluate.inputs,'ensure',return_value={}),patch.object(evaluate,'identity',return_value=storage.seal({'fixture':1})),patch.object(evaluate.subprocess,'run',return_value=types.SimpleNamespace(returncode=7)),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(a),1)
            report=storage.read_json(next((folder/'out').glob('failure_*.json')));self.assertEqual(report['failed_phase'],'torchrun')
            self.assertIn('exited 7',report['error'])

    def test_tracing_complete30_layers_outputs_unclipped_rr_and_rowmap(self):
        selected=[1,3,9]
        records=[dict(index=i,key=f'fixture:{i}',group='perception' if i%2 else 'reasoning') for i in range(10)]
        screening=[dict(index=i,clean=dict(gold_probability=.4),silent=dict(gold_probability=.2)) for i in range(10)]
        layers={l:[dict(index=i,layer=l,decision=dict(gold_probability=.1 if l==1 else .8 if l==2 else .4)) for i in selected] for l in range(1,31)}
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            report=results.tracing(directory,dict(records=records),dict(selected_indices=selected),screening,layers)
            matrix=np.load(directory/'rr_matrix.npy');self.assertEqual(matrix.shape,(3,30))
            np.testing.assert_allclose(matrix[:,0],-.5);np.testing.assert_allclose(matrix[:,1],3)
            self.assertEqual(report['total_patches'],90)
            self.assertEqual([r['index'] for r in storage.read_json(directory/'row_map.json')],selected)
            self.plots(directory,'tracing',6)

    def test_cka_real_global_merge_outputs_six_matrices_and_plots(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);records=[dict(index=i,key=f'fixture:{i}',dataset=list(config.GROUPS['calibration'])[i//25]) for i in range(100)]
            rng=np.random.default_rng(1234);rows=[];expected=[]
            for i,r in enumerate(records):
                features=torch.from_numpy(rng.normal(size=(30,3,576)).astype(np.float32));expected.append(features.numpy())
                digest=storage.object_sha(r);rows.append(dict(index=i,record_sha256=digest))
                storage.tensor_write(directory/'features'/f'{i:05d}.pt',features,dict(index=i,row_sha256=digest))
            parts=[rows[rank::8] for rank in range(8)]
            report=results.cka(directory,dict(records=records),results.merge(parts,range(100)),1)
            with np.load(directory/'pooled_features.npz') as saved,np.load(directory/'cka_matrices.npz') as matrices:
                self.assertEqual(saved['audio_mean'].shape,(30,100,576))
                np.testing.assert_array_equal(saved['audio_mean'],np.stack(expected,1)[:,:,0,:])
                from samsone_analysis import metrics
                np.testing.assert_allclose(matrices['audio_mean_standard'],metrics.matrix(saved['audio_mean']))
                self.assertEqual(report['matrices'],6);self.assertEqual(len(matrices.files),18)
            self.plots(directory,'cka',14)

    def test_real_eight_process_gloo_worker_tracing_empty_ranks_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);records=[]
            for group,count in config.GROUPS['mmau'].items():
                for _ in range(count):
                    i=len(records);records.append(dict(index=i,key=f'fixture:{i}',id=str(i),dataset='mmau',group=group,category='',
                        base_prompt='fixture a) one b) two',prompt_normalized='fixture a) one b) two answer: ',prompt_original_ids=[3],prompt_ids=[3],
                        candidate_labels=['a','b'],candidate_token_ids=[55,56],choice_valid_mask=[True,True],choice_bodies=['one','two'],gold_index=0,
                        audio_ref=dict(kind='file',path='explicit_fixture_not_decoded.wav'),audio_source_sha256='fixture_audio'))
            order=list(range(1000));random.Random(1234).shuffle(order)
            manifest=storage.seal(dict(schema=config.SCHEMA,task='mmau',protocol=config.protocol('tracing','mmau'),records=records,shuffle_order=order),'manifest_sha256')
            path=folder/'manifest.json';storage.write_json(path,manifest)
            output=folder/'output';output.mkdir();storage.write_json(output/'run_config.json',storage.seal(dict(manifest_sha256=manifest['manifest_sha256'],checkpoint_sha256='fixture_checkpoint')))
            a=arguments.parse(['--method','tracing','--task','mmau','--manifest',str(path),'--output-dir',str(output)])
            env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'CUDA_VISIBLE_DEVICES':','.join(map(str,range(8))),
                 'OMP_NUM_THREADS':'1','USE_LIBUV':'0','GLOO_SOCKET_IFNAME':'lo' if os.name!='nt' else ''}
            if os.name=='nt':env.pop('GLOO_SOCKET_IFNAME')
            # Windows CPU Torch lacks libuv for torchrun's elastic rendezvous.
            # Launch fresh workers with the same rank env; real Gloo uses its
            # supported env:// TCPStore. Production Linux torchrun is unchanged.
            import socket
            cmd=[sys.executable,'-B',str(ROOT/'tests/samsone_analysis_cpu_worker.py'),*arguments.forwarded(a)]
            for invocation in range(2):
                with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
                processes=[];logs=[]
                try:
                    for rank in range(8):
                        stream=(folder/f'gloo{invocation}_rank{rank}.log').open('wb');logs.append(stream)
                        rank_env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank),'WORLD_SIZE':'8','LOCAL_WORLD_SIZE':'8','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port)}
                        processes.append(subprocess.Popen(cmd,env=rank_env,stdout=stream,stderr=subprocess.STDOUT))
                    for rank,process in enumerate(processes):
                        status=process.wait(timeout=120)
                        self.assertEqual(status,0,(folder/f'gloo{invocation}_rank{rank}.log').read_text(encoding='utf-8',errors='replace')[-16000:])
                finally:
                    for process in processes:
                        if process.poll() is None:process.terminate()
                    for process in processes:process.wait(timeout=15)
                    for stream in logs:stream.close()
                selection=storage.read_json(output/'selection.json');self.assertEqual(selection['selected_indices'],[0,1,2])
                report=evaluate.finalize(a,manifest);self.assertEqual(report['total_patches'],90)
            self.assertEqual(len(storage.read_rows(output/'ranks/rank00/patch_30.jsonl')),1)
            self.assertEqual(len(storage.read_rows(output/'ranks/rank07/patch_30.jsonl')),0)
