"""32-layer numerical controls; production dimensions; explicit orchestration fixtures."""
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
from samsone356m_tracing import arguments,config,storage,inputs,results,runtime,model,submit,evaluate,device

ROOT=Path(__file__).resolve().parents[1]


def reference_case(function,case):
    """Reuse original assertions while exercising this package's copied functions."""
    names={**function.__globals__,'inputs':inputs,'results':results,'runtime':runtime,'config':config}
    return types.FunctionType(function.__code__,names)(case)


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_samsone_analysis import NativeTests
        NativeTests.setUpClass();cls.fixture=NativeTests.fixture

    def make(self,attention='sdpa',width=16,layers=32):
        from test_samsone_analysis import NativeTests
        from samsone.inference.models import Samsone356M
        from samsone.models.projectors import NonLinearProjector
        from transformers import LlamaConfig,LlamaForCausalLM
        old,r=NativeTests.make(self,attention)
        instance=old.instance
        instance.__class__=Samsone356M
        torch.manual_seed(1234)
        lm=LlamaForCausalLM(LlamaConfig(hidden_size=width,intermediate_size=2560 if width==960 else 32,
            num_hidden_layers=layers,num_attention_heads=15 if width==960 else 2,
            num_key_value_heads=5 if width==960 else 1,vocab_size=32,bos_token_id=0,eos_token_id=0,
            pad_token_id=0,tie_word_embeddings=True,use_cache=True,rope_theta=100000,rms_norm_eps=1e-5))
        instance.model.text_model.model=lm
        instance.model.text_model.embedding_layer=lm.get_input_embeddings()
        instance.model.projector=NonLinearProjector(384,width)
        instance.model.sep_token=torch.nn.Parameter(torch.randn(width))
        instance.model.to(torch.bfloat16).eval().requires_grad_(False)
        lm.set_attn_implementation(attention)
        return runtime.Runtime(instance),r

    def test_all32_raw_text_patch_independent_reference_and_weights_preserved(self):
        for attention in ('eager','sdpa'):
            rt,r=self.make(attention);value=rt.prefix(r);silent=rt.silence(value)
            before={n:t.clone() for n,t in rt.instance.model.state_dict().items()}
            objects=[id(p) for p in rt.instance.model.parameters()]
            report=rt.controls(value,tracing=True)
            self.assertTrue(report['layer32_full_vocab_equals_clean'])
            clean,states=rt.forward(value,capture='text')
            self.assertEqual(states.shape,(32,3,16));self.assertEqual(states.dtype,torch.bfloat16)
            self.assertTrue(torch.equal(value['prefix'][:,[0,51]],silent['prefix'][:,[0,51]]))
            self.assertTrue(torch.equal(value['prefix'][:,52:],silent['prefix'][:,52:]))
            self.assertFalse(torch.equal(value['prefix'][:,1:51],silent['prefix'][:,1:51]))
            self.assertTrue((silent['prefix'][:,1:51]!=0).any())
            for layer in range(1,33):
                actual,_=rt.forward(silent,patch_layer=layer,patch=states[layer-1].unsqueeze(0))
                def replace(_module,_args,out):
                    h=out[0] if isinstance(out,tuple) else out
                    h=h.clone();h[:,52:]=states[layer-1].unsqueeze(0)
                    return (h,*out[1:]) if isinstance(out,tuple) else h
                handle=rt.original[layer-1].register_forward_hook(replace)
                try:reference,_=rt.forward(silent)
                finally:handle.remove()
                self.assertTrue(torch.equal(actual,reference),(attention,layer))
                if layer==32:self.assertTrue(torch.equal(actual,clean))
            self.assertEqual(objects,[id(p) for p in rt.instance.model.parameters()])
            self.assertTrue(all(torch.equal(v,before[n]) for n,v in rt.instance.model.state_dict().items()))
            self.assertEqual([l.self_attn.layer_idx for l in rt.original],list(range(32)))

    def test_real960_gqa15_5_projector_and_short_prefill(self):
        for attention in ('eager','sdpa'):
            rt,r=self.make(attention,width=960,layers=2)
            value=rt.prefix(r);self.assertEqual(value['prefix'].shape,(1,55,960))
            self.assertTrue(rt.controls(value,tracing=True)['layer32_full_vocab_equals_clean'])
            self.assertEqual(rt.lm.model.layers[0].self_attn.k_proj.out_features,320)

    def test_patch_shape_dtype_nonfinite_and_hooks_cleanup(self):
        rt,r=self.make();v=rt.prefix(r)
        for bad in (torch.zeros(1,1,16,dtype=torch.bfloat16),torch.zeros(1,3,16),torch.full((1,3,16),float('nan'),dtype=torch.bfloat16)):
            with self.assertRaisesRegex(ValueError,'every native text position'):rt.forward(v,patch_layer=1,patch=bad)
        with patch.object(rt.lm,'forward',side_effect=RuntimeError('fixture failure')):
            with self.assertRaises(RuntimeError):rt.forward(v,capture='text')
        self.assertTrue(all(not l._forward_hooks for l in rt.original))
        self.assertEqual(tuple(rt.lm.model.layers),rt.original)

    def test_complete32_checkpoint_actual_serialization_and_alias_corruption(self):
        rt,_=self.make()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'full.ckpt'
            source={f'audio_lm.{n}':t.clone() for n,t in rt.instance.model.state_dict().items()}
            torch.save({'state_dict':source},path)
            wanted={n:t.float() for n,t in rt.instance.model.state_dict().items()}
            model.load_checkpoint(rt.instance.model,path)
            self.assertTrue(all(torch.equal(t,wanted[n]) for n,t in rt.instance.model.state_dict().items()))
            self.assertIs(rt.lm.get_input_embeddings().weight,rt.lm.get_output_embeddings().weight)
            source['audio_lm.text_model.model.lm_head.weight']=source['audio_lm.text_model.model.lm_head.weight']+1
            torch.save({'state_dict':source},path)
            with self.assertRaisesRegex(ValueError,'aliases'):model.load_checkpoint(rt.instance.model,path)
            source.pop('audio_lm.text_model.model.lm_head.weight');torch.save({'state_dict':source},path)
            with self.assertRaisesRegex(ValueError,'keys differ'):model.load_checkpoint(rt.instance.model,path)


class AssetsAndCohorts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        common.offline();common.vendor()
        from transformers import AutoTokenizer
        cls.tokenizer=AutoTokenizer.from_pretrained(config.TEXT_ASSETS,local_files_only=True)
        cls.mapping={int(v):int(k) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
        from samsone.inference.models import Samsone356M
        cls.normalize=staticmethod(Samsone356M._normalise_prompt)

    def source(self,**extra):
        return dict(id='id',key='fixture:id',dataset='mmar',category='Semantic Layer',prompt='WHY? a) One b) two <|endoftext|>',
            choice_bodies=['one','two'],gold_index=1,audio_ref={'kind':'file','path':'fixture.wav'},**extra)

    def test_bundled_official360_assets_native_full_tokenizer_and_wrong135_rejected(self):
        a=arguments.parse(['--method','tracing','--task','mmau']);audit=model.validate_assets(a)
        self.assertEqual(audit['text_config']['num_hidden_layers'],32)
        self.assertEqual(audit['text_config']['hidden_size'],960)
        self.assertFalse(audit['checkpoint_loaded']);self.assertEqual(len(self.mapping),34111)
        from transformers import AutoModelForCausalLM,AutoConfig
        definition=AutoConfig.from_pretrained(config.TEXT_ASSETS,local_files_only=True);definition.vocab_size=34111
        with torch.device('meta'):lm=AutoModelForCausalLM.from_config(definition)
        self.assertEqual(len(lm.model.layers),32);self.assertEqual(lm.model.layers[31].mlp.up_proj.out_features,2560)
        self.assertEqual(lm.model.layers[0].self_attn.k_proj.out_features,320)
        self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
        a.text_model_dir=str(ROOT/'.cache/samsone_tokenizer_reference')
        with self.assertRaises((ValueError,OSError)):model.validate_assets(a)

    def test_complete_bpe_changes_rejected_with_unchanged_vocab(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for p in config.TEXT_ASSETS.glob('*.json'):(folder/p.name).write_bytes(p.read_bytes())
            p=folder/'tokenizer.json';data=json.loads(p.read_text(encoding='utf-8'))
            data['model']['merges'][0],data['model']['merges'][1]=data['model']['merges'][1],data['model']['merges'][0]
            p.write_text(json.dumps(data),encoding='utf-8')
            a=arguments.parse(['--method','tracing','--task','mmau','--text-model-dir',str(folder)])
            with self.assertRaisesRegex(ValueError,'complete tokenizer BPE'):model.validate_assets(a)

    def test_custom_config_same_shapes_wrong_computation_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for p in config.TEXT_ASSETS.glob('*.json'):(folder/p.name).write_bytes(p.read_bytes())
            p=folder/'config.json';original=json.loads(p.read_text())
            for key,value in (('hidden_act','relu'),('attention_bias',True),('rope_theta',10000),('use_cache',False)):
                p.write_text(json.dumps({**original,key:value}))
                a=arguments.parse(['--method','tracing','--task','mmau','--text-model-dir',str(folder)])
                with self.assertRaisesRegex(ValueError,'original SmolLM2-360M config'):model.validate_assets(a)

    def test_exact_native_letters_yesno_no_eot_and_null_slots(self):
        from test_samsone_analysis import CohortTests
        reference_case(CohortTests.test_real_full_tokenizer_no_eot_letters_and_yesno_preserve_blank_slots,self)

    def test_same_original1000_records_new_manifest_and_old_schema_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);audio=folder/'original.wav'
            import soundfile as sf
            sf.write(audio,np.zeros(1600),16000)
            rows=[]
            for group,count in config.GROUPS['mmar'].items():
                for _ in range(count):
                    i=len(rows);r=self.source();r.update(id=str(i),key=f'orig:{i}',category=group,audio_ref=dict(kind='file',path=str(audio)));rows.append(r)
            source=folder/'source.json';storage.write_json(source,dict(records=rows));before=source.read_bytes()
            a=arguments.parse(['--method','tracing','--task','mmar','--source-manifest',str(source),'--manifest',str(folder/'native/manifest.json'),'--output-dir',str(folder/'out')])
            value=inputs.ensure(a);self.assertEqual(value,inputs.ensure(a))
            self.assertEqual([r['key'] for r in value['records']],[r['key'] for r in rows]);self.assertEqual(source.read_bytes(),before)
            bad=copy.deepcopy(value);bad['schema']='samsone_native_answer_letters_bf16_analysis_v1'
            bad.pop('manifest_sha256')
            bad=storage.seal(bad,'manifest_sha256')
            with self.assertRaisesRegex(ValueError,'protocol'):inputs.validate(bad)
            with audio.open('ab') as stream:stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'audio changed'):inputs.ensure(a)

    def test_first500_global_shuffle_shortage_and_all_eligible_zero_cases(self):
        from test_samsone_analysis import CohortTests
        reference_case(CohortTests.test_reason_first500_global_shuffle_not_rank_order_and_shortage,self)
        reference_case(CohortTests.test_benchmark_trace_all_qualifying_zero_and_empty_rank,self)

    def test_full_vocab_decisions_and_unclipped_question_bootstrap(self):
        from test_samsone_analysis import CohortTests
        reference_case(CohortTests.test_full_vocab_probabilities_not_candidate_softmax_and_ties_nulls,self)
        reference_case(CohortTests.test_rr_unclipped_no_epsilon_bootstrap_question_weighted,self)


class Infrastructure(unittest.TestCase):
    def test_four_gpu_binding_shards_and_old_eight_gpu_protocol_rejected(self):
        env=dict(RANK='2',LOCAL_RANK='2',WORLD_SIZE='4',LOCAL_WORLD_SIZE='4',
                 CUDA_VISIBLE_DEVICES='7,5,3,1')
        binding=device.device_binding(env)
        self.assertEqual(binding['worker_cuda_visible_devices'],'3')
        self.assertEqual(binding['world_size'],4)
        for bad in ({**env,'WORLD_SIZE':'8','LOCAL_WORLD_SIZE':'8','CUDA_VISIBLE_DEVICES':'0,1,2,3,4,5,6,7'},
                    {**env,'CUDA_VISIBLE_DEVICES':'0,1,1,3'},
                    {**env,'LOCAL_RANK':'1'}, {**env,'RANK':'4','LOCAL_RANK':'4'}):
            with self.assertRaises(ValueError):device.device_binding(bad)
        for count in (1000,5000,500,3):
            parts=[list(range(count))[rank::config.WORLD] for rank in range(config.WORLD)]
            self.assertEqual(sorted(i for part in parts for i in part),list(range(count)))
            self.assertEqual(len({i for part in parts for i in part}),count)
            if count in (1000,5000,500):self.assertEqual([len(p) for p in parts],[count//4]*4)
        a=arguments.parse(['--method','tracing','--task','mmau'])
        self.assertIn('--nproc_per_node=4',evaluate.launch(a))
        self.assertEqual(config.protocol('tracing','mmau')['world'],4)
        self.assertIn('4gpu3090',str(a.output_dir));self.assertIn('4gpu3090',str(a.manifest))
        records=[]
        for group,count in config.GROUPS['mmau'].items():
            for _ in range(count):
                i=len(records);records.append(dict(index=i,key=str(i),group=group,prompt_ids=[3],prompt_original_ids=[3],
                    prompt_normalized='q answer: ',candidate_labels=['a','b'],candidate_token_ids=[55,56],audio_source_sha256='fixture'))
        order=list(range(1000));random.Random(1234).shuffle(order)
        old_protocol={**config.protocol('tracing','mmau'),'world':8}
        old=storage.seal(dict(schema=config.SCHEMA,task='mmau',protocol=old_protocol,records=records,shuffle_order=order),'manifest_sha256')
        with self.assertRaisesRegex(ValueError,'protocol differs'):inputs.validate(old)

    def test_all_three_bash_entrypoints_preview_quoted_paths_and_no_assets(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash=Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory(prefix='samsone356 scripts ') as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'
                +f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1'}
            env.pop('SAMSONE_CONDA_ENV',None)
            paths=list(config.ROOT.glob('run_samsone356m_*4gpu_3090.sh'));self.assertEqual(len(paths),3)
            for p in paths:
                done=subprocess.run([str(bash),p.as_posix(),'--check-args','--output-dir',str(folder/'out with space')],capture_output=True,text=True,env=env)
                self.assertEqual(done.returncode,0,done.stderr);report=json.loads(done.stdout);cmd=report['vc_args']
                self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','4','32','128G','1'])
                self.assertIn('samsone_356m_model_bf16.ckpt',report['arguments']['checkpoint'])
                self.assertIn(str(folder/'out with space'),shlex.split(cmd[-1]));self.assertLess(len(cmd[cmd.index('-j')+1]),60)
            for p in [*paths,config.PACKAGE/'run.sh']:
                self.assertEqual(subprocess.run([str(bash),'-n',p.as_posix()],capture_output=True).returncode,0)
        for method in ('cka','ablation','triplet'):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):arguments.parse(['--method',method,'--task','mmau'])

    def test_bad_cpu_admission_no_vc_and_node_failure_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            with patch.object(submit.environment,'check',return_value={'status':'FAILED'}),patch.object(submit.subprocess,'run',side_effect=AssertionError),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['--method','tracing','--task','mmau','--report',str(folder/'submit.json')]),1)
            self.assertFalse(storage.read_json(folder/'submit.json')['vc_attempted'])
            argv=['--method','tracing','--task','mmau','--output-dir',str(folder/'out')]
            with patch.object(evaluate.environment,'check',return_value={'status':'ENVIRONMENT_READY'}),patch.object(evaluate.inputs,'ensure',return_value={}),patch.object(evaluate,'identity',return_value=storage.seal({'fixture':1})),patch.object(evaluate.subprocess,'run',return_value=types.SimpleNamespace(returncode=7)),contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evaluate.main(argv),1)
            self.assertEqual(storage.read_json(folder/'out/analysis_report.json')['failed_phase'],'torchrun')

    def test_cache_shape32x960_identity_partial_journal_progress_and_corruption(self):
        from samsone356m_tracing.cache import Cache
        from samsone356m_tracing.worker import journal
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);record=dict(index=0,key='fixture',prompt_ids=[3,3]);identity={'sha256':'run'}
            cache=Cache(folder,identity,types.SimpleNamespace(lm=types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=960))))
            value=torch.ones(32,2,960,dtype=torch.bfloat16);cache.put(record,'text',value)
            self.assertTrue(torch.equal(cache.text(record),value))
            cache.put(record,'text',value[:30])
            with self.assertRaisesRegex(ValueError,'raw clean'):cache.text(record)
            path=folder/'raw.jsonl';storage.append(path,dict(index=0,run_sha256='run',record_sha256=storage.object_sha(record)))
            with path.open('ab') as stream:stream.write(b'{"partial":')
            self.assertEqual(journal(path,identity,[record],{0})[1],{0})
            self.assertEqual(len(list(folder.glob('*.partial-*.bin'))),1)
            storage.write_json(folder/'progress.json',dict(phase='raw',completed=2,total=1))
            with self.assertRaisesRegex(ValueError,'progress'):journal(path,identity,[record],{0})
            with path.open('ab') as stream:stream.write(b'bad\n')
            with self.assertRaises(ValueError):storage.read_rows(path)
            cache.put(record,'text',value)
            with cache.path(record,'text').open('ab') as stream:stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'identity/content'):cache.text(record)

    def test_32layer_aggregation_plots_all_groups_exact_coverage(self):
        selected=[1,3,9];records=[dict(index=i,key=f'fixture:{i}',group='perception' if i%2 else 'reasoning') for i in range(10)]
        screening=[dict(index=i,clean=dict(gold_probability=.4),silent=dict(gold_probability=.2)) for i in range(10)]
        layers={l:[dict(index=i,layer=l,decision=dict(gold_probability=.1 if l==1 else .8 if l==2 else .4)) for i in reversed(selected)] for l in range(1,33)}
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);report=results.tracing(folder,dict(records=records),dict(selected_indices=selected),screening,layers)
            matrix=np.load(folder/'rr_matrix.npy');self.assertEqual(matrix.shape,(3,32));self.assertEqual(report['total_patches'],96)
            np.testing.assert_allclose(matrix[:,0],-.5);np.testing.assert_allclose(matrix[:,1],3)
            self.assertEqual([r['index'] for r in storage.read_json(folder/'row_map.json')],selected)
            from samsone356m_tracing.plot import render
            plots=render(folder,'tracing');self.assertEqual(plots['status'],'PASS');self.assertEqual(len(plots['files']),6)
            with self.assertRaisesRegex(ValueError,'exactly all 32'):results.tracing(folder,dict(records=records),dict(selected_indices=selected),screening,{l:layers[l] for l in range(1,31)})


    def test_real_four_process_gloo_worker_tracing_empty_ranks_and_resume(self):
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
            env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'CUDA_VISIBLE_DEVICES':','.join(map(str,range(4))),
                 'OMP_NUM_THREADS':'1','USE_LIBUV':'0','GLOO_SOCKET_IFNAME':'lo' if os.name!='nt' else ''}
            if os.name=='nt':env.pop('GLOO_SOCKET_IFNAME')
            # Windows CPU Torch lacks libuv for torchrun's elastic rendezvous.
            # Launch fresh workers with the same rank env; real Gloo uses its
            # supported env:// TCPStore. Production Linux torchrun is unchanged.
            import socket
            cmd=[sys.executable,'-B',str(ROOT/'tests/samsone356m_tracing_cpu_worker.py'),*arguments.forwarded(a)]
            for invocation in range(3):
                env['SAMSONE356_TEST_INTERRUPT']='1' if invocation==0 else '0'
                with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
                processes=[];logs=[]
                try:
                    for rank in range(4):
                        stream=(folder/f'gloo{invocation}_rank{rank}.log').open('wb');logs.append(stream)
                        rank_env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank),'WORLD_SIZE':'4','LOCAL_WORLD_SIZE':'4','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port)}
                        processes.append(subprocess.Popen(cmd,env=rank_env,stdout=stream,stderr=subprocess.STDOUT))
                    if invocation==0:
                        import time
                        deadline=time.monotonic()+100
                        marker=output/'fixture_interruption_ready.json'
                        while not marker.exists() and time.monotonic()<deadline:time.sleep(.05)
                        self.assertTrue(marker.exists(),'worker did not reach injected interruption')
                        # Production torchrun terminates siblings on a worker failure;
                        # this explicit rank-env Windows harness must do the same.
                        for process in processes:
                            if process.poll() is None:process.terminate()
                    for rank,process in enumerate(processes):
                        try:status=process.wait(timeout=120)
                        except subprocess.TimeoutExpired:
                            debug=ROOT/'.cache/samsone356m_gloo_debug';debug.mkdir(exist_ok=True)
                            for log in folder.glob('gloo*.log'):(debug/log.name).write_bytes(log.read_bytes())
                            raise AssertionError('Gloo fixture timeout; logs copied to .cache/samsone356m_gloo_debug')
                        if invocation==0:self.assertNotEqual(status,0)
                        else:self.assertEqual(status,0,(folder/f'gloo{invocation}_rank{rank}.log').read_text(encoding='utf-8',errors='replace')[-16000:])
                finally:
                    for process in processes:
                        if process.poll() is None:process.terminate()
                    for process in processes:process.wait(timeout=15)
                    for stream in logs:stream.close()
                selection=storage.read_json(output/'selection.json');self.assertEqual(selection['selected_indices'],[0,1,2])
                if invocation==0:
                    for rank in range(3):self.assertEqual(len(storage.read_rows(output/f'ranks/rank{rank:02d}/patch_07.jsonl')),1)
                else:
                    report=evaluate.finalize(a,manifest);self.assertEqual(report['total_patches'],96)
                    for rank in range(4):
                        calls=storage.read_json(output/f'fixture_calls_rank{rank}.json')
                        self.assertFalse(any(int(layer)<=7 for layer in calls))
                        if invocation==2:self.assertEqual(calls,{})
            self.assertEqual(len(storage.read_rows(output/'ranks/rank00/patch_32.jsonl')),1)
            self.assertEqual(len(storage.read_rows(output/'ranks/rank03/patch_32.jsonl')),0)


if __name__=='__main__':unittest.main(verbosity=2)
