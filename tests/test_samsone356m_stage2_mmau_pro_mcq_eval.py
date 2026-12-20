"""Real small model/Parquet/audio tests; full4592 runs use explicit generation fixtures."""
import contextlib
import copy
import importlib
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
import weakref
from unittest.mock import patch
import wave

import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_stage2_mmau_pro_mcq_eval import arguments, registry, runtime, data, scoring, storage, benchmark, submit, preflight, summarize
from mmau_pro_mcq_prepare import manifest as prepared
import test_samsone356m_stage2_compare_eval as old

ROOT = Path(__file__).resolve().parents[1]


def write_wave(path, channels=1, rate=16000, frames=160):
    path.parent.mkdir(parents=True,exist_ok=True)
    with wave.open(str(path),'wb') as f:
        f.setparams((channels,2,rate,0,'NONE','not compressed'))
        f.writeframes(b'\x01\x00'*channels*frames)


def fixture(folder, full=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = folder/'data'; root.mkdir(parents=True)
    total = 4592 if full else 4
    n_audio = 5039 if full else 3
    for i in range(n_audio):
        write_wave(root/f'data/{i}.wav',channels=2 if i%3==0 else 1,rate=8000 if i%2==0 else 16000)
    def row(i,category,choices,paths):
        return dict(id=f'id-{i}',category=category,question=f'question {i}?',choices=choices,answer='red',
            audio_path=paths,length_type=('short','ultra-long','ultra_long',None)[i%4],
            transcription='DO NOT FEED TO MODEL',kwargs={'secret':'DO NOT FEED TO MODEL'})
    records = [row(-i-1,'open' if i<625 else 'instruction following',[],['data/0.wav']) for i in range(712 if full else 2)]
    if full:
        records.append(row(-713,'sound',['red'],['data/0.wav']))
    cursor = 0
    for i in range(total):
        count = (1 if i<4162 else 2 if i<4575 else 3) if full else (1,2,3,1)[i]
        paths = [f'data/{(cursor+j)%n_audio}.wav' for j in range(count)]; cursor += count
        choices = ['red','blue'] if full else (['red','','red','blue'] if i%2==0 else [f'option {j}' for j in range(11)])
        records.append(row(i,('sound','music','multi')[i%3],choices,paths))
    parquet=root/'test.parquet';pq.write_table(pa.Table.from_pylist(records),parquet,row_group_size=257)
    output=root/'manifests/mcq_textmatch_v1'
    with contextlib.redirect_stdout(io.StringIO()):prepared.prepare(parquet,root,output)
    manifest=prepared.loads((output/'manifest.json').read_text(encoding='utf-8'))
    scorer=folder/'reference/evaluation.py';scorer.parent.mkdir()
    shutil.copyfile(ROOT/'.cache/samsone_eval_reference/mmar_evaluation.py',scorer)
    changes=dict(EXPECTED_SEAL=manifest['seal_sha256'],SOURCE_ROWS=len(records),EXCLUDED_ROWS=len(records)-total,
        UNIQUE_AUDIO=n_audio,ROWS={registry.BENCHMARK:total})
    args=arguments.parse(['--model','mesh','--dataset-dir',str(root),'--evaluation-script',str(scorer),
        '--output-root',str(folder/'output')])
    return args,changes


def text_audit(_instance,a,catalog):
    fingerprints=[dict(id=s['id'],prompt_normalized=storage.normalized_prompt(s['prompt']),prompt_token_ids=[7,8]) for s in catalog]
    return dict(status='PASS',native_prompt_sha256=common.sha(fingerprints))


def generated(sample, verify_reference=False):
    n=len(sample['audio_paths']);i=sample['row_index']
    text=('red','','red blue','blue')[i%4]
    fp=dict(shape=[1,480000],dtype='torch.float32',sha256='1'*64)
    g=dict(generated_token_ids=[3,0],generated_text=text,prompt_token_ids=[7,8],
        prompt_normalized=storage.normalized_prompt(sample['prompt']),prefix=dict(shape=[1,1+51*n+2,16],sha256='2'*64),
        stop_reason='eos_token',audio_count=n,audio_encoder_calls=1,checked_forwards=2,
        audio=[dict(resampled_channels=x['channels'],resampled_samples=320,processed_waveform=fp,
                    features={'input_features':dict(shape=[1,50,384],dtype='torch.float32',sha256='3'*64)}) for x in sample['audio']])
    if verify_reference:g['full_prefix_reference']=dict(status='PASS',fixture=True)
    return g


@contextlib.contextmanager
def admitted(args,catalog,generate):
    spec=registry.MODELS[args.model]
    model=dict(old.original_tests.MODEL,checkpoint_sha256=('a' if args.model=='mesh' else 'b')*64,
        s2_restore=dict(route=spec['route'],schema_version=spec['schema'],stage=spec['stage'],step=4264,cursor=[2,0]))
    with patch.object(runtime,'validate_gpu',return_value={'fixture':'CPU worker'}), \
         patch.object(benchmark.environment,'check',return_value=old.original_tests.ENV), \
         patch.object(runtime,'construct',return_value=(object(),model)), \
         patch.object(runtime,'audit_inputs',side_effect=text_audit), \
         patch.object(runtime,'generate',side_effect=generate),contextlib.redirect_stdout(io.StringIO()):
        yield


class ModelTests(unittest.TestCase):
    def test_complete_model_only_restore_of_both_actual_producer_payloads(self):
        for model in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp);base=folder/'released.ckpt';base.write_bytes(b'explicit released constructor fixture')
                identity=dict(bytes=base.stat().st_size,sha256=common.file_sha(base))
                with patch.object(registry,'PUBLISHED_SHA256',identity['sha256']):
                    trained,saved=old.payload(model,identity)
                    saved.pop('optimizer');saved.pop('random_state_by_rank')
                    target=folder/'model--step-4264.ckpt';torch.save(saved,target)
                    a=arguments.parse(['--model',model,'--checkpoint',str(target),'--initial-checkpoint',str(base)])
                    destination=old.native_tests.instance();destination.model.text_model.model.config.max_position_embeddings=8192
                    def construct(a,**kw):
                        self.assertEqual(a.checkpoint,base)
                        return destination,dict(old.original_tests.MODEL,checkpoint_sha256=identity['sha256'])
                    with patch.object(runtime.native,'construct',side_effect=construct), \
                         patch.object(torch.optim,'AdamW',side_effect=AssertionError('eval created optimizer')):
                        obj,audit=runtime.construct(a)
                    self.assertEqual(audit['logical_layers'],47 if model=='mesh' else 32)
                    self.assertEqual(audit['s2_restore']['named_groups'],5 if model=='mesh' else 4)
                    self.assertFalse(audit['s2_restore']['optimizer_restored'])
                    self.assertFalse(audit['s2_restore']['stage1_checkpoint_loaded'])
                    for name,value in obj.model.state_dict().items():self.assertTrue(torch.equal(value,saved['state_dict']['audio_lm.'+name]),name)

    def test_reject_wrong_stage_schema_recipe_partial_nonfinite_frozen_tie_inventory(self):
        with patch.object(old,'runtime',runtime),patch.object(old,'registry',registry):
            old.Restore.test_wrong_route_stage_recipe_geometry_and_base_vs_stage1_identity_rejected(self)
            old.Restore.test_partial_nonfinite_dtype_frozen_alias_and_named_inventory_rejected(self)

    def test_independent_five_slot_and_native32_eager_sdpa_reference(self):
        with patch.object(old,'runtime',runtime),patch.object(old,'registry',registry):
            old.Numerics.test_independent_reference_two_backends_multiple_prefixes_and_causal_continuation(self)

    def test_single_audio_old_protocol_eos100_and_failure_cleanup(self):
        with patch.object(old,'runtime',runtime),patch.object(old,'registry',registry):
            old.Numerics.test_public_native_frontend_eos100_parity_parameter_preservation_and_hook_cleanup(self)
            old.Numerics.test_generation_failure_cleanup_and_forbidden_cache_context_masks(self)

    def test_real_ordered_multi_audio_prefix_sep_crop_each_clip_and_native_mono(self):
        import soundfile as sf
        from samsone_stage1.runtime import tensor_fingerprint
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);paths=[]
            for i,(rate,seconds,channels) in enumerate(((8000,31,2),(16000,1,1),(11025,2,2))):
                signal=torch.full((int(rate*seconds),channels),.1*(i+1))
                if seconds>30:signal[30*rate:]=.9
                if channels==2:signal[:,1]*=2
                path=folder/f'{i}.wav';sf.write(path,signal.numpy(),rate,subtype='FLOAT');paths.append(path)
            for model in registry.MODELS:
                obj=old.instance(model)
                with torch.no_grad():
                    # Force EOS through the real tied head before constructing prefixes.
                    obj.model.text_model.model.lm_head.weight.zero_()
                for n in (1,2,3):
                    with torch.inference_mode():
                        features=obj._prepare_audio(paths[:n]);enc,mask=obj.model.audio_encoder(features)
                        projected,_=obj.model.projector(enc,mask)
                        token_ids=obj._tokenize(obj._normalise_prompt('WHAT? a) red b) blue')+' answer: ')['input_ids']
                        pieces=[obj.model.sep_token[None]]
                        for clip in projected:pieces.extend([clip,obj.model.sep_token[None]])
                        pieces.append(obj.model.text_model.get_embeddings_from_tokens(token_ids)[0])
                        expected=torch.cat(pieces,0)[None]
                    g=runtime.generate(obj,paths[:n],'WHAT? a) red b) blue',verify_reference=True)
                    self.assertEqual(g['prefix'],tensor_fingerprint(expected))
                    self.assertEqual(g['audio_count'],n);self.assertEqual(len(g['audio']),n)
                    self.assertEqual(g['audio_encoder_calls'],1)
                    self.assertEqual(g['audio'][0]['processed_waveform']['shape'],[1,480000])
                    self.assertEqual(g['audio'][0]['resampled_channels'],2)
                    self.assertEqual(g['audio'][0]['resampled_samples'],31*16000)
                    # Native crop independently keeps first30s, before per-clip feature extraction.
                    # Independent composition includes the real sinc boundary response
                    # to the change after30s; do not assume ideal constant resampling.
                    from torchaudio.functional import resample
                    samples,rate=sf.read(str(paths[0]),dtype='float32',always_2d=True)
                    manual=resample(torch.from_numpy(samples.T.copy()),rate,16000,
                        resampling_method='sinc_interp_hann',lowpass_filter_width=6,rolloff=.99)
                    manual=manual.mean(0,keepdim=True)[:,:480000]
                    self.assertEqual(g['audio'][0]['processed_waveform'],tensor_fingerprint(manual))
                    self.assertEqual(float(features['input_features'][0,0,0]),float(manual.abs().mean()+.1))
                    self.assertEqual(g['full_prefix_reference']['status'],'PASS')

    def test_multi_audio_native_prompt_context_budget_and_no_gold(self):
        obj=old.instance('baseline')
        catalog=[dict(id=str(n),row_index=n-1,audio_paths=['a']*n,prompt='question a) red b) blue') for n in (1,2,3)]
        a=arguments.parse(['--model','baseline'])
        with patch.dict(registry.ROWS,{registry.BENCHMARK:3}):result=runtime.audit_inputs(obj,a,catalog)
        self.assertEqual(result['prompt_width_max']-result['prompt_width_min'],102)
        obj.model.text_model.model.config.max_position_embeddings=100
        with patch.dict(registry.ROWS,{registry.BENCHMARK:3}),self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,catalog)

    def test_actual_complete_bpe_multi_audio_above500_prompt_and_context_rejection(self):
        from transformers import AutoTokenizer
        obj=old.instance('mesh')
        obj.model.text_model.tokenizer=AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True)
        obj.model.text_model.tokenizer.pad_token=obj.model.text_model.tokenizer.eos_token
        mapping=json.loads((common.PACKAGE/'prune_map.json').read_text())
        obj._original_to_pruned_token_id={int(value):int(key) for key,value in mapping.items()}
        a=arguments.parse(['--model','mesh'])
        prompt='sound '*1000+'? '+' '.join(f'{chr(97+i)}) option {i}' for i in range(11))
        catalog=[dict(id='real-bpe',row_index=0,audio_paths=['one','two','three'],prompt=prompt)]
        with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
            result=runtime.audit_inputs(obj,a,catalog)
            self.assertGreater(result['prompt_width_min'],500)
            ids=obj._tokenize(obj._normalise_prompt(prompt)+' answer: ')['input_ids'][0].tolist()
            self.assertEqual(result['prompt_width_min'],154+len(ids))
            obj.model.text_model.model.config.max_position_embeddings=154+len(ids)+99
            with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,catalog)


class DataAndScoring(unittest.TestCase):
    def test_sealed_parquet_audio_headers_portable_roots_and_mutation_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=fixture(Path(temp))
            with patch.multiple(registry,**changes):
                _,audit,catalog=data.prepare(a)
                self.assertEqual(audit['rows'],4)
                self.assertEqual([len(s['audio_paths']) for s in catalog],[1,2,3,1])
                self.assertEqual(len(catalog[1]['choices']),11)
                self.assertNotIn('DO NOT FEED',catalog[0]['prompt'])
                other=Path(temp)/'alias';shutil.copytree(a.dataset_dir,other)
                b=arguments.parse(['--model','mesh','--dataset-dir',str(other),'--evaluation-script',str(a.evaluation_script),
                                   '--output-root',str(Path(temp)/'other-out')])
                _,audit2,catalog2=data.prepare(b)
                self.assertEqual(catalog,catalog2);self.assertEqual(audit['catalog_sha256'],audit2['catalog_sha256'])
                p=a.audio_root/catalog[0]['audio_paths'][0];raw=p.read_bytes();p.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
                with self.assertRaisesRegex(ValueError,'differs'):data.validate_audio(a,catalog[0])
                with patch.object(registry,'EXPECTED_SEAL','bad'),self.assertRaises(ValueError):data.prepare(b)

    def test_unchanged_reference_matcher_all_options_empty_raw_text_and_cpu_decisions(self):
        reference=ROOT/'.cache/samsone_eval_reference/mmar_evaluation.py'
        self.assertTrue(scoring.verify_reference(reference)['function_ast_equal'])
        import ast
        node=next(n for n in ast.parse(reference.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name=='string_match')
        scope={'re':__import__('re')};exec(compile(ast.Module(body=[node],type_ignores=[]),str(reference),'exec'),scope)
        for answer in ('red','red bird','C#','not a literal option',''):
            for text in ('red','a)','red blue','','RED bird','C#'):
                options=['red','','blue','red']+[f'option {i}' for i in range(7)]
                self.assertEqual(scoring.string_match(answer,text,options),scope['string_match'](answer,text,options))
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'bad.py';p.write_text('def string_match(a,b,c): return True\n')
            with self.assertRaises(ValueError):scoring.verify_reference(p)


class Workflow(unittest.TestCase):
    def test_complete_two4592_runs_real_manifest_scorer_journal_cpu_rescore_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=fixture(Path(temp),full=True)
            with patch.multiple(registry,**changes),contextlib.redirect_stdout(io.StringIO()):
                _,audit,catalog=data.prepare(a)
                self.assertEqual(audit['statistics']['audio_count'],{'1':4162,'2':413,'3':17})
                for model in registry.MODELS:
                    a.model=model;a.checkpoint=registry.checkpoint(model).absolute();a.output_dir=registry.output(model,root=a.output_root)
                    calls=[]
                    def generate(_obj,paths,prompt,**kw):
                        s=catalog[int(prompt.split('question ')[1].split('?')[0])]
                        self.assertEqual([p.relative_to(a.audio_root).as_posix() for p in paths],s['audio_paths'])
                        calls.append(s['row_index']);return generated(s,kw.get('verify_reference',False))
                    with admitted(a,catalog,generate):report=benchmark.run(a)
                    self.assertEqual(report['status'],'PASS',report)
                    self.assertEqual(report['scoring']['total'],4592);self.assertEqual(report['scoring']['accuracy_percent'],25.)
                    self.assertEqual(len(calls),4595)
                    original=(a.output_dir/'raw_generations.jsonl').read_bytes()
                    with admitted(a,catalog,lambda *x,**kw:self.fail('completed run regenerated')):again=benchmark.run(a)
                    self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],4592)
                    self.assertEqual(original,(a.output_dir/'raw_generations.jsonl').read_bytes())
                summary=summarize.collect(a.output_root)
                self.assertEqual(summary['mesh_minus_baseline_percentage_points'],0.)
                self.assertTrue(summary['paired_inputs_verified'])
                # Fresh process blocks every ML/Arrow/audio import for CPU rescore and summary.
                script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_stage2_mmau_pro_mcq_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module,argv in [('score',['--source-output-dir',str(registry.output('mesh',root=a.output_root))]),
                                    ('summarize',['--output-root',str(a.output_root)])]:
                    child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT),registry.EXPECTED_SEAL,
                        'samsone356m_stage2_mmau_pro_mcq_eval.'+module,*argv],capture_output=True,text=True,encoding='utf-8')
                    self.assertEqual(child.returncode,0,child.stderr)
                p=registry.output('baseline',root=a.output_root)/'evaluation_report.json';report=json.loads(p.read_text())
                report['scoring']['accuracy_percent']=-1;common.write_json(p,report)
                with self.assertRaises(ValueError):summarize.collect(a.output_root)

    def test_partial_tail_resume_and_cross_model_checkpoint_manifest_binding_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=fixture(Path(temp))
            with patch.multiple(registry,**changes):
                _,_,catalog=data.prepare(a);calls=[]
                def generate(_obj,paths,prompt,**kw):
                    i=int(prompt.split('question ')[1].split('?')[0]);calls.append(i)
                    if i==2:raise RuntimeError('explicit interruption')
                    return generated(catalog[i],kw.get('verify_reference',False))
                with admitted(a,catalog,generate):first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],2)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                def resume(_obj,paths,prompt,**kw):
                    i=int(prompt.split('question ')[1].split('?')[0]);return generated(catalog[i],kw.get('verify_reference',False))
                with admitted(a,catalog,resume):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(last['rows_reused'],2)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                old_config=(a.output_dir/'run_config.json').read_bytes();raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                b=copy.copy(a);b.model='baseline';b.checkpoint=registry.checkpoint('baseline')
                with admitted(b,catalog,resume):wrong=benchmark.run(b)
                self.assertEqual(wrong['failed_phase'],'claim_output')
                self.assertEqual((a.output_dir/'run_config.json').read_bytes(),old_config)
                self.assertEqual((a.output_dir/'raw_generations.jsonl').read_bytes(),raw)
                for key in arguments.BINDINGS:
                    b=copy.copy(a);setattr(b,'expected_'+key+'_sha256','wrong')
                    with admitted(b,catalog,resume):wrong=benchmark.run(b)
                    self.assertEqual(wrong['status'],'FAILED');self.assertIn('changed since CPU',wrong['error'])


class EntryTests(unittest.TestCase):
    def test_two_registered_sources_distinct_outputs_and_vc_roundtrip(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),2);self.assertNotEqual(jobs[0].checkpoint,jobs[1].checkpoint)
        self.assertNotEqual(jobs[0].output_dir,jobs[1].output_dir)
        self.assertEqual([registry.MODELS[j.model]['schema'] for j in jobs],[454,455])
        for j in jobs:
            command=submit.command(j,'fixture');back=arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual(back.model,j.model);self.assertEqual(back.checkpoint,j.checkpoint)
            self.assertEqual(command[command.index('-g')+1],'1');self.assertEqual(command[command.index('-p')+1],'pdgpu-3090')
            self.assertIn(j.model,command[-3])
        for target in registry.MODELS:self.assertEqual(len(submit.planned(submit.parse_args([target,'--check-args']))),1)
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(['all','--output-dir','one-shared-directory'])

    def test_shared_cpu_admission_release_before_two_vc_and_failure_isolation(self):
        for scenario in ('pass','cpu_only','model_fail','both_fail','data_fail','vc_fail'):
            with tempfile.TemporaryDirectory() as temp:
                refs,loads,calls,prepares=[],[],[],[]
                class Model:pass
                def load(j):
                    loads.append(j.model)
                    if scenario=='both_fail' or scenario=='model_fail' and j.model=='mesh':raise ValueError('fixture model failure')
                    obj=Model();refs.append(weakref.ref(obj));return obj,dict(model=dict(checkpoint_sha256=j.model))
                def prepare(j):
                    prepares.append(j.model)
                    if scenario=='data_fail':raise ValueError('fixture data failure')
                    return [],dict(catalog_sha256='catalog',assets={},assets_sha256=common.sha({})),[]
                def vc(*args,**kw):
                    self.assertTrue(all(r() is None for r in refs));calls.append(args)
                    return types.SimpleNamespace(returncode=int(scenario=='vc_fail' and len(calls)==1),stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',return_value={}),patch.object(runtime,'audit_inputs',new=lambda *x:{'native_prompt_sha256':'prompt'}), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'submit.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(len(prepares),1)
                self.assertEqual(len(calls),{'pass':2,'cpu_only':0,'model_fail':1,'both_fail':0,'data_fail':0,'vc_fail':2}[scenario])
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)

    def test_stdlib_preview_real_bash_chain_and_gpu_selection(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1])
sys.argv=['submit','all','--check-args'];runpy.run_module('samsone356m_stage2_mmau_pro_mcq_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT)],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),2)
        for variables,want in [({},None),({'NVIDIA_VISIBLE_DEVICES':'GPU-uuid'},None),({'GPU_DEVICE_ORDINAL':'3'},'3'),
                               ({'CUDA_VISIBLE_DEVICES':'GPU-existing','GPU_DEVICE_ORDINAL':'3'},'GPU-existing')]:
            # Replace the mapping without clearing/restoring the Windows process
            # environment: CRT restoration can drop injected empty Git values.
            with patch.object(os,'environ',dict(variables)):
                runtime.bind_gpu_environment();self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),want)
        for available,n in ((False,0),(True,2)):
            with patch.object(torch.cuda,'is_available',return_value=available),patch.object(torch.cuda,'device_count',return_value=n),self.assertRaises(RuntimeError):runtime.validate_gpu()
        with patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.cuda,'device_count',return_value=1),patch.object(torch.cuda,'set_device'):
            self.assertEqual(runtime.validate_gpu()['device'],'cuda:0')
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            child=subprocess.run([bash,str(common.ROOT/'run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),2)
