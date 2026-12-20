"""Single schema457 restore/numerics and real4592-MCQ workflow with generation fixtures."""
import contextlib
import copy
import importlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from unittest.mock import patch

import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import arguments,registry,runtime,data,scoring,storage,benchmark,submit,preflight,summarize
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro
import test_samsone356m_mesh_stage2_from_released_eval as direct

ROOT=Path(__file__).resolve().parents[1]
NAME='samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval'


def instance(model='mesh',backend='sdpa'):
    obj=direct.instance(model,backend)
    obj._mesh_direct_pro_eval_model=model
    return obj


@contextlib.contextmanager
def shared_tests():
    with patch.multiple(pro,arguments=arguments,registry=registry,runtime=runtime,data=data,scoring=scoring,storage=storage), \
         patch.object(pro.old,'instance',new=instance):
        yield


def fixture(folder,full=False):
    with shared_tests():a,changes=pro.fixture(folder,full)
    a.checkpoint=registry.checkpoint().absolute()
    a.output_dir=registry.output(root=a.output_root)
    return a,changes


@contextlib.contextmanager
def admitted(a,catalog,generate):
    spec=registry.MODELS[registry.KEY]
    audit=dict(pro.old.original_tests.MODEL,checkpoint_sha256='c'*64,
        s2_restore=dict(route=spec['route'],schema_version=457,stage=spec['stage'],step=4264,cursor=[2,0],
            initialization_kind='published_model_only_skip_project_stage1',
            initialization_recorded=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)))
    with patch.object(runtime,'validate_gpu',return_value={'fixture':'CPU worker'}), \
         patch.object(benchmark.environment,'check',return_value=pro.old.original_tests.ENV), \
         patch.object(runtime,'construct',return_value=(object(),audit)), \
         patch.object(runtime,'audit_inputs',side_effect=pro.text_audit), \
         patch.object(runtime,'generate',side_effect=generate),contextlib.redirect_stdout(io.StringIO()):
        yield


class Restore(unittest.TestCase):
    def test_actual_schema457_producer_full_state_learned_routers_and_no_optimizer_restore(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);base=folder/'released.ckpt';base.write_bytes(b'explicit offline released constructor fixture')
            identity=dict(bytes=base.stat().st_size,sha256=common.file_sha(base))
            with patch.object(registry,'PUBLISHED_SHA256',identity['sha256']):
                trained,saved=direct.payload('mesh',identity)
                saved.pop('optimizer');saved.pop('random_state_by_rank')
                target=folder/'model--step-4264.ckpt';torch.save(saved,target)
                a=arguments.parse(['--model','mesh','--checkpoint',str(target),'--initial-checkpoint',str(base)])
                destination=direct.native_tests.instance();destination.model.text_model.model.config.max_position_embeddings=8192
                def original(a,**kw):
                    self.assertEqual(a.checkpoint,base)
                    return destination,dict(direct.original_tests.MODEL,checkpoint_sha256=identity['sha256'])
                with patch.object(runtime.native,'construct',side_effect=original), \
                     patch.object(torch.optim,'AdamW',side_effect=AssertionError('eval created optimizer')):
                    obj,audit=runtime.construct(a)
                self.assertEqual(audit['logical_layers'],47);self.assertEqual(audit['s2_restore']['named_groups'],5)
                self.assertEqual(audit['s2_restore']['initialization_kind'],'published_model_only_skip_project_stage1')
                self.assertFalse(audit['s2_restore']['optimizer_restored']);self.assertFalse(audit['s2_restore']['stage1_checkpoint_loaded'])
                self.assertNotIn('base_initialization',saved['contract'])
                for name,value in obj.model.state_dict().items():self.assertTrue(torch.equal(value,saved['state_dict']['audio_lm.'+name]),name)
                self.assertTrue(all(r.weight.count_nonzero() for r in obj.model.text_model.model.model.routers.values()))
                self.assertTrue(all(not p.requires_grad for p in obj.model.parameters()))
                self.assertEqual(obj._mesh_direct_pro_eval_model,'mesh')

    def test_direct_contract_recipe_schema_stage_source_and_bad_state_rejected(self):
        with patch.multiple(direct,runtime=runtime,registry=registry):
            direct.Restore.test_wrong_route_stage_recipe_geometry_and_direct_published_identity_rejected(self)
            direct.Restore.test_partial_nonfinite_dtype_frozen_alias_and_named_inventory_rejected(self)

    def test_schema457_vs_old454_455_456_contracts_mutually_rejected(self):
        from samsone356m_stage2_compare_eval import runtime as old_runtime
        from samsone356m_mesh_aggressive_stage2_eval import runtime as aggressive
        from test_samsone356m_mesh_aggressive_stage2_eval import payload as aggressive_payload
        _,saved=direct.payload('mesh');runtime.checkpoint_contract(saved,'mesh')
        for name,other,factory in (('mesh',old_runtime,pro.old.payload),('baseline',old_runtime,pro.old.payload),('mesh',aggressive,aggressive_payload)):
            _,old=factory(name);other.checkpoint_contract(old,name)
            with self.assertRaises(ValueError):runtime.checkpoint_contract(old,'mesh')
            with self.assertRaises(ValueError):other.checkpoint_contract(saved,name)


class Numerics(unittest.TestCase):
    def test_independent_eager_sdpa_five_slot_full_prefix_reference(self):
        with shared_tests():pro.ModelTests.test_independent_five_slot_and_native32_eager_sdpa_reference(self)

    def test_original_single_audio_eos100_and_failure_cleanup(self):
        with shared_tests():pro.ModelTests.test_single_audio_old_protocol_eos100_and_failure_cleanup(self)

    def test_ordered_three_audio_native_sep_per_clip_crop_and_real_resampling(self):
        with shared_tests():pro.ModelTests.test_real_ordered_multi_audio_prefix_sep_crop_each_clip_and_native_mono(self)

    def test_complete_bpe_multi_audio_above500_and_context_guard(self):
        with shared_tests():pro.ModelTests.test_actual_complete_bpe_multi_audio_above500_prompt_and_context_rejection(self)


class DataScoring(unittest.TestCase):
    def test_same_protocol_reader_matcher_and_storage_sources_as_previous_pro_evaluator(self):
        original=common.ROOT/'samsone356m_stage2_mmau_pro_mcq_eval'
        self.assertEqual(arguments.protocol(),pro.arguments.protocol())
        for filename in ('data.py','storage.py'):
            self.assertEqual((registry.PACKAGE/filename).read_bytes().replace(b'\r\n',b'\n'),
                             (original/filename).read_bytes().replace(b'\r\n',b'\n'))
        import ast
        def nodes(path):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
        a,b=nodes(registry.PACKAGE/'scoring.py'),nodes(original/'scoring.py')
        for name in ('string_match','function_ast','verify_reference','calculate','run'):self.assertEqual(a[name],b[name])
        a,b=nodes(registry.PACKAGE/'runtime.py'),nodes(original/'runtime.py')
        for name in ('validate_prefix','greedy_full_prefix','reference_logits','full_prefix_reference','audit_inputs','bind_gpu_environment','validate_gpu'):
            self.assertEqual(a[name].replace('_mesh_direct_pro_eval_model','_stage2_eval_model'),b[name])

    def test_actual_parquet_audio_headers_portable_root_and_mutation_rejection(self):
        with shared_tests():pro.DataAndScoring.test_sealed_parquet_audio_headers_portable_roots_and_mutation_rejection(self)

    def test_unchanged_original_string_match_and_invalid_reference_rejected(self):
        with shared_tests():pro.DataAndScoring.test_unchanged_reference_matcher_all_options_empty_raw_text_and_cpu_decisions(self)


class Workflow(unittest.TestCase):
    def test_full4592_real_reader_scorer_journal_read_only_reuse_cpu_score_and_single_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=fixture(Path(temp),full=True)
            with patch.multiple(registry,**changes),contextlib.redirect_stdout(io.StringIO()):
                _,audit,catalog=data.prepare(a);calls=[]
                self.assertEqual(audit['statistics']['audio_count'],{'1':4162,'2':413,'3':17})
                def generate(_obj,paths,prompt,**kw):
                    i=int(prompt.split('question ')[1].split('?')[0]);sample=catalog[i]
                    self.assertEqual([p.relative_to(a.audio_root).as_posix() for p in paths],sample['audio_paths'])
                    calls.append(i);return pro.generated(sample,kw.get('verify_reference',False))
                with admitted(a,catalog,generate):report=benchmark.run(a)
                self.assertEqual(report['status'],'PASS',report);self.assertEqual(len(calls),4595)
                self.assertEqual(report['scoring']['total'],4592);self.assertEqual(report['scoring']['accuracy_percent'],25.)
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with admitted(a,catalog,lambda *x,**kw:self.fail('completed run regenerated')):again=benchmark.run(a)
                self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],4592)
                self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                summary=summarize.collect(a.output_root)
                self.assertEqual(len(summary['results']),1);self.assertEqual(summary['results'][0]['schema_version'],457)
                self.assertNotIn('mesh_minus_baseline_percentage_points',summary)
                script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1);runpy.run_module(sys.argv.pop(1),run_name='__main__')
'''
                for module,argv in [('score',['--source-output-dir',str(a.output_dir)]),('summarize',['--output-root',str(a.output_root)])]:
                    child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT),registry.EXPECTED_SEAL,NAME+'.'+module,*argv],capture_output=True,text=True,encoding='utf-8')
                    self.assertEqual(child.returncode,0,child.stderr)
                path=a.output_dir/'evaluation_report.json';good=json.loads(path.read_text())
                for key,value in [('model_run','wrong'),('checkpoint_step',2132),('rows_completed',4591)]:
                    bad=copy.deepcopy(good);bad[key]=value;common.write_json(path,bad)
                    with self.assertRaises(ValueError):summarize.collect(a.output_root)
                common.write_json(path,good)
                bad=copy.deepcopy(good);bad['scoring']['accuracy_percent']=-1;common.write_json(path,bad)
                with self.assertRaises(ValueError):summarize.collect(a.output_root)
                common.write_json(path,good)
                path=a.output_dir/'run_config.json';good=json.loads(path.read_text())
                for key,value in [('schema_version',454),('route','wrong'),('initialization_kind','project_stage1')]:
                    bad=copy.deepcopy(good);bad['s2_restore'][key]=value;common.write_json(path,bad)
                    with self.assertRaises(ValueError):scoring.read_completed(a.output_dir)
                common.write_json(path,good)

    def test_partial_tail_resume_output_namespace_conflict_and_five_cpu_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=fixture(Path(temp))
            with patch.multiple(registry,**changes):
                _,_,catalog=data.prepare(a)
                def generate(_obj,paths,prompt,**kw):
                    i=int(prompt.split('question ')[1].split('?')[0])
                    if i==2:raise RuntimeError('explicit interruption')
                    return pro.generated(catalog[i],kw.get('verify_reference',False))
                with admitted(a,catalog,generate):first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],2)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                def resume(_obj,paths,prompt,**kw):
                    i=int(prompt.split('question ')[1].split('?')[0]);return pro.generated(catalog[i],kw.get('verify_reference',False))
                with admitted(a,catalog,resume):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(last['rows_reused'],2)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                path=a.output_dir/'run_config.json';good=json.loads(path.read_text());bad=copy.deepcopy(good)
                bad['model_run']='formal_20261218_235533710792184';common.write_json(path,bad)
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                with admitted(a,catalog,resume):rejected=benchmark.run(a)
                self.assertEqual(rejected['failed_phase'],'claim_output');self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                common.write_json(path,good)
                for key in arguments.BINDINGS:
                    b=copy.copy(a);setattr(b,'expected_'+key+'_sha256','wrong')
                    with admitted(b,catalog,resume):rejected=benchmark.run(b)
                    self.assertEqual(rejected['status'],'FAILED');self.assertIn('changed since CPU',rejected['error'])


class Entries(unittest.TestCase):
    def test_exact_checkpoint_one_job_resources_argument_roundtrip_and_isolated_paths(self):
        self.assertEqual(list(registry.MODELS),['mesh'])
        self.assertEqual(registry.MODELS['mesh']['schema'],457)
        self.assertEqual(registry.MODELS['mesh']['run'],'formal_20261220_183725605510456')
        self.assertEqual(registry.MODELS['mesh']['stage'],'MESH_STAGE2_FROM_RELEASED')
        for target in ('all','mesh'):
            jobs=submit.planned(submit.parse_args([target,'--check-args']));self.assertEqual(len(jobs),1)
            j=jobs[0];self.assertEqual(j.checkpoint,registry.checkpoint().absolute())
            command=submit.command(j,'fixture');back=arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual(back.model,'mesh');self.assertEqual(back.checkpoint,j.checkpoint)
            self.assertEqual(command[command.index('-g')+1],'1');self.assertEqual(command[command.index('-p')+1],'pdgpu-3090')
            self.assertIn('356m-rel-s2-pro',command[command.index('-j')+1]);self.assertIn(NAME,command[-3])
        old=pro.registry.output('mesh')
        self.assertNotEqual(registry.output(),old)
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args(['baseline','--check-args'])

    def test_cpu_model_released_before_single_vc_and_failures_never_submit(self):
        for scenario in ('pass','cpu_only','model_fail','data_fail','vc_fail'):
            with tempfile.TemporaryDirectory() as temp:
                refs,calls,loads=[],[],[]
                class Model:pass
                def load(j):
                    loads.append(j.model)
                    if scenario=='model_fail':raise ValueError('fixture model failure')
                    obj=Model();refs.append(weakref.ref(obj));return obj,dict(model=dict(checkpoint_sha256='fixture'))
                def prepare(j):
                    if scenario=='data_fail':raise ValueError('fixture data failure')
                    return [],dict(catalog_sha256='catalog',assets={},assets_sha256=common.sha({})),[]
                def vc(*args,**kw):
                    self.assertTrue(all(r() is None for r in refs));calls.append(args)
                    return types.SimpleNamespace(returncode=int(scenario=='vc_fail'),stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',return_value={}),patch.object(runtime,'audit_inputs',new=lambda *x:{'native_prompt_sha256':'prompt'}), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['mesh','--report',str(Path(temp)/'submit.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(len(calls),int(scenario in ('pass','vc_fail')))
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)

    def test_stdlib_preview_real_bash_and_actual_gpu_binding_checks(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1]);sys.argv=['submit','mesh','--check-args']
runpy.run_module('samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT)],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),1)
        for values,want in [({},None),({'GPU_DEVICE_ORDINAL':'3'},'3'),({'NVIDIA_VISIBLE_DEVICES':'GPU-host'},None),
                            ({'CUDA_VISIBLE_DEVICES':'GPU-existing','GPU_DEVICE_ORDINAL':'3'},'GPU-existing')]:
            with patch.object(os,'environ',dict(values)):
                runtime.bind_gpu_environment();self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),want)
        for available,count in ((False,0),(True,2)):
            with patch.object(torch.cuda,'is_available',return_value=available),patch.object(torch.cuda,'device_count',return_value=count),self.assertRaises(RuntimeError):runtime.validate_gpu()
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            child=subprocess.run([bash,str(common.ROOT/f'run_{NAME}_3090.sh'),'mesh','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),1)
