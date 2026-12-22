"""T1-T4 exact small-model restores and full16-task fixtures; remote assets not loaded."""
import ast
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
from samsone356m_epoch2_permute_seed_eval import registry,arguments,runtime,data,legacy_data,pro_data,pro_scoring,storage,benchmark,scoring,score,submit,preflight,summarize
import test_samsone356m_eval as native_tests
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT=Path(__file__).resolve().parents[1]
NAME='samsone356m_epoch2_permute_seed_eval'


def instance(key,backend='sdpa'):
    obj=native_tests.instance(backend)
    lm=obj.model.text_model.model
    lm.config.max_position_embeddings=8192;lm.config.use_cache=False;lm.generation_config.use_cache=False
    spec=registry.MODELS[key]
    if spec['kind']=='mesh':
        core=importlib.import_module(spec['package']+'.recurrent').install(lm)
        with torch.no_grad():
            for r in core.routers.values():r.weight.normal_(0,.02);r.bias.add_(.125)
    obj._epoch2_permute_seed_eval_model=key
    obj.model.eval().requires_grad_(False)
    return obj


def payload(key,initial=None):
    spec=registry.MODELS[key]
    obj=instance(key);contract,model=runtime.training_modules(key)
    cp=importlib.import_module(registry.MODELS[key]['package']+'.checkpoint')
    opt_module=importlib.import_module(registry.MODELS[key]['package']+'.optimization')
    wrapped=model.TrainingModel(obj.model).eval();g=contract.geometry(272824)
    opt=opt_module.build_optimizer(wrapped,g)
    projected,mask=obj.model.projector(torch.randn(1,3,384),torch.ones(1,3))
    lm=obj.model.text_model.model
    lm(inputs_embeds=projected,attention_mask=mask,use_cache=False).logits.square().mean().backward();opt.step()
    opt_module.set_lrs(opt,registry.STEP,g)
    for state in opt.state.values():state['step'].fill_(registry.STEP)
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=g,context_limit=8192,
        initialization=initial or dict(bytes=123,sha256=registry.PUBLISHED_SHA256),
        code='explicit_tiny_final4264_metadata_fixture',dataset_seal='training_S2_recorded_only')
    saved=cp.payload(wrapped,opt,c,registry.STEP,[cp.rng_state(torch.device('cpu')) for _ in range(8)],model.frozen_digest(wrapped))
    assert cp.validate(saved,wrapped,opt,c,allow_complete=True)==registry.STEP
    saved['state_dict']={n:v.detach().clone() for n,v in saved['state_dict'].items()}
    return obj,saved


class RestoreChecks:
    key=None

    def test_01_actual_producer_full_state_model_only_restore(self):
        key=self.key;spec=registry.MODELS[key]
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);base=folder/'released.ckpt';base.write_bytes(b'explicit released constructor fixture')
            identity=dict(bytes=base.stat().st_size,sha256=common.file_sha(base))
            with patch.object(registry,'PUBLISHED_SHA256',identity['sha256']):
                trained,saved=payload(key,identity);saved.pop('optimizer');saved.pop('random_state_by_rank')
                target=folder/'model--step-4264.ckpt';torch.save(saved,target)
                a=arguments.parse(['--model',key,'--benchmark','mmau','--checkpoint',str(target),'--initial-checkpoint',str(base)])
                destination=native_tests.instance();destination.model.text_model.model.config.max_position_embeddings=8192
                def original(a,**kw):
                    self.assertEqual(a.checkpoint,base)
                    return destination,dict(original_tests.MODEL,checkpoint_sha256=identity['sha256'])
                with contextlib.ExitStack() as stack:
                    implementation=runtime.training_modules(key)[1]
                    stack.enter_context(patch.object(implementation,'build',side_effect=AssertionError('training build in eval')))
                    stack.enter_context(patch.object(implementation,'TrainingModel',side_effect=AssertionError('training wrapper in eval')))
                    if key in ('t1','t2'):
                        views=importlib.import_module(spec['package']+'.epoch_views')
                        for name in ('permutation','permute_record','select_view'):
                            stack.enter_context(patch.object(views,name,side_effect=AssertionError('training permutation in eval')))
                    stack.enter_context(patch.object(runtime.native,'construct',side_effect=original))
                    stack.enter_context(patch.object(torch.optim,'AdamW',side_effect=AssertionError('eval created optimizer')))
                    obj,audit=runtime.construct(a)
                restored=audit['s2_restore']
                self.assertEqual(restored['schema_version'],spec['schema']);self.assertEqual(restored['stage'],spec['stage'])
                self.assertEqual(restored['named_groups'],len(runtime.training_modules(key)[0].PEAKS))
                self.assertEqual(restored['initialization_kind'],spec['initialization_kind'])
                self.assertFalse(restored['optimizer_restored']);self.assertFalse(restored['stage1_checkpoint_loaded'])
                for name,value in registry.training_fields(key).items():self.assertEqual(restored[name],value)
                self.assertEqual(audit['execution']['memory_slots'],spec['slots'])
                self.assertEqual(audit['logical_layers'],len(spec['schedule']))
                for n,v in obj.model.state_dict().items():self.assertTrue(torch.equal(v,saved['state_dict']['audio_lm.'+n]),n)
                self.assertTrue(all(not p.requires_grad for p in obj.model.parameters()))
                self.assertTrue(all(not m.training for m in obj.model.modules()))
                if spec['kind']=='mesh':self.assertTrue(all(r.weight.count_nonzero() for r in obj.model.text_model.model.model.routers.values()))
                if spec['output_projection']:
                    self.assertTrue(obj.model.text_model.model.model.final_read_output.weight.count_nonzero())

    def test_02_wrong_contract_and_corrupt_state_rejected_before_mutation(self):
        key=self.key;_,saved=payload(key);training,_=runtime.training_modules(key)
        runtime.checkpoint_contract(saved,key)
        for field,value in [('schema_version',457),('stage','wrong'),('route','wrong'),('total_step',2132),('cursor',[1,0]),('epochs',3),('precision','bfloat16'),('autocast',True)]:
            bad=copy.deepcopy(saved);bad[field]=value
            with self.assertRaises(ValueError,msg=field):runtime.checkpoint_contract(bad,key)
        for kind in ('initialization','base','geometry','recipe','scheduler','training_seed','training_view','experiment'):
            bad=copy.deepcopy(saved)
            if kind=='initialization':bad['contract']['initialization']['sha256']='c'*64
            elif kind=='base':bad['contract']['base_initialization']=dict(bad['contract']['initialization'])
            elif kind=='geometry':bad['contract']['geometry']['rows']=100
            elif kind=='recipe':bad['contract']['recipe']['peak_lr_by_role']['lm_decay']=1e-9
            elif kind=='training_seed':bad['contract']['recipe']['seed']=777
            elif kind=='training_view':bad['contract']['recipe']['text_view_policy']={'epoch1':'original','epoch2':'wrong'}
            elif kind=='experiment':bad['contract']['recipe']['experiment_id']='other'
            else:bad['scheduler']['completed_updates']=0
            bad['contract_sha256']=training.digest(bad['contract'])
            with self.assertRaises(ValueError,msg=kind):runtime.checkpoint_contract(bad,key)
        target=instance(key).model;before={n:v.clone() for n,v in target.state_dict().items()}
        for kind in ('missing','extra','shape','dtype','nan','frozen','tie','inventory','digest'):
            bad=copy.deepcopy(saved);name='audio_lm.projector.linear1.weight'
            if kind=='missing':bad['state_dict'].pop(name)
            elif kind=='extra':bad['state_dict']['audio_lm.unexpected']=torch.ones(1)
            elif kind=='shape':bad['state_dict'][name]=torch.ones(1)
            elif kind=='dtype':bad['state_dict'][name]=bad['state_dict'][name].bfloat16()
            elif kind=='nan':bad['state_dict'][name][0,0]=float('nan')
            elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
            elif kind=='tie':bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
            elif kind=='inventory':bad['optimizer_inventory'][0].pop()
            else:bad['frozen_sha256']='wrong'
            with self.assertRaises(ValueError,msg=kind):runtime.restore_state(target,bad,key)
            self.assertTrue(all(torch.equal(v,target.state_dict()[n]) for n,v in before.items()))

    def test_03_independent_reference_eager_sdpa_and_decoder_inventory(self):
        for backend in ('eager','sdpa'):
            obj=instance(self.key,backend)
            architecture=runtime.audit_architecture(obj.model.text_model.model,self.key)
            self.assertEqual(architecture['memory_slots'],registry.MODELS[self.key]['slots'])
            for length in (3,17,155):
                x=torch.randn(1,length,16);mask=torch.ones(1,length,dtype=torch.long)
                with torch.inference_mode():result=runtime.full_prefix_reference(obj,x,mask)
                self.assertEqual(result['status'],'PASS');self.assertTrue(result['argmax_equal'])
        if registry.MODELS[self.key]['kind']=='native':
            obj.model.text_model.model.model.extra=torch.nn.Linear(16,16)
            with self.assertRaises(ValueError):runtime.audit_architecture(obj.model.text_model.model,self.key)


class T1Restore(RestoreChecks,unittest.TestCase):key='t1'
class T2Restore(RestoreChecks,unittest.TestCase):key='t2'
class T3Restore(RestoreChecks,unittest.TestCase):key='t3'
class T4Restore(RestoreChecks,unittest.TestCase):key='t4'


class Architecture(unittest.TestCase):
    def test_same_architecture_still_requires_exact_experiment_seed_and_view(self):
        for left,right in (('t1','t4'),('t2','t3')):
            _,a=payload(left);_,b=payload(right)
            self.assertEqual({k:tuple(v.shape) for k,v in a['state_dict'].items()},
                {k:tuple(v.shape) for k,v in b['state_dict'].items()})
            bad=copy.deepcopy(a)
            for field in ('schema_version','route','stage'):bad[field]=b[field]
            with self.assertRaises(ValueError):runtime.checkpoint_contract(bad,right)
        for key in registry.MODELS:
            c,_=runtime.training_modules(key);fields=registry.training_fields(key,c.RECIPE)
            self.assertEqual(fields['evaluation_seed'],1234)
            self.assertEqual(fields['training_seed'],1234 if key in ('t1','t2') else 2026)
            self.assertEqual(fields['evaluation_option_order'],'original_benchmark_order')
            expected=registry.PERMUTED if key in ('t1','t2') else registry.ORIGINAL
            self.assertEqual(fields['training_text_view_policy'],expected)
            fields['training_text_view_policy']['epoch2']='mutated_copy'
            self.assertEqual(registry.training_fields(key)['training_text_view_policy'],expected)

    def test_training_permutation_never_enters_original_benchmark_catalog(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=pro_fixture(Path(temp),full=False)
            with patch.multiple(registry,**changes),contextlib.ExitStack() as stack:
                for key in ('t1','t2'):
                    views=importlib.import_module(registry.MODELS[key]['package']+'.epoch_views')
                    for name in ('permutation','permute_record','select_view'):
                        stack.enter_context(patch.object(views,name,side_effect=AssertionError('eval reordered training options')))
                reference=None
                for key in registry.MODELS:
                    a.model=key;a.checkpoint=registry.checkpoint(key);a.output_dir=registry.output(key,a.benchmark,a.output_root)
                    with admitted(a,None):_,_,catalog=data.prepare(a)
                    if reference is None:reference=catalog
                    else:self.assertEqual(catalog,reference)
                    for row in catalog:
                        self.assertEqual(row['choices'],row['original_record']['choices'])
                        self.assertEqual(row['prompt'],reference[row['row_index']]['prompt'])

    def test_reject_registered_sources_and_incompatible_model_inventories(self):
        good={key:payload(key)[1] for key in registry.MODELS}
        for target in registry.MODELS:
            for source in registry.MODELS:
                if target==source:continue
                with self.assertRaises(ValueError):runtime.checkpoint_contract(good[source],target)
                bad=copy.deepcopy(good[source]);correct=good[target]
                for name in ('schema_version','route','stage','contract','contract_sha256','scheduler'):
                    bad[name]=copy.deepcopy(correct[name])
                if set(bad['state_dict'])!=set(correct['state_dict']):
                    with self.assertRaises(ValueError):runtime.restore_state(instance(target).model,bad,target)
        from test_samsone356m_mesh_stage2_from_released_eval import payload as old_payload
        _,old=old_payload('mesh')
        for key in registry.MODELS:
            with self.assertRaises(ValueError):runtime.checkpoint_contract(old,key)

    def test_production960_meta_inventory_exact_slots_and_no_additions_to_native(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=32,num_attention_heads=15,
            num_key_value_heads=5,vocab_size=34111,tie_word_embeddings=True,use_cache=False)
        for key,spec in registry.MODELS.items():
            with torch.device('meta'):lm=LlamaForCausalLM(cfg)
            if spec['kind']=='mesh':
                # Meta tensors have no values for install()'s torch.equal check;
                # direct construction tests the same decoder class/shape inventory.
                module=importlib.import_module(spec['package']+'.recurrent')
                decoder=module.MeshDecoder(lm.model)
                lm.set_decoder(decoder)
                if spec['output_projection']:module.install_output_projection(decoder)
            audit=runtime.audit_architecture(lm,key)
            self.assertEqual(audit['added_parameters'],spec['added_parameters'])

    def test_protocols_reader_and_scorer_semantics_equal_existing_four_tasks(self):
        from samsone356m_mesh_stage2_from_released_eval.arguments import protocol as legacy
        from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval.arguments import protocol as previous_pro
        for task in registry.ROWS:self.assertEqual(arguments.protocol(task),previous_pro() if task==registry.BENCHMARK else legacy(task))
        def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef)}
        a=functions(registry.PACKAGE/'pro_scoring.py');b=functions(common.ROOT/'samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/scoring.py')
        for name in ('string_match','calculate','run','verify_reference'):self.assertEqual(a[name],b[name])
        self.assertEqual((registry.PACKAGE/'legacy_data.py').read_text(encoding='utf-8'),(common.ROOT/'samsone356m_mesh_stage2_from_released_eval/data.py').read_text(encoding='utf-8'))

    def test_native_audio_multi_clip_sep_crop_and_full_bpe(self):
        # Reuse independent native composition tests, applying this exact runtime and each decoder.
        from types import SimpleNamespace
        proxy=SimpleNamespace(**vars(pro_tests.arguments))
        proxy.parse=lambda argv:arguments.parse([*argv,'--benchmark',registry.BENCHMARK])
        for key in registry.MODELS:
            one={key:registry.MODELS[key]}
            def make(ignored,backend='sdpa',key=key):return instance(key,backend)
            with patch.multiple(pro_tests,runtime=runtime,registry=registry,arguments=proxy,data=data),patch.object(pro_tests.old,'instance',new=make),patch.object(registry,'MODELS',one):
                pro_tests.ModelTests.test_real_ordered_multi_audio_prefix_sep_crop_each_clip_and_native_mono(self)
                pro_tests.ModelTests.test_single_audio_old_protocol_eos100_and_failure_cleanup(self)
        # Complete production BPE is independent of the small numerical fixture vocabulary.
        from transformers import AutoTokenizer
        obj=instance('t1');tokenizer=AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True)
        tokenizer.pad_token=tokenizer.eos_token;obj.model.text_model.tokenizer=tokenizer
        mapping=json.loads((common.PACKAGE/'prune_map.json').read_text());obj._original_to_pruned_token_id={int(v):int(k) for k,v in mapping.items()}
        prompt='sound '*1000+'a) red b) blue';catalog=[dict(id='bpe',row_index=0,prompt=prompt,audio_paths=['a','b','c'])]
        a=arguments.parse(['--model','t1','--benchmark',registry.BENCHMARK])
        with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
            value=runtime.audit_inputs(obj,a,catalog);self.assertGreater(value['prompt_width_min'],500)
            obj.model.text_model.model.config.max_position_embeddings=value['prompt_width_min']+99
            with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,catalog)


def pro_fixture(folder,full=True):
    original,changes=pro_tests.fixture(folder,full)
    changes['ROWS']={**registry.ROWS,registry.BENCHMARK:changes['ROWS'][registry.BENCHMARK]}
    a=arguments.parse(['--model','t1','--benchmark',registry.BENCHMARK,'--dataset-dir',str(original.dataset_dir),
        '--evaluation-script',str(original.evaluation_script),'--output-root',str(folder/'outputs')])
    return a,changes


def legacy_fixture(folder,task,root):
    if task=='adqa':
        adqa_tests.fixture(folder)
        extra=['--dataset-dir',str(folder)]
    else:
        original,_=original_tests.FullEvaluation().fixtures(folder,task)
        extra=['--dataset-dir',str(folder),'--metadata-json',str(original.metadata_json),'--audio-root',str(original.audio_root),
               '--evaluation-script',str(original.evaluation_script),'--reference-root',str(folder.parent/'reference')]
        if task=='mmau':extra+=['--parquet',str(original.parquet)]
    return arguments.parse(['--model','t1','--benchmark',task,'--output-root',str(root),*extra])


@contextlib.contextmanager
def admitted(a,generator):
    spec=registry.MODELS[a.model]
    audit=dict(original_tests.MODEL,checkpoint_sha256=common.sha(a.model),s2_restore=dict(route=spec['route'],schema_version=spec['schema'],
        stage=spec['stage'],step=4264,cursor=[2,0]))
    initial=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)
    audit['s2_restore'].update(registry.source_fields(a.model,
        initial if spec['initialization_kind']==registry.DIRECT else dict(bytes=456,sha256=common.sha('fixture_stage1')),
        None if spec['initialization_kind']==registry.DIRECT else initial))
    audit['s2_restore'].update(registry.training_fields(a.model))
    stack=contextlib.ExitStack()
    if a.benchmark in ('mmau','mmar'):
        from samsone_stage1.dataset import helpers
        mmau,mmar=helpers()
        stack.enter_context(patch.object(mmau if a.benchmark=='mmau' else mmar,
            'audit_mmau_v051525' if a.benchmark=='mmau' else 'audit_mmar_artifacts',return_value={'status':'PASS','fixture':True}))
    stack.enter_context(patch.object(runtime,'validate_gpu',return_value={'fixture':'CPU worker'}))
    stack.enter_context(patch.object(benchmark.environment,'check',return_value=original_tests.ENV))
    stack.enter_context(patch.object(runtime,'construct',return_value=(object(),audit)))
    stack.enter_context(patch.object(runtime,'audit_inputs',new=pro_tests.text_audit))
    stack.enter_context(patch.object(runtime,'generate',side_effect=generator))
    original_run=subprocess.run
    def child(*values,**kw):
        kw.setdefault('env',dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path)))
        return original_run(*values,**kw)
    stack.enter_context(patch.object(subprocess,'run',side_effect=child))
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    with stack:yield


def generator(catalog,task,calls,interrupt=None):
    by_prompt={s['prompt']:s for s in catalog}
    def generate(_obj,paths,prompt,**kw):
        sample=by_prompt[prompt];i=sample['row_index']
        if interrupt is not None and i==interrupt:raise RuntimeError('explicit interruption')
        calls.append(i)
        adapted=sample if task==registry.BENCHMARK else dict(sample,audio_paths=['fixture'],audio=[dict(channels=2)])
        value=pro_tests.generated(adapted,kw.get('verify_reference',False))
        if task=='adqa':value['generated_text']=adqa_tests.raw_generation(prompt)['generated_text']
        elif task in ('mmau','mmar'):value['generated_text']=original_tests.generation(prompt)['generated_text']
        return value
    return generate


class Workflow(unittest.TestCase):
    def test_all_sixteen_full38368_raw_results_scores_resume_and_summaries(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);root=folder/'results'
            pro,changes=pro_fixture(folder/'pro')
            pro.output_root=root
            with patch.multiple(registry,**changes):
                for task in registry.ROWS:
                    a=copy.copy(pro) if task==registry.BENCHMARK else legacy_fixture(folder/task/'data',task,root)
                    a.output_root=root
                    for key in registry.MODELS:
                        a.model=key;a.checkpoint=registry.checkpoint(key).absolute();a.output_dir=registry.output(key,task,root)
                        with admitted(a,None):
                            if task in ('mmau','mmar') and not a.reference_dir.exists():parent_tests.reference_artifacts(a,a.reference_dir)
                            _,audit,catalog=data.prepare(a)
                        calls=[]
                        with admitted(a,generator(catalog,task,calls)):report=benchmark.run(a)
                        self.assertEqual(report['status'],'PASS',report);self.assertEqual(report['rows_completed'],registry.ROWS[task])
                        self.assertEqual(len(calls),registry.ROWS[task]+(3 if task==registry.BENCHMARK else 1))
                        self.assertAlmostEqual(report['scoring']['total_accuracy_percent' if task in ('mmau','mmar') else 'accuracy_percent'],60. if task=='adqa' else 25.)
                        raw=(a.output_dir/'raw_generations.jsonl').read_bytes()
                        with admitted(a,lambda *x,**kw:self.fail('completed run regenerated')):again=benchmark.run(a)
                        self.assertEqual(again['status'],'PASS',again);self.assertEqual(again['rows_reused'],registry.ROWS[task])
                        self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                        config,stored,rows=scoring.read_completed(a.output_dir)
                        self.assertEqual(config['model'],key);self.assertEqual(len(rows),registry.ROWS[task])
                        for field,value in registry.training_fields(key).items():
                            self.assertEqual(config[field],value);self.assertEqual(report[field],value)
                    # Only one complete model is required for its own four-task summary.
                for key in registry.MODELS:
                    result=summarize.collect(root,key);self.assertEqual(result['complete_tasks_verified'],4)
                combined=summarize.collect(root);self.assertEqual(combined['complete_tasks_verified'],16)
                self.assertTrue(combined['paired_inputs_verified'])
                self.assertEqual(combined['paired_percentage_points'],{k:dict.fromkeys(registry.ROWS,0.) for k in ('t2_minus_t1','t3_minus_t4')})
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(summarize.main(['all','--output-root',str(root)]),0)
                script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_epoch2_permute_seed_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
# Parent protocol is intentionally identical; update only the synthetic seal fixture.
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry as parent
parent.EXPECTED_SEAL=registry.EXPECTED_SEAL
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module,argv in [('score',['--source-output-dir',str(registry.output('t1','adqa',root))]),
                    ('score',['--source-output-dir',str(registry.output('t2',registry.BENCHMARK,root))]),
                    ('score',['--source-output-dir',str(registry.output('t3',registry.BENCHMARK,root))]),
                    ('summarize',['all','--output-root',str(root)])]:
                    child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT),registry.EXPECTED_SEAL,NAME+'.'+module,*argv],capture_output=True,text=True,encoding='utf-8')
                    self.assertEqual(child.returncode,0,child.stderr)
                directory=registry.output('t1','adqa',root);path=directory/'evaluation_report.json';good=json.loads(path.read_text())
                for field,value in [('model','t2'),('model_run','other'),('rows_completed',2999),('checkpoint_step',2132)]:
                    bad=copy.deepcopy(good);bad[field]=value;common.write_json(path,bad)
                    with self.assertRaises(ValueError):summarize.collect(root,'t1')
                common.write_json(path,good)
                for key in registry.MODELS:
                    directory=registry.output(key,'adqa',root);config_path=directory/'run_config.json'
                    saved_config=json.loads(config_path.read_text())
                    for field,value in (('training_seed',999),('evaluation_seed',2026),
                            ('training_text_view_policy',{'epoch2':'wrong'}),('evaluation_option_order','permuted')):
                        bad=copy.deepcopy(saved_config);bad[field]=value;common.write_json(config_path,bad)
                        with self.assertRaises(ValueError):scoring.read_completed(directory)
                    common.write_json(config_path,saved_config)
                directory=registry.output('t1','adqa',root)
                path=directory/'run_config.json';good=json.loads(path.read_text());bad=copy.deepcopy(good);bad['s2_restore']['schema_version']=494;common.write_json(path,bad)
                with self.assertRaises(ValueError):scoring.read_completed(directory)
                common.write_json(path,good)

    def test_interruption_partial_tail_cross_model_and_five_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            a,changes=pro_fixture(Path(temp),full=False)
            with patch.multiple(registry,**changes):
                with admitted(a,None):_,_,catalog=data.prepare(a)
                with admitted(a,generator(catalog,a.benchmark,[],interrupt=2)):first=benchmark.run(a)
                self.assertEqual(first['rows_completed'],2)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f:f.write(b'{"partial":')
                with admitted(a,generator(catalog,a.benchmark,[])):last=benchmark.run(a)
                self.assertEqual(last['status'],'PASS',last);self.assertEqual(last['rows_reused'],2)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))),1)
                raw=(a.output_dir/'raw_generations.jsonl').read_bytes();config=(a.output_dir/'run_config.json').read_bytes()
                for key in list(registry.MODELS)[1:]:
                    b=copy.copy(a);b.model=key;b.checkpoint=registry.checkpoint(key)
                    with admitted(b,generator(catalog,b.benchmark,[])):rejected=benchmark.run(b)
                    self.assertEqual(rejected['failed_phase'],'claim_output')
                    self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes());self.assertEqual(config,(a.output_dir/'run_config.json').read_bytes())
                for binding in arguments.BINDINGS:
                    b=copy.copy(a);setattr(b,'expected_'+binding+'_sha256','wrong')
                    with admitted(b,None):bad=benchmark.run(b)
                    self.assertEqual(bad['status'],'FAILED');self.assertIn('changed since CPU',bad['error'])


class Entries(unittest.TestCase):
    def test_sixteen_immutable_routes_resources_roundtrip_and_single_targets(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),16);self.assertEqual(len({j.checkpoint for j in jobs}),4);self.assertEqual(len({j.output_dir for j in jobs}),16)
        self.assertEqual([registry.MODELS[k]['schema'] for k in registry.MODELS],[491,492,493,494])
        for j in jobs:
            command=submit.command(j,'fixture');back=arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual((back.model,back.benchmark,back.checkpoint,back.output_dir),(j.model,j.benchmark,j.checkpoint,j.output_dir))
            self.assertEqual(command[command.index('-g')+1],'1');self.assertEqual(command[command.index('-p')+1],'pdgpu-3090')
        for model in registry.MODELS:self.assertEqual(len(submit.planned(submit.parse_args([model,'--check-args']))),4)
        for task in registry.ROWS:self.assertEqual(len(submit.planned(submit.parse_args([task,'--check-args']))),4)
        for key in registry.TARGETS:self.assertEqual(len(submit.planned(submit.parse_args([key,'--check-args']))),1)
        for target in ('all','t1','mmau'):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args([target,'--checkpoint','ambiguous.ckpt'])

    def test_four_cpu_models_four_catalogs_released_before_sixteen_vc_failure_isolation(self):
        for scenario in ('pass','cpu_only','first_model_fail','all_fail','pro_fail','vc_fail','prompt_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                refs,loads,prepared,calls=[],[],[],[]
                class Model:pass
                def load(j):
                    loads.append(j.model)
                    if scenario=='all_fail' or scenario=='first_model_fail' and j.model=='t1':raise ValueError('fixture model failed')
                    obj=Model();obj.key=j.model;refs.append(weakref.ref(obj));return obj,dict(model=dict(checkpoint_sha256=j.model))
                def prepare(j):
                    prepared.append(j.benchmark)
                    if scenario=='pro_fail' and j.benchmark==registry.BENCHMARK:raise ValueError('fixture pro dataset failed')
                    assets={'task':j.benchmark};return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[]
                def audit(obj,j,catalog):return dict(native_prompt_sha256='mismatch' if scenario=='prompt_mismatch' and obj.key=='t2' else 'tokens')
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in refs));calls.append(cmd)
                    return types.SimpleNamespace(returncode=int(scenario=='vc_fail' and len(calls)==1),stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',new=lambda j:{'task':j.benchmark}),patch.object(runtime,'audit_inputs',new=audit), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'submission.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(loads,list(registry.MODELS))
                self.assertEqual(len(calls),{'pass':16,'cpu_only':0,'first_model_fail':12,'all_fail':0,'pro_fail':12,'vc_fail':16,'prompt_mismatch':12}[scenario])
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                if scenario!='all_fail':self.assertEqual(len(prepared),4)

    def test_stdlib_only_preview_actual_bash_chain_and_gpu_selection(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1]);sys.argv=['submit','all','--check-args']
runpy.run_module('samsone356m_epoch2_permute_seed_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT)],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),16)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            child=subprocess.run([bash,str(common.ROOT/f'run_{NAME}_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),16)
        for variables,want in [({},None),({'NVIDIA_VISIBLE_DEVICES':'GPU-host'},None),({'GPU_DEVICE_ORDINAL':'2'},'2'),({'CUDA_VISIBLE_DEVICES':'GPU-explicit','GPU_DEVICE_ORDINAL':'2'},'GPU-explicit')]:
            with patch.object(os,'environ',dict(variables)):
                runtime.bind_gpu_environment();self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),want)
        for available,count in ((False,0),(True,2)):
            with patch.object(torch.cuda,'is_available',return_value=available),patch.object(torch.cuda,'device_count',return_value=count),self.assertRaises(RuntimeError):runtime.validate_gpu()
