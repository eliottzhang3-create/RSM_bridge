"""Six exact small-model restores and full 24-task generation fixtures; remote assets not loaded."""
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
from samsone356m_stage2_six_variants_eval import registry,arguments,runtime,data,legacy_data,pro_data,pro_scoring,storage,benchmark,scoring,score,submit,preflight,summarize
import test_samsone356m_eval as native_tests
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT=Path(__file__).resolve().parents[1]
NAME='samsone356m_stage2_six_variants_eval'


def instance(key,backend='sdpa',include_projection=True):
    obj=native_tests.instance(backend)
    lm=obj.model.text_model.model
    lm.config.max_position_embeddings=8192;lm.config.use_cache=False;lm.generation_config.use_cache=False
    spec=registry.MODELS[key]
    if spec['kind']=='mesh':
        core=importlib.import_module(spec['package']+'.recurrent').install(lm)
        with torch.no_grad():
            for r in core.routers.values():r.weight.normal_(0,.02);r.bias.add_(.125)
        if spec['output_projection'] and include_projection:
            importlib.import_module(spec['package']+'.recurrent').install_output_projection(core)
            with torch.no_grad():core.final_read_output.weight.normal_(0,.04)
    obj._stage2_six_variants_eval_model=key
    obj.model.eval().requires_grad_(False)
    return obj


def payload(key,initial=None):
    spec=registry.MODELS[key]
    obj=instance(key,include_projection=False);contract,model=runtime.training_modules(key)
    cp=importlib.import_module(registry.MODELS[key]['package']+'.checkpoint')
    opt_module=importlib.import_module(registry.MODELS[key]['package']+'.optimization')
    wrapped=model.TrainingModel(obj.model).eval();g=contract.geometry(272824)
    if spec['output_projection']:
        with torch.no_grad():obj.model.text_model.model.model.final_read_output.weight.normal_(0,.04)
    opt=opt_module.build_optimizer(wrapped,g)
    projected,mask=obj.model.projector(torch.randn(1,3,384),torch.ones(1,3))
    lm=obj.model.text_model.model
    lm(inputs_embeds=projected,attention_mask=mask,use_cache=False).logits.square().mean().backward();opt.step()
    opt_module.set_lrs(opt,registry.STEP,g)
    for state in opt.state.values():state['step'].fill_(registry.STEP)
    c=dict(recipe=copy.deepcopy(contract.RECIPE),geometry=g,context_limit=8192,
        initialization=initial or dict(bytes=123,sha256=registry.PUBLISHED_SHA256),
        code='explicit_tiny_final4264_metadata_fixture',dataset_seal='training_S2_recorded_only')
    if spec['initialization_kind']==registry.STAGE1:
        c['base_initialization']=c['initialization']
        c['initialization']=dict(bytes=456,sha256=common.sha('explicit_synthetic_stage1_source_identity'))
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
                with patch.object(runtime.native,'construct',side_effect=original),patch.object(torch.optim,'AdamW',side_effect=AssertionError('eval created optimizer')):
                    obj,audit=runtime.construct(a)
                restored=audit['s2_restore']
                self.assertEqual(restored['schema_version'],spec['schema']);self.assertEqual(restored['stage'],spec['stage'])
                self.assertEqual(restored['named_groups'],len(runtime.training_modules(key)[0].PEAKS))
                self.assertEqual(restored['initialization_kind'],spec['initialization_kind'])
                self.assertFalse(restored['optimizer_restored']);self.assertFalse(restored['stage1_checkpoint_loaded'])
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
        for kind in ('initialization','base','geometry','recipe','scheduler'):
            bad=copy.deepcopy(saved)
            if kind=='initialization':bad['contract']['initialization']['sha256']=registry.PUBLISHED_SHA256 if registry.MODELS[key]['initialization_kind']==registry.STAGE1 else 'c'*64
            elif kind=='base':bad['contract']['base_initialization']=dict(bad['contract']['initialization'])
            elif kind=='geometry':bad['contract']['geometry']['rows']=100
            elif kind=='recipe':bad['contract']['recipe']['peak_lr_by_role']['lm_decay']=1e-9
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


class NonloopChoiceRestore(RestoreChecks,unittest.TestCase):key='nonloop_choice_ce01'
class MeshChoiceRestore(RestoreChecks,unittest.TestCase):key='mesh_choice_ce01'
class FinalReadRestore(RestoreChecks,unittest.TestCase):key='mesh_final_read_output'
class L10L24Restore(RestoreChecks,unittest.TestCase):key='mesh_l10_24'
class L10L28Restore(RestoreChecks,unittest.TestCase):key='mesh_l10_28'
class L14L24Restore(RestoreChecks,unittest.TestCase):key='mesh_l14_24'


class Architecture(unittest.TestCase):
    def test_exact_decoder_and_bounds_reject_same_inventory_cross_range(self):
        keys=['mesh_choice_ce01','mesh_l10_24','mesh_l10_28','mesh_l14_24']
        inventories=[]
        for source in keys:
            obj=instance(source);lm=obj.model.text_model.model
            inventories.append({n:tuple(v.shape) for n,v in obj.model.state_dict().items()})
            for target in keys:
                if source!=target:
                    with self.assertRaises(ValueError):runtime.audit_architecture(lm,target)
        self.assertTrue(all(v==inventories[0] for v in inventories))
        spec=registry.MODELS['mesh_l10_24'];wrong=dict(spec,core=(13,28))
        with patch.dict(registry.MODELS,{'mesh_l10_24':wrong}),self.assertRaises(ValueError):
            runtime.audit_architecture(instance('mesh_l10_24').model.text_model.model,'mesh_l10_24')

    def test_choice_training_objective_does_not_restrict_generation_to_letters(self):
        for key in ('nonloop_choice_ce01','mesh_choice_ce01'):
            obj=instance(key);lm=obj.model.text_model.model
            with torch.no_grad():
                for parameter in obj.model.parameters():parameter.zero_()
                lm.model.norm.weight.fill_(1);lm.get_input_embeddings().weight[17].fill_(1)
            loss=importlib.import_module(registry.MODELS[key]['package']+'.loss')
            with patch.object(loss,'objective',side_effect=AssertionError('training loss in inference')),torch.inference_mode():
                tokens=runtime.greedy_full_prefix(obj,torch.ones(1,7,16),torch.ones(1,7,dtype=torch.long),3)
            self.assertEqual(tokens,[17,17,17])

    def test_learned_U_nonzero_effect_and_final_router_order(self):
        obj=instance('mesh_final_read_output');lm=obj.model.text_model.model;core=lm.model
        x=torch.randn(1,9,16);mask=torch.ones(1,9,dtype=torch.long);order=[]
        handles=[core.routers['write_1'].register_forward_pre_hook(lambda *_:order.append('write_1')),
            core.routers['read_final'].register_forward_pre_hook(lambda *_:order.append('read_final')),
            core.final_read_output.register_forward_pre_hook(lambda *_:order.append('U'))]
        try:
            with torch.inference_mode():actual=lm(inputs_embeds=x,attention_mask=mask,use_cache=False).logits[:,-1]
        finally:
            for handle in handles:handle.remove()
        self.assertEqual(order,['write_1','read_final','U'])
        with torch.inference_mode():
            expected=runtime.reference_logits(obj,x,mask)
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
            learned=core.final_read_output.weight.clone();core.final_read_output.weight.zero_()
            omitted=runtime.reference_logits(obj,x,mask);core.final_read_output.weight.copy_(learned)
        self.assertGreater(float((actual-omitted).abs().max()),1e-6)
        core.final_read_output=torch.nn.Linear(16,5,bias=True)
        with self.assertRaises(ValueError):runtime.audit_architecture(lm,'mesh_final_read_output')

    def test_stage1_and_published_provenance_are_distinct_without_loading_stage1(self):
        base=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)
        stage1=dict(bytes=456,sha256=common.sha('stage1_only_recorded'))
        self.assertEqual(registry.source_fields('mesh_final_read_output',stage1,base)['initialization_kind'],registry.STAGE1)
        for key in registry.MODELS:
            if key=='mesh_final_read_output':
                for init,b in ((base,base),(stage1,None),(stage1,stage1)):
                    with self.assertRaises(ValueError):registry.source_fields(key,init,b)
            else:
                with self.assertRaises(ValueError):registry.source_fields(key,stage1,base)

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
        obj=instance('nonloop_choice_ce01');tokenizer=AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True)
        tokenizer.pad_token=tokenizer.eos_token;obj.model.text_model.tokenizer=tokenizer
        mapping=json.loads((common.PACKAGE/'prune_map.json').read_text());obj._original_to_pruned_token_id={int(v):int(k) for k,v in mapping.items()}
        prompt='sound '*1000+'a) red b) blue';catalog=[dict(id='bpe',row_index=0,prompt=prompt,audio_paths=['a','b','c'])]
        a=arguments.parse(['--model','nonloop_choice_ce01','--benchmark',registry.BENCHMARK])
        with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
            value=runtime.audit_inputs(obj,a,catalog);self.assertGreater(value['prompt_width_min'],500)
            obj.model.text_model.model.config.max_position_embeddings=value['prompt_width_min']+99
            with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,catalog)


def pro_fixture(folder,full=True):
    original,changes=pro_tests.fixture(folder,full)
    changes['ROWS']={**registry.ROWS,registry.BENCHMARK:changes['ROWS'][registry.BENCHMARK]}
    a=arguments.parse(['--model','nonloop_choice_ce01','--benchmark',registry.BENCHMARK,'--dataset-dir',str(original.dataset_dir),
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
    return arguments.parse(['--model','nonloop_choice_ce01','--benchmark',task,'--output-root',str(root),*extra])


@contextlib.contextmanager
def admitted(a,generator):
    spec=registry.MODELS[a.model]
    audit=dict(original_tests.MODEL,checkpoint_sha256=common.sha(a.model),s2_restore=dict(route=spec['route'],schema_version=spec['schema'],
        stage=spec['stage'],step=4264,cursor=[2,0]))
    initial=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)
    audit['s2_restore'].update(registry.source_fields(a.model,
        initial if spec['initialization_kind']==registry.DIRECT else dict(bytes=456,sha256=common.sha('fixture_stage1')),
        None if spec['initialization_kind']==registry.DIRECT else initial))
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
    def test_all_twentyfour_full57552_raw_results_scores_resume_and_summaries(self):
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
                    # Only one complete model is required for its own four-task summary.
                for key in registry.MODELS:
                    result=summarize.collect(root,key);self.assertEqual(result['complete_tasks_verified'],4)
                combined=summarize.collect(root);self.assertEqual(combined['complete_tasks_verified'],24)
                self.assertTrue(combined['paired_inputs_verified'])
                self.assertFalse(any('minus' in k for k in combined))
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(summarize.main(['all','--output-root',str(root)]),0)
                script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_stage2_six_variants_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
# Parent protocol is intentionally identical; update only the synthetic seal fixture.
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry as parent
parent.EXPECTED_SEAL=registry.EXPECTED_SEAL
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module,argv in [('score',['--source-output-dir',str(registry.output('nonloop_choice_ce01','adqa',root))]),
                    ('score',['--source-output-dir',str(registry.output('mesh_choice_ce01',registry.BENCHMARK,root))]),
                    ('score',['--source-output-dir',str(registry.output('mesh_final_read_output',registry.BENCHMARK,root))]),
                    ('summarize',['all','--output-root',str(root)])]:
                    child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT),registry.EXPECTED_SEAL,NAME+'.'+module,*argv],capture_output=True,text=True,encoding='utf-8')
                    self.assertEqual(child.returncode,0,child.stderr)
                directory=registry.output('nonloop_choice_ce01','adqa',root);path=directory/'evaluation_report.json';good=json.loads(path.read_text())
                for field,value in [('model','mesh_choice_ce01'),('model_run','other'),('rows_completed',2999),('checkpoint_step',2132)]:
                    bad=copy.deepcopy(good);bad[field]=value;common.write_json(path,bad)
                    with self.assertRaises(ValueError):summarize.collect(root,'nonloop_choice_ce01')
                common.write_json(path,good)
                path=directory/'run_config.json';good=json.loads(path.read_text());bad=copy.deepcopy(good);bad['s2_restore']['schema_version']=474;common.write_json(path,bad)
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
    def test_twentyfour_immutable_routes_resources_roundtrip_and_single_targets(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),24);self.assertEqual(len({j.checkpoint for j in jobs}),6);self.assertEqual(len({j.output_dir for j in jobs}),24)
        self.assertEqual([registry.MODELS[k]['schema'] for k in registry.MODELS],[473,474,469,481,482,483])
        for j in jobs:
            command=submit.command(j,'fixture');back=arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual((back.model,back.benchmark,back.checkpoint,back.output_dir),(j.model,j.benchmark,j.checkpoint,j.output_dir))
            self.assertEqual(command[command.index('-g')+1],'1');self.assertEqual(command[command.index('-p')+1],'pdgpu-3090')
        for model in registry.MODELS:self.assertEqual(len(submit.planned(submit.parse_args([model,'--check-args']))),4)
        for task in registry.ROWS:self.assertEqual(len(submit.planned(submit.parse_args([task,'--check-args']))),6)
        for key in registry.TARGETS:self.assertEqual(len(submit.planned(submit.parse_args([key,'--check-args']))),1)
        for target in ('all','nonloop_choice_ce01','mmau'):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args([target,'--checkpoint','ambiguous.ckpt'])

    def test_six_cpu_models_four_catalogs_released_before_twentyfour_vc_failure_isolation(self):
        for scenario in ('pass','cpu_only','first_model_fail','all_fail','pro_fail','vc_fail','prompt_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                refs,loads,prepared,calls=[],[],[],[]
                class Model:pass
                def load(j):
                    loads.append(j.model)
                    if scenario=='all_fail' or scenario=='first_model_fail' and j.model=='nonloop_choice_ce01':raise ValueError('fixture model failed')
                    obj=Model();obj.key=j.model;refs.append(weakref.ref(obj));return obj,dict(model=dict(checkpoint_sha256=j.model))
                def prepare(j):
                    prepared.append(j.benchmark)
                    if scenario=='pro_fail' and j.benchmark==registry.BENCHMARK:raise ValueError('fixture pro dataset failed')
                    assets={'task':j.benchmark};return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[]
                def audit(obj,j,catalog):return dict(native_prompt_sha256='mismatch' if scenario=='prompt_mismatch' and obj.key=='mesh_choice_ce01' else 'tokens')
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in refs));calls.append(cmd)
                    return types.SimpleNamespace(returncode=int(scenario=='vc_fail' and len(calls)==1),stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'assets',new=lambda j:{'task':j.benchmark}),patch.object(runtime,'audit_inputs',new=audit), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'submission.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(loads,list(registry.MODELS))
                self.assertEqual(len(calls),{'pass':24,'cpu_only':0,'first_model_fail':20,'all_fail':0,'pro_fail':18,'vc_fail':24,'prompt_mismatch':20}[scenario])
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                if scenario!='all_fail':self.assertEqual(len(prepared),4)

    def test_stdlib_only_preview_actual_bash_chain_and_gpu_selection(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1]);sys.argv=['submit','all','--check-args']
runpy.run_module('samsone356m_stage2_six_variants_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT)],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),24)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            child=subprocess.run([bash,str(common.ROOT/f'run_{NAME}_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),24)
        for variables,want in [({},None),({'NVIDIA_VISIBLE_DEVICES':'GPU-host'},None),({'GPU_DEVICE_ORDINAL':'2'},'2'),({'CUDA_VISIBLE_DEVICES':'GPU-explicit','GPU_DEVICE_ORDINAL':'2'},'GPU-explicit')]:
            with patch.object(os,'environ',dict(variables)):
                runtime.bind_gpu_environment();self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),want)
        for available,count in ((False,0),(True,2)):
            with patch.object(torch.cuda,'is_available',return_value=available),patch.object(torch.cuda,'device_count',return_value=count),self.assertRaises(RuntimeError):runtime.validate_gpu()
