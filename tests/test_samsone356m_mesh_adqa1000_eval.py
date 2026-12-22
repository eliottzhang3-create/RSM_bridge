"""One exact small-model restore and full four-task generation fixtures; remote assets not loaded."""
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
from samsone356m_mesh_adqa1000_eval import registry,arguments,runtime,data,legacy_data,pro_data,pro_scoring,storage,benchmark,scoring,score,submit,preflight,summarize,adqa_partition
import test_samsone356m_eval as native_tests
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT=Path(__file__).resolve().parents[1]
NAME='samsone356m_mesh_adqa1000_eval'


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
    obj._mesh_adqa1000_eval_model=key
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
        code='explicit_tiny_final4264_metadata_fixture',dataset_seal='a'*64)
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
        for kind in ('initialization','base','geometry','recipe','scheduler','seal','format'):
            bad=copy.deepcopy(saved)
            if kind=='initialization':bad['contract']['initialization']['sha256']='c'*64
            elif kind=='base':bad['contract']['base_initialization']=dict(bad['contract']['initialization'])
            elif kind=='geometry':bad['contract']['geometry']['rows']=100
            elif kind=='recipe':bad['contract']['recipe']['peak_lr_by_role']['lm_decay']=1e-9
            elif kind=='seal':bad['contract']['dataset_seal']='invalid'
            elif kind=='format':bad['contract']['recipe']['training_data_format']='old_s2'
            else:bad['scheduler']['completed_updates']=0
            bad['contract_sha256']=training.digest(bad['contract'])
            with self.assertRaises(ValueError,msg=kind):runtime.checkpoint_contract(bad,key)
        target=instance(key).model;before={n:v.clone() for n,v in target.state_dict().items()}
        for kind in ('missing','extra','shape','dtype','nan','frozen','tie','inventory','digest','extra_U'):
            bad=copy.deepcopy(saved);name='audio_lm.projector.linear1.weight'
            if kind=='missing':bad['state_dict'].pop(name)
            elif kind=='extra':bad['state_dict']['audio_lm.unexpected']=torch.ones(1)
            elif kind=='shape':bad['state_dict'][name]=torch.ones(1)
            elif kind=='dtype':bad['state_dict'][name]=bad['state_dict'][name].bfloat16()
            elif kind=='nan':bad['state_dict'][name][0,0]=float('nan')
            elif kind=='frozen':bad['state_dict']['audio_lm.sep_token'][0]+=1
            elif kind=='tie':bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0,0]+=1
            elif kind=='inventory':bad['optimizer_inventory'][0].pop()
            elif kind=='extra_U':bad['state_dict']['audio_lm.text_model.model.model.final_read_output.weight']=torch.eye(16)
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


class ModelRestore(RestoreChecks,unittest.TestCase):key=registry.KEY


class Architecture(unittest.TestCase):
    def test_old_schema457_and_wrong_core_rejected(self):
        from test_samsone356m_mesh_stage2_from_released_eval import payload as old_payload
        _,old=old_payload('mesh')
        with self.assertRaises(ValueError):runtime.checkpoint_contract(old,registry.KEY)
        spec=registry.MODELS[registry.KEY]
        with patch.dict(registry.MODELS,{registry.KEY:dict(spec,core=(13,24))}),self.assertRaises(ValueError):
            runtime.audit_architecture(instance(registry.KEY).model.text_model.model,registry.KEY)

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
        obj=instance(registry.KEY);tokenizer=AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True)
        tokenizer.pad_token=tokenizer.eos_token;obj.model.text_model.tokenizer=tokenizer
        mapping=json.loads((common.PACKAGE/'prune_map.json').read_text());obj._original_to_pruned_token_id={int(v):int(k) for k,v in mapping.items()}
        prompt='sound '*1000+'a) red b) blue';catalog=[dict(id='bpe',row_index=0,prompt=prompt,audio_paths=['a','b','c'])]
        a=arguments.parse(['--model',registry.KEY,'--benchmark',registry.BENCHMARK])
        with patch.dict(registry.ROWS,{registry.BENCHMARK:1}):
            value=runtime.audit_inputs(obj,a,catalog);self.assertGreater(value['prompt_width_min'],500)
            obj.model.text_model.model.config.max_position_embeddings=value['prompt_width_min']+99
            with self.assertRaises(data.AdmissionError):runtime.audit_inputs(obj,a,catalog)


def pro_fixture(folder,full=True):
    original,changes=pro_tests.fixture(folder,full)
    changes['ROWS']={**registry.ROWS,registry.BENCHMARK:changes['ROWS'][registry.BENCHMARK]}
    a=arguments.parse(['--model',registry.KEY,'--benchmark',registry.BENCHMARK,'--dataset-dir',str(original.dataset_dir),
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
    return arguments.parse(['--model',registry.KEY,'--benchmark',task,'--output-root',str(root),*extra])


def split_fixture(a):
    """Synthetic sealed selection: indices0:1000; no production selection implied."""
    from mizar_s3_data_prepare.io_utils import digest
    from samsone_s2_adqa_upgrade.schema import FORMAT,POLICY,FILES
    root=a.training_data_dir;root.mkdir(parents=True,exist_ok=True)
    records=[json.loads(line) for line in a.metadata_json.read_text().splitlines()]
    files={name:dict(bytes=1,sha256='f'*64) for name in FILES}
    for name,indices in [('adqa_selected.jsonl',range(1000)),('adqa_reference_remaining.jsonl',range(1000,3000))]:
        rows=[dict(source_row_index=i,source_record_sha256=digest(records[i]),metadata=records[i]) for i in indices]
        path=root/name;path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8',newline='\n')
        files[name]=dict(bytes=path.stat().st_size,sha256=common.file_sha(path))
    manifest=dict(status='PASS',format=FORMAT,policy=POLICY,rows=272824,files=files,
        binding=dict(adqa_metadata=dict(path='/production/mount/ADQA/eval.jsonl',bytes=a.metadata_json.stat().st_size,sha256=common.file_sha(a.metadata_json))))
    manifest['seal_sha256']=digest(manifest);common.write_json(root/'manifest.json',manifest)
    return manifest


class Partition(unittest.TestCase):
    def setup_fixture(self,folder):
        a=legacy_fixture(folder/'data','adqa',folder/'out');a.training_data_dir=folder/'training'
        manifest=split_fixture(a)
        with contextlib.redirect_stdout(io.StringIO()):_,audit,catalog=data.prepare(a)
        return a,manifest,audit['adqa_partition'],catalog

    def test_sealed_original_metadata_checkpoint_and_frozen_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            a,manifest,part,catalog=self.setup_fixture(Path(temp))
            self.assertEqual(part['audio_overlap']['shared_encoded_audio'],1)
            restored=dict(training_dataset_format=registry.TRAINING_FORMAT,training_dataset_seal_recorded=manifest['seal_sha256'],geometry=dict(rows=272824))
            adqa_partition.bind_checkpoint(restored,part)
            for k,v in [('training_dataset_format','old'),('training_dataset_seal_recorded','0'*64),('geometry',dict(rows=272823))]:
                with self.assertRaises(ValueError):adqa_partition.bind_checkpoint(dict(restored,**{k:v}),part)
            config=dict(s2_restore=restored,adqa_partition_sha256=part['seal_sha256'],metadata_sha256=common.file_sha(a.metadata_json),**adqa_partition.asset_fields(part))
            a.output_dir.mkdir(parents=True);adqa_partition.install(a.output_dir,part)
            self.assertEqual(adqa_partition.read(a.output_dir,catalog,config),part)
            bad=copy.deepcopy(part);bad['members'][0]['split']=adqa_partition.NONSELECTED
            common.write_json(a.output_dir/adqa_partition.ARTIFACT,bad)
            with self.assertRaises(ValueError):adqa_partition.read(a.output_dir,catalog,config)
            with self.assertRaises(ValueError):adqa_partition.install(a.output_dir,part)
            for key in ('adqa_partition_sha256','metadata_sha256','adqa_selected_sha256'):
                with self.assertRaises(ValueError):adqa_partition.validate(part,catalog,dict(config,**{key:'f'*64}))

    def test_changed_source_split_stamps_duplicates_metadata_and_gaps_rejected(self):
        from mizar_s3_data_prepare.io_utils import digest
        with tempfile.TemporaryDirectory() as temp:
            a,manifest,part,catalog=self.setup_fixture(Path(temp))
            original=a.metadata_json.read_bytes();a.metadata_json.write_bytes(original+b' ')
            with self.assertRaises(ValueError):adqa_partition.prepare(a,catalog)
            a.metadata_json.write_bytes(original)
            path=a.training_data_dir/'adqa_selected.jsonl';raw=path.read_bytes();path.write_bytes(raw+b' ')
            with self.assertRaises(ValueError):adqa_partition.assets(a)
            for kind in ('duplicate','metadata','hash','gap'):
                records=[json.loads(line) for line in raw.splitlines()]
                if kind=='duplicate':records[1]=records[0]
                elif kind=='gap':records[0]['source_row_index']=2999
                elif kind=='metadata':
                    records[0]['metadata']['question_text']='changed';records[0]['source_record_sha256']=digest(records[0]['metadata'])
                else:records[0]['source_record_sha256']='0'*64
                path.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
                changed=copy.deepcopy(manifest);changed['files'][path.name]=dict(bytes=path.stat().st_size,sha256=common.file_sha(path))
                changed['seal_sha256']=digest({k:v for k,v in changed.items() if k!='seal_sha256'})
                common.write_json(a.training_data_dir/'manifest.json',changed)
                with self.assertRaises(ValueError,msg=kind):adqa_partition.prepare(a,catalog)

    def test_original_v3_unequal_split_metrics_and_zero_extra_generations(self):
        with tempfile.TemporaryDirectory() as temp:
            a,manifest,part,catalog=self.setup_fixture(Path(temp))
            rows=[]
            for i,sample in enumerate(catalog):
                # Selected800/1000; nonselected500/2000; full1300/3000.
                correct=i<800 or 1000<=i<1500
                generation=adqa_tests.raw_generation(sample['prompt']);generation['generated_text']='blue' if correct else ''
                row=dict(row_index=i,sample=sample,generation=generation);row['record_sha256']=common.sha(row);rows.append(row)
            metric=scoring.calculate('adqa',catalog,rows,part);groups=metric['adqa_partition']['groups']
            self.assertEqual(groups[adqa_partition.SELECTED]['accuracy_percent'],80)
            self.assertEqual(groups[adqa_partition.NONSELECTED]['accuracy_percent'],25)
            self.assertEqual(groups['full_3000_reference']['correct'],1300)
            self.assertEqual(groups[adqa_partition.NONSELECTED]['empty'],1500)
            self.assertEqual(metric['correct'],1300);self.assertEqual(metric['total'],3000)


@contextlib.contextmanager
def admitted(a,generator):
    spec=registry.MODELS[a.model]
    audit=dict(original_tests.MODEL,checkpoint_sha256=common.sha(a.model),s2_restore=dict(route=spec['route'],schema_version=spec['schema'],
        stage=spec['stage'],step=4264,cursor=[2,0]))
    initial=dict(bytes=123,sha256=registry.PUBLISHED_SHA256)
    seal=json.loads((a.training_data_dir/'manifest.json').read_text())['seal_sha256'] if a.training_data_dir.is_dir() else 'a'*64
    audit['s2_restore'].update(training_dataset_format=registry.TRAINING_FORMAT,training_dataset_seal_recorded=seal,geometry={'rows':272824})
    audit['s2_restore'].update(registry.source_fields(a.model,
        initial,None))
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
    def test_all_four_full9592_raw_results_scores_resume_and_summaries(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);root=folder/'results'
            training=folder/'training'
            setup=legacy_fixture(folder/'adqa'/'data','adqa',root);setup.training_data_dir=training;split_fixture(setup)
            pro,changes=pro_fixture(folder/'pro')
            pro.output_root=root
            with patch.multiple(registry,**changes):
                for task in registry.ROWS:
                    a=copy.copy(pro) if task==registry.BENCHMARK else legacy_fixture(folder/task/'data',task,root)
                    a.output_root=root;a.training_data_dir=training
                    if task=='adqa':split_fixture(a)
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
                combined=summarize.collect(root);self.assertEqual(combined['complete_tasks_verified'],4)
                self.assertEqual(combined['generated_total'],9592)
                primary=next(r for r in combined['results'] if r['benchmark']=='adqa')
                self.assertEqual(primary['total'],2000);self.assertEqual(primary['generated_total'],3000)
                self.assertFalse(any('minus' in k for k in combined))
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(summarize.main(['all','--output-root',str(root)]),0)
                script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_mesh_adqa1000_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
# Parent protocol is intentionally identical; update only the synthetic seal fixture.
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry as parent
parent.EXPECTED_SEAL=registry.EXPECTED_SEAL
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module,argv in [('score',['--source-output-dir',str(registry.output(registry.KEY,'adqa',root))]),
                    ('score',['--source-output-dir',str(registry.output(registry.KEY,registry.BENCHMARK,root))]),
                    ('summarize',['all','--output-root',str(root)])]:
                    child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT),registry.EXPECTED_SEAL,NAME+'.'+module,*argv],capture_output=True,text=True,encoding='utf-8')
                    self.assertEqual(child.returncode,0,child.stderr)
                directory=registry.output(registry.KEY,'adqa',root);path=directory/'evaluation_report.json';good=json.loads(path.read_text())
                for field,value in [('model','other_model'),('model_run','other'),('rows_completed',2999),('checkpoint_step',2132)]:
                    bad=copy.deepcopy(good);bad[field]=value;common.write_json(path,bad)
                    with self.assertRaises(ValueError):summarize.collect(root,registry.KEY)
                common.write_json(path,good)
                path=directory/'run_config.json';good=json.loads(path.read_text());bad=copy.deepcopy(good);bad['s2_restore']['schema_version']=474;common.write_json(path,bad)
                with self.assertRaises(ValueError):scoring.read_completed(directory)
                common.write_json(path,good)
                bad=copy.deepcopy(good);bad['source_sha256']='b'*64;common.write_json(path,bad)
                with self.assertRaises(ValueError):summarize.collect(root,registry.KEY)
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
                path=a.output_dir/'run_config.json';bad=json.loads(config);bad['model']='other_checkpoint'
                common.write_json(path,bad)
                with admitted(a,generator(catalog,a.benchmark,[])):rejected=benchmark.run(a)
                self.assertEqual(rejected['failed_phase'],'claim_output');self.assertEqual(raw,(a.output_dir/'raw_generations.jsonl').read_bytes())
                path.write_bytes(config)
                for binding in arguments.BINDINGS:
                    b=copy.copy(a);setattr(b,'expected_'+binding+'_sha256','wrong')
                    with admitted(b,None):bad=benchmark.run(b)
                    self.assertEqual(bad['status'],'FAILED');self.assertIn('changed since CPU',bad['error'])


class Entries(unittest.TestCase):
    def test_four_immutable_routes_resources_roundtrip_and_single_targets(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),4);self.assertEqual(len({j.checkpoint for j in jobs}),1);self.assertEqual(len({j.output_dir for j in jobs}),4)
        self.assertEqual([registry.MODELS[k]['schema'] for k in registry.MODELS],[484])
        for j in jobs:
            command=submit.command(j,'fixture');back=arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual((back.model,back.benchmark,back.checkpoint,back.output_dir),(j.model,j.benchmark,j.checkpoint,j.output_dir))
            self.assertEqual(command[command.index('-g')+1],'1');self.assertEqual(command[command.index('-p')+1],'pdgpu-3090')
        for model in registry.MODELS:self.assertEqual(len(submit.planned(submit.parse_args([model,'--check-args']))),4)
        for task in registry.ROWS:self.assertEqual(len(submit.planned(submit.parse_args([task,'--check-args']))),1)
        for key in registry.TARGETS:self.assertEqual(len(submit.planned(submit.parse_args([key,'--check-args']))),1)
        for target in ('all',registry.KEY,'mmau'):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.parse_args([target,'--checkpoint','ambiguous.ckpt'])

    def test_one_cpu_model_four_catalogs_released_before_four_vc_failure_isolation(self):
        for scenario in ('pass','cpu_only','first_model_fail','all_fail','pro_fail','vc_fail','adqa_bind_fail'):
            with tempfile.TemporaryDirectory() as temp:
                refs,loads,prepared,calls=[],[],[],[]
                class Model:pass
                def load(j):
                    loads.append(j.model)
                    if scenario=='all_fail' or scenario=='first_model_fail' and j.model==registry.KEY:raise ValueError('fixture model failed')
                    obj=Model();obj.key=j.model;refs.append(weakref.ref(obj));return obj,dict(model=dict(checkpoint_sha256=j.model))
                def prepare(j):
                    prepared.append(j.benchmark)
                    if scenario=='pro_fail' and j.benchmark==registry.BENCHMARK:raise ValueError('fixture pro dataset failed')
                    assets={'task':j.benchmark};return [],dict(catalog_sha256=j.benchmark,assets_sha256=common.sha(assets)),[]
                def audit(obj,j,catalog):return dict(native_prompt_sha256='tokens')
                def bind(j,model,audit):
                    if scenario=='adqa_bind_fail' and j.benchmark=='adqa':raise ValueError('fixture checkpoint split mismatch')
                def vc(cmd,**kw):
                    self.assertTrue(all(ref() is None for ref in refs));calls.append(cmd)
                    return types.SimpleNamespace(returncode=int(scenario=='vc_fail' and len(calls)==1),stdout='fixture',stderr='')
                with patch.object(preflight,'load',side_effect=load),patch.object(data,'prepare',side_effect=prepare), \
                     patch.object(data,'verify_model_binding',new=bind),patch.object(data,'assets',new=lambda j:{'task':j.benchmark}),patch.object(runtime,'audit_inputs',new=audit), \
                     patch.object(submit.subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
                    status=submit.main(['all','--report',str(Path(temp)/'submission.json'),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(loads,list(registry.MODELS))
                self.assertEqual(len(calls),{'pass':4,'cpu_only':0,'first_model_fail':0,'all_fail':0,'pro_fail':3,'vc_fail':4,'adqa_bind_fail':3}[scenario])
                self.assertEqual(status,0 if scenario in ('pass','cpu_only') else 1)
                if scenario not in ('all_fail','first_model_fail'):self.assertEqual(len(prepared),4)

    def test_stdlib_only_preview_actual_bash_chain_and_gpu_selection(self):
        script='''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1]);sys.argv=['submit','all','--check-args']
runpy.run_module('samsone356m_mesh_adqa1000_eval.submit',run_name='__main__')
'''
        child=subprocess.run([sys.executable,'-I','-S','-B','-c',script,str(common.ROOT)],capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),4)
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'MSYS_NO_PATHCONV':'1','PYTHONPATH':os.pathsep.join(sys.path)}
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            child=subprocess.run([bash,str(common.ROOT/f'run_{NAME}_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(child.stdout.splitlines()),4)
        for variables,want in [({},None),({'NVIDIA_VISIBLE_DEVICES':'GPU-host'},None),({'GPU_DEVICE_ORDINAL':'2'},'2'),({'CUDA_VISIBLE_DEVICES':'GPU-explicit','GPU_DEVICE_ORDINAL':'2'},'GPU-explicit')]:
            with patch.object(os,'environ',dict(variables)):
                runtime.bind_gpu_environment();self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),want)
        for available,count in ((False,0),(True,2)):
            with patch.object(torch.cuda,'is_available',return_value=available),patch.object(torch.cuda,'device_count',return_value=count),self.assertRaises(RuntimeError):runtime.validate_gpu()
