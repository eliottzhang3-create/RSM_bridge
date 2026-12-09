"""Real config JSON round-trips and a sealed mixed-source completed-result pairing."""
import ast
import copy
import json
from pathlib import Path
import types
import unittest
from unittest.mock import patch
import numpy as np
from transformers import AutoConfig,WhisperFeatureExtractor
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis import config,data,reuse,source_compat,storage,analyze
from test_samsone356m_loop_adqa_mmar_analysis import temporary,obj_for,sample,describe
from test_samsone356m_loop_adqa_mmar_pipeline import Engine
import test_samsone356m_loop_adqa_mmar_pipeline as pipeline_tests


def actual_configs():
    return dict(text_config=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True).to_dict(),
        whisper_config=AutoConfig.from_pretrained(common.WHISPER_CONFIG_DIR,local_files_only=True).to_dict(),
        feature_extractor_config=WhisperFeatureExtractor.from_pretrained(common.WHISPER_CONFIG_DIR,local_files_only=True).to_dict())


class ReuseSerialization(unittest.TestCase):
    def test_real_transformers_configs_reproduce_direct_dict_failure_and_json_equivalence(self):
        live=actual_configs();saved=json.loads(json.dumps(live))
        self.assertNotEqual(saved['text_config'],live['text_config'])
        self.assertIn(0,live['text_config']['id2label']);self.assertIn('0',saved['text_config']['id2label'])
        self.assertNotEqual(saved['whisper_config'],live['whisper_config'])
        result=reuse.compare_configs(saved,live)
        self.assertFalse(result['text_config']['raw_equal']);self.assertTrue(result['text_config']['equal_after_serialization'])
        self.assertTrue(result['whisper_config']['equal_after_serialization'])
        self.assertEqual(live,actual_configs())

    def test_real_architecture_frontend_or_unknown_field_differences_still_rejected_with_details(self):
        live=actual_configs();saved=json.loads(json.dumps(live))
        for section,key,value in (('text_config','hidden_size',961),('text_config','num_hidden_layers',31),
                ('text_config','rms_norm_eps',1e-6),('text_config','vocab_size',34110),
                ('whisper_config','d_model',385),('feature_extractor_config','sampling_rate',32000),
                ('text_config','unregistered_extra_field',True)):
            bad=copy.deepcopy(saved);bad[section][key]=value
            with self.assertRaisesRegex(ValueError,section+'.'+key):reuse.compare_configs(bad,live)
        bad=copy.deepcopy(saved);del bad['text_config']['id2label']['0']
        with self.assertRaisesRegex(ValueError,'id2label.0'):reuse.compare_configs(bad,live)
        with self.assertRaisesRegex(ValueError,'duplicate serialized'):reuse.serialized_config({0:'label','0':'different'})
        with self.assertRaises(ValueError):reuse.serialized_config({'bad':float('nan')})

    def test_registered_path_metadata_aliases_only_and_json_tuple_list_equivalence(self):
        a=dict(text_config={'_name_or_path':'/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/tokens',
            'id2label':{0:'label'},'shape':(1,2)})
        b=dict(text_config={'_name_or_path':'/mnt/cloudstorfs/sjtu_home/jinwei.zhang/code/RSLAM/tokens',
            'id2label':{'0':'label'},'shape':[1,2]})
        self.assertTrue(reuse.compare_configs(a,b)['text_config']['equal_after_serialization'])
        b['text_config']['_name_or_path']='/mnt/cloudstorfs/sjtu_home/jinwei.zhang_other/code/RSLAM/tokens'
        with self.assertRaisesRegex(ValueError,'_name_or_path'):reuse.compare_configs(a,b)

    def test_all_three_failed_job_kinds_reuse_real_serialized_configs_without_modifying_sources(self):
        obj=obj_for('full');configs=actual_configs()
        for dataset,model in (('adqa','full'),('mmar','loop'),('mmar','full')):
            row=sample();row.update(dataset=dataset,audio_relative='source.wav',official_record={'id':'fixture','audio_path':'source.wav'})
            descriptions=[{p:describe(obj,row,p) for p in config.PROTOCOLS}]
            with temporary() as temp:
                root=Path(temp);directory=root/'native';directory.mkdir()
                a=types.SimpleNamespace(dataset=dataset,model=model,native_source_dir=directory,audio_root=root)
                audit={'assets':{'metadata_sha256':'fixture-metadata'}}
                current=dict(checkpoint_sha256='same',tokenizer={'fixture':True},**configs)
                binding=dict(benchmark=dataset,model=config.MODELS[model]['key'],metadata_sha256='fixture-metadata',
                    protocol=common.protocol(),**current)
                common.write_json(directory/'run_config.json',binding)
                old_ids=obj.model.text_model.tokenizer.encode('blue',add_special_tokens=False)
                generation=dict(generated_text='blue',generated_token_ids=[obj._original_to_pruned_token_id[j] for j in old_ids]+[0],
                    prompt_token_ids=descriptions[0]['native']['token_ids'],prompt_normalized=descriptions[0]['native']['normalized'],stop_reason='eos_token')
                raw=dict(row_index=0,sample={**row,'audio_path':str(root/'source.wav')},generation=generation)
                raw['record_sha256']=common.sha(raw);storage.append_line(directory/'raw_generations.jsonl',raw)
                before={p.name:p.read_bytes() for p in directory.iterdir()}
                loaded,report=reuse.load(a,current,audit,[row],descriptions)
                self.assertEqual(loaded['fixture']['generated_token_ids'],generation['generated_token_ids'])
                self.assertFalse(report['config_comparison']['text_config']['raw_equal'])
                self.assertEqual(before,{p.name:p.read_bytes() for p in directory.iterdir()})


class LegacySource(unittest.TestCase):
    def test_ast_identity_is_portable_to_python310_field_layout(self):
        node=ast.parse('def probe(x):\n    return x + 1\n').body[0]
        older=copy.deepcopy(node)
        older._fields=tuple(k for k in older._fields if k!='type_params')
        if hasattr(older,'type_params'):del older.type_params
        self.assertEqual(source_compat.portable_ast_sha(node),source_compat.portable_ast_sha(older))
        changed=ast.parse('def probe(x):\n    return x + 2\n').body[0]
        self.assertNotEqual(source_compat.portable_ast_sha(node),source_compat.portable_ast_sha(changed))

    def test_exact_original_source_and_current_repair_are_accepted_with_unchanged_execution(self):
        current=config.source_identity()
        result=source_compat.check({'loop':source_compat.LEGACY_SOURCE,'full':current})
        self.assertEqual(result['unchanged_source_files'],423)
        self.assertTrue(result['runtime_metrics_data_scorers_unchanged']);self.assertTrue(result['statistical_functions_unchanged'])
        self.assertFalse(result['original_extractions_modified'])
        self.assertEqual(source_compat.check({'loop':current,'full':current})['policy'],'exact_current_source')

    def test_unknown_sources_modified_runtime_or_manifest_are_rejected(self):
        current=config.source_identity()
        with self.assertRaisesRegex(ValueError,'unregistered historical'):source_compat.check({'loop':'unknown-source','full':current})
        original=common.file_sha
        for relative,reason in (('runtime.py','unchanged execution'),('legacy_source_v1.json','manifest changed')):
            target=config.PACKAGE/relative
            def wrong(path):return 'changed' if Path(path)==target else original(path)
            with patch.object(config,'source_identity',return_value=current),patch.object(common,'file_sha',side_effect=wrong):
                with self.assertRaisesRegex(ValueError,reason):source_compat.check({'loop':source_compat.LEGACY_SOURCE,'full':current})
        parse=ast.parse
        def modified(*args,**kwargs):
            tree=parse(*args,**kwargs)
            for node in tree.body:
                if isinstance(node,ast.FunctionDef) and node.name=='bootstrap':node.body.append(ast.Pass())
            return tree
        with patch.object(ast,'parse',side_effect=modified):
            with self.assertRaisesRegex(ValueError,'statistical functions changed'):
                source_compat.check({'loop':source_compat.LEGACY_SOURCE,'full':current})

    def test_completed_legacy_adqa_loop_pairs_with_new_full_read_only(self):
        pipeline_tests.Pipeline.setUpClass();instance=pipeline_tests.Pipeline.instance;templates=pipeline_tests.Pipeline.templates
        with temporary() as temp:
            root=Path(temp);helper=pipeline_tests.Pipeline();a=helper.args(root,'adqa','loop')
            catalog,_=data.prepare(a);catalog=catalog[:4];descriptions,_=data.audit_prompts(instance,catalog)
            old_dir=None;before=None
            for model in config.MODELS:
                directory=a.output_root/'adqa'/model
                source=source_compat.LEGACY_SOURCE if model=='loop' else config.source_identity()
                text=actual_configs()['text_config']
                text['_name_or_path']=('/hpc_stor03' if model=='loop' else '/mnt/cloudstorfs')+'/sjtu_home/jinwei.zhang/code/RSLAM/tokens'
                identity=dict(dataset='adqa',protocol=config.protocol(),initial_checkpoint_sha256='same',
                    catalog_sha256=common.sha(catalog),assets={},prompts_sha256=common.sha(descriptions),source_sha256=source,
                    tokenizer={},text_config=text,whisper_config={},feature_extractor_config=None,checkpoint_sha256=model)
                engine=Engine(model,instance,templates[model])
                with storage.output_lock(directory):
                    storage.claim_output(directory,json.loads(json.dumps(identity)));common.write_json(directory/'input_catalog.json',catalog)
                    journal=storage.Journal(directory,catalog)
                    for row,ds in zip(catalog,descriptions):
                        value=engine.capture(data.audio_path(a,row),ds['native']);traces={};arrays={}
                        for p in config.PROTOCOLS:
                            traces[p],state=engine.analyze(value,ds[p],row);arrays.update({p+'_'+k:v for k,v in state.items()})
                        generation=engine.generate(value,ds['native'])
                        journal.append(dict(row_index=row['row_index'],sample=row,generation=generation,
                            native_score={'correct':generation['generated_text']=='blue'},protocols=traces,
                            state_artifact=storage.save_arrays(directory,row['row_index'],arrays)))
                    common.write_json(directory/'experiment_report.json',dict(status='EXTRACTION_PASS',scientific_status='READY'))
                if model=='loop':
                    old_dir=directory;before={p.relative_to(directory).as_posix():p.read_bytes() for p in directory.rglob('*') if p.is_file()}
            with patch.dict(config.ROWS,adqa=4):result=analyze.analyze(a.output_root,'adqa',replicates=20)
            self.assertEqual(result['status'],'ANALYSIS_COMPLETE')
            report=json.loads((a.output_root/'adqa/analysis/analysis_report.json').read_text())
            self.assertEqual(report['source_compatibility']['extraction_sources']['loop'],source_compat.LEGACY_SOURCE)
            self.assertEqual(report['source_compatibility']['policy'],'sealed_native_reuse_serialization_fix_v1')
            self.assertEqual(before,{p.relative_to(old_dir).as_posix():p.read_bytes() for p in old_dir.rglob('*') if p.is_file()})


if __name__=='__main__':unittest.main()
