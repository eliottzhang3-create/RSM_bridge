"""Full3000/1000 real readers/scorers/journals with explicitly synthetic GPU engines."""
import contextlib
import copy
import io
import json
from pathlib import Path
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
from samsone_stage1.dataset import helpers
from samsone356m_loop_adqa_mmar_analysis import arguments,config,data,metrics,runtime,storage,reuse,worker,analyze
from test_samsone356m_loop_adqa_mmar_analysis import temporary,obj_for,sample,describe,value_for,adqa_tests,old_tests


class Engine:
    """Only model/GPU execution is a fixture; all surrounding production code runs."""
    def __init__(self,model,instance,template,fail_after=0):
        self.model,self.instance,self.template=model,instance,copy.deepcopy(template)
        # Numeric region coverage is tested on real models separately. Keep the
        # all-row orchestration fixture compact while retaining actual fsync I/O.
        for name,regions in self.template['anchors'].items():
            self.template['anchors'][name]={k:v for k,v in regions.items() if k in ('all','readout','audio')}
        for t,regions in self.template['updates'].items():
            self.template['updates'][t]={k:v for k,v in regions.items() if k in ('all','readout','audio')}
        self.fail_after=fail_after;self.calls=0;self.metric_cache={}

    def capture(self,path,description):
        self.calls+=1
        if self.fail_after and self.calls>self.fail_after:raise RuntimeError('explicit pipeline fixture interruption')
        if not path.is_file():raise AssertionError('actual per-question path missing')
        self.current=int(description['prompt'].split('question ')[1].split('?')[0])
        return description

    def alternate(self,native,description):return description

    def analyze(self,value,description,row,controls=False):
        result=copy.deepcopy(self.template)
        for name in result['exits']:
            key=(len(row['choices']),tuple(row['gold_slots']),name)
            if key not in self.metric_cache:
                logits=torch.zeros(34111)
                for j,token in enumerate(description['candidate_ids']):logits[token]=j*.4+(int(name[-1])*.2 if name!='Full' else .3)
                self.metric_cache[key]=metrics.readout(logits,row,description['candidate_ids'])[0]
            result['exits'][name]=self.metric_cache[key]
        if controls:result['controls']={'fixture_reference':dict(top1_equal=True,max_abs_logit_difference=0.,exact=True)}
        else:result['controls']={}
        names=('H0','C1','H1','C2','H2','C3','H3') if self.model=='loop' else ('H13','H25','H32')
        return result,{n:np.zeros(16,dtype=np.float32) for n in names}

    def generate(self,value,description):
        text='blue' if (self.current+(self.model=='full'))%4<2 else 'red'
        original=self.instance.model.text_model.tokenizer.encode(text,add_special_tokens=False)
        ids=[self.instance._original_to_pruned_token_id[i] for i in original]+[0]
        return dict(generated_text=text,generated_token_ids=ids,prompt_token_ids=description['token_ids'],
            prompt_normalized=description['normalized'],stop_reason='eos_token')


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.instance=obj_for('full');cls.templates={}
        for model in config.MODELS:
            obj=obj_for(model);runner=runtime.Runtime(obj,model);row=sample();d=describe(obj,row)
            cls.templates[model]=runner.analyze(value_for(obj,d),d,row)[0]

    def args(self,folder,dataset,model):
        root=folder/'dataset'
        if dataset=='adqa':
            adqa_tests.fixture(root)
            extra=['--dataset-dir',str(root)]
        else:
            a,records=old_tests.FullEvaluation().fixtures(root,'mmar')
            records[0]['answer']='unlisted answer'
            a.metadata_json.write_text(json.dumps(records),encoding='utf-8')
            extra=['--dataset-dir',str(root),'--metadata-json',str(a.metadata_json),'--audio-root',str(root),'--evaluation-script',str(a.evaluation_script)]
        return arguments.resolve(arguments.parser().parse_args(['--dataset',dataset,'--model',model,'--output-root',str(folder/'out'),*extra]))

    @contextlib.contextmanager
    def admitted(self,a,fail_after=0,analyze_bootstrap=80):
        engine=Engine(a.model,self.instance,self.templates[a.model],fail_after)
        model=dict(checkpoint_sha256='fixture-'+a.model,initial_checkpoint_sha256='fixture-released',
            tokenizer={'explicit_fixture':True},text_config={'explicit_fixture':True},whisper_config={'explicit_fixture':True})
        original=analyze.analyze
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(worker.environment,'check',return_value={'status':'ENVIRONMENT_READY','checks':[]}))
            stack.enter_context(patch.object(runtime,'construct',return_value=(engine,model)))
            stack.enter_context(patch.object(helpers()[1],'audit_mmar_artifacts',return_value={'status':'PASS','explicit_synthetic_metadata_fixture':True}))
            stack.enter_context(patch.object(analyze,'analyze',side_effect=lambda root,dataset:original(root,dataset,replicates=analyze_bootstrap)))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            yield engine

    def test_complete_two_datasets_two_models_actual_scorers_pairing_figures_and_no_forward_resume(self):
        for dataset in config.ROWS:
            with temporary() as temp:
                folder=Path(temp);loop=self.args(folder,dataset,'loop')
                full=copy.copy(loop);full.model='full';full.checkpoint=config.checkpoint('full').absolute()
                full.output_dir=full.output_root/dataset/'full';full.native_source_dir=None
                for a in (loop,full):
                    with self.admitted(a) as engine:result=worker.run(a)
                    self.assertEqual(result['status'],'EXTRACTION_PASS',result)
                    self.assertNotEqual(result.get('paired_analysis',{}).get('status'),'FAILED',result.get('paired_analysis'))
                    self.assertEqual(engine.calls,config.ROWS[dataset]);self.assertEqual(result['rows_completed'],config.ROWS[dataset])
                report=json.loads((loop.output_root/dataset/'analysis/analysis_report.json').read_text())
                self.assertEqual(report['status'],'ANALYSIS_COMPLETE');self.assertEqual(sum(report['native']['groups'].values()),config.ROWS[dataset])
                self.assertEqual(sum(report['letter_groups'].values()),config.ROWS[dataset]);self.assertIn('by_letter_group',report)
                self.assertEqual(sum(v['n'] for v in report['by_original_fields']['slot_count'].values()),config.ROWS[dataset])
                self.assertEqual(report['gold_available'],3000 if dataset=='adqa' else 999)
                if dataset=='adqa':self.assertEqual(report['native']['groups'],{g:750 for g in analyze.GROUPS})
                self.assertEqual(len(list((loop.output_root/dataset/'analysis').glob('*.png'))),5)
                self.assertEqual(len(list((loop.output_root/dataset/'analysis').glob('*.svg'))),5)
                for a in (loop,full):
                    before=(a.output_dir/'questions.jsonl').read_bytes()
                    with self.admitted(a) as engine:resumed=worker.run(a)
                    self.assertEqual(resumed['status'],'EXTRACTION_PASS',resumed);self.assertEqual(engine.calls,0)
                    self.assertEqual(resumed['rows_reused'],config.ROWS[dataset]);self.assertEqual(before,(a.output_dir/'questions.jsonl').read_bytes())

    def test_small_actual_analysis_and_figures_without_swallowing_errors(self):
        with temporary() as temp:
            a=self.args(Path(temp),'adqa','loop');catalog,_=data.prepare(a);catalog=catalog[:4]
            descriptions,_=data.audit_prompts(self.instance,catalog)
            for model in config.MODELS:
                directory=a.output_root/'adqa'/model
                identity=dict(dataset='adqa',protocol=config.protocol(),initial_checkpoint_sha256='same',
                    catalog_sha256=common.sha(catalog),assets={},prompts_sha256=common.sha(descriptions),source_sha256=config.source_identity(),
                    tokenizer={},text_config={},whisper_config={},feature_extractor_config=None,checkpoint_sha256=model)
                engine=Engine(model,self.instance,self.templates[model])
                engine.template=copy.deepcopy(self.templates[model])
                with storage.output_lock(directory):
                    storage.claim_output(directory,identity);common.write_json(directory/'input_catalog.json',catalog)
                    journal=storage.Journal(directory,catalog)
                    for row,ds in zip(catalog,descriptions):
                        value=engine.capture(data.audio_path(a,row),ds['native']);traces={};arrays={}
                        for p in config.PROTOCOLS:
                            traces[p],state=engine.analyze(value,ds[p],row)
                            arrays.update({p+'_'+k:v for k,v in state.items()})
                        generation=engine.generate(value,ds['native'])
                        journal.append(dict(row_index=row['row_index'],sample=row,generation=generation,
                            native_score={'correct':generation['generated_text']=='blue'},protocols=traces,
                            state_artifact=storage.save_arrays(directory,row['row_index'],arrays)))
                    common.write_json(directory/'experiment_report.json',dict(status='EXTRACTION_PASS',scientific_status='READY'))
            with patch.dict(config.ROWS,adqa=4):result=analyze.analyze(a.output_root,'adqa',replicates=20)
            self.assertEqual(result['status'],'ANALYSIS_COMPLETE')
            import shutil
            preview=common.ROOT.parents[1]/'.cache/samsone_loopdiag_figures';preview.mkdir(exist_ok=True)
            for path in (a.output_root/'adqa/analysis').glob('*.png'):shutil.copyfile(path,preview/path.name)

    def test_partial_tail_state_artifact_resume_and_input_or_source_binding_rejection(self):
        with temporary() as temp:
            a=self.args(Path(temp),'mmar','loop')
            with self.admitted(a,fail_after=13):first=worker.run(a)
            self.assertEqual(first['status'],'FAILED');self.assertEqual(first['rows_completed'],13)
            path=a.output_dir/'questions.jsonl';prefix=path.read_bytes()
            with path.open('ab') as stream:stream.write(b'{"unfinished":')
            with self.admitted(a) as engine:second=worker.run(a)
            self.assertEqual(second['status'],'EXTRACTION_PASS',second);self.assertEqual(engine.calls,987)
            self.assertTrue(path.read_bytes().startswith(prefix));self.assertEqual(len(list(a.output_dir.glob('questions.jsonl.partial-*.bin'))),1)
            catalog=json.loads((a.output_dir/'input_catalog.json').read_text())
            journal=storage.Journal(a.output_dir,catalog);self.assertEqual(len(journal.rows),1000)
            # A damaged saved vector cannot be accepted just because JSON is complete.
            state=a.output_dir/journal.rows[0]['state_artifact']['path'];original=state.read_bytes();state.write_bytes(original+b'changed')
            with self.assertRaisesRegex(ValueError,'artifact'):storage.Journal(a.output_dir,catalog)
            state.write_bytes(original)
            a.expected_source_sha256='wrong-source'
            with self.admitted(a) as engine:bad=worker.run(a)
            self.assertEqual(bad['status'],'FAILED');self.assertEqual(engine.calls,0)
            self.assertEqual(bad['failed_phase'],'strict_model_restore')
            a.expected_source_sha256=None
            # If the prior evaluator finishes later, a fresh-generation owner
            # must not switch reuse identity or regenerate completed questions.
            with self.admitted(a) as engine,patch.object(reuse,'load',side_effect=AssertionError('reuse choice changed on resume')):
                again=worker.run(a)
            self.assertEqual(again['status'],'EXTRACTION_PASS',again);self.assertEqual(engine.calls,0)

    def test_read_only_native_reuse_identity_checks_and_incomplete_fallback(self):
        obj=self.instance;row=sample();row.update(audio_relative='shared.wav',official_record={'id':'fixture','audio_path':'shared.wav'})
        descriptions=[{p:describe(obj,row,p) for p in config.PROTOCOLS}]
        with temporary() as temp:
            root=Path(temp);directory=root/'prior';directory.mkdir()
            a=types.SimpleNamespace(native_source_dir=directory,model='full',dataset='mmar',audio_root=root)
            model=dict(checkpoint_sha256='same',tokenizer={'fixture':True})
            audit={'assets':{'metadata_sha256':'meta'}}
            common.write_json(directory/'run_config.json',dict(checkpoint_sha256='same',benchmark='mmar',model='full',metadata_sha256='meta',
                tokenizer=model['tokenizer'],protocol=common.protocol()))
            original=obj.model.text_model.tokenizer.encode('blue',add_special_tokens=False)
            generation=dict(generated_text='blue',generated_token_ids=[obj._original_to_pruned_token_id[j] for j in original]+[0],
                prompt_token_ids=descriptions[0]['native']['token_ids'],prompt_normalized=descriptions[0]['native']['normalized'],stop_reason='eos_token')
            prior=dict(row_index=0,sample={**row,'audio_path':str(root/'shared.wav')},generation=generation)
            prior['record_sha256']=common.sha(prior);storage.append_line(directory/'raw_generations.jsonl',prior)
            before=(directory/'raw_generations.jsonl').read_bytes()
            values,report=reuse.load(a,model,audit,[row],descriptions)
            self.assertEqual(values['fixture']['generated_text'],'blue');self.assertEqual(report['status'],'REUSED_COMPLETE_VALIDATED_RAW')
            self.assertEqual(before,(directory/'raw_generations.jsonl').read_bytes())
            with self.assertRaisesRegex(ValueError,'identity'):reuse.load(a,{**model,'checkpoint_sha256':'other'},audit,[row],descriptions)
            bad=copy.deepcopy(descriptions);bad[0]['native']['token_ids']=[9]
            with self.assertRaisesRegex(ValueError,'prompt'):reuse.load(a,model,audit,[row],bad)
            with (directory/'raw_generations.jsonl').open('ab') as stream:stream.write(b'partial')
            values,report=reuse.load(a,model,audit,[row],descriptions)
            self.assertFalse(values);self.assertEqual(report['status'],'GENERATE_FRESH')
            self.assertTrue((directory/'raw_generations.jsonl').read_bytes().endswith(b'partial'))


if __name__=='__main__':unittest.main()
