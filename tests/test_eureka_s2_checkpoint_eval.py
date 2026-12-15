"""Real native tiny checkpoints/forward; full-count I/O and scheduling fixtures."""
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
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
import torch
from eureka_audio import common
from eureka_s2_checkpoint_eval import arguments,benchmark,data,loading,registry,runtime,scoring,storage,submit
from eureka_hybrid_options_answer_fixture import tiny_bundle as loop_bundle,perturb
from eureka_singlepass_lora_fixture import tiny_bundle as baseline_bundle
from test_eureka_eval import REFERENCE,processor

ROOT=Path(__file__).resolve().parents[1]


class CheckpointEvalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='eureka-six-eval-');self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.wav=self.folder/'clip.wav'
        sf.write(self.wav,np.sin(np.arange(1600)*.02).astype('float32'),16000)

    def instance(self,key,rank=16):
        wrapped,native,audit=(loop_bundle if key=='loop' else baseline_bundle)(rank=rank)
        perturb(wrapped);wrapped.eval()
        return dict(wrapped=wrapped,processor=native.processor,model_dir=REFERENCE,device=torch.device('cpu'),key=key),audit

    def payload(self,key,wrapped,audit):
        training,model,_=loading.modules(key)
        ckpt=importlib.import_module(registry.MODELS[key]['package']+'.checkpoint')
        pre=importlib.import_module(registry.MODELS[key]['package']+'.preflight')
        g=training.geometry(272824)
        c=dict(recipe=training.RECIPE,geometry=g,initialization={k:audit[k] for k in ('small_files','shards','hf_revision')},
            code='explicit_fixture_training_history',dataset_seal='explicit_fixture_S2_seal')
        opt=pre.build_optimizer(wrapped,g)
        return ckpt.payload(wrapped,opt,c,8526,[],model.frozen_digest(wrapped))

    def args(self,key='loop',task='mmar',**overrides):
        a=arguments.resolve(arguments.parser().parse_args([key,task,'--output-root',str(self.folder/'outputs')]))
        for k,v in overrides.items():setattr(a,k,v)
        return a

    def test_strict_both_serialized_checkpoint_restores_without_optimizer_or_training_data(self):
        for key in registry.MODELS:
            inst,audit=self.instance(key);wrapped=inst['wrapped'];saved=self.payload(key,wrapped,audit)
            path=self.folder/f'{key}.ckpt';torch.save(saved,path)
            loaded=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            fresh,_=self.instance(key)
            with patch('torch.optim.AdamW',side_effect=AssertionError('no optimizer allowed')), \
                 patch('samsone_s2_data_prepare.prepare.verify_dataset',side_effect=AssertionError('no S2 reads')):
                result=loading.restore_state(loaded,fresh['wrapped'],key,audit)
            self.assertTrue(result['strict_load']);self.assertFalse(result['optimizer_restored'])
            self.assertFalse(result['rng_restored']);self.assertEqual(result['cursor'],[1,0])
            for n,v in wrapped.state_dict().items():self.assertTrue(torch.equal(v,fresh['wrapped'].state_dict()[n]),n)
            for change in ('schema','step','recipe','adapter','frozen','missing','dtype','nan','tie','inventory','initialization'):
                bad=copy.deepcopy(saved)
                if change=='schema':bad['schema_version']=6 if key=='loop' else 1
                elif change=='step':bad['total_step']=4263
                elif change=='recipe':bad['contract']['recipe']['epochs']=2
                elif change=='adapter':bad['adapter_config']['rank' if key=='baseline' else 'outer_rank']=8
                elif change=='frozen':bad['state_dict']['eureka.backbone.model.norm.weight']+=1
                elif change=='missing':del bad['state_dict'][next(n for n in bad['state_dict'] if 'lora_a' in n)]
                elif change=='dtype':
                    n=next(n for n in bad['state_dict'] if 'lora_a' in n);bad['state_dict'][n]=bad['state_dict'][n].to(torch.bfloat16)
                elif change=='nan':
                    n=next(n for n in bad['state_dict'] if 'lora_a' in n);bad['state_dict'][n].fill_(float('nan'))
                elif change=='tie':bad['state_dict']['eureka.backbone.lm_head.weight']=bad['state_dict']['eureka.backbone.lm_head.weight'].clone()+1
                elif change=='inventory':bad['optimizer_inventory'][0][0]['name']='alien'
                else:bad['contract']['initialization']['hf_revision']='alien'
                with self.assertRaises(ValueError,msg=f'{key}:{change}'):
                    loading.restore_state(bad,fresh['wrapped'],key,audit)

    def test_model_load_boundary_mmap_dtype_and_device_preserve_learned_values(self):
        for key in registry.MODELS:
            inst,audit=self.instance(key);saved=self.payload(key,inst['wrapped'],audit)
            a=self.args(key,checkpoint=self.folder/f'{key}.ckpt');torch.save(saved,a.checkpoint)
            training,model,_=loading.modules(key)
            fresh,_=self.instance(key)
            count=fresh['wrapped'].audit()['new_total']
            spec={**registry.MODELS[key],'added':count}
            native=SimpleNamespace(processor=fresh['processor'])
            with patch.object(loading,'environment',return_value={'fixture':'localCPU'}), \
                 patch.object(model,'build',return_value=(fresh['wrapped'],native,audit)), \
                 patch.dict(registry.MODELS,{key:spec}),patch('torch.load',wraps=torch.load) as read:
                got,report=loading.load(a,'cpu')
            self.assertTrue(read.call_args.kwargs['mmap']);self.assertTrue(read.call_args.kwargs['weights_only'])
            self.assertEqual(report['checkpoint_sha256'],common.file_sha(a.checkpoint))
            self.assertEqual(got['wrapped'].audit()['new_total'],count)

    def test_native_prefix_same_training_audio_once_and_final_only_trajectory(self):
        from samsone356m_s2_training_fixture import training_fixture
        from mizar_s3_data_prepare.io_utils import iter_rows
        for key in registry.MODELS:
            inst,_=self.instance(key,rank=2);wrapped=inst['wrapped']
            training_data=importlib.import_module(registry.MODELS[key]['package']+'.data')
            fixture=training_fixture(self.folder/key,2)
            row=next(iter_rows(fixture.output/'train.json'))
            prompt=row['input'];record=training_data.encode_record(row,inst['processor'])
            expected=runtime.prompt_tokens(inst['processor'],prompt)
            self.assertEqual((expected['before_audio'],expected['after_audio']),(record['before_audio'],record['after_audio']))
            with patch.object(wrapped.eureka.audio_encoder,'forward',wraps=wrapped.eureka.audio_encoder.forward) as enc:
                value=runtime.generate(inst,self.wav,prompt,verify=True,limit=3)
                self.assertEqual(enc.call_count,1)
            storage.validate_generation(value,3)
            self.assertTrue(value['controls']['training_forward_equal'])
            self.assertEqual(value['blocks_per_forward'],42 if key=='loop' else 28)
            self.assertNotIn('Reply only',value['input']['template_text'])
            self.assertFalse(wrapped.eureka.audio_encoder._forward_hooks)
            before=model_snapshot(wrapped)
            other=runtime.generate(inst,self.wav,prompt,limit=3)
            self.assertEqual(value['generated_token_ids'],other['generated_token_ids'])
            self.assertEqual(value['generated_text'],other['generated_text'])
            self.assertEqual(before,model_snapshot(wrapped))

    def test_greedy_repetition_penalty_matches_independent_training_steps(self):
        for key in registry.MODELS:
            inst,_=self.instance(key,rank=2)
            prompt='Which SOUND? a) Car b) Dog c) Bell d) Music'
            got=runtime.generate(inst,self.wav,prompt,limit=3)
            prefix,ids,audio,_=runtime.encode(inst,self.wav,prompt)
            native=inst['wrapped'].eureka;expected=[]
            with torch.inference_mode(),torch.autocast('cpu',dtype=torch.bfloat16):
                for _ in range(3):
                    args=dict(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],dtype=torch.long))
                    if key=='loop':h=native.backbone.model.two_exits(**args,audio_mask=audio)[-1]
                    else:h=native.backbone.model(**args,use_cache=False).last_hidden_state
                    z=native.backbone.lm_head(h[:,-1]).float()
                    # Independent HF repetition-penalty rule, including prompt IDs.
                    indices=ids.unique();v=z[:,indices]
                    z[:,indices]=torch.where(v<0,v*1.05,v/1.05)
                    token=z.argmax(-1);expected.append(int(token))
                    if int(token)==151645:break
                    ids=torch.cat((ids,token[:,None]),1)
                    prefix=torch.cat((prefix,native.backbone.model.embed_tokens(token[:,None])),1)
                    audio=torch.cat((audio,torch.zeros(1,1,dtype=torch.bool)),1)
            self.assertEqual(got['generated_token_ids'],expected)

    def test_generation_EOS_length_context_and_same_shape_reference_failures(self):
        inst,_=self.instance('loop',rank=2)
        logits=torch.zeros(1,common.VOCAB);logits[0,common.EOS]=100
        with patch.object(runtime,'next_logits',return_value=logits):
            out=runtime.generate(inst,self.wav,'What sound? a) Bell b) Dog',limit=3)
        self.assertEqual(out['generated_token_ids'],[common.EOS]);self.assertEqual(out['generated_text'],'')
        inst['wrapped'].eureka.config.max_position_embeddings=5
        with self.assertRaises(ValueError):runtime.generate(inst,self.wav,'Question? a) A b) B',limit=3)

    def fixture(self,key,task):
        if task in ('mmau','mmar'):
            from test_samsone_eval import FullEvaluation
            old,records=FullEvaluation().fixtures(self.folder/(key+'_'+task),task)
            a=self.args(key,task,dataset_dir=old.metadata_json.parent,metadata_json=old.metadata_json,
                audio_root=old.audio_root,evaluation_script=old.evaluation_script,parquet=old.parquet)
            return a,records
        folder=self.folder/(key+'_'+task);folder.mkdir()
        records=[dict(id=f'adqa-{i}',audio_path='../bad',question_text=f'question {i}?',
            multi_choice=['red','blue','green','black'],answer='red') for i in range(3000)]
        for r in records:r['audio_path']='shared.wav'
        (folder/'shared.wav').write_bytes(self.wav.read_bytes())
        path=folder/'eval.jsonl';path.write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
        return self.args(key,task,dataset_dir=folder,metadata_json=path),records

    @contextlib.contextmanager
    def admission(self,a):
        from samsone_stage1.dataset import helpers
        selected=helpers()[0 if a.benchmark=='mmau' else 1]
        name='audit_mmau_v051525' if a.benchmark=='mmau' else 'audit_mmar_artifacts'
        original_run=subprocess.run
        def scorer_subprocess(*args,**kwargs):
            # On Windows patch.dict(os.environ) restores empty values by
            # deleting them, breaking the host's injected Git configuration.
            # Pass the test dependency path only to the child instead.
            kwargs.setdefault('env',dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path)))
            return original_run(*args,**kwargs)
        with contextlib.ExitStack() as stack:
            if a.benchmark!='adqa':stack.enter_context(patch.object(selected,name,return_value={'status':'PASS','fixture':'complete synthetic metadata'}))
            stack.enter_context(patch.object(subprocess,'run',side_effect=scorer_subprocess))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            yield

    def fake(self,key):
        def generate(_instance,path,prompt,verify=False):
            i=int(prompt.split('question ')[1].split('?')[0]);text=('a) red','','red blue','b) blue')[i%4]
            ids=processor_cached().tokenizer.encode(text,add_special_tokens=False)+[common.EOS]
            result=dict(generated_text=text,generated_token_ids=ids,decoded_token_ids=ids,filtered_token_count=0,
                max_new_tokens=512,stop_reason='eos_token',audio_encoder_calls=1,
                input=dict(prompt_token_ids=[151669,151675,151670],token_type_ids=[0,3,0],audio_positions=[1],audio_tokens=1),
                full_prefix_lengths=list(range(3,3+len(ids))),external_cache=False,blocks_per_forward=registry.MODELS[key]['blocks'])
            if verify:result.update(controls=dict(status='PASS',fixture=True),_first_logits=torch.zeros(1,common.VOCAB))
            return result
        return generate

    def test_all_six_full_count_real_readers_scorers_resume_and_CPU_only_completed(self):
        git_env={k:v for k,v in os.environ.items() if k.startswith('GIT_CONFIG_')}
        for key in registry.MODELS:
            for task in registry.ROWS:
                with self.subTest(key=key,task=task):
                    a,records=self.fixture(key,task);calls=[];base=self.fake(key)
                    def interrupted(*args,**kw):
                        if len(calls)==14:raise RuntimeError('stop after 13 durable rows')
                        calls.append(args[2]);return base(*args,**kw)
                    load_report=dict(checkpoint_sha256='explicit_fixture_checkpoint',environment={'fixture':'CPU'})
                    with self.admission(a),patch.object(loading,'load',return_value=(object(),load_report)), \
                         patch.object(runtime,'audit_inputs',return_value=dict(sha256='fixture_native_prompt')), \
                         patch.object(runtime,'generate',side_effect=interrupted):
                        failed=benchmark.execute(a,'cpu')
                    self.assertEqual(failed['status'],'FAILED',failed);self.assertEqual(failed['rows_completed'],13)
                    raw=a.output_dir/'raw_generations.jsonl'
                    with raw.open('ab') as stream:stream.write(b'{partial')
                    calls=[]
                    def finish(*args,**kw):calls.append(args[2]);return base(*args,**kw)
                    with self.admission(a),patch.object(loading,'load',return_value=(object(),load_report)), \
                         patch.object(runtime,'audit_inputs',return_value=dict(sha256='fixture_native_prompt')), \
                         patch.object(runtime,'generate',side_effect=finish):
                        result=benchmark.execute(a,'cpu')
                    self.assertEqual(result['status'],'PASS',result)
                    self.assertEqual(result['rows_completed'],registry.ROWS[task])
                    self.assertEqual(len(calls),registry.ROWS[task]-13)
                    self.assertTrue(list(a.output_dir.glob('*.partial-*')))
                    score=result['scoring'];self.assertEqual(score['first_option']['total'],registry.ROWS[task])
                    self.assertAlmostEqual(score['first_option']['accuracy_percent'],25.)
                    self.assertEqual(score['text_score'].get('reported_rows',score['text_score'].get('total')),registry.ROWS[task])
                    rows=storage.recover(raw)
                    self.assertFalse(any('Reply only' in r['sample']['prompt'] for r in rows))
                    if task=='mmau':self.assertEqual(rows[0]['sample']['id'],records[-1]['id'])
                    if task=='mmar':self.assertIn('b)  c) blue',rows[0]['sample']['prompt'])
                    before=raw.read_bytes()
                    with patch.object(loading,'load',side_effect=AssertionError('completed run cannot load model')), \
                         patch.object(data,'prepare',side_effect=AssertionError('completed run cannot read audio')), \
                         contextlib.redirect_stdout(io.StringIO()):again=benchmark.execute(a,'cpu')
                    self.assertEqual(again['status'],'PASS',again);self.assertTrue(again['cpu_rescore'])
                    self.assertEqual(raw.read_bytes(),before)
                    if key=='baseline' and task=='adqa':
                        # Fresh stdlib-only process, without weights or source
                        # audio paths: explicit CPU rescore must import no ML.
                        code="import sys;sys.path.insert(0,'code/RSmol');from eureka_s2_checkpoint_eval.benchmark import main;r=main(sys.argv[1:]);assert r==0;assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"
                        fresh=subprocess.run([sys.executable,'-B','-c',code,key,task,'--output-dir',str(a.output_dir),'--score-only'],
                            cwd=ROOT,capture_output=True,text=True,timeout=60)
                        self.assertEqual(fresh.returncode,0,fresh.stderr)
                        self.assertEqual(raw.read_bytes(),before)
                    wrong=copy.copy(a);wrong.model='baseline' if key=='loop' else 'loop'
                    self.assertEqual(benchmark.execute(wrong,'cpu')['status'],'FAILED')
        self.assertEqual({k:v for k,v in os.environ.items() if k.startswith('GIT_CONFIG_')},git_env)

    def test_first_letter_and_ADQA_v3_duplicate_empty_unicode_conflict_rules(self):
        samples=[dict(id=str(i),row_index=i,choices=['red','','red','Blue'],answer='red') for i in range(6)]
        rows=[dict(generation=dict(generated_text=t)) for t in ('C) RED','a','b','d) red','','Answer: (a) red')]
        score,details=scoring.first_letters(samples,rows)
        self.assertEqual(score['correct'],3);self.assertEqual(details[0]['gold_letters'],['a','c'])
        self.assertEqual(details[2]['reason'],'empty_slot_prediction')
        from samsone356m_adqa_eval.scoring import parse
        self.assertEqual(parse('d) red',samples[0]['choices'])['status'],'INVALID')
        self.assertEqual(parse('C',['C','D'])['method'],'exact_text')
        self.assertEqual(parse('a) Café',['Café','Dog'])['status'],'RESOLVED')

    def test_unmapped_GT_is_wrong_in_full_denominator_without_guessing_or_filtering(self):
        cases=[('American\nColombian',['American','Colombian']),
            ("Verbal slip, 'terrierst' and 'terrorist' sound similar",
             ["Because verbal slip, 'terrierst' and 'terrorist' sound similar",'Other']),
            ('Octave interval leap',['Octave interval leap simulates bell','Other']),
            ('Culture explanation\nPolitics explanation',['Culture explanation','Politics explanation']),
            ('Clarinet player is at professional performance level',
             ['Clarinet player may be at ARSM diploma or professional level','Other'])]
        catalog=[dict(id=f'bad-{i}',row_index=i,answer=answer,choices=choices)
                 for i,(answer,choices) in enumerate(cases)]
        catalog[0]['id']='BV1NtQuYTELJ_00-00-00_00-00-26'
        catalog += [dict(id='valid-'+str(i),row_index=5+i,answer='red',choices=['red','','red']) for i in range(2)]
        rows=[dict(generation=dict(generated_text=t)) for t in ('a','b','','a','a','a','c')]
        report,details=scoring.first_letters(catalog,rows)
        self.assertEqual((report['total'],report['correct'],report['unmapped_gold']),(7,2,5))
        self.assertAlmostEqual(report['accuracy_percent'],200/7)
        self.assertEqual(report['reason_counts']['unmapped_gold'],5)
        self.assertEqual(report['unmapped_gold_records'][0]['answer'],'American\nColombian')
        self.assertTrue(all(d['gold_letters']==[] and not d['correct'] and d['reason']=='unmapped_gold' for d in details[:5]))
        self.assertEqual(details[5]['gold_letters'],['a','c'])

    def test_both_complete_v1_MMAR_outputs_CPU_rescore_with_unmapped_GT_and_strict_guards(self):
        producer='ce2c9541de12e7f9a375030334759dd797e4569ebe05b78ce113c5f7996bc3b5'
        for key in registry.MODELS:
            with self.subTest(model=key):
                a,original=self.fixture(key,'mmar')
                original[43].update(id='BV1NtQuYTELJ_00-00-00_00-00-26',
                    answer='American\nColombian',choices=['American','Colombian'])
                common.write_json(a.metadata_json,original)
                with self.admission(a):records,audit,catalog=data.prepare(a)
                bound=benchmark.identity(a,dict(checkpoint_sha256='explicit_fixture_checkpoint',environment={'fixture':'CPU'}),
                    audit,dict(sha256='explicit_fixture_native_prompt'))
                bound['bindings']['source']=producer;bound['records_sha256']=common.sha(records)
                a.output_dir.mkdir(parents=True)
                for name,value in (('run_config.json',bound),('input_catalog.json',catalog),('official_records.json',records)):
                    common.write_json(a.output_dir/name,value)
                artifact=a.output_dir/'first_step_logits.pt';torch.save(torch.zeros(1,common.VOCAB),artifact)
                rows=[]
                for sample in catalog:
                    generation=self.fake(key)(None,None,sample['prompt'],verify=not rows)
                    if not rows:
                        generation.pop('_first_logits');generation.update(repeat_parity=True,
                            first_logits=dict(file=artifact.name,sha256=common.file_sha(artifact)))
                    row=dict(row_index=sample['row_index'],sample=sample,generation=generation)
                    row['record_sha256']=common.sha(row);rows.append(row)
                # Bulk fixture publication; the unchanged production journal's
                # per-row fsync/recovery is covered by the existing six runs.
                for name,values in (('raw_generations.jsonl',rows),('progress.jsonl',[storage.Journal.event(r) for r in rows])):
                    (a.output_dir/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values),encoding='utf-8',newline='\n')
                sources={p.name:p.read_bytes() for p in a.output_dir.iterdir()}
                # A known old source cannot resume generation, even when full.
                with self.assertRaises(ValueError):benchmark.saved(a)
                current=copy.deepcopy(bound);current['bindings']['source']=arguments.source_identity()
                common.write_json(a.output_dir/'run_config.json',current)
                self.assertEqual(benchmark.saved(a)[0],current)
                common.write_json(a.output_dir/'run_config.json',bound)
                (a.audio_root/'shared.wav').unlink()
                code="import sys;sys.path.insert(0,'code/RSmol');from eureka_s2_checkpoint_eval.submit import main;r=main(sys.argv[1:]);assert r==0;assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"
                fresh=subprocess.run([sys.executable,'-B','-c',code,key,'mmar','--score-only',
                    '--output-dir',str(a.output_dir),'--metadata-json',str(a.metadata_json),
                    '--evaluation-script',str(a.evaluation_script)],cwd=ROOT,capture_output=True,text=True,timeout=60,
                    env=dict(os.environ,PYTHONPATH=os.pathsep.join(sys.path)))
                self.assertEqual(fresh.returncode,0,fresh.stdout+'\n'+fresh.stderr)
                report=json.loads((a.output_dir/'evaluation_report.json').read_text())
                self.assertEqual((report['status'],report['rows_completed']),('PASS',1000))
                self.assertEqual(report['generation_source_sha256'],producer)
                self.assertEqual(report['scoring_source_sha256'],arguments.source_identity())
                self.assertEqual(report['scoring']['first_option']['unmapped_gold'],1)
                self.assertEqual(report['scoring']['first_option']['total'],1000)
                self.assertEqual(report['scoring']['text_score']['reported_rows'],1000)
                self.assertTrue((a.output_dir/'official_evaluation.txt').is_file())
                exported=json.loads((a.output_dir/'predictions_official.json').read_text())
                self.assertEqual(len(exported),1000)
                output_key=report['scoring']['text_score']['prediction_key']
                self.assertEqual(exported[43][output_key],rows[43]['generation']['generated_text'])
                for name,value in sources.items():self.assertEqual((a.output_dir/name).read_bytes(),value,name)
                a.score_only=True
                def rejected(change,expected):
                    invalid=copy.deepcopy(bound);change(invalid)
                    common.write_json(a.output_dir/'run_config.json',invalid)
                    with patch.object(loading,'load',side_effect=AssertionError('CPU rescore cannot load model')), \
                         patch.object(runtime,'generate',side_effect=AssertionError('CPU rescore cannot regenerate')):
                        failed=benchmark.execute(a,'cpu')
                    self.assertEqual(failed['status'],'FAILED',failed);self.assertIn(expected,failed['error'])
                rejected(lambda b:b['bindings'].update(source='0'*64),'identity differs')
                rejected(lambda b:b['bindings'].update(catalog='0'*64),'identity differs')
                rejected(lambda b:b['protocol'].update(max_new_tokens=100),'identity differs')
                common.write_json(a.output_dir/'run_config.json',bound)
                raw=a.output_dir/'raw_generations.jsonl';progress=a.output_dir/'progress.jsonl'
                artifact.write_bytes(sources[artifact.name]+b'changed')
                failed=benchmark.execute(a,'cpu')
                self.assertEqual(failed['status'],'FAILED',failed);self.assertIn('first-question',failed['error'])
                artifact.write_bytes(sources[artifact.name])
                invalid=copy.deepcopy(rows[-1]);invalid['generation']['generated_text']='changed'
                raw.write_bytes(b''.join(sources[raw.name].splitlines(keepends=True)[:-1])+
                    (json.dumps(invalid,ensure_ascii=False)+'\n').encode('utf-8'))
                failed=benchmark.execute(a,'cpu')
                self.assertEqual(failed['status'],'FAILED',failed);self.assertIn('identity/hash mismatch',failed['error'])
                raw.write_bytes(b''.join(sources[raw.name].splitlines(keepends=True)[:-1]))
                progress.write_bytes(b''.join(sources[progress.name].splitlines(keepends=True)[:-1]))
                with patch.object(loading,'load',side_effect=AssertionError('incomplete score-only cannot load model')), \
                     patch.object(runtime,'generate',side_effect=AssertionError('incomplete score-only cannot generate')):
                    failed=benchmark.execute(a,'cpu')
                self.assertEqual(failed['status'],'FAILED',failed);self.assertIn('incomplete',failed['error'])

    def test_summary_six_result_comparison_and_mismatched_prompt_refusal(self):
        from eureka_s2_checkpoint_eval import summary
        root=self.folder/'summary'
        for key in registry.MODELS:
            for task,count in registry.ROWS.items():
                folder=registry.output(key,task,root)
                config=dict(protocol=arguments.protocol(),bindings=dict(catalog=task,prompt=task+'native',assets=task+'scorer'))
                text=dict(accuracy_percent=50.) if task=='adqa' else dict(total_accuracy_percent=50.)
                report=dict(status='PASS',rows_completed=count,model=key,benchmark=task,empty_answers=0,length_stops=1,
                    scoring=dict(first_option=dict(accuracy_percent=55.,policy=scoring.LETTER_POLICY),text_score=text))
                common.write_json(folder/'run_config.json',config)
                common.write_json(folder/'evaluation_report.json',report)
        with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(summary.main(['--output-root',str(root)]),0)
        self.assertEqual(len(json.loads((root/'comparison_summary.json').read_text())['results']),6)
        self.assertEqual(len((root/'comparison_summary.csv').read_text().splitlines()),7)
        path=registry.output('baseline','mmau',root)/'run_config.json'
        changed=json.loads(path.read_text());changed['bindings']['prompt']='different'
        common.write_json(path,changed)
        with self.assertRaises(ValueError):summary.collect(root)
        changed['bindings']['prompt']='mmaunative';common.write_json(path,changed)
        path=registry.output('baseline','mmau',root)/'evaluation_report.json'
        changed=json.loads(path.read_text());changed['scoring']['first_option']['policy']='older_policy'
        common.write_json(path,changed)
        with self.assertRaises(ValueError):summary.collect(root)

    def test_actual_Bash_wrapper_environment_and_argument_roundtrip(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        shim=self.folder/'bin';shim.mkdir()
        conda=self.folder/'conda/etc/profile.d';conda.mkdir(parents=True)
        (conda/'conda.sh').write_text('conda() { printf "conda:%s\\n" "$*" >> "$MOCK_LOG"; }\n',encoding='utf-8',newline='\n')
        (shim/'python').write_text('#!/usr/bin/env bash\nprintf \'%s\\0\' "$@" > "$MOCK_ARGS"\nprintf "cuda:%s\\n" "$CUDA_VISIBLE_DEVICES" >> "$MOCK_LOG"\n',encoding='utf-8',newline='\n')
        prefix='$(cygpath -u "$MOCK_BIN")' if os.name=='nt' else '$MOCK_BIN'
        helper=self.folder/'helper.sh'
        helper.write_text('#!/usr/bin/env bash\nexport PATH='+prefix+':"$PATH"\nhash -r\nexec bash "$MOCK_ENTRY" "$@"\n',encoding='utf-8',newline='\n')
        argv=self.folder/'args';log=self.folder/'log'
        env={**os.environ,'EUREKA_CONDA_BASE':str(self.folder/'conda'),'MOCK_BIN':str(shim).replace('\\','/'),
            'MOCK_LOG':str(log),'MOCK_ARGS':str(argv),
            'MOCK_ENTRY':str(registry.ROOT/'run_eureka_s2_checkpoint_eval_3090.sh')}
        out=subprocess.run([bash,str(helper),'loop','adqa','--output-root',str(self.folder/'path with spaces'),'--check-args'],
            env=env,capture_output=True,text=True,timeout=30)
        self.assertEqual(out.returncode,0,out.stderr)
        args=argv.read_bytes().decode().split('\0')[:-1]
        self.assertEqual(args[:4],['-B','-u','-m','eureka_s2_checkpoint_eval.submit'])
        self.assertEqual(args[4:6],['loop','adqa']);self.assertEqual(args[7],str(self.folder/'path with spaces'))
        self.assertIn('conda:activate Eureka',log.read_text());self.assertIn('cuda:\n',log.read_text())

    def test_six_job_preview_fresh_process_has_no_ML_and_exact_resources_paths(self):
        code="import sys;sys.path.insert(0,'code/RSmol');from eureka_s2_checkpoint_eval.submit import main;main(['all','all','--check-args']);assert 'torch' not in sys.modules;assert 'transformers' not in sys.modules"
        got=subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,capture_output=True,text=True,check=True)
        jobs=[json.loads(line) for line in got.stdout.splitlines()]
        self.assertEqual(len(jobs),6)
        self.assertEqual(len({j['binding']['output_dir'] for j in jobs}),6)
        for j in jobs:
            args=j['vc_args']
            for opt,value in (('-p','pdgpu-3090'),('-g','1'),('-c','8'),('-m','32G'),('-n','1')):
                self.assertEqual(args[args.index(opt)+1],value)
            binding=j['binding'];expected=str(registry.checkpoint(binding['model']).absolute())
            self.assertEqual(binding['checkpoint'],expected)
            self.assertEqual(j['protocol']['max_new_tokens'],512);self.assertFalse(j['protocol']['use_cache'])
            argv=shlex.split(args[args.index('--cmd')+1])
            parsed=arguments.resolve(arguments.parser().parse_args(argv[3:]))
            self.assertEqual(str(parsed.output_dir),binding['output_dir'])

    def test_all_submission_two_CPU_loads_shared_catalogs_and_failure_isolation(self):
        catalog=[dict(id='x',row_index=0,prompt='What? a) Red b) Blue')]
        prepared=([],dict(catalog_sha256=common.sha(catalog),assets={'fixture':True}),catalog)
        load_report=dict(checkpoint_sha256='fixture',environment={'fixture':'CPU'})
        completed=SimpleNamespace(returncode=0,stdout='fixture vc',stderr='')
        with patch.object(loading,'load',return_value=(object(),load_report)) as loads, \
             patch.object(data,'prepare',return_value=prepared) as readers, \
             patch.object(data,'assets',return_value={'fixture':True}), \
             patch.object(runtime,'audit_inputs',return_value={'sha256':'fixture'}), \
             patch.object(submit.subprocess,'run',return_value=completed) as vc, \
             contextlib.redirect_stdout(io.StringIO()):
            result=submit.main(['all','all','--output-root',str(self.folder/'six jobs')])
        self.assertEqual(result,0);self.assertEqual(loads.call_count,2);self.assertEqual(readers.call_count,3);self.assertEqual(vc.call_count,6)
        with patch.object(loading,'load',side_effect=ValueError('bad checkpoint')), \
             patch.object(submit.subprocess,'run') as vc,contextlib.redirect_stdout(io.StringIO()):
            result=submit.main(['all','all','--output-root',str(self.folder/'failed')])
        self.assertEqual(result,1);vc.assert_not_called()
        def partial_load(a,*_):
            if a.model=='loop':raise ValueError('bad loop')
            return object(),load_report
        with patch.object(loading,'load',side_effect=partial_load),patch.object(data,'prepare',return_value=prepared), \
             patch.object(data,'assets',return_value={'fixture':True}), \
             patch.object(runtime,'audit_inputs',return_value={'sha256':'fixture'}), \
             patch.object(submit.subprocess,'run',return_value=completed) as vc,contextlib.redirect_stdout(io.StringIO()):
            result=submit.main(['all','all','--output-root',str(self.folder/'partial')])
        self.assertEqual(result,1);self.assertEqual(vc.call_count,3)


def model_snapshot(wrapped):
    import hashlib
    return {n:hashlib.sha256(v.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() for n,v in wrapped.state_dict().items()}


_PROCESSOR=None
def processor_cached():
    global _PROCESSOR
    if _PROCESSOR is None:_PROCESSOR=processor()
    return _PROCESSOR
