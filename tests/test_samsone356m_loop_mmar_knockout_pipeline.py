"""Actual995x127 journal/resume/statistics with synthetic logits and GPU admission."""
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from samsone_stage1 import common
from samsone356m_loop_mmar_attention_knockout import config,arguments,inputs,storage,metrics,worker,results,analyze,compare,admission
from test_samsone356m_loop_mmar_knockout import record,obj_for,temporary


class Engine:
    def __init__(self,fail_at=0):self.calls=0;self.prefix_calls=0;self.fail_at=fail_at
    def prefix(self,r):self.prefix_calls+=1;return r
    def controls(self,v,r):return dict(status='PASS',diagnostics={'injected_reference':dict(finite=True,full_top1_equal=False,label_top1_equal=False,max_abs_error=.05,exact=False)})
    def forward(self,v,r,c):
        self.calls+=1
        if self.fail_at and self.calls>self.fail_at:raise RuntimeError('fixture interruption')
        z=np.zeros(64);z[55]=2.;z[57]=1.5;z[58]=0.
        if c['path']!='baseline':z[55]-=.03*len(c['layers'])
        if r['index']%3==0:z[57]+=1
        edges=0 if c['path']=='baseline' else len(r['option_union'])*(50 if c['path']=='audio_to_options' else 1)
        return z,dict(removed_edges_per_head_per_layer=edges,selected_layers=c['layers'],query_heads=15,
            logical_calls=56,gate_after=[25,37,49],final_norm_calls=1,
            masked_calls=[dict(logical=i,physical=config.SCHEDULE[i-1],blocked=True) for i in c['layers']])


class CompletePipeline(unittest.TestCase):
    def test_matching_native_full_export_accepted_and_changed_ids_rejected(self):
        from samsone356m_attention_knockout import config as legacy
        obj=obj_for('loop');records=[record(obj,i) for i in range(2)];engine=Engine()
        values=[metrics.decision(engine.forward(r,r,config.conditions()[0])[0],r) for r in records]
        with temporary() as temp:
            folder=Path(temp);protocol=dict(legacy.protocol(),prompt_instruction=None)
            official=dict(metadata_sha256='fixture',evaluation_sha256='fixture_scorer')
            report=dict(model='full_s2',task='mmar',status='PASS',protocol=protocol,input_audit={'official':official},
                baseline={'accuracy_percent':100*np.mean([v['correct'] for v in values])},experiment_sha256='explicit_native_fixture')
            common.write_json(folder/'analysis_report.json',report)
            common.write_json(folder/'row_map.json',[dict(index=r['index'],id=r['id'],group=r['group'],audio_path=r['audio']['path']) for r in records])
            conditions=['baseline']+[f'{p}_L{i:02d}' for p in config.PATHS for i in range(1,33)]
            with (folder/'paired_probabilities.jsonl').open('w',encoding='utf-8') as f:
                for r,v in zip(records,values):
                    for c in conditions:f.write(json.dumps(dict(index=r['index'],id=r['id'],condition=c,decision=v))+'\n')
            manifest=dict(records=records,audit={'official':official});_,loaded=compare.load_full(folder,manifest)
            self.assertEqual(len(loaded),2);self.assertEqual(len(loaded[0]),65)
            changed=copy.deepcopy(manifest);changed['records'][0]['id']='different'
            with self.assertRaises(ValueError):compare.load_full(folder,changed)

    def test_cpu_comparison_figures_separate_full32_loop56_axes(self):
        obj=obj_for('loop');records=[record(obj,i) for i in range(8)];engine=Engine();cs=config.conditions()
        loop=[[metrics.decision(engine.forward(r,r,c)[0],r) for c in cs] for r in records]
        full=[[copy.deepcopy(v[0]) for _ in range(65)] for v in loop]
        with temporary() as temp:
            root=Path(temp);a=arguments.parse(['mmar','--output-root',str(root/'out'),'--manifest',str(root/'input/manifest.json'),
                '--full-analysis-dir',str(root/'oldFull'),'--bootstrap-repeats','32'])
            binding=dict(conditions=cs);manifest=dict(records=records)
            with patch.object(results,'collect',return_value=(binding,manifest,loop,['fixture'])),\
                 patch.object(compare,'load_full',return_value=({'experiment_sha256':'oldFull'},full)):
                report=compare.compare(a)
            self.assertEqual(report['status'],'PASS');self.assertEqual(len(report['plots']),2)
            for path in report['plots']:self.assertGreater(Path(path).stat().st_size,100)
            self.assertEqual(sum(report['baseline_groups'].values()),8)

    def test_actual_fresh_worker_process_binding_identity_and_resume(self):
        from test_samsone356m_attention_knockout import record as small_record
        with temporary() as temp:
            root=Path(temp);argv=['mmar','--output-root',str(root/'out'),'--manifest',str(root/'input/manifest.json')]
            a=arguments.parse(argv);records=[small_record(i) for i in range(2)]
            body=dict(schema='knockout_inputs_v4',task='mmar',protocol=config.protocol(),sources={},records=records,audit={})
            manifest=dict(body,manifest_sha256=common.sha(body));model=dict(checkpoint_sha256='fixture',initial_checkpoint_sha256='i',state_sha256='s',
                tokenizer={},text_config={'id2label':{0:'A'}},whisper_config={},feature_extractor_config={});environment={'status':'ENVIRONMENT_READY','checks':[]}
            binding=admission.identity(a,manifest,model,environment)
            with storage.output_lock(a.output_dir):storage.claim_output(a.output_dir,binding);common.write_json(a.output_dir/'input_manifest.json',manifest)
            payload=root/'payload.json';fixture=dict(argv=argv,model=model,environment=environment,fail_at=13);common.write_json(payload,fixture)
            env=dict(os.environ);env.pop('PYTHONPATH',None)
            for fail,expected_calls,rc in ((13,14,1),(0,241,0),(0,0,0)):
                fixture['fail_at']=fail;common.write_json(payload,fixture)
                process=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('samsone356m_loop_mmar_knockout_fixture.py')),str(payload)],
                    env=env,capture_output=True,text=True)
                self.assertEqual(process.returncode,rc,process.stdout+process.stderr)
                self.assertEqual(inputs.read(a.output_dir/'startup_fixture_calls.json')['calls'],expected_calls)
            self.assertEqual(len(results.collect(a.output_dir)[2]),2)

    def test_full995_127_conditions_interrupt_partial_resume_and_cpu_figures(self):
        obj=obj_for('loop');original=record(obj)
        with temporary() as temp:
            root=Path(temp);audio=root/'source.wav';audio.write_bytes(b'fixture not decoded')
            a=arguments.parse(['mmar','--output-root',str(root/'out'),'--manifest',str(root/'input/manifest.json'),'--bootstrap-repeats','32'])
            records=[]
            for i in range(995):
                r=copy.deepcopy(original);r.update(index=i,source_index=i,id=f'fixture{i}',group=('Signal Layer','Perception Layer','Semantic Layer','Cultural Layer')[i%4],audio={'path':str(audio)})
                r['record_sha256']=common.sha({k:v for k,v in r.items() if k!='record_sha256'});records.append(r)
            body=dict(schema='knockout_inputs_v4',task='mmar',protocol=config.protocol(),sources={},records=records,
                audit=dict(included=995,excluded=[dict(id='excluded_fixture')],official=dict(metadata_sha256='fixture',evaluation_sha256='scorer')))
            manifest=dict(body,manifest_sha256=common.sha(body))
            model=dict(checkpoint_sha256='fixture_checkpoint',initial_checkpoint_sha256='fixture_initial',state_sha256='fixture_values',tokenizer={},
                text_config={'id2label':{0:'A'}},whisper_config={},feature_extractor_config={});binding=admission.identity(a,manifest,model,{'checks':[]})
            with storage.output_lock(a.output_dir):
                storage.claim_output(a.output_dir,binding);common.write_json(a.output_dir/'input_manifest.json',manifest)
            folder=a.output_dir/'ranks/rank00';folder.mkdir(parents=True)
            first=Engine(fail_at=13)
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(RuntimeError):worker.run_samples(a,0,first,manifest,binding,folder)
            self.assertEqual(first.calls,14)
            with (folder/'samples.jsonl').open('ab') as f:f.write(b'{"partial":')
            second=Engine()
            # First13 + small journal test use actual durable append. For the
            # 126365-condition fixture keep unbuffered handles open, avoiding
            # hundreds of thousands of antivirus-scanned open/close operations.
            streams={}
            def fast_append(path,value):
                if path not in streams:streams[path]=path.open('ab',buffering=0)
                streams[path].write((json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8'))
            try:
                with patch('os.fsync'),patch.object(storage,'append_line',side_effect=fast_append),contextlib.redirect_stdout(io.StringIO()):
                    report=worker.run_samples(a,0,second,manifest,binding,folder)
            finally:
                for stream in streams.values():stream.close()
            self.assertEqual(report['rows'],126365);self.assertEqual(report['reused'],13);self.assertEqual(second.calls,126352)
            self.assertEqual(second.prefix_calls,995);self.assertTrue(list(folder.glob('*.partial-*.bin')))
            third=Engine()
            with patch('os.fsync'),contextlib.redirect_stdout(io.StringIO()):done=worker.run_samples(a,0,third,manifest,binding,folder)
            self.assertEqual(done['new_forwards'],0);self.assertEqual(third.prefix_calls,0)
            report.update(status='PASS',rank=0,state_unchanged=True,experiment_sha256=common.sha(binding),gpu_uuid='EXPLICIT_CPU_GPU_FIXTURE')
            common.write_json(folder/'worker_report.json',report)
            summary=analyze.analyze(a)
            self.assertEqual(summary['status'],'PASS');self.assertEqual(summary['scientific_status'],'REVIEW_REQUIRED')
            self.assertEqual(len(summary['conditions']),126);self.assertEqual(len(summary['plots']['files']),8)
            for f in summary['plots']['files']:self.assertGreater(Path(f).stat().st_size,100)
            self.assertEqual(summary['baseline']['rows'],995)
            s=next(c for c in summary['conditions'] if c['kind']=='window' and c['center']==25)
            self.assertEqual(s['crossed_gate_boundaries'],[25]);self.assertIn('accuracy_ci_low',s)
            self.assertTrue((a.output_dir/'analysis_b32_seed1234/window_ranges.csv').exists())
            binding2,_,values,uuids=results.collect(a.output_dir);self.assertEqual(binding2,binding);self.assertEqual(len(values),995)
            self.assertEqual(uuids,['EXPLICIT_CPU_GPU_FIXTURE'])
            corrupt=copy.deepcopy(binding);corrupt['conditions'][1]['layers']=[1]
            common.write_json(a.output_dir/'run_config.json',corrupt)
            with self.assertRaises(ValueError):results.collect(a.output_dir)

    def test_small_journal_checksum_order_and_mask_audit_refused(self):
        obj=obj_for('loop');r=record(obj);cs=config.conditions();engine=Engine()
        with temporary() as temp:
            folder=Path(temp);j=storage.Journal(folder,[r],cs,0)
            z,audit=engine.forward(r,r,cs[0]);j.append(r,cs[0],metrics.decision(z,r),audit)
            z,audit=engine.forward(r,r,cs[1]);bad=copy.deepcopy(audit);bad['masked_calls'][0]['logical']=26
            with self.assertRaises(ValueError):j.append(r,cs[1],metrics.decision(z,r),bad)
            with self.assertRaises(ValueError):j.append(r,cs[2],metrics.decision(z,r),audit)
            row=json.loads(j.path.read_text());row['decision']['gold_probability']+=.01
            j.path.write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):storage.Journal(folder,[r],cs,0)

    def test_paired_accuracy_bootstrap_preserves_changes_and_group_counts(self):
        obj=obj_for('loop');records=[record(obj,i) for i in range(6)];conditions=config.conditions();engine=Engine()
        values=[[metrics.decision(engine.forward(r,r,c)[0],r) for c in conditions] for r in records]
        summary,_=results.statistics(records,values,conditions,100)
        for c in summary['conditions']:self.assertAlmostEqual(c['accuracy_change_pp'],100*(c['wrong_to_correct']-c['correct_to_wrong'])/6)
        x=np.arange(995,dtype=float);b=metrics.bootstrap(np.column_stack((x,x+1,np.zeros(995))),10000)
        self.assertEqual((b['low'][2],b['high'][2]),(0.,0.));self.assertAlmostEqual(b['low'][1]-b['low'][0],1.)

    def test_prior_full_instruction_prompt_rejected_for_native_comparison(self):
        full=Path('C:/Xlance/assets/InnerAnalysis/Samsone356M/analysis_b10000_seed1234')
        old=json.loads((full/'analysis_report.json').read_text(encoding='utf-8'));mapping=json.loads((full/'row_map.json').read_text(encoding='utf-8'))
        from samsone_stage1.dataset import helpers
        source=helpers()[1].load_mmar_records(Path('C:/Xlance/assets/MMAR/MMAR-meta.json'));kept,_=inputs.gold.audit_rows(source);records=[]
        for i,(_,r,gold) in enumerate(kept):
            records.append(dict(index=i,id=str(r['id']),group=r['category'],gold_index=gold,audio={'path':mapping[i]['audio_path']},
                candidate_token_ids=[55+j if c.strip() else None for j,c in enumerate(r['choices'])]))
        manifest=dict(records=records,audit={'official':old['input_audit']['official']})
        self.assertEqual(len(records),995)
        with self.assertRaisesRegex(ValueError,'extra answer-letter instruction'):
            compare.load_full(full,manifest)


if __name__=='__main__':unittest.main()
