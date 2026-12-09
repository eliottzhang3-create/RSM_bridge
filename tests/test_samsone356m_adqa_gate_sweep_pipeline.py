"""Complete3000/30000 durable pipeline with explicitly synthetic model/GPU admission."""
import contextlib
import copy
import io
import json
from pathlib import Path
import types
import unittest
from unittest.mock import patch
from samsone_stage1 import common
from samsone356m_adqa_gate_sweep import arguments, config, runtime, storage, worker, analyze
from samsone356m_loop_adqa_mmar_analysis import data
from test_samsone356m_adqa_gate_sweep import sample, fixture_result, temporary


class Pipeline(unittest.TestCase):
    def test_complete3000_resume_per_condition_without_old_outputs_then_cpu_plots(self):
        with temporary() as temp:
            root=Path(temp);a=arguments.resolve(arguments.parser().parse_args(['--output-root',str(root/'out')]))
            catalog=[];descriptions=[]
            for i in range(3000):
                row=dict(sample(),row_index=i,id=f'fixture_{i:04}',audio_relative=f'eval_audios/{i}.wav')
                catalog.append(row);descriptions.append({p:dict(fixture=i,protocol=p) for p in config.PROTOCOLS})
            audit=dict(catalog_sha256=common.sha(catalog),assets_sha256=common.sha({'metadata':'fixture'}),assets={'metadata':'fixture'})
            text={'prompts_sha256':common.sha(descriptions)}
            model=dict(checkpoint_sha256='fixture-checkpoint',initial_checkpoint_sha256='fixture-initial',tokenizer={'fixture':True},
                text_config={'id2label':{0:'A'},'geometry':'explicit-test-fixture'},whisper_config={'fixture':True})
            audio_calls=[];conditions=[];fail={'once':True}
            class Runner:
                instance=object()
                def capture(self,path,description):audio_calls.append(description['fixture']);return description
                def alternate(self,native,description):return description
                def sweep(self,value,description,row,controls=False,completed=None,on_condition=None):
                    for c in config.CONDITIONS:
                        if c in (completed or ()):continue
                        conditions.append((row['row_index'],description['protocol'],c))
                        on_condition(c,fixture_result(row,c,controls=controls))
                        if fail['once'] and len(conditions)==17:
                            fail['once']=False;raise RuntimeError('explicit interruption after 17 durable conditions')
            actual_analysis=analyze.analyze
            def reduced_bootstrap(path):return actual_analysis(path,replicates=100)
            # Full-cohort orchestration tests mock fsync only for speed. A separate
            # small journal test exercises real fsync and partial-tail backup.
            with patch.object(worker.environment,'check',return_value={'status':'ENVIRONMENT_READY','checks':[]}),\
                 patch.object(data,'prepare',return_value=(catalog,audit)),patch.object(data,'audit_prompts',return_value=(descriptions,text)),\
                 patch.object(data,'audio_path',side_effect=lambda a,r:Path(r['audio_relative'])),\
                 patch.object(runtime,'construct',return_value=(Runner(),model)),patch('os.fsync'),\
                 patch.object(analyze,'analyze',side_effect=reduced_bootstrap),contextlib.redirect_stdout(io.StringIO()):
                first=worker.run(a)
                self.assertEqual(first['status'],'FAILED');self.assertEqual(first['conditions_completed'],17)
                self.assertEqual(first['failed_phase'],'sweep')
                result=worker.run(a)
            self.assertEqual(result['status'],'EXTRACTION_PASS',result)
            self.assertEqual(result['conditions_reused'],17);self.assertEqual(result['conditions_completed'],30000)
            self.assertEqual(result['analysis']['status'],'ANALYSIS_COMPLETE',result)
            self.assertEqual(result['analysis']['scientific_status'],'READY_FOR_INTERPRETATION')
            self.assertEqual(len(conditions),30000);self.assertEqual(len(set(conditions)),30000)
            self.assertEqual(len(audio_calls),3001);self.assertEqual(audio_calls[:3],[0,1,1])
            binding,loaded,records=storage.load(a.output_dir)
            self.assertEqual(loaded,catalog);self.assertEqual(len(records),30000)
            owner=json.loads((a.output_dir/'run_config.json').read_text())
            self.assertEqual(owner['text_config']['id2label'],{'0':'A'})
            summary=json.loads((a.output_dir/'analysis/summary.json').read_text())
            for p in config.PROTOCOLS:
                self.assertEqual(summary[p]['n'],3000)
                for c in config.CONDITIONS:
                    self.assertEqual(summary[p]['conditions'][c]['paired_delta_vs_learned']['correct_label']['ci95'],[0.,0.])
            self.assertEqual(len(result['analysis']['figures']),12)
            for name in result['analysis']['figures']:self.assertGreater((a.output_dir/'analysis'/name).stat().st_size,100)
            with (a.output_dir/'analysis/per_question.csv').open(encoding='utf-8-sig') as f:self.assertEqual(sum(1 for _ in f),30001)
            before=(a.output_dir/'conditions.jsonl').read_bytes();saved_calls=len(audio_calls)
            with patch.object(worker.environment,'check',return_value={'status':'ENVIRONMENT_READY','checks':[]}),\
                 patch.object(data,'prepare',return_value=(catalog,audit)),patch.object(data,'audit_prompts',return_value=(descriptions,text)),\
                 patch.object(runtime,'construct',return_value=(Runner(),model)),patch('os.fsync'),\
                 patch.object(analyze,'analyze',return_value={'status':'ANALYSIS_COMPLETE'}),contextlib.redirect_stdout(io.StringIO()):
                third=worker.run(a)
            self.assertEqual(third['conditions_reused'],30000);self.assertEqual(len(audio_calls),saved_calls)
            self.assertEqual(before,(a.output_dir/'conditions.jsonl').read_bytes())
            changed=copy.deepcopy(owner);changed['source_sha256']='different'
            common.write_json(a.output_dir/'run_config.json',changed)
            with self.assertRaises(ValueError):storage.load(a.output_dir)
            common.write_json(a.output_dir/'run_config.json',owner)
            self.assertEqual(binding,owner)

    def test_review_required_on_any_top1_diagnostic_and_corrupt_complete_line_rejected(self):
        r=dict(id='q',protocol='native',condition='learned',result=fixture_result(sample(),'learned'))
        self.assertEqual(storage.diagnostic_disagreements([r]),[])
        r['result']['controls']['training_no_cache']['label_top1_equal']=False
        self.assertEqual(len(storage.diagnostic_disagreements([r])),1)
        with temporary() as temp:
            path=Path(temp)/'complete.jsonl';path.write_bytes(b'{not valid}\n')
            with self.assertRaises(ValueError):storage.recover(path)
            self.assertEqual(path.read_bytes(),b'{not valid}\n')

    def test_default10000_bootstrap_and_zero_baseline_delta(self):
        import numpy as np
        x=np.linspace(-1,1,3000);values=np.column_stack((x,x+1,np.zeros(3000)))
        result=analyze.bootstrap(values)
        self.assertEqual(result[2],dict(n=3000,mean=0.,ci95=[0.,0.]))
        for a,b in zip(result[0]['ci95'],result[1]['ci95']):self.assertAlmostEqual(b-a,1.,places=12)


if __name__=='__main__':unittest.main()
