"""Full995x7 durable orchestration, interrupted arm resume, CPU analysis and scheduler gates."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
from samsone_stage1 import common
from samsone356m_mmar_option_gate import config,arguments,inputs,storage,metrics,worker,admission,results,analyze,submit,evaluate,spans
import test_samsone356m_loop_adqa_mmar_analysis as old
from samsone356m_mmar_option_gate_fixture import logits,audit
ROOT=Path(__file__).resolve().parents[1]


def fixture(folder,n=995):
    data=folder/'dataset';data.mkdir();meta=data/'MMAR-meta.json';meta.write_text('{}\n');(data/'source.wav').write_bytes(b'EXPLICIT_AUDIO_PATH_FIXTURE_NOT_DECODED')
    a=arguments.parse(['mmar','--dataset-dir',str(data),'--audio-root',str(data),'--metadata-json',str(meta),
        '--manifest',str(folder/'manifest/manifest.json'),'--output-dir',str(folder/'out')]);a.output_dir.mkdir()
    groups=list(config.MMAR_GROUPS);rows=[]
    for i in range(n):
        r=dict(id=f'fixture{i:04d}',index=i,row_index=i,source_index=i,group=groups[i%4],gold_index=i%4,gold_slots=[i%4],
            candidate_token_ids=[0,1,2,3],prompt_ids=list(range(8)),readout=59,option_union=[54,55,56,57],
            audio={'path':str(data/'source.wav')},prompt='SYNTHETIC',prompt_normalized='synthetic answer: ')
        r['record_sha256']=common.sha(r);rows.append(r)
    body=dict(schema='mmar_options_gate_inputs_v1',protocol=config.protocol(),sources={str(meta):common.file_sha(meta)},audit={},records=rows,
        tokenizer={},tokenizer_backend_sha256='explicit-fixture',audio_root=str(data))
    manifest=dict(body,manifest_sha256=common.sha(body));inputs.verify(manifest)
    model=dict(checkpoint_sha256='fixture-trained',initial_checkpoint_sha256='fixture-initial',state_sha256='fixture-state',tokenizer={},
        text_config=dict(id2label={0:'zero'}),whisper_config={},feature_extractor_config={});env=dict(status='ENVIRONMENT_READY',checks=[])
    binding=admission.identity(manifest,model,env);storage.claim_output(a.output_dir,binding);common.write_json(a.output_dir/'input_manifest.json',manifest)
    setting=dict(argv=arguments.forwarded(a),model=model,environment=env,rows_override=n);path=folder/'fixture.json';common.write_json(path,setting)
    return a,manifest,binding,setting,path


def run_fixture(path,folder):
    env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'CUDA_VISIBLE_DEVICES':'GPU-single-fixture'};log=folder/'fresh_worker.log'
    with log.open('wb') as out:done=subprocess.run([sys.executable,'-B',str(ROOT/'tests/samsone356m_mmar_option_gate_fixture.py'),str(path)],env=env,stdout=out,stderr=subprocess.STDOUT)
    return done.returncode,log


class Pipeline(unittest.TestCase):
    def test_complete995x7_fresh_worker_partial_resume_zero_completed_calls_and_full_analysis(self):
        with old.temporary() as temp:
            folder=Path(temp);a,manifest,binding,setting,path=fixture(folder)
            setting['fail_after']=13;common.write_json(path,setting)
            rc,log=run_fixture(path,folder);self.assertEqual(rc,1,log.read_text(encoding='utf-8')[-3000:])
            raw=a.output_dir/'worker/conditions.jsonl';self.assertEqual(len(storage.recover(raw)),13)
            with raw.open('ab') as out:out.write(b'{"partial":')
            setting.pop('fail_after');common.write_json(path,setting)
            rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-5000:])
            _,_,rows,report=results.collect(a.output_dir)
            self.assertEqual((report['rows'],report['condition_records'],report['exits']),(995,6965,20895))
            self.assertEqual((report['reused_condition_records'],report['new_condition_records'],report['new_audio_encodes']),(13,6952,994))
            self.assertEqual(report['new_formal_block_calls'],13*994+57*6952)
            self.assertEqual(len(list((a.output_dir/'worker/logits').glob('*/*.npz'))),6965);self.assertTrue(list(raw.parent.glob('conditions.jsonl.partial-*.bin')))
            before=common.file_sha(raw);rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-3000:])
            self.assertEqual(inputs.read(a.output_dir/'fixture_calls.json'),dict(prefix=0,prepare=0,extract=0));self.assertEqual(common.file_sha(raw),before)
            a.bootstrap_repeats=127;summary=analyze.analyze(a)
            self.assertEqual(summary['status'],'PASS');self.assertEqual(summary['condition_records'],6965);self.assertEqual(len(summary['plots']),14)
            out=a.output_dir/'analysis_b127_seed1234';self.assertEqual(sum(1 for _ in (out/'exit_metrics.csv').open(encoding='utf-8')),20896)
            self.assertEqual(sum(1 for _ in (out/'paired_vs_baseline.csv').open(encoding='utf-8')),17911)
            self.assertTrue(summary['identity_diagnostics']['saved_top1_equal'])
            expected=sum((i//4+2+7)%4==i%4 for i in range(995))
            self.assertEqual(summary['conditions']['baseline']['exits']['T3']['correct'],expected)
            f=summary['paired_vs_baseline']['keep_1']['T3'];self.assertGreater(f['wrong_to_correct'],0);self.assertGreater(f['correct_to_wrong'],0)
            self.assertAlmostEqual(summary['intervals']['delta/keep_1/T3/correct']['mean'],(f['wrong_to_correct']-f['correct_to_wrong'])/995)
            for e in ('T1','T2'):self.assertAlmostEqual(summary['intervals'][f'late_interaction/{e}/correct']['mean'],0.)
            preview=ROOT/'.cache/samsone_mmar_option_gate_plot_qa';preview.mkdir(exist_ok=True)
            for name in summary['plots']:shutil.copyfile(out/name,preview/name)
            common.write_json(ROOT/'audit_reports/samsone356m_mmar_option_gate_plot_fixture.json',dict(explicit_fixture=True,folder=str(preview),plots=summary['plots']))
            artifact=a.output_dir/'worker'/rows[0]['artifact']['path'];artifact.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):storage.Journal(a.output_dir/'worker',manifest['records'],common.sha(binding))

    def test_orphan_durable_progress_repair_bad_identity_and_complete_bad_row_rejected(self):
        with old.temporary() as temp:
            folder=Path(temp)
            with patch.object(config,'ROWS',1):
                a,m,b,s,p=fixture(folder,1);r=m['records'][0];c=config.conditions()[0];sub=a.output_dir/'worker';sub.mkdir();z=logits(r,c)
                storage.save_artifact(sub,r,c,common.sha(b),z);j=storage.Journal(sub,[r],common.sha(b))
                j.append(r,c,z,{e:metrics.actual(z[t],r) for t,e in enumerate(config.EXITS)},audit(r,c,True))
                self.assertTrue(j.rows[0]['artifact']['orphan']['exact']);j.progress.write_bytes(b'')
                again=storage.Journal(sub,[r],common.sha(b));self.assertEqual(len(storage.recover(j.progress)),1)
                with self.assertRaises(ValueError):storage.read_artifact(storage.artifact_path(sub,r,c),dict(r,id='bad'),c,common.sha(b))
                with self.assertRaises(ValueError):storage.read_artifact(storage.artifact_path(sub,r,c),r,config.conditions()[1],common.sha(b))
                bad=copy.deepcopy(j.rows[0]);bad['artifact']['path']='../../escape.npz';bad['sha256']=common.sha({k:v for k,v in bad.items() if k!='sha256'})
                with self.assertRaises(ValueError):storage.validate(bad,r,0)
                with j.path.open('ab') as stream:stream.write(b'{bad}\n')
                with self.assertRaises(ValueError):storage.Journal(sub,[r],common.sha(b))

    def test_real_MMAR_metadata_995_native_BPE_and_prior_cohort_no_audio_reads(self):
        from collections import Counter
        from samsone_stage1.dataset import helpers
        from samsone356m_loop_mmar_attention_knockout.gold import audit_rows
        meta=Path('C:/Xlance/assets/MMAR/MMAR-meta.json');rows=helpers()[1].load_mmar_records(meta);kept,ga=audit_rows(rows)
        ref=inputs.read(config.PACKAGE/'reference_cohort.json');self.assertEqual(common.file_sha(meta),ref['metadata_sha256'])
        self.assertEqual([str(r['id']) for _,r,_ in kept],ref['ids']);self.assertEqual([r['category'] for _,r,_ in kept],ref['groups'])
        self.assertEqual([dict(id=str(r['id']),source_index=r['source_index']) for r in ga['excluded']],ref['excluded'])
        obj=old.obj_for('loop');descriptions=[];widths=[]
        for index,r,gold in kept:
            d=spans.build(r['question'],r['choices'],obj.model.text_model.tokenizer,obj._original_to_pruned_token_id,obj._normalise_prompt)
            self.assertEqual(d['prompt_ids'],obj._tokenize(d['prompt_normalized'])['input_ids'][0].tolist())
            self.assertIsNotNone(d['candidate_token_ids'][gold]);self.assertTrue(d['prompt_normalized'].endswith(' answer: '))
            self.assertTrue(all(52<=j<d['readout'] for j in d['option_union']));widths.append(d['readout']+1);descriptions.append(dict(id=str(r['id']),**d))
        common.write_json(ROOT/'audit_reports/samsone356m_mmar_option_gate_real_inputs.json',dict(status='PASS_REAL_MMAR995_METADATA_AND_BPE',
            source_rows=len(rows),rows=len(kept),metadata_sha256=common.file_sha(meta),groups=dict(Counter(r['category'] for _,r,_ in kept)),
            widths=dict(min=min(widths),max=max(widths)),prompts_sha256=common.sha(descriptions),source_sha256=arguments.source_identity(),
            excluded=ga['excluded'],audio_content_read=False,audio_existence='NOT_RUN_LOCAL_AUDIO_IS_TAR',production_checkpoint='NOT_RUN',cuda='NOT_RUN'))


class Entry(unittest.TestCase):
    def test_actual_CPU_analysis_fresh_without_Torch_or_source_audio(self):
        with old.temporary() as temp:
            folder=Path(temp)
            with patch.object(config,'ROWS',4):
                a,m,b,s,p=fixture(folder,4);rc,log=run_fixture(p,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-3000:])
                (folder/'dataset/MMAR-meta.json').unlink();(folder/'dataset/source.wav').unlink()
                code="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('CPU analysis imported ML/audio')
sys.meta_path.insert(0,Block())
from samsone356m_mmar_option_gate import config
config.ROWS=4
sys.argv=['analyze','mmar','--output-dir',sys.argv[1],'--bootstrap-repeats','31']
runpy.run_module('samsone356m_mmar_option_gate.analyze',run_name='__main__')
"""
                done=subprocess.run([sys.executable,'-B','-c',code,str(a.output_dir)],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},capture_output=True,text=True)
                self.assertEqual(done.returncode,0,done.stderr[-5000:]);self.assertEqual(json.loads(done.stdout)['condition_records'],28)

    def test_single3090_resources_preview_binding_and_CPU_failure_zero_submission(self):
        a=arguments.parse(['mmar','--check-args']);cmd=submit.command(a,'fixture')
        self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
        self.assertEqual(arguments.forwarded(arguments.parse(shlex.split(cmd[-1])[3:])),arguments.forwarded(a))
        self.assertNotIn('torch.distributed.run',evaluate.launch(a));self.assertEqual(worker.device_binding(dict(CUDA_VISIBLE_DEVICES='GPU-test')),'GPU-test')
        for env in (dict(CUDA_VISIBLE_DEVICES='0,1'),dict(CUDA_VISIBLE_DEVICES='-1'),dict(CUDA_VISIBLE_DEVICES='0',WORLD_SIZE='4')):
            with self.assertRaises(ValueError):worker.device_binding(env)
        for mode in ('fail','pass','cpu'):
            with old.temporary() as temp:
                report=Path(temp)/'submit.json'
                with patch.object(admission,'check',side_effect=ValueError('CPU failed') if mode=='fail' else None,return_value=(dict(status='READY_FOR_GPU'),dict(records=[{}]*995))),\
                     patch.object(submit.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='explicit-vc-fixture',stderr='')) as vc,contextlib.redirect_stdout(io.StringIO()):
                    rc=submit.main(['mmar','--report',str(report)]+(['--preflight-only'] if mode=='cpu' else []))
                self.assertEqual(vc.call_count,1 if mode=='pass' else 0);self.assertEqual(rc,1 if mode=='fail' else 0)
        with old.temporary() as temp:
            folder=Path(temp);a,m,b,s,p=fixture(folder)
            admission.verify_identity(b,json.loads(json.dumps(b)));bad=copy.deepcopy(b);bad['model']['text_config']['id2label']['0']='different'
            with self.assertRaises(admission.IdentityMismatch):admission.verify_identity(b,bad)

    def test_actual_Bash_entry_preview_no_Torch_and_namespace_source_inventory(self):
        bash=Path('C:/Program Files/Git/bin/bash.exe')
        for f in (config.PACKAGE/'run.sh',common.ROOT/'run_samsone356m_mmar_option_gate_3090.sh'):
            done=subprocess.run([str(bash),'-n',str(f)],capture_output=True,text=True);self.assertEqual(done.returncode,0,done.stderr)
        code="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('preview loaded ML/audio')
sys.meta_path.insert(0,Block())
sys.argv=['submit','mmar','--check-args']
runpy.run_module('samsone356m_mmar_option_gate.submit',run_name='__main__')
"""
        done=subprocess.run([sys.executable,'-B','-c',code],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},capture_output=True,text=True)
        self.assertEqual(done.returncode,0,done.stderr);preview=json.loads(done.stdout);self.assertEqual(len(preview['protocol']['conditions']),7)
        self.assertTrue(arguments.source_inventory());self.assertIn('samsone356m_mmar_option_gate/run.sh',arguments.source_inventory())


if __name__=='__main__':unittest.main()
