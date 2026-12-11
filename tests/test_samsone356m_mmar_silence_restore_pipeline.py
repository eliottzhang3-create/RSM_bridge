"""Complete995 variable-exit transaction/resume, fixed selection, CPU statistics and submission."""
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
from samsone356m_mmar_silence_restore import config,arguments,inputs,storage,metrics,worker,admission,results,analyze,submit,evaluate,spans
import test_samsone356m_loop_adqa_mmar_analysis as old
from samsone356m_mmar_silence_restore_fixture import logits,baseline_audit,restore_audit,frontend
ROOT=Path(__file__).resolve().parents[1]


def fixture(folder,n=995):
    data=folder/'dataset';data.mkdir();meta=data/'MMAR-meta.json';meta.write_text('{}\n');(data/'source.wav').write_bytes(b'EXPLICIT_AUDIO_PATH_FIXTURE_NOT_DECODED')
    a=arguments.parse(['mmar','--dataset-dir',str(data),'--audio-root',str(data),'--metadata-json',str(meta),
        '--manifest',str(folder/'manifest/manifest.json'),'--output-dir',str(folder/'out')]);a.output_dir.mkdir()
    groups=['Signal Layer','Perception Layer','Semantic Layer','Cultural Layer'];rows=[]
    for i in range(n):
        r=dict(id=f'fixture{i:04d}',index=i,row_index=i,source_index=i,group=groups[(i//4)%4],gold_index=0,gold_slots=[0],
            candidate_token_ids=[0,1,2,3],prompt_ids=list(range(8)),readout=59,option_union=[54,55,56,57],
            audio={'path':str(data/'source.wav')},prompt='SYNTHETIC',prompt_normalized='synthetic answer: ')
        r['record_sha256']=common.sha(r);rows.append(r)
    body=dict(schema='mmar_silence_restore_inputs_v1',protocol=config.protocol(),sources={str(meta):common.file_sha(meta)},audit={},records=rows,
        tokenizer={},tokenizer_backend_sha256='explicit-fixture',audio_root=str(data))
    manifest=dict(body,manifest_sha256=common.sha(body));inputs.verify(manifest)
    model=dict(checkpoint_sha256='fixture-trained',initial_checkpoint_sha256='fixture-initial',state_sha256='fixture-state',tokenizer={},
        text_config=dict(id2label={0:'zero'}),whisper_config={},feature_extractor_config={});env=dict(status='ENVIRONMENT_READY',checks=[])
    binding=admission.identity(manifest,model,env);storage.claim_output(a.output_dir,binding);common.write_json(a.output_dir/'input_manifest.json',manifest)
    setting=dict(argv=arguments.forwarded(a),model=model,environment=env,rows_override=n);path=folder/'fixture.json';common.write_json(path,setting)
    return a,manifest,binding,setting,path


def run_fixture(path,folder):
    env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'CUDA_VISIBLE_DEVICES':'GPU-single-fixture'};log=folder/'fresh_worker.log'
    with log.open('wb') as out:done=subprocess.run([sys.executable,'-B',str(ROOT/'tests/samsone356m_mmar_silence_restore_fixture.py'),str(path)],env=env,stdout=out,stderr=subprocess.STDOUT)
    return done.returncode,log


class Pipeline(unittest.TestCase):
    def test_full995_complete_baselines_selected_all_arms_partial_resume_and_analysis(self):
        with old.temporary() as temp:
            folder=Path(temp);a,m,b,setting,path=fixture(folder);setting['fail_after_questions']=13;common.write_json(path,setting)
            rc,log=run_fixture(path,folder);self.assertEqual(rc,1,log.read_text(encoding='utf-8')[-4000:])
            raw=a.output_dir/'worker/questions.jsonl';self.assertEqual(len(storage.recover(raw)),13)
            with raw.open('ab') as stream:stream.write(b'{"partial":')
            setting.pop('fail_after_questions');common.write_json(path,setting)
            rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-5000:])
            _,_,rows,report=results.collect(a.output_dir);selected=sum(i%4 in (0,2) for i in range(995))
            self.assertEqual((report['rows'],report['selected'],report['exits']),(995,selected,5970+7*selected))
            self.assertEqual(report['new_questions'],982);self.assertEqual(report['new_audio_encodes'],1964)
            self.assertEqual(report['new_formal_block_calls'],140*982+121*sum(i%4 in (0,2) for i in range(13,995)))
            self.assertEqual(len(list((a.output_dir/'worker/logits').glob('*.npz'))),995);self.assertTrue(list(raw.parent.glob('questions.jsonl.partial-*.bin')))
            selection=inputs.read(raw.parent/'selection.json');self.assertEqual([r['row_index'] for r in selection['records']],[i for i in range(995) if i%4 in (0,2)])
            before=common.file_sha(raw);rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-3000:])
            self.assertEqual(inputs.read(a.output_dir/'fixture_calls.json'),dict(pair=0,clean=0,restore=0));self.assertEqual(before,common.file_sha(raw))
            a.bootstrap_repeats=127;s=analyze.analyze(a);self.assertEqual(s['status'],'PASS');self.assertEqual(len(s['plots']),14)
            self.assertGreater(s['screening']['nonpositive_selected_gold_probability_gap'],0)
            r2=s['recovery']['R2'];self.assertNotEqual(r2['T2']['genuine_repair_denominator'],selected)
            self.assertGreater(s['transitions']['R2_T2_to_T3']['correct_to_wrong'],0);self.assertGreater(s['transitions']['R2_T2_to_T3']['wrong_to_correct'],0)
            selected_ids=[i for i in range(995) if i%4 in (0,2)]
            self.assertAlmostEqual(r2['T3']['fixed_cohort_accuracy'],sum(i%3==1 for i in selected_ids)/selected)
            out=a.output_dir/'analysis_b127_seed1234';self.assertEqual(sum(1 for _ in (out/'exit_metrics.csv').open(encoding='utf-8')),5970+7*selected+1)
            self.assertEqual(sum(1 for _ in (out/'paired_vs_silent.csv').open(encoding='utf-8')),7*selected+1)
            qa=ROOT/'.cache/samsone_mmar_silence_restore_plot_qa';qa.mkdir(exist_ok=True)
            for name in s['plots']:shutil.copyfile(out/name,qa/name)
            common.write_json(ROOT/'audit_reports/samsone356m_mmar_silence_restore_plot_fixture.json',dict(explicit_fixture=True,folder=str(qa),plots=s['plots']))
            bad=a.output_dir/'worker'/rows[0]['artifact']['path'];bad.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):storage.Journal(a.output_dir/'worker',m['records'],common.sha(b))

    def test_orphan_progress_recovery_selection_identity_and_full_bad_row_refusal(self):
        with old.temporary() as temp:
            folder=Path(temp)
            with patch.object(config,'ROWS',1):
                a,m,b,setting,path=fixture(folder,1);r=m['records'][0];sub=a.output_dir/'worker';sub.mkdir()
                arrays=[logits(0,mode,t) for mode in ('normal','silent') for t in (1,2,3)];audits=dict(normal=baseline_audit(True),silent=baseline_audit(True))
                for c in config.conditions():
                    arrays.extend(logits(0,c['id'],int(e[1:])) for e in c['exits']);audits[c['id']]=restore_audit(r,c,True)
                z=np.stack(arrays);exits={name:metrics.actual(z[i],r) for i,name in enumerate(config.names(True))}
                storage.save_artifact(sub,r,True,common.sha(b),z);j=storage.Journal(sub,[r],common.sha(b))
                j.append(r,z,exits,frontend(),audits);self.assertTrue(j.rows[0]['artifact']['orphan']['exact']);j.progress.write_bytes(b'')
                storage.Journal(sub,[r],common.sha(b));self.assertEqual(len(storage.recover(j.progress)),1)
                with self.assertRaises(ValueError):storage.read_artifact(storage.artifact_path(sub,r),r,False,common.sha(b))
                bad=copy.deepcopy(j.rows[0]);bad['eligible']=False;bad['sha256']=common.sha({k:v for k,v in bad.items() if k!='sha256'})
                with self.assertRaises(ValueError):storage.validate(bad,r,0,0)
                bad=copy.deepcopy(j.rows[0]);bad['audits']['R2']['entry']['positions']=[0,*range(1,50)];bad['sha256']=common.sha({k:v for k,v in bad.items() if k!='sha256'})
                with self.assertRaises(ValueError):storage.validate(bad,r,0,0)
                with j.path.open('ab') as stream:stream.write(b'{bad}\n')
                with self.assertRaises(ValueError):storage.Journal(sub,[r],common.sha(b))

    def test_no_selected_retains995_screening_evidence_and_no_fake_recovery(self):
        with old.temporary() as temp:
            folder=Path(temp)
            with patch.object(config,'ROWS',8):
                a,m,b,setting,path=fixture(folder,8);setting['no_eligible']=True;common.write_json(path,setting)
                rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-4000:])
                a.bootstrap_repeats=31;s=analyze.analyze(a)
                self.assertEqual((s['selected'],s['selection_status'],s['scientific_status']),(0,'NO_ELIGIBLE_QUESTIONS','NO_ELIGIBLE_QUESTIONS'))
                self.assertEqual(len(s['plots']),2);self.assertIsNone(s['recovery']['R1']['T1']['genuine_repair_rate'])

    def test_real_MMAR_same995_metadata_full_native_BPE_no_audio_reads(self):
        from collections import Counter
        from samsone_stage1.dataset import helpers
        from samsone356m_loop_mmar_attention_knockout.gold import audit_rows
        meta=Path('C:/Xlance/assets/MMAR/MMAR-meta.json');rows=helpers()[1].load_mmar_records(meta);kept,audit=audit_rows(rows)
        ref=inputs.read(config.PACKAGE/'reference_cohort.json');self.assertEqual(common.file_sha(meta),ref['metadata_sha256'])
        self.assertEqual([str(r['id']) for _,r,_ in kept],ref['ids']);self.assertEqual([r['category'] for _,r,_ in kept],ref['groups'])
        self.assertEqual([dict(id=str(r['id']),source_index=r['source_index']) for r in audit['excluded']],ref['excluded'])
        obj=old.obj_for('loop');bodies=[];widths=[]
        for _,r,gold in kept:
            d=spans.build(r['question'],r['choices'],obj.model.text_model.tokenizer,obj._original_to_pruned_token_id,obj._normalise_prompt)
            self.assertEqual(d['prompt_ids'],obj._tokenize(d['prompt_normalized'])['input_ids'][0].tolist());self.assertIsNotNone(d['candidate_token_ids'][gold])
            self.assertTrue(d['prompt_normalized'].endswith(' answer: '));widths.append(d['readout']+1);bodies.append(dict(id=str(r['id']),**d))
        common.write_json(ROOT/'audit_reports/samsone356m_mmar_silence_restore_real_inputs.json',dict(status='PASS_REAL_MMAR995_METADATA_AND_BPE',
            source_rows=len(rows),rows=len(kept),metadata_sha256=common.file_sha(meta),groups=dict(Counter(r['category'] for _,r,_ in kept)),
            widths=dict(min=min(widths),max=max(widths)),prompts_sha256=common.sha(bodies),source_sha256=arguments.source_identity(),
            audio_content_read=False,audio_existence='NOT_RUN_LOCAL_AUDIO_IS_TAR',production_checkpoint='NOT_RUN',cuda='NOT_RUN'))


class Entry(unittest.TestCase):
    def test_actual_CPU_analysis_fresh_process_without_ML_audio_or_source_files(self):
        with old.temporary() as temp:
            folder=Path(temp)
            with patch.object(config,'ROWS',8):
                a,m,b,setting,path=fixture(folder,8);rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-4000:])
                (folder/'dataset/MMAR-meta.json').unlink();(folder/'dataset/source.wav').unlink()
                code="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('CPU analysis imported ML/audio')
sys.meta_path.insert(0,Block())
from samsone356m_mmar_silence_restore import config
config.ROWS=8
sys.argv=['analyze','mmar','--output-dir',sys.argv[1],'--bootstrap-repeats','31']
runpy.run_module('samsone356m_mmar_silence_restore.analyze',run_name='__main__')
"""
                p=subprocess.run([sys.executable,'-B','-c',code,str(a.output_dir)],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stderr[-5000:]);self.assertEqual(json.loads(p.stdout)['selected'],4)

    def test_single3090_resources_preview_binding_CPU_admission_failure_zero_vc(self):
        a=arguments.parse(['mmar','--check-args']);cmd=submit.command(a,'fixture')
        self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
        self.assertEqual(arguments.forwarded(arguments.parse(shlex.split(cmd[-1])[3:])),arguments.forwarded(a));self.assertNotIn('torch.distributed.run',evaluate.launch(a))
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
            a,m,b,setting,path=fixture(Path(temp));admission.verify_identity(b,json.loads(json.dumps(b)))
            bad=copy.deepcopy(b);bad['model']['text_config']['id2label']['0']='changed'
            with self.assertRaises(admission.IdentityMismatch):admission.verify_identity(b,bad)

    def test_Bash_syntax_and_preview_without_Torch(self):
        bash='C:/Program Files/Git/bin/bash.exe'
        for f in (config.PACKAGE/'run.sh',common.ROOT/'run_samsone356m_mmar_silence_restore_3090.sh'):
            p=subprocess.run([bash,'-n',str(f)],capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stderr)
        code="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('preview imported ML/audio')
sys.meta_path.insert(0,Block())
sys.argv=['submit','mmar','--check-args']
runpy.run_module('samsone356m_mmar_silence_restore.submit',run_name='__main__')
"""
        p=subprocess.run([sys.executable,'-B','-c',code],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);self.assertEqual(len(json.loads(p.stdout)['protocol']['conditions']),4)


if __name__=='__main__':unittest.main()
