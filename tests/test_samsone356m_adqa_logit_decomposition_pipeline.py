"""Actual durable artifacts, full3000 fresh worker, partial recovery, offline figures and submission gates."""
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
from samsone356m_adqa_logit_decomposition import arguments,config,inputs,storage,metrics,worker,admission,results,analyze,submit,evaluate
import test_samsone356m_loop_adqa_mmar_analysis as old
import test_samsone356m_adqa_eval as adqa
from test_samsone356m_adqa_logit_decomposition import ROOT


def fixture(folder,n=3000):
    data=folder/'dataset';data.mkdir();meta=data/'eval.jsonl';meta.write_text('{}\n');(data/'source.wav').write_bytes(b'SYNTHETIC_NOT_DECODED')
    a=arguments.parse(['adqa','--dataset-dir',str(data),'--manifest',str(folder/'manifest/manifest.json'),'--output-dir',str(folder/'out')]);a.output_dir.mkdir()
    rows=[]
    for i in range(n):
        r=dict(id=f'fixture{i:04d}',row_index=i,gold_slots=[i%4],choices=['red','blue','rain','wind'],answer=['red','blue','rain','wind'][i%4],
            candidate_token_ids=[0,1,2,3],prompt_ids=list(range(8)),readout=59,option_union=[54,55,56,57],
            regions=dict(audio=list(range(1,51)),options=[54,55,56,57],readout=[59]),audio_relative='source.wav',prompt='SYNTHETIC',prompt_normalized='synthetic answer: ')
        r['record_sha256']=common.sha(r);rows.append(r)
    manifest=inputs.manifest(a,rows,dict(assets=dict(metadata_sha256=common.file_sha(meta))));inputs.verify(manifest)
    model=dict(checkpoint_sha256='fixture-trained',initial_checkpoint_sha256='fixture-initial',state_sha256='fixture-state',tokenizer={},
        text_config=dict(id2label={0:'zero'}),whisper_config={},feature_extractor_config={});env=dict(status='ENVIRONMENT_READY',checks=[])
    binding=admission.identity(manifest,model,env);storage.claim_output(a.output_dir,binding);common.write_json(a.output_dir/'input_manifest.json',manifest)
    setting=dict(argv=arguments.forwarded(a),model=model,environment=env);path=folder/'fixture.json';common.write_json(path,setting)
    return a,manifest,binding,setting,path


def run_fixture(path,folder):
    env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'CUDA_VISIBLE_DEVICES':'GPU-single-fixture'}
    log=folder/'fresh_worker.log'
    with log.open('wb') as out:done=subprocess.run([sys.executable,'-B',str(ROOT/'tests/samsone356m_adqa_logit_decomposition_fixture.py'),str(path)],env=env,stdout=out,stderr=subprocess.STDOUT)
    return done.returncode,log


class Pipeline(unittest.TestCase):
    def test_complete3000_actual_artifacts_fresh_worker_resume_and_CPU_reanalysis(self):
        with old.temporary() as temp:
            folder=Path(temp);a,manifest,binding,setting,path=fixture(folder)
            setting['fail_after']=13;common.write_json(path,setting)
            rc,log=run_fixture(path,folder);self.assertEqual(rc,1,log.read_text(encoding='utf-8')[-3000:])
            raw=a.output_dir/'worker/questions.jsonl';self.assertEqual(len(storage.recover(raw)),13)
            with raw.open('ab') as out:out.write(b'{"partial":')
            setting.pop('fail_after');common.write_json(path,setting)
            rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-5000:])
            _,_,rows,report=results.collect(a.output_dir);self.assertEqual(report['exits'],9000);self.assertEqual(report['reused_questions'],13)
            self.assertEqual(report['new_questions'],2987);self.assertEqual(len(list((a.output_dir/'worker/logits').glob('*.npz'))),3000)
            self.assertTrue(list(raw.parent.glob('questions.jsonl.partial-*.bin')))
            before=common.file_sha(raw)
            rc,log=run_fixture(path,folder);self.assertEqual(rc,0,log.read_text(encoding='utf-8')[-3000:])
            self.assertEqual(inputs.read(a.output_dir/'fixture_calls.json'),dict(prefix=0,extract=0));self.assertEqual(before,common.file_sha(raw))
            # Full corpus has real3x34111 FP32 artifacts but synthetic logits/GPU.
            # Default10000 bootstrap is exercised independently; orchestration uses127.
            a.bootstrap_repeats=127;summary=analyze.analyze(a)
            self.assertEqual(summary['status'],'PASS');self.assertEqual(summary['rows'],3000);self.assertEqual(len(summary['plots']),14)
            analysis=a.output_dir/'analysis_b127_seed1234'
            self.assertEqual(len((analysis/'exit_metrics.csv').read_text(encoding='utf-8').splitlines()),9001)
            self.assertEqual(len((analysis/'per_question_transitions.jsonl').read_text(encoding='utf-8').splitlines()),9000)
            for name in summary['plots']:self.assertGreater((analysis/name).stat().st_size,1000)
            preview=ROOT/'.cache/samsone_adqa_logit_plot_qa';preview.mkdir(exist_ok=True)
            for name in summary['plots']:shutil.copyfile(analysis/name,preview/name)
            common.write_json(ROOT/'audit_reports/samsone356m_adqa_logit_decomposition_plot_fixture.json',dict(folder=str(preview),plots=summary['plots'],explicit_fixture=True))
            self.assertLess(summary['identity_diagnostics']['max_shapley_sum_error'],1e-12)
            self.assertEqual(summary['identity_diagnostics']['saved_top1_equal'],True)
            # Read-only analysis source checks need neither remote metadata nor audio.
            (folder/'dataset/eval.jsonl').unlink();(folder/'dataset/source.wav').unlink()
            self.assertEqual(sum(1 for _ in results.iterate(a.output_dir,binding,manifest,rows)),3000)
            # Complete corrupt artifact is never silently recomputed or accepted.
            artifact=a.output_dir/'worker'/rows[0]['artifact']['path'];artifact.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):next(results.iterate(a.output_dir,binding,manifest,rows))

    def test_atomic_orphan_progress_repair_bad_identity_and_no_partial_direction(self):
        with old.temporary() as temp:
            folder=Path(temp)
            with patch.object(config,'ROWS',1):
                a,manifest,binding,setting,path=fixture(folder,1);record=manifest['records'][0];sub=a.output_dir/'worker';sub.mkdir()
                z=np.zeros((3,config.VOCAB),dtype=np.float32);z[:,:4]=[2,1,0,-1]
                # Simulate crash after artifact durability but before raw append.
                storage.save_artifact(sub,record,common.sha(binding),z)
                j=storage.Journal(sub,[record],common.sha(binding))
                audit=dict(shared_blocks=49,coda_blocks=21,total_formal_blocks=70,gates_after=[25,37,49],final_norm_calls=3,head_calls=3,
                    anchors='H1_H2_H3_post_gate',full_sequence_coda=True,controls={'fixture':{}},numeric_control_policy='diagnostic_only_no_thresholds',scientific_status='READY')
                exits={name:metrics.actual(z[i],record) for i,name in enumerate(config.EXITS)}
                j.append(record,z,exits,audit);self.assertTrue(j.rows[0]['artifact']['orphan']['exact'])
                j.progress.write_bytes(b'');again=storage.Journal(sub,[record],common.sha(binding));self.assertEqual(len(storage.recover(j.progress)),1)
                bad=copy.deepcopy(record);bad['id']='changed'
                with self.assertRaises(ValueError):storage.read_artifact(storage.artifact_path(sub,0),bad,common.sha(binding))
                row=copy.deepcopy(j.rows[0]);row['artifact']['path']='../../escape.npz';row['sha256']=common.sha({k:v for k,v in row.items() if k!='sha256'})
                with self.assertRaises(ValueError):storage.validate(row,record,0)
                with j.path.open('ab') as out:out.write(b'{bad}\n')
                with self.assertRaises(ValueError):storage.Journal(sub,[record],common.sha(binding))

    def test_full_metadata_native_tokens_no_audio_hash_and_json_identity(self):
        from samsone356m_adqa_logit_decomposition import runtime
        with old.temporary() as temp:
            folder=Path(temp);data=folder/'dataset';records=adqa.fixture(data)
            records[0].update(multi_choice=['blue',' BLUE ','wind']);records[370].update(multi_choice=['','blue','rain'])
            (data/'eval.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            a=arguments.parse(['adqa','--dataset-dir',str(data),'--output-dir',str(folder/'out'),'--manifest',str(folder/'manifest/m.json')])
            original=common.file_sha
            def sha(path):
                if Path(path).suffix=='.wav':raise AssertionError('no encoded audio hashing')
                return original(path)
            with patch.object(common,'file_sha',side_effect=sha):catalog,audit=inputs.data.prepare(a)
            engine=runtime.Runtime(old.obj_for('loop'));descriptions=inputs.describe(engine.instance,catalog)
            self.assertEqual(len(descriptions),3000);self.assertEqual(descriptions[0]['gold_slots'],[0,1]);self.assertIsNone(descriptions[370]['candidate_token_ids'][0])
            self.assertTrue(all(r['prompt_normalized'].endswith(' answer: ') for r in descriptions))
            self.assertTrue(all('Reply only' not in r['prompt'] for r in descriptions))
            model=dict(checkpoint_sha256='x',initial_checkpoint_sha256='x',state_sha256='x',tokenizer={},text_config={'id2label':{0:'zero'}},whisper_config={},feature_extractor_config={})
            identity=admission.identity(inputs.manifest(a,descriptions,audit),model,dict(checks=[]))
            admission.verify_identity(identity,json.loads(json.dumps(identity)))
            bad=copy.deepcopy(identity);bad['model']['text_config']['id2label']['0']='changed'
            with self.assertRaises(admission.IdentityMismatch):admission.verify_identity(identity,bad)


class Entry(unittest.TestCase):
    def test_actual_CPU_analysis_fresh_process_without_Torch_or_source_audio(self):
        with old.temporary() as temp:
            folder=Path(temp)
            with patch.object(config,'ROWS',3):
                a,manifest,binding,setting,path=fixture(folder,3)
                # The child fixture changes only the explicit test protocol row count.
                code="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('CPU analysis imported ML/audio')
sys.meta_path.insert(0,Block())
from samsone356m_adqa_logit_decomposition import config
config.ROWS=3
sys.argv=['analyze','adqa','--output-dir',sys.argv[1],'--bootstrap-repeats','31']
runpy.run_module('samsone356m_adqa_logit_decomposition.analyze',run_name='__main__')
"""
                sub=a.output_dir/'worker';sub.mkdir();storage.claim_output(sub,dict(experiment_sha256=common.sha(binding),worker=0))
                journal=storage.Journal(sub,manifest['records'],common.sha(binding))
                for r in manifest['records']:
                    z=np.full((3,config.VOCAB),-20.,dtype=np.float32);z[:,:4]=[[2,1,0,-1],[4,2,0,-2],[1,4,0,-2]]
                    audit=dict(shared_blocks=49,coda_blocks=21,total_formal_blocks=70,gates_after=[25,37,49],final_norm_calls=3,head_calls=3,
                        anchors='H1_H2_H3_post_gate',full_sequence_coda=True,controls={'fixture':{}},numeric_control_policy='diagnostic_only_no_thresholds',scientific_status='READY')
                    journal.append(r,z,{name:metrics.actual(z[i],r) for i,name in enumerate(config.EXITS)},audit)
                report=dict(status='PASS',state_unchanged=True,experiment_sha256=common.sha(binding),rows=3,exits=9,gpu_uuid='EXPLICIT_FIXTURE',
                    questions_sha256=common.file_sha(journal.path),progress_sha256=common.file_sha(journal.progress),
                    artifact_inventory_sha256=common.sha([r['artifact'] for r in journal.rows]),scientific_status='READY')
                common.write_json(sub/'worker_report.json',report)
                (folder/'dataset/eval.jsonl').unlink();(folder/'dataset/source.wav').unlink()
                done=subprocess.run([sys.executable,'-B','-c',code,str(a.output_dir)],env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path)},capture_output=True,text=True)
                self.assertEqual(done.returncode,0,done.stderr[-5000:]);self.assertEqual(json.loads(done.stdout)['rows'],3)

    def test_single3090_resources_argument_roundtrip_and_CPU_failure_zero_vc(self):
        a=arguments.parse(['adqa','--check-args']);command=submit.command(a,'fixture')
        self.assertEqual([command[command.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
        self.assertEqual(arguments.forwarded(arguments.parse(shlex.split(command[-1])[3:])),arguments.forwarded(a))
        self.assertNotIn('torch.distributed.run',evaluate.launch(a));self.assertEqual(worker.device_binding(dict(CUDA_VISIBLE_DEVICES='GPU-id')),'GPU-id')
        for env in (dict(CUDA_VISIBLE_DEVICES='0,1'),dict(CUDA_VISIBLE_DEVICES='0',WORLD_SIZE='4')):
            with self.assertRaises(ValueError):worker.device_binding(env)
        for mode in ('fail','pass','cpu'):
            with old.temporary() as temp:
                report=Path(temp)/'submit.json'
                with patch.object(admission,'check',side_effect=ValueError('CPU admission failed') if mode=='fail' else None,
                    return_value=(dict(status='READY_FOR_GPU'),dict(records=[{}]*3000))),\
                    patch.object(submit.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='MOCK',stderr='')) as vc,contextlib.redirect_stdout(io.StringIO()):
                    rc=submit.main(['adqa','--report',str(report),*(['--preflight-only'] if mode=='cpu' else [])])
                self.assertEqual(vc.call_count,int(mode=='pass'));self.assertEqual(rc,int(mode=='fail'))

    def test_fresh_no_ML_preview_and_actual_Bash_single_card_chain(self):
        code="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('preview imported ML/audio')
sys.meta_path.insert(0,Block());sys.argv=['submit','adqa','--check-args'];runpy.run_module('samsone356m_adqa_logit_decomposition.submit',run_name='__main__')
"""
        done=subprocess.run([sys.executable,'-B','-c',code],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
        self.assertEqual(done.returncode,0,done.stderr);self.assertEqual(json.loads(done.stdout)['protocol']['workers'],1)
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        with old.temporary() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            done=subprocess.run([bash,str(common.ROOT/'run_samsone356m_adqa_logit_decomposition_3090.sh'),'adqa','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr);cmd=json.loads(done.stdout)['vc_args'];self.assertEqual(cmd[cmd.index('-g')+1],'1')
