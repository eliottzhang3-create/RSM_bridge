"""Durability, complete synthetic3000/990 coverage, actual four fresh processes, CPU plots and submission gates."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
from samsone356m_adqa_state_transfer import config,arguments,inputs,runtime,storage,metrics,worker,admission,results,analyze,submit,evaluate
import test_samsone356m_loop_adqa_mmar_analysis as old
from test_samsone356m_adqa_state_transfer import bundle,ROOT


def plan(folder,n=3000):
    meta=folder/'data/eval.jsonl';meta.parent.mkdir();meta.write_text('{}\n')
    audio=meta.parent/'source.wav';audio.write_bytes(b'EXPLICIT_SYNTHETIC_ENCODED_AUDIO_NOT_DECODED')
    a=arguments.parse(['adqa','--dataset-dir',str(meta.parent),'--output-dir',str(folder/'out'),'--manifest',str(folder/'manifest/manifest.json')])
    a.output_dir.mkdir();rows=[]
    for i in range(n):
        r=dict(id=f'fixture{i:04}',row_index=i,gold_slots=[1],choices=['red','blue','rain','wind'],answer='blue',
            audio_relative='source.wav',candidate_token_ids=[0,1,2,3],prompt_ids=list(range(8)),readout=59,option_union=[54,55,56,57],
            regions=dict(audio=list(range(1,51)),options=[54,55,56,57],readout=[59]),prompt='fixture a) red b) blue c) rain d) wind')
        r['record_sha256']=common.sha(r);rows.append(r)
    manifest=inputs.manifest(a,rows,dict(assets=dict(metadata_sha256=common.file_sha(meta))));inputs.verify(manifest)
    model=dict(checkpoint_sha256='fixture-trained',initial_checkpoint_sha256='fixture-initial',state_sha256='fixture-state',
        tokenizer={},text_config=dict(id2label={0:'zero'}),whisper_config={},feature_extractor_config={})
    models=dict(full=model,loop=dict(model,checkpoint_sha256='fixture-loop'));env=dict(status='ENVIRONMENT_READY',checks=[])
    binding=admission.identity(manifest,models,env)
    storage.claim_output(a.output_dir,binding);common.write_json(a.output_dir/'input_manifest.json',manifest)
    fixture=dict(argv=arguments.forwarded(a),models=models,environment=env)
    fp=folder/'fixture.json';common.write_json(fp,fixture)
    return a,manifest,binding,fixture,fp


def start_fixture(fp,rank,folder):
    env={**os.environ,'RANK':str(rank),'LOCAL_RANK':str(rank),'WORLD_SIZE':'4','LOCAL_WORLD_SIZE':'4',
        'CUDA_VISIBLE_DEVICES':','.join('GPU-fixture-'+str(i) for i in range(4)),'PYTHONPATH':os.pathsep.join(sys.path)}
    log=folder/f'fixture_rank{rank}.log'
    with log.open('wb') as stream:
        done=subprocess.run([sys.executable,'-B',str(ROOT/'tests/samsone356m_adqa_state_transfer_fixture.py'),str(fp)],
            env=env,stdout=stream,stderr=subprocess.STDOUT)
    return done.returncode,log


class Pipeline(unittest.TestCase):
    def test_actual_small_model_run_samples_partial_resume_and_complete_zero_encodes(self):
        e,r,v=bundle();clean=e['full'].clean(v['full']);pred=metrics.decision(clean['logits'],r)['predicted_slot']
        r=dict(r,gold_slots=[pred]);r['record_sha256']=common.sha({k:x for k,x in r.items() if k!='record_sha256'})
        with old.temporary() as temp:
            folder=Path(temp);binding=dict(test='real_tiny');a=types.SimpleNamespace()
            # Actual production run_samples/clean/transplant/controls, only public audio
            # prefixes are injected here (WAV path is tested separately).
            calls=[0];orig=e['full'].transplant
            def fail(*args,**kw):
                calls[0]+=1
                if calls[0]==14:raise RuntimeError('interrupted')
                return orig(*args,**kw)
            with patch.object(e['full'],'prefix',return_value=v['full']),patch.object(e['loop'],'prefix',return_value=v['loop']),\
                 patch.object(e['full'],'transplant',side_effect=fail),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):worker.run_samples(a,0,e,dict(records=[r]),binding,folder)
            raw=folder/'samples.jsonl';self.assertEqual(len(storage.recover(raw)),14) # baseline +13 patches
            with raw.open('ab') as stream:stream.write(b'{"partial":')
            with patch.object(e['full'],'prefix',return_value=v['full']),patch.object(e['loop'],'prefix',return_value=v['loop']),contextlib.redirect_stdout(io.StringIO()):
                finished=worker.run_samples(a,0,e,dict(records=[r]),binding,folder)
            self.assertEqual(finished['new_patch_forwards'],95);self.assertEqual(finished['reused_records'],14)
            self.assertEqual(finished['rows'],109);self.assertTrue(list(folder.glob('samples.jsonl.partial-*.bin')))
            before=raw.read_bytes()
            with patch.object(e['full'],'prefix',side_effect=AssertionError('complete question encoded again')):
                again=worker.run_samples(a,0,e,dict(records=[r]),binding,folder)
            self.assertEqual(again['new_patch_forwards'],0);self.assertEqual(again['new_clean_forwards'],0);self.assertEqual(again['new_audio_encodes'],0)
            self.assertEqual(before,raw.read_bytes())

    def test_complete3000_990_four_fresh_workers_collection_plots_and_resume(self):
        with old.temporary() as temp:
            folder=Path(temp);a,manifest,binding,fixture,fp=plan(folder)
            # Actual fsync for baseline+13 first patches, then full cohort with explicit
            # fast append fixture to avoid timing108k pairs of filesystem flushes on Windows.
            fixture['fail_after']=13;common.write_json(fp,fixture)
            rc,log=start_fixture(fp,0,folder);self.assertEqual(rc,1,log.read_text()[-4000:])
            sub=a.output_dir/'ranks/rank00';raw=sub/'samples.jsonl'
            self.assertEqual(len(storage.recover(raw)),14)
            with raw.open('ab') as out:out.write(b'{"partial":')
            fixture.pop('fail_after');fixture['fast_append']=True;common.write_json(fp,fixture)
            for rank in range(4):
                rc,log=start_fixture(fp,rank,folder);self.assertEqual(rc,0,log.read_text()[-5000:])
            binding,manifest,samples,uuids,controls,reports=results.collect(a.output_dir)
            self.assertEqual(len(samples),3000);self.assertEqual(sum(s['baseline']['selected'] for s in samples),990)
            self.assertEqual(sum(len(s['patches']) for s in samples),106920);self.assertEqual(len(set(uuids)),4)
            self.assertEqual(reports[0]['reused_records'],14);self.assertTrue(list(sub.glob('samples.jsonl.partial-*.bin')))
            # Reinvoke all four real startup entrypoints: completed questions perform no forwards.
            before={i:common.file_sha(a.output_dir/'ranks'/f'rank{i:02d}'/'samples.jsonl') for i in range(4)}
            for rank in range(4):
                rc,log=start_fixture(fp,rank,folder);self.assertEqual(rc,0,log.read_text()[-3000:])
                calls=inputs.read(a.output_dir/f'fixture_calls_rank{rank}.json');self.assertEqual(calls,dict(full_clean=0,loop_clean=0,patch=0,prefix=0))
                self.assertEqual(before[rank],common.file_sha(a.output_dir/'ranks'/f'rank{rank:02d}'/'samples.jsonl'))
            # Full default10000 paired bootstrap tested separately on small exact arrays.
            # This large orchestration case uses127 replicates to limit Windows CI time.
            a.bootstrap_repeats=127;summary=analyze.analyze(a)
            self.assertEqual(summary['status'],'PASS');self.assertEqual(summary['selected'],990);self.assertEqual(len(summary['plots']),8)
            path=a.output_dir/'analysis_b127_seed1234'
            with np.load(path/'paired_question_metrics.npz') as data:
                self.assertEqual(data['values'].shape,(990,108,6));self.assertEqual(data['paired_vs_pass1'].shape,(990,72,6))
            for name in summary['plots']:self.assertGreater((path/name).stat().st_size,1000)
            import shutil
            preview=ROOT/'.cache/samsone_adqa_state_transfer_plot_qa';preview.mkdir(exist_ok=True)
            for name in summary['plots']:shutil.copyfile(path/name,preview/name)
            common.write_json(ROOT/'audit_reports/samsone356m_adqa_state_transfer_plot_fixture.json',dict(folder=str(preview),plots=summary['plots'],explicit_fixture=True))
            # Reject duplicate UUID even when all raw data and per-rank coverage are intact.
            rp=a.output_dir/'ranks/rank01/worker_report.json';report=inputs.read(rp);report['gpu_uuid']=uuids[0];common.write_json(rp,report)
            with self.assertRaises(ValueError):results.collect(a.output_dir)

    def test_wrong_sequence_checksum_selection_partial_and_progress_rejected(self):
        r=dict(row_index=0,id='one',record_sha256='id',candidate_token_ids=[0,1,2],gold_slots=[1])
        d=metrics.from_vector([0,2,1],r)
        with old.temporary() as temp:
            folder=Path(temp);j=storage.Journal(folder,[r],0);j.append(r,'baseline',full=d,loop=d,selected=True)
            row=storage.recover(j.path)[0];row['selected']=False;row['sha256']=common.sha({k:v for k,v in row.items() if k!='sha256'})
            j.path.write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):storage.Journal(folder,[r],0)
            row['selected']=True;row['sha256']='corrupt';j.path.write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):storage.Journal(folder,[r],0)
            j.path.write_text('{bad}\n')
            with self.assertRaises(ValueError):storage.Journal(folder,[r],0)


class Entry(unittest.TestCase):
    def test_four_card_submission_preview_roundtrip_and_failure_zero_vc(self):
        a=arguments.parse(['adqa','--check-args']);cmd=submit.command(a,'fixture')
        self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','4','32','128G','1'])
        self.assertEqual(arguments.parse(shlex.split(cmd[-1])[3:]).output_dir,a.output_dir)
        self.assertIn('--nproc-per-node=4',evaluate.launch(a))
        for rank in range(4):
            env=dict(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='4',LOCAL_WORLD_SIZE='4',CUDA_VISIBLE_DEVICES='2,4,6,7')
            self.assertEqual(worker.device_binding(env),(rank,['2','4','6','7'][rank]))
        with self.assertRaises(ValueError):worker.device_binding(dict(env,CUDA_VISIBLE_DEVICES='0,0,2,3'))
        for scenario in ('fail','pass','cpu_only'):
            with old.temporary() as temp:
                report=Path(temp)/'report.json'
                with patch.object(admission,'check',side_effect=ValueError('bad') if scenario=='fail' else None,
                    return_value=(dict(status='READY_FOR_GPU'),dict(records=[{}]*3000))),\
                    patch.object(submit.subprocess,'run',return_value=types.SimpleNamespace(returncode=0,stdout='fixture',stderr='')) as vc,contextlib.redirect_stdout(io.StringIO()):
                    rc=submit.main(['adqa','--report',str(report),*(['--preflight-only'] if scenario=='cpu_only' else [])])
                self.assertEqual(vc.call_count,int(scenario=='pass'));self.assertEqual(rc,int(scenario=='fail'))

    def test_fresh_no_ML_preview_and_actual_Bash_chain(self):
        script="""import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile'):raise RuntimeError('preview imported model/audio')
sys.meta_path.insert(0,Block());sys.argv=['submit','adqa','--check-args'];runpy.run_module('samsone356m_adqa_state_transfer.submit',run_name='__main__')
"""
        child=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':str(common.ROOT)},capture_output=True,text=True)
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(json.loads(child.stdout)['conditions']),108)
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        with old.temporary() as temp:
            folder=Path(temp);(folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92),chr(47))}" "$@"; }}\n')
            env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
            child=subprocess.run([bash,str(common.ROOT/'run_samsone356m_adqa_state_transfer_4gpu_3090.sh'),'adqa','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(len(json.loads(child.stdout)['conditions']),108)
