"""Six-job binding, direct checkpoint loading and unchanged evaluation protocol."""
import ast
import contextlib
import copy
import hashlib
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
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code/RSmol'),str(ROOT/'tests')]
from mizar_s3_residual_gate_eval import registry,sources,arguments,runtime,submit,preflight


def synthetic(target):
    c=sources.load_contract(target)
    prepared=dict(rows=272796,source_rows=c.SOURCE_COUNTS,rows_canonical_sha256='a'*64,mapping_sha256='b'*64,
        dataset_selection=dict(seal_sha256='c'*64,historical_inputs={'fixture':True},selected_counts={'fixture':272796}))
    contract=c.semantic_contract(prepared,'/fixture',{'fixture':True})
    saved=dict(schema_version=1,mode='formal',route_variant=c.ROUTE,contract=contract,contract_sha256=c.digest(contract),
        state_dict={str(i):None for i in range(459)},num_epochs=2,total_step=4264,epoch=2,next_optimizer_step=0)
    config=dict(route=c.ROUTE,mode='formal',contract=contract,contract_sha256=c.digest(contract),max_optimizer_steps=4264)
    return saved,config,c


class AdmissionTests(unittest.TestCase):
    def test_all_six_exact_bindings_and_original_resources(self):
        jobs=submit.planned(submit.parse_args(['all','--check-args']))
        self.assertEqual(len(jobs),6);self.assertEqual(len({str(j['resolved'].output_dir) for j in jobs}),6)
        runs={'l11_14x3':'formal_20261129_000311502360580','l17_20x3':'formal_20261129_004314236065729','l21_25x3':'formal_20261129_004333523961568'}
        for j in jobs:
            a=j['resolved'];cmd=submit.command(j,'fixture')
            self.assertEqual(a.checkpoint,registry.targets()[j['target']].resolve())
            self.assertEqual(a.run_root.name,runs[j['target']])
            self.assertEqual(a.runtime_config,a.checkpoint.parent.parent/'runtime.json');self.assertEqual(a.expected_step,4264)
            self.assertEqual(cmd[cmd.index('-p')+1],'pdgpu-4090')
            self.assertEqual([cmd[cmd.index(f)+1] for f in ('-c','-m','-g','-n')],['8','32G','1','1'])
            self.assertLess(len(cmd[cmd.index('-j')+1]),60)
            self.assertEqual(shlex.split(cmd[-1])[:3],['bash','mizar_s3_residual_gate_eval/run.sh','benchmark'])
            self.assertEqual(len(submit.planned(submit.parse_args([j['target'],j['benchmark']]))),1)
        self.assertEqual([len(s['schedule']) for s in registry.ROUTES.values()],[38,38,40])
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (['all','reasonaqa5000'],['all','mmsu'],['all','--checkpoint','bad']):
                with self.assertRaises(SystemExit):submit.parse_args(argv)

    def test_final_two_epoch_contract_accepted_model_only_bad_and_cross_route_refused(self):
        for target in registry.ROUTES:
            saved,config,c=synthetic(target)
            self.assertEqual(runtime.validate_checkpoint(saved,config,target),saved['contract'])
            self.assertEqual(c.training_cursor(4264,c.geometry(272796)),(2,0));self.assertNotIn('optimizer',saved)
            for other in set(registry.ROUTES)-{target}:
                with self.assertRaises(ValueError):runtime.validate_checkpoint(saved,config,other)
            for field,value in [('route_variant','old'),('total_step',2132),('num_epochs',.5),('epoch',1),('next_optimizer_step',2132)]:
                bad=copy.deepcopy(saved);bad[field]=value
                with self.assertRaises(ValueError):runtime.validate_checkpoint(bad,config,target)
            for field,value in [('recurrence_passes',4),('schedule',list(range(30))),
                    ('gated_update',{'independent_repeats':[2]}),('loop_bias',{'shape':[3,576]}),
                    ('audio_injection',True),('answer_tokens',300),('added_parameters',0)]:
                bad=copy.deepcopy(saved);bad['contract'][field]=value;cfg=copy.deepcopy(config)
                cfg['contract']=bad['contract'];cfg['contract_sha256']=bad['contract_sha256']=c.digest(bad['contract'])
                with self.assertRaises(ValueError):runtime.validate_checkpoint(bad,cfg,target)
            for field in ('state_dict',):
                bad=copy.deepcopy(saved)
                if field=='state_dict':bad[field].pop('0')
                else:bad['contract'][field]={}
                cfg=copy.deepcopy(config);cfg['contract']=bad['contract'];cfg['contract_sha256']=bad['contract_sha256']=c.digest(bad['contract'])
                with self.assertRaises(ValueError):runtime.validate_checkpoint(bad,cfg,target)

    def test_actual_cpu_save_read_preflight_final_cursor_and_runtime_mutation(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            for target in registry.ROUTES:
                path=Path(temp)/target/'formal/checkpoints/model--step-4264.ckpt';path.parent.mkdir(parents=True)
                saved,config,_=synthetic(target);torch.save(saved,path)
                cfg=path.parent.parent/'runtime.json';cfg.write_text(json.dumps(config))
                a=arguments.parse_args(argv=['--eval-variant',target,'--benchmark','mmau','--checkpoint',str(path)])
                result=preflight.check(a);self.assertEqual(result['status'],'READY_FOR_GPU')
                self.assertEqual((result['checkpoint_epoch'],result['next_optimizer_step']),(2,0))
                self.assertFalse(hasattr(a,'_checkpoint_payload'))
                runtime.read_checkpoint(a);cfg.write_text(cfg.read_text()+' ')
                with self.assertRaises(ValueError):runtime.read_checkpoint(a)

    def test_preflight_once_per_model_failures_skip_own_jobs_continue_other_models(self):
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp)
            with patch.object(preflight,'check',side_effect=[ValueError('bad first model'),{'status':'READY_FOR_GPU'},{'status':'READY_FOR_GPU'}]) as check, \
                 patch.object(submit.subprocess,'run',side_effect=[types.SimpleNamespace(returncode=i,stdout='mock',stderr='') for i in (1,0,0,0)]) as vc:
                self.assertEqual(submit.main(['all','--submission-report',str(root/'submit.json')]),1)
                self.assertEqual((check.call_count,vc.call_count),(3,4))
                report=json.loads((root/'submit.json').read_text());self.assertEqual(len(report['jobs']),6)
                self.assertTrue(all(not j['vc_attempted'] for j in report['jobs'][:2]))
                self.assertEqual(sum(j['status']=='SUBMITTED' for j in report['jobs']),3)
            with patch.object(preflight,'check',return_value={'status':'READY_FOR_GPU'}) as check,patch.object(submit.subprocess,'run') as vc:
                self.assertEqual(submit.main(['all','--preflight-only','--submission-report',str(root/'cpu.json')]),0)
                self.assertEqual(check.call_count,3);vc.assert_not_called()

    def test_direct_model_route_without_git_history_or_training_sha(self):
        for target in registry.ROUTES:
            with patch.object(subprocess,'check_output',side_effect=AssertionError('evaluation must not need Git objects')):
                route=sources.prepare(target)
                self.assertEqual(route,ROOT/'code/RSmol'/registry.ROUTES[target]['source_relative'])
                self.assertEqual(sources.verify(target,route),route)
            with self.assertRaises(ValueError):sources.verify(target,ROOT/'code/RSmol')

    def test_remote_sha_mismatch_and_missing_digests_do_not_block_preflight_all_models(self):
        import torch
        with tempfile.TemporaryDirectory() as temp:
            for target in registry.ROUTES:
                saved,config,c=synthetic(target)
                saved['contract']['code_sha256']='remote-training-sha-different-from-local'
                saved.pop('contract_sha256',None);saved.pop('frozen_sha256',None)
                config['contract']=saved['contract'];config['contract_sha256']='different record only'
                path=Path(temp)/target/'formal/checkpoints/model--step-4264.ckpt';path.parent.mkdir(parents=True)
                torch.save(saved,path);(path.parent.parent/'runtime.json').write_text(json.dumps(config))
                args=arguments.parse_args(argv=['--eval-variant',target,'--benchmark','mmau','--checkpoint',str(path)])
                result=preflight.check(args)
                self.assertEqual(result['status'],'READY_FOR_GPU');self.assertFalse(result['training_sha_gate'])
                saved['contract'].pop('code_sha256');config['contract']=saved['contract']
                torch.save(saved,path);(path.parent.parent/'runtime.json').write_text(json.dumps(config))
                self.assertEqual(preflight.check(args)['status'],'READY_FOR_GPU')

    def test_checkpoint_runtime_model_content_mismatch_still_rejected(self):
        for target in registry.ROUTES:
            saved,config,_=synthetic(target);config=copy.deepcopy(config)
            config['contract']['schedule']=list(range(30))
            with self.assertRaises(ValueError):runtime.validate_checkpoint(saved,config,target)

    def test_real_bash_wrapper_all_six_and_single_with_spaces(self):
        bash='C:/Program Files/Git/bin/bash.exe' if sys.platform=='win32' else '/bin/bash'
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)/'conda base';profile=base/'etc/profile.d/conda.sh';profile.parent.mkdir(parents=True)
            profile.write_text('conda() { return 0; }\npython() { "'+Path(sys.executable).as_posix()+'" "$@"; }\n')
            env={**os.environ,'RSMOL_CONDA_BASE':base.as_posix()};entry=ROOT/'code/RSmol/run_mizar_s3_residual_gate_eval_4090.sh'
            result=subprocess.run([bash,str(entry),'all','--check-args'],env=env,cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(len(result.stdout.splitlines()),6)
            result=subprocess.run([bash,str(entry),'l21_25x3','mmar','--checkpoint','/space path/formal/checkpoints/model--step-4264.ckpt','--check-args'],env=env,cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);records=[json.loads(s) for s in result.stdout.splitlines()]
            self.assertEqual(len(records),1);self.assertIn('space path',records[0]['binding']['checkpoint'])

    def test_all_common_numeric_functions_ast_and_existing_sources_unchanged(self):
        baseline=json.loads((registry.PACKAGE/'source_guard.json').read_text())
        for name,digest in baseline.items():
            if name=='RM.md':continue
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),digest,name)
        def defs(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef)}
        ref=ROOT/'code/RSmol/mizar_s3_full_finetune_eval'
        for filename,names in {'runtime.py':['greedy_decode'],
                'benchmark.py':['generate','make_mmau_audio_decoder','_fixed20_pair','_materialize','run_official_scorer'],
                'eval_audio.py':['load_fixed20','load_mono','fixed_len'],
                'eval_text.py':['tokenize'],'audio_io.py':['load_audio']}.items():
            a,b=defs(ref/filename),defs(registry.PACKAGE/filename)
            for name in names:self.assertEqual(a[name],b[name],filename+':'+name)


if __name__=='__main__':unittest.main()
