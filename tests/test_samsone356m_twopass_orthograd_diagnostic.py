"""Isolated Orthograd diagnostics: real native numerics and explicit job fixtures."""
import ast
import contextlib
import copy
from datetime import timedelta
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_s2_twopass_option_orthograd_diagnostic import (
    contract,protocol,model,data,loss,metrics,train,preflight,checkpoint,
    source_contract,source_checkpoint,source_identity,restore,runtime,compare)
from samsone356m_s2_twopass_option_orthograd import model as parent_model
from samsone356m_option_norm_diagnostic import metrics as previous_metrics
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle
from test_samsone356m_option_logitnorm_calibration import row

WORK=Path(__file__).resolve().parents[1]
TEMP=WORK/'.cache/twopass_orthograd_diagnostic_tests'
TEMP.mkdir(parents=True,exist_ok=True)
KEY='loop_orthograd'


def make_batch(backend='sdpa'):
    native,instance,audit=tiny_bundle(contract.DEFAULT_TEXT,attention=backend,wrap=False)
    wrapped=model.TrainingModel(native)
    ds=data.text_dataset(instance.model.text_model.tokenizer)
    rows=[data.encode_record(r,ds) for r in (row(),row(1,choices=['car','rain falling loudly nearby','voice','music'],gold=1))]
    features={'input_features':torch.ones(1,50,384)*.15}
    return wrapped,data.collate([(r,features) for r in rows],instance.model.text_model.tokenizer),instance


def value(terms):return loss.objective(terms,int(terms['samples']),int(terms['text_tokens']))


class Numerics(unittest.TestCase):
    def test_mother_loss_recurrence_and_update_arithmetic_preserved(self):
        parent=protocol.ROOT/'samsone356m_s2_twopass_option_orthograd'
        for name in ('loss.py','recurrent.py','data.py','options.py','initialization.py',
                     'released_state.py','native_text.py','native_preprocessing.py','staging.py'):
            self.assertEqual((parent/name).read_bytes(),(protocol.PACKAGE/name).read_bytes(),name)
        self.assertEqual((parent/'contract.py').read_bytes(),(protocol.PACKAGE/'source_contract.py').read_bytes())
        old=ast.parse((parent/'train.py').read_text(encoding='utf8'))
        new=ast.parse((protocol.PACKAGE/'train.py').read_text(encoding='utf8'))
        a=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='optimizer_update')
        b=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='original_optimizer_update')
        b.name=a.name;self.assertEqual(ast.dump(a),ast.dump(b))
        self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
            and n.func.attr in ('save','payload','load_state_dict') for n in ast.walk(new)))
        g=contract.geometry(272824)
        self.assertEqual((g['total_steps'],g['warmup_steps']),(12789,640))
        for step in range(1001):self.assertEqual(contract.lrs_at(step,g),source_contract.lrs_at(step,g))

    def test_forward_identity_orthogonal_gradient_and_small_norm(self):
        torch.manual_seed(9)
        ids=torch.tensor([[2,5,8,11],[3,7,-1,-1]])
        gold=torch.tensor([[False,True,True,False],[True,False,False,False]])
        z=torch.randn(2,34111,requires_grad=True)
        rebuilt,_=loss.project(z,ids,gold)
        torch.testing.assert_close(rebuilt,z,atol=3e-7,rtol=1e-6)
        raw=loss.full_gold_ce(z,ids,gold).sum()
        val=loss.full_gold_ce(rebuilt,ids,gold).sum()
        raw_g=torch.autograd.grad(raw,z,retain_graph=True)[0]
        got=torch.autograd.grad(val,z)[0]
        for i in range(2):
            index=ids[i][ids[i]>=0];x=z[i,index].detach()-z[i,index].detach().mean()
            g=raw_g[i,index];expected=g-x*torch.dot(x,g)/x.square().sum()
            torch.testing.assert_close(got[i,index],expected,atol=3e-7,rtol=2e-5)
            self.assertLess(abs(float(torch.dot(x,got[i,index]))),2e-6)
        zero=torch.zeros(2,34111,requires_grad=True)
        out,_=loss.project(zero,ids,gold)
        loss.full_gold_ce(out,ids,gold).sum().backward()
        self.assertTrue(torch.isfinite(zero.grad).all())
        self.assertEqual(contract.LETTER_WEIGHTS,(.2,.8));self.assertFalse(hasattr(contract,'RADIUS'))

    def test_monitoring_and_mother_loss_all_gradients_rng_are_identical(self):
        wrapped,batch,_=make_batch()
        original=copy.deepcopy(wrapped.state_dict());results=[]
        for route in ('mother','disabled','enabled'):
            wrapped.load_state_dict(original);wrapped.zero_grad(set_to_none=True);wrapped.train()
            wrapped.diagnostic_enabled=route=='enabled';torch.manual_seed(871)
            terms=parent_model.TrainingModel.forward(wrapped,batch) if route=='mother' else wrapped(batch)
            val=value(terms);val.backward()
            results.append((val.detach(),{n:p.grad.clone() for n,p in wrapped.named_parameters() if p.requires_grad},torch.get_rng_state().clone()))
        for other in results[1:]:
            torch.testing.assert_close(results[0][0],other[0],atol=0,rtol=0)
            for name in results[0][1]:torch.testing.assert_close(results[0][1][name],other[1][name],atol=0,rtol=0)
            self.assertTrue(torch.equal(results[0][2],other[2]))
        got=metrics.summarize(wrapped._diagnostic_sums,2)
        self.assertEqual(set(got['raw_metrics_by_exit']),{'T1','T2'})
        self.assertEqual(set(got['transitions']),{'T1->T2'})
        self.assertEqual(set(got['raw_norm_ratio_mean']),{'T2/T1'})

    def test_two_actual_full_codas_and_no_future_answer_leakage(self):
        for backend in ('eager','sdpa'):
            wrapped,batch,_=make_batch(backend);wrapped.eval();wrapped.diagnostic_enabled=True
            lm=wrapped.audio_lm.text_model.model;dec=lm.model
            blocks=[];anchors=[];heads=[]
            hooks=[layer.register_forward_pre_hook(lambda _m,_a,i=i:blocks.append(i)) for i,layer in enumerate(dec.layers)]
            hooks+=[dec.shared_gate.register_forward_hook(lambda _m,_a,o:anchors.append(o.detach().clone())),
                    lm.lm_head.register_forward_pre_hook(lambda _m,args:heads.append(args[0].shape[0]))]
            with torch.no_grad():terms=wrapped(batch)
            for h in hooks:h.remove()
            self.assertEqual(len(blocks),51);self.assertEqual(len(anchors),2)
            self.assertEqual(heads,[2,2+int(terms['text_tokens'])])
            got=metrics.summarize(wrapped._diagnostic_sums,2)
            from transformers.models.llama.modeling_llama import LlamaModel
            coda=copy.copy(dec);coda.__class__=LlamaModel;coda._modules=dict(dec._modules)
            coda.layers=torch.nn.ModuleList(list(dec.layers)[25:]);coda.config=copy.deepcopy(dec.config)
            coda.config.num_hidden_layers=7
            with torch.no_grad():
                x,mask,labels=wrapped.sequence(batch);first,_=wrapped.targets(labels,mask)
                logits=[lm.lm_head(coda(inputs_embeds=h,attention_mask=mask,use_cache=False).last_hidden_state[torch.arange(2),first-1]) for h in anchors]
                want=metrics.summarize(metrics.statistics(logits,batch['option_token_ids'],batch['gold_option_mask']),2)
                for t in ('T1','T2'):
                    self.assertAlmostEqual(got['raw_metrics_by_exit'][t]['option_centered_norm_mean'],want['raw_metrics_by_exit'][t]['option_centered_norm_mean'],places=6)
                full=dec.two_exits(x,mask)
                changed=x.clone()
                for i,j in enumerate(first.tolist()):changed[i,j:]=19
                future=dec.two_exits(changed,mask)
                for a,b in zip(full,future):torch.testing.assert_close(a[torch.arange(2),first-1],b[torch.arange(2),first-1],atol=0,rtol=0)

    def test_two_exit_statistics_and_unchanged_one_three_exit_schema(self):
        ids=torch.tensor([[1,2,-1],[0,3,-1]])
        gold=torch.tensor([[True,False,False],[False,True,False]])
        z=torch.tensor([[99.,2.,-2.,99.],[1.,99.,99.,-1.]])
        logits=[z,z*2,z*3]
        for exits in (1,3):
            old=previous_metrics.statistics(logits[:exits],ids,gold)
            got=metrics.statistics(logits[:exits],ids,gold)
            torch.testing.assert_close(got,old,rtol=0,atol=0)
            self.assertEqual(metrics.summarize(got,exits),previous_metrics.summarize(old,exits))
        got=metrics.summarize(metrics.statistics(logits[:2],ids,gold),2)
        self.assertEqual(metrics.size(2),18)
        self.assertAlmostEqual(got['raw_norm_ratio_mean']['T2/T1'],2.)
        self.assertEqual(got['transitions']['T1->T2']['unchanged_wrong_samples'],1)
        self.assertGreater(got['transitions']['T1->T2']['unchanged_wrong_confidence_delta_mean'],0)
        zero=metrics.summarize(metrics.statistics([torch.zeros_like(z)]*2,ids,gold),2)
        self.assertIsNone(zero['raw_norm_ratio_mean']['T2/T1'])


class Source(unittest.TestCase):
    def test_strict_schema104_model_only_restore_and_mount_identity(self):
        wrapped,_,_=make_batch();g=source_contract.geometry(272824)
        optimizer=preflight.build_optimizer(wrapped,g)
        for p in wrapped.parameters():
            if p.requires_grad:optimizer.state[p]=dict(step=torch.tensor(12789.),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
        for group in optimizer.param_groups:group['lr']=source_contract.lr_at(12789,g,group['lr_group'])
        binding=dict(recipe=source_contract.RECIPE,geometry=g,dataset_seal='fixture_dataset',
            initialization=dict(sha256=protocol.RELEASED_SHA256),execution=dict(kind='formal',smoke_updates=None))
        states=[checkpoint.rng_state(torch.device('cpu')) for _ in range(8)]
        saved=source_checkpoint.payload(wrapped,optimizer,binding,12789,states,model.frozen_digest(wrapped))
        saved['state_dict']={k:v.clone() for k,v in saved['state_dict'].items()}
        for name,p in wrapped.named_parameters():
            if p.requires_grad:saved['state_dict'][name].add_(.003)
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            path=Path(temp)/'source.ckpt';torch.save(saved,path)
            from mizar_s3_data_prepare.io_utils import identity
            actual=identity(path)
            args=SimpleNamespace(source_checkpoint=path.as_posix())
            with patch.dict(protocol.EXPERIMENTS[KEY],source_checkpoint=path.as_posix()):
                with patch.object(source_identity,'identity',return_value={**actual,'path':'/mnt/cloudstorfs/source.ckpt'}):
                    cpu=restore.restore_source(wrapped,args,KEY,dict(checkpoint_sha256=protocol.RELEASED_SHA256))
                args.source_identity=json.loads(json.dumps(cpu['identity']))
                with patch.object(source_identity,'identity',return_value={**actual,'path':'/hpc_stor03/source.ckpt'}):
                    gpu=restore.restore_source(wrapped,args,KEY,dict(checkpoint_sha256=protocol.RELEASED_SHA256))
                self.assertEqual(cpu,gpu);self.assertTrue(cpu['learned_gate_restored'])
                path.write_bytes(b'changed source')
                with self.assertRaisesRegex(ValueError,'expected.*actual|actual.*expected'):
                    source_identity.checkpoint_identity(path,KEY,args.source_identity)
            self.assertFalse(torch.equal(wrapped.audio_lm.text_model.model.model.shared_gate.linear.weight,
                torch.zeros_like(wrapped.audio_lm.text_model.model.model.shared_gate.linear.weight)))
        fresh=preflight.build_optimizer(wrapped,g);self.assertFalse(fresh.state)
        self.assertEqual({v['lr_group']:v['lr'] for v in fresh.param_groups},contract.lrs_at(0,g))
        for updates in (dict(schema_version=101),dict(route='wrong_route'),dict(total_step=12788)):
            with self.assertRaises(ValueError):restore.restore_saved(wrapped,{**saved,**updates},source_contract,source_checkpoint,preflight.build_optimizer,protocol.RELEASED_SHA256)
        wrong=copy.deepcopy(binding);wrong['recipe']['loss']['letter_weights']=[.07,.93]
        with self.assertRaises(ValueError):restore.restore_saved(wrapped,{**saved,'contract':wrong},source_contract,source_checkpoint,preflight.build_optimizer,protocol.RELEASED_SHA256)

    def test_cpu_admission_json_and_single_submit_interfaces(self):
        from mizar_s3_data_prepare.io_utils import identity
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp);wrapped,_,instance=make_batch()
            entry=protocol.EXPERIMENTS[KEY];released=folder/'released_fixture.ckpt'
            init=dict(path=str(released.resolve()),bytes=1,sha256=protocol.RELEASED_SHA256)
            source=dict(dataset_seal='fixture_dataset',source_step=12789,geometry=source_contract.geometry(272824),
                identity=dict(path=entry['source_checkpoint'],bytes=1,sha256='fixture_source'))
            audit=dict(checkpoint_sha256=protocol.RELEASED_SHA256,source=source)
            index=dict(rows=272824,seal_sha256='fixture_index',binding=dict(dataset_seal='fixture_dataset'))
            args=SimpleNamespace(data_dir=folder/'data',checkpoint=released,text_model_dir=contract.DEFAULT_TEXT,
                whisper_dir=str(protocol.ROOT/'samsone_stage1/assets/whisper-tiny'),output_root=folder/'output',
                index_cache_root=folder/'cache',config_output=folder/'admission.json',stage_workers=1,loader_workers=1,
                source_checkpoint=entry['source_checkpoint'],resume_checkpoint=None,smoke_updates=None)
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(data,'build_index',return_value=folder/'index'))
                stack.enter_context(patch.object(data,'verify_index',return_value=index))
                stack.enter_context(patch.object(model,'build',return_value=(wrapped,instance,audit)))
                stack.enter_context(patch.object(preflight,'identity',side_effect=lambda p:init if Path(p)==released else identity(p)))
                stack.enter_context(patch('samsone_stage1.environment.check',return_value=dict(status='ENVIRONMENT_READY')))
                with contextlib.redirect_stdout(io.StringIO()):preflight.prepare(args)
            loaded,got=runtime.check(args.config_output)
            self.assertEqual(got,entry);self.assertEqual(loaded['contract']['execution'],protocol.execution(KEY))
            self.assertEqual(loaded['source_identity'],source['identity'])
            bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
            wrapper=protocol.ROOT/'run_samsone356m_twopass_option_orthograd_diagnostic_8gpu_3090.sh'
            for script in (wrapper,protocol.PACKAGE/'run.sh'):
                result=subprocess.run([bash,'-n',str(script)],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
            preview=subprocess.run([bash,str(wrapper),'--check-args'],capture_output=True,text=True)
            self.assertEqual(preview.returncode,0,preview.stderr)
            for term in ('gpus=8 cpus=64 memory=256G','updates=1000 interval=25','passes=2','checkpoint_save=false'):
                self.assertIn(term,preview.stdout)
            conda=folder/'conda/etc/profile.d';conda.mkdir(parents=True)
            (conda/'conda.sh').write_text('''conda() { return 0; }
python() { printf '%s\\n' "$@" > "$OG_FIX_PY"; return "$OG_FIX_EXIT"; }
vc() { printf '%s\\n' "$@" >> "$OG_FIX_VC"; }
''',encoding='utf8',newline='\n')
            env={**os.environ,'RSMOL_CONDA_BASE':str(folder/'conda').replace('\\','/'),
                'OG_FIX_PY':str(folder/'python.args').replace('\\','/'),
                'OG_FIX_VC':str(folder/'vc.args').replace('\\','/'),'OG_FIX_EXIT':'7'}
            base=[bash,str(wrapper),'--output-dir',str(folder/'out with spaces')]
            failed=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(failed.returncode,7,failed.stderr);self.assertFalse((folder/'vc.args').exists())
            env['OG_FIX_EXIT']='0'
            only=subprocess.run([*base,'--preflight-only'],env=env,capture_output=True,text=True)
            self.assertEqual(only.returncode,0,only.stderr);self.assertFalse((folder/'vc.args').exists())
            done=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            self.assertEqual((folder/'vc.args').read_text().splitlines().count('submit'),1)


class TrainerFixture(torch.nn.Module):
    """Small parameter fixture for real1000-step DDP control flow, not a model score."""
    def __init__(self):
        super().__init__();self.audio_lm=torch.nn.Module()
        self.audio_lm.projector=torch.nn.Linear(1,1,bias=False)
        self.audio_lm.text_model=torch.nn.Module()
        self.audio_lm.text_model.shared_gate=torch.nn.Linear(1,1,bias=False)
    def audit(self):return dict(explicit_fixture=True)
    def forward(self,batch):
        s=sum(p.sum() for p in self.parameters())+batch['row_ids'].float().remainder(7)*.1
        z=torch.stack((s,-s),-1)
        val=torch.nn.functional.cross_entropy(z,batch['gold_option_mask'].long().argmax(-1),reduction='sum')
        if getattr(self,'diagnostic_enabled',False):self._diagnostic_sums=metrics.statistics([z,2*z],batch['option_token_ids'],batch['gold_option_mask'])
        n=z.shape[0]
        return dict(letter_sums=torch.stack([val,val]),text_sum=val,samples=torch.tensor(n),text_tokens=torch.tensor(n),
            raw_metrics_sums=torch.zeros(2,5),ratio_sums=torch.tensor([2.])*n,ratio_counts=torch.tensor([n]))


def run_ddp_worker(rank,root):
    import torch.distributed as dist
    from mizar_s3_data_prepare.io_utils import sha256_file
    root=Path(root)
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=(root/'rendezvous').resolve().as_uri(),timeout=timedelta(minutes=5))
    try:
        g=contract.geometry(7997,world=2,micro=2,accumulation=2)
        token_dir=Path(contract.DEFAULT_TEXT)
        tokens={p.name:sha256_file(p) for p in sorted(token_dir.glob('*.json'))}
        seal=dict(rows=7997,seal_sha256='fixture_index',probe_rows={},binding=dict(tokenizer_files=tokens))
        class Records:
            def __init__(self,*_):self.seal=seal
            def __len__(self):return g['rows']
            def close(self):pass
        class Dataset:
            def __init__(self,*_):self.local=False
            def __getitem__(self,index):return index
        def collate(items,_):
            ids=torch.tensor(items,dtype=torch.long);gold=ids.remainder(2)
            return dict(row_ids=ids,response_mask_batch=torch.ones(len(items),2,dtype=torch.long),
                option_token_ids=torch.tensor([[0,1]]*len(items)),gold_option_mask=torch.nn.functional.one_hot(gold,2).bool())
        torch.manual_seed(1729);wrapped=TrainerFixture()
        instance=SimpleNamespace(model=SimpleNamespace(text_model=SimpleNamespace(tokenizer=None)))
        pinned=protocol.EXPERIMENTS[KEY]['source_checkpoint']
        actual=dict(path='/mnt/cloudstorfs/fixture_source',bytes=123,sha256='a'*64)
        with patch.object(source_identity,'identity',return_value=actual):bound=source_identity.checkpoint_identity(pinned,KEY)
        source=dict(dataset_seal='fixture_dataset',source_step=12789,identity=bound)
        init=dict(path='released_fixture',bytes=1,sha256=protocol.RELEASED_SHA256)
        binding=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,execution=protocol.execution(KEY),
            dataset_seal='fixture_dataset',index_seal='fixture_index',source=source,initialization=init,
            environment=dict(explicit_fixture=True),assets={})
        config=json.loads(json.dumps(dict(contract=binding,output_root=str(root/'loop_orthograd'),
            data_dir='explicit_fixture',index_dir='explicit_fixture',loader_workers=1,stage_workers=1,
            resume_checkpoint=None,checkpoint='released_fixture',text_model_dir=str(token_dir),
            source_checkpoint=pinned,source_identity=bound)))
        def build(args,device):
            checked=source_identity.checkpoint_identity(args.source_checkpoint,KEY,args.source_identity)
            return wrapped,instance,dict(source={**source,'identity':checked},explicit_fixture=True)
        def gradient_audit(model,detailed=False):return dict(l2=float(torch.stack([p.grad.norm() for p in model.parameters()]).norm()),dtype='float32')
        with contextlib.ExitStack() as stack:
            for name,replacement in [('Records',Records),('AudioDataset',Dataset),('collate',collate),
                ('verify_index',lambda *_:seal),('gradient_audit',gradient_audit)]:stack.enter_context(patch.object(train,name,replacement))
            stack.enter_context(patch('samsone_s2_data_prepare.prepare.verify_dataset',return_value=dict(seal_sha256='fixture_dataset')))
            stack.enter_context(patch.object(train,'build',side_effect=build))
            stack.enter_context(patch.object(train,'identity',return_value=init))
            stack.enter_context(patch.object(train,'environment_identity',return_value=dict(explicit_fixture=True)))
            stack.enter_context(patch.object(source_identity,'identity',return_value={**actual,'path':'/hpc_stor03/fixture_source'}))
            result=train.execute(config,torch.device('cpu'))
        if result!=dict(status='PASS',step=1000):raise AssertionError(result)
        dist.barrier()
    finally:dist.destroy_process_group()
    return 0


class Distributed(unittest.TestCase):
    def test_actual_trainer1000_updates40_logs_tail_and_no_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            root=Path(temp);processes=[]
            runner=WORK/'tests/validate_samsone356m_twopass_orthograd_diagnostic.py'
            try:
                for rank in range(2):
                    handle=(root/f'worker{rank}.log').open('w',encoding='utf8')
                    command=[sys.executable,'-B',str(runner),'--dependency-dir',str(WORK/'.hrm_test_runtime/Lib/site-packages'),
                        '--dependency-dir',str(WORK/'.hrm_test_runtime/audio_packages'),'--ddp-worker',str(rank),'--ddp-root',str(root)]
                    process=subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT,env=os.environ.copy())
                    processes.append((process,handle,rank))
                for process,handle,rank in processes:
                    status=process.wait(timeout=240);handle.close()
                    self.assertEqual(status,0,(root/f'worker{rank}.log').read_text(encoding='utf8'))
            finally:
                for process,handle,_ in processes:
                    if process.poll() is None:process.terminate();process.wait(timeout=15)
                    handle.close()
            run=root/KEY/'formal';report=json.loads((run/'training_report.json').read_text())
            self.assertEqual(report['optimizer_steps'],1000);self.assertEqual(report['diagnostic_records'],40)
            self.assertEqual(report['consumed_samples'],7997);self.assertFalse(report['checkpoint_saved'])
            self.assertFalse(list(run.rglob('*.ckpt')))
            rows=[json.loads(v) for v in (run/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([v['step'] for v in rows],list(range(25,1001,25)))
            self.assertEqual(rows[-1]['option_diagnostic']['actual_samples'],5)
            self.assertAlmostEqual(rows[-1]['option_diagnostic']['raw_norm_ratio_mean']['T2/T1'],2.,places=5)
            for r in rows:self.assertEqual(set(r['option_diagnostic']['raw_metrics_by_exit']),{'T1','T2'})


class Comparison(unittest.TestCase):
    def test_four_runs_cli_matching_and_weighted_wrong_confidence(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            root=Path(temp);n=64
            for key,exits in compare.EXITS.items():
                folder=root/key/'formal';folder.mkdir(parents=True)
                source_route,source_run=compare.SOURCE_RUNS[key]
                source=dict(source_step=12789,source_route=source_route,dataset_seal='fixture_dataset',
                    optimizer_restored=False,scheduler_restored=False,rng_restored=False,
                    identity=dict(path='/fixture/'+source_route+'/'+source_run+'/formal/checkpoints/model--step-12789.ckpt'))
                report=dict(status='PASS',experiment=key,optimizer_steps=1000,source_step=12789,checkpoint_saved=False,
                    diagnostic_records=40,source=source,geometry=contract.geometry(272824),rank_coverage=['same_fixture'],
                    consumed_samples=64000,lr_horizon_steps=12789)
                (folder/'training_report.json').write_text(json.dumps(report),encoding='utf8')
                lines=[]
                ids=torch.tensor([[0,1]]*64);gold=torch.tensor([[False,True]]*64)
                z=torch.tensor([[2.,-2.]]*64)
                for step in range(25,1001,25):
                    d=metrics.summarize(metrics.statistics([z*(i+1) for i in range(exits)],ids,gold),exits)
                    record=dict(step=step,experiment=key,source_step=12789,loss=.01,
                        metric_timing='train_forward_before_optimizer_update',option_diagnostic=d,
                        current_batch_sha256='fixture'+str(step),lr_used=contract.lr_at(step-1,contract.geometry(272824)))
                    lines.append(json.dumps(record))
                (folder/'metrics.jsonl').write_text('\n'.join(lines)+'\n',encoding='utf8')
            args=['compare','--previous-root',str(root),'--loop-orthograd',str(root/KEY)]
            output=io.StringIO()
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(output):compare.main()
            summaries=[json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(len(summaries),4);self.assertEqual(summaries[-1]['final_exit'],'T2')
            output=io.StringIO()
            with patch.object(sys,'argv',args+['--csv']),contextlib.redirect_stdout(output):compare.main()
            self.assertEqual(len(output.getvalue().splitlines()),161)
            path=root/KEY/'formal/metrics.jsonl';rows=[json.loads(line) for line in path.read_text().splitlines()]
            rows[0]['current_batch_sha256']='mismatched'
            path.write_text('\n'.join(json.dumps(r) for r in rows)+'\n',encoding='utf8')
            with patch.object(sys,'argv',args),self.assertRaises(ValueError):compare.main()
        # Subset weighting is by erroneous sample count, not by number of batches.
        rows=[]
        for n,delta in ((1,.8),(3,-.2)):
            rows.append(dict(option_diagnostic=dict(actual_samples=64,
                raw_metrics_by_exit={'T1':dict(option_accuracy=.5)},raw_norm_ratio_mean={},
                transitions={'T1->T2':dict(wrong_to_right_fraction=0,right_to_wrong_fraction=0,
                    net_correction_fraction=0,unchanged_prediction_fraction=1,unchanged_wrong_samples=n,
                    unchanged_wrong_confidence_delta_mean=delta)})))
        got=compare.aggregate(rows)['transitions']['T1->T2']
        self.assertAlmostEqual(got['unchanged_wrong_confidence_delta_mean'],.05)


if __name__=='__main__':unittest.main()
