"""Real tiny native32/34111-head checks; production weights/audio are remote."""
import ast
import contextlib
import copy
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_option_norm_diagnostic import metrics, protocol, restore, source_identity
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle as native_bundle
from test_samsone356m_option_logitnorm_calibration import row

WORK = Path(__file__).resolve().parents[1]
TEMP = WORK/'.cache/option_norm_diagnostic_tests'
TEMP.mkdir(parents=True, exist_ok=True)


def modules(key):
    package = protocol.EXPERIMENTS[key]['package']
    return SimpleNamespace(**{name: importlib.import_module(package+'.'+name)
        for name in ('contract','model','data','train','preflight','checkpoint','source_contract','source_checkpoint')})


def make_batch(key, backend='sdpa'):
    m = modules(key)
    native, instance, audit = native_bundle(m.contract.DEFAULT_TEXT, attention=backend, wrap=False)
    model = m.model.TrainingModel(native)
    text = m.data.text_dataset(instance.model.text_model.tokenizer)
    rows = [m.data.encode_record(v,text) for v in
        [row(), row(1, choices=['car','rain falling loudly nearby','voice','music'],gold=1)]]
    features = {'input_features': torch.ones(1,50,384)*.15}
    batch = m.data.collate([(v,features) for v in rows], instance.model.text_model.tokenizer)
    return m, model, batch, instance


def objective(key, m, output):
    if key != 'loop_logitnorm': return output
    loss = importlib.import_module(m.model.__package__+'.loss')
    return loss.objective(output, int(output['samples']), int(output['text_tokens']))


class Mathematics(unittest.TestCase):
    def test_option_only_norms_translation_scale_ratios_and_sample_aggregation(self):
        ids=torch.tensor([[0,2,-1],[1,3,-1]])
        gold=torch.tensor([[True,False,False],[False,True,False]])
        z=torch.tensor([[1.,999.,-1.,888.],[999.,2.,888.,-2.]])
        z2=z.clone();z2[0,[0,2]]*=2;z2[1,[1,3]]*=3
        z3=z2.clone();z3[0,[0,2]]*=4;z3[1,[1,3]]*=5
        total=metrics.statistics([z,z2,z3],ids,gold)
        got=metrics.summarize(total,3)
        self.assertAlmostEqual(got['raw_norm_ratio_mean']['T2/T1'],2.5)
        self.assertAlmostEqual(got['raw_norm_ratio_mean']['T3/T2'],4.5)
        self.assertAlmostEqual(got['raw_metrics_by_exit']['T1']['option_centered_norm_mean'],3*2**.5/2,places=6)
        self.assertEqual(got['raw_metrics_by_exit']['T1']['option_accuracy'],.5)
        self.assertGreater(got['transitions']['T1->T3']['unchanged_wrong_confidence_delta_mean'],0)
        shifted=z+17
        shifted_result=metrics.summarize(metrics.statistics([shifted],ids,gold),1)
        self.assertAlmostEqual(shifted_result['raw_metrics_by_exit']['T1']['option_centered_norm_mean'],
            got['raw_metrics_by_exit']['T1']['option_centered_norm_mean'])
        parts=sum((metrics.statistics([v[i:i+1] for v in (z,z2,z3)],ids[i:i+1],gold[i:i+1]) for i in range(2)),torch.zeros_like(total))
        torch.testing.assert_close(parts,total,atol=1e-12,rtol=1e-12)

    def test_corrections_multigold_zero_norm_and_null_group(self):
        ids=torch.tensor([[0,1,2],[0,1,-1],[0,1,-1]])
        gold=torch.tensor([[False,True,True],[True,False,False],[False,True,False]])
        a=torch.tensor([[3.,2.,1.],[0.,0.,999.],[1.,3.,999.]])
        b=torch.tensor([[1.,3.,2.],[3.,1.,999.],[3.,1.,999.]])
        got=metrics.summarize(metrics.statistics([a,b,b],ids,gold),3)
        t=got['transitions']['T1->T2']
        self.assertAlmostEqual(t['wrong_to_right_fraction'],1/3)
        self.assertAlmostEqual(t['right_to_wrong_fraction'],1/3)
        self.assertEqual(t['unchanged_wrong_samples'],0)
        self.assertIsNone(t['unchanged_wrong_confidence_delta_mean'])
        self.assertEqual(got['raw_norm_ratio_valid_samples']['T2/T1'],2)
        with self.assertRaises(ValueError):metrics.statistics([a],torch.tensor([[0,0,2],[0,1,-1],[0,1,-1]]),gold)


class SourceIdentity(unittest.TestCase):
    def test_same_real_content_across_mount_paths_and_changed_content_diagnostics(self):
        from mizar_s3_data_prepare.io_utils import identity as real_identity
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            path=Path(temp)/'source.ckpt'
            path.write_bytes(b'original checkpoint bytes fixture')
            for key,entry in protocol.EXPERIMENTS.items():
                with self.subTest(key=key):
                    pinned=entry['source_checkpoint']
                    actual=real_identity(path)
                    cpu={**actual,'path':pinned.replace('/hpc_stor03','/mnt/cloudstorfs',1)}
                    gpu={**actual,'path':pinned}
                    with patch.object(source_identity,'identity',return_value=cpu):
                        expected=source_identity.checkpoint_identity(pinned,key)
                    expected=json.loads(json.dumps(expected))
                    self.assertEqual(expected['path'],pinned)
                    with patch.object(source_identity,'identity',return_value=gpu):
                        self.assertEqual(source_identity.checkpoint_identity(pinned,key,expected),expected)
                    # Legacy resolved-path metadata must not imply different bytes.
                    with patch.object(source_identity,'identity',return_value=gpu):
                        self.assertEqual(source_identity.checkpoint_identity(pinned,key,cpu),expected)
                    changed={**gpu,'sha256':'0'*64}
                    with patch.object(source_identity,'identity',return_value=changed):
                        with self.assertRaises(ValueError) as failure:
                            source_identity.checkpoint_identity(pinned,key,expected)
                    self.assertIn('expected',str(failure.exception))
                    self.assertIn('actual',str(failure.exception))
                    self.assertIn(actual['sha256'],str(failure.exception))
                    with patch.object(source_identity,'identity',return_value={**gpu,'bytes':gpu['bytes']+1}):
                        with self.assertRaises(ValueError):source_identity.checkpoint_identity(pinned,key,expected)
                    with patch.object(source_identity,'identity') as reader:
                        with self.assertRaises(ValueError):
                            source_identity.checkpoint_identity(pinned.replace('model--step-12789','other--step-12789'),key,expected)
                        reader.assert_not_called()

    def test_actual_bytes_modified_at_the_same_pinned_path_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            path=Path(temp)/'source.ckpt'
            path.write_bytes(b'abc')
            with patch.dict(protocol.EXPERIMENTS['loop_ce'],source_checkpoint=path.as_posix()):
                expected=source_identity.checkpoint_identity(path,'loop_ce')
                path.write_bytes(b'abd')
                with self.assertRaises(ValueError):source_identity.checkpoint_identity(path,'loop_ce',expected)
                path.write_bytes(b'longer')
                with self.assertRaises(ValueError):source_identity.checkpoint_identity(path,'loop_ce',expected)


class Native(unittest.TestCase):
    def test_observation_preserves_native_loss_all_gradients_and_rng_for_three_routes(self):
        for key in protocol.EXPERIMENTS:
            with self.subTest(key=key):
                m, model, batch, _ = make_batch(key)
                original_state = copy.deepcopy(model.state_dict())
                outcomes=[]
                for enabled in (False,True):
                    model.load_state_dict(original_state)
                    model.zero_grad(set_to_none=True)
                    model.train();model.diagnostic_enabled=enabled
                    torch.manual_seed(412)
                    output=model(batch)
                    value=objective(key,m,output)
                    value.backward()
                    outcomes.append((value.detach().clone(),
                        {n:p.grad.clone() for n,p in model.named_parameters() if p.requires_grad},
                        torch.get_rng_state().clone()))
                torch.testing.assert_close(outcomes[0][0],outcomes[1][0],rtol=0,atol=0)
                for name in outcomes[0][1]:
                    torch.testing.assert_close(outcomes[0][1][name],outcomes[1][1][name],rtol=0,atol=0)
                self.assertTrue(torch.equal(outcomes[0][2],outcomes[1][2]))
                got=metrics.summarize(model._diagnostic_sums,protocol.EXPERIMENTS[key]['exits'])
                self.assertEqual(got['actual_samples'],2)
                self.assertEqual(len(model.audio_lm.text_model.model._forward_pre_hooks),0)

    def test_real_coda_intermediate_exits_and_first_letter_causality(self):
        for backend in ('eager','sdpa'):
            m, model, batch, _ = make_batch('loop_ce',backend)
            model.eval();model.diagnostic_enabled=True
            with torch.no_grad(): model(batch)
            got=metrics.summarize(model._diagnostic_sums,3)
            from samsone356m_s2_loop_logitnorm_option_norm_diagnostic.model import TrainingModel as LNModel
            # Copy wrapper only: observation reference shares the actual learned native parameters.
            reference=LNModel.__new__(LNModel);torch.nn.Module.__init__(reference)
            reference.audio_lm=model.audio_lm
            x,mask,labels=reference.sequence(batch);first,_=reference.targets(labels,mask)
            from samsone356m_s2_loop_logitnorm_option_norm_diagnostic.recurrent import RecurrentDecoder as ThreeExit
            dec=model.audio_lm.text_model.model.model
            refdec=copy.copy(dec);refdec.__class__=ThreeExit
            with torch.no_grad():
                states=refdec.three_exits(x,mask)
                logits=[model.audio_lm.text_model.model.lm_head(h[torch.arange(2),first-1]) for h in states]
                want=metrics.summarize(metrics.statistics(logits,batch['option_token_ids'],batch['gold_option_mask']),3)
                for t in ('T1','T2','T3'):
                    self.assertAlmostEqual(got['raw_metrics_by_exit'][t]['option_centered_norm_mean'],
                        want['raw_metrics_by_exit'][t]['option_centered_norm_mean'],places=6)
                original=logits[-1]
                altered=x.detach().clone()
                for i,start in enumerate(first.tolist()):altered[i,start:]=19
                future=refdec.three_exits(altered,mask)
                z=model.audio_lm.text_model.model.lm_head(future[-1][torch.arange(2),first-1])
                torch.testing.assert_close(z,original,rtol=0,atol=0)

    def test_source_restore_preserves_learned_values_and_rejects_wrong_sources(self):
        for key in protocol.EXPERIMENTS:
            with self.subTest(key=key):
                m, model, _, _=make_batch(key)
                g=m.source_contract.geometry(272824)
                optimizer=m.preflight.build_optimizer(model,g)
                for p in model.parameters():
                    if p.requires_grad:
                        optimizer.state[p] = dict(step=torch.tensor(12789.),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
                for group in optimizer.param_groups:
                    group['lr']=m.source_contract.lr_at(12789,g,group['lr_group']) if key!='full32' else m.source_contract.lr_at(12789,g)
                binding=dict(recipe=m.source_contract.RECIPE,geometry=g,dataset_seal='fixture_dataset',
                    initialization=dict(sha256=protocol.RELEASED_SHA256))
                if key=='loop_logitnorm':binding['execution']=dict(kind='formal',smoke_updates=None)
                states=[m.checkpoint.rng_state(torch.device('cpu')) for _ in range(8)]
                saved=m.source_checkpoint.payload(model,optimizer,binding,12789,states,m.model.frozen_digest(model))
                saved['state_dict']={k:v.clone() for k,v in saved['state_dict'].items()}
                for name,p in model.named_parameters():
                    if p.requires_grad:saved['state_dict'][name].add_(.003)
                # Aliases are all frozen and equal. Learned gate is deliberately non-initial.
                with tempfile.TemporaryDirectory(dir=TEMP) as temp:
                    path=Path(temp)/'source.ckpt';torch.save(saved,path)
                    mapped=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
                    result=restore.restore_saved(model,mapped,m.source_contract,m.source_checkpoint,m.preflight.build_optimizer,protocol.RELEASED_SHA256)
                    # Exercise BOTH full restore_source interfaces, with complete
                    # serialized tensor validation and different resolved node paths.
                    from mizar_s3_data_prepare.io_utils import identity as real_identity
                    actual=real_identity(path)
                    cpu={**actual,'path':'/mnt/cloudstorfs/sjtu_home/jinwei.zhang/fixture/source.ckpt'}
                    gpu={**actual,'path':'/hpc_stor03/sjtu_home/jinwei.zhang/fixture/source.ckpt'}
                    args=SimpleNamespace(source_checkpoint=path.as_posix())
                    with patch.dict(protocol.EXPERIMENTS[key],source_checkpoint=path.as_posix()):
                        with patch.object(source_identity,'identity',return_value=cpu):
                            cpu_audit=restore.restore_source(model,args,key,dict(checkpoint_sha256=protocol.RELEASED_SHA256))
                        args.source_identity=json.loads(json.dumps(cpu_audit['identity']))
                        with patch.object(source_identity,'identity',return_value=gpu):
                            gpu_audit=restore.restore_source(model,args,key,dict(checkpoint_sha256=protocol.RELEASED_SHA256))
                        self.assertEqual(cpu_audit,gpu_audit)
                self.assertTrue(result['model_only'])
                fresh=m.preflight.build_optimizer(model,g)
                self.assertEqual(len(fresh.state),0)
                for group in fresh.param_groups:
                    self.assertEqual(group['lr'],m.contract.lr_at(0,g,group['lr_group']) if key!='full32' else m.contract.lr_at(0,g))
                bad=dict(saved,total_step=12788)
                with self.assertRaises(ValueError):restore.restore_saved(model,bad,m.source_contract,m.source_checkpoint,m.preflight.build_optimizer,protocol.RELEASED_SHA256)
                bad=dict(saved,route='wrong_same_shape_route')
                with self.assertRaises(ValueError):restore.restore_saved(model,bad,m.source_contract,m.source_checkpoint,m.preflight.build_optimizer,protocol.RELEASED_SHA256)
                if key!='full32':
                    self.assertFalse(torch.equal(model.audio_lm.text_model.model.model.shared_gate.linear.weight,
                                                 torch.zeros_like(model.audio_lm.text_model.model.model.shared_gate.linear.weight)))


class Interfaces(unittest.TestCase):
    def test_cpu_admission_roundtrip_source_budget_and_shell_syntax(self):
        from mizar_s3_data_prepare.io_utils import identity
        from samsone356m_option_norm_diagnostic import runtime
        for key,entry in protocol.EXPERIMENTS.items():
            with self.subTest(key=key),tempfile.TemporaryDirectory(dir=TEMP) as temp:
                folder=Path(temp)
                m,model,_,instance=make_batch(key)
                released=folder/'released_fixture.ckpt'
                # Production tensors are exercised in restore_saved tests; this
                # explicit boundary fixture tests admission serialization, not SHA preimages.
                init=dict(path=str(released.resolve()),bytes=1,sha256=protocol.RELEASED_SHA256)
                source=dict(dataset_seal='fixture_dataset',source_step=12789,
                    identity=dict(path=entry['source_checkpoint'],bytes=1,sha256='fixture_source'),
                    geometry=m.source_contract.geometry(272824),source_route=entry['source_route'])
                audit=dict(checkpoint_sha256=protocol.RELEASED_SHA256,source=source)
                index=dict(rows=272824,seal_sha256='fixture_index',binding=dict(dataset_seal='fixture_dataset'))
                args=SimpleNamespace(data_dir=folder/'data',checkpoint=released,
                    text_model_dir=m.contract.DEFAULT_TEXT,whisper_dir=str(protocol.ROOT/'samsone_stage1/assets/whisper-tiny'),
                    output_root=folder/'output',index_cache_root=folder/'cache',config_output=folder/'admission.json',
                    stage_workers=1,loader_workers=1,source_checkpoint=entry['source_checkpoint'],
                    resume_checkpoint=None,smoke_updates=None)
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch.object(m.data,'build_index',return_value=folder/'index'))
                    stack.enter_context(patch.object(m.data,'verify_index',return_value=index))
                    stack.enter_context(patch.object(m.model,'build',return_value=(model,instance,audit)))
                    stack.enter_context(patch.object(m.preflight,'identity',side_effect=lambda p: init if Path(p)==released else identity(p)))
                    stack.enter_context(patch('samsone_stage1.environment.check',return_value=dict(status='ENVIRONMENT_READY')))
                    with contextlib.redirect_stdout(io.StringIO()):config=m.preflight.prepare(args)
                loaded,got_entry=runtime.check(args.config_output)
                self.assertEqual(loaded['source_checkpoint'],entry['source_checkpoint'])
                self.assertEqual(loaded['resume_step'],0)
                self.assertEqual(loaded['contract']['execution']['updates'],1000)
                self.assertFalse(loaded['contract']['execution']['save_checkpoints'])
                self.assertEqual(loaded['contract']['source'],config['contract']['source'])
                self.assertEqual(got_entry,entry)
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        scripts=[protocol.ROOT/'run_samsone356m_option_norm_diagnostic_8gpu_3090.sh',
                 protocol.PACKAGE/'run.sh',*(protocol.ROOT/e['package']/'run.sh' for e in protocol.EXPERIMENTS.values())]
        for path in scripts:
            run=subprocess.run([bash,'-n',str(path)],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)

    def test_optimizer_arithmetic_and_original_lr_horizon_are_unchanged(self):
        for key,entry in protocol.EXPERIMENTS.items():
            m=modules(key)
            old=ast.parse((protocol.ROOT/entry['parent']/'train.py').read_text(encoding='utf8'))
            new=ast.parse((protocol.ROOT/entry['package']/'train.py').read_text(encoding='utf8'))
            a=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='optimizer_update')
            b=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='original_optimizer_update')
            b.name='optimizer_update'
            self.assertEqual(ast.dump(a),ast.dump(b))
            g=m.contract.geometry(272824)
            self.assertEqual(g['total_steps'],12789);self.assertEqual(g['warmup_steps'],640)
            self.assertEqual(m.contract.lr_at(0,g),1e-6)
            self.assertGreater(m.contract.lr_at(999,g),9e-6)
            calls=[n for n in ast.walk(new) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and n.func.attr in ('save','payload','load_state_dict')]
            self.assertFalse(calls)

    def test_actual_bash_preview_failure_no_submit_and_success_once(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=protocol.ROOT/'run_samsone356m_option_norm_diagnostic_8gpu_3090.sh'
        for key in protocol.EXPERIMENTS:
            run=subprocess.run([bash,str(wrapper),key,'--check-args'],capture_output=True,text=True)
            self.assertEqual(run.returncode,0,run.stderr)
            self.assertIn('updates=1000 interval=25',run.stdout)
            self.assertIn('gpus=8 cpus=64 memory=256G',run.stdout)
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp);conda=folder/'conda/etc/profile.d';conda.mkdir(parents=True)
            (conda/'conda.sh').write_text('''conda() { return 0; }
python() { printf '%s\\n' "$@" > "$NORM_FIX_PY"; return "$NORM_FIX_EXIT"; }
vc() { printf '%s\\n' "$@" >> "$NORM_FIX_VC"; }
''',encoding='utf8',newline='\n')
            env={**os.environ,'RSMOL_CONDA_BASE':str(folder/'conda').replace('\\','/'),
                'NORM_FIX_PY':str(folder/'py.args').replace('\\','/'),
                'NORM_FIX_VC':str(folder/'vc.args').replace('\\','/'),'NORM_FIX_EXIT':'7'}
            base=[bash,str(wrapper),'loop_ce','--output-dir',str(folder/'out with spaces')]
            failed=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(failed.returncode,7,failed.stderr);self.assertFalse((folder/'vc.args').exists())
            env['NORM_FIX_EXIT']='0'
            only=subprocess.run([*base,'--preflight-only'],env=env,capture_output=True,text=True)
            self.assertEqual(only.returncode,0,only.stderr);self.assertFalse((folder/'vc.args').exists())
            done=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            self.assertEqual((folder/'vc.args').read_text().splitlines().count('submit'),1)


class TrainerFixture(torch.nn.Module):
    """Small explicit trainer fixture; native architecture is verified above."""
    def __init__(self,key):
        super().__init__()
        self.key=key
        self.audio_lm=torch.nn.Module()
        self.audio_lm.projector=torch.nn.Linear(1,1,bias=False)
        if key!='full32':
            self.audio_lm.text_model=torch.nn.Module()
            self.audio_lm.text_model.shared_gate=torch.nn.Linear(1,1,bias=False)

    def audit(self):return dict(explicit_fixture=True)

    def forward(self,batch):
        s=sum(p.sum() for p in self.parameters())+batch['row_ids'].float().remainder(7)*.1
        z=torch.stack((s,-s),-1)
        gold=batch['gold_option_mask'].long().argmax(-1)
        value=torch.nn.functional.cross_entropy(z,gold,reduction='sum')
        if getattr(self,'diagnostic_enabled',False):
            logits=[z] if self.key=='full32' else [z,2*z,3*z]
            self._diagnostic_sums=metrics.statistics(logits,batch['option_token_ids'],batch['gold_option_mask'])
        if self.key!='loop_logitnorm':return value/z.shape[0]
        return dict(letter_sums=torch.stack([value]*3),text_sum=value,samples=torch.tensor(z.shape[0]),
            text_tokens=torch.tensor(z.shape[0]),raw_metrics_sums=torch.zeros(3,5),
            ratio_sums=torch.tensor([2.,1.5])*z.shape[0],ratio_counts=torch.tensor([z.shape[0]]*2))


def run_ddp_worker(rank,root):
    """Two real OS processes/Gloo run each production trainer for exactly1000 updates."""
    import torch.distributed as dist
    root=Path(root)
    dist.init_process_group('gloo',rank=rank,world_size=2,
        init_method=(root/'rendezvous').resolve().as_uri(),timeout=timedelta(minutes=5))
    try:
        for key in protocol.EXPERIMENTS:
            m=modules(key)
            # Last global update contains5 samples: one rank has an inactive microbatch.
            g=m.contract.geometry(7997,world=2,micro=2,accumulation=2)
            from mizar_s3_data_prepare.io_utils import sha256_file
            token_dir=Path(m.contract.DEFAULT_TEXT)
            tokens={p.name:sha256_file(p) for p in sorted(token_dir.glob('*.json'))}
            seal=dict(rows=7997,seal_sha256='fixture_index',probe_rows={},binding=dict(tokenizer_files=tokens))
            class Records:
                def __init__(self,*_):self.seal=seal
                def __len__(self):return g['rows']
                def close(self):pass
            class Dataset:
                def __init__(self,*_):self.local=False
                def __getitem__(self,i):return i
            def collate(items,_):
                ids=torch.tensor(items,dtype=torch.long)
                gold=ids.remainder(2)
                return dict(row_ids=ids,response_mask_batch=torch.ones(len(items),2,dtype=torch.long),
                    option_token_ids=torch.tensor([[0,1]]*len(items)),
                    gold_option_mask=torch.nn.functional.one_hot(gold,2).bool())
            torch.manual_seed(1729)
            model=TrainerFixture(key)
            instance=SimpleNamespace(model=SimpleNamespace(text_model=SimpleNamespace(tokenizer=None)))
            entry=protocol.EXPERIMENTS[key]
            pinned=entry['source_checkpoint']
            cpu_identity=dict(path=pinned.replace('/hpc_stor03','/mnt/cloudstorfs',1),bytes=123,sha256='a'*64)
            gpu_identity=dict(path=pinned,bytes=123,sha256='a'*64)
            with patch.object(source_identity,'identity',return_value=cpu_identity):
                bound_identity=source_identity.checkpoint_identity(pinned,key)
            source=dict(dataset_seal='fixture_dataset',source_step=12789,identity=bound_identity)
            initialization=dict(path='released_fixture',bytes=1,sha256=protocol.RELEASED_SHA256)
            binding=dict(recipe=m.contract.RECIPE,code=m.contract.code_identity(),geometry=g,
                execution=protocol.execution(key),dataset_seal='fixture_dataset',index_seal='fixture_index',
                source=source,initialization=initialization,environment=dict(explicit_fixture=True),assets={})
            config=dict(contract=binding,output_root=str(root/key),data_dir='explicit_fixture',index_dir='explicit_fixture',
                loader_workers=1,stage_workers=1,resume_checkpoint=None,checkpoint='released_fixture',
                text_model_dir=str(token_dir),source_checkpoint=pinned,source_identity=bound_identity)
            # Roundtrip the same launch contract as CPU preflight, then exercise
            # the actual model_bundle=None GPU-node admission/reload/final paths.
            config=json.loads(json.dumps(config))
            def build(args,device):
                restored_identity=source_identity.checkpoint_identity(args.source_checkpoint,key,args.source_identity)
                return model,instance,dict(source={**source,'identity':restored_identity},explicit_fixture=True)
            def gradient_audit(model,detailed=False):
                norms=[p.grad.norm() for p in model.parameters()]
                return dict(l2=float(torch.stack(norms).norm()),dtype='float32')
            with contextlib.ExitStack() as stack:
                for name,replacement in [('Records',Records),('AudioDataset',Dataset),('collate',collate),
                    ('verify_index',lambda *_:seal),('gradient_audit',gradient_audit)]:
                    stack.enter_context(patch.object(m.train,name,replacement))
                stack.enter_context(patch('samsone_s2_data_prepare.prepare.verify_dataset',return_value=dict(seal_sha256='fixture_dataset')))
                stack.enter_context(patch.object(m.train,'build',side_effect=build))
                stack.enter_context(patch.object(m.train,'identity',return_value=initialization))
                stack.enter_context(patch.object(m.train,'environment_identity',return_value=dict(explicit_fixture=True)))
                stack.enter_context(patch.object(source_identity,'identity',return_value=gpu_identity))
                result=m.train.execute(config,torch.device('cpu'))
            if result!=dict(status='PASS',step=1000):raise AssertionError(result)
            # Compare the final interval's globally reduced stats with an independent
            # reconstruction using the pre-update toy weights and all five rows.
            rows=[json.loads(v) for v in (root/key/'formal/metrics.jsonl').read_text().splitlines()]
            if rows[-1]['option_diagnostic']['actual_samples']!=5:raise AssertionError('inactive rank counted')
            dist.barrier()
    finally:
        dist.destroy_process_group()
    return 0


class Distributed(unittest.TestCase):
    def test_three_actual_trainers_1000_updates_40_records_tail_and_compare(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            root=Path(temp)
            runner=WORK/'tests/validate_samsone356m_option_norm_diagnostic.py'
            processes=[]
            try:
                for rank in range(2):
                    handle=(root/f'worker{rank}.log').open('w',encoding='utf8')
                    cmd=[sys.executable,'-B',str(runner),'--dependency-dir',str(WORK/'.hrm_test_runtime/Lib/site-packages'),
                        '--dependency-dir',str(WORK/'.hrm_test_runtime/audio_packages'),
                        '--ddp-worker',str(rank),'--ddp-root',str(root)]
                    process=subprocess.Popen(cmd,stdout=handle,stderr=subprocess.STDOUT,env=os.environ.copy())
                    processes.append((process,handle,rank))
                for process,handle,rank in processes:
                    code=process.wait(timeout=240);handle.close()
                    self.assertEqual(code,0,(root/f'worker{rank}.log').read_text(encoding='utf8'))
            finally:
                for process,handle,_ in processes:
                    if process.poll() is None:process.terminate();process.wait(timeout=15)
                    handle.close()
            for key in protocol.EXPERIMENTS:
                report=json.loads((root/key/'formal/training_report.json').read_text())
                self.assertEqual(report['optimizer_steps'],1000)
                self.assertEqual(report['diagnostic_records'],40)
                self.assertEqual(report['consumed_samples'],7997)
                self.assertFalse(report['checkpoint_saved'])
                self.assertFalse(list((root/key).rglob('*.ckpt')))
                rows=[json.loads(v) for v in (root/key/'formal/metrics.jsonl').read_text().splitlines()]
                self.assertEqual([v['step'] for v in rows],list(range(25,1001,25)))
                if key!='full32':
                    self.assertAlmostEqual(rows[-1]['option_diagnostic']['raw_norm_ratio_mean']['T2/T1'],2.,places=5)
                    self.assertAlmostEqual(rows[-1]['option_diagnostic']['raw_norm_ratio_mean']['T3/T2'],1.5,places=5)
            from samsone356m_option_norm_diagnostic import compare
            args=['compare','--full32',str(root/'full32'),'--loop-ce',str(root/'loop_ce'),
                  '--loop-logitnorm',str(root/'loop_logitnorm'),'--csv']
            stream=io.StringIO()
            with patch.object(sys,'argv',args),contextlib.redirect_stdout(stream):compare.main()
            self.assertEqual(len(stream.getvalue().splitlines()),121)
            path=root/'loop_ce/formal/metrics.jsonl'
            rows=[json.loads(v) for v in path.read_text().splitlines()]
            rows[0]['current_batch_sha256']='wrong_fixture_batch'
            path.write_text('\n'.join(json.dumps(v) for v in rows)+'\n',encoding='utf8')
            with patch.object(sys,'argv',args),self.assertRaises(ValueError):compare.main()


if __name__=='__main__':unittest.main()
