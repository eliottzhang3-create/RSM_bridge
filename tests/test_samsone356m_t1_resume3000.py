"""Full-state T1 continuation; original text and mandatory staging before training."""
import copy
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from build_samsone356m_t1_resume3000 import NAME,PACKAGE,SOURCE,DELIVERY,WRAPPER,PREFIX
from test_samsone356m_s2_full_finetune import tiny_bundle as native_bundle,tokenizer_files
from test_samsone356m_direct_s2_ablation import published_fixture,fixture
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone_spri_nonloop_gradient_reference import batch

ROOT=Path(__file__).resolve().parents[1]
for n in ('contract','model','data','optimization','checkpoint','preflight','train','smoke','staging','transition'):
    globals()[n]=importlib.import_module(NAME+'.'+n)
oldc=importlib.import_module(SOURCE+'.contract');oldd=importlib.import_module(SOURCE+'.data')
oldcp=importlib.import_module(SOURCE+'.checkpoint');oldt=importlib.import_module(SOURCE+'.train')


def constructor(args,**kw):
    from samsone_stage1.runtime import load_checkpoint
    native,instance,audit=native_bundle(args.text_model_dir,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    load_checkpoint(native,args.checkpoint)
    return instance,dict(audit,checkpoint_sha256=contract.identity(args.checkpoint)['sha256'])


def bundle(text,path):
    init=importlib.import_module(NAME+'.initialization')
    with patch.object(init,'construct',side_effect=constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
        return model.build(SimpleNamespace(text_model_dir=str(text),checkpoint=path),torch.device('cpu'))


def equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


def fixture_geometry():
    g=contract.geometry(65,2,4,4);g['checkpoint_steps']=list(range(1,g['total_steps']+1));return g


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='t1-resume-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)
    def setup_source(self,actual_worker=False):
        f=fixture(self.folder/'fixture',65);g=fixture_geometry()
        for p in (patch.object(contract,'SOURCE_STEP',4),patch.object(contract,'geometry',side_effect=lambda rows:g.copy()),
                patch.object(preflight,'geometry',side_effect=lambda rows:g.copy())):
            p.start();self.addCleanup(p.stop)
        published=self.folder/'published.ckpt';published_fixture(self.text,published)
        p=patch.object(contract,'PUBLISHED_SHA256',contract.identity(published)['sha256']);p.start();self.addCleanup(p.stop)
        old_index=oldd.build_index(f.output,self.text,self.folder/'oldcache');old_seal=oldd.verify_index(old_index)
        args=SimpleNamespace(data_dir=f.output,checkpoint=published,text_model_dir=str(self.text),whisper_dir=str(common.WHISPER_CONFIG_DIR),
            output_root=self.folder/'continued',index_cache_root=self.folder/'cache',source_index_cache_root=self.folder/'oldcache',
            config_output=self.folder/'admission.json',resume_checkpoint=None,stage_workers=2,loader_workers=2,job_memory_gib=256)
        binding=transition.source_binding(args,old_seal,preflight.environment_identity())
        source_root=self.folder/'source';source_path=source_root/'formal/checkpoints/model--step-4.ckpt'
        args.source_checkpoint=source_path
        if actual_worker:
            source_config=dict(contract=binding,index_dir=str(old_index),data_dir=str(f.output),text_model_dir=str(self.text),
                output_root=str(source_root),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,
                test_published_checkpoint=str(published))
            self.launch(source_config,mode='source',stop=4)
        else:
            wrapped,_,_=bundle(self.text,published);opt=optimization.build_optimizer(wrapped,g)
            with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
                for step in range(4):
                    optimization.optimizer_update(LocalDDP(wrapped),[batch([10,20,30,0])],[True],opt,torch.device('cpu'),collective=collective)
                    optimization.set_lrs(opt,step+1,g)
            states=[]
            for rank in range(2):
                torch.manual_seed(4321+rank);states.append(checkpoint.rng_state(torch.device('cpu')))
            saved=oldcp.payload(wrapped,opt,binding,4,states,model.frozen_digest(wrapped))
            source_path.parent.mkdir(parents=True);torch.save(saved,source_path)
        self.args=args;self.g=g;return f,args,torch.load(source_path,weights_only=True)
    def admit(self,args):
        init=importlib.import_module(NAME+'.initialization')
        with patch.object(init,'construct',side_effect=constructor):return preflight.prepare(args)
    def test_production_identity_range_lr_and_source_cursor(self):
        self.assertEqual((contract.SCHEMA,contract.SOURCE_STEP),(499,3000))
        self.assertEqual(contract.TRACE,tuple(range(32)))
        self.assertEqual((contract.RECIPE['memory_slots'],contract.RECIPE['router_count']),(0,0))
        g=contract.geometry(272824);self.assertEqual(contract.cursor(3000,g),(1,868))
        self.assertEqual(g['total_steps']-3000,1264)
        self.assertEqual(2*g['rows']-transition.consumed_rows(3000,g),161720)
        for i in range(4265):self.assertEqual(contract.lrs_at(i,g),oldc.lrs_at(i,g))
        self.assertEqual(len(contract.PEAKS),4)
        for n in ('model.py','initialization.py','optimization.py','native_text.py','native_preprocessing.py'):
            self.assertEqual((PACKAGE/n).read_bytes(),(contract.SOURCE_PACKAGE/n).read_bytes(),n)
    def test_original_index_exact_tokens_labels_seal_no_audio_scan_or_manifest_write(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=fixture(self.folder/'fixture',9);before={p:p.read_bytes() for p in f.output.iterdir() if p.is_file()}
        with patch.object(AudioAuditor,'stat',side_effect=AssertionError('no CPU audio stat')),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no decode')):
            index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        wrapped,instance,_=native_bundle(self.text);dataset=data.AudioDataset(records,instance)
        for i,row in enumerate(iter_rows(f.output/'train.json')):
            expected=oldd.encode_record(row,oldd.text_dataset(self.tokenizer))
            for epoch in (0,1):
                actual=data.select_view(records[i],epoch)
                for k in ('pre','post','response','metadata_sha256'):self.assertEqual(actual[k],expected[k])
        self.assertEqual(records.seal['option_order_audit']['changed_rows'],0)
        self.assertEqual(records.seal['option_order_audit']['identity_rows'],9)
        for p,b in before.items():self.assertEqual(p.read_bytes(),b)
        self.assertEqual(data.build_index(f.output,self.text,self.folder/'cache'),index)
        for e in (-1,2,True):
            with self.assertRaises(ValueError):dataset.set_epoch(e)
    def test_full_source_state_restore_preserves_moments_lr_and_rank_rng(self):
        f,args,saved=self.setup_source();config=self.admit(args)
        wrapped,_,_=bundle(self.text,args.checkpoint);opt=optimization.build_optimizer(wrapped,self.g)
        step,rng=transition.load_source(config,wrapped,opt,1)
        self.assertEqual(step,4);equal(saved['state_dict'],wrapped.state_dict());equal(saved['optimizer'],opt.state_dict())
        equal(rng,saved['random_state_by_rank'][1]);checkpoint.restore_rng(rng,torch.device('cpu'))
        equal(rng,checkpoint.rng_state(torch.device('cpu')))
        self.assertEqual(config['resume_step'],4);self.assertEqual(config['contract']['continuation']['remaining_rows'],33)
        self.assertTrue(opt.state);self.assertTrue(all(float(s['step'])==4 for s in opt.state.values()))
        self.assertTrue(all(group['lr']==contract.lr_at(4,self.g,group['role']) for group in opt.param_groups))
    def test_bad_source_recipe_schema_cursor_named_adam_lr_rng_and_alias_rejected(self):
        f,args,saved=self.setup_source();wrapped,_,_=bundle(self.text,args.checkpoint)
        opt=optimization.build_optimizer(wrapped,self.g);binding=saved['contract']
        for mutate in (lambda x:x.update(schema_version=494),lambda x:x.update(total_step=3),
                lambda x:x['contract']['recipe'].update(seed=2026),lambda x:x['contract'].update(code='bad'),
                lambda x:x['contract'].update(dataset_seal='other'),lambda x:x['scheduler']['next_lrs'].update(lm_decay=1.),
                lambda x:x['optimizer']['state'].pop(next(iter(x['optimizer']['state']))),
                lambda x:x['optimizer']['param_groups'].reverse(),
                lambda x:x['random_state_by_rank'].pop(),lambda x:x.update(cursor=[0,4]),
                lambda x:x['state_dict'].pop('audio_lm.text_model.model.lm_head.weight')):
            bad=copy.deepcopy(saved);mutate(bad)
            with self.assertRaises(ValueError):transition.validate_source(bad,wrapped,opt,binding)
    def test_explicit_older_source_allowed_original_root_and_foreign_target_resume_rejected(self):
        f,args,saved=self.setup_source()
        newer=args.source_checkpoint.with_name('model--step-6.ckpt');newer.write_bytes(b'existing newer source marker')
        config=self.admit(args);self.assertEqual(config['source_step'],4)
        args.output_root=args.source_checkpoint.parent.parent.parent
        with self.assertRaisesRegex(ValueError,'separate output'):self.admit(args)
        args.output_root=args.source_checkpoint.parent.parent.parent/'branch-inside-source'
        with self.assertRaisesRegex(ValueError,'separate output'):self.admit(args)
        args.output_root=self.folder/'new-output';args.resume_checkpoint=args.source_checkpoint
        with self.assertRaisesRegex(ValueError,'original outer'):self.admit(args)
    def test_source_changed_after_admission_rejected_before_restore(self):
        f,args,saved=self.setup_source();config=self.admit(args)
        wrapped,_,_=bundle(self.text,args.checkpoint);opt=optimization.build_optimizer(wrapped,self.g)
        args.source_checkpoint.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'source changed'):transition.load_source(config,wrapped,opt,0)
    def test_probe_restores_learned_optimizer_model_rng_and_epoch(self):
        f,args,saved=self.setup_source();config=self.admit(args)
        wrapped,instance,_=bundle(self.text,args.checkpoint);opt=optimization.build_optimizer(wrapped,self.g)
        step,rng=transition.load_source(config,wrapped,opt,0);checkpoint.restore_rng(rng,torch.device('cpu'))
        records=data.Records(config['index_dir']);self.addCleanup(records.close);dataset=data.AudioDataset(records,instance)
        before=smoke.cpu_copy(dict(model=wrapped.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
            result=smoke.node_smoke(LocalDDP(wrapped),dataset,self.tokenizer,self.g,torch.device('cpu'),collective,opt,step)
        self.assertTrue(result['model_optimizer_rng_epoch_restored']);self.assertEqual(dataset.epoch,0)
        equal(before,dict(model=wrapped.state_dict(),optimizer=opt.state_dict(),rng=checkpoint.rng_state(torch.device('cpu'))))
    def test_source_prefix_journal_recovery_no_fabricated_history(self):
        p=self.folder/'metrics.jsonl';checkpoint.recover_metrics(p,3000,3000)
        with self.assertRaises(ValueError):checkpoint.recover_metrics(p,3001,3000)
        p.write_text('{"step":3001}\n{"step":3002}\n{"step":',encoding='utf-8')
        checkpoint.recover_metrics(p,3001,3000)
        self.assertEqual(p.read_text(),'{"step":3001}\n');self.assertTrue(list(self.folder.glob('*.bak')))
    def test_raw_staging_prefix_bytes_capacity_owner(self):
        from pathlib import PurePosixPath
        class SafePath(PurePosixPath):
            def is_symlink(self):return False
            def resolve(self):return self
        with patch.object(staging,'Path',SafePath):
            self.assertEqual(str(staging.validate_root('/dev/shm/'+PREFIX+'job')),'/dev/shm/'+PREFIX+'job')
            with self.assertRaises(ValueError):staging.validate_root('/dev/shm/samsone356m_t1_s2_old')
        f=fixture(self.folder/'fixture',9);records=data.Records(data.build_index(f.output,self.text,self.folder/'cache'));self.addCleanup(records.close)
        root=self.folder/'raw'
        with patch.object(staging,'validate_root',lambda p:Path(p)),patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)),patch.object(staging,'remaining_memory',return_value=None):
            st=staging.Stager(records,root,'owner',2);st.thread.join();st.close();self.assertTrue(st.complete);self.assertIsNone(st.error)
            for path in st.entries:self.assertEqual(Path(path).read_bytes(),(root/staging.local_name(path)).read_bytes())
            with self.assertRaises(ValueError):staging.cleanup(root,'wrong')
            staging.cleanup(root,'owner')
    def test_failed_staging_blocks_model_and_optimizer_before_training(self):
        f,args,saved=self.setup_source();config=self.admit(args);closed=[]
        class Failed:
            error='copy failed';complete=False
            thread=SimpleNamespace(join=lambda:None)
            def __init__(self,*a):pass
            def close(self):closed.append(True)
        with patch.object(train.dist,'get_rank',return_value=0),patch.object(train.dist,'get_world_size',return_value=2),patch.object(train,'collective',side_effect=lambda label,fn:fn()),patch.object(train,'Stager',Failed),patch.object(train,'build',side_effect=AssertionError('no model before ready')):
            with self.assertRaisesRegex(RuntimeError,'staging failed before training'):
                train.execute(config,torch.device('cpu'),stage_root=self.folder/'stage',stage_token='owner',model_bundle=object())
        self.assertEqual(closed,[True])
    def launch(self,config,mode='target',stop=None):
        path=self.folder/f'config-{time.time_ns()}.json';path.write_text(json.dumps(config),encoding='utf-8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),
            'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                cmd=[sys.executable,'-B',str(ROOT/'tests/samsone356m_t1_resume3000_cpu_worker.py'),str(path),mode,str(stop or 0)]
                processes.append(subprocess.Popen(cmd,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for proc,(_,log) in zip(processes,streams):self.assertEqual(proc.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-20000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()
    def test_real_original_gloo_producer_full_migration_staging_and_target_resume(self):
        f,args,source=self.setup_source(actual_worker=True);config=self.admit(args)
        config['test_published_checkpoint']=str(args.checkpoint)
        config['test_geometry']=self.g;config['test_source_step']=4
        self.launch(config)
        run=Path(config['output_root'])/'formal'
        migrated=torch.load(run/'checkpoints/model--step-4.ckpt',weights_only=True)
        for key in ('state_dict','optimizer','random_state_by_rank'):equal(source[key],migrated[key])
        final=torch.load(run/'checkpoints/model--step-6.ckpt',weights_only=True)
        report=json.loads((run/'training_report.json').read_text())
        self.assertEqual((report['optimizer_steps'],report['continuation_rows'],report['new_rows_since_this_attempt']),(6,33,33))
        self.assertEqual(report['history_rows_from_source_cursor'],97)
        metrics=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
        self.assertEqual([x['step'] for x in metrics],[5,6]);self.assertTrue(all(x['option_order']=='original' and x['audio_read_mode']=='local' for x in metrics))
        split=dict(config,output_root=str(self.folder/'split'));self.launch(split,stop=5)
        path=Path(split['output_root'])/'formal/checkpoints/model--step-5.ckpt'
        split.update(resume_checkpoint=str(path),resume_step=5,resume_identity=contract.identity(path));self.launch(split)
        actual=torch.load(Path(split['output_root'])/'formal/checkpoints/model--step-6.ckpt',weights_only=True)
        for n,v in final['state_dict'].items():torch.testing.assert_close(v,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
        for k,values in final['optimizer']['state'].items():
            for n,v in values.items():torch.testing.assert_close(v,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)
    def test_actual_bash_cpu_gate_one_submit_and_default_source(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        preview=subprocess.run([bash,str(WRAPPER),'--check-args'],capture_output=True,text=True)
        self.assertEqual(preview.returncode,0,preview.stderr)
        for s in ('schema=499','source_step=3000','preserve_Adam_LR_RNG_cursor stage_all_before_training','physical32 logical32 slots0 routers0 params0',contract.DEFAULT_SOURCE):self.assertIn(s,preview.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True);conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'vc.txt';env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),WRAPPER.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        tokens=capture.read_text().splitlines();self.assertEqual(tokens.count('submit'),1)
        for key,value in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(tokens[tokens.index(key)+1],value)
    def test_gpu_wrapper_failure_cleans_owned_staging(self):
        import test_samsone356m_direct_s2_ablation as inherited
        with patch.object(inherited,'contract',contract,create=True),patch.object(inherited,'PACKAGE',NAME,create=True):
            inherited.CommonTests.test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self)
