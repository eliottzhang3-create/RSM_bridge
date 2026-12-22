"""Four isolated S2 experiments; real tiny32/tokenizer/WAV/DDP, no remote assets."""
import copy
import importlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from build_samsone356m_epoch2_ablation import VARIANTS
import test_samsone356m_direct_s2_ablation as native_tests
import test_samsone356m_mesh_core_range as mesh_tests
from test_samsone356m_s2_full_finetune import tokenizer_files
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone_spri_nonloop_gradient_reference import batch

ROOT=Path(__file__).resolve().parents[1]


def configure(key):
    global VARIANT,CFG,PACKAGE,source,contract,model,data,optimization,checkpoint,train,smoke,staging
    VARIANT=key;CFG=VARIANTS[key];PACKAGE=CFG['package']
    source=mesh_tests if CFG['mesh'] else native_tests
    for name in ('contract','model','data','optimization','checkpoint','preflight','train','staging','smoke'):
        module=importlib.import_module(PACKAGE+'.'+name);globals()[name]=module;setattr(source,name,module)
    source.PACKAGE=PACKAGE
    source.VARIANT='l14_24' if CFG['mesh'] else 'native'
    if CFG['mesh']:
        source.recurrent=importlib.import_module(PACKAGE+'.recurrent')
        source.EXPECTED_START,source.EXPECTED_END,source.EXPECTED_SCHEMA=14,24,CFG['schema']


def tiny_bundle(text):return source.tiny_bundle(text)
def build_fixture_bundle(text,path):return source.build_fixture_bundle(text,path)


class NewTests:
    def test_exact_recipe_lr_seed_sampling_and_parent_algorithms(self):
        parent=importlib.import_module(CFG['parent']+'.contract')
        pt=importlib.import_module(CFG['parent']+'.train')
        self.assertEqual(contract.SCHEMA,CFG['schema']);self.assertEqual(contract.SEED,CFG['seed'])
        self.assertEqual(contract.RECIPE['seed'],CFG['seed'])
        self.assertEqual(contract.RECIPE['experiment_id'],VARIANT.upper())
        self.assertEqual(contract.PEAKS,parent.PEAKS);self.assertEqual(contract.DECAYS,parent.DECAYS)
        g=contract.geometry(272824);self.assertEqual(g,parent.geometry(272824))
        for i in range(g['total_steps']+1):self.assertEqual(contract.lrs_at(i,g),parent.lrs_at(i,g))
        for epoch in range(2):
            order=train.epoch_order(257,epoch)
            expected=torch.randperm(257,generator=torch.Generator().manual_seed(CFG['seed']+epoch)).tolist()
            self.assertEqual(order,expected)
            if CFG['seed']==1234:self.assertEqual(order,pt.epoch_order(257,epoch))
            else:self.assertNotEqual(order,pt.epoch_order(257,epoch))
            self.assertEqual(sorted(order),list(range(257)))
        for name in ('model.py','initialization.py','optimization.py','checkpoint.py','native_text.py','native_preprocessing.py'):
            self.assertEqual((contract.PACKAGE/name).read_bytes(),(parent.PACKAGE/name).read_bytes(),name)
        if CFG['mesh']:self.assertEqual((contract.PACKAGE/'recurrent.py').read_bytes(),(parent.PACKAGE/'recurrent.py').read_bytes())
        if not CFG['permute']:
            for name in ('data.py','train.py','smoke.py'):self.assertEqual((contract.PACKAGE/name).read_bytes(),(parent.PACKAGE/name).read_bytes(),name)

    def test_two_epoch_views_original_tokens_gold_mapping_audio_and_sealed_source_preserved(self):
        from mizar_s3_data_prepare.io_utils import iter_rows
        f=source.fixture(self.folder,9)
        original_files={p.relative_to(f.output):p.read_bytes() for p in f.output.rglob('*') if p.is_file()}
        index=data.build_index(f.output,self.text,self.folder/'new-cache');seal=data.verify_index(index)
        records=data.Records(index);self.addCleanup(records.close)
        parent=importlib.import_module(CFG['parent']+'.data')
        parent_records=parent.Records(parent.build_index(f.output,self.text,self.folder/'parent-cache'));self.addCleanup(parent_records.close)
        rows=list(iter_rows(f.output/'train.json'));text=data.text_dataset(self.tokenizer)
        dataset=data.AudioDataset(records,tiny_bundle(self.text)[1])
        gold_counts=[0]*4;changed=0
        for i,row in enumerate(rows):
            item=records[i];original=parent_records[i]
            self.assertEqual({k:v for k,v in item.items() if k!='epoch2'},original)
            if CFG['permute']:
                views=importlib.import_module(PACKAGE+'.epoch_views')
                derived,plan=views.permute_record(row,seal['binding']['dataset_seal'])
                self.assertEqual(plan['new_to_old'][derived['gold_option_index']],row['gold_option_index'])
                self.assertEqual(derived['choices'][derived['gold_option_index']],row['choices'][row['gold_option_index']])
                self.assertEqual(derived['answer'][derived['answer'].index(')')+1:],row['answer'][row['answer'].index(')')+1:])
                self.assertEqual(item['epoch2'],data.encode_record(derived,text))
                for epoch,expected in ((0,original),(1,item['epoch2'])):
                    dataset.set_epoch(epoch);actual,features=dataset[i]
                    for field in ('pre','post','response','metadata_sha256'):self.assertEqual(actual[field],expected[field])
                    self.assertEqual(actual['path'],original['path']);self.assertEqual(actual['stat'],original['stat'])
                gold_counts[derived['gold_option_index']]+=1;changed+=plan['new_to_old']!=[0,1,2,3]
            else:
                self.assertNotIn('epoch2',item)
                self.assertEqual(dataset[i][0],original)
        if CFG['permute']:
            self.assertEqual(seal['permutation_audit']['changed_rows'],changed)
            self.assertEqual(seal['permutation_audit']['epoch2_gold_counts'],gold_counts)
            self.assertEqual(sum(seal['permutation_audit']['permutation_counts'].values()),len(rows))
            self.assertEqual(seal['max_sequence_tokens'],max(seal['epoch_max_sequence_tokens']))
            self.assertEqual(len(list(iter_rows(index/'permutation_plan.jsonl'))),len(rows))
            self.assertEqual(data.build_index(f.output,self.text,self.folder/'new-cache'),index)
        for p,value in original_files.items():self.assertEqual((f.output/p).read_bytes(),value)

    def test_permutation_independent_of_rng_threads_duplicate_content_and_all24(self):
        if not CFG['permute']:
            self.assertFalse((contract.PACKAGE/'epoch_views.py').exists());return
        from concurrent.futures import ThreadPoolExecutor
        from itertools import permutations
        views=importlib.import_module(PACKAGE+'.epoch_views')
        expected={views.permutation(str(i),'fixed-seal') for i in range(2048)}
        self.assertEqual(expected,set(permutations(range(4))))
        state=torch.get_rng_state().clone();py=random.getstate()
        keys=list(map(str,range(100)))
        a=[views.permutation(k,'fixed-seal') for k in keys]
        with ThreadPoolExecutor(max_workers=4) as pool:b=list(pool.map(lambda k:views.permutation(k,'fixed-seal'),keys))
        self.assertEqual(a,b);self.assertTrue(torch.equal(state,torch.get_rng_state()));self.assertEqual(py,random.getstate())
        self.assertNotEqual(a,[views.permutation(k,'other-seal') for k in keys])
        f=source.fixture(self.folder,9)
        from mizar_s3_data_prepare.io_utils import iter_rows
        row=next(iter(iter_rows(f.output/'train.json')))
        row['choices']=['same text']*4;row['gold_option_index']=2;row['gold_letter']='c';row['gold_choice']='same text'
        row['input']=row['question']+' '+' '.join(c+') same text' for c in 'abcd');row['answer']='c) same text'
        for i in range(32):
            row['sample_key']='duplicate-'+str(i);result,audit=views.permute_record(row,'fixed-seal')
            self.assertEqual(audit['new_to_old'][result['gold_option_index']],2)
            self.assertEqual(result['answer'],'abcd'[result['gold_option_index']]+') same text')
        bad=copy.deepcopy(row);bad['answer']='a) same text'
        with self.assertRaises(ValueError):views.permute_record(bad,'fixed-seal')

    def test_index_policy_corruption_and_epoch_bounds_rejected(self):
        f=source.fixture(self.folder,9);index=data.build_index(f.output,self.text,self.folder/'cache')
        if CFG['permute']:
            records=data.Records(index);self.addCleanup(records.close);dataset=data.AudioDataset(records,tiny_bundle(self.text)[1])
            for epoch in (-1,2,True):
                with self.assertRaises(ValueError):dataset.set_epoch(epoch)
            value=json.loads((index/'index.json').read_text(encoding='utf-8'))
            bad=copy.deepcopy(value);bad['binding']['text_view_policy']['permutation_seed']=999
            contract.seal_json(index/'index.json',{k:v for k,v in bad.items() if k!='seal_sha256'})
            with self.assertRaises(ValueError):data.verify_index(index)
            (index/'index.json').write_text(json.dumps(value),encoding='utf-8')
            with (index/'permutation_plan.jsonl').open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):data.verify_index(index)
        else:
            with (index/'records.jsonl').open('ab') as stream:stream.write(b'changed')
            with self.assertRaises(ValueError):data.verify_index(index)

    def test_longest_view_smoke_restores_epoch_model_rng_and_fresh_moments(self):
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,4)
        class Dataset:
            epoch=0;epochs=[];records=SimpleNamespace(seal={'longest_row':0,'longest_epoch':1})
            def set_epoch(self,epoch):self.epoch=epoch
            def __getitem__(self,index):
                self.epochs.append(self.epoch)
                return {'pre':[],'post':[10,20,0],'response':[0,1,1]}, {'input_features':torch.ones(1,50,384)*.2}
        dataset=Dataset();before={n:v.clone() for n,v in wrapped.state_dict().items()};rng=torch.get_rng_state().clone()
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
            result=smoke.node_smoke(LocalDDP(wrapped),dataset,self.tokenizer,g,torch.device('cpu'),collective)
        self.assertTrue(result['state_rng_restored']);self.assertEqual(dataset.epoch,0)
        self.assertEqual(set(dataset.epochs),{1 if CFG['permute'] else 0})
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for name,value in before.items():self.assertTrue(torch.equal(value,wrapped.state_dict()[name]))
        self.assertFalse(optimization.build_optimizer(wrapped,g).state)

    def test_launcher_cpu_failure_zero_submit_and_exactly_one_eight_gpu_submit(self):
        # Existing integration test executes the real copied entry with explicit
        # conda/vc stubs. Its expected architecture differs only for MeSH.
        if CFG['mesh']:mesh_tests.Tests.test_launcher_cpu_failure_zero_submit_and_exactly_one_eight_gpu_submit(self)
        else:native_tests.CommonTests.test_launcher_cpu_failure_zero_submit_and_exactly_one_eight_gpu_submit(self)

    def launch(self,config,stop=None,mode=None):
        path=self.folder/'config.json';path.write_text(json.dumps(dict(config,test_variant=VARIANT)),encoding='utf-8')
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
            'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_epoch2_cpu_worker.py'),str(path)]
                if mode:command.append(mode)
                elif stop is not None:command.append(str(stop))
                processes.append(subprocess.Popen(command,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):
                self.assertEqual(process.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-18000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()


def case(key):
    configure(key)
    cls=type('Tests',(NewTests,unittest.TestCase),{})
    cls.variant='l14_24' if CFG['mesh'] else 'native'
    def setup(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-'+key+'-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)
    cls.setUp=setup
    parent=mesh_tests.Tests if CFG['mesh'] else native_tests.CommonTests
    names=('test_published_hash_race_and_actual_strict_tensor_rejection',
        'test_sealed_s2_original_recording_maps_and_no_audio_admission_or_500_limit',
        'test_cpu_admission_only_published_and_s2_metadata_json_roundtrip',
        'test_microbatch_mean_objective_and_three_curves_not_global_token_ce',
        'test_checkpoint_rejects_foreign_schema_bad_moments_and_named_lr',
        'test_real_two_rank_micro_mean_unequal_target_lengths_and_empty_rank',
        'test_two_epoch_full_trainer_tail_and_mid_epoch_boundary_resume',
        'test_staging_missing_size_raw_bytes_owner_and_source_change',
        'test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error')
    for name in names:setattr(cls,name,getattr(parent,name))
    if CFG['mesh']:
        for name in ('test_published_bf16_complete_load_fresh_routers_and_empty_optimizer',
            'test_actual_range_shared_layers_router_order_and_single_exit_eager_sdpa',
            'test_independent_five_slot_equations_queries_and_full_gradients',
            'test_install_preserves_all_values_parameter_objects_and_exact_router_initialization',
            'test_native_labels_causality_all32_and_router_gradients_frozen_roles',
            'test_production960_meta_inventory_only28830_new_parameters'):
            setattr(cls,name,getattr(mesh_tests.Tests,name))
    else:
        for name in ('test_complete_published_values_objects_and_fresh_four_groups',
            'test_native_labels_causality_all32_gradients_and_no_extra_decoder_modules',
            'test_production960_meta_inventory_zero_added_parameters'):
            setattr(cls,name,getattr(native_tests.CommonTests,name))
        cls.test_original_native32_forward_is_unchanged=native_tests.NativeTests.test_original_native32_forward_is_unchanged
    return cls
