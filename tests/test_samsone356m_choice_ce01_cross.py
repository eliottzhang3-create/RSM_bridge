"""Cross-experiment isolation and padded multi-example causal choice checks."""
import copy
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_choice_ce01_fixture import PACKAGES,batch,tiny_bundle,independent,tokenizer_files

PARENTS={'baseline':'samsone356m_nonloop_stage2_from_released',
         'mesh':'samsone356m_mesh_l14_28x2_stage2_from_released'}


def padded_batch():
    rows=[[10,55,20,0],[10,11,12,57,20,30,40,0],[10,11,56,20,0]]
    starts=[1,3,2];golds=[0,2,1];size=3;width=8
    value=batch(rows[0]);value['audio_features_batch']['input_features']=torch.ones(size,50,384)*.2
    key=next(iter(value['metadata_batch']))
    value['metadata_batch'][key]=torch.arange(size)
    value['pre_audio_tokens_batch']={k:torch.zeros(size,0,dtype=torch.long) for k in ('input_ids','attention_mask')}
    ids=torch.zeros(size,width,dtype=torch.long);mask=torch.zeros_like(ids);response=torch.zeros_like(ids)
    for i,(row,start) in enumerate(zip(rows,starts)):
        ids[i,:len(row)]=torch.tensor(row);mask[i,:len(row)]=1;response[i,start:len(row)]=1
    value['post_audio_tokens_batch']=dict(input_ids=ids,attention_mask=mask)
    value['response_mask_batch']=response
    value['choice']=dict(token_ids=torch.tensor([[55,56,57,58]]*size),
        gold_index=torch.tensor(golds),first_target_post=torch.tensor(starts))
    return value


class CrossTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-choice01-cross-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)

    def test_padded_three_examples_different_first_positions_value_and_gradients(self):
        for variant,package in PACKAGES.items():
            with self.subTest(variant=variant):
                model,_,_=tiny_bundle(self.text,variant);reference=copy.deepcopy(model);b=padded_batch()
                actual=model(b);expected,terms=independent(reference,b)
                torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
                self.assertEqual(terms['first'].tolist(),[53,55,54])
                self.assertEqual(model.last_loss_counts.tolist(),[3,11])
                actual.backward();expected.backward()
                for name,p in model.named_parameters():
                    if p.requires_grad:torch.testing.assert_close(p.grad,dict(reference.named_parameters())[name].grad,rtol=4e-4,atol=3e-7,msg=name)
                loss=importlib.import_module(package+'.loss')
                metrics=dict(zip(importlib.import_module(package+'.contract').LOSS_METRIC_NAMES,model.last_loss_metrics.tolist()))
                self.assertAlmostEqual(metrics['loss_choice'],float(terms['choice'].detach()),places=5)
                self.assertLess(metrics['letter_identity_abs_error'],2e-6)
                # The full-vocabulary letter CE is sample-mean here, distinct
                # from native generation CE over all eleven answer/EOS tokens.
                z,ids,gold,_=loss.first_letter_logits(terms['output'].logits,terms['attention'],b)
                letter=torch.nn.functional.cross_entropy(z,ids.gather(1,gold[:,None]).squeeze(1))
                self.assertAlmostEqual(metrics['letter_ce'],float(letter.detach()),places=5)

    def test_first_letter_logits_do_not_depend_on_teacher_forced_future_answer(self):
        for variant in PACKAGES:
            with self.subTest(variant=variant),torch.no_grad():
                model,_,_=tiny_bundle(self.text,variant);b=padded_batch();changed=copy.deepcopy(b)
                changed['choice']['gold_index']=(changed['choice']['gold_index']+1)%4
                for i,start in enumerate(changed['choice']['first_target_post'].tolist()):
                    n=int(changed['post_audio_tokens_batch']['attention_mask'][i].sum())
                    changed['post_audio_tokens_batch']['input_ids'][i,start]=55+changed['choice']['gold_index'][i]
                    changed['post_audio_tokens_batch']['input_ids'][i,start+1:n-1]=44
                _,a=independent(model,b);_,c=independent(model,changed)
                torch.testing.assert_close(a['z'],c['z'],rtol=0,atol=0)

    def test_production960_inventory_and_inherited_parameter_objects(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        for variant,package in PACKAGES.items():
            with self.subTest(variant=variant):
                contract=importlib.import_module(package+'.contract')
                config=LlamaConfig.from_pretrained(contract.PACKAGE/'assets/smollm2-360m',local_files_only=True)
                config.vocab_size=34111
                with torch.device('meta'):lm=LlamaForCausalLM(config)
                original=dict(lm.model.named_parameters());count=sum(p.numel() for p in original.values())
                if variant=='mesh':decoder=importlib.import_module(package+'.recurrent').MeshDecoder(lm.model)
                else:decoder=lm.model
                current=dict(decoder.named_parameters())
                self.assertTrue(all(current[n] is p for n,p in original.items()))
                self.assertEqual(len({id(layer) for layer in decoder.layers}),32)
                self.assertEqual(sum(p.numel() for p in decoder.parameters())-count,28830 if variant=='mesh' else 0)
                if variant=='mesh':
                    self.assertEqual(len(decoder.routers),6)
                    self.assertTrue(all(tuple(r.weight.shape)==(5,960) and tuple(r.bias.shape)==(5,) for r in decoder.routers.values()))
                    self.assertEqual(contract.TRACE,tuple([*range(13),*range(13,28),*range(13,28),*range(28,32)]))
                else:self.assertEqual(contract.TRACE,tuple(range(32)))

    def test_recipe_and_text_equal_sources_and_each_other(self):
        from samsone356m_s2_training_fixture import training_fixture
        from mizar_s3_data_prepare.io_utils import iter_rows
        fixture=training_fixture(self.folder/'s2',9);row=next(iter_rows(fixture.output/'train.json'))
        encodings=[];contracts=[]
        for variant,package in PACKAGES.items():
            c=importlib.import_module(package+'.contract');old=importlib.import_module(PARENTS[variant]+'.contract')
            changes={k for k in c.RECIPE.keys()|old.RECIPE.keys() if c.RECIPE.get(k)!=old.RECIPE.get(k)}
            self.assertEqual(changes,{'route','loss','choice_weight','choice_protocol','choice_candidates','choice_reduction','choice_target'})
            d=importlib.import_module(package+'.data');ds=d.text_dataset(self.tokenizer)
            encodings.append([d.encode_record(copy.deepcopy(row),ds) for _ in range(2)]);contracts.append(c)
            self.assertEqual(c.DEFAULT_CHECKPOINT,old.DEFAULT_CHECKPOINT);self.assertEqual(c.DEFAULT_DATA,old.DEFAULT_DATA)
        self.assertEqual(encodings[0],encodings[1])
        self.assertNotEqual(contracts[0].SCHEMA,contracts[1].SCHEMA)
        self.assertNotEqual(contracts[0].ROUTE,contracts[1].ROUTE)

    def test_cross_model_checkpoint_cannot_resume(self):
        entries={}
        for variant,package in PACKAGES.items():
            c=importlib.import_module(package+'.contract');o=importlib.import_module(package+'.optimization')
            cp=importlib.import_module(package+'.checkpoint');m=importlib.import_module(package+'.model')
            model,_,_=tiny_bundle(self.text,variant);g=c.geometry(100,1,1,2);optimizer=o.build_optimizer(model,g)
            with patch.object(o.dist,'get_world_size',return_value=1),patch.object(o.dist,'all_reduce',lambda x,**kw:None):
                o.optimizer_update(LocalDDP(model),[batch([10,20,0])],[True],optimizer,torch.device('cpu'),collective=collective)
            o.set_lrs(optimizer,1,g);contract=dict(recipe=c.RECIPE,geometry=g)
            saved=cp.payload(model,optimizer,contract,1,[cp.rng_state(torch.device('cpu'))],m.frozen_digest(model))
            self.assertEqual(cp.validate(saved,model,optimizer,contract),1)
            entries[variant]=(cp,model,optimizer,contract,saved)
        for variant,other in (('baseline','mesh'),('mesh','baseline')):
            cp,model,opt,contract,_=entries[variant]
            with self.assertRaises(ValueError):cp.validate(entries[other][-1],model,opt,contract)
