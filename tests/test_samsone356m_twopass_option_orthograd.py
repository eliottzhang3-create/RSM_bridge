"""Actual differentiable losses/native32 forward, independent batching and resume."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_s2_twopass_option_orthograd import (contract, data, loss, model,
    checkpoint, preflight, train, inference)
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle as parent_bundle
from test_samsone356m_option_logitnorm_calibration import row
from samsone356m_s2_training_fixture import training_fixture

ROOT=Path(__file__).resolve().parents[1]
TEMP=ROOT/'.cache/twopass_option_orthograd_tests'
TEMP.mkdir(parents=True,exist_ok=True)


def tiny_bundle(text_dir, backend='sdpa'):
    native, instance, audit = parent_bundle(text_dir, attention=backend, wrap=False)
    return model.TrainingModel(native), instance, audit


def make_batch(texts=None, backend='sdpa'):
    wrapped, instance, audit = tiny_bundle(contract.DEFAULT_TEXT, backend)
    tokenizer = instance.model.text_model.tokenizer
    ds = data.text_dataset(tokenizer)
    rows = [data.encode_record(v, ds) for v in (texts or [row(), row(1, choices=['car','rain falling loudly nearby','voice','music'],gold=1)])]
    features = {'input_features':torch.ones(1,50,384)*.15}
    return wrapped, data.collate([(v,features) for v in rows],tokenizer), instance


class Mathematics(unittest.TestCase):
    def test_forward_identity_full_CE_label_mass_gold_set_and_analytic_CE_gradient(self):
        torch.manual_seed(3)
        z=torch.randn(3,34111,requires_grad=True)
        ids=torch.tensor([[4,7,19,23],[2,6,-1,-1],[9,11,13,-1]])
        gold=torch.tensor([[1,0,0,0],[1,1,0,0],[0,1,1,0]],dtype=torch.bool)
        rebuilt, stats=loss.project(z,ids,gold)
        torch.testing.assert_close(rebuilt,z,rtol=1e-6,atol=3e-7)
        value=loss.full_gold_ce(rebuilt,ids,gold).sum()
        raw=loss.full_gold_ce(z,ids,gold).sum()
        torch.testing.assert_close(value,raw,rtol=1e-6,atol=1e-6)
        raw_gradient=torch.autograd.grad(raw,z,retain_graph=True)[0]
        value.backward()
        for i in range(3):
            index=ids[i][ids[i]>=0]
            outside=torch.ones(34111,dtype=torch.bool);outside[index]=False
            torch.testing.assert_close(rebuilt[i,outside],z[i,outside],rtol=0,atol=0)
            torch.testing.assert_close(rebuilt[i,index].mean(),z[i,index].mean(),atol=3e-7,rtol=1e-6)
            x=z[i,index].detach()-z[i,index].detach().mean()
            g=raw_gradient[i,index]
            want=g-x*torch.dot(x,g)/x.square().sum()
            torch.testing.assert_close(z.grad[i,index],want,rtol=2e-5,atol=2e-7)
            torch.testing.assert_close(z.grad[i,outside],raw_gradient[i,outside],rtol=1e-6,atol=1e-8)
            torch.testing.assert_close(z.grad[i,index].sum(),g.sum(),rtol=1e-6,atol=2e-7)
            raw_mass=z[i].softmax(-1)[index].sum()
            got_mass=rebuilt[i].softmax(-1)[index].sum()
            torch.testing.assert_close(got_mass,raw_mass,rtol=1e-6,atol=1e-9)
            self.assertLess(abs(float(torch.dot(x,z.grad[i,index]))),2e-6)
            expected=-torch.logsumexp(F.log_softmax(rebuilt[i],0)[ids[i][gold[i]]],0)
            torch.testing.assert_close(expected,loss.full_gold_ce(rebuilt[i:i+1],ids[i:i+1],gold[i:i+1])[0])
            self.assertGreater(float(z.grad[i,outside].sum()),0.)
            self.assertLess(float(z.grad[i,index].sum()),0.)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertFalse(hasattr(contract,'RADIUS'))
        self.assertFalse(hasattr(contract,'TAU'))
        self.assertEqual(contract.LETTER_WEIGHTS,(.2,.8))

    def test_analytic_VJP_radial_zero_tangent_unit_mean_and_nonoptions_identity(self):
        ids=torch.tensor([[3,5,7,9]])
        gold=torch.tensor([[True,False,False,False]])
        z=torch.zeros(1,34111,requires_grad=True)
        with torch.no_grad():z[0,ids[0]]=torch.tensor([-3.,-1.,1.,3.])+4.
        rebuilt,_=loss.project(z,ids,gold)
        x=z[0,ids[0]].detach()-z[0,ids[0]].detach().mean()
        tangent=torch.tensor([1.,-1.,-1.,1.])
        self.assertEqual(float(torch.dot(x,tangent)),0.)
        for probe,want in ((x,torch.zeros(4)),(tangent,tangent),(torch.ones(4),torch.ones(4))):
            g=torch.autograd.grad((rebuilt[0,ids[0]]*probe).sum(),z,retain_graph=True)[0]
            torch.testing.assert_close(g[0,ids[0]],want,rtol=1e-6,atol=1e-6)
        nonoption=torch.autograd.grad(rebuilt[0,100],z)[0]
        expected=torch.zeros_like(z);expected[0,100]=1.
        torch.testing.assert_close(nonoption,expected,rtol=0,atol=0)
        # Binary centered space is entirely radial; preserve this documented
        # mathematical boundary instead of silently changing the formula.
        binary=z.detach().clone().requires_grad_()
        y,_=loss.project(binary,ids[:,:2],gold[:,:2])
        g=torch.autograd.grad(y[0,3]-y[0,5],binary)[0]
        torch.testing.assert_close(g,torch.zeros_like(g),rtol=0,atol=1e-6)

    def test_zero_and_small_norm_identity_has_finite_complete_gradient(self):
        for amplitude in (0.,1e-6):
            z=torch.zeros(1,34111,requires_grad=True)
            with torch.no_grad():z[0,3]=amplitude;z[0,5]=-amplitude
            ids=torch.tensor([[3,5]]);gold=torch.tensor([[True,False]])
            rebuilt, stats=loss.project(z,ids,gold)
            self.assertTrue(stats['below'].item())
            torch.testing.assert_close(rebuilt,z,rtol=0,atol=0)
            raw_grad=torch.autograd.grad(loss.full_gold_ce(z,ids,gold).sum(),z,retain_graph=True)[0]
            loss.full_gold_ce(rebuilt,ids,gold).sum().backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            torch.testing.assert_close(z.grad,raw_grad,rtol=0,atol=0)
        with self.assertRaises(ValueError):loss.project(z,torch.tensor([[3,3]]),gold)
        boundary=torch.zeros(1,34111,requires_grad=True)
        with torch.no_grad():boundary[0,:4]=torch.tensor([-5e-5,-5e-5,5e-5,5e-5])
        rebuilt,stats=loss.project(boundary,torch.tensor([[0,1,2,3]]),torch.tensor([[True,False,False,False]]))
        self.assertTrue(stats['below'].item())
        torch.testing.assert_close(rebuilt,boundary,rtol=0,atol=0)
        g=torch.autograd.grad(rebuilt.sum(),boundary)[0]
        torch.testing.assert_close(g,torch.ones_like(g),rtol=0,atol=0)
        above=(boundary.detach()*1.01).requires_grad_()
        y,stats=loss.project(above,torch.tensor([[0,1,2,3]]),torch.tensor([[True,False,False,False]]))
        self.assertFalse(stats['below'].item())
        self.assertTrue(torch.isfinite(torch.autograd.grad(y.sum(),above)[0]).all())

    def test_global_denominators_are_distinct_and_not_microbatch_means(self):
        p=torch.tensor(1.7,requires_grad=True)
        windows=[dict(letter_sums=p*torch.tensor([2.,3.]),text_sum=7*p),
                 dict(letter_sums=p*torch.tensor([11.,13.]),text_sum=19*p)]
        value=sum(loss.objective(v,3,10) for v in windows)
        expected=p*((.2*13+.8*16)/3+26/10)
        torch.testing.assert_close(value,expected)
        torch.testing.assert_close(torch.autograd.grad(value,p)[0],torch.autograd.grad(expected,p)[0])
        wrong=sum((v['letter_sums']*torch.tensor(contract.LETTER_WEIGHTS)).sum()/2+v['text_sum']/2 for v in windows)
        self.assertGreater(abs(float((wrong-value).detach())),1.)
        self.assertEqual(float(loss.objective(windows[0],3,10,world=2,real=False).detach()),0.)
        empty=dict(letter_sums=p*torch.tensor([2.,3.]),text_sum=p*0)
        v=loss.objective(empty,1,0)
        torch.testing.assert_close(v,p*(.2*2+.8*3))
        self.assertTrue(torch.isfinite(torch.autograd.grad(v,p)[0]))
        with self.assertRaises(ValueError):loss.objective(empty,0,0)
        with self.assertRaises(ValueError):loss.objective(empty,1,-1)
        with self.assertRaises(ValueError):loss.letter_terms([torch.zeros(1,34111)]*3,torch.tensor([[1,2]]),torch.tensor([[True,False]]))


class Native(unittest.TestCase):
    def test_real_native_BPE_masks_EOS_multigold_and_no_ASCII_collision(self):
        tok=data.native_tokenizer(contract.DEFAULT_TEXT);ds=data.text_dataset(tok)
        from samsone356m_s2_l14_25x3_concat_gate.data import encode_record as old_encode,text_dataset as old_ds
        for r in (row(),row(choices=['CAR','car','voice','music'],gold=1),row(choices=['caf茅','cafe','voice','music'])):
            got=data.encode_record(r,ds);old=old_encode(r,old_ds(tok))
            self.assertEqual((got['pre'],got['post'],got['response']),(old['pre'],old['post'],old['response']))
            self.assertEqual(got['remaining_answer_tokens'],sum(got['response'])-1)
            self.assertEqual(got['post'][-1],0)
        self.assertEqual(data.encode_record(row(choices=['CAR','car','voice','music']),ds)['gold_option_mask'],[True,True,False,False])
        self.assertEqual(data.encode_record(row(choices=['caf茅','cafe','voice','music']),ds)['gold_option_mask'],[True,False,False,False])
        wrapped,batch,_=make_batch()
        with torch.no_grad():
            x,mask,labels=wrapped.sequence(batch)
        first,tail=wrapped.targets(labels,mask)
        for i in range(2):
            self.assertFalse(tail[i,first[i]])
            self.assertTrue(tail[i,int(mask[i].sum())-1])
            self.assertEqual(int(tail[i].sum()),int(batch['response_mask_batch'][i].sum())-1)
            self.assertFalse(tail[i,int(mask[i].sum()):].any())

    def test_actual_two_codas_51blocks_losses_gradients_and_raw_44block_inference(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        for backend in ('eager','sdpa'):
            wrapped,batch,_=make_batch(backend=backend);wrapped.eval()
            lm=wrapped.audio_lm.text_model.model;dec=lm.model
            blocks=[];norms=[];gates=[];heads=[];anchors=[]
            hooks=[layer.register_forward_pre_hook(lambda _m,_v,i=i:blocks.append(i)) for i,layer in enumerate(dec.layers)]
            hooks += [dec.norm.register_forward_hook(lambda *_:norms.append(1)),
                dec.shared_gate.register_forward_hook(lambda *_:gates.append(1)),
                lm.lm_head.register_forward_pre_hook(lambda _m,v:heads.append(v[0].shape[0]))]
            terms=wrapped(batch)
            for h in hooks:h.remove()
            self.assertEqual(blocks,list(range(13))+list(range(13,25))*2+list(range(25,32))*2)
            self.assertEqual(len(blocks),51)
            self.assertEqual(len(norms),2)
            self.assertEqual(len(gates),2)
            self.assertEqual(heads,[2,2+int(terms['text_tokens'])])
            n,u=int(terms['samples']),int(terms['text_tokens'])
            objective=loss.objective(terms,n,u)
            p=dec.layers[25].mlp.down_proj.weight
            components=[w*terms['letter_sums'][t]/n for t,w in enumerate(contract.LETTER_WEIGHTS)]+[terms['text_sum']/u]
            expected=sum(torch.autograd.grad(v,p,retain_graph=True)[0] for v in components)
            objective.backward()
            torch.testing.assert_close(p.grad,expected,rtol=3e-5,atol=1e-7)
            audit=model.gradient_audit(wrapped,detailed=True)
            self.assertTrue(all(v>0 for v in audit['roles'].values()))
            self.assertIs(lm.lm_head.weight,wrapped.audio_lm.text_model.embedding_layer.weight)
            self.assertIsNone(lm.lm_head.weight.grad)
            optimizer=preflight.build_optimizer(wrapped,contract.geometry(9,world=2,micro=2,accumulation=2))
            self.assertEqual(len([id(p) for g in optimizer.param_groups for p in g['params']]),len({id(p) for g in optimizer.param_groups for p in g['params']}))
            with torch.no_grad():
                x,mask,labels=wrapped.sequence(batch);first,tail=wrapped.targets(labels,mask)
                states=dec.two_exits(x,mask)
                raw_letter=torch.stack([loss.full_gold_ce(lm.lm_head(h[torch.arange(2),first-1]),
                    batch['option_token_ids'],batch['gold_option_mask']).sum() for h in states])
                torch.testing.assert_close(terms['letter_sums'],raw_letter,rtol=1e-6,atol=2e-6)
                b,j=tail.nonzero(as_tuple=True)
                raw_text=F.cross_entropy(lm.lm_head(states[1][b,j-1]),labels[b,j],reduction='sum')
                torch.testing.assert_close(terms['text_sum'],raw_text,rtol=0,atol=0)
                # Independent native segments; neither the production pass
                # schedule nor its gate.forward is used by this oracle.
                def segment(h,start,end,final=False):
                    plain=copy.copy(dec);plain.__class__=LlamaModel;plain._modules=dict(dec._modules)
                    plain.layers=torch.nn.ModuleList(list(dec.layers)[start:end])
                    plain.norm=dec.norm if final else torch.nn.Identity()
                    plain.config=copy.deepcopy(dec.config);plain.config.num_hidden_layers=end-start
                    return plain(inputs_embeds=h,attention_mask=mask,use_cache=False).last_hidden_state
                h=segment(x,0,13)
                for t in range(2):
                    candidate=segment(h,13,25)
                    gate=torch.sigmoid(F.linear(torch.cat((candidate,h),-1),dec.shared_gate.linear.weight,dec.shared_gate.linear.bias))
                    h=gate*candidate+(1-gate)*h
                    want=segment(h,25,32,final=True)
                    torch.testing.assert_close(states[t],want,rtol=2e-5,atol=2e-6)
                raw=dec(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
                torch.testing.assert_close(states[1],raw,rtol=2e-5,atol=2e-6)
                self.assertEqual(len(dec.last_layer_trace),44)
                self.assertEqual(dec.last_gate_trace,(1,2))
                self.assertFalse(hasattr(dec,'three_exits'))
            with patch.object(loss,'project',side_effect=AssertionError('inference must never project')):
                with torch.no_grad():
                    raw_z=lm(inputs_embeds=x[:1,:70],attention_mask=mask[:1,:70],use_cache=False).logits
                self.assertEqual(raw_z.shape[-1],34111)
            probe=model.source_probe(wrapped,{k:{n:v[:1] for n,v in value.items()} if isinstance(value,dict) else value[:1] for k,value in batch.items()})
            self.assertEqual(probe['both_prefix_and_future_causality'],'PASS')


class Pipeline(unittest.TestCase):
    def test_actual_wrapper_CPU_failure_zero_vc_and_single_submission(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=contract.ROOT/'run_samsone356m_twopass_option_orthograd_8gpu_3090.sh'
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp);conda=folder/'conda/etc/profile.d';conda.mkdir(parents=True)
            # Explicit shell interfaces only: no model/data admission is faked
            # in production. This tests the actual wrapper's sequencing/quoting.
            (conda/'conda.sh').write_text('''conda() { return 0; }
python() { printf '%s\\n' "$@" > "$LN_FIXTURE_PYTHON"; return "$LN_FIXTURE_CPU_EXIT"; }
vc() { printf '%s\\n' "$@" >> "$LN_FIXTURE_VC"; }
''',encoding='utf8',newline='\n')
            env={**os.environ,'RSMOL_CONDA_BASE':str(folder/'conda').replace('\\','/'),
                'LN_FIXTURE_PYTHON':str(folder/'python.args').replace('\\','/'),
                'LN_FIXTURE_VC':str(folder/'vc.args').replace('\\','/'),'LN_FIXTURE_CPU_EXIT':'7'}
            base=[bash,str(wrapper),'--output-dir',str(folder/'out with spaces')]
            failed=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(failed.returncode,7,failed.stderr)
            self.assertFalse((folder/'vc.args').exists())
            env['LN_FIXTURE_CPU_EXIT']='0'
            only=subprocess.run([*base,'--preflight-only'],env=env,capture_output=True,text=True)
            self.assertEqual(only.returncode,0,only.stderr);self.assertFalse((folder/'vc.args').exists())
            done=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            args=(folder/'vc.args').read_text().splitlines()
            self.assertEqual(args.count('submit'),1)
            for key,value in (('-p','pdgpu-3090'),('-g','8'),('-c','64'),('-m','256G'),('-n','1')):
                self.assertEqual(args[args.index(key)+1],value)
            self.assertIn('samsone356m_s2_twopass_option_orthograd/run.sh',args[-1])

    def test_preflight_JSON_binding_and_fixed_release_guard(self):
        import hashlib
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                fixture=training_fixture(folder/'fixture',rows=9)
                index=data.build_index(fixture.output,contract.DEFAULT_TEXT,folder/'cache')
            initial=folder/'fixture.ckpt';initial.write_bytes(b'explicit_model_construction_interface_fixture')
            sha=hashlib.sha256(initial.read_bytes()).hexdigest()
            args=preflight.options().parse_args(['--checkpoint',str(initial),'--data-dir',str(fixture.output),
                '--output-root',str(folder/'formal'),'--index-cache-root',str(folder/'cache'),
                '--text-model-dir',contract.DEFAULT_TEXT,'--config-output',str(folder/'config.json')])
            wrapped,instance,audit=tiny_bundle(contract.DEFAULT_TEXT)
            audit.update(checkpoint_sha256=sha,text_config={'id2label':{0:'a',1:'b'}},text_model_dir=Path(contract.DEFAULT_TEXT))
            with patch.object(data,'build_index',return_value=index),patch.object(model,'build',return_value=(wrapped,instance,audit)), \
                 patch.object(preflight,'RELEASED_SHA256',sha),contextlib.redirect_stdout(io.StringIO()):
                config=preflight.prepare(args)
            saved=contract.load_sealed(args.config_output)
            self.assertEqual(saved['contract'],config['contract'])
            self.assertEqual(saved['model_audit']['text_config']['id2label'],{'0':'a','1':'b'})
            self.assertEqual(saved['contract']['recipe']['loss']['norm_numerator_detached'],True)
            self.assertNotIn('radius',saved['contract']['recipe']['loss'])
            with patch.object(data,'build_index',return_value=index),patch.object(model,'build',return_value=(wrapped,instance,audit)),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'released Samsone356M checkpoint'):preflight.prepare(args)

    def test_Bash_preview_resources_smoke_isolation_and_syntax(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=contract.ROOT/'run_samsone356m_twopass_option_orthograd_8gpu_3090.sh'
        for args in ([],['--smoke-updates','2']):
            done=subprocess.run([bash,str(wrapper),'--check-args',*args],capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            for value in ('queue=pdgpu-3090','cpus=64','memory=256G','gpus=8','GBS64 micro2 GA4',
                          'L14-25x2','train_blocks51','infer_T2_blocks44','weights0.20_0.80','detach_numerator_only'):
                self.assertIn(value,done.stdout)
            self.assertIn('/smoke_' if args else '/formal_',done.stdout)
        for p in (wrapper,contract.PACKAGE/'run.sh'):
            self.assertEqual(subprocess.run([bash,'-n',str(p)],capture_output=True).returncode,0)
        self.assertEqual(contract.geometry(272824)['total_steps'],12789)
        self.assertEqual(contract.geometry(272824)['warmup_steps'],640)

    def test_real_sealed_index_and_complete_checkpoint_rejection(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            root=Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                fixture=training_fixture(root/'fixture',rows=9)
                index=data.build_index(fixture.output,contract.DEFAULT_TEXT,root/'cache')
            seal=data.verify_index(index);self.assertEqual(seal['rows'],9)
            records=data.Records(index)
            self.assertTrue(all('gold_option_mask' in records[i] for i in range(9)));records.close()
            wrapped,batch,_=make_batch();wrapped.eval()
            g=contract.geometry(9,world=2,micro=2,accumulation=2)
            opt=preflight.build_optimizer(wrapped,g)
            terms=wrapped(batch);loss.objective(terms,2,int(terms['text_tokens'])).backward();opt.step()
            for group in opt.param_groups:group['lr']=contract.lr_at(1,g,group['lr_group'])
            binding=dict(recipe=contract.RECIPE,geometry=g,execution=dict(kind='formal',smoke_updates=None))
            frozen=model.frozen_digest(wrapped)
            saved=checkpoint.payload(wrapped,opt,binding,1,[checkpoint.rng_state(torch.device('cpu'))]*2,frozen)
            self.assertEqual(checkpoint.validate(saved,wrapped,opt,binding),1)
            path=root/'model--step-1.ckpt';checkpoint.save(path,saved)
            restored=torch.load(path,weights_only=True)
            self.assertEqual(checkpoint.validate(restored,wrapped,opt,binding),1)
            for key,value in (('schema_version',101),('schema_version',102),('schema_version',103),('route','old-route')):
                bad=dict(restored);bad[key]=value
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            bad=copy.deepcopy(restored);bad['contract']['recipe']['loss']['norm_numerator_detached']=False
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            for field,value in (('letter_weights',[.07,.29,.64]),('norm_denominator_detached',True),('radius',3.5195)):
                bad=copy.deepcopy(restored);bad['contract']['recipe']['loss'][field]=value
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            bad=copy.deepcopy(restored)
            bad['contract']['recipe']['recurrence']['passes']=3
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            # Restore loader accepts actual production geometry only.
            with self.assertRaises(ValueError):inference.restore(wrapped,restored)

    def test_new_formal_schema_restores_raw_T2_and_HF_generation_without_projection(self):
        wrapped,batch,_=make_batch();wrapped.eval()
        g=contract.geometry(9)
        opt=preflight.build_optimizer(wrapped,g)
        terms=wrapped(batch);loss.objective(terms,2,int(terms['text_tokens'])).backward();opt.step()
        for group in opt.param_groups:group['lr']=contract.lr_at(1,g,group['lr_group'])
        binding=dict(recipe=contract.RECIPE,geometry=g,execution=dict(kind='formal',smoke_updates=None))
        saved=checkpoint.payload(wrapped,opt,binding,1,[checkpoint.rng_state(torch.device('cpu'))]*8,model.frozen_digest(wrapped))
        with torch.no_grad():
            x,mask,_=wrapped.sequence(batch)
            want=wrapped.audio_lm.text_model.model(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
            history=x[:1,:65];manual=[]
            original=wrapped.audio_lm.text_model.model
            for _ in range(2):
                z=original(inputs_embeds=history,attention_mask=torch.ones(history.shape[:2],dtype=torch.long),use_cache=False).logits[:,-1]
                token=z.argmax(-1);manual.append(token)
                if int(token[0])==0:break
                history=torch.cat((history,original.get_input_embeddings()(token[:,None])),dim=1)
        fresh,_,_=tiny_bundle(contract.DEFAULT_TEXT)
        native=inference.restore(fresh,saved)
        self.assertFalse(any(p.requires_grad for p in native.parameters()))
        self.assertFalse(native.text_model.model.generation_config.use_cache)
        with patch.object(loss,'project',side_effect=AssertionError('raw inference entered training loss')):
            with torch.inference_mode():
                actual=native.text_model.model(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
                ids=native.text_model.model.generate(inputs_embeds=x[:1,:65],attention_mask=mask[:1,:65],
                    max_new_tokens=2,do_sample=False,use_cache=False)
        torch.testing.assert_close(actual,want,rtol=0,atol=0)
        torch.testing.assert_close(ids,torch.stack(manual,dim=1),rtol=0,atol=0)
        bad=copy.deepcopy(saved);bad['contract']['execution']=dict(kind='smoke',smoke_updates=1)
        with self.assertRaises(ValueError):inference.restore(fresh,bad)

    def test_real_Gloo_global_update_tail_and_full_training_resume(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                f=training_fixture(folder/'fixture',rows=9)
                index=data.build_index(f.output,contract.DEFAULT_TEXT,folder/'cache')
            seal=data.verify_index(index)
            g=contract.geometry(9,world=2,micro=2,accumulation=2)
            binding=dict(recipe=contract.RECIPE,geometry=g,code=contract.code_identity(),index_seal=seal['seal_sha256'],
                dataset_seal=seal['binding']['dataset_seal'],execution=dict(kind='formal',smoke_updates=None))
            config=dict(contract=binding,index_dir=str(index),data_dir=str(f.output),text_model_dir=contract.DEFAULT_TEXT,
                resume_checkpoint=None,resume_step=0,loader_workers=1,stage_workers=1)
            worker=ROOT/'tests/samsone356m_twopass_option_orthograd_cpu_worker.py'
            def launch(name,stop=None,resume=None,smoke=None):
                c=copy.deepcopy(config);c['output_root']=str(folder/name)
                if resume is not None:c.update(resume_checkpoint=str(resume),resume_step=int(resume.stem.rsplit('-',1)[1]))
                if smoke:c['contract']['execution']=dict(kind='smoke',smoke_updates=smoke)
                path=folder/(name+'.json');path.write_text(json.dumps(c),encoding='utf8')
                command=[sys.executable,'-B',str(worker),str(path)]
                if stop:command.append(str(stop))
                store=(folder/(name+('-resume' if resume else '')+'.store')).as_uri()
                processes=[subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                    env={**os.environ,'LN_TEST_STORE':store,'LN_TEST_RANK':str(rank),'USE_LIBUV':'0'}) for rank in range(2)]
                try:
                    outputs=[p.communicate(timeout=240)[0] for p in processes]
                    for p,output in zip(processes,outputs):self.assertEqual(p.returncode,0,output[-11000:])
                finally:
                    for p in processes:
                        if p.poll() is None:p.terminate();p.wait(timeout=20)
                return folder/name/'formal'
            full=launch('full');partial=launch('resume',stop=1)
            final=launch('resume',resume=partial/'checkpoints/model--step-1.ckpt')
            a=torch.load(full/'checkpoints/model--step-6.ckpt',weights_only=True)
            b=torch.load(final/'checkpoints/model--step-6.ckpt',weights_only=True)
            def exact(left,right):
                if torch.is_tensor(left):torch.testing.assert_close(left,right,rtol=0,atol=0)
                elif isinstance(left,dict):
                    self.assertEqual(set(left),set(right))
                    for key,value in left.items():exact(value,right[key])
                elif isinstance(left,(list,tuple)):
                    self.assertEqual(len(left),len(right))
                    for x,y in zip(left,right):exact(x,y)
                else:self.assertEqual(left,right)
            for key in ('state_dict','optimizer','optimizer_inventory','scheduler','cursor','random_state_by_rank'):
                exact(a[key],b[key])
            metrics=[json.loads(v) for v in (final/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([v['actual_samples'] for v in metrics],[8,1,8,1,8,1])
            self.assertTrue(all(v['actual_remaining_tokens']>v['actual_samples'] for v in metrics))
            self.assertTrue(all(abs(v['loss']-v['letter_loss']-v['text_loss'])<1e-10 for v in metrics))
            self.assertTrue(all(len(v['letter_ce_by_exit'])==2 and set(v['raw_metrics_by_exit'])=={'T1','T2'}
                and set(v['raw_norm_ratio_mean'])=={'T2/T1'} for v in metrics))
            smoke=launch('smoke',smoke=2)
            report=json.loads((smoke/'training_report.json').read_text())
            self.assertEqual(report['status'],'PASS_SMOKE');self.assertFalse(report['formal_training_complete'])
            self.assertEqual(report['optimizer_steps'],2)


if __name__=='__main__':unittest.main()
