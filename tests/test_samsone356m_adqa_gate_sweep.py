"""Offline CPU: real native32 gate/coda numerics and explicit orchestration fixtures."""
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
common.offline();common.vendor()
from samsone356m_adqa_gate_sweep import arguments, config, runtime, storage, worker, submit, analyze
from samsone356m_loop_adqa_mmar_analysis import data
from samsone356m_s2_l14_25x3_concat_gate import recurrent as training
from test_samsone356m_loop_adqa_mmar_analysis import obj_for, sample, describe, value_for, temporary
import test_samsone356m_adqa_eval as adqa_tests
import test_samsone356m_s2_concat_gate_eval as gate_tests


class Numerics(unittest.TestCase):
    def test_five_full_sequence_codas_independent_training_reference_and_no_mutation(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        for backend in ('sdpa','eager'):
            obj=obj_for('loop',backend);runner=runtime.Runtime(obj,'loop');dec=runner.decoder;lm=runner.lm
            row=sample(['','blue','blue','red']);d=describe(obj,row);value=value_for(obj,d)
            state={n:v.clone() for n,v in obj.model.state_dict().items()};params={n:id(p) for n,p in obj.model.named_parameters()}
            captured={};passes=[]
            def capture_gate(_m,inputs,out):
                passes.append(len(passes)+1)
                captured['H'+str(len(passes)-1)]=inputs[1].clone()
                captured['C'+str(len(passes))]=inputs[0].clone()
                captured['H'+str(len(passes))]=out.clone()
            handle=dec.shared_gate.register_forward_hook(capture_gate)
            ref=copy.copy(dec);ref.__class__=training.RecurrentDecoder;ref.config=copy.deepcopy(dec.config);ref.config.use_cache=False
            with torch.inference_mode():expected=lm.lm_head(ref(**value,use_cache=False).last_hidden_state[:,-1])[0]
            handle.remove();self.assertEqual(passes,[1,2,3])
            with torch.inference_mode():
                g=torch.sigmoid(torch.nn.functional.linear(torch.cat((captured['C3'],captured['H2']),-1),
                    dec.shared_gate.linear.weight,dec.shared_gate.linear.bias))
            self.assertGreater(float(g.std()),0)
            tail=copy.copy(dec);tail.__class__=LlamaModel;tail._modules=dict(dec._modules)
            tail.layers=torch.nn.ModuleList(list(dec.layers)[25:]);tail.config=copy.deepcopy(dec.config)
            tail.config.num_hidden_layers=7;tail.config.use_cache=False
            counts=dict(block=0,gate=0,norm=0,head=0);handles=[]
            def count(k):
                def hook(*_):counts[k]+=1
                return hook
            for layer in dec.layers:handles.append(layer.register_forward_hook(count('block')))
            for module,k in ((dec.shared_gate,'gate'),(dec.norm,'norm'),(lm.lm_head,'head')):
                handles.append(module.register_forward_hook(count(k)))
            result=runner.sweep(value,d,row)
            for h in handles:h.remove()
            self.assertEqual(counts,dict(block=84,gate=3,norm=5,head=5))
            self.assertEqual(tuple(result),config.CONDITIONS)
            with torch.inference_mode():
                for j,c in enumerate(config.CONDITIONS):
                    gg=(torch.zeros_like(g),.5*g,g,g+.5*(1-g),torch.ones_like(g))[j]
                    hh=gg*captured['C3']+(1-gg)*captured['H2']
                    z=lm.lm_head(tail(inputs_embeds=hh,attention_mask=value['attention_mask'],use_cache=False).last_hidden_state[:,-1])[0]
                    np.testing.assert_allclose(result[c]['metrics']['label_logits'],z[d['candidate_ids']].numpy(),rtol=1e-5,atol=1e-6)
                np.testing.assert_allclose(result['learned']['metrics']['label_logits'],expected[d['candidate_ids']].numpy(),rtol=1e-5,atol=1e-6)
                last_only=lm.lm_head(tail(inputs_embeds=captured['H2'][:,-1:],use_cache=False).last_hidden_state[:,-1])[0]
                self.assertGreater(float((last_only[d['candidate_ids']]-torch.tensor(result['zero']['metrics']['label_logits'])).abs().max()),1e-5)
            self.assertEqual(params,{n:id(p) for n,p in obj.model.named_parameters()})
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in state.items()))
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_endpoints_reuse_original_fusion_gt_blind_partial_resume_and_invalid_input(self):
        obj=obj_for('loop');runner=runtime.Runtime(obj,'loop');row=sample();d=describe(obj,row);value=value_for(obj,d)
        first=runner.sweep(value,d,row,controls=True)
        other=runner.sweep(value,d,dict(row,gold_slots=[0]))
        for c in config.CONDITIONS:
            self.assertEqual(first[c]['metrics']['label_logits'],other[c]['metrics']['label_logits'])
            self.assertEqual(first[c]['gate'],other[c]['gate'])
        for v in first['learned']['controls'].values():self.assertTrue(v['full_top1_equal'] and v['label_top1_equal'])
        a,b,g,h=[torch.randn(1,55,17) for _ in range(4)];g=g.sigmoid()
        outputs=list(runtime.gates_and_states(a,b,g,h))
        self.assertIs(outputs[0][2],a);self.assertIs(outputs[2][2],h);self.assertIs(outputs[4][2],b)
        torch.testing.assert_close(outputs[1][1],.5*g,rtol=0,atol=0)
        torch.testing.assert_close(outputs[3][1],g+.5*(1-g),rtol=0,atol=0)
        calls=[];handle=runner.lm.lm_head.register_forward_hook(lambda *_:calls.append(1))
        rest=runner.sweep(value,d,row,completed={'zero','half_learned'})
        handle.remove();self.assertEqual(list(rest),list(config.CONDITIONS[2:]));self.assertEqual(len(calls),3)
        self.assertEqual(runner.sweep(value,d,row,completed=set(config.CONDITIONS)),{})
        for bad in (dict(value,inputs_embeds=value['inputs_embeds'][:,-1:]),dict(value,attention_mask=value['attention_mask']*0)):
            with self.assertRaises(ValueError):runner.sweep(bad,d,row)
        with self.assertRaises(ValueError):runner.sweep(value,d,row,completed={'extra'})

    def test_real_wav_public_frontend_once_native_letter_and_failure_cleanup(self):
        import soundfile as sf
        obj=obj_for('loop');runner=runtime.Runtime(obj,'loop');row=sample();dn=describe(obj,row);dl=describe(obj,row,'letter')
        encoder_calls=[];h=obj.model.audio_encoder.register_forward_hook(lambda *_:encoder_calls.append(1))
        with temporary() as temp:
            wav=Path(temp)/'audio.wav';sf.write(wav,torch.sin(torch.arange(4000)/31).numpy(),8000,subtype='PCM_16')
            native=runner.capture(wav,dn);letter=runner.alternate(native,dl)
            self.assertTrue(torch.equal(native['inputs_embeds'][:,:52],letter['inputs_embeds'][:,:52]))
            for v,d in ((native,dn),(letter,dl)):self.assertEqual(len(runner.sweep(v,d,row)),5)
            self.assertEqual(encoder_calls,[1]);h.remove()
            with patch.object(obj,'_prepare_audio',side_effect=RuntimeError('frontend fixture failure')):
                with self.assertRaises(RuntimeError):runner.capture(wav,dn)
            with patch.object(runner.decoder.shared_gate.linear,'forward',side_effect=RuntimeError('gate fixture failure')):
                with self.assertRaises(RuntimeError):runner.sweep(native,dn,row)
        self.assertNotIn('generate',runner.lm.__dict__)
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_actual_schema2_strict_restore_and_production_geometry(self):
        from transformers import AutoConfig,LlamaForCausalLM
        obj=adqa_tests.native_public('full');wrapped=gate_tests.model.TrainingModel(obj.model).eval()
        gate_tests.learned_gate(obj.model.text_model.model.model);saved=gate_tests.actual_payload(wrapped,init_sha='original')
        from samsone356m_s2_concat_gate_eval import runtime as backend
        with temporary() as temp:
            path=Path(temp)/'model.ckpt';torch.save(saved,path)
            a=types.SimpleNamespace(model='loop',checkpoint=path,initial_checkpoint=Path(temp)/'released.ckpt')
            with patch.object(backend.native,'construct',side_effect=lambda *x,**kw:(adqa_tests.native_public('full'),{'checkpoint_sha256':'original'})):
                runner,audit=runtime.construct(a)
            self.assertTrue(audit['s2_restore']['loaded_values_exact']);self.assertEqual(audit['s2_restore']['schema_version'],2)
            self.assertTrue(all(torch.equal(v,runner.instance.model.state_dict()[n]) for n,v in obj.model.state_dict().items()))
            for bad in (dict(saved,schema_version=1),dict(saved,total_step=8526)):
                with self.assertRaises(ValueError):backend.checkpoint_contract(bad,'l14_25x3_concat_gate')
        cfg=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True);cfg.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(cfg);lm.model=training.RecurrentDecoder(lm.model)
        self.assertEqual((cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads),(960,15,5))
        self.assertEqual(lm.model.shared_gate.linear.weight.shape,(960,1920));self.assertEqual(len(lm.model.layers),32)
        h2,c3=torch.randn(1,55,960),torch.randn(1,55,960);gate=training.SharedChannelGate(960).eval()
        with torch.no_grad():
            h3=gate(c3,h2);g3=torch.sigmoid(gate.linear(torch.cat((c3,h2),-1)))
            values=list(runtime.gates_and_states(h2,c3,g3,h3))
        self.assertEqual(len(values),5);self.assertTrue(all(v.shape==(1,55,960) for _,_,v in values))


class InputsStatistics(unittest.TestCase):
    def test_gold_group_margin_entropy_stable_nll_and_empty_slots(self):
        row=sample(['','blue','blue','red']);z=torch.tensor([1000.,-1000.,-999.,0.,2000.])
        m=runtime.final_metrics(z,row,[0,1,2,3])
        self.assertFalse(m['correct_label']);self.assertEqual(m['gold_probability'],0.)
        self.assertAlmostEqual(m['gold_group_nll'],2000.-np.log1p(np.exp(1.)),places=10)
        self.assertEqual(m['margin'],-1999.);self.assertEqual(m['empty_slot_probability'],1.)
        self.assertTrue(np.isfinite(m['gold_group_nll']));self.assertEqual(m['label_top1'],0)
        z=torch.tensor([1.,2.,3.,0.,9.]);m=runtime.final_metrics(z,row,[0,1,2,3])
        q=torch.softmax(z[:4].double(),0)
        self.assertAlmostEqual(m['gold_probability'],float(q[1]+q[2]));self.assertTrue(m['correct_label'])
        self.assertAlmostEqual(m['gold_group_nll'],-np.log(float(q[1]+q[2])))
        self.assertAlmostEqual(m['slot_entropy_normalized'],float(-(q*q.log()).sum())/np.log(4))

    def test_complete3000_catalog_relative_audio_no_hash_and_both_prompt_contracts(self):
        with temporary() as temp:
            folder=Path(temp)/'adqa';adqa_tests.fixture(folder)
            a=arguments.resolve(arguments.parser().parse_args(['--dataset-dir',str(folder),'--output-root',str(Path(temp)/'out')]))
            original=common.file_sha
            def no_audio(p):
                if Path(p).suffix.lower() in ('.wav','.mp3','.flac'):raise AssertionError('audio hash')
                return original(p)
            with patch.object(common,'file_sha',side_effect=no_audio):catalog,audit=data.prepare(a)
            self.assertEqual(len(catalog),3000);self.assertEqual(audit['gold_available'],3000)
            self.assertTrue(all(r['audio_relative']=='eval_audios/source.wav' for r in catalog))
        obj=obj_for('loop')
        for choices,answer in ((['','Entered','Did not enter'],'Entered'),(['red','blue','blue'],'blue'),(['G','D','E','A#'],'D')):
            row=sample(choices,answer)
            for p in config.PROTOCOLS:
                d=describe(obj,row,p);self.assertEqual(d,describe(obj,dict(row,answer='other',gold_slots=[]),p))
                self.assertEqual(len(d['candidate_ids']),len(choices));self.assertEqual(d['regions'][1:51],['audio']*50)
                self.assertEqual(d['token_ids'],obj._tokenize(d['normalized'])['input_ids'][0].tolist())

    def test_paired_intervals_group_orientation_and_tensor_axis_semantics(self):
        self.assertEqual([analyze.outcome(*v) for v in ((1,1),(0,1),(1,0),(0,0))],list(analyze.GROUPS))
        items=[]
        for i in range(40):
            for p in config.PROTOCOLS:
                for j,c in enumerate(config.CONDITIONS):
                    items.append(dict(id=str(i),protocol=p,condition=c,group_vs_learned='both_correct',
                        **{f:float(i+j) for f in analyze.FIELDS},**{'delta_'+f:float(j-2) for f in analyze.FIELDS},
                        **{'gate_mean_'+r:j/4 for r in ('all','without_sep','readout','audio')}))
        result=analyze.statistics(items,200)
        for p in config.PROTOCOLS:
            for j,c in enumerate(config.CONDITIONS):
                for d in result[p]['conditions'][c]['paired_delta_vs_learned'].values():
                    self.assertEqual(d,dict(n=40,mean=float(j-2),ci95=[float(j-2)]*2))
        self.assertEqual(tuple(config.protocol()['conditions']),config.CONDITIONS)
        self.assertFalse(config.protocol()['generation']);self.assertIn('elementwise',config.protocol()['gate'])

    def test_serialized_model_identity_lf_portability_and_strict_fields(self):
        audit=dict(text_config={'id2label':{0:'A'},'_name_or_path':'/mnt/cloudstorfs/sjtu_home/jinwei.zhang/a'},tokenizer={'x':1})
        self.assertEqual(config.model_assets(audit),config.model_assets(json.loads(json.dumps(audit))))
        alias=copy.deepcopy(audit);alias['text_config']['_name_or_path']='/hpc_stor03/sjtu_home/jinwei.zhang/a'
        self.assertEqual(config.model_assets(audit),config.model_assets(alias))
        changed=copy.deepcopy(audit);changed['text_config']['hidden_size']=999
        self.assertNotEqual(config.model_assets(audit),config.model_assets(changed))
        with self.assertRaises(ValueError):config.serialized_config({'id2label':{0:'A','0':'B'}})
        self.assertEqual(config.text_digest(b'a\r\nb\r\n'),config.text_digest(b'a\nb\n'))
        self.assertNotEqual(config.text_digest(b'a\nb\n'),config.text_digest(b'a\nc\n'))


def fixture_result(row,c,controls=True):
    metrics=runtime.final_metrics(torch.arange(8,dtype=torch.float32),row,list(range(len(row['choices']))))
    gate_value=config.CONDITIONS.index(c)/4
    return dict(metrics=metrics,gate={r:dict(tokens=1,mean=gate_value,std=0.,quantiles={'0.5':gate_value})
        for r in ('all','without_sep','readout','audio')},controls={name:dict(max_abs_logit_difference=0.,exact=True,
            full_top1_equal=True,label_top1_equal=True) for name in ('training_no_cache','cached_prefill')} if controls and c=='learned' else {},
        readout='real_L26_32_norm_head_last_prompt',shared_block_calls=49,coda_block_calls=7,original_gate_calls=3,seconds_since_prompt_start=0.)


class DurabilityEntries(unittest.TestCase):
    def test_journal_actual_fsync_partial_tail_identity_corruption_and_resume(self):
        row=sample();catalog=[row];descriptions=[{p:{'text':p} for p in config.PROTOCOLS}]
        with temporary() as temp:
            folder=Path(temp);identity={'x':1}
            with storage.output_lock(folder):
                storage.claim_output(folder,identity);j=storage.Journal(folder,catalog,descriptions)
                rounded=fixture_result(row,'zero')
                # A rounded softmax sum may exceed 1 by one ulp. Only shape,
                # finite and identity contracts are admission gates, not such
                # numerical deviations in reported metrics.
                rounded['metrics']['gold_probability']=1.+2.**-52
                j.append(0,'native','zero',rounded)
                with j.path.open('ab') as stream:stream.write(b'{"partial":')
                recovered=storage.Journal(folder,catalog,descriptions)
                self.assertEqual(len(recovered.rows),1);self.assertTrue(list(folder.glob('*.partial-*.bin')))
                self.assertEqual(recovered.completed(0,'native'),{'zero'})
                with self.assertRaises(ValueError):storage.claim_output(folder,{'x':2})
                with self.assertRaises(ValueError):recovered.append(0,'native','one',fixture_result(row,'one'))
                recovered.append(0,'native','half_learned',fixture_result(row,'half_learned'))
                self.assertEqual(len(storage.Journal(folder,catalog,descriptions).rows),2)
                saved=j.path.read_text();lines=[json.loads(v) for v in saved.splitlines()];lines[0]['result']['metrics']['margin']+=1
                j.path.write_text('\n'.join(json.dumps(r) for r in lines)+'\n')
                with self.assertRaises(ValueError):storage.Journal(folder,catalog,descriptions)
                j.path.write_text(saved);changed=copy.deepcopy(catalog);changed[0]['id']='other'
                with self.assertRaises(ValueError):storage.Journal(folder,changed,descriptions)

    def test_single_job_exact_checkpoint_resources_and_bad_overrides(self):
        a=arguments.resolve(arguments.parser(True).parse_args(['adqa','--check-args']));cmd=submit.command(a,'fixture')
        back=arguments.resolve(arguments.parser().parse_args(shlex.split(cmd[-1])[3:]))
        self.assertEqual(a.checkpoint,back.checkpoint);self.assertEqual(a.output_dir,back.output_dir)
        self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
        with self.assertRaises(ValueError):arguments.resolve(arguments.parser().parse_args(['--checkpoint','wrong.ckpt']))
        for args in (['mmar'],['adqa','--model','full'],['adqa','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.main(args)

    def test_cpu_admission_then_vc_no_submission_on_failure(self):
        for scenario in ('pass','preflight','model_fail','input_fail','vc_fail'):
            with temporary() as temp:
                calls=[];report=Path(temp)/'submission.json'
                def construct(*a,**kw):
                    self.assertEqual(kw['device'],'cpu')
                    if scenario=='model_fail':raise ValueError('explicit fixture model failure')
                    return types.SimpleNamespace(instance=object()),{'checkpoint_sha256':'checkpoint'}
                def prepare(*a):
                    if scenario=='input_fail':raise ValueError('explicit fixture input failure')
                    return [],{'catalog_sha256':'catalog','assets_sha256':'assets'}
                def vc(cmd,**kw):
                    calls.append(cmd);return subprocess.CompletedProcess(cmd,1 if scenario=='vc_fail' else 0,'fixture','')
                with patch.object(worker.environment,'check',return_value={'status':'ENVIRONMENT_READY'}),\
                     patch.object(data,'prepare',side_effect=prepare),patch.object(runtime,'construct',side_effect=construct),\
                     patch.object(data,'audit_prompts',return_value=([],{'prompts_sha256':'prompts'})),\
                     patch.object(config,'source_identity',return_value='source'),patch.object(submit.subprocess,'run',side_effect=vc),\
                     contextlib.redirect_stdout(io.StringIO()):
                    rc=submit.main(['adqa','--report',str(report)]+(['--preflight-only'] if scenario=='preflight' else []))
                saved=json.loads(report.read_text());self.assertEqual(len(calls),int(scenario in ('pass','vc_fail')))
                self.assertEqual(rc,0 if scenario in ('pass','preflight') else 1);self.assertEqual(saved['vc_attempted'],bool(calls))

    def test_actual_bash_preview_syntax_no_ml_import(self):
        bash='C:/Program Files/Git/bin/bash.exe'
        for path in (config.PACKAGE/'run.sh',common.ROOT/'run_samsone356m_adqa_gate_sweep_3090.sh'):
            r=subprocess.run([bash,'-n',str(path)],capture_output=True,text=True);self.assertEqual(r.returncode,0,r.stderr)
        with temporary() as temp:
            base=Path(temp)/'conda with space';(base/'etc/profile.d').mkdir(parents=True)
            (base/'etc/profile.d/conda.sh').write_text('conda() { :; }\npython() { '+shlex.quote(Path(sys.executable).as_posix())+' "$@"; }\n',newline='\n')
            blocker=Path(temp)/'blocker';blocker.mkdir()
            (blocker/'sitecustomize.py').write_text("import sys\nclass NoML:\n def find_spec(self,fullname,*a):\n  if fullname.split('.')[0] in ('torch','transformers','torchaudio'): raise RuntimeError('preview imported ML')\nsys.meta_path.insert(0,NoML())\n")
            env=dict(os.environ,RSMOL_CONDA_BASE=base.as_posix(),PYTHONPATH=blocker.as_posix())
            r=subprocess.run([bash,str(common.ROOT/'run_samsone356m_adqa_gate_sweep_3090.sh'),'adqa','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr);result=json.loads(r.stdout)
            self.assertEqual(len(result['protocol']['conditions']),5);self.assertEqual(result['binding']['dataset'],'adqa')
            env['PYTHONPATH']=os.pathsep.join((blocker.as_posix(),str(common.ROOT)))
            cpu=subprocess.run([sys.executable,'-B','-m','samsone356m_adqa_gate_sweep.analyze','--help'],
                env=env,capture_output=True,text=True)
            self.assertEqual(cpu.returncode,0,cpu.stderr);self.assertIn('--output-dir',cpu.stdout)


if __name__=='__main__':unittest.main()
