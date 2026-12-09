"""Real model/coda numerics; complete-cohort orchestration uses explicit GPU fixtures."""
import contextlib
import copy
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
import numpy as np
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_loop_adqa_mmar_analysis import arguments, config, data, metrics, runtime, storage, scoring, reuse, worker, submit, analyze
from samsone356m_s2_l14_25x3_concat_gate import recurrent as training
from samsone356m_s2_concat_gate_eval import recurrent as cached
import test_samsone356m_adqa_eval as adqa_tests
import test_samsone356m_s2_concat_gate_eval as gate_tests
import test_samsone_eval as old_tests

ROOT=Path(__file__).resolve().parents[1]
TEMP=ROOT/'.cache/samsone_loopdiag_validation'
TEMP.mkdir(parents=True,exist_ok=True)


def temporary():return tempfile.TemporaryDirectory(prefix='run_',dir=TEMP)


def obj_for(model,backend='sdpa'):
    obj=adqa_tests.native_public('full');lm=obj.model.text_model.model
    lm.set_attn_implementation(backend)
    if model=='loop':
        lm.config.use_cache=False;training.install(lm);gate_tests.learned_gate(lm.model);cached.enable(lm)
    obj.model.eval().requires_grad_(False)
    return obj


def sample(choices=None,answer='blue'):
    choices=choices or ['red','blue','wind','rain']
    from samsone_stage1.dataset import helpers
    prompt=helpers()[0].build_fixed_order_prompt('WHAT is heard?',choices)
    return dict(id='fixture',row_index=0,dataset='adqa',question='WHAT is heard?',choices=choices,answer=answer,
        prompt=prompt,gold_slots=[j for j,c in enumerate(choices) if c.strip() and data.adqa.normalized(c)==data.adqa.normalized(answer)],
        nonempty_slots=[j for j,c in enumerate(choices) if c.strip()],semantic_groups=data.groups(choices))


def describe(obj,row,p='native'):
    return data.describe_prompt(row,p,obj.model.text_model.tokenizer,obj._original_to_pruned_token_id,obj._normalise_prompt)


def value_for(obj,d):
    with torch.inference_mode():
        x=torch.randn(1,len(d['regions']),obj.model.text_model.model.config.hidden_size)
    return dict(inputs_embeds=x,attention_mask=torch.ones(x.shape[:2],dtype=torch.long))


class Numerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_all_boundaries_and_four_exits_against_training_and_independent_native_codas(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        for backend in ('eager','sdpa'):
            obj=obj_for('loop',backend);runner=runtime.Runtime(obj,'loop');lm=runner.lm;dec=runner.decoder
            row=sample();d=describe(obj,row);value=value_for(obj,d)
            before={n:v.clone() for n,v in obj.model.state_dict().items()};params={n:id(p) for n,p in obj.model.named_parameters()}
            captured={};handles=[];passes=[]
            handles.append(dec.layers[12].register_forward_hook(lambda _m,_v,out:captured.update(H0=out.clone())))
            def gate(_m,values,out):
                t=len(passes)+1;passes.append(t);captured['C'+str(t)]=values[0].clone();captured['H'+str(t)]=out.clone()
            handles.append(dec.shared_gate.register_forward_hook(gate))
            ref=copy.copy(dec);ref.__class__=training.RecurrentDecoder;ref.config=copy.deepcopy(dec.config);ref.config.use_cache=False
            with torch.inference_mode():reference=lm.lm_head(ref(**value,use_cache=False).last_hidden_state[:,-1])[0]
            for h in handles:h.remove()
            head_calls=[];norm_calls=[];block_calls=[];gate_calls=[]
            handles=[lm.lm_head.register_forward_hook(lambda *_:head_calls.append(1)),dec.norm.register_forward_hook(lambda *_:norm_calls.append(1)),
                dec.shared_gate.register_forward_hook(lambda *_:gate_calls.append(1))]
            for j,layer in enumerate(dec.layers):handles.append(layer.register_forward_pre_hook(lambda _m,_v,j=j:block_calls.append(j)))
            result,arrays=runner.analyze(value,d,row)
            for h in handles:h.remove()
            self.assertEqual((len(head_calls),len(norm_calls),len(block_calls),len(gate_calls)),(4,4,77,3))
            self.assertEqual(set(result['anchors']),set(captured));self.assertFalse(result['trace']['direct_lens'])
            for key,tensor in captured.items():np.testing.assert_array_equal(arrays[key],tensor[0,-1].numpy())
            # Run the actual original LlamaModel.forward on a separate coda module
            # inventory, preserving full sequence positions and sharing immutable weights.
            tail=copy.copy(dec);tail.__class__=LlamaModel;tail._modules=dict(dec._modules)
            tail.layers=torch.nn.ModuleList(list(dec.layers)[25:]);tail.config=copy.deepcopy(dec.config)
            tail.config.num_hidden_layers=7;tail.config.use_cache=False
            with torch.inference_mode():
                for t in range(4):
                    expected=lm.lm_head(tail(inputs_embeds=captured['H'+str(t)],attention_mask=value['attention_mask'],use_cache=False).last_hidden_state[:,-1])[0]
                    np.testing.assert_allclose(result['exits']['T'+str(t)]['label_logits'],expected[d['candidate_ids']].numpy(),rtol=1e-5,atol=1e-6)
                np.testing.assert_allclose(result['exits']['T3']['label_logits'],reference[d['candidate_ids']].numpy(),rtol=1e-5,atol=1e-6)
                only_r=lm.lm_head(tail(inputs_embeds=captured['H1'][:,-1:],use_cache=False).last_hidden_state[:,-1])[0]
                self.assertGreater(float((only_r[d['candidate_ids']]-torch.tensor(result['exits']['T1']['label_logits'])).abs().max()),1e-5)
            self.assertEqual(params,{n:id(p) for n,p in obj.model.named_parameters()})
            self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in before.items()))
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            with self.assertRaises(ValueError):runner.analyze(dict(value,inputs_embeds=value['inputs_embeds'][:,-1:]),d,row)

    def test_gate_candidate_effective_updates_and_gold_never_change_states(self):
        obj=obj_for('loop');runner=runtime.Runtime(obj,'loop');row=sample();d=describe(obj,row);value=value_for(obj,d)
        first,arrays=runner.analyze(value,d,row,controls=True)
        wrong=dict(row,gold_slots=[0]);second,again=runner.analyze(value,d,wrong)
        for k in arrays:np.testing.assert_array_equal(arrays[k],again[k])
        for t in range(4):
            a,b=first['exits']['T'+str(t)],second['exits']['T'+str(t)]
            for name in ('label_logits','slot_entropy_normalized','full_vocab_entropy','label_mass'):self.assertEqual(a[name],b[name])
        for t in (1,2,3):
            r=first['updates'][str(t)]['readout']
            self.assertGreater(r['candidate_relative'],0);self.assertGreater(r['effective_relative'],0)
            self.assertGreater(r['retained_ratio'],0);self.assertLessEqual(r['retained_ratio'],1.000001)
        self.assertTrue(first['controls']['no_cache_reference']['top1_equal'])
        self.assertTrue(first['controls']['cache_prefill_reference']['top1_equal'])
        with torch.no_grad():runner.decoder.shared_gate.linear.bias.fill_(-1000)
        closed,ca=runner.analyze(value,d,row)
        for t in (1,2,3):
            np.testing.assert_array_equal(ca['H0'],ca['H'+str(t)])
            self.assertEqual(closed['updates'][str(t)]['all']['effective_relative'],0.)

    def test_full32_actual_output_and_native_wav_capture_generation_two_prompts(self):
        import soundfile as sf
        for model in config.MODELS:
            obj=obj_for(model);runner=runtime.Runtime(obj,model);row=sample();d=describe(obj,row);letter=describe(obj,row,'letter')
            with temporary() as temp:
                path=Path(temp)/'real.wav';sf.write(path,torch.sin(torch.arange(4000)/31).numpy(),8000,subtype='PCM_16')
                captured=runner.capture(path,d)
                alternate=runner.alternate(captured,letter)
                self.assertTrue(torch.equal(captured['inputs_embeds'][:,:52],alternate['inputs_embeds'][:,:52]))
                result,arrays=runner.analyze(captured,d,row,controls=True)
                self.assertEqual(result['trace']['block_calls'],77 if model=='loop' else 32)
                if model=='full':
                    with torch.inference_mode():want=runner.lm(**captured,logits_to_keep=1).logits[0,-1]
                    np.testing.assert_allclose(result['exits']['Full']['label_logits'],want[d['candidate_ids']].numpy(),rtol=1e-5,atol=1e-6)
                    self.assertEqual(set(arrays),{'H13','H25','H32'})
                # Force native EOS, then max100: test original HF kwargs and decode.
                for eos in (True,False):
                    with torch.no_grad():
                        for p in runner.lm.parameters():p.zero_()
                        if not eos:
                            runner.decoder.norm.weight.fill_(1);runner.lm.get_input_embeddings().weight.fill_(.01)
                            runner.lm.get_input_embeddings().weight[3].fill_(1)
                    capture2=runner.capture(path,d);actual=runner.generate(capture2,d)
                    public=obj(audio=[path],prompt=d['prompt'])
                    self.assertEqual(actual['generated_text'],public)
                    self.assertEqual(actual['generated_token_ids'],[0] if eos else [3]*100)
                with patch.object(obj,'_prepare_audio',side_effect=RuntimeError('explicit frontend failure')):
                    with self.assertRaises(RuntimeError):runner.capture(path,d)
                self.assertNotIn('generate',runner.lm.__dict__)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_two_real_schema_payloads_use_existing_strict_restore_and_preserve_gate(self):
        for model in config.MODELS:
            obj=adqa_tests.native_public('full')
            if model=='full':saved=adqa_tests.full_payload(obj)
            else:
                wrapped=gate_tests.model.TrainingModel(obj.model).eval();gate_tests.learned_gate(obj.model.text_model.model.model)
                saved=gate_tests.actual_payload(wrapped,init_sha='original')
            with temporary() as temp:
                path=Path(temp)/'model.ckpt';torch.save(saved,path)
                a=types.SimpleNamespace(model=model,checkpoint=path,initial_checkpoint=Path(temp)/'released.ckpt')
                backend=__import__(config.MODELS[model]['backend'],fromlist=['construct'])
                with patch.object(backend.native,'construct',side_effect=lambda *x,**kw:(adqa_tests.native_public('full'),{'checkpoint_sha256':'original'})):
                    got,audit=runtime.construct(a)
                self.assertEqual(audit['s2_restore']['schema_version'],config.MODELS[model]['schema'])
                self.assertTrue(audit['s2_restore']['loaded_values_exact'])
                for k,v in obj.model.state_dict().items():self.assertTrue(torch.equal(v,got.instance.model.state_dict()[k]),k)
                bad=dict(saved,schema_version=7)
                with self.assertRaises(ValueError):backend.checkpoint_contract(bad,config.MODELS[model]['key'])

    def test_production960_15_5_geometry_and_gate_full_sequence(self):
        from transformers import AutoConfig,LlamaForCausalLM
        cfg=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True);cfg.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(cfg);cfg.use_cache=False
            # Meta inventory has no values on which install's exact-load checks
            # can operate; real strict install/restoration is tested above.
            lm.model=training.RecurrentDecoder(lm.model)
        self.assertEqual(lm.model.shared_gate.linear.weight.shape,(960,1920));self.assertEqual(len(lm.model.layers),32)
        self.assertEqual(lm.model.layers[13].self_attn.k_proj.out_features,320)
        gate=training.SharedChannelGate(960).eval();gate_tests.learned_gate(types.SimpleNamespace(shared_gate=gate))
        a,b=torch.randn(1,55,960),torch.randn(1,55,960)
        with torch.no_grad():
            actual=gate(a,b);g=torch.sigmoid(torch.nn.functional.linear(torch.cat((a,b),-1),gate.linear.weight,gate.linear.bias))
        torch.testing.assert_close(actual,g*a+(1-g)*b,rtol=0,atol=0)


class DataMetrics(unittest.TestCase):
    def test_real_tokenizer_spans_all_slots_unicode_and_native_gold_blindness(self):
        obj=obj_for('full')
        for choices,answer in ((['','Entered','Did not enter'],'Entered'),(['red','blue','blue'],'blue'),(['G','D','E','A#'],'D'),
                               (['vowel (/aʊ/)','I’ve left'],'vowel (/aʊ/)'),(['one','two'],'two'),(['a','b','c','d','e','f'],'f')):
            row=sample(choices,answer)
            for p in config.PROTOCOLS:
                d=describe(obj,row,p);changed=describe(obj,dict(row,answer='not a candidate',gold_slots=[]),p)
                self.assertEqual(d,changed);self.assertEqual(len(d['regions']),52+len(d['token_ids']))
                self.assertEqual(d['readout'],len(d['regions'])-1);self.assertNotIn(0,d['token_ids'])
                self.assertEqual(len(d['candidate_ids']),len(choices))
                self.assertEqual(d['token_ids'],obj._tokenize(d['normalized'])['input_ids'][0].tolist())
                self.assertEqual(d['regions'][1:51],['audio']*50)

    def test_margin_entropy_duplicate_gold_empty_slot_and_full_vocab_mass(self):
        row=sample(['','blue','blue','red'],'blue');z=torch.tensor([5.,2.,3.,1.,9.,-2.])
        v,p=metrics.readout(z,row,[0,1,2,3]);q=torch.softmax(z[:4].double(),0).numpy()
        self.assertFalse(v['correct_label']);self.assertEqual(v['margin'],-2.)
        self.assertAlmostEqual(v['gold_probability'],q[1]+q[2]);self.assertAlmostEqual(v['empty_slot_probability'],q[0])
        self.assertAlmostEqual(v['slot_entropy_normalized'],-float(np.sum(q*np.log(q)))/np.log(4))
        self.assertLess(v['label_mass'],.1);self.assertFalse(v['full_vocab_top1_is_original_label'])
        missing,_=metrics.readout(z,dict(row,gold_slots=[]),[0,1,2,3])
        for k in ('margin','gold_probability','correct_label'):self.assertIsNone(missing[k])
        self.assertEqual(missing['slot_entropy_normalized'],v['slot_entropy_normalized'])
        self.assertEqual(metrics.jsd(p,p),0.)

    def test_complete3000_data_no_audio_hash_and_relative_catalog_across_roots(self):
        with temporary() as temp:
            dirs=[Path(temp)/'left',Path(temp)/'right']
            for folder in dirs:adqa_tests.fixture(folder)
            record=json.loads((dirs[0]/'eval.jsonl').read_text().splitlines()[0]);self.assertEqual(record['id'],'eval_3000')
            catalogs=[]
            for folder in dirs:
                a=arguments.resolve(arguments.parser().parse_args(['--dataset','adqa','--model','loop','--dataset-dir',str(folder),
                    '--output-root',str(Path(temp)/'out')]))
                original=common.file_sha
                def no_audio(path):
                    if Path(path).suffix.lower() in ('.wav','.mp3','.flac'):raise AssertionError('audio hashing prohibited')
                    return original(path)
                with patch.object(common,'file_sha',side_effect=no_audio):catalog,audit=data.prepare(a)
                self.assertEqual(len(catalog),3000);self.assertEqual(audit['gold_available'],3000)
                catalogs.append(catalog)
            self.assertEqual(catalogs[0],catalogs[1])
            self.assertNotIn('audio_source_sha256',catalogs[0][0]);self.assertEqual(catalogs[0][0]['audio_relative'],'eval_audios/source.wav')
            self.assertEqual(config.canonical('/mnt/cloudstorfs/sjtu_home/jinwei.zhang/data'),'/hpc_stor03/sjtu_home/jinwei.zhang/data')
            self.assertEqual(config.canonical('/mnt/cloudstorfs/sjtu_home/jinwei.zhang_other/data'),'/mnt/cloudstorfs/sjtu_home/jinwei.zhang_other/data')

    def test_bootstrap_pairs_nan_cohort_and_audio_cluster_denominators(self):
        x=np.array([[1.,np.nan],[0.,1.],[-1.,0.],[1.,1.]])
        a=analyze.bootstrap(x,200);b=analyze.bootstrap(x,200)
        self.assertEqual(a,b);self.assertEqual(a[0]['n'],4);self.assertEqual(a[1]['n'],3)
        self.assertEqual(a[0]['mean'],.25);self.assertAlmostEqual(a[1]['mean'],2/3)
        c=analyze.bootstrap(x,200,clusters=['same','same','other','third'])
        self.assertEqual(c[0]['mean'],.25);self.assertEqual(c[1]['n'],3)
        self.assertEqual(analyze.bootstrap(np.empty((0,2)),20),[dict(n=0,mean=None,ci95=None)]*2)

    def test_default10000_bootstrap_keeps_constant_paired_difference(self):
        x=np.linspace(-1,1,3000)
        result=analyze.bootstrap(np.column_stack((x,x+1)),10000)
        self.assertAlmostEqual(result[1]['mean']-result[0]['mean'],1.)
        for a,b in zip(result[0]['ci95'],result[1]['ci95']):self.assertAlmostEqual(b-a,1.,places=12)


class EntryTests(unittest.TestCase):
    def test_four_jobs_exact_paths_resource_roundtrip_and_invalid_overrides(self):
        a=arguments.parser(submission=True).parse_args(['all','--check-args']);jobs=submit.planned(a)
        self.assertEqual([(j.dataset,j.model) for j in jobs],[('adqa','loop'),('adqa','full'),('mmar','loop'),('mmar','full')])
        for job in jobs:
            cmd=submit.command(job,'fixture');back=arguments.resolve(arguments.parser().parse_args(shlex.split(cmd[-1])[3:]))
            self.assertEqual(back.checkpoint,job.checkpoint);self.assertEqual(back.output_dir,job.output_dir)
            self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
        self.assertEqual(len({j.output_dir for j in jobs}),4)
        self.assertFalse(config.protocol()['no_direct_lens'] is False)
        with self.assertRaises(ValueError):arguments.resolve(arguments.parser().parse_args(['--dataset','adqa','--model','loop','--checkpoint','wrong.ckpt']))
        for values in (['all','--dataset-dir','one'],['all','--model','all','--native-source-dir','one'],['all','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):submit.main(values)

    def test_cpu_admission_independent_failures_no_gpu_until_ready(self):
        for scenario in ('pass','cpu','bad_model','bad_data','bad_vc'):
            with temporary() as temp:
                loads=[];vc_calls=[];original_run=subprocess.run
                def fake_vc(command,*args,**kwargs):
                    if command and command[0]=='vc':
                        vc_calls.append(command)
                        return subprocess.CompletedProcess(command,1 if scenario=='bad_vc' else 0,'fixture','')
                    return original_run(command,*args,**kwargs)
                def construct(job,**kw):
                    loads.append(job.model);self.assertEqual(kw['device'],'cpu')
                    if scenario=='bad_model' and job.model=='loop':raise ValueError('explicit CPU restore failure')
                    return types.SimpleNamespace(instance=object()),{'checkpoint_sha256':'checkpoint'}
                def prepare(job):
                    if scenario=='bad_data' and job.dataset=='adqa':raise ValueError('explicit catalog failure')
                    return [],dict(catalog_sha256='catalog',assets_sha256='assets')
                report=Path(temp)/'submit.json'
                with patch.object(worker.environment,'check',return_value={'status':'ENVIRONMENT_READY'}),patch.object(runtime,'construct',side_effect=construct),\
                     patch.object(data,'prepare',side_effect=prepare),patch.object(data,'audit_prompts',return_value=([],{'prompts_sha256':'prompts'})),\
                     patch.object(config,'source_identity',return_value='source'),patch.object(submit.subprocess,'run',side_effect=fake_vc),\
                     contextlib.redirect_stdout(io.StringIO()):
                    code=submit.main(['all','--report',str(report)]+(['--preflight-only'] if scenario=='cpu' else []))
                self.assertEqual(loads,['loop','full']);self.assertEqual(len(vc_calls),0 if scenario=='cpu' else 2 if scenario in ('bad_data','bad_model') else 4)
                saved=json.loads(report.read_text());self.assertEqual(len(saved['jobs']),4)
                self.assertEqual(code,0 if scenario in ('pass','cpu') else 1,(scenario,saved))

    def test_actual_bash_preview_no_torch_assets_and_script_syntax(self):
        bash='C:/Program Files/Git/bin/bash.exe'
        for file in (config.PACKAGE/'run.sh',common.ROOT/'run_samsone356m_loop_adqa_mmar_analysis_3090.sh'):
            result=subprocess.run([bash,'-n',str(file)],capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stderr)
        with temporary() as temp:
            base=Path(temp)/'conda with space';(base/'etc/profile.d').mkdir(parents=True)
            py=Path(sys.executable).as_posix()
            (base/'etc/profile.d/conda.sh').write_text('conda() { :; }\npython() { '+shlex.quote(py)+' "$@"; }\n',encoding='utf-8',newline='\n')
            blocker=Path(temp)/'blocker';blocker.mkdir()
            (blocker/'sitecustomize.py').write_text("import sys\nclass NoML:\n def find_spec(self,fullname,*a):\n  if fullname.split('.')[0] in ('torch','transformers','torchaudio'): raise RuntimeError('preview imported ML')\nsys.meta_path.insert(0,NoML())\n")
            env=dict(os.environ,RSMOL_CONDA_BASE=base.as_posix(),PYTHONPATH=blocker.as_posix())
            result=subprocess.run([bash,str(common.ROOT/'run_samsone356m_loop_adqa_mmar_analysis_3090.sh'),'all','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);lines=[json.loads(v) for v in result.stdout.splitlines()]
            self.assertEqual(len(lines),4);self.assertEqual({v['binding']['model'] for v in lines},{'loop','full'})


if __name__=='__main__':unittest.main()
