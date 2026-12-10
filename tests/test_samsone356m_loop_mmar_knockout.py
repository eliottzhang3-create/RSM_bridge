"""Actual small native32/56-call math, learned gate, complete tokenizer and MMAR995 identities."""
import contextlib
import copy
import io
import json
import math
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
from samsone356m_loop_mmar_attention_knockout import config,arguments,inputs,spans,runtime,metrics,storage,admission,worker,results,analyze,submit,evaluate,compare
from test_samsone356m_loop_adqa_mmar_analysis import obj_for,temporary
import test_samsone356m_s2_concat_gate_eval as gate_tests
import test_samsone356m_adqa_eval as adqa_tests


def record(obj,index=0):
    r=dict(index=index,source_index=index,id=f'fixture{index}',group='Signal Layer',question='What is heard?',
        choices=['red','','blue','rain'],gold_index=2,audio={'path':'fixture.wav'})
    r.update(spans.build(r['question'],r['choices'],obj.model.text_model.tokenizer,obj._original_to_pruned_token_id,obj._normalise_prompt))
    r['record_sha256']=common.sha(r);return r


def value(obj,r):
    return dict(prefix=torch.randn(1,r['readout']+1,obj.model.text_model.model.config.hidden_size),mask=torch.ones(1,r['readout']+1,dtype=torch.long))


def hand_reference(engine,v,r,c):
    """Independent explicit QKV/RoPE/softmax/FFN schedule; never runs hooked attention.forward."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb,repeat_kv
    dec=engine.reference;h=v['prefix'];length=h.shape[1];position=torch.arange(length)[None,:]
    cos,sin=dec.rotary_emb(h,position);base=torch.full((length,length),float('-inf')).triu(1)
    selected=set(c['layers']);previous=None
    with torch.inference_mode():
        for logical,physical in enumerate(config.SCHEDULE,1):
            layer=dec.layers[physical-1]
            if logical in (14,26,38):previous=h
            residual=h;x=layer.input_layernorm(h);a=layer.self_attn;dim=a.head_dim
            q=a.q_proj(x).view(1,length,-1,dim).transpose(1,2)
            k=a.k_proj(x).view(1,length,-1,dim).transpose(1,2);vv=a.v_proj(x).view(1,length,-1,dim).transpose(1,2)
            q,k=apply_rotary_pos_emb(q,k,cos,sin);groups=q.shape[1]//k.shape[1];k=repeat_kv(k,groups);vv=repeat_kv(vv,groups)
            score=q@k.transpose(-1,-2)/math.sqrt(dim)+base
            if logical in selected:
                queries,keys=(r['option_union'],list(range(1,51))) if c['path']=='audio_to_options' else ([r['readout']],r['option_union'])
                for query in queries:score[:,:,query,keys]=float('-inf')
            out=(score.softmax(-1)@vv).transpose(1,2).reshape(1,length,-1)
            h=residual+a.o_proj(out);h=h+layer.mlp(layer.post_attention_layernorm(h))
            if logical in (25,37,49):
                g=torch.sigmoid(torch.nn.functional.linear(torch.cat((h,previous),-1),dec.shared_gate.linear.weight,dec.shared_gate.linear.bias))
                h=g*h+(1-g)*previous
        return engine.lm.lm_head(dec.norm(h)[:,-1])[0]


class LogicalNumerics(unittest.TestCase):
    def test_all_coordinates_k9_crossings_and_pass_combinations(self):
        cs=config.conditions();self.assertEqual(len(cs),127)
        self.assertEqual(sum(c['kind']=='window' for c in cs),112);self.assertEqual(sum(c['kind']=='pass_set' for c in cs),14)
        self.assertEqual(len({c['id'] for c in cs}),127)
        for c in cs:
            self.assertEqual([r['logical'] for r in c['coordinates']],c['layers'])
            self.assertEqual([r['physical'] for r in c['coordinates']],[config.SCHEDULE[i-1] for i in c['layers']])
            if c['kind']=='window':self.assertEqual(c['layers'],list(range(max(1,c['center']-4),min(56,c['center']+4)+1)))
        by={c['id']:c for c in cs}
        self.assertEqual(by['audio_to_options_L25']['crossed_gate_boundaries'],[25])
        self.assertEqual(by['audio_to_options_L37']['segments'][1]['stage'],'pass3')
        self.assertEqual(by['audio_to_options_L49']['segments'][1]['stage'],'tail')
        self.assertEqual(by['audio_to_options_passes_13']['layers'],list(range(14,26))+list(range(38,50)))
        self.assertEqual(by['audio_to_options_L01']['layers'],list(range(1,6)))
        self.assertEqual(by['audio_to_options_L56']['layers'],list(range(52,57)))
        with self.assertRaises(ValueError):config.conditions(1)

    def test_real56_math_both_paths_crossings_and_naturally_recomputed_gates(self):
        obj=obj_for('loop');engine=runtime.Runtime(obj);r=record(obj);v=value(obj,r)
        params={n:id(p) for n,p in obj.model.named_parameters()};state={n:x.clone() for n,x in obj.model.state_dict().items()}
        cs=config.conditions();selected=[cs[0]]+[next(c for c in cs if c['path']==path and c['kind']=='window' and c['center']==center)
            for path,center in (('audio_to_options',14),('audio_to_options',25),('audio_to_options',37),('audio_to_options',49),('audio_to_options',56),
                ('options_to_answer',14),('options_to_answer',26),('options_to_answer',38),('options_to_answer',56))]
        selected.extend(c for c in cs if c['kind']=='pass_set')
        for c in selected:
            actual,audit=engine.forward(v,r,c);expected=hand_reference(engine,v,r,c)
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
            self.assertEqual([x['logical'] for x in audit['masked_calls']],c['layers']);self.assertEqual(audit['gate_after'],[25,37,49])
        captured=[];h=engine.reference.shared_gate.linear.register_forward_hook(lambda _m,_v,out:captured.append(out.clone()))
        clean,_=engine.forward(v,r,cs[0]);first=captured[:];captured.clear()
        engine.forward(v,r,next(c for c in cs if c['id']=='options_to_answer_L14'));h.remove()
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(first,captured)))
        late,_=engine.forward(v,r,dict(cs[0],path='audio_to_options',layers=[56]));torch.testing.assert_close(late,clean,rtol=0,atol=0)
        changed,_=engine.forward(v,r,dict(cs[0],path='options_to_answer',layers=[56]))
        self.assertGreater(float((changed-clean).abs().max()),1e-6)
        self.assertEqual(params,{n:id(p) for n,p in obj.model.named_parameters()})
        self.assertTrue(all(torch.equal(x,obj.model.state_dict()[n]) for n,x in state.items()))
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_shared_physical14_targeted_once_per_pass_and_exception_cleanup(self):
        obj=obj_for('loop');engine=runtime.Runtime(obj);r=record(obj);v=value(obj,r)
        for logical in (14,26,38):
            c=dict(config.conditions()[0],path='audio_to_options',layers=[logical]);_,audit=engine.forward(v,r,c)
            self.assertEqual(audit['masked_calls'],[dict(logical=logical,physical=14,blocked=True)])
        with patch.object(engine.reference.layers[14].self_attn,'forward',side_effect=RuntimeError('explicit fixture failure')):
            with self.assertRaises(RuntimeError):engine.forward(v,r,config.conditions()[1])
        self.assertFalse(engine.active);self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
        self.assertEqual(engine.forward(v,r,config.conditions()[0])[1]['logical_calls'],56)
        wrong=dict(r,gold_index=0)
        a,_=engine.forward(v,r,config.conditions()[12]);b,_=engine.forward(v,wrong,config.conditions()[12]);torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_masks_all_heads_direction_normalization_and_no_gt_input(self):
        obj=obj_for('loop');r=record(obj);n=r['readout']+1
        for path in config.PATHS:
            base,blocked,count=runtime.masks(n,r,path,'cpu')
            q,k=(r['option_union'],list(range(1,51))) if path=='audio_to_options' else ([r['readout']],r['option_union'])
            self.assertEqual(count,len(q)*len(k));self.assertTrue(torch.equal(base[0,0].isfinite(),torch.ones(n,n,dtype=torch.bool).tril()))
            weights=(torch.randn(1,15,n,n)+blocked).softmax(-1)
            for query in q:self.assertTrue(bool((weights[:,:,query,k]==0).all()))
            torch.testing.assert_close(weights.sum(-1),torch.ones(1,15,n))
            self.assertTrue(bool(torch.isfinite(blocked[0,0,r['readout'],r['readout']])))

    def test_real_public_wav_prefix_and_original_training_baseline_controls(self):
        import soundfile as sf
        obj=obj_for('loop');engine=runtime.Runtime(obj);r=record(obj)
        with temporary() as temp:
            p=Path(temp)/'a.wav';sf.write(p,torch.sin(torch.arange(800)/7).numpy(),8000,subtype='PCM_16');r['audio']={'path':str(p)}
            v=engine.prefix(r);self.assertEqual(v['prefix'].shape[1],r['readout']+1)
            checks=engine.controls(v,r);self.assertTrue(checks['state_unchanged']);self.assertEqual(checks['status'],'PASS')
            self.assertTrue(checks['diagnostics']['repeat']['exact']);self.assertTrue(checks['diagnostics']['last56_audio_options']['exact'])
            self.assertNotIn('generate',engine.lm.__dict__)

    def test_real_schema2_restore_learned_gate_and_production_geometry(self):
        obj=adqa_tests.native_public('full');wrapped=gate_tests.model.TrainingModel(obj.model).eval()
        gate_tests.learned_gate(obj.model.text_model.model.model);saved=gate_tests.actual_payload(wrapped,init_sha='original')
        from samsone356m_s2_concat_gate_eval import runtime as parent
        with temporary() as temp:
            p=Path(temp)/'model.ckpt';torch.save(saved,p);a=types.SimpleNamespace(checkpoint=p,initial_checkpoint=Path(temp)/'released')
            with patch.object(parent.native,'construct',side_effect=lambda *a,**kw:(adqa_tests.native_public('full'),{'checkpoint_sha256':'original'})):
                engine,audit=runtime.construct(a)
            self.assertEqual(audit['s2_restore']['schema_version'],2);self.assertTrue(audit['s2_restore']['trained_gate_loaded'])
            self.assertTrue(all(torch.equal(v,engine.instance.model.state_dict()[k]) for k,v in obj.model.state_dict().items()))
            with self.assertRaises(ValueError):parent.checkpoint_contract(dict(saved,total_step=8526),'l14_25x3_concat_gate')
        from transformers import AutoConfig,LlamaForCausalLM
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
        cfg=AutoConfig.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True);cfg.vocab_size=34111
        with torch.device('meta'):lm=LlamaForCausalLM(cfg);dec=RecurrentDecoder(lm.model)
        self.assertEqual((cfg.hidden_size,cfg.num_attention_heads,cfg.num_key_value_heads),(960,15,5))
        self.assertEqual(dec.shared_gate.linear.weight.shape,(960,1920))

    def test_actual960_15query_5kv_attention_against_independent_qkv_rope(self):
        from test_samsone356m_attention_knockout import NativeMask
        case=NativeMask('test_real960_dimension15query5kv_independent_qkv_rope_softmax')
        case.test_real960_dimension15query5kv_independent_qkv_rope_softmax()


class StatisticsEntries(unittest.TestCase):
    def test_native_prompt_only_exact_public_builder_and_final_empty_slot(self):
        from samsone_stage1.dataset import helpers
        obj=obj_for('loop')
        for choices in (['red','blue'],['red','','blue'],['red','blue','']):
            built=spans.build('  What is heard?  ',choices,obj.model.text_model.tokenizer,obj._original_to_pruned_token_id,obj._normalise_prompt)
            expected=helpers()[0].build_fixed_order_prompt('  What is heard?  ',choices)
            self.assertEqual(built['prompt'],expected)
            self.assertEqual(built['prompt_normalized'],obj._normalise_prompt(expected)+' answer: ')
            self.assertNotIn('instruction',built['token_groups']);self.assertNotIn('instruction',built['character_groups'])
            self.assertEqual(built['prompt_ids'],obj._tokenize(built['prompt_normalized'])['input_ids'][0].tolist())
            self.assertIsNone(config.protocol()['prompt_instruction'])
            self.assertIn('not_complete_option_text',config.protocol()['score_scope'])
        self.assertTrue(config.namespace().endswith('_native_v2'))
        self.assertFalse(hasattr(config,'INSTRUCTION'))

    def test_real_mmar995_metadata_full_BPE_old_Full_identity_no_audio_decode(self):
        from collections import Counter
        from samsone_stage1.dataset import helpers
        obj=obj_for('loop');meta=Path('C:/Xlance/assets/MMAR/MMAR-meta.json')
        rows=helpers()[1].load_mmar_records(meta);kept,audit=inputs.gold.audit_rows(rows)
        reference=inputs.read(config.PACKAGE/'reference_cohort.json')
        self.assertEqual([str(r['id']) for _,r,_ in kept],reference['ids'])
        old=inputs.read(Path('C:/Xlance/assets/InnerAnalysis/Samsone356M/analysis_b10000_seed1234/analysis_report.json'))
        self.assertEqual(common.file_sha(meta),old['input_audit']['official']['metadata_sha256'])
        widths=[];bodies=[]
        for index,r,gold in kept:
            d=spans.build(r['question'],r['choices'],obj.model.text_model.tokenizer,obj._original_to_pruned_token_id,obj._normalise_prompt)
            self.assertEqual(d['prompt_ids'],obj._tokenize(d['prompt_normalized'])['input_ids'][0].tolist())
            self.assertIsNotNone(d['candidate_token_ids'][gold]);self.assertTrue(all(52<=i<d['readout'] for i in d['option_union']))
            widths.append(d['readout']+1);bodies.append(dict(id=str(r['id']),**d))
        report=dict(status='PASS_REAL_MMAR995_METADATA_AND_BPE',source_rows=1000,rows=len(kept),
            metadata_sha256=common.file_sha(meta),excluded=audit['excluded'],groups=dict(Counter(r['category'] for _,r,_ in kept)),
            widths=dict(min=min(widths),max=max(widths)),prompts_sha256=common.sha(bodies),
            matches_prior_full_ids_order_categories=True,audio_content_read=False,audio_existence='NOT_RUN_LOCAL_AUDIO_IS_TAR',
            production_checkpoint='NOT_RUN',cuda='NOT_RUN',source_sha256=arguments.source_identity())
        common.write_json(Path(__file__).resolve().parents[1]/'audit_reports/samsone356m_loop_mmar_knockout_real_inputs.json',report)

    def test_scoring_empty_slot_gold_margin_legacy_gap_stable_nll(self):
        r=dict(candidate_token_ids=[1,None,2,3],gold_index=2)
        z=np.array([9.,1000.,-1000.,0.]);m=metrics.decision(z,r);metrics.validate(m,r)
        self.assertEqual(m['gold_margin'],-2000.);self.assertEqual(m['top_two_gap'],1000.)
        self.assertTrue(math.isfinite(m['gold_nll']));self.assertGreater(m['gold_nll'],1999)
        self.assertEqual(m['probabilities'][1],None);self.assertEqual(m['predicted_index'],0)

    def test_actual_singlecard_bash_preview_and_no_ml_cpu_analysis(self):
        bash='C:/Program Files/Git/bin/bash.exe'
        for path in (config.PACKAGE/'run.sh',common.ROOT/'run_samsone356m_loop_mmar_attention_knockout_3090.sh'):
            p=subprocess.run([bash,'-n',str(path)],capture_output=True,text=True);self.assertEqual(p.returncode,0,p.stderr)
        a=arguments.parse(['mmar','--check-args']);cmd=submit.command(a,'fixture')
        back=arguments.parse(shlex.split(cmd[-1])[3:]);self.assertEqual(back.checkpoint,a.checkpoint)
        self.assertEqual([cmd[cmd.index(k)+1] for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
        self.assertNotIn('torch.distributed',repr(evaluate.launch(a)))
        for argv in (['mmar','--window-width','1'],['adqa'],['mmar','--check-args','--preflight-only']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):arguments.parse(argv)
        with temporary() as temp:
            root=Path(temp);base=root/'conda space';(base/'etc/profile.d').mkdir(parents=True)
            (base/'etc/profile.d/conda.sh').write_text('conda() { :; }\npython() { '+shlex.quote(Path(sys.executable).as_posix())+' "$@"; }\n',newline='\n')
            block=root/'block';block.mkdir();(block/'sitecustomize.py').write_text("import sys\nclass NoML:\n def find_spec(self,n,*a):\n  if n.split('.')[0] in ('torch','transformers','torchaudio'): raise RuntimeError('unexpected ML import')\nsys.meta_path.insert(0,NoML())\n")
            env=dict(os.environ,RSMOL_CONDA_BASE=base.as_posix(),PYTHONPATH=os.pathsep.join((str(block),str(common.ROOT))))
            p=subprocess.run([bash,str(common.ROOT/'run_samsone356m_loop_mmar_attention_knockout_3090.sh'),'mmar','--check-args'],env=env,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr);self.assertEqual(len(json.loads(p.stdout)['conditions']),127)
            p=subprocess.run([sys.executable,'-B','-m','samsone356m_loop_mmar_attention_knockout.analyze','--help'],env=env,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)

    def test_cpu_submission_failure_isolation_and_no_gpu_until_ready(self):
        for scenario in ('pass','preflight','bad_admission','bad_vc'):
            with temporary() as temp:
                report=Path(temp)/'submission.json';calls=[]
                def ready(a):
                    if scenario=='bad_admission':raise ValueError('fixture CPU restore failure')
                    return {'status':'READY_FOR_GPU','binding':{}},{'records':[{}]*995}
                def run(cmd,**kw):calls.append(cmd);return subprocess.CompletedProcess(cmd,int(scenario=='bad_vc'),'fixture','')
                with patch.object(admission,'check',side_effect=ready),patch.object(submit.subprocess,'run',side_effect=run),contextlib.redirect_stdout(io.StringIO()):
                    rc=submit.main(['mmar','--report',str(report)]+(['--preflight-only'] if scenario=='preflight' else []))
                self.assertEqual(len(calls),int(scenario in ('pass','bad_vc')));self.assertEqual(rc,int(scenario in ('bad_admission','bad_vc')))
                self.assertEqual(json.loads(report.read_text())['vc_attempted'],bool(calls))

    def test_json_identity_int_keys_source_line_endings_and_gpu_binding(self):
        a=arguments.parse(['mmar','--check-args']);model=dict(checkpoint_sha256='c',initial_checkpoint_sha256='i',state_sha256='s',tokenizer={},
            text_config={'id2label':{0:'A'}},whisper_config={},feature_extractor_config={})
        manifest=dict(manifest_sha256='m',records=[{}])
        identity=admission.identity(a,manifest,model,{'checks':[]});self.assertEqual(identity['text_config']['id2label'],{'0':'A'})
        admission.verify_identity(identity,json.loads(json.dumps(identity)))
        with self.assertRaises(admission.IdentityMismatch):admission.verify_identity(identity,dict(identity,checkpoint_sha256='bad'))
        self.assertEqual(worker.device_binding({'CUDA_VISIBLE_DEVICES':'GPU-fixture'}),(0,'GPU-fixture'))
        for env in ({'CUDA_VISIBLE_DEVICES':'0,1'},{'CUDA_VISIBLE_DEVICES':'-1'},{'WORLD_SIZE':'8'}):
            with self.assertRaises(ValueError):worker.device_binding(env)


if __name__=='__main__':unittest.main()
