"""Actual schema10 nested model, independent formula, real BPE/WAV and durable recovery."""
import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path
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
from samsone356m_hybrid_mmar_attention_knockout import (config,arguments,runtime,inputs,spans,storage,metrics,
    admission,worker,submit,evaluate,results,analyze)
from samsone356m_hybrid_attn2_eval import runtime as restored,decoder as cached
from test_samsone356m_hybrid_attn2_eval import native,learned,payload,modules
from samsone356m_hybrid_knockout_math import literal_reference

ROOT=Path(__file__).resolve().parents[1]
REAL_INPUT_AUDIT={}


def engine(backend='sdpa',cache_wrapper=False):
    obj=native(backend);learned(obj,'hybrid_attn2')
    if cache_wrapper:cached.enable(obj.model.text_model.model,'hybrid_attn2')
    obj.model.eval().requires_grad_(False)
    rt=runtime.Runtime(obj)
    rt.lm.set_attn_implementation(backend)
    return rt


def synthetic(index=0):
    r=dict(index=index,source_index=index,id=f'fixture{index}',group='Signal Layer',audio={'path':'fixture'},
        question='fixture',choices=['a','','b'],candidate_token_ids=[55,None,57],choice_valid_mask=[True,False,True],
        gold_index=0,option_union=[54,55,56],readout=61,answer_prefix_length=61)
    r['record_sha256']=common.sha(r);return r


def synthetic_value(rt):
    torch.manual_seed(212)
    return dict(prefix=torch.randn(1,62,rt.reference.config.hidden_size),mask=torch.ones(1,62,dtype=torch.long),answer_prefix_length=61)


def options(folder,k=5,path='audio_to_options'):
    return arguments.parse(['mmar','--window-width',str(k),'--path',path,'--output-root',str(folder/'out'),
        '--manifest',str(folder/'input/manifest.json'),'--bootstrap-repeats','32'])


def binding_fixture(a,records):
    body=dict(schema=config.SCHEMA,task='mmar',protocol=config.protocol(a.window_width,a.path),sources={},records=records,audit={'fixture':True})
    manifest=dict(body,manifest_sha256=common.sha(body))
    model=dict(checkpoint_sha256='fixture',initial_checkpoint_sha256='original',state_sha256='fixture_state',tokenizer={},
        text_config={'id2label':{0:'A'}},whisper_config={},feature_extractor_config={})
    env=dict(status='ENVIRONMENT_READY',checks=[])
    binding=admission.identity(a,manifest,model,env)
    return manifest,binding,model,env


class HybridKnockout(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='hybrid-ko-');self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)

    def test_43_blocks_69_attention_26_doubled_exact_four_conditions_and_boundaries(self):
        self.assertEqual(len(config.BLOCKS),43);self.assertEqual(len(config.ATTENTIONS),69);self.assertEqual(len(config.DOUBLED),26)
        self.assertEqual(config.DOUBLED,(10,13,14,15,17,18,19,22,23,24,25,26,27,28,29,30,33,34,35,36,37,38,39,40,41,42))
        roots=set()
        for k in (5,9):
            for path in config.PATHS:
                a=options(self.folder,k,path);roots.add(a.output_dir)
                cs=config.conditions(k,path);self.assertEqual(len(cs),44)
                self.assertEqual(cs[1]['layers'],list(range(1,1+k//2+1)))
                self.assertEqual(cs[43]['layers'],list(range(43-k//2,44)))
                self.assertTrue(cs[28]['crosses_reentry']);self.assertTrue(cs[39]['crosses_recombine'])
                self.assertEqual(cs[28]['selected_attention_calls'],10 if k==5 else 16)
        self.assertEqual(len(roots),4);self.assertEqual(config.coordinates([18,29,40]),[
            dict(logical=18,physical=18,outer=1,stage='core_pass1',attention_passes=2,inner_prefix='audio_only'),
            dict(logical=29,physical=18,outer=2,stage='core_pass2',attention_passes=2,inner_prefix='audio_only'),
            dict(logical=40,physical=29,outer=1,stage='tail',attention_passes=2,inner_prefix='through_colon')])

    def test_exact_suffix_masks_both_repeats_and_outer_visits_independent(self):
        rt=engine();v=synthetic_value(rt);r=synthetic();events=[]
        hooks=[]
        for physical,layer in enumerate(rt.reference.layers,1):
            def after(m,a,kw,o,p=physical):
                events.append(dict(physical=p,bank=m.q_proj.active_bank,start=int(kw['cache_position'][0]),mask=kw['attention_mask'].clone()))
            hooks.append(layer.self_attn.register_forward_hook(after,with_kwargs=True))
        try:
            for k in (5,9):
                for path in config.PATHS:
                    for center in (10,18,28,39,43):
                        c=config.conditions(k,path)[center];events.clear();_,audit=rt.forward(v,r,c)
                        base,blocked,_=runtime.masks(62,r,path,'cpu')
                        self.assertEqual(len(events),69)
                        for event,(logical,physical,g,t) in zip(events,config.ATTENTIONS):
                            self.assertEqual(event['physical'],physical)
                            expected=(blocked if logical in c['layers'] else base)[:,:,event['start']:]
                            self.assertTrue(torch.equal(event['mask'],expected))
                        actual_removed=sum(int((base[:,:,e['start']:].isfinite()&~e['mask'].isfinite()).sum()) for e in events)
                        self.assertEqual(actual_removed,audit['removed_edges_per_head_total'])
                        self.assertEqual(audit,config.expected_mask_audit(r,c))
        finally:
            for h in hooks:h.remove()
        # Same physical18/19 has distinct logical visits; only selected visit is masked.
        for logical in (18,29):
            audit=config.expected_mask_audit(r,dict(path='options_to_answer',layers=[logical]))
            self.assertEqual({v['outer'] for v in audit['masked_calls']},{1 if logical==18 else 2})

    def test_late_inner_options_queries_absent_zero_edges_answer_both_present(self):
        r=synthetic()
        for logical in (25,28,36,39,40,41,42):
            c=dict(path='audio_to_options',layers=[logical]);a=config.expected_mask_audit(r,c)
            self.assertEqual(a['selected_attention_calls'],2);self.assertEqual(a['effective_attention_calls'],1)
            self.assertEqual(len(a['zero_target_calls']),1);self.assertEqual(a['zero_target_calls'][0]['repeat'],2)
            self.assertEqual(a['zero_target_calls'][0]['query_start'],61)
            a=config.expected_mask_audit(r,dict(path='options_to_answer',layers=[logical]))
            self.assertEqual(a['effective_attention_calls'],2);self.assertEqual(a['zero_target_calls'],[])

    def test_independent_complete_QKV_RoPE_FFN_delta_formula_all_four_cases(self):
        for backend in ('eager','sdpa'):
            rt=engine(backend);v=synthetic_value(rt);r=synthetic()
            for k in (5,9):
                for path in config.PATHS:
                    for center in (11,28,40):
                        c=config.conditions(k,path)[center]
                        got,_=rt.forward(v,r,c)
                        with torch.inference_mode():
                            hidden=literal_reference(rt.reference,v['prefix'],v['mask'],61,selected_layers=c['layers'],path=path)
                            want=rt.lm.lm_head(hidden[:,-1])[0]
                        torch.testing.assert_close(got,want,rtol=2e-4,atol=3e-5)

    def test_first_audio_current_outer_context_cache_and_fresh_each_condition(self):
        rt=engine();v=synthetic_value(rt);r=synthetic();captured=[]
        def observer(k,x):
            if k=='attention':captured.append(x)
        with torch.inference_mode():
            rt.reference(inputs_embeds=v['prefix'],attention_mask=v['mask'],answer_prefix_length=61,observer=observer)
        index={(e['layer'],e['outer'],e['repeat']):e for e in captured}
        for i in range(17,28):
            old=index[i,1,1]['cache'];current=index[i,2,1]['cache']
            for a,b in zip(current.seed,old.combined):self.assertTrue(torch.equal(a,b[:,:,:52]))
            if i in (24,25,26,27):
                inner=index[i,2,2]['cache']
                for a,b in zip(inner.seed,current.combined):self.assertTrue(torch.equal(a,b[:,:,:61]))
                self.assertGreater(float((inner.seed[0][:,:,52:]-old.combined[0][:,:,52:61]).abs().max()),1e-6)
        before=[tuple(t.clone() for t in x['cache'].combined) for x in captured]
        rt.forward(v,r,config.conditions(9,'options_to_answer')[28])
        for x,old in zip(captured,before):
            for a,b in zip(x['cache'].combined,old):self.assertTrue(torch.equal(a,b))
        self.assertFalse(any(hasattr(x,'combined') for x in vars(rt.reference).values()))

    def test_exception_bank_mask_hooks_restore_and_controls_diagnostic_only(self):
        rt=engine(cache_wrapper=True);v=synthetic_value(rt);r=synthetic();before=runtime.state_digest(rt.instance.model)
        target=rt.reference.layers[24].self_attn;original=target.forward
        def fail(*args,**kw):
            if target.q_proj.active_bank=='inner_g2':raise RuntimeError('injected inner2')
            return original(*args,**kw)
        with patch.object(target,'forward',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,'inner2'):rt.forward(v,r,config.conditions(5,'options_to_answer')[36])
        self.assertFalse(rt.active);self.assertTrue(all(not m._forward_pre_hooks and not m._forward_hooks for m in rt.reference.modules()))
        self.assertTrue(all(m.active_bank=='primary' for m in rt.reference.modules() if hasattr(m,'active_bank')))
        self.assertEqual(runtime.state_digest(rt.instance.model),before)
        controls=rt.controls(v,r);self.assertTrue(controls['state_unchanged']);self.assertEqual(controls['status'],'PASS')
        self.assertTrue(controls['diagnostics']['reverse_null']['exact']);self.assertTrue(controls['diagnostics']['last43_audio_options']['exact'])

    def test_actual_schema10_checkpoint_restore_learned_banks_gates_delta_and_reject(self):
        import test_samsone_eval as old
        obj=native();saved=payload(learned(obj,'hybrid_attn2'),'hybrid_attn2')
        path=self.folder/'model--step-8526.ckpt';torch.save(saved,path)
        a=options(self.folder);a.checkpoint=path
        with patch.object(restored.native,'construct',side_effect=lambda *x,**kw:(native(),dict(old.MODEL,checkpoint_sha256='original'))):
            rt,audit=runtime.construct(a,'cpu')
        self.assertEqual(audit['s2_restore']['schema_version'],10);self.assertEqual(audit['s2_restore']['cursor'],[2,0])
        self.assertFalse(audit['s2_restore']['optimizer_restored']);self.assertFalse(audit['s2_restore']['rng_restored'])
        for n,t in saved['state_dict'].items():self.assertTrue(torch.equal(t,rt.instance.model.state_dict()[n.removeprefix('audio_lm.')]))
        for change in ({'schema_version':11},{'total_step':8525},{'route':'wrong'}):
            with self.assertRaises(ValueError):restored.checkpoint_contract(dict(saved,**change),'hybrid_attn2')
        bad=copy.deepcopy(saved);bad['state_dict'].pop(next(n for n in bad['state_dict'] if 'inner_g2.lora_b' in n))
        target=native();learned(target,'hybrid_attn2')
        with self.assertRaises(ValueError):restored.restore_state(target.model,bad,'hybrid_attn2')

    def test_native_public_WAV_prefix_audio_once_space_readout_gt_not_input(self):
        import soundfile as sf
        rt=engine(cache_wrapper=True);path=self.folder/'sound.wav';sf.write(path,np.sin(np.arange(800)/31),8000)
        r=dict(index=0,id='realwav',audio={'path':str(path)},question='WHAT sound?',choices=['Red','','Blue'],gold_index=0)
        r.update(spans.build(r['question'],r['choices'],rt.instance.model.text_model.tokenizer,rt.instance._original_to_pruned_token_id,rt.instance._normalise_prompt))
        r['answer_prefix_length']=r['readout']
        with patch.object(rt.instance.model.audio_encoder,'forward',wraps=rt.instance.model.audio_encoder.forward) as audio:
            v=rt.prefix(r);self.assertEqual(audio.call_count,1)
            a,_=rt.forward(v,r,config.conditions(5,'options_to_answer')[40])
            b,_=rt.forward(v,dict(r,gold_index=2),config.conditions(5,'options_to_answer')[40])
            self.assertEqual(audio.call_count,1)
        self.assertTrue(torch.equal(a,b));self.assertEqual(v['answer_prefix_length'],v['prefix'].shape[1]-1)

    def test_real_MMAR995_native_BPE_space_cohort_and_no_audio_hash(self):
        from samsone356m_attention_knockout.gold import audit_rows
        from test_samsone356m_attention_knockout import tokens
        tokenizer,mapping,normalize=tokens();meta=Path('C:/Xlance/assets/MMAR/MMAR-meta.json')
        rows=json.loads(meta.read_text(encoding='utf-8-sig'));kept,audit=audit_rows(rows)
        ref=inputs.read(config.PACKAGE/'reference_cohort.json');self.assertEqual([str(r['id']) for _,r,_ in kept],ref['ids'])
        widths=[]
        for i,r,g in kept:
            v=spans.build(r['question'],r['choices'],tokenizer,mapping,normalize)
            self.assertEqual(v['prompt_original_ids'],tokenizer.encode(normalize(v['prompt'])+' answer: '))
            self.assertEqual(tokenizer.decode([v['prompt_original_ids'][-1]]),' ')
            self.assertIsNotNone(v['candidate_token_ids'][g]);self.assertTrue(all(52<=q<v['readout'] for q in v['option_union']))
            widths.append(v['readout']+1)
        REAL_INPUT_AUDIT.update(status='PASS_REAL_MMAR995_METADATA_BPE',rows=len(kept),source_rows=1000,excluded=audit['excluded'],
            metadata_sha256=common.file_sha(meta),prior_cohort_ids_order_equal=True,prompt_width_min=min(widths),prompt_width_max=max(widths),audio_read=False)
        self.assertEqual(len(kept),995);self.assertLess(max(widths),1000)

    def test_four_jobs_actual_run_samples_13_condition_resume_complete_zero_new_and_figures(self):
        rt=engine();v=synthetic_value(rt)
        for k in (5,9):
            for path in config.PATHS:
                folder=self.folder/f'{k}_{path}';a=options(folder,k,path);records=[synthetic(i) for i in range(2)]
                m,b,_,_=binding_fixture(a,records);rank=a.output_dir/'ranks/rank00';rank.mkdir(parents=True)
                common.write_json(a.output_dir/'run_config.json',b);common.write_json(a.output_dir/'input_manifest.json',m)
                controls=dict(status='PASS',experiment_sha256=common.sha(b),diagnostics={})
                common.write_json(rank/'controls.json',controls);original=rt.forward;calls=[0]
                def interrupted(value,r,c):
                    if calls[0]==13:raise RuntimeError('interruption')
                    calls[0]+=1;return original(value,r,c)
                with patch.object(rt,'prefix',return_value=v),patch.object(rt,'forward',side_effect=interrupted),contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(RuntimeError):worker.run_samples(a,0,rt,m,b,rank)
                with (rank/'samples.jsonl').open('ab') as stream:stream.write(b'{partial')
                with patch.object(rt,'prefix',return_value=v),contextlib.redirect_stdout(io.StringIO()):
                    report=worker.run_samples(a,0,rt,m,b,rank);done=worker.run_samples(a,0,rt,m,b,rank)
                self.assertEqual((report['rows'],report['reused'],report['new_forwards']),(88,13,75));self.assertEqual(done['new_forwards'],0)
                self.assertTrue(list(rank.glob('samples.jsonl.partial-*.bin')))
                common.write_json(rank/'worker_report.json',dict(report,status='PASS',rank=0,state_unchanged=True,
                    experiment_sha256=common.sha(b),gpu_uuid='EXPLICIT_CPU_FIXTURE'))
                summary=analyze.analyze(a);self.assertEqual(summary['status'],'PASS');self.assertEqual(len(summary['plots']['files']),2)
                table=list(csv.DictReader((a.output_dir/'analysis_b32_seed1234/window_metrics.csv').open(encoding='utf-8-sig')))
                self.assertEqual(len(table),43);self.assertIn('effective_attention_calls',table[0])
                self.assertIn('doubled_logical_layers',table[0])

    def test_journal_rejects_wrong_inner_edges_branch_or_selected_logical(self):
        r=synthetic();cs=config.conditions(5,'audio_to_options');c=cs[27];z=np.zeros(34111)
        row=dict(sequence=27,index=0,id=r['id'],condition=c['id'],record_sha256=r['record_sha256'],
            decision=metrics.decision(z,r),mask_audit=config.expected_mask_audit(r,c))
        row['sha256']=common.sha(row);storage.validate_row(row,[r],cs,0)
        for kind in ('outer','zero_edges','layer'):
            bad=copy.deepcopy(row)
            if kind=='outer':bad['mask_audit']['masked_calls'][0]['outer']=2
            elif kind=='zero_edges':bad['mask_audit']['zero_target_calls'][0]['removed_edges_per_head']=50
            else:bad['mask_audit']['selected_layers']=[1]
            bad['sha256']=common.sha({k:v for k,v in bad.items() if k!='sha256'})
            with self.assertRaises(ValueError):storage.validate_row(bad,[r],cs,0)

    def test_four_args_resource_preview_no_torch_and_cpu_failure_zero_vc(self):
        for k in (5,9):
            for path in config.PATHS:
                a=options(self.folder,k,path);b=arguments.parse(arguments.forwarded(a))
                self.assertEqual(arguments.forwarded(a),arguments.forwarded(b));cmd=submit.command(a,'fixture')
                for flag,value in (('-g','1'),('-c','8'),('-m','32G'),('-p','pdgpu-3090')):self.assertEqual(cmd[cmd.index(flag)+1],value)
                self.assertNotIn('torchrun',evaluate.launch(a))
        argv=['mmar','--window-width','5','--path','audio_to_options','--report',str(self.folder/'failure.json')]
        with patch.object(admission,'check',side_effect=ValueError('CPU fixture failure')),patch.object(submit.subprocess,'run') as vc,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(submit.main(argv),1);vc.assert_not_called()
        script="""import sys,importlib.abc
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,name,*a):
  if name.split('.')[0] in ('torch','transformers','torchaudio'): raise RuntimeError(name)
sys.meta_path.insert(0,Guard())
from samsone356m_hybrid_mmar_attention_knockout import submit,analyze
submit.main(['mmar','--window-width','9','--path','options_to_answer','--check-args'])
"""
        p=subprocess.run([sys.executable,'-B','-c',script],env={**os.environ,'PYTHONPATH':str(config.ROOT)},capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)

    def test_fresh_single_card_worker_binding_identity_interruption_and_resume(self):
        for k,path in ((5,'audio_to_options'),(9,'options_to_answer')):
            a=options(self.folder/f'{k}_{path}',k,path);records=[synthetic(i) for i in range(2)]
            m,b,model,env=binding_fixture(a,records)
            with storage.output_lock(a.output_dir):storage.claim_output(a.output_dir,b);common.write_json(a.output_dir/'input_manifest.json',m)
            file=self.folder/f'worker{k}.json';fixture=dict(argv=arguments.forwarded(a),model=model,environment=env)
            for fail,expected,rc in ((13,14,1),(0,75,0),(0,0,0)):
                fixture['fail_at']=fail;common.write_json(file,fixture)
                child=subprocess.run([sys.executable,'-B',str(ROOT/'tests/samsone356m_hybrid_knockout_startup.py'),str(file)],capture_output=True,text=True)
                self.assertEqual(child.returncode,rc,child.stdout+child.stderr)
                self.assertEqual(inputs.read(a.output_dir/'startup_calls.json')['calls'],expected)
            self.assertEqual(len(results.collect(a.output_dir)[2]),2)

    def test_input_freeze_all995_four_protocols_and_changed_boundary_refused(self):
        from test_samsone356m_attention_knockout import tokens
        from samsone356m_attention_knockout.gold import audit_rows
        from samsone356m_eval.model import validate_assets
        tok,_,_=tokens();rows=json.loads(Path('C:/Xlance/assets/MMAR/MMAR-meta.json').read_text(encoding='utf-8-sig'))
        kept,ga=audit_rows(rows);ref=inputs.read(config.PACKAGE/'reference_cohort.json')
        records=[dict(index=n,source_index=i,id=str(r['id']),question=r['question'],choices=r['choices'],gold_index=g,
            group=r['category'],original_record=r,audio={'path':'fixture_not_decoded'}) for n,(i,r,g) in enumerate(kept)]
        audit=dict(official=dict(metadata_sha256=ref['metadata_sha256'],evaluation_sha256=ref['evaluation_sha256']),excluded=ga['excluded'])
        digests=[]
        for k in (5,9):
            for path in config.PATHS:
                a=options(self.folder/f'{k}_{path}',k,path)
                with patch.object(inputs,'raw_records',side_effect=lambda *_:(copy.deepcopy(records),audit,{})):
                    value=inputs.ensure(a);before=a.manifest.read_bytes();again=inputs.ensure(a)
                self.assertEqual(value,again);self.assertEqual(a.manifest.read_bytes(),before)
                self.assertEqual(len(value['records']),995);digests.append(common.sha([r['prompt_ids'] for r in value['records']]))
                bad=copy.deepcopy(value);bad['records'][0]['answer_prefix_length']-=1
                bad['records'][0]['record_sha256']=common.sha({n:v for n,v in bad['records'][0].items() if n!='record_sha256'})
                bad['manifest_sha256']=common.sha({n:v for n,v in bad.items() if n!='manifest_sha256'})
                with self.assertRaises(ValueError):inputs.verify(bad)
        self.assertEqual(len(set(digests)),1)

    def test_actual_production_geometry_meta_and_real960_GQA_banks(self):
        from test_samsone356m_hybrid_attn2_eval import ModelTests
        ModelTests().test_production_meta_and_real960_gqa_projection_banks_delta()

    def test_actual_bash_mellow_activation_and_module(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir();f=binaries/'python'
        f.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES"\n',newline='\n');f.chmod(0o755)
        command=[bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
            'test',binaries.as_posix(),(config.ROOT/'run_samsone356m_hybrid_mmar_attention_knockout_3090.sh').as_posix(),
            'mmar','--window-width','5','--path','audio_to_options','--check-args']
        p=subprocess.run(command,env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix()},capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr);self.assertIn('samsone356m_hybrid_mmar_attention_knockout.submit',p.stdout)
