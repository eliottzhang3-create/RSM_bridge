"""Sequential isolated copies for native32 and R2M5 gen+0.1 choice CE."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1];CODE=ROOT/'code/RSmol';INDEX=CODE/'samsone356m_choice_ce01'
VARIANTS={
 'baseline':dict(source='samsone356m_nonloop_stage2_from_released',schema=473,stage='NONLOOP_DIRECT_S2_CHOICE_CE01'),
 'mesh':dict(source='samsone356m_mesh_l14_28x2_stage2_from_released',schema=474,stage='MESH_R2M5_DIRECT_S2_CHOICE_CE01'),
}
for v in VARIANTS.values():v['package']=v['source']+'_choice_ce01'
METRICS=('loss_gen','loss_choice','loss_choice_weighted','loss_total','letter_ce',
 'neg_log_p_choices','p_choices','choice_accuracy','full_vocab_letter_accuracy',
 'full_vocab_valid_letter_rate','letter_identity_abs_error')


def write(p,text):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8',newline='\n')


def protect():
    if (INDEX/'parent_sources.json').exists():return
    paths=set()
    for name in (VARIANTS['baseline']['source'],VARIANTS['mesh']['source'],'samsone356m_mesh_stage2_from_released_eval'):
        manifest=CODE/name/'sync_files.txt'
        if not manifest.exists():manifest=CODE/'samsone356m_direct_s2_ablation/sync_files.txt'
        paths.update(ROOT/line for line in manifest.read_text(encoding='utf-8').splitlines()
                     if (ROOT/line).is_file() and line!='RM.md')
        paths.update(p for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for filename in ('test_samsone356m_mesh_direct_s2.py','samsone356m_mesh_direct_s2_cpu_worker.py',
                     'test_samsone356m_direct_s2_ablation.py','samsone356m_direct_s2_ablation_cpu_worker.py'):
        paths.add(ROOT/'tests'/filename)
    write(INDEX/'parent_sources.json',json.dumps({'files':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}},indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes()
    write(INDEX/'rm_before.json',json.dumps({'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')


def build(key):
    protect();v=VARIANTS[key];old=v['source'];name=v['package'];dest=CODE/name
    if dest.exists():raise ValueError('refusing to overwrite '+str(dest))
    oldroute=(old+'_5slot' if key=='mesh' else old)+'_fp32_2epochs_gbs128_s1lr_v1'
    route=name+'_fp32_2epochs_gbs128_s1lr_v1'
    def rename(text):return text.replace(oldroute,'__NEW_ROUTE__').replace(old,name).replace('__NEW_ROUTE__',route)
    for p in sorted((CODE/old).rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts:continue
        if p.name in ('README.md','sync_files.txt','parent_sources.json','rm_before.json'):continue
        if p.suffix not in ('.py','.json','.sh'):continue
        target=dest/p.relative_to(CODE/old)
        if p.suffix=='.json':
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes());continue
        text=rename(p.read_text(encoding='utf-8'))
        if p.name=='contract.py':
            text=re.sub(r'^SCHEMA = \d+$',f"SCHEMA = {v['schema']}",text,flags=re.M)
            text=re.sub(r'^STAGE = .*$',f"STAGE = {v['stage']!r}",text,flags=re.M)
            text=text.replace('PEAKS = ',f'CHOICE_WEIGHT = 0.1\nCHOICE_PROTOCOL = "explicit_abcd_single_gold_first_target_prev_logit_sample_mean_v1"\nLOSS_METRIC_NAMES = {METRICS!r}\nPEAKS = ',1)
            text=text.replace('one final exit; CE only','one final exit; generation CE plus 0.1 sample-mean first-letter choice CE')
            text=text.replace('    adamw=dict(',"    choice_weight=CHOICE_WEIGHT,choice_protocol=CHOICE_PROTOCOL,\n    choice_candidates='bare lowercase a/b/c/d single retained tokens',\n    choice_reduction='sample mean per actual microbatch; then actual micro and active rank mean',\n    choice_target='explicit original gold_option_index only; duplicate text does not add positives',\n    adamw=dict(",1)
        elif p.name=='data.py':
            text=text.replace('PACKAGE, code_identity, load_sealed, seal_json','PACKAGE, code_identity, load_sealed, seal_json, CHOICE_PROTOCOL')
            text=text.replace('    return {"sample_key": row["sample_key"],',
                "    from .options import option_record\n    choice=option_record(row,dataset,post,start)\n    return {\"choice\":choice,\"sample_key\": row[\"sample_key\"],",1)
            text=text.replace('seal.get("status") != "PASS" or seal.get("binding", {}).get("training_data_format") != FORMAT',
                'seal.get("status") != "PASS" or seal.get("choice_protocol") != CHOICE_PROTOCOL or seal.get("binding", {}).get("training_data_format") != FORMAT')
            text=text.replace('{"status": "PASS", "binding": binding, "rows": count,',
                '{"status": "PASS", "choice_protocol":CHOICE_PROTOCOL,"binding": binding, "rows": count,')
            text=text.replace('    return {"audio_features_batch":',
                '    return {"choice":{\n                "token_ids":torch.tensor([x["choice"]["token_ids"] for x in rows],dtype=torch.long),\n                "gold_index":torch.tensor([x["choice"]["gold_index"] for x in rows],dtype=torch.long),\n                "first_target_post":torch.tensor([x["choice"]["first_target_post"] for x in rows],dtype=torch.long)},\n            "audio_features_batch":')
        elif p.name=='model.py':
            text=text.replace('        self.context_limit = ',
                '        self.last_loss_metrics = None\n        self.last_loss_counts = None\n        self.context_limit = ',1)
            text=text.replace('        lengths = batch[',
                '        self.last_loss_metrics = None; self.last_loss_counts = None\n        native_batch = {k:v for k,v in batch.items() if k!="choice"}\n        lengths = batch[',1)
            text=text.replace('output, _ = self.audio_lm(**batch, max_tokens=None)',
                              'output, attention = self.audio_lm(**native_batch, max_tokens=None)')
            text=text.replace('        return output.loss',
                '        from .loss import objective\n        total,metrics,counts=objective(output,attention,batch)\n        self.last_loss_metrics,self.last_loss_counts=metrics,counts\n        return total',1)
        elif p.name=='optimization.py':
            text=text.replace('from .model import parameter_role,gradient_audit',
                              'from .contract import LOSS_METRIC_NAMES\nfrom .model import parameter_role,gradient_audit')
            text=text.replace('    total_loss=torch.zeros((),device=device)',
                '    total_loss=torch.zeros((),device=device)\n    diagnostics=torch.zeros(len(LOSS_METRIC_NAMES),device=device,dtype=torch.float64)\n    loss_counts=torch.zeros(2,device=device,dtype=torch.long)')
            needle='                total_loss+=loss.detach()*factor/len(batches)'
            insert='''                diagnostics+=ddp.module.last_loss_metrics*factor/len(batches)
                loss_counts+=ddp.module.last_loss_counts*int(real)
                ddp.module.last_loss_metrics=None;ddp.module.last_loss_counts=None
'''
            if key=='baseline':
                # Baseline uses one indentation level less than MeSH's try.
                text=text.replace('            total_loss+=loss.detach()*factor/len(batches)',
                    insert.replace('                ','            ')+'            total_loss+=loss.detach()*factor/len(batches)')
                text=text.replace('    return float(total_loss/dist.get_world_size()),audit',
                    "    dist.all_reduce(diagnostics);dist.all_reduce(loss_counts)\n    audit['loss_metrics']=dict(zip(LOSS_METRIC_NAMES,(diagnostics/dist.get_world_size()).cpu().tolist()))\n    audit['loss_counts']=dict(zip(('samples','target_tokens'),loss_counts.cpu().tolist()))\n    return float(total_loss/dist.get_world_size()),audit")
            else:
                text=text.replace(needle,insert+needle)
                text=text.replace('        return float(total_loss/dist.get_world_size()),audit,summary',
                    "        dist.all_reduce(diagnostics);dist.all_reduce(loss_counts)\n        audit['loss_metrics']=dict(zip(LOSS_METRIC_NAMES,(diagnostics/dist.get_world_size()).cpu().tolist()))\n        audit['loss_counts']=dict(zip(('samples','target_tokens'),loss_counts.cpu().tolist()))\n        return float(total_loss/dist.get_world_size()),audit,summary")
        elif p.name=='train.py':
            text=text.replace('"total_steps": g["total_steps"], "loss": loss, "lr_used": used_lr,',
                '"total_steps": g["total_steps"], "loss": loss, **gradients["loss_metrics"],\n                          "loss_samples":gradients["loss_counts"]["samples"],\n                          "loss_target_tokens":gradients["loss_counts"]["target_tokens"], "lr_used": used_lr,')
        elif p.name=='smoke.py':
            text=text.replace('longest full retained v4 sequence','longest full sealed S2 sequence')
            text=text.replace("results[phase]=dict(loss=loss,gradient_l2=grads['l2']", "results[phase]=dict(loss=loss,loss_metrics=grads['loss_metrics'],loss_counts=grads['loss_counts'],gradient_l2=grads['l2']")
        elif p.name=='preflight.py':
            text=text.replace("'audio_stat_decode_audit':'NOT_RUN'", "'audio_stat_decode_audit':'NOT_RUN','loss':'gen+0.1choice','choice_protocol':RECIPE['choice_protocol']")
        elif p.name=='staging.py':
            text=text.replace('samsone356m_nonloop_direct_s2_', 'samsone356m_choice01_baseline_') if key=='baseline' else text.replace('samsone356m_mesh_direct_s2_','samsone356m_choice01_mesh_')
        elif p.name=='run.sh':
            text=text.replace('/dev/shm/samsone356m_nonloop_direct_s2_', '/dev/shm/samsone356m_choice01_baseline_') if key=='baseline' else text.replace('/dev/shm/samsone356m_mesh_direct_s2_', '/dev/shm/samsone356m_choice01_mesh_')
        write(target,text)
    for filename in ('options','loss'):
        write(dest/(filename+'.py'),(ROOT/'tests'/f'samsone356m_choice_ce01_{filename}_template.py').read_text(encoding='utf-8'))
    shell=rename((CODE/('run_'+old+'_3090.sh')).read_text(encoding='utf-8'))
    shell=shell.replace('if [[ $CHECK == 1 ]]; then',"if [[ $CHECK == 1 ]]; then\n  printf 'loss=gen+0.1choice\\nchoice_target=explicit_gold_letter_at_first_target_prev_logit\\nchoice_reduction=actual_sample_mean_per_micro_then_micro_and_active_rank_mean\\n'")
    shell=re.sub(r'-j "[^"]*\$RUN_TAG"',f'-j "s356-choice01-{key}-$RUN_TAG"',shell)
    write(CODE/('run_'+name+'_3090.sh'),shell)
    write(dest/'README.md',f'''# Samsone356M {key}: direct S2，gen + 0.1 choice CE

独立schema{v['schema']} / {v['stage']}，复制自 `{old}`。当前仅训练S2两轮，使用Stage1学习率。完整损失定义、同步和恢复说明见 `../samsone356m_choice_ce01/README.md`。

```bash
bash code/RSmol/run_{name}_3090.sh
```
''')
    print(json.dumps(dict(variant=key,package=name,schema=v['schema'],stage=v['stage'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--variant',choices=VARIANTS,required=True)
    build(p.parse_args().variant)
