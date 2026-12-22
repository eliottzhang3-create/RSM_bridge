"""Copy and isolate T1, T2, T3, T4 sequentially, after prior full validation."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
DELIVERY=CODE/'samsone356m_epoch2_permute_seed_ablation'
VARIANTS={
 't1':dict(package='samsone356m_t1_nonloop_epoch2_permute',parent='samsone356m_nonloop_stage2_from_released',schema=491,seed=1234,permute=True,mesh=False),
 't2':dict(package='samsone356m_t2_mesh_l14_24_epoch2_permute',parent='samsone356m_mesh_l14_24x2_stage2_from_released',schema=492,seed=1234,permute=True,mesh=True),
 't3':dict(package='samsone356m_t3_mesh_l14_24_seed2026',parent='samsone356m_mesh_l14_24x2_stage2_from_released',schema=493,seed=2026,permute=False,mesh=True),
 't4':dict(package='samsone356m_t4_nonloop_seed2026',parent='samsone356m_nonloop_stage2_from_released',schema=494,seed=2026,permute=False,mesh=False)}


def replace(text, old, new):
    if old not in text:raise ValueError('template mismatch: '+old[:100])
    return text.replace(old,new)


def snapshot():
    DELIVERY.mkdir(exist_ok=True)
    if (DELIVERY/'parent_sources.json').exists():return
    paths=set()
    for source in ('samsone356m_direct_s2_ablation','samsone356m_mesh_core_range_ablation'):
        value=json.loads((CODE/source/'parent_sources.json').read_text(encoding='utf-8'))
        paths.update(ROOT/p for p in value['files'])
    for name in {v['parent'] for v in VARIANTS.values()}:
        paths.update(p for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.add(CODE/('run_'+name+'_3090.sh'))
    # Snapshot only observed files. Existing unrelated work is never rewritten.
    files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(paths)}
    (DELIVERY/'parent_sources.json').write_text(json.dumps(dict(description='Parent baseline467 and MeSH483 plus existing shared dependencies; normalized LF',files=files),indent=2)+'\n',encoding='utf-8',newline='\n')
    raw=(ROOT/'RM.md').read_bytes()
    (DELIVERY/'rm_before.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')


def permutation_data(text):
    text=replace(text,'from .contract import PACKAGE, code_identity, load_sealed, seal_json',
        'from .contract import PACKAGE, code_identity, load_sealed, seal_json\nfrom .epoch_views import POLICY, permute_record, select_view')
    text=replace(text,'set(seal["files"]) != {"records.jsonl", "offsets.u64"}',
        'set(seal["files"]) != {"records.jsonl", "offsets.u64", "permutation_plan.jsonl"}')
    text=replace(text,'    for name, entry in seal["files"].items():',
        '    if seal["binding"].get("text_view_policy") != POLICY or seal.get("text_view_policy") != POLICY:\n'
        '        raise ValueError("wrong epoch text policy")\n'
        '    for name, entry in seal["files"].items():')
    text=replace(text,'"code": code_identity()}', '"code": code_identity(), "text_view_policy": POLICY}')
    text=replace(text,'        longest_row=0',
        '        longest_row=0; longest_epoch=0\n'
        '        view_max=[0,0]; view_longest=[0,0]\n'
        '        permutation_counts={}; original_gold=[0]*4; new_gold=[0]*4; changed=0')
    text=replace(text,'(stage / "offsets.u64").open("wb") as offsets:',
        '(stage / "offsets.u64").open("wb") as offsets, (stage / "permutation_plan.jsonl").open("wb") as plans:')
    text=replace(text,'                item = encode_record(row, text)',
        '                item = encode_record(row, text)\n'
        '                derived, plan = permute_record(row, data["seal_sha256"])\n'
        '                item["epoch2"] = encode_record(derived, text)\n'
        '                plan["row_index"]=count\n'
        '                plans.write((canonical(plan)+"\\n").encode("utf-8"))\n'
        '                order="".join(map(str,plan["new_to_old"]))\n'
        '                permutation_counts[order]=permutation_counts.get(order,0)+1\n'
        '                original_gold[plan["original_gold"]]+=1;new_gold[plan["new_gold"]]+=1\n'
        '                changed+=plan["new_to_old"]!=[0,1,2,3]')
    text=replace(text,"                if 52+len(item['post'])>maximum:\n                    maximum,longest_row=52+len(item['post']),count",
        '                for epoch,view in enumerate((item,item["epoch2"])):\n'
        '                    length=52+len(view["post"])\n'
        '                    if length>view_max[epoch]:view_max[epoch]=length;view_longest[epoch]=count\n'
        '                    if length>maximum:maximum,longest_row,longest_epoch=length,count,epoch')
    text=replace(text,'            sync(records)\n            sync(offsets)','            sync(records)\n            sync(offsets)\n            sync(plans)')
    text=replace(text,'"max_sequence_tokens": maximum, "longest_row":longest_row,',
        '"max_sequence_tokens": maximum, "longest_row":longest_row, "longest_epoch":longest_epoch,\n'
        '            "text_view_policy":POLICY,"epoch_max_sequence_tokens":view_max,"epoch_longest_rows":view_longest,\n'
        '            "permutation_audit":dict(changed_rows=changed,identity_rows=count-changed,permutation_counts=permutation_counts,\n'
        '                original_gold_counts=original_gold,epoch2_gold_counts=new_gold),')
    text=replace(text,'for name in ("records.jsonl", "offsets.u64")',
        'for name in ("records.jsonl", "offsets.u64", "permutation_plan.jsonl")')
    text=replace(text,'        self.stage_root, self.local = Path(stage_root) if stage_root else None, False',
        '        self.stage_root, self.local = Path(stage_root) if stage_root else None, False\n'
        '        self.epoch=0\n\n'
        '    def set_epoch(self, epoch):\n'
        '        if type(epoch) is not int or epoch not in (0,1):raise ValueError("invalid training epoch")\n'
        '        self.epoch=epoch')
    return replace(text,'        item = self.records[index]','        item = select_view(self.records[index],self.epoch)')


def permutation_train(text):
    text=replace(text,'        for current_epoch in range(epoch, EPOCHS):',
        '        for current_epoch in range(epoch, EPOCHS):\n'
        '            dataset.set_epoch(current_epoch)\n'
        '            if rank==0:print(json.dumps({"event":"TEXT_EPOCH_VIEW","epoch":current_epoch+1,\n'
        '                "policy":RECIPE["text_view_policy"],"index_seal":records.seal["seal_sha256"]}),flush=True)')
    text=replace(text,'"total_steps": g["total_steps"], "loss": loss,',
        '"total_steps": g["total_steps"], "loss": loss,"text_epoch":current_epoch+1,')
    text=replace(text,'"precision": "float32", "contract_sha256": digest(contract)})',
        '"precision": "float32", "contract_sha256": digest(contract),\n'
        '                    "text_view_policy":RECIPE["text_view_policy"],"permutation_audit":records.seal["permutation_audit"]})')
    # Probe each source in each view; restore before training or resumed cursor.
    text=replace(text,'                    for source, index in records.seal["probe_rows"].items():',
        '                    for source, index in [(f"epoch{e+1}:"+s,i) for e in range(2) for s,i in records.seal["probe_rows"].items()]:\n'
        '                        dataset.set_epoch(int(source[5])-1)')
    text=replace(text,'                finally:\n                    model.train()',
        '                finally:\n                    dataset.set_epoch(0)\n                    model.train()')
    return text


def build(key):
    cfg=VARIANTS[key];name=cfg['package'];parent=CODE/cfg['parent'];target=CODE/name
    wrapper=CODE/('run_'+name+'_3090.sh')
    if target.exists() or wrapper.exists():raise ValueError('refusing existing destination')
    for previous in list(VARIANTS)[:list(VARIANTS).index(key)]:
        report=json.loads((ROOT/f'audit_reports/samsone356m_epoch2_{previous}_validation.json').read_text(encoding='utf-8'))['latest']
        if report['status']!='PASS_LOCAL_CPU' or report['skipped'] or report['selected_tests']:raise ValueError('previous full validation not passed')
        for path,value in report['source_raw_sha256'].items():
            if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=value:raise ValueError('previous validated sources changed: '+path)
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*'+str(cfg['schema'])+r'\b',p.read_text(encoding='utf-8'),re.M):raise ValueError('schema occupied: '+str(p))
    snapshot();target.mkdir()
    for p in parent.rglob('*'):
        rel=p.relative_to(parent)
        if not p.is_file() or '__pycache__' in rel.parts or p.name in ('README.md','PLAN.md','parent_sources.json','sync_files.txt'):continue
        out=target/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    def put(file,s):(target/file).write_text(s,encoding='utf-8',newline='\n')
    text=(target/'contract.py').read_text(encoding='utf-8').replace(cfg['parent'],name)
    text=re.sub(r'^SCHEMA = \d+',f"SCHEMA = {cfg['schema']}",text,flags=re.M)
    text=re.sub(r"^STAGE = '[^']+'",f"STAGE = '{key.upper()}_DIRECT_S2'",text,flags=re.M)
    text=replace(text,'EPOCHS, SEED = 8, 4, 4, 2, 1234',f"EPOCHS, SEED = 8, 4, 4, 2, {cfg['seed']}")
    if cfg['permute']:
        text=replace(text,'RECIPE = dict(', 'from .epoch_views import POLICY\n\nRECIPE = dict(text_view_policy=POLICY,experiment_id="'+key.upper()+'",')
    else:text=replace(text,'RECIPE = dict(','RECIPE = dict(text_view_policy={"epoch1":"original","epoch2":"original"},experiment_id="'+key.upper()+'",')
    put('contract.py',text)
    old_prefix='samsone356m_mesh_core_l14_24_s2_' if cfg['mesh'] else 'samsone356m_nonloop_direct_s2_'
    prefix='samsone356m_'+key+'_s2_'
    for file in ('staging.py','run.sh'):
        put(file,(target/file).read_text(encoding='utf-8').replace(cfg['parent'],name).replace(old_prefix,prefix))
    put('preflight.py',(target/'preflight.py').read_text(encoding='utf-8').replace('[356M-MeSH-l14_24-Direct-S2]',f'[{key.upper()}-MeSH-L14-24]').replace('[356M-Native-Direct-S2]',f'[{key.upper()}-Native32]'))
    if cfg['permute']:
        put('epoch_views.py',(ROOT/'tests/samsone356m_epoch2_view_template.py').read_text(encoding='utf-8'))
        put('data.py',permutation_data((target/'data.py').read_text(encoding='utf-8')))
        put('train.py',permutation_train((target/'train.py').read_text(encoding='utf-8')))
        text=(target/'smoke.py').read_text(encoding='utf-8')
        text=replace(text,'    try:\n        def load():','    original_epoch=dataset.epoch\n    try:\n        dataset.set_epoch(dataset.records.seal["longest_epoch"])\n        def load():')
        text=replace(text,'    finally:\n        model.load_state_dict','    finally:\n        dataset.set_epoch(original_epoch)\n        model.load_state_dict')
        text=text.replace('longest full sealed S2 sequence','longest across both epoch views').replace('longest full retained sealed S2 sequence','longest across both epoch views')
        put('smoke.py',text)
    text=(CODE/('run_'+cfg['parent']+'_3090.sh')).read_text(encoding='utf-8').replace(cfg['parent'],name)
    text=re.sub(r"  printf 'schema=.*?\\n'\n",'',text)
    order='original,uniform24' if cfg['permute'] else 'original,original'
    text=replace(text,'if [[ $CHECK == 1 ]]; then',f"if [[ $CHECK == 1 ]]; then\n  printf 'experiment={key.upper()} schema={cfg['schema']} seed={cfg['seed']} text_epochs={order}\\n'")
    text=text.replace('s356-l14_24-s2-',f's356-{key}-s2-').replace('s356-native-direct-s2-',f's356-{key}-s2-')
    wrapper.write_text(text,encoding='utf-8',newline='\n')
    arch='L14–24 MeSH（32物理/43逻辑，五槽六router）' if cfg['mesh'] else '原生32层Baseline（0槽0router）'
    put('README.md',f'''# {key.upper()}：{arch}

从 `{cfg['parent']}` 复制隔离。seed={cfg['seed']}，两轮选项策略={order}。
完整说明、GitHub同步清单和四任务对照见 `../samsone356m_epoch2_permute_seed_ablation/README.md`。
原封存S2 v2只读；发布356M完整strict初始化，不加载旧训练checkpoint。
两轮/FP32/GBS128/micro4/GA4/原native音频文本/完整答案EOS/context8192/no截断保持。
LR均起1e-6，峰Projector3e-5/LM5e-5/MeSH-router1e-4，末峰10%；本实验仅S2数据。
schema{cfg['schema']}/{key.upper()}_DIRECT_S2，独立route=`{name}{'_5slot' if cfg['mesh'] else ''}_fp32_2epochs_gbs128_s1lr_v1`。
output/log/index_cache/job/tmpfs独立；只本实验原outer最新未完成full checkpoint可恢复。
首次不传resume；正常CPU准入后一次pdgpu3090/8GPU64CPU256G提交。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_{name}_3090.sh --check-args
bash code/RSmol/run_{name}_3090.sh
```

恢复保持全部模型/Adam/schedule/RNG及数据视图身份，拒跨实验：

```bash
bash code/RSmol/run_{name}_3090.sh \\
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

本地CPU夹具验证不代表生产权重/全库音频/CUDA/NCCL或准确率已验证。
''')
    print(json.dumps(dict(created=name,**{k:v for k,v in cfg.items() if k!='package'})))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('variant',choices=VARIANTS)
    build(parser.parse_args().variant)
