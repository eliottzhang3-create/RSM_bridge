"""Create one isolated range at a time; no model/data/job execution."""
from pathlib import Path
import argparse
import json
import shutil
import re

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT=CODE/'samsone356m_mesh_l14_28x2_stage2_from_released'
RANGES={'l10_24':(10,24,481),'l10_28':(10,28,482),'l14_24':(14,24,483)}


def build(key):
    start,end,schema=RANGES[key]
    name=f'samsone356m_mesh_{key}x2_stage2_from_released'
    package=CODE/name
    wrapper=CODE/('run_'+name+'_3090.sh')
    if package.exists() or wrapper.exists():raise ValueError('refusing to overwrite an existing range')
    for existing in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*'+str(schema)+r'\b',existing.read_text(encoding='utf-8'),re.M):
            raise ValueError('schema already occupied: '+str(existing))
    # Sequential delivery: the preceding range must have passed its full suite.
    prior=list(RANGES)[:list(RANGES).index(key)]
    for previous in prior:
        evidence=ROOT/f'audit_reports/samsone356m_mesh_core_range_{previous}_validation.json'
        report=json.loads(evidence.read_text(encoding='utf-8'))['latest']
        if report['status']!='PASS_LOCAL_CPU' or report['selected_tests'] or report['skipped']:
            raise ValueError('finish the preceding complete validation before copying '+key)
    package.mkdir()
    for source in PARENT.rglob('*'):
        rel=source.relative_to(PARENT)
        if '__pycache__' in rel.parts or source.name in ('README.md','PLAN.md','parent_sources.json','sync_files.txt'):continue
        if source.is_file():
            destination=package/rel;destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,destination)
    def put(file,text):(package/file).write_text(text,encoding='utf-8',newline='\n')
    logical=32+end-start+1
    s=(package/'contract.py').read_text(encoding='utf-8').replace(PARENT.name,name)
    s=s.replace('SCHEMA = 457',f'SCHEMA = {schema}')
    s=s.replace("STAGE = 'MESH_STAGE2_FROM_RELEASED'",f"STAGE = 'MESH_{key.upper()}_DIRECT_S2'")
    s=s.replace('TRACE = tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32))',
        f'CORE_START, CORE_STOP = {start-1}, {end}  # zero-based half-open physical layer range\n'
        f'LOGICAL_LAYERS = {logical}\n'
        'TRACE = tuple(range(CORE_START))+tuple(range(CORE_START,CORE_STOP))*2+tuple(range(CORE_STOP,32))')
    s=s.replace('logical_layers=47,layer_trace=list(TRACE)','logical_layers=LOGICAL_LAYERS,layer_trace=list(TRACE)')
    s=s.replace('core_indices=list(range(13,28)),loops=2',
        f'core_indices=list(range(CORE_START,CORE_STOP)),core_start_layer={start},core_end_layer={end},loops=2')
    put('contract.py',s)
    s=(package/'recurrent.py').read_text(encoding='utf-8').replace('TRACE,ROUTER_INIT_BIAS','TRACE,ROUTER_INIT_BIAS,CORE_START,CORE_STOP')
    s=s.replace('for i in range(13):','for i in range(CORE_START):')
    s=s.replace('for i in range(13,28):','for i in range(CORE_START,CORE_STOP):')
    s=s.replace('for i in range(28,32):','for i in range(CORE_STOP,32):')
    s=s.replace('MeSH47 trajectory mismatch',f'MeSH {key} trajectory mismatch')
    put('recurrent.py',s)
    s=(package/'model.py').read_text(encoding='utf-8').replace('TRACE, ROUTER_INIT_BIAS','TRACE, ROUTER_INIT_BIAS, LOGICAL_LAYERS')
    s=s.replace('mesh_logical_layers=47','mesh_logical_layers=LOGICAL_LAYERS')
    s=s.replace('MeSH47 trajectory differs',f'MeSH {key} trajectory differs')
    put('model.py',s)
    s=(package/'preflight.py').read_text(encoding='utf-8').replace('[356M-MeSH-Direct-S2]',f'[356M-MeSH-{key}-Direct-S2]')
    put('preflight.py',s)
    prefix=f'samsone356m_mesh_core_{key}_s2_'
    put('staging.py',(package/'staging.py').read_text(encoding='utf-8').replace('samsone356m_mesh_direct_s2_',prefix))
    put('run.sh',(package/'run.sh').read_text(encoding='utf-8').replace(PARENT.name,name).replace('samsone356m_mesh_direct_s2_',prefix))
    put('smoke.py',(package/'smoke.py').read_text(encoding='utf-8').replace('longest full retained v4 sequence','longest full sealed S2 sequence'))
    s=(CODE/('run_'+PARENT.name+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT.name,name)
    s=s.replace('L14-28x2 physical32 logical47',f'L{start}-{end}x2 physical32 logical{logical}')
    s=s.replace('s356-mesh-direct-s2-',f's356-{key}-s2-')
    s=s.replace('if [[ $CHECK == 1 ]]; then',f"if [[ $CHECK == 1 ]]; then\n  printf 'schema={schema} stage=MESH_{key.upper()}_DIRECT_S2 core=L{start}-{end} loops2\\n'")
    wrapper.write_text(s,encoding='utf-8',newline='\n')
    readme=f'''# Samsone356M 五槽MeSH L{start}–{end}两循环：发布权重直接S2

复制隔离原schema457 direct-S2，仅改变Prelude/Core/Coda边界及对应轨迹/身份。
L1–{start-1} → 共享L{start}–{end}两遍 → L{end+1}–32 → 一次FinalNorm/head；32物理/{logical}逻辑。
五槽/六Linear960→5共28830参数保持。m0原多模态embeddings、其余四槽零，每forward重建、全槽加性可写。
原write_pre/read_pre→write_0/read_0→write_1/read_final顺序保持；pre query/value为Prelude输出，循环query为该轮输入、write value为该轮输出，最终read后进Coda。
六router weight全零，bias逐项同schema457原版：write_pre=[0,5,0,0,0]、read_pre=[0,4.8,-2.5,-2.5,-2.5]、write_0=[0,0,5,0,0]、read_0=[0,4.8,1.85,-2,-2]、write_1=[0,0,0,5,0]、read_final=[-.5,-.5,4,1.5,-.5]。
原read_final=softmax(W*x2+b)，六router统一LR；无U输出分支、额外Norm/LoRA/辅助CE。

## 初始化、数据与配方

唯一默认来源`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，
SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，加载前后bytes/SHA绑定。
strict继承完整Whisper/pooler/Projector/SEP/原LM32/FinalNorm/绑定embed-head，BF16转FP32后注册fresh原版routers。
不访问项目Stage1训练checkpoint/训练库，new AdamW/schedule/RNG/数据游标step0。

封存`data/Mizar/s2_samsone_paths_filtered_v2`全部原录音/完整直接答案/题选顺序/gold/seal保持。
同native SoundFileFP32逐声道16k→mono→首30秒/右补480000→Whisper50、lowercase/ASCII/prune/精确answer cue，SEP/audio50/SEP/prompt/答案EOS0。
仅答案EOS监督，PAD/EOS用mask区分；动态右pad/context8192/max_tokens=None/no500/禁止截断。
CPU只metadata/text准入，不重扫全库音频stat/hash/decode/时长。

2epochs/seed1234/8GPU×micro4×GA4=GBS128，逐轮randperm，无放回/补齐/丢尾/跨轮拼尾。
实际N动态ceil(N/128)/轮、总两倍、ceil5%warmup；历史N272824时2132/4264/214，尾56每rank7=micro4+3实际GA2，两轮545648曝光。
只使用S2数据，学习率沿参考457的Stage1数值，按S2 horizon重算：

| 参数 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32/FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| 六routers | 1e-6 | 1e-4 | 1e-5 |

原五具名AdamW组/betas(.9,.999)/eps1e-8/foreach-fusedFalse；矩阵WD.01、Norm/bias/routerWD0，5%linear warmup+cosine跨两轮连续。
原rank-local micro有效答案EOS token均值→实际micro/活跃rank均值，空rank零贡献，GA/DDP后globalclip1，非有限失败不跳步。
FP32参数/激活/梯度/moments，dropout0/noAMP-TF32-Scaler/noKV-noactivation checkpoint。冻结Whisper/pooler eval、SEP、绑定embed-head；Projector/全部32物理层/FinalNorm/routers首步训练。

## 提交与恢复

本地Windows核心代码→用户GitHub同步→远程Linux资产/GPU。三版总说明与同步清单见`../samsone356m_mesh_core_range_ablation/README.md`。
同步后远程RSLAM根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_{name}_3090.sh --check-args
bash code/RSmol/run_{name}_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/1node/原镜像/mellow_c8204d8/Transformers4.54.1。
check-args标准库纯预览，preflight-only仅CPU零GPU，正常准入后一次vc。首次不传resume，S2无需重做。
shared-first后台raw复制，私有`/dev/shm/{prefix}<token>`供两轮，完整后optimizer边界全rank切换；32GiB余量/owner-token/先回收线程再清理保持。
最长actualmicro4/GA4两临时更新覆盖Adam moments后精确还原模型/RNG，不消费正式步；不自动改batch/精度或截断。

schema{schema}/MESH_{key.upper()}_DIRECT_S2，route=`{name}_5slot_fp32_2epochs_gbs128_s1lr_v1`。
独立outer=`outputs/RSmol/<route>/formal_<timestamp>/`，训练在formal/；log/index_cache独立。历史N最终formal/checkpoints/model--step-4264.ckpt。
每1000及warmup/轮边界/末步保存，三关键+最近两普通保留。完整模型/已学router/五组具名Adam moments-nextLR/游标/各rank RNG和来源数据代码环境合同保存。
只本schema/route/stage/完整范围recipe、原outer最新未完成checkpoint可full-resume，范围间即使模型tensor键相同也拒绝混用：

```bash
bash code/RSmol/run_{name}_3090.sh \\
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

完成需两轮精确2N覆盖/动态total/冻结保持/完整checkpoint重读及training_report PASS/TRAINING_PASS。
现有评测入口未登记本新范围schema，本轮交付训练；显存吞吐/稳定性/收敛和正式分数需远程实际证据。

## 本地验证

```powershell
python -B tests/validate_samsone356m_mesh_core_range.py --variant {key} --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

状态见`audit_reports/samsone356m_mesh_core_range_{key}_validation.json`。真实tiny32 Transformer/完整tokenizer/真实WAV/封存S2和双Gloo；发布构造/tiny encoder-features/conda-vc明确为夹具。
本地验收不代表生产checkpoint/全库真实音频/CUDA/NCCL已通过，不自动Git暂存commitpush或提交GPU。
'''
    put('README.md',readme)
    print(json.dumps({'created':name,'schema':schema,'start':start,'end':end,'logical_layers':logical}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant',choices=RANGES)
    build(parser.parse_args().variant)
