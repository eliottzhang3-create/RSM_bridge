# Samsone356M 纯循环 L14–28 两遍：发布权重直接 S2

本包是独立训练路线，复制已有direct-S2数据/准入/恢复设施，匹配schema457的共有训练配方。
L1–13 → 共享L14–28 → 同一组L14–28 → L29–32 → FinalNorm/head一次。32物理/47逻辑，第一遍第28层完整序列输出直接进入第二遍第14层。两遍共享同一Parameter，完整反传；token位置/RoPE/因果mask保持，边界不加norm、gate、残差重注入或辅助CE。
无routers、memory slots、LoRA或其他新增参数，保持hidden960/FF2560/15:5GQA/34111绑定词表。
本地Windows核心代码→用户GitHub同步→远程Linux资产与GPU；不修改原MeSH或原baseline路线。
两个新版本的映射、来源保护和统一同步清单见 `../samsone356m_direct_s2_ablation/README.md`。

## 来源和训练设置

唯一默认模型来源（完整发布模型，非基础SmolLM2、非项目Stage1最终权重）：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

SHA256固定 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，加载前后核bytes/SHA。
严格加载原Whisper/pooler/Projector/SEP/LM32/FinalNorm/绑定embedding-head，BF16转FP32；原库存、数值和参数对象保持。
跳过本项目Stage1，从新AdamW/scheduler/RNG/数据游标step0开始，无Stage1来源加载或旧optimizer恢复。

封存数据默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`。
全部原录音/直接答案/题选顺序/gold/selection和seal保持；原生lowercase/ASCII/prune/精确` answer: `不变。
SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50；序列SEP/audio50/SEP/prompt/完整答案/EOS0。
只监督完整答案与EOS，PAD/EOS用mask区分，动态右pad/context8192/max_tokens=None，禁止截断，不加500token限制。
CPU仅验证封存metadata/text，不再做全库音频stat/hash/decode/时长扫描；节点按封存stat复制raw，按需解码。

固定2epochs、seed1234、8GPU×micro4×GA4=GBS128；逐轮randperm(seed+epoch)，无放回、不补齐、不丢尾、不跨轮拼尾。
实际N来自seal，steps/epoch=ceil(N/128)、total=2×ceil(N/128)、warmup=ceil(total×5%)。
历史N272824时2132/轮、4264总步、214warmup，尾56（每rank7条，micro4+3，实际GA2），两轮545648曝光。

| 参数 | 首次更新 | warmup峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32/FinalNorm | 1e-6 | 5e-5 | 5e-6 |

原Stage1数值与调度公式，按S2实际总步重算5%linear warmup+cosine，跨两轮连续。
四具名AdamW组（Projector/LM各decay、no-decay），betas(.9,.999)/eps1e-8/foreach-fusedFalse；矩阵WD.01、Norm/biasWD0。
原rank-local micro有效目标token均值→实际micro和活跃rank平均，空rank零贡献；GA/DDP后globalclip1，非有限失败不跳步。
全FP32/dropout0/noAMP-noTF32-noScaler；冻结Whisper/pooler eval、SEP和绑定embedding/head，首步训练Projector/LM32/FinalNorm。

## 正式提交

用户审阅并通过GitHub同步后，远程RSLAM根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_loop_l14_28x2_stage2_from_released_3090.sh --check-args
bash code/RSmol/run_samsone356m_loop_l14_28x2_stage2_from_released_3090.sh
```

默认pdgpu-3090/8GPU/64CPU/256G/1node，原镜像、mellow_c8204d8/Transformers4.54.1。
`--check-args`标准库纯预览，`--preflight-only`仅CPU，准入成功才一次vc submit。首次不传resume，无需重新准备S2。
shared-first后台raw staging，独立`/dev/shm/samsone356m_loop_direct_s2_<token>`两轮共用；完整复制后optimizer边界全rank切换。
32GiB余量/owner-token清理/先回收producer和解码线程保持。正式作业内最长actualmicro4/GA4两临时更新，覆盖Adam moments后还原模型/RNG，正式仍从0开始。
OOM不自动改精度、batch或截断；生产CUDA/NCCL显存和稳定性需远程实际验证。

## 输出和恢复

route=`samsone356m_loop_l14_28x2_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1`，schema468，stage=`LOOP_STAGE2_FROM_RELEASED`。
默认outer=`outputs/RSmol/samsone356m_loop_l14_28x2_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1/formal_<timestamp>/`；实际训练在`formal/`，日志在`code/RSmol/log/samsone356m_loop_l14_28x2_stage2_from_released/`。
完整模型键与另一新路线相同，但route/schema/stage/recipe不同，完整恢复严格隔离，不能互换checkpoint。
checkpoint包括完整模型、四组具名Adam/moments/nextLR、游标、各rank Python/NumPy/CPU/CUDA RNG及发布/数据/源码/环境合同。
每1000及warmup/轮边界/末步保存，保留三关键点及最近2普通。历史N时最终为`formal/checkpoints/model--step-4264.ckpt`，实际以seal几何为准。
完整恢复仅本路线原outer最新未完成断点，自动推导原outer：

```bash
bash code/RSmol/run_samsone356m_loop_l14_28x2_stage2_from_released_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

两轮完整2N覆盖、动态总步/冻结保持、最终checkpoint重读逐值一致及training_report PASS/TRAINING_PASS才证明训练完成。
当前schema457评测入口锁定MeSH；本次交付训练实现，两个新schema后续需要独立评测适配。

## 本地验证

```powershell
python -B tests/validate_samsone356m_direct_s2_ablation.py --variant loop --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

实际状态见 `audit_reports/samsone356m_direct_s2_loop_validation.json`；未执行检查不登记PASS。
使用真实小宽32层LM/完整tokenizer/真实WAV/封存S2及本地两进程Gloo。小encoder/features、发布构造和conda/vc为明确夹具；不访问生产权重或提交GPU。

最终当前版本离线CPU/Gloo **18/18通过，0跳过**；测试期间源码稳定，447份旧来源保护通过。
