# Samsone356M：L14～25四循环LoRA与三步过程监督

独立复制`code/RSmol/samsone_cot3_l11_25x4_lora/`后适配356M，原134M/356M训练和评测保持。流程仍为本地Windows维护核心代码、GitHub中转、远程Linux读取权重/音频并运行；不自动安装依赖、commit/push或提交GPU。

## 架构与监督

完整strict加载`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，逐tensor继承转FP32后安装循环。initialization.py与已验证356M构造器逐字节相同，随代码携带完整SmolLM2-360M配置和tokenizer，不需基础360M权重。保留32物理层、hidden960、MLP2560、15:5 GQA、原mask/RoPE与embedding/head绑定。

```text
L1～13 → [共享L14～25 + 本遍独立LoRA + 共享concat gate] × 4
每遍各有出口：共享L26～32 → 原final norm/head → 对应目标loss
```

| 出口 | 目标 | L26～32 | 路径block数 |
|---|---|---|---:|
| 第1遍 | question_analysis | 基础层＋共享步骤LoRA | 32 |
| 第2遍 | audio_description_1 | 基础层＋同一步骤LoRA | 44 |
| 第3遍 | audio_description_2 | 基础层＋同一步骤LoRA | 56 |
| 第4遍 | 完整答案 | 基础层，步骤LoRA关闭 | 68 |

辅助tail输出不输入下一遍；下一遍从上一遍门控融合结果继续。gate四遍共享，`g=sigmoid(Linear(cat(candidate,previous)))`，`hidden=g*candidate+(1-g)*previous`，Linear1920→960/W0/bias−2；第一遍也融合。完整BPTT不detach，共享基础权重/gate梯度自然求和，不额外除4。四套循环LoRA独立，七个q/k/v/o/gate/up/down投影，rank8/alpha16/scale2/dropout0、A Kaiming/B0；tail七层各一套LoRA，共用于前三出口，答案不调用。

每条数据只编码音频/投影一次，构建三条步骤和一条答案teacher-forcing流，联合forward/backward一次。每条原始记录每epoch只记一次，四分支不把GBS乘4。答案输入不拼接gold CoT，训练不在线自回归生成步骤。联合执行89次block模块调用、四次final norm；按单条序列计算为32+44+56+68=200层工作量。正式答案路径68次block、gate在第25/37/49/61次之后、tail及norm各一次，无跨forward隐藏状态。

`Lc=(Lc1+Lc2+Lc3)/3`，`loss=La+0.01*Lc`。各分支目标tokens分别取mean CE；head只计算被监督前驱位置，仍覆盖完整34111词表。所有基础可训练参数（含tail基础层/final norm）接受总loss；步骤tail LoRA仅Lc可达，第四遍循环LoRA仅La可达。零初始化使首步LoRA A任务梯度为0正常，第二步学习另验。

冻结Whisper/pooler且eval、SEP、embedding及绑定head；训练projector/全部32基础层/final norm/gate/LoRA。生产库存预计并由meta测试核对：循环LoRA6,512,640，步骤LoRA949,760，gate1,844,160，新增9,306,560；总可训练325,233,920。基础Parameter只一份，optimizer每个Parameter唯一入组。

## 固定配方与数据

8×pdgpu-3090、64CPU/256G/1node、原镜像与`mellow_c8204d8`/Transformers4.54.1。microbatch1×GA8×8=GBS64，2epochs/seed1234。参数/前向/梯度/AdamW moments全FP32，无AMP/TF32/GradScaler/梯度裁剪/cache/activation checkpointing；projector dropout0.5保持。

| 参数组 | max LR | min LR | 参数数 |
|---|---:|---:|---:|
| loop：L14～25基础参数 | 4e-5 | 2e-6 | 117,987,840 |
| gate：共享gate＋全部新增LoRA | 8e-5 | 4e-6 | 9,306,560 |
| other：其余可训练参数 | 2e-5 | 1e-6 | 197,939,520 |

AdamW betas(.9,.999)/eps1e-8/WD.01（含bias/norm）；三组独立min→max warmup、ceil5%更新数，随后cosine至最后实际更新min，不跨epoch重启。沿用microbatch目标token mean→实际GA mean→活跃rank mean，尾批不补样/丢弃，空rank以零贡献参与。

默认读取`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_full_4x4090_v1/run_001`的完成seal与OK manifest。`ac_full_avqa_merged_v1`只提供精确音频路径映射，不提供额外AVQA标签/样本。先封存provenance、再已核SHA的历史resolved_paths.tsv；仍无精确映射则写`dropped_unmapped.jsonl`并过滤。已映射音频损坏/冲突、步骤/答案schema损坏保持失败，不能靠过滤掩盖。原manifest/seal不改写，按保留行建立独立连续索引/汇总。

官方356M与现有生成步骤tokenizer定义相同；每行仍重算完整步骤规范化/34111映射核对。步骤用原保存1～60 native IDs，不加EOS；答案完整规范化＋一次EOS0、不截60。原问题/原序选项/精确` answer: `/50audio/两SEP保持，任一流超过500明确失败。索引先严格核360M配置和完整BPE，不只核词表。

实际保留N由CPU准入计算：每轮ceil(N/64)、总2×ceil(N/64)、warmup ceil(总更新×.05)，每半轮保存、keep4。仅作为示例，N570701时8918步/轮、17836总、warmup892、尾13、保存4459/8918/13377/17836；实际过滤后可不同，不沿用旧S2的12789或134M的8912。

CPU只核metadata/seal/stat及tokens，不全库解码音频。保留SoundFile FP32/各声道16k→mono→首30秒或补480000→原Whisper前端。先共享原音频直读，后台去重原字节staging，全部完成后更新边界统一切本作业tmpfs；tmpfs/cgroup需全量唯一音频＋32GiB余量，退出回收producer后按owner token清理。

## 同步与提交

本地仓库根PowerShell执行：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_cot3_l14_25x4_lora/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M four-loop CoT3 LoRA training with GBS64"
git push
```

远程Linux仓库根正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_cot3_l14_25x4_lora_3090.sh
```

入口激活既有环境，CPU完整模型/数据准入后单次vc提交八卡；不重复生成CoT。首次不传resume，自动新时间戳目录。可先预览或只CPU预检：

```bash
bash code/RSmol/run_samsone356m_cot3_l14_25x4_lora_3090.sh --check-args
bash code/RSmol/run_samsone356m_cot3_l14_25x4_lora_3090.sh --preflight-only
```

支持`--data-dir`（生成run目录）、`--audio-reference-dir`、`--checkpoint`、`--text-model-dir`、`--whisper-dir`、`--output-dir`、`--index-cache-root`和worker覆盖。默认output/index根`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_audiomcq_cot3_l14_25x4_lora8_gate_fp32_2epochs_gbs64_lambda0p01_v1/`，训练在`formal_<timestamp>/formal/`；log/admission独立在`code/RSmol/log/samsone356m_cot3_l14_25x4_lora/`。

## 完整恢复与验收

schema4完整模型/四套循环LoRA/步骤LoRA/gate、三组具名AdamW/moments、scheduler、epoch/update游标、各rank RNG及代码/数据/资产/初始化/环境合同同时保存。仅本路线同合同、原outer root最新完整未完成checkpoint可恢复；旧134M/三循环/LoopedQwen/错λ或GBS拒绝。

```bash
bash code/RSmol/run_samsone356m_cot3_l14_25x4_lora_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

恢复自动定位原outer root，metrics保留备份再回退；冻结值/别名及完整状态严格校验，不重置LoRA/optimizer/LR/RNG。完成须两轮精确覆盖、最终[2,0]、checkpoint重读逐值一致和复制完成通过，最终`training_report.json` PASS及日志TRAINING_PASS才是完成。READY_FOR_GPU/SUBMITTED仅表示准入/入队。

2026-12-06完整本地CPU **41/41通过、0跳过**，约268秒（新路线及356M补充验收＋原134M18项回归）。实际执行范围、版本和失败历史见验收报告；生产CUDA/3090未运行。

本地验收入口`tests/validate_samsone356m_cot3_l14_25x4_lora.py`；结果及历史在`audit_reports/samsone356m_cot3_l14_25x4_lora_validation.json`，交付范围/原文件摘要见对应delivery报告与parent_sources。数值验收使用真实小native32 LM/原projector与loss、完整官方tokenizer、真实WAV前端和CPU Gloo生产trainer；小encoder/features、合成数据及vc/conda是明确夹具。960维15:5 GQA反向和生产meta库存单测，独立展开验证四出口与共享基础/gate/LoRA梯度和。

本地不持有生产权重/全量音频，CPU结果不代表CUDA/NCCL/3090实际显存、吞吐和收敛。四流及可微有效权重会增加显存开销，保持批准的FP32/micro1，实际以远程作业为准。后续生成需匹配68逻辑KV槽，旧134M75槽或三循环56槽evaluator不能直接加载。
