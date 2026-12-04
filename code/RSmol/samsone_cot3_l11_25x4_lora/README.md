# AudioMCQ 三步过程监督，Samsone134M 四次循环

从 `samsone_s2_l11_25x3_concat_gate` 复制隔离；原实现与入口不改。使用本地 Windows 修改代码、GitHub 同步、远程 Linux 读取权重/音频并训练的流程。`parent_sources.json` 保存母本 18 份文件的 LF SHA256。

## 已固定的训练合同

物理层仍是原生 Llama 30 层。L1–10 一次；共享 L11–25 四次，每次使用独立 LoRA；L26–30 解码四个出口。每次循环之后都使用原共享门控：`sigmoid(Linear(cat(candidate,previous)))`，再按 `g*candidate+(1-g)*previous` 聚合，W=0、bias=-2，完整 BPTT。

| 出口 | 循环轮数 | L26–30 | 监督 |
|---|---:|---|---|
| 1 | 1 | 基础层 + 共享步骤 LoRA | question_analysis → Lc1 |
| 2 | 2 | 同一基础层 + 同一步骤 LoRA | audio_description_1 → Lc2 |
| 3 | 3 | 同一基础层 + 同一步骤 LoRA | audio_description_2 → Lc3 |
| 4 | 4 | 基础层，关闭步骤 LoRA | 完整答案 → La |

辅助出口的 tail 输出不送入下一次循环。四个分支各调用一次共享 final norm；答案路径共 75 次 block，三个步骤路径分别 30/45/60 次。联合执行按分支退出压缩 batch，共 90 次 block 模块调用，按单条序列计算的总工作量为 210 层。

`Lc=(Lc1+Lc2+Lc3)/3`，总 loss 为 `La+0.1*Lc`。每个分支只在目标位置计算 shifted CE，并按该 microbatch 的目标 token 数取均值。所有可训练基础参数，包括后五层基础权重与 final norm，接受总 loss。步骤 LoRA 仅存在于 Lc 图，最终回答时不使用；第四轮循环 LoRA 只由 La 可达。固定原 Whisper/pooler、SEP、embedding/tied head；projector、原 decoder、共享门控和新增 LoRA 训练。

四套循环 LoRA 与一套步骤 tail LoRA 都覆盖 q/k/v/o、gate/up/down，rank=8、alpha=16、scale=2、dropout=0，A Kaiming/B=0。循环 LoRA 4,884,480 参数，步骤 LoRA 407,040，共 5,291,520；共享门控 664,128。使用原 Linear 的基础权重加可微 LoRA 增量，不更换原基础 Parameter。

**每条数据每 epoch 只抽取一次。** 一次音频编码/投影后，内部构建三条步骤 teacher-forcing 流和一条答案 teacher-forcing 流；共享音频、问题和原序选项，但目标不同。一次联合 forward/backward、一次梯度累积记账；不把一条数据算成四条。各步骤使用自身目标前缀，答案输入不拼入 gold CoT。训练没有在线自回归生成步骤。

步骤标签直接使用生成 manifest 中的 Samsone native `token_ids`，每步 1–60 tokens，**不加 EOS**。索引时用相同原生 tokenizer/34111 映射重算核对，拒绝变更或嵌入 EOS。答案使用 `answer` 完整原生归一化文本，再加一次 EOS0，不截成 60 tokens。题面为原问题与 a)–d) 原序选项，保持 native ` answer: ` cue、50 音频 token、两 SEP；任一完整流超过 500 tokens 直接失败。

## 数据与环境

默认生成目录：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_full_4x4090_v1/run_001`。读取 `manifest.seal.json` 和 `manifest.jsonl`，允许完成状态 `COMPLETED_WITH_FAILURES`；只消费 OK manifest，不读失败行作训练。按用户回传 N=570701，失败 361 行不纳入训练。

`--audio-reference-dir` 默认为 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1`。此封存目录只提供 `(source_dataset, 原始 audio_path) → resolved_path` 精确音频映射，**不提供标签或额外训练样本**。完整核对其 seal/stat；同 key 多个不同路径、映射缺失或音频变化都失败，不按 basename 猜测。缓存索引包含原始 sample_key、四组 tokens、原音频路径及 stat。

映射读取封存 `provenance.jsonl` 的 candidate，包括对 S2 去重后的 S1 行；这些原始路径未必仍在旧 `train.jsonl` 中。

保留母本音频前端和后台原字节 staging：先读共享原音频，全部复制完成后统一转本作业 `/dev/shm`；结束核验复制结果并按 owner token 清理。tmpfs/cgroup 必须容纳全部唯一音频及 32GiB 余量，不足会报错。音频解码失败含 sample_key/row/path，不跳过样本。CPU 预检是 stat-only，不全库解码。

使用 **mellow_c8204d8 / Transformers 4.54.1**，保持既有镜像与原生 Samsone 依赖。不要用之前 Qwen3.5 生成环境。从官方 `samsone_134m_model_bf16.ckpt` 严格加载，然后转 FP32；不恢复旧三循环训练的 optimizer。FP32、无 AMP/TF32/GradScaler/梯度裁剪/cache/gradient checkpointing。

资源 **pdgpu-3090，8 卡、64 CPU、256G、单节点**。microbatch=1、GA=16，GBS=128，共 2 epochs。四分支增加激活与解码开销，实际 3090 显存和吞吐需远程作业确认。

| 参数组 | 最大 LR | 最小 LR |
|---|---:|---:|
| 共享 L11–25 基础参数 | 4e-5 | 2e-6 |
| 共享门控 + 所有新增 LoRA | 8e-5 | 4e-6 |
| 其余可训练参数 | 2e-5 | 1e-6 |

保持原 AdamW：betas=(0.9,0.999)、eps=1e-8、weight_decay=0.01，5% ceil warmup 后 cosine。无放回、无补样、无丢尾；沿用母本 microbatch token mean → 实际 GA 次数 mean → 活跃 rank mean。完整更新为 128 条；尾部可能不满，空 rank 以零贡献参与 DDP。N=570701 时，每 epoch 4459 次更新，总 8918，warmup446，尾更新77条；保存点2230/4459/6689/8918，保留4份。

## 同步与提交

本地 PowerShell，从仓库根执行（只给命令，不自动 commit/push）：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_cot3_l11_25x4_lora/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone four-loop CoT process supervision"
git push
```

远程仓库根执行；默认路径与上述路径一致时可直接提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh
```

入口先激活原环境进行 CPU 校验、索引、完整权重加载；通过后仅提交一次 vc 作业。启动会打印 output/config/log。可先预览或只预检：

```bash
bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh --check-args
bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh --preflight-only
```

更换生成目录时传包含 manifest 与 seal 的目录，不传 jsonl 文件本身：

```bash
bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh \
  --data-dir /absolute/path/to/completed_generation_run \
  --audio-reference-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1
```

输出 namespace：`outputs/RSmol/samsone134m_audiomcq_cot3_l11_25x4_lora8_gate_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal/`。关注 `metrics.jsonl` 的 `losses.La/Lc1/Lc2/Lc3/Lc/total`、分组 LR 和 `effective_global_batch`；每25更新/最终更新打印 loss，checkpoint 写入时可能需要等待。完整完成以 `training_report.json` 的 `status=PASS`、`optimizer_steps=8918`（当前 N）及日志 `TRAINING_PASS` 为准。READY_FOR_GPU/SUBMITTED 不代表训练完成。

完整断点续训（替换路径，选最新的未完成 checkpoint）：

```bash
bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-4459.ckpt
```

入口从 checkpoint 推导原 outer root。保存/恢复完整模型、具名 AdamW 状态、scheduler、epoch/update 游标和每 rank RNG，校验代码/数据/tokenizer/环境/初始权重。拒绝旧路线、错误 LoRA 清单、非最新或已完成 checkpoint；不进行仅权重恢复。新 schema4 含四套循环 LoRA 和步骤 LoRA，后续评测必须使用匹配的四循环答案路径，旧三循环 evaluator 不能直接加载。

## 本地验证

`tests/validate_samsone_cot3_l11_25x4_lora.py` 运行真实小型原生30层 Llama、官方完整 tokenizer、真实 WAV 前端、四出口损失/梯度与独立递推对照，以及两进程 CPU Gloo 生产训练/轮内和轮边界恢复。音频 encoder/features、合成数据与 shell vc/conda 是明确测试夹具；本地不持有生产权重或远程音频。已有本地 torchaudio ABI 适配只在测试进程生效，生产实现没有该适配。验收结果及历史保存在 `audit_reports/samsone_cot3_l11_25x4_lora_validation.json`，不将本地测试当作 CUDA/NCCL/3090 或收敛验证。

本次完整 CPU 验收 **15/15 通过、0 skip，约176秒**。包含真实576维9:3 GQA的 LoRA 前后向、eager/SDPA全参数梯度对照；两个真实 Gloo 进程执行联合训练，轮内/轮边界恢复后最终模型、AdamW moments 与连续训练逐值相同，Python/NumPy/CPU RNG 一致，合成9条数据两轮计18条。18份母本保持、16份Python3.10语法、2个Bash入口和README命令语法、117项同步路径检查通过。早期映射检查失败及修复后的完整复验历史均保留。
