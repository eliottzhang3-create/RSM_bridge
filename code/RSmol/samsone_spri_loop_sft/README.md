# Samsone134M SPRI-4 S2 直接答案 SFT：循环 5+20×2+5

这是复制隔离的独立训练路线，来源 schema 为 `431 -> 471`。本地 Windows 仅维护核心代码；用户经 GitHub 同步后，在远程 Linux 使用现有权重、数据和环境执行。不会自动提交 Git 或远程作业。

**唯一默认来源**

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_20261217_211754611349036/formal/checkpoints/model--step-23086.ckpt
```

只恢复完整模型值，校验源 route/schema/final23086/cursor[2,0]/FP32/来源配方、完整 tensor 和具名训练参数库存、冻结值与 embedding/head 绑定。来源历史代码/数据摘要保留溯源，不要求重新访问旧 Stage1 manifest 或 step11543。完整继承已训练的第二遍 Norm、Attention/MoE gate 和 step embedding；不重置 gate bias、复制第一遍 Norm 或清零 step embedding。新增参数为 0。 不恢复旧 Adam moments、scheduler 或 RNG；SFT 从局部 step0 新建优化器和连续两轮日程。新路线 full-resume 才恢复自身完整状态；拒绝另一模型、旧来源 checkpoint 或不同 SFT 配方。

**数据与监督**

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`，只接受封存格式 `samsone_s2_original_recording_paths_filtered_v2`。历史远程 PASS 为 272824 条：StrongAC/AudioMCQ strong-direct 246315、AVQA 26509；实际 N 以当前 seal 为准，不写死历史条数。

读取 `train.json` 和 `sample_key` 对应的 `audio_path_map.json`。AVQA 旧 chunk1/2 只作血缘，实际输入单份已验证原录音，不拼接 chunk。保留完整原题面、选项顺序和正确答案；不新增重排、抽样、排除、CoT 或留出划分。schema 校验答案必须与 `letter) gold option text` 相等，拒绝 CoT 目标或其他 manifest 格式。

原生小写/ASCII/空白清洗、34111 词表映射及空 system 保持：

```text
SEP + audio50 + SEP + normalized question/options + " answer: " + complete normalized direct answer + EOS0
```

监督**仅完整答案＋一次 EOS**。音频、SEP、题面、answer cue 和 padding 的 labels 为 -100；EOS/PAD 同为 0，按有效 mask 区分。每次 optimizer update 对全部 rank/GA 的有效答案＋EOS token 求全局均值 CE。没有中间出口损失、CoT、裸字母转换、LB 或 z 反传；`lambda_lb=lambda_z=0`，未加权 LB/z 仅 detached 记录。保留未选中专家和空 rank 的零依赖计算图，DDP 使用 `find_unused_parameters=False`。

CPU 只检查现有 seal/metadata/stat 并构建完整原生 token 索引；不读取音频内容或重做时长/解码审计。序列按原 LM 上下文准入，超限明确失败，不截断、不套旧 500 token 上限。训练按需 SoundFile -> 每声道16k -> mono -> 首30秒/右补480000 -> Whisper50；坏音频明确失败，不跳样本。

**训练配方**

- 8×3090 / 64CPU / 256GiB / 1node，原镜像与 `mellow_c8204d8`；2epochs，seed1234，GBS128=8×micro4×GA4。
- FP32，no AMP/TF32/Scaler/cache/activation checkpointing，dropout0；训练 Projector、全部原可训练 LM/Shared/Routed/Router及已训练循环适配器，全程冻结 audio encoder/pooler eval、SEP、绑定 embedding/head。
- AdamW betas(.9,.999)、eps1e-8、foreach/fused=False。主干/专家矩阵 WD.01，Norm/bias 与 Router WD0；循环 gate weight WD.01，其余适配器 Norm/bias/step embedding WD0。
- 所有组从1e-6起，ceil5%全局 linear warmup 后 cosine 至各峰值10%；Projector/LM峰1e-5、Routed Down/GateUp峰2e-5、Router峰1e-5、循环适配器峰2e-5。epoch2不重启，无专家冻结或局部预热。
- 每次 GA/DDP 归约后统一 global clip1；非有限值失败。每轮精确无放回 shuffle，无补齐或丢尾。
- N=272824 时每轮2132、总4264更新、warmup214、尾56；半轮保存1066/2132/3198/4264，四份均保留。实际步数由 N 推导。

沿用后台 shared-first 原字节 staging：去重路径、容量检查和32GiB余量、前后stat及目标字节数核验、复制完整后 optimizer 边界全rank统一切换、两轮共用一份。专属 tmpfs `/dev/shm/samsone_spri_loop_sft_<token>`，退出只按 owner/token 清理。本路线 cache/output/log/schema 与另一组独立。

先按最长真实序列执行 micro4/GA4 两个临时更新，覆盖 Adam moments 分配后精确还原模型/RNG，不消费正式步。日志包含 CE、有效目标token数、具名LR、clip前后梯度、每层专家分配/熵/logits范围；每100步和关键步记录 R/S 范数比、当前 update 按来源 CE、两遍分开统计/gate/路由重叠。辅助梯度比标为 `CE_ONLY_AUX_DISABLED`、精确0，不额外重放反向传播。

完整 checkpoint 保存所有模型值、具名 AdamW/moments、next LR、游标、各 rank RNG、来源/数据/代码/环境合同。仅同路线原 outer output root 最新未完成 checkpoint 可恢复，metrics 先备份再回退。最终覆盖、冻结、checkpoint 完整重读一致及 `TRAINING_PASS` 才算完成；`Submitted once` 仅表示提交。

**同步与提交**

在 Windows 仓库根审阅后手动同步两条路线：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_spri_sft_sync_files.txt
git commit -m "Add isolated loop and nonloop SPRI S2 direct-answer SFT"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_spri_loop_sft_3090.sh --check-args
bash code/RSmol/run_samsone_spri_loop_sft_3090.sh
```

常规命令先 CPU 准入，成功后仅提交一个八卡作业。`--preflight-only` 只检查不提交；首次不要传 `--resume-checkpoint`，默认已绑定上面的来源。

```bash
bash code/RSmol/run_samsone_spri_loop_sft_3090.sh --preflight-only
# 中断恢复只指向本 SFT 的最新未完成 checkpoint，outer root 自动从路径推导：
bash code/RSmol/run_samsone_spri_loop_sft_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1/formal_YOUR_RUN/formal/checkpoints/model--step-2132.ckpt
```

输出 `outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1/formal_<timestamp>/formal`，历史 N 下最终 `checkpoints/model--step-4264.ckpt`。日志 `code/RSmol/log/samsone_spri_loop_sft/<timestamp>.JOB.log`，CPU admission 同目录。

本地离线验证入口 `tests/validate_samsone_spri_sft.py`；用已有依赖运行，无安装联网。验证使用真实 tokenizer/小型 native30 LM、合成已封存 S2 和真实小 WAV，生产 checkpoint/完整数据/CUDA/NCCL/3090 显存与收敛留待远程运行，不能用 CPU PASS 代替生产验收。
