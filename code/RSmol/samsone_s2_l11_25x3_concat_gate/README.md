# Samsone AudioMCQ完整集合 + AVQA：L11～25共享三轮门控，2 epochs

2026-12-01更新：沿用入口 `code/RSmol/run_samsone_s2_l11_25x3_concat_gate_3090.sh`，默认数据切换到已发布的 `ac_full_avqa_merged_v1`，训练2 epochs；原模型、冻结策略、优化器及资源配置保持。本地Windows仅改核心代码，经GitHub同步到远程Linux；生产权重、音频和输出留在远程。

## 训练实现

L1～10 → [共享L11～25十五层 + 共享逐token逐通道拼接门控] × 3 → L26～30 → 原final norm/head。30个物理层，60次block，门控在第25/40/55次block后执行，包括第一轮及最后一轮。每轮融合当前完整块候选输出与该轮块输入，三轮共享Linear(1152,576)，W=0、b=-2，初始sigmoid(-2)=0.119202922。完整BPTT、不detach，不添加norm/轮次偏置/音频重注入。

完整strict加载 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt` 后逐值转FP32；循环路线加载完成后才安装共享gate。不重置原权重，保持34111词表及embedding/head绑定。

冻结Whisper/pooler且始终eval，冻结独立SEP、文本embedding及绑定head。训练完整projector、全部30层decoder和final norm、共享gate。projector dropout0.5、seed1234保持。

L11～25全部参数max4e-5/min2e-6，gate的weight/bias max8e-5/min4e-6，projector/其余15层/final norm max2e-5/min1e-6。共享Parameter仅进入optimizer一次，三组同步warmup/cosine。 AdamW betas(.9,.999)、eps1e-8、weight_decay.01，所有可训练参数含bias均衰减。前ceil(总更新×5%)从min线性warmup到max，其后cosine，最后实际更新用min；不在epoch边界重启LR。

参数、前向、梯度及AdamW moments均FP32，无AMP/TF32/GradScaler/梯度裁剪/KV cache/gradient checkpointing。2epochs，8GPU×micro4×GA4=GBS128；pdgpu-3090/64CPU/256G/1node，原镜像和mellow_c8204d8。确定性整库shuffle、保留尾批，不重复补齐或丢弃，按实际GA/活跃rank归约。

## 数据接入

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1`。使用共享 `samsone_ac_avqa_training_data.py` 适配已发布的混合格式；复用原合并manifest完整校验器，验证seal、所有产物摘要、provenance/duplicates、逐条map/TSV及音频stat。不重建manifest、不重新去重/筛选，不要求历史S1/S2输入目录仍可读，不做全库音频解码。

读取 `train.jsonl` / `audio_path_map.jsonl`，只使用封存的 `resolved_path`；S1完整直接回答与CoT回答、全部过滤S2 input/answer均保留。原native预处理、精确 ` answer: `、完整answer+EOS及34111词表映射保持。索引逐条对照 `text_audit` 的prompt/answer长度与token ID摘要，漂移直接拒绝；500-token总上限保持，超长拒绝、不截断。索引保留来源stage/view并按来源/stage/view选实际音频探针。

```text
[learned SEP][audio50][learned SEP][normalized prompt + " answer: "][complete answer][EOS]
```

直接调用原native AudioLM.forward，动态右padding/真实causal和padding mask，只有完整answer+EOS参与shifted CE，音频/SEP/题面/padding labels=-100，EOS/PAD0按位置区分。坏音频按sample_key/行号/实际路径全rank报错，不跳过、不替换。按需SoundFile FP32→各声道16k→native mono/首30秒或右补零480000→Whisper。

用户回传MERGED_MANIFEST_PASS：789456条、duplicates203892、audio_decode=NOT_CHECKED。对应每epoch6168次更新，两轮12336，warmup617，每轮尾80条；保存3084/6168/9252/12336，最终 `formal/checkpoints/model--step-12336.ckpt`。实际N始终取seal动态计算，不硬编码此行数。

保留shared-first后台原字节staging，全库按真实路径去重复制，tmpfs/cgroup须覆盖唯一音频字节+32GiB预留；全部复制完成后各rank在同一optimizer边界切换。跨节点bytes/mtime校验、同节点复制防替换及owner清理保持。新tmpfs前缀为 `/dev/shm/samsone_s2_ft_ac_full_avqa_l11_25x3_concat_gate_<token>`。

## 同步和正式提交

两条路线的sync_files.txt包含同一份合并交付清单，执行其中一个即可：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_l11_25x3_concat_gate/sync_files.txt
git diff --cached --stat
git commit -m "Train Samsone full and L11-25 gated models on merged AudioMCQ AVQA"
git push
```

远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_l11_25x3_concat_gate_3090.sh
```

每个入口内部先CPU完整预检，成功后单次vc提交8×3090，无单独smoke作业。参数预览和仅预检：

```bash
bash code/RSmol/run_samsone_s2_l11_25x3_concat_gate_3090.sh --check-args
bash code/RSmol/run_samsone_s2_l11_25x3_concat_gate_3090.sh --preflight-only
```

默认输出 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_l11_25x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal/`，索引cache在同route根下，日志/admission在 `code/RSmol/log/samsone_s2_l11_25x3_concat_gate_ac_full_avqa/`。支持原data/checkpoint/text-model/whisper/output/index-cache/worker覆盖参数。

## 保存和恢复

首次从原发布Samsone初始化，不传resume；输出/索引/route均与旧S2训练隔离，旧S2数据、索引及checkpoint不兼容本次数据合同。保持原完整模型/optimizer/scheduler/RNG/游标/数据及源码身份保存与恢复，不更改checkpoint schema。

```bash
bash code/RSmol/run_samsone_s2_l11_25x3_concat_gate_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

只接受当前新数据路线同代码/配方/数据/资产/环境的最新完整未完成checkpoint，自动推导原outer root。fresh要求新空目录。只维护本次训练与恢复；旧评测器不在本次修改范围。

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_l11_25x3_concat_gate.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验收含真实sealed混合manifest、完整S1/S2/CoT原生token核验、旧格式/坏映射/分词漂移/超长拒绝、真实30层小Llama/projector/完整34111词表/loss/梯度及两进程CPU Gloo完整两轮与step1中断恢复逐值对照。循环路线另验60次block/3gate、独立eager/SDPA递推、48处循环和gate输出梯度以及三组LR。小audio encoder/features及Bash vc/conda接口为明确夹具；原stage1另验证真实音频前端。

实际结果见 `audit_reports/samsone_s2_l11_25x3_concat_gate_validation.json`。变更边界与原核心文件摘要见 `audit_reports/samsone_ac_full_avqa_training_changes.json`。CPU通过不代表远程生产checkpoint/CUDA/NCCL/3090显存、吞吐或收敛通过；不自动修改batch、精度或资源。

2026-12-01最终合并CPU验收74/74、0跳过：循环路线29项、单遍路线16项、原stage1 21项及新混合数据接入8项。单遍报告的45项为同次执行中单遍16+stage1 21+接入8的实际子集，未另行重复验收。两路线均在9条含S1/S2/CoT数据、8+1尾批和空rank条件下完成生产trainer两轮，step1中断恢复后最终模型与AdamW状态和连续训练逐值相同。首轮两处旧输出名/旧LR步数断言已修正，历史失败保留于报告。
