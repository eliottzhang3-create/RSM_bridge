# Samsone AudioMCQ完整集合 + AVQA：L11～22共享三轮门控，2 epochs

2026-12-01更新：直接在原L11～22两次循环实现上修改并重命名为三次循环，当前入口 `code/RSmol/run_samsone_s2_l11_22x3_concat_gate_3090.sh`，默认数据切换到已发布的 `ac_full_avqa_merged_v1`，训练2 epochs。循环从两次增加到三次；冻结策略、优化器及资源配置保持。本地Windows仅改核心代码，经GitHub同步到远程Linux；生产权重、音频和输出留在远程。

## 训练实现

L1～10 → [共享L11～22十二层 + 共享逐token逐通道拼接门控] × 3 → L23～30 → 原final norm/head。30个物理层，54次block，门控在第22/34/46次block后执行，包括第一轮及最后一轮。每轮融合当前完整块候选输出与该轮块输入，三轮共享Linear(1152,576)，W=0、b=-2，初始sigmoid(-2)=0.119202922。完整BPTT、不detach，不添加norm/轮次偏置/音频重注入。

完整strict加载 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt` 后逐值转FP32；循环路线加载完成后才安装共享gate。不重置原权重，保持34111词表及embedding/head绑定。

冻结Whisper/pooler且始终eval，冻结独立SEP、文本embedding及绑定head。训练完整projector、全部30层decoder和final norm、共享gate。projector dropout0.5、seed1234保持。

L11～22全部参数max4e-5/min2e-6，gate的weight/bias max8e-5/min4e-6，projector/其余18层/final norm max2e-5/min1e-6。共享Parameter仅进入optimizer一次，三组同步warmup/cosine。 AdamW betas(.9,.999)、eps1e-8、weight_decay.01，所有可训练参数含bias均衰减。前ceil(总更新×5%)从min线性warmup到max，其后cosine，最后实际更新用min；不在epoch边界重启LR。

参数、前向、梯度及AdamW moments均FP32，无AMP/TF32/GradScaler/梯度裁剪/KV cache/gradient checkpointing。2epochs，8GPU×micro4×GA4=GBS128；pdgpu-3090/64CPU/256G/1node，原镜像和mellow_c8204d8。确定性整库shuffle、保留尾批，不重复补齐或丢弃，按实际GA/活跃rank归约。

## 数据接入

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1`。使用共享 `samsone_ac_avqa_training_data.py` 适配已发布的混合格式；复用原合并manifest完整校验器，验证seal、所有产物摘要、provenance/duplicates、逐条map/TSV及音频stat。不重建manifest、不重新去重/筛选，不要求历史S1/S2输入目录仍可读，不做全库音频解码。

读取 `train.jsonl` / `audio_path_map.jsonl`，只使用封存的 `resolved_path`；S1完整直接回答与CoT回答、全部过滤S2 input/answer均保留。原native预处理、精确 ` answer: `、完整answer+EOS及34111词表映射保持。索引逐条对照 `text_audit` 的prompt/answer长度与token ID摘要，漂移直接拒绝；500-token总上限保持，超长拒绝、不截断。索引保留来源stage/view并按来源/stage/view选实际音频探针。

```text
[learned SEP][audio50][learned SEP][normalized prompt + " answer: "][complete answer][EOS]
```

直接调用原native AudioLM.forward，动态右padding/真实causal和padding mask，只有完整answer+EOS参与shifted CE，音频/SEP/题面/padding labels=-100，EOS/PAD0按位置区分。坏音频按sample_key/行号/实际路径全rank报错，不跳过、不替换。按需SoundFile FP32→各声道16k→native mono/首30秒或右补零480000→Whisper。

用户回传MERGED_MANIFEST_PASS：789456条、duplicates203892、audio_decode=NOT_CHECKED。对应每epoch6168次更新，两轮12336，warmup617，每轮尾80条；保存3084/6168/9252/12336，最终 `formal/checkpoints/model--step-12336.ckpt`。实际N始终取seal动态计算，不硬编码此行数。

保留shared-first后台原字节staging，全库按真实路径去重复制，tmpfs/cgroup须覆盖唯一音频字节+32GiB预留；全部复制完成后各rank在同一optimizer边界切换。跨节点bytes/mtime校验、同节点复制防替换及owner清理保持。新tmpfs前缀为 `/dev/shm/samsone_s2_ft_ac_full_avqa_l11_22x3_concat_gate_<token>`。

## 同步和正式提交

`sync_files.txt`列出当前交付文件，`git_add_paths.txt`同时列出被重命名的旧路径，下面一条git add会暂存新增、修改及旧路径删除：

```powershell
git add --pathspec-from-file=code/RSmol/samsone_s2_l11_22x3_concat_gate/git_add_paths.txt
git diff --cached --stat
git commit -m "Change Samsone L11-22 to three gated passes on merged AudioMCQ AVQA"
git push
```

远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_l11_22x3_concat_gate_3090.sh
```

每个入口内部先CPU完整预检，成功后单次vc提交8×3090，无单独smoke作业。参数预览和仅预检：

```bash
bash code/RSmol/run_samsone_s2_l11_22x3_concat_gate_3090.sh --check-args
bash code/RSmol/run_samsone_s2_l11_22x3_concat_gate_3090.sh --preflight-only
```

默认输出 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_ac_full_avqa_l11_22x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal/`，索引cache在同route根下，日志/admission在 `code/RSmol/log/samsone_s2_l11_22x3_concat_gate_ac_full_avqa/`。支持原data/checkpoint/text-model/whisper/output/index-cache/worker覆盖参数。

## 保存和恢复

首次从原发布Samsone初始化，不传resume；输出/索引/route均与旧S2训练隔离，旧两次循环checkpoint和旧S2数据、索引不兼容本次合同。保持原完整模型/optimizer/scheduler/RNG/游标/数据及源码身份保存与恢复，不更改checkpoint schema。

```bash
bash code/RSmol/run_samsone_s2_l11_22x3_concat_gate_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

只接受当前新数据路线同代码/配方/数据/资产/环境的最新完整未完成checkpoint，自动推导原outer root。fresh要求新空目录。只维护本次训练与恢复；旧评测器不在本次修改范围。

## 本地验收

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_l11_22x3_concat_gate.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验收含真实sealed混合manifest、完整S1/S2/CoT原生token核验、旧格式/坏映射/分词漂移/超长拒绝、真实30层小Llama/projector/完整34111词表/loss/梯度及两进程CPU Gloo完整两轮与step1中断恢复逐值对照。循环路线另验54次block/3gate、独立eager/SDPA递推、39处循环和gate输出梯度以及三组LR。小audio encoder/features及Bash vc/conda接口为明确夹具；原stage1另验证真实音频前端。

实际结果见 `audit_reports/samsone_s2_l11_22x3_concat_gate_validation.json`。变更边界与原核心文件摘要见 `audit_reports/samsone_s2_l11_22x3_training_changes.json`。CPU通过不代表远程生产checkpoint/CUDA/NCCL/3090显存、吞吐或收敛通过；不自动修改batch、精度或资源。


原两次循环训练包、入口和四个测试文件已重命名为x3，原x2验证报告保留为历史记录。本次只交付当前三次循环训练及完整恢复；旧评测器不在本次修改范围。其余训练路线的生产实现和合并数据准备/共享adapter保持，只更新了L11～25跨路线测试的导入及两份同步清单中的旧路径引用和新依赖。

2026-12-01完整CPU验收75/75通过、0跳过：本路线29项、当前单遍训练16项、原stage1 21项、新混合数据8项、L11～25跨版本checkpoint隔离回归1项。真实54次block、12层各三次/其余各一次、第22/34/46次block后的gate、独立eager/SDPA递推、39处有限非零中间梯度及三组LR均通过。真实两进程CPU Gloo生产trainer执行9条含S1/S2/CoT数据的两轮和8+1尾批/空rank，step1中断恢复后模型与AdamW状态和连续训练逐值相同。

完整新checkpoint实际AdamW更新、落盘、weights_only重载并成功validate后，再改为旧两次循环/旧S2合同确认拒绝，避免仅依靠无效checkpoint得到假阳性。初轮一处测试按route/contract匹配错误文案，与实际identity mismatch不符；修正测试并增强正向恢复对照后，完整75项复验通过，失败历史保留在报告。

17份当前实现及测试Python3.10语法、两个Bash入口和README三段Bash命令已在完整validator中检查；最终静态交付检查见报告final_delivery_checks。sync_files.txt为176项当前文件，git_add_paths.txt另包含22项被重命名的旧路径，共198项。已真实git add --dry-run预演，不实际暂存/提交/推送。
