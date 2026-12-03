# Samsone356M S2 StrongAC直接答案＋AVQA正式训练

本地Windows维护代码，GitHub中转，生产checkpoint、数据、音频和训练输出在远程Linux。独立复制134M全量微调训练器，接回已封存S2；356M完整离线构造从现有已验证356M评测复制。原134M训练、356M评测与tracing保持原实现。

## 固定训练合同

- 初始化：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。完整strict继承Whisper、projector、学习SEP、LM；逐tensor验证后转FP32，不恢复发布checkpoint的训练状态。
- 32个原生独立decoder层，hidden960、MLP2560、15:5 GQA、原RoPE/epsilon及34111裁剪词表。随包交付官方SmolLM2-360M配置与完整tokenizer，无基础360M权重下载。`initialization.py`与现有356M评测构造器逐字节相同。
- 训练projector、全部32层decoder、final norm。冻结Whisper/pooler且始终eval、学习SEP、文本embedding和绑定head；不拆绑定、不重置已训练projector。原projector dropout0.5。
- 参数、前向、梯度和AdamW moments全FP32；无AMP/TF32/GradScaler/梯度裁剪/KV cache/gradient checkpointing。
- **8 GPU × microbatch2 × GA4 = GBS64，3 epochs，seed1234**。AdamW单组max LR `1e-5`、min LR `1e-6`、betas(.9,.999)、eps1e-8、WD.01（包括bias/norm）。ceil(总更新×5%)从min warmup到max，之后cosine，最后实际更新min，跨epoch不重启。
- 每轮完整确定性shuffle，尾批保留，无重复补齐或丢弃。沿参考原生HF有效答案token均值→实际microbatch次数均值→活跃rank均值；不是整批全局答案token统一归一化，也不因尾批大小改写该目标。
- 资源：pdgpu-3090/8GPU/64CPU/256G/单节点，原镜像、`mellow_c8204d8`。常规入口CPU完整预检成功后只提交一次vc；同作业内进行真实来源探针及首步全32层/projector/final norm任务梯度检查，不另提GPU smoke。

## S2数据和原生序列

默认只读复用`/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`，格式`samsone_s2_original_recording_paths_filtered_v2`。使用原S2 verifier，验证seal、全部产物摘要、train/selection/TSV/map覆盖、原序及音频stat。只用`train.json`原S2直接答案和`audio_path_map.json`封存的原录音路径；AVQA旧chunk路径仅溯源。完整AudioMCQ（含weak/CoT）的merged格式被拒绝，不重建manifest、补回排除行、去重或重新筛选。

索引用完整360M tokenizer执行原生lowercase/空白/ASCII/重复符号处理和34111映射。原问题/选项顺序及完整直接答案保持，精确` answer: `，一次答案EOS；不添加题面EOT。序列为`[SEP][audio50][SEP][prompt][complete answer][EOS]`，动态右padding，只有完整答案及EOS参与原生shifted CE，其他labels=-100，EOS/PAD0按位置区分。500总长度上限，超长/词表漂移明确失败，不截断。

准备阶段只读metadata/stat，不打开或解码全库音频。训练按需SoundFile FP32→各声道16k→mono→首30秒或右补零480000→Whisper。坏音频带sample_key/行/路径全rank失败，不跳题。保留shared-first后台去重原字节复制、tmpfs/cgroup容量（原字节＋32GiB余量）、完整后更新边界统一切换、跨挂载bytes/mtime验证及同节点防替换。退出先停止回收producer，再按精确root/token所有权清理。

历史用户回传N=272824，对应每轮4263更新，三轮12789，warmup640，每轮尾56条（每卡7条，2+2+2+1，实际GA4），三轮818472次样本暴露。每半轮后的完整更新保存：2132/4263/6395/8526/10658/12789，保留最新4份。**所有数值由实际seal动态计算**，不把历史回传N写成新筛选配额。

## 同步和正式提交

本地仓库根由用户审阅提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_full_finetune/sync_files.txt
git diff --cached --stat
git commit -m "Restore eight3090 GPUs with microbatch2 GA4 and GBS64"
git push
```

远程正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_full_finetune_3090.sh
```

不需要重新准备已封存S2。可选参数预览或只做CPU预检（无GPU提交）：

```bash
bash code/RSmol/run_samsone356m_s2_full_finetune_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_full_finetune_3090.sh --preflight-only
```

默认根目录`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/`，训练在`formal_<timestamp>/formal/`，index_cache独立。日志/admission位于`code/RSmol/log/samsone356m_s2_full_finetune/`。入口支持data/checkpoint/text-model/whisper/output/index-cache及worker路径覆盖；显式自定义360M配置不合格则失败，不退回135M。默认Whisper配置随共享stage1交付。

## 完整恢复和完成判定

完整checkpoint保存模型、具名AdamW库存/moments、scheduler、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG，以及代码/数据/index/初始化/配置/环境合同。仅本新路线、同合同、原outer root的最新完整未完成checkpoint可恢复；四卡版本、旧134M、merged、不同GBS/LR/轮数不可full-resume。fresh要求新的空输出目录。

```bash
bash code/RSmol/run_samsone356m_s2_full_finetune_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

自动推导原outer root；完整恢复不会重置模型、optimizer、LR或RNG。checkpoint之后的metrics先备份再回退，坏完整行拒绝。最终要求3轮精确覆盖、游标[3,0]、最终完整checkpoint重读逐值一致、冻结值保持及后台复制成功，再写training_report.json PASS/打印TRAINING_PASS。SUBMITTED/CPU_READY不代表训练完成。

## 本地验收范围

本次八卡恢复增量验收 **5/5通过，0跳过**（约92秒）。双进程GA4轮内/轮边界恢复检查通过，本次最终模型及AdamW moments与连续训练逐值相同；不代表本地执行了八卡CUDA训练。

2026-12-03已恢复原八卡生产实现。运行代码（含共享依赖及配置分词资产）的完整LF源码身份与2026-12-02已通过59/59、0skip版本相同，SHA为`77d6c9a6b659226afd7570bb48f6a2802de234e2145e37f94f4b2c69262d5ec7`。原四卡增量报告作为历史保留；当前不使用四卡配置。

此次增量验证八卡分片/GA4/GBS64与LR端点、拒绝四卡geometry/WORLD_SIZE、真实Bash单次vc/CPU失败零提交/torchrun8/退出清理；两个真实CPU Gloo进程以micro2/GA4（测试GBS16）执行17条合成封存S2三轮、空rank尾批、轮内和轮边界恢复。每rank在恢复时逐值核对模型/AdamW，以及Python/NumPy/CPU RNG精确相同；继续训练与连续路径按FP32 rtol=1e-5/atol=1e-8比较。DDP重建归约bucket可能改变浮点加法顺序，恢复后继续训练不承诺bitwise。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_s2_full_finetune.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --resource-update
```

去掉`--resource-update`可执行完整套件。原全套含真实小32层FP32原生LM/projector/loss/全部训练角色梯度、完整官方tokenizer、生产32×960 meta库存及960维15:5短模型真实反向；真实S2封存映射/stat-only索引、旧merged/错误配置/BPE/超长拒绝。小音频encoder/features、合成数据和vc/conda/CUDA接口是明确夹具；原stage1另测真实SoundFile/重采样/Whisper前端。

验收报告`audit_reports/samsone356m_s2_full_finetune_validation.json`保留原59项、四卡历史及八卡复验；恢复范围/母本/旧RM保持核验见`audit_reports/samsone356m_s2_full_finetune_8gpu_restore.json`。本地CPU测试不证明生产checkpoint/CUDA/NCCL/3090反向显存、吞吐或收敛通过；生产结果仍以远程CPU预检、作业日志和training_report为准。未自动暂存、commit/push、安装依赖或提交GPU。
