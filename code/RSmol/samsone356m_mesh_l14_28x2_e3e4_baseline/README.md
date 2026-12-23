# MeSH E3/E4 baseline：保留原生音频输入，移除新增声学分支

这是从当前 schema501 `samsone356m_mesh_l14_28x2_acoustic_loop2_lora4` 复制隔离的对照实验。
schema503 / stage `MESH_E3E4_BASELINE_DIRECT_S2` / experiment `MESH_E3E4_BASELINE`。
原声学包、入口和已有输出不修改。route 为：

```text
samsone356m_mesh_l14_28x2_e3e4_baseline_5slot_fp32_2epochs_gbs128_v1
```

保留五槽、六个已学习 router、32物理层/47逻辑层：L1–13 → 共享L14–28两遍 → L29–32 → 一次FinalNorm/head。
保留冻结Whisper及原生pool30/50-token Projector音频主路，原始mask和多音频段组合方式保持。
删除新增masked150 pooling、Query RMSNorm、Q/K/V/O检索、选项定位和第二遍入口delta。
第二遍直接接收MeSH原始X2，write_1/read_final也使用X2作为query。无LoRA、额外slot、gate或loss。
相对发布模型保留28,830个router参数；相对495来源新增参数为0，比501减少345,024个声学参数。

默认来源为已训练495的完整最终checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt
```

`source_contract_495.json`与501母本原字节一致。先FP32完整恢复原生模型，再安装MeSH并完整恢复已学习routers，严格检查全键、shape、dtype、有限值、绑定别名及逐tensor继承。
仅模型初始化；新Adam、scheduler、rank RNG和本次step0，不恢复来源训练状态，也不重置已学习router。

训练只读原始 `data/Mizar/s2_samsone_paths_filtered_v2`，即StrongAC＋AVQA；不使用ADQA升级版，不重建原manifest。
本次两个epoch严格沿用501的E3/E4排列及tokens/答案/EOS；历史E1/E2仅用于派生排列审计，不重复训练。
shuffle为 `randperm(seed+2)` 和 `randperm(seed+3)`，seed1234，无重采样、补齐、丢尾或跨轮拼尾。
索引自动在新route下建立；删除仅服务声学的option_ids/mask和有效音频长度接口，不改变文本编码、样本集合或loss mask。

| 共有参数 | 起始LR | 峰值LR | 末LR |
|---|---:|---:|---:|
| L14–28共享Core矩阵/Norm | 1e-6 | 2e-5 | 2e-6 |
| Projector、其他decoder层、FinalNorm | 1e-6 | 1e-5 | 1e-6 |
| 六个router | 1e-6 | 4e-5 | 4e-6 |

从首步开放以上全部参数。冻结Whisper/pooler并保持eval，冻结SEP及绑定embedding/head。
七个具名AdamW组：projector/core/other_lm各decay与no_decay，以及router；矩阵WD.01，Norm/bias/router WD0，betas(.9,.999)、eps1e-8、foreach/fused False。
两轮单次5%linear warmup＋cosine；FP32参数/激活/梯度/moments，无AMP/TF32/Scaler/KV缓存/activation checkpoint，dropout0，global clip1。
保留原microbatch有效答案＋EOS token均值CE，再按实际microbatch及活跃rank均值归约。
删掉声学参数后裁剪总范数会改变，因此不要求训练后共有参数轨迹与501相同。

默认8GPU × micro4 × GA4＝GBS128，单节点64CPU/256G、pdgpu-3090、原镜像/mellow_c8204d8/Transformers4.54.1。
N=272824时每轮2132步、本次总4264步、warmup214步、尾56题，共545648次样本曝光。
保存214/1000/2000/2132/3000/4000/4264；这些是本次新step，不是来源Adam续训。

计算节点先全部raw staging、stat/size验证及全rank同步，再构造模型、探针和正式训练。
私有目录 `/dev/shm/samsone356m_mesh_e3e4_baseline_<token>`，保留raw＋32GiB余量、tmpfs/cgroup检查、owner-token及先回收worker再清理；失败不回退共享音频训练。
CPU准入不遍历stat或解码全库音频。GPU节点最长E3/E4实际micro4/GA4做两次临时更新，分配Adam，真实执行独立CPU快照→校验→原子写盘→重载；finally恢复模型、optimizer、RNG和epoch，不消耗正式步数。
checkpoint完整保存七组moments、scheduler/cursor、各rank RNG及来源/数据/index/code/env合同；只允许本schema/route的最新完整未完成checkpoint恢复。

本地代码通过GitHub同步到远程Linux；生产权重、音频和GPU验证均在远程。远程在RSLAM仓库根目录执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_e3e4_baseline_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_e3e4_baseline_3090.sh
```

`--check-args`只预览；无参数命令先CPU准入，成功后仅提交一次8GPU任务。首次不传resume；默认来源和原S2路径已设置。
仅运行CPU准入、不提交GPU：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_e3e4_baseline_3090.sh --preflight-only
```

中断恢复时将以下路径换成该baseline自身最新完整checkpoint，入口自动推导原outer output root：

```bash
CKPT="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_e3e4_baseline_5slot_fp32_2epochs_gbs128_v1/formal_REPLACE_TIMESTAMP/formal/checkpoints/model--step-2000.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_e3e4_baseline_3090.sh --resume-checkpoint "$CKPT"
```

评测适配尚未加入既有evaluator；schema503不能冒充495或501加载。训练checkpoint保留完整模型，后续评测需显式注册baseline合同。
本地验证入口为 `tests/validate_samsone356m_mesh_e3e4_baseline.py`；证据见 `audit_reports/samsone356m_mesh_e3e4_baseline_validation.json`。
本地使用微型32层模型、真实tokenizer/WAV/封存S2及明确来源头部/Whisper夹具，不代表读取远程生产checkpoint、CUDA/NCCL、3090吞吐或收敛结果。
