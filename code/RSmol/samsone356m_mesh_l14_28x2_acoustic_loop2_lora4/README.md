# MeSH声学 E3/E4：原入口修订，无LoRA，两轮整体训练

按要求直接修改原入口和本包。`loop2_lora4`文件名保留历史名称，实际已无LoRA、无前两轮冻结阶段。
当前schema501 / stage `MESH_ACOUSTIC_E3E4_DIRECT_S2` / experiment `ACOUSTIC_E3E4_NO_LORA`。旧schema500四轮任务不能作为本版完整resume来源。

## 初始化与架构

默认完整已训练MeSH495来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt
```

完整继承LM32、Projector、FinalNorm、六routers及冻结参数。只初始化新增声学模块；新Adam/seed1234/step0再训两轮，不恢复来源optimizer/scheduler/RNG/游标。
保留来源完整recipe/code/FP32/冻结摘要/tied alias及逐值继承检查；配置构造目标先转FP32并载入原生参数，再安装MeSH和已学routers，避免no_init NaN与BF16舍入问题。

32物理47逻辑：L1–13 → 共享L14–28两遍 → L29–32 → 一次FinalNorm/head，R2M5/六routers。共享基础Core更新同时影响两遍。
声学仍为496全部选项标签及正文token RMSNorm Query：第一遍Core直接输出→Q；同一次冻结Whisper最后1500×384→原Pool30/native50/Projector及maskedPool10/150 K/V；4heads×32与O投影，仅向第二遍原X2的选项入口加delta。
write_1/read_final query保持未注入原X2；有效长度、部分bin均值、多段原序、样本隔离保持。声学345024参数、QKV Xavier/gamma1/O0，来源router28830，累计相对发布新增373854。LoRA模块、参数、调用和optimizer组已移除。

## 只训练旧E3/E4

| 本次epoch | 数据视图 | 样本顺序 |
| --- | --- | --- |
| 1 | 原四轮版本E3 | `randperm(seed+2)` |
| 2 | 原四轮版本E4 | `randperm(seed+3)` |

原domain `four_epochs_legacy2_unused_gold_v1`、seed1234、dataset seal/sample_key和排列算法保持。推导历史E1原序/E2原uniform24，再推导E3/E4；历史两轮不参加训练。
E3正确位置避开历史E1/E2，E4避开前三轮；原槽身份、gold逆映射和完整答案正文/EOS监督同步。只为E3/E4编码训练token，索引/longest/probes覆盖实际两视图，保留四轮排列历史审计。
原 `data/Mizar/s2_samsone_paths_filtered_v2` manifest/seal/音频只读，无需重建；新隔离CPU索引自动建立。无放回/补齐/丢尾/跨轮拼尾，排列不消费全局RNG，原normalization/BPE/answer cue/8192/no截断/GenerationCE保持。

## 学习率与训练

从首步训练Projector、全部32层LM、FinalNorm、六routers和声学。Whisper/pooler eval、SEP、绑定embedding/head永久冻结。

| 参数 | 起始 | 峰值 | 最终 |
| --- | --- | --- | --- |
| L14–28基础矩阵及层内Norm | 1e-6 | 2e-5 | 2e-6 |
| Projector、其他LM、FinalNorm | 1e-6 | 1e-5 | 1e-6 |
| 六routers | 1e-6 | 4e-5 | 4e-6 |
| 声学Q/K/V/O、Query RMSNorm | 1e-6 | **8e-5** | **8e-6** |

单个两轮周期5%线性warmup+cosine，各组最终LR为峰值10%。声学峰值按用户最终更正8e-5。
9个固定具名AdamW组；矩阵WD.01，Norm/bias/router0；betas(.9,.999)/eps1e-8/foreach-fusedFalse。所有训练参数Adam step从首更新一起累计，无阶段切换。
N272824/8GPU×micro4×GA4=GBS128：每轮2132、新总4264、warmup214、两轮545648曝光、每轮尾56。保存点214/1000/2000/2132/3000/4000/4264；geometry随准入N计算。
日志epoch1/2、text_epoch3/4；step0到4264属于本次新编号。FP32参数/激活/梯度/moments，noAMP/TF32/Scaler/KV/activation checkpoint，globalclip1。

## 保存修复、staging与提交

旧保存错误来自 `torch.equal(current.cpu(), live_cuda_state)`。新版移除phaseA，统一独立CPU快照（model/optimizer/RNG）校验、原子保存及重载验证。
开训最长E3/E4探针以实际micro4/GA4临时更新两次，分配全部Adam，并实际执行CPU快照→完整校验→写盘→重载逐值检查；结束完整还原model/optimizer/RNG/epoch，不消耗正式步数。临时快照独立目录清理，不触碰正式checkpoint。
计算节点raw staging全部完成并全rank同步后才构造模型、探针或训练；失败不回退共享音频训练。原raw去重/字节校验/32GiB余量/owner-token/线程回收/cleanup保持。

本地Git同步命令见[交付说明](../samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_delivery/README.md)。远程执行一次：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。首次不传resume，默认来源已设。`--check-args`标准库纯预览，`--preflight-only`完整CPU准入零GPU提交。
新输出route为 `samsone356m_mesh_l14_28x2_acoustic_e3e4_5slot_fp32_2epochs_gbs128_v2`，外层formal时间戳，原失败输出保持；新cache同route。

本版中断后使用本版最新完整未完成快照：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh \
  --resume-checkpoint /absolute/new_outer/formal/checkpoints/model--step-STEP.ckpt
```

恢复本次model/九组Adam/nextLR/游标/每rank RNG及完整source-data-code-env/E3E4身份，不重置声学或routers、不重抽排列。旧500及来源495均不是本版fullresume。新501评测需另行适配。

## 本地验收

```powershell
python -B tests/validate_samsone356m_acoustic_loop2_lora4.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_acoustic_loop2_lora4_delivery.py
```

验证精确旧E3/E4计划/token/标签/shuffle、4264步LR、首步全部训练、源逐tensor/零出口一致、BF16/no_init真实构造链、完整独立MeSH/声学方程与全梯度、CPU独立快照保存重载/探针全状态还原、双Gloo两轮及三个恢复点、真实WAV/随机WhisperTiny结构/native50-masked150、Bash零/一次mock提交及cleanup。
明确微型夹具和合成来源495完成头部不代表生产训练。未读真实远程checkpoint/全库音频，未执行生产CUDA/NCCL/3090显存吞吐或收敛验证；本机CUDA可用性另记，正式节点探针验证实际GPU保存链。本轮未自动Git提交push或远程vc提交。

当前完整本地CPU/Gloo验收：23/23、零跳过，209.368秒；695旧来源保持。本机CUDA不可用，生产GPU仍待节点探针验证。
