# V2-A：继承step-214完整模型，重新开始四轮训练

直接修改原V2-A包和同名提交脚本，schema505/架构保持；训练合同revision为`init214_model_only_restart_v2`。
route：`samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_init214_restart_v2`。

## 初始化和重新训练的边界

默认来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_142747646616607/formal/checkpoints/model--step-214.ckpt
```

完整继承LM、P1、独立P2及LayerNorm、六Router、Q/K、QueryNorm、gamma_logit、fusion_scale/window_gate_scale/window_gate_bias及全部冻结模型值。
P2保持来源已学值，不以当前P1覆盖；Router、Q/K、Norm、Gate和动态向量均不重置。
先严格载入FP32原生部分覆盖no_init/BF16骨架，再安装相同V2-A结构作为承载，最后严格完整加载和逐tensor核对。
结构构造时产生的P2复制/零向量等仅为分配占位，完整来源加载后没有任何复制或重置。P1/P2保持Parameter和storage独立，embedding/head保持绑定。

`source_contract_505_step214.json`冻结修改前旧505的recipe/code/step/geometry/phase/schedule及发布祖先SHA。
CPU准入严格检查旧来源合同、step214、FP32、完整keys/shape/dtype/finite、绑定别名及冻结摘要，并计算封存实际来源文件SHA；GPU节点复核文件身份。
来源只用于模型初始化，不受“必须选最新断点”的resume限制；同目录有更晚断点时仍可指定214。
使用CPU mmap惰性映射来源存储，只将模型值复制到独立模型内存；来源Adam大张量不物化为每rank的匿名常驻副本。
不需要再次读取原发布checkpoint。

| 状态 | 新任务处理 |
|---|---|
| 完整模型权重 | 继承来源step214 |
| Adam/moments、scheduler | 重新创建 |
| 训练global_step、epoch、数据位置 | 从0开始 |
| 随机状态 | seed1234，训练按seed+rank重新初始化 |
| 来源214步 | 只记录source_step=214，不计入新任务进度 |

新E1从原数据顺序起点重新训练，来源214步已见的样本也会再次出现。
新任务完整8528更新，不扣除214；checkpoint文件中的step只表示本次新训练。
`--checkpoint`为模型初始化来源；`--resume-checkpoint`仅恢复本次新合同的完整训练状态。
旧505发布起点任务及其step214不能作为新版full resume，首次不传resume。

## 保持的架构和训练

32物理47逻辑、L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head，五槽六Router。
一次冻结Whisper最后raw1500×384，原pool30/native50→P1主路；第一遍Core的Question/Options正文作Query。
4个Q/K头各32维，局部30有效帧Softmax，区域内token概率均值，动态区域融合后head均值；Value仍原384维。
Question/Options都有时先验0.5/0.5，非空Options等权分配；仅正文参与，排除标签、格式、SEP、answer cue、答案、后缀和padding，不读gold。

```text
s[r,h,j] = mean(q[r,h]) dot mean_valid(k[h,j]) / sqrt32
beta = softmax_region(log_prior + fusion_scale[h]*s)
A[j,t] = mean_head(sum_region(beta*A_region))
g[j] = mean_head(sum_region(beta*2sigmoid(window_gate_scale[h]*s+window_gate_bias[h])))
Cnew = Cnative + n_valid/30*(attention_valid-mean_valid)
deltaX = sigmoid(gamma_logit)*g*(P2(Cnew)-P2(Cnative))
```

保留原1500位置的50×30窗口及原padding贡献，不压缩有效帧；P2两项可导。
只注入第二遍Audio入口，write_1/read_final仍使用未注入原X2 Query；不增加V/O、相关性向量、slot、LoRA或loss。
空Query/空窗语义及DDP零连接保持。完整Prompt跨轮条件化；答案与生成后缀不作为Query，不声称Prompt内部单遍前缀因果性。
动态向量/Router/QK/gamma的历史零初始化、-2等仅是构造占位描述，本版真实初始值均以来源214为准。

| 参数 | E1–E2峰值 | E3–E4峰值 |
|---|---:|---:|
| L14–28共享Core矩阵/Norm | 5e-5 | 2e-5 |
| 其他decoder层、FinalNorm | 5e-5 | 1e-5 |
| 原P1，含LayerNorm | 3e-5 | 1e-5 |
| 六Router | 1e-4 | 4e-5 |
| Q/K、QueryNorm、gamma、动态向量 | 2e-4 | 8e-5 |
| 独立P2，含LayerNorm | **6e-5** | 4e-5 |

同一任务两个独立两epoch周期，各自1e-6起、5%linear warmup＋cosine到该阶段峰值10%。
11固定具名AdamW组，矩阵WD0.01，Norm/bias/gate/router/动态向量WD0，betas(.9,.999)/eps1e-8/foreach-fusedFalse。
Whisper/pooler eval、SEP及绑定embedding/head永久冻结；其余从新首步训练。
原FP32/dropout0/clip1/答案＋EOS CE/noAMP-TF32-Scaler-KV-activationcheckpoint保持。
E2→E3只新建Adam/调度器，不重置任何模型Parameter/值及RNG；音频staging和DDP继续使用。

只读原`data/Mizar/s2_samsone_paths_filtered_v2`（StrongAC＋AVQA），不使用ADQA增强版，不重建manifest。
E1原序、E2精确495 uniform24含恒等、E3/E4精确502，原seed1234、shuffle seed+0/1/2/3、答案正文EOS保持。
新合同使用独立索引缓存；不覆盖原任务索引或输出。源运行目录及其子目录禁止作为新版输出根。
N272824/8GPU×micro4×GA4=GBS128：每轮2132，每周期4264/warmup214，总8528。
保护214/2132/4264/4478/6396/8528，加普通断点最近2个；正常完成8个。新step214表示新训练的214次更新。
新global4264为完整E2模型/phase2局部0/空Adam/下一LR1e-6，先落盘再phase2探针。

节点完整raw staging/stat-size校验和全rank同步在模型/探针/训练之前，私有`/dev/shm/samsone356m_repool_qo_joint4_v2a_<token>`。
原raw＋32GiB余量/tmpfs-cgroup/owner-token/回收后cleanup保持，不回退共享音频。
两阶段最长视图actualmicro4GA4两临时更新分配全部Adam，CPU快照→校验→atomic-save/fsync→实际reload，finally还原全部状态，不耗正式更新。
保留全部V2-A汇总诊断及完整checkpoint恢复。

## 提交与恢复

本地仅核心代码，GitHub同步到远程Linux，权重/数据/GPU保留远程。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/原镜像/mellow_c8204d8/Transformers4.54.1。
默认step214来源已设，首次不传resume；CPU准入后只提交一个覆盖完整四轮的任务。
只做CPU准入：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --preflight-only
```

只恢复新版自身最新完整断点，入口自动推导新版outer输出根：

```bash
CKPT="/absolute/new_init214_restart_outer/formal/checkpoints/model--step-4264.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --resume-checkpoint "$CKPT"
```

验证证据见`audit_reports/samsone356m_repool_joint4_v2a_validation.json`的latest及delivery报告。
旧27项验收记录是发布起点V2-A的历史证据；新版另行验收完整模型继承与从0训练。
本地使用明确微型已学参数、旧214元数据/moments夹具、真实tokenizer/WAV/封存S2；指定用例包含随机权重真实WhisperTiny结构。
未读取生产step214或全库音频，未运行CUDA/NCCL/3090或验证收敛；实际来源及GPU更新/保存重载由远程准入和节点探针检查。
