# Joint MeSH＋RePool V2-C：V2-A＋相关性反馈向量

从V2-A复制隔离，schema507 / stage `MESH_REPOOL_QO_JOINT4_V2C` / experiment `REPOOL_QO_JOINT4_V2C`。
route：`samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_5slot_fp32_4epochs_gbs128_two_cycles_v1`。
默认从发布Samsone356M开始，完整MeSH、V2-A检索和相关性分支从第一步参与训练。原V2-A/V2-B不修改。

## 计算与初始化

保持V2-A的QueryRMSNorm、Q/K四头各32维、局部30帧有效位置Softmax、区域内token概率均值、动态Question/Options区域融合及窗口Gate。
Query仅包含第一遍Core直接输出的Question正文和Options正文；完整BPE归属排除标签、格式、SEP、answer cue、答案、后缀和padding，不读gold。
Question/Options都有时先验分别0.5与0.5/m；缺一类时对剩余非空区域归一化。

一次冻结Whisper最后层raw1500×384，同时走原pool30→50→P1主路及侧路检索。
保留原1500位置的50×30局部分组，不压缩有效帧；`Cnew=Cnative+n_valid/30*(attention_valid-mean_valid)`保留原padding贡献。
P2含两Linear和LayerNorm，独立于P1，从加载发布权重后的P1复制一次；`P2(Cnew)`与`P2(Cnative)`均可导。
本版沿用V2-A最终head平均的原始384维Value，不增加V2-B的V/O、QK-Norm、温度、重叠窗口、slot、LoRA或新loss。

```text
detail[s,j] = sigmoid(gamma_logit) * g[s,j] * (P2(Cnew[s,j])-P2(Cnative[s,j]))
M[s,j] = (n_valid[s,j] > 0) and active_prompt_query[s]
mean_g[s] = sum_j(M[s,j]*g[s,j]) / max(1, sum_j(M[s,j]))
centered_g[s,j] = M[s,j] * (g[s,j]-mean_g[s])
relevance[s,j] = sigmoid(relevance_gamma_logit) * centered_g[s,j] * relevance_vector
X2_audio[s,j] += detail[s,j] + relevance[s,j]
```

每个音频段独立中心化，有效窗口等权；均值保留梯度，不混入空窗、其它音频段或其它样本。
空Query、空窗、单个有效窗口及完全相同Gate的相关性项为0（浮点容差内）。
相关性项直接进入LM隐藏空间，不经过P2，不再乘一次g或detail gamma。
两条增量相加后只scatter第二遍Audio入口；MeSH write_1/read_final仍以未注入原X2作Query。Question/Options/SEP/答案入口不直接改。
保持32物理47逻辑、L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head，五槽六router。

`relevance_vector`为共享960维可学习向量，独立CPU Generator seed1234生成N(0,0.02²)，不推进全局RNG，也不改变共有参数初始化。
新增独立`relevance_gamma_logit=-2`，原`gamma_logit=-2`不变；两系数初始均约0.119202922。
V2-A窗口Gate初始为1，中心化项初始为0，因此初始前向对齐V2-A。
u非零可以影响初始Gate梯度，故不要求共有裁剪前梯度或后续训练轨迹一致。
初始中心化为0时，u/相关性gamma本身可有零任务梯度；detail路径和窗口Gate开始学习后可激活新路径，不强制首步每个参数梯度非零。

新增961=960+1参数，RePool共1466126，相对发布含六router累计1494956；P2仍1292160。
相关性反馈表达相对证据位置，本身不补充缺失声学内容；中心化会消去所有窗口一致的重要程度。
`force_no_detail`、`force_no_relevance`为独立诊断开关，默认False，非训练CLI；关闭相关性路径严格退化到对应V2-A。
原`force_uniform`只使局部细节恢复退化，学得非均匀Gate时相关性项仍可存在。

## 四轮训练、调度和保存

| 参数 | E1–E2峰值 | E3–E4峰值 |
|---|---:|---:|
| L14–28共享Core矩阵/Norm | 5e-5 | 2e-5 |
| 其他decoder层、FinalNorm | 5e-5 | 1e-5 |
| 原P1，含LayerNorm | 3e-5 | 1e-5 |
| 六router | 1e-4 | 4e-5 |
| Q/K、QueryNorm、两gamma、动态向量及新u | 2e-4 | 8e-5 |
| 独立P2，含LayerNorm | **6e-5** | 4e-5 |

同一任务两个独立两epoch周期，各自1e-6起、5%linear warmup＋cosine到本阶段峰值10%。新增分支LR为实验配置。
仍11个具名AdamW组，u/新gamma归repool_no_decay/WD0；矩阵WD0.01、Norm/bias/gate/router WD0，betas(.9,.999)/eps1e-8/foreach-fusedFalse。
所有主体首步训练；Whisper/pooler eval、SEP、绑定embedding/head永久冻结。
全FP32、dropout0、clip1、原答案＋EOS CE；不使用AMP/TF32/Scaler/KV/activation checkpoint。

E2→E3只清空全部Adam状态并重启调度；不重装、复制、重置任何模型参数，包括P2、Q/K、u、两gamma、动态Gate、Router，也不重设RNG。
N272824、8GPU×micro4×GA4=GBS128：每epoch2132，每周期4264/独立warmup214，总8528。
global4264保存完整E2模型/phase2局部0/空Adam/下一LR1e-6；先落盘再phase2探针，可从边界重做探针。
保护214/2132/4264/4478/6396/8528，另每周期局部1000/2000/3000/4000保存并滚动保留普通断点最近2个；正常完成保留8个。
完整断点保存u/两gamma及全部模型、该周期Adam状态/调度、四轮游标、每rank RNG和来源/data/index/code/env身份。
完整resume仅接受本schema507自身最新完整未完成断点；拒505/506或缺u/新gamma，不把旧V2-A训练状态当本版resume。

数据只读原`data/Mizar/s2_samsone_paths_filtered_v2`（StrongAC＋AVQA），不使用ADQA增强版，不重建manifest。
E1原序、E2精确495 uniform24含恒等、E3/E4精确502排列，seed1234及shuffle seed+0/1/2/3、原答案正文/EOS保持。
独立CPU四视图索引自动建立。

计算节点完整raw staging/stat-size验证及全rank同步后才构造模型、探针和训练；私有`/dev/shm/samsone356m_repool_qo_joint4_v2c_<token>`。
保留raw＋32GiB余量、tmpfs/cgroup/owner-token及先回收后cleanup，不回退共享音频。
两个阶段均执行最长实际视图micro4GA4两临时更新、完整Adam分配和CPU快照→校验→atomic-save/fsync→真实reload探针；finally还原全部状态，不消耗正式步数。

每步沿用V2-A统计，新增detail/relevance/合计RMS及相对X2尺度、centered-g分布、两路径cosine、合计RMS/(两路径RMS和)、u尺度、新gamma及梯度。
统计以真实有效窗口sum/count跨rank聚合，空rank不重复计数；cosine仅统计两路径均非零的窗口。训练只保存汇总，显式audit才保留详细张量。
完整Prompt跨轮反馈语义保持；答案和生成后缀不作为Query，不声称Prompt内部单遍前缀因果性。现有evaluator需要后续显式适配507。

## 提交与恢复

本地仅核心代码，经GitHub同步到远程Linux，生产权重/数据/GPU保留远程。
发布checkpoint默认`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，严格核原发布SHA；先FP32完整加载原生，再安装MeSH/RePool。
远程RSLAM仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/原镜像/mellow_c8204d8/Transformers4.54.1；首次不传resume，不依赖已训练V2-A或其它MeSH checkpoint。
无参数先CPU准入，再提交一个覆盖四轮的GPU任务。只运行CPU准入：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_3090.sh --preflight-only
```

恢复本V2-C任务自身最新完整断点，入口自动推导原outer输出根：

```bash
CKPT="/absolute/v2c_outer/formal/checkpoints/model--step-4264.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_3090.sh --resume-checkpoint "$CKPT"
```

本地验证报告：`audit_reports/samsone356m_repool_joint4_v2c_validation.json`及delivery报告。
验证使用微型32层模型、完整tokenizer、真实WAV/封存S2、明确发布BF16与raw1500夹具；指定用例覆盖随机权重真实WhisperTiny结构。
本地结果不替代远程生产权重/全库音频/CUDA/NCCL/3090资源及收敛验证；正式节点探针检查真实GPU更新与保存重载。
