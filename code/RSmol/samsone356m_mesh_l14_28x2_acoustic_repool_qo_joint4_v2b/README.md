# Joint MeSH＋RePool V2-B：四个独立Value head

从505 V2-A复制隔离，schema506 / stage `MESH_REPOOL_QO_JOINT4_V2B` / experiment `REPOOL_QO_JOINT4_V2B`。
route：`samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_5slot_fp32_4epochs_gbs128_two_cycles_v1`。
原502/504/505及其已有输出保持。本版从发布Samsone356M开始即安装完整MeSH/RePool/V/O，四轮同一任务、两个独立两轮周期。

## 多头检索与声学差分

一次冻结Whisper最后层raw1500×384：原Pool30→native50→P1主路保持；侧路使用第一遍Core的Question/Options正文Query。
Q/K仍4head×32、Query RMSNorm eps1e-5、局部30位置有效帧Softmax、token概率在区域内平均。保留V2-A窗口匹配分数和动态beta：

```text
s[r,h,j] = mean_token(Q(region))[h] · mean_valid(K(window))[h] / sqrt(32)
beta[r,h,j] = softmax_region(log(prior[r]) + fusion_scale[h]*s[r,h,j])
A[h,j,t] = sum_region(beta[r,h,j]*A[r,h,j,t])
g[j] = mean_head(sum_region(beta[r,h,j]*2sigmoid(window_gate_scale[h]*s[r,h,j]+window_gate_bias[h])))
```

Question/Options都有时prior分别0.5和0.5/m；只有Question时1、只有Options时1/m。只用非空正文区域，不读gold/答案概率，不添加候选索引bias。
正文归属沿原完整BPE，标签/格式/SEP/answer cue/答案/生成后缀/padding不参加Query。
新增无bias、可训练V384→384，拆4head×96；每个head用自己的A读取自己的96维Value，不在读取前平均head。

```text
V[h,j,t] = split4x96(V_projection(raw1500))[h,j,t]
D[h,j] = sum_valid_t((A[h,j,t] - 1/n_valid[j]) * V[h,j,t])
Dconcat[j] = Concat(D[0,j], D[1,j], D[2,j], D[3,j])         # 384维
Cnew[j] = Cnative[j] + (n_valid[j]/30) * O_projection(Dconcat[j])
deltaZ[j] = P2(Cnew[j]) - P2(Cnative[j])                    # 两项均可导
deltaX[j] = sigmoid(gamma_logit) * g[j] * deltaZ[j]
```

O为无bias可训练384→384。保留原1500位置/50×30窗口，不压缩有效帧再分窗；Cnative保持原生pool30的padding贡献，V/O只作用于有效帧的中心化差分。
空窗/空Query显式差分0；均匀检索在数学上退化为0，并核对浮点误差。参数零连接保持DDP完整梯度，不因无有效Query产生unused。
只在第二遍Audio入口加deltaX，Gate在P2差分之后；不直接改Question/Options/SEP/Answer入口。write_1/read_final使用未注入原X2作为Query，write value为实际Core2输出。
保留32物理47逻辑、共享L14–28两遍、五槽六router、一次FinalNorm/head；不加QK-Norm/Cosine/新温度/相关性向量/重叠窗口/slot/LoRA/额外loss。

## 初始化与参数

默认 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，发布SHA256与严格完整native/tie/shape/finite核保持；先FP32加载原生，再一次安装MeSH/RePool。
Router零weight/495原bias，Q/K Xavier、QueryNorm gamma1、gamma_logit=-2；动态融合/窗口Gate三个四维向量仍全0，有效窗口g=1、总体sigmoid gamma约0.1192029。
P1加载发布权重后独立复制P2一次（含两Linear/LayerNorm），Parameter/storage独立；不依赖已训练495/504/505权重。
新增V和O均单位矩阵初始化，使用独立RNG作用域，不改变共有参数初值和已有随机数序列；从第一步正常训练。

**单位V/O不保证初始最终输出等于V2-A。** 独立Value子空间替代了head概率平均，初始函数会改变；验收比较共有tensor和检索/gate，并量化差分/注入RMS、logits及loss差异。
当各head注意力相同时，单位V/O可退化到V2-A；此特例单独验证，不将一般初始差异隐藏为零初始化O。

V/O各147456，共294912参数；RePool1760077（原V2-A1465165＋294912），相对发布含router28830累计1788907。P2仍1292160。
Q/K每head32维，Value每head96维；拼接顺序及O输入通道对应关系固定且有head置换验收。

## 两阶段训练

| 参数 | E1–E2峰值 | E3–E4峰值 |
|---|---:|---:|
| L14–28共享Core矩阵/Norm | 5e-5 | 2e-5 |
| 其他LM/FinalNorm | 5e-5 | 1e-5 |
| 原P1，含LayerNorm | 3e-5 | 1e-5 |
| 六router | 1e-4 | 4e-5 |
| Q/K、QueryNorm、gamma、动态融合/窗口Gate、**新V/O** | 2e-4 | 8e-5 |
| 独立P2，含LayerNorm | **6e-5** | 4e-5 |

每阶段独立两epoch，均从1e-6起、5%linear warmup＋cosine到峰值10%，非跨四轮连续cosine。新增分支LR是实验配置，不声称已证实最优。
V/O加入原repool_decay组，WD.01；Norm/bias/gamma/动态向量/router WD0，仍11固定具名AdamW组/无参数重复；betas(.9,.999)/eps1e-8/foreach-fusedFalse。
所有规定主体从首步训练，永久冻结Whisper/pooler eval、SEP、绑定embedding/head。FP32参数/激活/梯度/moments，dropout0/noAMP-TF32-Scaler-KV-activationcheckpoint，globalclip1、原答案＋EOS token均值→实际micro/活跃rank均值CE保持。
E2→E3只清空全部Adam状态并重启调度器；不重置V/O、P2、Q/K、Gate、Router或其他模型参数，不重设RNG，复用同一DDP和staging。

只读原 `data/Mizar/s2_samsone_paths_filtered_v2`（StrongAC＋AVQA），不使用ADQA升级版、不改原manifest。E1/E2精确495，E3/E4精确502/505；seed1234、四轮文本排列/答案EOS/Query归属、shuffle seed+0/1/2/3保持。
新route自动CPU建立独立索引，不覆盖旧缓存，不补齐丢尾或跨轮拼尾。N272824/8GPU×micro4×GA4=GBS128：每轮2132、每阶段4264/各warmup214、总8528/曝光1091296/尾56。

## staging、保存和诊断

计算节点全部raw复制/stat-size校验及全rank同步后才构造模型/探针/训练；私有 `/dev/shm/samsone356m_repool_qo_joint4_v2b_<token>`。保留raw＋32GiB/tmpfs-cgroup/owner-token/回收后cleanup，不回退共享音频训练。
两阶段各选最长视图，actualmicro4GA4两临时更新分配全Adam，实际独立CPU快照→validate→atomic-save/fsync→CPU重载→逐值核，finally恢复model/optimizer/RNG/epoch，不消耗正式更新。
边界4264先保存完整E2模型＋phase2局部step0＋空Adam，再执行阶段2探针；恢复此边界不重复重置模型。阶段内部恢复已有moments并要求该阶段探针PASS身份。
fullresume仅接受自身schema506/route和匹配来源/data/index/code/env、完整V/O等模型库存、阶段Adam步数/nextLR/游标/各rank RNG的最新完整未完成checkpoint；拒505或缺V/O断点。

触发保存：E1/E2全局214/1000/2000/2132/3000/4000/4264；E3/E4全局4478/5264/6264/6396/7264/8264/8528。
保护214/2132/4264/4478/6396/8528，普通断点仅保留最新2个；正常结束最终保留六保护点＋7264/8264共8个。
保存路径 `<output_root>/formal/checkpoints/model--step-N.ckpt`，含完整模型V/O/P2/LM/routers/QK/Gate、11组Adam、scheduler/cursor和各rank RNG。

沿用V2-A融合/Gate/匹配分数/注入RMS及梯度汇总，新增V/O梯度、4个head的Value与中心化差分RMS、Concat与O后RMS。全rank按真实样本sum/count聚合，空rank不重复计数；正常训练不落盘token×frame矩阵，显式audit可看head差分/concat/O及融合。
force_prior/force_unit_window_gate/force_uniform仍只为诊断控制，默认关、非训练CLI；均匀控制应用到全部head。
完整Prompt两遍反馈与答案/生成后缀不参与Query保持；现有evaluator需后续显式注册506，不能冒充505。

## 执行

本地核心代码经GitHub到远程Linux，生产权重/音频/GPU留远程。远程RSLAM根目录：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/原镜像/mellow_c8204d8/Transformers4.54.1；首次不传resume，CPU准入后一次提交完成四轮。
只CPU准入不提交：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_3090.sh --preflight-only
```

恢复自身最新完整断点，入口自动推导原outer root：

```bash
CKPT="/absolute/v2b_outer/formal/checkpoints/model--step-4264.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_3090.sh --resume-checkpoint "$CKPT"
```

[本地同步清单与交付说明](../samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_delivery/README.md)。证据见 `audit_reports/samsone356m_repool_joint4_v2b_validation.json` 及delivery报告。
本地仅微型32层模型/完整tokenizer/真实WAV/封存S2及明确发布BF16/raw1500夹具；真实Whisper结构仍随机权重。不代表生产权重/CUDA-NCCL/3090显存吞吐或收敛验证，正式节点探针核真实GPU更新和保存链。
