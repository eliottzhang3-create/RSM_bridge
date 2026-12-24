# Joint MeSH＋RePool V2-A：动态Query融合＋窗口Gate

从504 Joint4复制隔离，schema505 / stage `MESH_REPOOL_QO_JOINT4_V2A` / experiment `REPOOL_QO_JOINT4_V2A`。
完整MeSH与RePool从第一步参与训练；原502、504和已有baseline不修改。
route：`samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_v1`。


本版只增加动态正文区域融合和窗口Gate；不增加多头Value/O投影、相关性反馈向量、QK-Norm/Cosine/新温度或重叠窗口。

## V2-A精确计算

区域r为Question正文或某个非空Option正文，head h共4个，窗口j共50个；标签/格式/答案/后缀不作Query。
每token沿原RMSNorm/Q和局部有效帧Softmax计算，先在区域内平均概率得到A[r,h,j,t]，而非先平均Query再Softmax。
区域平均投影Query与窗口有效帧平均投影Key计算共享分数：

```text
s[r,h,j] = mean_token(q[r,h]) · mean_valid_frame(k[h,j]) / sqrt(32)
beta[r,h,j] = softmax_region(log(prior[r]) + fusion_scale[h]*s[r,h,j])
A[j,t] = mean_head(sum_region(beta[r,h,j]*A[r,h,j,t]))
g[j] = mean_head(sum_region(beta[r,h,j]*2*sigmoid(window_gate_scale[h]*s[r,h,j]+window_gate_bias[h])))
deltaX[j] = sigmoid(gamma_logit) * g[j] * (P2(Cnew[j])-P2(Cnative[j]))
```

prior在Question/Options都有时分配0.5与0.5/m；只有Question时1，只有Options时1/m；只统计非空正文区域，不依赖候选固定索引、gold或答案概率。
空窗Gate为0且Cnew保持原值；全空Query增量严格0且所有新参数保留零连接，DDP不unused。有效帧均值不含padding，窗口保持原1500位置，不压缩再分窗。
Gate在P2差分之后，不乘原X2，不在窗口之间归一化；正常有限输入下其范围0到2，可以同时增强多个窗口。总体gamma仍sigmoid(-2)起。

fusion_scale/window_gate_scale/window_gate_bias各4维，全部零初始化，共12参数；不消耗随机数、不改变原Q/K初始化。
初始beta回到prior，有效窗口g=1，不再压低注入尺度；初始化与504检索、差分、logits/loss及共有裁剪前梯度在浮点误差内对齐，不承诺bitwise一致。新增参数参与clip1，后续更新轨迹自然可以不同。
三个向量属于repool_no_decay，WD0；LR与Q/K/QueryNorm/gamma相同：E1/E2峰2e-4、E3/E4峰8e-5，起1e-6/末峰值10%。仍11具名组、原P2含LayerNorm第一阶段峰6e-5。
非训练诊断控制force_prior、force_unit_window_gate、force_uniform只用于明确消融/验收，默认关闭，不作为训练CLI选项。

每步保留原注入RMS/梯度，并增加有效窗口Gate均值/标准差/4档直方图、融合熵/KL到prior、Question/Options权重、最大区域权重、窗口分数均值/标准差及三个向量的更新后值/梯度。
统计按真实样本汇总，空rank不重复计数；正常训练只保存汇总，不保留token×frame矩阵。显式audit可记录每段[region,head,window]的beta/score及Gate供诊断。
Gate仍只控制差分；窗口内部特征近似恒定时差分可能很小，不能声称本版已经提供独立的相关性内容或证明主动找到了正确证据。

默认初始化 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。
严格核发布SHA256和完整原生state/tied aliases/shape/finite，先FP32载入原生权重再安装MeSH和RePool。
六router使用495初始零weight和原bias；Q/K Xavier、Query RMSNorm gamma1/eps1e-5、`gamma_logit=-2`。
独立P2含两Linear与LayerNorm，从已加载的初始P1复制一次，逐tensor和Parameter/存储独立性核验。
不加载已训练495，不运行项目原Stage1，不恢复发布checkpoint训练状态。

RePool保留的主体：一次冻结Whisper raw1500×384，原pool30/native50/P1主路保持；第一遍Core的Question正文和Options正文作为Query，4head×32、窗口30位置有效帧softmax；每区域先取token概率均值、保留head，再使用窗口分数动态融合，最后取head均值。
Query不含标签/格式/SEP/answer cue/答案/生成后缀/padding，按完整原生BPE归属定位，不读gold。
每段保持原1500位置/50×30窗口，`Cnew=Cnative+n_valid/30*(attention_valid-mean_valid)`，保留padding贡献；空窗保持原值，空Query增量0并保留参数连接。
`deltaZ=P2(Cnew)-P2(Cnative)`两项都可导；`sigmoid(gamma_logit)*window_gate*deltaZ`只注入第二遍Audio入口，MeSH write_1/read_final仍使用未注入X2作为Query。
无额外V/O、位置编码、slot、LoRA或loss。32物理47逻辑、L14–28共享两遍、5槽6router、一次FinalNorm/head。
新增1493995=router28830+RePool1465165（含新12参数），其中P2 1292160。总体sigmoid(gamma_logit)初始约0.1192029，新窗口Gate初始1；不要求fresh最终输出等于原MeSH，关闭增量才检查原路径一致性。

| 参数 | E1–E2峰值 | E3–E4峰值 |
|---|---:|---:|
| L14–28共享Core矩阵/Norm | 5e-5 | 2e-5 |
| 其他decoder层、FinalNorm | 5e-5 | 1e-5 |
| 原P1，含LayerNorm | 3e-5 | 1e-5 |
| 六router | 1e-4 | 4e-5 |
| 新Q/K、Query Norm、gamma_logit | 2e-4 | 8e-5 |
| 独立P2，含LayerNorm | **6e-5** | 4e-5 |

两个独立两epoch周期，各自从1e-6起、5%linear warmup＋cosine到本阶段峰值10%。第一阶段新增分支LR是待实验证实的配置，不声称最优。
11固定具名AdamW组；矩阵WD.01、Norm/bias/gate/router WD0，betas(.9,.999)/eps1e-8/foreach-fusedFalse。
所有主体首步训练；Whisper/pooler eval、SEP和绑定embedding/head永久冻结。FP32/noAMP-TF32-Scaler/noKV/noactivationcheckpoint/dropout0、globalclip1、原答案＋EOS token mean→实际micro/活跃rank mean CE保持502。

E2→E3只清空全部Adam状态并重启调度器；不重装模型、不复制P2、不重置Q/K/Norm/Gate/Router/P1/LM，不重新设seed。相同Parameter与DDP保持，音频staging复用。
`global_step`是四轮计数，`phase_id/phase_step`是两个周期计数；更新日志分别记录本步与下一步阶段及LR。
N272824/8GPU×micro4×GA4=GBS128：每轮2132，每阶段4264/独立warmup214，总8528；四轮曝光1091296，每轮尾56。
global4264是标准边界断点：E2完整结束、完整已学模型、phase2/step0、空Adam、下一步LR1e-6。恢复它不再次重置；阶段内部完整恢复已有Adam/moments/scheduler/cursor/rank RNG。
checkpoint保护214/2132/4264/4478/6396/8528，另外每个周期局部1000/2000/3000/4000保存并沿用普通断点滚动保留策略。

只读原 `data/Mizar/s2_samsone_paths_filtered_v2`（StrongAC＋AVQA），不使用ADQA升级版，不改原manifest。
四轮视图：E1原序、E2精确495 uniform24（含恒等）、E3/E4精确502未用gold位置派生；同seed1234/dataset seal/sample_key/hash，不改原答案正文/EOS。
样本shuffle分别randperm(seed+0/1/2/3)，不补齐、不丢尾、不跨轮拼尾。四视图独立CPU索引自动建立，原502缓存不复用或覆盖。

计算节点完成全部raw staging/stat-size校验及全rank同步后才构造模型/探针/正式训练；私有 `/dev/shm/samsone356m_repool_qo_joint4_v2a_<token>`，保留raw＋32GiB余量/tmpfs-cgroup/owner-token/回收后cleanup，不回退共享训练。
阶段1开训和阶段2边界各做本阶段最长视图actualmicro4GA4两临时更新、分配全Adam，实际CPU快照→validate→atomic-save/fsync→reload→逐值核；finally还原model/optimizer/RNG/epoch，不消耗正式更新。
阶段2边界断点先落盘，探针失败可从该空Adam断点恢复重做探针；阶段内恢复要求匹配该阶段已通过的GPU探针。
fullresume只接受本schema/route、来源/data/index/code/env、完整模型与该阶段Adam步数/nextLR/游标/每rank RNG匹配的最新完整未完成checkpoint。

完整Prompt两遍条件化沿用502：后方Question/Options可反馈第二遍前方Audio，不声称Prompt内部单遍前缀因果性；答案与生成后缀不参加Query。更换teacher-forced答案不改变重池化，完整Prompt首答案预测与训练对齐。
现有evaluator尚需显式注册schema505，不能冒充502或504。

本地代码经GitHub到远程Linux；生产权重/数据/GPU留远程。远程RSLAM根目录执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/原镜像/mellow_c8204d8/Transformers4.54.1；首次不传resume，不需已训练495checkpoint或重建manifest。
`--check-args`只预览；无参数先CPU准入后提交一次覆盖四轮的GPU任务；`--preflight-only`只CPU、不提交。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --preflight-only
```

只恢复本Joint任务自身最新完整断点；入口自动推导原outer output root：

```bash
CKPT="/absolute/joint_outer/formal/checkpoints/model--step-4264.ckpt"
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_3090.sh --resume-checkpoint "$CKPT"
```

验证证据：`audit_reports/samsone356m_repool_joint4_v2a_validation.json`及delivery报告。本地使用微型32层模型、完整tokenizer、真实WAV/封存S2、明确发布BF16状态与raw1500特征夹具；真实Whisper结构仍随机权重。不代表生产权重、CUDA/NCCL、3090显存吞吐或收敛验证。
