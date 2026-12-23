# MeSH L14–28：Question/Options局部声学重池化、独立P2、E3/E4两轮

从当前schema501无LoRA两轮版本复制隔离；新schema502 / stage `MESH_ACOUSTIC_REPOOL_QO_E3E4` / experiment `ACOUSTIC_REPOOL_QO`。旧训练及其wrapper保持。
本版用第一轮对完整Prompt的理解重组音频窗口内部信息，注入第二轮Audio入口；不使用旧Options-QKVO残差模块，不加LoRA。

## 初始化与计算

默认完整初始化来源（包括已学六routers）：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt
```

完整继承来源LM32、原生Projector P1、FinalNorm、routers及冻结参数；新Adam/seed1234/step0训练两个新epoch，不恢复来源optimizer/scheduler/RNG/游标。严格沿用source_contract_495.json、来源FP32/完成游标/recipe-code/冻结摘要/tied aliases/逐值继承检查，先FP32载入原生参数再安装MeSH。
P2在P1来源参数加载完成后deepcopy，含两层Linear及LayerNorm全部参数。P1/P2注册与Parameter、存储、optimizer状态独立，P2恢复断点时不再复制或重置。

```text
冻结 Whisper Tiny，单次编码 F1500×384
  ├─ 原Pool30 → Cnative50 → P1 → Prelude → Core1 → MeSH Read → 原X2
  └─ raw1500 K/V ← 第一轮Question/Options正文 → RMSNorm → Q
                        ↓ 每30帧窗口内部Softmax
                 Question均值＋各候选等权均值
                        ↓ 0.5/0.5，四头概率平均
                 保留原padding贡献的条件化 Cnew50
                        ↓ P2(Cnew) − P2(Cnative)
                        × sigmoid(gamma_logit)，初值gamma_logit=-2
                        ↓ 仅Audio位置加到原X2
                 第二遍Core L14–28 → MeSH → Coda → Answer
```

Q960→128、K384→128、4heads×32、温度1、query RMSNorm eps1e-5；Q/K Xavier、Norm gamma1，注入logit=-2，实际系数sigmoid(-2)约0.1192029，始终在0和1之间。原始Whisper特征直接作Value，不增加V/O或额外位置编码。
Query选第一轮Core直接输出的Question正文及Options正文，按完整原BPE offsets和字符归属定位；纯标签、格式、SEP、answer cue/答案/生成后缀/padding均排除。每个候选内token平均、非空候选间等权，多头概率平均；Question/Options均存在时0.5/0.5，缺一类用另一类，两类皆空则增量0，不丢题或按gold回退。
每段保持原始1500位置，独立分成50个30帧窗口；Softmax仅在当前窗口有效位置内进行。Query按32个分块计算，不构造LM完整Attention矩阵，不将raw1500拼入LM。

短音频使用真实crop/mono后样本有效长度，encoder帧范围ceil(samples/320)。若窗口有效帧数n、有效均值Cv、条件化有效均值Ca，则 `Cnew=Cnative+(n/30)*(Ca-Cv)`；n=0保持原值。保留原生padding特征贡献，均匀有效权重时数值精度内退化原Pool30，不仅因mask策略变化产生更新。
两项差值均通过独立P2，保持其全部梯度：`deltaZ=P2(Cnew)-P2(Cnative)`，不detach参考项，不投影输入差值。P1前端调用一次，P2侧路调用两次；dropout均0。
只在第二遍入口Audio位置加 `sigmoid(gamma_logit)*deltaZ`，保留原X2全部残差。SEP/Question/Options/Answer入口不直接注入；write1/read_final仍使用未注入原X2生成router权重，write value为实际第二遍输出。

32物理47逻辑、L14–28共享两遍/R2M5/六routers/一次FinalNorm保持；不加额外Prelude、Memory Slot、时间编码、窗口gate或尺度归一化。新参数1465153=Q/K+QueryNorm+标量172993+P2 1292160；相对发布含来源routers累计1493983。

## 完整Prompt条件化与监督

新增结构把第一轮已知Question/Options反馈到第二轮前方Audio，属于完整Prompt两阶段条件化；不声称Prompt内部所有位置具有单遍自回归前缀性质。
训练仍使用原Generation CE、answer+EOS监督及teacher forcing。Query不读gold或答案；改变目标/生成后缀不应改变重池化分布。完整Prompt无答案与训练输入的首答案预测一致。
本版每full-prefix forward只从原Prompt Query重算分布，生成后缀必须标记为FORMAT(-2)，因此生成内容不反馈更新音频；不留跨题hidden/KV缓存。现有旧evaluator未登记502，评测需后续独立适配。

## 数据与学习率

保持母本精确旧E3/E4两轮视图：本次epoch1/2对应text_epoch3/4、shuffle为randperm(seed+2)/randperm(seed+3)。旧四轮hash domain/seed/dataset seal/sample_key/排列规则不变，历史E1/E2只用于避开已出现的正确位置。答案标签、正文和EOS同步映射，重复正文保持原槽身份。原S2 manifest/seal/音频不重建，新Question/body索引自动CPU建立。

| 参数 | 起始 | 峰值 | 最终 |
| --- | --- | --- | --- |
| L14–28基础参数及Norm | 1e-6 | 2e-5 | 2e-6 |
| 原P1、其他LM、FinalNorm | 1e-6 | 1e-5 | 1e-6 |
| 六routers | 1e-6 | 4e-5 | 4e-6 |
| **独立P2** | **1e-6** | **4e-5** | **4e-6** |
| 新Q/K、Query RMSNorm、gamma_logit | 1e-6 | 8e-5 | 8e-6 |

从首步整体训练，单两轮5%linear warmup+cosine；11固定具名AdamW组，无参数重复；矩阵WD.01，Norm/bias/gamma_logit/router0；betas(.9,.999)/eps1e-8/foreach-fusedFalse。Whisper/pooler eval、SEP、绑定embedding/head永久冻结。
FP32参数/激活/梯度/moments，dropout0/noAMP-TF32-Scaler/noKV/noactivation checkpoint、globalclip1。原CE实际microbatch/活跃rank均值、不补齐丢尾/跨轮拼尾保持。
N272824/8GPU×micro4×GA4=GBS128：2132步/epoch、新总4264、warmup214、545648新增曝光、尾56；保存214/1000/2000/2132/3000/4000/4264。首尾步属于本次新编号。

每步metrics增加repool有效音频位置数、入口/deltaZ/实际注入RMS、相对RMS均值和五档分布、实际sigmoid系数、下一logit，以及Q/K/Norm/P2/logit梯度范数与logit梯度。无有效Query位置时统计为0/None，不将空rank重复计入。

## staging、探针、提交和恢复

计算节点raw staging全部完成并全rank同步后才构造模型/探针/训练，失败不回退共享音频。母本raw去重/stat-size/32GiB余量/owner-token/线程回收/cleanup保持；新私有路径 `/dev/shm/samsone356m_acoustic_repool_qo_<token>`。
最长两个实际视图、真实micro4GA4两临时更新分配完整Adam；随后独立CPU快照validate→实际atomic-save/fsync→CPU重载→validate/逐值比较，结束还原model/optimizer/RNG/epoch，不消耗正式步数。保留母本CPU/CUDA比较修复。

本地Git同步见[交付说明](../samsone356m_mesh_l14_28x2_acoustic_repool_qo_delivery/README.md)。远程：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1；首次不传resume，来源495已默认指定。`--check-args`标准库零资产纯预览，`--preflight-only`完整CPU准入零GPU提交。
新输出route `samsone356m_mesh_l14_28x2_acoustic_repool_qo_5slot_fp32_e3e4_2epochs_gbs128_v1`，独立formal时间戳、log/index/job/tmpfs，原母本和输出保持。

本版中断才使用本版最新完整未完成断点：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_repool_qo_3090.sh \
  --resume-checkpoint /absolute/new_outer/formal/checkpoints/model--step-STEP.ckpt
```

恢复已学P1/P2/LM/routers/QK/Norm/logit、11组Adam、nextLR/游标/每rank RNG及source-data-code-env/E3E4绑定，不重置P2或logit、不重抽排列。拒495/500/501及其他recipe、缺P2/错moments/LR的fullresume。

## 验收范围

```powershell
python -B tests/validate_samsone356m_acoustic_repool_qo.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_acoustic_repool_qo_delivery.py
```

独立密集local30/QK/概率聚合/P2非线性/padding/Audio delta和完整MeSH列表槽方程及全梯度，空Query/单有效帧/均匀控制/分块等价、正文BPE及不读gold、无答案反馈、多段样本隔离/Whisper单编码/原50、P2复制与独立训练、所有4264步LR、精确E3/E4、CPU快照/探针写盘还原、双Gloo实际staging两轮及三个恢复点、BF16/no_init及真实随机Whisper结构构造链、Bash零/一次mock vc及cleanup。
使用明确微型模型/真实tokenizer-WAV-S2夹具、合成来源495完成头部和mock raw encoder，不代表真实预训练4264步。真实Whisper结构测试仍随机权重。未读取生产checkpoint/全库音频，未执行生产CUDA/NCCL/显存吞吐或收敛准确率验证，节点探针才核实际GPU保存链。本轮不自动Git提交push、远程访问或真实vc提交。

当前完整本地验收：19/19 CPU/Gloo、零跳过，209.907秒；734旧来源保持。本机CUDA不可用，生产GPU仍待节点探针验证。
