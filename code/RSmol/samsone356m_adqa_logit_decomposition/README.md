# ADQA：真实尾部 logits 的模长／方向／Shapley 分解

**一个单卡3090作业：1 GPU / 8 CPU / 32G / 1 node。** 完整ADQA3000，只运行指定Loop checkpoint，保留原生题面及精确 ` answer: `，不生成答案、不添加额外字母回复指令、不按Full或Loop正误筛题。本实现不依赖任何已删除的旧分析输出。

复用既有三遍循环、原gate、真实完整尾部读出与strict恢复；复制隔离新增本目录和入口，旧训练、Full、Loop诊断、Gate sweep、敲除、state transfer源码保持。Windows本地核心代码经用户GitHub同步，权重/数据/音频/GPU留在远程Linux；不自动stage/commit/push、安装依赖或提交远程作业。

## 固定模型与真实出口

```
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt
```

从 `models/Samsone/samsone_356m_model_bf16.ckpt` 原发布初始化，调用原schema2完整strict加载，保留全部训练后的LM/projector/shared gate、冻结原值/checksum、embedding/head绑定、step12789/3epochs/cursor[3,0]/recipe。仅模型恢复，不恢复optimizer/scheduler/RNG或扫描训练库。native32/hidden960/MLP2560/15:5GQA/34111头，FP32/eval/inference_mode/seed1234，无AMP/TF32/cache/teacher forcing。

每题公开前端编码一次。完整序列L1～13后，自然运行共享L14～25三遍及三个原gate，获得 **gate后H1/H2/H3**。三份完整序列分别经过同一真实L26～32尾部、final RMSNorm和head，只计算最后提示位置的34111维logits。T3与正常完整Loop一致；T1/T2是固定最终权重的提前出口，不等于单独训练一遍/两遍模型，也不是逐层logit lens或gate前C1/C2/C3。

每题正式49个共享block+3×7个coda=70block，3gate/3norm/3head。完整3000题9000个出口、210000次正式block调用；原序前12题额外记录独立训练no-cache和cached-prefill T3数值参考，不计入正式70。数值误差只诊断，无人为allclose容差门槛；参考top1不一致标REVIEW_REQUIRED，shape/finite/身份/权重/覆盖错误则失败。

数据为 `data/ADQA/eval.jsonl` 全3000原题。保留原问题、原序选项/空槽编号，原生小写ASCII规范化+精确answer cue；评分只用有效非空原槽裸字母token，完整前缀BPE一次分词/offset核对，不喂GT。重复正确文本使用gold slot集合，预测任一正确槽算对、概率相加。GT只评分。音频继续原SoundFile FP32→各声道16k→mono→首30秒或补480000→Whisper50/两SEP；仅做必要路径存在/非空/根边界检查，不做源音频内容hash或全库预解码。

## 统计定义

主要配对T1→T2和T2→T3，累计T1→T3。全题逐题计算后汇总；没有Full正确990题筛选。完整词表FP32 logits持久保存，CPU用FP64计算。

有效候选集合L、正确集合G。条件gold概率为候选softmax中G的概率和；全词表gold概率为34111词表softmax中G的概率和。label mass M为全部有效候选在完整词表中的概率和。使用稳定logsumexp，保留log_label_mass，即使概率浮点下溢为0仍有有限NLL：

```
NLL_full = NLL_conditional - log(M)
ΔNLL_full = ΔNLL_conditional + Δ(-log(M))
```

先报告各出口label mass均值、min/1%/5%/25%/median/75%/95%/99%/max，以及低于99%/95%的题目比例。均值>99%不能排除尾部泄漏；若每题M>.99，两个NLL的逐题差小于约.01005nats，仍非严格相等。

两种候选margin独立保存，竞争集始终为L内有效错误槽：

```
margin_top1 = max(z_gold) - max(z_valid_wrong)
margin_set  = logsumexp(z_gold) - logsumexp(z_valid_wrong)
P_gold_conditional = sigmoid(margin_set)
NLL_conditional = softplus(-margin_set)
```

top1间隔为0时按实际argmax及原槽顺序决定，不凭符号猜结果。没有错误候选时margin记null，不制造无穷值。

### 中心化几何

只对有效选项logits中心化：x_t=z_t-mean(z_t)，r_t=||x_t||，u_t=x_t/r_t。保留模长比、有符号余弦/角度、alpha=(x_s·x_t)/||x_s||²、残差e=x_t-alpha*x_s及||e||/||x_t||。alpha=模长比×余弦；相对残差=|sin(theta)|，二者非独立方向证据。完整词表raw/centered几何只作辅助，不以全词表余弦替代候选分析。

alpha分组用准确名称，并与expanded/contracted/unchanged尺度分组交叉：

- alpha>1：前次方向投影增强，不保证方向接近；
- 0<alpha<=1：正投影保留/衰减，不保证整体模长缩小；
- alpha<=0：正交/反向投影，不保证首选项翻转。

每组保存题数/比例、前后准确率/差值、预测翻转及原获胜选项概率变化。另按前一遍正误、答案是否变化及选项数作描述统计。二选项中心化余弦退化为±1，主要看gap和答案翻转。零中心化模长记undefined，方向/跨角点/Shapley为null，不加epsilon、不填假方向；真实端点指标仍保留，summary记录实际有效分母。

### 四角点与对称效应

F_ab=F(softmax(r_a*u_b))：ss为前一遍，ts只换模长，st只换方向，tt为当前遍。指标包括correct、gold_probability、max_probability、entropy_normalized、nll_conditional、margin_top1、margin_set。

```
radius_sym = .5*((Fts-Fss)+(Ftt-Fst))
direction_sym = .5*((Fst-Fss)+(Ftt-Fts))
interaction = Ftt-Fts-Fst+Fss
radius_sym + direction_sym = Ftt-Fss
```

同时保留radius_only、direction_only及交互项。交互已由对称效应各分一半，**不能再把interaction加到两项Shapley上**。交互正负依赖指标，不能统一叫好/坏协同；这是输出分布数学归因，不是内部神经网络因果机制分解。仅模长正缩放必须保持argmax，因此准确率变化由方向变化承担。四角点仅定义候选条件分布，**不伪造反事实全词表NLL**；实际出口的两种NLL及泄漏变化另报。

默认10000次/seed1234按题共同抽样，所有出口/配对/四角点/效应共用抽样权重；点态95%CI，不宣称同时区间或测试集选最优后的泛化。undefined按列报告有效N，不填0；分组为描述，不声称因果子群。各数学恒等式的数值误差写入summary诊断。

## 提交与续跑

本地审阅并通过GitHub同步后，在远程仓库根执行：

本地可按同步清单暂存，审阅后提交、推送（本实现没有替用户执行）：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_adqa_logit_decomposition/sync_files.txt
git diff --cached --stat
git commit -m "Add ADQA loop logit radial angular decomposition"
git push
```

远程运行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_adqa_logit_decomposition_3090.sh adqa
```

一个 `pdgpu-3090 /1GPU/8CPU/32G/1node` 作业，沿用原镜像和mellow_c8204d8环境。CPU功能环境/完整数据与题面/模型strict准入成功并释放模型后才vc；计算节点复核CPU准入，启动独立worker，Torch导入前绑定唯一调度器GPU。不使用torchrun/DDP，不自动安装依赖。

纯参数预览（不读取模型/数据、不导入Torch、不提交）：

```bash
bash code/RSmol/run_samsone356m_adqa_logit_decomposition_3090.sh adqa --check-args
```

只CPU准入：

```bash
bash code/RSmol/run_samsone356m_adqa_logit_decomposition_3090.sh adqa --preflight-only
```

默认输出：

```
outputs/RSmol/samsone356m_adqa_logit_radial_angular_fp32_step12789_v1/adqa/loop
```

manifest：`data/samsone356m_adqa_logit_radial_angular_fp32_step12789_v1/adqa/manifest.json`。提交日志：`code/RSmol/log/samsone356m_adqa_logit_decomposition/`；节点进度在输出worker.log。

每题一个原子NPZ，含3×34111 FP32 logits及题目/输入/实验身份。三个向量未压缩总约1.14GiB，压缩实际大小依结果。artifact先落盘，再逐题raw/progress fsync及checksum；中断只重跑未完成题，完成题不再编码或前向。partial先备份后修复；已有完整坏行/坏artifact/错身份明确拒绝。artifact已写但raw未写的孤儿文件核身份后重算并记录差异，再原子替换。模型Parameter对象/tie及完整state、数据与源码最终复核。身份JSON往返处理整数config键，源码LF归一化跨Windows/Linux。

同一提交命令可断点续跑。默认完成自动CPU分析。若只重画：

```bash
bash code/RSmol/samsone356m_adqa_logit_decomposition/run.sh analyze adqa
```

CPU分析不加载权重/音频或导入Torch，也不要求manifest记载的远程原路径在本地存在；从保存的完整FP32 logits重算。不同现有NumPy构建的FP64归约差异只诊断，实际预测差异标REVIEW_REQUIRED，不设数值误差阈值。缺Matplotlib保留数值、退出2，不安装。

**回传本地时请复制整个输出目录，尤其是worker/logits/全部3000个NPZ、worker/questions.jsonl、progress.jsonl、worker_report.json和run_config/input_manifest。** 仅传图和CSV将无法重新计算或核对逐题结果。输出不含全序列隐藏张量。

## 产物与读图

完成标志：experiment_report.json `status=PASS, rows=3000, exits=9000`，另看scientific_status及worker前12题controls。scientific_status READY表示数值参考的top1保持，不代表机制假设成立。

`analysis_b10000_seed1234/`中的7组图各有PNG/SVG：

| 图 | 含义 |
|---|---|
| exit_trajectories | 三出口准确率、gold概率、熵、条件NLL、全词表NLL、最大选项概率 |
| label_mass_and_nll | label mass分位数，实际NLL变化拆为候选内部变化及泄漏变化 |
| radial_angular_distributions | 逐题中心化模长比、有符号余弦、正交残差的分布 |
| four_corner_metrics | 三个配对的四角点熵/NLL及CI |
| shapley_effects | 实际变化、对称模长/方向效应和单独交互项；只前两效应相加 |
| projection_groups | 模长比×有符号余弦散点及alpha分组 |
| decision_transitions | 对变错、错变对、错变其他错、预测不变的题数 |

表格及逐题记录：

- `exit_metrics.csv`：9000出口，两种NLL/margin、label mass、概率/熵/范数/预测/原槽映射。
- `transition_metrics.csv`：9000配对，几何/α分组/泄漏恒等式/四角点/对称效应及交互。
- `per_question_transitions.jsonl`：完整嵌套配对记录，含每个角点的候选概率及预测。
- `summary_metrics.csv`：共同配对bootstrap的均值、有效N与CI；未定义方向的全题真实变化另用all_*_delta保存。
- `projection_groups.json`：三α区及尺度交叉、前一遍正误/答案变化/选项数的描述统计。
- `summary.json`：协议、全题/有效分母、分位数、CI、公式误差诊断、科学解释限制。

CSV中的概率/准确率以0～1表示，百分点需乘100；NLL为nats。图中百分比已乘100。不存在拟合温度、训练更新或用测试集调整超参数。

## 离线验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_adqa_logit_decomposition.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages --dependency-dir .codex_audio_cutoff_deps
```

真实小Loop56/学习gate/完整BPE34111头与WAV，独立原训练H1/H2/H3及完整原生七层尾部参考，实际schema2序列化strict恢复；公共偏置、纯缩放/旋转/混合、Shapley和残差恒等式、alpha反例、重复gold/空槽/两种margin、词表泄漏、下溢稳定NLL、零范数/二分类均测试。完整3000编排使用明确合成logits/GPU和生产真实NPZ/fsync，不代表生产模型已跑；13题中断、partial、孤儿artifact、坏身份/坏文件拒绝、完成零前向、无Torch纯CPU分析及实际Bash/vc参数另测。

不声明生产checkpoint/CUDA/3090显存和吞吐已验证。`audit_reports/samsone356m_adqa_logit_decomposition_*`保存来源保护、验证、真实输入和交付记录；`sync_files.txt`是同步清单。RM仅前插记录本次交付，不改历史。
