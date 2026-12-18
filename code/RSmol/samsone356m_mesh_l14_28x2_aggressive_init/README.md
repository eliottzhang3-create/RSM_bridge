# Samsone356M L14–28 两遍五槽 MeSH：激进读取初始化消融

本包从已交付356M五槽MeSH路线完整复制隔离；训练语义仅改变read_0和read_final两组初始bias。
Windows本地维护核心代码，用户经GitHub同步，生产权重、数据与GPU执行在远程Linux。
218份原MeSH/非循环baseline/母本及共享依赖的原始字节摘要见 `parent_sources.json`；原路线保持不变。

## 初始化与模型

默认完整strict加载：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

发布SHA256锁定为 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。
继承完整Whisper/pooler、已训练Projector、学习SEP和LM；转FP32，不加载发布optimizer/scheduler/RNG。
360M配置/完整tokenizer随包交付，只用于架构和分词，不下载基础模型权重。
原生32×960、FF2560、15:5 GQA、34111裁剪词表、绑定embedding/head保持。

物理层仍32，逻辑执行47：`layers[0:13] → layers[13:28] → 同一layers[13:28] → layers[28:32] → FinalNorm/head`。
整个15层中段（含Attention/MLP/Norm）共享，两遍都反传；FinalNorm/head仅最终出口执行一次。
无MoE、LoRA、step embedding、新Norm、重入gate或中间辅助loss。

记忆是单次forward的 `[B,5,T,960]` 激活：`M[0]=h_emb`（Prelude前的完整多模态嵌入），其余四槽零。
每token六个独立 `Linear(960,5,bias=True)`；仅新增28830参数/12个张量。
所有weight为零，bias按 `[m0,m1,m2,m3,m4]`：

| router | bias |
| --- | --- |
| write_pre | [0,5,0,0,0] |
| read_pre | [0,4.8,-2.5,-2.5,-2.5] |
| write_0 | [0,0,5,0,0] |
| read_0 | [-0.55,2,0.35,-3,-3] |
| write_1 | [0,0,0,5,0] |
| read_final | [-1.5,-1.5,4,2.65,-1.5] |

加性写 `M_s += softmax(write(query))_s * value`；读 `sum_s softmax(read(query))_s * M_s`。
pre两router query和值均为Prelude输出；loop两router query为对应Core输入，写入值为Core输出。
最后read_final使用第二遍Core输入query，读取第二次写入后的记忆再进入Coda。
五槽均可写，m0不是永久只读embedding；不跨样本/batch/forward持久化，不保存进checkpoint。
原序列RoPE位置不因循环增加，padding不进入router统计且层/读/最终输出清padding。
本次训练和完整prefix生成均禁KV缓存，不提供增量KV推理实现。

## 初始化对照范围

相对原版模型初始化，只有 `routers.read_0.bias` 和 `routers.read_final.bias` 两个state tensor不同。
六个router weight仍全零，其余四组bias、所有原发布权重、参数数目和47层执行轨迹完全相同。
`recurrent.py/model.py/initialization.py/data.py/train.py/optimization.py/checkpoint.py/preflight.py/smoke.py`保持母本原字节。
源码/contract身份和route/schema/输出目录变化用于隔离实验，不改变其他训练数学。
从同一原发布权重重新开始，不把原版已训练checkpoint作为新版初始化或full-resume。

| 初始softmax | m0 | m1 | m2 | m3 | m4 |
| --- | --- | --- | --- | --- | --- |
| read_0 | 6.08299% | 77.90544% | 14.96173% | 0.52492% | 0.52492% |
| read_final | 0.32141% | 0.32141% | 78.64723% | 20.38853% | 0.32141% |

按加性写入展开，新版第二遍Core入口约为`0.06083*h_emb + 0.76006*Prelude输出 + 0.15127*第一遍Core输出`。
Coda入口约为`0.003214*h_emb + 0.009670*Prelude输出 + 0.767233*第一遍Core输出 + 0.203758*第二遍Core输出`。
这是各版本自身输出的代数系数，不是输出范数占比；初始路由分布随后正常训练，并不固定这些比例。
相同数据/sealed文本、两轮seed排列、逐rank样本分配、完整目标、loss、所有23086次LR/WD和更新预算均对齐原MeSH。
新版full-resume必须继承所有已学得router weight/bias及moments，禁止恢复后重置初始化。
原版schema451与非循环schema452不接受为本route schema453的resume。

## 数据、loss及训练配方

直接复用原v4，不重新合并/筛选/打乱选项：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4
```

1477384行：AudioMCQ direct570625/完整CoT149899；ReasonAQA MCQ348411/yes-no6625/open333969/caption67855。
已准备题目/选项/gold及完整目标保持，原生lowercase/ASCII清理和prune map、精确 ` answer: `。
输入`[SEP][audio50][SEP][prompt][full answer or CoT][EOS0]`，仅目标和EOS监督；PAD/EOS同0按mask区分。
实际上下文8192，保留完整CoT，显式 `max_tokens=None`，不截断或套用旧500/1024限制；超限失败。
CPU准入核metadata/seal和文本索引，不stat/open/decode原音频或重跑全库时长审计。
正式训练按需SoundFile FP32→每声道16k→mono→首30秒/右补480000→Whisper50，坏音频显式失败。

固定8GPU×micro4×GA4=GBS128，2epochs，seed1234，每轮randperm(seed+epoch)，无重复补齐/丢尾/跨轮拼尾。
每轮11543更新，尾8条（实际一次micro、每rank1条），总23086更新、2954768曝光。
loss为原生HF shifted CE：每rank/micro内有效答案+EOS token均值，再平均活跃rank和实际micro次数。
不是整个update的全局token均值。空rank只作零loss同步占位，不参与目标分母或router统计。
仅最终出口CE，无load-balance/z-loss、循环除2或中间CE。

FP32参数/梯度/Adam moments，无AMP/TF32/GradScaler/activation checkpoint，dropout=0。
冻结Whisper/pooler且eval、SEP、绑定embedding/head；从首次更新训练Projector、LM32/final norm及六routers。
AdamW betas(.9,.999)、eps1e-8、foreach/fused=False。Projector/LM矩阵WD.01；Norm/bias及全部router WD0。
统一全局clip1在GA/DDP同步后、optimizer.step前执行；非有限明确失败，不跳步。

| LR类别 | 首更新 | 峰值（1155） | 最后更新（23086） |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32＋FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| 六routers | 1e-6 | 1e-4 | 1e-5 |

全程ceil5%=1155步Linear Warmup后Cosine，跨epoch连续，不固定倍率缩放共同起点。
为表达不同WD，optimizer实际有projector decay/no-decay、LM decay/no-decay、router五个具名组。

shared-first后台复制原始编码音频，私有 `/dev/shm/samsone356m_mesh_aggressive_<token>` 一份供两轮使用。
缺失size仅在节点staging补stat；容量含原字节和32GiB训练余量，保持源前后stat/目标size及owner/token清理。
复制全部完成后所有rank在optimizer边界统一切换；退出先停并回收线程再清私有目录。
同一GPU作业正式更新前，以最长保留序列、真实micro4/GA4执行两次临时更新覆盖Adam moments；
随后精确恢复模型/RNG并清临时optimizer，不消费正式步数。OOM不自动改batch/精度或截断数据。

## 同步与正式提交

用户在本地仓库根审阅同步清单后提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_aggressive_init/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M aggressive MeSH initialization"
git push
```

远程RSLAM根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh
```

正常入口CPU完整准入成功后只提交一次vc。固定pdgpu-3090/8GPU/64CPU/256G/单节点、原镜像、mellow_c8204d8/Transformers4.54.1。
`--check-args`只预览，无ML加载/资产读取/提交；`--preflight-only`只做CPU准入。
可显式覆盖data/checkpoint/text-model/whisper/output/index-cache/workers/host-memory/queue；不改变固定batch与精度。
首次不传resume，发布checkpoint已是默认；不需要重新生成已有v4 manifest。

## 输出、完整恢复及完成判定

默认外层 `outputs/RSmol/samsone356m_mesh_l14_28x2_aggressive_init_5slot_fp32_2epochs_gbs128_v1/formal_<timestamp>/`。
训练文件在`formal/`，包括metrics.jsonl、config_audit.json、node_smoke.json、epoch各rank覆盖报告、checkpoints、training_report.json。
准入配置和job log在`code/RSmol/log/samsone356m_mesh_l14_28x2_aggressive_init/`；索引独立缓存，不写入数据目录。
每update记录CE、实际GBS、五组LR、裁剪前后norm、六router有效token均值概率/熵和音频读取模式。

schema453保存完整模型、五组具名Adam moments、各组nextLR、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG以及代码/数据/初始化/环境合同。
每1000更新和1155/11543/23086保存；保留warmup/轮边界/最终三关键点及最近2普通快照。
仅本路线、同合同、原outer最新未完成完整checkpoint可恢复；拒绝旧356M/SPRI/其它MeSH路线state。
CPU绑定resume内容SHA，节点重核；恢复不重置router/optimizer/LR/RNG，metrics先备份再回退。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

最终要求两轮精确覆盖、23086更新、2954768曝光、冻结保持、最终完整checkpoint重读逐值一致、training_report PASS与TRAINING_PASS。
SUBMITTED/READY_FOR_GPU不表示训练完成，也不表示生成质量或正式benchmark分数。

## 本地验证

使用现有本地依赖，不安装升级：

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_mesh_aggressive.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

覆盖独立MeSH公式/query/梯度、原生32层和六router梯度/因果/labels、生产960 meta库存、真实WAV和完整tokenizer/v4 CoT>500、
严格BF16来源model-only继承（发布构造为明确夹具）、microbatch均值独立梯度参考、真实双Gloo rank/micro4/GA4/空rank尾批、
轮内与轮边界完整模型/Adam/RNG恢复、最长探针精确还原、staging/owner和真实Bash单次提交（conda/vc为夹具）。
验证结果见`audit_reports/samsone356m_mesh_aggressive_validation.json`。实际生产checkpoint/音频、CUDA/NCCL显存吞吐和收敛仍需远程执行证明。


新增验收还覆盖仅两初始bias差异、请求softmax与真实Core/Coda输入系数、全更新LR/WD/排列/完整v4 token对齐，
以及已学路由和Adam完整恢复不重置、原版与新版互相拒绝跨route resume。
交付证据另见`audit_reports/samsone356m_mesh_aggressive_delivery.json`。

最终本地验收 **19/19通过，0跳过**，含交付检查261.942秒；源码测试期间稳定、218份保护文件不变。
真实双Gloo使用micro4/GA4、33行两轮含单真实样本空rank尾批，轮内及轮边界恢复时模型/五组Adam/RNG精确一致，续训FP32容差内一致。
沙箱拒绝读取既有SoundFile依赖后，经本次命令授权仅在本地沙箱外运行离线CPU/Gloo验证；未安装联网、读取生产资产或提交GPU。
