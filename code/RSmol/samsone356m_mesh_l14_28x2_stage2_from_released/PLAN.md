# Samsone356M MeSH：跳过项目 Stage1，原发布权重直接训练 S2

状态：用户已授权实施，隔离训练实现已建立；本地验收结果与实际命令以同目录 README.md 和交付报告为准。本文保留实施前的方案依据。

## 实验定义

按用户指定，从原发布 Samsone356M 初始化，安装与原版 Stage1 相同的 L14–28 两遍、五槽 MeSH，直接在现有封存 S2 上训练。学习率采用原版 Stage1 的三组数值与调度公式；其余训练设置沿用当前 MeSH Stage2。

这里跳过的是本项目 Stage1 的 v4 两轮训练。发布 Samsone356M 自身已有的预训练历史仍然存在。原发布模型没有本项目 MeSH routers，因此六个 routers 使用原版 Stage1 初值新建；原发布 Projector 和 LM 都完整继承。

| 项目 | 当前 MeSH Stage2 | 本次计划 |
| --- | --- | --- |
| 模型来源 | 项目 Stage1 schema451，最终23086 | 原发布 Samsone356M |
| Projector / LM32 / FinalNorm | 继承 Stage1 学得值 | 继承发布值并转 FP32 |
| 六个 routers | 继承 Stage1 学得值 | 原版 Stage1 零 weight / 指定 bias 初始化 |
| 训练数据、目标 | 封存 S2，完整直接答案＋EOS | 相同 |
| S2 训练预算 | 2 epochs，GBS128 | 相同 |
| 三类峰值 LR | 1e-5 / 2e-5 / 4e-5 | 3e-5 / 5e-5 / 1e-4 |
| optimizer / schedule / RNG / 游标 | 新建 | 新建，step0 |

与现有两阶段结果相比，此实验同时改变进入 S2 的模型初始化和 S2 学习率。结果应解释为“直接 S2＋Stage1 LR 能否替代现有两阶段方案”；若要单独估计 Stage1 初始化的影响，还需要学习率匹配的对照。这是解释边界，不是本次实施的额外前置实验。

## 已核对的源码依据

- `../samsone356m_mesh_l14_28x2_stage2/model.py:90`：当前 build 先用发布权重构造，安装 MeSH 后调用 `restore_stage1`。
- `../samsone356m_mesh_l14_28x2_stage2/stage1_source.py:11`：强制 schema451 / 原 route / 最终23086 / 两轮完整合同，并 strict 恢复全部已学模型状态。
- `../samsone356m_mesh_l14_28x2/model.py:90`：已有原发布 strict 初始化后安装新 routers 的构造流程，可作为新初始化实现母本。
- `../samsone356m_mesh_l14_28x2/contract.py:22`：原版 router bias、三组 Stage1 LR、共同起点和调度公式。
- `../samsone356m_mesh_l14_28x2_stage2/data.py`、`optimization.py`、`train.py`：封存 S2 reader、microbatch 均值 CE、无丢尾两轮采样及完整恢复控制流。
- `../samsone356m_stage2_compare_eval/runtime.py:18`：旧 evaluator 锁定454/455对应合同，并明确拒绝 initialization 等于发布 SHA；新训练产物不能仅替换旧评测路径。

## 初始化及架构

唯一默认模型来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt
```

固定发布 SHA256：`8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。

1. CPU 准入及计算节点加载均核发布文件 bytes/SHA，加载前后重核；使用已有严格 loader 检查完整 tensor 库存、shape、dtype、finite 和 tied aliases。
2. 完整继承 Whisper/pooler、Projector、SEP、32层 LM、FinalNorm 和绑定 embedding/head；BF16 来源转 FP32 后逐值核对。
3. 加载完成后安装原版 MeSH，保留原有 Parameter 对象、原权重和绑定关系。仅新增六个独立 `Linear(960,5,bias=True)`，共28830参数、12张量。
4. 新建 routers 时隔离 CPU RNG，全部 weight=0，bias 使用下表。只在首次初始化时应用；完整恢复时继承 checkpoint 的学得 routers，不重新置零。

| router | bias，按 m0～m4 |
| --- | --- |
| write_pre | [0,5,0,0,0] |
| read_pre | [0,4.8,-2.5,-2.5,-2.5] |
| write_0 | [0,0,5,0,0] |
| read_0 | [0,4.8,1.85,-2,-2] |
| write_1 | [0,0,0,5,0] |
| read_final | [-0.5,-0.5,4,1.5,-0.5] |

架构保持32物理层、47次逻辑执行：L1–13 → 共享L14–28两遍 → L29–32 → FinalNorm/head一次。hidden960、FF2560、15:5 GQA、34111绑定词表和原 RoPE 保持。

五槽 memory 每完整 forward 重建：m0 为 Prelude 前完整多模态 embedding，其余零；全部加性可写。Prelude 的 query/value 使用 Prelude 输出，循环 query 使用对应 Core 输入、write value 使用 Core 输出。完整反传，无循环平均或 detach。禁 KV cache / activation checkpoint，不新增 LoRA、gate、Norm 或辅助 loss。

## S2 数据、训练预算与学习率

数据默认：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2
```

完整复用现有 seal、train.json、selection、TSV、audio_path_map、audio_audit 元数据。按 sample_key 使用原录音；保留题面、选项顺序、gold 和全部封存行，不重新筛选或改变目标。

原生小写/ASCII/prune 及精确 ` answer: ` 保持。序列为 SEP / audio50 / SEP / prompt / 完整直接答案 / EOS0，仅答案和 EOS 监督；PAD/EOS0 用 mask 区分。动态右 padding、上下文8192、max_tokens=None、禁止截断；不沿用旧500上限，也不引入 Stage1 CoT 目标。

固定2epochs、seed1234、8GPU × micro4 × GA4 = GBS128。每轮 randperm(seed+epoch)，无放回、不补齐、不丢尾、不跨轮拼尾；由实际 seal 行数 N 计算：

```text
steps_per_epoch = ceil(N/128)
total_steps = 2 * steps_per_epoch
warmup_steps = ceil(total_steps * 0.05)
```

若 N 仍为272824：2132步/轮、4264总步、214 warmup、每轮尾56条；每rank7条分micro4+3，实际GA2。两轮总曝光545648。

| 参数类别 | 首次实际更新 | warmup最后一次更新 | 最后实际更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| LM32 / FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| 六 routers | 1e-6 | 1e-4 | 1e-5 |

沿用 Stage1 的共同起点1e-6、ceil5% linear warmup＋cosine、终值为各峰值10%，跨两轮连续不重启。按 S2 的实际总更新数重算曲线；不搬用 Stage1 的23086总步或1155 warmup，不把 Stage2 曲线整体乘倍率。

保留五具名 AdamW 组：Projector decay/no-decay、LM decay/no-decay、router。betas(.9,.999)、eps1e-8、foreach/fused=False；Projector/LM矩阵WD.01、Norm/bias/router WD0。GA/DDP后一次 global clip1，非有限明确失败。loss保持各rank-local micro有效目标token均值，再平均实际micro及活跃rank；空rank零贡献，不改为整update全局token均值。

全 FP32 参数/激活/梯度/moments，dropout0/noAMP/noTF32/noScaler。Whisper/pooler eval、SEP和绑定 embedding/head 冻结；Projector、LM32/FinalNorm、routers 从首步训练。

## 隔离实现范围

拟新增包：`code/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released/`。

拟新增入口：`code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_3090.sh`。

拟 route：`samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1`；拟独立schema457、stage=`MESH_STAGE2_FROM_RELEASED`。本地当前45x合同未发现457，实施前再查重。

| 文件或部分 | 计划改动 |
| --- | --- |
| contract.py | 发布初始化身份、S2格式、Stage1 LR、新route/schema及明确fresh router配方；删除对Stage1来源合同的运行时依赖 |
| model.py / initialization.py | 采用Stage1发布构造方式，严格加载后安装MeSH；不调用restore_stage1，不访问23086来源 |
| preflight.py | 只接收发布初始化checkpoint及可选本路线resume；initialization直接记录发布identity，不伪造Stage1 transfer/base_initialization语义 |
| checkpoint.py / train.py | 新stage/schema、来源绑定；保留具名Adam、LR、各rank RNG、游标和训练更新数学 |
| data.py / recurrent.py / optimization.py / smoke.py | 隔离复制Stage2对应实现，数据/循环/归约/最长探针算法保持；LR从新合同读取 |
| staging.py / run.sh / 外层入口 | 私有目录前缀及清理守卫一致替换，新job/log/output/index namespace |
| README / sync_files / parent_sources / tests | 精确同步清单、原文件保护、新来源和LR/恢复/入口验收 |

原Stage1、原版/激进Stage2、baseline和现有评测源码保持；不提供可能误改旧路线默认值的共享开关。

保留 pdgpu-3090 / 8GPU / 64CPU / 256G / 1node、原容器及 mellow_c8204d8 / Transformers4.54.1。CPU准入后一次vc；check-args纯预览、preflight-only只CPU。正式作业内保留最长S2序列actualmicro4/GA4两次临时更新，覆盖Adam moments后精确还原模型/RNG，不消费正式步。

CPU仅核封存metadata/text，不再做全库音频stat/hash/decode/时长审计；节点按封存stat检查和后台复制raw bytes，共享音频立即训练，复制完整后optimizer边界全rank切换。SoundFile FP32每声道16k→mono→首30秒/右补480000→Whisper50；退出先回收线程再owner/token清理。一份私有tmpfs供两轮，raw容量加32GiB余量。

新输出在 `outputs/RSmol/<新route>/formal_<timestamp>/formal/`。完整恢复仅接受本新route/schema/recipe、原outer最新未完成checkpoint，恢复全部模型/学得routers、五组Adam moments、nextLR、游标和每rank RNG；拒绝451/454/456等其他路线。checkpoint节奏保留每1000及warmup/轮边界/最终更新；历史N时214/1000/2000/2132/3000/4000/4264，保留三关键点及最近两普通。

## 实施顺序与验收

1. 先封存原Stage1、Stage2、共享依赖及入口摘要，隔离复制训练设施；完成发布strict初始化、fresh routers、S2 reader和Stage1 LR合同。
2. 核对原发布所有继承tensor和Parameter/tie、六router精确初值、仅新增28830参数、新optimizer为空/step0；错误发布SHA、训练payload、缺键/shape/dtype/finite/alias错误均拒绝。证明不读取项目Stage1 checkpoint、训练manifest或旧staging。
3. 比较新路线与原Stage1在相同发布模型、相同输入下的初始forward/梯度；独立五槽公式核query/value、47层轨迹、全32层/projector/router梯度、因果与答案/EOS mask。
4. 复用实际封存S2小fixture/完整tokenizer/真实小WAV，核原录音映射、目标>500保留、8192超限拒绝；新旧Stage2题序/token/response mask及两轮样本窗口一致。
5. 独立验证全部S2更新位置的三组LR，首1e-6、warmup峰值、末峰值10%、跨epoch连续及尾批实际GA；验证原micro均值CE目标。
6. 真实双进程CPU Gloo小规模两轮，含不等目标长度、空rank尾批；轮内和轮边界中断后核模型/具名Adam/RNG/游标恢复。检查新旧schema互拒、错moment/LR/inventory拒绝、恢复不reset routers、最长探针精确还原。
7. Bash真实入口配mock vc核预览、CPU失败零提交/仅CPU零提交/成功只一次八卡、参数转发、tmpfs前缀/owner/线程回收及失败清理；核旧源码摘要、Python3.10/Bash/同步清单。

仅完成上述本地验收后交付可运行入口和用户GitHub同步命令。生产发布权重、完整音频、CUDA/NCCL显存吞吐及收敛由远程实际运行验证；不把小fixture或SUBMITTED称为生产PASS。最终训练完成需精确2N覆盖、动态总步、冻结保持、最终完整checkpoint重读逐值一致和training_report PASS/TRAINING_PASS。

## 后续结果比较

训练完成后沿用当前Stage2的MMAU1000、MMAR1000、ADQA3000原始生成协议：FP32/batch1/原生题面/max100/EOS0、MeSH无cache完整prefix重算；两官方任务原始文本交原scorer，ADQA沿v3完整分母。

新schema及“initialization直接为发布权重”的语义需要隔离适配loader/注册，旧Stage2 evaluator会正确拒绝直接替换路径。实际最终产物路径尚未生成，不登记任何预期run为已完成。评测接入按目标明确交付，保留旧454/455结果和协议身份。

上述为调研阶段边界。后续已按用户授权实施训练版本；实际交付状态以 README.md 和 validation/delivery 报告为准。
