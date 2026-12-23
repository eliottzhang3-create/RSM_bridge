# MeSH L14–28 R2M5：选项正文末 token 的声学检索

从 `samsone356m_mesh_l14_28x2_acoustic_qnorm`（schema496）复制隔离，旧版不改。
本版 schema498 / `MESH_L14_28_ACOUSTIC_BODYLAST_QNORM_DIRECT_S2` / experiment_id `ACOUSTIC_BODYLAST_QNORM`。
唯一计算策略变化：每个选项只用正文最后一个有效 token 生成一个 Query，检索结果仅注入同一个位置。

当前入口已按用户要求原地改为：**从指定原498的step-214完整模型初始化，重新完整训练两个epoch**。架构、数据策略和全部训练超参数保持。

## Query 与注入位置

令 U1 为第一遍 Core 的直接输出（尚未经过该轮 MeSH Write/Read），X2 为原 MeSH Read 后的第二遍入口：

```text
p_i = last complete native BPE token containing a nonblank normalized BODY character of option i
q_i = Linear960→128(RMSNorm(U1[p_i]))
K = Linear384→128(F150)
V = Linear384→128(F150)
E_i = concat_heads(softmax(q_ih K_h^T / sqrt(32) + valid_audio_mask) V_h)
delta[p_i] = Linear128→960(E_i); delta[all other positions] = 0
Core2_input = original_X2 + delta
write_1 query = original_X2; value = Core2_output
read_final query = original_X2
```

只选择正文，不选择纯 `a)` 标签、尾部空白、Question、Audio、SEP、answer cue、真实答案或 padding。句末标点属于正文，可以成为末 token。
保持完整 BPE token：若一个 token 同时包含标签邻接字符与正文末字符，只要原有选项归属一致，就选完整 token，不拆分或重新分词。
不将末 token 的检索结果广播到前面的正文 token，也不新增选项间 attention。保留原因果结构；Query 路径不 detach。

位置由结构化 question/choices 和原 input 的字符归属，经过原生小写、空白、ASCII、重复符号归一化，再与完整 prompt 的 tokenizer offsets 对齐。
重复选项分别按原槽身份定位；正文内 `a)` 等字符串不被误当边界；定位不读取 gold。边界歧义报错并记录 sample_key，不静默猜测或改题。
若正文经原生归一化后没有非空白字符，该选项 `p_i=-1`，不产生 Query、不注入，样本及原 Generation CE 监督保留；不退回标签或正确答案。
即使一题四个正文都为空，仍保留训练样本，并通过零连接保证声学参数的梯度张量存在。

私有索引保留 `option_ids`，新增 `body_token_ids` / 四项 `body_end_positions`，collate 只选择非负末位置。
`index.json.body_last_audit` 按两轮记录 Query 总数、空正文数、无 Query 样本数及每题 Query 数直方图。正常四选项题每轮仅四个 Query。

## 保持的训练配方

32 个物理层、47 次逻辑调用：L1–13 → 共享 L14–28 两遍 → L29–32 → 一次 FinalNorm/head。五槽、六个原始 routers 及初始化 bias 不变。
第二遍 write_1/read_final 继续用**未注入的原 X2**生成 router 权重。
每段音频只编码一次冻结 Whisper Tiny：最后层 1500×384 同时走原 Pool30→50-token 原 Projector 路径及 masked Pool10→150 位置 K/V 路径。
新增声学位置不拼进 LM 上下文；真实长度 mask、末尾部分 bin 均值、独立音频段有效范围和原段顺序均复用母本。原生50路径及其 mask不变。
Whisper 自身上下文化仍可能受尾部 padding 影响；检索 mask 仅排除无效位置。当前 S2 为单录音，前端支持多段；不增加时间或分段位置编码。

4 heads×32，RMSNorm 在 hidden 轴用 FP32、eps1e-5，均无 bias/dropout。首次发布初始化时gamma全1、Q/K/V Xavier、O全零；当前运行完整继承step-214已学习的gamma/QKVO，不重新初始化。
新增参数仍为345024（含 gamma960），加六 router28830后相对发布累计373854；没有增加 memory slot、gate 或额外 loss。
O=0 时初始 logits/loss 和共有参数裁剪前梯度与496逐值相同；O 的梯度因 Query 范围改变而可能不同，后续训练轨迹相应不同。

默认初始化文件：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_015051626117189/formal/checkpoints/model--step-214.ckpt
```

先通过原配置构建完整32层/MeSH/声学架构，再严格加载完整FP32模型，包括LM、Projector、六routers、声学Q/K/V/O及gamma、Whisper/SEP/tied embedding等全部参数和buffer，逐tensor核值；保留共享Parameter与冻结策略。
构造过程修正：vendor以`no_init_weights()`建立原生模型，未赋值存储可能含NaN。先验证并strict载入checkpoint中的原生全部tensor，逐值核验后再安装MeSH，最后strict覆盖含已学routers/声学模块的完整模型。原`install`中的继承值/Parameter对象检查保持；不会比较或使用未赋值占位内容，也不会接受source的NaN/Inf。
发布LM配置的`torch_dtype=bfloat16`会使config-only构造目标为BF16；当前在获取目标state/校验dtype/复制checkpoint之前先执行`model.float()`，随后严格载入FP32训练checkpoint，避免误拒绝或把已学FP32值先舍入到BF16。审计记录construction_dtypes和native_target_float32_before_load；错误分别报告type/shape及两端尺寸/dtype及两端类型/nonfinite，不再混成一个FP32错误。
`source_contract_498.json`固定原producer的schema498/step214/完整旧recipe/代码身份/发布来源SHA，拒绝496、错正文末策略、缺key/错shape-dtype/NaN/tied冲突/冻结摘要异常。
源checkpoint加载前后核bytes/SHA，CPU准入后GPU再次核源身份；源dataset seal必须与当前原S2一致。源码改变后的新code identity不冒充原producer。
源训练状态不恢复：新建空Adam、schedule从step0重新warmup/cosine、seed1234和新数据游标。新第一轮从原序第一题完整开始，新第二轮再按原策略重排。
源214步只作为初始化历史，新任务不会从step214计数，也不会只跑剩余步数。N272824时新任务仍完整4264步/545648条曝光，warmup214，最终文件仍按新任务步数命名。
只训练 Stage2，原 `data/Mizar/s2_samsone_paths_filtered_v2`，两 epoch、seed1234、8GPU×micro4×GA4=GBS128。
第一轮原序，第二轮逐题排列严格复用 T2/496 的 uniform24（含恒等），gold 按槽逆映射；正确正文和 EOS 监督不变。
原 manifest、音频及 seal 无需重建或改写；CPU 准入自动建立本版私有两视图索引，音频 staging 库存不翻倍。

| 参数 | 起始 LR | 峰值 LR | 最终 LR | WD |
| --- | --- | --- | --- | --- |
| Projector decay/no-decay | 1e-6 | 3e-5 | 3e-6 | .01/0 |
| LM32/FinalNorm decay/no-decay | 1e-6 | 5e-5 | 5e-6 | .01/0 |
| 六 routers | 1e-6 | 1e-4 | 1e-5 | 0 |
| 声学 Q/K/V/O | 1e-6 | 2e-4 | 2e-5 | .01 |
| 声学 RMSNorm gamma | 1e-6 | 2e-4 | 2e-5 | 0 |

七个具名 AdamW 组，betas(.9,.999)/eps1e-8/foreach-fusedFalse，5% linear warmup+cosine，统一 globalclip1。
动态总步数 2ceil(N/128)，历史 N272824 时为4264步、warmup214、每轮尾56。共有组及声学组的逐步 LR 均与496一致。
冻结 Whisper/pooler eval、SEP、绑定 embedding/head；原 Generation CE、实际 micro/活跃 rank 均值、FP32/dropout0/noAMP-TF32-Scaler/noKV/无激活 checkpoint 均不变。
首次发布初始化O=0时Q/K/V/gamma零任务梯度属于原架构预期；本轮O等参数继承源值。单个有效声学bin的Q/K/gamma梯度仍可保持为零。

## 提交与恢复

本地通过 GitHub 同步，清单及本地 Git 命令见 [交付说明](../samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_delivery/README.md)。远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_3090.sh
```

默认 pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。
`--check-args` 无资产纯预览；`--preflight-only` 完整 CPU 准入但零提交；正式入口在 CPU 成功后提交一次 vc。
CPU 只查封存 metadata/text，不扫描解码全库音频；GPU 最长两视图实际 micro4/GA4 两临时更新探针后还原 model/RNG/epoch。
shared-first 后台 raw staging，全部复制完成后在 optimizer 边界全 rank 切换；保留32GiB余量、owner-token及先回收线程再清理。

独立 route：`samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1`。
output/log/index_cache/job 与 `/dev/shm/samsone356m_acoustic_bodylast_qnorm_s2_<token>` 全部独立。
首次不传 `--resume-checkpoint`，默认step-214模型初始化已指定，自动创建新的 `formal_<timestamp>` 目录，保留原run。不要把源step-214文件作为resume。
只有这次新训练中断时，才使用其新outer内最新完整未完成快照：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

完整保存模型/已学声学gamma及QKVO/routers、七组Adam moments-nextLR、训练游标、各rank RNG和范围/正文末位置/重排/数据/代码/环境身份；恢复不重置O或gamma、不重抽排列。
**496与498参数形状相同，但语义和身份不同，禁止交叉恢复**；旧index也按正文末位置policy拒绝。
旧498发布初始化run与本次step214初始化run也因初始化recipe/源码/源文件身份不同而拒绝交叉fullresume。
本次改动只影响初始化合同及加载路径；训练数学、data/option_spans、前端、optimizer、train/checkpoint/smoke代码不变。CPU会按更新后代码身份自动建新index，不重建原manifest。
历史N的最终文件为 `formal/checkpoints/model--step-4264.ckpt`，实际以准入geometry为准；完成需2N曝光、冻结保持、最终完整checkpoint重读与training_report PASS/TRAINING_PASS。
本次交付训练；旧evaluator尚未登记498及该定位策略，评测需后续隔离适配。

## 本地验证

```powershell
python -B tests/validate_samsone356m_acoustic_bodylast_qnorm.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_acoustic_bodylast_qnorm_delivery.py
```

检查正文末字符与原BPE独立对齐、重复/标点/Unicode空正文/gold无关、两轮同位置稀疏注入/原X2 router入口/未来因果；继承独立RMSNorm/四头检索/完整MeSH方程及全梯度、native50/masked150/多段隔离、零O对495和496的一致性、七组完整LR、真实双Gloo33行两轮训练及轮内/轮边界model-Adam-RNG恢复。
新增step214模型继承检查覆盖完整tensor、非零routers/O及非1gamma、不重置RNG、空Adam及从1e-6重新起步，错误source/数据/shape/alias/frozen/race拒绝；双Gloo从继承模型重新两轮及新run完整恢复。
远程`inherited values changed`回归使用真实vendor HuggingFaceLM无预训练构造、完整tokenizer/34111剪枝及确定性NaN占位：先复现旧安装校验失败，再验证修正后安装前原生参数已逐值等于source、全模型最终严格继承且Parameter/tie/RNG保持；损坏source提前拒绝。保持原生层到MeSH的严格检查，不用equal_nan或跳过校验。
另完整执行真实`preflight.prepare→model.build→initialization.construct→vendor BF16构造→FP32全量加载→原生Whisper特征提取→实际forward`链；仅LM宽度和Projector输出宽度缩至16，Whisper Tiny四层384维及tokenizer/资产校验不替换。修复前已复现同名embedding错误并打印target BF16/source FP32，修复后CPU准入和前向通过、所有模型值与source逐值一致；另覆盖错误source embedding的shape/dtype/nonfinite分别报错。
使用真实tiny32/tokenizer/WAV/封存数据夹具；step214头部及不同于初值的模型tensor是明确构造夹具，未实际预训练214步，源optimizer/RNG刻意不可用以证明没有恢复。raw1500 encoder/features、构造器与conda/vc为明确夹具。另有真实Whisper Tiny结构+native feature extractor测试，使用随机权重。
报告：`audit_reports/samsone356m_acoustic_bodylast_qnorm_{validation,delivery}.json`；保护697份旧来源，检查源码身份稳定。
未读远程生产权重/完整真实音频，未执行CUDA/NCCL或真实vc；显存、吞吐、收敛与准确率待远程实测。
