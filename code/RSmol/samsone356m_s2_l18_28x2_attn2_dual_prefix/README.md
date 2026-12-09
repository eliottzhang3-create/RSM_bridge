# Samsone356M S2：L18～28大圈两轮＋L8～17/L29～31 attention两次

独立路线`samsone356m_s2_l18_28x2_attn2_dual_prefix`。训练/初始化/数据/恢复基础来自`samsone356m_s2_l18_28x3_delta_reentry_sigmoid0`，融合`samsone356m_s2_layer_attn2_suffix_kv_gate_m2`层内attention结构；从工作区已有隔离融合包复制后，严格调整为本次确认的13个层内循环层。Windows本地只维护代码，用户经GitHub同步至远程Linux；生产权重、封存S2、音频和GPU执行均在远程。两条母本、已有融合包及依赖的修改前摘要见`parent_sources.json`；原有实现和共享vendor均不修改。

## 模型与执行顺序

完整strict加载`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，逐tensor转FP32后安装适配器。保留32个独立物理层、hidden960/MLP2560/15:5 GQA/原RoPE/34111裁剪词表与embedding-head绑定；完整本地配置/BPE用于构造，不下载基础模型权重覆盖Samsone。

本文层号从1开始，代码使用0-indexed：

```text
L1～7：完整序列单遍
L8～17：每层先main attention，再仅对音频后文本执行inner attention，最后一次FFN
L18～28：大圈g1，完整序列，每层一次attention与FFN
        取首轮音频出口与各层首轮MAIN音频KV
        U2=U1+sigmoid(beta2)*RMSNorm(W*(Y1-U1))+e2，仅针对音频后的全部文本
L18～28：大圈g2，仅文本，复用首轮音频KV；每层一次attention与FFN
        concat(首轮音频出口,第二轮文本出口)
L29～31：每层先main attention，再仅对冒号后空格与Answer执行inner attention，最后一次FFN
L32：完整序列单遍
一次final norm → lm_head → 完整答案/EOS监督
```

大圈两轮指首轮＋一次回环，先完整走L18→28再重入L18→28。层内循环仅L8～17与L29～31，共13层，与大圈没有重叠。整体56次attention、43次FFN和一次final norm；内层attention之间没有FFN。

## 两类内层Prefix及已确认的答案边界

这里的CA使用原Llama self-attention和冻结Prefix KV实现，保持标准因果注意力。

| 内部循环层（1-indexed） | 冻结Prefix | 第二次attention处理 |
|---|---|---|
| L8～17 | SEP/audio50/SEP，共52位 | Question＋Options＋answer cue＋答案/EOS |
| L29～31 | 音频＋Question＋Options＋answer cue截至冒号 | 冒号后的原生提示空格＋答案/EOS |

用户明确确认晚层从冒号后的原生提示空格开始，这个prompt位置负责预测第一个答案字母；它仍label=-100，只有完整实际答案与EOS受监督。根据原生完整prompt的offset切分最后追加的` answer: `，切点在最后冒号之后；必须验证末尾恰好一个原生空格token且拼回IDs完全一致，不按文本中任意冒号或gold正文猜边界。Question/Options之间无需另行切分。

每次层访问先Z=X+Attn_main(input_norm(X))，再仅更新指定区间R：

```text
Z2_R = Z_R + sigmoid(alpha_l_g) * Attn_inner(input_norm(Z_R) | current_prefix_KV)
Z2   = concat(Z_prefix, Z2_R)
Y    = Z2 + FFN_main(post_attention_norm(Z2))
```

门控乘o_proj后尚未加残差的attention分支，仅加一次输入残差。使用原冻结input/post-attention RMSNorm；晚层非答案Prefix仅跳过额外内层attention，正常main attention与FFN仍执行。13个层内循环层各有独立[1,1,960]门控，logit全-2/effective sigmoid约0.1192029。

## 大圈回环与各层KV来源

A=[SEP,Audio50,SEP]；R=全部文本。U1为L17出口的R，Y1为大圈g1经L28后R：

```text
Delta1 = Y1-U1
U2 = U1+sigmoid(beta2)*RMSNorm(Linear(Delta1))+e2
Y2 = 大圈g2(U2 | 各层首轮MAIN音频KV)
core_exit = concat(g1经L28后的A出口,Y2)
```

共享W960×960无bias初始化单位阵；新增回环RMSNorm gamma1/eps1e-5；一份beta logit与步数嵌入各[1,1,1,960]，分别初始化0/effective0.5和0。没有第三轮参数、出口alpha或首末输出混合。

每层大圈g2 MAIN attention的音频KV来自该物理层g1 MAIN attention、已经RoPE的前52位；不包含首轮Question/Options。L8～17的inner Prefix来自本层primary的前52位。L29～31在大圈第二轮完成后才执行，其inner Prefix来自本层当前primary attention的音频、Question、Options和截至冒号的KV，不能借用别层或大圈首轮的文本KV。

每个attention都新建一次更新容器，拼接后KV总宽始终L，不能累加首遍Suffix KV。切片clone保留autograd，训练不detach/no_grad；缓存只读，不在模型对象上保留图、tensor缓存或跨batch状态。固定KV表示本次循环内只读复用，梯度仍能通过；音频正常跨物理层演化。观察器仅供显式测试，生产不存完整attention矩阵或KV副本到报告。

## LoRA与可训练参数

每条路径都使用Base＋当前唯一LoRA，不叠加primary与outer/inner增量：

| 执行路径 | Attention bank | 配置 |
|---|---|---|
| g1 MAIN | primary | r16/alpha32/dropout0 |
| g2 MAIN | outer_g2 | r16/alpha32/dropout0 |
| L8～17/L29～31第二次attention | inner | r8/alpha16/dropout0.05 |

全32层primary覆盖q/k/v/o/gate/up/down；core11的outer_g2同样覆盖七投影。13个inner层各自只覆盖q/k/v/o，不注册core内部inner或未使用参数。FFN在core11有primary/outer_g2两组，其余层只有primary。所有A Kaiming、B全0。

为保持primary初始化可比，保留母本W构造及两份旧rank8 A的临时参考抽样顺序；临时张量立即释放不注册。新增outer16/inner8在fork CPU RNG内初始化，不改变primary或安装后全局CPU RNG；实际rank16/8的小几何也核验。新outer和inner参数独立，无共享bank对象。

| 可训练组成 | 参数量 |
|---|---:|
| 全32层primary LoRA | 8,683,520 |
| core11 outer_g2 LoRA | 2,984,960 |
| 13个inner attention路径LoRA | 665,600 |
| W/RMSNorm/一beta/一步数嵌入 | 924,480 |
| 13份inner gate | 12,480 |
| 原projector全量 | 1,292,160 |
| 总计 | **14,563,200** |

冻结原底座矩阵/所有原norm、final norm、Whisper/pooler、SEP、embedding/绑定head；projector全部参数含LayerNorm训练，保持dropout0.5。新增回环W/RMSNorm/beta/e及inner gates训练。只有音频encoder可no_grad，projector和全部Transformer图保持；音频编码和projector每样本只执行一次。

## Batch、RoPE与监督

```text
[固定52位SEP/audio/SEP] [Question+Options+answer: 左填充] [原生提示空格+完整答案/EOS 右填充]
```

两边界在batch内统一：音频后位置52和answer_prefix_length=52+max_context_len。上下文pad位于音频之后，原有效token顺序不变；每条真实序列position_ids=(mask.cumsum(-1)-1).clamp_min(0)，排除所有pad，嵌套路径直接切同一首遍位置/RoPE。物理cache_position是对应全序列切片的物理索引，不能按轮次数增加偏移。

所有路径保持标准因果，Question不能看Options，prompt/早期答案不能看未来gold。有效query屏蔽所有pad key；pad query仅看自身dummy避免全掩码softmax，每层main残差、inner残差、FFN出口、回环入口及final norm后置零。真实单样本全流≤500，三段pad总宽独立≤1000，不截断。

封存`data/Mizar/s2_samsone_paths_filtered_v2`原StrongAC直接答案＋AVQA、原S2 schema/选项序/原规范化/完整原BPE/原音频映射保持。完整答案如`a) <option>`加恰好一次EOS0，其他labels=-100，EOS/PAD同0按mask区分。head仅监督前驱位置计算完整34111词表CE，micro监督token mean→实际GA mean→活跃rank mean。无CoT补库、补样、丢尾；空rank显式零贡献。

## 训练配置与恢复

8×pdgpu-3090/64CPU/256G/1node；原镜像/mellow_c8204d8/Transformers4.54.1；micro2×GA4×8=GBS64，2epochs/seed1234；全FP32参数/前向/梯度/AdamW moments，无AMP/TF32/GradScaler/activation checkpoint。Audio沿用SoundFile各声道16k→mono→首30s或右补480000→Whisper50。

| 组 | LR | weight decay |
|---|---|---:|
| projector | 首次2e-5，全程cosine至最后2e-6，无warmup | .01 |
| projector norm/bias | 同projector | 0 |
| LoRA与回环W | 首次1e-6，ceil5% warmup至1e-4，再cosine至最后1e-5 | .01 |
| 新增norm/beta/e/inner gates | 同其他可训练参数 | 0 |

AdamW betas(.9,.999)/eps1e-8，所有可训练参数唯一入组，归约后clip norm1。4组LR逐update与母本对应组相同。N按seal计算；若272824则4263步/轮、总8526/warmup427、尾56，半轮保存2132/4263/6395/8526、keep4。

保留CPU seal/stat/token准入，不全库音频解码/hash。shared-first后台去重原字节tmpfs staging，全量唯一原音频＋32GiB余量，全部完成后在update边界切换；producer回收后owner清理。独立前缀`samsone_s2_dual_prefix_attn2_356m_`。

route/output/index为`samsone356m_s2_l18_28x2_attn2_dual_prefix_fp32_2epochs_gbs64_v1`，log独立。schema11绑定精确层范围/56次attention轨迹/独立bank/13门控/两Prefix范围/冒号后空格边界；完整模型/projector/适配器、具名AdamW/moments、LR/游标/各rank RNG和代码/数据/初始化/环境合同全部保存。拒绝旧schema6/8/9/10或其他路线，首次从原发布模型重新训练，不拿旧checkpoint改装续训。恢复仅同路线同合同原outer root最新完整未完成checkpoint，metrics先备份再回退。

`dual_prefix_diagnostics_rank0_last_micro`记录56attention/43FFN/11音频缓存、13路径各gate和有效token输入/分支/更新RMS、外圈beta与delta/RMS/W偏离单位阵。它是rank0最后micro的局部统计，非全局平均。

## 同步和提交

本地仓库根目录由用户审阅并提交推送：

```bash
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l18_28x2_attn2_dual_prefix/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M two-pass core and dual-prefix attention training"
git push
```

远程RSLAM根目录同步并提交，先CPU完整准入后一次8卡vc：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh
```

预览不读资产、不提交；preflight-only只CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh --preflight-only
```

恢复只传本路线原outer root下最新完整checkpoint；RUN/STEP替换为实际值，首次不传resume：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x2_attn2_dual_prefix_fp32_2epochs_gbs64_v1/formal_RUN/formal/checkpoints/model--step-STEP.ckpt
```

## 验收范围

离线入口`tests/validate_samsone356m_dual_prefix_attn2.py`，28项测试和交付结果在`audit_reports/samsone356m_dual_prefix_attn2_{validation,delivery}.json`。覆盖独立显式有效矩阵/QKV/RoPE/因果softmax/残差/FFN/outer delta公式及所有可训练梯度；真实960维15:5GQA/MLP2560/分离core与upper适配器/projector/回环反向、生产meta库存、primary/global RNG对齐母本；56attention/43FFN/原位置/一次final norm/精确无重叠层范围、独立缓存长度/只读/梯度，错误跨层Prefix与detach负对照；晚层首字母预测空格参与、batch-vs-single/因果/pad扰动、完整原BPE/EOS/长分段宽度/音频一次、schema11和错误bank/gate/frozen/LR拒绝、LR全曲线/精确尾批/CPU准入/Bash预览单次提交和owner清理。

两个真实Gloo CPU进程跑生产trainer两轮、含空rank尾批，比较连续与轮内/轮边界恢复后的完整模型、AdamW、scheduler、游标及每rank Python/NumPy/Torch RNG。真实小native32/Whisper4、完整原BPE/真实WAV前端；合成mel/S2、生产初始化准入和GPU/vc/conda为明确夹具。CPU验收不代表远程生产checkpoint/CUDA/NCCL/3090显存吞吐、收敛或真实评分通过。后续生成评测需要schema11双Prefix专用适配；旧schema6/8/9/10评测器不能直接使用。
