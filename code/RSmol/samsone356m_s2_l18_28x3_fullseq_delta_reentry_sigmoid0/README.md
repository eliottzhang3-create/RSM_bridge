# Samsone356M S2：L18～28完整序列三遍 delta-reentry

独立路线 `samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0`，从 `samsone356m_s2_l18_28x3_delta_reentry_sigmoid0` 复制隔离。本地Windows只维护代码，通过GitHub中转至远程Linux；权重、封存S2、音频及正式训练在服务器。原Suffix循环、单遍baseline、层内双attention及已有评测/vendor保持。来源摘要在`parent_sources.json`。

## 完整序列与回环

从 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` 完整strict加载并逐tensor转FP32，再安装适配器。完整SmolLM2-360M配置/BPE只用于构造，不下载基础模型权重覆盖Samsone。保留32不同物理层、hidden960、MLP2560、15:5 GQA、原RoPE、34111裁剪词表和embedding/head绑定。

```text
完整输入 [SEP, Audio50, SEP, Question, Options, answer cue, 完整答案, EOS]
     ↓ layers[0..16] 单遍
     ↓ layers[17..27] 完整序列三遍，每遍均含Attention和FFN
     ↓ layers[28..31] 单遍
     ↓ 一次final norm → lm_head → 完整答案/EOS CE
```

共54次完整序列block调用。0-indexed循环17～27，对应1-indexed第18～28层；循环三遍的意思是首遍加两次额外前向。

U1为底层layers[0..16]的完整输出，Y1=F_primary(U1)。第二、三遍：

```text
Delta_(t-1) = Y_(t-1) - U_(t-1)
U_t = U_(t-1) + sigmoid(beta_t) * RMSNorm(Linear(Delta_(t-1))) + e_t
Y_t = F_loop_t(layers[17..27], U_t), t=2,3
```

U/Y均为[B,L,960]；共享Linear为无bias的960×960，W初始化单位矩阵。共享新增RMSNorm gamma1/eps1e-5；两个独立逐通道beta logits形状[2,1,1,960]初始化0，有效sigmoid0.5；两个步数嵌入同形状初始化0。残差累加在上一遍输入U，RMSNorm位于Linear之后，与母本公式保持。

第三遍完整Y3直接进入layers[28..31]，没有首遍Prefix拼接、出口门控或首末输出混合。Audio/Question也在每次回环中更新隐藏状态。没有语义Prefix/Suffix划分，不保存任何Prefix KV；每层每遍past_key_value=None/use_cache=False，全部Q/K/V由当前完整状态重新计算，不跨遍、batch或forward保留缓存。Whisper和projector每个样本仍仅计算一次，循环发生在LM隐藏状态上。

所有54次block调用均使用相同完整原序列position_ids和RoPE角度，不因遍数增加位置偏移。完整序列统一右填充，position_ids=(attention_mask.cumsum(-1)-1).clamp_min(0)。每遍均为标准因果注意力：Audio/Question仍不能看后面的Options/Answer；没有双向Options。有效query屏蔽pad key，pad query仅看自身dummy，每个block/回环入口/final norm后pad归零，保证batch与逐样本一致且无未来答案泄漏。

## 可训练参数与初始化可比性

全32层七投影`q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`都有一组primary LoRA：r16/alpha32/dropout0。循环11层的七投影额外有独立loop_t2/loop_t3：r8/alpha16/dropout0.05。每遍独占对应bank，不将primary和loop增量叠加；LoRA A Kaiming、B全0。

原32层基础矩阵及所有原norm、final norm、embedding/绑定head、Whisper/pooler、SEP均冻结。训练projector全量（含LayerNorm，保持dropout0.5）、全部LoRA和新增回环W/RMSNorm/beta/e。只有冻结音频encoder前向可no_grad，projector及整个LM计算图保持。

| 组成 | 可训练参数 |
|---|---:|
| 全32层primary LoRA | 8,683,520 |
| 循环11层loop_t2/t3 LoRA | 2,984,960 |
| 回环W/RMSNorm/两beta/两e | 926,400 |
| projector | 1,292,160 |
| 总计 | **13,887,040** |

母本构造与随机初始化顺序保持；所有初始state tensor及安装后CPU RNG与Suffix循环母本逐值一致，包括实际rank16/8的小几何核验。模型参数量相同，改变的是后两遍处理的token范围及KV重算方式、batch填充布局；完整序列版本会重算更多有效token，不称计算量匹配实验。初始有效beta非零，循环从开始参与，不等价于单遍baseline。训练dropout调用的张量形状不同，不声称两路线全过程随机mask一致。

## 原生数据与监督

继续使用只读封存`data/Mizar/s2_samsone_paths_filtered_v2`，原StrongAC直接答案＋AVQA，无补行、CoT或重新采样。保留原S2 schema/选项顺序/问题与答案一致性校验。直接使用原生QATextDataset产生的完整post_audio_tokens与response_mask，完整prompt不再按Question/Options做offset切分或分别tokenize；原生prompt/答案分开tokenize的方式和EOS拼接保持，因此有效token和监督目标与母本相同。

DataCollator输出text_ids/text_lengths/response_mask统一右pad，模型前面拼原learned SEP/audio50/SEP。音频50和两个SEP是结构化模态输入，不构成冻结循环上下文。真实全流上限500；右pad批宽就是batch实际最大完整长度，亦不超过500，不再使用分段pad的1000宽保护。禁止截断。完整S2答案如`a) <option>`加恰好一次EOS0监督；其余labels=-100。EOS与PAD同0，按有效mask区分。head仅监督前驱位置计算完整34111词表CE。

音频沿用SoundFile每声道16k→mono→首30秒或右补480000→Whisper50；每样本音频编码/投影一次。CPU准入只seal/stat/tokens，不全库解码或音频内容hash。保留shared-first后台去重原字节tmpfs staging，全量唯一音频＋32GiB余量，全部完成后在更新边界切换；producer回收后按owner清理。新前缀`samsone_s2_fullseq_delta_356m_l18_28x3_`。

## 训练配方、保存与恢复

| 配置 | 值 |
|---|---|
| 资源 | pdgpu-3090，8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8 |
| 批量/周期 | micro2×GA4×8=GBS64，2epochs，seed1234 |
| 精度 | 全FP32，无AMP/TF32/GradScaler/activation checkpoint |
| projector LR | 首次2e-5，无warmup，全程cosine到最后2e-6 |
| 其他可训练参数LR | 首次1e-6，ceil5% warmup到1e-4，再cosine到最后1e-5 |
| AdamW | betas(.9,.999)/eps1e-8，矩阵WD.01、norm/bias/beta/e WD0 |
| 梯度 | 全部可训练参数归约后clip norm1 |

4个非空group：projector/projector_no_decay/other/no_decay，唯一入组、冻结原值排除；每个update的对应组LR与母本相同。micro监督token mean→实际GA mean→活跃rank mean。尾批不补样、不丢弃，空rank显式零贡献；样本顺序和两轮覆盖保持。N按seal实际计算；若272824则4263步/轮、8526总步、warmup427、末批56；半轮保存2132/4263/6395/8526、保留4份。

独立route/output/index为`samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1`，默认outer root为该route下`formal_<timestamp>`，训练写`formal/`。log在`code/RSmol/log/samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0/`。

schema9保存完整模型/projector/三组LoRA/W/RMSNorm/beta/e、具名AdamW/moments、分组LR/游标/各rank RNG和代码/数据/初始化/环境合同。虽然初始state可逐值对应母本，仍拒绝Suffix schema6及其他route/checkpoint，防止错误续训。首次从原发布模型重新训练；恢复只能用同路线同合同原outer root最新完整未完成checkpoint，metrics先备份后回退。最终两轮覆盖/冻结值/完整checkpoint重读及staging完成才TRAINING_PASS。

`loop_diagnostics_rank0_last_micro`统计整个有效序列的初始/首遍/最终RMS、两遍delta/投影/归一化/门控更新RMS、beta logit/sigmoid范围、W偏离单位阵；同时记录sequence_width/valid_tokens/block_calls54/prefix_cache_layers0/use_cache=false。它是rank0最后micro的局部诊断，不是全局平均。

## 同步与提交命令

本地仓库根目录审阅后由用户提交推送：

```bash
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M full-sequence delta recurrence"
git push
```

远程RSLAM根目录同步并提交训练；先CPU完整准入，成功后只提交一次8卡3090作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_3090.sh
```

预览不读模型/数据不提交，preflight-only只做远程CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_3090.sh --preflight-only
```

恢复传本路线原outer root下最新完整checkpoint，RUN/STEP替换成实际值；首次不传resume：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1/formal_RUN/formal/checkpoints/model--step-STEP.ckpt
```

## 验证范围

离线入口`tests/validate_samsone356m_fullseq_delta_reentry.py`，结果与交付摘要在`audit_reports/samsone356m_fullseq_delta_reentry_{validation,delivery}.json`。25项检查覆盖独立显式七投影/原RoPE/因果softmax/完整delta回环的输出及所有可训练梯度、FP64回环公式、初始state和RNG逐值匹配母本、三bank/两beta各自影响、54次全序列/no-cache/一次final norm/三遍相同位置、全序列梯度和Audio/Question参与、batch-vs-single/right-pad dummy与pad扰动/未来答案不泄漏；真实960维15:5GQA/MLP2560/三bank/完整回环/projector反向、meta库存、完整原生BPE/EOS/音频一次/500长度拒绝、S2与tokenizer身份、分组LR全曲线/尾批、schema9错误合同拒绝、CPU准入、实际Bash预览/单次vc/CPU失败零提交、staging及owner清理。

两rank Gloo CPU运行生产trainer，两轮含空rank尾批，并比较连续、轮内恢复、轮边界恢复的完整模型/AdamW/scheduler/游标和各rank RNG。真实小native32/Whisper4、完整原BPE及WAV前端；合成mel/S2、生产checkpoint准入和GPU/vc/conda为明确夹具。本地CPU不代表远程生产checkpoint/CUDA/NCCL/3090显存吞吐、收敛或真实评分通过。后续生成评测需要schema9和完整序列三遍专用恢复/缓存实现，旧Suffix schema6评测器不能直接使用。
