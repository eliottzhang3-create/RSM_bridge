# Samsone356M S2：17层内 Suffix attention 两遍与 sigmoid(-2) 门控

独立路线 `samsone356m_s2_layer_attn2_suffix_kv_gate_m2`，从 `samsone356m_s2_singlepass_lora_baseline` 复制隔离，复用原循环路线的可微单次更新 PrefixSlot 设计。本地 Windows 只维护代码，通过 GitHub 同步至远程 Linux；权重、S2封存数据、音频和正式训练均在服务器。`parent_sources.json` 绑定复制前的来源摘要，已有训练/评测和共享 vendor 不修改。

## 初始化与层内计算

完整 strict 加载 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，逐tensor转FP32后安装适配器。完整本地配置/BPE用于构造，不下载基础模型权重覆盖Samsone。保留32个不同物理层、hidden960、MLP2560、15:5 GQA、原生RoPE、34111裁剪词表和embedding/head绑定。

选中层1-indexed为 **10、13、14、15、17、18、19、22～31**，共17层；0-indexed为 **9、12、13、14、16、17、18、21～30**。其余15层正常单遍。每层FFN仅一次，整体49次attention、32次FFN、一次final norm。

设完整层输入为X=[Xp,Xs]，N1/N2为原有input/post-attention RMSNorm，P为batch统一Prefix物理宽：

```text
首遍全部token：
  A1 = Attention_primary(N1(X))
  Z  = X + A1
  Cp = 本层首遍 post-RoPE K/V 的 [:P]，保留计算图

仅选中层额外执行：
  A2s = Attention_attn_t2(N1(Zs), KV=[Cp, second_suffix_KV])
  Z2s = Zs + sigmoid(alpha_l) * A2s
  Z2  = concat(Zp, Z2s)

最后执行一次：
  Y = Z2 + FFN_primary(N2(Z2))
```

第二遍输入是第一次attention加完正常残差后的Suffix。门控乘的是第二次attention经o_proj后的原始分支输出，之后只加一次输入残差。两遍attention之间没有FFN，没有回环投影、额外RMSNorm或步数嵌入。

## 适配器与可训练参数

| 位置 | 配置 | 参数量 |
|---|---|---:|
| 全32层primary LoRA | q/k/v/o/gate/up/down，r16/alpha32/dropout0 | 8,683,520 |
| 选中17层第二遍attention LoRA | q/k/v/o，独立attn_t2，r8/alpha16/dropout0.05 | 870,400 |
| 选中17层门控 | 每层独立[1,1,960]，logit=-2，sigmoid约0.1192029 | 16,320 |
| 原projector全量 | 包括LayerNorm，原dropout0.5 | 1,292,160 |
| 总计 | 原底座全部冻结 | **10,862,400** |

所有LoRA的A为Kaiming、B为全零。先按baseline相同的临时参考抽样顺序构造全部primary，再在fork CPU RNG内初始化新attention bank；全部primary和安装后的全局CPU RNG与baseline逐值一致，新增bank不改变它们。临时抽样张量不注册、不保留，不进入模型/optimizer/checkpoint。

原32层基础矩阵及两个RMSNorm、final norm、embedding/绑定head、Whisper/pooler、SEP均冻结，原Parameter对象和tie保持。只有LoRA、projector及门控训练。缓存固定不意味着stop-gradient，严禁detach或把projector/Transformer放在no_grad中。初始sigmoid门控非零，即使第二组LoRA B0，冻结的attention基础分支仍参与Suffix更新；本路线初始输出不等于单遍baseline。

## 切分、KV与位置

Prefix=`SEP + audio50 + SEP + Question`；Suffix=`Options + answer cue + 完整teacher-forced答案 + EOS`。保留封存S2原规范化、选项顺序、完整prompt一次BPE/offset切分和IDs拼回核验。

整个Prefix左填充，Suffix右填充；所有样本Options物理起点P相同。完整position_ids为`(mask.cumsum(-1)-1).clamp_min(0)`，排除各样本左pad。第二遍直接复用首遍`position_ids[:, P:]`和对应RoPE cos/sin；物理cache_position仍为`P..L-1`，不按“新增一轮token”偏移。

每个选中层首次attention只切取本层Prefix post-RoPE KV并clone，clone保留autograd。第二遍新建仅含该Prefix的容器，拼入本轮Suffix KV，最终KV长度始终L。每个容器仅允许一次update，不包含首遍Suffix，不跨层、跨batch或跨forward保留缓存。

标准因果：有效Prefix全部可见，Suffix只看本位置及之前的Suffix。没有双向Options或未来答案泄漏。pad key屏蔽；pad query使用自身dummy避免全掩码softmax，每层及两次attention残差后的pad状态归零。真实流上限500、分段填充批宽上限1000分别保护，不截断。完整答案文本如`a) <option>`加恰好一次EOS0监督，全34111词表CE；其余label=-100，EOS/PAD同0以mask区分。

## 训练与恢复

| 设置 | 值 |
|---|---|
| 数据 | `data/Mizar/s2_samsone_paths_filtered_v2`，原StrongAC直接答案＋AVQA |
| 资源 | pdgpu-3090，8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8 |
| 批量/周期 | micro2 × GA4 × 8 = GBS64，2epochs，seed1234 |
| 精度 | 全FP32，无AMP/TF32/GradScaler/activation checkpoint |
| projector LR | 首次2e-5，全程cosine至最后2e-6，无warmup |
| LoRA和门控LR | 首次1e-6，ceil5% warmup到1e-4，再cosine至最后1e-5 |
| 优化器 | AdamW betas(.9,.999)/eps1e-8，归约后可训练参数clip1 |
| weight decay | 矩阵.01，projector norm/bias及门控0 |

4个非空参数组projector/projector_no_decay/other/no_decay，每个Parameter只进入一次。LR与baseline及原delta路线对应曲线逐update相同。监督token mean→实际GA mean→活跃rank mean；尾批无补样或丢弃，空rank显式零贡献。N按seal计算；若272824行，则4263步/轮、共8526步、warmup427、尾批56；半轮保存2132/4263/6395/8526、keep4。

音频每条一次编码/投影，SoundFile各声道16k→mono→首30秒或右补480000→Whisper50。CPU准入只seal/stat/tokens，不全库音频解码或内容hash。保留shared-first后台去重原字节tmpfs staging，全量唯一原音频＋32GiB余量，全部复制成功后在更新边界切换；producer回收后按owner token清理。独立前缀`samsone_s2_layer_attn2_356m_`。

新route为`samsone356m_s2_layer_attn2_suffix_kv_gate_m2_fp32_2epochs_gbs64_v1`，独立output/index/log。schema8保存完整原模型、projector、两类LoRA、17个门控、具名AdamW/moments、分组LR、游标、各rank RNG及代码/数据/初始化/环境合同；不接受baseline schema7或其他循环路线。首次从原发布checkpoint重新训练；恢复仅接受同路线同合同原outer root最新完整未完成checkpoint，metrics先备份再回退。

metrics的`layer_attention_diagnostics_rank0_last_micro`记录49次attention/32次FFN、17层各自logit及sigmoid门控范围、第二遍输入/attention/门控更新的有效Suffix RMS。统计来自rank0最后micro，既不是全局平均，也不作为收敛保证。

## 同步与提交

本地仓库根目录先审阅变更，再由用户提交推送：

```bash
git add --pathspec-from-file=code/RSmol/samsone356m_s2_layer_attn2_suffix_kv_gate_m2/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M layer-local suffix attention recurrence"
git push
```

远程RSLAM仓库根目录同步后，执行训练入口；入口先CPU完整准入，成功后仅提交一次8卡作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh
```

参数预览不读资产、不提交；preflight-only读取远程资产做CPU准入，不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh --preflight-only
```

恢复传实际原outer root下最新完整checkpoint，`RUN`/`STEP`必须替换；首次不传resume：

```bash
bash code/RSmol/run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_layer_attn2_suffix_kv_gate_m2_fp32_2epochs_gbs64_v1/formal_RUN/formal/checkpoints/model--step-STEP.ckpt
```

## 验证范围

离线验收入口`tests/validate_samsone356m_layer_attn2.py`，报告`audit_reports/samsone356m_layer_attn2_{validation,delivery}.json`。25项CPU检查包含：独立显式qkv/RoPE/softmax/七投影/门控公式的输出与所有可训练梯度；关门控时原生32层与学得primary合并等价、开门控参与；primary/state/RNG与baseline对齐；缓存梯度/只读/新容器、49次attention/32次FFN/原位置、batch与单条/因果、真实960维15:5 GQA/MLP2560/projector反向、生产meta库存；完整答案EOS/音频一次/CPU准入/分组LR/坏checkpoint拒绝；两rank Gloo跑生产trainer及轮内/轮边界完整恢复、空rank尾批；实际Bash入口预览/单次vc/CPU失败零提交及owner清理。

真实小native32/Whisper4、完整原BPE及WAV前端；合成mel/S2、生产checkpoint准入和GPU/vc/conda为明确夹具。CPU测试不代表远程生产checkpoint、CUDA/NCCL、3090显存吞吐、收敛或真实评分通过。正式训练以远程最终training_report PASS/TRAINING_PASS及完整checkpoint为准；本路线后续生成评测需要专用schema8及层内双attention缓存适配。
