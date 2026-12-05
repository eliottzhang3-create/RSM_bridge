# Samsone356M：按 LoopQwen gated_workspace 移植的统一序列循环方案

日期：2026-12-05。状态：用户已确认，本方案已实现并通过16项离线CPU验收；实际训练入口、验证与生产边界见README.md，生产GPU训练尚未执行。

## 1. 本次理解与参考范围

用户要求新增独立方法：完全按照本地 LoopQwen 的循环架构，不加入音频 encoder 中间层信息，不按模态分别处理循环状态。沿用 Samsone356M、L14～25 十二个物理层、总共三遍、所有原参数冻结。此前 frozen_adapter 的音频专用回注/文本专用 FFN/跨注意力不沿用到本方案。已有八卡 staging 和四卡 direct 路线保持。

“按照 LoopQwen”落实为其循环包装器和新增模块的数学结构移植；Samsone 原本的 Llama/SmolLM2 block、原 Whisper/projector、词表、原 mask/RoPE/原预处理继续使用。Qwen 的 GatedDeltaNet、Flash/MoE/Hyper-Connection 属于不同基座，不替换进 Samsone 原物理层，不加载 Qwen 权重。

主参考是本地 `C:/Xlance/assets/LoopQwen/loopedqwen/loopedqwen-main/looped_qwen38.py` 的 `LoopConfig(mode="gated_workspace")`。该目录同时有旧 Gate4 `anchor_reset` 和另一种 Flash/HC 结构；不能混用其公式。vLLM `layers.py` 的 PyTorch 表达用于核对公式，但该实现把训练后权重折叠成 buffer，不能直接作为训练参数使用。

主要代码定位：

| 参考 | 文件及起始行 |
|---|---|
| 模块默认配置 | `looped_qwen38.py:277` |
| LoRA 和 rank 条件缩放 | `looped_qwen38.py:342` |
| WorkspaceEntry | `looped_qwen38.py:428` |
| CrossPassMixer | `looped_qwen38.py:495` |
| 每层 mixer→原 block 顺序 | `looped_qwen38.py:564` |
| 冻结原模型、core/coda LoRA 安装 | `looped_qwen38.py:598` |
| LoRA target 选择，MLP 只有 up/down | `looped_qwen38.py:712` |
| 第一遍无 LoRA 的 frozen stem | `looped_qwen38.py:902` |
| 额外遍完整序列计算 | `looped_qwen38.py:988`、`:1085`、`:1141` |
| coda LoRA 开关和 T=1 参考 | `looped_qwen38.py:1042`、`:1257` |
| 可选推理 LoopCD | `looped_qwen38.py:1298` |
| 原训练 final-only 默认策略 | `train_loop.py:61`、`:536`、`:742` |
| PyTorch serving 公式对照 | `vllm_looped_qwen38/vllm_looped_qwen38/layers.py:237` |

本次读取的 LF SHA256，用于后续复制适配时固定来源：

```text
looped_qwen38.py
7a0cb5a0e6d1d751a003555f74ef5df54156d783a0e09d36479039c1a964d77f
train_loop.py
844cbf6937442d0bc6d9c63f55af18f94694607b0cb4d0e4cbf48197da7e74ff
vllm_looped_qwen38/vllm_looped_qwen38/layers.py
d861cbb513da48c9017335965c8a3d82378c0a973d724c01442e0fa7a16044b7
tests/test_v2_coding_and_speculative.py
ecdb719519f6327dc304cf623b4b0c8c20e010634771ed535e242857e03db100
LICENSE
653d377231bdc53f35d0e8a5b38047a45e31c7a580f566576483bc3b0cf96070
```

复制实质源码时保留 Jason Titus 的 MIT 许可证和适配说明。运行仍采用项目已有 PyTorch/Transformers 环境，不安装 MLX/vLLM 来训练 Samsone。

## 2. 完整序列统一循环

正常前端仍是冻结原 Whisper 最终输出→原50-token pooler→冻结原 projector→960维音频tokens，与原 SEP/text embedding 按原生格式拼接：

```text
[SEP] [audio50] [SEP] [prompt + 精确" answer: "] [answer] [EOS]
```

取消 Whisper 四层 hook/额外池化/层选择 head/外部记忆/Cross Attention。原 Whisper 内部仍正常执行自己的四层，只是不把中间输出旁路送给循环模块。

整个序列的状态统一记作 `[B,S,960]`。不在 decoder 中按 audio/text/SEP 切片分支；相同的 WorkspaceEntry、mixer 和 LoRA 应用于所有有效位置。SEP 和音频也正常回传上一遍状态，没有音频特定 projector/alpha，也没有 SEP 单独重置。跨模态交互继续通过原生因果 self-attention。

执行流程：

```text
正常多模态输入
  → 原 L1～13 → A（全序列 H13 anchor，冻结）
  → 原 L14～25，core LoRA OFF → M1（冻结，detach）

  → WorkspaceEntry(A,M1,p=2)
  → [每层 CrossPassMixer(当前状态,M1) → 原层 + core LoRA] ×12 → M2

  → WorkspaceEntry(A,M2,p=3)
  → [每层 CrossPassMixer(当前状态,M2) → 原层 + core LoRA] ×12 → M3

  → 原 L26～32 + coda LoRA
  → 原 final norm / tied head → 最终答案和 EOS loss
```

总计32物理层、56逻辑block。第一遍不调用 entry/mixer、不开 core LoRA；第二/三遍各一次 entry、各12次 mixer。正常 final-only 训练只执行一次 coda。coda/mixer/entry 读取整段序列，不区分模态。

这遵循 LoopQwen 原源码，取代旧 frozen_adapter 的“三遍都开 core LoRA”决定，仅适用于新方法，不改旧版本。

## 3. WorkspaceEntry：忠实线性入口，不增加 FFN

共享矩阵 `entry_a:[128,1920]`、`entry_b:[960,128]`；两个可训练 RMSNorm。对第 p=2/3 遍：

```text
ns = RMSNorm_s(M_previous)
na = RMSNorm_a(A)
s_hat = RMSMatch(ns, A)
delta = Linear_128_to_960(Linear_1920_to_128(concat(ns, na)))

X = A + tanh(g_state_eff) * (s_hat - A) + g_mix_eff * delta
```

两个 Linear 均无 bias，中间没有 SiLU/GELU/SwiGLU。只有 `g_state_eff` 用 tanh；`g_mix_eff` 直接使用原参数和，不额外套 tanh 或 sigmoid。

原版 per-token RMSMatch：

```text
src * sqrt(mean(ref^2,dim=-1,keepdim=True)+1e-6)
    / sqrt(mean(src^2,dim=-1,keepdim=True)+1e-6)
```

新增 RMSNorm 的 eps=1e-5、scale 初值1。entry_a 使用 N(0,1/sqrt(1920))，entry_b 使用 N(0,1e-3)。所有 entry gate base/pass/rem 初值0。以上尺度指标准差，不是方差。

## 4. CrossPassMixer：保留原 residual scaling

12个物理core层各有独立的 mixer，权重跨第二/三遍共享：

```text
u = RMSNorm_i(M_previous)
delta_i = B_i(A_i(u))          # 960→128→960，无bias/激活
X_mixed = X + delta_kappa_eff * X + gamma_eff * delta_i
X_next = 原 block_i(X_mixed)，该遍 core LoRA ON
```

记忆始终是上一遍最终 L25 全序列输出，同一额外遍的12层都读取它，不是上一遍同层输出。mixer 在原 block 之前。gamma、delta_kappa 均直接使用，不额外 tanh。delta_kappa 初值0，对应初始残差系数1；不把整个残差系数1作为直接衰减的参数。

mix_a 标准差1/sqrt(960)，mix_b 标准差1e-3；RMSNorm scale1；gamma/delta_kappa 及 pass/rem 项全部0。

RMSMatch只约束 entry 匹配支路的尺度。原版 raw g_mix/gamma/delta_kappa 没有硬有界保证，不额外声称它们能防止所有梯度增长；训练保留有限性检查和梯度裁剪，监测 entry/mixer/core 状态范数和有效门控值。

## 5. 遍次/剩余遍数条件

按原 `max_passes=8` 建立7行额外遍槽位，`per_pass_conditioning=True`，记录本次固定训练 T=3。两次额外遍索引：

| 人类遍号 | p_idx | rem_idx |
|---|---:|---:|
| 第2遍 | 0 | 1 |
| 第3遍 | 1 | 0 |

entry 的 g_state/g_mix、每层 mixer 的 gamma/delta_kappa 均使用：

```text
effective = shared_base + pass_table[p_idx] + remaining_table[rem_idx]
```

这些是静态可学习的通道向量，广播到全部batch/token，不是读取文本的逐token linear。固定三遍时只训练索引0/1，其他保留槽位没有任务梯度；不能声称保存8槽就已训练到8遍。后续推理保留原 T_max slot clamp 语义，但本计划不推荐未经训练的深度。

## 6. Core 和 coda LoRA

按 `routing_and_out` 在 Samsone 实际存在的投影上安装：

```text
self_attn.q_proj / k_proj / v_proj / o_proj
mlp.up_proj / down_proj
```

每层六个投影，**不包含 mlp.gate_proj**，这是原源码的精确 target 集，不沿用旧版本七投影。rank16、alpha32、scale2，无dropout。LoRA A 按原 N(0,1/sqrt(in_dim)) 初始化，B=0，不沿用旧 Kaiming 初始化。

core L14～25 共12层：第一遍旁路 LoRA；第二/三遍启用并共享A/B。每个投影还包含 rank16 维的两张 pass/rem 表：

```text
delta_y = 2 * B((A(x)) * (1 + pass_delta[p_idx] + rem_delta[rem_idx]))
y = W_frozen(x) + delta_y
```

core scale 表初值0。coda 使用原默认 rank16/coda_lora_layers12，并遵循 `min(12,len(coda))`，Samsone 实际 coda 仅L26～32七层，因此七层全部装同样六投影 LoRA；coda 没有 pass/rem 表，只执行一次。原 coda W 依旧冻结。

`T=1` 控制路径要禁用 core 和 coda LoRA，并绕过所有 entry/mixer；即使 adapter 已训练，也应回到原始 Samsone 单遍路径。

## 7. 梯度、初始化与训练范围

冻结全部原 Samsone 参数，包括Whisper、原projector、SEP、全部LM/norm、embedding/绑定head，只训练上述新 entry/mixer/LoRA/norm/条件表。初始权重从原发布356M checkpoint strict加载，不拿旧full/concat/adapted模型冒充原基座。

原前端+prelude+第一遍core均没有生效的新增参数，故 A/M1 可在 no_grad 中得到并detach。第二/三遍和coda必须保留计算图，M2不能detach；“原权重冻结”不等于把这些路径也包no_grad。相同core LoRA与mixer共享参数梯度按实际两次适配使用自然求和，不额外除2/3。

零初始化时 entry输出anchor、mixer输出当前状态、LoRA增量0，所以各遍core输出与第一遍一致。需要验收 T=1/2/3 初始化输出对原单遍的等价性，以及训练后 T=1 仍原单遍等价；不把这些当作现在已经验证。首步某些矩阵和条件表没有任务梯度是零初始化结构的正常结果，不能仅因梯度0判坏；后续gate/B打开后检查分支可学习性。

## 8. 新增参数解析库存

按 hidden960/MLP2560/GQA KV320，entry/mixer rank128，LoRA rank16，core12/coda7，max_passes8→7槽：

| 模块 | 计算 | 参数 |
|---|---|---:|
| WorkspaceEntry | 3×960×128 +2×960 +2×960 +4×7×960 | 399,360 |
| 12个 mixer | 12×(2×960×128 +960 +2×960 +4×7×960) | 3,306,240 |
| core六投影LoRA A/B | 12×16×(8×960 +2×320 +2×2560) | 2,580,480 |
| core LoRA pass/rem scales | 12×6×2×7×16 | 16,128 |
| 七层coda六投影LoRA A/B | 7×16×(8×960 +2×320 +2×2560) | 1,505,280 |
| **总新增/可训练** | | **7,807,488＝7.807488M** |
| **原参数可训练** | | **0** |

这是解析计算，现已用完整生产配置meta库存确认实际新增7,807,488；保留的未使用pass槽也计入总参数。若裁剪为max_passes3则会改变原槽位库存，本计划不采用这种简化。

## 9. 架构复现与训练配方的边界

本方法复现 LoopQwen 的 gated_workspace 架构，不声称复现其Qwen编码/CoT训练实验。原 train_loop.py 包含变深度采样、coding/retention数据、KL、可选MTP/DFlash；不自动搬入Samsone S2任务。

建议本次固定T3、只用最终遍答案+EOS原生CE。源码虽然Config有deep_supervision=True，实际trainer默认不开 `--multi-coda-ds`，pass_weights默认为final-only，因此一次coda与原默认监督方式一致。LoopCD是可选推理外推，原默认omega0；本路线先保持omega0。不新增MTP或DFlash头，不人为给Samsone附加不存在的Qwen原生模块。

为与现有Samsone实验比较，建议保留项目配方：只读封存S2 StrongAC直接答案+AVQA、3epochs、seed1234、FP32、统一新增参数maxLR1e-4/min5e-6、ceil5% warmup+cosine、矩阵WD.01及norm/gates/pass-scales WD0、clip1。原LoopQwen trainer给LoRA默认LR3e-5，这属于原训练配方而非架构；此处统一LR是明确的Samsone适配选择。

资源先沿用最近确认的八卡staging入口：8×3090、micro2、GA4、GBS64、64CPU/256G、原镜像/mellow_c8204d8，预计新route `samsone356m_s2_l14_25x3_loopedqwen_fp32_3epochs_gbs64_v1`。不在本计划改动已有八卡/四卡。后续如提供四卡direct入口，应同一模型定义、独立合同和4×micro2×GA8=GBS64。

原模型是Samsone356M而非Qwen，原音频前处理/格式不变；整个decoder全序列适配不意味着改变loss掩码：loss仍仅答案/EOS，音频和prompt不变成预测目标。

## 10. 实现与验收顺序

1. 新建独立训练包；只复制可复用的资产加载、native数据、精确shuffle/DDP、staging和完整checkpoint流程。保留来源MIT，记录与源码默认值的所有映射。已有路线保持原字节。
2. 按上述原公式写训练用PyTorch WorkspaceEntry/CrossPassMixer/条件LoRA。不得把vLLM serving buffer原样当训练模块；不得简化成旧FFN、删delta_kappa、把所有gate都tanh、增添gate_proj或首遍LoRA。
3. 安装到strict加载的原32层LM，保留原Parameter对象与tie。全序列forward不接受Whisper memory、不含模态切片；正常音频前端一次执行。
4. 验收56层轨迹、2次entry/24次mixer、首遍LoRA关闭、额外两遍开启、coda7层开启；零初始化/T1已训练对原单遍等价；完整因果与padding、SEP/audio同规则、无encoder中间hook。
5. 对公式做独立PyTorch显式计算对照；扰动gate和LoRA使路径非零后比较两份独立适配core梯度之和，验证M2未detach、第一遍全冻结。若采用重计算必须显式绑定每次pass/rem，避免共享可变上下文在backward重放时串遍。
6. 实际生产维meta参数库存7,807,488，原参数optimizer成员0，gate/pass表WD0，冻结state前后逐值不变；首步零梯度与后续打开分支分开验证。
7. CPU Gloo执行连续/轮内/轮边界完整恢复，保存全模型/所有条件表、具名AdamW/LR/游标/每rank RNG及新合同；拒绝旧frozen_adapter/concat/full checkpoint full-resume。
8. 交付独立README、sync_files与八卡提交入口。后续评测cache须56个逻辑槽，不复用物理32槽；训练先保持use_cache=False。生产checkpoint/3090显存吞吐和收敛要远程验证。

本计划确认后已落实训练模块与提交入口。交付状态及命令见README.md；未运行生产GPU，未自动stage/commit/push。
