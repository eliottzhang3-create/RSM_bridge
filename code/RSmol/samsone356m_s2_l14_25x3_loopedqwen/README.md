# Samsone356M S2：LoopQwen gated_workspace 三遍循环训练

独立路线 `samsone356m_s2_l14_25x3_loopedqwen`，按已确认的 PLAN.md 实现。原八卡 frozen_adapter、四卡 direct、concat-gate、full训练和共享vendor保持。Windows本地维护代码，经GitHub同步；生产checkpoint、数据、源音频及输出在远程Linux。本轮不自动stage/commit/push或提交GPU。

## 架构与训练参数

循环包装器按 `looped_qwen38.py` 的 gated_workspace 数学结构移植为训练用PyTorch模块；保留原Samsone的32层Llama/SmolLM2、Whisper/projector、词表、mask/RoPE，不替换成Qwen物理层或加载Qwen权重。来源、LF SHA256和适配边界见 `loopedqwen_sources.json`；MIT许可证见 `LICENSE.LoopQwen`，Copyright (c) 2026 Jason Titus。

```text
原音频最终输出 → 原pooler/projector → [SEP][audio50][SEP][文本]
    → 原 L1～13 → 全序列 anchor A
    → 原 L14～25，core LoRA OFF → M1（冻结）
    → Entry(A,M1) → 12×[mixer(当前状态,M1) → 原层+core LoRA] → M2
    → Entry(A,M2) → 12×[mixer(当前状态,M2) → 原层+core LoRA] → M3
    → 原 L26～32+coda LoRA → 原final norm/绑定head → 最终答案EOS loss
```

全序列统一处理音频/SEP/文本，没有模态分支、Whisper中间层hook或记忆、Cross Attention、音频专用projector/alpha、额外FFN或SEP单独重置。正常原Whisper内部层照常运行，只用原最终输出。32个原物理层复用，共56次block，2次entry/24次mixer，coda和final norm各一次。

全部原参数冻结：Whisper、原projector、SEP、所有原LM矩阵/norm、embedding/绑定head。原模块保持eval，原projector dropout关闭。前端/prelude/第一遍core在no_grad执行；M2不detach，第二/三遍及coda正常反向，冻结W仍向新增参数传梯度。仅新增参数进入AdamW，原Parameter对象ID和具名白名单双重排除，每个共享参数仅入组一次。

### Entry、mixer和遍次条件

```text
ns=RMSNorm_s(M_previous); na=RMSNorm_a(A)
delta=Linear(128→960)(Linear(1920→128)(concat(ns,na)))
X=A+tanh(gs)*(RMSMatch(ns,A)-A)+gm*delta
```

两个Linear无bias，中间无激活函数。仅gs套tanh；gm按原参数和直接使用。RMSMatch保持原additive eps1e-6的sqrt/ref除sqrt/src计算顺序；新增RMSNorm eps1e-5、scale1。

每层mixer在原core block之前：

```text
u=RMSNorm_i(M_previous)
delta_i=Linear(128→960)(Linear(960→128)(u))
X_mixed=X+delta_kappa*X+gamma*delta_i
```

12层独立mixer，每个读取上一遍最终L25整段状态；权重跨两次额外遍共享。gamma/delta_kappa均不加tanh，delta_kappa初值0。所有有效门控为`base + pass[p_idx] + rem[rem_idx]`；第二遍(0,1)、第三遍(1,0)。门控是静态通道向量广播全部token。保留原max_passes8→7槽，t_max3，仅0/1槽收到任务梯度，不宣称训练到8遍。正常训练固定T3；num_passes1/2仅供控制和已训练范围诊断。

entry/mixer A按Gaussian std1/sqrt(in)初始化，B std1e-3；全部gate/delta_kappa/条件偏移0。raw gm/gamma/delta_kappa没有硬有界保证，因此保留梯度有限性/clip，并在来源探针、首步及每25更新记录anchor/entry/core的RMS和有效gate/delta_kappa幅度。metrics诊断为rank0最后microbatch，仅作诊断，不是全局状态均值。

### LoRA

core12层与coda实际七层，**每层六个投影**：q/k/v/o/up/down；不加到MLP gate_proj。rank16、alpha32、scale2、无dropout；A Gaussian std1/sqrt(in)，B0。core第二/三遍启用并共享A/B，第一遍关闭：

```text
W_frozen(x)+2*B((A(x))*(1+pass_delta[p_idx]+rem_delta[rem_idx]))
```

core每个投影有7×16的pass/rem表。coda遵循原min(12,len(coda))，本模型为L26～32七层全部LoRA，无pass/rem表，只执行一次。T1控制同时禁用core/coda LoRA并绕过entry/mixer；即使适配已学习，仍回原单遍。每层调用显式绑定并在finally恢复LoRA context，防异常或控制路径串遍；本路线禁止activation checkpointing重放。

## 精确新增参数

| 模块 | 参数个数 |
|---|---:|
| WorkspaceEntry，rank128，两个norm及base/pass/rem gates | 399,360 |
| 12个rank128 mixer，含norm、gamma/delta_kappa和条件表 | 3,306,240 |
| core六投影LoRA A/B | 2,580,480 |
| core LoRA pass/rem scales | 16,128 |
| coda七层六投影LoRA A/B | 1,505,280 |
| **新增/可训练合计** | **7,807,488（7.807488M）** |
| **原参数可训练** | **0** |

按hidden960/MLP2560/GQA KV320、max_passes8统计，包含未使用的pass槽；共享三遍不乘三。实际构造audit逐项校验；首步部分矩阵/条件表零梯度为正常零初始化门控现象，缺失/非finite梯度拒绝。

## 固定训练配方

- pdgpu-3090，8GPU/64CPU/256G/单节点；micro2×GA4×8=GBS64，3epochs，seed1234。
- 所有新增参数统一maxLR1e-4/min5e-6，ceil5% min→max warmup后cosine至最后真实更新min，跨epoch不重启。
- AdamW(.9,.999)/eps1e-8；新增矩阵WD.01，norm/gates/pass-rem偏移WD0（包括二维条件表），两个组LR相同。
- 参数/前向/梯度/AdamW moments全FP32，无AMP/TF32/scaler/cache/gradient checkpointing；GA/DDP归约后只对新增参数clip global norm1.0。
- 最终遍原生答案/EOS CE，单次coda；不加KL、MTP、DFlash或LoopCD。原LoopQwen的数据/变深度采样/LoRA独立LR属于其训练实验，不复制到本Samsone对照。

strict加载 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt` 后转FP32，再安装新增模块。只使用本地config/tokenizer，不下载base权重覆盖。使用mellow_c8204d8、原镜像，不安装MLX/vLLM来训练。

只读复用 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2` 封存S2 StrongAC直接答案＋AVQA，拒绝merged weak/CoT，不重建清单、不补回剔除行。完整官方360M tokenizer/BPE/34111映射、原录音源路径/seal/stat、SoundFile各声道16k后mono/首30s或补480000保持。序列精确`[SEP][audio50][SEP][prompt + " answer: "][完整答案][一次EOS]`，仅答案/EOS shifted CE，500超限明确失败。microbatch token均值→实际GA次数均值→活跃rank均值，完整shuffle、不补齐、不丢尾。

CPU准入只检查数据/路径/stat和完整模型，不解码全库。训练shared-first后台去重复制原音频字节到独立tmpfs，完整后在更新边界切本地；容量+32GiB余量/跨挂载stat/producer回收/owner-token清理保持。tmpfs前缀为`samsone_s2_loopqwen_356m_l14_25x3_`。实际N取seal；N272824时每轮4263/总12789/warmup640/尾56每rank2+2+2+1，半轮保存2132/4263/6395/8526/10658/12789，keep4。

## 本地同步与远程提交

本地仓库根审阅后：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_loopedqwen/sync_files.txt
git diff --cached --stat
git commit -m "Add whole-sequence LoopQwen adapters for frozen Samsone356M"
git push
```

远程仓库根，正式命令会先CPU完整预检，再单次提交vc作业：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh
```

只CPU预检、不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh --preflight-only
```

不需要重新准备已封存S2。默认独立输出根`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l14_25x3_loopedqwen_fp32_3epochs_gbs64_v1/`，每次新建`formal_<timestamp>/formal/`。index_cache独立，log/admission在`code/RSmol/log/samsone356m_s2_l14_25x3_loopedqwen/`。输入路径、output/loader/stage-workers可覆盖。

## 完整恢复与完成条件

schema4完整checkpoint含全部原模型/新增参数/七槽条件表、adapter_config、具名AdamW库存/moments、scheduler、游标/各rank RNG和代码/数据/初始化/资产/环境合同。只接受本路线同合同、原outer root最新完整未完成checkpoint。旧frozen_adapter/concat/full及不同槽位配置不得full-resume。

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

首次不传resume。恢复自动定位原outer root并恢复所有参数/optimizer/LR/RNG；metrics超前内容先备份后回退。三轮精确覆盖/[3,0]、冻结state不变、最终checkpoint重读一致、原复制完成均通过后才发布training_report.json PASS/TRAINING_PASS。SUBMITTED/READY_FOR_GPU不是完成。

输出另有config_audit.json、trainable_params.txt、first_gradient_rank*.json、metrics.jsonl与各轮rank覆盖报告。旧单遍或旧adapter evaluator不能直接加载本结构；后续生成cache要56个独立逻辑槽，保留原32物理Parameter对象。

## 离线验证和生产边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_s2_loopedqwen.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

2026-12-05 完整离线CPU验收 **16/16通过、0跳过**，约167秒。两进程CPU Gloo连续训练与轮内/轮边界恢复的最终全部模型/AdamW逐tensor相同，最大差异0；原冻结值保持。逐公式输出和全部梯度、独立两份适配core梯度求和、全序列/首遍关闭LoRA/初始化T1-T3及已扰动T1原模型等价、真实960维GQA反向和生产meta库存均通过。首批4项数值检查也通过，随后交付检查发现新文件CRLF，规范为LF后完整16项通过；这不是训练数值失败。

报告 `audit_reports/samsone356m_s2_loopedqwen_validation.json` 记录实际执行项和环境。真实小Whisper4/native32 Llama与合成mel/S2夹具用于CPU测试；完整生产库存用meta构造，另有实际960维15:5 GQA及所有分支反向。CPU Gloo恢复测试是明确的小batch两rank几何，正式入口固定8×micro2×GA4；vc/conda/CUDA为接口夹具。本地CPU不代表生产原checkpoint/CUDA/NCCL/3090显存吞吐或收敛通过。
