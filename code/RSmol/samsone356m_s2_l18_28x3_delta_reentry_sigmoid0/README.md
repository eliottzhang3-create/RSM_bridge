# Samsone356M S2：L18～28 增量回环，单位矩阵投影与双 sigmoid 门控

独立路线 `samsone356m_s2_l18_28x3_delta_reentry_sigmoid0`，从原 `samsone356m_s2_l18_28x3_suffix_kv_lora` 复制初始化、封存S2、批处理、LoRA、DDP、staging和完整恢复基础后隔离改造。来源LF摘要见 `parent_sources.json`。Windows本地维护代码，经GitHub同步；生产权重、数据、音频、输出和实际执行在远程Linux。

## 精确前向与初始化

完整strict加载 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，逐tensor继承转FP32后安装新增模块。从原发布模型重新训练，首次不传resume。模型保留32个不同物理层、hidden960/MLP2560/15:5 GQA、原RoPE、34111裁剪词表及embedding/head绑定。完整360M配置和BPE随代码交付，不下载基础模型权重覆盖Samsone。

```text
P = [SEP][audio50][SEP][Question]
S_train = [原序Options][原生" answer: "][完整答案][EOS0]
S_infer = [原序Options][原生" answer: "]

[P,S] -> layers[0..16] 全序列一次
    保存 U1 = 进入 layers[17] 前的 Suffix 状态
    -> layers[17..27] t1 全序列，primary LoRA
         保存首遍各层只读Prefix KV、出口Hp和S1

Delta1 = S1-U1
U2 = U1 + sigmoid(beta_logits[0])*RMSNorm(Linear(Delta1)) + e2
S2 = layers[17..27](U2 | 原Prefix KV)，loop_t2 LoRA

Delta2 = S2-U2
U3 = U2 + sigmoid(beta_logits[1])*RMSNorm(Linear(Delta2)) + e3
S3 = layers[17..27](U3 | 原Prefix KV)，loop_t3 LoRA

Concat(Hp,S3) -> layers[28..31] 全序列一次 -> 原final norm/head
```

循环区间零基17～27，即人类L18～28，共11层，固定三遍。32物理层/54次block调用，其中22次只处理Suffix；顶层4层和final norm各一次。每条原始音频一次编码和投影。首遍完整序列包含训练答案，但标准因果mask确保Prefix和较早位置不读未来答案。

每次回环保存上一遍入口U和出口S，差值必须是该遍S-U；残差加到U。计算顺序为差值→投影→RMSNorm→sigmoid门控→加U和步数向量。W是共享的无bias960×960投影，初始化单位矩阵；两个回环共享同一个RMSNorm，gamma全1、epsilon1e-5。两个beta_logits形状合计2×1×1×960，独立全零初始化，实际有效门控均为0.5；e2/e3合计2×1×1×960独立全零。直接输出S3，不设置出口alpha或与S1混合。

初始模型即执行有效三遍输出；不要求等于原单遍。循环LoRA B、W、RMSNorm、beta、e从首步具有任务梯度通路；所有LoRA A因为B0在首步任务梯度为零，后续B学习后A可学习。必须保留U/S/Delta和Prefix KV的计算图，不detach。原生单遍num_passes=1仅为控制路径，正式训练固定T3。

## LoRA与冻结范围

原Whisper/pooler、SEP、原32层全部矩阵/norm、embedding/绑定head和final norm冻结。原projector全部训练，包括LayerNorm，保持原dropout0.5。冻结的音频encoder可no_grad，projector和全部后续计算保留反向图。

全部32层七投影q/k/v/o/gate/up/down各一组primary LoRA：rank16/alpha32/dropout0。循环11层各另有独立loop_t2与loop_t3：rank8/alpha16/dropout0.05。本遍互斥启用一组，不叠加primary。全部A Kaiming，全部B零初始化，scale=alpha/r。原Parameter对象和physical layer_idx保持，LoRA上下文在finally恢复。

| 可训练部分 | 参数量 |
|---|---:|
| 32层 primary LoRA | 8,683,520 |
| 11层 t2/t3 独立LoRA | 2,984,960 |
| 共享W/RMSNorm、两个e、两个beta | 926,400 |
| 原projector全部 | 1,292,160 |
| **合计** | **13,887,040** |

## Prefix KV、数据与位置

Prefix KV仅由首遍primary路径产生，每层Key在原RoPE后捕获，切片clone保留autograd。第二、三遍各新建11个PrefixSlot容器，只读共享原Prefix张量，拼接当遍Suffix KV，不能把t2缓存传给t3。每层cache长度始终为Np+Ns；不跨forward、样本或optimizer更新保存缓存。

数据只读 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2` 的原封存StrongAC直接答案＋AVQA，使用原录音映射和既有过滤。保留完整S2答案（如a) option）＋单EOS0，原Question/选项顺序/精确answer cue和原生lowercase/ASCII等规范化不变。完整prompt一次BPE、offset精确切分Question/Options，拼回IDs必须一致；坏字段/切分明确失败，不静默过滤或截断。

整个Prefix左填充、整个Suffix右填充，Options在同batch统一物理索引Np开始。每条RoPE position_ids为有效mask累计计数减一，排除左pad；后续遍沿用首遍Suffix原序列位置，不从0重编号、不随循环递增。缓存物理位置与真实position_ids分别处理。全程标准因果，bidirectional_options固定关闭。valid query看不到pad key，pad query只看自身dummy避免全mask softmax，输出每层置零。

每条真实完整流上限500，split填充后的batch宽度独立上限1000；不截断有效内容。head只在受监督前驱位置计算完整34111词表CE，目标为全部答案/EOS；其他label=-100，EOS/PAD同ID0按mask区分。microbatch监督token mean→实际GA mean→活跃rank mean；尾批不补样不丢弃，空rank零贡献。

音频仍SoundFile FP32→各声道16k→mono→首30s或右补480000→Whisper50；CPU只做seal/stat/token索引，不全库解码或音频内容哈希。shared-first后台去重复制原字节到本作业tmpfs，全量完成后更新边界统一切换；容量需原音频总量＋32GiB余量，退出先回收producer再按owner token清理。新tmpfs前缀 `samsone_s2_deltareentry_356m_l18_28x3_`。

## 资源、优化器与日志

8×pdgpu-3090、64CPU/256G/单节点，micro2×GA4×8=GBS64，2epochs/seed1234，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1` 和既有 `mellow_c8204d8`/Transformers4.54.1。全部参数/前向/梯度/AdamW moments FP32；无AMP/TF32/GradScaler/activation checkpoint。内部训练KV保留图。

| 参数 | 调度 |
|---|---|
| projector全部 | 首次2e-5，全程cosine到最后2e-6，无warmup |
| 其他可训练参数 | 首次1e-6，ceil5% warmup到1e-4，再cosine到最后1e-5 |

AdamW betas(.9,.999)/eps1e-8；矩阵WD.01，norm/bias/步数/两个beta WD0。按LR与decay四组唯一入组，共享参数只进一次，全部冻结原参数排除，projector为可训练例外。GA/DDP归约后可训练参数clip global norm1。

N按封存实际行数，每轮ceil(N/64)。若N272824，则4263步/轮、总8526/warmup427/尾56；每半轮保存2132/4263/6395/8526，keep4。metrics保存各组实际lr_used/lr_next、loss/梯度及rank0最后micro的回环诊断；两遍各记beta logit/effective min/max/mean、上一入口/出口、Delta、投影/归一化/门控更新和下一入口RMS。状态RMS仅按有效Suffix token统计。共享W另记范数及距单位矩阵距离；初始W范数sqrt960约30.984，距离0。

## 同步与提交

本地仓库根审阅后自行同步：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l18_28x3_delta_reentry_sigmoid0/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated Samsone356M delta reentry with sigmoid gates"
git push
```

远程Linux仓库根首次训练：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_3090.sh
```

支持无权重/无Torch参数预览，或仅CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_3090.sh --preflight-only
```

普通入口先CPU完成完整模型/S2/token索引准入，再单次vc提交。新route/output/index为 `samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1`，默认输出在远程 `outputs/RSmol/<route>/formal_<timestamp>/formal/`。log/admission位于仓库 `code/RSmol/log/samsone356m_s2_l18_28x3_delta_reentry_sigmoid0/`。

schema6保存完整原模型/projector/三组LoRA/W/RMSNorm/e/beta、具名AdamW/moments、两条LR、游标和各rank RNG，以及代码/数据/初始化/资产/环境合同。恢复只接受同路线同合同原outer root最新完整未完成checkpoint。原alpha路线/schema5及其他路线拒绝，不从当前训练中间step权重转入本实验。恢复时metrics超前内容先备份后回退，全部状态完整恢复：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

两轮精确覆盖/最终[2,0]、冻结值保持、最终完整checkpoint重读一致、staging复制完成均通过，才发布training_report.json PASS与TRAINING_PASS。SUBMITTED只是入队。

## 离线验证与生产边界

验证入口 `tests/validate_samsone356m_delta_reentry.py`，结果与失败历史保存于 `audit_reports/samsone356m_delta_reentry_validation.json`，交付摘要为同名前缀delivery报告。真实小native32 Llama/Whisper4、完整原BPE、真实WAV前端、显式合成mel/S2和vc/conda/GPU夹具用于本地CPU测试；生产库存用meta，另测真实960维15:5 GQA与projector/三bank反向。两rank Gloo以明确小几何运行生产trainer检查轮内、轮边界恢复与空rank尾批。

2026-12-07完整23项离线CPU测试通过、0skip，测试约143.7秒。两rank连续/轮内/轮边界恢复的最终模型和AdamW逐tensor相同，最大差异0；两条LR与游标一致。首步loop B/W/RMSNorm/两beta/两e有任务梯度，A首步零而后续可学习；独立FP64和完整attention/recurrence输出与全部梯度对照通过。既有torchaudio依赖被沙箱拒读后获准在沙箱外离线运行，无安装联网；生产GPU未运行。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_delta_reentry.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

独立显式q/k/v→RoPE→因果softmax→三遍增量公式对照全部梯度，FP64非恒等W/非平凡gamma与两beta独立公式对照，验证Linear→RMSNorm顺序及U累积、首遍Prefix保留/直接S3、首步loopB/W/norm/beta/e任务通路与后续A学习、有效token诊断、padding/RoPE/因果/Prefix图与只读缓存、完整答案/EOS和完整checkpoint。

生产checkpoint、CUDA/NCCL/3090实际显存、吞吐与收敛尚未验证。本交付为训练实现；完整自回归评测需要针对本路线的专用推理缓存适配，旧单遍或56槽评测器不能直接加载。
