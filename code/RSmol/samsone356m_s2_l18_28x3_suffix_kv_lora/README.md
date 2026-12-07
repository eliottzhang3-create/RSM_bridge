# Samsone356M S2：L18～28 Suffix 三遍循环与独立 LoRA

独立训练路线 `samsone356m_s2_l18_28x3_suffix_kv_lora`。本地 Windows 维护代码，经 GitHub 同步；权重、封存 S2、原始音频、训练和输出位于远程 Linux。初始化、S2 seal/stat、DDP、staging、完整恢复基础复制自现有 356M LoopQwen 路线；本路线采用本文的 Suffix/KV 公式。复制前来源摘要见 `parent_sources.json`。

## 初始化、训练范围与结构

固定完整 strict 加载 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`，逐 tensor 转 FP32 后安装新模块。保留 32 个不同物理层、hidden960、MLP2560、15:5 GQA、原 RoPE 与 34111 裁剪词表/绑定 embedding-head。完整360M配置/BPE随代码交付，不下载基础权重覆盖 Samsone。

冻结 Whisper/pooler、SEP、原32层与原norm、embedding/绑定head、final norm；训练原projector全部参数和下述新增模块。projector保持原dropout0.5和LayerNorm；原冻结模块eval，LoRA dropout按各bank训练。原Parameter对象保持，优化器排除全部冻结原参数，projector是明确可训练例外。

```text
P = [SEP][audio50][SEP][Question]
S_train = [原序Options][原生" answer: "][完整答案][EOS0]
S_infer = [原序Options][原生" answer: "]

[P,S] -> layers[0:17] 全序列一次
      -> layers[17:28] t1 全序列，primary LoRA
           保存每层 P 的已旋转KV，以及出口 Hp/S1
      -> S2入口 = S1 + Linear(RMSNorm(S1)) + e2
      -> layers[17:28] t2 仅Suffix，loop_t2，读取原P KV
      -> S3入口 = S2 + Linear(RMSNorm(S2)) + e3
      -> layers[17:28] t3 仅Suffix，loop_t3，读取原P KV
      -> Concat(Hp, S1 + raw_alpha * (S3-S1))
      -> layers[28:32] 全序列一次 -> 原final norm/head
```

层区间是零基17～27/人类L18～28，共11层；32物理层、54次block调用，其中22次只处理Suffix。音频每条仅编码/投影一次，final norm一次。没有辅助CoT监督，三遍不扩大GBS。

全部32层的七投影q/k/v/o/gate/up/down各一组primary LoRA，r16/alpha32/dropout0；循环11层另各有独立loop_t2和loop_t3，r8/alpha16/dropout0.05。本遍互斥选择一组，不叠加primary。所有A使用Kaiming，所有B零初始化，scale=alpha/r。上下文在finally恢复，异常不串bank。

两次回环共享无bias Linear960→960和RMSNorm(gamma1/eps1e-5)；W全零。e2/e3独立全零。出口raw_alpha为1×1×960零向量，不加sigmoid/tanh，不保证训练后范围在0～1。初始最终出口严格为首遍，内部第二/三遍仍正常计算；以相同输入/mask/位置、eval或相同projector输出核对单遍等价。

alpha0使额外两遍及回环参数首步任务梯度为零；alpha本身通常有任务梯度。门控打开后loop B/W/e开始学习，LoRA A与RMS gamma可更晚获得非零任务梯度。审计要求梯度存在且有限，接受该初始化产生的合法零任务梯度；不通过跳过额外遍来实现单遍初值。

| 可训练部分 | 参数量 |
|---|---:|
| 32层 primary LoRA | 8,683,520 |
| 11层 t2/t3 LoRA | 2,984,960 |
| W/RMSNorm/e2/e3/出口alpha | 925,440 |
| 原projector全部 | 1,292,160 |
| 合计 | 13,886,080 |

## Prefix缓存、批处理和监督

t1的每层K在原RoPE后捕获。PrefixSlot切片clone保持autograd，不detach；t2/t3每遍各建11个新容器，只共享只读原Prefix张量，每层拼接当遍Suffix KV。输出长度始终为Np+Ns，拒绝重复update。物理layer_idx不变；没有跨样本、batch或optimizer step缓存，也不使用旧的54/56槽全序列evaluator。

数据固定只读 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`，原封存StrongAC直接答案＋AVQA；保留原录音路径和既有过滤，不混入AudioMCQ CoT生成库。使用独立question/choices字段核对S2，再对原完整规范化prompt一次分词、用offset精确切开，核对拼回IDs与原native完全相同；无法切分/跨边界BPE明确失败，不静默丢行或重分词改变prompt。

模型组装时整个Prefix左填充到max_prefix，整个Suffix右填充到max_suffix；Options在batch内相同物理索引开始。mask屏蔽pad key，pad query仅看自身dummy并在每层输出置零。位置ID为每条mask累计计数减一/左pad归零；后续遍直接沿用首遍Suffix位置，缓存物理索引单独处理。所有阶段标准因果，bidirectional_options固定关闭。真实序列上限500，分段填充后的batch宽度单独保护为1000；不截断有效token。

训练Suffix包含完整teacher-forced答案与一次EOS0。仅答案/EOS作为shifted CE目标；head只计算受监督前驱位置，仍覆盖全部34111词表。Question/Options/cue/audio/pad均为label=-100；EOS与PAD虽然同ID0，按mask区分，EOS参与loss。microbatch目标token mean→实际GA mean→活跃rank mean；空rank零贡献，尾批无重复/丢弃。原音频SoundFile FP32/各声道16k→mono→首30s或右补480000→Whisper50保持。

## 训练配方和两条LR调度

8×pdgpu-3090、64CPU/256G/单节点，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、既有 `mellow_c8204d8`/Transformers4.54.1。micro2×GA4×8=GBS64，2epochs，seed1234。FP32参数/前向/梯度/AdamW moments；无AMP/TF32/GradScaler/activation checkpointing；内部Prefix KV保留训练图。

| 参数 | 首次真实更新LR | 调度 | 最后真实更新LR |
|---|---:|---|---:|
| projector全部 | 2e-5 | 全程cosine，无warmup | 2e-6 |
| 其他可训练参数 | 1e-6 | ceil5% warmup至1e-4，再cosine | 1e-5 |

AdamW betas(.9,.999)/eps1e-8；矩阵WD0.01，norm/bias/步数向量/出口alpha WD0。优化器按LR与衰减形成4个唯一入组的组，projector两组LR相同、其余两组LR相同。归约后所有可训练参数clip norm1。metrics保存实际各组lr_used/lr_next及门控/状态范数诊断。

N按seal实际计算，每轮ceil(N/64)。若N=272824：4263步/轮、共8526、warmup427、尾56；每半轮保存2132/4263/6395/8526，keep4。后台共享直读先行、原字节去重复制到本作业tmpfs，全量完成后统一更新边界切换；容量须全量原音频＋32GiB余量。仅owner token对应目录可清理，producer先回收；不解码全库预检。

## 本地同步和远程提交

本地仓库根，审阅后自行提交：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l18_28x3_suffix_kv_lora/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M suffix recurrence with independent LoRA and grouped LR"
git push
```

远程Linux仓库根，首次训练不传resume：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l18_28x3_suffix_kv_lora_3090.sh
```

无资产/无Torch参数预览，或仅CPU准入不提交GPU：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x3_suffix_kv_lora_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l18_28x3_suffix_kv_lora_3090.sh --preflight-only
```

入口先CPU完成完整模型/数据/token索引准入，再一次vc提交。默认输出根 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_l18_28x3_suffix_kv_lora_fp32_2epochs_gbs64_v1/formal_<timestamp>/formal/`，log/admission在 `code/RSmol/log/samsone356m_s2_l18_28x3_suffix_kv_lora/`，index/tmpfs命名空间独立。

schema5完整checkpoint保存原模型/三组LoRA/共享回环/norm/两步数向量/出口alpha/projector、具名AdamW/moments、两条LR与更新游标、各rank RNG和代码/数据/初始化/资产/环境合同。仅同路线同合同原outer root最新完整未完成checkpoint可恢复，旧full/concat/LoopQwen/CoT和旧schema拒绝。默认恢复命令自动回到原outer root：

```bash
bash code/RSmol/run_samsone356m_s2_l18_28x3_suffix_kv_lora_3090.sh \
  --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

恢复时不重置LoRA/projector/optimizer/LR/RNG，metrics超前内容先备份。两轮精确覆盖、最终[2,0]、冻结原值保持、最终完整checkpoint重读一致、staging复制完成均通过，才发布 `training_report.json` PASS / `TRAINING_PASS`。SUBMITTED仅表示入队。

## 验证与生产边界

本地离线CPU入口 `tests/validate_samsone356m_suffix_kv.py`；具体结果及失败历史见 `audit_reports/samsone356m_suffix_kv_validation.json`，交付摘要见对应delivery报告。验证采用真实小native32 Llama/Whisper4、完整原BPE、真实WAV前端、显式合成mel/S2及vc/conda/GPU夹具；960宽生产库存使用meta，并单测真实960维15:5 GQA。两进程Gloo采用明确小几何运行生产trainer验证恢复。

2026-12-07完成20项离线CPU检查、0skip，分16项主套件和4项生产接口补充执行，运行代码身份相同；测试约177秒＋17秒。两rank连续/轮内/轮边界恢复的最终模型及AdamW逐tensor相同，max_abs=0。500真实长度下922宽分段批次无截断、真实960维15:5 GQA三组LoRA/projector反向、完整BPE/配置错误拒绝通过。首轮读取现有torchaudio依赖被沙箱拒绝后，获准在沙箱外离线运行；无安装/联网。未发生本轮CPU数值或训练测试失败。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_suffix_kv.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

未使用生产checkpoint/CUDA/NCCL/3090验证实际显存、吞吐或收敛。本路线内部Prefix缓存和三遍Suffix状态需要专用推理适配；旧官方单遍或56槽全序列评测器不能直接加载。训练交付包含无未来gold输入的前缀因果探针。
