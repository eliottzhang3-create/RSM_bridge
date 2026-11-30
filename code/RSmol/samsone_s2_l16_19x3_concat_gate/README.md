# Samsone S2：L16～19共享三轮、共享逐通道拼接门控

本地 Windows 修改代码，经 GitHub 同步到远程 Linux。生产权重、S2音频和训练输出留在远程。本路线由原L23～L26训练实现原地改名并修改范围，原始母本为 `samsone_s2_l11_14x3_concat_gate`，仅修改循环范围及隔离身份，其他训练、S2准备和Mizar实现保持。`parent_sources.json` 保留最初复制时22份母本文件的LF归一化摘要，并记录本次原地范围变更。

## 模型与训练合同

完整严格加载原 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt`，逐值转FP32。加载完才安装循环decoder及新门控；原30层模块、权重名、Parameter对象、embedding/head绑定保持，不重新post_init或随机初始化原权重。适配本地/远程原生 Transformers 4.54.1 的Llama mask/RoPE接口。

```text
L1～L15 → [共享 L16～L19 → 共享门控融合] × 3 → L20～L30 → 原 final norm/head
```

30个独立物理层、38次block调用。第一轮输入为L15输出；每轮完整四层块产生candidate，再拼接 `[candidate, previous]` 经共享 `Linear(1152,576)` 和sigmoid得到 `[B,L,576]` 门控，计算 `g*candidate + (1-g)*previous`。三轮包括第一轮均融合，W=0、b=-2，初值sigmoid(-2)=0.119202922；新增664128参数。门控覆盖音频、SEP、题面、答案及padding位置；原真实causal/padding mask保持。三轮完整BPTT，不detach、不新增归一化/轮次偏置/音频重注入，原final norm仅最后一次。每次forward重建循环状态。

冻结Whisper/pooler且始终eval；冻结独立SEP、文本embedding及其绑定的lm_head。不拆绑定、不扩词表。训练完整projector、全部30层decoder、final norm及共享门控，包括前导/后缀层；前导层保留向projector的反向图。

| 参数组 | max LR | min LR |
|---|---:|---:|
| loop：原L16～L19全部参数 | 4e-5 | 2e-6 |
| gate：共享门控weight/bias | 8e-5 | 4e-6 |
| other：projector、其余26层、final norm | 2e-5 | 1e-6 |

AdamW三组共享betas(.9,.999)、eps1e-8、weight_decay.01及原生其余默认。包括gate bias在内所有可训练参数均衰减；按唯一Parameter入optimizer一次。三组同步使用前ceil(total_steps×5%)的min→max线性warmup，再cosine；最后一次实际更新各自使用min。跨epoch不重启，循环调用不额外推进scheduler。metrics保存三组lr_used_by_group/lr_next_by_group，lr_used/lr_next为other组。

参数、前向、梯度及AdamW moments均FP32；无AMP/BF16/FP16/TF32/GradScaler，无梯度裁剪/GradNormTracker/KV cache/gradient checkpointing。保持projector dropout0.5、seed1234、2epochs、8GPU×micro4×GA4=GBS128、pdgpu-3090/64CPU/256G/1node、原镜像及mellow_c8204d8。各epoch全manifest确定性shuffle，保留尾批，无重复补齐/丢弃，按实际GA/活跃rank归约。

## 数据和原生序列

默认使用已发布 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s2_samsone_paths_filtered_v2`，不重建manifest、不回退别的数据。核验seal/metadata/映射及stat；跨节点已封存音频比较bytes和mtime_ns，device/inode仅溯源，复制过程同节点仍比较完整stat。不增加全库解码/hash审计。新代码身份在独立index cache生成原生token/路径索引。

原S2 input/完整answer不改写；原生lowercase/空白/ASCII处理、空system template、精确 ` answer: `、34111词表映射保持。直接使用未修改的native AudioLM.forward：

```text
[learned SEP][audio50][learned SEP][prompt + answer cue][complete answer][EOS]
 0            1..50    51          52..
```

动态右padding和真实attention mask，仅完整answer及EOS监督，其余labels=-100。EOS/PAD=0由位置mask区分。原生HF shifted CE按microbatch有效token均值，再按实际GA/活跃rank均值。500-token上限包含52音频/SEP，超长拒绝、不截断。按sample_key读取原录音，AVQA旧chunk仅溯源。训练按需SoundFile→逐声道16k重采样→native mono/首30s或右补零480000→Whisper；坏音频带sample_key/行/路径全rank失败，不跳过或替换。

N以远程seal为准，steps_per_epoch=ceil(N/128)，total_steps=2×ceil(N/128)。用户已回传272824条时对应2132/4264步、214warmup、每轮尾56条，保存1066/2132/3198/4264。代码动态计算，最终 `formal/checkpoints/model--step-4264.ckpt`（实际N不同则步数动态变化）。

后台将去重原音频字节复制到作业独占 `/dev/shm/samsone_s2_ft_l16_19x3_concat_gate_<token>`；容量覆盖全库+32GiB并检查cgroup。共享音频立即训练，完整复制后八rank在同一optimizer边界切本地。退出先stop/reap producer再按owner/token清理，恢复重新stage。早期failure报告自行创建父目录，诊断写入错误不覆盖原始异常。

## GitHub同步及正式提交

本地由用户提交推送（清单包含本路线及实际共享依赖）：

同时提交本次L9～L12和L16～L19两个原地改名版本时，使用下面的合并Git路径清单；其中包含旧文件删除，配合git add -A记录重命名。各路线sync_files.txt仅列当前存在的运行依赖。

```powershell
git add -A --pathspec-from-file=code/RSmol/samsone_s2_ranges_git_paths.txt
git diff --cached --stat
git commit -m "Retarget Samsone S2 recurrence to L9-12 and L16-19"
git push
```

远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone_s2_l16_19x3_concat_gate_3090.sh --check-args
```

可选仅做完整CPU预检，不申请GPU：

```bash
bash code/RSmol/run_samsone_s2_l16_19x3_concat_gate_3090.sh --preflight-only
```

正式提交（内部先完整CPU预检，成功后单次vc申请8×3090，不增加独立smoke作业）：

```bash
bash code/RSmol/run_samsone_s2_l16_19x3_concat_gate_3090.sh
```

默认输出 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_s2_l16_19x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal/`；日志与admission在 `code/RSmol/log/samsone_s2_l16_19x3_concat_gate/`。支持与母本一致的data/checkpoint/text-model/whisper/output/index-cache/worker参数覆盖。GPU作业每来源一条实际音频探针核对38层/3gate轨迹、native labels/SEP/EOS、prefix logits和未来答案因果隔离，保留RNG。最终training_report PASS、完整两轮覆盖及最终checkpoint重载才表示训练完成。

## 完整恢复与模型加载

本路线checkpoint schema2，保存完整audio_lm.*含gate两项、三组具名optimizer清单/FP32 moments、三组scheduler位置、epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG和数据/index/初始化/代码/环境身份。原生34k词表和embedding三别名逐值核对，冻结漂移/组错配/缺gate/缺moments/RNG/错游标拒绝。全payload保持weights_only可读取。

```bash
bash code/RSmol/run_samsone_s2_l16_19x3_concat_gate_3090.sh   --resume-checkpoint /absolute/original_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

自动推导原outer root，备份并回退checkpoint之后的metrics；坏完整行拒绝。只接受本本路线同代码/数据/资产/环境/配方的最新完整未完成checkpoint。fresh要求新的空输出；不使用旧单遍或Mizar训练状态。默认初始化仍是原发布Samsone权重，不自行选择其他已训练checkpoint。

旧单遍Samsone loader不认识gate和38次执行，不能直接评测新产物，也不能丢弃gate后当普通模型。后续评测须使用本路线构造器安装结构后strict覆盖完整状态。本交付只实现训练和完整恢复。

## 本地验收与边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone_s2_l16_19x3_concat_gate.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验证使用真实FP32小30层Llama/原生projector/完整词表/原生loss，eager/SDPA独立递推对照、真实门控/任务梯度、全部三组LR和生产预算、两进程CPU Gloo实际trainer连续/中断恢复逐值对照，并包含原训练和stage1回归。小模型训练的音频encoder/features和Bash vc/conda接口为明确夹具；原stage1另覆盖真实音频前端。已有Torch/torchaudio本地ABI适配仅测试进程，不改生产环境。

报告 `audit_reports/samsone_s2_l16_19x3_concat_gate_validation.json` 记录实际结果及失败历史。本地CPU结果不表示生产checkpoint/CUDA/NCCL/3090显存吞吐或训练收敛PASS。38次block及门控增加计算与激活内存，不自动降batch或更换精度。


本版本固定L16～L19（零基15～18），从旧L23～L26原地改名调整；完整验收以本版本新报告为准。旧范围的报告与checkpoint不作为本版本训练状态。本次仅交付训练和完整恢复。

2026-11-30本版本完整CPU验收64/64通过、0跳过（本路线27+原单遍16+stage1 21）。真实两进程Gloo执行完整生产trainer两轮/尾批空rank/step1中断恢复，最终模型及AdamW状态与连续训练逐值相同。三轮共享门控、原生mask/RoPE、完整词表/loss、576维短decoder/gate、15处循环及gate输出梯度、冻结保持与全部三组LR位置通过。

独立交叉报告audit_reports/samsone_s2_retargeted_ranges_validation.json最终3/3通过：与L11～L14母本初始tensor逐值相同，实际高LR具名参数严格随范围迁移，六种跨路线完整恢复和六种伪造route/contract恢复均拒绝。13份生产文件撤销范围和命名差异后同母本完全一致；每版原始22份母本登记文件未改。报告latest保留完整测试结果，final_delivery_checks单列随后文档/清单静态复核，不声称重跑完整测试。
