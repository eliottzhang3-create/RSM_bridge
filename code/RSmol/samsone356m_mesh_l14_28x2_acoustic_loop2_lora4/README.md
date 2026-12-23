# 已训练MeSH495初始化：声学检索＋仅第二遍Core LoRA，新增四轮两阶段训练

复制隔离 `samsone356m_mesh_l14_28x2_acoustic_qnorm`（496），完整继承已训练的495。
新schema500 / stage `MESH_ACOUSTIC_LOOP2_LORA_FOUR_EPOCHS`。旧495/496/498及既有训练评测保持。

## 初始化与架构

默认source：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt
```

完整继承LM32、Projector、六routers、Whisper/SEP/tied embedding等source模型参数，不重新设置router weight/bias。
来源固定schema495/route/stage/完整recipe/source代码/发布祖先SHA/step4264完成游标与schedule、FP32及冻结摘要；全键shape/dtype/finite/tie及加载值严格核验，前后bytes/SHA与CPU/GPU准入身份保持。
先将配置构造出的模型转为FP32并加载原生参数，再安装MeSH和加载已学routers，最后安装LoRA。避免no_init占位NaN及BF16目标误拒绝，不把已学FP32值先舍入BF16。
source是模型初始化，不恢复其optimizer、scheduler、RNG或数据游标。新Adam/seed1234/step0再训四轮，source已完成两轮不计入新四轮。

32物理47逻辑：L1–13 → 共享L14–28两遍 → L29–32 → 一次FinalNorm/head，R2M5/六routers保持。
声学严格复用496**全部选项标签及正文token**Query（不是正文末token版）：第一遍Core直接输出→FP32可学习RMSNorm eps1e-5→Q960→128；同一次冻结Whisper最后1500×384同时走原Pool30/native50和maskedPool10/150位置K/V；四头32维检索后O128→960，仅在相应选项位置加到原X2后进入Core2。
write_1/read_final仍用未注入原X2生成router权重；不直接改Question/Audio/SEP/answer cue/Answer/padding。保留有效长度/部分bin均值/多音频原段序/本样本隔离，Whisper单次编码，新增150不拼入LM上下文。
声学345024参数（含gamma960），QKV Xavier、gamma全1、O全零，无bias/dropout/gate/额外slot/loss/时间段编码。

第二遍L14–28的7个投影 `q/k/v/o + gate/up/down` 各加一组LoRA：

```text
Core1 projection: y = W x
Core2 projection: y = W x + (16/8) B A x
```

rank8/alpha16/scale2/dropout0，A Kaiming uniform、B0。15层×7=105处、210个A/B张量、2035200新增参数；只有Core2调用会计算增量，Core1仍基础W。
基础Parameter对象与state键保留，两遍仍共享W；不复制Core、不合并LoRA。每次层调用用显式loop scope，异常也finally清理，backward引用本次forward的实际A/B；禁用KV和激活checkpoint保持。
声学O0和LoRAB0时初始logits/loss与source495逐值一致。首步QKV/gamma及LoRA A的任务梯度可为零，梯度检查要求存在/FP32/有限，不误报预期零梯度。
相对发布新增2409054=source routers28830+acoustic345024+LoRA2035200；相对source495新增2380224。

## 四轮选项与样本顺序

原 `data/Mizar/s2_samsone_paths_filtered_v2` 只读，不重建原manifest、seal或音频。
epoch1原序；epoch2严格逐题复用495/496原uniform24（含恒等）的domain/seed1234/dataset seal/sample_key算法。前两轮tokens/response mask、gold及样本shuffle与参考逐值一致。
epoch3从前两轮未用的正确位置中均匀选择一个，并随机排列其余原槽；epoch4从前三轮未用正确位置中选择并排列。
保持前两轮兼容后：若前两轮gold位置不同，四轮覆盖全部4位置；若相同（原uniform24允许），四轮覆盖3位置，已达该约束下最大覆盖。不同gold位置使后三轮排列互不相同，正文重复仍按原槽身份处理。
每轮从原manifest派生，不在上一轮文本上累积置换；答案标签按原gold槽逆映射，完整正确正文/EOS保持，不靠搜索正文挑gold。
deterministic SHA256 rejection sampling不消费全局/rank/worker RNG。索引封存四轮token与每题映射；恢复不重抽。`four_view_audit`记3/4不同gold位置覆盖数和各轮gold分布。
每轮样本顺序仍 `randperm(seed+epoch)`，无放回、不补齐、不丢尾、不跨轮拼尾；四轮原音频库存只一份。原native normalization/BPE/精确answer cue/CE监督/8192/no500/no截断保持。

## 两阶段训练

epoch1–2只训练新增声学、第二遍LoRA和六routers；Projector/LM32/FinalNorm基础参数requires_grad=False、grad=None，不更新Adam也不做weight decay，但不阻断对新增模块所需的输入梯度传播。

| 阶段A，epoch1–2 | 起始 | 峰值 | 最终 |
| --- | --- | --- | --- |
| 声学Q/K/V/O及gamma | 1e-6 | 2e-4 | 2e-5 |
| 第二遍LoRA | 1e-6 | 1e-4 | 1e-5 |
| 六routers | 5e-6 | 5e-6 | 5e-6 |
| Projector/基础LM/FinalNorm | 冻结 | 冻结 | 冻结 |

epoch3–4开放原参考中的全部可训练主体；Whisper/pooler eval、SEP、绑定embed-head仍永久冻结。

| 阶段B，epoch3–4 | 起始 | 峰值 | 最终 |
| --- | --- | --- | --- |
| L14–28基础矩阵及层内Norm | 1e-6 | 2e-5 | 2e-6 |
| Projector、其他LM层、FinalNorm | 1e-6 | 1e-5 | 1e-6 |
| LoRA、六routers、声学QKVO及gamma | **5e-6** | 6e-5 | 6e-6 |

两阶段各按两轮长度独立5%linear warmup+cosine，阶段A routers恒定；阶段B extras起始严格为用户最终确认的5e-6。
10个固定具名组：Projector decay/no-decay、Core decay/no-decay、otherLM decay/no-decay、router、acoustic decay/no-decay、LoRA。矩阵（含LoRA）WD.01，Norm/bias及routers0；AdamW betas(.9,.999)/eps1e-8/foreach-fusedFalse。
阶段切换全rank同步、重新构建DDP，保留extras的Adam moments/累计更新数；新解冻base才惰性创建Adam state，从自身step1开始。基于两遍共享W，阶段B基础Core更新同时影响Core1和Core2；只有LoRA增量局限第二遍。
checkpoint按参数角色校Adam步数：extras=全局step，base=max(0,step−phase_steps)。阶段A基础参数摘要核保持，永久冻结参数四轮均核保持。

N272824/GBS128=8GPU×micro4×GA4时：每轮2132、阶段A4264、阶段B4264、新总8528，阶段内warmup214，四轮1091296曝光、每轮尾56。
新4264边界快照保存next_update_phase=2，下一步4265使用阶段B起始LR；最终8528。实际geometry按准入N动态计算。
FP32参数/激活/梯度/moments，dropout0/noAMP-TF32-Scaler/noKV/noactivation checkpoint。原Generation CE（有效答案EOS token均值→实际micro/活跃rank均值），统一globalclip1，无额外loss。

## staging、探针、提交与恢复

登录侧只做metadata/text/模型CPU准入，通过后一次vc提交。计算节点先raw staging全部复制核验完成、全rank同步后才构造/恢复并执行probe或训练；dataset从开始使用私有tmpfs，失败不回退共享音频训练。
原去重raw/stat/目标size/raw+32GiB余量/tmpfs-cgroup/owner-token与先回收线程再cleanup保持，`/dev/shm/samsone356m_acoustic_loop2_lora4_<token>` 独立；四视图不复制四份音频。
阶段A开训前和进入阶段B时分别以最长四视图/真实micro4GA4做两次临时更新检查Adam分配及峰值，完整还原model/optimizer/RNG/epoch后才正式训练；不自动降batch或精度。阶段边界resume也会完成阶段B探针，后续phaseB resume核对应报告身份。

本地同步见 [交付说明](../samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_delivery/README.md)。远程：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh
```

默认pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1；首次不传resume，训练源495最终4264已默认指定。
`--check-args`标准库零资产纯预览；`--preflight-only`完整CPU准入零vc。CPU索引自动生成，不需另重建manifest。
独立route `samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_5slot_fp32_4epochs_gbs128_two_phase_v1`，新formal时间戳、log/index/job/tmpfs，原run和旧实验不动。

本版中断才用本版最新完整未完成快照：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh \
  --resume-checkpoint /absolute/new_outer/formal/checkpoints/model--step-STEP.ckpt
```

完整保存已学source参数、声学、LoRA、四轮视图身份、阶段next-update、基础摘要、10组Adam/角色步数/nextLR、全局游标/各rank RNG及source-data-code-env绑定。
只恢复本schema500原outer最新未完成快照，拒495/496/498/错阶段/缺LoRA/错moments/LR或数据。恢复不重置声学O、LoRA B、gamma或router，不重抽排列。
旧evaluator未登记500/LoRA执行模式，本轮只交付训练，评测需另隔离适配。

## 本地验收

```powershell
python -B tests/validate_samsone356m_acoustic_loop2_lora4.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_acoustic_loop2_lora4_delivery.py
```

真实tiny32 Transformer/完整tokenizer/真实WAV/封存S2；source495头部及不同初值的完整模型tensor是明确夹具，并未真实预训练4264步。raw1500 encoder/features与生产构造器/conda-vc为明确夹具；BF16配置检查实际vendor config-only LM、pruning及NaN占位加载；另行覆盖真实随机Whisper结构/native extractor。
独立LoRA方程/第二遍范围/异常scope清理/第一遍不受非零LoRA影响、初始source logits一致、四轮gold最大覆盖与前两轮token-plan一致、8528 LR/冻结解冻/extra moments保留、错源/阶段/state拒绝；真实双Gloo33条四轮含空rank尾，阶段A/边界/阶段B断点完整model-10组Adam-RNG恢复与连续训练对照。
未读取远程生产checkpoint/全库音频，未执行CUDA/NCCL、3090显存吞吐/收敛准确率或真实vc。本地PASS仅所列验证，不表示生产GPU PASS。
