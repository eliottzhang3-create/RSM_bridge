# Samsone356M S2 L14～L25×3：三遍共享门控均融合固定第13层输出

独立复制自`samsone356m_s2_l14_25x3_concat_gate`。本地Windows维护代码，经GitHub同步，生产权重、数据、音频、日志和checkpoint保留在远程Linux。
直接母本与依赖的复制前字节/LF摘要保存在`parent_sources.json`。本路线没有对另一消融包的运行依赖。

## 精确循环公式

H0为原第13层输出，F为原L14～L25完整十二层共享块，Z为送入L26的状态：

```text
for t in (1, 2, 3):
    Ct = F(H[t-1])
    Gt = sigmoid(Linear(concat(Ct, H0)))
    H[t] = Gt * Ct + (1 - Gt) * H0
Z = H[3]  # third pass is also gated against H0
```

三遍共享同一个Linear(1920,960)，weight=0、bias=-2，初始有效gate为sigmoid(-2)≈0.119202922。
gate计算的拼接输入与保留融合分支均使用**同一个H0**。H0只在第一遍入口捕获，保留计算图，整个forward内复用，forward之间不保留。
第二/三遍core的输入仍是上一遍融合输出H1/H2。三次gate位于第25/37/49次block后；第三遍仍融合后再进入L26。
新增门控1844160参数；可训练总数317771520=projector1292160+LM314635200+gate1844160。
启动来源探针逐次验证gate的第二输入与第13层输出为同一个tensor对象。

整体`L1～13 → [共享L14～25]×3 → L26～32 → 原final norm/head`，32物理层、56次block，原Parameter对象/embedding-head绑定保持。
循环处理完整音频/SEP/题面/答案序列。全程完整BPTT，不detach，原mask/RoPE及position_ids保持，末尾final norm一次。
共享core/新增模块的梯度按实际多次使用自然求和，不额外除以循环次数。

## 初始化、数据及训练配方

首次从`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`完整strict加载并逐值转FP32，再安装本路线模块。
冻结Whisper/pooler并保持eval、SEP、embedding及其绑定head；训练projector、全部32层原LM及原norm、末尾final norm和本路线新增模块。
原projector dropout0.5。全FP32参数/前向/梯度/AdamW moments；无AMP/TF32/GradScaler/梯度裁剪/KV cache/activation checkpoint。

只读封存`data/Mizar/s2_samsone_paths_filtered_v2`的原S2 StrongAC直接答案＋AVQA，原顺序/原音频路径/完整seal校验。
原生完整360M配置/BPE及34111映射，`[SEP][audio50][SEP][prompt + answer cue][完整答案][EOS0]`；仅完整答案/EOS的shifted CE。
真实序列500上限，超长失败。CPU准入仅seal/stat/tokens，不全库解码或音频内容hash。训练按需SoundFile各声道16k→mono→首30s或补480000→原Whisper。

资源固定`pdgpu-3090 / 8GPU / 64CPU / 256G / 1node`；micro2×GA4×8=GBS64，3epochs，seed1234，原镜像与`mellow_c8204d8`/Transformers4.54.1。

| 参数组 | max LR | min LR |
|---|---:|---:|
| gate：本路线新增模块 | 4e-5 | 2e-6 |
| other：projector、32层LM与final norm | 1e-5 | 1e-6 |

两组各自从min warmup到max，再cosine回min，warmup=ceil(total_updates×5%)，跨epoch不重启；AdamW betas(.9,.999)/eps1e-8/WD.01，包含bias/norm。
唯一Parameter只入优化器一次。无补齐、重复或丢尾；micro token mean→实际GA mean→活跃rank mean。
N取实际seal，若272824则4263步/轮、总12789、warmup640、尾56；保存2132/4263/6395/8526/10658/12789，keep4。
原shared-first后台去重原字节staging、tmpfs全量+32GiB余量、更新边界切换、producer先回收及owner-token清理保持；tmpfs命名空间为本路线独有。

## 同步与提交

本地仓库根审阅本路线清单后提交推送；两个实验分别执行对应清单，合并一次commit也可：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_h13_concat_gate/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M L14-25x3 h13 ablation"
git push
```

远程仓库根同步后提交本实验：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_s2_l14_25x3_h13_concat_gate_3090.sh
```

参数预览和仅CPU准入：

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_h13_concat_gate_3090.sh --check-args
bash code/RSmol/run_samsone356m_s2_l14_25x3_h13_concat_gate_3090.sh --preflight-only
```

默认输出`outputs/RSmol/samsone356m_s2_l14_25x3_h13_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_<timestamp>/formal/`。
route、output/index/log/tmpfs/job与另一条线独立。入口先完整CPU准入，成功后只提交一次vc；两条同时提交各申请8卡，合计16卡。

## 保存与恢复

独立schema3完整checkpoint包含原模型、额外模块、显式recurrence公式、具名AdamW/moments、两LR/游标、各rank RNG及源码/数据/初始化/资产/环境合同。
仅本路线同合同、同原outer root最新完整且未完成的checkpoint可full-resume；母本schema2、另一消融或其他路线均拒绝。
首次训练不传resume；各自从原发布模型重新开始。恢复不会重置新增模块。

```bash
bash code/RSmol/run_samsone356m_s2_l14_25x3_h13_concat_gate_3090.sh \
  --resume-checkpoint /absolute/this_route_outer_root/formal/checkpoints/model--step-STEP.ckpt
```

恢复metrics先备份再回退。最终精确三轮覆盖/游标[3,0]/冻结值保持/完整checkpoint重读/原字节复制完成后才TRAINING_PASS。
既有单遍、原concat门控及其他缓存评测器不能直接作为本结构的正式评测入口，生成评测需本路线适配。

## 离线验证与生产边界

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_s2_l14_25x3_ablations.py --variant h13 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

验证报告`audit_reports/samsone356m_s2_l14_25x3_h13_concat_gate_validation.json`，交付/保护报告`audit_reports/samsone356m_s2_l14_25x3_h13_concat_gate_delivery.json`。
独立展开公式及梯度、真实小native32模型、完整官方tokenizer、真实WAV前端、生产960维15:5GQA/meta库存、优化器与合同隔离、真实CPU Gloo生产trainer恢复、Bash入口均有对应检查。
音频encoder/features、合成S2和生产初始化/vc/conda/CUDA准入是显式夹具，测试专用本地torchaudio ABI适配不进生产。
本地CPU验证不代表远程生产checkpoint/CUDA/NCCL/3090显存、吞吐或收敛通过；实际状态以验证报告与远程训练report为准。
