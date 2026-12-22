# Samsone356M：L14–28两循环MeSH，第二个epoch选项重排

复制隔离 `samsone356m_t2_mesh_l14_24_epoch2_permute`，保持T2训练配方和两轮文本视图，仅恢复Core至L14–28及独立运行身份。
L1–13 → 共享L14–28第一遍 → 共享L14–28第二遍 → L29–32 → 一次FinalNorm/head。
层号1-based、端点包含，零基Core区间[13,28)，32物理/47逻辑调用。全部32层保留，Core复用同一Parameter。
五槽/六独立Linear960→5，共28830新增参数。每forward槽0原多模态embedding、其余四槽零；全槽加性可写。
pre query/value为Prelude输出；各Core write/read query为本轮输入、write value为本轮输出；先write_1再read_final进入Coda。
六router零W和原bias保持，最终read=softmax(W*x2+b)，无U输出条件化/额外Norm/Choice CE或辅助loss。

## 初始化与训练配方

默认完整发布来源：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。
SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，前后核bytes/SHA、完整strict继承后FP32，再加入fresh原版routers。
从step0新建Adam/schedule/RNG；不读取T2最终checkpoint、项目Stage1或旧训练状态。
冻结Whisper/pooler eval、SEP及绑定embedding/head；Projector/全LM32/FinalNorm/六routers训练。

仅原封存 `data/Mizar/s2_samsone_paths_filtered_v2`，两轮/seed1234/8GPU×micro4×GA4=GBS128。
逐轮randperm(seed+epoch)、无放回、不补齐/丢尾/跨轮拼尾；实际总步数2*ceil(N/128)，5%linear warmup+cosine跨两轮。
历史N272824时2132/轮、4264总步、214warmup、尾56、两轮545648曝光。

| 参数 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| 全LM32 / FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| 全六routers，包括read_final | 1e-6 | 1e-4 | 1e-5 |

沿T2的direct-S2学习率数值（route中的s1lr是原命名，训练数据仅S2）。原五具名AdamW/矩阵WD.01/norm-bias-routerWD0/betas(.9,.999)/eps1e-8/foreach-fusedFalse保持。
原rank-local micro有效答案EOS token均值→实际micro/活跃rank均值CE，GA/DDP后一次globalclip1；非有限失败。
FP32参数/激活/梯度/moments，dropout0/noAMP-TF32-Scaler/noKV-noactivation checkpoint。
原native SoundFileFP32逐声道16k→mono→首30秒/右补480000→Whisper50，lowercase/ASCII/prune/精确answer cue、SEP-audio50-SEP/完整答案EOS监督保持。
context8192/no500/no截断。与T2的43次调用比较时，范围及计算量同时改变，不是等FLOPs实验。

## 第二个epoch重排

第一epoch原选项顺序，第二epoch使用T2相同固定seed1234、父dataset seal、sample_key和epoch2派生排列；全部24种排列均匀抽样，含自然恒等，不强制gold移位。
每题第二轮固定一次，rank/线程/RNG或恢复次数不影响结果。新实验与T2在相同原数据上逐题new_to_old、文本tokens和监督完全一致。
按原gold_option_index逆映射新位置，不用正文搜索，因此重复选项保留原槽身份。更新prompt/gold index/letter，答案仅改标签字符，完整原正确正文及EOS保持。
这里的重排指训练第二个epoch；每次模型forward始终执行两遍共享Core。

无需重建原manifest，也不换ADQA-v3数据。CPU准入自动创建私有index_cache，原metadata/seal/audio不改。
records.jsonl含原编码与epoch2编码；permutation_plan.jsonl保存逐题映射、原新gold和文本/metadata摘要；index.json绑定代码/tokenizer/父seal/policy及所有文件SHA，保存24类排列计数、identity/changed、gold位置分布及两轮最大长度。
两视图均完整tokenize并检查8192，GPU最长探针覆盖全局最长epoch/row、实际micro4GA4两临时更新含Adam moments，随后恢复epoch/model/RNG再正式step0。
音频数量/path/stat、每轮样本顺序、两轮曝光与T2相同，staging库存不翻倍。CPU只metadata/text准入，不重扫全库音频stat/open/decode。

## 提交、输出和恢复

本地Windows核心代码→用户GitHub→远程Linux权重/数据/GPU；同步说明在 `../samsone356m_mesh_l14_28x2_epoch2_permute_delivery/README.md`。
同步后在远程RSLAM根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_epoch2_permute_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_epoch2_permute_3090.sh
```

check-args标准库零资产预览；preflight-only完整CPU准入且不提交GPU；正常入口准入成功后一次vc。
默认pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。
首次不传resume，不需要单独生成manifest。CPU与GPU启动均由wrapper管理，勿在登录节点直接torchrun。

schema495 / stage=MESH_L14_28_EPOCH2_PERMUTE_DIRECT_S2 / experiment_id=MESH_L14_28_EPOCH2_PERMUTE。
route=`samsone356m_mesh_l14_28x2_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1`。
输出 `outputs/RSmol/<route>/formal_<timestamp>/formal/`，独立log/index_cache/job和 `/dev/shm/samsone356m_mesh_l14_28_epoch2_s2_<token>`。
shared-first后台raw staging、全部完成后optimizer边界全rank切换，原32GiB余量/owner-token/先回收线程再清理保持。
历史N最终formal/checkpoints/model--step-4264.ckpt，实际总步数按准入geometry；保留三个关键和最近两普通快照。

恢复只接受本实验原outer中最新完整未完成断点：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_epoch2_permute_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

保存/恢复完整模型和已学router、五具名Adam moments/nextLR、游标及各rank RNG；核schema/route/stage/范围/seed/policy/两视图index/数据/代码/环境/发布身份。
轮内或轮边界恢复选择正确视图，不重新抽排列。拒T2/L14–24、旧L14–28无重排及其他路线，即使模型state键shape相同。
完成须实际2N覆盖、动态总步数、冻结保持、最终完整checkpoint重读及training_report PASS/TRAINING_PASS。
现有eval入口未注册schema495，本轮交付训练，后续评测另行隔离适配。

## 本地验证

```powershell
python -B tests/validate_samsone356m_mesh_l14_28_epoch2_permute.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_mesh_l14_28_epoch2_permute_delivery.py
```

真实tiny32/完整tokenizer/真实WAV/封存S2/两Gloo进程；47层eager-SDPA实际轨迹/共享参数/一次norm-head、五槽独立方程全梯度、发布完整strict继承、与原L14–28初始state/loss/梯度/Adam更新相等、与T2两轮tokens/排列plan/统计一致、全部4264 LR及采样、正确答案重映射/原清单保持/最长视图探针还原、33行两轮实际文本检查和轮内/轮边界model-Adam-RNG恢复、raw staging-owner及真实Bash零提交/一次mock提交/异常清理均纳入本地验收。
报告 `audit_reports/samsone356m_mesh_l14_28_epoch2_permute_validation.json` 和对应_delivery.json，最终交付检查绑定当前源码及旧来源保护。
已有离线依赖，无安装或网络；发布构造/tiny encoder-features/conda-vc是明确夹具。未读生产权重/全库音频，未测CUDA/NCCL、显存吞吐收敛准确率，不把本地PASS当生产GPU PASS。
