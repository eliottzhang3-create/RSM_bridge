# Samsone356M：第二轮选项重排与新种子复验 T1–T4

四个独立的发布初始化、S2-only训练。按T1→T2→T3→T4依次复制、修改和完整验证；上一版全部通过才创建下一版。

| 实验 | 训练包 | 架构 | seed | 第一轮 | 第二轮 | schema |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | samsone356m_t1_nonloop_epoch2_permute | 原生32层，无router/槽 | 1234 | 原选项顺序 | 均匀24种排列 | 491 |
| T2 | samsone356m_t2_mesh_l14_24_epoch2_permute | L14–24 MeSH，32物理/43逻辑 | 1234 | 原选项顺序 | 与T1逐题相同排列 | 492 |
| T3 | samsone356m_t3_mesh_l14_24_seed2026 | L14–24 MeSH，32物理/43逻辑 | 2026 | 原选项顺序 | 原选项顺序 | 493 |
| T4 | samsone356m_t4_nonloop_seed2026 | 原生32层，无router/槽 | 2026 | 原选项顺序 | 原选项顺序 | 494 |

T4与T3使用相同的新seed。T3/T4用于复验种子影响，不做选项重排。
Baseline复制原schema467；MeSH复制原schema483，执行L1–13→共享L14–24两遍→L25–32→一次FinalNorm/head。
Core复用原Parameter，保留全部32物理层，原五槽六router/28830新增参数/零W和原bias/query-write-read公式保持。
本轮没有U输出条件化、Choice CE、额外Norm/重注入或辅助loss。旧训练和评测文件保持。

## 数据视图与监督

原 `data/Mizar/s2_samsone_paths_filtered_v2` 只读，不重建manifest，不使用另一个ADQA-v3清单。
训练wrapper的CPU准入为本实验自动构建独立index_cache，无需用户先执行数据准备。

T1/T2每行保留原第一轮tokens，并保存第二轮tokens。排列由固定seed1234、原数据seal、sample_key、epoch2决定，使用SHA256拒绝采样选择24种排列之一；无全局RNG、线程/rank状态或Python进程hash参与。
允许恒等排列，正确答案位置不被强制移动；第二轮每题固定一次排列，恢复时保持，不在每次读取时重新抽签。T1/T2使用相同代码和数据身份，得到逐题完全相同的排列及文本编码。

正确槽位通过原索引的逆映射计算。例如 `[原c,原a,原d,原b]` 将原 `c) 正确正文` 更新为 `a) 正确正文`。
按原question/choices构造新prompt，同时更新gold index/letter；答案仅更换前面的标签字符，正确答案正文保持。重复选项正文仍按原槽位身份映射，不通过文本搜索重新挑gold。
所有样本仍监督完整“字母＋原正确正文＋EOS”，原native lowercase/ASCII/prune/精确answer cue/SEP-audio50-SEP和答案mask保持。
两视图均完整tokenize，8192超长立即失败，不截断、不使用旧500限制；记录各轮最大长度和全局最长的epoch/row，GPU最长序列探针覆盖全局最长视图后恢复原epoch、model和RNG。

索引 `records.jsonl` 含原编码和 `epoch2` 派生编码；`permutation_plan.jsonl`保存所有行的new_to_old、原/新gold、元数据/输入/答案摘要。
`index.json`保存绑定、两轮最大长度、24类排列计数、identity/changed题数和原/新正确答案位置分布。原manifest不是被改写的数据源，派生视图有独立seal。
训练按当前epoch选视图；`TEXT_EPOCH_VIEW`日志和metrics.text_epoch标明当前轮，最终training_report保存policy与排列统计。
音频路径/样本数/每轮样本顺序均保持，原音频staging库存不翻倍，两轮共用同一私有raw副本。CPU仅metadata/text准入，不重扫全库音频stat/open/decode。

T3/T4的data.py/train.py/smoke.py直接保留各母本，原文本两轮不变；只在contract把训练seed改为2026并绑定实验身份。每轮顺序为randperm(seed+epoch)，各rank训练Python/NumPy/Torch/设备RNG为seed+rank。
构造器保留原固定seed后strict加载发布模型；所有初始权重完整继承，MeSH routers固定零W/原bias，所以新训练seed改变训练采样及训练RNG，不重新随机初始化发布权重。

## 共同训练条件

唯一默认完整来源：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。
SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，完整strict继承后FP32，new Adam/schedule/RNG/step0，不加载项目Stage1或旧最终4264。
两轮、8GPU×micro4×GA4=GBS128、动态2*ceil(N/128)步、5%linear warmup+cosine、逐轮无放回randperm、保留尾批、不补齐/丢尾/跨轮拼尾。历史N272824为4264步/warmup214/545648曝光。

| 参数 | 首次更新 | 峰值 | 最终更新 |
| --- | --- | --- | --- |
| Projector | 1e-6 | 3e-5 | 3e-6 |
| 全LM32 / FinalNorm | 1e-6 | 5e-5 | 5e-6 |
| MeSH六routers，包括read_final | 1e-6 | 1e-4 | 1e-5 |

沿参考direct-S2路线的LR数值（其命名为s1lr，数据仍仅S2）。Baseline四组、MeSH五组原具名AdamW；原WD/betas/eps/foreach-fusedFalse保持。
原rank-local micro答案EOS token均值→实际micro/活跃rank均值CE，GA/DDP后globalclip1。无独立read_final LR。
冻结Whisper/pooler eval、SEP及绑定embed-head；Projector/全部32层/FinalNorm/MeSH routers训练。
FP32参数/激活/梯度/moments，dropout0/noAMP-TF32-Scaler/noKV-noactivation checkpoint。原SoundFile逐声道16k→mono→首30秒/右补480000→Whisper50保持。
Baseline与MeSH分别32/43逻辑调用，非等FLOPs；准确率、收敛、显存和吞吐待远程实际结果。

## GitHub同步及四个提交命令

Windows本地只改代码，通过用户GitHub同步到远程Linux，资产和GPU均在远程。
以下命令交用户审阅执行，本轮不自动git add/commit/push；清单包含本轮源码/母本依赖/测试/小型报告和文档。

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git add --pathspec-from-file=code/RSmol/samsone356m_epoch2_permute_seed_ablation/sync_files.txt
git diff --cached --stat
git commit -m "Add Samsone356M epoch2 permutation and paired seed experiments"
git push
```

远程RSLAM根分别提交，每条各一个8卡任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
# T1: Baseline, seed1234, epoch2 permutations
bash code/RSmol/run_samsone356m_t1_nonloop_epoch2_permute_3090.sh
# T2: L14-24 MeSH, seed1234, same epoch2 permutations
bash code/RSmol/run_samsone356m_t2_mesh_l14_24_epoch2_permute_3090.sh
# T3: L14-24 MeSH, seed2026, original options both epochs
bash code/RSmol/run_samsone356m_t3_mesh_l14_24_seed2026_3090.sh
# T4: Baseline, seed2026, original options both epochs
bash code/RSmol/run_samsone356m_t4_nonloop_seed2026_3090.sh
```

可先各加 `--check-args`，标准库零资产预览；`--preflight-only`只做CPU准入，不提交GPU。正式入口先CPU核原权重和S2/两视图，再一次vc。
默认pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。四个任务各需8卡，可排队，不保证同时获得资源。

## 输出、恢复与实验对照

各route以对应package为前缀：Baseline后缀 `_fp32_2epochs_gbs128_s1lr_v1`；MeSH后缀 `_5slot_fp32_2epochs_gbs128_s1lr_v1`。
输出 `outputs/RSmol/<route>/formal_<timestamp>/formal/`，各自log/index_cache/job及 `/dev/shm/samsone356m_<t1|t2|t3|t4>_s2_<token>`独立。
shared-first后台raw staging，全部完成后optimizer边界全rank切换；原32GiB余量/owner-token/先回收线程再清理保持。
历史N最终 `formal/checkpoints/model--step-4264.ckpt`，实际总步数依准入geometry。

首次不传resume。恢复在相同wrapper传 `--resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt`，只允许本实验原outer最新完整未完成快照。
完整恢复模型/已学router、4或5具名Adam moments/nextLR、游标和各rank RNG；绑定seed、policy、排列算法、两视图index seal、源dataset seal、代码/环境/发布身份。
轮内/轮边界恢复不会重新抽排列，也不会继续使用错误epoch。即使shape相同，T1/T4或T2/T3、旧467/483等均拒绝跨实验恢复。
完成需实际2N覆盖、动态总步数、冻结保持、完整checkpoint重读及training_report PASS/TRAINING_PASS。
现有评测入口未登记491–494，本轮仅交付训练；后续评测需隔离注册新schema。

T1/T2分别与已有seed1234同架构原顺序训练比较重排效果；T3/T4提供seed2026架构配对。两次seed属于小规模复验，不能单凭两次给出稳定统计结论。

## 本地验证

```powershell
python -B tests/validate_samsone356m_epoch2_ablation.py --variant t1 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_epoch2_ablation.py --variant t2 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_epoch2_ablation.py --variant t3 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_epoch2_ablation.py --variant t4 --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/validate_samsone356m_epoch2_cross.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
python -B tests/check_samsone356m_epoch2_delivery.py
```

已有离线依赖，真实tiny32 Transformer/完整tokenizer/真实WAV/封存S2/两真实Gloo进程；原生32或MeSH43方程/梯度/冻结、完整发布状态继承、新Adam、全部4264 LR、精确采样、两视图gold映射/线程-RNG独立/重复正文槽位/原manifest保持、最长视图smoke和33条两轮trainer/实际文本断言/轮内轮边界完整model-Adam-RNG恢复，以及真实Bash的CPU失败零提交/成功一次mock vc/失败清理。
跨版验证相同T1/T2排列与tokens、T3/T4原视图、paired seed/初始状态和同架构梯度/母本forward、跨实验和变更policy恢复拒绝、四私有tmpfs。
`parent_sources.json`保护520份原文件，最终交付检查核当前源码hash/身份、schema唯一、母本核心逐字节、预览资源和独立路径、同步清单及RM历史字节。
报告为 `audit_reports/samsone356m_epoch2_<t1|t2|t3|t4>_validation.json`、`samsone356m_epoch2_cross_validation.json`、`samsone356m_epoch2_delivery.json`，具体条数/耗时以报告为准。
发布构造/tiny encoder-features/conda-vc均为明确夹具；未读生产权重/完整真实音频，未执行CUDA/NCCL、真实vc或训练准确率测量。本地PASS只代表上述本地验证。
