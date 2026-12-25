# RePool V2-A/B/C：RQ1—RQ4内部分析

本包只做最终step8528的选项字母位置分析。MMAR1000为主研究集、MMAU test-mini1000为复现集。6个main任务和6个restore任务，均为计算节点单卡3090；不是登录节点推理，不进行训练或自动Git推送。

## 固定模型与加载来源

| key | 最终run | schema | 加载器 |
|---|---|---|---|
| v2a | formal_20261224_182514223426759 | 505，init214_restart_v2 | samsone356m_joint4_v2a_init214_eval.runtime |
| v2b | formal_20261224_152844107469485 | 506 | samsone356m_joint4_v2bc_eval.runtime |
| v2c | formal_20261224_171031235615635 | 507 | samsone356m_joint4_v2bc_eval.runtime |

完整目标路径固定为：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_init214_restart_v2/formal_20261224_182514223426759/formal/checkpoints/model--step-8528.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2b_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_152844107469485/formal/checkpoints/model--step-8528.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2c_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_171031235615635/formal/checkpoints/model--step-8528.ckpt
```

A需保留原初始化来源：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a_5slot_fp32_4epochs_gbs128_two_cycles_v1/formal_20261224_142747646616607/formal/checkpoints/model--step-214.ckpt
```

B/C需保留原发布`/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt`。已有加载器核严格合同/来源、完整模型库存、FP32/finite、P1/P2独立和目标逐值恢复。本包不放宽加载器，不恢复optimizer/scheduler/RNG，不重置学得Gate/P2/V/O/u。A有额外214历史，跨模型不是同初始化单因素对照。

## 实验库存与复用

### RQ1：六条件×全部K个循环移位

- Early：最终权重下第一遍记忆，经FinalRead(M1,Rf(originalX2))和实际L29–32 Coda，不是E1 checkpoint。
- Full：原生完整路径。
- RePool-Off：新增残差全零，仍执行完整Core2和Coda。
- RePool-Donor：只换分支raw1500、实际mask和native average；差分使用Donor自己的P2(new)−P2(native)。正确原生50token和目标第一遍不变。
- RePool-Coarse：每个原30帧窗口内连续3个有效帧求均值、重复到原位置；invalid帧、mask和正确native average不变。保持有效窗口均值，因此线性K的窗口均值、动态β/Gate理论保持；只破坏局部细时间结构。
- Query-Donor：同一正确音频＋独立来源的Donor Question/Options额外执行Prelude和Core1，只使用其学得Query，注入/续算仍为原题。匹配同任务、K和归一化后非空region支持，限定同Donor依赖组件，近似匹配文本长度；不读答案/模型表现。没有合法配对则该题不执行本条件，记录资格原因；其他条件不删题。

来源按原source/重复编码字节合并，同任务按实际处理时长来源配对，避免全库被任意Donor复用连成单个组件。五折按来源+Donor组件隔离。新的plan只在本实验独立输出根构建一次；不是套用旧MMAR header计划。每题保留实际长度与header估计差异。MMAU沿已有官方reader的文件优先/Parquet原编码字节回退，编码字节只缓存到输出根、不改数据集、不转码。

RQ1每个视图共用目标第一遍；Query-Donor需要一次额外前半段。候选按原内容对齐，先题内1/K平均、再题等权；不是K!全排列、不是多视图投票后的分数。主推理在最后` answer: `空格位置取候选字母logits，不喂GT、不生成完整答案。

### RQ2：原序1000题

共同：Fixed-Fusion、Fixed-Fusion-Frozen-Gate、Mean-Gate、Unit-Gate，以及3个Shuffle种子1701/2903/4517。Fixed-Fusion按force_prior语义同时重算Gate；Frozen-Gate对照只改变β。Mean/Unit及每个Shuffle另有最终注入总范数匹配版本。Shuffle在同段、同有效帧数窗口间置换，partial窗口不与完整窗口交换，invalid不动，同题不同顺序和模型共享随机置换。

范数匹配对每段最终新增残差做Frobenius尺度匹配，只控制总能量，不保证窗口方向/归一化后状态相同。干预近零且Full非零时不强行放大，记录`defined=false`；统计只在定义有效的相同题集比较，原始决策仍保存。

B：Head-Mean和3种Head-Swap（1/2/3循环错配），均另有范数匹配版。只换融合后注意力，保持V/O及正常Gate；比较O输出共同坐标空间的head Gram/范数，避免直接比较异坐标96维子空间。独立测试还验证一致重编号p/V/O不改函数。

C：Full/Detail-Only/Relevance-Only/Off四格，保存两分支交互。Mean/Unit Gate会同时使中心化Relevance为零；不能只解释为定位损失。Uniform只关闭Detail，不能冒充C总Off。固定300题restore任务额外做只Shuffle Detail或只Shuffle Relevance，另一项保持正常，各3种子及范数匹配。

上述“另一项保持正常”严格适用于原始分支专属Shuffle；伴随的NormMatched条件会对最终合成残差整体缩放，也会改变未Shuffle分支的幅度。两者分别回答分支位置依赖和固定总注入尺度下的敏感性，不将范数匹配版当成另一分支幅度完全不变的干预。

### RQ3：在Full/Off正常分支上直接采集

边界：Core2 L14注入后入口、L18/L22/L25/L28完整Block输出、FinalRead、L32输出pre-FinalNorm、FinalNorm后。Audio/Question/Options正文/Answer cue为主，另保存label、SEP1/2、format、readout。

每层保存区域原范数/差分/相对差分、状态及差分方向、下一RMSNorm后距离。Options逐候选正文平均差分，候选等权，保存Gram、区别性分子/总能量分母与R；总能量接近零则R未定义而非伪造高比例。另存write1/read_final重叠及`D_FinalRead=alpha*(U2_Full−U2_Off)`残差。候选对齐logits和正确margin连接实际决策；几何不冒充信息消失的因果证明。

模型准入另存学得gamma/β与Gate向量、逐tensor P2相对P1范数/差异、B的V/O偏离单位阵、C的relevance gamma/u尺度；最终checkpoint参数不能替代历史训练梯度，后者未随结果提供时明确不可得。

### RQ4：固定来源分层300题

两个数据集分别按任务、难度、K和时长桶轮转，优先独立来源；不看答案或模型输出，A/B/C共用。Off→Full在第二遍L18/22/25/28后分别替换Audio/Options正文/Answer/all，再从下一层继续；固定原题记忆、Router Query、mask、RoPE。L22/28补Options+Answer，L22三区域反向Full→Off，Self-L18保持Off。all-state恢复是严格端点控制。报告绝对NLL/margin/准确率变化，不使用分母接近零的恢复率。

OA2四格在全部1000题原序执行：Full/Off/Full-KO-OA2/Off-KO-OA2。仅第二遍L14–28全head Options Query→Audio K/V边屏蔽。统计RePool收益在正常/阻断下的差中差，不能只看Full+KO掉点。

## 远程运行：先main，再restore

本地审阅新增实现及同步清单，用户自行commit/push；助手不自动暂存/提交/推送：

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_repool_v2_internal_analysis/sync_files.txt
git diff --cached --stat
git commit -m "Add RePool V2 RQ1-RQ4 internal analyses"
git push
```

远程RSLAM仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh main --check-args
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh main --preflight-only
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh main
```

最后一条提交6个独立计算节点作业，`pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`，沿已有镜像与mellow_c8204d8；CPU准入全部成功且各CPU子进程退出后才调用vc。CPU失败零提交，完整traceback留在CPU报告。

main全部完成后：

```bash
bash code/RSmol/samsone356m_repool_v2_internal_analysis/run.sh pack main --diagnose
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh restore --preflight-only
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh restore
```

restore另提交6个单卡作业，提前核main对应任务PASS及绑定。首次不要直接提交`all`，它需要restore的main先已完成；`main`与`restore`是正常两阶段入口。默认wrapper不带target等价`main`。

也可逐项提交，互为替代，不要与批量入口重复：

```bash
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh v2a_mmar_main
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh v2a_mmau_main
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh v2b_mmar_main
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh v2b_mmau_main
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh v2c_mmar_main
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh v2c_mmau_main
```

六个恢复任务把各自后缀`_main`改为`_restore`。

可选小规模GPU smoke仍提交计算节点，并与formal输出隔离；main/restore使用同一smoke题数，所选是固定restore子集的前N题，故可先验证缓存恢复链：

```bash
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh main --smoke-rows 2
# 六个smoke主任务完成后：
bash code/RSmol/run_samsone356m_repool_v2_internal_analysis_3090.sh restore --smoke-rows 2
```

smoke不会放行formal打包，正式仍用不带`--smoke-rows`的main/restore。

## 输出与续跑

默认根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_repool_v2_internal_analysis_step8528_fp32_v1`。

- `formal/<variant>_<benchmark>_<main|restore>/<exact_run>/step-8528/`：绑定配置、catalog、全视图BPE/query、plan、模型准入、逐题记录、进度及报告。
- `_plans/<benchmark>.json`：独立来源/音频/Query配对、五折与300题选择，只建一次并封存。
- `_frontend_cache/encoder`：冻结raw1500/native50，编码器/预处理/输入指纹完全一致时跨模型复用。
- `_frontend_cache/projector`：各自P1指纹绑定，禁止跨权重复用。
- 每个main的`_state_cache/`：只保存300题第一遍及Full/Off的四个恢复边界，用于后续restore；不回传，不应在restore前删除。
- `compact/row_*.npz`：原序router概率、gate、局部注意力、注入范数和有效帧数，允许回传。

无持久KV缓存。main同题视图的所有干预复用目标第一遍；恢复任务使用远程封存状态，只跑相应后缀。状态缓存绑定checkpoint/source/数据/prefix/BPE及数组checksum。不同权重、代码或输入不能混写续跑。逐题fsync/checksum，进度落后可补齐；坏完整行拒绝、断尾按既有storage先备份。原身份重提交只续缺失后缀，已完成任务不再执行Transformer。代码更新后不要强行复用旧输出根。

## CPU汇总、诊断与回传

```bash
bash code/RSmol/samsone356m_repool_v2_internal_analysis/run.sh summarize main
# 全部12项完成后：
bash code/RSmol/samsone356m_repool_v2_internal_analysis/run.sh summarize all
bash code/RSmol/samsone356m_repool_v2_internal_analysis/run.sh pack all --diagnose
bash code/RSmol/samsone356m_repool_v2_internal_analysis/run.sh pack all
```

汇总写到输出根`analysis_summary/`，包含题等权Accuracy、raw/校准NLL、正确margin、纠正/破坏/预测翻转、顺序JS/TV、一致率、OA2和C分支交互。校准按来源+Donor依赖五折，Full共同温度为主要干预损失口径，独立条件T辅助；restore300只使用主实验Full温度，不在小子集重新调T。5000次配对组件bootstrap及预先划分的RQ1/Gate/Head/OA2/Restore家族同时区间，不含训练seed变异；3个Shuffle先题内平均，不能当3N独立题。近零范数匹配不适用项如实保留并在统计中排除相应配对。

strict Accuracy保留全部题、无唯一目标题保守算错，目标损失只用唯一目标；另给文本等价正确率。重点配对须结合样本覆盖、时长匹配子集和跨任务解释。最终科学HTML与更细稳健性分析待结果回传后在本地做，不从当前夹具分数推论真实性能。

回传tar：`samsone356m_repool_v2_internal_analysis_all_results.tar.gz`。只打包允许列表中的compact科学输出，带逐文件SHA/大小manifest，明确排除frontend/raw/音频/权重/全hidden/prefix及`_state_cache`。`--diagnose`只读列每任务状态、题数及原worker traceback；不会把FAILED改PASS。CPU汇总不需要生产权重；结果包保留所有重新统计需要的候选logits和配对计划。

## 本地验收边界

真实32层小Llama、原producer的V2-A/B/C RePool模块、非零动态β/Gate/P2/V/O/u及独立密集方程对照；所有原序条件、四个循环视图、层级几何与四层恢复，参数不变和hook回收。续跑、状态checksum、输入绑定、CPU失败零vc、smoke不打包为formal等检查见`audit_reports/samsone356m_repool_v2_internal_analysis_validation.json`。

本地无生产checkpoint、完整音频和CUDA；音频reader/实际编码在相应流程测试中使用明确夹具。本机SoundFile/TorchAudio若不可用，不声称真实解码或3090显存/吞吐已通过。正式GPU及远程权重验证由CPU准入与worker原生对照记录。浮点误差只记录，不再用任意严格atol中止几何分析；shape/finite/完整性仍严格。
