# Mizar S1 CED：第一遍／第二遍接 coda 的选项诊断

独立分析三个精确 `model--step-17313.ckpt`，每个模型完整运行 MMAU test-mini1000＋MMAR1000。
共六组读出、12000个选项决策；不训练、不自由生成、不执行官方自由生成评分。
本地维护核心代码，经用户 GitHub 同步到远程 Linux；生产权重、数据和 GPU 留在服务器。

## 绑定与六个出口

输出根默认：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1
```

每个目标读取下表 run 的 `formal/checkpoints/model--step-17313.ckpt` 和 `formal/runtime.json`。
run 相对于 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/`：

| target | run | 出口 |
|---|---|---|
| base | mizar_s1_ced_small_gbs256_5090/formal_20261026_193830617147305 | base_full |
| recursive | mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_20261028_160823559722647 | recursive_t1 / recursive_t2 |
| mesh | mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256 | mesh_t1_direct / mesh_t1_bridge / mesh_t2 |

普通循环的物理层轨迹：T1=`0..14,15..19`，T2=`0..14,5..14,15..19`。
两个出口都处理完整383位置，最后只做一次原final norm和原LM head，再读取382位置。

MeSH按原实现初始化五槽memory（slot0为原始输入embedding），保留prefix写入/read。
记第一遍中间十层输入为H0，输出为C1；原write router1以H0为query，将C1写入得到M1。
原read router1读取M1得到H1，也是原第二遍输入。以下router索引从0开始，0为prefix路由：

| 出口 | 进入原coda前的hidden | 是否执行第二遍／write2 |
|---|---|---|
| mesh_t1_direct | read_router2(M1, query=H0) | 否 |
| mesh_t1_bridge | read_router2(M1, query=H1) | 否；只计算正常read1来提供query |
| mesh_t2 | read_router2(M2, query=H1) | 是，原生两遍 |

direct→bridge隔离query改变；bridge→T2固定最终query/router，观察第二遍计算与写入的影响。
两个提前出口在第二遍之前计算，不访问第二遍状态。memory不跨题或forward保留。
分析使用未修改共享实现的mask、RoPE及decoder调用函数，不替换原forward。

## 固定输入、数值和评分

- 采用这三条CED路线原fixed20：32k mono、中心裁剪／右补20秒，再拆两段10秒进入原前端。
  不使用另一条原始Mizar分析路线的前20秒、BF16或其prefix缓存。
- 保留每个完整checkpoint自己的CED、已训练mapper、embedding和LM；只在同模型出口间复用prefix。
- 原题面及原选项顺序、小写、原训练tokenize的` <|endoftext|>`后缀、右截断／可见`!`补齐256。
  `126 audio + SEP0 + prompt256 = 383`，读出位置382。padding不改成不可见。
- FP32/eval/inference mode，no autocast、TF32 off、seed1234，`attention_mask=None`，无KV cache。
- 裸小写单token字母按实际原始槽位a…z，不含括号／前导空格／答案EOS，不拼入候选正文、不加only-letter指令。
  每个token必须是不同的普通词表token；完整49152词表参与归一化。
- 空槽保留原编号，logits/概率为null且不参加argmax；同分取原序首个有效槽。
  重复正文不删除。MMAU按唯一原文精确匹配优先，否则第一个大小写无关strip匹配。
  MMAR要求唯一大小写无关strip匹配，歧义／无匹配保留并计错，GT NLL/margin为null。
  不剥除官方选项正文中的标签形状文本，如`F. Scott Fitzgerald`。

MMAU沿原CED evaluator的parquet物理行序遍历，metadata提供原题面／选项／GT，优先ID.wav，
缺失时按原实现读取parquet音频。MMAR沿原metadata顺序与路径解析。
两者均核对既有官方metadata/scorer审计，但不调用官方生成评分器。
完整1000题分母不因GT无法映射而缩小，也不按模型答对或音频依赖筛题。
MMAU三组331/230/439，MMAR四组43/404/412/141。

2026-12-16修复：官方MMAU第731行（ID `7a1dcecc-d303-4759-940b-5d02d2a8c77e`）有八个选项，
旧版误限最多六项，在模型加载前报`invalid mmau record at 731`。
现在按原槽位支持2～26项，八选题保留原八段正文（包括原数据中看似拼接的内容），不修题、不裁到四／六项、
不删除或重新编号；候选a…h，正确原槽index3／字母d。`input_manifest.json`新增`option_layout_audit`记录数量分布。
本地同SHA官方元数据全量核验：MMAU为2项27题／4项948题／5项24题／8项1题；
MMAR为2项171题／3项10题／4项815题／5项3题／6项1题，原5题GT未映射政策保持。
两库2000题真实本地tokenizer／原训练tokenize方法检查已通过，含八个不同普通单token候选。
此前失败发生在`dataset.prepare`，未加载生产模型或落推理题；完整同步修复后可沿用默认输出根重提all。

保存选项原始logits、完整词表logsumexp/熵、词表argmax、词表概率p、候选内归一化q：

```text
p_j = exp(z_j - logsumexp(all vocabulary logits))
q_j = exp(z_j - logsumexp(valid candidate logits))
letter_mass = sum_j p_j
NLL_vocab = -log p_gold
NLL_choice = -log q_gold
NLL_vocab - NLL_choice = -log(letter_mass)
```

同时保存accuracy、H(q)、H(q)/log(K)、正确选项margin、top1-top2 margin、并列标记。
未映射GT参与完整accuracy，NLL等GT指标另报有效分母。候选字母总概率低时，候选内置信度应结合它解释。
熵下降本身不代表改进。跨checkpoint差异包含初始化和训练差异，不单独归因于架构。

## 提交：3090队列，三个单卡作业

先通过GitHub同步代码。远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh all --check-args
bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh all
```

`--check-args`不读权重／数据、不写输出、不调用vc。正式入口先检查三套checkpoint/runtime及数据文件，
验证包内历史源码摘要与各runtime的训练合同一致，再提交三个独立作业；每项`pdgpu-3090 / 1GPU / 8CPU / 32G / 1node`。
三个作业若同时调度共占三张卡，每项单进程、batch1，顺序处理两个benchmark。
使用原镜像与`mellow_c8204d8`，不安装升级依赖，无单独smoke前置作业。

提交报告和作业日志：`code/RSmol/log/mizar-ced-exit.<tag>.*`。
每个任务打印确切vc参数、日志及输出目录；`SUBMITTED`只表示提交成功，完成以目标report为准。
若需单独提交／重提：

```bash
bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh base
bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh recursive
bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh mesh
```

三个模型均严格加载完整音频state_dict，核对各自训练合同、源码、资产、step17313及geometry8,8,4。
不恢复optimizer/scheduler/RNG。基线复用原validator、asset audit和构造方式，并在strict load前先建FP32目的张量，
防止初始化资产dtype造成提前舍入；两个循环模型直接复用各自现有严格loader。

**已修复旧训练目录被删除导致的提交失败。** 那些目录在Git提交`0fc6456`中删除，
当前默认从分析包内`training_snapshot/code/RSmol/`读取精确历史源码，不再依赖仓库原训练目录。
快照含94份源文件／许可等文本，约0.88MB，不含权重／数据；`source_manifest.json`逐文件锁定LF归一化SHA：

| 模型 | checkpoint启动前的源码Git版本 |
|---|---|
| base | cf4ba26f60ae88002b50c489fc72a6da112ebe6e |
| recursive | 232fa624edc126d3f88a911ca13ccb7c71ebaeb6 |
| mesh | b97cacfd81c12832aff4a56971b9fd9e6359e440 |

保留完整原route目录层级及全部参与`code_digest()`的py/sh，不改写历史模型或contract。
提交前在CPU核对runtime合同摘要、route、训练code_sha与快照；GPU仍执行原checkpoint/资产/strict loading审计。
两个共享循环实现与这三版历史源码逐字一致，先从当前已验证文件导入，原adapter的模块来源检查保持。
缺文件、额外源码、改动、错误runtime SHA均拒绝。服务器无需Git历史、联网或手动恢复目录，
只需同步完整新包；原远程checkpoint、runtime和外部组件资产仍须存在。
可用`--route-base /absolute/path/to/mellow_official_training_c8204d8_adamw_cosine`显式指定同一源码的其他位置，
但仍必须与包内锁定版本和runtime匹配，不豁免来源校验。

可选数据位置覆盖：`--mmau-dir`、`--mmar-dir`，以及`--mmau-metadata/--mmau-parquet/--mmau-audio-root/--mmau-scorer`、
`--mmar-metadata/--mmar-audio-root/--mmar-scorer`。`--output-root`为共同实验根，自动追加各target子目录。
compute端conda根可用`RSMOL_CONDA_BASE`覆盖。

## 续跑、验证和输出

每个目标目录有：

| 文件 | 内容 |
|---|---|
| run_config.json | 精确checkpoint/runtime摘要、协议、分析／训练源码、环境与数据身份 |
| input_manifest.json | 完整2000题原始metadata／原序／空槽／GT映射、官方审计、输入文件摘要 |
| questions.jsonl | 每题完整出口结果、token IDs、输入／waveform／模型prefix指纹、实际层轨迹 |
| analysis_report.json | RUNNING／FAILED／PASS、覆盖、原生对齐、参数／buffer不变审计与失败详情 |
| summary.json / summary.csv | 总体、两个benchmark、能力组的正确率及各指标／有效分母 |
| paired_summary.csv | 同checkpoint出口变化、纠错／退化、JSD和配对bootstrap区间；基线为空表 |

每题将本模型所有出口一起校验并fsync落盘。相同身份重提相同目标时跳过完整题，不重复推理。
只允许备份并修复末尾未完成写入；完整坏行、重复题、异源输入、不同代码／模型／环境拒绝续写。
失败保留已有题和report，修代码导致身份变化时使用新的output-root。
输入文件在启动时做bytes/SHA审计，结束复核；分析和训练源码结束复核。
参数及persistent buffers前后完整摘要必须一致。
每个benchmark首三题与最后一题比较完整词表logits：分析器T2与原生forward，atol/rtol均2e-5；
续跑的首个新题也对齐。基线使用原生forward并只读核验实际30层轨迹。
日志每10个新题打印进度，`LOOP_EXIT_COMPLETE`后目标report必须为PASS／完整2000题。

## 完成后汇总、打包回传

三个目标都完成后，在服务器登录节点运行CPU汇总（不加载模型、不使用CUDA）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash mizar_ced_loop_exit_analysis/run.sh collect
```

它核对三项完整覆盖、相同题单、相同prompt token IDs和fixed20波形指纹，输出：

```text
<output-root>/combined/questions_merged.jsonl
<output-root>/combined/paired_changes.jsonl
<output-root>/combined/summary.json
<output-root>/combined/summary.csv
<output-root>/combined/paired_summary.csv
<output-root>/mizar_ced_loop_exit_results.tar.gz
```

候选内JSD、纠错／退化及NLL/accuracy等差值均以after−before定义。
配对比较含普通循环T1→T2、MeSH三个配对，以及三模型完整出口的两两比较。
置信区间按题配对bootstrap2000次、seed1234、95% percentile，各组独立区间。

**回传整个`mizar_ced_loop_exit_results.tar.gz`即可**：含三个目标原始JSONL／身份／manifest／report和合并数据，
不含权重或音频。也可直接回传整个output-root。仅CSV不足以完成逐题内部分析。
本地解压后，如需重建汇总，在有NumPy的Python环境执行：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge\code\RSmol
python -B -m mizar_ced_loop_exit_analysis.collect --output-root C:\absolute\returned\result_root
```

## 本地验证边界

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge\tests
python -B validate_mizar_ced_loop_exit_analysis.py --require-tensors --dependency-dir ..\.codex_audio_cutoff_deps
```

已有依赖目录是本地可选测试资源，不是生产入口依赖。验证包含真实小型30层基线／20物理层循环模型、
eager/SDPA、原生logits等价、两种MeSH query独立复算、第二遍干预不改变提前出口、跨题memory隔离、
383位置完整coda和参数不变；另有明确合成2000题／12000决策导出打包、坏行／续跑和模拟vc测试。
本地CPU成功不表示生产checkpoint、音频、CUDA或3090运行成功。
报告位于`audit_reports/mizar_ced_loop_exit_analysis_validation.json`。
初版22项检查通过；缺源码修复另增加包内94文件／原contract摘要、无旧目录无Git的CPU提交预检、
错误SHA/改动/额外文件拒绝、三模型统一来源及真实历史route导入回归。
八选项修复后31项全部通过、零跳过；真实CPU使用Torch2.9.0+cpu／Transformers4.54.1。
完整本地2000题metadata／tokenizer审计另见`audit_reports/mizar_ced_loop_exit_analysis_official_inputs.json`。
复现（只读本地元数据和tokenizer，无音频／模型）：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge\tests
python -B audit_mizar_ced_loop_exit_official_inputs.py --dependency-dir ..\.codex_audio_cutoff_deps
```

该脚本默认使用本地`C:\Xlance\assets`下已有metadata/tokenizer，可传`--mmau/--mmar/--tokenizer`覆盖。
Python3.10语法、两份Bash语法和差异空白检查通过。
首次沙箱访问失败及首次空CSV导出失败分别保留在同名前缀的initial报告，最终报告为PASS_LOCAL。
本次没有自动stage/commit/push，也没有提交真实GPU作业。
