# Mizar S1 CED：原生两遍与五槽观测，Clean/Silence

本轮观察完整原生MeSH两遍和五槽分工，加入普通循环Clean/Silence对照。
不训练、不删除槽、不替换router均值、不敲除注意力，也不把slot0全部解释为原始锚点。
本地Windows维护核心代码→用户GitHub同步→远程Linux生产资产和计算节点执行。

## 单卡3090提交

完整同步[sync_files.txt](sync_files.txt)列出的本包、共享实现和上一轮历史快照后，在远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_ced_native_slots_analysis_3090.sh --check-args
bash code/RSmol/run_mizar_ced_native_slots_analysis_3090.sh
```

默认`--target all`：**只提交一个vc作业，pdgpu-3090／1GPU／8CPU／32G／1node**。
同一张GPU先运行MeSH完整2000题，再以独立Python进程运行普通循环完整2000题；前进程退出后才加载后模型。
一个目标失败仍尝试另一个，作业最终非零退出。不是同时申请两张卡。
沿原镜像`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，compute端激活`mellow_c8204d8`，离线不安装依赖。
提交入口CPU检查文件和原runtime源码合同，不加载Torch/CUDA模型；GPU工作仅在vc分配的计算节点执行。
登录节点提交入口只依赖Python标准库，可以直接使用`base`，不要求安装NumPy/Torch。
NumPy数组读写和诊断模块延迟到实际计算/汇总加载；计算节点仍由`run.sh`激活`mellow_c8204d8`。
`--check-args`不读资产、不写输出、不调用vc。

仅重提一个目标（每次仍一个单卡作业）：

```bash
bash code/RSmol/run_mizar_ced_native_slots_analysis_3090.sh --target mesh
bash code/RSmol/run_mizar_ced_native_slots_analysis_3090.sh --target recursive
```

默认结果根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1
```

自动追加`mesh/`、`recursive/`。可用`--output-root`覆盖。
沿用上一轮`--mmau-dir/--mmar-dir`及metadata/parquet/audio-root/scorer覆盖参数和`--route-base`；
源码默认使用上一轮随包交付的94文件历史快照，不依赖已删除的旧训练目录或服务器Git历史。
新包`parent_sources.json`锁定117份复用依赖，原分析、训练和共享decoder均不修改。

## 精确模型与实验量

沿用上一轮固定完整音频step17313 checkpoint与同run的formal/runtime.json：

| target | 相对outputs/RSmol的run |
|---|---|
| mesh | mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256 |
| recursive | mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_20261028_160823559722647 |

两者均20个物理层、原生30次执行，轨迹`0..14,5..14,15..19`；MeSH另有5槽／3write+3read。
每target完整MMAU1000＋MMAR1000，每题Clean与Silence各一条原生两遍轨迹。
总计8000条原生轨迹；复用原MeSH3出口、普通循环2出口，行为读出共20000条。
每个MeSH轨迹另有3阶段×（5槽＋实际read）=18组Decision lens，共72000组，独立于行为出口计数。

完整模型strict加载，包含各自已训练mapper/LM/router，不恢复optimizer/scheduler/RNG。
FP32/eval/inference_mode、noAMP、TF32off、seed1234、原位置/因果mask、无KV cache。
Clean完整保留原fixed20 mono32k中心裁剪／右补，126audio+SEP0+原prompt256=383。
题面原小写、原EOS和可见bang padding不变，首答案logits在382，不输入GT或生成答案。
Silence为640000个FP32零波形经该模型原CED及已训练mapper产生的音频embedding，**不是清零embedding或memory**。
零波形音频前端每模型首次计算并缓存常量音频段，替换prefix的0..125；SEP/文本逐值不变。
每benchmark首3/末题及resume首题，重新完整构造零波形prefix证明缓存路径等价。

MMAU原parquet行序／ID.wav优先fallback、MMAR原metadata行序、完整分母和原槽保持。
MMAU八选题原行731已支持a…h，仍保留原八段正文；MMAR5道GT不唯一映射保留计错，GT指标null。
主指标继续原裸小写字母accuracy、完整49152词表概率p、候选归一化q、两种NLL、熵、letter_mass和margin。
不是官方自由生成成绩。`NLL_vocab-NLL_choice=-log(letter_mass)`，所有对数为自然对数。

## RQ1：位置区域、循环阶段与路由分化

使用只读module hooks记录真实原生forward，不替换模型forward、不打开会改变计算的开关。
记录prefix、loop1、loop2的每个write/read五槽概率，query分别严格核对为P、H0、H1。
记录每个实际逻辑层输出的逐token RMS，及两遍对应十层输出的余弦和相对变化。

互斥区域：Audio0..125、SEP126、Question、Options、EOS、Padding、Boundary、Special。
Decision382为额外overlay，其底层区域单独记录；不是已生成答案token。
题面按原构造过程生成Question/逐选项字符区间，fast tokenizer offsets映射后要求IDs与原tokenize逐值相同。
题内任意`a)`不会被误当边界；空选项仍保留标签；BPE非空白字符跨区域／跨选项时归Boundary。
仅空白token归Boundary，零offset非EOS特殊token归Special；padding按原audit mask识别但仍在模型中可见。
本地官方2000题offset审计显示Decision全部落在可见padding，这一事实在结果中明确记录，不改输入。

每题每区域记录概率、entropy、最大权重、argmax槽比例；另记录loop2−loop1概率差/JSD及Clean/Silence差。
`routing_question_means.csv`先在题内按token平均，再进行题间统计，不把token数当独立样本数。
`routing_region_contrasts.csv`预定Clean下Audio→Options、Audio→Decision、Options→Decision的逐槽概率差，
按题bootstrap2000次seed1234，分别all/MMAU/MMAR；95%区间为未多重校正的逐项区间。
路由区域差异受位置/上下文共同影响，只称区域分化，不直接宣称纯模态专门化。

## RQ2：原生行为与音频依赖

保留上一轮行为定义：

```text
recursive_t1：第一遍后接原coda
recursive_t2：原生两遍
mesh_t1_direct：read2(M1,H0)接原coda
mesh_t1_bridge：read2(M1,H1)接原coda
mesh_t2：read2(M2,H1)接原coda
```

原生观测先完成并关闭全部observer hooks，额外行为分支沿上一轮实现，不将其状态写回原生轨迹。
保留每模型Clean/Silence下T1→T2增益，以及按同题计算的Clean增益−Silence增益。
collect额外计算MeSH增益−普通循环增益，direct/bridge分别报告，不选有利出口。
主结果全部2000题；纠错/退化/两遍都正确/都错误用原始逐题行为重建，不筛主题单。
这些对照检验输入音频依赖，不单独定位Audio端/文本端因果作用；本轮没有模态slot消融、均值router或注意力敲除。

## RQ3：五槽来源、几何与答案可读性

每个token各有5槽。记E为初始embedding、P为prefix输出、C1/C2为两遍中间十层输出：

```text
M_b = indicator(b==0)*E + wpre_b*P + w1_b*C1 + w2_b*C2
Read = r0*E + dot(r,wpre)*P + dot(r,w1)*C1 + dot(r,w2)*C2
```

未完成阶段的来源系数为0，slot0在初始化后仍正常累积全部写入，不是不可变锚点。
按原FP32加法写入顺序重建4个memory快照，三次重建read必须逐值等于真实H0/H1/coda输入。
同时FP64来源公式重构各槽并审计FP32舍入差。保存4来源逐token Gram、RMS及Decision原向量。
逐阶段保存各槽RMS/两两余弦/实际写入RMS，以及实际读出分量r_b*M_b的RMS/与总read余弦。
保存各来源有效系数、实际来源向量RMS/与总read余弦、带符号投影份额，及槽分量抵消比。
路由JSD在FP64计算并处理softmax精确零概率，避免0乘log(0)污染统计。
投影份额=sum(dot(component,total))/||total||²，非零总向量时和约1，允许负数；不是softmax来源概率。
余弦/比值零分母在NPZ为NaN、JSON为null，并报告各区域有效token数。
同位置槽最多由4来源张成，不能把5槽默认称为5种独立语义。

Decision lens：在prefix写入、loop1写入、loop2写入后，分别对slot0..4及实际read直接应用原FinalNorm+head。
不额外走coda，不训练probe，完整49152词表归一化；保存候选指标、top10词表IDs/原token字符串、GT字母词表排名。
输入RMS及零向量标志与lens一起保存。Norm会消除很多尺度差异，不能把单槽可解码性当实际原生贡献。
不在Audio位置以答案字母正确率推断声学语义；其时序上尚未看见未来问题/选项。

## 输出与数组格式

每个target：

| 文件 | 内容 |
|---|---|
| run_config.json | 完整模型/协议/环境/源码/输入身份，固定trace题单 |
| input_manifest.json | 完整2000题原metadata和选择/原槽/GT审计 |
| questions.jsonl | 每题两条件行为、全部区域统计、18组lens、原token/输入指纹及数组绑定 |
| arrays/mmau或mmar/*.npz | 每题两条件逐token路由和几何、Decision原向量，部分题完整来源 |
| analysis_report.json | RUNNING/FAILED/PASS、覆盖、原生对齐、模型/输入/源码审计 |
| summary.json | 行为汇总、配对变化、音频依赖增益交互 |
| behavior_summary.csv / paired_summary.csv | 全体/benchmark/能力组行为指标及配对CI |
| routing_question_means.csv | 每题每阶段/方向/区域路由均值 |
| routing_region_contrasts.csv | MeSH区域路由差异及配对题级CI |
| geometry_summary.csv | 来源/层/槽/实际read几何的等题权均值；逐题原统计在questions.jsonl |
| decision_lenses.csv | 每题每阶段/槽或read的答案可读性 |

NPZ不使用pickle，float32原数据不转FP16。主要keys（前缀clean/或silence/）：

```text
region_masks                         [9,383] bool（无条件前缀）
region_labels / option_slot_indices   [383]（无条件前缀）
prompt_offsets                       [256,2]（无条件前缀）
route_probabilities                  [3,2,383,5] 阶段prefix/loop1/loop2，方向write/read，仅MeSH
route_loop2_minus_loop1               [2,383,5]
route_loop1_loop2_jsd                 [2,383]
decision_sources                     [4,576] E/P/C1/C2
source_gram                          [383,4,4] FP64
source_rms                           [383,4]
layer_rms                            [30,383] 原生逻辑层顺序
loop_output_cosine / relative_change [10,383] 两遍对应物理5..14输出
memory_rms                           [4,383,5] initial/prefix/loop1/loop2，仅MeSH
memory_slot_cosine                   [4,383,5,5]
memory_update_rms                    [3,383,5]
decision_memories                   [4,5,576]
decision_reads                      [3,576]
read_component_*                    [3,383,5]
read_source_*                       [3,383,4]
read_rms / read_cancellation_ratio   [3,383]
full_sources                        [4,383,576] 仅固定100题
```

完整来源trace预先按SHA256(seed:key)排序，每benchmark取50题；同一100题用于两模型/两条件，与GT/答对情况无关。
其余题仍保存全部逐token路由、几何和Decision原向量，不以是否存trace改变统计覆盖。
完整来源trace本身未压缩约1.4GB，加上全题几何/JSON等，回传包可能达到数GB；实际大小以结果为准。
不重复倾倒所有层的完整hidden或每阶段5份完整memory，保存源向量后可按精确权重重建。

## 进度、恢复和完成

提交报告与日志：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
ls -lt log/mizar-native-slots.*
tail -n 100 -F "$(ls -t log/mizar-native-slots.*.JOB.log | head -n 1)"
```

每10题打印NATIVE_SLOTS_PROGRESS，每目标结束NATIVE_SLOTS_COMPLETE。SUBMITTED不代表实验完成。
完整2000题、4000轨迹和report PASS才完成该target，all还要求两个子进程均成功。
每benchmark首3/末题与resume首题做observed/unobserved原生全词表逐值对齐，额外核对旧完整出口。
参数/persistent buffers前后完整摘要不变，源码及输入结束复核；不会把观测统计写入模型状态。

每题NPZ临时写入→fsync→原子发布→SHA绑定→两条件全部校验→checksummed JSONL fsync，才算完成。
同身份重提跳过完整题；resume重核全部已完成数组SHA/题序/逐题指标。只备份恢复不完整JSONL尾写，完整坏行/异源拒绝。
未提交到journal的同题数组可按本次相同身份重新原子发布，不自动删除历史结果。
代码/模型/输入/环境变化使用新的output-root，不继续写旧身份；运行作业期间不要更新其共享源码。

两个target都PASS后，登录节点CPU汇总与打包：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash mizar_ced_native_slots_analysis/run.sh collect
```

它不加载权重/音频/CUDA，检查题单、所有数组内容SHA/形状、原生锚点、同源代码/两模型同条件输入指纹，
重建target表格并生成combined/summary.json、gain_interactions.csv。
打包`<output-root>/mizar_ced_native_slots_results.tar.gz`，包含全部原始JSONL/NPZ/manifest/report及汇总，不含权重/音频。
回传整个tar.gz供本地后续分析。仅CSV不足以复查五槽和完整来源。
也可在本地有NumPy的环境运行`python -B -m mizar_ced_native_slots_analysis.analysis --output-root 本地结果根`。

## 本地验证

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge\tests
python -B validate_mizar_ced_native_slots.py --dependency-dir ..\.codex_audio_cutoff_deps
python -B audit_mizar_ced_native_slots_inputs.py --dependency-dir ..\.codex_audio_cutoff_deps
```

验证覆盖真实小型CPU Llama eager/SDPA原生hook等价、真实383位置三次read重建/来源独立公式/18lens、
两条件完整journal/NPZ往返、静音波形编码/缓存、错误region或数组拒绝、合成全2000题完整汇总/打包、
模拟vc一次单卡提交和独立子进程顺序、原117份依赖保护。
全量本地metadata/native tokenizer offsets审计与生产parquet音频或GPU推理是不同验证范围。
另以`-I -S`隔离Python禁用site-packages、禁止导入数值库，验证真实模块help/check、
原始源码/runtime文件预检和仅mock最后vc的单卡提交，并核对缺checkpoint时零提交。
最终18项测试、零跳过见audit_reports/mizar_ced_native_slots_validation.json；
官方2000题输入审计见mizar_ced_native_slots_inputs.json，交付摘要及文件指纹见mizar_ced_native_slots_delivery.json。
本地CPU通过不能记为生产checkpoint/CED解码/CUDA/3090成功。本次不自动stage/commit/push或实际提交vc。
