## 2026-12-18：Mizar S1 CED 原生两遍与五槽观测，Clean/Silence，3090单卡交付

用户要求按原生两遍/五槽观测计划实施，MMAU1000＋MMAR1000，计算节点3090单卡，交付实现及命令。新增隔离包code/RSmol/mizar_ced_native_slots_analysis与run_mizar_ced_native_slots_analysis_3090.sh，复用上一轮严格checkpoint/runtime/数据/评分/历史源码快照，117份原实现LF归一化SHA保护且未修改。本地Windows核心代码→用户GitHub同步→远程Linux资产/GPU执行；未自动stage/commit/push、安装联网、访问远程权重/音频或真实提交vc，无子agent。本轮仅原生观测及输入静音对照，不训练、不做slot删除/均值router替换/模态切断或attention敲除。

固定MeSH mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256及普通循环mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_20261028_160823559722647，各自formal/checkpoints/model--step-17313.ckpt与formal/runtime.json；完整已训练mapper/LM/router strict恢复、FP32/eval/noAMP/noTF32/noKV。仍原20物理/30逻辑轨迹0..14,5..14,15..19，CED fixed20 mono32k中心裁剪/右补、126audio＋SEP0＋原小写prompt256=383，原EOS/可见bang padding及决策382保持。Silence是640000零波形经过各模型自身CED与已训练mapper，缓存126音频embedding后只替换音频段，锚点与完整原生零波形prefix逐值对齐；不是零embedding或中途memory替换。

只读module hooks观测原生forward，记录6组write/read每token五槽概率、query与真实逻辑层轨迹、层RMS和两遍对应层余弦/相对变化。区域由原生fast tokenizer offsets严格对应原ID/mask和题面构造区间：Audio/SEP/Question/Options/EOS/Padding/Boundary/Special互斥，Decision为额外overlay，逐选项index保留。本地官方2000题全部Decision处于可见padding、无题面截断，不能解释为输入答案token；区域差异仍受位置/上下文影响，不直接等同纯模态专门化。MMAU原行731八选题与MMAR歧义GT保留政策沿前轮修复。

MeSH按真实query P/H0/H1、write value P/C1/C2，逐步重建initial/prefix/loop1/loop2记忆，三次read须与真实H0/H1/coda入口逐值相等。slot0=E＋各次学得加性写入，不是不可变锚点；同位置5槽由E/P/C1/C2四来源张成。保存来源Gram/RMS、五槽RMS/两两余弦/写入量、实际读出槽及来源分量RMS/余弦/带符号投影份额/抵消比；来源公式FP64复算，undefined比值NPZ NaN/JSON null并有有效数，JSD在FP64安全处理精确零概率。Decision每阶段5槽＋实际read用原FinalNorm/head做18组完整49152词表lens，记录候选指标/top10原token/GT rank/输入RMS；不是额外coda出口、训练probe或因果必要性证明。

每模型两条件完整2000题，共8000原生轨迹；保留上一轮MeSH direct/bridge/T2与普通循环T1/T2，共20000行为决策、72000 MeSH decision lens。hooks移除后独立计算旧提前出口，额外原生锚点首3/末题及resume首新题全词表逐值比较；参数/persistent buffer前后摘要、源码/输入复核。保留完整题单，等题权区域均值、原能力组行为/配对变化、Clean增益−Silence增益和MeSH增益−普通循环增益，按题bootstrap2000次seed1234；路由预设Audio→Options/Audio→Decision/Options→Decision逐槽区域差逐项CI未多重校正。该静音对照检验输入音频依赖，不能单独定位音频端/文本端因果来源。

全部题逐token路由/几何和Decision原向量保存NPZ；按SHA256(seed:key)每benchmark预选50题共100题，两个模型/条件相同且不看GT/正确性，保存完整E/P/C1/C2来源FP32，可重构各槽。每题NPZ原子发布/SHA绑定后，两条件checksummed JSONL fsync；续跑验证完整题序、身份及数组SHA，仅恢复不完整尾写，完整坏行/异源拒绝。回传包可能数GB，不含权重或音频；不能只回传CSV。

同步sync_files.txt完整清单后，远程仓库根bash code/RSmol/run_mizar_ced_native_slots_analysis_3090.sh --check-args，再去掉--check-args。默认all只提交一个vc作业：pdgpu-3090/1GPU/8CPU/32G/1node，原镜像与mellow_c8204d8；计算节点同卡先MeSH再普通循环，各为独立Python进程，前进程退出后再加载后模型；一项失败仍尝试另一项且总退出非零。支持--target mesh或--target recursive单独重提。输出根outputs/RSmol/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1，日志code/RSmol/log/mizar-native-slots.<tag>.all.JOB.log与submission.json；SUBMITTED不等于PASS。两target的analysis_report.json均PASS/2000后，在code/RSmol运行bash mizar_ced_native_slots_analysis/run.sh collect，CPU核对全部数组/题单/跨模型同输入与来源，重建表格/combined增益交互并打包output-root/mizar_ced_native_slots_results.tar.gz，回传完整tar.gz。

本地最终16项测试全部通过零跳过，覆盖真实小型CPU Llama eager/SDPA原生hook逐值等价、383位置memory/source/lens独立公式、两条件观测到NPZ/journal往返、静音前端缓存、零概率JSD、错误输入/数组拒绝、显式合成全2000题完整汇总打包与失败拒绝、模拟vc一次单卡提交和独立子进程顺序。另官方2000题真实49152 tokenizer offsets审计通过，Python3.10语法检查通过；生产checkpoint/CED解码/CUDA/3090运行未执行，不能登记远程PASS。报告audit_reports/mizar_ced_native_slots_{validation,inputs,delivery}.json。本条仅前插，保留写入前最新RM全部原字节。

