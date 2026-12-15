## 2026-12-15：Mizar S1 CED 三checkpoint循环出口诊断，MMAU1000＋MMAR1000，3090隔离交付

用户批准此前方案并要求落代码和提交命令，网络中断后继续完成。新增独立code/RSmol/mizar_ced_loop_exit_analysis/与run_mizar_ced_loop_exit_analysis_3090.sh；原训练、共享循环实现、CED加载器/生成器、原评测和其他分析源码未修改。本地Windows维护代码，经用户GitHub同步到远程Linux，生产权重/音频/GPU仍在服务器；本轮未自动stage/commit/push、访问生产资产或执行真实vc。

严格固定三个完整音频step17313 checkpoint及各自formal/runtime.json：base=mizar_s1_ced_small_gbs256_5090/formal_20261026_193830617147305；recursive=mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_20261028_160823559722647；mesh=mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256；路径根outputs/RSmol，checkpoint均formal/checkpoints/model--step-17313.ckpt。复用相应训练合同/源码/资产/step/geometry8,8,4和完整state_dict strict验证，不恢复optimizer/scheduler/RNG。基线沿原构造/validator但先转FP32目的张量再strict复制以免初始化dtype提前舍入；两循环模型直接调用各自原严格loader。当前本地缺mellow_official_training_c8204d8_adamw_cosine训练目录，远程需保留匹配源码及原组件资产；提交前检查缺失入口，CPU/GPU真实加载仍拒绝源码SHA不符，不猜形状/不关闭身份校验。可用--route-base指定同一原源码的存放目录。

完整MMAU1000与MMAR1000，不筛clean正确/音频依赖，不复用tracing入选子集。原官方metadata/scorer只作artifact审计，不运行自由生成评分。MMAU原parquet行序、原metadata题面/选项/GT，ID.wav优先/原parquet音频fallback；MMAR原序/空槽/重复正文/真实选项数保留。MMAU三组331/230/439，MMAR四组43/404/412/141。GT规则：MMAU唯一原文精确匹配优先否则首个lower+strip匹配，MMAR要求唯一lower+strip匹配；不剥官方正文中F. Scott等标签形状文本。MMAR无映射/歧义GT留完整分母计错，GT NLL/margin为null并报告有效分母，不硬编码995子集。

原CED fixed20 mono32k中心裁剪/右补后拆两10秒、在线CED与各checkpoint自己的已训练mapper/LM保持，126audio+SEP0+原小写题面/EOT/可见bang右填256=383，首答案logit382。FP32/eval/noAMP/TF32off/seed1234/attention_mask=None/use_cache=False。裸小写a…f不同普通单token，不拼候选正文、不加only-letter指令。记录原logits、完整49152词表logsumexp/熵/argmax、词表概率p和候选归一化q、letter_mass、两种NLL、H(q)/logK、margin和逐题预测；NLL_vocab−NLL_choice=−log(letter_mass)，诊断accuracy不冒充官方生成分数。

六个出口：base_full原生30层；recursive_t1完成prefix5+middle10后接同一coda5，recursive_t2原生5+10x2+5；MeSH初始化slot0原输入、保留原prefix写/read。记H0为首遍输入、C1为首遍输出、M1为write1(queryH0,valueC1)后的memory、H1=原read1(M1,H0)。mesh_t1_direct=原read2(M1,H0)接coda；mesh_t1_bridge=原read2(M1,H1)接coda；mesh_t2=原read2(M2,H1)接coda。两提前出口均在第二遍计算/写入前完成，全部383位置进入coda，只有一次final norm/head；router query不是core输出。direct→bridge观测query变化，bridge→T2固定最终query/router观测第二遍写入。每benchmark首3/末题及resume首个新题全词表T2对齐原生forward，atol/rtol2e-5；原base只读核验真实30层轨迹。前后完整参数/buffer摘要及源码/输入复核，memory不跨题。

每题所有出口一起checksummed+fsync落questions.jsonl；相同模型/输入/协议/环境/源码目录可续跑，题序要求原始有序前缀，仅备份修复不完整末尾，完整坏行/重复/异源拒绝。每target输出run_config、完整input_manifest、逐题JSONL、analysis_report、summary JSON/CSV、paired_summary CSV，base配对CSV为空表。保存prompt token IDs、原metadata、waveform和各自prefix指纹，跨模型只比较同一原输入，不共享学得mapper输出。报告有整体/benchmark/能力组、纠错/退化、NLL/熵/margin变化、JSD及按题配对bootstrap2000次seed1234的95%区间。

远程仓库根同步后：bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh all --check-args；随后同命令去掉--check-args。all只提交三项，每项pdgpu-3090/1GPU/8CPU/32G/1node，一个模型顺序处理完整2000题，共六出口12000决策；支持base/recursive/mesh单独重提。原镜像与mellow_c8204d8，不安装依赖，无单独smoke作业。--check-args不读资产/不写结果/不调用vc。默认output根outputs/RSmol/mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1，target各自子目录；log/mizar-ced-exit.<tag>.*为提交及作业日志。SUBMITTED不是PASS。

三项report都PASS后，在code/RSmol执行bash mizar_ced_loop_exit_analysis/run.sh collect。CPU汇总不读权重/音频、不用CUDA，核对同一2000题/原输入指纹/完整覆盖，合并六出口和三模型完整出口两两比较，生成combined下merged questions/paired changes/summary JSON及CSV，并打包默认output根/mizar_ced_loop_exit_results.tar.gz。用户回传整个tar.gz即可本地逐题分析，包不含权重或音频。详见新包README及sync_files.txt。

本地22项全部通过、零跳过：真实小型30层/20物理层Llama在eager/SDPA的完整出口与原生logits逐值相同；MeSH两query独立native snapshot复算、第二遍/第二write干预不影响提前出口、跨题隔离、383位置完整coda、参数保持、基线FP32严格加载/具名DDP复制通过。另含明确合成2000题/12000决策完整合并打包、原序续跑/坏行/身份拒绝、配对bootstrap及模拟vc三项失败继续。Python3.10语法、两份Bash语法及git diff --check通过。Torch2.9.0+cpu/Transformers4.54.1为本地既有测试依赖；沙箱拒绝读取/临时文件后获准沙箱外复验，首次沙箱失败和首次空CSV导出失败保留，最终audit_reports/mizar_ced_loop_exit_analysis_validation.json为PASS_LOCAL。未验证生产checkpoint/CED音频/CUDA/3090运行，不登记远程PASS。


