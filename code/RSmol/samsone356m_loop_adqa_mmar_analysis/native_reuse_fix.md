## 2026-12-09：修复Loop诊断三项native_reuse配置误拒绝并保留正在运行的ADQA Loop

用户报告ADQA Loop仍运行，ADQA Full、MMAR Loop、MMAR Full均在native_reuse报native source model/frontend assets differ: text_config。此时已完成strict模型恢复/题面审计，但尚未claim_output或采集新实验行。原复用代码直接比较旧run_config.json与当前PretrainedConfig.to_dict；id2label等整数键保存JSON后变字符串键，同一配置被误判不同。ADQA Loop没有旧raw来源，未进入该分支，所以继续运行。该比较属于本包新增校验的错误，不是用户权重或数据错误。

仅修改本包reuse.py和analyze.py，并新增source_compat.py及封存legacy_source_v1.json。复用统一text/Whisper/特征配置的JSON表示，保留全部字段/数值，拒绝序列化键冲突，仅统一已有hpc/cloudstorfs同home路径元数据别名；真实hidden size、层数、词表、RMS epsilon、音频采样率或未知字段差异仍拒绝，错误新增逐字段source/current诊断。checkpoint、tokenizer、原题面、逐题checksum、生成IDs/文本、原生前端和评分继续校验；旧raw及其配置不改写。未使用no-native-reuse绕开校验或重新生成旧评测。

考虑ADQA Loop已在运行，新增单一已核验旧源码兼容：原source 5c985d0c08ef89013c3f44895e5e44c64385dd935e2f635e732912d58d3a0acc的425个原文件逐项匹配已发布Git commit93140d92fcb46d39fde7f63fe1551a7ffef48d24；其中423份执行/模型/数据/指标/评分/配置文件必须原字节一致，reuse/analyze须匹配本次审阅修复的精确摘要，统计函数AST也须保持一致。manifest自身SHA绑定在兼容代码中；未知历史版本、改过runtime或统计函数均拒绝。AST采用跨Python3.10+的字段表示，忽略的仅为新版本新增的空type_params字段，避免本地3.13/服务器较旧版本误判；实际3.12.14与3.13.5均离线验证通过。新analysis报告明确保存各模型原提取source和当前analysis source，不重签/迁移/修改旧Loop输出。

所有推理、gate、T0～T3真实尾部、模型恢复、dataset/scorer、worker、提交资源和Bash入口原字节不变；原8个统计函数AST保持。仍两个指定step12789、ADQA3000/MMAR1000、NATIVE与LETTER、原生评分全分母、全FP32及原单卡3090任务；没有重新加入逐层lens、数值硬阈值或全库音频hash。

最终完整离线CPU25/25通过、0skip，约391.2秒，源码未变，新增8项修复回归与原17项共同通过。真实Transformers Llama/Whisper/feature config确实复现原直接dict比较失败，JSON等价通过；三个失败任务类型真实配置只读复用、架构/前端/额外字段/冲突键拒绝并打印细节、已完成旧ADQA Loop配新Full的实际分析/图表与旧目录全部字节保持、未知source/坏manifest/改runtime或统计函数拒绝、Python3.10 AST字段布局通过。原真实小native32/56逻辑block、完整BPE/34111头、学习后gate与独立原生尾部、完整合成3000/1000双模型评分/断点/配对/图表、真实Bash/模拟vc等继续通过。生产模型/GPU准入与vc、合成mel/encoder仍为明确测试夹具；未访问服务器权重、运行远程CUDA或重提任务。

修复后真实ADQA3000与MMAR1000元数据/原题面/两套分词再审计通过，原生摘要、完整分母和995个可映射MMAR GT保持。参考来源、音频处理及已有结果未改。本地MMAR音频仍仅tar，不冒称解包音频或服务器GPU已验收。

用户应先等正在运行的ADQA Loop的experiment_report为EXTRACTION_PASS再git pull，否则原作业结束时会因源码改变失败。同步修复后仅重提adqa --model full、mmar --model loop、mmar --model full，不执行all，不重提ADQA Loop。三项失败发生在输出认领前，无需删除目录；原失败记录保留。旧Loop完成结果可直接与新Full配对，必要时run.sh analyze --dataset all在CPU重算。README、sync清单、validation/real_inputs/delivery及修复前来源/跨Python报告已更新。仍本地Windows修改→用户GitHub同步→远程Linux执行，未自动stage/commit/push或安装依赖；RM仅前插且保留修复前全部历史字节。

