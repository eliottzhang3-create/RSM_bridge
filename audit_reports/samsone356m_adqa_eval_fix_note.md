## 2026-12-08：依据真实ADQA全集审计修复三个checkpoint评测准入与v3评分

用户提供与远程同副本的C:\Xlance\assets\ADQA后，本地只读审计全部3000题/3000音频。metadata SHA256 ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3；初始审计及逐音频内容摘要保留在audit_reports/adqa_local_20261208/，未改原数据。此前合成数据验收未覆盖真实空槽/音名/Unicode边界，导致先第17行、再第371行失败；这两次均发生在共同CPU准入、零vc，无生成结果。

修复samsone356m_adqa_eval/data.py、scoring.py及准入错误上报：2～5原始字符串槽且至少2槽非空，保留空槽/重复/原顺序/额外metadata/完整3000分母。eval_0371仍a空、b Entered、c Did not enter，选中空槽计无效而非整批抛异常；75题重复候选及4题重复GT继续按同文组处理。metadata、音频身份、原生prompt各阶段扫描全集并汇总物理行号/ID/原因到admission_errors，共同数据失败不提交任何GPU。

统一评分版本adqa_choice_exact_text_or_explicit_label_v3，三个模型共用：完整原候选正文优先，正确处理eval_0416的D及eval_1880的G；仅将完整原生规范化候选别名唯一映射回原正文，同文重复槽可共存，不同原正文别名碰撞拒绝。只规范化候选，不通过删除任意输出符号“修正”未知答案；标签正文冲突/多答/解释/空答仍计错。解析不读取GT，CSV保留原Unicode候选。50题音标/弯引号的可见正文现可正确解析，不改prompt/生成，也不冒称调用官方评分脚本。

完整离线CPU回归34/34通过、0skip。真实全集验收与初始metadata、每段音频SHA和catalog完全一致；三模型无参数对象调用真实原生函数及完整BPE均通过3000题，prompt宽67～311、共同token摘要一致，delta完整切分通过。11913非空选项各验证原文/原生别名/显式标签/标签正文/标签别名，全部通过；空槽保持原编号并无效。三个实际benchmark控制流各完整3000题且完成后续跑不重新生成，CSV/无效答案/完整分母通过；生成回复、环境和权重为明确夹具，其计数不是模型准确率。初始3000音频完整SoundFile/16k/mono/30秒处理已通过，音频代码与内容未变。

513份共享来源原字节保持；本包原模型构造/生成、身份及vc资源命令AST保持。三个指定checkpoint及后端不变，均每项pdgpu-3090/1GPU/8CPU/32G/单节点，FP32/batch1/seed1234/noAMP/TF32off/greedy/cache/max100等MMAR协议不变。未安装依赖、联网、加载远程生产checkpoint、运行CUDA或提交作业，不声明生产分数/显存/吞吐通过。

README、sync_files、完整回归/真实全集/保留性/delivery报告同步。用户本地审阅sync清单后自行git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_adqa_eval_3090.sh all；或分别target delta_reentry_sigmoid0/full/original。若另有旧版真实输出须换新output-root，不能混合源码和policy身份。RM本次仅前插，保留此前全部1078383字节并核验摘要。

