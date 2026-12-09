## 2026-12-09：交付Samsone356M指定Loop/Full的ADQA/MMAR边界状态与真实尾部出口实验

按用户最新确认，仅观察循环边界H0/C1/H1/C2/H2/C3/H3与gate，margin、概率和熵全部来自真实L26～32、一次final norm与34111输出头后的最后prompt位置；不做逐层状态扫描、逐层logits或直接logit lens。隔离新增code/RSmol/samsone356m_loop_adqa_mmar_analysis/与run_samsone356m_loop_adqa_mmar_analysis_3090.sh。仍Windows本地核心代码→GitHub→远程Linux权重/数据/GPU；未自动stage/commit/push、安装依赖、访问远程权重或提交作业。

精确固定concat-gate formal_20261204_162009193873395与full formal_20261203_171653358432114的step12789，分别复用原schema2/schema1完整strict恢复、原发布356M初始化/冻结值/绑定embedding-head/FP32。没有选用近期step8526 LoRA、Suffix或delta模型。原训练、原评测注册及评分器保持。既有410份实际loader/vendor/配置等来源原字节摘要保护。

ADQA完整3000与MMAR完整1000原序配对。原生NATIVE完整greedy/cache/beam1/max100/EOS0按现有ADQA v3与实际MMAR官方string_match评分，逐题总和核原评分CLI；原回复不改写。LETTER仅增加固定字母指令并prefill，保留全部原槽含空槽及重复GT集合，另存强制选项四组与原生四组对应，不冒称官方自由生成分数。可映射GT之外的MMAR行只使标签正确性指标null，不丢原生题或不依赖GT的轨迹。通过原公开API一次音频编码捕获prefix与生成参数，两题面复用该模型音频/SEP，不跨模型共用projector输出。原SoundFile各声道16k→mono→首30秒/补480000→Whisper50/两SEP、原生规范化与answer cue保持。

Loop按原共享core和原训练gate计算，保存候选/有效更新幅度、保留比例、余弦、gate分位及区域/通道统计。T0～T3把完整H_t序列分别送自己的真实尾部，原位置/RoPE/因果mask/no-cache；T3复用原尾部，合计77次block/3次gate/4次出口norm，Full正常32次/一次norm并存H13/H25/H32参考状态。T1/T2为固定最终权重的提前出口，不等于重新训练模型；未运行T0～T2完整答案解码。前12题记录独立无cache训练参考及cache-prefill差异，数值诊断不新增浮点阈值；shape/finite/身份/完整性错误停止，Top1或生成复现差异标REVIEW_REQUIRED。

独立元数据/两题面/BPE span准入，音频仅完整相对路径与必要存在/非空检查，不做全库音频内容hash或预解码；已知hpc/cloudstorfs同home别名规范化，避免旧绝对路径catalog问题。checkpoint、完整模型配置/特征配置、源码、tokenizer、metadata、scorer仍绑定CPU提交与GPU复核。默认只读复用身份一致的完整原生raw，缺失或未完成则生成；已有完整但身份不符者明确拒绝，可用新输出根及no-native-reuse重跑。断点冻结原复用选择，不因旧评测稍后完成而改变owner。

每题FP32边界r向量及gate通道统计压缩NPZ，区域摘要和出口指标JSONL；原子artifact/checksum/fsync/journal/partial尾备份与同身份补缺保持，完成后零新前向。两模型完成后自动CPU配对，原生及字母四组分别统计，原类别/来源/槽数分组、T1→T2/T2→T3转移、10000次seed1234配对bootstrap点态95%CI、路径cluster敏感性与五套PNG/SVG导出。数据集分别报告，ADQA含MMAR来源，不声称两集独立；结果分组为描述统计，不声称gate/神经元因果机制。

all为四个独立pdgpu-3090单卡作业，各8CPU/32G/1node，原镜像与mellow_c8204d8。先CPU完整数据/两题面准入，每模型一次strict CPU加载服务两数据集，再释放后vc；坏数据集/模型零相关提交，其余项独立。提交前检查已有NumPy/Matplotlib，避免GPU完成后才发现绘图依赖缺失。支持check-args纯预览、preflight-only仅CPU及单模型/数据集；不新增人工smoke审批。

最终完整离线CPU17/17通过、0skip，约558.5秒，源码稳定：真实小native32/完整BPE/34111输出头、非恒定已学习gate、eager/SDPA七边界及T0～T3对原训练和独立原生Llama尾部、只取r错误参考差异、gate关闭、改GT不改状态/输出、原生真实WAV前端/公开HF EOS100/异常hook清理、960维meta/15:5GQA库存及实际960门控、真实schema1/2序列化strict恢复与错schema拒绝通过。完整合成3000/1000双模型reader/原评分/journal/配对/图表与完成续跑、13+987/partial恢复/坏artifact和source拒绝、复用只读和身份拒绝、提交失败隔离/真实Bash链/无ML预览通过。测试GPU模型准入/初始生产加载/vc及合成mel/encoder是明确夹具，不能作为生产分数。

额外真实输入约22.3秒通过：ADQA3000实际metadata/路径/空槽/多gold/候选解析及两题面分词，原生token摘要与既有审计一致，宽67～311/75～319；MMAR1000真实metadata/ID/四类别与分词，宽65～245/73～253，995可映射GT，5题保留原生分母。本地MMAR仅音频tar，未验收解包音频路径；未加载生产权重、运行CUDA或测量3090显存吞吐。首轮meta测试错误调用真实值比较、后续本地缺Matplotlib和提交测试全局subprocess mock干扰均修复/复验，失败历史保留；没有修改原训练/评分强度。

README/PLAN/sync_files及validation/real_inputs/delivery报告交付。用户本地按sync清单提交push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_loop_adqa_mmar_analysis_3090.sh all，或分别adqa/mmar加model loop/full，避免重复all。默认outputs/RSmol/samsone356m_loop_adqa_mmar_analysis_fp32_step12789_v1/{adqa,mmar}/{loop,full,analysis}；各模型EXTRACTION_PASS与3000/1000覆盖后，analysis_report须ANALYSIS_COMPLETE，首模型PENDING_PEER正常。run.sh analyze --dataset all可CPU重算。RM本次仅前插，以下全部原字节保留并核SHA。

