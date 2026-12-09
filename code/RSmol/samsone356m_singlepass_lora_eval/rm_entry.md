## 2026-12-09：交付指定schema7单遍LoRA step8526的MMAU/MMAR/ADQA评测

按用户确认计划隔离新增code/RSmol/samsone356m_singlepass_lora_eval/及run_samsone356m_singlepass_lora_eval_3090.sh。固定samsone356m_s2_singlepass_lora_baseline_fp32_2epochs_gbs64_v1/formal_20261208_134232441835190/formal/checkpoints/model--step-8526.ckpt，KEY singlepass_lora_baseline；不扫描latest，不修改原训练、其他评测注册或ADQA v3，590份既有来源原字节保护。Windows本地核心代码→GitHub→远程Linux权重/数据/执行保持；本代理未安装依赖、联网、自动stage/commit/push或提交远程任务。

先原models/Samsone/samsone_356m_model_bf16.ckpt完整strict初始化转FP32，安装schema7原训练SinglePassDecoder及224个primary LoRA投影，恢复完整训练state含projector。严格schema7/route/step8526/2epochs/完成[2,0]/actual rows重算geometry且总8526/recipe/合同checksum/AdapterConfig/rank16-alpha32-drop0及初始SHA；全state键shape/dtype/finite、冻结原值/冻结checksum、绑定embedding-head、加载后逐值一致，checkpoint加载/哈希前后stat稳定。历史训练code/data seal只溯源，评测不加载optimizer/scheduler/RNG或扫描S2。

缓存适配仅将已安装decoder切为原生LlamaModel forward，全部Parameter对象及state键保持，32层各一次/一次final norm/32槽KV，无LoRA合并、重置或循环参数。首题prefill+两增量对实际训练SinglePassDecoder无cache完整重算，rtol/atol1e-4且top1相同，浅复制decoder共享只读权重、不额外复制整GPU模型；仅首题参考需Question边界和1000宽保护，正式生成不切段或套训练500上限，prompt+100守原8192上下文、无截断。原公开HF greedy/cache/beam1/max100/EOS0/decode-strip、有无观察完整token/text/prefix一致；逐步层/norm/KV/finite检查和异常hook清理保持。

三项统一FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off、SoundFile各声道16k→mono→首30s/补480000→Whisper50/两SEP、原题/原序a)..e)/原生规范化/精确answer cue，无额外聊天/题后EOS/固定256padding，GT不传generate。MMAU test-mini1000/MMAR1000复用原data和官方evaluation.py、原生成原样评分；保留成功134M或356M完整参考的逐项metadata/scorer/题面/音频/协议严格比较，缺失不绕过。ADQA3000直接复用已验收空槽/重复项/音名/唯一Unicode别名的adqa_choice_exact_text_or_explicit_label_v3，不改分母或原编号、不冒称官方脚本。

all为三个独立pdgpu-3090/每项1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1；共享一次CPU模型加载、逐数据集全catalog/题面准入后释放再提交。共享模型失败零vc，单数据集/参考/提交失败独立报告，其余通过项可提交。提交时绑定checkpoint/source/catalog/assets/native prompt SHA，GPU复核。独立输出samsone356m_singlepass_lora_eval_fp32_step8526_v1/singlepass_lora_baseline/formal_20261208_134232441835190/step-8526/{mmau,mmar,adqa}，log独立。JSON身份往返、输出锁/fsync/checksum/partial备份/断点补缺/完整后复用原生成及身份冲突拒绝保持。ADQA完整raw可无ML/音频/权重CPU重评分。

最终完整离线CPU14/14通过、0skip，运行约272.5秒、源码稳定。真实小native32/224 LoRA/完整BPE及34111词表，非零LoRA对独立有效矩阵及真实训练decoder、eager/SDPA多长度六增量、真实960维15:5GQA与生产meta库存、实际schema7序列化/strict加载和错误route/rank/bank/冻结值拒绝，真实WAV前端/公开HF EOS-max100/观察无干扰及hook清理通过。三项实际reader/scorer/journal各1000/1000/3000合成cohort、原评分完整分母、各13条中断/partial补跑/完成续跑不重生成、输入/源码/checkpoint提交绑定拒绝、成功参考/差异拒绝、实际Bash链/单CPU加载/失败隔离/单卡资源和无ML预览通过。首轮max100测试夹具误用旧假分词器题末ID假设，修正真实BPE后全验通过，诊断历史保留。

真实本地ADQA3000验收约148.3秒通过，与原metadata、每段音频字节SHA/catalog及题面token摘要完全相同，11913非空候选五种解析全过/空槽无效/完整benchmark夹具及完成后续跑/原文CSV通过；夹具计数不是模型分数。另本地官方MMAU/MMAR各1000条metadata全原生分词及所有可能首题参考边界通过，含52音频/SEP的最大宽度178/245、ADQA311。MMAU此检查是metadata序，生产仍原Parquet物理序；本地未检查完整MMAU/MMAR音频或远程成功参考资产。原ADQA全音频解码审计已过，本次内容和前端未变。实际特征/encoder、原生产初始化准入、完整cohort生成、环境/vc/conda为明确夹具；未加载远程生产checkpoint/CUDA，不声明3090显存吞吐或真实分数PASS。沙箱拒读既有音频依赖时获准离线验收，无安装联网。

README/sync_files、validation/real_adqa/local_prompts/delivery报告交付。用户本地按新sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh all，或分别mmau/mmar/adqa，避免重复提交；check-args只预览、preflight-only仅CPU。最终evaluation_report PASS及rows_completed1000/1000/3000，官方reported_rows1000或ADQA total3000。RM本次仅前插，以下原全部字节保留并核验SHA。

