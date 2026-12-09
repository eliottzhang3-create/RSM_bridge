## 2026-12-10：交付schema9完整序列delta-reentry step8526的MMAU/MMAR/ADQA评测

按用户确认计划，隔离新增code/RSmol/samsone356m_fullseq_delta_eval/及run_samsone356m_fullseq_delta_eval_3090.sh。精确固定samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1/formal_20261208_201900316703989/formal/checkpoints/model--step-8526.ckpt，不搜索latest。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/音频/GPU；未自动stage/commit/push、安装依赖、联网、读取远程生产checkpoint或提交任务。706份既有训练/评测/vendor等来源原字节保持；旧Suffix、单遍、层内attention2和ADQA评分v3不修改。

先完整strict加载原发布models/Samsone/samsone_356m_model_bf16.ckpt逐值转FP32，安装实际schema9训练decoder/三bank LoRA与完整序列回环，再恢复完整训练模型state含projector。严格schema9/route/step8526/2epochs/完成游标[2,0]、完整recipe/合同checksum/AdapterConfig、保存实际rows重算geometry且总8526步、初始化内容SHA。模型全部键shape/dtype/finite、冻结原值及冻结checksum、绑定embedding-head别名和strict恢复后逐值一致验证；checkpoint读取/hash前后stat稳定。只加载模型，不恢复optimizer/scheduler/RNG，不扫描S2训练库，历史训练code/data seal仅溯源。

保持原native32/hidden960/MLP2560/15:5GQA/原RoPE/34111绑定头；全32层七投影primary LoRA r16-alpha32-drop0共224份，循环L18～28七投影独立loop_t2/t3 r8-alpha16-drop.05共154份。完整恢复学得的共享W、RMSNorm、两份beta logits与步数向量，不能重置为初始化W=I/beta0/e0。执行L1～17→L18～28三遍→L29～32→一次final norm，每forward54次完整block/attention/FFN；第二、三遍U_next=U_previous+sigmoid(beta_t)*RMSNorm(W*(Y_previous-U_previous))+e_t，第三遍完整输出直接进入尾部，无出口混合。

推理新建54槽完整KV历史，按物理层/遍数隔离；prefill三遍均处理SEP/audio/Question/Options/cue，Audio/Question在每遍更新并生成自己的KV，不切Question/Options、不保存首遍固定Prefix、不拼Suffix专用cache。增量每遍只算新token并读取自己历史，三遍使用相同原全局位置/RoPE/因果mask。核各槽等长/独立存储、54层轨迹/三互斥bank/两reentry/一次norm及finite；finally恢复bank/清理hooks，不跨题cache。参数对象与state键不变、不合并LoRA、不分配第二套完整GPU模型。首题prefill+两增量对共享只读权重的原schema9训练无cache完整重算，保持既有rtol/atol1e-4与top1相同检查；正式推理按原8192上下文/prompt+100，不套训练500上限，原训练参考仅首题保留500宽保护。

通用data/benchmark/preflight/score从修复后的singlepass包原字节复制，arguments/submit/run只替换包名/训练名/任务身份。FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off；原SoundFile各声道16k→mono→首30秒或补480000→Whisper50/两SEP，正常每题音频/projector一次，首题参考/重复观察另计。原题/原序a)..e)候选/原生规范化/精确answer cue、原公开HF greedy/beam1/cache/max100/EOS0/映射decode-strip保持，无letter/chat/reply-only、题后EOS或固定256padding，GT不传generate。

MMAU test-mini1000保留原Parquet物理序，MMAR1000保留metadata序，原官方评分原样接收生成正文。保留成功原134M/356M FP32参考的全部输入/顺序/音频内容/metadata/scorer/协议比较，默认samsone134m_eval_fp32_v1/float32，缺失参考不绕过。ADQA完整3000直接复用adqa_choice_exact_text_or_explicit_label_v3，保留原空槽编号、重复候选、多同文GT、音乐音名正文优先与唯一Unicode别名；解析不读GT，冲突/多答/解释/未知/空答计错，完整分母，CSV不猜答案。

沿用完整audio-root/dataset-relative路径加scope/编码内容SHA，实际路径由当前节点解析，避免hpc/cloudstorfs挂载别名误报catalog变化；原参考比较先于portable转换，根外路径仍绝对身份，ADQA原相对路径不变。CPU绑定source/checkpoint/catalog/assets/native prompt，GPU复核；JSON配置往返、输出锁/逐题fsync-checksum/partial先备份/同身份补缺/完成后不重新生成保持。ADQA完整结果支持无模型/音频/ML的CPU重评分。

每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。all共享一次CPU完整模型加载、逐数据集全catalog/全题面准入，释放模型后提交三个独立单卡任务；共享模型失败零vc、单数据集/参考/提交失败独立记录。默认outputs/RSmol/samsone356m_fullseq_delta_eval_fp32_step8526_v1/fullseq_delta_reentry_sigmoid0/formal_20261208_201900316703989/step-8526/{mmau,mmar,adqa}，log独立，本次新增文件不改变旧评测source身份。

最终完整离线CPU22/22通过、0skip，164.50秒、源码稳定。真实小native32/完整BPE/34111头、非零三bank及学得W/RMSNorm/beta/e、独立显式QKV/RoPE/softmax/FFN/回环公式、eager/SDPA六步及多token增量对实际训练完整重算、全音频问题三遍不同KV/独立存储、未来token不泄漏、501宽正式缓存不套训练上限、错cache/位置/mask/语义切分拒绝、loop_t2异常bank恢复通过。真实schema9序列化strict恢复及错schema/route/recipe/gate/bank/冻结值拒绝、生产meta库存及实际960维15:5GQA/MLP2560三bank回环/projector、真实WAV前端/HF EOS-max100/观察不改tokens和hook清理通过。三套完整5000合成cohort的实际reader/scorer/journal/分母、各13行中断/partial恢复/完成续跑零新生成、严格参考/提交绑定拒绝、跨root catalog与完整MMAR生成恢复、CPU一次加载/失败隔离/真实Bash无ML预览和单卡资源通过。

真实本地ADQA3000验收88.58秒通过，原metadata SHA ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3、编码音频catalog和全部原生prompt摘要与原审计保持；11913非空候选各原文/别名/标签/标签正文/标签别名、空槽无效及完整评分/续跑通过。官方MMAU/MMAR本地metadata各1000题全原生分词及全部可能首题参考宽度通过；最大prompt178/245、ADQA311，题面token摘要与此前相同。MMAU检查是metadata序，生产仍原Parquet物理序；本地未审计完整MMAU/MMAR音频或远程成功参考资产。生产权重初始化准入、完整cohort回复、环境/vc/conda及部分features/encoder是明确夹具，其计数不是模型分数；未运行服务器checkpoint/CUDA/3090，不声明实际准确率或显存吞吐已验收。开发期语法与测试inference tensor写入上下文已修正，完整复验通过，已记录失败历史保留；未放宽模型/数据/评分校验。

README/sync_files及validation/real_adqa/local_prompts/delivery报告交付。用户本地按code/RSmol/samsone356m_fullseq_delta_eval/sync_files.txt审阅git add/commit/push；服务器RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_fullseq_delta_eval_3090.sh all，或分别mmau/mmar/adqa，与all二选一。check-args纯预览、preflight-only仅CPU。最终需evaluation_report PASS/rows_completed1000-1000-3000，以及官方reported_rows1000或ADQA scoring total3000。本次RM仅前插，以下原历史全部字节保持并核SHA。


