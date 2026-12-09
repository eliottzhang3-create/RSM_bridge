## 2026-12-09：交付schema8层内双attention step8526的MMAU/MMAR/ADQA评测

按用户确认计划隔离新增code/RSmol/samsone356m_layer_attn2_eval/及run_samsone356m_layer_attn2_eval_3090.sh。精确固定samsone356m_s2_layer_attn2_suffix_kv_gate_m2_fp32_2epochs_gbs64_v1/formal_20261208_194635847672569/formal/checkpoints/model--step-8526.ckpt，KEY layer_attn2_suffix_kv_gate_m2，不搜索latest。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/GPU；没有自动stage/commit/push、安装依赖、访问远程权重或提交任务。649份既有训练/评测/vendor等来源原字节保护，旧评测注册与ADQA v3保持。

先完整strict加载原发布356M BF16并逐值转FP32，安装原schema8训练LayerAttentionDecoder/LoRA/gate后恢复完整训练模型state含projector。核精确schema8/route/step8526/2epochs/完成游标[2,0]、完整recipe、保存实际rows重算geometry总8526步、合同checksum/AdapterConfig/初始SHA；state全部键/shape/dtype/finite、冻结原值/冻结checksum、绑定embedding-head及加载后逐值一致。checkpoint读取和内容hash前后stat须稳定；只恢复模型，不加载optimizer/scheduler/RNG或扫描S2库，历史训练code/data seal只作溯源。

全32物理层primary七投影rank16/alpha32/dropout0，共224份；第10、13、14、15、17、18、19、22～31层17层q/k/v/o另有rank8/alpha16/dropout0.05的attn_t2，共68份。17份[1,1,960]门控logit恢复学得值，不能重置为初始化-2。每层首次attention残差后，选中层仅Suffix再经同层input_norm/attn_t2/学得sigmoid门控残差，然后统一执行一次primary FFN；每forward49次attention、32次FFN、一次final norm。保留全部Parameter对象，不合并/重置LoRA，不复制完整GPU模型。

独立49槽缓存按真实attention顺序保存32份primary完整历史与17份attn_t2 Suffix历史。后者只拼该物理层第一次primary的post-RoPE只读clone Prefix，绝不能混入primary Suffix或跨题Prefix。原全局位置/RoPE/因果mask保持，增量只算新token，每题新cache；逐forward核bank/49槽有效长度/17门控/32FFN/一次norm/finite，异常finally恢复primary并清理hooks。首题prefill加两增量对共享只读权重的原训练decoder完整无cache重算，rtol/atol1e-4且top1相同，另比较有无观察完整tokens/文本/prefix；所有题完整BPE offset切分Question/Options，不套训练500上限、不截断，保留原上下文及参考宽度保护。

从修复后的singlepass评测复制通用流程，data/benchmark/preflight/score原字节一致，arguments/submit/run只替换包名与任务身份。FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off；SoundFile各声道先16k→mono→首30秒或补480000→原Whisper50/两SEP，原题/原序a)..e)选项/原生规范化/精确answer cue，无额外聊天或字母指令、题后EOS或固定256padding；原公开HF greedy/beam1/cache/max100/EOS0/decode-strip，GT不传generate。MMAU test-mini1000与MMAR1000原reader/官方评分/成功FP32参考严格比较保持；ADQA完整3000原序和空槽重复项，直接用已验收adqa_choice_exact_text_or_explicit_label_v3、原正文优先及唯一Unicode别名、完整分母，不冒称官方评分。

沿用已修复audio_root/dataset-relative完整路径加scope/编码内容SHA的catalog；实际路径逐节点解析，避免hpc/cloudstorfs挂载别名误报。原参考比较先于可移植catalog变换，metadata/scorer/ID/顺序/题面/音频内容校验不弱化，根外路径仍绝对身份。CPU绑定source/checkpoint/catalog/assets/native prompt，GPU复核。JSON往返身份、输出锁/fsync/checksum/partial尾先备份/同身份补缺/完成后不重新生成保持；ADQA完整结果可CPU无模型重评分。

每项pdgpu-3090/1GPU/8CPU/32G/1node，既有镜像/mellow_c8204d8/Transformers4.54.1。all共享一次CPU模型加载并逐数据集全catalog/全题面准入，释放模型后提交三个独立单卡任务；共享模型失败零vc，单数据集/参考/提交失败独立记录。默认outputs/RSmol/samsone356m_layer_attn2_eval_fp32_step8526_v1/layer_attn2_suffix_kv_gate_m2/formal_20261208_194635847672569/step-8526/{mmau,mmar,adqa}，log独立，旧任务source身份不受本次新增文件影响。

最终完整离线CPU22/22通过、0skip，334.46秒、源码稳定；真实小native32/完整BPE与34111头、独立显式QKV/RoPE/softmax/门控/FFN公式、eager/SDPA多长度多增量、原训练完整重算、49槽来源/只读Prefix/独立Suffix、异常bank恢复、生产meta库存及真实960维15:5GQA、schema8实际序列化strict恢复/错schema-gate-bank-frozen拒绝、真实WAV前端和公开HF EOS/max100通过。三项实际reader/scorer/journal完整1000+1000+3000合成cohort，各13条中断/partial恢复/完整续跑不生成、严格原参考/源与输入绑定拒绝、跨挂载catalog一致与完整运行恢复、CPU一次加载/提交隔离/实际Bash入口/单卡资源与无ML预览通过。

真实本地ADQA3000验收104.58秒通过，原metadata/编码音频catalog/全部原题面token摘要保持；11913非空候选各原文/别名/标签/标签正文/标签别名解析、空槽无效及完整评分/续跑通过。官方MMAU/MMAR本地metadata各1000题全原生分词/切分通过，最大宽178/245，ADQA311；生产MMAU仍原Parquet物理序。本地未完成MMAU/MMAR全音频及远程参考资产审计。生产权重初始化准入、整cohort生成、环境/vc/conda与部分features/encoder是明确夹具，其计数不是模型分数；未运行远程checkpoint/CUDA/3090，不声明显存吞吐或实际准确率已通过。首轮测试漏F导入已在测试文件修复，全验复跑通过且失败历史保留；生产恢复与评分未因此弱化。

README/sync_files及validation/real_adqa/local_prompts/delivery报告交付。用户本地按code/RSmol/samsone356m_layer_attn2_eval/sync_files.txt审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_layer_attn2_eval_3090.sh all，或分别mmau/mmar/adqa，与all二选一。check-args只预览，preflight-only只CPU不提交。最终evaluation_report PASS及rows_completed1000/1000/3000、MMAU/MMAR official reported_rows1000或ADQA scoring total3000。本次RM仅前插，以下原1112875字节保持并核验SHA。


