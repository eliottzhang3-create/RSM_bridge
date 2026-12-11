## 2026-12-11：交付schema12双区间delta v2 step8526的MMAU/MMAR/ADQA评测

按用户确认计划隔离新增code/RSmol/samsone356m_dual_delta_eval/及run_samsone356m_dual_delta_eval_3090.sh。精确固定samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v2/formal_20261210_205029166359991/formal/checkpoints/model--step-8526.ckpt，模型key l10_18x2_l20_28x2_delta_v2，不搜索latest。仍Windows本地核心代码→用户GitHub中转→远程Linux权重/数据/音频/GPU；未自动stage/commit/push、安装依赖、联网、读取服务器生产权重或提交任务。852份既有训练/评测/vendor/测试报告来源原字节保护，旧实现不修改。RM仅前插并保留此前完整历史原字节。

原发布models/Samsone/samsone_356m_model_bf16.ckpt完整strict初始化逐tensor转FP32，安装真实schema12训练RecurrentDecoder/三类LoRA/两段独立回环，再恢复完整训练state含projector。核精确schema12/v2 route/step8526/2epochs/完成游标[2,0]、完整recipe/AdapterConfig/合同自身checksum、保存实际rows重算geometry总8526步、原初始化SHA；模型全部键shape/dtype/finite、冻结原发布值/冻结checksum、绑定embedding-head别名与strict加载后逐值相同。checkpoint weights_only/mmap CPU读取及内容hash前后stat稳定。只恢复模型，不恢复optimizer/scheduler/RNG、不扫描S2库，历史训练code/data seal仅溯源。明确拒绝同形状但第二段只循环答案的旧v1/schema11及其他路线。

保留native32/hidden960/MLP2560/15:5GQA/原RoPE/34111绑定头。全32层七投影primary LoRA224份r16/alpha32/drop0；L10～18七投影stage1_loop63份、L20～28七投影stage2_loop63份均独立r16/alpha32/drop.05，Base+当前唯一bank不叠加primary。两套独立W/RMSNorm/beta/步数向量与projector全部恢复学得值，不重置W=I/beta0/e0，不合并LoRA，缓存适配保留全部Parameter对象/state键，不复制第二套完整GPU模型。

前向L1～9→L10～18首轮完整+第二轮全文本→L19单遍→L20～28首轮完整+第二轮Options/Answer→L29～32→一次final norm；每forward50次完整block/attention/FFN。各段Uj2=Uj1+sigmoid(beta_j)*RMSNorm_j(W_j*(Yj1-Uj1))+e_j，出口本段首轮Prefix出口拼第二轮目标出口，无第三轮/层内attention2/出口混合。第二段首轮从第一段重组并经过L19后的完整输出生成自己每层KV，不能借第一段缓存。

专用50槽为32份primary完整历史、9份stage1全文本历史加本段本层首轮音频52位Prefix、9份stage2 Options/cue/答案历史加本段本层首轮音频+Question Prefix。post-RoPE clone捕获并固定，核来源/边界/形状/FP32/与对应首轮前缀逐值相同，逻辑历史独立，全部有效组合KV等于完整序列长度。增量各路径只算新token，原全局position/cache_position/RoPE/因果mask不按轮偏移，每题新cache、不存模型级某题cache。独立观察实际50次self-attn和MLP的physical/bank轨迹及一次norm，finally恢复primary与移除hooks；损坏Prefix/跨段来源/错误mask和位置拒绝。

Question/Options边界直接复用samsone356m_suffix_kv_eval.split，在完整原生prompt一次BPE offsets上对齐规范化Question全文，原公开IDs逐值一致，题中a)/冒号不能误切，不分别分词拼接。v2第二段从原始首个Options token开始，涵盖末尾原生提示空格/首个答案预测位，Question只跳过第二轮、仍在本段首轮正常更新。首题prefill+两增量对实际schema12训练decoder完整无跨forwardcache重算，共享只读权重，保持此前atol/rtol1e-4与top1相同检查，另核有/无观察tokens/文本/prompt/prefix一致。正式遵循8192上下文/prompt+100、不套训练500上限、不截断；切分及训练参考保留1000宽保护。

data/benchmark/preflight/score从已修复fullseq评测原字节复制，arguments/submit/run只替换包/训练/任务身份，严格恢复核心AST保持。FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off，原SoundFile各声道16k→mono→首30秒或右补480000→Whisper50/两learned SEP，正常每题音频/projector一次、首题诊断另计。原题/原序a)..e)/原生小写ASCII规范化/精确answer cue、原公开HF greedy/beam1/cache/max100/EOS0/原映射decode-strip保持，无letter/chat/reply-only指令、prompt EOS或固定256padding，GT不传generate。

MMAU test-mini完整1000原Parquet物理序、MMAR完整1000原metadata序，原官方脚本直接接收原始生成文本；不使用其他分析实验的MMAR995筛题。保留成功原134M/356M FP32参考的输入/顺序/题面/选项/GT/音频内容/metadata/scorer/协议严格比较，默认samsone134m_eval_fp32_v1/float32，可reference-root指成功原356M根，缺失或不符不绕过。ADQA完整3000原序/空槽编号/重复候选直接沿用adqa_choice_exact_text_or_explicit_label_v3，正文/音乐音名优先及唯一原生Unicode别名，解析不读GT，无效计错、完整分母、CSV只原候选不猜答案。

沿用已修复完整audio-root/dataset-relative路径+scope/编码内容SHA，实际路径按节点解析，避免hpc/cloudstorfs别名误报；原参考先比较再portable转换，根外绝对身份与ADQA原相对路径保持。CPU绑定source/checkpoint/catalog/assets/native prompt，GPU复核，错误expected/actual保持。JSON配置往返、输出锁/逐题fsync-checksum/partial先备份/同身份补缺/完成不重生成保持；ADQA完整raw可无权重/音频/ML CPU重评分。

每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。all共享一次CPU完整模型加载、逐三数据集全catalog/题面准入后释放，再三个独立vc；共享模型失败零提交、单数据集/参考/提交失败独立记录，其余通过项继续。独立输出outputs/RSmol/samsone356m_dual_delta_eval_fp32_step8526_v2/l10_18x2_l20_28x2_delta_v2/formal_20261210_205029166359991/step-8526/{mmau,mmar,adqa}，log独立，新包不改变旧评测source身份。check-args纯预览、preflight-only仅CPU，失败单项只重提对应target。

验证覆盖真实小native32/完整BPE及34111头、非零三bank和两套学得回环，独立显式有效矩阵/QKV/RoPE/softmax/FFN/两段delta及原训练完整重算，eager/SDPA六增量/多token增量、两段各自Prefix/L19/Options参与/Question出口保持、跨段stale负对照、501宽正式缓存不套训练500、未来答案不泄漏、错误cache/位置/mask和stage2异常恢复。实际schema12完整序列化strict恢复/错v1 schema/route/recipe/rank/bank/beta/frozen/alias拒绝、生产meta库存和真实960维15:5GQA/MLP2560/projector/两段回环、公开HF EOS-max100/真实WAV前端/观察无干扰/hooks清理；三套实际reader/scorer/journal完整5000合成cohort、各13条中断/partial/完整续跑不生成、原参考/提交绑定拒绝、跨root路径、单CPU三项提交/失败隔离/真实Bash无ML预览。最终完整CPU与真实输入结果见本包validation/real_adqa/local_prompts/delivery和README。

最终完整离线CPU22/22通过、0skip，360.29秒，运行期间源码稳定；此前9项核心验证全部通过。真实ADQA3000验收152.60秒通过，metadata/编码音频catalog/原prompt token摘要与原审计相同、11913非空候选五类解析和空槽/重复项/完整评分续跑通过，回复是明确夹具不作模型分数。MMAU/MMAR本地官方metadata各1000全原生分词/Question边界和全部可能首题参考长度通过，原prompt最大宽178/245、ADQA311，摘要与此前一致。生产MMAU仍原Parquet序；本地未完整审计MMAU/MMAR音频或远程成功参考资产，须服务器准入。原生产权重初始化准入、GPU模型/环境/vc/conda、完整cohort回复与部分features/encoder为明确夹具。只用已有依赖和测试进程torchaudio ABI检测适配，无安装联网或生产依赖修改；未运行生产checkpoint/CUDA/3090，不声明实际准确率、显存吞吐通过。

README/sync_files及报告交付。用户本地按code/RSmol/samsone356m_dual_delta_eval/sync_files.txt审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_dual_delta_eval_3090.sh all，或分别mmau/mmar/adqa，与all二选一。最终每项evaluation_report PASS/rows_completed1000-1000-3000，官方reported_rows1000或ADQA total3000，SUBMITTED不等于GPU完成。本次RM仅前插，以下原完整历史保持并核SHA。


