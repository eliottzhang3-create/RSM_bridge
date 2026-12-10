## 2026-12-10：交付schema10 hybrid与schema11双Prefix两个step8526的MMAU/MMAR/ADQA评测

按用户确认计划隔离新增code/RSmol/samsone356m_hybrid_attn2_eval/及run_samsone356m_hybrid_attn2_eval_3090.sh。精确固定hybrid_attn2/formal_20261210_013403660379866和attn2_dual_prefix/formal_20261210_013753480635204两条对应fp32_2epochs_gbs64_v1路线的formal/checkpoints/model--step-8526.ckpt，不搜索latest。每模型MMAU test-mini1000/MMAR1000/ADQA3000，共六项。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/音频/GPU。本次未自动stage/commit/push、安装依赖、联网、访问远程生产权重或提交任务；794份既有训练/评测/vendor/测试报告来源原字节保护，原实现不修改，RM仅前插并核验原完整历史。

从原发布models/Samsone/samsone_356m_model_bf16.ckpt完整strict初始化逐值转FP32，安装对应真实schema10/11训练decoder/LoRA/回环后恢复完整训练模型含projector。核精确schema/route/step8526/2epochs/游标[2,0]、完整recipe/AdapterConfig/合同自身checksum、保存实际rows重算geometry总8526步及初始化SHA；全部state键shape/dtype/finite、冻结原值/冻结checksum、绑定embedding-head及加载后逐值相同。checkpoint weights_only/mmap CPU读取与内容hash前后stat稳定；只恢复模型，不恢复optimizer/scheduler/RNG，不扫描S2训练库，训练code/dataset seal只溯源。

保留native32/hidden960/MLP2560/15:5GQA/原RoPE/34111绑定头。两者共同为L1～17→L18～28首轮→全部文本delta重入→L18～28第二轮文本→L29～32→一次final norm，U2=U1+sigmoid(beta2)*RMSNorm(W*(Y1-U1))+e2，出口首轮audio EXIT拼第二轮text EXIT。全32七投影primary224份r16/alpha32/drop0、core11七投影outer_g2独立77份同配置，Base+当前唯一bank互斥；inner只q/k/v/o r8/alpha16/drop.05。hybrid17个inner物理层与core重叠9层，26条inner路径/104份LoRA/26份gate，每forward69attention/43FFN/一次norm；dual仅L8～17和L29～31且与core无重叠，13路径/52份LoRA/13gate，56attention/43FFN/一次norm。学得W/RMSNorm/beta/e/inner门控和projector全部恢复，不能重置初始化，不合并LoRA，缓存适配保留全部Parameter对象/state键，不复制整GPU模型。

专用69/56槽按真实attention顺序隔离：32个primary完整历史、11个outer_g2文本历史加本层首轮MAIN音频52位、26/13个inner目标历史加当前本层MAIN Prefix。hybrid早层inner只固定音频，L25～31固定音频+Question/Options/最后cue截至冒号，尤其L25～28第二轮inner Prefix必须是[g1 MAIN音频,g2 MAIN当前Question/Options/冒号KV]，不能拿g1文本。dual L8～17只固定音频，L29～31在core第二轮完成后从自身primary取得上下文，不能借用别层。post-RoPE clone捕获/来源值和边界核验，各路径历史独立，组合KV长度全相同；每题新cache、增量只算新token、原位置/RoPE/因果mask不按轮偏移。异常finally恢复bank并清hooks，不在模型对象保留某题cache。

完整原生prompt一次BPE offsets定位最后追加的 answer冒号空格，验证末尾恰好一个已有空格token和公开IDs逐值一致，Question/Options不另切分、不增删或分段重分词。该prompt空格经过晚层第二attention预测首个答案token。首题prefill加两增量对各自原训练RecurrentDecoder无跨forwardcache完整重算，复用只读权重、保留既有atol/rtol1e-4及top1相同检查，另对有/无观察完整tokens/文本/prompt/prefix复现。正式按原8192上下文和prompt+100，不套训练500上限、不截断；首题原训练参考保留1000宽保护。

通用data/preflight/score从已修复fullseq评测原字节复制，benchmark只将固定单模型标识改为选中模型；严格模型恢复核心及protocol函数AST保持。FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off、SoundFile各声道16k→mono→首30s/右补480000→Whisper50/两SEP，正常每题音频/projector一次，首题诊断另计。原题/原序a)..e)/原生规范化/精确answer cue、公开HF greedy/beam1/cache/max100/EOS0/原decode-strip保持，无letter/chat/reply-only、prompt EOS或固定256padding，GT不入generate。

MMAU原Parquet物理序1000和MMAR metadata序1000继续原官方脚本/原始生成文本评分；成功原134M/356M FP32参考的输入/顺序/音频内容/metadata/scorer/协议严格比较，默认samsone134m_eval_fp32_v1/float32，可reference-root覆盖成功原356M根，缺失不绕过。ADQA完整3000直接复用adqa_choice_exact_text_or_explicit_label_v3，保留空槽编号/重复候选/同文GT位置/音乐音名正文优先与唯一Unicode别名，解析不读GT、无效计错、完整分母，CSV不猜答案。沿用audio-root/dataset-relative完整路径+scope/编码内容SHA，按节点解析实际路径，根外绝对身份、原参考先比较后portable转换，避免hpc/cloudstorfs误报。CPU绑定source/checkpoint/catalog/assets/native prompt，GPU复核；JSON配置往返/输出锁/fsync-checksum/partial先备份/同身份补缺/完整后不重生成保持。ADQA完整结果可无模型/音频/ML CPU重评分。

每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。all默认两个模型六独立任务，也可all --model hybrid_attn2或attn2_dual_prefix各三项，单target+单model只提该项。公共三套catalog/参考只准入一次，每个CPU模型一次加载服务三个全部题面，释放后再加载下个，不同时驻留两个模型；两模型prompt摘要要求相同。数据失败只阻止该数据集相关项，模型失败只阻止该模型，提交失败独立记录，其余项继续，全部模型释放后才vc。独立输出outputs/RSmol/samsone356m_hybrid_attn2_eval_fp32_step8526_v1/{model}/{formal_run}/step-8526/{dataset}与独立log，新包不改变旧评测source身份。

数值证据使用真实小native32/完整BPE/34111头、非零各bank和学得W/RMSNorm/beta/e/inner gates；对真实schema10/11训练完整重算及独立显式有效矩阵/QKV/RoPE/softmax/FFN/嵌套公式验证，eager/SDPA多长度六增量/多token增量、69/56槽轨迹、混合g2 Prefix/upper自身Prefix、末尾空格首答案读出/未来token因果性、错误Prefix/bank异常恢复、实际checkpoint序列化strict加载及错schema/route/recipe/gate/bank/frozen拒绝、生产meta库存与真实960维15:5GQA/MLP2560/内层attention/回环/projector、公开HF EOS-max100/真实WAV前端/观察无干扰/hooks清理。两模型各完整5000合成cohort验证实际reader/scorer/journal、13行中断/partial恢复/完成续跑、原参考及提交绑定拒绝、跨root路径、六项单卡Bash/CPU顺序释放/失败隔离。最终结果见本包validation/real_adqa/local_prompts/delivery报告及README。

最终完整离线CPU31/31通过、0skip，623.19秒、运行期间源码稳定；真实ADQA3000及两模型完整评分/续跑验收200.21秒通过。原3000 metadata/编码音频catalog/原prompt摘要保持、11913非空候选五类解析/空槽/重复项通过；模型回复是明确夹具，其计数不作模型分数。MMAU/MMAR本地官方metadata各1000完整原生分词/最后cue边界通过，两模型相同；原prompt最大宽178/245、ADQA311，原生摘要与此前一致，生产MMAU仍原Parquet序。本地未审计完整MMAU/MMAR音频或远程参考资产；生产权重准入/完整cohort回复、环境/vc/conda与部分features/encoder是明确夹具。仅用已有依赖和测试进程torchaudio ABI检测适配，无安装联网或生产依赖修改；未运行远程checkpoint/CUDA/3090，不宣称真实准确率/显存吞吐已验收。

开发期顺序释放测试的记录式Mock额外持有模型引用形成误报，改为普通callable后提交专项3/3及最终完整31/31通过，生产释放逻辑未因此改动。诊断和失败历史保留；旧完整诊断运行期间测试夹具/包说明变化不作为最终验收证据，最终latest是全部源码稳定的31项完整运行，真实数据报告也绑定最终源码。

README/sync_files和报告交付。用户本地按code/RSmol/samsone356m_hybrid_attn2_eval/sync_files.txt审阅git add/commit/push；服务器RSLAM根git pull --ff-only后分别bash code/RSmol/run_samsone356m_hybrid_attn2_eval_3090.sh all --model hybrid_attn2和all --model attn2_dual_prefix，或只一条all提交六项，与分别命令二选一。失败单项用mmau/mmar/adqa --model对应模型重提；check-args纯预览，preflight-only仅CPU。最终每项evaluation_report PASS/rows_completed1000或3000，官方reported_rows1000或ADQA total3000；SUBMITTED不等于GPU完成。本次RM只前插，以下原完整历史字节保持。


