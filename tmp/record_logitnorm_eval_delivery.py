from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'code/RSmol/samsone356m_logitnorm_eval'
path=ROOT/'RM.md'
raw=path.read_bytes()
before=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
# Capture the latest entire RM, including any concurrent historical additions.
(P/'rm_before.json').write_text(json.dumps(before,indent=2)+'\n',encoding='utf8',newline='\n')
entry='''## 2026-12-12：交付schema101三出口LogitNorm最终step12789的MMAU/MMAR评测，两个任务各单张3090

用户确认计划授权实现，并补充两项任务都使用单张3090。隔离新增code/RSmol/samsone356m_logitnorm_eval/及run_samsone356m_logitnorm_eval_3090.sh；固定samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/formal_20261212_151349137648162/formal/checkpoints/model--step-12789.ckpt，不搜索latest。旧训练/评测/vendor等136份源码及资产原字节保护。仍Windows本地核心代码→用户GitHub同步→远程Linux生产权重/数据/音频/GPU；未自动stage/commit/push、安装联网、读取远程生产checkpoint或提交GPU。RM仅前插，保留本次写入前最新完整历史原字节。

使用实际schema101训练初始化构造器完整strict加载发布Samsone356M，核固定发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，再安装本训练RecurrentDecoder并恢复完整学得state，包括projector、全部32层LM、FinalNorm和共享concat gate。严格schema101/route/step12789/游标[3,0]/3epochs/formal非smoke、完整recipe及R3.5195损失合同、按保存实际rows重算geometry且total12789、合同自身checksum/初始化SHA、state键shape/FP32/finite、冻结原发布值及frozen checksum、绑定embedding-head别名、命名训练参数分组和strict加载后逐值相同。只恢复模型，不创建optimizer、不恢复训练optimizer/scheduler/RNG、不扫描S2库；历史source/data seal仅溯源。拒绝旧schema2、独立LoRA/stepbias的schema102及其他路线。

推理L1～13→[共享L14～25+学得concat gate]×3→L26～32→一次FinalNorm/head，共56block/3gate/1norm，仅原始T3 logits。R/tau及.07/.29/.64仅训练loss，推理不投影、不缩放、不平均出口、不改字母likelihood。共享gate每遍含首遍均全序列生效，学得值不重置。56槽KV复制旧成功concat评测，仅改实际schema101训练命名空间，物理layer_idx/全部Parameter对象不变；cache_reference/generate函数AST与母本逐值一致。首题实际前缀prefill+两增量对原schema101无cache完整重算，FP32 atol/rtol1e-4且argmax一致，再比有/无观察器完整原生生成；共享只读参考权重，不另复制整套GPU模型。

FP32/batch1/eval/inference_mode/seed1234/noAMP/TF32off，原SoundFile浮点解码/torchaudio各声道16k→mono→首30秒或右补480000→Whisper50音频token/两learned SEP；原题原槽原序及小写ASCII规范化/精确answer cue、不加题面EOS/固定256padding或额外答题指令。原公开Samsone API/HFgreedy/beam1/cache/max100/EOS0/原decode-strip与官方原始文本scorer保持。正式8192上下文要求完整prefix+100可容纳，不沿用训练500限制，不截断。MMAU完整test-mini1000原Parquet物理序，ID.wav优先否则原bytes；MMAR完整1000原metadata序含空选项，非分析995子集；空答案仍计1000分母，不跳/替换样本。

复用新版稳定catalog和CPU→GPU绑定：完整audio-root/dataset-relative路径+scope+编码内容SHA，原参考先比较再portable转换，节点实际路径按挂载解析，根外绝对身份保留；CPU/GPU核checkpoint/source/catalog/assets/native_prompt。强制成功原134M/356M FP32参考三artifact/完整1000PASS及协议/metadata/scorer/原题选项GT顺序/音频内容相同，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32；可reference-root指定成功原356M根，不要求模型权重/prefix相等。原输出锁/逐题fsync-checksum/partial备份/同身份补缺保持；完整已生成输出仍准入后只重评分。

最终24/24离线CPU测试通过、0skip，主体137.708秒/总142.563秒，受测源码全程不变。真实小native32/eager+SDPA/非恒定学得gate/56独立KV槽、六增量及分块、原schema101三出口T3对缓存原始logits、70/3/3训练与56/3/1推理轨迹、实际34111 BPE/输出头/原生HFgreedy EOS或100token/真实WAV、生产960门控实数计算及15:5GQA meta形状通过。实际schema101 payload序列化/全学得参数恢复、无optimizer/RNG模型加载、schema/recipe/R/formal/frozen/别名/shape/dtype/NaN/分组/初始化SHA拒绝通过。完整MMAU1000/MMAR1000实际官方scorer夹具（25%、250空答案）、完成不重生成、13+987中断/partial备份、原参考及变更拒绝、两种挂载根相同catalog/绑定/续跑通过。纯预览不导入Torch/音频依赖、不读资产，实际Bash入口链、一次共享CPU准入/数据集独立失败/零或两次vc接口夹具通过。两次早期失败均是新测试夹具（输出放进音频根、假分词器固定3token，以及两任务测试输出重名），已修正，历史保留validation_runs；生产数值实现未因此改变。

本地真实官方metadata另查MMAU1000/MMAR1000原生完整BPE题面，两项native_prompt SHA与此前dual_delta成功本地题面审计相同；含52音频SEP的prefix宽分别65～178、65～245，8192/完整prefix+100均通过。此审计按metadata顺序，不冒充Parquet物理顺序/实际音频/远程成功参考检查。小audio encoder/features、发布构造接口和vc明确夹具；未运行生产checkpoint/CUDA/3090，不声称实际显存吞吐/分数通过。Windows现有torchaudio ABI适配仅测试启动器；沙箱读取SoundFile及GitBash内部管道受阻后经授权沙箱外完成离线验收，未安装或联网。

两个独立任务均pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1。入口mmau/mmar，all仅两任务、CPU整模共享加载一次，逐数据集准入后释放并分别vc；单数据集失败不阻另一已准入项，共享模型失败零提交。check-args纯预览，preflight-only仅CPU。独立输出outputs/RSmol/samsone356m_logitnorm_eval_fp32_step12789_v1/multipass_option_logitnorm_r3p5195/formal_20261212_151349137648162/step-12789/{mmau,mmar}；查看evaluation_report PASS/rows_completed1000/official_evaluation reported_rows1000、official_evaluation.txt及raw_generations。提交报告和日志在code/RSmol/log/samsone356m_logitnorm_eval/。

交付README、parent_sources.json、rm_before.json、sync_files.txt（含依赖和测试）、3份audit_reports/samsone356m_logitnorm_eval_{validation,local_prompts,delivery}.json。Python3.10 AST/两Bash脚本和三README Bash块/源码保护/完整RM历史/同步文件存在且不被ignore均通过。本地按sync_files精确审阅后用户commit/push，远程RSLAM根git pull --ff-only，再分别bash code/RSmol/run_samsone356m_logitnorm_eval_3090.sh mmau和同脚本mmar，或all提交两项。未自动提交。当前评测源码身份d339c8c7729f9fc0a8d87bf78348a0757f14158ba0c013bd678e6c9379424750。

'''
path.write_bytes(entry.encode('utf8')+raw)
print(json.dumps(dict(previous_RM_bytes_preserved=before['bytes'],prepended_bytes=len(entry.encode('utf8')))))
