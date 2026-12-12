from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'code/RSmol/samsone356m_logitnorm_multistep_eval'
raw=(ROOT/'RM.md').read_bytes()
before=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
(P/'rm_before.json').write_text(json.dumps(before,indent=2)+'\n',encoding='utf8',newline='\n')
inputs=json.loads((ROOT/'audit_reports/samsone356m_logitnorm_multistep_eval_inputs.json').read_text())
entry='''## 2026-12-13：交付LogitNorm step12789 ADQA及step8526 MMAU/MMAR/ADQA，四项各单张3090

用户确认调研计划后授权实施。隔离新增code/RSmol/samsone356m_logitnorm_multistep_eval/和run_samsone356m_logitnorm_multistep_eval_3090.sh。精确同一训练run samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/formal_20261212_151349137648162/formal/checkpoints/的model--step-12789.ckpt与model--step-8526.ckpt；注册step12789_adqa、step8526_mmau、step8526_mmar、step8526_adqa。all只四项，不重复旧最终MMAU/MMAR，不搜索latest。原LogitNorm评测、三项数据及其他训练/vendor共136份文件原字节保护；旧源码身份/输出/续跑保持。仍Windows本地代码→用户GitHub同步→远程Linux生产权重/数据/音频/GPU，未自动stage/commit/push、安装联网、读取远程checkpoint或提交真实GPU。本RM仅前插并保留本次写入前最新完整历史原字节。

两个快照均实际schema101/R3.5195三轮FP32训练合同。保存actual rows重算geometry且total12789；最终step12789/[3,0]，中间step8526/[2,0]，step8526仍epochs3/完整三轮recipe且属于计划保存步数，不改成两轮训练或其他schema。严格route/schema/registered step/cursor/formal非smoke/recipe/损失半径/precision/autocast/checksum/初始化SHA。采用实际训练初始化构造器从原发布Samsone356M完整strict加载、核固定SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，再安装实际训练RecurrentDecoder并恢复全部训练值（projector/LM32/FinalNorm/gate）；核state键shape/FP32/finite、冻结原发布值和frozen checksum、三处绑定embedding-head别名、named训练分组及strict加载后逐值相同。只读模型，不创建optimizer、不恢复训练optimizer/scheduler/RNG、不扫描S2库。旧schema2、含新LoRA/stepbias的schema102、错步数/游标/两轮recipe/错R/smoke等拒绝。

recurrent.py与原LogitNorm评测原字节相同，runtime.generate/cache_reference/restore_state AST完全保持。推理L1～13→[共享L14～25+学得concat gate]×3→L26～32→一次FinalNorm/head，56block/3gate/1norm/原始T3；gate首遍在内每遍全序列作用，恢复学得参数不重置。训练R/tau和.07/.29/.64不用于推理，不投影缩放、不平均出口、不改字母likelihood。56逻辑KV槽保留原physical layer_idx和Parameter对象；首题prefill+两增量对实际schema101完整无cache前向，FP32 atol/rtol1e-4且argmax相同，另有/无观察器完整生成tokens/text/prefix/prompt一致检查，参考共享只读权重不另拷整GPU模型。

各任务统一pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1、FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off。SoundFile float32→torchaudio各声道16k→mono→首30秒或右补480000→原Whisper50/两learned SEP；原题原槽原序/native小写ASCII/精确answer cue，不加题面EOS/chat/reply-only指令/固定256padding。原公开Samsone API/HFgreedy/beam1/cache/max100/EOS0/原token映射decode-strip保持；完整8192上下文prefix+100准入，不套训练500、不截断。GT不传generate。

MMAU/MMAR复用原完整1000读取和官方原始生成文本scorer，Parquet物理序/原MMAR metadata序、MMAU ID.wav优先否则原bytes、MMAR空槽保留和非分析995子集不变。强制成功原134M/356M FP32参考三artifact/1000PASS及协议/metadata/scorer/ID顺序/原题选项GT/音频内容一致，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32，可reference-root覆盖，不要求跨权重prefix相同。ADQA直接复用既有samsone356m_adqa_eval.data/scoring，完整data/ADQA/eval.jsonl3000原物理序，2～5原槽/空槽/重复/额外metadata保持，编码音频相对dataset根。原adqa_choice_exact_text_or_explicit_label_v3本地Top1原字节不改，不冒称官方脚本。候选正文优先、唯一native别名/再原槽标签，音乐音名、Unicode别名、重复项和空槽规则保持；解析不读GT，空答/无效计错，完整3000分母，CSV原候选正文、无效空白且csv_submission_ready单独标记。ADQA不依赖MMAU/MMAR参考。

data.py/score.py与成熟dual_delta评测原字节相同，含完整相对路径+scope/编码内容SHA及ADQA原相对路径，节点实际挂载路径临时解析。CPU绑定checkpoint/source/catalog/assets/native prompt后GPU复核，原输出锁/逐题fsync-checksum/partial尾备份/同身份补缺沿用storage，完成不重生成，跨step输出拒绝。all每checkpoint仅完整CPU加载一次，ADQA catalog共同准备一次，两个checkpoint的ADQA完整prompt token摘要必须相同；至多一个CPU模型，全部CPU检查和释放结束后才vc。checkpoint或单数据集失败只阻相应项，ADQA token不一致则两ADQA都阻断，其余可独立提交。CPU模型弱引用释放/全部准入前零vc用接口夹具验证通过。check-args无Torch/音频包/资产读取，preflight-only零提交。ADQA完整结果有无权重/音频/ML依赖CPU重评分入口，保留raw另写rescore_v3目录。

最终离线CPU19/19首次完整通过、0skip，主体163.846秒/总167.755秒，受测源码全程不变。真实小native32/eager+SDPA、非恒定学得gate、56独立cache六增量/分块、schema101三出口T3对缓存原始logits、70/3/3训练和56/3/1推理轨迹、完整34111 BPE/输出头/原生HF EOS及100tokens/实际WAV、生产960门控实算与15:5GQA meta形状通过。两个actual schema101 payload序列化、step8526仍三轮合同、无optimizer构造的完整恢复、全部学得值/冻结tie/严格反例通过。四项完整8000题实际scorer夹具和完成续跑、ADQA13+2987/partial备份、跨checkpoint输出拒绝、CPU→GPU绑定/原参考变更拒绝、v3边界、无ML纯预览与CPU重评分、实际Bash链及四项单3090资源/逐参数转发通过。合成ADQA fixture60%/600空答，MMAU/MMAR fixture25%/250空答仅验收分母/评分流程，不是模型成绩。

真实本地输入另49.150秒通过：MMAU/MMAR全部2000条metadata/原生BPE摘要与旧评测相同（该审计按metadata序，不冒充Parquet物理序或远程参考完整检查）；ADQA3000全部原编码音频/metadata/catalog与20261208原始审计相同，两checkpoint无参数原生题面摘要相同。原1空槽行/75重复候选行保留；11913个非空候选五种形式（正文/原生别名/标签/标签正文/标签别名）及唯一空槽标签无效全部通过。无生产权重参数对象、无GPU模型推理；实际小audio encoder/features、发布构造和vc为明确夹具。现有Windows torchaudio ABI适配只用于测试启动器，不进入Linux；沙箱读取SoundFile和GitBash内部管道被阻后授权沙箱外完成离线检查，未安装或联网。尚未运行远程checkpoint/CUDA/3090、生产分数/显存/吞吐。

默认独立outputs/RSmol/samsone356m_logitnorm_multistep_eval_fp32_v1/multipass_option_logitnorm_r3p5195/formal_20261212_151349137648162/{step-12789/adqa,step-8526/mmau,step-8526/mmar,step-8526/adqa}。查看evaluation_report.status=PASS及完整rows_completed；MMAU/MMAR official_evaluation.reported_rows1000，ADQA scoring.total3000。JOB及提交报告在code/RSmol/log/samsone356m_logitnorm_multistep_eval/。用户同步代码后远程RSLAM根git pull --ff-only，再分别bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh step12789_adqa、step8526_mmau、step8526_mmar、step8526_adqa；all仅四项。本地依sync_files.txt精确审阅后由用户commit/push。

交付README/parent_sources/rm_before/sync_files以及audit_reports/samsone356m_logitnorm_multistep_eval_{validation,inputs,delivery}.json。Python3.10 AST14份、两Bash脚本/四README Bash块、136既有文件保护/完整RM历史/同步清单文件存在不被ignore、原数值计算与三数据协议AST不变全部通过。当前评测源码身份：SOURCE_SHA_PLACEHOLDER。

'''.replace('SOURCE_SHA_PLACEHOLDER',inputs['source_sha256'])
(ROOT/'RM.md').write_bytes(entry.encode('utf8')+raw)
print(json.dumps(dict(previous_RM_bytes_preserved=before['bytes'],source_sha256=inputs['source_sha256'])))
