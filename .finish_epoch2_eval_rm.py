from pathlib import Path
import hashlib
import json
import sys

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'code/RSmol'))
from samsone356m_epoch2_permute_seed_eval import registry as r
v=json.loads((root/'audit_reports'/f'{r.PACKAGE.name}_validation.json').read_text(encoding='utf-8'))['latest']
assert v['status']=='PASS_LOCAL_CPU' and v['tests']==23 and v['skipped']==0
bindings='\n'.join(f"- {key}：schema{s['schema']}/{s['stage']}，{s['route']}/{s['run']}/formal/checkpoints/model--step-4264.ckpt；training_seed={s['training_seed']}，{len(s['schedule'])}逻辑层/{s['slots']}槽/{len(s['routers'])}router/新增{s['added_parameters']}。" for key,s in r.MODELS.items())
prefix=f'''## 2026-12-22：交付T1–T4四checkpoint的16项独立评测，训练seed-policy与评测原序1234分离

用户指定T1/T2/T3/T4最终4264各做四项eval，先只读调研计划，随后授权逐一交付。本轮新增code/RSmol/samsone356m_epoch2_permute_seed_eval及run_samsone356m_epoch2_permute_seed_eval_3090.sh，复制隔离原stage2_six_variants_eval。按T1→T2→T3→T4逐个注册、strict模型恢复/错合同-state拒绝/eager-SDPA独立参考各3/3先验收，再联合10/10，当前完整23/23、0skip通过。816份原训练/评测/数据工具来源normalized-LF SHA保护保持，869同步路径存在未忽略，旧训练/评测和MMAU-Pro清单不改。Windows本地核心代码→用户GitHub→远程Linux生产权重音频/CPU/GPU流程保持；无子agent、安装下载联网、自动Git暂存commitpush、远程访问或真实vc提交。

精确固定注册（以下均/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol下）：

{bindings}

T1/T4为原生LlamaModel32物理层各一次、无memory/router。T2/T3为对应训练包精确MeshDecoder，32物理43逻辑、L1–13→共享L14–24两遍→L25–32→一次FinalNorm/head；五槽六Linear960→5共28830，m0原多模态embedding/四零槽每完整forward重建，全槽加性写入，pre query/value=Prelude输出，各Core write/read query=本轮输入、write value=本轮输出。无U/ChoiceCE/额外norm/重注入。T1/T4与T2/T3各同state键shape，必须结合schema/route/stage/experiment_id/完整训练recipe及实际来源，不凭4264或架构合并，不查latest。

四份全部发布初始化直接S2，默认initial-checkpoint为models/Samsone/samsone_356m_model_bf16.ckpt，SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，仅构造/冻结参照。安装对应decoder后strict覆盖最终4264完整FP32模型，全Projector/LM32/FinalNorm/学得router继承、不重施初始bias。核全键shape有限FP32/冻结逐值checksum/tied embed-head/4或5具名训练库存/加载逐tensor一致，完整训练recipe含experiment_id/seed/text_view_policy、实际rows geometry/两轮4264/cursor[2,0]/完成scheduler/context8192/自身摘要/initialization发布bytes-SHA且无Stage1-base组合。只model-only，不调用训练build/TrainingModel、不创建恢复optimizer/moments/训练scheduler/RNG/游标、不读训练manifest/index/permutation_plan。T1/T2 contract仅导入epoch_views的POLICY常量，不调用permutation/permute_record/select_view；完整torch.load和SHA有I/O。

训练与评测明确分离：T1/T2训练seed1234、第一轮原选项/第二轮逐题同uniform24排列；T3/T4训练seed2026、两轮原选项。这些仅为训练来源合同，所有四项评测维持各benchmark原题选/GT/题序，evaluation_seed统一1234，不生成评测排列或按训练epoch选视图，不改变prompt、不强制字母。run_config/report/s2_restore单独保存experiment_id、training_seed、完整training_text_view_policy、evaluation_seed、evaluation_option_order=original_benchmark_order；CPU score-summary也核这些字段，错误seed/view/原序声明拒绝。与历史同架构467/483的核心一致，但新schema491–494独立绑定。

四task protocol与既有逐项相等。MMAU test-mini1000原Parquet物理序/官方音频优先否则encoded bytes；MMAR1000原metadata序；原生成直交各原evaluation.py且完整分母。保持成功native FP32参考metadata/题选prompt/GT/encoded音频/scorer审计，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32/mmau和mmar，可指定受支持的已有成功356M参考；记录参考HF cache与当前full-prefix无cache差异。ADQA仍完整3000原eval.jsonl/相对audio_path和既有adqa_choice_exact_text_or_explicit_label_v3本地Top1，不换ADQA训练v3或2000划分；正文优先/唯一native alias/标签正文一致、音乐Unicode/空重复槽保持，解析不读GT。

Pro复用已验证4592MCQ/5305源/713排除/5039唯一音频/0非法清单，seal ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42；无需重解压/筛题，保留绑定data.zip、原2至11选项含空重复槽/多音频源序。CPU verify后流读约49GB encoded SHA及SoundFile header，worker和逐题前后再核，完整相对路径+SHA支持hpc_stor03/cloudstorfs挂载别名。原MMAR登记SHA+AST的string_match，原文本/GT/全choices直传，无预抽字母/按GT改写，明确MCQ transferred非官方NV-Embed/非5305总分，无需NV-Embed/Qwen/NLTK。空/非法输出计错，音频/执行错误停止可续跑，不跳题缩分母。

统一FP32/batch1/seed1234/eval-inference_mode/noAMP-TF32/greedy单beam/max100/EOS0，逐token重算完整多模态prefix+已生成token，无KV/跨forward memory。原native lowercase/ASCII/prune/选项顺序/精确 answer: cue/decode-strip，GT/transcription/kwargs不入模型，无CoT强制字母，prefix+100≤8192/no500/no截题选。SoundFileFP32→逐声道16k sinc→平均mono→每段首30秒/右补480000→Whisper50；Pro4162单/413双/17三各段独立原序、每题一次batched encoder/projector、native SEP组合、LM batch1、prefix=1+51*N+prompt_tokens。每forward核实际32/43层、0/6router、FinalNorm1/有限FP32/no-cache；首题/首双/首三3步独立logits-argmax参考和开关hook完整生成一致。各段30秒后内容未输入/spatial325转mono/32与43调用非等FLOPs限制保持。

16独立pdgpu3090/1GPU8CPU32G/1node/原镜像/mellow_c8204d8/TF4.54.1，每模型9592、总38368正式结果。支持t1/t2/t3/t4各4项、16单项、四task各4模型、all16，路径覆盖限单模型-task，output-root/reference-root可共同覆盖。组CPU每模型完整一次核四catalog/native prompt，all共享四数据（Pro49GB一次），一次只留一个CPU模型、全部释放后才vc。模型失败只阻其4项，单数据/参考失败仅阻该task，vc失败继续其余且整体非零；check-args标准库无资产，preflight-only完整CPU零vc。GPU保留容器隔离或明确ordinal，available且device_count1才cuda0；CPU/GPU绑定catalog/native prompt/assets/checkpoint/source，运行中不更新checkout。

独立output根outputs/RSmol/samsone356m_epoch2_permute_seed_eval_fp32_step4264_v1/<t1|t2|t3|t4>/<固定源run>/step-4264/<task>，16目录和旧输出无交集，独立job/model/task日志和submission target。run_config/input_catalog/raw_generations/progress/evaluation_report及各原predictions/scoring保持，绑定model/schema/route/run/checkpoint/实验seed-policy/固定eval身份/catalog/nativeprompt/scorer/manifest/source。锁/逐题fsync-checksum/断尾先备份恢复，仅补同身份连续后缀，完整坏行跨模型拒绝；完成重提不生成，中断重提同单项参数。

CPU score和每模型四项独立summary/all16总表，核完整raw摘要/覆盖/schema-run/实验身份/同模型四项同权重/参考锚点/独立分数复算，跨模型核同task catalog/prompt tokens/processed waveform-features/scorer/source，不要求学得Projector/prefix相等。表保留训练seed/完整text_view_policy/评测seed和原序声明/32或43层/槽/router，仅列T2减T1（同1234同训练重排）、T3减T4（同2026同训练原序）两组架构配对百分点差。T1/T4或T2/T3同时改seed-policy，不解释纯重排效应；两seed不建立统计稳定性。ADQA-Pro score和全部summary只需标准库，MMAU-MMAR额外原CLI已有依赖，不加载权重或解码音频。

当前完整23/23、0skip，入口{v['seconds']}秒，源码身份{v['source_identity']}，源码测试期间稳定；四实际训练producer/validator小32层FP32更新+合成完成4264元数据payload、strict恢复/错误state和experiment-seed-policy拒绝，eager-SDPA多长度参考、960/FF2560/15:5 meta库存、禁训练build/TrainingModel/排列函数、原评测选项保持、真实WAV/SoundFile/纯Torch sinc/mono/逐段30秒/SEP、EOS100/BPE/>500/8192边界。完整5305来源/5039微型WAV和16任务38368生成夹具经真实reader/Parquet/原缓存scorer/ADQA v3/Pro matcher/Journal、完成复用/断尾续跑/混写和五绑定拒绝/实验评测字段损坏拒绝/禁ML CPU score-summary；四CPU释放先于16mock vc和失败隔离/真实Bash/GPU环境选择通过。已有离线依赖无安装下载；沙箱拒读SoundFile后按批准本地离线CPU沙箱外验收。TorchAudio ABI不兼容原生扩展仅测试启动器排除，保留纯Torch sinc和SoundFile，生产后端不改。发布构造/tiny encoder-features/全生成/CUDA-vc明确夹具，未读生产权重/完整真实音频、未测CUDA显存吞吐准确率，不以夹具分数当生产实测。

交付README/parent_sources/rm_before/sync_files、tests/test_samsone356m_epoch2_permute_seed_eval.py、validate同名入口、check_samsone356m_epoch2_permute_seed_eval_delivery.py与audit_reports对应validation/delivery JSON。用户按本包sync_files审阅Git同步；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_epoch2_permute_seed_eval_3090.sh加t1/t2/t3/t4各提交四项，可先all --check-args；all为16项替代入口，勿重复提交。README含4组、16单项、恢复/CPU重评分/各模型与all汇总命令。此条写入前重读最新RM并逐字节保留全部旧正文及同期内容。

'''.encode('utf-8')
path=root/'RM.md';before=path.read_bytes()
assert not before.startswith(prefix[:100]),'entry already inserted'
assert path.read_bytes()==before
path.write_bytes(prefix+before)
assert path.read_bytes()[len(prefix):]==before
print(json.dumps(dict(previous_bytes=len(before),previous_sha256=hashlib.sha256(before).hexdigest(),prefix_bytes=len(prefix),suffix_preserved=True)))
