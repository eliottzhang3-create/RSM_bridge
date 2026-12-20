## 2026-12-20：交付两个Speech Stage2最终3879的标准库CPU SD-Eval情绪judge

用户已完成urllib中转API测试（HTTP200/API_OK，返回gpt-4o-2024-11-20/fp_201741bab3），并回传两模型完整生成PASS：各1289/0skip，RAV80/JL384/MEAD825；cot全部合法格式/EOS/无空答，token_gate1288合法/EOS、1条965预算耗尽且answer未闭合，固定导出空字符串。该空题继续保留1289分母，不重生成/修复/剔除，也不预置0分，提交同一裁判获得实际1–10评分。此状态来自用户终端回传，本地不声称读取过远程生产artifact。

新增独立code/RSmol/sdeval_judge及judge_sdeval_test_emo.py，不修改正在/已完成的生成代码。Windows本地核心代码→用户GitHub→远程Linux执行，纯Python3.10标准库urllib/JSON/AST，无openai-SDK/NumPy/Torch/音频依赖，无checkpoint或音频读取、vc/GPU提交。110份既有生成/训练/vendor/音频准备与测试文件原字节保护未变，原生成source identity仍ea70a6a2ee2ddbbf13fc3aac991b6b04b4f996007c71e1428b18e76d02772097。无子agent、依赖安装、自动Git暂存commitpush或付费API调用。

默认读取用户两路径cot/formal_20261217_221829678912941/step-3879/test-emo与token_gate/formal_20261218_003639208904676/step-3879/test-emo，均位于outputs/RSmol/samsone_speech_sdeval_generation_fp32_step3879_v1。先纯只读核六artifact齐全、原203/204 route/3879恢复审计、run_config与GENERATION_PASS/progress1289/0skip/source counts、raw/pred摘要和每行binding-checksum/原序唯一ID/固定answer解析与pred一致、复算格式-stop-token统计，及两模型原输入waveform/features/prompt指纹、代码和协议一致。prepared只读manifest/inputs.jsonl/provenance/test-emo.json，核已封存seal aad84d2552a5508206b95d002426c90037406a513ae16e6d7db98ef851c72a3e及metadata SHA feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac；不再原音频verify/decode/读Parquet-TAR。两个模型全部准入后才允许API。保留metadata来源独立验证false/镜像等价NOT_PROVEN。

官方llm_eval.py/prompts.py/Apache2.0 LICENSE原字节下载到official/并固定SHA，prompts 661e19c2d13de3f4a185e96d1fd8cb5eed228c7704abfdd731297a1542667f36，llm_eval a9047afd3e34a7bdec137fe4b01a3ad113f19f7435619b00c835dd937f2d7442。初次终端下载遭沙箱联网限制后获准仅公开源码下载；GitHub API commit查询403限流，sources.json如实记null，采用content SHA不编造commit。运行时AST只提取原emotion_sys/user模板和find_number_in_brackets函数，不执行官方SDK/CLI。原英文/空白/info.title/评分函数优先级保留，外加有限1–10校验；只发transcript、info和final reply，不发think、模型名、checkpoint、音频或五参考。temperature0/seed1337/非stream，和官方一样省略max_tokens及max_completion_tokens。默认https://api.xi-ai.cn/v1，request gpt-4o、强制响应gpt-4o-2024-11-20，记录model/fingerprint/usage/解释/request-id；报告说明relay自报版本不等于独立验证上游，seed不保证跨时间逐字一致。

check all只校验不读key、不联网不创建输出；pilot all每模型原序每个source第一条（0/80/464）共6基础请求，正式相同提示词参数、同ID比较，PILOT_PASS不发布全量score。judge all顺序两模型各1289共2578基础评分，复用6条试评，不重复成功项；完整1289有效评分才SD_EVAL_JUDGE_PASS并算均值和source均分，未解决时JUDGE_INCOMPLETE/score null，不用成功子集冒充。summarize all重新验证输入/配置/每个raw请求与原解析，全覆盖后写comparison_summary.json及paired_scores.csv、token_gate减cot的1–10评分点差，不误称准确率百分点或统计显著。

默认独立输出outputs/RSmol/sdeval_judge_gpt4o_step3879_v1/<model>/<source_run>/step-3879/test-emo。judge_config/input_catalog绑定原生成与metadata摘要/协议/endpoint/请求与返回版本/源码/传输参数；密钥只取SD_EVAL_API_KEY，仅Authorization内使用，禁止CLI/key源码持久化，HTTP重定向关闭/默认HTTPS证书验证，错误与原响应同值key脱敏。串行间隔.5秒/timeout60/每题每次执行最多3次；408/409/425/429/部分5xx与网络失败有限退避，401等fatal停止对应目标。模型变化/截断/拒答/非法分数保存原文停下，不自动换参数模型或重抽。request_started先fsync、结束结果再fsync-checksum；断尾仅修本judge journal且先备份，完整坏行拒绝。中断未持久保存响应可能已计费，默认不默默重发，已失败/含糊题需用户显式--retry-failed才新付费尝试，成功分数保持。传输重试也可能重复计费，明确披露。

最终19/19标准库离线CPU测试通过、0skip，入口37.141秒，Python3.10 AST/源码测试期间稳定/110旧文件保护/24同步路径存在未忽略及本次文本空白检查通过，未导入torch/transformers/soundfile/torchaudio/numpy/openai。真实文件、JSON/SHA/锁/fsync/journal、官方snapshot AST/原prompt与parser、隔离-I -S预览、urllib Request/Bearer/禁重定向/HTTPError/脱敏；合成两完整1289生成、空答保留、两模型2578模拟评分/试评复用/完成零请求/残尾和含糊请求重试/429成功与预算耗尽/401和返回模型变化停止/评分中输入改变不发布PASS/配置损坏与未完整summary拒绝通过。所有生产artifact、checkpoint审计字段和API回复评分均为明确夹具，未访问中转站或远程输出，不把模拟7分称实测。只有官方公开源码下载使用网络；用户真实API连通回传另记。

交付README、24路径sync_files、tests/test_sdeval_judge.py/validate_sdeval_judge.py及audit_reports/sdeval_judge_{validation,delivery}.json。用户本地清单审阅后自行commitpush；远程pull后python -B -u code/RSmol/judge_sdeval_test_emo.py check all，再隐藏read/export key与pilot all。试评正常后judge all及summarize all，无环境安装或GPU排队。仅前插，保存写入前最新RM所有原字节。

## 2026-12-20：交付原MeSH454与Baseline455最终4264的MMAU-Pro纯MCQ两个独立评测

用户回传MMAU-Pro MCQ_MANIFEST_READY/VERIFIED：5305源行、4592选择题、713排除（open625/instruction following87/不足两选项1）、0非法记录、5039唯一音频；seal ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42，4162单/413双/17三音频。用户确认具体计划并授权实施，强调两个checkpoint不可混在一起。本轮新增code/RSmol/samsone356m_stage2_mmau_pro_mcq_eval和run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh，复制隔离旧stage2_compare_eval模型恢复和无cache生成核心；244旧来源LF归一化SHA保护未变。仍本地Windows代码→用户GitHub→远程Linux权重数据/CPU准入/GPU，无子agent、下载安装、自动stage/commit/push或实际远程/vc操作。

精确绑定MeSH schema454/MESH_STAGE2：outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261218_235533710792184/formal/checkpoints/model--step-4264.ckpt；Baseline schema455/NONLOOP_STAGE2：outputs/RSmol/samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1/formal_20261219_185111308657375/formal/checkpoints/model--step-4264.ckpt，均在/hpc_stor03/sjtu_home/jinwei.zhang下，不选latest或schema456/457。原training_modules/checkpoint_contract/restore_state/construct/validate_prefix/greedy_full_prefix/reference_logits/full_prefix_reference八函数AST保持。发布356M仅构造和冻结参照，strict覆盖目标完整FP32 state，继承已学Projector/LM32/FinalNorm/MeSH六router weight-bias；原合同/schema-route-stage/final4264/cursor[2,0]/2epochs/geometry/recipe/scheduler/全键shape-finite/冻结逐值checksum/绑定head/具名库存保持。不恢复来源optimizer/scheduler/RNG/训练游标，不读取Stage1 checkpoint或训练数据。

默认data/MMAUpro/manifests/mcq_textmatch_v1及test.parquet/原data/...，直接调用未改清单verify并核用户完整seal/4592覆盖，不再筛题或改题序/空重复选项/GT。CPU补充5039文件encoded SHA256和SoundFile header/真实时长声道率，约49GB内容读取；all共享一次CPU数据准入，分模型入口各自独立。节点重新准入并在每题解码前后核音频内容/头，坏音频记录ID/路径停止可续跑，不跳题。源路径按完整相对路径+内容SHA支持hpc_stor03/cloudstorfs挂载别名，无basename/inode混配。GT/transcription/kwargs不进入模型。

沿原Samsone一题有序多音频API：每段SoundFile FP32→逐声道16k sinc→平均mono→各段独立首30秒/右补480000→Whisper50，每题一次encoder/projector批处理[N,50,384]，LM batch1；原生SEP+audio1+SEP+audio2+SEP...+题选，prefix=1+51*N+prompt_tokens。多音频不波形拼接，不增加编号指令；长音频后段和spatial_audio325题空间声道未保留的限制明确记录。FP32/seed1234/eval-inference_mode/noAMP-TF32、greedy单beam/max100/EOS0/full-prefix每token重算/noKV，MeSH32物理47逻辑/五槽逐forward重建、baseline原生32保持；原lowercase-ASCII/prune/精确 answer: /decode-strip，8192完整prefix+100检查，无旧500限制/题选截断或CoT。首题及首个双/三音频做3步独立参考和开关hook全生成一致，每forward核层/router/FinalNorm和零cache。

CPU评分独立4592封装，原MMAR/code/evaluation.py登记GitHub/HF SHA及string_match AST准入，原生成字符串/原GT/全choices直接传入，word-token包含答案且无错误选项新增词元，空答计错，标签不先解析/正文不改写/GT不要求唯一映射。明确MMAU-Pro MCQ transferred string-match，非官方NV-Embed或5305总分，不加载未准备的NV-Embed/Qwen/NLTK。各自scoring_report含correct/4592、accuracy、category/audio_count/原始length_type/choices_count分组及空答/max100统计。CPU score只读完整raw重算后写对应单模型评分，不加载ML/Arrow/音频；summary核两独立完整PASS/实际raw摘要和anchor、schema/run/step与报告复算一致，再比两模型catalog/原生prompt tokens/逐段processed wave-features/scorer/source/seal，输出两分数和MeSH-baseline百分点差，不比较各自已学projector/prefix嵌入。

新输出根outputs/RSmol/samsone356m_stage2_mmau_pro_mcq_eval_fp32_step4264_v1，MeSH在mesh/formal_20261218_235533710792184/step-4264/mmau_pro_mcq，baseline在baseline/formal_20261219_185111308657375/step-4264/mmau_pro_mcq；GPU日志/单独submission分别code/RSmol/log/samsone356m_stage2_mmau_pro_mcq_eval/{mesh,baseline}。两入口各CPU完整模型准入/释放后独立pdgpu3090/1GPU8CPU32G/1node，原镜像/mellow_c8204d8/TF4.54.1；all是两个独立作业的替代入口、失败隔离、全部CPU释放先于vc。check-args仅标准库无资产，preflight-only零vc；GPU在Torch导入前保留显式CUDA环境、可回退GPU_DEVICE_ORDINAL，实际available且device_count1才用cuda0，不凭空设置宿主NVIDIA序号。模型名/run/schema/checkpoint/manifest/catalog/prompt/scorer/source身份及文件锁防混写，跨模型复用目录拒绝；逐题fsync/checksum/partial尾备份恢复/同身份只补缺，已完成不重生成。

最终完整离线CPU14/14、0skip，主体177.029秒/入口180.449秒；受测源码稳定、244来源保护、271同步路径存在未忽略、Python3.10 AST/Bash/README检查均PASS。真实小native32/MeSH47 eager-SDPA独立公式、多音频原SEP逐tensor/真实WAV不同采样率和双声道/逐段首30s/native mono/实际sinc边界、原生EOS100及参数hook清理、完整34111 BPE/>500 prompt/多段8192边界；两实际producer载荷真实FP32更新后模型-only全state恢复/错stage-schema-recipe/坏state冻结tie库存拒绝。真实5305合成Parquet/5039微型WAV/两模型完整9184条明确生成夹具，经真实manifest-reader/原scorer/Journal/完成复用/CPU禁ML重评分和summary；中断断尾续跑、跨模型/config/checkpoint/五绑定拒绝；两CPU释放先于两mock vc/失败隔离/标准库preview/真实Bash及GPU环境选择通过。小encoder/features、生产发布构造、全量模型生成及vc为明确夹具，未读生产checkpoint/完整生产音频或实际CUDA显存吞吐和真实准确率，不把夹具分数当实测。

首轮两项测试参考问题（mock持有模型及忽略真实sinc边界）仅修测试；新增tokenizer夹具补原生PAD设置；首次14项已通过但Windows环境clear/restore丢Git注入空值导致Git gate失败，改为替换环境mapping后最终全部关卡通过。已有本地离线音频依赖需显式audio_packages路径；沙箱限制经批准仅本地沙箱外CPU验证，TorchAudio扩展适配仅测试启动器，未安装升级或替换生产后端。

交付README/sync_files/parent_sources、tests/test_samsone356m_stage2_mmau_pro_mcq_eval.py与validate同名入口、audit_reports/samsone356m_stage2_mmau_pro_mcq_eval_{validation,delivery}.json。用户本地按sync_files审阅Git同步，远程RSLAM根git pull --ff-only；bash code/RSmol/run_samsone356m_stage2_mmau_pro_mcq_eval_3090.sh mesh --check-args后同入口mesh正式一项，baseline同样两条独立命令；默认两checkpoint已注册，无需传权重。已有音频/manifest无需重新准备，中断仅重提对应模型；两者PASS后bash code/RSmol/samsone356m_stage2_mmau_pro_mcq_eval/run.sh summarize。此条前插，写入前重读最新RM并逐字节保留全部旧正文。

## 2026-12-20：交付发布权重直接S2的MeSH schema457最终4264三项评测，推理评分与此前对齐

用户指定/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261220_183725605510456/formal/checkpoints/model--step-4264.ckpt做完整MMAU/MMAR/ADQA；只读计划后授权适配并强调推理/评分一致。新增code/RSmol/samsone356m_mesh_stage2_from_released_eval与run_samsone356m_mesh_stage2_from_released_eval_3090.sh，复制隔离既有单模型aggressive_stage2_eval，336份旧来源LF归一化SHA保持。仍本地Windows核心代码→用户GitHub→远程Linux权重音频/GPU，无子agent、安装联网、自动Git暂存commitpush或真实GPU提交。

精确注册schema457/MESH_STAGE2_FROM_RELEASED及上述route/run/final4264，不找latest。使用samsone356m_mesh_l14_28x2_stage2_from_released训练decoder/contract；校验完整2epochs/cursor[2,0]/actual-rows geometry/recipe/完成scheduler/context8192/合同checksum。区别于454/456：initialization直接核发布356M bytes-SHA（8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8），无项目Stage1来源/base_initialization对，后者明确拒绝。原Stage1 LR峰Projector3e-5/LM5e-5/router1e-4仅来源recipe元数据核验，不用于推理。发布仅构造与冻结参照，安装同MeSH后strict覆盖目标完整state，已学Projector/LM32/FinalNorm/六router weight-bias全继承，不重置零weight/初始bias。全键shape/FP32有限值/冻结checksum和逐值参照/绑定head别名/五组具名库存及加载后逐tensor一致保持。audit以initialization_recorded和published_model_only_skip_project_stage1准确记录，不误标Stage1初始化；不调用训练build，不创建/安装optimizer、moments、训练scheduler、RNG或游标，不读取训练manifest/staging/旧23086文件，torch.load和哈希仍有I/O。

MeSH仍32物理/47逻辑，L1–13→共享L14–28两遍→L29–32→FinalNorm/head一次，960/FF2560/15:5GQA/34111绑定词表/六router28830参数。五槽每完整forward重建，m0为Prelude前完整多模态嵌入、其余零、全部加性可写，pre/loop query-value保持。生成/独立参考/文本准入函数除私有运行属性名外与原版及激进版评测器源码相同，data.py文本相同，三项protocol字典逐项一致。FP32/batch1/seed1234/eval-inference_mode/noAMP-noTF32/full-prefix greedy单beam/max100/EOS0/noKV，每token重算完整原前缀+已生成token，记忆不跨forward或题，音频编码投影每题一次。原公开API SoundFile FP32每声道16k→mono/首30右补480000/Whisper50/两SEP/native lowercase-ASCII/原题选顺序/精确 answer: /prune映射decode-strip保持；无CoT或只答字母指令，GT不入生成，context8192完整prompt+100预检，无500上限/截断。

MMAU test-mini完整1000原Parquet物理序/官方文件优先否则原编码bytes，MMAR完整1000原metadata序/空槽，ADQA data/ADQA/eval.jsonl完整3000原JSONL序/2–5槽/重复空槽保留。两官方任务原始文本交原evaluation.py，不抽字母/改正文，完整1000分母；沿成功原134M FP32参考三artifact/官方PASS1000/metadata-scoring/题选prompt-GT metadata/encoded音频核对，可显式已有成功356M reference-root，报告保留参考HF cache与当前无cache的执行区别。ADQA既有adqa_choice_exact_text_or_explicit_label_v3本地Top1非官方，正文优先/唯一别名/标签正文一致/音乐Unicode保留，解析不读GT、非法空答计错保留3000分母，不依赖两参考。首题3步logits/argmax对独立五槽公式且有无观察器完整IDs/text/prompt/prefix相同，每token核47层/六router/一次final norm/零缓存。

all一次CPU完整模型加载核三catalog/native prompts，释放后才三个独立vc；每项pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1。模型准入失败零vc，单data/reference失败隔离对应项，vc失败继续其余且总体非零。支持all/mesh组三项与mmau/mmar/adqa单项，checkpoint/dataset/output-dir覆盖仅单benchmark；check-args标准库不读资产，preflight-only完整CPU零vc。CPU与节点绑定catalog/native_prompt/assets/checkpoint/source五SHA。新输出根outputs/RSmol/samsone356m_mesh_stage2_from_released_eval_fp32_step4264_v1/mesh/formal_20261220_183725605510456/step-4264/<mmar/mmau/adqa>，log/submission在code/RSmol/log/samsone356m_mesh_stage2_from_released_eval，与既有训练评测隔离。

保存run_config/input_catalog/raw_generations/progress/evaluation_report及官方预测日志或ADQA预测CSV/scoring，锁/逐题fsync-checksum/partial尾备份恢复/同身份只补缺/完成不重生成，身份冲突拒混写；完整根相对路径+encodedSHA兼容挂载别名，不比basename/inode。纯CPU score保留ADQA v3；summarize仅要求本模型三PASS/正确457合同run-step/完整1000-1000-3000 raw/首题验证/合法分数、三任务同checkpoint-source，拒旧454/456、混合identity或缺项，输出evaluation_summary.json/csv三项成绩，不依赖baseline或算差值。

最终完整离线CPU 15/15、0skip，入口147.5秒，源码稳定、336旧文件LF保护、365同步路径存在未忽略/Python3.10 AST-Bash-README全部PASS。实际schema457 producer小模型真实FP32更新＋明确合成完成4264元数据，先原producer validator后测strict全state/已学router继承/冻结tie库存/不创建来源optimizer或访问Stage1、direct初始化字段与Stage1 LR/原bias recipe严格校验，457与454/456互相拒绝。eager-SDPA多前缀独立五槽3步参考、真实WAV/native API EOS100/参数对象值不变/异常hook清理、完整BPE/>500 prompt/960:15:5 meta库存；三项完整5000合成题真实reader/缓存原官方scorer/ADQA v3/journal/完整重提复用、13行中断续2987/partial修复/五绑定拒绝/summary旧schema非法分数混合identity缺项拒绝；禁ML标准库preview/CPU score-summary/真实Bash、一次CPU加载释放先于三mock vc及失败隔离通过。使用既有.hrm环境，无安装升级；依赖沙箱限制后获准仅本地离线验证，TorchAudio native扩展排除仅测试启动器，真实pure-Torch resample/SoundFile使用，生产后端不改。发布构造/小encoder-features/全题模型生成和生产metadata准入/vc为明确夹具，未加载生产checkpoint/全库真实音频或跑CUDA显存吞吐/准确率，不将夹具分数称生产实测。

交付README/sync_files、tests/test_samsone356m_mesh_stage2_from_released_eval.py与validate_samsone356m_mesh_stage2_from_released_eval.py、audit_reports/samsone356m_mesh_stage2_from_released_eval_{validation,delivery}.json。用户本地按新sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_stage2_from_released_eval_3090.sh all --check-args，再同入口all正式三项；失败按mmau/mmar/adqa重提、--preflight-only可只CPU。完成后bash code/RSmol/samsone356m_mesh_stage2_from_released_eval/run.sh summarize。此条仅前插并保留写入前最新RM全部原字节。

## 2026-12-20：交付MMAU-Pro纯MCQ的CPU清单生成与音频解压命令

用户要求先准备音频解压和纯MCQ评测manifest，再实现两份Stage2最终4264的生成/评分。本轮新增隔离code/RSmol/mmau_pro_mcq_prepare与入口prepare_mmau_pro_mcq_manifest.py；仅标准库+惰性PyArrow，无Torch/Transformers/tokenizer/scorer/音频解码或checkpoint读取，不提交GPU。仍Windows本地核心代码→用户GitHub→远程Linux数据与执行；不下载/安装、自动stage/commit/push、执行远程命令或使用子agent。原stage2_compare_eval及旧I/O共17文件原字节SHA保护不变，I/O帮助文件复制隔离。

筛选沿官方closed-ended类别：category不为open/instruction following，choices非null且len>1。原Parquet物理序/原索引/ID/全部metadata和GT保留，所有选项槽含空/重复与多音频引用顺序保持；不按GT可映射性、模型输出或音频处理难度筛题。model_input只含原问题+有序a)..题选prompt及audio_paths，不含GT/transcription/kwargs；当前不tokenize/小写ASCII、不拼接/裁剪音频，多音频模型输入留后续生成阶段。未来MMAU/MMAR string_match迁移是明确非官方MMAU-Pro评分，不加载未准备的NV-Embed/Qwen，本轮无生成或评分实现。

远程默认/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAUpro/test.parquet；unzip -n data.zip到同一MMAUpro根，保留data/...原目录结构，不扁平化或重复套data。prepare默认输出manifests/mcq_textmatch_v1，manifest.jsonl/excluded.jsonl/audio_inventory.jsonl/errors.jsonl及manifest.json/prepare_report.json。原Parquet内容SHA、逐条source/record SHA、代码LF摘要、筛选策略/题序/统计/输出摘要seal封存；GT映射失败不排除，非法元数据/缺失非空文件等使整体失败，不发布缩小分母的清单。音频仅stat存在/regular/非空/大小，不读音频内容。存在data.zip时自动读中央目录，将入选完整相对路径/大小与ZIP比对并记录CRC元数据；不重算解压音频CRC/内容SHA，不保证同大小内容或可解码，ZIP身份是大小+中央目录摘要而非整包SHA。重复prepare验证后只读复用，verify重读源独立重建筛选和清单逐项核对；根路径可换挂载别名。锁/同级暂存/不覆盖原子发布，失败保留building/errors/failure_report，残留锁不自动接管。

最终离线CPU22/22通过、0skip，验证入口6.015秒（主体5.286）；Python3.10 AST、受测源码稳定、17旧来源保护、独立I/O字节一致、13同步路径存在未忽略、git diff --check均PASS。真实PyArrow26 Parquet/行组、磁盘WAV仅stat、真实ZIP目录和CLI、5305行合成全量动态分母、多音频/11选项/空重复槽/未映射GT/源和清单变更拒绝/缺音频及非空部分解压拒绝/完成复用/换根通过；标准库-I -S preview无PyArrow/ML导入，实际验证无Torch/音频栈导入。沙箱阻止临时目录访问，经批准仅本地沙箱外离线验证，无联网安装。全部题目和媒体为临时夹具，尚无远程生产清单、真实MCQ题数、音频decode或模型准确率，不冒称实测。

交付README/sync_files、tests/test_mmau_pro_mcq_prepare.py、validate_mmau_pro_mcq_prepare.py与audit_reports/mmau_pro_mcq_prepare_{validation,delivery}.json。用户本地按sync_files审阅并自行Git同步；远程RSLAM根git pull --ff-only、conda activate mellow_c8204d8，解压成功后运行python -B -u code/RSmol/prepare_mmau_pro_mcq_manifest.py prepare，再verify。完成需MCQ_MANIFEST_READY和MCQ_MANIFEST_VERIFIED；实际题数以远程prepare_report.statistics.selected_rows为准，回传报告和verify末行后再准备两模型生成/评分。此条前插，写入前重读RM并逐字节保留全部旧正文。

## 2026-12-20：交付Samsone356M激进版MeSH Stage2 schema456最终4264的MMAR/MMAU/ADQA隔离评测

用户指定激进版Stage2最终checkpoint，确认“AVQA”仍指ADQA eval3000，先只读计划后明确授权新增适配、交付评测实现和提交命令。新增code/RSmol/samsone356m_mesh_aggressive_stage2_eval与run_samsone356m_mesh_aggressive_stage2_eval_3090.sh，复制现有stage2_compare_eval生成/reader/scorer/journal/预检提交框架并注册一个模型三项任务，单模型summary不再要求baseline或计算差值。298份旧来源LF归一化SHA保护未变。仍本地Windows核心代码→用户GitHub→远程Linux权重音频/GPU；无子agent、联网安装、自动stage/commit/push或实际vc提交。

默认精确/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_aggressive_init_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261220_165625893521365/formal/checkpoints/model--step-4264.ckpt，schema456/MESH_AGGRESSIVE_STAGE2，使用samsone356m_mesh_l14_28x2_aggressive_init_stage2训练decoder/contract。核route/schema/stage/最终4264/cursor[2,0]/2epochs/实际rows重算geometry/recipe/完成scheduler/context8192/合同checksum，完整state键shape/FP32有限值/冻结checksum逐值参照/tied head别名/五组具名库存、加载后逐tensor重核。发布356M（SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8）仅构造/冻结参照，安装同结构后strict覆盖目标完整state；已学Projector/LM32/FinalNorm/六router weight-bias全继承，不clear/router reset或重新施加激进bias。base_initialization核发布identity，initialization记录Stage1来源identity，不读旧23086文件或训练manifest，不创建/恢复optimizer/moments/scheduler/RNG/游标，完整torch.load和哈希仍有I/O。

MeSH仍32物理/47逻辑，L1–13→共享L14–28两遍→L29–32→FinalNorm/head一次，960/FF2560/15:5GQA/34111绑定词表/六Linear960→5共28830参数。五槽每forward m0为Prelude前完整多模态embeddings，其余零，全部加性可写，pre/loop query-value保持。与旧Stage2评测器生成/独立参考/输入准入函数除私有模型属性名外源码一致，data.py文本一致，三项protocol字典相等。FP32/batch1/seed1234/eval-inference_mode/noAMP-noTF32、full-prefix greedy单beam/max100/EOS0/noKV，每token重算完整前缀+已生成token，记忆不跨forward/题，音频编码投影每题一次。原公开API音频SoundFile FP32每声道16k→mono/首30补480000/Whisper50/两SEP/native lowercase-ASCII/prune/精确 answer: /decode-strip不变。无CoT或强制选字母指令，gold不入生成，8192 context完整prompt+100预检，禁旧500限制/截断。

MMAR完整1000原metadata序空槽，MMAU test-mini完整1000原Parquet物理序/官方音频优先否则原编码bytes，ADQA data/ADQA/eval.jsonl完整3000原序/2–5原槽/重复空槽保持。两官方任务原始生成文本直接交原evaluation.py，完整1000分母不抽字母或改正文；仍核成功原134M FP32参考三artifact/PASS/官方1000及题选prompt/GT metadata/encoded音频/scorer，可指定已有成功356M reference-root。明确记录原参考HF cache与当前无cache执行不同，不称只差模型。ADQA既有adqa_choice_exact_text_or_explicit_label_v3本地Top1非官方，正文优先/唯一别名/标签正文一致/音乐Unicode保持，解析不读GT，非法空答计错、分母3000，不依赖两项参考。首题三步logits/argmax对独立五槽公式、有无观测器完整ID/text/prompt/prefix一致；每token核47层/六router/一次final norm/零cache。

all完整CPU模型只加载一次核三catalog与native prompt，释放后才三个独立vc。每项pdgpu-3090/1GPU/8CPU/32G/1node/原镜像/mellow_c8204d8/Transformers4.54.1。模型失败零vc；单data/reference失败隔离；vc失败继续其余，最终非零如实报告。支持all/mesh组三项、mmar/mmau/adqa各单项，checkpoint/dataset/output-dir覆盖只允许单benchmark，组可output-root/reference-root等共同覆盖。check-args标准库不读资产，preflight-only完整CPU零提交。CPU与节点绑定catalog/native_prompt/assets/checkpoint/source五SHA，不变更旧训练/评测或生产音频后端。

独立输出根outputs/RSmol/samsone356m_mesh_aggressive_stage2_eval_fp32_step4264_v1/mesh/formal_20261220_165625893521365/step-4264/<mmar/mmau/adqa>；log/submission在code/RSmol/log/samsone356m_mesh_aggressive_stage2_eval。run_config/input_catalog/raw_generations/progress/evaluation_report及官方预测日志或ADQA预测CSV/scoring保留，输出锁/逐题fsync-checksum/partial尾备份恢复/同身份只补缺，完成不重生成，跨模型/阶段/权重/source/data冲突拒绝；完整相对音频根路径+encodedSHA兼容挂载别名，不比basename或跨节点inode。纯CPU score复用ADQA v3；summarize只需本模型三PASS，核456/route/stage/run/step与完整1000-1000-3000 raw/首题验证/合法分数和三任务checkpoint-source相同，拒缺项/坏记录/旧454/混合identity。输出evaluation_summary.json/csv三项成绩，不输出baseline差值。

最终完整本地离线CPU 15/15、0skip，入口149.334秒，受测源码稳定/298旧来源保护/323同步路径存在且未忽略/Python3.10 AST-Bash-README检查全部PASS。实际schema456 producer小模型经FP32更新并填明确合成完成4264元数据，先原producer validator完整校验，再测strict全state和学习router继承/原冻结tie库存/不构造optimizer或读取Stage1、错合同及454/456互相拒绝/激进来源recipe不放宽。eager-SDPA多前缀独立五槽3步参考、真实WAV/native API EOS100/参数对象值不变/异常hook清理、完整BPE/>500 prompt与960:15:5 meta库存；单模型5000合成题真实reader/缓存原官方scorer/ADQA v3/完成结果复用、13行中断仅续2987/partial修复/五绑定拒绝，summary三项/旧schema/非法分数/混合checkpoint-source/缺项拒绝；禁ML标准库preview/CPU score-summary/真实Bash、一次CPU加载释放先于三mock vc及失败隔离通过。现有.hrm环境Torch2.15.0+cpu/Transformers4.54.1，沙箱受限经批准仅本地离线CPU验证；TorchAudio native扩展排除仅测试启动器，使用真实pure-Torch resample和SoundFile，无安装升级或生产后端替换。发布构造/小encoder-features/全题生成和生产metadata准入/vc为明确夹具；未加载远程生产checkpoint/全库真实音频或跑CUDA显存吞吐和真实准确率，不将夹具分数称实测。

交付README/sync_files、tests/test_samsone356m_mesh_aggressive_stage2_eval.py与validate_samsone356m_mesh_aggressive_stage2_eval.py、audit_reports/samsone356m_mesh_aggressive_stage2_eval_{validation,delivery}.json。用户本地按新sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_aggressive_stage2_eval_3090.sh all --check-args，再同入口all正式三项；失败按mmar/mmau/adqa重提，--preflight-only可只CPU。三项完成后bash code/RSmol/samsone356m_mesh_aggressive_stage2_eval/run.sh summarize。本条仅前插，保留写入前最新RM全部原字节。

## 2026-12-20：修复SD-Eval两个生成作业因GPU环境变量前置检查失败

用户提供两作业相同worker.bind_gpu RuntimeError，均在配置/模型加载和生成输出创建之前退出。旧实现错误地把CUDA_VISIBLE_DEVICES/GPU_DEVICE_ORDINAL存在且字符串只含一项作为GPU准入条件；报错本身不能证明CUDA实际不可用。仅修本隔离评测worker、相应测试/README/交付证据，既有100份训练、模型、音频准备与vendor来源原字节未变，不重新转换音频、不改两checkpoint、FP32/noKV/greedy/965预算或评分解析，不删除远程目录，无实际GPU/API/vc提交。

新bind_gpu在Torch导入前保留显式CUDA_VISIBLE_DEVICES，缺失或空时可采用GPU_DEVICE_ORDINAL；两者都没有则原样保留容器GPU隔离。不把NVIDIA_VISIBLE_DEVICES宿主序号或UUID误拷为容器CUDA ordinal，也不凭空猜宿主卡。随后validate_gpu在加载配置和模型前以torch.cuda.is_available和device_count()==1核实际可见性，设容器逻辑cuda:0，零卡/多卡携带三项环境变量、实际数量和Torch CUDA build诊断失败。GPU_SELECTION/GPU_BINDING写启动日志，通过信息进入model_audit.json。

最终完整本地CPU18/18通过、0skip，主体51.956秒/入口60.440秒、Python3.10 AST与git diff --check通过、生产源码测试期间稳定。新增无调度变量/仅NVIDIA宿主序号或UUID/显式CUDA UUID与列表/ordinal回退/导入Torch前仅标准库/实际单卡可见接受/零卡及多卡拒绝/worker先验证再进配置模型的回归覆盖，CUDA API为明确mock，不是生产GPU实测。原真实小native32/47数值、最终state恢复、965边界、全2578 worker夹具和续跑等继续通过。Windows Bash启动Win32 error5限制仍在，Shell本轮未改；既有SoundFile权限限制仍如前报。

更新README与audit_reports/samsone_speech_sdeval_generation_{validation,delivery}.json。用户本地按原118路径sync_files审阅同步；远程git pull --ff-only后从run_samsone_speech_sdeval_generation_3090.sh cot/token_gate或all重新提交，自动新CPU预检生成匹配新代码身份的配置。旧worker配置绑定旧源码不可直接复用；本次失败未创建生成目录，不需删输出或重做音频。此条在写入前重读最新RM，仅前插并逐字节保留旧正文。

## 2026-12-20：交付Samsone356M跳过项目Stage1、发布权重直接S2的五槽MeSH，使用Stage1 LR

用户确认计划后授权复制隔离原MeSH Stage2。新增code/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released与run_samsone356m_mesh_l14_28x2_stage2_from_released_3090.sh；289份原Stage1/Stage2/既有eval和共享来源原字节保护未变。仍Windows本地核心代码→用户GitHub→远程Linux权重音频和GPU；无子agent、安装联网、自动stage/commit/push或实际vc提交。

schema457/MESH_STAGE2_FROM_RELEASED，route samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1。唯一默认初始化models/Samsone/samsone_356m_model_bf16.ckpt，发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，加载前后核bytes/SHA，strict继承全部Whisper/pooler/Projector/SEP/LM32/FinalNorm/绑定embed-head后转FP32。随后新建原版六Linear960→5共28830参数，weight0、bias精确沿原版Stage1，不用激进初值；无项目Stage1 checkpoint/训练库/旧staging访问。新optimizer/schedule/RNG/游标step0；initialization直接记录发布identity，无旧Stage2 base_initialization或stage1_transfer语义。

32物理/47逻辑，L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head；五槽每forward m0原多模态嵌入其余零、全部加性可写，原query/value与完整反传保持，无KV/activation checkpoint/新gate-LoRA-Norm/辅助loss。data/recurrent/optimization/smoke/initialization/native_text/native_preprocessing七核心文件与原Stage2字节一致；完整trainer仅初始化绑定移除Stage1参照条件，更新数学不变。

同封存data/Mizar/s2_samsone_paths_filtered_v2全部直接答案/题选顺序/gold/seal/sample_key原录音；CPU只metadata/text、不重复全库音频stat/hash/decode/时长审计。原SoundFile逐声道16k→mono/首30右补480000→Whisper50、原生小写ASCII/prune/精确 answer: /两SEP/答案EOS0监督/PAD-mask分离保持。8192/max_tokens=None/禁截断、2epochs/seed1234/8×micro4×GA4=GBS128，randperm无重复补齐/丢尾；N272824历史例2132每轮/4264总步/214warmup/尾56实际GA2/2N曝光545648。

Stage1 LR共同起1e-6，峰Projector3e-5、LM32-FinalNorm5e-5、router1e-4，末为峰10%；按S2动态total重算ceil5%linear warmup+cosine跨两轮连续，不搬Stage1 23086/1155。五具名AdamW/.9-.999/eps1e-8/矩阵WD.01、Norm-bias-routerWD0，原rank-local micro token均值→实际micro和活跃rank均值、GA/DDP后clip1、FP32/dropout0/noAMP-TF32-Scaler，冻结Whisper/pooler eval、SEP和绑定embed-head。与原两阶段比较同时改变初始化和S2 LR，解释边界明确。

沿pdgpu3090/8GPU64CPU256G/1node/原镜像/mellow_c8204d8。独立output/log/index/tmpfs前缀samsone356m_mesh_direct_s2_；shared-first后台raw复制完整后optimizer边界全rank切换、32GiB余量/封存stat/owner-token及退出先回收线程保持。最长S2 actualmicro4/GA4两临时更新后精确还原模型/RNG，不消费正式步。完整checkpoint模型/学得router/五组Adam moments-nextLR/游标/各rank RNG与代码数据发布环境合同，每1000和warmup/轮边界/末步保存，三关键+最近2普通保留。full-resume仅本457同合同原outer最新未完成快照，拒451/454/456等其他路线，不reset学得router。

完整离线CPU19/19通过、0skip，主体231.703秒/入口238.275秒，受测生产源码稳定、289保护文件不变。真实小native32完整BF16序列化/strict加载、fresh routers/原Stage1同权重初始前向梯度一致、坏来源SHA/加载竞争/shape-dtype-finite-alias拒绝、S2真实封存与原录音/完整tokenizer/WAV/>500与8192、独立五槽与全梯度、960/2560/15:5 meta库存、4264全LR/两轮采样/新旧reader逐记录一致、真实双Gloo micro4/GA4/33行两轮空rank尾批、轮内与轮边界完整模型/Adam/RNG恢复、最长探针/staging-owner/Bash零提交与一次8卡接口均通过。最后仅修正验证器scope说明，执行摘要与交付摘要保留，生产和测试算法未变。现有Torch2.15.0+cpu/Transformers4.54.1，沙箱拒既有torchaudio后获准仅本地沙箱外离线验证；音频扩展适配仅测试启动器。发布生产构造/小encoder-features/vc为明确夹具，未读生产checkpoint/完整音频或运行CUDA-NCCL显存吞吐收敛，不冒称远程PASS。

用户本地按新sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_3090.sh --check-args，再同入口无参数正式一次八卡vc；--preflight-only仅CPU。默认已绑定发布权重/S2/Stage1 LR，首次不传resume。输出outputs/RSmol/<newroute>/formal_<timestamp>/formal，历史N最终checkpoints/model--step-4264.ckpt；完成需training_report PASS/TRAINING_PASS及精确两轮覆盖/最终重载。交付README/PLAN/sync/parent_sources、三份新测试与audit_reports/samsone356m_mesh_direct_s2_{validation,delivery}.json。旧Stage2评测锁454/455和Stage1来源，新457需另行隔离适配。此条仅前插，保留写入前最新RM全部原字节。


## 2026-12-20：交付两个Speech Stage2最终3879的SD-Eval emotion独立生成

用户已完成test-emo音频AUDIO_READY/AUDIO_VERIFIED，明确授权按照既定计划实现生成并交付提交命令。新增code/RSmol/samsone_speech_sdeval_generation和run_samsone_speech_sdeval_generation_3090.sh。本地Windows代码经GitHub同步到远程Linux，权重/数据/实际执行在远程；不调用远程API、不实现judge、不自动Git暂存commitpush或真实vc提交，无子agent。100份既有训练、vendor前端、音频审计/准备及共享代码原字节保护未变。

固定cot schema203：samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_20261217_221829678912941/formal/checkpoints/model--step-3879.ckpt；token_gate schema204：samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_20261218_003639208904676/formal/checkpoints/model--step-3879.ckpt，二者均在/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol下。发布356M仅构造及冻结参照，严格恢复最终完整模型，核route/schema/3879/[3,0]/3epochs/165395行geometry/原recipe/合同自摘要/完成scheduler元数据/全state shape-FP32-finite/冻结逐值与摘要/具名main-audio_last2-gate库存/绑定head与加载后逐值相等。循环在最终加载前安装，继承已学门控，不重置，不回读Stage1或训练AURAL，不构造恢复optimizer/scheduler/RNG/训练游标；完整torch.load解析及整文件SHA的I/O仍存在。

共用data/SDeval/prepared/test_emo_audio_v1，seal aad84d2552a5508206b95d002426c90037406a513ae16e6d7db98ef851c72a3e，metadata SHA feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac，RAV80/JL384/MEAD825全部1289原序ID。沿用原verify检查SoundFile/封存provenance/encoded及decoded SHA，不再读Parquet/TAR或FFmpeg转换。根相对路径及内容SHA适配/hpc_stor03与/mnt/cloudstorfs别名，不比跨节点inode。metadata独立官方来源未核实、镜像等价NOT_PROVEN继续披露。

两个模型统一FP32/eval/inference_mode/batch1/seed1234/noAMP/noTF32/noKV，逐token完整前缀greedy。精确think and respond. answer: 末尾一空格，7个pruned prompt tokens；SEP/audio50/SEP/prompt7共59位置，1024完整序列上限给965个新tokens含CoT/标签/回复/EOS0，仅首次EOS0或预算终止。音频沿用SoundFile FP32→每声道16k sinc→mono→右补480000/Whisper50，过30秒拒绝，编码投影每题各一次。模型只收音频路径与内部固定prompt，不收transcript/info/refs。逐完整前向核32/47物理调用轨迹、0/2门控融合和1次FinalNorm/无cache/有限FP32 logits；首题同作业内三步独立公式参考、观察器有无完整ID/text一致、模型state不变，复用音频prefix。跨模型核waveform/features/prompt指纹，不要求各自已学audio/projector嵌入相等。

输出run_config/model_audit/raw_generations/progress/predictions_for_judge/generation_report。预测为官方llm_eval.py要求的utt_id→reply字典；唯一闭合非空answer内部strip，缺失/重复/未闭合/空answer为空并保留分母，完整think格式/EOS/耗尽预算分开记，合法answer即使预算耗尽仍保留，不补写、不重生成。逐题append/fsync/checksum/进程锁，同身份只补连续缺失后缀，partial尾备份恢复，完整坏行或模型数据代码环境协议变化拒混写，已完成零新增生成。不同模型按各自formal源run独立目录，默认输出根samsone_speech_sdeval_generation_fp32_step3879_v1；GENERATION_PASS仅完整执行/覆盖，不代表质量或分数。

入口cot/token_gate各一作业，all为两作业；pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。check-args标准库无资产；CPU预检独立子进程退出释放模型后再vc，单目标失败隔离且整体非零；preflight-only零提交。GPU节点导入Torch前绑定唯一调度卡，复核CPU封存配置、权重、数据、资产、环境和源码。运行中不更新checkout。noKV/最大965的生产显存速度尚未实测，不自动缩budget/精度/跳题。

最终15/15本地离线CPU测试通过、0skip，入口62.981秒，Torch2.15.0+cpu/Transformers4.54.1，Python3.10 AST通过，源代码测试期间稳定。真实小native32/token-gate47 eager/SDPA多prefix独立逐遍公式和argmax，真实四块小Whisper库存及actual producer载荷在FP32张量更新后恢复，已学gate不重置/冻结tie库存/错误合同与state拒绝；完整原BPE7tokens/59+965边界；965步tensor-logit夹具、EOS及hook清理；原生combiner首题控制、全2578两模型worker夹具、完成后零生成复用、1289 journal断尾/损坏拒绝、CPU配置封存及两CPU结束先于mock vc/失败隔离通过。3879完成元数据、发布构造、音频IO/features和全题生成/vc均为明确夹具，不是生产实测。

既有SoundFile文件读取即使申请读取权限后仍由Windows拒绝，故本轮未验证真实SoundFile/TorchAudio音频执行；原前端不改、不安装依赖。Git Bash启动报could not create signal pipe/Win32 error5，Bash本地检查被环境阻断，不能称Bash PASS，README和交付命令已列远程bash -n两入口。未读远程生产checkpoint/完整真实SD-Eval音频，也未运行CUDA显存吞吐或judge评分。交付README、118路径sync_files、测试入口及audit_reports/samsone_speech_sdeval_generation_{validation,delivery}.json；用户本地按清单审阅后commitpush，远程pull及check-args后cot和token_gate各提交一次，或all一次代替两条。仅前插，保留写入前最新RM全部原字节。

## 2026-12-20：交付Samsone356M Stage1原版MeSH451与原生baseline452最终23086三项隔离评测

用户指定两份Stage1最终checkpoint做MMAU/MMAR/ADQA，询问同架构是否只换路径即可。只读核实现有Stage2评测器锁454/455、4264、S2 recipe与base_initialization，说明需小范围加载适配后，用户明确授权交付评测实现和提交命令。新增code/RSmol/samsone356m_stage1_compare_eval与run_samsone356m_stage1_compare_eval_3090.sh，复制隔离现有stage2_compare_eval框架，270份原来源文件LF归一化SHA保护未变。本地Windows核心代码→用户GitHub→远程Linux权重音频/GPU；无子agent、依赖安装联网、自动stage/commit/push或真实vc提交。

精确默认MeSH：/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt，schema451/MESH；baseline：/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/formal_20261218_125241320883722/formal/checkpoints/model--step-23086.ckpt，schema452/NONLOOP。严格route/schema/stage/最终23086/cursor[2,0]/2epochs、各自完整Stage1 recipe/1477384行geometry/context8192/完成scheduler元数据/合同checksum。Stage1 initialization直接对发布356M bytes/SHA（8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8），不套用Stage2字段含义。发布仅构造及冻结参照，strict覆盖完整目标state并逐值重核；已学Projector/LM32/FinalNorm/六router weight-bias继承，不reset。全键shape/FP32有限值/冻结checksum和逐值参照/绑定head别名/五四组具名库存保持。不调用训练build、不创建/安装optimizer/moments/scheduler/RNG/游标、不读取Stage1训练manifest/staging或S2数据；torch.load/哈希仍有完整文件I/O。审计名s1_restore、私有模型标识stage1_eval，报告无Stage2误标。

MeSH用Stage1自身decoder，32×960/FF2560/15:5GQA/34111绑定词表，L1–13→共享L14–28两遍→L29–32→FinalNorm/head一次，32物理/47逻辑、五槽每完整前向重建、六路由器query/value与加性读写不变。Baseline原生32单遍。完整前缀生成/参考/输入准入函数除私有模型属性命名外与Stage2评测器源码完全一致，data.py保持文本一致，三项protocol字典逐项相等。FP32/batch1/seed1234/eval/inference_mode/noAMP/noTF32、无KV cache、greedy单beam/max100/EOS0；音频编码投影每题一次，MeSH记忆不跨前向/题。原生公开API仍执行SoundFile每声道16k→mono/首30右补480000/Whisper50/两SEP/projector/native lowercase-ASCII/完整题选顺序/精确 answer: /pruned映射decode-strip；无CoT或只答字母指令，gold不入生成，不因Stage1 full-CoT目标改变budget。context8192完整prompt+100核验，无500上限或截断。

完整MMAU test-mini1000原Parquet物理序，MMAR1000原metadata序保留空槽，ADQA eval3000原JSONL序保留2–5原槽/重复/空槽。MMAU优先官方音频文件否则原Parquet编码bytes。两官方任务原始生成文本交原evaluation.py，完整1000分母，不预抽字母或改正文；既有成功原134M FP32参考核三artifact/官方PASS/完整输入metadata/scorer/题选prompt/encoded音频，可显式成功356M reference-root。报告明确参考HF cache与当前no-cache执行差异，不称只差模型。ADQA既有adqa_choice_exact_text_or_explicit_label_v3本地Top1非官方，正文优先/唯一别名/标签与正文一致/音乐Unicode语义保持，解析不读GT，非法空答计错，完整3000分母，不依赖两项参考。此为原始生成评测，未改成受限字母诊断。

每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1，两个模型各三项共六作业。all按model而非相同23086分组，CPU顺序加载两模型各一次，三catalog复用并核两模型prompt SHA，最多一个CPU模型存活；释放所有模型后才vc。模型失败阻其三项，dataset/reference失败隔离，vc失败继续其他且总体非零，两模型都失败零提交。check-args标准库/不读资产，preflight-only零vc，支持all、mesh、baseline、mmau/mmar/adqa及model-task单项；组禁止含混checkpoint/dataset/output-dir覆盖。CPU与节点绑定catalog/native_prompt/assets/checkpoint/source五类SHA。首题三步logits/argmax对独立五槽/原生无缓存参考，有无观察器完整IDs/text/prompt/prefix相同；每token核47/32层、六router、一次final norm及零缓存。

新输出根outputs/RSmol/samsone356m_stage1_compare_eval_fp32_step23086_v1/<mesh或baseline>/<各自formal源run>/step-23086/<mmar/mmau/adqa>，log/submission在code/RSmol/log/samsone356m_stage1_compare_eval，不复用Stage2目录。run_config/input_catalog/raw_generations/progress/evaluation_report、官方预测/日志或ADQA预测/CSV/scoring保留；锁/逐题fsync-checksum/partial尾备份恢复/同身份只补缺/完成不重生成，跨模型/阶段/权重/源/数据拒混写。完整根相对音频路径加encodedSHA兼容挂载别名，不比basename或跨节点inode。纯CPU score复用ADQA v3；summarize需六PASS、451/452合同及完整1000/1000/3000 raw/首题验证/合法分数，核同模型三任务checkpoint及跨模型输入prompt/scorer/source一致，拒Stage2审计记录，输出comparison_summary.json/csv和MeSH减baseline百分点。

最终离线CPU 15/15、0skip，入口251.946秒，受测源码稳定，270旧来源保持，293同步文件存在且未忽略，Python3.10 AST/Bash/README检查PASS。真实小native32/MeSH47经FP32更新后的实际451/452 producer载荷＋明确合成23086完成元数据，先通过原Stage1 checkpoint validator，再测strict全值恢复/学得router不重置/冻结tie库存/错阶段与recipe-init拒绝，Stage1与Stage2契约互相拒绝；不构造来源optimizer或读训练数据。eager/SDPA多前缀三增量独立公式、真实WAV/原生API EOS100/参数对象值不变/异常hook清理、完整BPE/>500 prompt与960:15:5 meta。两个模型合计10000合成题真实reader/缓存原官方scorer/ADQA v3/journal完整复用及summary，13行中断仅续2987、身份绑定/跨模型拒绝、错Stage2审计拒summary，禁ML标准库preview/CPU score与summary/真实Bash、两CPU模型释放先于六mock vc及失败隔离通过。现有.hrm离线环境使用Torch2.15.0+cpu/Transformers4.54.1，沙箱受限后获批仅本地CPU；TorchAudio native扩展排除只在测试启动器，无安装升级或生产后端替换。发布构造、小encoder/features、全题生成/生产metadata准入、vc为明确夹具；未读取生产checkpoint、全库真实音频或运行CUDA显存吞吐/准确率，不能把夹具分数称实测。

交付README/sync_files、tests/test_samsone356m_stage1_compare_eval.py、validate_samsone356m_stage1_compare_eval.py及audit_reports/samsone356m_stage1_compare_eval_{validation,delivery}.json。用户本地按新sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_stage1_compare_eval_3090.sh all --check-args，再同入口all正式六项；或mesh/baseline分别三项，失败单项按mesh-mmau等重提；--preflight-only可只CPU。六项完成后bash code/RSmol/samsone356m_stage1_compare_eval/run.sh summarize，默认已绑定两份Stage1最终23086。仅前插，保留写入前最新RM全部原字节。

## 2026-12-20：交付Samsone356M激进初始化来源MeSH Stage2，从453最终23086继承并与原S2配方对齐

用户指定激进版Stage1最终 /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_aggressive_init_5slot_fp32_2epochs_gbs128_v1/formal_20261218_165837472741418/formal/checkpoints/model--step-23086.ckpt，要求同原版MeSH Stage2、封存S2两轮。只读计划后明确授权复制隔离实施；其间用户要求继续完成。新增code/RSmol/samsone356m_mesh_l14_28x2_aggressive_init_stage2与run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh。313份既有原Stage2/激进Stage1/基线/评测及共享来源文件原字节保护未变。本地Windows核心代码→用户GitHub→远程Linux权重、数据和执行；无子agent、安装联网、自动Git暂存commitpush或真实GPU提交。

新route samsone356m_mesh_l14_28x2_aggressive_init_stage2_5slot_fp32_2epochs_gbs128_v1/schema456/stage=MESH_AGGRESSIVE_STAGE2。来源校验专门接受aggressive schema453/对应route/MESH/最终23086/cursor[2,0]/2epochs、原aggressive recipe/1477384行geometry/context8192、发布初始化SHA/完成scheduler元数据及合同checksum，拒原版451及伪造来源recipe。完整模型state键shape/FP32有限值、冻结checksum/逐值冻结参照、绑定head别名、五组具名库存全部核验。发布356M（SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8）仅构造与冻结参照，strict覆盖全部来源state后逐tensor复核；Projector/LM32/FinalNorm/六router weight和bias均继承学习值，不清零router或重新施加初始bias。不安装来源optimizer/moments/scheduler/RNG/游标，不打开Stage1训练数据或旧staging；新S2 step0/AdamW/seed。

recurrent/initialization/optimization/smoke/native_text/native_preprocessing/data/model/train九文件与原版Stage2逐字节一致；仅contract、来源适配、checkpoint标识、日志和运行/私有目录隔离。原生32×960/FF2560/15:5GQA/34111绑定词表，32物理/47逻辑，L1–13→共享L14–28两遍→L29–32→FinalNorm/head一次。五槽每forward m0为Prelude前完整多模态嵌入、其余零、全部加性可写，pre/loop query/value保持。六Linear960→5共28830参数已学值继承。完整反传、不detach/除2，不增adapter/LoRA/norm/中间loss；原RoPE/禁KV/禁activation checkpoint保持。contract中历史激进bias只用于构造临时值，正式训练前被来源完整state覆盖。

同data/Mizar/s2_samsone_paths_filtered_v2，完整封存S2直接答案/原题选顺序/gold/seal/selection/TSV/audio_path_map/audio_audit原样，sample_key映射原录音，AVQA旧chunk仅溯源，不重筛/去重/补回或重新准备manifest。CPU check_audio=False只metadata/text，不做全库音频stat/open/hash/decode或时长审计；节点按封存stat原字节staging并正式按需SoundFile FP32→每声道16k→mono/首30右补480000→Whisper50。native lowercase/ASCII/prune/精确 answer: /SEP-audio50-SEP-prompt-完整direct答案-EOS0，PAD/EOS mask分开，动态右padding、8192 context/max_tokens=None，无500上限或截断；坏音频集体失败不跳样本。

固定2epochs/8GPU×micro4×GA4=GBS128/seed1234，每轮randperm(seed+epoch)，无放回/补齐/丢尾/跨轮拼尾。按实际N动态ceil(N/128)每轮、两倍total、ceil5%warmup；历史N272824时2132/4264/214warmup/尾56每rank7=micro4+3实际GA2/545648曝光。loss仍各rank-local micro有效目标token均值，再平均实际micro与活跃rank；空rank零loss同步不计曝光，最终出口CE一次无辅助项。Projector1e-6→1e-5→1e-6，LM32/FinalNorm1e-6→2e-5→2e-6，routers1e-6→4e-5→4e-6；连续两轮linear warmup+cosine不重启，五组AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01、Norm/bias/routerWD0，GA/DDP后clip1。全FP32/noAMP/noTF32/noScaler/dropout0；冻结Whisper/pooler eval、SEP及绑定embed/head。

保持原pdgpu-3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。新私有/dev/shm/samsone356m_mesh_aggressive_stage2_<token>两轮共一份raw、32GiB余量/前后stat/目标size/完整后optimizer边界全rank切换/owner-token清理，退出先回收线程。最长S2样本actualmicro4/GA4两临时更新覆盖Adam moments后精确恢复模型/RNG，丢临时optimizer不消费正式步，OOM不自动改batch/精度或截断。默认outputs/RSmol/<newroute>/formal_<timestamp>/formal，独立log/samsone356m_mesh_l14_28x2_aggressive_init_stage2和index_cache；旧训练/评测目录不改。

完整checkpoint含全模型/已学router/五组具名Adam moments和nextLR/epoch-update游标/每rank Python-NumPy-CPU-CUDA RNG/来源发布数据代码环境合同。每1000及warmup/轮边界/末步保存，保留三关键点和最近2普通；历史N时214/1000/2000/2132/3000/4000/4264。full-resume仅本schema456/route/stage、原outer、同合同最新未完成快照，拒451/453/454/455及错stage/库存/moment/LR；CPU和节点复核bytes-SHA、metrics备份回退，完整恢复不重置router。每update CE/实际GBS/五LR/clip前后norm/六router有效token概率熵/读取模式，完成需两轮精确覆盖/2N曝光/冻结保持/最终完整快照重读一致及training_report PASS/TRAINING_PASS。

最终完整本地离线CPU/Gloo 20/20通过、0skip，入口248.378秒，受测源码稳定、313旧文件原字节未变、569同步路径存在且未忽略，Python3.10 AST/Bash/README通过。真实小native32/34111训练后aggressive453 producer载荷＋明确合成23086完成元数据，验证全值和前向继承/所有router学习值不reset/新optimizer空/来源RNG不恢复、真实原451来源拒绝及aggressive recipe-bias/LR/冻结tie库存拒绝。与原Stage2同学习权重下前向/梯度/一步Adam逐值一致、九核心文件字节一致、两轮采样及全部4264更新LR-WD逐步一致；真实S2封存/原录音映射/direct答案>500与8192拒绝/完整tokenizer/真实WAV/独立五槽公式梯度和micro均值参考、生产960/2560/15:5 meta库存。双进程真实Gloo不等目标长度/空rank均值，33行S2两轮micro4/GA4含空rank尾批，轮内和轮边界恢复时模型/五组Adam/RNG精确一致、续训FP32容差一致；最长探针还原、raw staging-owner、Bash CPU失败零提交/只一次八卡提交和失败清理。

首轮Torch2.9离线环境18/20通过，两个Gloo在初始化设备时失败、未进入训练；设备探测确认该构建无可用回环设备，切回原Stage2已用的既有.hrm环境Torch2.15.0+cpu/Transformers4.54.1并显式127.0.0.1原生Gloo后最终20全通过。此适配仅测试启动器，生产Linux NCCL未改。现有依赖受沙箱限制后经批准仅本地沙箱外离线验证，无环境安装升级或生产音频后端替换。发布构造/小encoder-features/合成完成元数据/conda-vc为明确夹具，未读远程生产checkpoint/全库真实音频或跑CUDA-NCCL显存吞吐收敛，不冒称生产训练PASS。

交付README/sync_files、tests/test_samsone356m_mesh_aggressive_stage2.py、samsone356m_mesh_aggressive_stage2_cpu_worker.py、validate_samsone356m_mesh_aggressive_stage2.py及audit_reports/samsone356m_mesh_aggressive_stage2_{validation,delivery}.json。用户本地按新sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_stage2_3090.sh --check-args，再同入口不带check正式一次八卡vc。--preflight-only仅CPU；首次不传resume，来源453最终23086和S2已默认。中断只传新路线原outer/formal/checkpoints/model--step-STEP.ckpt。本条仅前插，保留写入前最新RM全部原字节。

## 2026-12-20：核对Mizar非循环Base/MeSH官方生成与受限字母诊断，分数反转集中MMAR二选题

用户质疑MeSH相对Baseline诊断略高、过去官方却较低，提供C:/Xlance/assets/InnerAnalysis/MizarAnaysis/base及mesh。只读四组step17313官方raw_generations/predictions/run_config/evaluation_report/scorer日志，连接同目录mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1/base和mesh逐题记录。新增analysis_reports/mizar_ced_score_gap，原推理/训练/评分与上份内部报告不修改，不新训练推理。

首先明确上份原生两遍/五槽报告的45.1%是普通循环Recursive，不是非循环Base46.9%；与MeSH47.2%的比较对象不同。真正Base vsMeSH受限诊断MMAU54.4/54.1%、MMAR39.4/40.3%、全部46.9/47.2%；官方生成MMAU51.9/51.2%、MMAR40.3/38.4%、全部46.1/44.8%。模型差的按题配对bootstrap5000/seed1234：诊断MeSH−Base+.30pp[-2.05,2.75]，官方−1.30pp[-3.60,1.15]，均跨0，且独立训练checkpoint，不能宣称已超越或架构显著落后。

四组原report PASS各1000生成/0跳过，checkpoint/runtime SHA与诊断一致；原题目记录/选项/GT/prompt逐题一致，两个官方scorer本地源码SHA与run_config相同。AST抽取原string_match函数本地复评精确复现Base519/403和MeSH512/384。所有4000题的实际首生成token ID都等于对应诊断的完整词表argmax ID，故能直接定位受限argmax与原生选择区别，不用猜设备数值变化；旧官方4090/诊断3090仍披露，旧生成无waveform/prefix SHA，不能声称原输入向量逐值同一。全部有效首字母均与受限选择ID一致；有1题Base首d为音名正文非d)标签但两口径都错，不影响准确率桥接。

主要格式现象：MeSH82题首token不在有效选项字母中（80二选、2三选，皆d），Base44题；其中原受限诊断正确的MeSH53/Base15题，使实际开头标签正确数944→891与938→923。非法标签仍可能配正确正文，官方不直接判标签，所以不能把53直接叫官方损失。MMAR171二选题受限Base84/MeSH83，实际标签69/39，官方96/76，差20；整MMAR差19，其他题型合计MeSH反多1。具体如nAQGyJjR8X8：GTNo，Base受限Yes却生成d)no官方对，MeSH受限No却生成d)yes官方错。MMAU两选MeSH24/27、Base3/27，而大部分四选Base535/948、MeSH509/948，需保留题型混合解释，不称所有题型MeSH优。

官方string_match是lowercase后regex词集合，要求包含所有GT词且不含错误选项独有词；不解析标签、不保词序/重复。正确a)中的a可能命中错误选项冠词a，去掉前缀Base922→952（+30）、MeSH896→922（+26），反而Base多受影响4题，并非MeSH落后主因。固定桥接：Base938→923→941→952→922，MeSH944→891→907→922→896；依次为受限槽GT/实际生成标签GT/标签对应标准正文官方/实际去标签正文官方/原完整官方。步差Base−15,+18,+11,−30；MeSH−53,+16,+15,−26。初始MeSH多6题，经首标签关变少32题，后续正文和评分合计回补6题，终少26。B/C是固定顺序评分反事实，非唯一机制因果贡献。

直接诊断→官方双向统计：Base938−55+39=922；MeSH944−71+23=896。MeSH71个由对变错互斥原因13非法首token且最终正文错、32正确标签但正文变化/额外解释、26前缀污染；Base对应7/18/30。反向得分包含重复选项/同词不同序或正文与标签不一致，不能只报告扣分。五道GT未唯一映射MMAR在两模型官方也全错，不是反转来源。HTML含全体/MMAU/MMAR对照桥接/配对CI、二选拆分、四个真实样本和限定结论；支持文件analysis.json、summary/decomposition/paired_differences/breakdown CSV、4000条joined_questions.jsonl与复现脚本。36份输入文件SHA保持；独立桥接恒等式/前缀污染/有效首token等价核对通过，Edge离线无脚本错误/网络请求/文本越界、390px无整页溢出。

交付analysis_reports/mizar_ced_score_gap/mizar-official-vs-choice-score.html。建议分别报告受限字母诊断与原始生成官方score，另列合法标签率/正文一致性/二选四选分组；若做规范化输出或受限解码需新协议独立报告，不覆盖官方结果。本轮不自动Git提交、不访问远程或改旧eval，RM仅前插保存写入前最新内容。

## 2026-12-20：交付Samsone356M Stage2 MeSH454与原生baseline455最终4264的MMAR/MMAU/ADQA隔离评测

用户明确确认第三项是ADQA eval3000（非AVQA），在只读计划后授权两个checkpoint适配和交付提交命令。新增code/RSmol/samsone356m_stage2_compare_eval与run_samsone356m_stage2_compare_eval_3090.sh，复制既有twopass_option_orthograd_eval三项reader/scorer/journal/submit框架，参考旧s2_eval双模型加载，并复用两条Stage2自身模型定义。222份既有来源文件LF归一化SHA保护未变。本地Windows核心代码→用户GitHub→远程Linux权重/数据/GPU；无子agent、联网安装、自动stage/commit/push或真实vc提交。

精确默认MeSH：/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/formal_20261218_235533710792184/formal/checkpoints/model--step-4264.ckpt，schema454/MESH_STAGE2；baseline：/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1/formal_20261219_185111308657375/formal/checkpoints/model--step-4264.ckpt，schema455/NONLOOP_STAGE2。按model分组，不能因step相同混用。发布356M仅构造及冻结参照（SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8），安装同MeSH后strict覆盖目标Stage2完整state，Projector/LM32/FinalNorm和六router weight/bias全继承，不重置。校验route/schema/stage/final4264/cursor[2,0]/2epochs/FP32/actual-rows geometry/完成scheduler/recipe/context8192/合同checksum、全state键shape有限值/冻结逐值及checksum/embedding-head别名/五或四组具名库存。base_initialization对发布参照，initialization记录各自Stage1身份；不打开旧23086或训练manifest，不构造/安装optimizer、moments、训练scheduler/RNG/游标。

MeSH直接训练MeshDecoder，32物理/47逻辑，L1–13→共享L14–28两遍→L29–32→FinalNorm/head一次，五槽每个完整前向重建，m0为Prelude前原多模态嵌入、其余零，全部加性可写，pre与loop query/value定义保持。Baseline原生32单遍，无额外参数。训练MeSH明确拒KV，因此两个模型统一显式full-prefix无cache贪心；保留原生公开API的SoundFile/逐声道16k/mono/首30补480000/Whisper50/SEP/projector、prompt与pruned映射decode/strip，仅替换LM生成入口。音频每题编码投影一次，每token重算完整原前缀及已生成token，记忆不跨前向/题保留。FP32/batch1/seed1234/eval/inference_mode/noAMP/noTF32，greedy单beam/max100/EOS0，8192 context完整prompt+100预检，禁止截断或旧500限制。

三项沿原数据：MMAR1000原metadata序/空槽，MMAU test-mini1000原Parquet物理序/官方文件优先否则原编码bytes，ADQA data/ADQA/eval.jsonl3000原JSONL序/2–5原槽及重复空槽。原native lowercase/ASCII/固定题选顺序/精确 answer: ，无CoT或只答字母指令，GT不入生成。MMAR/MMAU原始生成文本直接交原官方evaluation.py，完整1000分母；对既有成功原134M FP32参考核三artifact/PASS/完整覆盖/metadata/scorer/题选prompt/encoded音频内容，可显式成功356M reference-root。报告准确记录use_cache=False和与旧缓存执行不同，不声称只差模型。ADQA沿adqa_choice_exact_text_or_explicit_label_v3本地Top1非官方，全文优先/唯一别名/标签正文一致/音乐Unicode/重复空槽保持，解析不读GT，空答非法计错保留3000，不依赖两项参考。

每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。all依次CPU加载两个模型，每个一次，三catalog共用并核两模型native prompt SHA；释放所有CPU模型后才六独立vc。某模型失败阻其三项，数据/参考失败阻对应任务，vc失败继续其余并报告总体非零；两模型均失败零提交。check-args标准库不读资产；preflight-only零vc；支持all、mesh、baseline、mmar/mmau/adqa和model-task单项，组任务禁止含混checkpoint/dataset/output-dir覆盖。提交与节点绑定catalog/native_prompt/assets/checkpoint/source五类SHA。每项首题三步logits/argmax对原生无cache或独立五槽list公式，并核有无观察器完整ID/text/prompt/prefix一致；每token核32/47层、MeSH六router、一次final norm及无cache。

独立输出根outputs/RSmol/samsone356m_stage2_compare_eval_fp32_step4264_v1/<mesh或baseline>/<各自formal源run>/step-4264/<mmar/mmau/adqa>；log/submission在code/RSmol/log/samsone356m_stage2_compare_eval。保存run_config/input_catalog/raw_generations/progress/evaluation_report及官方或ADQA预测计分。逐题fsync/checksum、锁、partial尾备份/同身份只补缺、完成不重生成，跨模型/权重/源码/数据拒混写；相对完整音频路径加encoded SHA兼容挂载别名，不用basename/inode。score为已有ADQA纯CPU v3重评分。summarize在六项PASS/正确模型合同/完整raw记录/1000-1000-3000分母与首题验证后，核跨模型输入prompt/scorer/source以及同模型三项checkpoint身份，输出comparison_summary.json/csv和MeSH减baseline百分点，拒缺项/非法分数/冲突。

最终完整离线CPU 13/13、0skip，入口249.198秒，受测源码稳定、全部交付门槛PASS、222来源未变、243同步文件存在且未忽略，Python3.10 AST/Bash/README命令通过。真实小native32/MeSH47经过FP32更新的state，明确合成final4264元数据与发布构造夹具，验证模型-only全值继承/五四组库存/错误合同与冻结tie拒绝；eager和SDPA多前缀三增量独立五槽/原生参考，真实WAV与纯Torch重采样/原生公开API EOS100、参数对象数值不变/异常hook清理；完整BPE、>500 prompt与960/2560/15:5 meta库存；两模型合计10000合成题真实reader/缓存原官方脚本/ADQA v3/journal/完整复用与汇总，13行中断后仅续2987、身份冲突拒绝；两CPU模型/三catalog释放先于六mock vc及失败隔离，禁ML标准库preview/CPU重评分和汇总通过。生产checkpoint、全库真实音频、CUDA显存吞吐与准确率仍未实测。

初轮提交释放断言因测试Mock保留对象引用而失败，改用不保留调用对象的夹具；之后13测试均通过但汇总Git检查暴露Windows patch.dict恢复空变量删除GIT_CONFIG_VALUE_0，已仅对子进程传环境，不改主进程，最终完整复验全部通过。验收脚本固定Git cwd并记录退出码。本机现有依赖/ABI读取问题经批准只在沙箱外离线CPU验证，TorchAudio原生扩展排除仅测试启动器，真实纯Torch resample与SoundFile使用；无环境安装升级或生产音频后端替换。原encoder/features、全题模型输出、生产metadata资产准入和vc为明确夹具，不将夹具分数称真实结果。

交付README/sync_files、tests/test_samsone356m_stage2_compare_eval.py与validate_samsone356m_stage2_compare_eval.py、audit_reports/samsone356m_stage2_compare_eval_{validation,delivery}.json。用户本地审阅git add --pathspec-from-file=code/RSmol/samsone356m_stage2_compare_eval/sync_files.txt后commit/push，远程RSLAM根git pull --ff-only；bash code/RSmol/run_samsone356m_stage2_compare_eval_3090.sh all --check-args，再同入口all正式六项；或mesh/baseline分别三项，失败按mesh-mmar等单项重提。完成后bash code/RSmol/samsone356m_stage2_compare_eval/run.sh summarize。此条仅前插，保留写入前最新RM全部原字节。

## 2026-12-20：交付 SPRI SFT 最终4264循环／非循环 MMAU、MMAR、ADQA 隔离评测

用户先要求只读调研两份SFT最后checkpoint的三项eval并确认沿用原评测设置，后明确授权适配实现与提交命令。本轮新增 code/RSmol/samsone_spri_sft_eval 和 run_samsone_spri_sft_eval_3090.sh，复制原samsone_spri_stage1_eval reader/scorer/journal/submit框架，隔离复制已训练SFT MoE数学前向和循环decoder（仅import命名空间变更），不改原训练/旧eval/vendor/scorer。246份现有来源文件LF归一化SHA保护未变。本地Windows核心代码→用户GitHub→远程Linux权重/音频/GPU，无子agent、联网下载安装、自动stage/commit/push或实际vc提交。

精确注册loop：/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1/formal_20261219_183722031694933/formal/checkpoints/model--step-4264.ckpt，schema471/LOOP_SFT；nonloop：/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_nonloop_s2_direct_fp32_2epochs_gbs128_ce_v1/formal_20261218_235553669599662/formal/checkpoints/model--step-4264.ckpt，schema472/NONLOOP_SFT。按model+checkpoint分组，不能按相同4264合并。严格校验各自route/原SFT recipe/final4264/cursor[2,0]/2epochs/FP32/完整geometry和scheduler/合同checksum/全state键shape有限值/冻结checksum和绑定embed-head/五或七组具名库存，加载后逐值重核。原发布134M仅构造及冻结参照，SHA对released_initialization，不误用指向23086父本的initialization字段。完整继承已学projector/LM/shared/routed/router和循环第二遍norm/gates/step emb，gate_override=None；无SVD或重新初始化，无optimizer/moments/RNG恢复，无训练loss，不需旧11543/23086文件、训练S1/S2 manifest或init cache。

循环仍30物理/50逻辑轨迹0..4+(5..24)*2+25..29、40MoE调用、独立50槽完整KV；非循环原生30/20MoE/30KV。query-only MoE mask与完整历史attention分开，核20/40路由轨迹、循环真实50 last_trace、每槽等长/FP32/K-V独立存储及cache_position。每forward/每题/异常清统计hook，不跨题复用cache。每模型每benchmark首题prefill+两增量对同已训练权重无cache全重算，rtol=atol=1e-4且argmax相同；有无观测器完整生成IDs/text/prompt/prefix相同，记录实际误差。原native公开generate观察器复制隔离，循环核真实logical trace而非只看物理层hook，数学/API生成语义不改。

沿原完整MMAU test-mini1000/Parquet物理序、MMAR1000/原metadata序空槽、ADQA eval3000/原JSONL序，各模型5000共10000。题目选项原序编号，native小写ASCII清洗/34111映射/两learned SEP/Whisper50/精确 answer: ；不加CoT或只答字母提示，GT不传generate，不截题/套500上限。FP32/batch1/seed1234/eval/inference_mode/noAMP-noTF32/dropout0，SoundFile每声道16k→mono/首30右补480000、按需音频读取，无训练式全库staging。原HF greedy/单beam/native cache/max100/EOS0，原始文字评分与EOS/上限/空答统计。MMAU/MMAR仍原官方脚本，参考原成功outputs/RSmol/samsone134m_eval_fp32_v1/float32的三artifact及完整1000官方PASS，逐题prompt/选项/GT metadata/encoded音频及scorer核对，允许显式同协议成功原356M reference-root；两模型native prompt SHA必须相同。ADQA既有adqa_choice_exact_text_or_explicit_label_v3本地Top1非官方，音乐音名/Unicode/重复/空槽政策保持，非法计错保留3000分母。完整相对音频根+encodedSHA保留挂载别名兼容，根外绝对身份不弱化。

每项目pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。all依次完整CPU加载两模型，各自在同一模型核三catalog/native prompt，最多一模型存活；三catalog共用，全部CPU检查和释放后才六个独立vc。某模型失败阻其三项、dataset/reference失败隔离、vc失败继续其余，最终报告非零反映失败。all/loop/nonloop和loop-mmau、loop-mmar、loop-adqa、nonloop-*均支持；group禁止含混checkpoint/dataset/output-dir覆盖，单项允许显式位置且仍核正确模型合同。check-args标准库无ML/不读资产，preflight-only零提交。节点再次核source/checkpoint/assets/catalog/nativeprompt SHA；输出禁止位于两模型训练run/数据/发布/参考目录。

新输出根 outputs/RSmol/samsone134m_spri_sft_eval_fp32_step4264_v1/{loop,nonloop}/各自formal源run/step-4264/{mmau,mmar,adqa}，JOB与submission在code/RSmol/log/samsone_spri_sft_eval，包含模型和benchmark。run_config/input_catalog/raw_generations/progress/evaluation_report及官方预测/scorer日志或ADQA预测/scoring保持；输出锁、逐题fsync/checksum、partial尾备份恢复、同身份只补缺、完成不重生成。跨模型/权重/源码/数据拒混写。完成须六evaluation_report PASS且1000/1000/3000、四官方PASS/reported_rows1000、两ADQA PASS/total3000；SUBMITTED仅表示入队。完整ADQA raw仍可同包run.sh score CPU不读模型音频重评分。

最终24/24离线CPU通过、0skip，主体307.300秒/入口310.823秒，受测源码身份稳定、246保护文件不变。真实小native30与原训练namespace全重算参考，非零专家/已学gate，50/30KV eager-SDPA六增量和两token分块/501长prefix、causality/坏mask-history拒绝；576宽9:3真实短数值及1536FFN meta库存、完整34111 tokenizer/真实WAV/公开HF EOS100与跨题异常cleanup；两实际SFT producer序列化载荷及model-only完整恢复/原发布SHA/冻结tie库存/错schema-route-recipe拒绝。合成两模型完整10000真实reader/原官方scorer/ADQA v3/journal完成重提，13条中断尾修复续2987，跨模型和checkpoint输出冲突拒绝；两挂载根内容绑定、改变音频metadata拒绝；两独立CPU加载释放先于六mock vc、模型/dataset/vc失败隔离和prompt不一致拒绝；标准库preview、真实Bash链、无ML CPU ADQA重评分、Python3.10语法/Bash/README和436同步清单全部通过。

初轮7项有原生文本准入common漏导入，修正；首完整24项中仅Windows跨模型目录保护少absolute导致保护测试失败，统一绝对路径后五项入口回归与最终24全套通过。首次沙箱拒现有PIL读取后获批仅本地沙箱外离线CPU测试，torchaudio ABI适配仅测试启动器，无安装联网。发布构造、音频encoder/features、全题生成/官方metadata资产准入和vc为明确夹具；未读取真实生产checkpoint/完整音频或跑CUDA-NCCL/显存吞吐/真实准确率，不冒称远程PASS。

交付README/sync_files、tests/test_samsone_spri_sft_eval.py、validate_samsone_spri_sft_eval.py与audit_reports/samsone_spri_sft_eval_{validation,delivery}.json。用户本地审阅git add --pathspec-from-file=code/RSmol/samsone_spri_sft_eval/sync_files.txt后commit/push，远程RSLAM根git pull --ff-only；bash code/RSmol/run_samsone_spri_sft_eval_3090.sh all --check-args，再同入口all提交六项；或loop/nonloop分别三项（与all二选一），失败仅重提具体model-benchmark。默认已绑定两份最终4264，不用手动传checkpoint。本条前插，保留写入前RM全部原字节。

## 2026-12-19：Mizar S1 CED两遍/五槽回传记录分析，13组离线HTML图表，无需重跑

用户将记录包放至C:/Xlance/assets/InnerAnalysis/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1，要求基于可视化逐图解释并以HTML交付。原MeSH arrays误删无备份；用户选择不重跑。本地包两模型均无原始arrays，仍有全部JSONL/JSON/CSV。只读提取并校验源文件，新增analysis_reports/mizar_ced_native_slots_report，原训练/推理/恢复源码不修改，未新训练推理、联网下载、自动Git提交或远程操作。

两target报告PASS各2000题，合计4000逐题记录/8000原生两条件轨迹/20000行为决策/72000MeSH lens。逐条record_sha256严格校验，metadata/题序与manifest一致、跨模型2000题两条件输入指纹一致、run_config数据/推理sources/100trace题单一致；每模型每条件8原生全词表锚点最大差0，原报告参数buffer前后摘要一致。5道MMAR GT歧义保留accuracy分母计错，NLL/margin总体有效1995；全部Decision在原可见padding382、0题截断。派生候选指标独立复算最大差3.55e-15（Linux/Windows libm舍入，容差5e-11；原记录SHA不放宽），与原summary均值匹配。另独立核192000行路由CSV/72000行lens CSV、Decision来源系数公式最大差0、投影份额和误差6.38e-8、分量RMS/质量分解通过，21份回传源文件SHA保持。原始数组缺失，完整collect/hidden复算不可验证，未冒称完整数组验收PASS。

主要统计按题配对bootstrap5000次seed1234/percentile95%，主要行为区间逐项未多重校正。Clean增益：MeSH direct9.40pp[7.0,11.75附近]、bridge14.55pp，普通循环5pp；Silence MeSH direct7.10pp/bridge10.90pp。Clean增益−Silence增益：direct2.30pp[.10,4.65]、bridge3.65pp[1.50,5.90]，普通循环.70pp[-1.20,2.60]；direct边界接近0谨慎。分benchmark MeSH交互MMAR direct4.40/bridge4.70pp区间不跨0，MMAU .20/2.60pp均跨0；不以一组显著另一组不显著代替异质性检验。MeSH相对普通循环Clean增益差direct4.40pp[1.35,7.45]、bridge9.55pp[6.35,12.90]；最终完整出口47.2% vs45.1%，差2.10pp[-.10,4.35]跨0。独立训练权重及不同提前出口混杂保留；不宣称架构因果优越。

RQ1：三阶段/两方向/Audio-Options-Decision三对/五槽预定90总体Clean区域差用按题中心化Rademacher multiplier max-|t|同时95%区间，5000次seed1234/临界3.314，86项不跨0。但阶段分工更突出：最终write几乎统一slot2，读策略在Loop1高度偏slot2、最终仍以slot2/slot4为主；区域差受位置与上下文混杂，不称五个模态专家。Clean/Silence路由差与向量内容变化分别解释。

RQ3重要结果：Clean最终Decision read slot2概率57.70%但几何投影份额96.96%，slot4概率38.47%但投影仅.57%，两槽RMS7.277/.074；读权重不能当实际贡献。四来源最终Decision系数E/P/C1/C2约.000110/.249/.107/.577，实际C2沿read投影79.89%、P6.52%、C1 13.60%。Decision的直接E是padding embedding，不是原始音频锚点，不能用其微小系数声称不回看音频；slot0持续加性可写。每位置五槽至多由四来源张成；prefix后slot1–4共线，最终slot1与slot4余弦.999928，不能假设五种独立语义。slot2 lens29.65→38.25%、read29.60→38.20%，coda后47.20%，直接lens词表字母质量极低；可读性与原生必要性分开。纠错/退化/都对/都错组C2投影均近80%，主导不保证正确refine。

HTML含13组图、66份SVG视图与逐图读法/解释/结论，可切换全部/MMAU/MMAR、内部Clean/Silence并导出SVG；单HTML约1MB、离线内嵌无网络依赖。说明RQ2输入静音不能定位第二遍音频/文本因果分工，Audio因果mask不能读后文题选项、lens/几何不是干预；提出中途Audio槽替换和第二遍Options/Decision→Audio attention干预但未执行。Edge无界面检查6种组合、下载、无脚本错误/外网请求/文本越界、390px窄屏无整页溢出。输出mizar-native-slots-analysis.html，旁有CSV/JSON/SVG/复现代码/审计；compact NPZ只是JSONL区域统计缓存，不是恢复原数组。本条仅前插保留写入前最新RM原字节。

## 2026-12-19：SD-Eval test-emo审计回传通过，交付两模型共用的CPU音频准备

用户远程原审计已实际AUDIT_READY：1289/1289，RAVDESS80/JL-Corpus384/MEAD825，0错误，91.191秒；1.066667～10.410667秒，共3987.077104秒；48k905/44.1k384，单声道464/双声道825。目录data/SDeval/1为2452 WAV、2为30 Parquet、3为48演员audio.tar内M4A。完整audit位于data/SDeval/audit_reports/test_emo_20261219_225704；script SHA eeba4cc9ebf8367fd8d3ab0f3a780734daed6da9819ffb01d813f846b037a874；metadata SHA feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac。metadata_origin_verified=false、第三方镜像与原发布字节等价NOT_PROVEN保留，不据此冒称新官方验证。

用户明确指定两个后续eval目标，均step3879：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_20261217_221829678912941/formal/checkpoints/model--step-3879.ckpt
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_20261218_003639208904676/formal/checkpoints/model--step-3879.ckpt
本轮仅音频准备，两者共用同一输入；尚未交付本次GPU生成或CPU judge scorer。单遍32层与循环47逻辑调用/禁原生32槽cache各自模型合同保持，不能交叉套用。

新增code/RSmol/prepare_sdeval_test_emo_audio.py及README_prepare_sdeval_test_emo_audio.md。离线CPU、无Torch/CUDA/模型/API导入或提交。绑定完整旧audit状态/记录SHA/metadata逐行摘要/配额顺序及原locator，源容器size/mtime前后检查，提取音频再核encoded SHA；挂载别名按原root下相对路径映射，不比跨节点inode/device。RAVDESS80直接只读引用；JL384从指定Parquet row/index原字节提取；MEAD825只读指定actor/emotion/level/clip TAR成员，复用原FFmpeg/ffprobe4.2.9命令，写原48k/双声道FLOAT FP32 WAV，回读帧数/采样率/声道/FP32样本SHA与audit完全一致。无16k预重采样/mono/裁剪/补零/归一化/降噪/PCM16量化，不整体解包TAR。未来原Samsone前端仍逐声道16k→mono→native补480000。

默认新data/SDeval/prepared/test_emo_audio_v1；inputs.jsonl保留1289原序/ID/转写/info/五参考与音频相对路径及SHA，manifest封存来源/代码/metadata及完整输入seal，RAVDESS原目录仍需保留。只发布已回读音频后fsync journal，进程锁/原子文件/同身份续跑，未完成tail先备份，完整坏行/坏音频/错误身份拒绝，孤儿已发布文件验证复用不盲覆写；完成重提零新转换。verify仅读最终音频及provenance，不依赖Parquet/TAR/FFmpeg。AUDIO_READY+1289/80-384-825及独立AUDIO_VERIFIED才是数据准备完成；原audit无需重跑。

最终本地24/24通过、0skip、源码稳定43.209秒（主体42.672），Python3.10与真实CLI help/双preview通过。真实PyArrow Parquet/TAR/磁盘RIFF WAV/OS锁/fsync以及完整1289合成流程、独立FLOAT样本保真/保留>1值/中断续跑/变更拒绝/双根路径通过；SoundFile接口为独立PCM16/FLOAT RIFF测试器，M4A→双声道FP32的FFmpeg/ffprobe为明确夹具。未实际调用生产AAC/libsndfile转换；本机已有音频依赖权限受限，未安装或升级共享环境。初轮19项中1项测试因全局subprocess夹具影响NumPy.testing平台探测出错，改用直接array_equal后19项通过；完整24项及最终源码稳定24项通过，生产转换算法未因该夹具错误变化。报告audit_reports/sdeval_test_emo_audio_prepare_validation.json。

Windows本地代码→用户GitHub→远程Linux数据/执行；未stage/commit/push、联网下载生产数据、访问远程媒体/权重或提交GPU。用户按新README精确同步，在远程RSLAM根git pull --ff-only、conda activate mellow_c8204d8后运行python -B -u code/RSmol/prepare_sdeval_test_emo_audio.py prepare，再同脚本verify。回传prepare_report.json和verify末行。未登记真实转换/模型加载/准确率PASS。本文仅前插，原RM全部字节完整保留。

## 2026-12-19：交付Samsone356M原生baseline Stage2，从baseline最终23086初始化并与MeSH Stage2对齐

用户指定原生baseline Stage1最终/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/formal_20261218_125241320883722/formal/checkpoints/model--step-23086.ckpt，要求同MeSH第二阶段；只读计划确认2epochs/8GPU×micro4×GA4、相同S2和Projector/LM新LR后授权复制隔离实施及正式提交命令。新增code/RSmol/samsone356m_nonloop_baseline_stage2与run_samsone356m_nonloop_baseline_stage2_3090.sh。复制原生baseline通用训练/四组优化器/最长探针，S2 reader和来源迁移/准入参考MeSH Stage2；274份baseline/MeSH Stage1-2/共享依赖原字节保护见parent_sources.json。仍Windows本地核心代码→用户GitHub→远程Linux权重数据执行，无子agent、安装联网、自动Git暂存commitpush或实际生产GPU提交。

默认--checkpoint为上述baseline最终23086，stage1_source严格核schema452/原baseline route/NONLOOP/23086/cursor[2,0]/2epochs、原recipe/1477384行geometry/context8192/contract自身checksum/发布SHA/完成scheduler元数据；完整模型键shape/FP32有限值/冻结checksum及逐值冻结参数/embedding-head别名/四组具名库存保持。原发布356M models/Samsone/samsone_356m_model_bf16.ckpt通过--base-checkpoint仅构造和冻结参照（SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8）。先原生构造、再strict覆盖baseline已学Projector/LM32/FinalNorm及全部冻结state逐值重核；不以发布值重置已学参数。来源torch.load仍读取载荷，但不构造/安装旧optimizer-moments/scheduler/RNG/游标，不重扫描Stage1数据；新Stage2 step0/AdamW/schedule/seed，CPU及节点绑定源和发布bytes-SHA。

直接原生LlamaModel/原Parameter对象，32×960/FF2560/15:5GQA/34111裁剪绑定词表/原RoPE-epsilon。L1→…→L32→FinalNorm/head，物理逻辑均32、新增参数0，无循环/memory/router/gate/LoRA/step embedding或额外Norm。baseline initialization/optimization/smoke/native_text/native_preprocessing五文件原字节复用，data.py与MeSH Stage2逐字节一致。两条Stage2分别继承各自Stage1结果，已学权重不要求相同；数据/训练预算/共有参数LR-WD对齐，32次与MeSH47次执行不称等FLOPs。

同data/Mizar/s2_samsone_paths_filtered_v2完整sealed S2，train.json完整直接答案、题选项gold原样，metadata seal/selection/TSV/audio_path_map/audio_audit覆盖核验。按sample_key映射原录音，AVQA旧chunk仅溯源；不重合并、筛选、补回或去重。CPU check_audio=False仅metadata/text，无音频stat/open/hash/decode/全库时长审计；节点raw staging核封存stat，正式按需SoundFileFP32→每声道16k→mono/首30右补480000→Whisper50，坏音频报告身份集体失败。相同lowercase/ASCII/prune/精确 answer: /SEP-audio50-SEP-prompt-full直接答案-EOS0，mask区别EOS/PAD0，动态右padding、8192实际context/max_tokens=None，无旧500/1024限制/截断。

固定2epochs/8GPU×micro4×GA4=GBS128/seed1234，每轮randperm(seed+epoch)、逐rank窗口与MeSH Stage2相同，无放回/补齐/丢尾/跨轮拼尾。按实际S2 seal N动态ceil(N/128)每轮、total两倍、ceil5%warmup；历史N272824时2132每轮/4264total/214warmup/尾56（每rank7、micro4+3、实际GA2）/545648曝光，不硬编码N配额或沿用Stage123086。native CE为每rank-local micro有效目标token均值再平均实际micro及活跃rank，非整update全局token均值；空rank零loss同步不计曝光，最终单出口CE无辅助项和router指标。

训练Projector/LM32/FinalNorm；冻结Whisper-pooler eval、SEP及绑定embed-head。FP32参数激活梯度moments/dropout0/noAMP-noTF32-noScaler-noKV-noactivationcheckpoint。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01、Norm-biasWD0，四具名组。Projector1e-6→1e-5→1e-6、LM32-FinalNorm1e-6→2e-5→2e-6；全程5%linearwarmup+cosine跨两轮不重启、共有参数逐更新LR/WD与MeSH Stage2一致。GA/DDP后一次globalclip1、非有限直接失败。shared-first后台raw staging私有/dev/shm/samsone356m_nonloop_stage2_<token>两轮一份，raw+32GiB余量/源前后stat/目标size/owner清理，复制完整后optimizer边界全rank切换，退出先停回收线程再清私有目录；最长S2序列actualmicro4/GA4两临时更新覆盖Adam moments后精确恢复模型/RNG、清临时optimizer不消费正式步，OOM不自动改batch精度或截断。原pdgpu3090/8GPU64CPU256G单节点/原镜像/mellow_c8204d8/Transformers4.54.1保持。

新route samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1/schema455/NONLOOP_STAGE2，完整模型/四组具名Adam moments-nextLR/epoch-update游标/各rank Python-NumPy-CPU-CUDA RNG及源-发布-数据-代码-环境合同。每1000及warmup/轮边界/末步保存，三关键点和最近2普通保留，历史N时214/1000/2000/2132/3000/4000/4264，最终model--step-4264.ckpt。仅本Stage2原outer最新未完成同合同snapshot full-resume，拒Stage1452、MeSH454或其他route/错组moment-LR；CPU绑定resume bytes/SHA节点加载前后重核、metrics备份回退、不reset模型optimizer-LR-RNG。每update CE/实际GBS/四LR/clip前后norm/读取模式；两轮精确覆盖/动态total/2N曝光/冻结保持/最终完整checkpoint逐值重读和training_report PASS/TRAINING_PASS才完成。

最终17/17本地离线CPU/Gloo通过、0skip，入口139.249秒，源码稳定、274保护文件不变。来源真实小宽native32训练后tensor＋明确合成最终23086合同，经原baseline validator后核Stage2模型-only strict逐tensor/前向一致、无来源optimizer-RNG恢复/新optimizer空/错schema-route-partial-freeze-tie-inventory拒绝；发布构造为明确夹具，不称实际生产权重已加载。原生32层对象/状态/直接前向恒等、冻结绑定/labels-SEP-EOS-因果-全层梯度、生产960/2560/15:5 meta无新增库存；真实sealed S2准备/原录音map/完整tokenizer和WAV/直接答案>500保留与8192超限拒绝、data reader母本原字节及逐记录token/mask对齐MeSH；所有4264更新共有LR-WD/两轮采样分片geometry对齐、独立micro均值梯度参考；双Gloo micro4/GA4从该已训练baseline源初始化、33行S2两轮单真实样本空rank尾批、轮内和轮边界模型/四组Adam/RNG精确恢复及续训FP32容差一致；最长探针精确还原、staging-owner、真实BashCPU失败零提交/一次八卡提交/退出清理。合成完成元数据/发布构造/小音频模块/conda-vc为明确夹具；未读用户生产checkpoint/音频或执行CUDA-NCCL显存吞吐收敛。沙箱拒绝现有torchaudio读取后经本次命令批准仅本地沙箱外离线测试，未安装联网。

交付README/sync_files及audit_reports/samsone356m_nonloop_stage2_{validation,delivery}.json。用户本地按本包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_nonloop_baseline_stage2_3090.sh --check-args，再同入口不带check，CPU完整准入后一次八卡vc提交。--preflight-only可仅CPU。首次不传resume（指定baseline Stage1已默认--checkpoint，发布--base-checkpoint），中断仅本Stage2outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal、log/samsone356m_nonloop_baseline_stage2与index_cache。本条前插保留写入前最新RM全部原字节。

## 2026-12-18：MeSH观测arrays误删无备份，交付独立3090单卡精确恢复入口

用户确认outputs/RSmol/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1/mesh整个arrays目录误删且无备份；MeSH原questions.jsonl、run_config、input_manifest、analysis_report和汇总CSV仍在，recursive目录含arrays完整。原collect逐题验证NPZ存在性/SHA，原worker续跑也先校验旧数组，因此不能直接collect或原目录重提来自动修复。本轮落实恢复而不放宽原校验。

新增隔离code/RSmol/mizar_ced_native_slots_array_recovery与run_mizar_ced_native_slots_recover_mesh_arrays_3090.sh，不修改原native_slots/loop_exit源码或旧运行身份。131份原推理实现/快照及原说明清单LF归一化SHA保护；恢复提交前还必须匹配原run_config的实际sources、checkpoint/runtime绑定与原MeSH PASS/2000。登录端全标准库，允许base直接提交；独立vc作业pdgpu-3090/1GPU/8CPU/32G/1node，原镜像与mellow_c8204d8，普通循环不重跑。

在原output-root/mesh_arrays_recovery_v1/recomputed/mesh独立调用未经修改的原worker.run，原指定step17313、MMAU1000+MMAR1000、Clean/Silence、全部原生观测/lens/行为出口/参数审计保持，完整重算MeSH2000题。新旧run_config须精确相同，逐题科学字段含输入、行为、几何/路由/lens及artifact绑定精确核对；仅移除“续跑首新题额外等价锚点有无”比较，所有已存锚点仍须PASS/零观测误差，静音完整prefix检查误差只能null或0。NPZ依据原JSONL保存的bytes/SHA/库存-shape-dtype/题目绑定核验，不用新SHA改写旧记录。全部2000题吻合后，持原mesh及combined锁将完整arrays同文件系统原子改名放回；不覆盖已有arrays，已有完整有效目录则核验后结束，部分/损坏拒绝。原mesh和recursive全部JSONL/JSON/CSV前后内容SHA不变。

恢复中断后同恢复命令重提，在独立重跑目录按原worker规则续跑；若已放回数组但最终恢复报告未落盘，重提直接验证旧SHA后PASS，不再次推理。任何环境/数值/压缩字节不一致均失败并保留独立重跑结果，原记录不改，不能宣称已恢复。恢复报告在mesh_arrays_recovery_v1/recovery_report.json，最终MESH_ARRAY_RECOVERY_COMPLETE为PASS且collect_ready=true才可原collect。独立重跑目录发布后已无arrays，不对该目录collect。

通过GitHub同步新包完整sync_files后，远程RSLAM根bash code/RSmol/run_mizar_ced_native_slots_recover_mesh_arrays_3090.sh --check-args，再同命令去掉check，日志code/RSmol/log/mizar-mesh-arrays-recover.<tag>.JOB.log。恢复PASS后在code/RSmol运行bash mizar_ced_native_slots_analysis/run.sh collect，回传原根mizar_ced_native_slots_results.tar.gz，恢复报告另附。

本地最终14项CPU检查通过零跳过，包含真实小型383位置MeSH两条件重复原生计算/NPZ重新生成字节SHA完全一致，原生hook/来源/lens六项原测试；显式合成2000题恢复/原子发布后中断与重提/原结果字节保持，科学字段变化/坏数组/不安全路径/已有数组拒绝，131源保护；隔离Python -I -S禁止数值库导入，真实源码/runtime预检及仅mock最后vc的一次单3090提交，错源零提交；两份新Bash语法与Python3.10语法检查通过。合成2000题并非生产推理；未读取远程权重/音频、安装联网、自动stage/commit/push或实际提交GPU，真实旧数组精确复现仍待远程执行。报告audit_reports/mizar_ced_native_slots_array_recovery_{validation,delivery}.json；本条仅前插并保留写入前最新RM全部原字节。

## 2026-12-18：交付 SPRI 循环与非循环各自 S2 直接答案纯 CE SFT，两个来源隔离

用户确认按调研计划实施，明确监督仅答案+EOS、无CoT。先复制隔离 samsone_spri_loop_5_20x2_5 完成循环首轮5项CPU检查，再复制隔离 samsone_spri_nonloop_baseline 完成非循环实现；新增 samsone_spri_loop_sft / samsone_spri_nonloop_sft 与各自 run_*_3090.sh。154份母本/共享依赖当前源码 LF归一化SHA保护未变化。仍本地Windows核心代码→用户GitHub同步→远程Linux权重/数据/GPU；无子agent、安装联网、自动Git暂存commitpush或实际GPU提交。

循环严格绑定 /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_20261217_211754611349036/formal/checkpoints/model--step-23086.ckpt，源schema431/LOOP→新schema471/LOOP_SFT；非循环严格绑定 /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_nonloop_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_20261217_213736194294035/formal/checkpoints/model--step-23086.ckpt，源432/NONLOOP→新472/NONLOOP_SFT。校验源route/recipe/完整23086/cursor[2,0]/2epochs/FP32/完整状态与具名库存/冻结与tie；原发布134M作构造与冻结参照，完整model-only继承已学全部值，包括循环第二遍norm/gates/step embedding。无SVD/新适配器/专家或router重置，不需访问旧v4数据或11543来源。新AdamW/scheduler/RNG；full-resume仅各自新SFT同合同原outer最新未完成checkpoint。两组来源、schema、route/output/index/init cache/log/tmpfs独立并互相拒绝，循环仍30物理/50逻辑/40MoE调用、非循环原生30/20MoE调用。

仅复用 data/Mizar/s2_samsone_paths_filtered_v2 的封存S2 StrongAC-direct+AVQA，不误用旧S2入口当前ac_full_avqa_merged_v1。历史远程N272824=AudioMCQ246315+AVQA26509，实际依seal；train.json原题面/选项顺序/完整直接答案不改，sample_key→audio_path_map单原录音，AVQA旧chunk只溯源。CPU核验已有seal/metadata/stat与完整token索引，不读音频内容、重解码或重做时长审计；训练按需原生SoundFile/16k/mono/首30补零/Whisper50。原小写/ASCII/prune34111、空system、SEP/audio50/SEP/prompt+' answer: '/完整直接答案+单EOS0，labels仅答案/EOS，PAD与前缀掩码正确；直接schema严格对齐gold及完整选项正文，拒CoT目标/错格式，不截断或套旧500上限。

两组2epochs/seed1234/8×3090-64CPU-256G/GBS128=micro4×GA4×8，全FP32/noAMP/noTF32/noScaler/dropout0/noCache/noActivationCheckpoint。Projector/全部原可训练LM/Shared/Routed/Router及循环已训练适配器从首步训练，无GateUp冻结/局部预热；audio encoder/pooler eval、SEP和绑定embed/head冻结。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，主干专家矩阵WD.01、Norm/bias及Router WD0、循环gate weight WD.01/其余适配器WD0；各组起1e-6，峰主干1e-5/专家2e-5/Router1e-5/循环适配器2e-5，ceil5%warmup+cosine至各峰10%，跨两轮不重启；GA/DDP后globalclip1。每update全rank/GA有效答案+EOS token全局均值CE，lambda_lb=lambda_z=0，LB/z完全detach只观测；保留未选中专家/空rank的零依赖图，find_unused_parameters=False，诊断aux/CE精确0且标CE_ONLY_AUX_DISABLED，无额外CE replay。每层/每遍记录路由分配、熵、logits跨度/范围，100步/关键步R/S及当前update按来源CE，循环gate与路由重叠保留。

原shared-first后台原字节staging、32GiB余量/stat/目标size、完整后optimizer边界全rank统一切换、跨epoch共用和owner清理；独立/dev/shm/samsone_spri_loop_sft_<token>或nonloop_sft。最长实际micro4/GA4两临时更新覆盖Adam moments后精确还原模型/RNG，不消费正式步。N272824时每轮2132/总4264/warmup214/尾56，保存1066/2132/3198/4264四份。完整checkpoint保存模型、具名AdamW/moments、nextLR/游标/每rank RNG和来源/数据/代码/环境合同；最终覆盖/冻结/完整重读一致才TRAINING_PASS。

本地最终24/24 CPU/Gloo通过、0skip，331.048秒入口检查，母本154文件未变，测试期代码身份稳定，Python3.10语法、Bash/README命令块、308同步路径及Git忽略检查通过。真实小型native30/34111 tokenizer、合成封存S2与真实小WAV、完整模型source状态/已学适配器逐值恢复、错来源拒绝/无SVD无源optimizer、CPU seal/stat无decode、独立全局CE梯度、强制稀疏双Gloo GA与空rank尾批、两轮精确覆盖及轮内/epoch边界模型/Adam/RNG恢复、smoke精确还原、原字节staging/owner及真实Bash一次八卡mock提交均通过。首次沙箱依赖/临时目录被拒后，获批沙箱外仅本地测试；torchaudio ABI适配为测试专用。生产checkpoint和完整数据不在本地，未验证实际CUDA/NCCL/3090显存、吞吐或收敛。

交付两组README和sync_files、code/RSmol/samsone_spri_sft_sync_files.txt、audit_reports/samsone_spri_both_sft_validation.json 与 samsone_spri_sft_delivery.json。用户审阅同步后远程RSLAM根分别 bash code/RSmol/run_samsone_spri_loop_sft_3090.sh / run_samsone_spri_nonloop_sft_3090.sh，--check-args纯预览，--preflight-only CPU准入不提交；常规入口各仅提交1个八卡作业。首次不传resume，默认已绑定各自来源23086；恢复只指新SFT最新未完成snapshot。独立输出route samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1 与 samsone134m_spri4_nonloop_s2_direct_fp32_2epochs_gbs128_ce_v1，formal_<timestamp>/formal/checkpoints/model--step-4264.ckpt（历史N）。本条前插保留写入前RM全部原字节。

## 2026-12-18：交付Samsone356M MeSH Stage2，从原版最终23086模型初始化并以S2训练两轮

用户指定原版五槽MeSH最终/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt，仅模型初始化，改用data/Mizar/s2_samsone_paths_filtered_v2，其他同Stage1；Projector1e-6→1e-5→1e-6、LM32/FinalNorm1e-6→2e-5→2e-6、routers1e-6→4e-5→4e-6。只读计划明确2epochs/8×micro4×GA4后用户授权复制隔离实施及交付命令。新增code/RSmol/samsone356m_mesh_l14_28x2_stage2与run_samsone356m_mesh_l14_28x2_stage2_3090.sh，复制原版MeSH训练设施、旧356M S2 reader并新增严格来源迁移。245份原版/激进MeSH、非循环baseline、旧356M/Speech/共享依赖原字节保护见parent_sources.json。仍Windows本地核心代码→用户GitHub→远程Linux权重数据执行，无子agent、依赖安装联网、自动Git暂存commitpush或实际生产GPU提交。

stage1_source严格核原版route/schema451/MESH/step23086/cursor[2,0]/2epochs、原recipe/1477384行geometry/context8192/contract自身checksum/发布初始化SHA/完成scheduler metadata，完整模型state键shape/FP32有限值/绑定head别名/冻结值及五组具名库存。先用原发布356M（默认models/Samsone/samsone_356m_model_bf16.ckpt、SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8）构造原生/安装同MeSH，再strict覆盖Stage1完整已学state、逐值重核；Projector/LM32/FinalNorm/六router weight和bias全部继承，不重置零weight或原版/激进bias，发布仅构造与冻结参照。原checkpoint torch.load载荷仍有I/O，但不构造来源optimizer、不安装来源moments/scheduler/RNG/游标、不扫描Stage1数据；新Stage2 step0/新AdamW/schedule/seed。CPU与节点绑定来源/发布bytes-SHA；--checkpoint为默认已指定Stage1，--base-checkpoint为发布参照。

模型仍原生32×960/FF2560/15:5GQA/34111绑定词表，物理32/逻辑47、L1–13→共享L14–28两遍→L29–32→FinalNorm/head一次，五槽forward内m0=Prelude前完整多模态embeddings/其余零、五槽加性可写。pre query/value为Prelude输出、loop query为对应Core输入/write value为Core输出，第二次写后read_final入Coda，28830MeSH参数完整学得值继承；无新增adapter、LoRA、norm或中间loss，完整反传/noKV/noactivationcheckpoint/原RoPE。initialization/recurrent/optimization/smoke/native_text/native_preprocessing六文件与原版母本字节相同。

数据为samsone_s2_original_recording_paths_filtered_v2：train.json原S2完整直接答案、selection/TSV/map/audio_audit的seal、原序/覆盖/来源标签原样核验，按sample_key用封存原录音路径，AVQA旧chunk只溯源。复用原S2 verifier check_audio=False，仅metadata完整覆盖，不在CPU stat/open/hash/decode音频或重做时长审计；节点staging核封存文件stat，训练按需SoundFileFP32→每声道16k→mono/首30右补480000→Whisper50。完整原生lowercase/ASCII/prune/精确 answer: 、SEP/audio50/SEP/prompt/完整直接答案/EOS0，PAD与EOS0用mask区分、仅目标/EOS监督。独立索引绑定8192实际context，max_tokens=None，不携旧S2的500限制/截断/筛选或重准备manifest。

固定2epochs/8GPU×micro4×GA4=GBS128/seed1234，每轮randperm(seed+epoch)无放回/补齐/丢尾或跨轮拼尾，S2实际行数动态推导ceil(N/128)每轮、2轮total、ceil5%warmup。若历史N272824仍成立，则2132更新每轮/4264总更新/214warmup/尾56（每rank7=micro4+3、实际GA2）/545648曝光；不把N当筛选配额或沿用Stage123086日程。loss同Stage1各rank-local micro有效目标token均值→实际micro与活跃rank均值，空rank零loss占位不计曝光/router统计，最终出口CE一次无辅助项。FP32/noAMP/noTF32/noScaler/dropout0，冻结Whisper/pooler eval、SEP和绑定embed-head；Projector/LM32含FinalNorm/六routers首步全训练。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，Projector/LM矩阵WD.01，Norm-bias及routersWD0；五具名组独立新LR，连续两轮5%linearwarmup+cosine不重启，GA/DDP后globalclip1，非有限失败。

shared-first后台原字节staging复用，独立/dev/shm/samsone356m_mesh_stage2_<token>两轮一份、原字节+32GiB余量/源前后stat/目标size/owner清理，全部完成后optimizer边界全rank切换，退出先停回收producer/解码线程再清本私有目录。同作业最长S2样本actualmicro4/GA4两临时更新覆盖Adam moments后精确恢复参数/RNG丢临时optimizer，不消费正式步；OOM不自动改batch/精度或截断。原pdgpu3090/8GPU64CPU256G单节点/镜像/mellow_c8204d8/Transformers4.54.1保持。

独立route samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1/schema454/MESH_STAGE2，完整模型含已学router/五组具名Adam moments/nextLR/epoch游标/每rank Python-NumPy-CPU-CUDA RNG和Stage1/发布/数据代码环境合同。每1000及warmup/轮边界/最终保存，三关键点+最近2普通保留；N272824时保存214/1000/2000/2132/3000/4000/4264。只Stage2原outer最新未完成同合同snapshot恢复，拒来源451/其他route/错组moment-LR。CPU绑定resume bytes/SHA，节点加载前后重核，metrics备份回退、不reset参数或router。日志每update CE/实际GBS/五LR/clip前后norm/六router有效token概率熵/读取模式；两轮精确覆盖/动态total/2N曝光/冻结保持/最后完整checkpoint逐值重读与training_report PASS/TRAINING_PASS才完成。

最终17/17本地离线CPU/Gloo通过、0skip，入口232.389秒，源码稳定、245保护文件不变。真实小native32/34111训练后来源tensor使用明确合成最终23086完成合同，核原schema451 validator通过后测试Stage2 strict模型-only来源迁移/全部tensor和前向逐值继承/六router已学weight-bias不reset/新optimizer为空/来源RNG不恢复及错误schema-route-partial-freeze-tie-inventory拒绝；发布构造为明确夹具，不称实际生产23086checkpoint已核。真实封存S2准备→map/完整文本索引、原录音不用旧chunk、真实WAV及完整tokenizer、直接答案>500完整监督及8192超限阻断、47轨迹/因果/labels/全部层与router梯度；独立五槽query公式/全梯度与micro均值参考、生产960/2560/15:5 meta库存；双Gloo micro4/GA4从该已训练来源初始化，33行两轮含单真实样本空rank尾批、轮内及轮边界恢复模型/五组Adam/RNG精确一致且续训FP32容差一致；最长探针精确恢复、staging/owner、真实Bash预览/CPU失败零提交/一次八卡提交/失败清理。音频encoder/features/合成完成合同/发布构造/conda-vc为明确夹具，未读用户生产checkpoint/音频或运行CUDA-NCCL显存吞吐收敛；沙箱拒绝现有torchaudio读取后经本次命令批准仅本地沙箱外离线测试，无依赖安装联网。README/sync_files及audit_reports/samsone356m_mesh_stage2_{validation,delivery}.json交付。

用户本地按新包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_3090.sh --check-args，再同入口不带check，CPU完整准入后一次八卡vc提交。--preflight-only可只CPU，首次不传--resume-checkpoint（指定Stage1已为默认--checkpoint）；中断只传本Stage2outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal、code/RSmol/log/samsone356m_mesh_l14_28x2_stage2及index_cache。此条前插保留写入前最新RM全部原字节。

## 2026-12-18：修复Mizar五槽观测提交端提前导入NumPy，base环境可标准库提交

用户在远程base运行run_mizar_ced_native_slots_analysis_3090.sh，submit导入worker→artifacts时因numpy缺失退出，发生在vc调用前、未分配GPU或开始推理。此前本地测试环境自带NumPy，未覆盖无数值依赖的登录节点入口，这属于提交端依赖隔离遗漏。本轮将artifacts的NumPy导入延迟至实际NPZ写入/inspect读取，将worker的diagnostics导入延迟至实际run；参数解析、原117份源码保护、runtime/所需文件CPU预检和vc提交只用标准库。计算/汇总仍由原run.sh在分配计算节点激活mellow_c8204d8，无需在base安装NumPy或手动切训练环境。

新增tests/test_mizar_ced_native_slots_submit_stdlib.py：独立子进程Python -I -S禁用site-packages并显式禁止NumPy/Torch/Transformers/音频和parquet库导入，实际执行submit/worker模块help/check；用明确的仅存在性checkpoint/metadata夹具、匹配原历史源码的runtime合同执行真实preflight，最后vc仅mock，核对all只一次pdgpu-3090单卡提交，以及缺checkpoint时零提交。没有通过mock整个预检隐藏数值依赖。修复后的完整18项本地CPU测试通过、零跳过；原真实小型模型/两条件memory/lens/NPZ往返、合成2000题汇总打包继续通过。初次沙箱测试临时目录权限失败后通过批准的沙箱外本地测试完成，不联网不安装。

两模型/两条件/2000题/8000原生轨迹/20000行为决策/五槽分析协议、checkpoint与输出根不变，原117份复用代码未修改。更新README、sync_files及交付报告，新增audit_reports/mizar_ced_native_slots_submit_fix.json。本次失败在输出认领前，默认输出根可用于首次重提；同步完整修复后仍在远程仓库根bash code/RSmol/run_mizar_ced_native_slots_analysis_3090.sh --check-args，再同入口去掉--check-args。Windows本地代码→用户GitHub同步→远程Linux执行，未自动stage/commit/push或真实提交vc，生产checkpoint/CED/CUDA/3090运行仍未验证。本条仅前插，保留写入前最新RM全部原字节。

## 2026-12-18：Mizar S1 CED 原生两遍与五槽观测，Clean/Silence，3090单卡交付

用户要求按原生两遍/五槽观测计划实施，MMAU1000＋MMAR1000，计算节点3090单卡，交付实现及命令。新增隔离包code/RSmol/mizar_ced_native_slots_analysis与run_mizar_ced_native_slots_analysis_3090.sh，复用上一轮严格checkpoint/runtime/数据/评分/历史源码快照，117份原实现LF归一化SHA保护且未修改。本地Windows核心代码→用户GitHub同步→远程Linux资产/GPU执行；未自动stage/commit/push、安装联网、访问远程权重/音频或真实提交vc，无子agent。本轮仅原生观测及输入静音对照，不训练、不做slot删除/均值router替换/模态切断或attention敲除。

固定MeSH mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256及普通循环mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_20261028_160823559722647，各自formal/checkpoints/model--step-17313.ckpt与formal/runtime.json；完整已训练mapper/LM/router strict恢复、FP32/eval/noAMP/noTF32/noKV。仍原20物理/30逻辑轨迹0..14,5..14,15..19，CED fixed20 mono32k中心裁剪/右补、126audio＋SEP0＋原小写prompt256=383，原EOS/可见bang padding及决策382保持。Silence是640000零波形经过各模型自身CED与已训练mapper，缓存126音频embedding后只替换音频段，锚点与完整原生零波形prefix逐值对齐；不是零embedding或中途memory替换。

只读module hooks观测原生forward，记录6组write/read每token五槽概率、query与真实逻辑层轨迹、层RMS和两遍对应层余弦/相对变化。区域由原生fast tokenizer offsets严格对应原ID/mask和题面构造区间：Audio/SEP/Question/Options/EOS/Padding/Boundary/Special互斥，Decision为额外overlay，逐选项index保留。本地官方2000题全部Decision处于可见padding、无题面截断，不能解释为输入答案token；区域差异仍受位置/上下文影响，不直接等同纯模态专门化。MMAU原行731八选题与MMAR歧义GT保留政策沿前轮修复。

MeSH按真实query P/H0/H1、write value P/C1/C2，逐步重建initial/prefix/loop1/loop2记忆，三次read须与真实H0/H1/coda入口逐值相等。slot0=E＋各次学得加性写入，不是不可变锚点；同位置5槽由E/P/C1/C2四来源张成。保存来源Gram/RMS、五槽RMS/两两余弦/写入量、实际读出槽及来源分量RMS/余弦/带符号投影份额/抵消比；来源公式FP64复算，undefined比值NPZ NaN/JSON null并有有效数，JSD在FP64安全处理精确零概率。Decision每阶段5槽＋实际read用原FinalNorm/head做18组完整49152词表lens，记录候选指标/top10原token/GT rank/输入RMS；不是额外coda出口、训练probe或因果必要性证明。

每模型两条件完整2000题，共8000原生轨迹；保留上一轮MeSH direct/bridge/T2与普通循环T1/T2，共20000行为决策、72000 MeSH decision lens。hooks移除后独立计算旧提前出口，额外原生锚点首3/末题及resume首新题全词表逐值比较；参数/persistent buffer前后摘要、源码/输入复核。保留完整题单，等题权区域均值、原能力组行为/配对变化、Clean增益−Silence增益和MeSH增益−普通循环增益，按题bootstrap2000次seed1234；路由预设Audio→Options/Audio→Decision/Options→Decision逐槽区域差逐项CI未多重校正。该静音对照检验输入音频依赖，不能单独定位音频端/文本端因果来源。

全部题逐token路由/几何和Decision原向量保存NPZ；按SHA256(seed:key)每benchmark预选50题共100题，两个模型/条件相同且不看GT/正确性，保存完整E/P/C1/C2来源FP32，可重构各槽。每题NPZ原子发布/SHA绑定后，两条件checksummed JSONL fsync；续跑验证完整题序、身份及数组SHA，仅恢复不完整尾写，完整坏行/异源拒绝。回传包可能数GB，不含权重或音频；不能只回传CSV。

同步sync_files.txt完整清单后，远程仓库根bash code/RSmol/run_mizar_ced_native_slots_analysis_3090.sh --check-args，再去掉--check-args。默认all只提交一个vc作业：pdgpu-3090/1GPU/8CPU/32G/1node，原镜像与mellow_c8204d8；计算节点同卡先MeSH再普通循环，各为独立Python进程，前进程退出后再加载后模型；一项失败仍尝试另一项且总退出非零。支持--target mesh或--target recursive单独重提。输出根outputs/RSmol/mizar_ced_native_slots_clean_silence_step17313_fp32_3090_v1，日志code/RSmol/log/mizar-native-slots.<tag>.all.JOB.log与submission.json；SUBMITTED不等于PASS。两target的analysis_report.json均PASS/2000后，在code/RSmol运行bash mizar_ced_native_slots_analysis/run.sh collect，CPU核对全部数组/题单/跨模型同输入与来源，重建表格/combined增益交互并打包output-root/mizar_ced_native_slots_results.tar.gz，回传完整tar.gz。

本地最终16项测试全部通过零跳过，覆盖真实小型CPU Llama eager/SDPA原生hook逐值等价、383位置memory/source/lens独立公式、两条件观测到NPZ/journal往返、静音前端缓存、零概率JSD、错误输入/数组拒绝、显式合成全2000题完整汇总打包与失败拒绝、模拟vc一次单卡提交和独立子进程顺序。另官方2000题真实49152 tokenizer offsets审计通过，Python3.10语法检查通过；生产checkpoint/CED解码/CUDA/3090运行未执行，不能登记远程PASS。报告audit_reports/mizar_ced_native_slots_{validation,inputs,delivery}.json。本条仅前插，保留写入前最新RM全部原字节。

## 2026-12-18：交付Samsone356M五槽MeSH激进初始化消融，仅改两组read bias

用户要求基于run_samsone356m_mesh_l14_28x2_3090.sh增强初始化，先只读计算与计划，再明确授权复制隔离修改和交付正式命令。新增code/RSmol/samsone356m_mesh_l14_28x2_aggressive_init与run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh。训练语义仅改read_0 bias为[-.55,2,.35,-3,-3]、read_final为[-1.5,-1.5,4,2.65,-1.5]；write_pre/read_pre/write_0/write_1四组bias不变，六个独立Linear960→5 weight仍全零，全部router正常训练。218份原MeSH/非循环baseline/旧356M与共享依赖原字节保护见parent_sources.json。仍本地Windows核心代码→用户GitHub→远程Linux资产执行，无子agent、安装联网、自动Git暂存commitpush或实际生产GPU提交。

新旧初始化模型state键/shape完全相同，只有read_0.bias和read_final.bias两张量不同，其余所有值逐值相同。read_0初始softmax为[6.08299%,77.90544%,14.96173%,.52492%,.52492%]；read_final为[.32141%,.32141%,78.64723%,20.38853%,.32141%]。加性写入下，第二遍Core入口约.06082986*h_emb+.76005816*Prelude输出+.15127015*第一遍Core输出；Coda入口约.00321413*h_emb+.00966980*Prelude输出+.76723276*第一遍Core输出+.20375783*第二遍Core输出，后者第二遍输出系数原约.07773854。系数是各模型自身输出的代数展开，不是范数占比。M0仍是Prelude前完整多模态embedding、M1–4零，五槽均加性可写；pre query和值为Prelude输出，loop query为对应Core输入/write value为Core输出，read_final在第二次写后读入Coda。物理32/逻辑47、L1–13→L14–28两遍共享→L29–32→FinalNorm/head一次、28830新增参数、完整反传和原RoPE/noKV保持。

initialization/recurrent/model/data/native_text/native_preprocessing/train/optimization/checkpoint/preflight/smoke等11个Python文件与原版逐字节相同，只contract两bias及route/schema、launcher/staging命名空间和文档/来源摘要作隔离变更。仍同原发布/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt，SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8锁定，strict完整继承Whisper/projector/SEP/LM转FP32，仅模型初始化，新AdamW/scheduler/RNG，不用原MeSH已训练权重。原生32×960/FF2560/15:5GQA/34111绑定词表保持，随包360M配置tokenizer仅构造分词，无基础权重下载。

同已PASS data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4全部1477384行（AudioMCQ direct570625/CoT149899；ReasonAQA MCQ348411/yesno6625/open333969/caption67855），不重合并筛选/选项重排或全库时长审计。保留完整目标CoT、原生lowercase/ASCII/prune/精确 answer: 、SEP/audio50/SEP/prompt/full target/EOS0及mask。8192实际上下文/max_tokens=None，不截断或带500/1024限制。CPU只metadata/text索引，不stat/open/decode音频；训练正常SoundFileFP32→16k→mono/首30右补→Whisper50。相同seed1234+epoch randperm及逐rank窗口、严格8GPU×micro4×GA4=GBS128/2epochs，11543更新每轮/尾8，总23086与2954768曝光，无补齐丢尾或跨轮拼尾。相同microbatch有效目标token均值→实际micro/活跃rank均值CE，单最终出口无其他loss。

训练Projector/LM32含finalnorm/六routers；冻结Whisper/pooler eval、SEP和绑定embed-head。FP32/noAMP/noTF32/noScaler/dropout0/noactivationcheckpoint。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01、Norm/bias与routerWD0，五具名组。全组起1e-6，Projector峰3e-5/末3e-6、LM峰5e-5/末5e-6、routers峰1e-4/末1e-5；全程ceil5%=1155warmup后cosine到23086，epoch2不重启；GA/DDP后globalclip1，非有限失败。数据/完整文本及全部23086更新LR/WD与原MeSH一致。shared-first后台raw staging复用，独立/dev/shm/samsone356m_mesh_aggressive_<token>、原字节+32GiB余量/缺size节点stat/源前后stat与目标size/owner清理，复制完optimizer边界全rank切换；最长实际micro4/GA4两临时更新覆盖Adam moments后精确还原模型RNG，不消费正式步，OOM不自动改batch精度或截断。

独立route samsone356m_mesh_l14_28x2_aggressive_init_5slot_fp32_2epochs_gbs128_v1/schema453；完整保存模型含已学router weight/bias、五组具名moments/nextLR/游标/各rank Python-NumPy-CPU-CUDA RNG以及数据代码环境初始化合同。每1000及1155/11543/23086保存，三关键点+最近2普通保留；只本outer最新未完成同合同snapshot full-resume，不接受原版451/非循环452或其他route。CPU绑定resume bytes/SHA、GPU加载前后复核；恢复strict覆盖全部已学router参数，不重新应用初始bias，metrics备份回退。日志原六router有效token概率/熵及CE/五LR/clip/读取模式保持。最终两轮精确覆盖/23086/2954768、冻结保持、最后model--step-23086.ckpt完整重读一致和training_report PASS/TRAINING_PASS才训练完成。

最终19/19本地离线CPU/Gloo通过、0skip，测试主体及入口耗时见audit_reports/samsone356m_mesh_aggressive_validation.json（入口261.942秒），源码稳定、218保护文件不变。覆盖只有两bias初值差异、11文件母本原字节、六weight全零/其他四bias相同、请求softmax与真实第二Core/Coda系数、独立五槽公式/query/完整梯度参考、原生32/47轨迹/因果labels/SEP/EOS与所有层/routers梯度、生产960/2560/15:5 meta库存28830新增、strict BF16模型-only继承与新optimizer/错源拒绝（构造为明确夹具）、完整tokenizer/真实WAV/CoT>500及新旧v4索引逐记录相同、全更新LR/WD/两轮排列/分片/geometry一致、已学router及Adam恢复不reset与原新route双向拒绝；双Gloo micro4/GA4、33行两轮含单真实样本空rank尾批、轮内及轮边界完整模型/Adam/RNG恢复和FP32容差续训一致；独立不同目标长度micro均值梯度参考、最长探针精确还原、staging/owner、真实Bash预览/CPU失败零提交/一次八卡提交/失败清理。音频encoder/features、发布构造及conda-vc为明确夹具，未读生产权重/音频或跑CUDA-NCCL显存吞吐收敛；沙箱拒绝既有SoundFile读取后经本次命令批准仅本地沙箱外离线测试，未安装联网。README/sync及audit_reports/samsone356m_mesh_aggressive_{validation,delivery}.json交付。

用户本地按本包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh --check-args，再同入口不带check，CPU完整准入后一次八卡vc提交。默认pdgpu3090/8GPU64CPU256G单节点/原镜像/mellow_c8204d8/Transformers4.54.1。--preflight-only可只CPU；首次不传resume，原发布源/v4已默认，中断只传本outer/formal/checkpoints/model--step-STEP.ckpt。新独立outputs/RSmol/<route>/formal_<timestamp>/formal、log/samsone356m_mesh_l14_28x2_aggressive_init及index_cache。本条前插保留写入前最新RM全部原字节。

## 2026-12-18：交付Samsone356M原生32层非循环baseline，同MeSH完整v4两轮对照

用户要求原356M架构使用与五槽MeSH相同数据和训练预算，Projector1e-6→3e-5→3e-6、LM32/FinalNorm1e-6→5e-5→5e-6；只读计划后授权复制隔离实施与交付正式命令。新增code/RSmol/samsone356m_nonloop_baseline及run_samsone356m_nonloop_baseline_3090.sh，复制既有356M MeSH数据/两轮控制流/四舍五入与分组LR/完整恢复/staging/准入设施，模型保留原生LlamaModel。191份MeSH/原356M/共享依赖原字节保护见parent_sources.json。仍本地Windows核心代码→用户GitHub→远程Linux资产执行，未自动git暂存commitpush、安装联网或实际提交GPU，无子agent。

默认原发布/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt，SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8锁定，完整strict继承Whisper/pooler、已训练Projector、SEP、32层LM/Norm并转FP32，只模型初始化，新建optimizer/scheduler/RNG。构造源码与MeSH母本逐字节相同。原生32×960、FF2560、15:5GQA、34111裁剪绑定词表保持；直接原LlamaModel和原Parameter对象，L1→…→L32→FinalNorm/head、物理逻辑均32，新增参数0，无循环/MeSH/memory/router/LoRA/gate/step/norm改造。完整360M配置和tokenizer随包，不下载基础权重；初始化共有参数与MeSH逐值相同。

同data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4全部1477384行，AudioMCQ direct570625/CoT149899，ReasonAQA MCQ348411/yesno6625/open333969/caption67855，保留原题选项gold与完整目标，不重合并筛选/时长审计。绑定本包独立文本索引，同原生lowercase/ASCII/prune和精确 answer: 、SEP/audio50/SEP/prompt/full目标/EOS0，PAD/EOS0按mask区分，仅目标/EOS监督。原生8192上下文，max_tokens=None，不套500/1024或截断。CPU核metadata/seal/文本，不stat/open/decode音频；正式训练SoundFileFP32→每声道16k→mono/首30秒右补480000→Whisper50。2epochs2954768曝光，严格8GPU×micro4×GA4=128，每轮11543/尾8，总23086。seed1234+epoch同randperm和逐rank窗口，无放回/补齐/丢尾或跨轮拼尾。loss同用户选定MeSH配方：每rank-local micro有效答案/EOS token均值，再平均实际micro次数与活跃rank；非全update统一token均值，空rank仅零loss同步占位、不计曝光。单最终出口CE，无辅助loss。

冻结Whisper/pooler且eval、SEP和绑定embed/head；训练Projector、全部LM32/FinalNorm。全FP32/noAMP/noTF32/noScaler/dropout0/noKV/noactivationcheckpoint。AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，Projector/LM矩阵WD.01，Norm/biasWD0，实际四具名组。共同起点1e-6、Projector峰3e-5/末3e-6、LM峰5e-5/末5e-6；全程ceil5%=1155线性warmup后cosine到23086，epoch2不重启。GA/DDP后统一globalclip1，非有限失败。共有初值/所有更新LR及WD/样本顺序/loss和曝光预算与MeSH对齐；32次与MeSH47次执行/28830新增参数的计算量不同，不称等FLOPs对照。

复用shared-first后台原字节staging，独立/dev/shm/samsone356m_nonloop_<token>一份供两轮，缺size仅节点补stat，raw+32GiB余量、源前后stat/目标大小/owner清理保持；完成后optimizer边界全rank统一切换。退出先停回收线程再清本私有目录。正式步前同作业最长序列actual micro4/GA4两临时更新覆盖已分配Adam moments显存，随后精确恢复模型/RNG并清临时optimizer，不消费正式步；OOM不自动改batch/精度或截断。

独立route samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1/schema452，完整模型/四组具名moments/nextLR/游标/各rank Python-NumPy-CPU-CUDA RNG及代码数据环境初始化合同。每1000及1155/11543/23086保存，留三关键点和最近2普通；仅本outer最新未完成同合同snapshot恢复，拒MeSH451/其他路线/错组-moment-LR。CPU绑定resume bytes/SHA，节点加载前后重核；metrics备份回退，不reset模型optimizer/RNG。每update日志CE/实际GBS/四LR/clip前后norm/读取模式，无router字段。最终要求两轮精确覆盖23086/2954768、冻结保持和最终model--step-23086完整重读逐值一致才training_report PASS/TRAINING_PASS。

最终16/16本地离线CPU/Gloo通过、0skip，主体118.715秒/含交付122.111秒，源码测试期稳定、191保护文件不变。覆盖原生32层对象与状态/直接前向逐位恒等、同MeSH全部共有初始tensor/23086次LR及WD/两轮排列分片及完整v4文本记录逐值一致；native32/34111全tokenizer与真实WAV、CoT>500保留、labels/SEP/EOS/因果/全部32层和Projector梯度/冻结；生产960-2560-15:5 meta库存无新增；BF16完整模型-only来源strict继承和错SHA拒绝（源构造为明确夹具）；独立microbatch均值梯度参考、真实双Gloo micro4/GA4和33行两轮含单真实样本空rank尾批，轮内/轮边界恢复时模型/四组AdamW/RNG精确一致，续训FP32容差内一致；最长探针精确恢复、staging/owner、实际BashCPU失败零提交/一次八卡提交/退出清理。小音频encoder/features、合成发布构造及conda-vc为明确夹具；未读生产权重/音频或执行CUDA-NCCL显存/吞吐/收敛。沙箱拒绝既有torchaudio读取后经本次命令批准仅本地沙箱外测试，未安装联网。报告audit_reports/samsone356m_nonloop_{validation,delivery}.json。

用户本地按本包sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_nonloop_baseline_3090.sh --check-args，再同入口不带check；CPU完整准入成功后一次vc提交。默认pdgpu3090/8GPU64CPU256G/单节点/原镜像/mellow_c8204d8/Transformers4.54.1。--preflight-only可只CPU。首次不传--resume-checkpoint，原发布权重/v4已默认；中断仅传本outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal、code/RSmol/log/samsone356m_nonloop_baseline和索引缓存。本条前插保留写入前RM全部原字节。

## 2026-12-18：交付Speech Stage2共享L14–28两遍与逐token标量gate

用户要求从既有run_samsone356m_speech_stage2_cot_3090.sh复制隔离，L14–28总共执行两遍，参考旧concat gate但改为当前Core输出经过Linear(hidden,1)+sigmoid的逐token gate，weight零/bias=-2，gate LR 1e-6→8e-5→4e-6；只读计划确认后授权实施并交付正式命令。新增code/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate及同名run_*_3090.sh，160份单遍Stage2/旧concat gate/Stage1/vendor/数据producer等母本原字节保护，parent_sources.json存SHA。仍本地Windows核心代码→用户GitHub→远程Linux权重/数据/GPU；无子agent、依赖安装联网、自动Git暂存commitpush或实际GPU提交。

32个物理层对象/Parameter保持，执行L1–13→(共享L14–28+gate)×2→L29–32→finalnorm/head，47次层调用/一次finalnorm。每遍输入x、当前Core输出u，g=sigmoid(Wu+b)为[B,T,1]广播960通道，h=g*u+(1-g)*x；两遍共用一个Linear960→1，第一遍也融合。仅新增961参数，W=0/b=-2，初始g≈0.119202922；不拼接旧输入、不detach/除2、不加中间CE/辅助loss/norm。继承权重保持不等于单遍初始前向恒等。原生RoPE/位置/因果mask保持，重复层不重复token位置。严格Transformers4.54.1，禁KV和activation checkpointing；生成显式完整前缀逐步重算，未来缓存必须区分47次逻辑调用，不能直接沿用32槽。

默认仍同Stage1 audio_last2最终/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_20261217_144141338917589/formal/checkpoints/model--step-3125.ckpt初始化，不从单遍Stage2训练结果开始。原发布356M构造源码与母本逐字节相同、SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8冻结参照保持；先原生构造并strict验证schema202/route/完整3125/cursor/来源recipe与库存/FP32有限值/冻结与tie，再逐值继承全部已学得Whisper2层/projector/LM/norm，最后才安装gate。仅模型初始化，新建Stage2 AdamW/schedule/RNG，不恢复Stage1训练状态。CPU→GPU绑定源和发布参考bytes/SHA。

沿用AURAL_prepared/samsone356m_cot_text_1024_v1及v1全部165395行=EmotionCOT17840/HumanSpeech_en27006/LIME120549，165276唯一FLAC/13505246495字节。输入精确小写think and respond. answer: （末空格），原生7tokens；原完整<think>reasoning</think><answer>response</answer>及EOS0目标IDs逐值保留，仅替换prompt。不增加special token，不输入instruction/transcript，不重分词/规范化/裁短目标；音频50+SEP2+prompt7+全target≤1024，复用metadata≤30秒检查，异常明确阻断。CPU只metadata/stat，不读Parquet/音频内容或重做全库时长审计。每轮全量seed1234+epoch shuffle，不重采样/丢尾/补样本；3epochs496185曝光，每轮1293/尾19，总3879，warmup194。

沿母本8GPU×micro2×GA8=GBS128，全FP32/noAMP/noTF32/noScaler/dropout0。projector/LM32含finalnorm主组1e-6→2e-5→2e-6；Whisper索引2/3含内部norm音频组1e-7→2e-6→2e-7；共享gate第三组1e-6→8e-5→4e-6，各自连续三轮ceil5%warmup+cosine不重启。Whisper卷积/位置/前两层/独立输出norm/pooler、SEP和绑定embed/head冻结。AdamW(.9,.95)/eps1e-8/WD.01含norm与bias及gate bias，全训练参数一次globalclip1。原native micro有效目标token均值→实际micro/活跃rank均值CE保持，无gate额外损失。

同八卡作业内先全量原字节staging到独立/dev/shm/samsone_speech356m_token_gate_<token>，源流/目标回读SHA、前后stat与块/inode/tmpfs/cgroup/32GiB余量检查保持，无tar；正常训练才SoundFile→16k→mono补30秒→Whisper，损坏或实际>30秒集体失败。原pdgpu3090/8GPU64CPU256G/镜像/mellow保持，每rank4解码线程下一window预取、owner/token退出清理。先真实labels/SEP/EOS/47轨迹/因果/每集最长micro2反向和全角色梯度探针，不step且fresh moments未分配；额外15层提高显存计算，不保证3090生产显存或自动改batch/精度。每update额外记录两遍各自有效token数/mean/std/min/max/小于.05和大于.95比例，跨rank/micro汇总，排pad及dummy；三LR/组梯度/clip/任务统计保持。

schema204/独立route保存完整模型含学得gate、三组具名moments/nextLR/游标及各rank Python-NumPy-CPU-CUDA RNG和来源数据代码环境合同，拒Stage1202和单遍Stage2203/错gate LR；同outer最新未完成快照full-resume不重置gate。500/1000/1293/1500/2000/2500/2586/3000/3500/3879保存留4。最终逐轮覆盖、3879/496185、冻结保持、最后checkpoint完整重读逐值一致才TRAINING_PASS。每集1条训练样本59位置无GT前缀greedy/EOS0/max256完整重算，记真实输出/标签闭合/预算，不强修，训练sanity非留出评测。

最终20/20本地离线CPU/Gloo通过，0skip，主体185.443秒/入口192.462秒；160保护文件不变，源码测试期身份稳定。独立scalar公式/当前输出输入/两次gate/47层与完整梯度参考、961生产宽度gate库存、参数对象与tied head保持；真实小native32+四层Whisper/34111 tokenizer/合成AURAL Parquet导出到FLAC文本索引与实际音频前端、完整CoT目标/1024与时长阻断；双Gloo生产GA8三轮含单真实样本空rank尾批、轮内及轮边界恢复模型/三组AdamW/RNG精确一致，续训FP32容差一致并核gate学得非零权重、每update gate token数与真实样本总长完全一致；真实无cache greedy对独立前缀参考、格式helper明确脚本化token；BashCPU失败零提交/一次八卡提交/退出清理通过。生产来源构造、小音频模块和conda-vc为明确夹具，未加载远程实际checkpoint或跑CUDA/NCCL/生产显存吞吐收敛。14份Python3.10语法、两Bash/README三块命令、357同步路径检查通过；沙箱Bash信号管道失败后获批仅本地沙箱外检查，未安装联网。

交付README、sync_files.txt、audit_reports/samsone356m_speech_stage2_l14_28x2_token_gate_{validation,delivery}.json。用户本地审阅git add --pathspec-from-file=code/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate/sync_files.txt后commitpush；远程RSLAM根git pull --ff-only，bash code/RSmol/run_samsone356m_speech_stage2_l14_28x2_token_gate_3090.sh，CPU准入后只提交1个八卡作业。--check-args纯预览，--preflight-only CPU不提交。首次不传--resume-checkpoint，默认已绑定Stage1；恢复仅新route原outer快照。独立outputs/RSmol/samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1/formal_<timestamp>/formal，最终model--step-3879.ckpt。此条前插保留写入前RM全部原字节。

## 2026-12-17：交付Samsone356M L14–28两遍五槽MeSH，原发布权重与完整v4两轮训练

用户先要求充分只读调研，确认从原发布Samsone356M开始、严格8GPU×micro4×GA4、沿旧356M的microbatch均值CE；随后授权复制隔离实施及交付正式命令。新增code/RSmol/samsone356m_mesh_l14_28x2与run_samsone356m_mesh_l14_28x2_3090.sh，组合356M原生构造/训练、旧五槽MeSH、SPRI非循环baseline v4数据/两轮控制流与分组LR/恢复；163份母本及共享依赖原字节保护（parent_sources.json）。仍Windows本地代码→用户GitHub→远程Linux资产执行，未自动暂存commitpush、安装升级、联网下载或实际提交生产GPU，无子agent。

默认/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt完整strict继承Whisper/pooler、已训练projector、SEP、LM并转FP32，发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8锁定；只模型初始化，不恢复旧optimizer/scheduler/RNG。保留原32×960、FF2560、15:5 GQA、34111绑定词表。先strict加载，再接管原层对象，不调用post_init重置旧权重。layers[0:13]→共享layers[13:28]两遍→layers[28:32]→FinalNorm/head，物理32/逻辑47。五槽[B,5,T,960]每forward重新初始化m0=Prelude前完整多模态h_emb，其余零；全部槽加性可写。pre两router query/value为Prelude输出；loop两router query为对应Core输入，write value为Core输出，read_final在第二次写后读再进Coda。六独立Linear960→5含bias，仅新增28830参数/12张量。weight全零；bias依次write_pre[0,5,0,0,0]、read_pre[0,4.8,-2.5,-2.5,-2.5]、write_0[0,0,5,0,0]、read_0[0,4.8,1.85,-2,-2]、write_1[0,0,0,5,0]、read_final[-.5,-.5,4,1.5,-.5]。无MoE/LoRA/额外Norm/gate/step embedding/中间CE，最终出口一次；同token原RoPE，不增加序列位置，两遍完整反传不除2。本次禁KV缓存，不包含增量47-slot KV评测实现。

直接复用已PASS的data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4全部1477384行：AudioMCQ direct570625/CoT149899，ReasonAQA MCQ348411/yesno6625/open333969/caption67855。目录名134m仅历史命名，绑定随包360M完整tokenizer/config建立独立文本索引；原manifest、题选项gold、完整CoT保持，不重新合并/筛选/时长审计。原生小写/ASCII/prune与精确 answer: ，SEP/audio50/SEP/prompt/full target/EOS0，只目标及EOS监督，EOS/PAD同0按mask区分。实际8192上下文，AudioLM max_tokens=None，不带旧500/1024限制，不截断。CPU只核封存metadata与文本；训练正常SoundFileFP32→16k→mono/首30秒右补→Whisper50。2epochs、2954768曝光，8×micro4×GA4=128，每轮11543/尾8，总23086；randperm(seed1234+epoch)无放回/补齐/丢尾或跨轮拼尾。按用户确认，loss是每rank-local micro有效目标token均值，再平均实际micro次数/活跃rank，非整个update全局token均值，无LB/z。

未指定项实施时已说明默认：FP32/noAMP/noTF32/noScaler/noactivationcheckpoint/dropout0，Whisper/pooler eval冻结、SEP和绑定embed-head冻结；projector/LM32含finalnorm/六routers从首步训练。AdamW(.9,.999)/eps1e-8/foreach与fusedFalse，projector与LM矩阵WD.01，Norm/bias及router全部WD0；DDP/GA后globalclip1，非有限失败。三类独立LR共同起点1e-6，峰projector3e-5/LM5e-5/router1e-4，末3e-6/5e-6/1e-5；为WD拆成五具名optimizer组。全程ceil5%=1155线性warmup后cosine至23086，epoch2不重启。shared-first后台原字节staging，缺size仅节点补stat，原字节+32GiB余量、源前后stat/目标size/owner清理；独立/dev/shm/samsone356m_mesh_<token>，完成后optimizer边界全rank切换，两轮共一份。节点最长保留样本真实micro4/GA4两临时更新覆盖Adam moments，之后精确恢复模型/RNG并清临时optimizer，不消费正式步；OOM不自动降batch/精度或截断。

新route samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/schema451，完整模型/五组具名moments/nextLR/游标/各rank Python-NumPy-CPU-CUDA RNG及代码数据环境来源合同；每1000及1155/11543/23086保存，保留三关键点与最近2普通。只本outer最新未完成同合同snapshot恢复；CPU绑定resume bytes/SHA、GPU加载前后重核，metrics备份回退，不reset routers。每update记录CE/实际GBS/五LR/裁剪前后norm/六router有效token均值概率熵/音频读取模式。最终两轮精确覆盖/23086/2954768、冻结保持和最终checkpoint重读逐值一致，training_report PASS/TRAINING_PASS才算训练完成。

最终15/15本地离线CPU/Gloo通过、0skip，主体183.341秒/含交付190.784秒，源码稳定、163保护文件不变。覆盖真实小宽native32/34111与完整tokenizer、独立五槽公式/query/输出/梯度参考、生产960/2560/15:5 meta库存28830新增、原生labels/SEP/EOS/47轨迹/因果和全部32层与六router梯度、真实WAV和v4 CoT>500、strict BF16模型-only来源继承/新optimizer及错来源拒绝、三LR端点/尾批、真实两Gloo rank的不同目标长度micro均值独立梯度参考与空rank尾批、GA4两轮轮内及轮边界恢复完整模型/Adam/RNG、最长探针精确恢复、staging/owner、实际Bash预览/CPU失败零提交/单次八卡提交/失败清理。首轮完整trainer测试抓到旧S2 verifier引用，已改本包v4 verifier并补CPU准入后完整复验通过。源构造/音频encoder/features/conda-vc为明确夹具，未读用户生产权重/音频或运行CUDA-NCCL显存吞吐/收敛；沙箱拒绝既有SoundFile读取后经本次命令批准仅本地沙箱外测试。audit_reports/samsone356m_mesh_validation.json与delivery.json记录边界。

用户本地按本包sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mesh_l14_28x2_3090.sh --check-args，再同入口不带check，CPU完整准入后一次vc提交。默认pdgpu3090/8GPU64CPU256G单节点/原镜像/mellow_c8204d8/Transformers4.54.1。可--preflight-only仅CPU。首次不传--resume-checkpoint，发布初始化已默认；中断恢复只传本outer/formal/checkpoints/model--step-STEP.ckpt。独立outputs/RSmol/<route>/formal_<timestamp>/formal与code/RSmol/log/samsone356m_mesh_l14_28x2，最终model--step-23086.ckpt。本条前插保留写入前RM全部原字节。

## 2026-12-17：交付隔离SPRI非循环baseline，同Stage1最终11543继续2epochs

用户要求补同数据/两轮非循环baseline，从同一/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2/formal_20261217_012050081194372/formal/checkpoints/model--step-11543.ckpt开始，先计划确认后授权复制隔离实现并交付正式提交命令。新增code/RSmol/samsone_spri_nonloop_baseline与run_samsone_spri_nonloop_baseline_3090.sh，主要从原samsone_spri_stage1复制，通用两轮driver/checkpoint/preflight/smoke/schedule参考已验证循环版；不引入循环架构。125份原Stage1/loop/eval/diagnostic/producer/vendor及两入口原字节保护，parent_sources.json记SHA，最终全保持。仍本地Windows核心代码→用户GitHub→远程Linux资产执行，无子agent、依赖安装升级、自动Git暂存commitpush或生产GPU提交。

固定native30单遍L1–30/物理逻辑均30，20个L6–25 Shared1/Routed4 Top2，不新增Norm/gate/step embedding/LoRA参数，原30KV结构不改。初始化复用既有schema42最终11543严格恢复，核recipe/geometry/完整FP32state/冻结值/tie/具名库存/原发布SHA；隔离MoE逐tensor复制训练后权重，不重SVD或reset Router/experts，短序列恢复前后logits逐位恒等；完整来源构造接口测试且JSON字符串路径先转Path。只模型初始化，CPU封存独立artifact，每tensor必须等于训练后源，不恢复来源optimizer/scheduler/RNG/游标；新五组AdamW从0建立。Stage1原发布ckpt仅架构/冻结参考，不覆盖训练后参数。

对齐循环版同一v4完整1477384行（AudioMCQ direct570625/CoT149899；ReasonAQA MCQ348411/yesno6625/open333969/caption67855），额外继续2epochs2954768曝光，8×micro4×GA4=GBS128，11543更新/轮尾8，共23086；相同randperm(seed1234+epoch)、无放回/重复补齐/丢尾或跨轮拼尾。原生小写/prune/精确 answer: /完整target CoT+EOS0、audio50和2SEP、mask区分EOS/PAD、8192实际上下文、不截断不套500，现成题选项/gold保持。CPU封存metadata+文本索引不stat/open/decode音频或全库时长审计，正常训练按需解码，不重生成清单。

FP32/noAMP/noTF32/noScaler/dropout0/noactivationcheckpoint；Whisper/pooler eval冻结、SEP和绑定embed-head冻结，其余Projector/LM Attention Norm FinalNorm denseFFN/Shared/Router/Routed GateUpDown从第1步全训练，不再前10%冻结或200步局部warmup。AdamW(.9,.999),eps1e-8,foreach/fusedFalse；五组原矩阵/Norm峰1e-5、routedDown/GateUp4e-5、Router8e-5；全组首1e-6，ceil5%1155warmup后cosine到23086的.1peak，epoch2不重启。矩阵WD.01、Norm/bias与Router0，DDP/GA后一次globalclip1，非有限直接失败。与loop的同名参数LR逐点相同，无adapter5e-5组。

Loss=全update跨rank/micro有效答案+EOS token全局均值CE+.01*mean20(LB)+.0001*mean20(z)；辅助在每rank-local micro内排pad/dummy后独立计算，再mean20调用及实际非空rank-micro，系数各乘一次。非循环mean20与循环mean40保持相同平均强度，不将调用数差异变为系数差异。每updateCE/raw加权aux/5LR/clip/吞吐显存读取模式；每10步路由20×4/熵；每100及首2/warmup/epoch边界/末步加权LB+z/CE梯度比和全部有效token跨rank/micro平方和Routed/Shared Fro比（零分母null）。无第二遍或门控指标。对照是等曝光/更新，不是等FLOPs。

独立/dev/shm/samsone_spri_nonloop_<token>复用shared-first后台raw staging，缺size节点补stat、容量+32GiB余量、源前后stat/目标大小/owner清理，完成后optimizer边界全rank切一份供两轮。默认pdgpu3090/8GPU64CPU256G单节点/原镜像/mellow_c8204d8/Transformers4.54.1。节点最长样本micro4/GA4两临时optimizer更新覆盖moments和诊断，之后逐值恢复模型/RNG清临时optimizer，不消费正式步数；OOM不自动改batch/精度或截断。新route samsone134m_spri4_nonloop_full_cot_fp32_2epochs_gbs128_lb0p01_v1/schema432，完整5组moments/nextLR/游标/各rank RNG，1000及1155/11543/23086保存，关键保留和最近2普通；拒Stage1schema42、loopschema431/错组/LR/moment及非最新恢复。同original outer续训，最终两轮精确覆盖和model--step-23086完整重读通过才PASS。

最终14/14本地离线CPU/Gloo、0skip，主体134.636秒/含交付135.674秒，4.54.1；源码稳定，125保护文件不变。实际schema42完整state通过既有restorer和发布构造夹具，核逐值/前向恒等/新optimizer空/无SVD；真实native30小宽34111及完整tokenizer/WAV/16k、独立mean20/分支/global梯度、5组update1全部训练/pad/dummy/完整CoT>500/生产576-1536-9:3 meta库存；与loop样本序/geometry/原组LR逐点/共有初始权重一致；真实两Gloo强制稀疏GA与单真实样本空rank尾批、两轮与epoch边界恢复模型及Adam在FP32容差内一致；最长探针精确恢复、staging/owner、真实Bash预览/CPU失败零提交/一次八卡提交均过。首轮仅meta库存断言漏算20个Router共46080参数，修正测试公式后完整通过，训练实现未因此变更。来源state/音频encoder/features/发布构造/conda-vc为明确夹具，未读用户实际远程生产checkpoint/音频、运行CUDA-NCCL显存/吞吐或收敛。沙箱临时目录/Bash限制经批准仅本地沙箱外测试，未安装联网。

用户本地按本包sync_files审阅commitpush，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone_spri_nonloop_baseline_3090.sh --check-args，再同入口不带check正式CPU准入后一次提交；可--preflight-only只CPU。新输出outputs/RSmol/samsone134m_spri4_nonloop_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_<timestamp>/formal，日志code/RSmol/log/samsone_spri_nonloop_baseline。--checkpoint默认已指定Stage1源；首次不传--resume-checkpoint，恢复仅本baseline outer的最新未完成snapshot。最终training_report PASS/complete_all_epochs_coverage/2954768曝光/23086及model--step-23086.ckpt。README及audit_reports/samsone_spri_nonloop_{validation,delivery}.json为交付证据。本条前插保留写入前最新RM全部原字节。

## 2026-12-17：交付Samsone356M Speech Stage2完整CoT+回复三轮训练，指定Stage1 step3125模型初始化

用户明确从/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_20261217_144141338917589/formal/checkpoints/model--step-3125.ckpt开始，使用LIME/HumanSpeech_en/EmotionCOT完整CoT及回复，固定prompt think and respond. answer: ，标签为<think>…</think><answer>…</answer>（纠正示例thnik拼写）。只读调研后用户通过两问确认3epochs、降低峰值主组1e-6→2e-5→2e-6/音频后两层1e-7→2e-6→2e-7；随后批准复制隔离实施并交付正式提交命令。本轮新增code/RSmol/samsone356m_speech_stage2_cot与run_samsone356m_speech_stage2_cot_3090.sh，从audio_last2母本复制训练/音频前端/私有staging/预取/双组恢复，独立source模型加载和AURAL索引。118份母本/共享vendor/旧producer文件原字节保护（本包parent_sources.json）。仍本地Windows→用户GitHub→远程Linux权重数据执行，无子agent、安装联网、自动Git暂存commitpush或实际生产GPU提交。

默认输入AURAL_prepared/samsone356m_cot_text_1024_v1与AURAL_prepared/v1，已真实远程完成165395行=EmotionCOT17840/HumanSpeech_en27006/LIME120549、唯一FLAC165276/13505246495字节（12.577741GiB）；旧日语回复排除1保持，不补回。新索引核metadata/seal/源绑定与tokenizer资产、样本唯一性、原完整目标结构及mask/EOS，保留原post_audio_tokens[prompt_tokens:]全部目标IDs不重分词/再次规范化，只替换prompt7tokens（原生pruned IDs13656,120,3048,30,2576,42,87）、重建mask/总长。instruction/transcript不进入模型，原instruction只溯源。完整CoT/四标签/回复/唯一EOS0都监督，输入audio50+两SEP+固定prompt/padding不监督；标签为原词表普通文本，不扩词表/embedding。按新prompt重算含音频总长1024，并用旧audio.duration metadata检查≤30秒；若新超限/时长异常则building/admission_report.json明确阻断，不静默过滤/裁剪或改变全量配额。CPU不解码/重切/读Parquet或重新音频时长审计，节点训练才按需解码。源音频只读，索引缓存独立。

Stage1模型来源验证schema202/audio_last2原route/完整step3125/cursor[1,0]/1epoch和原geometry/recipe/scheduler、contract自身checksum、具名可训练库存及完整FP32模型键/shape/finite/tie，冻结值对原发布模型逐值一致、来源frozen_sha匹配；strict加载后全部tensor逐值继承（含学得Whisper2层/projector/LM/norm），不回退发布值。发布base-checkpoint只用于原生32×960/MLP2560/15:5GQA/34111架构构造与冻结参照，初始化源码与母本逐字节相同，发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8硬锁；CPU→GPU同时绑定Stage1来源和base内容bytes/SHA，不用路径别名作内容身份，不扫描Stage1数据。完整torch.load载荷仍有I/O，但仅加载模型，不构造/恢复来源optimizer/moments/scheduler/RNG；Stage2新建AdamW与schedule/seed。Stage2 full-resume仅用于本阶段中断。

用户确认配方落实3epochs/8xmicro2xGA8=GBS128/FP32/noAMP/noTF32/noScaler/dropoutLayerDrop0/AdamW(.9,.95),eps1e-8,WD.01/统一globalclip1。Whisper只训练layers2/3含内部norm，其余音频conv/positions/前两层/独立输出norm/pooler和SEP/绑定embed-head冻结，projector+LM32含final norm全训练；冻结pool/norm仍传梯度。两组main/audio_last2连续跨3epoch warmup+cosine，主组首1e-6/峰2e-5/末2e-6，音频首1e-7/峰2e-6/末2e-7，比例0.1。每轮合并三数据集按seed+epoch确定性全shuffle，完整不重抽样/重配比、不丢/补尾19，1293更新/轮、总3879、ceil5%warmup194，总曝光496185（53520/81018/361647）。原生HF完整target CE沿母本microbatch有效目标token均值→实际micro/活跃rank均值；分数据集loss另按有效目标token汇总，不误称统一全GBS token均值。

同作业内先按唯一FLAC表SHA核源流/目标回读全复制到/dev/shm/samsone_speech356m_stage2_cot_<token>，预算含块/inode/tmpfs-cgroup及32GiB训练余量，8GPU/64CPU/256G/单节点/pdgpu-3090/原镜像/mellow_c8204d8保持，无tar。通过后同作业真实labels/SEP/EOS/因果probe和每集最长micro2反向梯度/显存探针，全部线程/预取和error-collective保持；freshAdamW moments未分配局限明确。每rank4解码线程下一window预取，SoundFileFP32→16k→mono/右补30秒→Whisper，损坏或实际>30秒显式失败，原资产不改。退出收线程后只按owner/token清理本私有副本。

Stage2 schema203/独立route完整保存全模型/两组具名moments/scheduler-next_lrs/epoch游标/各rank Python-NumPy-CPU-CUDA RNG/源Stage1及base身份/索引数据代码环境合同，拒schema202/错组/LR/冻结值等；仅本outer root最新未完成快照full-resume，metrics超快照前缀备份回退。保存500/1000/1293/1500/2000/2500/2586/3000/3500/3879，留最新4。每步日志主/分集loss-token-曝光、两组LR/梯度norm/全局裁剪前后、等待/计算/吞吐，每25步打印。最终3epoch精确覆盖、3879更新、冻结保持和最后完整checkpoint逐值重读通过才TRAINING_PASS/training_report PASS。最终每集1条训练样本自由生成诊断，只有59位置音频+固定prompt，不输入CoT/答案，greedy/EOS0/max_new_tokens256，记EOS/预算耗尽/原文/标签完整和解析回复；generation_sanity.json及report明确训练样本sanity非留出评测，未学会格式不伪造标签或把数值训练PASS当生成准确率。

最终15/15离线CPU通过、0skip、137.592秒，初轮10项也通过后增source构造集成/生成无目标泄漏/schema/Bash。真实合成AURAL Parquet→export→旧view→新index完整链、FLAC/SoundFile/Whisper前端、目标token逐值保持/固定prompt和1024边界、>30 metadata明确阻断；Stage1 fake已训练完整state源strict逐值继承/新optimizer，错误schema/路线/partial/冻结/tie/库存拒绝；native32小Llama+实际四层小Whisper完整CoT原生梯度、两Gloo rank生产GA8三轮/33行含单行空rank尾批，轮内step1与轮边界step2恢复前精确模型/两组AdamW和各rankRNG，续训model/moments在FP32 rtol1e-5/atol1e-8一致；Bash单次8GPU/CPU失败零提交/失败cleanup通过。生成helper用明确脚本化IDs验证无GT泄漏/标签闭合及不闭合，不称实际生成质量。118保护文件不变、源码测试期间稳定。未读取远程指定实际checkpoint、运行CUDA/NCCL八卡显存/吞吐或收敛；小模型/合成来源/conda-vc接口为明确夹具，既有torchaudioCPU ABI适配仅测试。报告audit_reports/samsone356m_speech_stage2_cot_{validation,delivery}.json，源码身份4c82723b6d04ec744507aa3f98e96020e033af2f742baad10fe54b57847f4865，Python3.10/两Bash/README及306路径sync检查通过。README首版一处示意行末空格已去掉，交付检查随后通过，不影响训练实现。

用户本地按本包sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_speech_stage2_cot_3090.sh即可CPU完整准入后只提交一次8卡。--check-args纯预览、--preflight-only仅CPU可选；首次不要把Stage1传给--resume-checkpoint，指定Stage1已是默认--checkpoint；--base-checkpoint默认发布参考；Stage2中断才传本outer/formal/checkpoints/model--step-STEP.ckpt。默认outputs/RSmol/samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1/formal_<timestamp>/formal，日志code/RSmol/log/samsone356m_speech_stage2_cot；无需先重跑旧音频准备。本条前插保留写入前最新全部RM历史原字节。


## 2026-12-17：交付隔离SPRI 5＋20×2＋5逐token门控双遍训练，完整v4继续2epochs

用户确认详细计划后授权实现及正式提交命令。从code/RSmol/samsone_spri_stage1和run_samsone_spri_stage1_3090.sh复制隔离为samsone_spri_loop_5_20x2_5及run_samsone_spri_loop_5_20x2_5_3090.sh，未修改原Stage1/正式评测/诊断/producer/vendor；本包parent_sources记录103保护文件SHA，最终全部原字节保持。仍Windows本地核心代码→用户GitHub→远程Linux生产资产/执行，未自动Git暂存commitpush、安装升级、联网下载资产或提交生产GPU；没有子agent。

固定继承用户Stage1 schema42完整v4最终11543（formal_20261217_012050081194372），复用既有严格模型恢复核完整state/recipe/geometry/发布SHA/冻结值/库存，来源stage1模型权重原值保持，不重新SVD、不重置专家Router，不恢复旧optimizer/scheduler/RNG。CPU构建并封存独立loop初始化artifact，新7组AdamW从update0开始。转换核gate_override=0且跳过step embedding时与来源logits逐位相同，默认小门输出finite并记录偏移。GPU从JSON读取的checkpoint字符串先转Path再调用恢复器，已回归。

L1–5→L6–25第一遍→共享L6–25第二遍→L26–30→FinalNorm/head，物理30/逻辑50，Shared1/Routed4/Top2不变。第二遍独立克隆训练后两Norm，逐物理层/逐token Attention和完整Shared+Routed残差增量各有标量sigmoid门，weight0/bias-3（约.0474259），入口step embedding零初始化；新增46696参数。完整两遍反向不detach，参数只登记一次。首版完整因果注意力和原序列真实RoPE，两遍不增加序列位置；推理支持50独立等长逻辑KV，严格physical→logical slot映射不改原layer_idx，不混合KV/LoRA/动态停机。pad query安全self且有效query屏蔽pad，各block/入口/final norm清pad，MoE排padding/dummy。每次调用即收集aux，禁止第二遍覆盖第一遍last；forward/异常及时清临时记录。

继续已PASS数据samsone134m_spri_stage1_full_single_reasonaqa_v4，1477384（AudioMCQ direct570625/完整CoT149899；ReasonAQA MCQ348411/yesno6625/open333969/caption67855）。2epochs2954768曝光；8×micro4×GA4=GBS128，每轮11543更新尾8，共23086。每轮randperm(seed1234+epoch)无放回/不补重复/不丢尾、不跨轮拼尾批；已有选项重排/gold和原生小写精确 answer: /完整目标+EOS0保持，actual8192上下文不截断，无500限制。CPU只核封存metadata和原生文本索引，不stat/open/decode音频或全库时长审计；正式训练正常按样本解码。

FP32/noAMP/noTF32/noGradScaler/dropout0/noactivation-checkpoint；Whisper/pooler eval冻结、SEP和绑定embed/head冻结，Projector及其余LM/Shared/Router/Routed所有GateUpDown/新adapter从update1全部训练，不再前10%冻结或局部200步。AdamW(.9,.999)/eps1e-8，七组峰值主干矩阵和norm1e-5/routedDown与GateUp4e-5/Router8e-5/adapter矩阵和非衰减5e-5；起点全1e-6，ceil5%全局1155warmup、连续cosine到23086的.1peak，epoch2不重启。矩阵WD.01，Router0、Norm/bias0、新step0。全局DDP/GA完成后一次clip1，非有限直接失败。CE最终出口一次按全部rank/micro答案+EOS token全局均值；LB.01和z.0001各rank-local micro排pad/dummy独立计算、mean40真实MoE调用后平均非空rank-micro，不按门值缩放、不给CE或共享梯度额外除2；无中间CE/门控奖励/一致性/蒸馏/GRPO。

每update记录CE/LBmean40/zmean40/两遍各mean20/加权值/七LR/clip/吞吐/显存/读取模式，路由2×20×4每10控制台。每100及首2/warmup/epoch边界/末步记录加权aux/CE梯度比、两遍Routed/Shared平方和Fro比、两门分布/关闭饱和/门后增量对残差比、Top2跨遍两个/一个/零重合和新专家比例，范围明确所有有效audio/SEP/prompt/answer。源探针labels/SEP/EOS/50轨迹/prefix与未来扰动因果检查保留FP32 rtol/atol1e-4。节点最长样本actual micro4/GA4执行两临时optimizer更新含Adam moments和诊断，随后精确恢复参数/RNG、清临时optimizer、不消费正式更新；不自动改batch/精度/截断。

复用shared-first后台raw staging，缺size只在节点补stat、容量+32GiB余量、源前后stat/目标大小/owner清理，独立/dev/shm/samsone_spri_loop_<token>一份供两轮使用，完成后optimizer边界全rank切换。原mellow_c8204d8/Transformers4.54.1/镜像、pdgpu3090单节点8GPU64CPU256G，可显式5090或增RAM。新schema431/route隔离旧state，完整7组库存/moments/nextLR/游标/每rank RNG，1000及1155/11543/23086保存，关键保留和最近2普通；拒旧schema42/换组/缺moment/错scheduler/非最新恢复，原outer root同合同精确续训。最终报告两轮完整覆盖及最终checkpoint重读逐值一致才TRAINING_PASS。

最终15/15离线CPU/Gloo、0skip，主体103.597秒/含交付107.977秒，4.54.1，源码全程稳定。真实native30小宽/34111和完整tokenizer/WAV/16k、独立第二遍矩阵/40loss与全局梯度参考、gate0恒等、eager/SDPA六步缓存及chunk/因果/pad/dummy、7组全参数梯度；生产576/1536/9:3 meta库存46696新增和真实短序列数值；真实双Gloo强制稀疏GA/单真实样本空rank尾批、两轮及epoch边界中断恢复模型和AdamW在FP32容差内一致；artifact原值保持/缓存/错误schema库存schedulermoments拒绝；准入无音频、完整CoT>500、最长探针精确恢复、raw staging/所有权、实际Bash预览和CPU失败零提交/单次八卡提交均通过。小音频encoder/features、生产构造及conda-vc为明确夹具；未实跑生产checkpoint/音频/CUDA-NCCL/3090显存吞吐或收敛。沙箱临时目录和Bash限制后经批准只在本地沙箱外测试，无依赖变更。

用户本地按新包sync_files审阅commitpush；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone_spri_loop_5_20x2_5_3090.sh --check-args，再同入口不带check正式一次提交。可--preflight-only只CPU。新输出outputs/RSmol/samsone134m_spri4_loop_5_20x2_5_full_cot_fp32_2epochs_gbs128_lb0p01_v1/formal_<timestamp>/formal；日志code/RSmol/log/samsone_spri_loop_5_20x2_5。最终model--step-23086.ckpt，training_report PASS/complete_all_epochs_coverage/2954768曝光。README和audit_reports/samsone_spri_loop_{validation,delivery}.json交付。非循环baseline本次不新增或启动。本条前插保留写入前RM历史全部字节。

## 2026-12-17：SPRI诊断改为当前节点CPU直跑，旧--submit不再调度

用户要求诊断直接在CPU/登录节点执行，不排GPU、不做staging。仅调整独立samsone_spri_stage1_diagnostics入口/README和对应测试，未改训练、MoE统计数学、正式评测、manifest或权重。默认device固定cpu、4线程，可--cpu-threads设置正整数；shell屏蔽CUDA可见设备并设OMP/MKL默认4。删除vc命令构造和subprocess提交分支；--submit保留为兼容参数，与不传相同直接在当前CPU执行，--check-args仍纯预览且vc_args=null。report及启动事件明确execution=local_cpu、scheduler_submission=false、staging_run=false。原checkpoint/真实初始化artifact核验、两集各8条和全部指标/一致性检查保持。

最终9/9离线本地CPU、0skip、主体3.226秒通过，新增默认/旧--submit/weights-only入口均只调用本地execute、禁止scheduler子进程及线程覆盖回归；原生30层/增量/实际分支参考/真实WAV与tokenizer/初始化绑定/生成不变等既有项全部通过。Python3.10、Bash/README命令、无ML预览及diff检查通过；训练和正式评测无差异。此前沙箱已阻止临时目录和Bash管道，本次经授权在沙箱外本地测试，未安装依赖、读取远程生产文件、自动git提交push或执行远程任务。

用户同步Git后，远程RSLAM根执行bash code/RSmol/samsone_spri_stage1_diagnostics/run.sh即可CPU直跑；原带--submit命令同样CPU直跑不再入队。--weights-only只比较权重；默认输出仍outputs/RSmol/samsone134m_spri_diagnostics/<timestamp>。该诊断尚未在用户生产checkpoint/音频上实际运行。本条前插保留旧RM全部字节。

## 2026-12-17：新增SPRI最终checkpoint独立分支/路由/初始化权重诊断

用户询问已有日志是否记录Routed/Shared输出范数比，以及能否对checkpoint少量ReasonAQA/MMAU记录路由和权重变化。核对现有metrics仅有路由熵/分配率及定期aux/CE梯度比，没有分支输出比、logits spread或权重漂移。新增独立code/RSmol/samsone_spri_stage1_diagnostics，未改训练、MoE前向、正式评测或manifest；仍本地Windows代码→用户GitHub→远程Linux权重/数据/执行，未自动git提交push或生产vc提交，未安装升级。

复用既有schema42最终11543严格模型恢复、原生FP32/noAMP/noTF32/batch1、音频/小写answer:处理、MMAU少样本reader和greedy/cache/max100/EOS0。默认ReasonAQA四视图各前2条teacher forcing完整目标，MMAU原序前8条自由生成，不全量音频审计/索引/staging或评分。仅对选中音频正常解码；每条另做无分支观察器前向/生成一致性校验。逐20层观察真实Shared和Top2实际加权专家输出，独立scratch聚合不改模型/路由/cache；不用总输出减Shared以免小残差相消。记录整体Fro比、token比值分布/近零分母、分支norm、每token router max-min、四专家softmax熵/归一熵/最大概率、assignment_share和token_selection_rate。按all/audio/SEP/prompt/answer_prediction及teacher-forced answer_input或decode_input分别统计，sample/dataset/ReasonAQA视图汇总，不把不同监督模式当同口径准确率。

权重比较从formal/attempt-*.json自动定位实际训练初始化model.pt和initialization.json，也允许显式--moe-initialization，核checkpoint中moe_initialization_seal和原发布SHA/完整artifact。逐320矩阵（Router20/Routed240/Shared60）记录||W-W0||/||W0||及初始/当前/绝对norm，按角色平方和汇总；Down对比实际残差初始化而非dense Down，不重SVD。缺artifact明确失败，不伪造基准；--skip-weight-drift可独立测激活。--weights-only --device cpu完全不读样本音频或创建推理模型。只写新的独立诊断目录，拒绝覆盖或写进资产/训练/正式评测输出。

最终8/8离线CPU、0skip、主体4.939秒通过；独立全专家矩阵参考/原生30层与KV增量/异常hook清理/零Shared分母；完整tokenizer+真实WAV/16k的teacher forcing，原生greedy少样本与汇总和参数不变；实际初始化artifact绑定/错误seal拒绝、权重基准/选择与纯预览单卡命令。小LM/音频encoder/features、生产构造与MMAU选择入口为明确夹具，未读远程生产权重/音频或运行CUDA。Python3.10语法、真实Bash和README命令语法、sync文件、无ML导入预览通过；沙箱阻止临时目录/Bash信号管道后经授权本地沙箱外测试，未改系统环境。

用户本地按本包sync_files审阅commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/samsone_spri_stage1_diagnostics/run.sh --weights-only --device cpu可先核权重；--submit --check-args纯预览，--submit提交一个3090/8CPU/32G任务，两集各8条。已分配GPU节点直接不传--submit。默认outputs/RSmol/samsone134m_spri_diagnostics/<timestamp>生成report.json/weight_drift.json/samples.jsonl/activation_summary.json；PASS只表示诊断完成。README详述指标、范围、artifact缺失与命令。本条前插保留原RM全部字节。

## 2026-12-17：交付Samsone134M SPRI Stage1最终11543的MMAU/MMAR/ADQA隔离评测

用户指定/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2/formal_20261217_012050081194372/formal/checkpoints/model--step-11543.ckpt，先只读调研原134M和成熟三项评测后，用户明确授权按该计划落实现并交付提交命令。新增code/RSmol/samsone_spri_stage1_eval和run_samsone_spri_stage1_eval_3090.sh，从samsone356m_twopass_option_orthograd_eval复制隔离三项data/benchmark/submit/preflight及原参考比较，再独立适配SPRI。原训练/评测/vendor/producer185份源码和资产原字节保持（本包parent_sources.json），未修改共享reader/scorer或原训练MoE前向。仍Windows本地代码→用户GitHub→远程Linux资产/执行，未自动Git暂存commit/push、安装升级、联网或提交生产GPU。

固定schema42/route/11543/cursor[1,0]/stageB/1epoch/FP32，完整recipe（LB.01/z.0001/20层均值）和1477384对应geometry、scheduler游标及训练合同自身checksum。发布原Samsone134M strict完整构造，再replace_ffns(initialize=False)安装L6-25 Shared1+Routed4 Top2并strict恢复完整训练state；核names/shape/dtype/finite、冻结encoder/pooler/SEP/tied embedding-head及checksum、五组具名参数库存、加载后逐值相同和原初始化SHA。只恢复模型，不构造optimizer/恢复moments-scheduler-RNG、不读训练清单或初始化artifact、不重SVD；历史训练code/data摘要只溯源，不要求等于当前评测源码，当前checkpoint/source/catalog/assets/native-prompt另绑定CPU到GPU及续跑。

评测实例局部MaskBridge保持原30层/30KV槽/native因果注意力：prefill MoE看完整有效query，增量或分块MoE只看当前query有效mask，attention保留完整历史mask。核query对应路由计数/20层MoE/30槽KV等长FP32独立内存/cache位置和原上下文，每forward、跨题和异常均清理mask/last/hooks。各token沿原Top2选中权重归一和Shared相加，无循环或批级路由重平衡，辅助loss不进入推理。每项首题实际多模态prefill+两增量对同权重无cache完整重算，FP32 rtol/atol1e-4、argmax一致；另有无观察器完整生成IDs/text/prompt/prefix相同，正常每题音频只编码一次，首题诊断额外调用。

严格沿用Samsone旧协议：FP32/batch1/seed1234/eval-inference_mode/noAMP/noTF32；SoundFile FP32→各声道16k→mono→首30秒/右补480000→Whisper50+两个learned SEP。原题原选项原序/编号、native小写ASCII规范化和精确 answer: ，无chat/额外CoT或只答字母指令/题面EOS/固定256。原公开Samsone API/HF greedy/beam1/cache/max100/EOS0/native token映射decode-strip；prefix+100须满足实际上下文，不套训练500、不截题。完整CoT训练不改变评测口径，报告eos/max100/empty计数，不临时抽取解释末尾答案。

MMAU完整1000按原Parquet物理序/官方ID文件优先否则原编码bytes；MMAR完整1000原metadata序/空槽保持，均原始回复交原官方evaluation.py，完整1000分母。原134M FP32成功参考默认outputs/RSmol/samsone134m_eval_fp32_v1/float32下三artifact，核PASS/完整覆盖/协议/metadata/scorer/ID顺序/prompt及编码音频内容；允许显式已有成功356M参考，不要求权重/prefix相同。ADQA原data/ADQA/eval.jsonl完整3000原JSONL序、2-5原槽/重复/空槽，沿用adqa_choice_exact_text_or_explicit_label_v3本地Top1非官方，完整正文优先/唯一native别名/原槽标签及匹配正文/音乐音名Unicode语义保持，解析不读GT，非法空答计错，CSV非法留空不猜答案；不依赖两项参考。

每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像和mellow_c8204d8/Transformers4.54.1。all只完整CPU模型加载一次并核三catalog/native-prompt，释放模型后才提交三个独立vc；模型失败零提交，单数据集/参考/提交失败隔离。check-args禁ML/不读资产；preflight-only CPU零vc。默认独立outputs/RSmol/samsone134m_spri_stage1_eval_fp32_step11543_v1/spri4_l6_25_full_cot/formal_20261217_012050081194372/step-11543/{mmau,mmar,adqa}；日志提交报告code/RSmol/log/samsone_spri_stage1_eval。保留run_config/input_catalog/raw_generations/progress/evaluation_report及官方或ADQA预测评分，逐题fsync/checksum、partial尾备份续跑、锁/身份冲突拒绝和完整不重生成。根相对路径+encoded SHA兼容挂载别名且保留根外绝对身份，变化仍拒绝。ADQA完整raw可仅CPU score，无模型音频ML。

最终完整离线CPU23/23通过、0skip，主体300.788秒/总307.280秒，Transformers4.54.1；之前4.57.6定向10项模型及11项pipeline也通过，随后新增576数值/库存与交付项再做最终完整复验。真实小native30/非零expert/eager-SDPA六增量及chunk/501前缀/独立显式Gate-Up-Down Top2参考/因果及错cache-mask拒绝/完整34111 BPE/真实WAV16k/公开HF EOS100和跨题异常清理；真实576宽9:3 GQA短序列与完整1536 FFN meta库存；实际schema42 payload及模型独立恢复/冻结绑定库存拒绝；真实5000合成reader/scorer/journal、13条ADQA中断再2987续跑、参考和挂载别名、单CPU三单卡提交/失败隔离、禁ML真实Bash预览/CPU重评分、Python3.10/Bash/README/sync检查通过。源码全程稳定，185旧文件保持。小audio/features、原发布构造接口、全题流程模型输出/生产资产准入和vc为明确夹具；未读取远程生产checkpoint、运行CUDA/真实准确率或提交GPU，不能把夹具分数称实测结果。沙箱拒读既有依赖后获准沙箱外CPU测试，未安装联网。

用户本地按新包sync_files审阅commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone_spri_stage1_eval_3090.sh all --check-args，再正式同入口all；或mmau/mmar/adqa分别提交，二选一。同命令重提补缺，单项失败仅重提该项。完成须三evaluation_report PASS和1000/1000/3000，MMAU/MMAR official PASS/reported_rows1000，ADQA scoring PASS/total3000；SUBMITTED不代表完成。README及audit_reports/samsone_spri_stage1_eval_{validation,delivery}.json为交付证据。本条前插保留写入前最新全部RM历史原字节。

## 2026-12-17：交付隔离Speech Stage1 Whisper后两层解冻版，双学习率与完整恢复

用户先要求计划并明确audio encoder后两层用1e-7→6e-6→6e-7、其余1e-6→6e-5→6e-6，已只读确认Whisper-tiny4block并提出仅layers.2/.3解冻（含内部norm）、独立输出layer_norm保持冻结；用户本轮批准复制隔离实施并交付提交命令。新增code/RSmol/samsone356m_speech_stage1_audio_last2与run_samsone356m_speech_stage1_audio_last2_3090.sh，从现有speech_stage1整包复制隔离，默认仍从原发布356M严格初始化而非冻结版训练结果。初始化源码与母本逐字节相同、发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8保持。母本/共享vendor/producer等100份既有文件原字节受保护，本包parent_sources.json留SHA；旧冻结版路线、原音频/文本准备不改。无子agent、安装联网、自动Git暂存commitpush或生产GPU提交。本地Windows代码→用户GitHub→远程Linux权重数据训练流程保持。

训练白名单精确为audio_lm.audio_encoder.encoder.encoder.layers.2./.3.与原projector+LM32/LM final norm，生产音频新增3548160参数。Whisper实际四层类型/长度硬检查；卷积、位置embedding、前两层、独立输出layer_norm/pooler继续冻结eval，后两层随train/eval切换；各层内部attention/FFN/bias/norm一起训练。设置HF functional dropout/activation/attention/LayerDrop全0，音频无gradient checkpointing。前两层输入和参数均无grad自然不建图，后两层到冻结输出norm/pooling仍保持反向，不detach或用整encoder no_grad；SEP/绑定embed-head保持冻结。FP32/noAMP/noTF32/AdamW(.9,.95)/eps1e-8/WD.01、dropout0和原生答案EOS CE保持，所有可训练参数两组合并一次全局clip1。

AdamW固定命名main和audio_last2两组，精确覆盖全部可训练参数且无重复遗漏。共同warmup/cosine时间轴，main首1e-6/峰6e-5/末6e-6，audio首1e-7/峰6e-6/末6e-7，全程比例0.1。生产8xmicro2xGA8=GBS128/1epoch400000/3125更新/157warmup保持，不自动减batch或降精度。训练逐组核当前LR、设置nextLR，记录两组LR与裁剪前后各组norm，首步role含audio_layer2/audio_layer3，完整冻结摘要排除这两层但继续核其它冻结值。新schema202/独立route保存完整两组库存/moments、next_lrs/scheduler、游标及各rank Python/NumPy/CPU/CUDA RNG，拒schema201/单组/组交换/漏moment/错误audioLR；同原outer root最新未完成快照恢复，不重置优化器和LR。保存500/1000/1500/2000/2500/3000/3125、留最新4，最终完整快照逐值重读才PASS。

仍只读复用data/SamsoneSpeech/stage1_400k_v3及stage1_audio_v1，400000曝光/381227唯一文件/31660770980字节（29.486391GiB），不用重跑audit/物化或重生成清单。新路线独立索引核双seal、完整token/mask/映射引用与stat，不在线规范化/重分词/重抽样，固定已混排顺序一遍，含音频总长1024/不截断。原SoundFileFP32→每声道16k→mono/右补30秒→Whisper，损坏或解码>30s明确失败。私有staging换成/dev/shm/samsone_speech356m_audio_last2_<token>，唯一原字节全复制/源与目标完整SHA/容量inode-cgroup+32GiB余量/全复制完才训练、每rank预取下一window保持，无tar；仅按精确root/token清理本作业副本。

同一次作业内新增每任务最长样本实际micro2反向探针，检查两音频层/projector/32层/final norm梯度并记录CUDA peak；只清grad、不step，不变模型/moments/LR，探针后精确恢复RNG。fresh moments未分配明确记录，不能声称探针涵盖AdamW/DDP全部显存，首次真实更新仍验证。因音频反向在pool前1500位置，不仅按新增参数估显存。新版本未来扰动因果probe改为与prefix一致FP32 rtol/atol1e-4避免CUDA逐位要求；首tokenargmax/labels/SEP/EOS/finite/32层轨迹保持，独立回归3.27e-5漂移通过、.01/NaN拒绝；未改旧冻结版探针或训练loss。

最终22/22本地离线CPU通过、0skip、151.23秒；首轮21项亦通过，最终只增加数值探针正负回归。真实生产Whisper4x384/FF1536/6heads/1500位置单样本前反向，验证前两层输出无图/后两层有图及新增参数3548160；小尺寸但真实四层Whisper+原生32层Llama/完整tokenizer/真实MP3-WAV重采样Whisper前端、封存audit-build-materialize-index/staging/所有权/缺空间/配额和mask1024，两个真实Gloo rank GA8/预取/合并clip/33行含单行空rank尾批，连续与step1中断恢复模型/两组AdamW逐值装载及精确各rank RNG、续训在FP32 rtol1e-5/atol1e-8内一致。真实Bash预览/单次8GPU64CPU256G/CPU失败零提交/失败cleanup测试通过，conda-vc接口与小LM/短音频位置为明确夹具。100保护文件不变、源码测试期间稳定。未运行发布生产权重、CUDA/NCCL8卡显存/吞吐或收敛，测试不冒充远程实跑。报告audit_reports/samsone356m_speech_stage1_audio_last2_{validation,delivery}.json，源码身份a60274d26e0c2d1be2dc41c9f5f619e8977d706b99fef036d215ab2b93da8881。

用户本地按新包sync_files（282路径）审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_speech_stage1_audio_last2_3090.sh，CPU准入通过后单次vc正式作业。可选--check-args纯预览、--preflight-only只CPU；本路线--resume-checkpoint原outer/formal/checkpoints/model--step-STEP.ckpt恢复，首次不传旧冻结版checkpoint。默认outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_<timestamp>/formal，日志code/RSmol/log/samsone356m_speech_stage1_audio_last2；最终需training_report PASS/TRAINING_PASS。资源继续pdgpu-3090/8GPU/64CPU/256G/单节点/原镜像/mellow_c8204d8，Stage2继续再议。本条仅前插保留写入前最新全部历史原字节。


## 2026-12-17：修正SPRI Stage1 CUDA因果探针零容差误判，23项本地CPU/Gloo通过

用户回传旧作业在source probes阶段失败：rank0 future perturbation前缀logits零容差比较最大绝对差3.266334533691406e-5，93.5%元素非逐位相同，错误经collective通知8rank退出；后台raw copy当时15488/413229。该阶段早于正式optimizer更新，NCCL Destroy和其余rank报错是集体退出，不能将此日志当作DDP死锁或音频映射错误。当前v4版也保留同一rtol=0/atol=0检查，前轮仅核查确认，用户本轮明确授权修正并交付重新提交命令。

仅改现有samsone_spri_stage1/model.py数值探针、测试、README和sync_files，不改数据、MoE前向、loss、训练参数或launcher入口。统一prefix-vs-full和future-perturbation为FP32 rtol=1e-4/atol=1e-4，比较前核shape/FP32/finite。数学上的因果独立不要求CUDA逐位相同；改变未来token可能改变专家dispatch大小和GEMM核形状。日志的小幅误差与此相符，单凭该日志不证明真实未来泄漏。

新增小helper记录每项比较的compared_logits、max_absolute_error和max_tolerance_fraction=error/(atol+rtol*abs(reference))，成功时比例不超过1。source_probe结果逐样本logit_comparisons自动进入已有SOURCE_PROBE_PASS控制台及formal/config_audit.json/source_probes；超阈值报错含具体check名和数值。NaN/Inf、超容差差异、首答案token argmax变化仍失败，labels/SEP/EOS及30层轨迹检查保留，没有删除因果性验证。

新增3项有正负样本的回归：近零logits上的用户3.27e-5漂移旧零容差失败、新容差通过；明确较大前缀变化和NaN/Inf拒绝；真实native30 forward hook仅在未来扰动前向注入小漂移可过、大变化被拒；另构造容差内近并列top1改变，确认首token argmax守卫仍拒绝。最终完整23/23离线CPU、0skip、157.96秒，源码测试期间稳定，保护母本及producer/filter/merge41文件原字节保持。包含真实双进程Gloo稀疏专家/GA/空rank尾批和跨解冻恢复模型及AdamW逐值对照、v4六视图/完整CoT/上下文及staging回归。Windows沙箱拒读已有依赖后经授权沙箱外测试，未安装升级、联网、读取远程生产资产或实际运行CUDA/NCCL/提交GPU。新报告audit_reports/samsone_spri_stage1_probe_fix_{validation,delivery}.json，此前v3/v4报告保留历史。

本地用户按现有sync_files审阅commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone_spri_stage1_3090.sh --check-args，再正式同命令去掉--check-args。此前失败在正式更新前，本次直接新作业，不带--resume-checkpoint、不复用旧admission或失败非空output。入口自动用当前源码重建准入身份/缓存并建新时间戳输出；无需重生成manifest或做音频时长审计。数据仍1477384完整v4、LB.01/z.0001、FP32/8xmicro4xGA4、11543更新，正式节点自动执行修正探针再训练。尚未验证用户远程CUDA实跑，不能声称八卡训练已完成。本条前插保留此前全部历史原字节。

## 2026-12-17：原入口适配SPRI Stage1完整v4监督及LB 1e-2，本地20项CPU/DDP通过

用户授权直接修改code/RSmol/run_samsone_spri_stage1_3090.sh及现有samsone_spri_stage1实现，不另建训练目录。默认读取已远程PASS的data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4，1477384条：AudioMCQ直接答案570625、完整原CoT149899；ReasonAQA MCQ348411、yes/no6625、开放问答333969、caption67855。普通ReasonAQA沿用已重排的题面/gold，直接答案与CoT各保留，不重合并、不按正文去重、不改现成manifest或producer。LB系数改.01，z仍.0001，均先mean20再乘一次。CE保持整个update全部rank/GA有效答案加EOS token全局均值；aux仍rank-local micro独立排padding/dummy后mean20，再平均实际非空rank-micro。

v4直接封存metadata准入，不回放v2/v3或历史源JSON/TSV；训练必需的token索引对全部视图正常原生分词，有旧text audit的逐值核验，新恢复完整CoT/open/caption允许无旧audit。使用原生小写规范化、精确 answer: 前缀、完整目标及EOS0。移除旧500总长限制，按实际LM config.max_position_embeddings准入；超过上下文携sample_key显式失败，无截断/跳行/长度过滤，无另行音频或时长审计。索引包含实际context并与CPU和节点模型检查相同；最长样本仍用于同一节点的A/B显存梯度探针，完整恢复状态不消费正式更新。

CPU准入不stat/open/decode音频，audio_inventory.saved_stat允许null，不伪造完整staging预算。仅用已知大小计算预算下界并明确打印pending；节点staging时对缺失的唯一路径取文件size/mtime，补齐后检查实际tmpfs/cgroup容量和32GiB余量，再原字节复制。保持shared-first后台复制、全复制完optimizer边界全卡切tmpfs、源前后stat/目标大小/owner清理，无音频时长检查或音频再物化。节点私有staging_plan.json记录完整大小和补size文件数。

其余架构、初始化、FP32、冻结、AdamW和分组LR、梯度裁剪、DDP固定参数集及GateUp阶段A grad=None策略保持。1epoch/8xmicro4xGA4=GBS128，重算11543更新、尾8每rank1条、578全局warmup、前1154更新GateUp不更新；第1155-1354次200点局部预热，1355起跟全局expert曲线。主干/专家/Router峰值1e-5/4e-5/8e-5，首1e-6，末.1peak。梯度比值每100及1/2/1154/1155/1354/1355/11543，完整20x4路由份额保持，日志显式记录LB/z系数。新route samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2和schema42隔离旧索引/优化器/输出；v3/schema41拒绝恢复，新作业从原发布134M初始化。

最终本地20/20离线CPU、0skip、102.26秒，测试期间源码身份稳定，母本16及原训练/producer/filter/merge共41份受保护文件原字节保持。真实v2-v3-v4六视图封存、官方tokenizer及合成WAV/16k预处理；大于500 token完整CoT原生30层前向/padding/EOS、超上下文失败不改manifest；无父清单/无音频open-stat索引；缺size staging/容量/owner；.01 LB全局CE及独立梯度比值；两个真实Gloo进程强制稀疏路由、GA及空rank尾批；12更新连续对比step1跨解冻恢复，模型和AdamW逐值一致；schema41拒绝、A/B探针精确恢复；实际Bash预览/只CPU零提交/单次八卡资源/CPU失败零提交通过。音频encoder/features和conda-vc为明确夹具，Windows音频ABI适配仅测试。未运行生产权重/音频全库/CUDA-NCCL/八卡显存吞吐或收敛，未自动git暂存commit/push、安装依赖或真实提交GPU。验收及交付在audit_reports/samsone_spri_stage1_v4_{validation,delivery}.json，旧v3报告保留。

用户本地依本包sync_files审阅commit/push；远程RSLAM根git pull --ff-only，然后bash code/RSmol/run_samsone_spri_stage1_3090.sh --check-args及正式同命令去掉--check-args。可选--preflight-only（不提交）、--queue pdgpu-5090、--memory-gib；不需再运行manifest合并或音频审计。默认新route outputs下formal_RUN/formal，恢复只用同一新合同最新未完成schema42。最终需training_report PASS、11543步/1477384完整单轮覆盖及model--step-11543.ckpt重读一致。README已更新。本条前插保留写入前全部历史原字节。

## 2026-12-17：用户回传完整SPRI Stage1 v4远程合并PASS，1477384行

用户实际回传SPRI_S1_MERGE_PASS，输出/mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4：rows1477384、excluded108、duplicate_merge_rows0。实际视图为AudioMCQ CoT149899、直接答案570625（合720524）；ReasonAQA caption67855、开放问答333969、MCQ348411、yes/no6625（合756860）。新增回来的87条AudioMCQ实际为直接答案65＋CoT22；开放问答/caption合401824，现成选择题重排与答案对应保持，CoT使用完整原始监督。

此次PASS是完整原始行覆盖、metadata映射与合并封存成功，明确audio_content_read=false/audio_stat_run=false/audio_length_audit=NOT_RUN_BY_REQUEST/tokenization=NOT_RUN_BY_REQUEST/decode_status=NOT_CHECKED/length_filter_applied=false/truncated_rows0/waveform_processing=NOT_RUN。用户明确不需要重新音频或长度审计，不能要求重跑或将本次metadata通过说成音频可解码、八卡显存或训练已通过。

当前已有MoE训练实现仍锁旧v3/925596/MCQ-only/500上限与7232更新，尚未适配v4完整开放回答/CoT。本轮仅登记远程成功，不修改训练器/loss，不自行提交GPU。若保持1epoch/GBS128，新数据11543更新/尾8，ceil5%warmup578、floor10%前段1154，GateUp第1155–1354次200步预热；这只是按原几何计算，后续实际训练合同和辅助系数仍待用户明确。v4数据生成完成，无需重复合并。

## 2026-12-17：SPRI Stage1恢复完整ReasonAQA/AudioMCQ监督，交付仅metadata合并v4工具

用户最新明确：回到历史完整ReasonAQA＋AudioMCQ，只去掉双音频ReasonAQA，其余全部保留；AudioMCQ恢复原始完整CoT监督，直接答案/CoT同题不算需要去重；普通ReasonAQA选择题继续复用已完成的重排。用户本轮授权仅落新manifest合并实现及执行命令，明确不需要音频长度或其它长度审计、直接合并，覆盖此前提议的token长度审计。尚未授权本轮修改训练器/辅助loss配方，旧v3/925596训练路线保持。

新增独立code/RSmol/samsone_spri_stage1_manifest_merge与merge_samsone_spri_stage1_manifest.sh。以v2 provenance完整1477492原始行覆盖作唯一驱动，逐条核原始行号/原文SHA、train/excluded覆盖；非CoT既有记录精确关联v3，保留925596行input/answer/choices/gold/shuffle/text_audit；v2已保留的149877 CoT从original_metadata.answer恢复完整原文，清掉不匹配的直接答案token审计；补回401824 ReasonAQA开放问答/caption、87先前通用双音频规则排除的AudioMCQ，只排108双音频ReasonAQA，预期1477384。原始同内容不同历史行仍保留，不按音频ID/正文去重；每条原始行只写一次，避免拼接多个重叠全集引入重复。AudioMCQ原结构化choices/gold保留。

默认输入已PASS的samsone134m_spri_stage1_mcq_single_v2和samsone134m_spri_stage1_mcq_single_no_cot_v3；只读取两者封存metadata及v2绑定的原成功resolved_paths.tsv，不重读历史原JSON，不访问/stat/hash/解码/复制音频，不导入ML/tokenizer或做音频/文本token长度检查，不套500限制、不截CoT或开放答案、不重新shuffle。新增原录音引用从成功TSV精确取path，缺失/冲突指出source_row_index并阻断发布，不跳行。已有音频stat只继承；无旧stat的新增路径metadata-only保留，audio_inventory.saved_stat=null，总音频bytes不完整时report.unique_audio_bytes=null，不编造完整staging预算。已知hpc/cloudstorfs双挂载仅字符串归一，不为比较路径访问音频。

输出独立data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4，格式samsone134m_spri_stage1_full_single_reasonaqa_original_cot_v4；train/uint64(N+1)offsets、逐行音频map/TSV、完整原行provenance、仅Reason双音频excluded、空issues、唯一路径audio_inventory、分来源/视图/合并操作dataset_report和最后SHA seal。预期row1477384/excluded108/duplicate_merge_rows0，计数不符不发布。原v2/v3及训练代码不修改；新格式尚不能给旧锁MCQ-only/925596/500的训练器直接换路径用。新训练数量、长目标适配和lambda校准后续再定。

最终10/10本地离线CPU、0skip、14.99秒；受保护旧训练/producer/filter文件原字节保持，源码测试期间稳定。真实原producer生成合成v2/v3，长达数万字符原open/CoT恢复且不截断；重排/gold/token摘要保持，原始行全覆盖与direct/CoT各保留，metadata映射缺失阻断，原历史JSON/原音频不存在仍可合并，不访问原音频open/stat；重复输入/重封重复输出及伪造报告检出，锁/未知输出/只读复用和真实CLI禁ML/tokenizer通过。未运行远程生产合并、未安装升级/联网、未git暂存commit/push/提交GPU；仅使用既有tokenizers构造测试父夹具，合并分支不调用分词。验收报告audit_reports/samsone_spri_stage1_manifest_merge_validation.json。

用户本地按新包sync_files审阅提交push，远程RSLAM根git pull --ff-only后bash code/RSmol/merge_samsone_spri_stage1_manifest.sh即可。--check-args纯预览；--verify-only可选完整metadata重放，不要求成功后再跑；同命令重跑只读复用不追加。可显式--v2-dir/--v3-dir/--output-dir使用mnt别名，原TSV若移动用--historical-audit且内容SHA须同v2绑定。成功事件SPRI_S1_MERGE_PASS，需回传实际生产报告后才记远程完成。此次RM前插保留写入前最新全部历史原字节。

## 2026-12-16：Samsone134M SPRI-4 Stage1 独立训练实现与CPU/DDP验收完成

用户回传正式v3过滤SPRI_S1_FILTER_PASS：data/Mizar/samsone134m_spri_stage1_mcq_single_no_cot_v3共925596，AudioMCQ原直接答案570560、ReasonAQA MCQ348411、yes/no6625，全部149877 CoT来源行已剔除；仅metadata，未重新stat/读取/解码音频。其余题面、选项、gold与旧token审计保持。用户已确认最终计划并授权复制隔离实施、交付正式提交命令。

新增code/RSmol/samsone_spri_stage1和run_samsone_spri_stage1_3090.sh，主要复制samsone_s2_full_finetune并独立修改；母本16文件原字节摘要在parent_sources.json，本地验收保护均通过。原v2/v3 producer、旧训练和vendor未修改。仍本地Windows核心代码→用户GitHub→远程Linux权重/数据/训练；没有安装升级依赖、自动git暂存commit/push或实际提交GPU。

严格完整原发布134M初始化后，30层576宽/1536 FFN/9:3 GQA/34111绑定词表；L6–25逐层Shared1＋Routed4 Top2，Shared复制dense，routed Gate/Up复制，Down用FP64 SVD连续两谱组各288方向/两个expert，rho1e-3/分母1e-12/缩放后噪声std1e-5，Router std1e-3，初始化artifact最终FP32并封存实际范数/输出偏差。CPU一次转换，各rank恢复完整artifact，不各自SVD。无循环、缩窄expert或LoRA。全FP32/noAMP/noTF32/noScaler/无activation checkpoint，dropout全0；冻结eval音频encoder/pooler、SEP与绑定embed/head，训练projector及LM主干。

单epoch/seed1234/8×micro4×GA4=GBS128，总7232更新，尾28不补不丢。前723步Router/Down/Projector/主干含Shared更新；Gate/Up保留固定DDP注册集，同步后grad=None，保证无更新/WD/Adam状态。第724步开始，Gate/Up Adam step1，200个线性点从1e-6到第923步当时专家cosine约3.9410924e-5，再跟随全局曲线。全局362 warmup首1e-6→主干1e-5/专家4e-5/Router8e-5峰值，cosine末分别1e-6/4e-6/8e-6；AdamW(.9,.999)/eps1e-8，主干矩阵WD.01/Norm-bias0、routed.01、Router0，GA/DDP后统一clip1，非finite失败。

序列复用原生空pretext/SEP/audio50/SEP/小写规范化题面choices＋精确 answer: /分别编码完整答案＋EOS0，500总长不截断，EOS/PAD同0按mask判断。音频沿母本单原录音SoundFile/16k/mono/前30秒或右补480000/Whisper50。CPU一次token索引逐条核v3已保存长度/ID摘要，训练不在线分词。CE为整个update所有rank/GA有效答案＋EOS token全局均值；aux各rank-local micro独立完整有效mask算LB/z（含audio/SEP/prompt/答案/EOS，排padding/dummy），先mean20层再平均实际非空rank-micro；系数LB.002/z.0001只乘一次。未选中expert dummy单token前向乘零，空rank另保留Router零依赖；各rank同步次数一致。

继承shared-first后台原字节tmpfs staging，唯一音频保存bytes＋32GiB余量准入，整库复制完optimizer边界全卡切换；源stat/目标大小/owner清理保持。默认8×pdgpu-3090/64CPU/256G/1node原镜像与mellow_c8204d8，可显式--queue pdgpu-5090、--memory-gib增RAM，不自动变micro/精度。新作业正式更新前用最长保留序列重复到实际micro/GA做A/B显存梯度探针，再精确恢复模型/RNG/清空临时optimizer，formal_updates_consumed=0，resume核已有同合同node_smoke成功记录。

每更新JSONL持久化CE/raw加权LB-z/LR/clip前后norm/吞吐读取模式，控制台每10步打印完整20×4路由assignment占比(count/2N，均衡25%)和熵；每100及1/2/723/724/923/924/7232记录全部实际更新参数与Router单独的加权aux/CE梯度范数比。诊断同一已解码update在no_sync内额外CE backward并显式allreduce，再以正常DDP总梯度减CE得到aux，裁剪前统计；不用autograd.grad处理DDP参数，恢复RNG/不推进状态/不重复路由计数。schema41保存全模型/具名五组AdamW/局部GateUp步数/next LRs/阶段/各rank RNG/数据游标/完整合同；每1000及723/923/7232，关键保留、普通最近2份，metrics尾部先备份后恢复。

最终本地15/15离线CPU、0skip、129.23秒，源码全程稳定。真实native30宽16/完整34111头与官方BPE、合成可解码WAV及16k预处理、v2→v3封存与token摘要、一次SVD artifact/损坏检测；生产576/1536/30 meta库存；独立损失/梯度/clip/phaseA零Adam及phaseB首次状态；真实两Gloo进程强制rank/micro不同稀疏专家、GA末micro未选中和单真实样本空rank尾批，对照独立全局CE/aux梯度与比值；完整12步连续/step1跨解冻恢复模型和AdamW逐值相同；A/B节点探针精确恢复状态/RNG；staging原字节/缺空间/owner，实际Bash预览、只CPU零提交、一次8GPU资源和CPU失败零提交均通过。音频encoder/features与conda/vc为明确夹具，Windows既有音频ABI适配仅测试。生产checkpoint/音频库、CUDA/NCCL/8卡显存吞吐和收敛尚未运行，不声称远程训练PASS。

用户按新包sync_files审阅提交push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone_spri_stage1_3090.sh --check-args、正式同命令去掉--check-args。可先--preflight-only准备CPU缓存不提交；正式默认外层outputs/RSmol/samsone134m_spri4_l6_25_fp32_1epoch_gbs128_v1/formal_RUN。恢复--resume-checkpoint实际最新未完成文件。最终formal/training_report.json必须PASS、7232更新、925596曝光和one_epoch coverage，最终model--step-7232.ckpt。详细README及audit_reports/samsone_spri_stage1_{validation,delivery}.json。本次RM前插保留写入前最新历史全部原字节。

## 2026-12-16：交付隔离Samsone356M Speech Stage1训练，节点全量staging＋FP32八卡GBS128一轮

用户授权按上一轮计划复制隔离已有训练器并交付实现/提交命令；最新文字“345M”按此前持续明确且已核模型配置的356M处理，开工已说明。新增code/RSmol/samsone356m_speech_stage1与run_samsone356m_speech_stage1_3090.sh，从原samsone356m_s2_full_finetune复制初始化/32层wrapper/DDP/完整恢复/提交设施后独立修改，旧训练、Stage1准入/repair/audio物化和AURAL工具82份文件原字节保持，保护摘要本包parent_sources.json。没有子agent/安装联网/自动Git暂存commitpush/实际生产GPU提交；本地Windows→用户GitHub→远程Linux生产权重数据流程保持。

固定发布Samsone356M完整strict继承，原32×960/MLP2560/15:5GQA/34111pruned vocab；initialization.py与母本逐字节相同，CPU准入额外锁发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8。全FP32/noAMP/noTF32/noScaler继承母本，8×micro2×GA8=GBS128，单epoch400000/3125更新/157warmup；实际首更新1e-6→warmup末6e-5→cosine末更新6e-6，AdamW(.9,.95)/eps1e-8/WD.01单组含normbias，dropout全部0。冻结Whisper/pooler并eval、SEP/绑定embedding-head，训练projector/全部32层/final norm，所有GA+DDP结束有限梯度检查后统一全局clip1再step，记录前后norm。原生HF答案+EOS shifted CE不改变，microbatch有效目标token均值→实际microbatch均值→活跃rank均值；分任务监控另按有效目标token汇总。

CPU源校验只读stage1_400k_v3与stage1_audio_v1双manifest/所有metadataSHA/根绑定，流式逐行关联train与train_audio的row/draw/candidate/audio，SQLite核完整原audio描述、唯一file/staging路径和引用计数，直接复用已有lowercase prompt/target tokenIDs/mask，不在线清洗/重分词/抽样。生产preflight要求SWBD240000+Para120000+Daily40000且总400000；检查完整EOS0/连续答案mask/总长1024，不截断，不把original监督。固定已混排顺序完整一遍，不再randperm；mmap+u64索引独立缓存，原数据封存产物不改。CPU准入验证音频stat，不再次解码/物化全库；源内容身份跨/hpc_stor03与/mnt/cloudstorfs别名按bytes/SHA，stat不锁device/inode。

同一8GPU作业内rank0先按唯一staging文件有界4I/O线程完整复制381227文件31660770980字节到/dev/shm/samsone_speech356m_<job-token>，源流SHA＋目标回读SHA/源前后stat全核，通过后所有rank读取local才探针/更新。预算含按文件分配块上界、目录metadata余量、inode及cgroup内存并保留32GiB训练空间，申请64CPU/256G/8GPU/1node/pdgpu-3090，沿用原镜像/mellow_c8204d8；NCCL组timeout6h容纳共享存储慢复制，复制不生成tar。生产按需SoundFileFP32→每声道16k→mono/右补30秒→Whisper；实际解码>30秒/损坏带draw/task/row/path全rank失败，不静默裁掉或跳样本。每rank4CPU线程、最多预取下一更新窗口，与GPU重叠；异常主线程collective汇报，退出先收线程再按精确root/token清理，仅私有节点副本。三任务首样本及各自最长序列做真实原生labels/SEP/EOS/因果/32层探针，首真实更新全角色梯度核验，不另提GPU smoke。

完整schema201 checkpoint保存发布继承模型/具名AdamW moments/scheduler/游标/各rank Python-NumPy-CPU-CUDA RNG/完整recipe-data-audio-index-code-assets-env身份，500/1000/1500/2000/2500/3000/3125保存，保留最新4份。仅同原outer root最新完整未完成快照可恢复，CPU还锁resume文件SHA，GPU加载前后核；metrics超checkpoint前缀先备份回退，不重置优化器/LR/顺序/RNG。每步metrics含主loss、分任务loss/token/行数、LR/裁剪前后norm/是否clip/数据等待/计算/吞吐/local模式，每25步打印；最终精确覆盖、冻结不变与完整末checkpoint逐值重读一致才写training_report PASS/输出TRAINING_PASS。Stage2仍再议。

最终15/15离线CPU、0skip、92.12秒通过。真实合成audit/build/materialize封存输入和实际MP3/WAV/SoundFile重采样/Whisper前端，native宽16但真实32层/projector FP32反向/所有角色梯度/因果，1024边界与坏mask/大小写/EOS拒绝、token逐值顺序保持、独立音频SHA/staging所有权/缺空间和同stat改内容检出、错误配额在权重前阻断、checkpoint schema/路线/cursor/LR/frozen篡改拒绝；两个真实Gloo CPUrank执行生产GA8/预取/staging/clip/完整loop，33样本=32+单行空rank尾批，连续与中断1步恢复对照；DDP前模型/AdamW和RNG逐值恢复，续训模型/moments在FP32 rtol1e-5/atol1e-8一致。真实Bash预览/8GPU单次vc/CPU失败零提交/失败cleanup通过，conda-vc-CUDA接口为明确夹具。首轮10项已过，最终扩至15，无伪装生产checkpoint/8GPU显存/收敛已测。测试仅适配本地既有torchaudioCPU ABI，生产无适配。验收和交付报告保存audit_reports/samsone356m_speech_stage1_{validation,delivery}.json。

本地用户按本包sync_files.txt审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_speech_stage1_3090.sh，CPU预检成功只提交1作业；--check-args纯预览、--preflight-only CPU无GPU，--resume-checkpoint原outer/formal/checkpoints/model--step-STEP.ckpt恢复。默认outputs/RSmol/samsone356m_speech_stage1_fp32_epoch1_gbs128_v1/formal_<timestamp>/formal，日志code/RSmol/log/samsone356m_speech_stage1。原生产数据已READY不必重跑旧audit/materialize。RM本次只前插且保留写入前全部历史原字节。


## Stage1远程短音频物化READY：381227唯一文件，31660770980字节，下一步训练入口与节点staging

用户真实远程回传STAGE1_AUDIO_READY（reused=false），输出/mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_audio_v1。400000训练曝光，381227唯一输入/最终staging文件，总31660770980字节=31.660771GB=29.486391GiB。SWBD240000文件/240000训练行/17271577340字节=16.085410GiB；Para120000/120000/8164029372字节=7.603345GiB；Daily21227/40000/6225164268字节=5.797636GiB。切片前源总44204727780字节；本次reused_pcm_clips=0，耗时6276.21秒，未解码/重采样/生成归档。此为用户实际完成结果，更新此前“远程NOT_RUN/大小待定”状态，但不改写历史本地验收报告冒充当时已运行远程。

Stage1数据准入、固定400K清单、SWBD物化和最终音频映射均已完成，不需要再反复重跑全库审计/物化。下一步实施独立Samsone356M speech Stage1数据加载、节点staging、训练合同和提交入口：直接关联stage1_400k_v3/train.jsonl与stage1_audio_v1/train_audio.jsonl，复用已封存小写token/mask和抽样顺序，按staging_files唯一文件复制与SHA核验，SWBD读短WAV而非整通原录音。节点大小预算需另计文件分配块/inode/metadata、模型和DataLoader/临时开销；tmpfs另受cgroup内存限制，不能仅按29.486GiB申请同等内存。无tar，原生产资产保留。

现有samsone356m_s2_full_finetune可复用严格初始化/32层原生模型、音频前端、断点恢复和提交设施，但旧合同为其它S2数据/500长度/3epochs/GBS64/maxLR1e-5/beta2=.999/projector dropout.5且无clip，不能直接运行旧脚本或改写旧路线。新Stage1按用户已定1epoch/GBS128/3125updates/157warmup1e-6→6e-5/cosine末6e-6/AdamW(.9,.95),eps1e-8,WD.01/dropout0/全局clip1/总长1024；冻结音频encoder/pooler且eval、SEP和绑定embed-head，训练projector+LM32含norm。初始化沿用发布/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt严格加载，精度/GPU卡数micro-GA待实施合同落实，不能把checkpoint文件名bf16当训练精度决定。

后续CPU预检核双manifest/映射覆盖与代码合同；真实解码、16k前端和短训练验证在远程计算节点同一次作业内进行，不把此前无解码资产核验说成GPU可训练PASS。检查三任务样本/音频、loss mask、冻结与梯度、LR/GBS/恢复，再进行正式1epoch；保存完整optimizer/scheduler/RNG和游标、分任务loss/数据等待/吞吐/裁剪前norm。Stage2超参数继续再议。本轮仅核对现有实现与记录远程成功、提出推进方案，不修改训练/staging代码、不提交Git/GPU、不要求再跑此前耗时全量检查。本地Windows→用户GitHub→远程Linux流程保持，RM前插保留全部旧原字节。


## Stage1 SWBD短音频物化与最终staging映射：实现和本地CPU验收完成

用户授权交付独立CPU脚本与执行命令，并统计所有最终staging独立音频文件的总大小。新增code/RSmol/samsone_speech_stage1_audio包、README/sync_files及tests/test_samsone_speech_stage1_audio.py、validate脚本和audit_reports/samsone_speech_stage1_audio_validation.json。输入用户真实远程已VERIFIED的stage1_400k_v3，新输出stage1_audio_v1；本地Windows开发→用户GitHub→远程Linux执行，未自动提交/push、连接远程或提交GPU。旧prepare.py/repair.py/audio_info.py、AURAL文本/导出及训练器保持原字节，避免破坏v3 producer绑定。

新入口materialize.py仅Python3.10+标准库，核训练manifest五产物SHA和通过audit绑定/roots SHA，按原通话WAV分组读取[start_frame,end_frame)的整数PCM字节，写标准44字节WAV头及必要奇数padding，保留原采样率/位深/声道，不浮点解码、不重采样/编码。每段与原精确范围生成完整文件/载荷SHA，写后回读完整hash及头/帧数；范围合法且≤30秒。Para120000 MP3与Daily原WAV完整hash后原位复用，不复制、不tar。源stat大小/mtime与准入快照一致，SWBD头信息保持；原审计没有音频全SHA，此处建立最终音频SHA。

输出swbd分片目录、roots.json、audio_map.jsonl、staging_files.jsonl、与原train逐行对齐的train_audio.jsonl及u64索引、summary和最后写manifest；原400K样本/token/小写/prompt/mask/顺序完全不改。映射支持未来节点统一staging相对路径，短WAV源相对于本输出、Para/Daily源相对于公共roots；训练器及节点复制仍后续实施。总大小按唯一物理文件实际st_size含WAV头计数，重复Daily曝光只计一次，分任务bytes/GB/GiB与总计，不含文件系统块/inode和metadata开销。预期文件SWBD240000+Para120000+Daily21227=381227；切片前44204727780字节不能当切后总量，真实切后字节数待远程回传，未编造。

4个有界I/O线程，默认每50000条精简JSON；输出锁/state绑定原manifest/trainSHA/本包实现策略，未知输出/合同拒绝。中断可原命令续跑，对已完成WAV与原PCM重核并保留，不静默覆盖坏片；未完成partial可重写，精确命名临时SQLite及journal/WAL/shm在已认领目录内重建。预先估WAV+metadata/DB预算和可用inode；没有递归删除。完成同合同重跑转完整只读SHA核验，--verify-only同锁核所有音频/映射/offset/引用计数/分任务大小和无额外SWBD。

最终本地离线CPU11/11、0skip、15.08秒，非零PCM切片证明字节/帧边界和native8k16bit保持，额外8/24bit奇数padding；真实旧audit/build合成封存清单9独立音频/18训练曝光，对齐/offset/大小去重、原所有文件字节mtime保持、只读复用、异常续跑/残留SQLite sidecar、坏片不覆盖、同大小clip/Para/Daily损坏、输入/绑定/产物篡改、路径/范围/输出所有权/锁/额外文件均检出。生产CLI子进程禁PyArrow/tokenizers/NumPy及ML/波形解码包仍materialize/verify成功；测试夹具使用现有PyArrow/tokenizers。Python3.10语法、31项同步路径存在且未ignored通过。Windows临时目录权限限制下获准沙箱外离线验收；不安装联网/GPU、不读取生产音频。本地报告明确远程物化NOT_RUN。

用户远程仓库根git pull --ff-only后python -B code/RSmol/samsone_speech_stage1_audio/materialize.py --input-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3 --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_audio_v1 --workers 4。原命令续跑；最终回传STAGE1_AUDIO_READY（按类文件/字节与合计GB/GiB）。独立--verify-only可选且会重读全部音频；仅查看已保存summary可低I/O打印。未要求重跑89分钟audit，未开始训练。


## 2026-12-16：用户回传Stage1 v3审计READY和40万训练清单VERIFIED，下一步SWBD片段物化

用户真实远程结果：v2→v3只重放12条SWBD部分词，全部恢复12，blocking空，ready_for_manifest=true，耗时195.38秒、MP3重开0/复用音频审计。最终合格池SWBD249369、Daily neutral16733/emotional4494、Para metadata924651/音频120000；Daily目标情绪happiness3605/surprise380/sadness287/disgust59/anger145/fear18/neutral16733；情绪4次17976，neutral补22024。排除仅SWBD纯非词汇140567/超过30秒1265/缺失通话392，以及Daily同speaker5。音频最长SWBD27.976125/Daily17.836689342403627/Para30秒，token最大154/113/307，未解码。

用户同时回传STAGE1_MANIFEST_VERIFIED，说明已实际build并verify，正式固定训练清单400000行=SWBD240000+Para120000+Daily40000，位于 /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3（原/hpc_stor03路径挂载别名）。Daily实际抽样情绪anger580/disgust236/fear72/happiness14420/neutral22024/sadness1148/surprise1520，合计40000；独立候选和音频输入均381227（SWBD240000、Para120000、Daily独立回复对21227），唯一原始源文件146097。按切SWBD前原文件staging字节44204727780（41.169GiB），不能将它当切片后大小。GBS128时3125 optimizer更新、5%warmup157；最长序列合同1024、音频30秒。

音频状态仍PLANNED_ONLY：audit/build/verify没有解码/复制/切片，SWBD音频仍为整通单声道PCM WAV＋精确[start_frame,end_frame)，不能拿整通电话直接监督一句转写。用户询问下一步，本轮只记录完成事实和提出后续方案，不开始训练或改训练器：先独立CPU按audio_plan逐源分组物化24万SWBD短WAV，利用已验证PCM帧字节范围原样复制，不做浮点波形解码/重编码/重采样，保持原采样率/声道/位深并写新WAV头；逐文件帧数/载荷字节hash核验，生成独立音频映射/完成manifest，保留原v3 token/sample清单不改。Para12万MP3和Daily原WAV继续复用，无tar。实际切片后字节/inode预算以物化报告为准，再供计算节点统一staging与CPU预取。

音频准备后才实施独立Samsone356M Stage1原生32层训练：已给GBS128/1epoch/157warmup1e-6→6e-5/cosine末6e-6/AdamW(.9,.95)/eps1e-8/WD.01/dropout0/clip1、冻结audio/SEP/绑定embed-head、训练projector+LM32含norm，小写tokens直接消费。后续单次作业内实际长序列/来源/梯度/恢复与数据等待诊断通过后正式更新，训练日志记录分任务loss、吞吐、裁剪前梯度norm和数据等待。Stage2仍仅资产/text准备完成，训练epochs/LR继续再议。无本地生产权重或远程连接，不将用户回传数据PASS说成GPU训练PASS。本次只前插RM并保留历史全部原字节，未修改代码/数据、未Git提交或GPU提交。


## 2026-12-16：Stage1 v2剩余12个合法部分词边界修复，增量从v2继续到v3

用户回传真实v2增量结果：790原blocking重处理中恢复773（SWBD766+DailyTalk7），同speaker明确排除5，仍SWBD未知标记12、REVIEW；耗时171.62秒、MP3重开0。SWBD合格249357，Daily neutral16733/emotional4494（happiness3605、surprise380、sadness287、disgust59、anger145、fear18），情绪4次为17976、neutral需22024，Para metadata924651/音频120000。此为已完成v2审计，不是READY或训练清单成功。

用户随后提供全部12条原始segment转写（sw2324B-0061、sw2724A-0080/0082、sw3016A-0051、sw3338A-0051、sw3382A-0025、sw3429A-0019、sw3477A-0063、sw3947B-0029、sw4031A-0025、sw4256A-0013、sw4323A-0096）。全部为括号未发音部分紧邻撇号或短横线，旧规则只认字母数字边界而漏检。现保留实际发音：don'[t]-→don'-，-[it]'s→-'s，didn'[t]-→didn'-，they'[re]-→they'-，pro-[choice]-→pro-，-[pro-]choice→-choice；前缀/后缀restart短横线保留，由移除未说出片段产生的重复边界短横线合一。不补完整词、不擅自改withlike/theymade/them_1等其它既有词形；未知独立[unknown]或-[unknown]-仍阻断。全部prompt/target继续CPU小写后分词，无目标截断。

本次只修改repair.py和本包README/sync、修复测试/验证及报告，新增tests/fixtures/speech_stage1_swbd_remaining12.json原文回归夹具。旧prepare.py/prompts.py/audio_info.py及AURAL/训练代码保持。repair默认改为source stage1_400k_v2、output stage1_400k_v3；额外白名单接受已交付v2 repair源码d9311674c94cf31e05f9e04d69c0a5c947df317caf8c09e10316344f56bc8419和完整原producer七份SHA，核v2嵌入的v1祖先manifest与父seal绑定，未知producer或错祖先仍拒绝。新v3规则与当前来源写新binding，不覆盖v1/v2审计；SQLite复制保留全部旧候选/tokens/选择，只重放v2余下12条，不重复前773条或Para12万MP3检查。回读旧数据库/复制/metadata SHA仍有I/O，未声称零等待。

最终离线CPU23/23、0skip，30.756秒：原14流程回归+9修复，包括用户12条真实原文实际原tokenizer映射、小写/完整EOS/mask/长度通过（最大含音频总长117），合法部分词精确输出与未知标记拒绝；另真实SQLite/生产repair/build测试以明确合成历史身份夹具验证v2→v3只恢复剩余1条、原候选record字节/mtime/计数保持、DailyTalk及Para不变、祖先链/未知producer检查，原生产repair→build→verify无PyArrow/解码器CLI回归保持。测试未读取远程WAV或跑真实v3，验收报告区分本地文本/夹具与远程状态。Python3.10语法/23项同步清单均通过。Windows沙箱临时目录限制下获准沙箱外离线验收，无安装联网/GPU；既有tracked测试临时资产删除/权限状态保持，不纳入本包同步或擅自恢复。

用户按本包sync审阅commit/push，远程RSLAM根git pull --ff-only、conda activate mellow_c8204d8后python -B code/RSmol/samsone_speech_stage1_prepare/repair.py（亦可显式--source-dir完整v2 --output-dir完整v3）；不要重新audit，不在v1/v2输出覆盖。若STAGE1_AUDIT_READY，再prepare.py build --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v3及verify同目录。预测可恢复12至SWBD249369且blocking清零，但生产成功必须待用户实际回传，不能用本地文字测试替代。正式40万清单/音频切片/staging/训练本轮均未运行。本地Windows代码→用户GitHub→远程Linux权重/数据/执行流程保持，未自动commit/push或提交GPU。


## 2026-12-16：Stage1远程REVIEW后增量修复合法SWBD词标记，复用12万MP3审计与旧候选库

用户真实远程Stage1 audit已完成5334.05秒，状态REVIEW而非READY：SWBD391593输入/248591合格，DailyTalk21232相邻pair/neutral16728+emotional4492合格，Para metadata924651且检查120000音频全部合格；配额足额但blocking790=SWBD未知标记778、DailyTalk词表6/未处理字符1/同speaker5。三任务最大总长154/113/307，音频SWBD最长27.976125/Daily17.836689/Para30秒，未解码。保留此原始失败审计，不强行build或要求再次89分钟audit。

用户回传完整标记分类：coinage349、spoken/intended327、other98、coinage+spoken/intended3、coinage+other1，总778。六条other例子为嵌套laughter词、becau[se_1]-与401[K]-等。官方ISIP Switchboard规则确认花括号为自造词，[实际发音/意图词]前侧为说出词，应保留左侧，例如[disea-/diesel]→disea-；不能强改为diesel。Daily文字六条均连续---导致pruned ID5583不可用，另一条实际为英文Nancy Brown句末中文句号U+3002（不是本地HF副本的乱码），可保留全部英文并将句号转英文。五同speaker对话604/1023/1118/1187/2300保持原ID并从下一说话人回复任务明确排除，不猜speaker。

新增独立code/RSmol/samsone_speech_stage1_prepare/repair.py及test/validate_samsone_speech_stage1_repair，更新README/sync清单。不修改旧prepare.py（SHA3bab21e17e875b74ff5fc5f730349aaccf52b81d4e01f7905a8fe8ade0d1294b）、prompts.py、audio_info.py、原AURAL或训练代码。旧完整producer七份SHA硬锁，新增repair.py进入当前来源身份，拒未知旧producer。仅对旧blocking记录重放；先核所有旧审计产物/原metadata SHA、SQLite backup复制到新stage1_400k_v2，复用旧audio_headers及既有12万MP3选择/头信息，MP3正文/头零重新打开。已有候选record/tokens/mask/prompt逐值不变；只对修复行检查缓存WAV的stat，必要时读取新的WAV头；不解码，不切片或复制音频。大候选库复制/哈希和metadata重核仍需磁盘I/O，不能声称完全无等待。输入旧v1只读，parent seal/code与修复规则写入新binding，原始/修复目标及结果逐行写repair_log.jsonl。

修复规则：保留{coinage}词；保留[spoken/intended]左侧；平衡解开laughter外括号后再去掉未说出的内嵌词片段，避免原清洗一遍后遗留[laughter-s-]；片段允许数字/词典后缀，becau[se_1]-→becau-、401[K]-→401-，保持发音部分和restart短横线；无法解释符号仍blocking，不一刀切禁用检查。仅对旧被阻断的目标将连续≥3个ASCII-转成带空格的 - 、U+3002转.，随后复用原小写/词表/1024检查，不改变已合格行。5同speaker转为非阻断明确排除dailytalk_same_speaker_reply_reviewed_excluded。重新计算合格池/目标回复情绪/neutral补齐/排除计数，并检查已复制候选+恢复行精确覆盖；剩余未知仍REVIEW。新audit manifest最后写入，完成同合同修复重跑只读复核，未封存中断可重新拷贝重放。

本地最终21/21离线CPU通过0skip，31.603秒，原14流程回归+7修复，真实SQLite backup和旧数据mtime/字节保持、已接受tokens逐值保持、只补blocked、MP3重开禁止、未知producer/标记/metadata或WAV变更拒绝、可中断恢复和实际repair/build/verify CLI禁PyArrow及解码ML包通过。首轮6项修复测试核心断言通过但4项Windows夹具清理因SQLite连接未显式关闭而失败，改closing后6项通过；最终扩至7修复并21总通过，报告保留历史说明。另用户真实回传文本6条SWBD样例和7条Daily文字全部经过实际修复/原tokenizer映射/长度检查，5同speaker确认；不是全778行远程修复PASS。Python3.10语法/22项sync清单与diff检查通过；Windows沙箱临时目录限制下获准离线沙箱外验证，无网络安装/GPU。

用户同步新sync后远程RSLAM根git pull --ff-only、conda activate mellow_c8204d8，运行python -B code/RSmol/samsone_speech_stage1_prepare/repair.py，默认source=stage1_400k_v1/output=stage1_400k_v2。若STAGE1_AUDIT_READY，再用原prepare.py build和verify，均显式--output-dir /hpc_stor03/sjtu_home/jinwei.zhang/data/SamsoneSpeech/stage1_400k_v2；如仍REVIEW，对新v2运行report回传。不要在v1重跑audit、不要删除旧审计。远程全量增量结果尚未回传，训练及SWBD短音频物化仍未开始。本地Windows核心代码→用户GitHub→远程Linux生产资产/执行流程保持，未自动commit/push或提交GPU。


## 2026-12-16：交付Speech Stage1 CPU准入和40万固定清单，全部prompt/target预先小写

用户批准Stage1准备方案并授权实现，随后再次明确所有prompt和监督答案必须小写。新增独立code/RSmol/samsone_speech_stage1_prepare/{prepare.py,prompts.py,audio_info.py,__init__.py,__main__.py,README.md,sync_files.txt}，测试/验收脚本及audit_reports/samsone_speech_stage1_prepare_validation.json。原AURAL导出/文本视图及现有Samsone训练实现保持，不修改其他会话并发工作；本地Windows代码经用户GitHub同步到远程Linux，不自动Git提交/安装/生产GPU提交。

前序用户已回传Stage2真实AURAL_TEXT_READY：165396输入，165395保留，唯一日语回复排除1，EmotionCOT17840/HumanSpeech_en27006/LIME120549，含音频总长各最长181/222/226且上限1024；unique_staging_audio165276，staging_audio_bytes13505246495。此为远程文本视图完成，不等于训练完成。Stage2 epochs/LR等按用户要求再议。

Stage1固定预算SWBD240000（60%）、ParaSpeechCaps Emilia120000（30%）、DailyTalk40000次（10%），训练1epoch。用户Stage1训练配方为GBS128、5%warmup起1e-6/max6e-5/cosine末6e-6、AdamW(.9,.95)/eps1e-8/WD.01/dropout0/clip1，冻结encoder/pooler/SEP/绑定embed-head，仅projector+LM32含norm训练，后续独立训练器落实，本轮不改训练器。40万清单足额时3125更新、ceil5%warmup157。

prompts.py精确保存用户25个ASR及25个副语言完整模板，末尾都已含 answer: ，不再追加。DailyTalk彻底无历史：仅audio_t+respond. answer: ，目标同对话text_t+1。全部模型prompt硬断言小写；所有目标在CPU准入阶段english_ascii_surface_v1转小写后分词/prune映射/长度检查，显式再断言，original/original_target保留原大小写仅溯源。训练应直接使用保存的tokens/mask，不能在线重新清洗或把original当监督标签。Stage1目标纯完整文本+一次EOS0，不加CoT标签；总长度52+完整prompt+target含EOS，恰好1024保留，大于排除，无截断。

工具三主入口audit/build/verify和精简report。默认输出data/SamsoneSpeech/stage1_400k_v1。audit全量核SWBD segment-trans、DailyTalk合法相邻pair以及Para train_scaled metadata/text；后者按固定SHA随机顺序检查MP3至120000合格，报告metadata池/实际音频检查数，不宣称全92万音频已查。仅用标准库读取PCM WAV RIFF头与MPEG/Xing/LAME帧/延迟padding时长，不解码，不用估计码率时长，不依赖新解码库。无trim信息用含padding保守时长，MP3实际头时长>30或metadata差>.25秒排除，缺失/损坏/无法确定单列。

SWBD精确ID映射分声道mono PCM WAV，排除缺失sw2289/4361/4379、纯事件标记、非法/越录音边界和>30秒区间，正常uh-huh/um不删。独立noise/silence/laughter/aside显式去标记，[laughter-word]保留word，词内未说出部分括注去除；歧义孤立括号/未知符号blocking诊断，不猜。秒数Decimal×源采样率ROUND_HALF_UP转精确[start_frame,end_frame)；不在本轮切片。Para用第一条非空描述、一音频一候选；SWBD/Para无放回固定SHA次序采样，不足不得重复补。

DailyTalk按真实对话/轮次数字排序，忽略1451错误turn，禁止跨对话/缺轮/同speaker相接，不输入当前转写或目标音频。按目标回复情绪重新统计，所有合格happiness与其它明确情绪各4次，neutral补齐40000，不能硬编码旧3856/951/20772。neutral固定随机完整遍历再补余数；每次出现独立draw_id/occurrence，candidate_key与原对齐保留。三任务最后固定SHA全局混排。

磁盘SQLite保存候选，audit_report/excluded/audio_headers/roots及审计manifest完整保留metadata SHA与code/tokenizer/Unicode版本/配额合同，音频正文不做全SHA只检查stat/header且报告未解码。text词表/未知标记blocking或配额不足时STAGE1_AUDIT_REVIEW退出3，完整诊断保留，build拒绝；正常STAGE1_AUDIT_READY。未知输出/输入重叠/锁冲突拒绝，中断可原命令重跑，完成同合同只读复核。report只打印汇总和最多6条blocking例子。

build从已通过候选库生成train.jsonl/offsets.u64/audio_plan.jsonl/staging_sources.jsonl/sampling_report及最后manifest，成功STAGE1_MANIFEST_READY；verify核源审计绑定与所有产物SHA。SWBD音频计划只含原录音与精确帧，独立短音频物化与节点staging后续执行，不能将整通电话直接送入一句转写监督。阶段不生成tar、不复制/切音频、不启动训练；staging源字节预算明确为切SWBD前源录音大小。

最终离线CPU14/14通过0skip，约12.3秒，含真实PCM/MPEG头+不透明payload、真实Parquet/SQLite/完整tokenizer、实际audit/build/verify CLI、禁Torch/Transformers/SoundFile/torchaudio/datasets导入；覆盖精确配额、两情绪各4次/neutral循环补足、相邻轮无历史、1024/1025与30秒边界、短应答、原文件SHA保持、缺失损坏/短缺或未知字符阻断、输入变更/产物篡改/中断重跑/锁与只读复用、小写断言。合成MPEG不冒充可解码音频。另50条真实本地Para metadata文字/分词通过。已有AURAL/训练源码摘要保持，Python3.10语法与18项sync路径未忽略检查通过；Windows临时目录沙箱限制下获准沙箱外离线验收。远程SWBD/DailyTalk原库未访问，生产合格池/40万清单尚待用户执行回传。

用户按本包sync_files审阅commit/push；远程RSLAM根git pull --ff-only、conda activate mellow_c8204d8后python -B code/RSmol/samsone_speech_stage1_prepare/prepare.py audit，READY后同入口build，再verify。REVIEW则运行report回传精简原因，不放宽或掩盖。默认原始公共库和data/Para/data路径见README，可用swbd-root/para-metadata/emilia-root/daily-root/output-dir覆盖。


## 2026-12-16：修复Mizar循环出口分析MMAU第731题八选项被六选项上限误拒绝

用户回传mesh作业LOOP_EXIT_FAILURE，dataset.prepare→normalize报invalid mmau record at 731，发生在模型载入和run_config认领前，未生成推理题。本轮在本地C:/Xlance/assets/MMAU-main/MMAU-main/mmau-test-mini.json完整复现，文件SHA9f18fda99f8dbc2bc5ecd6323fb5063309f54969810b5c6f1caeb3b8d904cf1c与原官方审计一致：唯一失败原行731、ID7a1dcecc-d303-4759-940b-5d02d2a8c77e，实际有8个choices。原代码误套MMAR最多6项上限；真实GT为原slot index3/A motorsport racing event，候选字母d。

修复仅本分析包dataset.py和相应测试/文档：原槽数支持2～26、按实际数量产生a…z单token候选，抽出candidate_tokens并保持不同普通单token校验；不改原题/原八段choices、不修看似拼接字符串、不删题裁槽或重编号，不触碰训练/共享decoder/旧benchmark代码。非法行错误改报ID、official index、choice count/类型及空字段，input_manifest新增option_layout_audit记录原槽/有效槽数量分布、>6项题、空槽和GT未映射数。新增原官方行731夹具回归、八槽H/NLL/argmax、候选数边界和非法token拒绝；原真实383位置CPU小模型测试扩大为八槽并保留空槽。

完整本地实际2000题只读metadata/原生tokenizer审计通过：MMAU1000原槽数2:27、4:948、5:24、8:1，所有GT可映射；MMAR1000为2:171、3:10、4:815、5:3、6:1，原5个GT无唯一映射保留计错/GT NLL null政策保持。MMAU三组331/230/439、MMAR四组43/404/412/141保持。使用本地Mizar159M/assets/smollm2-135m真实49152 tokenizer，PAD17/EOS0，隔离执行包内原AudioTextDataset.tokenize方法，完整2000题含EOS/256可见padding和实际选项数分词通过；八选题a…h均为不同普通单token。未读波形/权重或运行CUDA；metadata顺序检查不冒充远程parquet物理顺序验证。audit_reports/mizar_ced_loop_exit_analysis_official_inputs.json保存完整SHA/数量/分组/分词指纹和行731证据，复现脚本tests/audit_mizar_ced_loop_exit_official_inputs.py。

本地完整31项回归全部通过零跳过，含真实小型eager/SDPA T2/native等价、MeSH query/提前出口隔离、历史源码94文件校验、基线FP32严格加载、合成2000题/12000决策导出和续跑；验证报告mizar_ced_loop_exit_analysis_validation.json为PASS_LOCAL。Python3.10语法和diff检查通过。继续本地代码→用户GitHub同步→远程执行，未自动commit/push或提交生产GPU。三个target共用同一预处理，修复完整同步后原bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh all可重提，仍pdgpu-3090三项单卡/每项2000题/六出口12000决策，原默认输出根可用于本次模型前失败；真实生产GPU结果待回传。


## 2026-12-16：AURAL 完整CoT训练文本视图，显式字符规范化与含音频总长1024过滤

用户询问文本规范化/日语异常处理，并明确要求排除含音频tokens总长度大于1024的记录。新增独立 code/RSmol/aural_data_prepare/text_view.py、tests/test_aural_text_view.py 和 audit_reports/aural_text_view_validation.json；更新本包README与sync_files。原FLAC导出prepare.py SHA35a18e076b5bc81978a8bd2b469afada18cb854756d7bb8bb7b7526a9bc05963保持，原训练/评测/vendor和已有资产不改。仍本地代码→用户GitHub同步→远程Linux，未自动Git提交、安装或生产GPU提交。

只读全量本地文本对比：仅lower仍使HumanSpeech_en1355行、LIME12655行无法映射34111裁剪词表。选择english_ascii_surface_v1：弯引号→直引号、长破折号→带空格的 - 、省略号→...、NFKD去拉丁组合重音（é→e、ñ→n）、显式ł→l、已有装饰🎉→空格、小写、合并水平空白/去首尾，保留换行。未知非ASCII/控制字符明确失败，不能直接删除所有非ASCII导致词连接或词中丢字母。原始所有字段逐行保存在original用于审计，正常CoT/答案不截断或删句。

response含CJK整行从训练视图排除并写excluded.jsonl，当前唯一HumanSpeech_en:humanspeech_82824，不翻译、不清空后只训CoT、不删除原资产。空instruction合法，transcript只溯源，不输入模型。输入保持空pretext/两SEP+audio50/规范化instruction+精确 answer: ，目标完整<think>reasoning</think><answer>response</answer>＋一次EOS0。标签普通BPE不扩词表，完整原49152 tokenizer和34111映射/config/tokenizer_config LF SHA锁定；input和target分开编码后拼接，target全部标签及EOS mask1，输入及padding不监督。

总长度=52+prompt实际tokens+完整target实际tokens含EOS，严格>1024排除，恰好1024保留；不计padding、不按字数估算、不截CoT或response。最终实现对本地165396行全量实测（94.261秒、仅读Parquet文本、不读audio列/解码）：EmotionCOT17840保留/最长181，HumanSpeech_en27006保留/最长222/日语排除1，LIME120549保留/最长226；总保留165395、长度超限0、无未处理字符或词表缺失。当前视图源码SHA见报告，远程视图尚未执行，不把本地全量审计写成远程PASS。

默认读取远程AURAL_prepared/v1已完成manifest及metadata，核metadata产物SHA而不重读全量FLAC/Parquet；新输出AURAL_prepared/samsone356m_cot_text_1024_v1。train.jsonl含原文/规范化完整文本/真实pruned token IDs/response mask/长度/相对音频引用；offsets.u64支持随机读取，excluded.jsonl保留整行及原因，staging_audio.jsonl只列保留行所需唯一FLAC及实际保留引用次数。report/manifest绑定原资产seal、规则含Unicode版本、1024上限、tokenizer与代码。中断重跑重建文本，完成后同合同只读复用；从不复制或删除音频。

本地最终7/7 CPU测试通过0skip（46.336秒），包括原生真实HF QATextDataset与新token IDs/mask逐值对照（空/非空instruction）、完整EOS和target、1024/1025精确边界、不截断、日语排除、未知字符/标签拒绝、原文字段保持、offset真实随机读取、不同规则拒绝、已完成视图损坏拒绝/只读复用。通过删除测试夹具FLAC后仍可构建证明文本准备不打开音频。Windows沙箱临时目录限制下获准沙箱外离线验收，无安装联网/生产GPU；源代码Python3.10语法通过。

用户同步本包sync_files后远程RSLAM根 git pull --ff-only、conda activate mellow_c8204d8、python -B code/RSmol/aural_data_prepare/text_view.py，成功回传AURAL_TEXT_READY，以远程实际报告为准。后续新Samsone356M训练器应直接消费保存的token IDs、使用1024合同并接节点staging/CPU预取，不能再套旧ASCII清洗或500上限；训练架构/epochs/GBS等尚未最终确认，未修改训练器或开始训练。


## 2026-12-16：用户回传 AURAL 三库独立 FLAC 远程全量准备成功

用户在远程完成 aural_data_prepare/prepare.py，回传完整 CHECK_SOURCE/DATASET_EXPORTED/VERIFY_EXPORT/VERIFY_AUDIO/RECHECK_SOURCE 及 AURAL_AUDIO_READY。此为用户提供的真实远程结果，本地未连接服务器或自行读取生产文件。输出实际解析路径为 /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/AURAL_prepared/v1；这是工具 Path.resolve 后的输出路径，原命令使用 /hpc_stor03/sjtu_home/jinwei.zhang/data/AURAL_prepared/v1，后续不能因挂载别名不同而误判数据身份。metadata/audio 引用为相对路径，后续节点 staging 可整体迁移。

完整监督165396行：EmotionCOT17840、HumanSpeech_en27007、LIME120549；language字段全部en。来源：EmotionCOT=MSP-Podcast3772/Expresso4472/IEMOCAP3260/MELD5839/EARS497；HumanSpeech_en=GigaSpeech-Podcast4629/GigaSpeech-YouTube6729/GigaSpeech-Audiobook9310/VoxMovies128/Affective-media6211；LIME=ECD-TSE24123/ESD8643/LIME-English87783。未按旧配额采样、不剥CoT、不加128-token过滤。

独立唯一FLAC165277份，119条额外音频引用仍保留对应监督行；唯一音频13505387826字节，按行编码音频13511190447字节，按记录头时长190.052625小时（非去重音频时长）。唯一文件数与此前本地全量审计一致。已完成全库输出音频bytes/SHA回读、metadata位置覆盖/引用核验、输入Parquet完整SHA再核对和最终manifest发布；未解码音频、不生成tar，此PASS不等于波形可解码性或训练/GPU准入PASS。

cjk_response_rows_preserved=1，具体HumanSpeech_en:humanspeech_82824日语回复原样保留；后续训练视图如何处理仍待用户确定，不能直接沿旧ASCII清洗将其回复删空。准备资产已完成，可作为后续Samsone356M完整CoT+answer数据源；训练器、新token索引、文本规范化、CPU预取、计算节点staging及正式训练超参数尚未实现或最终锁定。本次只登记远程完成事实，不修改既有导出/训练实现、不重复要求全库复核、不提交GPU或Git。


## 2026-12-16：AURAL 三份已审计 Parquet 的 CPU 原样 FLAC 导出工具

用户确认不生成 tar，授权先准备独立音频和完整 metadata，训练实现另议。新增独立 code/RSmol/aural_data_prepare/{prepare.py,__init__.py,__main__.py,README.md,sync_files.txt} 及两份 CPU 验收脚本；不改已有训练/评测/共享 vendor，不自动 stage/commit/push、安装依赖、联网或提交 GPU。仍为本地 Windows 维护核心代码、用户经 GitHub 同步、远程 Linux 持生产数据/权重/输出并执行。

用户已回传远程 AURAL/EmotionCOT（5文件17840行1303346865字节）、HumanSpeech_en（18文件27007行2525459336字节）、LIME/data/LIME_en（49文件120549行9719267649字节）完整 SHA 清单全部 PASS，共72文件165396行13548073850字节。新工具默认锁定这三个完整摘要，递归识别每库唯一 Parquet 层级，严格八字段 schema 和语言字段 en；不套旧配额、不删除 CoT、不加128 token过滤、不补原始其他数据。

CPU 顺序分批读取已有 PyArrow（默认64行），直接将 audio.bytes 原样写为 audio/<SHA前两位>/<SHA>.flac；不解码、重采样或重编码，不导入 Torch/Transformers/SoundFile。FLAC STREAMINFO 仅读头，核16kHz/mono/16bit/非零样本数。相同编码字节只存一份，全部监督行原样保留；按此前全量只读审计预期165277个唯一文件、119条额外音频引用、音频正文约12.6GiB。无 tar 产物。

默认输出 data/AURAL_prepared/v1。metadata.jsonl 保留七个原始文本字段（含大小写/Unicode/空instruction/换行）、dataset/sample_key、相对音频描述、原Parquet相对位置/0基行号/原audio.path与metadata SHA；audio_manifest.jsonl 列唯一FLAC bytes/SHA/头时长/引用次数，供后续staging；source_inventory.json保留输入文件SHA/footer及Arrow schema metadata原字节Base64。日语回复 humanspeech_82824 原样保留并诊断，不静默ASCII清空、翻译或排除。该阶段不做tokenizer/answer cue/CoT模板或任何文本规范化。

先完整哈希输入，逐唯一音频写后回读哈希；结束时再次回读所有输出、校验metadata原序/footer覆盖/来源与音频引用/无缺失额外文件，并完整重算全部原Parquet SHA。audit_report.json明确未解码/未过滤/未归一化/未用GPU、训练文本处理尚未应用；全部通过才最后原子写 manifest.json完成标记。中断原命令可重跑：绑定输入/代码、重建轻量metadata，校验复用已完成FLAC；损坏成品不覆盖。未知目录、输入输出重叠、符号链接、并发写入拒绝。内核锁随退出释放，旁边v1.lock小文件可保留。完整结果重跑只读复核复用；verify-only仅标准库、不依赖原Parquet/PyArrow，所有音频引用相对路径可随目录迁移到节点。

本地Python3.10.20/PyArrow24与Python3.13.5/PyArrow26两环境各14/14 CPU验收通过、0skip（约9.8秒/6.7秒），均另用三库真实下载各3条共9条验证全部原文字段/音频字节逐值一致；72份真实输入footer/schema直接核对通过。覆盖中断/partial重写、损坏拒绝、同音频不同监督、全量coverage、源变化拒绝、锁/未知目录保护、移动副本以及禁止ML/PyArrow导入的实际verify CLI。合成音频仅合法STREAMINFO+不透明载荷，未冒充可解码波形。首次Windows沙箱对新临时目录拒读写，获准在沙箱外离线复验通过；历史失败保留在 audit_reports/aural_data_prepare_validation.json。Python3.10语法和同步清单检查通过，源码身份见报告。

用户按本包sync_files.txt审阅commit/push后，远程RSLAM根 git pull --ff-only，conda activate mellow_c8204d8，python -B code/RSmol/aural_data_prepare/prepare.py 即可CPU准备；可 --check-args 或 --verify-only，另支持 --source-root/--output-dir/--batch-size/--progress-every。成功 AURAL_AUDIO_READY（rows165396及实际unique_audio_files），只读成功 AURAL_AUDIO_VERIFIED；失败返回2，不把本地CPU验收写成远程全量完成。后续Samsone356M训练/staging尚未实现，本轮只交付准备工具。


## 2026-12-15：修复Mizar循环出口分析依赖已删除训练目录，随包交付精确历史源码

用户在远程运行run_mizar_ced_loop_exit_analysis_3090.sh all，提交前缺原mellow_official_training_c8204d8_adamw_cosine下base route的contract.py/models/mellow.py/data/fixed20.py/data/audiotext_dataset.py而失败，尚未调用vc。此前只注明本地目录缺失、要求服务器保留旧源码的交付不完整。本轮查明这些旧route在Git 0fc6456e16c3ba9cebcf079e0e29f18a599217b8（2026-11-30）已删除。

新增分析包内training_snapshot/code/RSmol/，精确恢复各checkpoint启动前的三套原route全文及两个共享循环实现，共94文件、LF后875885字节，不含权重/数据。base来自cf4ba26f60ae88002b50c489fc72a6da112ebe6e（2026-10-26 19:11），recursive来自232fa624edc126d3f88a911ca13ccb7c71ebaeb6（2026-10-28 16:06），mesh来自b97cacfd81c12832aff4a56971b9fd9e6359e440（2026-10-27 08:06）。不改写历史文件语义，许可/NOTICE/README保留，所有参与原code_digest的py/sh完整保留。source_manifest.json逐文件锁定来源revision与LF SHA，三个原contract.code_digest分别bf81c194fd199b2b7ef41bdb8a243d1e6a7c51672b89b851f379f9149d8487ea、3d0051f394ed9c5d8f443f17c394e804a831fb11a7c9016bec005d2c6bc75b56、87837e9ffafafcd58f54101d72f4763f422b894d6f2b70f839b7a6056475f976。

默认binding改为包内快照；新增training_sources.py，CPU提交预检核对94份源码、无额外文件、各runtime正式route/完整合同SHA/code_sha与真实载入源码摘要。原checkpoint严格校验、资产检查和state_dict strict加载继续执行。两个共享decoder在三历史版本与当前代码逐字相同，核对SHA后预先从当前已验证模块导入，使历史route的相对路径和旧adapter的精确模块来源审计均保持，不修改共享decoder或旧adapter、不猴补合同函数。保留--route-base显式覆盖但须同一锁定版本。源码审计纳入run_config和model_audit，三模型记录完整同一快照以保持collect的公共源码一致性。

服务器只需通过GitHub同步完整分析包（含新增training_snapshot和source_manifest），不需恢复仓库旧训练目录、不需Git历史/联网/额外安装。权重/runtime/外部组件仍使用原远程文件。原all命令即可重提，仍为pdgpu-3090三项独立单卡、各2000题、六出口12000决策，输出/汇总命令和协议保持。此次失败在vc之前，默认结果目录可继续使用。README与sync_files已更新，tests/build_mizar_ced_loop_exit_snapshot.py仅为维护者从Git复现快照的本地工具，不在服务器自动执行。

本地完整28项检查通过、零跳过。新增回归覆盖用户原训练目录缺失场景、无Git历史也能CPU预检、94文件/原contract摘要一致、错误runtime/递归SHA/改动/额外源码拒绝、CRLF归一化、三模型同一公共来源及真实历史route导入（仅音频I/O包为显式占位，未加载生产音频/权重）。原真实小型CPU eager/SDPA T2/native、提前出口隔离、MeSH query、FP32严格复制和合成2000题打包回归均通过。首次新增测试因全局JSON mock误拦截源码manifest读取而失败，缩小mock作用域后通过，首次报告另存sources_first_validation。最终audit_reports/mizar_ced_loop_exit_analysis_validation.json为PASS_LOCAL；Python3.10语法及diff检查通过。继续本地代码→用户GitHub同步→远程执行，本轮未commit/push或实际提交GPU，真实checkpoint/runtime SHA匹配和3090全量成功仍待用户回传。


## 2026-12-15：Mizar S1 CED 三checkpoint循环出口诊断，MMAU1000＋MMAR1000，3090隔离交付

用户批准此前方案并要求落代码和提交命令，网络中断后继续完成。新增独立code/RSmol/mizar_ced_loop_exit_analysis/与run_mizar_ced_loop_exit_analysis_3090.sh；原训练、共享循环实现、CED加载器/生成器、原评测和其他分析源码未修改。本地Windows维护代码，经用户GitHub同步到远程Linux，生产权重/音频/GPU仍在服务器；本轮未自动stage/commit/push、访问生产资产或执行真实vc。

严格固定三个完整音频step17313 checkpoint及各自formal/runtime.json：base=mizar_s1_ced_small_gbs256_5090/formal_20261026_193830617147305；recursive=mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_20261028_160823559722647；mesh=mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256；路径根outputs/RSmol，checkpoint均formal/checkpoints/model--step-17313.ckpt。复用相应训练合同/源码/资产/step/geometry8,8,4和完整state_dict strict验证，不恢复optimizer/scheduler/RNG。基线沿原构造/validator但先转FP32目的张量再strict复制以免初始化dtype提前舍入；两循环模型直接调用各自原严格loader。当前本地缺mellow_official_training_c8204d8_adamw_cosine训练目录，远程需保留匹配源码及原组件资产；提交前检查缺失入口，CPU/GPU真实加载仍拒绝源码SHA不符，不猜形状/不关闭身份校验。可用--route-base指定同一原源码的存放目录。

完整MMAU1000与MMAR1000，不筛clean正确/音频依赖，不复用tracing入选子集。原官方metadata/scorer只作artifact审计，不运行自由生成评分。MMAU原parquet行序、原metadata题面/选项/GT，ID.wav优先/原parquet音频fallback；MMAR原序/空槽/重复正文/真实选项数保留。MMAU三组331/230/439，MMAR四组43/404/412/141。GT规则：MMAU唯一原文精确匹配优先否则首个lower+strip匹配，MMAR要求唯一lower+strip匹配；不剥官方正文中F. Scott等标签形状文本。MMAR无映射/歧义GT留完整分母计错，GT NLL/margin为null并报告有效分母，不硬编码995子集。

原CED fixed20 mono32k中心裁剪/右补后拆两10秒、在线CED与各checkpoint自己的已训练mapper/LM保持，126audio+SEP0+原小写题面/EOT/可见bang右填256=383，首答案logit382。FP32/eval/noAMP/TF32off/seed1234/attention_mask=None/use_cache=False。裸小写a…f不同普通单token，不拼候选正文、不加only-letter指令。记录原logits、完整49152词表logsumexp/熵/argmax、词表概率p和候选归一化q、letter_mass、两种NLL、H(q)/logK、margin和逐题预测；NLL_vocab−NLL_choice=−log(letter_mass)，诊断accuracy不冒充官方生成分数。

六个出口：base_full原生30层；recursive_t1完成prefix5+middle10后接同一coda5，recursive_t2原生5+10x2+5；MeSH初始化slot0原输入、保留原prefix写/read。记H0为首遍输入、C1为首遍输出、M1为write1(queryH0,valueC1)后的memory、H1=原read1(M1,H0)。mesh_t1_direct=原read2(M1,H0)接coda；mesh_t1_bridge=原read2(M1,H1)接coda；mesh_t2=原read2(M2,H1)接coda。两提前出口均在第二遍计算/写入前完成，全部383位置进入coda，只有一次final norm/head；router query不是core输出。direct→bridge观测query变化，bridge→T2固定最终query/router观测第二遍写入。每benchmark首3/末题及resume首个新题全词表T2对齐原生forward，atol/rtol2e-5；原base只读核验真实30层轨迹。前后完整参数/buffer摘要及源码/输入复核，memory不跨题。

每题所有出口一起checksummed+fsync落questions.jsonl；相同模型/输入/协议/环境/源码目录可续跑，题序要求原始有序前缀，仅备份修复不完整末尾，完整坏行/重复/异源拒绝。每target输出run_config、完整input_manifest、逐题JSONL、analysis_report、summary JSON/CSV、paired_summary CSV，base配对CSV为空表。保存prompt token IDs、原metadata、waveform和各自prefix指纹，跨模型只比较同一原输入，不共享学得mapper输出。报告有整体/benchmark/能力组、纠错/退化、NLL/熵/margin变化、JSD及按题配对bootstrap2000次seed1234的95%区间。

远程仓库根同步后：bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh all --check-args；随后同命令去掉--check-args。all只提交三项，每项pdgpu-3090/1GPU/8CPU/32G/1node，一个模型顺序处理完整2000题，共六出口12000决策；支持base/recursive/mesh单独重提。原镜像与mellow_c8204d8，不安装依赖，无单独smoke作业。--check-args不读资产/不写结果/不调用vc。默认output根outputs/RSmol/mizar_ced_loop_exit_mmau_mmar_step17313_fp32_3090_v1，target各自子目录；log/mizar-ced-exit.<tag>.*为提交及作业日志。SUBMITTED不是PASS。

三项report都PASS后，在code/RSmol执行bash mizar_ced_loop_exit_analysis/run.sh collect。CPU汇总不读权重/音频、不用CUDA，核对同一2000题/原输入指纹/完整覆盖，合并六出口和三模型完整出口两两比较，生成combined下merged questions/paired changes/summary JSON及CSV，并打包默认output根/mizar_ced_loop_exit_results.tar.gz。用户回传整个tar.gz即可本地逐题分析，包不含权重或音频。详见新包README及sync_files.txt。

本地22项全部通过、零跳过：真实小型30层/20物理层Llama在eager/SDPA的完整出口与原生logits逐值相同；MeSH两query独立native snapshot复算、第二遍/第二write干预不影响提前出口、跨题隔离、383位置完整coda、参数保持、基线FP32严格加载/具名DDP复制通过。另含明确合成2000题/12000决策完整合并打包、原序续跑/坏行/身份拒绝、配对bootstrap及模拟vc三项失败继续。Python3.10语法、两份Bash语法及git diff --check通过。Torch2.9.0+cpu/Transformers4.54.1为本地既有测试依赖；沙箱拒绝读取/临时文件后获准沙箱外复验，首次沙箱失败和首次空CSV导出失败保留，最终audit_reports/mizar_ced_loop_exit_analysis_validation.json为PASS_LOCAL。未验证生产checkpoint/CED音频/CUDA/3090运行，不登记远程PASS。


## 2026-12-15：交付schema104两遍Orthograd checkpoint的1000步选项范数诊断

用户确认计划授权落代码。隔离复制samsone356m_s2_twopass_option_orthograd到code/RSmol/samsone356m_s2_twopass_option_orthograd_diagnostic，新增run_samsone356m_twopass_option_orthograd_diagnostic_8gpu_3090.sh。原两遍训练/eval、三组旧范数诊断/旧源码身份及共享依赖214份保护文件原字节保持；新实现不导入旧公共诊断、不扩展旧all，不要求重跑原三组。Windows本地代码→用户GitHub同步→远程Linux生产权重/封存S2/音频/GPU，未自动stage/commit/push、安装联网、读取远程权重/库或实际提交GPU。RM仅前插保留写入前最新全部原字节。

精确固定/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1/formal_20261214_132552594086383/formal/checkpoints/model--step-12789.ckpt。原发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8完整strict构造后恢复schema104/原route/完整recipe-loss/三epochstep12789游标[3,0]/geometry/冻结值/head绑定/完整model和原optimizer-RNG载荷，不接受同形状其他路线，仅加载模型含学得projector/LM32/FinalNorm/gate，不重置gate。新建AdamW/局部LR和seed随机状态，不恢复原optimizer/scheduler/RNG。指定输入完整路径固定，内容比较完整bytes/SHA，resolve挂载路径不参与跨节点内容身份；CPU/GPU初始化、准入、模型source审计和最终复核复用已修复规则，真实内容变化仍拒绝并列expected/actual。

母本loss.py/recurrent/data/options/initialization/released_state/native文本/清洗/staging九文件原字节复制，optimizer_update保留母本AST算术。L1～13→共享L14～25两遍且两遍concat gate→各自完整共享L26～32/FinalNorm/head，51训练block，最终T2单出口44block，无T3。首字母有效选项去均值x/r，r>1e-4用r.detach()*(x/r.clamp_min1e-6)，只detach分子，前向原logits（FP32舍入范围）、反向径向零/切向1，均值/非选项直接梯度保持，小模长恒等。全34111 gold集合CE出口权重.20/.80，T2首字母后正文/分隔符/EOS原始CE beta1，两独立全rank/GA样本-token分母/world抵消DDP，不除GA，无R/tau/附加惩罚；原生因果/answer cue/EOS掩码/500上限不截断保持。

8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8/Transformers4.54.1、FP32/noAMP/noTF32/noScaler/noClip/noCheckpointing/noCache、micro2/GA4/GBS64、seed1234、封存S2。冻结audio/SEP/绑定embedding-head，projector/LM32/FinalNorm/gate训练，dropout.5和原两组AdamW/LR。原3epoch日程从局部0重新运行1000更新，N272824时仍12789日程/warmup640；同前三组epoch0数据顺序，不压缩日程。完全不保存checkpoint；1000步/40条统计和覆盖/冻结值通过后report PASS/optimizer_steps1000/diagnostic_records40/checkpoint_saved=false，不宣称新三epoch完成。后台raw复制可在预算结束停止并核错误，按owner清理，不等待全库完成。

仅step25、50……1000统计当前更新全部rank/GA真实样本（通常64），训练前向/本次optimizer更新前口径，40条打印并写formal/metrics.jsonl。option_diagnostic取原生answer cue末尾首答案字母预测位的有效候选token原始logits：T1/T2原始及去均值L2/准确率/最大选项条件概率/低范数比例、逐样本T2/T1平均及有效分母数、T1→T2错对转换/净纠错/预测不变、两端均错且同选项子集增信及数量，空组null，无T3。直接复用原双出口，不增加额外forward/监督，监测无梯度。保留母本loss分项/N-U/LR/梯度性能，记录有序current_batch_sha256。

本包独立compare支持旧三个目录及本新目录，原结果不重算，核精确来源/完成/40间隔/指标出口、同数据几何/全rank覆盖/每步batch和主LR（仅容差浮点约1e-21舍入）。最终出口Full32 T1、普通CE和LN T3、Orthograd T2，循环共同看T1→T2。stdout给全40点/前后10点/四阶段样本加权汇总，--csv160条；错误不变子集按自身数量加权。四组循环次数/深监督权重/原checkpoint不同，不作单因素因果断言。已只读核验用户同步前三组20261213_211741626042360真实各40点/2560观测和来源/匹配，文件SHA与此前一致，无Orthograd新训练分数冒充。

最终完整离线CPU9/9通过0skip，50.545秒，源码稳定；真实小native32/34111头/完整BPE/eager及SDPA，独立完整尾部/51block/两gate两head、未来答案因果、母本与监测开关loss/全部梯度/RNG逐值一致、正交CE解析VJP/低模长/multigold；schema104完整mmap恢复学得gate、错schema101/route/step/监督权重拒绝、新AdamW空状态与原LR逐步一致、跨挂载JSONsource审计一致和真实内容修改拒绝通过。两个真实Gloo OS进程运行生产trainer1000步/40记录/尾5样本空微批/零checkpoint、model_bundle=None实际节点准入→构建source审计→最终复核通过；1000步用明确小参数夹具，不声称生产模型1000步实跑。CPU准入配置JSON、实际Bash语法/预览/失败零vc/仅CPU零vc/成功一次8卡提交和空格路径、四组完整合成日志CLI/160CSV/错批次拒绝通过。Windows既有torchaudio ABI适配只测试，沙箱拒读依赖后经授权离线验收，无安装联网；未读取远程生产权重/全S2或实跑CUDA/NCCL/3090，显存吞吐和实验结论待远程。

交付本包README/parent_sources/sync_files及audit_reports/samsone356m_twopass_orthograd_diagnostic_{protected,validation,previous_inputs,delivery}.json。当前新源码SHA faac674b088920a482cc665311a5feda0f35a893e4cc5b82336d21b07c917acc；旧三组诊断源码SHA a1a35c510acf8de1e2edfff09da0246249ed6395daa176ef8acc33b3a6a52edc保持。本地按新包sync清单审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_twopass_option_orthograd_diagnostic_8gpu_3090.sh，无target参数，提交一个8卡作业。--check-args纯预览、--preflight-only仅CPU，无resume/smoke/save开关。独立outputs/RSmol/samsone356m_twopass_option_orthograd_diagnostic_from12789_1000updates_fp32_v1/<tag>/formal，log在code/RSmol/log/samsone356m_s2_twopass_option_orthograd_diagnostic；勿复用旧admission。README有四组比较命令，前三组不用重跑。

## 2026-12-15：修复Eureka两组MMAR已生成1000题后GT映射中断评分，支持原raw直接CPU恢复

用户回传两个MMAR都在scoring阶段失败、rows_completed=1000，原ID BV1NtQuYTELJ_00-00-00_00-00-26的GT为American换行Colombian，原选项分别American/Colombian。上一版first_letters将无法映射单一槽的GT直接raise，阻止后续官方scorer；属于本地评分逻辑缺陷，不是生产推理失败。现仅修改eureka_s2_checkpoint_eval/scoring.py、benchmark.py、summary.py及本包说明/测试；原训练、输入、生成runtime、权重、原metadata、共享官方scorer保持。

首字母策略v3：无法映射的GT记录unmapped_gold、gold_letters=[]、计错并保留完整1000/1000/3000分母；报告原ID/行号/GT/原槽，不猜语义标签、不把多答案强制拆成可接受任一字母、不排除行。同正文重复槽仍等价接受。MMAU/MMAR官方scorer继续读取原完整raw文本，两个指标独立语义。summary新增同benchmark两模型first_option策略一致检查。

仅显式--score-only接受初版已知生成源码SHA ce2c9541de12e7f9a375030334759dd797e4569ebe05b78ce113c5f7996bc3b5；普通生成/续推理不允许旧源码，未知producer仍拒绝。旧输出必须完整1000/3000，checkpoint/run/protocol/catalog/records/元数据与scorer/逐行checksum/首题证据等原检查保留。原run_config及生成证据不改，evaluation_report另记generation_source_sha256和scoring_source_sha256；不要求改写source或删除旧raw。当前新源码4d2dd4155e9a95965d2701ca93a2b8f2994fad64bdc3624933d4c17b7e8891a2。

CPU定向回归4/4、0skip通过，行为10.643秒/含交付检查43.726秒。五类不可映射GT保留完整分母、等价重复槽/Unicode/音名及ADQA原v3规则通过；两个模型各1000条初版保存结果夹具在独立无Torch/Transformers进程中、源音频已删除且无权重条件下，经实际CLI CPU重评分并调用原官方scorer，补齐official_evaluation.txt/predictions_official.json/first_option_report/scoring_report/evaluation_report，官方完整1000分母、原始预测文本逐值相同，全部原run_config/catalog/records/raw/progress/首logits原字节保持。未知源码、错catalog/protocol、损坏raw/首题artifact、999条不完整、普通旧源码续推理均拒绝，当前源码接受；汇总拒绝不同评分策略。143份原依赖保护、164同步路径、Bash和Python3.10及原RM历史保持。流程保存结果为显式夹具，未读取用户远程raw或提交GPU，不冒充实际准确率。

本地依原sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后执行bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh all mmar --score-only，一次CPU恢复loop和baseline两个原目录，不重新推理/不提交GPU。也可分别loop mmar --score-only和baseline mmar --score-only。如其他旧版生成作业仍运行，待完成后再同步共享源码，避免收尾源码变化检查失败。结果仍在原两个mmar目录，查official_evaluation.txt/first_option_report.json/scoring_report.json/evaluation_report.json。RM本条仅前插，保留写入前最新全部历史原字节。

## 2026-12-15：交付Eureka两个step8526 checkpoint的MMAU/MMAR/ADQA六项原生评测

用户确认计划后授权实现。隔离新增code/RSmol/eureka_s2_checkpoint_eval/及run_eureka_s2_checkpoint_eval_3090.sh，不修改现有训练/旧eval/共享reader和scorer。仍Windows本地代码→用户GitHub同步→远程Linux持有生产checkpoint、原发布模型、数据/音频及GPU；未自动stage/commit/push、安装联网、读取远程权重或提交真实GPU。RM仅前插并保留写入前最新全部历史字节。

精确固定loop=eureka_instruct_s2_l9_22x2_audioKV_delta_ce_addlora_r16a32_bm1_w02w08_bf16_1epoch_gbs32_8gpu3090_v1/formal_20261214_121110823484145/formal/checkpoints/model--step-8526.ckpt，baseline=eureka_instruct_s2_singlepass_lora_baseline_bf16_1epoch_gbs32_8gpu3090_v1/formal_20261213_224842823918283/formal/checkpoints/model--step-8526.ckpt，均在原outputs/RSmol下，不寻找latest。分别实际schema7/schema2、1epoch/step8526/cursor[1,0]，真实训练构造器从models/Eureka完整初始化后strict恢复全部模型；mmap/weights_only避免实体化未用AdamW moments，不构造optimizer、不恢复scheduler/RNG、不读取S2库。核完整recipe/adapter/geometry/checksum、初始化small_files/shards/revision、每tensor键shape/dtype/finite、冻结原发布值与摘要、绑定embedding/head、具名参数库存和加载逐值相等。

loop使用当前实际eureka_s2_l9_15attn2_l18_26x2_options_answer decoder：Front L1～8，Core L9～22总两遍，Coda L23～28，最终T2为42block/一次FinalNorm；第二遍Base+同一学得primary+独立pass2，r16/a32，恢复P/RMSNorm/b2/e2不重置。仅token_type_ids==3的Audio使用本物理层首遍post-RoPE KV，其他全部位置更新且全局位置/因果不改。baseline实际单遍28block/一次FinalNorm、全层primary LoRA。普通CE双出口.2/.8仅训练使用，推理不计算loss、不应用LogitNorm、不混合T1/T2。原参数BF16/新增FP32，eval/inference_mode/BF16 autocast/SDPA，batch1/seed1234/TF32off。

两个真实训练decoder禁止外部增量cache，统一逐token完整前缀重算，每次loop内部首遍Audio KV重建；每次生成原音频编码/MoE一次，首题完整重复生成校验另编码一次。生成用完整151936词表、greedy/beam1/max512/repetition_penalty1.05/EOS151645/PAD151643，原生过滤ID<151676后decode(skip_special_tokens=True)，不额外strip。首题same-shape实际训练最终出口/推理/重复逐值一致与完整重复tokens/text/input校验，保存first_step_logits.pt；不套旧BF16 cached/full跨形状门槛或FP32替代正式生成。

MMAU完整test-mini1000原Parquet物理序、MMAR完整1000原metadata序、ADQA完整eval.jsonl3000原物理序，原问题/选项槽序/空槽/重复和原GT保留。与训练相同原生audio-first chat、enable_thinking=False及assistant空think generation prefix；原Question+a) choices，不追加reply-only/letter-only/answer cue，不做Samsone小写ASCII清洗。原SoundFile FP32→native mono16k→pad1280→numpy mel128/chunk3000全录音，不截30秒/500token，完整音频+prompt+512超32768明确失败。

同份raw生成同时输出归一化开头首选项字母分数（不比较正文、空答/非法计错、等价重复GT槽接受）及文本分数。MMAU/MMAR原官方scorer读取原始generated_text、完整1000分母；ADQA沿用原adqa_choice_exact_text_or_explicit_label_v3的parse，本地Top1非官方，完整3000分母、无效CSV留空。first_option_report.json/scoring_report.json/evaluation_report.json明确分开，不将字母分数称官方文本分数。生成函数不接收GT。

六个独立pdgpu-3090/1GPU/8CPU/32G/1node、原镜像和Eureka环境，无DDP。MODEL=loop/baseline、BENCHMARK=mmau/mmar/adqa；all all先顺序两次CPU模型恢复、共用三catalog、核两模型原生prompt摘要相同、释放CPU模型后才六次vc，模型/数据/提交失败隔离。节点复核checkpoint/catalog/prompt/assets/source/environment绑定。完整相对路径+encoded SHA适配hpc/cloudstorfs挂载别名；独立输出锁、raw/progress逐题checksum/fsync、partial先备份、同身份只补缺题，完整worker重跑零生成。--score-only无权重/音频/ML加载；官方重评分仍需原scorer。summary只CPU汇总六份完成结果并拒绝题面/评分不一致。

最终完整离线CPU11/11通过、0skip，行为286.530秒/含交付检查297.912秒；受测源码SHA256 ce2c9541de12e7f9a375030334759dd797e4569ebe05b78ce113c5f7996bc3b5，全程保持。真实小native28/Whisper2/MoE/完整原生BPE与151936头/WAV、实际训练payload序列化/mmap恢复、独立逐步greedy及全部学得state、六项真实reader/scorer完整条数/13题中断续跑/partial备份/完成不再生成、独立CPU重评分、六vc参数/失败隔离、真实Bash和六项汇总通过。143份既有源码保持、164同步路径存在且不被Git忽略、原RM尾部保持。数据cohort/生产权重及vc准入为明确合成夹具，不冒充生产准确率。开发中Windows测试夹具patch.dict(os.environ)恢复空值删除注入Git配置，导致行为11项通过后的Git检查失败；已改为仅传子进程环境，最终整轮通过，报告runs保留历史。未运行生产checkpoint/CUDA/NCCL/3090，不声称显存/吞吐/模型成绩已验证。

交付README/parent_sources/rm_before/sync_files与audit_reports/eureka_s2_checkpoint_eval_validation.json。用户本地按sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后分别bash code/RSmol/run_eureka_s2_checkpoint_eval_3090.sh loop mmau、loop mmar、loop adqa、baseline mmau、baseline mmar、baseline adqa；或用all all一次六项（二选一）。默认outputs/RSmol/eureka_s2_checkpoint_eval_native_bf16_t512_v1/{loop,baseline}/各固定formal_run/step-8526/{mmau,mmar,adqa}，各独立raw/报告。全部完成后bash code/RSmol/eureka_s2_checkpoint_eval/run.sh summary产comparison_summary.json/.csv。SUBMITTED仅入队，完成需evaluation_report PASS及1000/1000/3000覆盖。

## 2026-12-15：交付schema104两遍Option Orthograd最终step12789的MMAU/MMAR/ADQA，各单张3090

用户确认调研计划并授权实施。隔离新增code/RSmol/samsone356m_twopass_option_orthograd_eval/和run_samsone356m_twopass_option_orthograd_eval_3090.sh。精确固定samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1/formal_20261214_132552594086383/formal/checkpoints/model--step-12789.ckpt，不搜索latest；mmau/mmar/adqa及all只三项，各pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1。308份旧训练/评测/参考/vendor/资产/测试原字节保护，旧源码身份/输出/续跑保持。仍本地Windows代码→用户GitHub同步→远程Linux生产权重/数据/录音/GPU，未自动stage/commit/push、安装联网、读取远程checkpoint或提交实际GPU。RM仅前插，保留写入前最新全部完整历史原字节。

采用实际samsone356m_s2_twopass_option_orthograd初始化构造器，从原发布Samsone356M完整strict加载并核共同初始化SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，再安装实际schema104 decoder并恢复全部学得projector/基础LM32/各norm/FinalNorm/共享concat gate。严格schema104/route/step12789/预期游标[3,0]/三轮formal非smoke、保存actual rows重算geometry且总12789/计划保存步、完整两遍Orthograd recipe/checksum/初始化SHA、state键shape/FP32/finite、冻结原发布值/frozen checksum（encoder、SEP、embedding绑定head）/别名和绑定、具名训练分组及加载后全部逐值相同。旧三遍concat模型可具有相同state键shape，完整schema/recipe检查必须保留，拒绝schema101/102/103、错遍数/权重/detach/固定radius字段/clip等。只恢复模型，不构造optimizer，不恢复训练optimizer/scheduler/RNG，不扫描S2训练库；历史code/data seal仅溯源。

精确前向H0=Front L1～13(X)；H1=Gate(Core L14～25(H0),H0)；H2=Gate(Core L14～25(H1),H1)；Coda L26～32(H2)→一次FinalNorm/head。Core总两遍，学得共享concat逐通道gate在两遍后全位置均生效，包含首遍，不重置；Coda不回流，无第三遍/LoRA/delta/step bias。44block/2gate/1norm、原始T2；训练双出口51block/2gate/2norm。Orthograd变换只用于训练反向，评测不调用project/训练loss、不做T1-T2平均或.2/.8加权，不改字母likelihood；本路线没有R/tau或标定依赖，只保留共同原发布SHA检查。

44完整历史独立逻辑KV槽按13+12×2+7，保留原physical layer_idx/Parameter对象/全局位置/RoPE/native因果mask，不跨遍共享同物理层KV、不划分语义Prefix或冻结音频/题面。增量当前新token/分块按相同两遍及gate计算，每题新cache。核44槽长度/shape/FP32/独立内存、全1无padding batch1 mask、原位置和完整上下文；HF4.54首prefill原生空DynamicCache仅空壳转换44槽，带历史外来cache拒绝。首题实际多模态prefix prefill+两增量对实际schema104无cache完整前向，FP32 atol/rtol1e-4且argmax相同，参考共享只读权重不另复制整GPU模型；另有/无观察器完整tokens/text/prefix/prompt一致。观察器核44block/gate位于25和37 block后/一次FinalNorm/cache轨迹，正常逐题音频只编码一次，首题诊断有额外调用。

直接复用上一版成熟三数据集流程，data.py/score.py/preflight.py/benchmark.py原字节相同。FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off，原SoundFile FP32→各声道16k→mono→首30秒/右补480000→Whisper50/两learned SEP；原题原槽原序/native小写ASCII/精确answer cue，无额外chat/答题指令/题面EOS/固定256padding，GT不传generate。原Samsone API/HFgreedy/beam1/cache/max100/EOS0/原token映射decode-strip，8192完整prefix+100准入/不截断/不套训练500。MMAU完整test-mini1000原Parquet物理序/ID.wav优先否则原bytes；MMAR完整1000原metadata序/空槽保留、非995分析子集；原官方raw文本scorer和完整分母。强制成功原134M/356M FP32参考三artifact/完整1000PASS及协议/metadata/scorer/ID顺序/题面选项GT/音频内容一致，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32，可reference-root覆盖，跨模型权重不要求prefix值相同。

ADQA原data/ADQA/eval.jsonl3000原物理序、2～5原槽/空槽/重复/额外metadata和dataset相对音频，沿用原adqa_choice_exact_text_or_explicit_label_v3本地Top1、非官方脚本：正文优先/唯一native别名/原槽标签及匹配正文，音乐音名/Unicode/重复/空槽语义不改；解析不读GT，空答/非法计错、完整3000分母，CSV原选项正文/无效空白，不猜答案，csv_submission_ready独立标记；不依赖MMAU/MMAR参考。完整ADQA raw可无权重/音频/ML只CPU重评分，原raw保留另写v3目录。

沿用完整audio-root/dataset-relative路径+scope/编码内容SHA、原参考先比较再portable转换、节点实际挂载路径临时解析/根外绝对身份，避免hpc/cloudstorfs别名误报。CPU绑定checkpoint/source/catalog/assets/native_prompt，GPU节点复核、错误含expected/actual；JSON配置往返、输出锁/逐题fsync-checksum/partial先备份/同身份补缺/完成不重生成保持。all整模CPU只加载一次，同一模型完成三完整catalog/题面准入释放后才三个独立vc；共享模型失败零提交，单数据集/参考/提交失败隔离。check-args无ML导入/资产读取，preflight-only零GPU提交。

最终首次完整离线CPU27/27通过、0skip，主体332.038秒/总342.188秒，受测源码全程不变。真实小native32/eager+SDPA/非恒定学得gate，对实际schema104 two_exits T2/无cache完整重算与独立native Front/Core/Coda分段+显式F.linear门控参考，一遍/三遍/跳首gate负对照通过；六增量/分块/501长前缀/未来因果和44槽KV、51/2/2训练与44/2/1推理轨迹、生产960 gate实算/15:5GQA meta/1844160 gate参数、完整34111 BPE头/原生HF EOS-max100/实际WAV/有无观察器及清理通过。实际schema104 payload序列化、模型独立无optimizer恢复、全部学得参数逐值/冻结SEP与encoder/head绑定、错schema/route/step/cursor/两遍recipe/detach/weights/radius/clip/冻值/别名/shape-dtype-NaN/库存拒绝通过；没有执行训练project或引入R/tau。完整MMAU1000/MMAR1000/ADQA3000实际reader/scorer/journal夹具、完成不重生成、ADQA13+2987/partial备份、跨checkpoint输出拒绝、CPU绑定/参考变化、双挂载根reader/hash/绑定/生成及完成续跑、单CPU释放/三任务资源/参数/失败隔离、实际Bash无ML预览及CPU重评分通过。合成MMAU/MMAR25%/250空答及ADQA60%/600空答只验收流程，不是模型成绩。

真实输入审计55.121秒通过：MMAU/MMAR本地各1000 metadata原生BPE题面与既有摘要相同（metadata序，不冒充Parquet物理序/完整音频/远程参考检查）；ADQA3000全部原编码音频/metadata/catalog/BPE与原始审计相同，原1空槽行/75重复候选行保留，11913非空候选五种解析及空槽标签无效全通过。prefix宽MMAU65～178/MMAR65～245/ADQA67～311，完整8192预算满足。小audio/features/发布构造/生产权重/vc为明确夹具；Windows既有torchaudio ABI适配仅测试启动器，沙箱拒读已有依赖后经授权沙箱外离线核验，无安装联网。未读取远程生产checkpoint或运行CUDA/NCCL/3090，不声称准确率/显存/吞吐通过。

默认独立outputs/RSmol/samsone356m_twopass_option_orthograd_eval_fp32_v1/twopass_option_orthograd/formal_20261214_132552594086383/step-12789/{mmau,mmar,adqa}；log和提交报告在code/RSmol/log/samsone356m_twopass_option_orthograd_eval/。交付README/parent_sources/rm_before/sync_files与audit_reports/samsone356m_twopass_option_orthograd_eval_{validation,inputs,delivery}.json。用户本地依sync_files审阅commit/push，经GitHub同步后远程RSLAM根git pull --ff-only，再分别bash code/RSmol/run_samsone356m_twopass_option_orthograd_eval_3090.sh mmau、同脚本mmar、adqa，或all一次三项（二选一）。最终evaluation_report PASS/rows_completed1000-1000-3000，MMAU/MMAR official reported_rows1000、ADQA scoring.total3000；SUBMITTED不等于完成。当前评测源码身份890a0d4949306e490c895360e4ea3352367881dc0f7caf678eb10d1adb5d7389。

## 2026-12-14：交付Samsone356M L14～25两遍双出口、前向恒等选项正交梯度训练

用户确认计划后授权，从run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh及samsone356m_s2_multipass_option_logitnorm完整复制隔离新增code/RSmol/samsone356m_s2_twopass_option_orthograd/和run_samsone356m_twopass_option_orthograd_8gpu_3090.sh。原三出口、标定、后续LoRA/delta及共享依赖212份原文件按SHA逐字节保持。仍Windows本地代码→用户GitHub同步→远程Linux权重/封存S2/音频/GPU；未自动stage/commit/push、联网安装、读取远程生产权重或实际提交GPU。本RM仅前插，rm_before.json记录写入前最新历史字节/SHA，全部原字节保留。

Front L1～13一次，原共享Core L14～25完整序列总两遍，两遍均使用原共享concat逐通道Gate（W0/b−2）；融合H1/H2各走同一完整Coda L26～32及FinalNorm/head，Coda不回流Core。无第三遍前向/出口，原基线无独立pass3参数。训练13+24+14=51block/2Gate/2Norm/2head；仅最终T2推理44block/2Gate/1Norm。所有Core/Gate/Coda/Norm仍完整反向共享，不除pass数。T1 head仅每题首字母预测a−1行，T2 head合并首字母和后续全部有效答案预测行；完整Coda保持，prompt/pad无训练词表矩阵。

彻底移除本版固定R/tau和标定依赖。每题/每出口仅有效选项logits去均值得x，r=x.norm；r>1e−4时x_tilde=r.detach()*(x/r.clamp(min=1e−6))，否则x原值。只分子detach、分母完整梯度；可微均值加回、可微scatter仅有效真实槽，完整34111词表CE/gold集合logsumexp概率和、非选项及Label Mass监督保留。前向等于原始logits/CE/Label Mass（FP32舍入范围），反向I−xxᵀ/r²，径向0/切向1×，均值和非选项梯度保持；零/阈值分支有限梯度。无固定置信度上限及附加惩罚。K2中心化空间一维会失去区分方向梯度，文档明确，本封存S2严格四有效选项。正文、共享参数及AdamW仍可改变原模长，不保证T2/T1趋近1。

L_letter=Σ样本(.20 CE_T1+.80 CE_T2)/N_global，L_text=Σ最终T2原始logits上首字母之后分隔符/正文/EOS的CE/max(M_global,1)，L=L_letter+1.0L_text。N/M独立覆盖整个update全部rank和GA，world/N及world/max(M,1)抵消DDP平均、不额外除GA；dummy零贡献，M0保护且不放宽原生至少首字母+EOS验证。EOS/PAD同0仍按原response/attention边界保留EOS；首字母不重复进入正文。两个原始出口指标、首字母CE和仅T2/T1比值日志，全部三出口相关源码探针/报表/推理同步移除。

首次仍原发布Samsone356M samsone_356m_model_bf16.ckpt严格全量加载，SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8；训练projector/原完整LM32及Norm/Gate，冻结eval音频encoder、冻结SEP/绑定embedding-head。8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8、FP32/noAMP/noTF32/noScaler/noCache/noActivationCheckpoint/noClip；3epochs/seed1234/micro2×GA4×8=GBS64、完整sealed S2/完整原生答案和EOS/500上限不截断。AdamW(.9,.999)/eps1e−8/WD.01，Gate max4e−5/min2e−6、其他max1e−5/min1e−6、ceil5%warmup+cosine；N272824时仍12789updates/warmup640，远程重核。

新schema104，route=samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1，独立默认output/index/log/tmpfs前缀。严格本recipe/source/data/init/environment/具名optimizer/frozen/tie/游标恢复，拒绝schema101/102/103、三遍/固定R/错误detach和权重等旧合同；初始仍原发布新训练，仅本版同合同最新完整且未完成checkpoint续训。每半轮完整模型/AdamW/moments/两组LR/cursor/各rank RNG原子保存、保留最新4份、日志超恢复点备份回退、原owner tmpfs后台raw复制完成再切换保持。CPU环境/完整数据stat与原生索引/完整初始化准入成功才一次vc，失败零提交。可直接正式提交，独立smoke可选而非前置门槛。

最终完整本地离线CPU12/12通过、0skip，主体84.060秒/总88.868秒；源码全程稳定，212份保护文件未变。真实小native32/eager+SDPA/34111头/BPE/WAV，独立原生Front/Core/Coda分段及显式F.linear门控参考/51和44轨迹/2head位置、完整梯度和共享Coda累加、未来因果/首字母与正文EOS掩码、多gold/无ASCII误并通过；前向原值/全词表CE/Label Mass、解析VJP径向0/切向1/均值及非选项直接梯度、零/小范数/精确阈值/上方与二选一边界通过。两个真实CPU Gloo进程生产optimizer_update在不等token/空micro/实际尾批1样本空rank和全局M0上独立手算梯度通过；实际3轮完整trainer、step1中断到step6恢复，全部模型/AdamW/具名库存/scheduler/cursor/各rank RNG逐值完全一致atol=rtol=0，独立2步smoke保存重载通过。严格schema/旧loss拒绝、CPU准入JSON往返/发布SHA守卫、原始T2/HF greedy与独立逐步44block一致、实际Bash资源/CPU失败零vc/preflight-only零vc/一次vc夹具、20份Python3.10解析/两Bash语法/LF与同步清单通过。小audio/features/生产资产与调度接口为明确夹具，Windows torchaudio ABI适配仅测试；未跑生产checkpoint/CUDA/NCCL/3090，不声明显存吞吐收敛已验证。一次测试仍匹配旧错误文案失败已留历史，修正断言后完整通过，生产数学实现未改变。沙箱拒读既有soundfile依赖后获准沙箱外离线验证，无安装联网。

交付README/parent_sources/rm_before/sync_files及audit_reports/samsone356m_twopass_option_orthograd_{protected,validation,delivery}.json。用户本地按sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_twopass_option_orthograd_8gpu_3090.sh即可正式训练；--check-args/--preflight-only/--smoke-updates 2均可选，首次不传旧checkpoint。正式须training_report.status=PASS/完整3轮覆盖/精确total_steps/最终checkpoint逐值重载；inference.py只恢复本schema、无训练库/损失变换、原始T2无cache，旧评测需新适配。源码SHA256 d735aba292f1a448595fd777658b9cb2a9ab5c1b6fc96994586d9b0da1cd8ad5。

## 2026-12-14：原地交付Eureka L9～22总两遍、叠加primary＋pass2 LoRA、双出口普通CE

用户确认总共两遍（首次＋一次重复）、第一/第二字母loss权重.2/.8，并明确删去LogitNorm、改回普通CE，保留双出口与字母/文本独立项；按确认计划直接更新原run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh及同名训练包，入口文件名保持。工作区已有两遍/叠加LoRA准备，本次在此基础上完成原始单target CE、合同/测试/文档和交付，未覆盖其他任务。Windows本地核心代码→用户GitHub→远程Linux模型/S2/录音/GPU边界保持，未自动stage/commit/push、安装联网或实际提交远程任务。94份既有源码LF摘要保护；RM仅前插，写入前1337667字节及当前全历史原字节完整保留。

Front L1～8，Core L9～22十四层总两遍，Coda L23～28。移除旧L9～15层内双Attention、第三遍及pass3/b3/e3。第一遍完整序列；每个Core物理层保存自己的首次post-QKnorm/RoPE Audio-only KV，clone独立存储且保留图，第二遍只更新全部nonaudio完整Attention/FFN，按全局索引重组固定Audio KV＋新nonaudio KV，原RoPE/因果关系保持，不冻结连续Prefix、不混入首次Question/Options/答案KV、不跨层/forward缓存或append/detach。仅token_type_ids==3为Audio；audio_start/end、音频前模板、Question/Options/assistant空think/首答案预测位/完整答案EOS均第二遍更新。

一次重入U2=U1+sigmoid(b2)*RMSNorm(P*(Y1-U1))+e2，仅nonaudio；P2048×2048无bias单位阵、RMS gamma1 eps1e-5、逐通道b2 logit−1/effective约.268941、e2全零，残差加同遍输入U1。T1取首次原Y1完整出口，T2拼首次L22 Audio隐藏与第二遍Y2，各走完整共享Coda/FinalNorm/head；Coda不回流。训练8+28+12=48block/Attention/FFN、一次重入/两FinalNorm；仅T2推理42block/一次FinalNorm。

全部原Parameter和原模块冻结eval，含Whisper/完整音频MoE/Qwen3基础矩阵及norm/embedding绑定head/FinalNorm，只有冻结前端no_grad。全28层首次和共享Coda为Base+primary；Core第二遍为Base+同一份可训练primary+独立pass2，基础Linear仅调用一次，不复制/冻结/detach primary；最终loss对两份LoRA同时反向。七projection q/k/v/o/gate/up/down，primary r16-alpha32-drop0、pass2 r16-alpha32-drop.05，A Kaiming/B0；primary初始化值及全局CPU RNG与原单遍保持，extras fork隔离。新增30349312=primary17432576+pass2 8716288+P/norm/b2/e2 4200448；无第三遍参数。

彻底移除训练LogitNorm投影、R/tau/范数阈值及gold集合概率loss。两字母出口直接使用完整151936原始logits的F.cross_entropy，以原S2答案首token为单一target；选项gold等价集合仅合法性检查和原始日志，不合并其他正确文本槽的概率。L_letter=Σ样本(.2 CE_T1+.8 CE_T2)/N；L_text=Σ最终T2首字母之后分隔符/选项正文/EOS原始普通CE/U；L_total=L_letter+1.0 L_text。T1无后续正文监督，首字母不重复计入文本项。N/U独立覆盖整个update所有rank/GA，world/N/world/U抵消DDP均值，不再除GA；dummy空rank零贡献。head仅受监督前驱位置，文本按64位置块保持完整词表。原选项norm/mean/labelmass/accuracy仅no_grad诊断，不改logits/梯度，无旧低范数阈值统计。

8×pdgpu-3090/64CPU/256G/1node、原容器/Eureka/Transformers4.57.6，BF16前向/低秩矩阵乘法、新增master梯度AdamW FP32、原norm/gate/重入残差及CE FP32累积、SDPA/noTF32/noScaler/noActivationCheckpoint保持。1epoch、micro1×GA4×8=GBS32、seed1234；原Samsone封存S2样本/原生Eureka完整录音及template/enable_thinking=False/完整答案+单EOS151645保持，无新增回复指令或截断。LR首1e-6→ceil5%warmup1e-4→cosine末1e-5，矩阵WD.01/norm-gate-bias WD0、AdamW(.9,.999)/eps1e-8、全部GA/DDP后一次新增global clip1保持。N272824时8526updates/warmup427/尾24/保存4263与8526，实际服务器重核。原shared/stage后台原字节tmpfs/owner清理/CPU seal-stat-token准入/一次vc/节点复核/torchrun8、输出锁/原子完整state和metrics恢复/覆盖及冻结检查保持。

新route=eureka_instruct_s2_l9_22x2_audioKV_delta_ce_addlora_r16a32_bm1_w02w08_bf16_1epoch_gbs32_8gpu3090_v1，schema7，输入索引标识two_exit_split_CE_v3。拒绝schema5三遍、schema6两遍LogitNorm及旧route/损失合同/权重，不混写已有结果；首次从原发布Eureka新训练，仅本版同合同最新完整未完成checkpoint可resume。完整原/新增模型、具名AdamW/moments、调度/游标/各rank RNG、代码/模型/数据/环境合同保存恢复；需最终training_report PASS/epochs1/完整覆盖/最终checkpoint逐值重读。后续eval需本schema7专用恢复。

最终完整本地离线CPU19/19通过、0skip，主体116.566秒/总127.934秒，源码SHA76e5751a71322095e19f02e0633276cf02637a4db7ab06673171691439767c68稳定；定向5项也通过。实际小native Qwen3-28/Whisper2/MoE/完整BPE151936头/WAV，独立dense QKV/原QK norm/RoPE/显式softmax/FFN/delta双出口输出及全部梯度、错误残差/detach反例、first Audio KV只读与原位置/causal无未来泄漏、48/42轨迹/两出口与primary共享及T1无重复参数直接梯度通过。独立W+2BA_primary+2BA_pass2输出/全部梯度、base一次/新增B0等价primary/异常bank复位通过；普通CE对原始全词表logsumexp和全部梯度/无logits修改/非选项分母梯度/同正文多gold但target不合并、零logits有限梯度/独立首字母和文本EOS前驱位置通过。生产meta30349312库存、实际2048/6144/16:8GQA BF16两遍block反向、所有原参数冻值/primary初始化保持通过。

两个真实CPU Gloo进程以不等token/空micro手算生产optimizer_update N3/U9、preclip3.4及一次clip更新一致；实际小模型完整trainer一轮/尾5样本空rank，step1中断至step2恢复，全部模型/AdamW/scheduler/cursor/各rank RNG逐值一致max_abs0。schema5/6、错rank/gate/loss/weight/缺模块/frozen拒绝、完整序列化及CPU准入/实际Bash预览ordinaryCE/无LogitNorm/失败零提交/一次8卡资源和空格路径夹具通过；16份Python3.10、两Bash/README命令、60同步路径和94既有来源保持。已有两遍准备的测试oracle负对照仍引用第三出口，已改为第二出口，未放宽误差阈值；最终全部通过。生产权重/封存数据/音频features/vc为明确小夹具，CPU ABI适配只测试；未运行远程生产checkpoint/CUDA/NCCL/3090，不宣称显存吞吐收敛已验证。沙箱依赖读取被拒后获准沙箱外离线验证，无安装联网。

交付原包README/sync_files和audit_reports/eureka_l9_22x2_addlora_ce_validation.json，旧报告仅对应旧实现。本地按sync审阅git add/commit/push，经GitHub同步后远程RSLAM根git pull --ff-only，再仍执行bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh。支持--check-args/--preflight-only；首次不传旧checkpoint。

## 2026-12-14：交付schema103 L14～28×3 delta LogitNorm最终step12789的MMAU/MMAR/ADQA，各单张3090

用户确认调研计划后授权实施。隔离新增code/RSmol/samsone356m_l14_28_delta_logitnorm_eval/及run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh。固定samsone356m_s2_l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1_fp32_3epochs_gbs64_v1/formal_20261213_131229936813710/formal/checkpoints/model--step-12789.ckpt，不搜索latest。mmau/mmar/adqa及all仅三项，各pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1。256份原训练/评测/参考/vendor/资产/测试原字节保护，旧源码身份/输出/续跑保持；本地Windows代码→用户GitHub同步→远程Linux生产权重/数据/录音/GPU，未stage/commit/push、安装联网、读取远程checkpoint或提交实际GPU。本RM仅前插，保留写入前最新全部历史原字节。

采用实际samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8训练初始化构造器，从原发布Samsone356M完整strict加载、核SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，安装实际schema103 decoder后恢复全部训练state，包括基础LM32/projector/各norm/FinalNorm、学得SEP、双LoRA及回环P/RMSNorm/双b/双e。SEP在本路线训练，不能按旧冻结SEP拒绝；冻结摘要只核本训练trainable_name定义（audio encoder、embedding绑定head等），学得SEP逐值恢复。严格schema103/route/step12789/游标[3,0]/3epochs/formal非smoke、按保存actual rows重算geometry且总12789/计划保存步、完整recipe及R3.5195/clip1/r8a16/回环合同、自身checksum/初始化SHA、state键shape/FP32/finite/冻值/frozen checksum/embedding-head别名及绑定/具名训练分组和加载后全部逐值相同。只恢复模型，不构造optimizer或恢复训练optimizer/scheduler/RNG，不扫描S2训练库；历史code/data seal作溯源。

精确路径：U1=Front L1～13(X)，Y1=Core_base L14～28(U1)；U2=U1+sigmoid(b2)*RMSNorm(P(Y1-U1))+e2，Y2=Core_base+LoRA2(U2)；U3=U2+sigmoid(b3)*RMSNorm(P(Y2-U2))+e3，Y3=Core_base+LoRA3(U3)；Coda L29～32(Y3)→一次FinalNorm/head。残差基点同遍U，delta同遍Y-U，先共享P再共享RMSNorm再逐通道gate，首遍直接Y1/无concat gate，Coda不回流；P/norm/b2/b3/e2/e3加载学得值不重置。仅Core15层七projection有pass2/pass3独立LoRA r8/alpha16/scale2/dropout0，第一遍/Front/Coda base only，无全层primary或merge；全宽LoRA4070400/回环926400合计4996800。推理62block/两reentry/一次FinalNorm、原始T3，不执行训练70block三出口/R-tau归一化/出口平均/候选likelihood或clip1。

新增62完整历史独立KV槽，保持原physical layer_idx/Parameter对象/全局位置/RoPE/native因果mask；三遍全部有效位置重算，无语义Prefix分割/音频KV冻结，不跨遍共享。增量仅对当前新位置计算对应U/Y回环，其历史在各逻辑槽中；每题新cache，bank finally清理。正式batch1无padding，显式完整全1 attention mask，拒绝缺槽/错位置/超上下文/别名KV。HF4.54首prefill原生空DynamicCache仅作为空壳转换为62槽，带历史的外来cache拒绝。观察器核真实bank轨迹、P和回环norm各两次且在28/43 block后、62槽/两gate/一次FinalNorm。首题实际多模态prefix prefill+两增量对实际schema103无cache完整前向，FP32 atol/rtol1e-4且argmax相同；另有/无观察器完整生成一致。参考共享只读权重，不另复制整套GPU模型。

直接复用成熟schema102三数据集流程，data.py/score.py/preflight.py/benchmark.py原字节相同。FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off；SoundFile FP32→各声道16k→mono→首30秒/右补480000→Whisper50/两learned SEP布局，SEP数值用新模型。原题原槽原序/native小写ASCII/精确answer cue，无额外chat/答题指令/题面EOS/固定256padding，GT不传generate；原Samsone API/HFgreedy/beam1/cache/max100/EOS0/原token映射decode-strip，8192完整prefix+100准入/不截断/不套训练500。MMAU完整test-mini1000原Parquet物理序/ID.wav优先否则原bytes，MMAR完整1000原metadata序/空槽保留、非995分析子集；原官方raw文本scorer/完整分母。强制成功原134M/356M FP32参考三artifact/1000PASS及协议/metadata/scorer/ID顺序/题面选项GT/音频内容一致，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32，可reference-root覆盖；学得权重与SEP改变允许多模态prefix值不同，原生题面tokens及音频处理一致。

ADQA沿原data/scoring：完整data/ADQA/eval.jsonl3000原物理序/2～5原槽/空槽/重复/metadata及dataset相对音频，原adqa_choice_exact_text_or_explicit_label_v3本地Top1，非官方脚本；正文优先/唯一native别名/原槽标签及匹配正文，音乐音名、Unicode、重复及空槽规则不改，解析不读GT，空答/非法计错，完整3000分母。CSV原选项正文/无效空白，不猜答案，csv_submission_ready独立标记；不依赖MMAU/MMAR参考。完整ADQA raw可无权重/音频/ML只CPU重评分，原raw保留另写v3目录。

完整audio-root/dataset-relative路径+scope/编码内容SHA、原参考先比较再portable转换、节点实际路径临时解析、根外绝对身份/ADQA原相对路径保持，避免hpc/cloudstorfs挂载别名误报。CPU绑定checkpoint/source/catalog/assets/native_prompt、GPU复核，错误含expected/actual。JSON配置往返、输出锁/逐题fsync-checksum/partial先备份/同身份补缺/完成不重生成保持。all整模CPU只加载一次，在同一模型完成三完整catalog/题面准入并释放后才三个独立vc；模型失败零提交，单数据集/参考/提交失败隔离。check-args无ML导入/资产读取，preflight-only零GPU提交。

最终完整离线CPU30/30通过、0skip，主体299.646秒/总303.840秒，受测源码全程不变。真实小native32/eager+SDPA、非零双LoRA及学得P/norm/b/e，对实际schema103 T3与独立dense W+2BA、六增量及分块/501长前缀/未来因果和全部62槽KV、错误U残差/Y-U/P-norm顺序/禁用或交换bank负对照通过。70/2reentry/3norm训练与62/2/1推理轨迹、异常清理/每题新cache、完整34111 BPE头/原生HF EOS-max100/实际WAV/有无观察器一致、学得SEP改变prefix而原题面及音频处理保持通过。生产960回环实算、15:5GQA meta/4996800计数、实际schema103 payload序列化/全部学得参数逐值/SEP恢复/冻结encoder/head绑定及错schema101-102/route/step/R/rank/alpha/beta/clip/SEP合同、P/norm/b/e/LoRA缺键shape-dtype-NaN拒绝通过。全MMAU1000/MMAR1000/ADQA3000实际reader/scorer/journal夹具、完成不重生成、ADQA13+2987/partial备份、跨checkpoint输出拒绝、CPU绑定/参考变更拒绝、双挂载根reader/hash/绑定/生成与完成续跑、单CPU释放/资源及失败隔离、实际Bash无ML预览/CPU重评分通过。合成MMAU/MMAR25%/250空答和ADQA60%/600空答仅验收流程，不是模型成绩。

首轮18核心中14通过、4error，三项公开HF生成暴露首次prefill传入原生空DynamicCache，另小encoder夹具无state使冻结反例StopIteration；接收仅原生空壳并构造62槽（不接受已有history），为夹具补冻结buffer后最终30项全通过。validation_runs保留完整历史，原训练数学和三数据协议未因此改变。生产初始化权重/小audio/features/发布构造与vc为明确夹具；Windows既有torchaudio ABI适配仅测试，沙箱拒读依赖后经授权沙箱外离线验收，无安装联网。未读取远程生产checkpoint或运行CUDA/NCCL/3090，不声称准确率/显存/吞吐通过。

真实输入审计44.415秒通过：MMAU/MMAR本地各1000 metadata原生BPE题面与既有摘要相同（metadata序，不冒充Parquet物理序、完整音频或远程参考准入）；ADQA3000全部原编码音频/metadata/catalog/BPE与原始审计相同，1空槽行/75重复候选行保留，11913非空候选五种解析与空槽标签无效全通过。prefix宽MMAU65～178/MMAR65～245/ADQA67～311，完整8192上下文预算满足。

默认独立outputs/RSmol/samsone356m_l14_28_delta_logitnorm_eval_fp32_v1/l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1/formal_20261213_131229936813710/step-12789/{mmau,mmar,adqa}；log和提交报告在code/RSmol/log/samsone356m_l14_28_delta_logitnorm_eval/。交付README/parent_sources/rm_before/sync_files和audit_reports/samsone356m_l14_28_delta_logitnorm_eval_{validation,inputs,delivery}.json。用户本地依sync_files审阅commit/push，远程RSLAM根git pull --ff-only，再分别bash code/RSmol/run_samsone356m_l14_28_delta_logitnorm_eval_3090.sh mmau、同脚本mmar、adqa，或all一次三项（二选一）。最终evaluation_report PASS/rows_completed1000-1000-3000，MMAU/MMAR official reported_rows1000、ADQA scoring.total3000；SUBMITTED不等于完成。当前源码身份21fcb52fbb7d7841815e15d65c0b35f4a3b312fb76dac08ec6445b096761e9b3。

## 2026-12-13：修复三组范数诊断的跨节点源checkpoint路径误判

用户回报full32/loop_ce/loop_logitnorm均在GPU-node admission失败，旧错误仅source checkpoint changed after admission，无expected/actual，发生于训练前。定位到源identity逐dict比较包含Path.resolve后的物理path，CPU/GPU不同挂载视图可在大小/SHA完全相同情况下误拒；同一缺陷也存在restore_source和后续model_audit.source整体比较。旧回传不足以确定远程实际不同字段，不断言文件真实变动或唯一远程根因。

新增公共source_identity.checkpoint_identity：输入仍须精确匹配用户指定protocol完整checkpoint路径，完整hash及文件大小与CPU准入严格比较，跨节点身份的path固定为该指定输入，不以当前节点resolve结果作为内容身份；实际内容不符报错含requested_path/expected/actual（含当前resolved路径、bytes、sha256）。restore_source继续前后stat稳定检查、原schema1/2/101完整模型/optimizer载荷/冻结值/head绑定严格验证，仅恢复模型。三组train的节点准入/最终复核和模型恢复均复用同一规则，后续source审计比较在不同挂载视图下稳定。未改原发布初始化、原loss/梯度/数据顺序/学习率/训练预算/打印指标。

补上此前测试缺口：三组真实源payload通过两种模拟resolved路径完整restore_source，跨JSON往返后CPU/GPU模型source审计相等；实际小文件同路径等长改内容或改大小仍拒绝，SHA/size不符含expected/actual，错误完整输入路径在读文件前拒绝。两真实Gloo进程三组各1000步/40条/尾5样本/零checkpoint的控制流测试改用model_bundle=None，覆盖实际节点准入、source身份检查、模型构建审计比较及最终输入复核；生产权重/挂载为明确接口夹具。最终完整离线CPU11/11通过0skip，117.94秒，源码稳定、116份原实现受保护文件未变。依赖读取沙箱限制后经授权离线验收，无安装联网；未读取远程生产checkpoint或实跑CUDA/NCCL/3090/vc。报告追加旧验证历史，不覆盖旧结果；RM仅前插并保留写入前全部历史。

更新公共README/sync_files和audit_reports/samsone356m_option_norm_diagnostic_source_identity_fix.json及delivery。修复源码SHA256 a1a35c510acf8de1e2edfff09da0246249ed6395daa176ef8acc33b3a6a52edc。用户依原公共sync清单审阅commit/push，远程git pull --ff-only后重新bash code/RSmol/run_samsone356m_option_norm_diagnostic_8gpu_3090.sh all，生成新的CPU admission和输出时间戳；不要复用旧admission，原checkpoint和失败输出无需删除。三组各8×3090/64CPU/256G、1000更新/25步打印/不保存checkpoint保持。未自动stage/commit/push或提交作业。

## 2026-12-13：Eureka单遍LoRA对照基线原地改为1 epoch

用户要求run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh作为对照也改1epoch，已直接修改原入口与训练contract.EPOCHS=1、节点完成验收epochs1及trainer文案。route/output/index_cache改eureka_instruct_s2_singlepass_lora_baseline_bf16_1epoch_gbs32_8gpu3090_v1，首次仍原发布Eureka新训练，旧2epochs checkpoint因route/recipe/调度合同不同而拒绝，schema2完整载荷格式保持。学习率按完整1epoch重新计算warmup/cosine，不截取旧两轮日程前半段；N272824时总8526updates、warmup427、尾24、保存4263/8526。其余8×3090/64CPU/256G/原镜像与Eureka环境、BF16前向、GBS32=micro1×GA4×8、seed1234、原全28层七投影r16-alpha32-drop0、全部原参数/音频MoE冻结、普通完整答案EOS CE、原S2与native enable_thinking=False输入、AdamW/LR/clip1/数据顺序和恢复机制保持。

adapters/model/data/decoder/checkpoint/preflight/staging七份生产实现与HEAD逐文件LF字节内容一致，trainer仅文案改one-epoch，循环训练实现未改。完整本地离线CPU13/13通过、0skip，主体81.308秒/总90.269秒，源码SHA66c43b927b5ce6be4ecef05ae508d18319d9342e4c2ccbe68a0e9bb35c10fc41稳定。含真实小Qwen3-28/Whisper2/MoE/完整tokenizer与WAV、实际2048/6144/16:8GQA BF16反向、原冻结状态与独立LoRA数学、普通CE及完整native输入/监督保持；与新循环版相同1epoch LR逐update一致，实际双Gloo进程trainer一轮/尾批空rank/半轮中断后完整模型-AdamW-scheduler-cursor及所有rank RNG逐值一致。Bash/vc为明确夹具，epochs1/独立1epoch输出、CPU失败零提交、一次8×3090资源/torchrun8通过；14份Python3.10语法、两Bash/README命令、58同步路径及80既有来源保持。现有测试依赖沙箱拒读后经授权沙箱外离线执行，无安装联网或远程提交；生产权重/CUDA/NCCL/3090显存吞吐收敛未运行。

新报告audit_reports/eureka_singlepass_lora_1epoch_validation.json，保留旧两轮报告；更新原README/sync_files与对应回归测试。本地按原包sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后仍bash code/RSmol/run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh，不传旧checkpoint。本条仅前插保留写入前当前全部RM字节及原记录尾部SHA，未自动stage/commit/push或提交GPU。

## 2026-12-13：原地更新Eureka入口为L9～22三遍Audio-only KV delta＋LogitNorm，1 epoch

按用户确认计划直接修改code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh及其对应同名训练包，保留文件名但实际结构全部更新；不再是旧L9～15层内attention2＋L18～26两遍。仍Windows本地代码→用户GitHub→远程Linux原发布Eureka权重/封存S2/录音/GPU；未自动stage/commit/push、安装联网或实际提交远程任务。94份旧答案区/基线/共享前端及指定Samsone参考源码LF摘要保护；RM仅前插保留写入前全部原字节，起始1316653字节尾SHA保持。

Front=L1～8、Core=L9～22十四层三遍、Coda=L23～28六层。首遍完整native序列，逐物理Core层保存首次post-QKnorm/RoPE的Audio-only KV。仅token_type_ids==3为Audio，audio_start/end、音频前模板、Question/Options/原生assistant空think/最后首答案预测位/完整答案EOS全部非音频位置在第二三遍重算完整Attention/FFN。内部AudioSlot按原索引拼装首次Audio KV和本遍新nonaudio KV，原全局位置/RoPE和按query/key位置的因果mask保持；不冻结连续Prefix、不混入首次Question/Options KV、不跨层/forward缓存。Audio KV clone只读、独立存储且保留autograd图，不detach；只有原冻结音频前端no_grad。

两次delta重入沿指定Samsone参考：U2=U1+sigmoid(b2)*RMSNorm(P*(Y1-U1))+e2；U3=U2+sigmoid(b3)*RMSNorm(P*(Y2-U2))+e3，仅nonaudio，P共享2048×2048无bias单位阵、RMSNorm共享gamma1/eps1e-5，独立b2=-1/b3=-2、独立e2/e3全零。残差加同遍输入U，先P再RMSNorm、再gate。每遍L22原Y出口与首次L22 Audio隐藏按原位重组，分别过完整共享Coda/FinalNorm/head得T1/T2/T3，Coda不回流Core。训练8+42+18=68block/Attention/FFN、两reentry/三FinalNorm；最终T3路径56block/一次FinalNorm。

全部原Parameter/原模块冻结eval，包括Whisper/整个音频MoE adaptor/Qwen3基础矩阵及norm/embedding绑定head/FinalNorm。保留Eureka原全28层七projection primary r16-alpha32-drop0，Core第二三遍各独立七projection r16-alpha32-drop.05；exclusive Base+当前bank，不叠加primary。A Kaiming/B0，primary及安装后CPU RNG和原单遍逐值一致，extras隔离初始化。新增可训练39069696=primary17432576+两repeat17432576+P/norm/双gate/双bias4204544。BF16前向和matmul、新增master/梯度/AdamW moments及loss累积FP32，SDPA、noTF32/noScaler/noActivationCheckpoint，外部use_cache=False。

LogitNorm损失从参考loss复制保持算术，仅全词表改Eureka151936。固定R3.5195/tau=1/R，明确为参考Samsone半径迁移而非Eureka标定。首字母T1/T2/T3有效选项去均值归一化，r>1e-4缩放至R、加回均值并可微scatter；小模长原值，完整范数梯度、非选项保持，全词表gold集合CE权重.07/.29/.64。仅T3首字母后分隔符/正文/EOS原始CE beta1，首字母不重复计入。N真实样本/U剩余答案token分别覆盖整个update所有rank/GA，world/N/world/U抵消DDP平均，无额外除GA；空rank/dummy零分母贡献，统一完成GA/DDP后新增参数clip1。metrics保存total/三letterCE/两项loss/N-U/原模长均值-labelmass-准确率/小模长及常规LR梯度性能；推理原T3不应用R。

原封存s2_samsone_paths_filtered_v2、原输入/选项/答案/音频映射、Eureka原生template/enable_thinking=False、完整录音、原单EOS151645保持；没有Samsone清洗/30秒/audio50/500token或额外回复句。新增CPU索引校验原生裸字母单token及prefix-preserving/full-answer边界，原数据和tokens不改，仍micro1无padding/超32768拒绝截断。8×3090/64CPU/256G/1node、原镜像/Eureka/Transformers4.57.6，**1epoch**/seed1234/micro1×GA4×8=GBS32；原LR1e-6→ceil5%warmup1e-4→cosine1e-5，矩阵WD.01/norm-gate-bias WD0、AdamW(.9,.999)/eps1e-8。若N272824则8526updates、warmup427、尾24、保存4263/8526；服务器重核seal。

schema5/新route=eureka_instruct_s2_l9_22x3_audioKV_delta_logitnorm_r16a32_bm1m2_bf16_1epoch_gbs32_8gpu3090_v1，完整原/新增state、具名AdamW/调度/游标/各rank RNG/输入及代码权重环境合同，拒绝旧schema4及错bank/gate/loss/frozen/tie；首次从原发布Eureka新训练，不读旧checkpoint。原CPU准入后一次vc、节点复核/torchrun8、输出锁/原子checkpoint/metrics恢复备份、全覆盖与冻结值/最终checkpoint逐值重读保持；默认shared，可选stage后台原字节tmpfs/全量+64GiB/更新边界切换及owner清理保持，新staging前缀隔离。

最终完整离线CPU18/18通过、0skip，主体86.934秒/含交付检查92.853秒；源码SHA1d22298c4097f99b4ad9e59c1ef662134355f50663935530228c3bc3bbf602d5全程稳定。真实小Qwen3-28/Whisper2/MoE/完整BPE与151936头/WAV，独立dense QKV/原QKnorm/RoPE/显式softmax/FFN三出口输出与全部梯度对照、detach错误残差负对照、真实Audio-only Query/firstKV来源/原位置/readonly/错层及重复update拒绝、因果未来不泄漏/T1原native primary逐值、早出口无后遍bank直接梯度通过。实际2048/6144/16:8GQA BF16三遍block/共享回环反向、全原参数冻结/primary初始化保持、LogitNorm全词表数值与梯度/低范数及多gold、原native token/标签保持、独立首字母与正文EOS前驱CE位置通过。两实际Gloo进程以不等token数和dummy微批验证生产optimizer_update的N=3/U=9、preclip4.17及一次clip参数更新独立手算一致；真实trainer一轮/尾5样本/空rank、中断step1至最终step2，完整模型/AdamW/调度/游标/所有rank RNG逐值恢复一致。CPU全准入、Bash/vc资源与失败零提交/一次8卡提交/torchrun8为空格路径夹具；16份Python3.10/60同步路径/94既有源码保持通过。

开发首轮4核心及完整16项通过。新增最后监督位置复核一度17/18：测试参考decoder未开BF16 autocast导致后两遍数值不同；统一测试精度后保持严格原误差阈值，定向1项及最终完整18项通过，生产算法未因此改变。验证runs保留历史。沙箱拒读既有依赖后经授权沙箱外离线核验，无安装联网。未加载远程生产权重/完整S2或运行CUDA/NCCL/3090，显存吞吐收敛以真实计算节点为准。

交付现包README/sync_files与audit_reports/eureka_l9_22_audio_delta_logitnorm_validation.json；旧报告只对应旧实现。用户本地按原包sync_files审阅git add/commit/push；远程RSLAM根git pull --ff-only后仍执行bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh。支持--check-args/--preflight-only；正式完成需training_report PASS/epochs1/完整覆盖及checkpoint重读。后续评测需schema5专用恢复，旧eval不直接使用。

## 2026-12-13：交付三组 step12789 权重初始化的选项范数1000步诊断训练，8×3090

用户确认简化计划后授权实现。隔离复制原full_finetune、l14_25x3_concat_gate与multipass_option_logitnorm到samsone356m_s2_{full,loop_ce,loop_logitnorm}_option_norm_diagnostic三个包，新增公共samsone356m_option_norm_diagnostic和run_samsone356m_option_norm_diagnostic_8gpu_3090.sh。原三路线及其运行作业源码/输出/恢复身份保持；Windows本地代码→用户GitHub同步→远程Linux生产权重/封存S2/音频/GPU，未自动stage/commit/push、安装联网、读取远程生产权重/训练库或提交真实GPU。本文仅前插保留写入前全部历史原字节。

精确固定原Full32 formal_20261203_171653358432114、普通Loop formal_20261204_162009193873395、LogitNorm formal_20261212_151349137648162的model--step-12789.ckpt，完整路径在protocol.EXPERIMENTS；源schema1/2/101及route/recipe/完整3epoch游标/geometry/发布SHA/冻结值/head绑定/模型与原optimizer-RNG载荷严格校验，仅恢复完整模型权重，包括已学得projector/LM32/FinalNorm/gate。新建AdamW、scheduler及seed1234随机状态，局部1～1000步；不恢复原optimizer/RNG、不重置学得gate、不寻找latest。

各自原loss和optimizer_update算术保持：单遍完整答案/EOS普通CE；普通Loop仅T3普通CE；LogitNorm仍R3.5195、首字母三出口.07/.29/.64加T3后续文本CE、独立样本/剩余token全局分母。8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8/Transformers4.54.1、FP32/noAMP/noTF32/noScaler/noClip/noCheckpointing/noCache、micro2/GA4/GBS64、原冻结范围/dropout/LR组。三组同封存S2/seed/epoch0样本顺序，原3epoch学习率日程从局部0重新运行前1000步；若N272824仍total12789/warmup640，不压缩为1000步日程。

仅step25、50……1000在当前optimizer更新所有rank/GA真实样本上汇总，40条JSON打印并落formal/metrics.jsonl；附current_batch_sha256及train_forward_before_optimizer_update。统一option_diagnostic仅取原生answer cue末尾、首个答案字母预测位的有效候选token原始logits：原始及去均值L2范数、选项准确率/最大条件概率/低范数比例；Loop T1/T2/T3和逐样本平均T2/T1、T3/T2（1e-4有效分母计数），三对出口错→对/对→错/净纠错/预测不变，以及不变且始终错误的概率增量/样本数，空组null。LogitNorm统计归一化前logits。普通Loop仅打印步复用实际post-gate H1/H2各过完整共享L26～32/FinalNorm/head，无梯度、保存恢复RNG、hooks异常清理；不增加中间监督、额外audio/projector前向或固定评测集。

完全不保存训练checkpoint。精确1000步预算完成、40间隔日志、覆盖和冻结值检查后training_report PASS/optimizer_steps1000/diagnostic_records40/checkpoint_saved=false；不宣称完整新3epochs。后台原字节复制可在预算结束停止，按ownership清理，不等待全库完成。普通输出根outputs/RSmol/samsone356m_option_norm_diagnostic_from12789_1000updates_fp32_v1/<tag>/{full32,loop_ce,loop_logitnorm}/formal，log在code/RSmol/log/samsone356m_option_norm_diagnostic。all提交三个独立8卡作业，单项失败隔离；check-args纯预览，preflight-only仅CPU，无resume/smoke/save开关。compare模块只读三组完成日志，核同数据/几何/每步batch hash，可打印汇总或--csv输出120条；不同loss只比较自身趋势，组间原监督差异不能归因于单一归一化效果。

完整离线CPU8/8通过0skip，98.59秒；另三组CPU准入JSON往返/五Bash语法定向1/1通过0skip，12.88秒，源码身份相同且受保护源未变。含真实小native32/34111头/完整BPE/eager与SDPA，监测开关loss/全部梯度/RNG逐值完全一致、真实早出口尾部和首字母未来因果性、完整源payload的mmap严格恢复/错route-step拒绝、新optimizer空moments/minLR；两个真实Gloo进程运行三个生产trainer各1000步、尾5样本/空微批、40记录/零checkpoint及比较器匹配/错批拒绝。1000步控制流使用明确小参数训练夹具，不声称生产模型1000步实跑；小audio/features及生产权重/环境/作业边界为明确夹具。Windows既有torchaudio ABI适配仅测试，沙箱依赖读取限制后经授权在外离线核验，无安装联网。实际生产checkpoint/CUDA/NCCL/3090显存吞吐与结果待用户服务器提交。

交付公共README/parent_sources/sync_files与audit_reports/samsone356m_option_norm_diagnostic_{protected,validation,delivery}.json。用户本地按公共sync_files精确审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_option_norm_diagnostic_8gpu_3090.sh all，或分别full32、loop_ce、loop_logitnorm（三项与all二选一）。源码SHA256：2416ae50fe11f7cce4c119d803bd48f6b5cf3c929e79c73af7052b97bd8bf649。

## 2026-12-13：交付L14～28三遍delta reentry全参LogitNorm＋LoRA8/16，b2=-1/b3=-2，clip1

用户确认最终计划后授权实现。复制隔离当前samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias为code/RSmol/samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8/，新增run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh。仅借samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0的残差数学结构，不导入其LoRA-only冻结基础或primary LoRA/2epochs/高LR配方。196份受保护原训练/标定/参考/vendor/数据/测试文件原字节保持；RM仅前插保留写入前最新全部历史原字节。仍Windows本地代码→用户GitHub同步→远程Linux生产权重/封存S2/原音频/GPU，未stage/commit/push、安装联网、读取生产权重/训练库或实际提交GPU。

精确路径：U1=Front L1～13(X)，Y1=Core_base L14～28(U1)；U2=U1+sigmoid(b2)*RMSNorm(P(Y1-U1))+e2，Y2=Core_base+LoRA2(U2)；U3=U2+sigmoid(b3)*RMSNorm(P(Y2-U2))+e3，Y3=Core_base+LoRA3(U3)。P共享960×960无bias/单位矩阵，RMSNorm共享gamma1/eps1e-5，独立逐通道b2=-1（sigmoid约.268941）、b3=-2（约.119203），e2/e3各960全零。残差基点上一遍输入U，delta同遍Y-U，先P再RMSNorm再gate，无detach。原concat gate移除，第一遍直接Core输出。全部有效序列位置参与三遍重算，不语义划分/复用PrefixKV，不新增token/改变位置或因果。padding中间状态清零但有效状态严格原因果。

三个出口分别将原Y1/Y2/Y3送同一完整L29～32→FinalNorm→head；T1/T2出口不取下一遍reentry或bias后状态，Coda不回流Core，非原地操作。训练13+45+12=70block/两reentry/3norm/3head，最终T3推理13+45+4=62block。LoRA仅L14～28七projection q/k/v/o和MLP gate/up/down，第二/三遍各自独立r8/alpha16/scale2/dropout0，第一遍及Front/Coda base only；A独立Kaiming随机/B0、安装隔离RNG保留原Parameter对象/state键，无primary全层LoRA、基础LM仍全训练。双LoRA4070400，P/norm/双b/双e926400，新增模块4996800。

首次从原发布models/Samsone/samsone_356m_model_bf16.ckpt完整strict加载并核标定固定SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，再装新结构；不加载旧已训checkpoint作起点。冻结audio encoder并eval、冻结embedding及绑定lm_head；learned SEP训练，projector/基础LM32/各norm/FinalNorm全训练。LoRA/P/回环norm/b/e均原gate LR组max4e-5/min2e-6；基础常规/projector/SEP max1e-5/min1e-6。原AdamW betas.9/.999 eps1e-8 wd.01、ceil5%warmup+cosine。全局L2 max_grad_norm1.0：全部GA和DDP同步后先有限性检查，再对所有可训练参数统一一次标准clip_grad_norm_(error_if_nonfinite=True)，最后optimizer.step，不按微批/参数组裁剪；日志gradient_l2保持裁剪前，另记after_clip/clipped/max_grad_norm，角色梯度包括SEP/P/norm/双gate/双e。

R唯一源3.5195，tau派生1/R=.28413126864611454，首字母三出口全34111可微Option-Subspace LogitNorm gold集合CE权重.07/.29/.64，完整范数梯度、1e-4分支/均值非选项保持；仅T3首字母后分隔符/正文/EOS原始CE beta1，两项N/U覆盖全部rank/GA独立归一化，world/N/world/U抵消DDP均值不除GA，无附加惩罚。loss/data/options/initialization/released_state/preflight/checkpoint/raw_generation/staging共9核心文件与母本字节一致；新schema103/route的recipe保存b/clip/SEP等完整合同。原生answer cue/答案单EOS/500上限/禁止截断/有效选项及gold集合/EOS-PAD掩码保持。8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8、3epochs/seed1234/micro2/GA4/GBS64、FP32/noAMP/noTF32/noScaler/noGradientCheckpoint/noCache、projector dropout.5，完整封存S2无放回/不补样丢尾批；若N272824则4263更新/轮、12789总步、warmup640、尾批56，服务器重核。

原CPU功能环境/封存数据映射stat及原生BPE索引/完整模型准入成功后一次vc，失败零提交；节点重核，原tmpfs后台复制原字节完整后切换本地读、token所有权匹配才清理，无全库预解码或音频内容hash。完整schema103基础模型/双LoRA/回环模块/AdamW/调度游标/每rank RNG保存恢复，原每半轮checkpoint及最新4份保持；严格source/data/index/init/environment/frozen/head绑定/库存，拒绝旧schema101/102、参考路线和错gate/clip/alpha/rank或缺模块；SEP学得值允许恢复，冻结摘要仅encoder及embedding/head。推理恢复保留全部学得模块、62block完整原始T3 logits，不应用R；母本实例内无cache完整前缀HF适配保持。

首轮14核心及最终完整20/20离线CPU通过、0skip，主体121.556秒/总126.359秒，源码全程稳定、196原文件未变。FP64输出/全部回环梯度对指定参考FullSequenceAdapters逐项一致，真实小native32/eager+SDPA/完整34111 BPE头/WAV，非零LoRA独立dense W+2BA输出及全部可训练梯度对照，错误U残差/Y-U/Linear-RMS顺序/出口负对照，T1原始32层单遍对照、70/62/两gate轨迹、bank隔离/异常清理、早出口无后续新参数直接梯度，基础全参和SEP梯度/冻结audio及绑定head、A首步零/B更新后A非零、生产15:5GQA形状与P960/4996800计数通过。标准clip两参数组3-4梯度方向、低范数不裁剪/非finite拒绝、整个GA仅一次clip独立手算通过；真实两进程Gloo全局双分母加clip参数更新、完整3轮/1样本尾批空rank/轮内中断模型及AdamW比较、独立2步smoke、新schema严格恢复/原始logits与HF逐步生成通过。小audio/features、封存9条metadata、vc/conda为明确夹具，不声称实际CUDA/NCCL/3090显存吞吐/收敛已验证。Windows既有torchaudio ABI适配/文件rendezvous仅测试；依赖/Bash沙箱限制后经授权离线沙箱外验收，不安装联网。

交付README/parent_sources/sync_files（241路径）及audit_reports/samsone356m_l14_28_delta_logitnorm_{protected,validation,bash,delivery}.json。用户本地按新包sync精确git add、审阅后commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh可直接提交正式，短测非强制。--check-args纯预览、--preflight-only仅CPU、--smoke-updates 2独立可选、--resume-checkpoint绝对路径仅本实验续训；默认outputs/RSmol/samsone356m_s2_l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1_fp32_3epochs_gbs64_v1/formal_TAG/formal。正式完成需training_report PASS/3epochs全覆盖/精确total_steps/最终checkpoint逐值重载；smoke仅PASS_SMOKE。当前源码SHA256 5d6c53de80be557a691a4784ef138676d426529f94523526f78cbdaf40318b28。

## 2026-12-13：交付schema102 LogitNorm＋LoRA r8/a32＋step bias最终step12789的MMAU/MMAR/ADQA，三项各单张3090

用户确认调研计划后授权实施。隔离新增code/RSmol/samsone356m_logitnorm_lora_stepbias_eval/和run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh。固定samsone356m_s2_logitnorm_lora_r8_a32_stepbias_r3p5195_fp32_3epochs_gbs64_v1/formal_20261212_191937275186783/formal/checkpoints/model--step-12789.ckpt，不搜索latest。mmau/mmar/adqa及all仅三项，各pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1。188份既有训练/评测/vendor/资产/测试原字节保护，旧源码身份/输出/续跑保持。本地Windows代码→用户GitHub同步→远程Linux生产权重/数据/音频/GPU，未自动stage/commit/push、安装联网、读取远程生产checkpoint或提交实际GPU。本文仅前插，保留写入前最新全部完整历史原字节。

采用实际samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias训练初始化构造器，完整strict加载原发布Samsone356M并核固定SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，再安装实际schema102 decoder并恢复完整学得state，包括基础LM32/projector/FinalNorm/gate、L14～25七projection的独立pass2/pass3 LoRA及e2/e3。训练时基础LM仍更新，不能只加载适配器。严格schema102/route/step12789/[3,0]/三轮/formal非smoke、实际rows重算geometry且总12789/计划保存步、完整recipe/R3.5195损失/adapter合同/checksum/初始化SHA；核state键shape/FP32/finite、冻结发布值/frozen checksum、三处绑定embedding-head别名、命名训练分组及加载后逐值相同。只恢复模型，不构造optimizer或恢复训练optimizer/scheduler/RNG，不扫描S2训练库；历史code/data seal仅溯源。拒绝schema101、错rank/bias位置、错步数或新增库存等。

精确路径H0=Front L1～13(X)；H1=Gate(Core_base L14～25(H0),H0)；U2=H1+e2，H2=Gate(Core_base+LoRA2(U2),U2)；U3=H2+e3，H3=Gate(Core_base+LoRA3(U3),U3)；Coda L26～32(H3)→一次FinalNorm/head。LoRA r8/alpha32/scale4/dropout0，仅L14～25 q/k/v/o与MLP gate/up/down，84双bank wrapper；首遍及Coda base only，第二/三遍各自bank。bias入口全位置各加一次，gate previous采用带偏置入口，学得值不重置/不merge。全宽新增LoRA3256320/bias1920，共3258240。推理56block/3gate/2bias/1norm，仅原始T3；训练70block/三出口、R/tau/.07/.29/.64不用于生成。56独立全历史KV槽保留原physical layer_idx/Parameter/RoPE/位置/mask；增量仅对新位置加bias，bank finally清理，每题新cache。真实active bank/bias位置/槽及gate/norm有观察器；首题实际prefix prefill+两增量对实际schema102无cache前向，FP32 atol/rtol1e-4且argmax相同，另有/无观察器完整生成一致；参考共享只读权重。

data.py/score.py/preflight.py/benchmark.py与成熟LogitNorm multistep母本原字节相同。FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off，原SoundFile FP32/各声道16k→mono→首30秒或右补480000→Whisper50/两learned SEP。原题原槽原序/native小写ASCII/精确answer cue，无额外chat/答题指令/题面EOS/固定256padding；GT不传generate。原Samsone API/HFgreedy/beam1/cache/max100/EOS0/原token映射decode-strip，8192完整prefix+100准入/不截断/不套训练500。MMAU完整test-mini1000原Parquet物理序、ID.wav优先否则原bytes；MMAR完整1000原metadata序/空槽保留、非995分析子集；原官方raw文本scorer/完整分母。核成功原134M/356M FP32参考三artifact/1000PASS及协议/metadata/scorer/ID顺序/题面选项GT/音频内容一致，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32，可reference-root覆盖，不要求跨模型prefix相同。

ADQA直接复用原data/scoring，完整data/ADQA/eval.jsonl3000原物理序、原2～5槽/空槽/重复候选/额外metadata和dataset相对音频；原adqa_choice_exact_text_or_explicit_label_v3本地Top1，非官方脚本。正文优先/唯一native别名/原槽标签，音乐音名、Unicode、重复和空槽语义保持，解析不读GT，空答/非法计错/完整3000分母；CSV原候选正文，无效空白/csv_submission_ready独立标记。完整raw可无权重/音频/ML只CPU重评分，保留raw另写v3目录。ADQA不依赖MMAU/MMAR参考。

沿用完整audio-root/dataset-relative路径+scope/编码内容SHA，原参考先比较再portable转换、实际挂载路径临时解析，避免hpc/cloudstorfs别名误报；根外绝对身份与ADQA原相对路径保持。CPU绑定checkpoint/source/catalog/assets/native_prompt后GPU复核，错误含expected/actual；JSON配置往返、锁/逐题fsync-checksum/partial先备份/同身份补缺/完成不重生成保持。all完整CPU模型仅加载一次，在同一模型完成三完整catalog/题面准入并释放后才三个独立vc；模型失败零提交，单数据集/参考/提交失败隔离，其余通过项继续。check-args无ML/资产，preflight-only零GPU提交。

最终离线CPU27/27通过、0skip，主体270.721秒/总275.275秒，受测源码全程不变。真实小native32/eager+SDPA/非零双LoRA及双bias/非恒定gate、六增量及分块、实际schema102 T3/独立dense W+4BA参考、错误gate residual/禁用或交换bank负对照、异常清理/每题新cache、70/3/3训练与56/3/1推理轨迹、完整34111 BPE/头/原生HF EOS-max100/实际WAV通过；生产960 gate实算、15:5GQA meta与3258240计数通过。实际schema102序列化/严格完整恢复、无optimizer构造/学得参数逐值/冻结tie/错合同及LoRA-bias键shape-dtype-NaN拒绝通过。完整MMAU1000/MMAR1000/ADQA3000实际reader/scorer/journal夹具、完成不重生成、ADQA13+2987/partial备份、跨checkpoint输出拒绝、CPU绑定/参考变更、双挂载根reader/hash/绑定/生成及完成续跑通过。单CPU释放、失败隔离、三vc资源/参数、无ML预览/实际Bash链/CPU重评分通过。合成MMAU/MMAR25%及250空答、ADQA60%及600空答仅验收流程，不是模型成绩。首轮完整26/27，新增adapter顶层import使纯预览带入Torch；延迟导入修复后定向及最终完整27项通过，保留validation_runs历史，数值算法未因此改变。

最终真实输入审计42.664秒通过：MMAU/MMAR各1000本地metadata原生BPE摘要与旧评测相同（metadata序，不冒充Parquet物理序/完整音频/远程参考检查）；ADQA3000全部原编码音频/metadata/catalog/BPE摘要与原审计相同，1空槽行/75重复候选行保留，11913非空候选五种解析及空槽标签无效全部通过。prefix宽MMAU65～178/MMAR65～245/ADQA67～311。生产权重/小audio/features/发布构造接口/vc为明确夹具。Windows既有torchaudio ABI适配仅测试启动器；沙箱拦截已有音频依赖后经授权沙箱外离线验收，未安装联网。未运行远程checkpoint/CUDA/3090，不声称实际准确率/显存/吞吐通过。

默认独立outputs/RSmol/samsone356m_logitnorm_lora_stepbias_eval_fp32_v1/logitnorm_lora_r8_a32_stepbias_r3p5195/formal_20261212_191937275186783/step-12789/{mmau,mmar,adqa}。提交报告/JOB日志在code/RSmol/log/samsone356m_logitnorm_lora_stepbias_eval/。交付README/parent_sources/rm_before/sync_files与audit_reports/samsone356m_logitnorm_lora_stepbias_eval_{validation,inputs,delivery}.json。用户本地按sync_files审阅commit/push，远程RSLAM根git pull --ff-only，再分别bash code/RSmol/run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh mmau、同脚本mmar、adqa，或all一次三项（二选一）。最终evaluation_report PASS/rows_completed1000-1000-3000，MMAU/MMAR official reported_rows1000、ADQA scoring.total3000；SUBMITTED不等于完成。当前源码身份6f63c8ff417f4c82574f9453edc0302f804272c15596e701d6dc29a3265512ea。

## 2026-12-13：交付LogitNorm step12789 ADQA及step8526 MMAU/MMAR/ADQA，四项各单张3090

用户确认调研计划后授权实施。隔离新增code/RSmol/samsone356m_logitnorm_multistep_eval/和run_samsone356m_logitnorm_multistep_eval_3090.sh。精确同一训练run samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/formal_20261212_151349137648162/formal/checkpoints/的model--step-12789.ckpt与model--step-8526.ckpt；注册step12789_adqa、step8526_mmau、step8526_mmar、step8526_adqa。all只四项，不重复旧最终MMAU/MMAR，不搜索latest。原LogitNorm评测、三项数据及其他训练/vendor共136份文件原字节保护；旧源码身份/输出/续跑保持。仍Windows本地代码→用户GitHub同步→远程Linux生产权重/数据/音频/GPU，未自动stage/commit/push、安装联网、读取远程checkpoint或提交真实GPU。本RM仅前插并保留本次写入前最新完整历史原字节。

两个快照均实际schema101/R3.5195三轮FP32训练合同。保存actual rows重算geometry且total12789；最终step12789/[3,0]，中间step8526/[2,0]，step8526仍epochs3/完整三轮recipe且属于计划保存步数，不改成两轮训练或其他schema。严格route/schema/registered step/cursor/formal非smoke/recipe/损失半径/precision/autocast/checksum/初始化SHA。采用实际训练初始化构造器从原发布Samsone356M完整strict加载、核固定SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，再安装实际训练RecurrentDecoder并恢复全部训练值（projector/LM32/FinalNorm/gate）；核state键shape/FP32/finite、冻结原发布值和frozen checksum、三处绑定embedding-head别名、named训练分组及strict加载后逐值相同。只读模型，不创建optimizer、不恢复训练optimizer/scheduler/RNG、不扫描S2库。旧schema2、含新LoRA/stepbias的schema102、错步数/游标/两轮recipe/错R/smoke等拒绝。

recurrent.py与原LogitNorm评测原字节相同，runtime.generate/cache_reference/restore_state AST完全保持。推理L1～13→[共享L14～25+学得concat gate]×3→L26～32→一次FinalNorm/head，56block/3gate/1norm/原始T3；gate首遍在内每遍全序列作用，恢复学得参数不重置。训练R/tau和.07/.29/.64不用于推理，不投影缩放、不平均出口、不改字母likelihood。56逻辑KV槽保留原physical layer_idx和Parameter对象；首题prefill+两增量对实际schema101完整无cache前向，FP32 atol/rtol1e-4且argmax相同，另有/无观察器完整生成tokens/text/prefix/prompt一致检查，参考共享只读权重不另拷整GPU模型。

各任务统一pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1、FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off。SoundFile float32→torchaudio各声道16k→mono→首30秒或右补480000→原Whisper50/两learned SEP；原题原槽原序/native小写ASCII/精确answer cue，不加题面EOS/chat/reply-only指令/固定256padding。原公开Samsone API/HFgreedy/beam1/cache/max100/EOS0/原token映射decode-strip保持；完整8192上下文prefix+100准入，不套训练500、不截断。GT不传generate。

MMAU/MMAR复用原完整1000读取和官方原始生成文本scorer，Parquet物理序/原MMAR metadata序、MMAU ID.wav优先否则原bytes、MMAR空槽保留和非分析995子集不变。强制成功原134M/356M FP32参考三artifact/1000PASS及协议/metadata/scorer/ID顺序/原题选项GT/音频内容一致，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32，可reference-root覆盖，不要求跨权重prefix相同。ADQA直接复用既有samsone356m_adqa_eval.data/scoring，完整data/ADQA/eval.jsonl3000原物理序，2～5原槽/空槽/重复/额外metadata保持，编码音频相对dataset根。原adqa_choice_exact_text_or_explicit_label_v3本地Top1原字节不改，不冒称官方脚本。候选正文优先、唯一native别名/再原槽标签，音乐音名、Unicode别名、重复项和空槽规则保持；解析不读GT，空答/无效计错，完整3000分母，CSV原候选正文、无效空白且csv_submission_ready单独标记。ADQA不依赖MMAU/MMAR参考。

data.py/score.py与成熟dual_delta评测原字节相同，含完整相对路径+scope/编码内容SHA及ADQA原相对路径，节点实际挂载路径临时解析。CPU绑定checkpoint/source/catalog/assets/native prompt后GPU复核，原输出锁/逐题fsync-checksum/partial尾备份/同身份补缺沿用storage，完成不重生成，跨step输出拒绝。all每checkpoint仅完整CPU加载一次，ADQA catalog共同准备一次，两个checkpoint的ADQA完整prompt token摘要必须相同；至多一个CPU模型，全部CPU检查和释放结束后才vc。checkpoint或单数据集失败只阻相应项，ADQA token不一致则两ADQA都阻断，其余可独立提交。CPU模型弱引用释放/全部准入前零vc用接口夹具验证通过。check-args无Torch/音频包/资产读取，preflight-only零提交。ADQA完整结果有无权重/音频/ML依赖CPU重评分入口，保留raw另写rescore_v3目录。

最终离线CPU19/19首次完整通过、0skip，主体163.846秒/总167.755秒，受测源码全程不变。真实小native32/eager+SDPA、非恒定学得gate、56独立cache六增量/分块、schema101三出口T3对缓存原始logits、70/3/3训练和56/3/1推理轨迹、完整34111 BPE/输出头/原生HF EOS及100tokens/实际WAV、生产960门控实算与15:5GQA meta形状通过。两个actual schema101 payload序列化、step8526仍三轮合同、无optimizer构造的完整恢复、全部学得值/冻结tie/严格反例通过。四项完整8000题实际scorer夹具和完成续跑、ADQA13+2987/partial备份、跨checkpoint输出拒绝、CPU→GPU绑定/原参考变更拒绝、v3边界、无ML纯预览与CPU重评分、实际Bash链及四项单3090资源/逐参数转发通过。合成ADQA fixture60%/600空答，MMAU/MMAR fixture25%/250空答仅验收分母/评分流程，不是模型成绩。

真实本地输入另49.150秒通过：MMAU/MMAR全部2000条metadata/原生BPE摘要与旧评测相同（该审计按metadata序，不冒充Parquet物理序或远程参考完整检查）；ADQA3000全部原编码音频/metadata/catalog与20261208原始审计相同，两checkpoint无参数原生题面摘要相同。原1空槽行/75重复候选行保留；11913个非空候选五种形式（正文/原生别名/标签/标签正文/标签别名）及唯一空槽标签无效全部通过。无生产权重参数对象、无GPU模型推理；实际小audio encoder/features、发布构造和vc为明确夹具。现有Windows torchaudio ABI适配只用于测试启动器，不进入Linux；沙箱读取SoundFile和GitBash内部管道被阻后授权沙箱外完成离线检查，未安装或联网。尚未运行远程checkpoint/CUDA/3090、生产分数/显存/吞吐。

默认独立outputs/RSmol/samsone356m_logitnorm_multistep_eval_fp32_v1/multipass_option_logitnorm_r3p5195/formal_20261212_151349137648162/{step-12789/adqa,step-8526/mmau,step-8526/mmar,step-8526/adqa}。查看evaluation_report.status=PASS及完整rows_completed；MMAU/MMAR official_evaluation.reported_rows1000，ADQA scoring.total3000。JOB及提交报告在code/RSmol/log/samsone356m_logitnorm_multistep_eval/。用户同步代码后远程RSLAM根git pull --ff-only，再分别bash code/RSmol/run_samsone356m_logitnorm_multistep_eval_3090.sh step12789_adqa、step8526_mmau、step8526_mmar、step8526_adqa；all仅四项。本地依sync_files.txt精确审阅后由用户commit/push。

交付README/parent_sources/rm_before/sync_files以及audit_reports/samsone356m_logitnorm_multistep_eval_{validation,inputs,delivery}.json。Python3.10 AST14份、两Bash脚本/四README Bash块、136既有文件保护/完整RM历史/同步清单文件存在不被ignore、原数值计算与三数据协议AST不变全部通过。当前评测源码身份：0da41070215ece6448f0ddf4f99c4dd63e90ef7c4319a2d452e475ff4fd24a03。

## 2026-12-12：交付schema101三出口LogitNorm最终step12789的MMAU/MMAR评测，两个任务各单张3090

用户确认计划授权实现，并补充两项任务都使用单张3090。隔离新增code/RSmol/samsone356m_logitnorm_eval/及run_samsone356m_logitnorm_eval_3090.sh；固定samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/formal_20261212_151349137648162/formal/checkpoints/model--step-12789.ckpt，不搜索latest。旧训练/评测/vendor等136份源码及资产原字节保护。仍Windows本地核心代码→用户GitHub同步→远程Linux生产权重/数据/音频/GPU；未自动stage/commit/push、安装联网、读取远程生产checkpoint或提交GPU。RM仅前插，保留本次写入前最新完整历史原字节。

使用实际schema101训练初始化构造器完整strict加载发布Samsone356M，核固定发布SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8，再安装本训练RecurrentDecoder并恢复完整学得state，包括projector、全部32层LM、FinalNorm和共享concat gate。严格schema101/route/step12789/游标[3,0]/3epochs/formal非smoke、完整recipe及R3.5195损失合同、按保存实际rows重算geometry且total12789、合同自身checksum/初始化SHA、state键shape/FP32/finite、冻结原发布值及frozen checksum、绑定embedding-head别名、命名训练参数分组和strict加载后逐值相同。只恢复模型，不创建optimizer、不恢复训练optimizer/scheduler/RNG、不扫描S2库；历史source/data seal仅溯源。拒绝旧schema2、独立LoRA/stepbias的schema102及其他路线。

推理L1～13→[共享L14～25+学得concat gate]×3→L26～32→一次FinalNorm/head，共56block/3gate/1norm，仅原始T3 logits。R/tau及.07/.29/.64仅训练loss，推理不投影、不缩放、不平均出口、不改字母likelihood。共享gate每遍含首遍均全序列生效，学得值不重置。56槽KV复制旧成功concat评测，仅改实际schema101训练命名空间，物理layer_idx/全部Parameter对象不变；cache_reference/generate函数AST与母本逐值一致。首题实际前缀prefill+两增量对原schema101无cache完整重算，FP32 atol/rtol1e-4且argmax一致，再比有/无观察器完整原生生成；共享只读参考权重，不另复制整套GPU模型。

FP32/batch1/eval/inference_mode/seed1234/noAMP/TF32off，原SoundFile浮点解码/torchaudio各声道16k→mono→首30秒或右补480000→Whisper50音频token/两learned SEP；原题原槽原序及小写ASCII规范化/精确answer cue、不加题面EOS/固定256padding或额外答题指令。原公开Samsone API/HFgreedy/beam1/cache/max100/EOS0/原decode-strip与官方原始文本scorer保持。正式8192上下文要求完整prefix+100可容纳，不沿用训练500限制，不截断。MMAU完整test-mini1000原Parquet物理序，ID.wav优先否则原bytes；MMAR完整1000原metadata序含空选项，非分析995子集；空答案仍计1000分母，不跳/替换样本。

复用新版稳定catalog和CPU→GPU绑定：完整audio-root/dataset-relative路径+scope+编码内容SHA，原参考先比较再portable转换，节点实际路径按挂载解析，根外绝对身份保留；CPU/GPU核checkpoint/source/catalog/assets/native_prompt。强制成功原134M/356M FP32参考三artifact/完整1000PASS及协议/metadata/scorer/原题选项GT顺序/音频内容相同，默认outputs/RSmol/samsone134m_eval_fp32_v1/float32；可reference-root指定成功原356M根，不要求模型权重/prefix相等。原输出锁/逐题fsync-checksum/partial备份/同身份补缺保持；完整已生成输出仍准入后只重评分。

最终24/24离线CPU测试通过、0skip，主体137.708秒/总142.563秒，受测源码全程不变。真实小native32/eager+SDPA/非恒定学得gate/56独立KV槽、六增量及分块、原schema101三出口T3对缓存原始logits、70/3/3训练与56/3/1推理轨迹、实际34111 BPE/输出头/原生HFgreedy EOS或100token/真实WAV、生产960门控实数计算及15:5GQA meta形状通过。实际schema101 payload序列化/全学得参数恢复、无optimizer/RNG模型加载、schema/recipe/R/formal/frozen/别名/shape/dtype/NaN/分组/初始化SHA拒绝通过。完整MMAU1000/MMAR1000实际官方scorer夹具（25%、250空答案）、完成不重生成、13+987中断/partial备份、原参考及变更拒绝、两种挂载根相同catalog/绑定/续跑通过。纯预览不导入Torch/音频依赖、不读资产，实际Bash入口链、一次共享CPU准入/数据集独立失败/零或两次vc接口夹具通过。两次早期失败均是新测试夹具（输出放进音频根、假分词器固定3token，以及两任务测试输出重名），已修正，历史保留validation_runs；生产数值实现未因此改变。

本地真实官方metadata另查MMAU1000/MMAR1000原生完整BPE题面，两项native_prompt SHA与此前dual_delta成功本地题面审计相同；含52音频SEP的prefix宽分别65～178、65～245，8192/完整prefix+100均通过。此审计按metadata顺序，不冒充Parquet物理顺序/实际音频/远程成功参考检查。小audio encoder/features、发布构造接口和vc明确夹具；未运行生产checkpoint/CUDA/3090，不声称实际显存吞吐/分数通过。Windows现有torchaudio ABI适配仅测试启动器；沙箱读取SoundFile及GitBash内部管道受阻后经授权沙箱外完成离线验收，未安装或联网。

两个独立任务均pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/Transformers4.54.1。入口mmau/mmar，all仅两任务、CPU整模共享加载一次，逐数据集准入后释放并分别vc；单数据集失败不阻另一已准入项，共享模型失败零提交。check-args纯预览，preflight-only仅CPU。独立输出outputs/RSmol/samsone356m_logitnorm_eval_fp32_step12789_v1/multipass_option_logitnorm_r3p5195/formal_20261212_151349137648162/step-12789/{mmau,mmar}；查看evaluation_report PASS/rows_completed1000/official_evaluation reported_rows1000、official_evaluation.txt及raw_generations。提交报告和日志在code/RSmol/log/samsone356m_logitnorm_eval/。

交付README、parent_sources.json、rm_before.json、sync_files.txt（含依赖和测试）、3份audit_reports/samsone356m_logitnorm_eval_{validation,local_prompts,delivery}.json。Python3.10 AST/两Bash脚本和三README Bash块/源码保护/完整RM历史/同步文件存在且不被ignore均通过。本地按sync_files精确审阅后用户commit/push，远程RSLAM根git pull --ff-only，再分别bash code/RSmol/run_samsone356m_logitnorm_eval_3090.sh mmau和同脚本mmar，或all提交两项。未自动提交。当前评测源码身份d339c8c7729f9fc0a8d87bf78348a0757f14158ba0c013bd678e6c9379424750。

## 2026-12-12：交付三出口LogitNorm第二/三遍独立LoRA r8/a32与零初始化循环偏置，8×3090

用户确认计划后授权实现。复制当前samsone356m_s2_multipass_option_logitnorm到code/RSmol/samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/，新增run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh。保留母本/第一阶段标定/旧实验，139份受保护既有源码/资产/测试原字节不变。仍Windows本地源代码→用户GitHub同步→远程Linux权重/封存S2/音频/GPU；未stage/commit/push、安装联网、读取生产权重/训练库或实际提交GPU。RM只前插并保留写入前最新全部历史字节。

仅L14～25的q/k/v/o_proj及MLP gate/up/down_proj增加第二遍pass2、第三遍pass3两套独立LoRA，rank8/alpha32/scale4/dropout0，第一遍及三个Coda均base only。原融合concat gate不加LoRA。A逐模块独立Kaiming随机、B全零，安装隔离RNG不改变母本训练随机流；保留原weight/bias Parameter对象/state键，基础LM仍训练，未切换LoRA-only。双bank总3256320参数。新增独立e2/e3各960维全零，总1920参数，新增合计3258240。

精确轨迹：H0=Front(X)；H1=Gate(Core_base(H0),H0)，T1=Coda(H1)；U2=H1+e2，H2=Gate(Core_base+LoRA2(U2),U2)，T2=Coda(H2)；U3=H2+e3，H3=Gate(Core_base+LoRA3(U3),U3)，T3=Coda(H3)。偏置全序列逐位置广播，每遍入口仅一次，不新增token/位置或改变mask。T1/T2出口严格融合后H1/H2，未加下一遍偏置；非原地加法防污染锚点。gate的previous同该遍带偏置入口，Coda不回流Core。每block只启用对应bank，finally复位，不merge进共享W；异常和后续推理不会残留错bank。

新增LoRA A/B及e2/e3全部加入原gate LR组，max4e-5/min2e-6，同原warmup/cosine/AdamW .9/.999 eps1e-8 wd.01；原常规max1e-5/min1e-6。新schema102/独立route完整保存恢复双bank/双bias及optimizer/RNG；严格rank/alpha/偏置位置/出口/初始化/data/source/environment/loss合同，拒绝旧schema101及其他路线。首步B0导致A梯度为0预期，B和bias获得梯度，更新后A有梯度；梯度审计按角色区分，不误报断图。

其余全保持当前实现：R3.5195、tau只派生1/R=0.28413126864611454，三出口首字母全34111 LogitNorm gold集合CE权重.07/.29/.64＋仅T3首字母后分隔符/正文/EOS原始CE beta1；样本N与tokenU覆盖全rank/GA独立分母，world/N和world/U抵消DDP均值不除GA，无额外惩罚/范数detach。原生答案/单EOS/500上限/因果/首字母移位及EOS-PAD掩码保持。loss/data/options/train/checkpoint/initialization/released_state/preflight/inference/raw_generation/staging/native_text/native_preprocessing共13核心文件与母本字节一致。原始发布Samsone356M SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8+新gate W0/b-2+新适配器从头，原Whisper/SEP/绑定embedding-head冻结、projector/LM32/FinalNorm训练。8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8、FP32/noAMP/noTF32/noScaler/noClip/noCheckpoint/noCache、micro2/GA4/GBS64、3epochs/seed1234、完整封存S2。若N272824则4263更新/轮、12789总步、warmup640，服务器重核。

正式训练70block/3gate/3norm/3head，推理56block且使用学得双LoRA/双bias，最终原始logits不应用R缩放；母本实例内完整前缀无cache HF生成适配保持。训练日志、tmpfs原字节复制和完成切换、每半轮完整checkpoint/最新4份、严格冻结及head绑定、模型/AdamW/RNG/游标恢复保持。初始B0/e0三出口与母本逐值一致，参数共享及RNG保留。

最终完整离线CPU18/18通过、0skip，主体101.129秒/总106.035秒，139保护文件不变。真实小native32/eager+SDPA/34111头/BPE/WAV/Autograd/AdamW、非零LoRA的独立dense W+4BA参考、错误gate residual与错误偏置后出口负对照、T1无后两遍新参数直接梯度/T2无第三遍直接梯度、遍次独立/异常清理、初始等价及首后步A/B/bias梯度、全尺寸960/320GQA形状和3258240计数、同gate LR且optimizer唯一成员均通过。原双分母/小模长/径向梯度/multigold/EOS掩码、真实两进程Gloo完整3轮/尾批1样本空rank/轮内中断模型和AdamW比较、独立2步smoke、新schema strict拒绝与原始logits/HF生成恢复通过。Bash两脚本语法/4文档块/真实纯预览、CPU失败零提交/preflight-only零提交/成功一次vc接口夹具通过。小audio/features、封存9条元数据和调度接口明确夹具，不声称生产CUDA/NCCL/3090显存吞吐/收敛通过。Windows测试仅现有torchaudio ABI适配/文件rendezvous，不进入Linux。首两次失败分别为测试将GQA/MLP当方阵计数及将stack反向零梯度当None，修正测试并保留validation.runs，生产源码在这些验收期间未变。

本地按新包sync_files.txt精确git add，审阅后用户commit/push；远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh直接提交正式训练，短测非强制。--check-args纯预览，--preflight-only仅CPU，--smoke-updates 2独立可选短测；--resume-checkpoint绝对路径仅恢复本新实验自身。默认outputs/RSmol/samsone356m_s2_logitnorm_lora_r8_a32_stepbias_r3p5195_fp32_3epochs_gbs64_v1/formal_TAG/formal；正式完成需training_report PASS/3epochs全覆盖/精确total_steps和最终模型重载，smoke仅PASS_SMOKE。README/parent_sources/sync（184路径）与audit_reports/samsone356m_logitnorm_lora_r8_stepbias_{protected,validation,bash,delivery}.json交付。当前源码SHA256 a2c3e721372d1bbf36281ba7a1b87861e793e2b7f497d2485bc13798a8770a37。

## 2026-12-12：交付Samsone356M三出口Option-Subspace LogitNorm正式训练，R3.5195，8×3090

用户确认第二阶段计划后授权实现。隔离复制原samsone356m_s2_l14_25x3_concat_gate到code/RSmol/samsone356m_s2_multipass_option_logitnorm/，新增run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh；保留第一阶段标定包及108份既有训练/标定/vendor/数据代码原字节。仍Windows本地源代码→用户GitHub同步→远程Linux权重/封存S2/原音频/GPU；未stage/commit/push、安装联网、读取远程生产权重/训练库或实际提交GPU。本RM仅前插，保留写入前最新历史全部字节。

首次严格从原发布models/Samsone/samsone_356m_model_bf16.ckpt完整加载，拒绝项目训练payload并核标定原初始化SHA8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8。安装全新共享concat gate W0/b-2，原32层/960/MLP2560/15:5GQA/34111绑定embedding-head。R唯一配置源固定3.5195，tau只派生1/R=0.28413126864611454，记录用户确认1.5M四位小数舍入来源及标定M/Q75，不重跑标定、不退回step12789、不动态调R。训练projector/LM32/FinalNorm/gate，冻结Whisper并eval、SEP及绑定embedding/head；原dropout.5、FP32/noAMP/noTF32/noScaler/noClip/noGradientCheckpoint/noCache保持。

L1～13一次、共享L14～25三遍且每遍全序列gate后H1/H2/H3各过同一完整L26～32及FinalNorm/head；Coda不回流Core。正式49共享+21尾部=70block/3gate/3norm/3head。T1/T2 head仅首字母预测行，T3 head合并首字母与剩余答案有效行后拆开监督，避免全题面/pad的词表矩阵。三出口仅首字母有效选项logits去均值，r>1e-4可微归一化到R、分母不detach，小模长原值分支同时避免sqrt0梯度NaN；scatter仅有效原槽，保留均值及其他词logits。完整34111 log_softmax后gold集合logsumexp负值；不加NLL铰链/模长惩罚。gold按原正文大小写/空白等价，不按ASCII清洗碰撞。

L_letter=sum_samples(0.07 CE_LN_T1+0.29 CE_LN_T2+0.64 CE_LN_T3)/N_actual；L_text=sum_T3_raw_CE_after_first_letter_including_separator_body_EOS/U_actual；L_total=L_letter+1.0L_text。两个分母覆盖整个optimizer更新的全部rank/累积微批，反向world/N和world/U抵消DDP平均，不额外除GA、不平均微批均值。原首字母目标位置a用a-1 logits，正文从目标a+1开始；EOS和PAD同token0时按response/attention mask区分，EOS保留，首字母不重复计正文。完整原生题面/answer cue/答案+单EOS/500上限/禁止截断及因果保持。原S2仍四非空选项，loss内核支持变长K/有效mask/多gold。K4单gold条件CE下界约.05025776，推理原始CE不受该固定半径下界约束。

正式8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8；第一阶段4090设置不扩展到正式训练。全封存S2训练集3epochs/seed1234，micro2/GA4/GBS64，原AdamW .9/.999 eps1e-8 wd.01，常规max1e-5/min1e-6、gate max4e-5/min2e-6，ceil5%warmup+cosine。若N仍272824则4263步/轮、12789总步、warmup640、尾批56，服务器重新核N。每半轮保存完整schema101模型/AdamW/两组scheduler游标/每rank RNG，最新4文件；严格新route/loss/R/source/data/index/init/environment/frozen/tie/inventory恢复，拒绝旧schema2或不同R/其他路线。日志超恢复点先备份后回退。

CPU功能环境/完整数据映射stat与原生BPE索引/严格模型准入后才一次vc，失败零提交。节点8rank复核；原tmpfs raw-byte后台复制完成再切换本地读，拥有token匹配才清理，不全库预解码或计算音频内容hash。默认独立outputs/RSmol/samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1/formal_TAG/formal。--smoke-updates 2另起smoke_TAG/formal，使用真实正式架构/数据/调度，保存重载校验后PASS_SMOKE；不自动启动正式训练，smoke checkpoint不允许正式初始化/恢复。原始参数预览和--preflight-only保留。metrics单独记录三出口LNCE/letter/text/实际N-U/原模长与比值/LabelMass/准确率/低模长比例、梯度和LR，以及最慢rank耗时/吞吐和max-rank峰值CUDA allocated显存。

inference.py提供新schema严格恢复，普通前向仅原56block T3及原始logits，不应用R或恢复optimizer/RNG到模型。HF4.54对inputs_embeds会强制cache，故仅该恢复实例采用raw_generation输入准备适配，拼原多模态前缀和已生成token、无cache完整重算，不改层计算/参数/评分/停止规则；HF greedy与独立逐步原56block结果逐token一致验证通过。旧评测只支持旧schema时须使用新恢复入口，不能强塞。原始模长比是否趋近1、净纠错率是否改善仍为实际训练后结果，不作通过门槛。

最终完整离线CPU11/11通过、0skip，主体92.361秒/总98.459秒。真实小native32/eager+SDPA/34111头/BPE/原SoundFile WAV、三出口对独立原recurrent及原生七层Coda、70/3/3/3实测、共享Coda梯度累加和全部32层/projector/gate/FinalNorm梯度、径向梯度/均值与非选项/零与阈值分支、多gold/无ASCII误并、首字母与正文/EOS掩码通过。两个真实CPU Gloo进程用明确小audio/features及封存9条夹具，实际DDP/AdamW/全3轮/尾批1样本空rank、不同微批/token数手算全局梯度、轮内中断恢复完整模型/AdamW比较和独立2步smoke保存重载通过。实际Bash预览/语法、CPU失败零vc/preflight-only零vc/成功一次vc接口夹具、CPU准入JSON Path及整数键往返、发布SHA拒绝、新schema恢复/原始logits和HF生成通过。最初Windows libuv及HF强制cache边界失败保留validation.runs，修复后完整通过，未跳过或放宽正式校验。Windows测试用torchaudio ABI适配和文件rendezvous，Linux生产不引入这些测试适配。未运行生产checkpoint/CUDA/NCCL/3090，实际显存吞吐与收敛待远程短测/正式训练。

本地按新包sync_files.txt精确git add，审阅后用户commit/push；远程RSLAM根git pull --ff-only，先bash code/RSmol/run_samsone356m_multipass_option_logitnorm_8gpu_3090.sh --smoke-updates 2查看PASS_SMOKE，再同脚本无参数独立提交正式3轮。恢复加--resume-checkpoint绝对路径，自动使用原outer目录。正式须training_report.status=PASS、完整3轮覆盖/精确total_steps和最终重载通过。交付README/parent_sources/sync及audit_reports/samsone356m_multipass_option_logitnorm_{protected,validation,delivery}.json。当前源码SHA256 618cb2f34c4a4fb4e2dd391166672fdb2729f5d0c83a4f004007f489e703f2c2。

## 2026-12-11：第一阶段Option-Subspace LogitNorm标定改为单卡4090

用户要求第一阶段任务改4090单卡，其他不变。新入口code/RSmol/run_samsone356m_option_logitnorm_calibration_4090.sh；旧_3090.sh兼容转发同一4090入口。隔离包submit.py队列改pdgpu-4090，仍1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8。原发布Samsone356M+新gate W0/b-2、封存S2训练集随机1000/seed1234、FP32/三出口真实尾部、用户定R/tau及原输出目录完全保持，protocol和全部CLI默认参数逐值相同；固定tag/config提交命令逐参数比较仅partition从pdgpu-3090变pdgpu-4090。科学计算和初始化代码原字节未改。

源码清单加入新入口并保留旧入口，README/sync_files.txt及delivery/bash/validation审计同步。此前全14项CPU验证历史保留；本次资源相关3项回归全部通过、0skip，实测新旧Bash入口都预览4090/1GPU/8CPU/32G/1node，3脚本Bash语法通过，CPU失败零提交/preflight-only零提交/成功一次vc交接均用明确接口夹具。73受保护原文件不变；当前源码SHA256 7b876a714240a4a31bb41ba4a45b221a62338d191199d35b85665787797bd71f。资源改动证据见audit_reports/samsone356m_option_logitnorm_calibration_4090.json。未访问生产权重/音频或实际提交GPU，不宣称4090实跑完成。RM仅前插保留本次写入前最新全部历史字节。

同步后远程仓库根git pull --ff-only，再bash code/RSmol/run_samsone356m_option_logitnorm_calibration_4090.sh；纯预览加--check-args，仅CPU加--preflight-only。仍回传完整输出，用户据analysis/summary.md的M/Q75和候选R/tau再决定第二阶段。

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


## 2026-12-11：交付原始Samsone356M三出口Option-Subspace LogitNorm第一阶段1000条标定，单卡3090

用户确认两阶段方案后授权仅实现第一阶段。隔离新增code/RSmol/samsone356m_s2_option_logitnorm_calibration/及run_samsone356m_option_logitnorm_calibration_3090.sh；复制原concat_gate初始化/循环/原生文本及完整360M配置BPE，9份直接复制文件字节一致，initialization只改为本包严格发布权重loader。来源见parent_sources.json。73份受保护原实现文件全部原字节保持；本RM仅前插，写入前历史1253292字节完整保留。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/音频/GPU；未stage/commit/push、安装联网、读取生产权重或提交GPU。

初始化必须是原发布/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt，绝不是step12789或其他已训练Loop。完整strict恢复Whisper/projector/LM/SEP、34111绑定embedding/head、原32层960维/MLP2560/15:5GQA，再安装全新共享concat gate W=0、bias=-2，三遍均融合。loader额外拒绝route/contract/schema_version/optimizer等项目训练标记，每次核新gate原值。FP32/eval/inference_mode/seed1234，无AMP/TF32/cache/梯度/optimizer。

原封存S2训练库s2_samsone_paths_filtered_v2先核seal、metadata、sample_key原录音映射及stat，无音频内容hash或全库预解码。random.Random(1234).sample(range(N),1000)无放回均匀抽样，保留抽取顺序/训练行号/ID/sample_key/来源计数；不按正误/模长筛题，失败不换样，少于1000拒绝。完整原生QATextDataset+BPE核原答案首字母/正文/EOS、500token上限及与teacher-forcing答案前缀逐token一致；正式仅prompt、GT不输入，无额外letter指令或题面EOS。当前原S2严格四非空选项；统计内核支持变长有效K/排空槽/多gold，gold按原正文大小写/空白等价，不因ASCII清洗碰撞错误合并。

每题原SoundFile FP32/各声道16k/mono/首30秒或补480000/Whisper50及projector各一次。前L1～13→共享L14～25三遍及每遍新gate→H1/H2/H3；三个完整post-gate序列分别通过同一真实L26～32、FinalNorm、原lm_head，在最后prompt位置取完整34111 FP32 logits，Coda不回流Core。正式49共享+21尾部=70block/题、3gate/3norm/3head，全1000题70000block/3000出口。抽取顺序前12题另对原完整56block recurrent T3诊断，额外672block/12head单列。数值仅诊断无新容差门槛，top1不同REVIEW_REQUIRED，shape/非finite/参数/身份/覆盖错失败。

CPU NumPy FP64从FP32 artifact重算有效选项去均值模长，T1等题权1000条中位数M和Q75用于标定；保存三出口分位数、来源/K分组、低模长比例、原始模长比T2/T1与T3/T2，分母≤1e-4记null不加epsilon。候选M/1.1M/1.2M/Q75列R及tau=1/R，红线[0.9M,1.5M]及推荐[M,1.2M]明确标记，越界不自动裁剪/采用。仅离线重构诊断：范数>1e-4才缩放，保留选项均值和非选项logits，完整词表gold集合CE、条件CE和Label Mass分开报告；保留均值不表示Label Mass数值不变。M≤1e-4报DEGENERATE_CALIBRATION，不伪造R；其他AWAITING_USER_RADIUS。selected_radius/selected_tau始终null，用户看真实报告定R/tau，本包不能启动训练。

第二阶段loss只记录合同、未在此次实现Torch训练loss：L_letter=sample_mean(0.07*LN_CE_T1+0.29*LN_CE_T2+0.64*LN_CE_T3)，严格只首个选项字母位置；L_text仅T3原始logits在首字母之后全部答案token（含分隔符/正文/EOS）的token_mean CE；L_total=L_letter+1.0*L_text。两个分母独立，不额外平均二者，不加附加惩罚，不detach范数分母。推理继续原始logits，不加载/应用R；用户定温度后再单独实现训练。

一个pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8。CPU环境+完整发布模型+样本准入并释放后只一次vc，节点CPU复核，fresh GPU worker在Torch导入前绑定唯一调度器卡，无DDP/torchrun/自动安装。逐题3×34111压缩FP32 NPZ及身份先原子保存，再questions/progress逐条fsync；中断只补未完成题，完成题零新编码/前向。partial先备份修复/progress可重建、孤儿先核身份后重算并记差异、完整坏行/坏artifact/错身份拒绝。输出所有权/源码LF归一化/JSON往返/完整模型state及Parameter对象/head绑定复核。复制构造器的Path参数及整数配置键在本包runtime边界规范化，完整admission/model审计可JSON保存。CPU分析不需Torch/权重/音频/原远程路径；全部NPZ未压缩约0.381GiB，无全序列隐藏张量。

最终完整离线CPU14/14通过、0skip，主体101.471秒/总109.303秒，73保护文件不变。真实小32层Llama/eager+SDPA、34111头/原BPE、实际BF16发布格式strict加载及训练schema拒绝、原SoundFile WAV重采样/mono/crop；三出口对独立原recurrent+原生七层Llama Coda、gate前错误负对照、70/3/3/3调用、GT盲性/无梯度/参数不变通过。1000编排和GPU/提交接口明确夹具，真实NPZ/fsync/13中断后续987/完成零新前向/partial备份/progress补齐/孤儿及坏身份拒绝；fresh无Torch无源音频CPU重算、fresh worker导入Torch前绑卡、CPU失败零vc、成功一次vc/preflight-only零提交和完整模型审计路径序列化通过。未读取生产权重/训练库或运行CUDA，不声称实际3090显存/吞吐/M/Q75已验证。沙箱拒读既有torchaudio或阻止Bash信号管道后获准沙箱外离线验证，无安装联网。11/13/最终14项通过历史保留validation.runs，未放宽校验。

本地按新包sync_files.txt精确git add，审阅git diff --cached --stat后用户自行commit/push。远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_option_logitnorm_calibration_3090.sh；同命令续跑，--check-args纯预览，--preflight-only仅CPU零提交。默认outputs/RSmol/samsone356m_option_logitnorm_calibration_released_fp32_n1000_seed1234_v1/；完成需experiment_report.status=PASS、samples1000/exits3000并查scientific_status。analysis/summary.md、radius_report.json和radius_candidates.csv供用户定R/tau；须回传整个输出含全部1000NPZ、questions/progress、input_manifest/run_config/model_audit/worker_report/raw_complete。独立CPU重算：bash code/RSmol/samsone356m_s2_option_logitnorm_calibration/run.sh analyze。交付README、parent_sources、sync及audit_reports/samsone356m_option_logitnorm_calibration_{protected,validation,bash,delivery}.json。最终源码SHA256 5bb7b486d9394d61e553b5ea71aa151f4c076d258662de9d7e9a2a4d69505f76。

## 2026-12-11：交付MMAR逐题匹配静音→正常Audio50潜状态恢复，单卡3090

用户批准静音恢复计划后授权实现。隔离新增code/RSmol/samsone356m_mmar_silence_restore/及run_samsone356m_mmar_silence_restore_3090.sh；复用原schema2 strict恢复/公开前端/真实coda、原MMAR995/BPE，保留所有既有Option gate、敲除、state transfer、logits分解和训练实现。仍Windows本地仅源代码→用户GitHub同步→远程Linux权重/数据/音频/GPU；未自动stage/commit/push、安装联网、访问生产checkpoint/CUDA或实际提交GPU。548份既有文件原字节保持；本RM仅前插，之前全部历史原字节/SHA完整保留。

固定原Loop concat-gate checkpoint samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt，原发布356M初始化后完整schema2 strict恢复LM/projector/学得gate、冻结原值/checksum、embedding/head绑定及step12789/3epochs/cursor[3,0]/recipe；不恢复optimizer/scheduler/RNG、不扫描训练库、不重新初始化gate。FP32/eval/inference_mode/seed1234，无AMP/TF32/cache/teacher forcing/自由生成。只原题原序选项+原生规范化与精确' answer: '，无额外letter指令，评分仅之后首个有效选项字母概率/argmax，非完整选项文本likelihood。GT只用于评分筛题，不喂模型。

MMAR1000按此前同一unique-valid-GT保留995，ID原序/类别/scorer/5排除相同，Signal43/Perception404/Semantic411/Cultural137。全995题正常和静音各跑一条完整三出口基线；主集合S严格仅normal_T3对且silent_T3错，所有合格题原序全保留、不限量、不排名，不加正gold概率差过滤。逐题完成两基线后即可独立判定并算四恢复条件，最后从全部995原始记录封存selection.json，无需全库隐藏张量或第二遍音频。零合格题保留筛选证据并明确NO_ELIGIBLE_QUESTIONS、分母为0的指标null，不补样。

静音逐题通过原SoundFile FP32/各声道16k/mono/裁剪或右补480000后，在feature extractor入口清零波形并保留原逐样本mask，再经原Whisper/projector；正常和静音各编码一次，不共享跨题静音编码，不清零潜状态。核对完整mask、valid_samples、音频50/两SEP/文本长度和非音频输入embedding逐值一致；mask SHA仅针对内存mask，非音频文件内容hash。仅源路径存在非空/根边界检查，不做音频hash或全库预解码。

H0=L1～13后，H1/H2/H3=三遍L14～25及各原gate融合后，音频A仅零起始1～50，排除SEP0/51及Question/Options/answer读出。四条件均从未干预静音轨迹独立分支：R1将静音H0[A]替为同题正常H0[A]，第一遍开始/逻辑14前；R2替H1[A]，第二遍开始/逻辑26前；R3替H2[A]，第三遍开始/逻辑38前；R_tail替H3[A]，逻辑50前直接真实尾部。只一次同深度替换，瞬间其他行严格静音原值；保存该遍gate previous之前替换，使残差入口也含正常音频。所有后续C_t/gate沿干预轨迹重算、不改gate、不冻结非音频、不跨条件接力。记录Audio后续与正常同深度的逐值及误差诊断；Options/answer读出区域范数/RMS/余弦/距静音及正常距离单独统计，零分母null，不用全序列指标掩盖SEP，也不落完整隐藏张量。

R1存T1/T2/T3，R2存T2/T3，R3和R_tail各T3；每出口都gate后完整序列运行真实L26～32、final RMSNorm/head，最后提示位置34111完整FP32 logits，非逐层lens/直接unembedding或另训浅模型。两基线各70block/三出口，恢复分别57/38/19/7block，共每screened题140block六出口、每selected额外121block七出口。全任务139300+121*Nselected正式block，5970+7*Nselected出口。原序前12题两基线对原训练no-cache T3；前12个selected题四条件对原训练临时边界hook T3、自状态替换复现静音、全状态替换复现正常各可用出口。参数只读共享，不复制整套GPU模型，异常清理hook；数值仅诊断无任意阈值，top1差异REVIEW_REQUIRED，shape/finite/身份/状态/覆盖错失败。

最终T3恢复率=patched正确/Nselected。提前出口另分固定集合答对率、相同出口静音原错题中的真实修复率、原对题中的损害率，存实际分子分母和C→C/C→W/W→C/W→W/预测变化，不把原本正确算修复。R2单独T2→T3保持/损害/延迟正确/均错，并存对应静音出口正误。比较统一T3，以及恢复后同算一遍R1/T1-R2/T2-R3/T3、同算两遍R1/T2-R2/T3和各入口减R_tail。FP64稳定候选gold概率、条件/全词表NLL、label mass/log mass与分位数和低于99%/95%比例、熵、margin_top1/margin_set及候选向量，NLLfull=NLLcond-logM诊断。默认10000/seed1234按题共同bootstrap，点态95%CI非同时，selected区间以固定筛选集合为条件，不宣称代表全MMAR或包含筛选不确定性。不用可能非正/近零概率差作主恢复比，不加epsilon/clip；保留非正gap入选题数。

解释边界：R2/R3优于R_tail支持尾部前计算利用新音频；接近R_tail可能主要尾部直接读音频。R2/T2恢复而T3损害及延迟答对需结合静音出口。R1已在前13层之后，文本/后SEP含静音历史，不能要求必100%恢复；失败也可能早期历史/后SEP/混合状态兼容性/剩余计算，不足以宣称丧失重听。Options状态变化或准确率改善不独证Audio→Options→Answer唯一中介。

一个pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8。CPU环境/全输入BPE/strict模型检查并释放后vc，节点CPU复核，fresh worker在Torch导入前绑定唯一调度器卡，无torchrun/DDP/自动安装。每题一个事务：两基线+入选时全部恢复先原子FP32 NPZ，再questions/progress逐题fsync；中断仅重做未完成题，完整题零编码/前向。partial先备份修复/progress重建，孤儿artifact核实验/题目/入选/出口身份后重算记录差异再替换，完整坏文件/错身份/坏行拒绝。最终完整模型值/Parameter/tie、输入与源码复核，JSON往返config身份稳定、源码LF归一化。CPU分析无Torch/权重/音频依赖且不要求原远程路径存在；FP32 artifact权威，FP64归约差异只诊断、预测不同REVIEW_REQUIRED，缺Matplotlib保留数值退出2不安装。

最终离线CPU13/13通过、0skip，主体119.470秒/验证126.641秒，548既有文件原字节保持。真实小Loop/学得gate/完整BPE34111头、独立原训练forward+七层原生Llama coda核两基线和四条件全部出口，音频行精准/非音频入口不变、gate残差入口错误负对照、后续Audio正常/Options传播、GT盲性、261正式block/13head、异常恢复、真实schema2全state strict恢复通过。短立体声和长WAV核零波形/原逐样本mask/两次编码。完整995编排用明确合成模型/GPU/logits但真实NPZ/fsync/fresh worker，夹具selected498/9456出口（不是生产题数/效果），负概率差入选、提前出口分母不同、R2先对后错/先错后对、13题中断续982/1964编码、完成零前向、零合格题/孤儿/progress修复/坏行错身份完整坏artifact拒绝通过。全量CPU重算、无ML/无源音频fresh分析、10000配对bootstrap、vc资源与CPU失败零提交、Bash语法/纯预览通过；实际Bash入口--check-args另用显式conda激活夹具通过，未调用vc。7组PNG/SVG视觉检查完成，状态图0起点避免恒定值浮点差放大。首6项核心、完整13项和图表/夹具修正后完整13项均PASS，历史在validation.runs，未放宽正式校验。沙箱拒读Pillow/禁止Bash信号管道后获准沙箱外离线验证，无安装联网。

真实MMAR metadata SHA7240ecca11b252c782ef44d4d19f711dd9b8424656a2bc3f92c548e318d25cee，全995题BPE宽65～245，无截断，prompt SHA cd5c905e6c290f52766315208fd6305e53c9d66932c3ed9630b924868133184a，与原冻结cohort一致。本地音频为tar，元数据验收不声称音频已解包存在或解码；未访问生产checkpoint/CUDA/3090，实际显存/吞吐/selected题数和科学结论待远程运行。

README/sync_files.txt（580路径）和audit_reports/samsone356m_mmar_silence_restore_{protected,validation,real_inputs,plot_fixture,bash,delivery}.json交付。本地用户按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mmar_silence_restore_3090.sh mmar，同命令续跑，--check-args纯预览/--preflight-only仅CPU。默认outputs/RSmol/samsone356m_mmar_silence_audio_state_restore_fp32_step12789_native_v1/loop/mmar；完成需PASS/rows995/selected真实数/exits5970+7*selected并查scientific_status。CPU重画bash code/RSmol/samsone356m_mmar_silence_restore/run.sh analyze mmar。必须回传完整输出尤其worker/logits全部995NPZ、questions/progress/selection/report及根run_config/input_manifest。每NPZ未入选6×34111/入选13×34111，未压缩约0.76GiB加每selected0.91MiB/最大约1.65GiB，不落全序列隐藏张量。7组图screening_baselines、recovery_by_entry、exit_recovery、equal_post_restore_compute、recovery_retention、state_changes、category_recovery；另全出口、配对、恢复率、转移含对应静音正误、state、gate、汇总CSV及summary。最终源码SHA 216a034463b55417125103ec312d582c804e545c63cb408e9fc5589e92d02538。

## 2026-12-11：交付MMAR Options六种循环边界更新组合，单卡3090

用户指定Options仅第一/第二/第三遍、第一二/第一三/第二三遍更新，MMAR单卡3090，并授权实现。隔离新增code/RSmol/samsone356m_mmar_option_gate/及run_samsone356m_mmar_option_gate_3090.sh；复用既有strict恢复/原生前端/稳定字母评分，复制原MMAR995 reference和原生BPE spans，旧Full/Loop敲除、Gate sweep、state transfer、logits分解及训练源码保持。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/音频/GPU；未自动stage/commit/push、安装联网、读取生产checkpoint或提交GPU。518份既有保护文件原字节保持；本RM仅前插，写入前最新历史完整保留并核SHA。

固定原concat-gate Loop samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt。原发布356M初始化后schema2完整strict恢复全部LM/projector/学得gate、冻结原值/checksum、embedding/head绑定、step12789/3epochs/cursor[3,0]/recipe；不恢复optimizer/scheduler/RNG，不扫描训练库。FP32/eval/inference_mode/seed1234，无AMP/TF32/cache/生成/teacher forcing。

7条件：baseline保留G1/G2/G3；keep_1关闭G2/G3；keep_2关闭G1/G3；keep_3关闭G1/G2；keep_12关闭G3；keep_13关闭G2；keep_23关闭G1。不加全0条件，保留的gate是原学得张量，不是设1。每遍正常计算Core(Hprev)、原sigmoid gate及自然融合，关闭时仅将gate后Options行复制为该遍入口Hprev的Options，其他行逐值等于该边界自然融合。绝不置零潜状态/参数/gate logit，不复用baseline的C_t/G_t，后续沿自身轨迹重新计算。这是边界更新旁路，12层内部Options及Answer信息交互仍发生，不等价逐层冻结或仅Answer更新。

每题公开前端编码一次、L1～13前段一次；每条件重算L14～25三遍及G1/G2/G3，逻辑边界25/37/49。gate后完整H1/H2/H3分别经真实完整L26～32、final RMSNorm及head，保存最后提示位置34111 FP32 logits。每条件36core+21coda=57正式block，七条件加共享前段共412/题、995题409940；20895出口。T3主终点，T1/T2仅固定最终权重的真实提前coda，非逐层lens或另训浅模型。原序前12题各条件另用独立原训练no-cache forward+临时gate输出hook诊断T3，参数共享只读、不复制GPU模型、异常移除hook。数值仅诊断不设新容差门槛；top1不同标REVIEW_REQUIRED，shape/finite/身份/状态/覆盖错误失败。

MMAR原1000按旧同一unique-valid-GT保留995，5排除、ID/原序/类别/scorer对齐；Signal43/Perception404/Semantic411/Cultural137。全题均跑，不按模型结果筛题。只原题原序选项+原生规范化和精确' answer: '，无额外letter指令。Options为非空原槽标签/分隔符/正文BPE位置全部通道，排除Question/cue/末尾读出/SEP/audio；空槽保持原编号但不干预/不入候选。只评分answer:后首个有效选项字母概率/argmax，非完整文本likelihood或官方自由生成，GT只评分。原SoundFile FP32/各声道16k/mono/首30秒或补480000/Whisper50/两SEP；只路径存在非空/根边界检查，不做音频hash/全库预解码。

FP64稳定计算条件gold概率/NLL、全词表gold概率/NLL、label mass/log mass及分位数和低于99%/95%比例、归一化选项熵、margin_top1/margin_set、候选logits/概率/预测。保留NLLfull=NLLcond-logM诊断。六条件逐题配对baseline，报告错变对/对变错/两类不变/预测变化；同次数内keep1/2/3及keep12/13/23配对，类别和baseline正误仅描述不筛题。默认10000/seed1234共同按题bootstrap，点态95%CI非同时区间或测试集选优泛化。G1正常时G2/G3关闭2×2交互I_F=keep1-keep13-keep12+baseline，按各指标方向解释。改善支持边界Options更新有害，不能独证表征坍缩或训练改法；无改善也不能排除循环内部Options变化。

一个pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8。CPU完整数据/BPE/strict模型准入释放后vc，节点CPU复核，fresh worker在Torch导入前绑定唯一调度器卡，无torchrun/DDP。每题baseline后六条件，完整题零新编码/前向，部分题重做编码和干净前段一次、仅补缺条件。原子NPZ先于conditions/progress逐条件fsync，partial备份修复/progress可重建；孤儿artifact核身份后重算记录差异再替换，完整坏行/坏文件/错身份拒绝。模型完整值/Parameter/tie、输入与源码最终复核，config身份JSON往返一致、源码LF归一化。

最终完整离线CPU11/11通过、0skip，主体443.861秒/验证451.244秒。真实小Loop56/学得gate/完整BPE34111头/WAV，七条件三出口对独立原训练forward+原生七层Llama coda，逐值旁路/其他行原融合/内部仍更新/候选重算/GT盲性/412block/异常恢复及实际schema2完整strict恢复通过。完整995×7=6965记录/20895出口用明确合成logits/GPU夹具但真实FP32 NPZ/fsync/fresh worker：13条件中断含partial、续6952条件/994新编码、完整零前向、孤儿/progress修复/完整损坏拒绝、CPU全量重算和无Torch/无源音频fresh分析通过。非零修复/损害与净准确率恒等式、晚交互T1/T2零、默认10000配对bootstrap、vc单卡资源及CPU失败零提交通过。7组PNG/SVG夹具视觉检查完成，label mass轴0～100%避免浮点差异放大。实际Bash入口--check-args用显式conda激活夹具通过，未调用vc。沙箱拒读Pillow/阻止Bash信号管道后获准沙箱外离线验证，无安装联网。首5项核心、完整11项、图表/日志目录/夹具修正后完整11项均PASS，validation.runs保留历史，未放宽正式校验。

真实MMAR metadata SHA7240ecca11b252c782ef44d4d19f711dd9b8424656a2bc3f92c548e318d25cee，1000→995元数据/冻结cohort/全题BPE通过，宽65～245，无截断；prompt SHA cd5c905e6c290f52766315208fd6305e53c9d66932c3ed9630b924868133184a。本地音频为tar，此项不声称音频实际存在或解码，远程准入仍逐题检查。未加载生产checkpoint/CUDA/3090，不把夹具曲线当作生产效果，真实显存/吞吐/科学结论待远程运行。

README/sync_files.txt（549路径）及audit_reports/samsone356m_mmar_option_gate_{protected,validation,real_inputs,plot_fixture,bash,delivery}.json交付。本地用户按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_mmar_option_gate_3090.sh mmar；--check-args纯预览，--preflight-only仅CPU，同命令续跑。默认outputs/RSmol/samsone356m_mmar_option_gate_retained_updates_fp32_step12789_native_v1/loop/mmar，完成应PASS/rows995/condition_records6965/exits20895，并查scientific_status。CPU重画bash code/RSmol/samsone356m_mmar_option_gate/run.sh analyze mmar。6965个NPZ各含3×34111完整FP32 logits及身份，未压缩约2.65GiB，无全序列隐藏张量；必须回传整个输出，尤其worker/logits全NPZ、conditions/progress/report和根run_config/input_manifest，不能仅传图CSV。7组图为final_condition_metrics、paired_vs_baseline、exit_trajectories、gate_effective_updates、repairs_harms、late_gate_interaction、category_deltas；另逐出口/配对/gate/交互/类别/汇总CSV及summary.json。最终源码SHA 1836a1606a6d09153a1195c001a4d4925d1061ad4f817682ec30669c81d11fa7。

## 2026-12-11：交付ADQA三出口logits模长/方向及Shapley分解，单卡3090

用户批准三遍真实尾部logits重跑计划，补充四角点Shapley对称主效应、两种NLL与label mass、带符号alpha分区及两种margin后，指定单卡3090并授权实现。隔离新增code/RSmol/samsone356m_adqa_logit_decomposition/和run_samsone356m_adqa_logit_decomposition_3090.sh；复用既有strict恢复/公开前端/三遍原gate与原完整coda，复制state-transfer原生inputs/spans并改独立manifest schema。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/ADQA音频/GPU；未自动stage/commit/push、安装依赖、联网、读取生产权重或实际提交作业。482份既有来源代码/资产/测试原字节保持；本RM只前插，写入前最新历史完整保留。

固定原concat-gate模型samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt，沿用schema2完整strict恢复和原发布356M初始化，含完整LM/projector/学得gate、冻结原值/checksum、embedding/head绑定、step12789/3epochs/cursor[3,0]/recipe，不恢复optimizer/scheduler/RNG或扫描训练库。native32/960/MLP2560/15:5GQA/34111头，FP32/eval/inference_mode/seed1234，无AMP/TF32/cache/teacher forcing/自由生成。只原题原序选项+原生小写ASCII规范化和精确' answer: '，无额外letter指令分支或Full/旧输出复用依赖。

完整ADQA3000不按任何模型结果筛选，每题公开音频前端编码一次，正常L1～13与共享L14～25三遍/三个原gate获得H1/H2/H3。三个完整序列均经同一真实L26～32尾部、final RMSNorm和head，仅最后提示位置34111维输出；明确是gate后H_t，不是C_t/逐层lens或单独训练浅模型。49共享+21尾部=70正式block/题、3gate/3norm/3head，全题210000正式block和9000出口。原序前12题额外独立训练no-cache及cached-prefill T3参考，数值只诊断无新容差阈值，top1差异标REVIEW_REQUIRED；shape/finite/参数/身份/覆盖错误终止。音频仍原SoundFile FP32/各声道16k/mono/首30秒或补480000/Whisper50/两SEP；仅路径存在非空/根边界校验，无源音频内容hash或全库预解码。

每题原子保存3×34111完整FP32 logits的NPZ，含ID/行号/输入及实验身份；3000题未压缩约1.14GiB，不保存全序列隐藏张量，CPU用FP64重算。有效非空原槽裸字母候选保持原编号，空槽不入候选，重复gold用集合。每出口保存条件与全词表gold概率/NLL、label mass/log mass/泄漏-NLL、最大候选概率/选项及词表熵、raw/centered范数、margin_top1=maxgold-max有效wrong、margin_set=LSEgold-LSE有效wrong。两种margin不可混用，top1为0按实际原槽argmax并列；NLL全用稳定logsumexp，概率下溢不制造无限NLL。严格关系NLLfull=NLLcond-logM及配对变化分别存误差；label mass先报mean/min/1/5/25/50/75/95/99/max及低于99%/95%的比例，不能用均值>99%宣称全题等价。

主配对T1→T2、T2→T3，累计T1→T3。逐题有效选项logits去均值，r=||x||、u=x/r；存模长比/带符号余弦/角度、alpha=(xs·xt)/||xs||²、相对正交残差及sin恒等式诊断。alpha>1称前次方向投影增强、0<alpha<=1称正投影保留/衰减、alpha<=0称正交/反向投影；与expanded/contracted/unchanged尺度交叉，不能把第二组当模长必缩或第三组当top1必翻转。另按前一遍正误/答案是否变化/实际对错转移/选项数描述，存原获胜选项概率变化；二选项中心化余弦退化±1明确注明。零范数方向及跨角点/Shapley记null，不加epsilon或填假方向；真实端点全题变化另报，所有有效分母明确。

F_ab=F(softmax(r_a*u_b))四角点ss/ts/st/tt，首下标模长、次下标方向；覆盖correct/gold概率/max概率/归一化熵/条件NLL/两种margin。radius_sym=.5[(ts-ss)+(tt-st)]，direction_sym=.5[(st-ss)+(tt-ts)]，二者和为tt-ss；单独保存interaction=tt-ts-st+ss，已被各对称项分一半，不能再相加。另保留仅模长/仅方向及角点原候选概率和预测；正模长缩放须不改argmax。四角点只定义候选条件分布，不伪造反事实全词表NLL；真实出口全词表变化单独分解。数学分解不冒称网络内部机制因果贡献。默认10000/seed1234共同逐题bootstrap、点态95%CI，undefined按列有效N，不填0，不宣称同时置信/因果子群或测试集选优泛化。

一个pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8。CPU功能环境/完整数据和原生题面/strict模型准入并释放后vc；节点CPU复核，fresh独立worker在Torch导入前绑定唯一调度器卡，无torchrun/DDP。artifact原子fsync先于raw/progress逐题fsync/checksum，partial先备份；中断只重跑未完成题，完整题零新编码/前向，孤儿artifact核身份后重算并记录差异再替换，完整坏行/坏artifact/错身份拒绝混用。模型值及Parameter对象/tie、源码、输入最终复核，整数config键JSON往返一致，源代码LF归一化。CPU独立重画不加载模型/音频/Torch、不要求远程原路径存在；完整FP32 artifact为权威，不同NumPy FP64归约差异只记录，预测不同标REVIEW_REQUIRED，不设数值误差阈值。缺Matplotlib保留数值退出2，无自动安装。

最终完整离线CPU14/14通过、0skip，主体246.664秒/验证252.249秒，生产和测试源码稳定，482份来源原字节保持。真实小Loop56/学习gate/完整BPE34111头/WAV，独立原训练gate后H1/H2/H3+原生七层Llama coda三出口、T3正常前向、70/3/3/3调用、gate前候选负对照、GT盲性/异常恢复/权重不变、实际schema2序列化strict恢复通过。独立数学覆盖平移/纯缩放/纯旋转/混合交互、Shapley加和、带符号alpha与残差反例、重复gold/两margin/空槽/泄漏恒等式、下溢稳定NLL/零范数/二选项和默认10000配对bootstrap通过。完整3000/9000用显式合成logits/GPU但真实3×34111 FP32 NPZ及生产fsync持久化，freshworker13题中断/partial/续2987/完整零新编码或前向、孤儿artifact/progress修复/完整损坏拒绝、CPU完整重算及14张PNG/SVG、无Torch且无源音频的fresh分析、纯预览/实际Bash/vc单卡资源/CPU失败零提交均通过。没有把夹具GPU或合成曲线当作生产效果；7组图在夹具上完成视觉检查，label mass图避免近100%时科学偏置自动放大。

真实ADQA3000完整metadata/音频路径存在非空/所有原生BPE及区域通过，metadata SHA ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3，宽67～311，4个多gold题eval_0413/1599/1605/2681保持，960/15:5生产资产核对；不读生产权重、不解码或hash音频、不依赖历史logits，最终源码下11.35秒通过。沙箱拒读已有音频/Pillow依赖后获准沙箱外离线验证，无安装联网。最初8项核心、随后13项完整、最终14项完整均PASS，历史保留validation.runs；新增一项验证独立CPU分析，图表近100%轴和原获胜选项概率描述补充后最终复验，未放宽正式校验。

README/sync_files.txt（502路径）及audit_reports/samsone356m_adqa_logit_decomposition_{protected,validation,real_inputs,plot_fixture,delivery}.json交付。用户本地按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_adqa_logit_decomposition_3090.sh adqa，--check-args纯预览、--preflight-only仅CPU。默认outputs/RSmol/samsone356m_adqa_logit_radial_angular_fp32_step12789_v1/adqa/loop，完成自动analysis_b10000_seed1234，experiment_report需PASS/rows3000/exits9000并看scientific_status。CPU重画bash code/RSmol/samsone356m_adqa_logit_decomposition/run.sh analyze adqa。回传必须整个输出，尤其worker/logits全部3000NPZ、questions/progress/report和根run_config/input_manifest，不能仅传图CSV。7组PNG/SVG：exit_trajectories、label_mass_and_nll、radial_angular_distributions、four_corner_metrics、shapley_effects、projection_groups、decision_transitions；另完整逐题出口/配对/角点和汇总CI/分组JSON。未加载生产checkpoint/CUDA/3090或提交，真实显存吞吐和科学结论待远程运行。最终源码d3fa8d7437076b156985ace54cad73a47859fc6829749e42027fbdd23949b2cf。

## 2026-12-10：Eureka L18～L26第二遍扩展至Options＋Answer，其他训练设置保持

用户在已交付L9～15 attention2＋L18～26答案区delta两遍训练上要求仅扩大第二段循环范围。复制隔离新增code/RSmol/eureka_s2_l9_15attn2_l18_26x2_options_answer/及run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh，保留原答案区路线。第二段U1/Y1、delta重入、各层第二遍query与重组出口统一从原生首选项BPE token开始，覆盖完整Options、原生模板衔接/最后前缀预测位和完整答案/EOS。仅复用本层首遍首选项之前的音频/Question Prefix KV，Options及答案KV第二遍重算；Prefix clone只读且不detach，沿用原全局RoPE/位置和矩形因果mask，不跨forward持有KV。answer_start继续用于监督/诊断，不再决定大圈范围；输入tokens、answer/EOS-only loss及数据适配保持。

L9～15层内attention两次/门控logit-2、L18～26两遍delta门控logit0、各独立LoRA r16-alpha32及dropout、28层primary LoRA、全部原参数及音频MoE冻结、BF16前向/新增FP32参数及AdamW、Eureka enable_thinking=False原生输入、原封存Samsone S2、8×3090/64CPU/256G、micro1×GA4×8=GBS32、2epochs/seed1234、LR/warmup/保存/共享读取与可选原字节tmpfs流程均保持。仍37 block/FFN、44 attention、28856320新增可训练参数。data/model/preflight/train除命名空间外逐字保持；新旧初始化全部state及安装后CPU RNG逐值相同。新route/output/log独立，schema4拒绝旧schema3答案区循环checkpoint；本版必须从原发布Eureka新训练，只能恢复本版同合同checkpoint。

完整本地离线CPU21/21通过、0skip，主体117.755秒/验证入口125.960秒，源码SHA f26484e7043bd8e2e96bfeb05f7493d027c76012e5859eb3f61fdc6d9985edad。含独立QKV/RoPE/softmax/FFN/门控/重入全部输出和梯度、Options范围相对旧answer-only的反例、移动answer_start不改变新范围、真实2048/6144/16:8GQA BF16循环反向、原生token/标签保持、两实际Gloo进程2epochs及轮内/轮边界完整state/AdamW/游标/各rank RNG恢复一致。Bash/vc链使用明确夹具，CPU失败零提交及一次8卡提交验证通过。15份Python3.10语法/两Bash/README命令、59同步路径、73份既有源码LF摘要保护及修改前RM原1221866字节尾完整保留通过。沙箱拒读已有本地测试依赖后获准沙箱外离线执行；未安装联网、未加载生产权重/CUDA/NCCL、未提交远程作业，显存/吞吐/收敛待实际计算节点。

本地按新目录sync_files.txt审阅同步GitHub；远程RSLAM根git pull --ff-only后执行bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh。支持--check-args/--preflight-only；默认独立eureka_instruct_s2_l9_15attn2_l18_26x2_options_answer_bf16_2epochs_gbs32_8gpu3090_v1输出。README与audit_reports/eureka_hybrid_options_answer_validation.json随包，原路线/其他任务源码保持。

## 2026-12-10：两段delta路线第二段改为Options＋Answer循环，v2/schema12

用户要求在已隔离的samsone356m_s2_l10_18x2_l20_28x2_delta内修改：L20～28第二轮从第一个Options token开始，冻结的Prefix KV仅含SEP/audio50/SEP＋Question；循环目标为全部Options、原生answer cue、完整答案和单EOS。L10～18仍冻结固定52位音频KV、循环全部文本；L19及其余层单遍，两段各两轮，总50次block/attention/FFN和一次final norm。各段复用自身第一轮逐层post-RoPE KV，保留计算图、切片clone及独立新容器，禁止detach、跨段缓存或累积Suffix KV。

数据改为逐字复用原delta母本data.py的完整原生prompt offsets与规范化Question全文定位，不按问题内部a)/冒号猜边界、不分别分词片段。固定audio52＋Question左填充＋Options/cue/答案右填充；options_prefix_length=52+max_question_len。各轮切片原序列cumsum position_ids/RoPE，跳过pad、真实位置不随循环增长；原token顺序及完整答案＋恰好单EOS监督保持，Options/cue不参与loss。

其余配方保持：原模型冻结、projector全量训练；全部32层primary七投影LoRA16/32，两段各独立loop16/32，Base＋当前唯一bank、不叠primary。两套独立delta-reentry W=单位阵、Linear后RMSNorm、beta logits0/effective0.5、e0；可训练参数16,709,120。FP32、8×3090、micro2×GA4×8=GBS64、2epochs；projector cosine2e-5→2e-6，其他1e-6→5% warmup1e-4→cosine1e-5。输出/index改为samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v2，checkpoint schema12，明确拒绝旧答案区v1/schema11，首次从原Samsone发布checkpoint重新训练。wrapper文件名保持run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh。

完整离线CPU28/28通过、0skip；覆盖Question内a)/冒号负例与原token/标签保持、Options实际参与且audio/Question出口不变、batch与单样本一致、pad/因果/原RoPE、独立显式公式及全部梯度、真实960维15:5GQA/projector两段反向、50次轨迹、只读缓存和detach/stale负对照、参数库存、全学习率曲线与尾批、CLI/准入/staging清理。生产trainer两rank Gloo连续训练与两个位置恢复，模型及AdamW逐值相等(max_abs=0)，各rank RNG均相等。已有离线依赖获准沙箱外运行；未安装/联网、读取远程生产权重、执行CUDA/NCCL或提交GPU，不声明生产显存/吞吐/收敛已验证。

README/验收及交付报告同步更新，489份来源LF摘要保护、521路径sync清单保持。RM仅前插，之前1,221,866字节及SHA256 a760002ed48b8823434597d6a260de5e5fb8d77ed27ff329f6c77dde8e9ca1e5完整保留。用户本地：git add --pathspec-from-file=code/RSmol/samsone356m_s2_l10_18x2_l20_28x2_delta/sync_files.txt，git diff --cached --stat，git commit -m "Update Samsone356M second-stage recurrence to options and answer"，git push；远程cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM，git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh。未自动stage/commit/push或作业提交。

## 2026-12-10：交付schema10 Hybrid/MMAR 43逻辑block两次attention联合敲除，k5/k9四组单卡

用户批准计划后隔离新增code/RSmol/samsone356m_hybrid_mmar_attention_knockout/和run_samsone356m_hybrid_mmar_attention_knockout_3090.sh，复制现有Loop/MMAR数据/原生题面/journal/单卡提交/统计基础，复用hybrid_attn2_eval完整strict恢复和原训练no-cache forward。固定checkpoint为outputs/RSmol/samsone356m_s2_l18_28x2_hybrid_attn2_fp32_2epochs_gbs64_v1/formal_20261210_013403660379866/formal/checkpoints/model--step-8526.ckpt。仍Windows本地核心代码→用户GitHub中转→远程Linux权重/MMAR/音频/GPU；未自动stage/commit/push、安装联网、访问生产checkpoint或提交GPU。原训练/Loop56/Full/Eureka/评测保持，215份来源LF摘要保护。RM仅前插，修改前1212697字节完整保留并核SHA。

实际schema10结构为32物理层/43逻辑block/69attention/43FFN，不是另一路schema11的56attention，也不是旧Loop56三遍concat。逻辑1～17对应物理1～17；18～28对应core物理18～28第一轮；29～39对应core物理18～28第二轮；40～43对应物理29～32。26个双attention逻辑block为10、13～15、17～19、22～30、33～42。阶段内逐项准确清单在config.coordinates：front双10/13/14/15/17，core1双18/19/22～28，core2双29/30/33～39，tail双40～42。28→29为唯一delta重入，39→40为首轮音频和第二轮文本重组，17→18仅阶段边界；gate/reentry不额外占逻辑编号。

窗口选择完整block，内含main和inner两次时共同敲除；同物理层不同outer轮次可独立命中，不能按共享module把两轮一起屏蔽。k5中心±2、k9±4，仅整网两端裁剪，不在阶段/重入/重组边界截断。k5中心28选26～30五个双block共10attention；k9中心28选24～32共16attention。四组为k5/k9各audio_to_options、options_to_answer，分别独立manifest/output/作业。每组baseline1+43窗口=44条件，995题时43780次正式decoder前向，四组175120，首题诊断另计，不加整遍组合。

audio_to_options为有效Options标签/分隔符/正文queries→音频1～50keys，排除SEP；options_to_answer为原生 answer: 末尾已有空格读出query→上述Options keys。所有15Query heads softmax前目标边负无穷，其余允许边重新归一化，5组KV/原RoPE位置/残差/FFN不变，不置零embedding/V，不输入GT、不自回归生成。物理L25～31的inner只计算Answer段，audio_to_options因缺Options query在这些inner实际零边；main仍有效，options_to_answer两次都有效，不能扩展原Query范围制造额外敲除。逐条件mask_audit保存logical/physical/outer/repeat/bank/query_start/query_length/目标query及key数量/removed_edges_per_head，selected/effective调用数和zero_target分支；汇总zero_target只结构坐标，实际长度边数按题raw记录，避免将第一题当总体。

先原发布models/Samsone/samsone_356m_model_bf16.ckpt初始化，完整strict恢复schema10/route/step8526/cursor[2,0]/2epochs/实际geometry及FP32 recipe/合同checksum，初始化SHA、全state键/shape/dtype/finite、冻结原值/checksum、embedding-head tie及逐值一致。恢复全部projector/primary/outer_g2/inner_g1/g2 LoRA、26gate、学习后W/RMSNorm/beta/e，不重置或覆盖gate；只模型恢复，不恢复optimizer/scheduler/RNG、不扫描S2训练库。共享只读Parameter视图调用真实训练RecurrentDecoder，FP32/eval/inference_mode/batch1/seed1234/noAMP/TF32off/SDPA/Transformers4.54.1，43FFN/69attention/一次reentry/一次final norm，异常hooks与banks均清理还原，不复制整套GPU模型。

原训练forward仍收2D有效mask；每次实际self_attn前hook以完整69序列及active bank核对physical/outer/repeat/logical，再从同形全局4D additive causal base/KO按实际start0/52/answer边界切Query行。每轮正确使用原全局position_ids/cache_position/RoPE。内部Prefix KV按原训练首次main音频或当前同层同轮main上下文来源，g2晚inner是g1音频+g2当前Question/Options/冒号KV；每条件独立重算新容器，不复用baseline/cache，不跨forward持有KV。

数据MMAR1000核原artifact/类别/scorer，沿用此前Full995同ID/原序/类别/5排除项，Signal43/Perception404/Semantic411/Cultural137，不按baseline表现筛选、不补样。原题/原序空槽保留，只有原生小写ASCII规范化和精确 answer: ，没有额外字母回复指令/EOT/chat。完整原BPE offsets定位Options，真实末尾空格token读出，answer_prefix_length=readout。原SoundFile FP32各声道16k→mono→首30s/右补480000→Whisper50/两SEP，每题编码一次，44条件共用输入prefix；不做全库音频hash/预解码。原训练forward批宽1000不截断，本地真实995最大245。

主指标accuracy_KO−accuracy_baseline百分点，次指标正确裸字母概率KO−baseline；候选有效原槽内softmax，空槽不计，非完整选项文本likelihood或官方自由生成分数。保存correct↔wrong、全34111词表gold概率/label mass、各候选logits/probabilities、gold_margin/NLL/top_two_gap/熵，分类及baseline正确/错误描述分组。10000次seed1234逐题paired点态95%CI，两指标均有CI，重复canonical路径另cluster版本不按内容hash聚类。原生训练2D/no-hooks、重复/无观察、reverse-null、逻辑43单末层audio_to_options、恢复对照保留finite/误差/全词表与标签top1及相等性，不设allclose/top1硬门槛；任意诊断top1不同标scientific_status REVIEW_REQUIRED但继续采集。正式NaNInf/shape/轨迹/参数/身份/覆盖错误仍失败。

四组各pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8；CPU完整环境/全输入span/strict模型准入后释放，再一次vc，计算节点复核后worker在Torch导入前绑定唯一卡，不用torchrun/DDP。每条件checksum/fsync raw和progress，13条后中断补第14条，partial先备份，错分支/错轮次/零边伪造/完整坏行拒绝，输出锁及代码/模型/数据/协议身份绑定。四组默认outputs/RSmol/samsone356m_hybrid_mmar_attention_knockout_fp32_k{5或9}_step8526_grouped_v1/hybrid_attn2/mmar/{path}；输入data/同namespace/mmar/path/manifest.json，log独立。自定义共用--output-root自动分k5/k9子目录，显式--output-dir直接使用，四组不互撞。--check-args纯预览、--preflight-only只CPU。

最终完整离线CPU16/16通过、0skip，主体149.124秒、验证入口155.453秒，同一运行源码SHA962709a43b601740b17fe0376d4d9c836388ee23b3c8043314c50c231ed7a983稳定。真实小native32/完整BPE34111/学习后四bank和delta/gates，独立QKV/RoPE/显式softmax/FFN/回环公式与eager/SDPA全部四组合一致，实际69/43/1及Suffix mask/两次联合命中和outer独立、晚inner零边/Answer双命中、音频KV及当前g2 context来源/跨条件缓存不污染、异常bank/hooks恢复与数值diagnostic政策通过。实际schema10序列化strict恢复全部state、错误schema/route/step/inner bank拒绝；生产meta库存及真实960维15:5GQA/投影bank/回环通过。真实WAV公开prefix/音频一次/首答案空格/改GT不改输出、真实995题四protocol分词和清单冻结/同题池及错误边界拒绝通过。

四组各两个真实小模型输入的88正式条件，共352条件，均13条中断/partial备份后复用13、补75，完成后零新前向，收集/CSV和各PNG/SVG均通过；fresh独立CPU进程GPU接口夹具验证k5/audio及k9/answer的启动前绑定、13条中断/续跑/完成零调用、完整raw收集。完整995音频/official artifact部分为明确夹具，GPU UUID/环境/vc不代表真实GPU。资源四命令往返、无Torch预览/CPU分析导入、CPU失败零vc、真实Bash mellow激活通过。未加载生产权重/CUDA/3090，不声明显存吞吐、曲线或准确率已验收。

开发期首轮完整16中13通过：Windows根相对/hpc checkpoint转absolute后被严格路径检查误拒，已加入同绝对目标等价判断，远程固定路径不放宽；共用自定义输出根时k5/k9目录原先重合，已加k子目录；定向三项再通过后最终全套通过，失败历史保留。初次核心三项已通过独立公式/分支mask/恢复；一次源复制删除旧compare尾部时语法残留在语法检查阶段修复，未进入运行。沙箱拒读已有依赖后获准沙箱外离线验证，无安装联网。README/sync_files和audit_reports/samsone356m_hybrid_knockout_validation.json及delivery.json交付；RM原文保留。用户本地按sync清单审阅提交，经GitHub同步后远程RSLAM根运行run_samsone356m_hybrid_mmar_attention_knockout_3090.sh mmar分别--window-width 5/9和--path audio_to_options/options_to_answer四条，每条独立单卡。完成需experiment_report PASS/rows995/conditions44、worker rows43780及科学诊断可解释。四图分别三面板准确率差/概率差/43×43覆盖图，双attention橙色及边缘刻度、四阶段/重入重组/跨界明确；逐窗口CSV与逐逻辑映射、paired数字齐全，可同参数run.sh analyze mmar在CPU重算不重跑GPU。

## 2026-12-10：隔离交付Samsone356M L10～18及L20～28各两轮独立delta训练

按用户确认计划，从code/RSmol/samsone356m_s2_l18_28x3_delta_reentry_sigmoid0复制隔离新增samsone356m_s2_l10_18x2_l20_28x2_delta/与run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh，复用hybrid_attn2的原生冒号后提示空格切分/三段拼接。489份两来源及依赖LF摘要保护；原Suffix/单遍/层内/完整序列/融合及旧评测/vendor保持。本地Windows核心代码→用户GitHub→远程Linux权重/S2/音频/GPU边界保持，未自动stage/commit/push、安装依赖、联网、读取远程生产资产或提交作业。RM只前插，以下原1205244字节完整保留并核验SHA。

1-indexed含端点：L1～9完整单遍；L10～18首轮完整/第二轮所有文本，固定本段首轮逐层SEP/audio50/SEP共52位KV；拼回首轮音频出口和第二轮文本出口；L19完整单遍；L20～28首轮完整/第二轮答案预测位+答案/EOS，固定本段首轮音频/Question/Options/answer cue截至冒号KV；拼回首轮Prefix出口和第二轮答案区出口；L29～32完整单遍/一次final norm。对应0-indexed两段[9,18)、[19,28)，每段首遍+一次重复，50 block/Attention/FFN。第二段首遍入口必须是第一段重组经L19的完整输出，不跨段借KV或潜状态。

每段各一套独立W960×960无bias单位阵初始化、RMSNorm gamma1 eps1e-5、beta logit[1,1,960]全0/effective.5、e[1,1,960]全0。Uj1=本段入口目标区，Yj1=本段首轮目标出口，Uj2=Uj1+sigmoid(beta_j)*RMSNorm_j(Linear_j(Yj1-Uj1))+e_j；残差加到U、RMS在投影后，第二轮完整九层只处理目标区；无第三轮或出口门控。各段首轮逐物理层post-RoPE Prefix KV clone保留图和独立存储，第二轮独立一次update容器只拼本段本层Prefix+本次Suffix，KV总宽仍L、无首轮Suffix混入、无原地append污染、训练不detach/no_grad、不跨batch持有缓存。模型对象仅存标量/整数诊断。

原models/Samsone/samsone_356m_model_bf16.ckpt完整strict加载转FP32，32物理层/960/MLP2560/15:5GQA/原RoPE/34111裁剪词表/绑定embedding-head保持。全32层七投影primary r16/alpha32/drop0；L10～18七投影stage1_loop与L20～28七投影stage2_loop均独立r16/alpha32/drop.05。Base+当前单bank exclusive，A Kaiming/B0，原矩阵/norm/final norm/Whisper/pooler/SEP/embedding-head全部冻结，projector全量含LayerNorm/drop.5及两回环和LoRA训练。可训练16709120=primary8683520+stage1 2442240+stage2 2442240+两回环1848960+projector1292160。primary按母本W/旧两loop A临时抽样顺序保持，stage2 W和新增loop banks用fork CPU RNG构造；primary和安装后全局CPU RNG逐值匹配母本，包括实际r16小几何。临时张量不注册，不称旧r8 loop或训练全过程dropout mask匹配。

数据复用hybrid完整原生prompt offset切分最后追加 answer冒号空格，验证冒号不跨token、末尾恰一原生空格token、拼回IDs一致。答案区从首个实际答案token前驱位置即原生提示空格开始，空格参与循环仍label=-100。batch为固定audio52+截至冒号context左pad+空格/完整答案/EOS右pad；两切点统一。原封存s2_samsone_paths_filtered_v2 StrongAC直接答案+AVQA/原schema/问题答案一致性/选项序/原规范化与完整BPE保持。cumsum有效mask排除pad获得真实位置，各段各轮切首遍相同原全局RoPE，物理cache_position按物理切点、不按轮偏移。标准因果/pad key屏蔽、pad query仅自身dummy，各block/回环/final norm后pad清零；真实500/批宽1000双保护、禁止截断。完整答案文本如a) option加恰好单EOS0、其余labels=-100、EOS/PAD同0按mask区分、完整34111前驱CE保持。

8×pdgpu-3090/64CPU/256G/1node、micro2×GA4×8=GBS64、2epochs/seed1234、原镜像/mellow_c8204d8/Transformers4.54.1、全FP32/noAMP/TF32/GradScaler/activation checkpoint保持。projector无warmup2e-5→cosine2e-6，其他全部可训练1e-6→ceil5% warmup1e-4→cosine1e-5，四组完整曲线逐update与母本相同。AdamW(.9,.999)/eps1e-8、矩阵WD.01/norm-bias-beta-e WD0、归约后clip1，精确两轮无补样无丢尾/空rank零贡献、半轮保存keep4保持。原SoundFile各声道16k→mono→首30s或补480000→Whisper50，音频和projector每样本一次；CPU只seal/stat/tokens，无全库音频解码/hash。shared-first后台原字节去重tmpfs staging/全量+32GiB/更新边界切换/producer回收后owner清理保持，独立samsone_s2_dual_delta_356m_前缀。

独立route/output/index=samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v1，log独立。schema11完整原模型/projector/primary及两段LoRA/两套回环、具名AdamW/moments、分组LR/游标/每rank RNG及代码数据初始化环境合同，绑定两段轨迹/两Prefix范围/答案预测位/独立参数。拒绝旧schema6/8/9/10和其他route；首次从原发布权重重新训练，不拿旧checkpoint改装续训，恢复仅同路线同合同原outer root最新完整未完成checkpoint，metrics先备份再回退。dual_stage_diagnostics_rank0_last_micro分别记录两段目标有效tokens/U/Y/delta/投影/归一化/门控更新RMS、beta及W偏离单位阵，50次调用及各9层缓存，是rank0末micro非全局均值。

完整离线CPU28/28通过、0skip，约241.9秒；定向首4项独立公式/全部梯度、meta参数库存、primary/RNG及两段恒等初始化/出口也全部通过。eager/SDPA独立有效矩阵七投影/RMS/QKV/RoPE/因果softmax/两段delta与出口拼接前向及全部可训练梯度，FP64两独立回环、真实960维15:5GQA/MLP2560/两层代表两段与projector/两回环反向、50完整block/Attention/FFN/一次norm/原位置/L19桥接、只读各段自身KV/直接梯度/新容器/长度通过；跨段stale KV输出反例和每段detach梯度反例通过。首字母预测位参与且Prefix不变、batch-vs-single/pad扰动无效/无未来gold泄漏、完整原tokens/labels/EOS/音频一次/长度拒绝、错schema-bank-gate-frozen-LR-moments拒绝、LR全曲线/精确尾批、CPU准入/Bash参数预览/单次vc/CPU失败零提交/owner清理通过。

两个实际Gloo CPU进程跑生产trainer两轮含空rank尾批，轮内/轮边界恢复的最终完整模型与AdamW相对连续训练逐tensor相同max_abs0，scheduler/游标及各rank Python/NumPy/Torch RNG一致。真实小native32/Whisper4、完整原BPE及真实WAV前端，合成mel/S2、生产初始化准入和GPU/vc/conda为明确夹具。沙箱拒读已有SoundFile后获准离线沙箱外检查，无联网安装。未加载远程生产checkpoint/运行CUDA/NCCL/3090，不声明真实显存吞吐收敛/评分通过。

README/sync_files和audit_reports/samsone356m_dual_delta_validation.json、delivery.json随包。17份Python3.10语法、两Bash及README四块命令、521同步路径存在未忽略、489来源LF保护与11份基础复用文件保持；trainer除诊断key/docstring外AST保持、runtime/staging除route/prefix外一致。用户本地按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh，先CPU完整准入再一次8卡vc，支持--check-args/--preflight-only；首次不传resume，最终须training_report PASS/TRAINING_PASS。后续生成评测需schema11和双段递归缓存专用适配，旧评测器不能直接使用。

## 2026-12-10：交付Eureka L9～15层内Options attention2＋L18～26答案区两遍delta训练

用户先要求只读计划，参考Samsone delta_reentry_sigmoid0与layer_attn2_suffix_kv_gate_m2、Eureka单遍LoRA训练；明确确认答案区包含最后一个原生assistant前缀token，用于首个答案预测，该token仍不计算loss。确认计划后授权复制已有Eureka实现隔离细改。本次新增code/RSmol/eureka_s2_l9_15attn2_l18_26x2_answer/及run_eureka_s2_l9_15attn2_l18_26x2_answer_8gpu_3090.sh。142份母本及依赖LF来源保护；原Eureka单遍/LoopQwen/推理/eval/tracing/angular、Samsone路线及共享vendor不修改。仍本地Windows核心代码→用户GitHub→远程Linux权重/数据/音频/GPU；本代理未自动stage/commit/push、安装联网、访问远程生产资产或提交任务。其他任务同期RM前插保持，本次写入前全部字节完整保留核验。

层号1-based含端点：L1～8正常；L9～15各先完整MAIN attention，再仅选项起点后Suffix做一次inner attention，随后完整序列一次FFN；L16～17正常；L18～26先完整序列首遍，再delta重入后仅答案读出位+答案/EOS做完整九层第二遍；拼回首遍L26非答案Prefix出口和第二遍答案出口；L27～28完整序列，最后一次final norm/head。28物理层、37block/FFN、44attention、一次norm。两次均首遍+一次重复，无第三遍、层内FFN重复或两区域重叠。

层内公式Z=X+Attn_primary(input_norm(X))；Z2_R=Z_R+sigmoid(alpha_layer)*Attn_inner(input_norm(Z_R),本层首次MAIN Prefix KV)；拼回后一次原post_norm/FFN残差。R从首选项token开始，包括选项、原生模板衔接/空think前缀、读出位和完整答案/EOS。七个独立[1,1,2048]inner门控logit-2/effective约0.1192029，乘o_proj后裸attention分支再加一次残差。音频/Question只跳过第二attention，主attention及FFN仍执行。

大圈A为最后一个原生assistant前缀token+完整答案/EOS。U1=L17出口A，Y1=首遍L26出口A，Delta=Y1-U1，U2=U1+sigmoid(beta)*RMSNorm(W*Delta)+e。W2048×2048无bias单位阵初始化，新增RMSNorm gamma1/eps1e-5；一份逐通道beta logit0/effective0.5、一份e0，shape[1,1,2048]。第二遍本物理层仅新算A的Q/K/V和FFN，其他KV来自该层首次MAIN的非A Prefix，不能借首遍A KV或其他层。固定KV只读复用、不detach、不no_grad；CaptureSlot一次update、PrefixKV绑定物理层/边界、clone保留图且隔离存储。每次拼Prefix+本次Suffix后总宽原L，不原地append，不在模型或checkpoint持有KV图，不跨样本保留。原QK norm后post-RoPE KV，所有嵌套路径沿原全局position/RoPE，矩形因果mask按全局query起点构造，未来答案不可见。

models/Eureka发布的cslys1999/Eureka-Audio-Instruct完整strict加载，28层Qwen3/hidden2048/MLP6144/16:8GQA/head_dim128/原QK norm/RoPE/151936词表/绑定embedding-head保持。Whisper、整个音频MoE路由/8expert/末端投影、原decoder矩阵/norm/final norm/embedding-head全部冻结且原模块eval。只有冻结音频前端no_grad，所有decoder/Prefix/reentry路径可反向。全28层primary七投影q/k/v/o/gate/up/down r16-alpha32-drop0；L9～15独立inner仅q/k/v/o r16-alpha32-drop.05；L18～26独立outer_g2七投影r16-alpha32-drop.05。各路径exclusive Base+唯一bank，不叠加primary。A Kaiming/B0，先原顺序建全部primary，新增bank/W/norm/gates/e在fork CPU RNG中初始化，primary值/原state和安装后CPU RNG与单遍逐值一致。新增可训练28856320=primary17432576+outer5603328+inner1605632+W/norm/beta/e4200448+inner gates14336，原可训练0。非零门控与重复计算使启用循环的初始化不等于单遍；关闭extra_paths按同一显式mask对原HF primary单遍逐值一致。

数据仍封存data/Mizar/s2_samsone_paths_filtered_v2原S2 StrongAC直接答案+AVQA，保留样本、input/answer/choices和sample_key原录音映射。Eureka原生音频先于user文本、原tokenizer/template/enable_thinking=False、原推理generation prefix后续接完整答案和一次EOS151645。音频/user/所有模板/空think/最后读出token全部label=-100；实际答案/EOS受监督，不加eval-only句。Options边界按独立question词段和完整原生after_audio offset mapping定位，不搜索题中任意a)，允许前导BPE空白但不吞Question内容，拼回ID与原native完整encode完全一致；答案界=first supervised−1，不由GT正文搜索。SoundFile FP32→原生mono/16k→pad1280→NumPy mel128→chunk3000全录音，不套Samsone清洗/30秒/audio50/500token。每条独立NativeInputs防线程audio_info串行污染，micro1无padding，超原32768context带样本/path失败。head仅对受监督前驱位置分64位置块，仍完整151936词表FP32 CE。

与Eureka单遍基线同8×pdgpu-3090/64CPU/256G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1与Eureka/Transformers4.57.6。BF16原模型及低秩投影前向，新增master/梯度/AdamW moments FP32，norm/门控/重入残差/CE FP32累积后回BF16；Whisper/Qwen3均SDPA，无GradScaler/TF32/外部KV/activation checkpoint。2epochs/seed1234、micro1×GA4×8=GBS32，first1e-6→ceil5% warmup1e-4→cosine最后1e-5，全曲线按相同geometry与原LoRA组精确对照。矩阵WD.01、norm/beta/e/inner gates WD0，两组同LR；AdamW(.9,.999)/eps1e-8、归约后clip1。每轮精确shuffle、不补齐重复/不丢尾；micro token mean→实际GA mean→活跃rank mean。N取seal，历史272824时每轮8526/总17052/warmup853/尾24各rank GA3/半轮4263-8526-12789-17052保存keep4。

独立namespace eureka_instruct_s2_l9_15attn2_l18_26x2_answer_bf16_2epochs_gbs32_8gpu3090_v1/formal_<timestamp>/formal，schema3完整模型/三个bank/W/norm/gates/e、具名AdamW/moments/scheduler/游标/各rank RNG及代码数据模型环境合同。RECIPE在内存即JSON往返表示，嵌套轨迹tuple不再引发配置落盘后的list类型误判。拒绝旧单遍schema2、旧循环schema1、错bank/gate/shape/LR/moments/冻结值/tie，恢复仅原outer root最新完整未完成checkpoint。flock独占，metrics先备份再回退，逐轮覆盖、冻结state保持及最终完整checkpoint重读一致才TRAINING_PASS。默认shared读音频；可stage后台去重原字节复制，tmpfs需原始文件总量+64GiB余量，完整后更新边界切换、owner-token独立前缀清理。CPU仅seal/stat/token和完整模型准入，不全库音频解码；GPU复核及每来源真实输入/轨迹探针。metrics记录实际LR/梯度/耗时/峰值显存/inner和beta/RMS诊断。

最终完整19/19离线CPU通过、0skip，测试113秒/含交付检查约120秒；audit_reports/eureka_hybrid_answer_validation.json，源码身份4d31d3dccece17722506d5f22bee525a8a7492044a360458dcf2920feb493880。真实小Qwen3-28/Whisper2/MoE、完整原tokenizer/template和WAV；生产meta库存、基线primary/原state/RNG、原生token/Options和readout边界、label mask、BF16全新增梯度/冻结值/首步B与后续A、FP64重入独立输出及梯度通过。独立有效矩阵QKV/原QK norm/RoPE/causal softmax/FFN/inner门控/大圈reentry输出和所有新增梯度对照通过；44attention/37FFN/单norm、Prefix本层来源/只读长度/直接KV梯度、detach反例、因果/首答案读出位影响、重复forward相同、错层/边界/append拒绝、异常bank恢复通过。真实2048/6144/16:8GQA的inner/outer/重入BF16反向与原梯度None通过。

两实际CPU Gloo进程运行生产trainer两轮含空rank尾批，轮内和轮边界恢复相对连续训练最终全部模型/AdamW逐tensor相同max_abs0，optimizer组/scheduler/cursor及各rank Python/NumPy/Torch RNG一致。checkpoint真实序列化及旧route/schema、缺outer bank、错gate、坏原MoE或LR/moments拒绝；CPU stat-only、staging原字节owner、真实Bash CPU失败零提交/一次8×3090资源/torchrun8/含空格路径通过。15份Python3.10语法、两Bash入口/README命令、59同步路径存在未忽略、142原来源LF和原RM尾部保持通过。沙箱拒读既有依赖后获准沙箱外离线验证，无安装联网；开发定向测试及最终完整回归均通过。CPU音频ABI适配仅测试；模型/S2和生产资产准入是明确小夹具，vc/conda/torchrun显式拦截。未加载远程生产权重或运行CUDA/NCCL/3090，不报告真实显存/吞吐/收敛或分数。

用户本地按code/RSmol/eureka_s2_l9_15attn2_l18_26x2_answer/sync_files.txt审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_eureka_s2_l9_15attn2_l18_26x2_answer_8gpu_3090.sh，先CPU准入再一次vc。支持--check-args/--preflight-only；恢复--resume-checkpoint原outer_root/formal/checkpoints/model--step-STEP.ckpt自动定位原root。当前交付训练；后续生成评测需schema3和两种Prefix范围专用加载/cache，旧原生或单遍evaluator不能直接替代。方法相对单遍同时增加计算和参数，结果比较为完整方法收益，不单独归因于循环深度。

## 2026-12-10：交付 ADQA 三遍 Loop 状态替换到 Full32，108条件、四卡3090

用户批准先用第一遍潜状态替换作为兼容性基线，再比较第二、三遍；只对全部 Full 首字母正确的990题合并分析，不拆 Full-only / both-correct 两组；选择一个4×3090作业。隔离新增 code/RSmol/samsone356m_adqa_state_transfer/ 及 run_samsone356m_adqa_state_transfer_4gpu_3090.sh。继续 Windows本地核心代码→用户GitHub中转→远程Linux权重/ADQA音频/GPU。原训练/评测/敲除/Gate实现不改；本次没有stage/commit/push、安装依赖、联网、读取生产权重或实际提交作业。478份既有代码/资产/测试来源原字节保护；本RM仅前插，写入前最新历史全部字节保持。

固定受体为 samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114 的 step12789；供体为 samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395 的 step12789，均使用 formal/checkpoints/model--step-12789.ckpt。调用既有 schema1/schema2 strict 完整恢复，从原发布356M初始化；LM/projector/学得gate、冻结原值、完整state/checksum和embedding/head绑定均保持。不恢复优化器/RNG或扫描训练库。FP32/eval/inference_mode/seed1234/无AMP/TF32；无生成、teacher forcing、KV cache；只最后提示位置的真实final norm/head读出。

固定物理k14～25、供体t1/2/3、audio/options/readout三个区域，12×3×3=108条件，pass1的36个先执行，随后pass2和pass3各36个。Loop逻辑对应k、k+12、k+24；捕获完整attention+MLP残差后的post-block状态，k25明确为gate前C1/C2/C3，不是融合后的H1/H2/H3。供体是干净56层Loop，gate自然运行。Full各层保存干净全序列状态，每条件独立clone，只覆盖目标行，其他行逐值保留Full；运行Full k+1～32全序列剩余层、final RMSNorm与真实lm_head。保留原全局位置/RoPE/因果性，不只跑目标行，不累积替换，不归一化/尺度匹配/插值/训练对齐。两个训练projector不同，故每题各自公开前端编码一次，不能跨模型复用音频prefix；状态仅逐题临时保存，不全库落隐藏张量。

audio为1～50、不含0/51两个SEP；options为非空原槽标签/分隔/正文的完整BPE位置，保留空槽原编号但不进入候选/替换；readout为精确原生' answer: '末token，负责预测下一个选项字母，不先喂答案。仅原问题/原序选项/原生小写ASCII规范化+answer cue，无额外letter指令或版本。GT只评分；重复正确文本使用gold slot集合，预测任一正确槽算对、正确概率相加，稳定集合NLL；不改成完整选项文本likelihood或自由生成评分。

完整ADQA3000重算两个干净基线，冻结Full首字母正确的全部题为唯一cohort，预计990题；990是诊断核对值，实际题数不同时不硬凑或按替换结果重新筛题。990时106920个替换续跑，另有6000个干净基线前向及每卡数值对照。主比较同题/同层/同区域pass2-minus-pass1、pass3-minus-pass1；同时给相对未替换Full损伤、保留/破坏题数、gold概率/margin/NLL/选项熵/label mass、替换norm/cosine/幅度、采纳干净Loop错误标签诊断。10000次seed1234共同逐题bootstrap，点态95%CI，不冒称108条件同时区间。Full筛选cohort基线准确率必然100%，不可作为全ADQA准确率；跨模型损伤含表示兼容性，不能单独证明Loop信息差。Full-self每层续跑、Full/Loop原生完整前向数值对照只记录误差和top1，无新增人为阈值；top1不一致标REVIEW_REQUIRED，正式shape/finite/身份/权重/覆盖错误终止。

一个pdgpu-3090 /4GPU/32CPU/128G/1node作业，原镜像/mellow_c8204d8环境。CPU功能环境/全部题面与区域/两个模型依次strict准入并释放后才vc；节点复核后torchrun4独立worker按row_index%4分题，无训练DDP，每题全部108条件在同卡完成。Torch导入前绑定调度器卡，4个GPU UUID须不同。每题baseline+冻结selection，入选后108条件，逐条raw/progress fsync/checksum；partial先备份，完整坏行/错身份拒绝，raw后progress中断自动修复。中断题重算锚点/核冻结基线后只补缺失条件；完整题不再音频编码/前向。模型/数据/源码身份完整复核，JSON往返统一整数配置键，避免此前text_config误拒绝。音频只相对完整路径、存在/非空/边界校验，实际推理时解码；不做内容hash或全库预解码。

最终离线CPU12/12通过、0skip，主体534.93秒/验证入口543.15秒；源码和测试源码稳定，478份既有来源未改。实际小模型Full32/Loop56/完整BPE34111头/WAV各自projector，全部108条件与独立原生Full完整前向postblock hook替换逐项吻合；三遍36个干净锚点/56次调用/gate前k25、未替换行恒等/不累积/GT盲性/异常恢复，实际schema1/2序列化strict恢复通过。生产run_samples真实小模型在baseline+13patch中断后补95，完成零新增编码/前向；4个fresh worker完整合成3000题/990入选/106920patch、不漏不重/partial修复/完整续跑零新增、CPU配对统计及8个PNG/SVG、单四卡vc参数/失败零提交/纯预览及实际Bash链通过。大cohort模型输出/GPU/vc是明确夹具，首13条真实fsync后其余大日志用显式快速append测试夹具，生产仍逐条fsync。开发初轮schema2测试夹具重复install gate而失败，修正夹具后完整通过，历史留在validation.runs。

真实本地ADQA3000 metadata/所有音频路径存在非空/全部原生分词和三类区域通过，metadata SHA ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3，宽67～311，保留4个多gold题。逐条核此前Full/Loop questions.jsonl原始checksum、ID/顺序、原生normalized prompt/token IDs，并按新非空字母候选重算旧logits：仍Full990、Loop976，Full入选ID集合完整不变。此核验只读本地旧输出，不作为新远程任务依赖；没有生产权重/CUDA实跑或音频解码/内容hash，不声明3090显存/吞吐和真实替换曲线已验证。两类图在明确合成夹具上完成视觉检查，排版/层映射/单位/CI可读。

README/sync_files.txt及audit_reports/samsone356m_adqa_state_transfer_{protected,validation,real_inputs,plot_fixture,delivery}.json交付。远程仓库根git pull --ff-only后 bash code/RSmol/run_samsone356m_adqa_state_transfer_4gpu_3090.sh adqa；--check-args纯预览，--preflight-only仅CPU。默认outputs/RSmol/samsone356m_adqa_loop_state_transfer_fp32_step12789_v1/adqa，完成自动analysis_b10000_seed1234；也可bash code/RSmol/samsone356m_adqa_state_transfer/run.sh analyze adqa独立CPU重画。experiment_report需PASS/rows3000/conditions108/selectedN/patches108N，另查scientific_status和各rank controls。最终源码8f580b24ef9831e5ca7a7c3398ed851c965d5fa8519d321991ad44805a759d91。

## 2026-12-10：交付原始Eureka Instruct在MMAR的两路径注意力敲除，单卡3090

用户批准前述原始发布模型实验计划，并将资源指定为1×3090/8CPU/32G后，隔离新增code/RSmol/eureka_mmar_attention_knockout/和run_eureka_mmar_attention_knockout_3090.sh。从Samsone原full_s2敲除复制概率/统计/清单存储基础，从既有单卡敲除复制worker/coordinator/submit基础，适配Eureka原生加载/输入和28层Qwen3。仍Windows本地核心代码→用户GitHub中转→远程Linux models/Eureka、MMAR与音频/GPU执行；未自动stage/commit/push、联网安装、读取生产权重或提交作业。原Eureka训练/推理/eval/tracing/angular和Samsone路线不修改，parent_sources.json保护来源LF摘要。RM仅前插，写入前完整历史字节保留。

使用/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka原始cslys1999/Eureka-Audio-Instruct，不使用S2训练checkpoint/LoRA或循环。完整原生资产与active-path权重strict加载、shard/header/content身份、embedding/head绑定保持；28层Qwen3/hidden2048/MLP6144/16:8GQA/head_dim128/原QK norm/RoPE/151936词表，BF16/原SDPA/eval/inference_mode/TF32off/seed1234，全部冻结。正式无cache/自回归生成/teacher forcing/训练；head只计算最后读出位置的完整词表，避免全序列词表logits。

原SoundFile FP32→原生mono/16k→pad1280→NumPy mel128→chunk3000完整录音→Whisper/MoE；每题audio encoder与MoE各一次，全部57条件复用原生multimodal embeddings。独立Inputs子类仅替换无hash前端，数值与共享原生前端逐值一致，不计算源音频/waveform/mel内容SHA，不全库预读/解码，音频只实际推理时解码。token_type_ids==3定位全部变长音频Key，audio_start/end不在敲除范围，不套Samsone30秒/audio50。

MMAR仍从完整1000原题metadata和原official scorer artifact核验，沿用GT唯一合法选项过滤，保留原序/原ID/空槽及至少两个非空选项，不按模型表现筛题。本地真实metadata SHA7240ecca11b252c782ef44d4d19f711dd9b8424656a2bc3f92c548e318d25cee；保留995/排除5，与此前Full敲除cohort ID/顺序一致，组别Signal43/Perception404/Semantic411/Cultural137。完整排除原记录/原因保存，远程重新准入。原大小写问题+原序小写a)/b)标签和选项后加Reply only with the correct option letter.，用Eureka原生audio-first chat/enable_thinking=False；不使用eval的letter+exact text长指令、Samsone小写/ASCII/answer提示。完整after-audio BPE offsets定位有效选项标签/分隔符/正文，空槽不进候选或选项敲除范围，候选均单普通token且完整前缀拼接不变。

两路径：audio_to_options屏蔽Options queries对全部真实Audio keys；options_to_answer屏蔽最后原生生成前缀query对全部Options keys。答案读出为原生空think块后双换行token，负责预测首个答案字母，不是假定已有生成答案或Samsone空格。所有16 Query heads softmax前指定边负无穷，其余允许连接重新归一化，原8组KV/QK norm/RoPE/残差/FFN不改。正式baseline与KO均同形BF16显式4D additive causal mask/SDPA，每层临时hook正确选择base/blocked，成功与异常均清理；原位置和标准因果保持，不置零embeddings/V、不改参数或累积干预。

固定k9中心L1～28两端裁剪：L1为1～5、L14为10～18、L28为24～28。每题1baseline+两路径各28=57条件，995时56715次正式decoder前向，首题诊断另计；单进程顺序完成，不用torchrun/DDP。原生2D参考、重复/无观察、反向因果null、末层L28 audio_to_options及恢复数值对照保存误差/top1/逐值相等性，继承diagnostic_only_no_thresholds，不因数值不等中止；mask/shape/正式NaNInf/原参数或tie变化/意外cache仍失败，controls PASS不表示所有数值逐值相等。

主指标100×mean(pKO(gold)-pbaseline(gold))，在有效裸字母候选内重归一化，空槽不计；负为削弱正确标签支持。辅助保存候选logits/概率、全151936词表正确标签概率/label mass、受限标签accuracy/margin/correct↔wrong及分类均值。10000次seed1234按题paired点态95%CI，重复canonical音频路径额外path-cluster统计；不按内容哈希聚类。analysis_b10000_seed1234输出两张独立mmar_audio_to_options_k9及mmar_options_to_answer_k9 PNG/SVG、分类PNG/SVG、56窗口CSV/summary/paired_probabilities.jsonl/paired_deltas.npz/row_map；明确为首标签受限读出，非官方自由生成MMAR分数，保留间接信息通路。

独立namespace eureka_instruct_mmar_attention_knockout_bf16_k9_1gpu3090_v1，输出outputs/RSmol/同namespace/original/mmar，manifest为data/同namespace/mmar/manifest.json，log为code/RSmol/log/eureka_mmar_attention_knockout。原镜像、已有Eureka环境/Transformers4.57.6；CPU环境/全题token span/完整原模型准入后释放模型，再一次vc提交pdgpu-3090/1GPU/8CPU/32G/1node，计算节点CPU复核/独立单GPU worker再核权重、版本和绑定。每条件raw/progress fsync/checksum，13条件中断后补第14个起，partial先备份，完整坏行/错身份拒绝；输出锁/源码与模型及输入身份/JSON往返避免整数config键误拒绝。完成raw marker须完整57*M覆盖；重复同命令先准入但跳过完成worker，CPU analyze不读权重/音频或导入Torch。最终experiment_report PASS/rowsM/conditions57，worker_report PASS/rows57*M；缺Matplotlib保留数值并退出2，不安装。

最终完整离线CPU15/15通过、0skip，主体32.456秒/验证入口41.441秒。真实小Qwen3-28/Whisper2/MoE、完整原tokenizer/template、真实WAV及31秒双mel分块；独立FP32 QK norm/RoPE/softmax/FFN公式、BF16实际掩码28层轨迹/原位置/单norm、音频一次/完整词表读出/GT不入输入、因果与反向null/末层null/异常清理/状态不变、数值不等仅诊断通过。全部真实995原题span/合法候选/同cohort、输入清单复用及变化拒绝、概率及负号/paired统计通过。生产run_samples在两个真实小模型输入共114条件执行，13条件中断/partial备份后复用13、补101，完成零重算、结果收集和6张PNG/SVG通过；GPU UUID/环境/vc为明确夹具。单卡资源/CPU失败零提交/一次vc、无模型库纯预览和Bash Eureka环境通过。未运行生产checkpoint/CUDA/3090，不声明真实显存吞吐或曲线已验证。

开发期完整首轮13项通过，测试重复返回同一个raw对象暴露清单编码原地改写风险，已改为deepcopy后编码；本地测试环境无Matplotlib，使用已有.codex_audio_cutoff_deps完成真实绘图复验，不安装。失败历史留在validation.previous_runs，不放宽mask/输入/统计验证。沙箱拒读已有音频依赖后获准沙箱外离线验证。README/sync_files.txt和audit_reports/eureka_mmar_attention_knockout_validation.json及delivery.json交付；用户本地按sync清单审阅git add/commit/push，远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM根git pull --ff-only后bash code/RSmol/run_eureka_mmar_attention_knockout_3090.sh mmar。--check-args纯预览，--preflight-only只CPU，CPU重画bash code/RSmol/eureka_mmar_attention_knockout/run.sh analyze mmar。

## 2026-12-10：Loop/MMAR移除字母指令，仅原生answer题面；明确字母评分定义

用户明确要求今后不再做额外letter指令版本，只使用最正常的原问题/原序选项及原生 answer: cue。本轮落实到新samsone356m_loop_mmar_attention_knockout：删除INSTRUCTION常量和追加指令的分支，只按原生规范化后追加精确' answer: '，包含最后空选项时的尾部空白也对齐原公开prompt builder。以后新增/后续实验均遵循该偏好；历史结果及旧Full/ADQA/Gate源码不追溯改写或删除。

明确当前准确率是下一个token的选项字母a/b/c/d等有效原槽logit argmax；概率、NLL也是字母集合内计算，不是完整选项文本序列log likelihood，也不是自由生成答案再评分。本轮仅改题面，未擅自改为全文评分。protocol增加native prompt_mode和score_scope说明；五阶段/三gate边界/56逻辑层k9/两路径/14整遍组合、127条件及MMAR995题都保持。

新protocol schema和默认输出/输入命名空间改为samsone356m_loop_mmar_attention_knockout_fp32_k9_step12789_native_v2，防止混入已运行的旧指令题面。远程提交命令仍bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar。旧指令Full的compare现在明确拒绝，只有匹配原生题面的Full结果才允许配对；不自动修改/重跑Full。reference_cohort只保留995 ID/顺序/类别/5排除/metadata/scorer身份，去掉旧Full baseline数值，不能把题目清单一致当成题面一致。

完整离线CPU20/20通过、0skip，84.79秒，生产与测试源码稳定。新增纯原生prompt对公开builder/原生tokenizer逐值一致、无instruction来源、空中间/末尾槽原编号保持；旧实际Full letter指令对照拒绝、匹配native Full夹具完整65条件准入与错ID拒绝。原真实小56逻辑层独立QKV/RoPE/FFN/gate数值、共享层三遍命中、跨界k9、实际schema2恢复、WAV公开prefix、生产960维15:5GQA、freshworker启动/13条件中断续跑、完整995×127合成编排/126365记录/零新增前向、CPU图/paired统计/单卡Bash与mock vc继续通过。真实MMAR995完整原生分词通过，prefix宽65～245，旧995题身份保持。生产权重/CUDA/3090尚未运行，完整cohort分数与GPU/vc均为明确测试夹具；无安装联网或实际提交。

旧462份来源原字节保持，README/sync_files/validation/real_inputs/delivery已更新，保留全部历史验证记录。最终源码ebe72409791dd3926da1064875ac3c20ef9580cd9c5d4b431520eee52eaff37f。本轮无stage/commit/push。RM仅前插，以下原1179190字节完整保留并核SHA。


## 2026-12-10：交付Loop/MMAR 56逻辑层k9两路径注意力敲除

用户确认改为k=9、不做k=1，标明五阶段/三次gate/跨循环实际范围，其余沿用计划并授权复制隔离实现。新增code/RSmol/samsone356m_loop_mmar_attention_knockout/及run_samsone356m_loop_mmar_attention_knockout_3090.sh。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/音频/GPU。本次未stage/commit/push、安装依赖、联网、访问远程或实际提交作业；旧Full/训练/ADQA/Gate实现不修改。

固定原Loop concat-gate formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt，复用既有schema2完整strict恢复与原356M发布初始化，保留完整LM/projector/学得shared gate、冻结原值/checksum与绑定embedding/head。不恢复optimizer/scheduler/RNG或扫描训练库。FP32/eval/inference_mode/batch1/seed1234/无AMP/TF32，native32/960/MLP2560/15:5GQA/34111头。正式用共享只读权重的原训练RecurrentDecoder无cache前向，不复制整GPU模型、不改物理layer_idx。

实际56次调用按逻辑编号，五阶段1～13 front、14～25 pass1、26～37 pass2、38～49 pass3、50～56 tail；core三遍共用物理14～25，gate在逻辑25/37/49后，final norm一次。hook计实际attention调用并核物理schedule，物理14的逻辑14/26/38分别命中，不一并敲三遍。全局token位置/RoPE不按遍偏移，gate在干预后自然重算，不冻结或强制gate、不跳过循环。

两路径audio_to_options(query全部非空原槽标签/分隔/正文，key音频1～50不含SEP)、options_to_answer(query最后prompt位置预测首字母，key全部选项)。不先喂GT/答案；全15头pre-softmax负无穷，剩余连接正常归一化，baseline与KO统一显式4D SDPA/no-cache。每路径中心1～56、k9只在整网1/56裁剪，跨gate/阶段范围原样保留。例如L25窗口21～29、L37窗口33～41、L49窗口45～53；记录每条件完整logical/physical/stage映射、segments、跨界列表和实际宽度，pass1+3等不连续组合不按start/end外包络误敲。

MMAR1000沿用旧Full唯一合法GT规则保留995、排除5，不补样/不按表现筛题。reference_cohort.json封存用户回传Full995 ID/顺序/类别、排除ID/source_index及metadata/scorer SHA并强制匹配；Signal43/Perception404/Semantic411/Cultural137。原问题/原序选项+letter指令、原生规范化/精确answer cue/完整BPE offsets保持，空槽保留编号不入选项softmax；GT只评分不参与mask。每题本模型原公开音频前端编码一次，prefix供全部条件独立完整前向复用，不累积KO状态/KV。音频仍SoundFile各声道16k→mono→首30s或补480000→Whisper50/两SEP，不做全库hash或预解码。

baseline1+两路径各56滑窗+两路径各7个整遍组合=127条件/题，995题126365次正式56层前向，首题诊断另计。整遍集合1/2/3/12/13/23/123单独标pass_set，不混入k9曲线。主准确率KO-baseline pp、次正确概率变化，10000次seed1234逐题paired点态95%CI，两者都有区间；存correct→wrong/wrong→correct、正确margin、稳定NLL、选项熵、label mass和全部候选logits/probs。旧margin是top1-top2，本包命名top_two_gap，另设gold_margin。类别和baseline正误组描述，重复canonical路径补cluster，不把窗口效果相加当联合因果或把点态CI当全曲线同时区间。

每条主图分别PNG/SVG，含准确率差值、正确概率差值和56×56实际窗口覆盖图，五阶段色带、三gate红虚线、跨阶段空心点及边界裁剪清楚。另有三遍中心物理层对齐图（明确k9跨界不能称只敲某遍）和整遍组合图，完整window_metrics/window_ranges/逐题候选/summary/report。可选compare只读旧Full k9分析导出，核MMAR/FP32/题面/metadata/scorer/995 ID顺序类别audio及995×65 raw，Loop56和Full32分横轴同纵尺度，不强行对齐同名数字；另存两模型baseline四类分组。旧analysis-only导出不含完整权重/token IDs，报告保留此独立复核限制，不改写/重签旧输出，未传Full目录时新实验完全自包含。

单pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8，非旧八卡/torchrun。CPU功能环境/metadata/scorer/全部token/完整strict模型准入后才vc，节点协调器CPU复核后启动一个freshworker，Torch导入前绑定唯一可见卡；GPU复核完整JSON稳定身份、source/checkpoint/state/manifest等。每条件checksum/fsync/partial先备份/同身份补缺/完整后零新前向保持。native2D/repeat/null/末层/restored数值仅诊断无新增阈值，top1变化标REVIEW_REQUIRED，正式shape/finite/轨迹/参数/身份/覆盖错误失败。

最终离线CPU18/18通过、0skip，146.16秒，生产源码与测试源码运行期间稳定。真实小native32/完整BPE/34111头与学习gate、独立显式QKV/RoPE/softmax/FFN/门控、跨界两路径/全部整遍组合/三遍分别命中/GT盲性/末层性质/异常hooks清理、schema2真实序列化strict恢复、真实WAV公开prefix、生产meta及实际960维15:5GQA独立公式通过。实际freshworker进程绑定/13条中断/续跑/完整零新前向，完整995×127合成编排/126365记录/partial备份/完整校验/CPU八文件图、Full32/Loop56比较图、真实旧Full995×65导出只读核验、默认10000paired统计/JSON键身份/实际Bash单卡资源与mock vc通过。大cohort测试的日志持久性用首13条和小样本真实fsync，余下采用显式测试快速append；生产持久化不因此改变。

真实MMAR1000→995 metadata和完整BPE审计通过，与旧Full ID顺序/排除/类别一致，prefix宽73～253，metadata SHA 7240ecca11b252c782ef44d4d19f711dd9b8424656a2bc3f92c548e318d25cee；本地音频仍tar，未解码/核远程存在，不冒称已完成音频或生产权重/CUDA/3090验收。GPU/完整cohort logits/vc与原发布初始化准入是明确夹具。首次开发验证15项断言全过但运行期间仍收尾修改，source_unchanged=false而判FAILED并保留历史；最终以上18项源码稳定运行作为交付依据，未放宽正式校验。旧462份来源原字节保持，gold/spans/paths/init四份复制文件原字节相同。最终源码d0a50ed3fdcafac7e6eae133fabd4b732b988655b43506e0e8c7430c470eef47。

README/sync_files和validation/real_inputs/delivery交付。用户同步后远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_loop_mmar_attention_knockout_3090.sh mmar；check-args纯预览，preflight-only仅CPU。默认outputs/RSmol/samsone356m_loop_mmar_attention_knockout_fp32_k9_step12789_v1/loop/mmar，完成自动CPU分析，需experiment_report PASS/rows995/conditions127与worker126365条且检查scientific_status。可单独run.sh analyze mmar重画，compare mmar --full-analysis-dir指定旧Full analysis目录，不重跑GPU。RM本次仅前插，以下原1172223字节完整保留并核SHA。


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


## 2026-12-10：交付Eureka Instruct原生S2单遍LoRA基线，8×3090/BF16/GBS32/2epochs

用户先要求参考run_samsone356m_s2_singlepass_lora_baseline_3090.sh只读规划，并明确选择冻结Eureka整个音频MoE adaptor、只训练LLM LoRA；确认计划后授权复制隔离实现。本次新增code/RSmol/eureka_s2_singlepass_lora_baseline/及run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh，复用Eureka已有原生输入/BF16/DDP/checkpoint/staging基础，LoRA配置参考Samsone单遍。仍本地Windows核心代码→用户GitHub中转→远程Linux权重/数据/音频/GPU。80份既有两母本及依赖LF来源摘要保护，原Eureka循环/推理/eval/tracing/angular、Samsone训练和共享vendor不修改。其他任务并行更新的RM内容与报告保持；本代理未stage/commit/push、安装依赖、访问生产资产或提交远程任务。RM只前插，写入前全部字节保留核验。

从models/Eureka发布的cslys1999/Eureka-Audio-Instruct完整strict加载，原Qwen3-28/hidden2048/MLP6144/16:8GQA/head_dim128/原QK norm/RoPE/151936词表及embedding-head绑定保持。全部28层七目标q/k/v/o/gate/up/down各一组primary LoRA，rank16/alpha32/scale2/dropout0，A Kaiming/B0，固定CPU初始化抽样顺序。196模块/392张A-B/17432576可训练参数；原Whisper、MoE路由/8experts/末端投影、全部原decoder/norm/final norm、embedding/head完全冻结且eval。只音频前端no_grad，全部28层保留反向，原生HF Qwen3完成标准单遍28block/一次norm，临时观察hooks成功/异常均清理。没有Entry/Mixer/pass-rem表、重复遍、prefix KV或decoder detach，不从旧循环checkpoint改装，不保留Samsone为了匹配其循环版而消耗临时RNG的逻辑。这是标准单遍基线，其全28层七目标及LR与此前Eureka LoopQwen不同，不宣称只删除循环的单因素消融。

固定单节点8×pdgpu-3090/64CPU/256G，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1、Eureka环境/Transformers4.57.6。micro1×GA4×8=GBS32、2epochs/seed1234；底座BF16，BF16 autocast包含新增低秩投影，LoRA master/梯度/AdamW moments FP32，FP32完整答案CE，无GradScaler/TF32/KV cache/activation checkpoint。唯一LoRA矩阵组WD.01，AdamW(.9,.999)/eps1e-8、归约后clip1。按参考Samsone的LoRA组：firstLR1e-6→ceil5% warmup到1e-4→cosine到最后1e-5，全部17052点与参考组同geometry精确对照；音频冻结所以没有projector LR组。每轮完整shuffle无重复补齐/丢尾，micro token mean→实际GA mean→活跃rank mean。

只读复用封存data/Mizar/s2_samsone_paths_filtered_v2 StrongAC直接答案+AVQA，sample_key映射到原录音，保留原input/answer/选项，不改样本集。独立建立Eureka索引；原tokenizer/chat template，音频在user文本之前，enable_thinking=False，从与原生推理完全相同generation prefix后续接完整答案+单EOS151645。音频/user/模板及空think前缀全部label=-100，不加eval专用reply-only句。SoundFile FP32→原生mono/16k→pad1280→NumPy mel128→chunk3000完整录音；不继承Samsone小写/ASCII、30秒/audio50/500token。每条loader独立NativeInputs防audio_info线程串样本；micro1显式2D有效mask/原HF causal与position，超context带样本/path失败，不静默截断。head只对受监督前驱位置分64位置块，仍完整151936词表FP32 CE，与原生全logits masked CE一致。

N以实际seal；历史272824时8526更新/轮、总17052、warmup853、尾24每rank实际GA3，四次半轮保存4263/8526/12789/17052。独立route/output/index为eureka_instruct_s2_singlepass_lora_baseline_bf16_2epochs_gbs32_8gpu3090_v1/formal_<timestamp>/formal，log独立。schema2完整原/LoRA state、具名AdamW/FP32 moments/scheduler/游标/每rank RNG及代码数据初始化环境合同；拒绝旧循环schema/route、不同rank/LR/配方、缺/额外参数、冻结值/tie变化、坏moments或较旧恢复覆盖较新checkpoint。输出flock独占、恢复metrics备份回退、每轮精确覆盖、最终冻结state和完整checkpoint重读一致才training_report PASS/TRAINING_PASS。默认shared原录音读取，--audio-read-mode stage可后台去重原字节复制至独立tmpfs，须全量文件+64GiB余量，完成后更新边界切换、owner token清理。CPU仅seal/stat/token和完整模型准入，不全库解码音频；GPU复核完整权重及每来源真实输入/单遍探针。metrics含更新耗时、rank0峰值显存、实际LR/梯度及单遍有效token RMS。

最终13/13离线CPU检查通过、0skip，约85秒，audit_reports/eureka_singlepass_lora_validation.json；源码身份83e0eb8742819c0cf635b4fd1efbf99bc5ad04ffc895bde64afadfcd8898e847。生产meta库存/只LoRA入组、真实小Qwen3-28/Whisper2/MoE及完整原tokenizer/template/WAV、B0对原生outer Eureka全logits和loss、原生prefix/完整答案EOS/mask、BF16前向全部28层梯度/音频一次且冻结值保持、首步B和后续A学习通过。FP64裸LoRA输出与全部梯度、学习后LoRA有效矩阵合并至独立原Qwen3-28在eager/SDPA的输出和所有A/B链式梯度、因果性/异常enabled恢复及hooks清理通过。另测实际2048/6144/16:8GQA单block七LoRA BF16反向；全体新增梯度FP32/finite/非零且原梯度None。

两个真实CPU Gloo进程以显式小几何运行实际trainer两轮含空rank尾批，轮内/轮边界恢复最终模型和AdamW逐tensor相同max_abs0，param groups/scheduler/cursor和各rank Python/NumPy/Torch RNG一致。真实完整checkpoint序列化/坏MoE原值/LoRA形状/旧schema和route/坏moment或LR/额外循环参数拒绝、CPU stat-only准入、staging原字节owner、真实Bash预检失败零vc/正式单次8×3090资源/torchrun8/空格路径通过。模型/数据为明确小夹具，vc/conda/torchrun显式拦截；CPU音频ABI适配仅测试，不安装联网。开发定向首两项数值通过后交付检查因README尚在编写而失败，随后完成文档，最终完整回归通过；无生产数值失败或校验放宽。未读取远程生产权重/运行CUDA/NCCL/3090，不报告显存吞吐收敛已验收。14份Python3.10语法、两Bash入口/README命令、58同步路径存在未忽略、80来源LF及原RM尾部保持通过。

README/sync_files交付。用户本地按code/RSmol/eureka_s2_singlepass_lora_baseline/sync_files.txt审阅git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh；先CPU完整准入再一次vc，支持--check-args/--preflight-only。恢复--resume-checkpoint原outer_root/formal/checkpoints/model--step-STEP.ckpt自动定位原root。当前交付训练实现；后续eval需新增schema2单遍LoRA恢复加载入口，原28层KV结构可保留，不能直接用旧原模型加载器忽略新增权重。

## 2026-12-10：交付本轮确认的L8～17/L29～31 attention两次与L18～28大圈两轮训练

本轮用户明确批准前述计划后，隔离新增code/RSmol/samsone356m_s2_l18_28x2_attn2_dual_prefix/和run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh。从工作区既有hybrid融合实现复制，沿用delta_reentry_sigmoid0与layer_attn2_suffix_kv_gate_m2两母本的训练基础，并严格调整为本轮确认层范围；与下方历史17层融合路线分别保留。489份母本、既有融合包、测试/报告及依赖的LF摘要保护，原实现不修改。本地Windows只维护核心代码，经用户GitHub中转，生产权重、S2数据、音频与GPU训练仍在远程Linux。未自动stage/commit/push、联网安装、访问生产资产或提交作业。RM本次仅前插，原1149551字节完整保留并核验SHA。

层号1-based：L1～7普通一次；L8～17每层main attention后对音频后全部文本进行一次inner attention，之后一次FFN；L18～28先完整序列g1，再仅文本g2，只有大圈重入，无层内inner；L29～31每层main attention后仅Answer段进行一次inner，再一次FFN；L32普通一次，最后一次final norm。物理32层，完整block/FFN共43次，attention共56次。层内共13层与core11层无重叠，独立13份逐通道门控logit -2/effective0.1192029。门控乘o_proj后的裸分支再残差，只复用原冻结input/post-attention norm。

大圈和L8～17只固定本物理层首次primary post-RoPE的[SEP][audio50][SEP]52位KV，Question/Options/cue/Answer均重新计算。只有L29～31固定本层当前primary的音频+Question+Options+answer cue截至冒号KV，该primary在大圈第二轮完成之后执行；不借用其他层KV。用户已确认Answer段包含原生 answer: 末尾已有空格读出位置，不增加token，空格label仍-100，首个答案预测经过第二attention。每attention新建一次update容器，仅拼Prefix与本轮Suffix KV，不复用首轮Suffix、不跨forward保存；clone切片保留autograd，固定KV不detach、不停止梯度。全部重复路径保留原全局语义位置/RoPE和标准因果mask。

大圈U1为L17全部文本出口，Y1为g1经L28文本出口，U2=U1+sigmoid(beta2)*RMSNorm(W*(Y1-U1))+e2；共享W960×960无bias初始化单位阵，新增RMS gamma1/eps1e-5，一份beta logit0/effective.5和e0，各[1,1,1,960]，仅一次重入、没有第三轮参数与出口混合。出口拼g1音频与g2文本。32层正常七投影LoRA r16/alpha32/drop0；core11第二轮七投影独立outer_g2 r16/alpha32/drop0；13层第二attention仅q/k/v/o独立inner r8/alpha16/drop.05；exclusive Base+当前唯一bank，不叠加primary。所有A Kaiming/B0，primary/global CPU RNG与原delta母本逐值对齐，新增参数fork CPU RNG初始化。

完整strict加载原发布models/Samsone/samsone_356m_model_bf16.ckpt转FP32；原32层/hidden960/MLP2560/15:5 GQA/原RoPE/34111绑定头不变。冻结全部底座、原norm/final norm、Whisper/pooler、SEP、embedding/head；projector全量及新增LoRA/回环/门控训练。生产可训练14563200=primary8683520+outer2984960+inner665600+回环924480+门控12480+projector1292160，实际meta库存核验。音频encoder/projector每样本一次，原SoundFile各声道16k→mono→首30s或右补480000→Whisper50保持。

数据仍封存s2_samsone_paths_filtered_v2 StrongAC直接答案+AVQA，保持原生完整prompt编码与response+单EOS编码。通过完整prompt offsets切分最后追加cue的冒号/原生空格，去padding后token IDs/labels逐值相同；三段[固定audio52][截至冒号context左pad][空格+完整答案/EOS右pad]使两Prefix边界统一，cumsum mask保留有效语义位置，屏蔽pad keys、pad queries只看dummy自身，残差/FFN/回环/norm后pad归零；真实500/批宽1000双保护不截断。首两个答案预测与无未来答案的prefix重算logits/top1一致。

沿用8×pdgpu-3090/64CPU/256G/1node、原镜像/mellow_c8204d8/Transformers4.54.1、micro2×GA4×8=GBS64、2epochs/seed1234、全FP32/noAMP/TF32/GradScaler/activation checkpoint。projector LR2e-5→cosine2e-6无warmup；其他可训练1e-6→ceil5% warmup1e-4→cosine1e-5；AdamW(.9,.999)/eps1e-8、矩阵WD.01/norm-bias-beta-e-gate WD0、归约后clip1。N按seal计算；若272824则4263步/轮、总8526、warmup427、尾56，半轮保存2132/4263/6395/8526、keep4。无补样/丢尾，空rank零贡献；CPU只seal/stat/tokens无全库音频解码/hash。shared-first后台原字节tmpfs staging/全量+32GiB/更新边界切换/owner清理原逻辑保留，独立samsone_s2_dual_prefix_attn2_356m_前缀。

独立route/output/index为samsone356m_s2_l18_28x2_attn2_dual_prefix_fp32_2epochs_gbs64_v1，log独立。schema11绑定精确层范围/56attention轨迹/13门控/两Prefix/冒号空格边界，完整模型/具名AdamW与moments/四组LR/游标/各rank RNG/代码数据初始化环境合同保存，拒绝旧schema6/8/9/10或别路线，首次从原发布权重训练。dual_prefix_diagnostics_rank0_last_micro记录56attention/43FFN/11音频缓存、13路径gate和有效目标RMS、delta/beta/W，明确为rank0最后micro局部统计。

本轮完整离线CPU28/28通过、0skip，测试主体194.407秒、验证入口199.837秒；此前6项定向验证通过。独立显式有效投影/QKV/RoPE/因果softmax/FFN/门控/delta公式与全部可训练梯度、eager/SDPA、FP64回环、真实960维15:5 GQA/MLP2560分离core与upper适配器/projector反向、生产meta库存/primary RNG对齐、56/43/1轨迹、KV只读与梯度、错误跨层Prefix和detach负对照、完整BPE/EOS/空格首答案读出、batch对单样本/pad扰动/未来答案不泄漏均通过。两个实际Gloo CPU进程跑生产trainer两轮含空rank尾批，轮内/轮边界恢复相对连续训练的模型及AdamW逐tensor一致max_abs0，scheduler/游标/每rank Python/NumPy/Torch RNG相同。checkpoint错误schema/bank/gate/frozen/LR拒绝、LR全曲线、CPU准入、Bash单次vc/失败零提交/owner清理通过。测试用真实小native32/Whisper4、完整原BPE和真实WAV前端；合成mel/S2、生产初始化准入、GPU/vc/conda为明确夹具。沙箱拒读已有音频依赖及Git Bash signal pipe后经批准沙箱外离线验证，无依赖安装。未运行生产checkpoint/CUDA/NCCL/3090，不声明远程显存、吞吐、收敛或准确率已经验证。

README/sync_files.txt与audit_reports/samsone356m_dual_prefix_attn2_validation.json及delivery.json交付。用户本地按sync清单审阅git add/commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM根目录git pull --ff-only后bash code/RSmol/run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh，先CPU准入再一次vc提交8卡正式训练。--check-args只预览，--preflight-only只CPU；首次不传resume。正式完成须training_report PASS/TRAINING_PASS。恢复只用同路线原outer root最新完整未完成checkpoint；后续生成评测需要schema11双Prefix专用适配。

## 2026-12-10：隔离交付Samsone356M L18～28大圈两轮与17层内attention两次融合训练

按用户确认计划，复制隔离新增code/RSmol/samsone356m_s2_l18_28x2_hybrid_attn2/和run_samsone356m_s2_l18_28x2_hybrid_attn2_3090.sh，母本为原delta_reentry_sigmoid0，融合layer_attn2_suffix_kv_gate_m2。仍Windows本地核心代码→用户GitHub中转→远程Linux生产权重/S2/音频/GPU。458份两母本及依赖LF来源保护；原Suffix/单遍/层内/完整序列及旧评测/vendor不修改。未自动stage/commit/push、安装依赖、联网、访问远程生产资产或提交作业。本次RM仅前插，以下原1141515字节保留并核验SHA。

1-indexed L18～28大圈首轮+一次回环，层内选中10、13、14、15、17、18、19、22～31，共17层；重叠18、19、22～28共9层各4attention/2FFN。整体43 block/69attention/43FFN/一次final norm。L1～17完整序列→core g1完整序列→文本delta reentry→core g2仅全部文本，冻结首轮音频KV→concat首轮音频出口和g2文本出口→L29～32完整序列。音频区含SEP/audio50/SEP固定52位，Question不再在大圈Prefix里。

内部第二attention在10、13、14、15、17、18、19、22～24只冻结音频52，循环所有文本；25～31冻结音频+Question+Options+answer cue截至冒号，只循环冒号后空格+完整答案/EOS。用户专门确认将冒号后的原生提示空格纳入，以使首个答案字母预测位置经过晚层内循环；该prompt空格label仍-100。每次访问先Z=X+Attn_main(input_norm(X))，仅目标区执行Z2_R=Z_R+sigmoid(alpha_l_g)*Attn_inner(input_norm(Z_R)|current Prefix KV)，拼回后一次原post-norm/FFN残差。门控乘o_proj后的裸attention分支，避免残差重复；原RMSNorm冻结，26个(layer,outer)独立[1,1,960]inner logits全-2/effective0.1192029。

大圈U1为L17文本出口、Y1为g1 L28文本出口；Delta1=Y1-U1，U2=U1+sigmoid(beta2)*RMSNorm(Linear(Delta1))+e2。W单位矩阵无bias，新增RMS gamma1/eps1e-5，一份beta logit0/effective.5、一份e0，形状各[1,1,1,960]，没有第三轮参数或出口门控。每层g2 MAIN读本层g1 MAIN post-RoPE音频KV；g2晚层INNER Prefix必须来自[g1 MAIN音频KV,g2 MAIN当前新算Question/Options/冒号KV]，不能用g1的整段上下文。每attention新建仅一次update容器，KV总宽始终L，clone切片保留autograd/只读、不detach、不原地append污染，不在模型对象持有图或跨forward缓存。

原models/Samsone/samsone_356m_model_bf16.ckpt完整strict加载转FP32，32物理层/hidden960/MLP2560/15:5GQA/原RoPE/34111词表和embedding-head绑定保持。全32层七投影primary r16/alpha32/drop0；core11七投影outer_g2独立r16/alpha32/drop0；26条inner路径仅q/k/v/o独立r8/alpha16/drop.05，各bank exclusive Base+单LoRA，不累加primary。重叠层4attention bank，FFN只primary/outer_g2两组。A Kaiming/B0，primary参考抽样及W构造顺序保持，新增路径fork CPU RNG初始化，primary及安装后全局CPU RNG与母本逐值一致，实际r16/8小几何也核验。冻结全部原底座矩阵/norm、final norm、Whisper/pooler、SEP、embedding/head；projector全量含LayerNorm/drop.5，全部新增LoRA/W/RMS/beta/e/inner gates训练。可训练15241280=primary8683520+outer2984960+inner1331200+回环924480+inner门控24960+projector1292160。

数据沿用封存s2_samsone_paths_filtered_v2 StrongAC直接答案+AVQA，原schema/选项顺序/音频映射/原生规范化与完整BPE/完整答案加恰好单EOS0不变。只对最后追加的原生 answer冒号空格 做全prompt offset切分，验证冒号不跨token、末尾恰好一原生空格token且拼回IDs完全相同，不按题中冒号或gold正文猜边界。batch三段[固定audio52][context截至冒号左pad][空格+答案/EOS右pad]，统一答案起点；真实500/批宽1000双保护、禁止截断。cumsum有效mask得到真实位置，所有nested路径直接切同一RoPE/position_ids，物理cache_position不按轮偏移；standard causal屏蔽pad keys、pad query只看自身dummy，每个残差/FFN/回环/final norm后pad归零。首字母预测空格参与、全未来gold不泄漏；EOS/PAD同0依mask区分，完整34111 CE、其余label=-100保持。

8×pdgpu-3090/64CPU/256G/1node、micro2×GA4×8=GBS64、2epochs/seed1234，原镜像/mellow_c8204d8/Transformers4.54.1、全FP32/noAMP/TF32/GradScaler/activation checkpoint保持。projector无warmup 2e-5→cosine2e-6，其他全部可训练1e-6→ceil5% warmup1e-4→cosine1e-5，4组完整曲线逐update与母本相同。AdamW(.9,.999)/eps1e-8、矩阵WD.01/norm-bias-beta-e-gates WD0、归约后clip1；无补样无丢尾/空rank零贡献/半轮保存keep4保持。原SoundFile各声道16k→mono→首30s或补480000→Whisper50/音频与projector每样本一次；CPU只seal/stat/tokens无全库音频解码/hash。shared-first后台原字节tmpfs staging/全量+32GiB/更新边界切换/owner清理保持，独立samsone_s2_hybrid_attn2_356m_前缀。

独立route/output/index为samsone356m_s2_l18_28x2_hybrid_attn2_fp32_2epochs_gbs64_v1，log独立。schema10完整模型/projector/四类LoRA/26门控/回环、具名AdamW/moments、分组LR/游标/各rank RNG及代码数据初始化环境合同，绑定两级轨迹/两个Prefix范围/冒号空格边界。拒绝旧schema6/8/9和其他route，首次原发布权重重新训练，不从旧checkpoint改装续训。恢复仅同路线同合同原outer root最新完整未完成checkpoint，metrics先备份后回退。hybrid_diagnostics_rank0_last_micro记录69attention/43FFN/11音频缓存、26路径门控与有效目标RMS、外圈delta/beta/W，非全局均值。

最终完整离线CPU28/28通过、0skip，约138.4秒；两个实际Gloo CPU进程跑生产trainer两轮含空rank尾批，轮内/轮边界恢复相对连续训练的完整模型和AdamW逐tensor相同max_abs0，scheduler/游标及每rank Python/NumPy/Torch RNG相同。独立有效矩阵QKV/RoPE/causal softmax/FFN/内层门控及外圈delta的输出和全部可训练梯度，eager/SDPA、FP64回环、真实960维15:5GQA/MLP2560/四bank/projector/回环反向、meta库存、primary/RNG对齐通过。69attention/43FFN/4次重叠层/原位置/单norm、KV只读/新容器/总长和直接KV梯度通过；故意stale outer1 context使输出不同、detach外圈或内层缓存使输入梯度不同的反例通过。首字母预测位参与/目标区间/音频出口重组、batch-vs-single/pad扰动无效/无未来答案泄漏、完整原生token与labels/EOS/音频一次/长split guard、错误schema-bank-gate-frozen-LR拒绝、LR全曲线/CPU准入/Bash单次vc/失败零提交/owner清理通过。

开发期定向4项中3项通过，独立公式测试复制时漏传答案边界被严格准入拒绝，仅修正测试参数后完整28项通过；报告保留失败历史。来源manifest工具替换测试数时误替sha256已修正后重新捕获，未改变来源文件或放宽校验。沙箱拒读已有音频依赖后获准沙箱外离线检查，无联网安装。真实小native32/Whisper4、完整原BPE和真实WAV前端；合成mel/S2、生产初始化准入及GPU/vc/conda为明确夹具。未读取远程生产checkpoint/运行CUDA/NCCL/3090，不宣称生产显存吞吐收敛/真实分数已通过。

17份Python3.10语法/两Bash入口和README四块命令、490同步路径存在未忽略、458来源LF摘要与10份复用文件保持；trainer除诊断key/docstring外AST不变，runtime/staging除route/prefix外相同。README/sync_files和audit_reports/samsone356m_hybrid_attn2_validation.json及delivery.json随包。用户本地按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_s2_l18_28x2_hybrid_attn2_3090.sh，先CPU完整准入后一次vc，支持--check-args/--preflight-only。首次不传resume，正式结束须training_report PASS/TRAINING_PASS；后续生成评测需要schema10嵌套缓存专用适配，旧评测器不能直接用。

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


## 2026-12-09：交付ADQA第三遍gate五点干预与真实尾部配对曲线

按用户最终确认只做ADQA完整3000题，指定Loop concat-gate formal_20261204_162009193873395/model--step-12789.ckpt；第三遍gate仅五点0、0.5G3、G3、G3+0.5(1-G3)、1。隔离新增code/RSmol/samsone356m_adqa_gate_sweep/及run_samsone356m_adqa_gate_sweep_3090.sh。仍Windows本地核心代码→用户GitHub同步→远程Linux数据/权重/GPU；本次未stage/commit/push、安装依赖、访问远程或实际提交作业。

复用既有schema2完整strict恢复与原356M发布初始化，含学习后共享gate、projector、冻结原值与绑定embedding/head。每题/每题面固定同一完整H2/C3/原G3张量，不用均值替代；前两遍gate不变，第三遍全有效位置包括SEP/audio/文本统一干预。G3点直接保留原训练gate融合输出H3，0点精确H2、1点精确C3。共享13+3×12=49 block后五分支各执行完整L26～32、final RMSNorm和34111真实head，共84 block/题面；保持原全局因果mask/RoPE，no-cache，无逐层lens或训练。首12原序题learned点另做原训练no-cache和cached-prefill对照，额外前向独立计。

NATIVE和LETTER两题面分别输出曲线，各题只经原公开前端编码一次音频并复用本模型两SEP/audio prefix。FP32/eval/inference_mode/batch1/seed1234/无AMP/TF32。原序3000、原2～5槽、空槽及重复GT集合全部保留；gold概率求和、任一正确槽top1计对。报告margin、选项归一化熵、完整词表熵/label mass、稳定logsumexp gold-group NLL；NATIVE也是受限选项字母读出，不冒称原生自由生成或官方准确率。本轮不生成完整答案，不跑Full/MMAR，不依赖已删除旧输出。

每条件相对learned逐题paired，10000次seed1234点态95%CI，正确→错误harm/错误→正确repair/两者对/两者错及组内描述；不把结果分组或测试集最优点当泛化证明。横轴明确有序干预而非标量gate；另画实际gate均值和每题均值5～95%分布。自动出native/letter六指标曲线、差值曲线、gate图各PNG+SVG，完整per_question.csv30000行、curve_metrics.csv、summary和analysis_report。

每个题目×题面×gate条件fsync/checksum，完整30000条；中断后只补缺失尾部读出，共享状态重算，半行先备份，完整坏行/身份/顺序/覆盖错误拒绝。source规范LF/CRLF、完整JSON配置表示与冲突键检查，避免旧id2label误拒绝；不放宽真实字段差异。音频只完整相对路径/存在/非空/边界，不做全库hash或预解码。数值误差仅诊断，概率求和一ulp偏差不拦截；full/label任一top1对照异常标REVIEW_REQUIRED，shape/NaN/Inf/参数变化仍失败。

一个pdgpu-3090/1GPU/8CPU/32G/1node作业含两题面五条件。原镜像/mellow_c8204d8保持，CPU环境/数据/完整模型/全题面准入后释放模型再vc，GPU复核六类绑定。远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_adqa_gate_sweep_3090.sh adqa；check-args纯预览、preflight-only仅CPU。默认outputs/RSmol/samsone356m_adqa_gate_sweep_fp32_step12789_v1/adqa/loop。提取后自动CPU分析；若分析失败可单独bash code/RSmol/samsone356m_adqa_gate_sweep/run.sh analyze，不重跑GPU。需EXTRACTION_PASS/3000题/30000条件和ANALYSIS_COMPLETE，并查看scientific_status。

最终离线CPU15/15通过、0skip，96.70秒，真实小native32/eager及SDPA、完整BPE/34111head、五路独立原生尾部、实际学习gate、精确端点、GT盲性、不变Parameter/权重、960维15:5GQA库存与gate、schema2真实序列化strict恢复、真实WAV公开前端及hooks异常清理通过。完整合成3000题/30000条件生产编排、17条后中断续跑、完成零新读出、实际fsync小样本/partial备份/坏行、JSON配置身份/LF源、无ML预览/CPU分析导入、实际Bash入口及mock vc资源通过。首轮Windows路径往返误拒绝已修复，失败历史保留。模型/GPU准入及完整cohort概率/vc为明确夹具，测试不代表生产分数。

真实本地ADQA3000 metadata与两套完整分词审计通过（9.40秒），metadata SHA ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3；native宽67～311、letter75～319，75重复候选、eval_0371空槽及四个多gold ID完整保留。此审计只metadata/tokenizer及必要路径stat，不读取音频内容、不加载权重。最终源码26dd916f31800801d7f2db21b95edee387f080df4245507665a3b82f5ab7f379，既有426份执行来源原字节保持。未运行远程checkpoint/CUDA/3090，不宣称实际数值/显存/吞吐已验收。README/sync和validation/real_inputs/delivery交付。本次仅前插，以下原1129358字节RM历史完整保留并核SHA。


## 2026-12-09：交付ADQA四路径注意力敲除，original/full S2各四个单卡3090任务

按用户确认计划隔离新增code/RSmol/samsone356m_adqa_attention_knockout/及run_samsone356m_adqa_attention_knockout_3090.sh。用户最新指定单卡3090，因此从计划的两个八卡作业改为模型×干预拆分：四条用户命令分别提交original/full_s2两个独立任务，共八个pdgpu-3090/1GPU/8CPU/32G/1node作业。原镜像/mellow_c8204d8不变。每题本路径1baseline+32KO=33条件，ADQA3000时每作业99000次正式prefill、总792000次，首题诊断另计；不使用torchrun/DDP。仍Windows本地核心代码→用户GitHub同步→远程Linux权重/数据/GPU，本次未自动stage/commit/push、安装依赖、访问远程权重或提交任务。

精确固定原发布models/Samsone/samsone_356m_model_bf16.ckpt与单程full的formal_20261203_171653358432114/model--step-12789.ckpt，复用原native/schema1完整strict初始化与full模型恢复、冻结值/embedding-head绑定/3epochs游标[3,0]。非循环/LoRA/近期8526，不加载optimizer/scheduler/RNG或扫描训练库。FP32/native32/hidden960/15query5KV GQA/34111头、eval/inference_mode/batch1/seed1234/无AMP/TF32、显式4D causal SDPA/no-cache。每题只算本模型一次音频/projector clean prefix，同路径33条件独立完整32层，不跨模型复用prefix或累积KO。

四项按query/key分别为Options/Question、Answer/Question、Answer/Audio、Question/Audio，对应question_to_options、question_to_answer、audio_to_answer、audio_to_question。选中层全部15头pre-softmax相应边设负无穷，保留原因果/RoPE及重新归一化。Ta仅audio1～50不含SEP0/51；Tq原问题含标点；To所有非空原槽标签/分隔/正文；Ty最后有效prompt query预测首字母，不注入GT。完整原题+BPE字符来源定位，原生规范化后精确answer cue；主k9中心L1～32两端裁剪，k1独立补充。

实际使用用户澄清的ADQA3000 eval.jsonl。原序/ID/原2～5槽含空槽及重复项保持，不按四选项筛题。eval_0371空a槽不入To/softmax，b/c不移位；eval_0413/1599/1605/2681四道同文重复GT保留gold_slots集合，正确概率求和、预测任一正确槽计对。远程若真有未匹配GT才按已授权规则排除并记录完整原行与实际N；结构错误/重复ID/危险路径等报错。主指标KO-baseline正确槽集合概率pp，10000次seed1234逐题paired点态95%CI；另存标签accuracy、完整词表label mass、correct-vs-wrong margin、描述分组及full-original配对效应，重复相对路径时补cluster。不能与旧ADQA自由生成分数混用。

继续关闭全库/逐题音频内容hash与预解码；清单只存dataset-relative完整路径，当题推理解析当前节点实际路径，hpc/cloudstorfs同home别名保持。只做必要路径存在/非空/边界，模型/源码/tokenizer/metadata/清单/记录身份保留。native2D与正式4D误差、top1、repeat/null/L32均仅诊断，不增加atol/rtol或逐值相等门槛；实际NaN/Inf/无效shape/mask/参数改变/错身份/覆盖缺失仍失败。输出锁/JSON身份/逐条件checksum-fsync/partial先备份/同身份补缺/完整后零新前向保持。GPUworker启动前绑定唯一可见卡；CPU分析不导入Torch/音频/权重。

独立默认命名空间samsone356m_adqa_attention_knockout_fp32_k9_v1_1gpu，输入data对应/adqa/manifest.json，输出outputs/RSmol对应/{model}/{path}。每路径两模型完成自动配对单图；八任务完成自动finalize为comparison/analysis_b10000_seed1234下四张独立PNG+SVG，每张仅original/full_s2两线及CI，统一纵轴。四文件adqa_question_to_options_k9、adqa_question_to_answer_k9、adqa_audio_to_answer_k9、adqa_audio_to_question_k9。worker.log/每250题token日志/模型加载开始结束/每题33条件进度明确，失败看rank00/worker_report。可CPU analyze/compare/finalize重画，不需要重跑GPU。

最终完整离线CPU16/16通过、0skip，约82.09秒，源码稳定。真实3000 metadata/完整BPE全部通过，prefix75～319，metadata SHA ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3；此项音频存在定位为显式mock，未读取音频内容。真实小native32/eager参考、960维15:5GQA独立QKV/RoPE/softmax、四mask全头/因果与k1末层性质、schema1实际序列化strict恢复、真实WAV前端/prefix、>0.04数值偏差及Top1变化不拦截通过；八模型/路径实际worker子进程的33条件/13条件中断/partial尾恢复/完成零新增前向、JSON键规范身份、错误身份零推理、CPU四图/无ML分析、实际Bash四条双模型预览与单卡资源、协调器CUDA隔离/错误owner保护通过。生产模型/GPU准入/vc与合成worker概率仍为明确夹具；未运行远程checkpoint/CUDA/3090，测试图仅布局验收，不能宣称实际准确率/显存/吞吐PASS。

旧敲除/ADQA自由生成/Loop分析及本包记录的377份父来源文件原字节（仅LF规范化对照）保持。RM是增长历史不纳入父来源执行身份。本次README/PLAN/sync_files及validation/real_inputs/delivery报告交付。用户同步后在远程code/RSmol分别执行bash run_samsone356m_adqa_attention_knockout_3090.sh加四个path；每条各提交两个模型。只重提失败模型时加--model original或full_s2。check-args纯预览，preflight-only仅CPU，均不提交GPU。本次RM仅前插，以下原1123847字节历史完整保留并核SHA。

## 2026-12-09：ADQA3000原版/full S2四条注意力敲除调研计划，四图分开

用户要求original/full_s2基本沿用前轮，分别做options对question、answer对question、answer对audio、question对audio四种注意力敲除，换“AVQA”并四张图分开。本轮核对仓库未发现独立AVQA测试评测，只有AVQA训练映射与ADQA3000评测；经用户明确答复，实际采用ADQA、沿用已有3000题eval集。仅调研和计划，新增code/RSmol/samsone356m_adqa_attention_knockout/PLAN.md及只读本地metadata/tokenizer审计报告；未写新生产干预/提交入口、未改旧MMAR/ReasonAQA敲除或ADQA/Loop评测、未stage/commit/push或提交GPU。继续Windows核心代码→GitHub→远程Linux权重/数据执行。

固定原发布models/Samsone/samsone_356m_model_bf16.ckpt与此前单程full正式formal_20261203_171653358432114/model--step-12789.ckpt，复用native/schema1完整strict恢复，非循环/LoRA/近期8526模型。四路径按query/key分别To/Tq、Ty/Tq、Ty/Ta、Tq/Ta，即Question→Options、Question→Answer、Audio→Answer、Audio→Question，不能写反矩阵。Ta仅audio1～50不含SEP；Tq原问题、To非空选项标签/分隔/正文，Ty最后有效prompt query预测首字母、不输入答案。原题后固定letter指令及原生规范化/精确answer cue，完整题面BPE offsets/字符来源划组；GT不影响mask。

方法查原论文2609.04637§2.3及ADQA官方数据卡/DCASE规范。仍pre-softmax负无穷/all15heads/原5KV GQA、FP32/native32/显式4D SDPA/no-cache、k9中心L1～32两端裁剪。四条路径是本项目适配扩展，论文ADQA2998不套到本项目3000。主指标有效非空字母内正确概率KO-baseline pp，10000次seed1234逐题paired95%点态CI，次要label accuracy/完整词表label mass/FT-Original效应。音频内容hash继续关闭、数值一致性仅诊断不新增阈值，保留实际shape/finite/identity错误。旧ADQA自由生成题面无letter指令，不能拿旧分数/raw替代新baseline。

本地用户副本C:/Xlance/assets/ADQA/eval.jsonl的metadata SHA为ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3，3000唯一ID/3000唯一音频相对路径。原槽数2:44、3:5、4:2944、5:7；75重复候选题、eval_0371有空a槽；所有GT可映射，eval_0413/1599/1605/2681四题有两个同文正确槽。计划保留完整原槽/全部3000，对正确gold_slots概率求和、预测落任一正确槽计对，不取第一项、不丢重复GT题；若服务器不同版本确有未匹配GT才按用户既有坏GT政策排除并报告实际N，两模型同题。ADQA adapter只复用load/metadata规则，不调用旧prepare/iterate/_sample的音频hash路径。音频保存dataset-relative完整路径，实际当题解码。

实际完整官方tokenizer/原生normalizer审计3000题全通过：prefix含52音频/SEP宽75～319、Question5～71token、非空Options6～237token，Q/O/Y不交叉且因果先后成立；裸a～e原81～85→pruned55～59都是单普通token。审计仅读metadata/tokenizer，未读音频内容/解码/哈希、未加载模型权重或跑CUDA。已有依赖沙箱拒读后获准离线沙箱外运行，只用已有测试音频ABI适配，无安装；这不是新干预数值/GPU验收。

计划两模型各一个8×pdgpu-3090/64CPU/256G/1node任务，每题共享自身音频prefix和baseline：1+4×32=129条件，每模型387000次prefill、两者774000，额外诊断另计，不承诺GPU小时。按index%8分片，3000题时每rank375，不拆成八任务重复baseline。拟独立命名空间samsone356m_adqa_attention_knockout_fp32_k9_v1，旧原结果/source保持；metadata/清单/模型身份与八rank完整覆盖及逐条件恢复沿用。

最终四张独立PNG各附SVG，每张仅original/full_s2两线与各自CI，分别question_to_options、question_to_answer、audio_to_answer、audio_to_question；不叠四路径八曲线，同横轴/共用可覆盖全数据的纵轴范围/零线/实际N/k9裁剪标识。保留CSV/逐题129条件/配对数值；不编造ADQA没有的modality/category。实现后需测四mask方向、末层/无因果边诊断、多gold/空槽概率、GT不改mask、八子进程/129条件续跑、无音频hash与无数值硬阈值、两模型配对四图；用户后续要求实现再写生产代码。本轮未访问服务器metadata/checkpoint/GPU，所有远程性能/分数待实际运行。

计划和审计报告已检查JSON/文本，git空白检查通过。RM仅前插，以下写入前全部历史字节保持并核SHA。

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


## 2026-12-09：修复Loop诊断三项native_reuse配置误拒绝并保留正在运行的ADQA Loop

用户报告ADQA Loop仍运行，ADQA Full、MMAR Loop、MMAR Full均在native_reuse报native source model/frontend assets differ: text_config。此时已完成strict模型恢复/题面审计，但尚未claim_output或采集新实验行。原复用代码直接比较旧run_config.json与当前PretrainedConfig.to_dict；id2label等整数键保存JSON后变字符串键，同一配置被误判不同。ADQA Loop没有旧raw来源，未进入该分支，所以继续运行。该比较属于本包新增校验的错误，不是用户权重或数据错误。

仅修改本包reuse.py和analyze.py，并新增source_compat.py及封存legacy_source_v1.json。复用统一text/Whisper/特征配置的JSON表示，保留全部字段/数值，拒绝序列化键冲突，仅统一已有hpc/cloudstorfs同home路径元数据别名；真实hidden size、层数、词表、RMS epsilon、音频采样率或未知字段差异仍拒绝，错误新增逐字段source/current诊断。checkpoint、tokenizer、原题面、逐题checksum、生成IDs/文本、原生前端和评分继续校验；旧raw及其配置不改写。未使用no-native-reuse绕开校验或重新生成旧评测。

考虑ADQA Loop已在运行，新增单一已核验旧源码兼容：原source 5c985d0c08ef89013c3f44895e5e44c64385dd935e2f635e732912d58d3a0acc的425个原文件逐项匹配已发布Git commit93140d92fcb46d39fde7f63fe1551a7ffef48d24；其中423份执行/模型/数据/指标/评分/配置文件必须原字节一致，reuse/analyze须匹配本次审阅修复的精确摘要，统计函数AST也须保持一致。manifest自身SHA绑定在兼容代码中；未知历史版本、改过runtime或统计函数均拒绝。AST采用跨Python3.10+的字段表示，忽略的仅为新版本新增的空type_params字段，避免本地3.13/服务器较旧版本误判；实际3.12.14与3.13.5均离线验证通过。新analysis报告明确保存各模型原提取source和当前analysis source，不重签/迁移/修改旧Loop输出。

所有推理、gate、T0～T3真实尾部、模型恢复、dataset/scorer、worker、提交资源和Bash入口原字节不变；原8个统计函数AST保持。仍两个指定step12789、ADQA3000/MMAR1000、NATIVE与LETTER、原生评分全分母、全FP32及原单卡3090任务；没有重新加入逐层lens、数值硬阈值或全库音频hash。

最终完整离线CPU25/25通过、0skip，约391.2秒，源码未变，新增8项修复回归与原17项共同通过。真实Transformers Llama/Whisper/feature config确实复现原直接dict比较失败，JSON等价通过；三个失败任务类型真实配置只读复用、架构/前端/额外字段/冲突键拒绝并打印细节、已完成旧ADQA Loop配新Full的实际分析/图表与旧目录全部字节保持、未知source/坏manifest/改runtime或统计函数拒绝、Python3.10 AST字段布局通过。原真实小native32/56逻辑block、完整BPE/34111头、学习后gate与独立原生尾部、完整合成3000/1000双模型评分/断点/配对/图表、真实Bash/模拟vc等继续通过。生产模型/GPU准入与vc、合成mel/encoder仍为明确测试夹具；未访问服务器权重、运行远程CUDA或重提任务。

修复后真实ADQA3000与MMAR1000元数据/原题面/两套分词再审计通过，原生摘要、完整分母和995个可映射MMAR GT保持。参考来源、音频处理及已有结果未改。本地MMAR音频仍仅tar，不冒称解包音频或服务器GPU已验收。

用户应先等正在运行的ADQA Loop的experiment_report为EXTRACTION_PASS再git pull，否则原作业结束时会因源码改变失败。同步修复后仅重提adqa --model full、mmar --model loop、mmar --model full，不执行all，不重提ADQA Loop。三项失败发生在输出认领前，无需删除目录；原失败记录保留。旧Loop完成结果可直接与新Full配对，必要时run.sh analyze --dataset all在CPU重算。README、sync清单、validation/real_inputs/delivery及修复前来源/跨Python报告已更新。仍本地Windows修改→用户GitHub同步→远程Linux执行，未自动stage/commit/push或安装依赖；RM仅前插且保留修复前全部历史字节。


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


## 2026-12-09：修复singlepass LoRA评测catalog误绑定节点绝对音频路径

用户MMAR计算节点日志显示数据审计failures为空、原134M成功参考comparison PASS，随后validate_complete_dataset阶段报catalog changed since CPU submission admission，尚未进入load_model/claim_output/生成。本地代码核查发现新提交绑定直接哈希旧reader完整catalog，MMAR其中audio_path为resolve后的绝对路径；原comparison按ID/原题/选项/GT/metadata/prompt/source kind/音频内容SHA比较，刻意排除绝对audio_path。登录与计算节点挂载别名不同即可形成“原参考PASS而新catalog不同”。此前ADQA已有dataset-relative身份，本包MMAU/MMAR没有同步采用，是新增绑定遗漏。

仅修改本包data.py的catalog描述和benchmark.py摘要错误诊断：原reader/reference对比保持，之后对file来源保存相对配置audio_root或dataset_dir的完整音频路径及audio_path_scope。保留原metadata/ID/题序/完整相对目录/source kind/编码音频SHA；实际推理仍使用原reader当前节点解析路径。根外文件保持绝对身份，不按basename/字符串前缀猜同一文件，不绕过任何内容或metadata检查。ADQA原相对catalog保持不变。报告增加catalog_path_policy及legacy_absolute_catalog_sha256；绑定失败显示expected和actual。

新增5项跨目录专项均通过：原1000题reader在两root复现旧摘要不同、同一成功参考均PASS；修复后MMAU官方ID文件与bytes fallback、MMAR完整catalog摘要一致且实际读取路径各自正确；MMAR计算侧使用登录侧提交SHA完整运行1000题，再跨root完成续跑复用全部raw；音频内容或metadata变化仍被原参考拒绝，完整相对目录/source kind不同仍改变身份；根外绝对身份、路径边界及ADQA原样保持；错误完整显示expected/actual。最终完整离线CPU19/19通过、0skip、约268.6秒，运行期间源码保持；真实ADQA3000复核通过、约73.9秒，原metadata/编码音频catalog/prompt token摘要不变，完整评分/续跑和11913非空候选五类解析均通过，生成仍为明确夹具而非生产模型分数。详见latest validation/real_adqa报告；未在远程重跑。

模型runtime/decoder/schema7/checkpoint/参数、提交器/1张3090-8CPU-32G-单节点资源、推理前端/分词/greedy/cache/max100/EOS、三个评分器均未改。生产reader分发、评分分发、benchmark推理/身份/恢复函数AST与修复前保持，590份既有共享来源原字节保持。未访问远程权重、运行GPU、自动Git同步或提交任务。本次只修本地代码，经GitHub由用户同步到服务器。

这次MMAR未生成结果，不需删除目录；同步后只重提bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh mmar。MMAU/ADQA若仍运行，应等其结束再git pull，避免它们结束时源码身份复核失败；不要为了重试MMAR执行新版all。已完成或部分旧版结果不自动改写身份，后续继续旧结果须保留原源码或另用output-root。本次RM仅前插，保留修复前全部原字节并核验SHA。


## 2026-12-09：交付指定schema7单遍LoRA step8526的MMAU/MMAR/ADQA评测

按用户确认计划隔离新增code/RSmol/samsone356m_singlepass_lora_eval/及run_samsone356m_singlepass_lora_eval_3090.sh。固定samsone356m_s2_singlepass_lora_baseline_fp32_2epochs_gbs64_v1/formal_20261208_134232441835190/formal/checkpoints/model--step-8526.ckpt，KEY singlepass_lora_baseline；不扫描latest，不修改原训练、其他评测注册或ADQA v3，590份既有来源原字节保护。Windows本地核心代码→GitHub→远程Linux权重/数据/执行保持；本代理未安装依赖、联网、自动stage/commit/push或提交远程任务。

先原models/Samsone/samsone_356m_model_bf16.ckpt完整strict初始化转FP32，安装schema7原训练SinglePassDecoder及224个primary LoRA投影，恢复完整训练state含projector。严格schema7/route/step8526/2epochs/完成[2,0]/actual rows重算geometry且总8526/recipe/合同checksum/AdapterConfig/rank16-alpha32-drop0及初始SHA；全state键shape/dtype/finite、冻结原值/冻结checksum、绑定embedding-head、加载后逐值一致，checkpoint加载/哈希前后stat稳定。历史训练code/data seal只溯源，评测不加载optimizer/scheduler/RNG或扫描S2。

缓存适配仅将已安装decoder切为原生LlamaModel forward，全部Parameter对象及state键保持，32层各一次/一次final norm/32槽KV，无LoRA合并、重置或循环参数。首题prefill+两增量对实际训练SinglePassDecoder无cache完整重算，rtol/atol1e-4且top1相同，浅复制decoder共享只读权重、不额外复制整GPU模型；仅首题参考需Question边界和1000宽保护，正式生成不切段或套训练500上限，prompt+100守原8192上下文、无截断。原公开HF greedy/cache/beam1/max100/EOS0/decode-strip、有无观察完整token/text/prefix一致；逐步层/norm/KV/finite检查和异常hook清理保持。

三项统一FP32/batch1/seed1234/eval/inference_mode/noAMP/TF32off、SoundFile各声道16k→mono→首30s/补480000→Whisper50/两SEP、原题/原序a)..e)/原生规范化/精确answer cue，无额外聊天/题后EOS/固定256padding，GT不传generate。MMAU test-mini1000/MMAR1000复用原data和官方evaluation.py、原生成原样评分；保留成功134M或356M完整参考的逐项metadata/scorer/题面/音频/协议严格比较，缺失不绕过。ADQA3000直接复用已验收空槽/重复项/音名/唯一Unicode别名的adqa_choice_exact_text_or_explicit_label_v3，不改分母或原编号、不冒称官方脚本。

all为三个独立pdgpu-3090/每项1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1；共享一次CPU模型加载、逐数据集全catalog/题面准入后释放再提交。共享模型失败零vc，单数据集/参考/提交失败独立报告，其余通过项可提交。提交时绑定checkpoint/source/catalog/assets/native prompt SHA，GPU复核。独立输出samsone356m_singlepass_lora_eval_fp32_step8526_v1/singlepass_lora_baseline/formal_20261208_134232441835190/step-8526/{mmau,mmar,adqa}，log独立。JSON身份往返、输出锁/fsync/checksum/partial备份/断点补缺/完整后复用原生成及身份冲突拒绝保持。ADQA完整raw可无ML/音频/权重CPU重评分。

最终完整离线CPU14/14通过、0skip，运行约272.5秒、源码稳定。真实小native32/224 LoRA/完整BPE及34111词表，非零LoRA对独立有效矩阵及真实训练decoder、eager/SDPA多长度六增量、真实960维15:5GQA与生产meta库存、实际schema7序列化/strict加载和错误route/rank/bank/冻结值拒绝，真实WAV前端/公开HF EOS-max100/观察无干扰及hook清理通过。三项实际reader/scorer/journal各1000/1000/3000合成cohort、原评分完整分母、各13条中断/partial补跑/完成续跑不重生成、输入/源码/checkpoint提交绑定拒绝、成功参考/差异拒绝、实际Bash链/单CPU加载/失败隔离/单卡资源和无ML预览通过。首轮max100测试夹具误用旧假分词器题末ID假设，修正真实BPE后全验通过，诊断历史保留。

真实本地ADQA3000验收约148.3秒通过，与原metadata、每段音频字节SHA/catalog及题面token摘要完全相同，11913非空候选五种解析全过/空槽无效/完整benchmark夹具及完成后续跑/原文CSV通过；夹具计数不是模型分数。另本地官方MMAU/MMAR各1000条metadata全原生分词及所有可能首题参考边界通过，含52音频/SEP的最大宽度178/245、ADQA311。MMAU此检查是metadata序，生产仍原Parquet物理序；本地未检查完整MMAU/MMAR音频或远程成功参考资产。原ADQA全音频解码审计已过，本次内容和前端未变。实际特征/encoder、原生产初始化准入、完整cohort生成、环境/vc/conda为明确夹具；未加载远程生产checkpoint/CUDA，不声明3090显存吞吐或真实分数PASS。沙箱拒读既有音频依赖时获准离线验收，无安装联网。

README/sync_files、validation/real_adqa/local_prompts/delivery报告交付。用户本地按新sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_singlepass_lora_eval_3090.sh all，或分别mmau/mmar/adqa，避免重复提交；check-args只预览、preflight-only仅CPU。最终evaluation_report PASS及rows_completed1000/1000/3000，官方reported_rows1000或ADQA total3000。RM本次仅前插，以下原全部字节保留并核验SHA。


## 2026-12-08：隔离交付Samsone356M L18～28完整序列三遍delta-reentry训练

按用户确认计划，从code/RSmol/samsone356m_s2_l18_28x3_delta_reentry_sigmoid0复制隔离新增samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0/及run_samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_3090.sh。Windows本地代码→GitHub→远程Linux权重/S2/音频/执行保持。381份母本及依赖LF来源摘要保护；原Suffix循环、单遍baseline、17层内双attention及已有评测/vendor不修改。未自动stage/commit/push、安装依赖、访问远程生产资产或提交GPU。RM仅前插，以下原1087547字节保持并核验SHA。

底层layers[0..16]单遍，layers[17..27]完整序列三遍，顶层layers[28..31]单遍，共54次完整block（Attention+FFN）及一次final norm。不分Prefix/Suffix，不冻结上下文潜状态、不保留Prefix KV、不拼接首遍Prefix；每个block均past_key_value=None/use_cache=False，三遍全部Q/K/V由当前完整状态重算。U1为完整底层输出，Y1=F_primary(U1)；t2/3为Delta=Yprev-Uprev，Unext=Uprev+sigmoid(beta_t)*RMSNorm(Linear(Delta))+e_t，再Yt=F_loop_t(Unext)。第三遍完整Y3直接进顶层，全部Audio/Question/Options/Answer参与回环，但仍标准因果，早token不能看后token。共享W单位阵/无bias、RMS gamma1 eps1e-5、两beta logits0/effective0.5、两e0和LoRA B0保持。音频encoder/projector每样本仍一次。

从原models/Samsone/samsone_356m_model_bf16.ckpt完整strict加载转FP32，32物理层/960/MLP2560/15:5GQA/原RoPE/34111词表/绑定embedding-head保持。全32层七投影primary LoRA16/alpha32/drop0，core11七投影另有独立loop_t2/t3 LoRA8/alpha16/drop.05，各遍独占对应bank。冻结原底座全部矩阵/norm、final norm、Whisper/pooler、SEP、embedding/head；projector全量含LayerNorm/drop.5及新增W/RMS/beta/e训练。可训练13887040=primary8683520+loop2984960+回环926400+projector1292160，初始所有state tensor及安装后CPU RNG与母本逐值相同，实际rank16/8的小几何也核验；不声称计算量或训练全过程dropout mask匹配。

封存s2_samsone_paths_filtered_v2原StrongAC直接答案＋AVQA/原S2 schema、选项序和问题答案一致性校验保持。直接复用完整原生post_audio_tokens/response_mask，不额外Question/Options offset切分；有效token和完整答案文本加单EOS0监督与母本相同。Collator改text_ids/text_lengths/response_mask，模型拼SEP/audio50/SEP/完整文本后统一右pad，无prefix_length参数。三遍复用相同原完整position_ids/RoPE，真实token位置连续、pad按mask累计；标准因果/pad key屏蔽、pad query仅自身dummy，每个block和回环入口及final norm后pad清零。真实流/批宽均≤500、禁止截断，不保留1000宽分段pad限制。完整34111词表监督前驱CE/其余label=-100、EOS/PAD同0按mask区分保持。

8×pdgpu-3090/64CPU/256G/1node、micro2×GA4×8=GBS64、2epochs/seed1234、全FP32/noAMP/TF32/GradScaler/activation checkpoint保持。projector无warmup从2e-5全程cosine到2e-6；所有其他可训练参数从1e-6、ceil5% warmup到1e-4、cosine到1e-5，对应4组完整曲线逐update与母本相同。AdamW(.9,.999)/eps1e-8、矩阵WD.01/norm-bias-beta-e WD0、归约后clip1、精确无补样无丢尾/空rank零贡献和半轮保存keep4保持。SoundFile各声道16k→mono→首30s或补480000→Whisper50及shared-first后台原字节tmpfs staging保持，CPU只seal/stat/tokens无全库解码或音频内容hash；全量+32GiB/更新边界切换/owner清理保持，前缀samsone_s2_fullseq_delta_356m_l18_28x3_。

独立route/output/index=samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1，log独立。schema9绑定完整序列/右pad/无cache/第三全输出合同，完整原模型/projector/三组LoRA/回环参数、具名AdamW/moments、LR/游标/各rank RNG及代码数据初始化环境身份。拒绝Suffix schema6及其他路线，不拿旧最终checkpoint改装续训；首次原发布初始化，恢复仅同路线同合同原outer root最新完整未完成checkpoint，metrics先备份后回退。loop_diagnostics_rank0_last_micro改整个有效序列的RMS与两遍delta/门控统计，sequence_width/valid_tokens/block_calls54/prefix_cache_layers0/use_cachefalse；rank0末micro诊断非全局平均。

完整离线CPU25/25通过、0skip，约338.3秒；另对增加显式各rank RNG断言的两进程恢复做专项复验，两种恢复位置均模型/AdamW逐tensor相同max_abs0、scheduler/游标及各rank Python/NumPy/Torch RNG一致。初始4项定向检查里模型公式/所有梯度、初始state/RNG、meta库存通过；数据测试错误期待接受不符合S2 schema的metadata被正确拒绝，仅修正测试保留准入强度，失败历史保留。独立有效矩阵七投影/RMS/RoPE/因果softmax/完整T3公式及所有可训练梯度、FP64回环、两beta与三bank作用、54全序列调用/无KV/原位置/一次norm、Audio/Question循环与全图梯度、batch-vs-single/pad扰动无效/未来gold无泄漏、真实960维15:5GQA/MLP2560/三bank/回环/projector反向、完整原BPE/答案EOS/音频一次/500边界、原schema/tokenizer身份、LR全曲线/尾批、schema9错route/bank/gate/frozen/LR/moments拒绝、CPU准入/Bash单次vc/失败零提交/owner清理通过。

真实小native32/Whisper4、完整原BPE和真实WAV前端，合成mel/S2、生产初始化准入和GPU/vc/conda为明确夹具；两个实际Gloo CPU进程跑生产trainer、两轮含空rank尾批。沙箱拒读已有SoundFile后获准沙箱外离线验收，无联网安装。未运行远程checkpoint/CUDA/NCCL/3090，不声明生产显存/吞吐/收敛/真实评分PASS。共享trainer除docstring外AST与母本一致、runtime/staging除新route/prefix外相同，复用初始化/CPU准入/native文本/完整配置BPE等LF相同，交付检查与报告随包。

README/sync_files与audit_reports/samsone356m_fullseq_delta_reentry_validation.json及delivery.json交付。用户本地按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_3090.sh。支持--check-args/--preflight-only，先CPU完整准入再一次vc；首次不传resume，正式结束须training_report PASS/TRAINING_PASS。后续生成评测需schema9与完整序列三遍专用恢复/缓存适配，旧Suffix评测器不能直接用。

## 2026-12-08：隔离交付Samsone356M指定17层内Suffix attention双遍与sigmoid(-2)门控训练

按用户确认计划，从code/RSmol/samsone356m_s2_singlepass_lora_baseline复制隔离新增samsone356m_s2_layer_attn2_suffix_kv_gate_m2/及run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh。仍Windows本地核心代码→GitHub→远程Linux权重/封存S2/音频/执行。427份母本及依赖来源LF摘要保护；原baseline、两条L18～28循环及已有评测/vendor不修改。未自动stage/commit/push、安装依赖或提交远程作业。RM仅前插，以下全部原1081561字节保留并核验SHA。

1-indexed选中10、13、14、15、17、18、19、22～31，共17层；0-indexed为9、12、13、14、16、17、18、21～30。每层先正常Z=X+Attention_primary(input_norm(X))；选中层仅将Zs再次过原冻结input RMSNorm和独立attn_t2 attention，固定本层第一次post-RoPE Prefix KV，Z2s=Zs+sigmoid(alpha_l)*A2s；拼接Zp/Z2s后才执行一次原post-attention RMSNorm与FFN残差。未选层正常单遍。整体49次attention/32次FFN/一次final norm；无回环投影、额外norm或step embedding。每个选中层独立[1,1,960]门控logit全-2，有效sigmoid约0.1192029；乘o_proj后尚未加残差的第二分支，避免输入残差重复相加。

从原models/Samsone/samsone_356m_model_bf16.ckpt完整strict加载逐值转FP32，保留32物理层/960/MLP2560/15:5GQA/原RoPE/34111词表/绑定embedding-head。全32层七投影q/k/v/o/gate/up/down都有primary LoRA16/alpha32/drop0；选中17层只有q/k/v/o额外attn_t2 LoRA8/alpha16/drop.05，FFN仅一组primary。所有LoRA A Kaiming/B0；先复现baseline primary参考抽样顺序，再fork CPU RNG安装新bank，primary及安装后全局CPU RNG与baseline逐值一致。冻结原全部底座矩阵、原norm、Whisper/pooler、SEP、embedding/head；projector全量训练含LayerNorm/drop.5。可训练10862400=primary8683520+第二attention870400+门控16320+projector1292160。门控初始非零，冻结attention分支从开始参与，不声称初始等于单遍。

Prefix为SEP/audio50/SEP/Question，Suffix为Options/cue/完整答案/EOS。沿用完整原生prompt一次BPE/offset边界与拼回核验，Prefix整体左pad/Suffix右pad。position_ids按有效mask累计排除左pad，第二遍直接切首遍[:,P:]及相同RoPE，物理cache_position仍P..L-1。每个选中层两个新单次更新容器，仅首遍Prefix KV以clone保持图和只读、不detach、不混入首遍Suffix、不跨层或forward复用；两次KV总长都L。标准Suffix因果/Prefix pad屏蔽、pad query dummy且输出清零，保留真实500/批宽1000不截断与完整答案文本加一次EOS0监督、无未来答案泄漏。

封存s2_samsone_paths_filtered_v2 StrongAC直接答案＋AVQA、8×pdgpu-3090/64CPU/256G/1node、micro2×GA4×8=GBS64、2epochs/seed1234、全FP32/noAMP/TF32/GradScaler/activation checkpoint保持。projector首次2e-5全程cosine至2e-6、无warmup；全部LoRA及门控首次1e-6、ceil5% warmup至1e-4、cosine至1e-5，逐update与baseline/原delta对应曲线一致。4个非空AdamW组projector/projector_no_decay/other/no_decay，矩阵WD.01，projector norm/bias和门控WD0，归约后clip1。原精确无补样无丢尾采样/空rank零贡献、完整答案CE、音频一次/原SoundFile前端、shared-first原字节tmpfs staging/全量+32GiB/owner清理保持。

独立route/output/index为samsone356m_s2_layer_attn2_suffix_kv_gate_m2_fp32_2epochs_gbs64_v1，log/tmpfs前缀独立。schema8完整模型/projector/两类LoRA/17门控、具名AdamW/moments、两曲线LR/游标/各rank RNG及代码数据初始化环境合同，拒绝baseline schema7和其他循环路线。首次原发布checkpoint重新训练，恢复仅同路线同合同原outer root最新完整未完成checkpoint，metrics先备份后回退。诊断layer_attention_diagnostics_rank0_last_micro记录49attention/32FFN、17层门控logit/sigmoid和第二输入/attention/门控更新的有效Suffix RMS。

最终完整离线CPU25/25通过、0skip，约253.3秒；首轮24项通过，调用计数测试把原生attention关键字输入当位置参数而报错，仅修正测试钩子后完整复验全部通过，失败历史保留。独立显式有效矩阵/qkv/RoPE/causal softmax/门控和七投影前向及全部可训练梯度对照通过；门控关闭原生32层/primary合并等价、初始开启分支参与、primary/state/RNG逐值对齐baseline、49attention/32FFN/一次final norm、Prefix KV梯度/只读/新容器/长度与原位置、二次输入残差/门控/FFN位置、batch-vs-single/无未来gold泄漏、真实960维15:5GQA/MLP2560/projector/gate反向与meta库存通过。完整答案EOS/音频一次、LR全曲线/精确尾批、坏schema/bank/gate shape/frozen/LR/moments拒绝、CPU无全库解码准入、实际Bash预览/一次vc/CPU失败零提交与owner清理通过。

两个真实Gloo CPU进程运行生产trainer，两轮含空rank尾批，连续/轮内/轮边界恢复最终全部模型与AdamW逐tensor相同，max_abs0；scheduler/游标及Python/NumPy/Torch各rank RNG一致。真实小native32/Whisper4、完整原BPE、真实WAV前端，合成mel/S2、初始生产checkpoint准入及GPU/vc/conda为明确夹具；沙箱拒读已有SoundFile/Git Bash信号管道后获准沙箱外离线验证，无安装联网。未读取远程生产checkpoint、运行CUDA/NCCL或真实3090，不声明生产显存吞吐收敛/评分通过。

README/sync_files及audit_reports/samsone356m_layer_attn2_validation.json和delivery.json随包。用户本地按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh。支持--check-args/--preflight-only；CPU完整准入后单次vc，正式结束须training_report PASS/TRAINING_PASS。后续生成评测需专用schema8与层内双attention缓存适配，不能直接套用旧schema7/6评测。

## 2026-12-08：依据真实ADQA全集审计修复三个checkpoint评测准入与v3评分

用户提供与远程同副本的C:\Xlance\assets\ADQA后，本地只读审计全部3000题/3000音频。metadata SHA256 ca7a2dc2eed6eeb7c5de5d59d23e6612252e590b06170531e3befbf25f410ad3；初始审计及逐音频内容摘要保留在audit_reports/adqa_local_20261208/，未改原数据。此前合成数据验收未覆盖真实空槽/音名/Unicode边界，导致先第17行、再第371行失败；这两次均发生在共同CPU准入、零vc，无生成结果。

修复samsone356m_adqa_eval/data.py、scoring.py及准入错误上报：2～5原始字符串槽且至少2槽非空，保留空槽/重复/原顺序/额外metadata/完整3000分母。eval_0371仍a空、b Entered、c Did not enter，选中空槽计无效而非整批抛异常；75题重复候选及4题重复GT继续按同文组处理。metadata、音频身份、原生prompt各阶段扫描全集并汇总物理行号/ID/原因到admission_errors，共同数据失败不提交任何GPU。

统一评分版本adqa_choice_exact_text_or_explicit_label_v3，三个模型共用：完整原候选正文优先，正确处理eval_0416的D及eval_1880的G；仅将完整原生规范化候选别名唯一映射回原正文，同文重复槽可共存，不同原正文别名碰撞拒绝。只规范化候选，不通过删除任意输出符号“修正”未知答案；标签正文冲突/多答/解释/空答仍计错。解析不读取GT，CSV保留原Unicode候选。50题音标/弯引号的可见正文现可正确解析，不改prompt/生成，也不冒称调用官方评分脚本。

完整离线CPU回归34/34通过、0skip。真实全集验收与初始metadata、每段音频SHA和catalog完全一致；三模型无参数对象调用真实原生函数及完整BPE均通过3000题，prompt宽67～311、共同token摘要一致，delta完整切分通过。11913非空选项各验证原文/原生别名/显式标签/标签正文/标签别名，全部通过；空槽保持原编号并无效。三个实际benchmark控制流各完整3000题且完成后续跑不重新生成，CSV/无效答案/完整分母通过；生成回复、环境和权重为明确夹具，其计数不是模型准确率。初始3000音频完整SoundFile/16k/mono/30秒处理已通过，音频代码与内容未变。

513份共享来源原字节保持；本包原模型构造/生成、身份及vc资源命令AST保持。三个指定checkpoint及后端不变，均每项pdgpu-3090/1GPU/8CPU/32G/单节点，FP32/batch1/seed1234/noAMP/TF32off/greedy/cache/max100等MMAR协议不变。未安装依赖、联网、加载远程生产checkpoint、运行CUDA或提交作业，不声明生产分数/显存/吞吐通过。

README、sync_files、完整回归/真实全集/保留性/delivery报告同步。用户本地审阅sync清单后自行git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_adqa_eval_3090.sh all；或分别target delta_reentry_sigmoid0/full/original。若另有旧版真实输出须换新output-root，不能混合源码和policy身份。RM本次仅前插，保留此前全部1078383字节并核验摘要。


## 2026-12-08：隔离交付原发布Samsone356M的ADQA听觉专家头分析，BF16单卡3090


按用户已确认计划从code/RSmol/samsone356m_mmar_audio_specialist_heads复制隔离新增samsone356m_adqa_audio_specialist_heads/及run_samsone356m_adqa_audio_specialist_heads_3090.sh。本包未修改原MMAR分析、已有三checkpoint ADQA完整生成评测及共享训练/vendor；工作期间另一项工作修复ADQA完整评测重复候选，交付检查单独记录其5份外部变更并原样保留，本包不依赖其评分模块。仍Windows本地核心代码→GitHub→远程Linux权重/数据/执行。本代理未自动stage/commit/push、安装依赖、读取远程资产或提交GPU作业。runtime/storage/admission文本与母本一致，原生prompt及Pearson/TopK/signed score/AUC/重采样核心函数AST保持。

只使用原发布models/Samsone/samsone_356m_model_bf16.ckpt，原完整strict构造器逐值FP32加载核验再BF16驻留和前向，32物理层/960/15:5GQA/34111词表/绑定embedding-head，全部frozen/eval/inference_mode/batch1/无AMP或TF32/seed1234。单pdgpu-3090/1GPU/8CPU/32G/1node/单进程，原镜像和mellow_c8204d8。原题+原序选项经原生规范化后精确追加空格answer冒号空格，无reply-only/Eureka模板/EOT/固定256补齐；采集的是最后空格token query对audio1..50的质量，不是冒号。原生SDPA/2D输入mask不改写，BF16 Q/K+真实RoPE在FP32重建最后行，不存S×S、不回写模型。

默认data/ADQA/eval.jsonl，要求完整3000原始JSONL及唯一ID；读取id/audio_path/question_text/answer/multi_choice，支持2～5原槽，全部额外metadata原样保留。JSONL/字段/ID/路径越界/缺失空音频等结构资产错误停止。GT沿用filter_unmatched_gt_v1，保留合法两选项、空槽原编号和非GT重复干扰项；例如None/None/Unreleased stop/Fully released在GT唯一时保留。只排除GT无法唯一映射有效原槽的题，完整原始行/物理行号/原因落盘，实际M重新计算、不补抽或按模型表现筛题。未直接调用ADQA完整生成评测的全选项去重验证、全音频hash、FP32后端或正文解析评分。

音频路径直接相对ADQA根拼接，保留eval_audios前缀，不重复拼接。逐题清单只存解析后的dataset-relative路径，另绑定规范化dataset_root和metadata摘要；推理时才解析真实挂载绝对路径，已知两home别名严格边界规范化。即使使用同一外部metadata，切换dataset root也拒绝混用。CPU只metadata和必要路径/非空检查，无全库解码或音频内容SHA；同路径音频内容改动不在身份保证范围。完整BPE/配置/checkpoint/源码身份、JSON往返、差异字段旁路和旧owner/manifest保留。

按dataset-relative录音路径整组、seed1234、有效选项数2/3/4/5及总量平衡约60%校准/40%验证；若M3000且录音独立则1800/1200，实际按组。没有MMAR四层级假分类；报告choice_count、slot_count、校准长度分位诊断，原metadata明确有category/source字符串才额外报告覆盖和分组，超过100不同值不展开。每题原音频与保留其mask的匹配零波形各一次同前端/Whisper50/projector prefill，主体2M次（3000则6000），只用原音频校准数据选480头，主K20及K10/30按abs(rho)全局排名、保留负相关。冻结后独立验证AUC/1000随机头/静音改变组，校准和验证录音组各2000bootstrap；层统计全32、主表32行/多K96行，不预设Top-M或连续区间，采集完成与科学支持分开。

完整离线CPU20/20通过、0skip，最终完整约69.6秒。真实native32/960/15:5 BF16（测试MLP缩小）、Whisper4/384（测试FFN缩小）、完整官方BPE和真实立体声WAV前端/匹配静音，独立QK/RoPE/GQA/eager及只读hooks/清理通过；3000合成JSONL保留重复干扰/排除重复GT及未知GT、2998实际有效、空槽、路径/坏行/错覆盖/全无GT、无音频hash、数据根真变拒绝和相对路径运行期解析通过。相同观测与MMAR母本rho/TopK/层表/随机对照一致；holdout无泄漏/退化统计、实际提取控制流中断恢复/完成后零新增、fresh无Torch统计、Bash链/预览和零或单次vc均通过。独立纯CPU3000×480默认2000bootstrap/1000随机负载约18.46秒通过，1800/1200且不导入Torch，非生产GPU耗时。沙箱拒读已有Pillow后获准沙箱外离线测试，无联网安装；真实ADQA/权重/CUDA/3090/vc未运行，GPU/model/vc编排为明确夹具，不声明真实分数或显存吞吐PASS。

默认输出outputs/RSmol/samsone356m_adqa_audio_specialist_heads_bf16_1gpu3090_v1，manifest独立于output，log独立。CPU完整准入后一次vc，GPU复核身份，逐完整pair fsync/checksum/输出锁，partial先备份，坏完整行或错身份拒绝；同命令只补缺失，完成后自动统计绘图。CPU analyze不读取原始数据或模型且不导入Torch，统计参数/源码变更使用独立analysis-id。

README/sync_files及validation/default_statistics/delivery报告交付。用户本地按sync清单审阅git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_adqa_audio_specialist_heads_3090.sh；支持--check-args/--preflight-only，CPU重算bash code/RSmol/samsone356m_adqa_audio_specialist_heads/run.sh analyze。最终读取extraction_report的EXTRACTION_PASS与实际M覆盖、analysis_report的ANALYSIS_COMPLETE及独立scientific_status。ADQA来源包含MMAR，只做描述性两集排名比较，不冒称完全独立泛化。RM本次仅前插，以下所有原字节保留并核验SHA。

## 2026-12-08：修复ADQA原始重复候选被准入拒绝及重复答案位置评分

用户远程运行三个ADQA3090任务时，共同CPU准入在eval.jsonl第17行duplicate/ambiguous normalized choices失败，三项vc_attempted=false，未提交GPU。核对公开Harland/ADQA-Bench，eval_0017确有原序None/None/Unreleased stop/Fully released、GT Fully released；原唯一选项硬校验不符合数据事实。

修复data.py允许重复原候选，保留全部3000题、原选项位置/文本/顺序及prompt，不去重/过滤/改GT；GT须至少对应一个候选正文。dataset_audit增加重复行数和具体ID/位置组。评分解析同步支持同规范化正文的多位置候选，policy升级adqa_choice_exact_text_or_explicit_label_v2：正文回复保存全部choice_indices，不虚构唯一index；标签保留所选实际位置，标签正文比较按同文内容而非第一个index。评分按解析答案正文与GT正文比较，保存全部gold_choice_indices；GT仍不参与parse，冲突/未知/空答保持计错，分母3000不变。

本轮11/11定向离线CPU检查通过、0skip，运行期间源码保持。覆盖原第17题重复干扰项、重复正确答案、大小写空白同文、两重复标签均正确/独立正文多位置、冲突仍拒绝；三个3000合成完整评分和完成后续跑不重生成通过。既有25项完整模型/缓存/评分和5项3090资源证据保留，本次未重跑模型数值部分；交付检查确认模型/后端/推理/资源等未受本修复改变。现有SoundFile被沙箱拒读后获准离线沙箱外验证，无安装联网或远程资产读取/提交。

保持三个模型每项pdgpu-3090/1GPU/8CPU/32G/单节点。首次远程失败未生成数据，用户同步后仍执行bash code/RSmol/run_samsone356m_adqa_eval_3090.sh all。README、sync_files及validation/delivery报告同步；不自动stage/commit/push。原RM全部字节仅前插保留。


## 2026-12-08：三个Samsone356M ADQA评测任务统一改为每项单张3090

用户要求三个ADQA模型（delta step8526、full step12789、原发布356M）全部改为每项pdgpu-3090/1GPU，8CPU/32G/1node保持。新增run_samsone356m_adqa_eval_3090.sh为明确入口；旧_4090.sh兼容入口调用同一提交器，也只申请单张3090。all共申请3张卡。checkpoint注册、FP32推理、ADQA3000、评分、输出和恢复规则保持。

同步README、资源断言、双入口Bash检查、source identity和sync清单。5/5定向资源/入口/协议/独立提交/来源保留检查通过、0skip；旧25/25完整CPU数值与评分验证保留为历史证据，本次未重跑模型数值套件。交付检查重构原submit/arguments/兼容入口字节摘要，确认生产改动限于队列和入口身份，其他模型/数据/评分文件摘要相同。原RM全部字节前插保留。

本地按code/RSmol/samsone356m_adqa_eval/sync_files.txt审阅git add/commit/push；远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_adqa_eval_3090.sh all，或分别target delta_reentry_sigmoid0/full/original。未自动stage/commit/push、安装依赖或提交GPU；未运行真实3090，不声明显存吞吐或远程分数通过。


## 2026-12-08：交付Samsone356M delta/full/原发布三个checkpoint的ADQA3000完整评测

按用户批准计划隔离新增code/RSmol/samsone356m_adqa_eval/与run_samsone356m_adqa_eval_4090.sh。注册delta_reentry_sigmoid0/schema6/step8526/formal_20261207_225158600335252、full/schema1/step12789/formal_20261203_171653358432114及原models/Samsone/samsone_356m_model_bf16.ckpt，各ADQA eval3000，共三项，不搜索latest。Windows本地代码→GitHub→远程Linux权重/数据/音频/执行；未自动stage/commit/push、安装依赖或提交作业。513份既有源码/依赖/报告原字节保持。

delta/full分别直接调用既有samsone356m_suffix_kv_eval.runtime与samsone356m_s2_eval.runtime的对应model分支；original调用samsone356m_eval.runtime，原发布BF16逐值转FP32。保留训练checkpoint严格schema/route/recipe/geometry/实际step/完成游标[2,0]或[3,0]/初始化SHA/完整state/frozen checksum/绑定embedding-head校验，只加载模型，不恢复optimizer/scheduler/RNG或扫描S2。checkpoint加载和SHA期间检查文件变化，历史训练代码摘要仅溯源。delta原54逻辑位置/固定首遍Prefix KV/三独立Suffix历史/原增量回环公式和全部学得模块保持；full/original为32层单遍native cache。

默认data/ADQA/eval.jsonl，要求完整3000题/唯一ID、id/audio_path/question_text/answer/multi_choice，支持2～5原序选项；保留原行序与全部额外metadata。GT必须唯一对应候选，重复空选项/坏字段/行数/路径越界/缺空音频明确失败，不过滤补抽。audio_path相对于ADQA根，保留eval_audios前缀，不重复拼接。CPU只读metadata及音频原字节SHA/长度身份，不解码全库。catalog持久化相对路径，避免login/GPU挂载别名不同误判；当题实际路径独立resolve并核对内容。all只准备一次共用catalog，各模型一次CPU完整加载和全3000原生prompt准入；相同catalog和prompt token摘要传计算节点复核，不要求首次ADQA已有成功参考结果。

推理与MMAR相同：FP32/batch1/eval/inference_mode/seed1234/无AMP或TF32、SoundFile各声道16k后mono/首30s或补480000/Whisper50及两个learned SEP、原固定Question+a)..e)选项序及Samsone规范化/精确 answer: 、无题后EOT/固定256padding/额外reply-only或chat指令、HF greedy单beam/cache/max100/EOS0/原decode-strip。GT不传generate；正常每题音频编码投影一次。首题仍prefill+两增量对完整重算atol/rtol1e-4和top1相同，并比较有无观察的完整token/text/prefix；原后端逐步层/cache/finite及异常清理保持。delta沿用Question/Options完整BPE offset边界和参考decoder1000宽保护，不套训练500上限或截断评测。

独立本地Top1评分版本adqa_choice_exact_text_or_explicit_label_v1遵循公开ADQA选项正文规则，不冒称运行官方脚本，也不使用MMAR词集合匹配。原始回复/IDs原样journal；解析仅response和choices，不读GT，接受strip/casefold/空白归一后的完整候选、独立a～e标签、或一致的标签加完整正文。标点保留、无模糊子串/语义匹配；标签正文冲突/字母歧义/多答/额外解释/未知/空答均计错，固定3000分母。predictions保存原文/解析原因/GT/正确性，CSV为question,answer原候选正文；无效输出保留空answer并csv_submission_ready=false，绝不按GT/随机补选项。报告正确数/百分比/解析与空答统计及2～5选项分组，无官方字段不编造MMAR分类。

三个独立pdgpu-4090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1；all共申请3卡，或target delta_reentry_sigmoid0/full/original分别提交。共同数据失败零vc，模型/提交失败独立记录继续其它目标。check-args无ML/资产/提交，preflight-only只CPU；CPU score只读完整保存结果/身份/checksum，不需音频权重或ML依赖，写rescore_<policy>子目录。默认输出outputs/RSmol/samsone356m_adqa_eval_fp32_v1/model/run/step/adqa，原发布为original/released/released/adqa；log/samsone356m_adqa_eval独立。沿用逐题fsync/checksum/输出锁/身份拒绝/partial先备份/同命令补缺，完整3000后不再生成，只重新准入评分。PASS只代表完整有效流程；分数和CSV有效性单独报告。

最终完整离线CPU25/25通过、0skip，生产代码/入口运行前后和交付摘要相同。真实小native32/学得delta54、完整官方BPE与34111head、真实WAV前端/HF generate/三个后端对原MMAR生成和cache完整重算、EOS/max100/异常清理、实际schema1/6及BF16原发布加载/错误schema-route-recipe-frozen拒绝、三模型prompt token一致/无gold输入通过。三个3000合成JSONL真实解析/60%固定参考/空答和冲突完整分母、各13+2987中断及partial补跑、完整续跑不生成、坏行/progress/身份/提交catalog-token变拒绝、跨挂载根目录相同内容catalog一致、实际Bash参数链/每模型一次CPU/失败独立/无ML预览及CPU重评通过。开发期验证和诊断记录保留在audit_reports/samsone356m_adqa_eval_validation.json，不将未稳定源码运行作为最终证据。

沙箱拒读现有SoundFile后获准沙箱外离线验证，无联网安装；测试仅本地已有依赖，torchaudio ABI适配仅测试进程。音频features/encoder、原生产初始化准入、环境、vc/conda是明确夹具；未读取远程ADQA或生产checkpoint/CUDA，不声明真实分数/显存/吞吐通过。README/sync_files/validation/delivery随包交付；用户本地审阅清单git add/commit/push，远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_adqa_eval_4090.sh all。最终须evaluation_report PASS、rows_completed3000、scoring PASS/total3000。RM仅前插，原全部字节保持并核验SHA。


## 2026-12-08：交付原发布Samsone356M在MMAR上的BF16单卡听觉专家头定位


按用户修订后的最终计划，隔离新增code/RSmol/samsone356m_mmar_audio_specialist_heads/与run_samsone356m_mmar_audio_specialist_heads_3090.sh。仍本地Windows核心代码→GitHub→远程Linux权重/数据/执行；未自动stage/commit/push、安装依赖、访问服务器或提交GPU作业。原训练、eval、tracing、attention knockout及共享vendor保持。

只使用原发布models/Samsone/samsone_356m_model_bf16.ckpt，复用原356M模型构造器完整strict加载并逐值FP32核验，再BF16驻留和前向；32物理层/960/15:5GQA/34111词表与embedding-head绑定，全部frozen/eval/inference_mode/batch1/noAMP/TF32off/seed1234。单卡pdgpu-3090/8CPU/32G/1node/单进程，原镜像与mellow_c8204d8；不用torchrun或训练DDP。CPU准入后一次vc，GPU重新核对相同来源身份。

用户明确本次是Samsone356M原生题面：原问题＋原序a)/b)选项，保持空槽，经原生lowercase/ASCII等规范化后精确追加空格answer冒号空格。没有Reply only with the correct option letter附加句、Eureka聊天模板、题面EOT或固定256补齐；未直接复用会添加指令的KO spans.build。SoundFile各声道16k后mono/首30s或补480000/Whisper50/两SEP/动态文本保持，裸小写合法单token标签next-logit argmax，仅为本实验正确性标签，不冒称官方自由生成MMAR分数。

参考arXiv2603.06854 §3/4.1定位方法：480=32×15个query头，最后prompt query对audio位置1..50的注意力总质量，与calibration原音频正确性计算Pearson rho，按abs(rho)全局TopK，主K20、K10/30敏感性，负相关保留。原生2D输入mask/SDPA不改写；只读Q/K+真实RoPE重建最终query行，FP32 softmax覆盖全部可见keys，观测值不回写BF16模型，不开output_attentions切后端、不存S×S矩阵。层计数n及n/15、n/K、正负数量、相关强度和稳定性全部32层输出，主表32行/多K表96行，不预设连续区间或Top-M层数。

MMAR先完整1000来源/四类43/404/412/141审计，沿用filter_unmatched_gt_v1仅排除GT无法唯一匹配合法原槽的题，合法两选项保留，完整排除记录落盘；实际M重新审计，不硬编码历史995。不用旧tracing筛选子集。按canonical音频路径整组seed1234，尽量平衡四类与总数的60%校准/40%验证，IDs先封存；两home挂载别名边界规范化。无逐音频内容SHA预扫描，身份保证范围为canonical路径。metadata/scorer/完整配置BPE/模型/源码校验与JSON往返身份保持，真差异旁路保存具体字段。

每题原音频/匹配静音各一次无cache prefill，静音在该题mono/crop/pad后波形置零且保留原mask，经同特征提取/Whisper/pooler/projector，不清零audio embeddings。主体2M次，首未完成题少量observer/repeat诊断；跨路径数值只记录，不设硬门槛，正式非有限值/shape/布局/层轨迹/参数绑定异常仍停止。逐完整pair校验和fsync，partial先备份、坏完整行/错身份拒绝，同命令只补缺失；全部完成可CPU独立重算且不导入Torch/读原音频权重。

冻结校准头与signed rho后，在独立验证集计算论文听觉分数/AUC，对1000组同K随机有效头；比较原音频与静音预测改变/不变组，类别/校准长度分位诊断。校准录音组bootstrap2000次重选头，验证录音组bootstrap2000次估计AUC/差值区间，保存有效次数、头/层频率、计数区间/Jaccard。采集EXTRACTION_PASS、统计ANALYSIS_COMPLETE和科学SUPPORTED_ON_HOLDOUT/NOT_ESTABLISHED分开；后者按预设AUC高于随机p95且改变组均值更高判断，不当因果证明。常量头/单类别/分母0不伪造结果或凑K。

最终完整离线CPU14/14通过、0skip。真实native32/960/15:5 BF16（测试MLP缩小）、真实Whisper4/384（测试FFN缩小）、完整BPE、真实立体声8k WAV与原生前端/匹配静音；独立完整QK/RoPE/GQA/eager参考、只读输出/异常hook清理、全1000合成MMAR/GT/无音频hash/分组、负相关/holdout无泄漏/常量退化、实际提取控制流中断恢复及完成后零新增、fresh统计进程不导入Torch、真实Bash预览/帮助/零或单次vc夹具通过。补充1000题×480头、2000bootstrap/1000随机组默认统计CPU负载通过，约4.09秒；不代表实际GPU耗时。复验曾发现常量0.2的舍入伪方差，改为显式取值范围检查而非任意方差阈值，定向及完整复验通过，历史失败保留。Pillow已有依赖被沙箱拒读后获准沙箱外离线验证，无安装联网；未加载远程生产checkpoint/CUDA，不声明生产分数或3090通过。

README、sync_files及独立validation/default_statistics/delivery报告交付。用户本地按sync清单审阅git add/commit/push；远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_mmar_audio_specialist_heads_3090.sh。支持--check-args/--preflight-only；默认输出outputs/RSmol/samsone356m_mmar_audio_specialist_heads_bf16_1gpu3090_v1，分析完成自动绘图，CPU重算bash code/RSmol/samsone356m_mmar_audio_specialist_heads/run.sh analyze。RM仅前插，以下全部原字节保留并核验SHA。

## 2026-12-08：交付Samsone356M S2全32层单遍primary LoRA baseline，8×3090/GBS64/2epochs

按用户确认方案从samsone356m_s2_l18_28x3_delta_reentry_sigmoid0复制隔离新增code/RSmol/samsone356m_s2_singlepass_lora_baseline/和run_samsone356m_s2_singlepass_lora_baseline_3090.sh。396份原路线/依赖/已有suffix评测来源LF摘要保持，10份初始化/数据/native文本/完整配置BPE等复用文件LF相同。原两循环路线、已有四项eval及共享vendor保持。仍Windows本地核心代码→GitHub→远程Linux权重/数据/执行，未自动stage/commit/push、安装依赖、访问或提交/取消远程作业。RM仅前插，写入前全部字节完整保留并核验。

固定strict完整加载models/Samsone/samsone_356m_model_bf16.ckpt转FP32后安装LoRA，保持32不同物理层/960维/MLP2560/15:5GQA/原RoPE/34111裁剪词表/绑定embedding-head。全序列仅顺序layers0..31一次、32次block/一次final norm；无循环/Prefix KV/loop_t2/t3/回环W或norm/e/beta/出口门控，模型state与optimizer中不保留未用循环参数。每层七投影q/k/v/o/gate/up/down仅一组primary LoRA16/alpha32/scale2/drop0，A Kaiming/B0；冻结原32层全部基础矩阵/norm、final norm、Whisper/pooler、SEP、embedding/绑定head，原projector全部可训练含LayerNorm并保持dropout0.5。原Parameter对象/physical layer_idx/tie保持。可训练9975680=LoRA8683520+projector1292160。该对照同时减少循环计算与新增参数，不称参数量匹配对照或单独分离两种因素。

为确保初始primary A/B逐值相同，CPU安装显式用临时张量复现delta源模型共享Linear构造及每个core primary之后两loop A的Kaiming随机数消耗；临时张量立即释放，不注册模块/Parameter/buffer，不进入forward/optimizer/checkpoint。参考rank8只用于初始化顺序，正式模型不含loop bank。独立构造核对小native32两路线全部baseline state/primary摘要/安装后CPU RNG逐值相同，实际rank16/8也通过。构建audit记录primary_initialization_sha256。训练seed与样本序相同，但两种forward随机运算数量不同，不宣称全过程dropout掩码相同。

S2仍只读data/Mizar/s2_samsone_paths_filtered_v2封存StrongAC直接答案＋AVQA，保留原过滤、录音映射、原规范化/选项序/精确answer cue/完整答案＋一次EOS0，不加CoT库或补行。复用完整prompt一次BPE/offset精确Question-Options分界及拼回IDs核验；Prefix整体左填充/Suffix右填充保持比较输入一致，单遍始终处理全序列。所有32层原position_ids按有效mask累计位置、排除左pad；标准因果/pad key屏蔽、pad query自身dummy且每层输出归零，无双向Options。真实流500和填充批宽1000分别保护，不截断。head仅受监督前驱位置全34111词表CE，完整答案/EOS监督，其余label=-100；EOS/PAD同0按mask区分。micro监督token mean→实际GA mean→活跃rank mean，尾批无补样/丢弃、空rank零贡献。

8×pdgpu-3090/64CPU/256G/1node，micro2×GA4×8=GBS64、2epochs/seed1234，原镜像/mellow_c8204d8/Transformers4.54.1。全FP32参数/前向/梯度/AdamW moments，禁AMP/TF32/GradScaler/cache/activation checkpoint。LoRA完整曲线与delta源other组逐update相同：首次1e-6、ceil5% warmup到1e-4、cosine至最后1e-5；projector首次2e-5全程cosine至最后2e-6、无warmup。AdamW(.9,.999)/eps1e-8，矩阵WD.01、projector norm/bias WD0，归约后全可训练clip1。因baseline没有新增norm/gate，优化器只设3个非空组projector/projector_no_decay/other，不保留空no_decay组，共享唯一入组且冻结原值排除。N按seal实际计算；若272824则4263步/轮、总8526/warmup427/尾56，半轮保存2132/4263/6395/8526、keep4。

SoundFile各声道16k→mono→首30s或右补480000→原Whisper50，音频每条一次编码/投影；CPU准入只seal/stat/tokens，不全库解码或音频内容哈希。原shared-first后台去重原字节tmpfs staging/全量+32GiB余量/全部完成后更新边界切换/producer回收后owner清理保持，新前缀samsone_s2_singlepass_lora_356m_。metrics记录实际3组LR、全rank聚合loss和clip前gradient_l2，singlepass_diagnostics_rank0_last_micro为rank0最后micro的32层/一次norm及仅有效Suffix输出RMS，不沿用循环门控诊断字段。

新route/output/index为samsone356m_s2_singlepass_lora_baseline_fp32_2epochs_gbs64_v1，formal_<timestamp>/formal，log独立。schema7完整原模型/projector/32层primary LoRA、具名AdamW/moments、两条LR/游标/各rank RNG及代码/数据/初始化/配置BPE/环境合同，绑定单遍和初始化RNG策略。拒绝schema6循环/schema5 alpha路线、错rank/LR/游标、缺/额外bank/gate、坏moments/冻结值/tie。首次原发布权重重新训练，不用循环最终checkpoint初始化或resume。仅同路线同合同原outer root最新完整未完成checkpoint恢复；metrics先备份后回退。最终两轮精确覆盖[2,0]、冻结值保持、完整checkpoint重读一致/staging完成才training_report PASS/TRAINING_PASS。

完整离线CPU22/22通过、0skip、测试约181.2秒，报告audit_reports/samsone356m_singlepass_lora_validation.json。真实小native32/Whisper4、完整BPE/真实WAV前端；primary初始化和原state/RNG对齐delta参考、原生B0单遍eager/SDPA等价、已学习LoRA有效矩阵合并对原生32层、独立显式七投影/qkv→RoPE→因果softmax全输出与全部梯度、32次全序列/一次norm/无cache/原position及有效token诊断、首步B/projector与后续A学习/冻结原值、batch与单条/无未来gold泄漏/922宽真实≤500组装、完整答案EOS/音频一次、完整配置和同词表错BPE拒绝、生产meta库存、实际960维15:5GQA七LoRA/projector反向、全部8526步LR对源曲线/尾批精确覆盖、schema7完整序列化与错误合同拒绝、CPU stat-only准入及实际Bash预览/一次vc/CPU失败零提交/异常owner清理、staging原字节保持通过。

两个真实CPU Gloo进程用显式小几何跑生产trainer两轮和尾部空rank，连续、轮内和轮边界完整恢复最终全部模型/AdamW逐tensor相同，max_abs0；scheduler/游标/各rank Python/NumPy/Torch RNG一致。模型几何、合成mel/S2、初始生产checkpoint准入及vc/conda/GPU是明确夹具；本地Py3.13/Torch2.15CPU/TF4.54.1与测试专用音频ABI适配不进生产。首轮沙箱拒读既有SoundFile后获准离线沙箱外验证，无安装联网；完整测试首轮全部通过。未读取生产checkpoint或运行CUDA/NCCL/3090，不声明实际显存、吞吐、收敛、真实评分通过。

17份Python3.10语法、两Bash入口/README三块Bash、413同步路径存在未忽略、396来源LF/10复用文件保持、LF/空白/diff交付检查通过。README/sync_files和audit_reports/samsone356m_singlepass_lora_delivery.json保存配方/初始化对照口径/模型摘要/同步/提交/完整恢复。用户本地按code/RSmol/samsone356m_s2_singlepass_lora_baseline/sync_files.txt审阅git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_singlepass_lora_baseline_3090.sh。支持check-args/preflight-only，入口先CPU完整准入后一次vc；首次不传resume，恢复传原outer_root/formal/checkpoints/model--step-STEP.ckpt。后续评测需为baseline schema7注册加载，不能直接套schema6循环注册。


## 2026-12-08：交付Samsone356M两条L18～28 Suffix三遍最终step8526的MMAU/MMAR评测

按用户确认计划隔离新增code/RSmol/samsone356m_suffix_kv_eval/及run_samsone356m_suffix_kv_eval_4090.sh。精确注册delta_reentry_sigmoid0/schema6/formal_20261207_225158600335252与suffix_kv_lora/schema5/formal_20261207_153305552219468，均为原route下formal/checkpoints/model--step-8526.ckpt；分别MMAU test-mini1000/MMAR1000，共四项，不扫描latest。Windows本地代码→GitHub→远程Linux资产和执行；未自动stage/commit/push、安装依赖或提交远程作业。492份母本、训练和依赖原字节摘要保持。

先strict原发布Samsone356M转FP32、安装对应原训练结构、strict覆盖完整训练state，再仅适配推理cache。核对注册schema/route/AdapterConfig及精确公式/两轮recipe/按实际N重算geometry/8526及最终[2,0]/合同自身checksum/初始化SHA/全部state键形状类型有限值/冻结值与checksum/embedding-head三别名和Parameter绑定/加载后逐值相同。历史训练源码SHA及S2 seal仅溯源；不读取训练全库或恢复optimizer/scheduler/RNG。checkpoint加载及SHA期间检测文件变化。

P为SEP/audio50/SEP/Question，推理S仅原序Options/精确answer cue/已生成token；无gold输入。完整原生prompt一次BPE，按question字段和offset确定边界，拼回ID与原公开API相同，Question内a)不误切。CPU逐题预检split/长度，坏边界或跨token明确失败，不截断过滤。首题原训练decoder的+2-token完整重算参考沿用其1000批宽保护，不新增训练500-token准入；记录具体题号。

32物理层、54次block；L1～17一次，L18～28首遍完整primary，第二/三遍只Suffix各loop_t2/t3，L29～32及final norm一次。每题cache经HF标准past_key_values携带split，32个primary槽和22个独立Suffix槽；后者只保存本遍Suffix历史，并共同引用首遍11层只读已RoPE Prefix KV，attention时拼接。原physical layer_idx和Parameter保持，各pass复用原global RoPE位置，后续新token逐54逻辑位置增量；音频每题编码/投影一次。delta直接复用原U+sigmoid(beta)*RMSNorm(W*(S-U))+e、保存上一U/S、直接S3；suffix复用原S+W*RMSNorm(S)+e及S1+raw_alpha*(S3-S1)，使用全部学得参数，不重置初始化值或改变alpha范围。

评测外层沿用原LoopedQwen/原生FP32协议：batch1/eval/inference_mode/无AMP或TF32/seed1234、SoundFile各声道16k后mono/首30s或补480000/Whisper50/两SEP、原题和选项顺序/原规范化/精确 answer: 、题后无EOT或固定256padding、HF greedy单beam/cache/max100/EOS0、原decode/strip，生成原文直接原官方evaluation.py。MMAU Parquet物理顺序/官方ID/WAV优先bytes回退，MMAR metadata原序/空槽编号保持；空答计1000分母，不跳题。复用成功原生1000题reference的题面/选项/prompt/实际音频内容身份及metadata/scorer/协议核对，默认原134M FP32，可显式原356M成功reference-root。

首题prefill+两增量对未改训练decoder完整重算，保持atol/rtol1e-4及top1一致并保存max差异；另核对有无观察完整生成ID/原文/prefix/token。正式每步审计54层/三互斥bank/两reentry/一次norm/有效KV长度和Prefix来源/有限FP32 logits；异常finally清理hook和bank。逐题fsync/checksum、输出锁/身份拒绝/partial备份和同命令补缺沿用；完整1000后不重新生成，只重新准入及官方评分。

两模型各两项、每项pdgpu-4090/1GPU/8CPU/32G/单节点、原镜像/mellow_c8204d8/TF4.54.1，四项同时申请4卡。参考_3090旧入口实际也为4090，此次明确新入口_4090。all默认四项；--model delta_reentry_sigmoid0或suffix_kv_lora各两项，mmau/mmar加单模型各一项。每模型CPU完整加载一次，再分别任务准入后vc；失败独立记录并继续其它任务。check-args无Torch/资产/提交，preflight-only只CPU。输出根samsone356m_suffix_kv_eval_fp32_step8526_v1/model/run/step-8526/benchmark，log/samsone356m_suffix_kv_eval独立。

完整离线CPU21/21通过、0skip。真实小native32/eager和SDPA/非零LoRA及非平凡W/norm/beta/alpha、多长度6步增量和分块对原训练完整重算；Prefix只读/三Suffix独立、实际bank/RoPE/仅Suffix形状、因果与各学得参数影响、完整官方BPE/34111head/真实WAV前端/HF公开生成/EOS及max100/异常清理、生产meta库存及真实960维15:5GQA/cache通过。真实schema5/6序列化及错route/公式/配置/游标/geometry/frozen/tie/dtype拒绝、恢复再cache顺序和冻结保持、4×1000合成题原官方scorer/空答分母/完整续跑、两路线13+987 partial恢复/参考音频冲突、JSON身份round-trip、实际Bash四任务参数/无资产无Torch预览、CPU每模型一次/失败零vc及其它任务独立继续通过。

首轮21项19过，2个公开生成夹具缺正式构造器的EOS/PAD绑定；补齐测试夹具并明确真实BPE下max100的非EOS tied-head构造后定向2/2及最终完整21/21通过，历史失败保留在audit_reports/samsone356m_suffix_kv_eval_validation.json。生产模型公式及容差未因此放宽。现有torchaudio被Windows沙箱拒读后获准沙箱外离线验收，无安装联网；音频features/encoder、生产初始化准入、环境/seal/vc/conda为明确夹具。未加载远程生产checkpoint/CUDA，不声明4090显存吞吐或真实分数通过。

README/sync_files及独立validation/delivery报告随包交付；本地用户审阅sync_files后git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_suffix_kv_eval_4090.sh all提交四项。可先all --check-args或all --preflight-only。最终完成须evaluation_report PASS、rows_completed1000、official_evaluation PASS及reported_rows1000。RM仅前插，原全部字节保持并核验SHA。


## 2026-12-07：隔离交付Samsone356M L14～25三遍的残差RMSNorm与固定H13门控两条消融训练

按用户确认方案依次从原samsone356m_s2_l14_25x3_concat_gate复制，先完成samsone356m_s2_l14_25x3_delta_rms_reentry，再独立从原母本复制samsone356m_s2_l14_25x3_h13_concat_gate；各有run_<包名>_3090.sh。本地Windows代码→GitHub→远程Linux资产/执行边界保持。复制前256份母本/依赖字节及LF摘要均保持，未自动stage/commit/push、安装依赖或提交/取消远程作业。

H0为第13层输出，F为共享L14～25完整十二层。版本1完全去掉新增concat门控，前两遍Ct=F(Ht-1)，Ht=Ht-1+RMSNorm(Ct-Ht-1)，第三遍Z=F(H2)直接送入L26；每次相减及加回均使用该遍入口。前两次共享一个960维可训练scale RMSNorm，gamma1/eps1e-5/无bias，仅第25/37次block后调用；第三遍第49次block后不加回环norm。新增960、可训练315928320=projector1292160+LM314635200+norm960。

版本2三遍均Ct=F(Ht-1)，Gt=sigmoid(Linear(cat(Ct,H0)))，Ht=Gt*Ct+(1-Gt)*H0，最终Z=H3。gate计算拼接与保留分支均引用同一个首次入口H0，H0保留图；第二/三遍core仍输入H1/H2，第三遍仍gate。共享Linear1920→960/W0/b-2/初始sigmoid约.1192，三gate仍位于block25/37/49。新增1844160、可训练317771520；启动来源探针核对三次第二输入与L13输出为同一个tensor对象。

两线均完整strict原models/Samsone/samsone_356m_model_bf16.ckpt逐值转FP32后安装模块，32物理层/56次block/原mask与RoPE/原Parameter及embedding-head绑定/末尾一次final norm。完整音频/SEP/文本统一循环，完整BPTT无detach，共享梯度自然求和。冻结Whisper/pooler且eval、SEP、embedding/绑定head；projector及全部32层/norm继续训练。原projector dropout.5、全FP32参数/前向/梯度/moments、无AMP/TF32/GradScaler/裁剪/cache/activation checkpoint保持。

原封存S2 StrongAC直接答案＋AVQA、完整360M配置/BPE/34111词表/原生50audio两SEP/完整答案+单EOS监督/500上限/无截断保持。CPU仍seal/stat/tokens不全库解码或音频hash，训练按需SoundFile→各声道16k→mono/首30s或补480000→Whisper。shared-first去重原字节后台staging、全量+32GiB余量、更新边界切换、producer先回收与owner-token清理保持，各自tmpfs前缀独立。

资源各8×pdgpu-3090/64CPU/256G/1node，micro2×GA4×8=GBS64，3epochs/seed1234、mellow_c8204d8/TF4.54.1/原镜像。版本1新norm为reentry高LR组，版本2保持gate组，均max4e-5/min2e-6；其余max1e-5/min1e-6，原ceil5% warmup/cosine/AdamW(.9,.999)/eps1e-8/WD.01含bias/norm保持。N按seal；若272824则4263步/轮、12789总、warmup640、尾56，保存2132/4263/6395/8526/10658/12789、keep4。尾批精确覆盖/实际GA与活跃rank归约不变。

两route/output/index分别为各包名加_frozen_embed_fp32_3epochs_gbs64_v1，formal_<timestamp>/formal，log/job/tmpfs独立。schema3完整state/新增模块/显式recurrence公式/具名AdamW/moments/两LR与游标/各rank RNG及代码数据资产环境合同；拒绝原schema2/另一消融/错误公式，固定H13与原concat虽形状相同也不能交叉恢复。仅本路线同合同原outer root最新完整未完成checkpoint可full-resume；首次均从原发布模型重训。最终三轮覆盖/冻结值/完整checkpoint重读/复制完成后才TRAINING_PASS，旧评测入口需本结构适配。

完整离线CPU两线各26/26通过、0skip，另在两包均存在后各补1项跨路线checkpoint拒绝检查通过。覆盖真实小native32/完整官方tokenizer/真实WAV前端，eager与SDPA非平凡参数完整公式/输出及共享梯度对三份独立core与独立额外模块之和、H0反向、56轨迹/正确额外调用位置/因果与padding/跨forward无状态、生产960维15:5GQA与projector反向、生产meta实际库存、全12789处LR与唯一入组、stat-only准入、实际Bash单次vc/失败零提交/owner清理、完整保存和坏合同拒绝。四真实CPU Gloo进程分别运行本路线生产trainer三轮和65条含空rank尾批，连续与轮内/轮边界恢复通过；两线轮内逐位相同，轮边界有极小FP32舍入差异，报告保存逐字段max差异与既有严格容差，未声称全部逐位相同。

版本1首轮26项24过，两项独立参考用除法而生产RMSNorm用rsqrt乘法，FP32差异最大约4.92e-7；参考统一native FP32运算顺序，并保留独立FP64除法公式/梯度对照后完整复验26/26通过，失败历史保存在报告。生产公式未因测试修改。音频encoder/features、合成S2、初始生产模型准入及vc/conda/CUDA为明确夹具，测试专用本地torchaudio ABI适配不进生产。本地现有SoundFile和Bash信号管道沙箱限制后获准离线沙箱外验证，无安装联网；未加载生产checkpoint/CUDA/NCCL或真实3090，不声明实际显存/吞吐/收敛通过。

两包各有README、286项sync_files清单、独立validation/delivery报告。Python3.10 AST、两Bash入口/README三块Bash、路径存在未忽略与空白检查通过；256份来源逐字节保持。用户本地分别审阅两sync清单后git add/commit/push；远程RSLAM根git pull --ff-only，分别bash code/RSmol/run_samsone356m_s2_l14_25x3_delta_rms_reentry_3090.sh及bash code/RSmol/run_samsone356m_s2_l14_25x3_h13_concat_gate_3090.sh。入口支持check-args/preflight-only与本路线resume，先CPU完整准入后单次vc。两项同时提交共申请16卡，每项独立8卡。RM仅前插，以下写入前全部字节完整保留并核验SHA。


## 2026-12-07：交付Samsone356M L18～28增量回环、单位矩阵投影与双sigmoid0门控独立训练

按用户最终确认计划，从code/RSmol/samsone356m_s2_l18_28x3_suffix_kv_lora复制隔离新增samsone356m_s2_l18_28x3_delta_reentry_sigmoid0/和run_samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_3090.sh。350份来源LF摘要保持，12份初始化/S2数据/DDP训练器/CPU准入/native文本/完整配置BPE等复制文件LF相同。原alpha路线及其他训练/评测/vendor保持；Windows本地核心代码→GitHub→远程Linux权重/数据/执行，未自动stage/commit/push、安装依赖、访问/提交/取消远程作业。独立目录/route/index/log/tmpfs及schema6避免改变已有训练。

原完整models/Samsone/samsone_356m_model_bf16.ckpt strict加载转FP32后安装新增模块，仍32物理层/960维/MLP2560/15:5GQA/原RoPE/34111词表与embedding-head绑定。冻结Whisper/pooler、SEP、原32层/norm、embedding/head/final norm；projector全部训练并保持dropout0.5。全部32层七投影primary LoRA16/alpha32/drop0，循环零基17～27、人类L18～28各另有独立loop_t2/t3 LoRA8/alpha16/drop.05，本遍互斥一组；A Kaiming/所有B0/原Parameter与layer_idx保持。

P为原SEP/audio50/SEP/Question，训练S为原序Options/精确answer cue/完整S2答案/EOS0。L1～17全序列一次后保存Suffix首遍入口U1；L18～28首遍全序列primary得到Hp/S1并捕获11层只读已RoPE Prefix KV。两次回环严格Delta=S_previous-U_previous，U_next=U_previous+sigmoid(beta_t)*RMSNorm(Linear(Delta))+e_t；共享无bias960×960投影W初始化单位矩阵，共享RMSNorm gamma1/eps1e-5，独立两个逐通道beta_logits初始化0即有效0.5，独立e2/e3零。注意投影后归一化，更新累积到U；保存每遍入口和出口而非仅递推S。第二/三遍只Suffix、各独立LoRA，分别新建11个容器只读共享原Prefix KV，全部U/S/Delta/KV图不detach。最终直接Concat(Hp,S3)再L29～32及原final norm一次；不含出口alpha或S1混合。共54次block，额外22次仅Suffix，音频一次编码/投影。不要求初始T3等于单遍；首步loopB/W/norm/beta/e任务通路有效，LoRA A首步B0导致任务梯度0、后续可学习。

可训练13887040=primary8683520+两loop2984960+共享W/norm/两e/两beta926400+projector1292160。S2仍只读data/Mizar/s2_samsone_paths_filtered_v2原StrongAC直接答案＋AVQA，不用CoT生成库、不补回剔除行。完整原生prompt一次BPE/offset精确Question/Options切分与拼回IDs核验，Prefix整体左填充/Suffix右填充，Options同batch统一物理起点；position_ids按每样本有效mask累计位置、后两遍复用原Suffix位置，不重新编号或递增。Prefix Key已旋转不再旋转；缓存物理索引独立处理。全阶段标准因果/双向Options关闭，pad key屏蔽、pad query自身dummy且每层归零；真实全流500/填充批宽1000分别保护，不截断。完整答案＋一次EOS监督前驱全34111词表CE，非目标label=-100；micro token mean→实际GA mean→活跃rank mean，尾批无补样/丢弃，空rank零贡献。SoundFile各声道16k→mono/首30s或补480000/Whisper50保持，CPU仅seal/stat/tokens，不全库解码或音频内容哈希。

8×pdgpu-3090/64CPU/256G/1node，micro2×GA4×8=GBS64，2epochs/seed1234、mellow_c8204d8/TF4.54.1及原镜像。全FP32参数/前向/梯度/moments，无AMP/TF32/GradScaler/activation checkpoint，内部Prefix训练KV保留图。分组LR不变：projector首次2e-5全程cosine至最后2e-6、无warmup；其余首次1e-6、ceil5% warmup到1e-4、再cosine至最后1e-5。按LR与decay四组唯一入组，AdamW(.9,.999)/eps1e-8、矩阵WD.01、norm/bias/e/beta WD0，归约后全可训练clip1。N按seal实际取值；若272824则4263步/轮、总8526/warmup427/尾56，保存2132/4263/6395/8526、keep4。原shared-first后台去重原字节staging/tmpfs全量+32GiB余量/更新边界切换/producer先回收与owner-token清理保持，新前缀samsone_s2_deltareentry_356m_l18_28x3_。

新route/output/index=samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1，formal_<timestamp>/formal，独立log。schema6完整原模型/projector/三组LoRA/W/RMSNorm/两e/两beta、具名AdamW/moments、两LR/游标/各rank RNG和代码数据初始化资产环境合同，adapter_config显式绑定增量公式/单位矩阵/sigmoid0/直接S3。拒绝旧alpha路线/schema5、错gate形状/旧exit字段/错bank/LR/moments及冻结值。仅同路线同合同原outer root最新完整未完成checkpoint full-resume；首次从原发布模型重新训练，不拿当前3350日志的旧实验checkpoint转换续训。最终两轮精确覆盖[2,0]、冻结值保持/完整checkpoint重读一致/原字节复制完成才TRAINING_PASS。

metrics沿用实际各组LR/loss/梯度，并按rank0最后micro有效Suffix token统计U1/S1/S3、每回环上一入口/出口/Delta/投影Delta/归一化Delta/实际门控更新/下一入口RMS、两个beta原logit及有效sigmoid范围/均值；共享W记录范数与距单位矩阵距离。初始W范数sqrt960约30.984/距离0，beta有效0.5；不混用旧alpha_min/max含义，padding不进入状态RMS。

完整离线CPU23/23通过、0skip、测试约143.7秒，audit_reports/samsone356m_delta_reentry_validation.json。真实小native32/Whisper4、完整官方BPE/真实WAV前端、独立显式q/k/v→RoPE→因果softmax→三遍增量公式输出/全部梯度；FP64非恒等W/非平凡gamma/两个不同beta的独立公式与共享两次使用梯度；首遍U1捕获/每遍S-U/U累积/Linear后RMSNorm/直接S3/Prefix保留；初始Weye/gate0.5、首步loopB/W/norm/两beta/两e梯度和后续A学习、两门控和三bank各影响输出、有效token诊断及全部54次原位置轨迹通过。Prefix KV图/只读/新容器/梯度、开放门控无未来gold泄漏、batch与逐条、922宽真实≤500分段组装、全答案CE/音频一次/冻结与优化器唯一入组、实际960维15:5GQA三bank/projector反向、生产meta库存、完整配置/同词表错BPE拒绝、CPU stat-only准入、实际Bash一次vc/CPU失败零提交/失败owner清理、原字节staging与schema6序列化拒绝通过。

两个真实CPU Gloo进程以显式小几何运行生产trainer两轮含尾部空rank，连续、轮内和轮边界恢复最终全部模型及AdamW逐tensor相同/max_abs0，两LR/scheduler/游标一致。小模型/合成mel与S2、初始生产checkpoint准入及vc/conda/GPU为明确夹具，本地Py3.13/Torch2.15CPU/TF4.54.1/测试专用音频ABI适配不进生产。首轮沙箱拒读已有torchaudio后获准离线沙箱外验证，无安装联网；首轮完整测试全部通过。未加载生产checkpoint/CUDA/NCCL/3090，不声明真实显存、吞吐、推理收益或收敛通过。

17份Python3.10语法、两Bash入口/README三块Bash、382同步路径存在未忽略、350母本LF/12份复制基础保持与空白/diff检查通过，交付摘要audit_reports/samsone356m_delta_reentry_delivery.json。用户本地按code/RSmol/samsone356m_s2_l18_28x3_delta_reentry_sigmoid0/sync_files.txt审阅git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_3090.sh。支持check-args/preflight-only，入口先CPU完整准入后一次vc；恢复传原outer_root/formal/checkpoints/model--step-STEP.ckpt。旧单遍或56槽评测器不能直接加载，新结构完整生成仍需专用缓存适配。RM仅前插，写入前全部原字节保留并核验SHA。


## 2026-12-07：交付Samsone356M L18～28 Prefix-KV固定、Suffix三遍独立LoRA训练及分组LR

按用户确认计划复制隔离新增code/RSmol/samsone356m_s2_l18_28x3_suffix_kv_lora/和run_samsone356m_s2_l18_28x3_suffix_kv_lora_3090.sh。复制前319份来源LF摘要保持；Windows本地代码→GitHub→远程Linux权重/数据/执行，未自动stage/commit/push、安装依赖或提交GPU。原LoopQwen/Frozen Adapter/CoT/注意力敲除等路线与共享vendor保持。RM仅前插，写入前全部字节逐字节保留。

完整strict加载models/Samsone/samsone_356m_model_bf16.ckpt后逐值转FP32，复用原356M初始化器及完整360M配置/BPE；保留32物理层/hidden960/MLP2560/15:5 GQA/原RoPE/绑定embedding-head。冻结Whisper/pooler、SEP、原32层/norm、embedding/head与final norm；原projector全量可训练，保持dropout0.5和LayerNorm。全部32层七投影q/k/v/o/gate/up/down各primary LoRA16/alpha32/drop0；循环零基17～27、人类L18～28各另有独立loop_t2/t3 LoRA8/alpha16/drop0.05。本遍互斥启用一组，不叠加primary；A Kaiming、全部B0，原Parameter对象不替换。

P为原SEP/audio50/SEP/Question；训练S为原序Options/精确answer cue/完整S2答案/EOS0，推理起点不含gold。L1～17全序列一次，L18～28首遍全序列primary并捕获11层已RoPE Prefix KV及出口Hp/S1；两次额外遍仅Suffix，各用新建11层缓存容器和原只读Prefix KV，不detach，不跨forward保存图。回环共享W960×960与RMSNorm(gamma1/eps1e-5)，x+Linear(RMSNorm(x))+e_t，W0及独立e2/e3零；出口Concat(Hp,S1+raw_alpha*(S3-S1))，alpha为1×1×960零向量、不加sigmoid/tanh。L29～32及final norm各一次，共54次block，其中22次仅Suffix。alpha0保证初始出口单遍等价，内部仍计算两遍；loop/reentry首步任务零梯度合法，门控打开后分支学习。原完整32层基础参数冻结、projector例外；预计可训练13886080：primary8683520、两组loop2984960、回环/norm/e/alpha925440、projector1292160。

数据只读封存data/Mizar/s2_samsone_paths_filtered_v2原StrongAC直接答案＋AVQA，不用CoT库或补回过滤行。按完整原生规范化prompt一次BPE和offset精确Question/Options切分，拼回IDs必须原字相同，坏边界明确失败。整个Prefix左填充、Suffix右填充；batch内统一Options物理起点，RoPE按各样本有效token累积位置，后续遍复用首遍Suffix位置。显式因果mask屏蔽pad key，pad query只看自身dummy且每层输出归零，默认路线固定关闭双向Options。每条真实全流上限500，分段填充后的批宽独立上限1000，不截断。只对完整答案及单EOS0的受监督前驱位置计算完整34111词表CE，EOS/PAD以mask区分；micro token mean→实际GA mean→活跃rank mean，尾批无补样丢弃。每条音频一次编码/投影，SoundFile各声道16k→mono→首30s或补480000保持；CPU仅seal/stat/tokens，不全库解码或音频内容哈希。

资源8×pdgpu-3090/64CPU/256G/1node、micro2×GA4×8=GBS64、2epochs/seed1234、mellow_c8204d8/Transformers4.54.1及原镜像。全FP32参数/前向/梯度/AdamW moments，无AMP/TF32/GradScaler/activation checkpoint；内部训练KV保留图。用户最终分组LR：projector从首次2e-5全程cosine至最后2e-6、无warmup；其余参数从首次1e-6、ceil5% warmup至1e-4，再cosine至最后1e-5。按LR与decay分4组，AdamW(.9,.999)/eps1e-8、矩阵WD.01，norm/bias/e/alpha WD0，归约后全可训练clip1。实际N按seal；若272824则4263步/轮、总8526/warmup427/尾56、保存2132/4263/6395/8526、keep4。共享直读先行、去重原字节后台tmpfs staging/全量+32GiB余量/更新边界切换/producer回收与owner清理继承，namespace独立。

route/output/index为samsone356m_s2_l18_28x3_suffix_kv_lora_fp32_2epochs_gbs64_v1，formal_<timestamp>/formal。schema5完整模型/projector/三组LoRA/回环/步数/alpha、具名AdamW/moments、两条LR与游标、各rank RNG及代码/数据/初始化/资产/环境合同；拒绝旧路线/schema/错bank或LR。仅同合同原outer root最新完整未完成checkpoint full-resume；metrics先备份后回退，最终两轮精确覆盖[2,0]、冻结值保持、完整checkpoint重读一致和原复制完成通过才training_report PASS/TRAINING_PASS。

离线CPU共20项全部通过、0skip，分16项主套件与4项生产接口补充执行，运行代码LF身份相同，测试约177秒＋17秒。真实小native32/Whisper4、完整原BPE、WAV前端、独立显式q/k/v→RoPE→因果softmax/完整循环及全部梯度对照、batch与逐条对照、Prefix KV图/只读/新容器、开放门控无未来gold泄漏、零初始化单遍等价/逐步学习/冻结原值、全答案CE/音频一次、两LR全8526端点/尾批覆盖、实际schema5序列化及坏bank/LR/moments/frozen拒绝通过。真实960维15:5 GQA单block三bank/projector反向、生产meta库存、922宽但真实各≤500的split批次、完整配置/同词表错BPE拒绝、CPU准入不解码、实际Bash/一次vc及CPU失败零提交、staging原字节/owner通过。两真实CPU Gloo进程以显式小几何执行生产trainer两轮和空rank尾批，连续、轮内和轮边界恢复最终全部模型/AdamW逐tensor相同，max_abs0。encoder/features/合成S2、初始生产模型准入与vc/conda/GPU是明确夹具；未加载生产checkpoint/CUDA/NCCL，不声明真实3090显存、吞吐、收敛通过。

17份Python3.10 AST、两Bash入口/README三块Bash、351同步路径存在未忽略、319来源LF与diff检查通过。沙箱拒读已有torchaudio及Bash信号管道后获准离线沙箱外验证，无安装联网；交付静态检查发现新__init__.py CRLF后仅规范新文件，运行LF身份不变，历史记录保留。audit_reports/samsone356m_suffix_kv_validation.json汇总分轮证据，delivery.json保存交付与代码摘要。README/sync_files给本地审阅git add/commit/push与远程RSLAM根git pull --ff-only后bash code/RSmol/run_samsone356m_s2_l18_28x3_suffix_kv_lora_3090.sh；首次不传resume，支持check-args/preflight-only，恢复传原outer_root/formal/checkpoints/model--step-STEP.ckpt。旧单遍或56槽评测器不能直接加载本路线，后续完整生成需专用共享Prefix/三遍Suffix缓存适配。


## 2026-12-07：MMAR与ReasonAQA注意力敲除按用户要求移除数值一致性硬阈值

用户回传v4 full_s2/MMAR已过输入准入（四类411/404/137/43共995题），torchrun中rank7在原生参考vs显式4D baseline的assert_close(atol=rtol1e-4)失败，33223/34111 logits不满足，最大绝对差0.04169142246246338。rank2已完成到index618/5070条件，故不是完全未启动推理。用户另报告original MMAR已拿analysis，未给确切目录/完整report；随后补充ReasonAQA也有类似问题，并明确要求不要这类阈值检查。本轮按此最新要求覆盖原版/full_s2×MMAR/ReasonAQA四组，不再以数值对照不一致中止任务。

Runtime.controls移除原生参考1e-4 assert_close及top1强制一致、repeat/observer/null/L32/restored逐值相等的硬失败；全部结果仅存diagnostic_only_no_thresholds诊断，原生参考非有限值存finite=false/误差null，其RuntimeError记录ERROR_RECORDED，不改用其作为正式baseline。worker写controls.json及KNOCKOUT_NUMERIC_DIAGNOSTICS日志，PASS只代表正式采集的结构/参数条件有效，不声称全部数值相等。正式forward、mask、route、prefix、初始化和参数/tie校验函数AST与此前交付完全一致；保留正式前向NaN/Inf/shape/mask/token/参数变动等实际错误。没有改kernel/backend、权重或label概率算法；用户已取得的original分析保留，不自动覆盖或伪迁移到新身份。

核对本地Transformers4.54.1 SDPA源码：无mask原生参考可enable_gqa，显式4D路径展开KV；PyTorch文档说明不同backend可有浮点数值差异。此为可能差异来源，远程实际kernel未采集，不据0.041差异断定唯一原因或checkpoint损坏。原生2D参考不进入KO-baseline主指标，正式baseline/KO继续同形4D SDPA。用户新指令覆盖之前PLAN要求数值对照必须通过的规则，文档已统一，不偷偷放宽阈值。

默认数据/输出改samsone356m_attention_knockout_fp32_k9_v6_8gpu_no_audio_hash，schema仍knockout_inputs_v4，协议新增numeric_control_policy。8×pdgpu-3090/64CPU/256G/1node、两个指定checkpoint、FP32/native32/k9/两路径/每题65条件/GT过滤/原5000仅MCQ/paired统计/阶段日志均保持，音频内容hash仍全部关闭、辅助cluster仍按canonical路径。旧v1～v5与已完成original analysis不删改；新目录自动配对仍要求同manifest/协议/源码，未声称跨版本分析已合并。

完整离线CPU25/25、0skip，约91.4秒；真实小32层模型的原生参考注入大于0.04的logits偏移/改变top1/null不同仍记录并继续baseline/两KO，原生参考RuntimeError仅记录；八实际CPUworker两模型两任务夹具带0.041691/top1=false完成65条件、恢复与配对图。原音频hash禁止夹具/完整tokenizer/960GQA独立参考/严格FT恢复/GT/固定5000/两fresh进程挂载/字段诊断均通过。未运行生产GPU，不把CPU/夹具通过称为远程修复PASS。已有Pillow依赖沙箱拒读后获准离线沙箱外验证，无安装。

21份Python3.10 AST、正式计算函数AST保持、324原来源LF、369同步路径存在未忽略及diff通过；三Bash入口和README四Bash块与前次验证版相同，复用语法证据。README/PLAN/validation/delivery保留历史并更新政策/来源证据/生产状态。本地按sync清单审阅commit/push，待旧作业停止或结束后远程git pull --ff-only，仍用run_samsone356m_attention_knockout_8gpu_3090.sh四种model/task；默认v6，不传旧目录。未自动stage/commit/push或提交/取消作业。RM仅前插，以下写入前全部字节保持并核SHA。

## 2026-12-07：四组注意力敲除按用户要求移除全部音频内容哈希并增加阶段日志

用户报告旧ReasonAQA作业16分钟外层日志空，明确尚未git pull；随后要求四组全部去掉逐个读取音频校验哈希，修改后重新给提交命令。本轮在独立samsone356m_attention_knockout包同时移除：inputs.ensure逐音频file_sha及额外is_file/stat、Runtime.prefix每题音频SHA核对、worker结束对全题音频重复SHA扫描；verify_sources只核元数据文件与清单，不再接受audio选项，manifest不再存audio_source_sha256。原MMAR/ReasonAQA路径解析/必要存在性定位保留，音频在真正该题推理时仍按SoundFile正常解码。模型/checkpoint/源码/metadata/固定5000/tokenizer/GT/span校验保持；没有把元数据hash误说成音频内容hash。四组固定关闭，不增加开关要求用户另传参数。

原音频SHA重复项辅助bootstrap改为相同canonical路径聚类，结果unit=audio_path_clusters，summary/training effect声明canonical_audio_path，row_map存audio_path；不再声称识别不同路径下内容相同的音频。主逐题paired概率/10000 bootstrap、两注意力路径/k9/65条件、两个指定checkpoint、GT匹配过滤与固定5000仅MCQ均保持。输入schema knockout_inputs_v4，协议显式audio_hash_verification=disabled_user_requested，默认数据/输出命名空间samsone356m_attention_knockout_fp32_k9_v5_8gpu_no_audio_hash，与旧v1～v4隔离，不删原记录。

补即时flush日志：CPU准入environment_start/inputs_start/model_load_start/done/ready，token/span每250题，GPU worker加载模型开始/结束及每题开始/完成；不为打印进度额外读音频。仍每作业8×pdgpu-3090/64CPU/256G/1node、原镜像/mellow_c8204d8，按index%8分片。同目录同身份续跑保持，旧版本任务须先停止或等完成后再更新共用代码，不在运行中换源码；本代理未取消旧任务。无音频SHA不等于跳过严格模型恢复，不承诺固定启动时长或推理速度。

完整离线CPU24/24、0skip，约77.7秒。新增音频后缀file_sha禁止夹具：实际MMAR999输入冻结及两模型/两任务全部八CPUworker仍通过；同路径音频字节改动后重复输入冻结不再失败，输入无音频SHA字段；真实小模型WAV prefix禁止任何file_sha也通过。path-cluster单位与row_map路径字段通过；原native32/960GQA/严格恢复/GT/固定5000/两fresh进程挂载别名/字段诊断/13条件中断和续跑/配对图/Bash入口均继续通过。模型/GPU/vc和合成数据为明确测试夹具，不是远程真实分数；v5生产CUDA尚未运行。已有Pillow沙箱拒读后获准离线沙箱外验证，无安装联网。

21份Python3.10 AST、324份原来源LF摘要、369项同步路径存在未忽略与diff检查通过；三Bash入口字节及README四Bash块与前次验证版相同，复用原语法证据。README/PLAN/validation/delivery更新并保留历史。用户先处理仍运行旧任务，本地按sync清单审阅git add/commit/push，远程RSLAM根git pull --ff-only，再四条run_samsone356m_attention_knockout_8gpu_3090.sh original mmar、full_s2 mmar、original reasonaqa_mcq、full_s2 reasonaqa_mcq，不传旧目录参数。未自动stage/commit/push、访问服务器或提交/取消GPU作业。RM仅前插，以下写入前全部字节保留并核SHA。

## 2026-12-07：注意力敲除修复挂载别名清单身份风险并保存具体字段诊断

用户回传8×3090的v3 full_s2/mmar在evaluate→admission.check→inputs.ensure→claim_output报ReasonAQA identity changed，发生于输入清单重建，未启动torchrun/模型恢复。ReasonAQA文字来自复用存储组件，不表示任务选错。用户只读回传owner与manifest声明SHA同为f86369fa2dbe5c4b485945698cf4417100868ae347488f2bf1a004083004cd2d，metadata SHA7240ecca11b252c782ef44d4d19f711dd9b8424656a2bc3f92c548e318d25cee、scorer为原HF封装fb046e16b9c0d2482b5b0698bc242e75a34d24a8165ba2a8f344572e56ee7918。参数来源路径/hpc_stor03，已保存首音频却resolve为/mnt/cloudstorfs，同用户home存在路径别名。旧失败没有保存新重建清单或字段差异，故真实变化字段无法从旧日志确定；挂载视图差异是本地复现并修复的风险，不能断言为远程唯一根因，也未独立读取生产body核seal。

新增独立paths.py，仅将/hpc_stor03/sjtu_home/jinwei.zhang及/mnt/cloudstorfs/sjtu_home/jinwei.zhang统一为前者，严格前缀路径边界，不改其他home、原题/GT/URL。CLI模型/tokenizer/Whisper/输入路径及MMAR/ReasonAQA解析后的音频路径统一，原resolver越界检查、全部文件SHA/完整tokenizer与span/原记录校验继续；不按名称认为不同内容相等。输入schema knockout_inputs_v3，协议声明remote_home_aliases_v1，默认数据/输出命名空间samsone356m_attention_knockout_fp32_k9_v4_8gpu，旧v1/v2/v3不改。

冻结先核已有manifest seal/record seals并比完整重建内容，再核owner，重复同内容直接复用不重写。真实差异不再先抛ReasonAQA泛化错误：创建旁路task.input-mismatch-ns目录，保存actual_manifest.json与diagnostics.json，含总差异数、前64个JSON路径/expected/actual，submission/experiment report挂input_mismatch及文件位置；原owner/manifest完整保留。8卡64CPU/256G/单节点、两个固定checkpoint、原生FP32/k9/两注意力路径/GT过滤/原5000仅MCQ/paired统计均保持，没有按四选项限制或改实验科学定义。

完整离线CPU24/24、0skip，约90.0秒；两个真实fresh Python进程分别模拟两挂载解析和不同PYTHONHASHSEED，对同合成MMAR1000跑实际完整tokenizer/span/音频SHA/冻结，要求同manifest；路径边界/资产参数往返、重复冻结、GT/tokenizer backend/audio SHA与owner真变化字段诊断/零vc及零torchrun/原文件字节保持通过。原native32/960GQA/严格FT恢复/八真实CPUworker/65条件/中断续跑/配对绘图与GT政策继续通过。首轮新跨进程测试漏了本地音频ABI bootstrap而失败，补测试子进程已有适配后完整通过，未为该ABI问题改生产代码；失败历史保留。未加载生产完整权重/metadata或运行真实CUDA，v4集群效果待用户重提证据。

21份Python3.10 AST、324份原共享来源LF保持、369同步路径存在未忽略和diff通过；三Bash脚本字节及README四Bash块与此前验证版本完全相同，核SHA/原文复用静态证据。paths.py纳入sync，README/PLAN/validation/delivery保留历史并更新证据边界。用户本地按sync清单审阅commit/push后，远程RSLAM根git pull --ff-only，仍用run_samsone356m_attention_knockout_8gpu_3090.sh四条original/full_s2×mmar/reasonaqa_mcq，不传旧v3目录。未自动stage/commit/push、安装依赖、访问服务器或提交GPU。RM本次仅前插，以下写入前全部字节保持并核SHA。

## 2026-12-07：Samsone356M注意力敲除四组实验改为每组8×3090

用户要求将刚交付的注意力敲除实验改8卡3090。本轮仅修改独立samsone356m_attention_knockout执行资源/分片与交付记录，新增run_samsone356m_attention_knockout_8gpu_3090.sh；每组8×pdgpu-3090/64CPU/256G/1node，原镜像/mellow_c8204d8。旧4gpu后缀入口原字节保持，调用同一包，现亦为8卡兼容别名；新旧入口均通过四组参数预览。仍本地Windows代码→GitHub→远程Linux权重/数据/执行，未自动stage/commit/push、安装依赖、访问服务器或提交生产GPU。

WORLD=8，torchrun启动8worker，每worker导入Torch前按scheduler可见GPU原顺序绑定独立一张卡，各持完整模型；按index%8分题，同题完整65条件，不训练DDP。旧参数回退的4卡绑定函数未改，注意力包自有8卡绑定实现。journal原stride引用WORLD自然改8，聚合器同步核对rank00～07/stride8/八不同UUID/精确全题全条件覆盖，workers=8进入运行身份和两模型配对。拒绝旧四卡身份/分片；默认新输出和data命名空间samsone356m_attention_knockout_fp32_k9_v3_8gpu，不跨卡数复用v1/v2 rank日志，原目录不删改。

两checkpoint仍为用户指定单程full正式step12789与原发布samsone_356m_model_bf16.ckpt，Original/full_s2×mmar/reasonaqa_mcq四组。native32/FP32/音频50+两SEP、两种注意力路径/k9中心32层/每题65条件、KO-baseline有效标签概率/paired10000 bootstrap及图均保持。GT政策仍filter_unmatched_gt_v1：合法两选项等保留，仅过滤无法唯一映射合法选项的GT，排除原记录和实际M/R落盘，两模型使用完全相同筛后manifest；ReasonAQA仍原5000仅MCQ、排yes/no，不补题。总前向数仍130*(M+R)，未宣称八卡速度翻倍。

完整离线CPU21/21、0skip，约50.5秒；新增scheduler8卡/UUID及乱序映射、world4/重复GPU/错local rank拒绝、workers=8身份和旧分片拒绝。原双模型/两任务真实八CPU子进程穿过生产worker.main，12题按8rank不重不漏、65条件、13条件中断/partial/恢复/完成后零新前向、两数据集配对PNG/SVG与CPU分析均通过；原native32/960GQA/严格恢复/GT过滤与固定5000测试继续通过。合成数据及model/GPU/vc为明确夹具，真实生产权重/CUDA/八3090显存吞吐尚未验证。本地已有Pillow依赖沙箱拒读后获准离线沙箱外验证，无安装联网。

20份Python3.10 AST、三Bash入口/README 4块Bash语法、324份原共享来源LF摘要保持、368条同步路径存在未忽略及diff检查通过。README/PLAN/sync及validation/delivery更新并保留旧历史；新8gpu入口加入源码身份与同步清单。用户本地按sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后，四条均用run_samsone356m_attention_knockout_8gpu_3090.sh，分别original mmar、full_s2 mmar、original reasonaqa_mcq、full_s2 reasonaqa_mcq。RM仅前插，以下写入前全部原字节保留并核SHA。

## 2026-12-06：注意力敲除改为仅过滤GT无法匹配选项的题，保留合法两选项

用户澄清两选项无需过滤后，本轮明确要求删除按选项数过滤的模式，恢复原实验，仅排除GT无法匹配合法原选项的题，并重新交付四个提交命令。code/RSmol/samsone356m_attention_knockout/gold.py现为固定filter_unmatched_gt_v1：规范化精确正文或明确字母及正文唯一匹配；多答案、重复正文无唯一标签、空/非文本GT、越界/空槽标签等排除。合法两/三/四等选项与原空槽继续支持，至少两个非空选项；没有按题号纠正或联网替换答案。用户回传BV1NtQuYTELJ_00-00-00_00-00-26的American换行Colombian按同规则排除，原磁盘metadata不变。

MMAR先保留完整1000来源/四类43/404/412/141及ID/audio/scorer审计，再按GT保留实际M；排除清单含原ID/source_index/问题/原答案/原选项/完整原记录/原因。保留原题序、原选项编号及source_index，实验index紧凑，不补题、不按模型表现筛题。ReasonAQA仍从原固定5000仅取两MCQ来源，排yes/no，并核对明确A-D标签及正文，坏GT同样排除，实际R远程确定。两模型使用相同筛后manifest及封存SHA；官方artifact仅因已排除GT/选项行存在scorer格式故障可继续，原FAIL报告保存，音频/来源ID/分类/scorer/token/span/权重/环境故障仍停止。全无合法题时保存完整审计、零vc。submission/experiment/analysis/comparison均保存input_audit，图标题标记GT匹配题集及实际N，不冒称筛后分数为完整1000分数。

两个checkpoint仍为用户指定单程full正式step12789与原发布samsone_356m_model_bf16.ckpt；native32/960/15:5GQA/FP32、原音频50+两SEP、Audio→Options及Options→Answer方向、k9中心32窗口/两端裁剪、每题65条件、有效标签概率KO-baseline pp/paired10000 bootstrap均保持。原版/full_s2×mmar/reasonaqa_mcq四组，每组4×pdgpu-3090/32CPU/128G/1node、原镜像/mellow_c8204d8；正式前向数改130*(M+R)，M/R不在本地猜。新增分析请求与冻结model/task/protocol核对，避免错width画错图。

默认输入和输出命名空间改为samsone356m_attention_knockout_fp32_k9_v2，旧v1失败目录只读；命令不传旧output-root/manifest，不添加选项数参数。README提供本地按sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only后四条run_samsone356m_attention_knockout_4gpu_3090.sh original mmar、full_s2 mmar、original reasonaqa_mcq、full_s2 reasonaqa_mcq；可用run.sh gold original mmar做不读音频/权重、不导入Torch/NumPy、不提交vc的全GT审计。

完整离线CPU回归20/20、0skip，约50.4秒，Py3.13/Torch2.15.0+cpu/TF4.54.1。真实坏行排除且合法两选项保留、合成MMAR1000过滤为999及另混合997/两模型同清单、合成55379来源经原合同5000再MCQ/坏GT筛选、原metadata字节不变、全部排除零vc、来源故障仍拦截、fresh无模型依赖GT审计通过；原真实小native32/960GQA/严格FT恢复、四实际CPUworker/65条件/13条件中断和续跑/配对统计PNG-SVG/Bash四入口均继续通过。合成数据及GPU/model/vc为明确夹具，不是生产分数；未读取生产完整metadata/checkpoint或运行远程CUDA，实际M/R尚未知。已有依赖沙箱拒读后获准离线沙箱外验证，无安装。

20份Python3.10 AST、两Bash与README 4块Bash语法、324份原共享来源LF摘要、367项同步路径存在未忽略和diff检查通过；新gold.py纳入sync清单。validation/delivery保留前次历史并更新当前政策/摘要/生产状态；前轮临时的官方纠正和选项数模式已从当前实现与文档撤去。未自动stage/commit/push或提交生产作业。RM本次仅前插，以下写入前全部原字节保持并核SHA。

## 2026-12-06：交付Samsone356M原版与full S2的MMAR/ReasonAQA-MCQ注意力敲除四组实验

用户批准上一轮PLAN后授权实现并要求四条提交命令。新增独立code/RSmol/samsone356m_attention_knockout/与run_samsone356m_attention_knockout_4gpu_3090.sh，原版/full_s2×mmar/reasonaqa_mcq四组，每组4×pdgpu-3090/32CPU/128G/1node、原镜像/mellow_c8204d8；本地Windows开发→GitHub→远程Linux权重/数据/执行。固定full正式samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt与原发布models/Samsone/samsone_356m_model_bf16.ckpt。原生32层/960维/15:5GQA/FP32全参数eval/noAMP/TF32off/seed1234；FT按原full/schema1/initSHA/完整state及冻结checksum/tie严格恢复，只加载模型。没有循环、参数回退、训练或优化器/RNG恢复，原有324份来源LF摘要保持。

MMAR原官方1000/四类43/404/412/141、原题序和空槽保留，GT唯一有效槽及全部token/span是准入条件；原官方scorer只做artifact审计，不把本实验label accuracy冒称自由生成分数。ReasonAQA使用原test_close_ended_sample5000_seed1234_v1完整采样合同，读取原test.json核验原5000；严格按用户选择仅留audiocaps_mcq/clotho_mcq，排除yes/no清单落盘，不重抽补题，不用tracing入选500。已有同源mizar_tracing_pool5000音频清单核seal/全5000 IDs和原记录后可复用文件引用，否则按原逻辑路径解析；默认audiocaps_v2/clotho_v2_1根与原评测相同。实际R需服务器manifest，不在本地猜。

原音频SoundFile FP32→各声道16k→mono→首30s/补480000、Whisper50及两SEP保持；题后固定Reply only with the correct option letter.再原生规范化及精确answer cue。通过字符来源经lowercase/ASCII/空白/符号压缩后全题offset映射保存选项标签/分隔/正文tokens；空槽原编号，裸小写单token标签及完整pruned IDs核验，GT不影响输入/mask。Ty为最后prompt query，预测下一答案标签，不提前输入GT。Audio→Options屏蔽mask[To,Ta1..50]（不含SEP），Options→Answer屏蔽mask[Ty,To]；选择层上15头统一pre-softmax负无穷，其他因果连接保持且重新归一化。baseline/KO都显式4D mask+SDPA/no-cache，同题一次自身prefix复用全部条件，不跨模型共享学习projector输出。k9中心L1..32，两端裁剪，各题1baseline+64KO=65prefill；k1可显式单独namespace追加，未默认扩其余宽度。

主数值是有效标签内归一化正确概率KO−baseline百分点，另存候选raw logits/probabilities、完整词表正确标签概率/总label mass、argmax/accuracy/margin与correct↔wrong。按数据集独立，默认10000次seed1234 paired bootstrap点态95%CI及重复audio SHA的cluster敏感性；MMAR四类/ReasonAQA两来源另报。第二模型完整后自动同manifest/协议/源码/init/config等配对，输出Original/FT×两路径四曲线两张主PNG/SVG、分组图、FT−Original效应图与comparison报告；首模型PENDING_PEER正常。图明确中心层/边界裁剪，解释不宣称唯一中介链或单模块训练因果。

逐题条件封存journal/fsync/checksum、progress/raw权威、partial尾备份后修复、完整坏行/重复/错分片/错身份拒绝；同题13条件中断可补余下条件。四worker在Torch前绑定各卡，UUID/状态/coverage核验，真实HF配置JSON round-trip对齐CPU/落盘/worker，差异字段与actual identity落盘。每rank首题做原生首步vs显式maskFP32 atol/rtol1e-4和top1、空KO/重复/观察/null、仅L32 Audio→Options读出不变、参数digest不变控制，失败保存controls/traceback后停止。raw_complete经完整验证后重提跳过torchrun；analyze/compare只读数值、无模型/音频依赖，缺Matplotlib保数字并明确非完整绘图状态，无自动安装。默认outputs/RSmol/samsone356m_attention_knockout_fp32_k9_v1/{original,full_s2}/{mmar,reasonaqa_mcq}，配对主图在comparison/{task}/analysis_b10000_seed1234。

最终17/17离线CPU验收通过0skip，约53.8秒，audit_reports/samsone356m_attention_knockout_validation.json。真实小native32 SDPA对独立eager/全部禁止边0、因果/末层控制/异常hook清理，实际960维15:5GQA独立q/k/v→RoPE→softmax输出对照、真实schema1保存严格FT恢复和错误route拒绝，完整官方tokenizer/原生规范化/空槽/offset与GT映射通过。合成MMAR1000冻结全量数据，55379条合成ReasonAQA经真实采样合同成5000再仅排yes/no/不改原ID序/重复正文GT正确通过。四真实CPU子进程实际worker.main覆盖两模型两任务/完整65条件、13条件中断/partial/恢复/完成0新前向、真实config整数键JSON及错checkpoint拒绝；配对统计/两数据集六类PNG/SVG、无Torch CPU分析、真实Bash四种参数/空格路径、CPU失败零vc/一次vc、协调器CUDA隐藏与错目录保护通过。GPU/model准入和官方artifact审计在合成集测试中是明确夹具；Py3.13/Torch2.15.0+cpu/TF4.54.1，本地音频ABI适配不进生产。未读取生产checkpoint/manifest/CUDA或真实分数/显存吞吐，不声称生产GPU PASS。

README给本地sync清单git add/审阅/commit/push及远程RSLAM根git pull --ff-only后的四条bash：run_samsone356m_attention_knockout_4gpu_3090.sh original mmar、full_s2 mmar、original reasonaqa_mcq、full_s2 reasonaqa_mcq。独立PLAN状态更新为实现交付，sync依赖/摘要/delivery报告齐备；19份Python3.10语法、两个Bash/README 3块Bash、366同步路径存在未忽略和diff检查通过。未自动stage/commit/push、安装联网或提交远程GPU；RM只前插，以下写入前全部字节保留（含其他任务已有记录）。

## 2026-12-06：调研Samsone356M两checkpoint的Layer-Wise Attention Knockout计划

用户要求参考https://arxiv.org/pdf/2609.04637，对单程full正式step12789与原发布356M分别用完整MMAR及此前ReasonAQA5000研究Audio→Options / Options→Answer，本轮仅调研严谨计划。已阅读论文§2.1/§2.3/图2及作者项目页https://hyebin-c.github.io/projects/tracing/，并核对其引用Map the Flow官方causal_intervention_tools.py的query行/key列及最后prompt读出实现；未在主论文作者项目页发现实验代码入口，Samsone具体token分组等明确作为适配约定。论文主指标为有效标签内归一化后正确答案概率KO−baseline的百分点，主k9居中窗口/两端裁剪，不沿用旧4/8参数回退滑窗或旧tracing full-vocab概率/RR及合格题筛选。

用户本轮明确答复“只对MCQ做，排除yes/no题目”：ReasonAQA从原test_close_ended_sample5000_seed1234_v1固定5000内仅保留audiocaps_mcq/clotho_mcq，不重抽补样、不用已筛选500；保留原ID/序和排除yes/no清单，实际R在远程读取封存manifest后确定。本地核对采样及tracing转换源码发现yes/no原题面没有显式选项，这也是本轮澄清原因。MMAR完整原1000/四类43/404/412/141及空槽保留；GT唯一合法映射、题面span/全部标签单token是正式准入条件，异常停止审计，不能额外丢题或猜GT。

新增独立code/RSmol/samsone356m_attention_knockout/PLAN.md，固定用户更正的samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt与models/Samsone/samsone_356m_model_bf16.ckpt。两者strict完整恢复/FP32/eval/noAMP/TF32off/原native32，FT用full/schema1/initSHA/frozen/tie合同。原音频SoundFile→16k各声道→mono→首30s/补480000/Whisper50/两SEP保持；每模型每题构造一次prefix供所有窗口复用，不能跨模型共享已学习projector输出。题后拟固定Reply only with the correct option letter.再原生规范化和精确answer cue，独立协议及baseline；首小写字母概率/label accuracy不冒称原自由生成官方MMAR得分。用本地实际完整tokenizer静态核对a/b/c/d original81/82/83/84→pruned55/56/57/58为单普通token，带空格label是不同token；仅合成题token检查，不是生产数据或模型测试。

Ta仅位置1..50，不含SEP0/51；文本52起，To为非空选项标签/分隔/正文，问题/新增指令/cue分开。Ty为最后有效prompt query预测下一token的位置L−1，不输入GT答案。全题offset经原生规范化来源映射审计，避免候选正文首次搜索/分词边界猜测。Audio→Options mask[To,Ta]；Options→Answer mask[Ty,To]；选择层上所有15 query heads同样pre-softmax负无穷，其余因果连接保持并正常重归一化。正式no-cache单prefill，baseline/KO统一显式4D mask和固定SDPA，避免None/fastpath差异；小模型独立eager/GQA参考与原生首步、空KO/异常清理/参数不变、反向future边null、仅L32 Audio→Options读出不变等控制列入验收。真实HF config JSON round-trip与四进程worker.main启动gate回归沿用上一故障经验。

主k9中心L1..32共32窗口/路径，各题baseline1+64KO=65次decoder前向。四组=两checkpoint×MMAR/ReasonAQA-MCQ，每组拟4×3090/32CPU/128G，按题分片、同题完成全部窗口，无训练DDP；正式合计130*(1000+R)次prefill，非生成轮数/GPU小时。k1为明确可选补充，未默认扩全部宽度。按数据集独立两张主图，每张Original/FT×两路径四曲线，另报训练前后KO差异、分类、label accuracy及完整词表标签总质量，逐题paired bootstrap10000/seed1234点态CI，重复音频可另聚类敏感性。注意窗口裁剪、效应符号与旧drop相反、绕行/非加性及FT同时更新projector/LM的解释限制。

计划含后续模块/独立namespace、输入seal/GT与span审计、严格恢复、mask数学控制、四进程/JSON身份/续跑/坏行拒绝/CPU重算和最终交付顺序。当前只写计划与本RM记录，未改已有运行源码、未写生产干预实现、未自动stage/commit/push或提交GPU；远程R/真实checkpoint/CUDA/分数/显存吞吐尚未读取或验证。RM仅前插，以下写入前原字节完整保留。

## 2026-12-06：交付Samsone356M L14～25四循环LoRA与CoT3过程监督，8×3090/GBS64

按用户批准计划从code/RSmol/samsone_cot3_l11_25x4_lora复制隔离新增samsone356m_cot3_l14_25x4_lora/与run_samsone356m_cot3_l14_25x4_lora_3090.sh。仍本地Windows改核心代码、GitHub中转、远程Linux持权重/数据/音频/输出。原134M、356M各训练/评测及共享vendor保持；257份复制前来源LF摘要相符，工作区其他任务既有改动与暂存状态保持，未自动stage/commit/push、安装依赖或提交GPU。

初始化完整models/Samsone/samsone_356m_model_bf16.ckpt strict加载转FP32后安装循环，复用已验证356M的initialization.py与官方360M完整配置/tokenizer原字节。保留32物理层/960维/MLP2560/15:5GQA/原mask/RoPE/绑定embedding-head，L1～13一次，共享L14～25总四遍且每遍一套独立LoRA，L26～32为共享tail。四个出口路径32/44/56/68层；前三分别question_analysis/audio_description_1/audio_description_2，经同一套tail步骤LoRA，第四完整答案关闭tail LoRA。辅助tail结果不回流，完整BPTT不detach，共享基础层/gate梯度自然叠加不额外除4。每条原始记录一次音频编码/投影、四teacher-forcing流、一次联合forward/backward及一次记账，答案不拼gold CoT，不在线生成步骤。联合89次block/四norm，答案68次block/gate25/37/49/61/norm一次。

共享concat channel gate四遍含首遍，g=sigmoid(Linear(cat(candidate,previous)))，hidden=g*candidate+(1-g)*previous，Linear1920→960/W0/b−2。四套core与一套tail LoRA覆盖q/k/v/o/MLP gate/up/down七矩阵，rank8/alpha16/scale2/dropout0、A Kaiming/B0，原基础Parameter对象不替换。循环LoRA6512640、步骤LoRA949760、gate1844160，新增9306560；完整meta库存可训练325233920。冻结Whisper/pooler且eval、SEP、embedding/绑定head，训练projector/全部32基础层/norm/gate/LoRA。首步A任务梯度0为B0初始化正常，第二步学习单测。

loss=La+0.01*(Lc1+Lc2+Lc3)/3，各分支目标token mean CE，head仅监督前驱位置全34111词表。全部基础可训练接受总loss、tail步骤LoRA仅Lc、第四core LoRA仅La。三组AdamW：loop基础L14～25参数117987840/max4e-5/min2e-6，gate+全部LoRA9306560/max8e-5/min4e-6，其余197939520/max2e-5/min1e-6；唯一Parameter只入一次。betas(.9,.999)/eps1e-8/WD.01含bias/norm、ceil5% min→max warmup/cosine至最后实际更新min。2epochs/seed1234/全FP32，无AMP/TF32/scaler/裁剪/cache/activation checkpoint；原projector dropout.5。8×pdgpu-3090/64CPU/256G/1node，micro1×GA8×8=GBS64，原镜像/mellow_c8204d8/TF4.54.1。

只读原audiomcq_cot3_full_4x4090_v1/run_001完成seal/OK manifest；ac_full_avqa_merged_v1仅音频映射，不加AVQA标签样本。保留provenance→已核历史resolved_paths.tsv精确成功补查→未匹配审计过滤，不猜文件名；坏映射目标/标签不静默过滤。index独立且先核完整360M配置/BPE，原生成tokenizer定义相同，逐行核保存步骤1～60 native IDs无EOS，完整答案一次EOS0、50audio两SEP/精确answer cue/动态完整流500上限失败。N取实际保留，2ceil(N/64)更新，保存每半轮、keep4；不硬编码旧8912/12789。仅示例N570701则8918步/轮、17836总、warmup892、尾13。原stat-only CPU索引/SoundFile各声道16k→mono/首30s或补480000、shared-first去重原字节后台复制/tmpfs全量+32GiB余量/统一边界切换/producer回收与owner-token清理保持，新命名空间隔离。

route/output/index为samsone356m_audiomcq_cot3_l14_25x4_lora8_gate_fp32_2epochs_gbs64_lambda0p01_v1，formal_<timestamp>/formal，独立log。schema4完整模型/四core banks/tail bank/gate/三组具名AdamW/moments/scheduler/游标/各rank RNG/代码数据初始化环境合同，拒绝旧134M/三循环/LoopedQwen/错lambda或GBS；仅同合同原outer root最新完整未完成checkpoint可full-resume。最终两轮精确覆盖[2,0]、冻结值保持/完整checkpoint重读/复制完成通过才TRAINING_PASS。

完整离线CPU 41/41、0skip，约268秒。真实小native32/projector/原生CE/完整360M tokenizer与WAV、eager/SDPA四出口独立递推/89调用与68答案、La+0.01Lc逐参数梯度路由/步骤tail扰动不改答案、独立四份core/gate/tail/norm/LoRA展开梯度和、960维15:5 GQA真实LoRA反向与生产meta库存/三组唯一入组、完整BPE错配置拒绝、旧映射补查/审计过滤/原序/原字节/GBS64全尾批覆盖、checkpoint/冻结/别名/坏moments/λ/错bank拒绝通过。两个真实CPU Gloo进程以显式小几何运行生产trainer两轮/空rank尾批，连续、轮内和边界完整恢复全部模型/AdamW/RNG对照通过；保留原134M18项回归。小encoder/features/合成输入/初始模型准入及vc/conda/CUDA为明确夹具，测试专用音频ABI适配不进入生产。不声明生产checkpoint/CUDA/NCCL/3090显存吞吐/收敛通过，后续eval需独立68逻辑KV槽适配。

源码Python3.10语法、两Bash入口/README三块Bash及同步文件存在未忽略/空白检查通过。报告audit_reports/samsone356m_cot3_l14_25x4_lora_validation.json和delivery.json，README/sync_files给完整同步/正式提交/预检与恢复；入口先CPU完整准入后单次vc，支持check-args/preflight-only。用户本地按sync_files审阅git add/commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_cot3_l14_25x4_lora_3090.sh，首次不传resume。RM本次仅前插，写入前全部字节保持并核验摘要。

首轮41项40过，一项新Gloo子进程在stop1启动等待180秒超时；测试补充无缓冲全rank日志/失败即停，未确定该次超时的具体原因。两项定向复验（恢复及更强的非恒定目标独立梯度对照）通过后完成本轮完整复验，生产实现未为此改变，失败历史保留。

## 2026-12-06：LoopedQwen356M与CoT134M四项eval改为每项单4090

用户要求刚交付两模型MMAU/MMAR均改4090单卡。本次仅将samsone356m_loopedqwen_eval/submit.py和samsone134m_cot3_eval/submit.py的vc分区pdgpu-3090改为pdgpu-4090；-g1/-c8/-m32G/-n1、原镜像/mellow_c8204d8、checkpoint/run/step、FP32/原生greedy/max100/题后无EOT/完整1000/原官方评分及默认结果根保持。新增run_samsone356m_loopedqwen_eval_4090.sh与run_samsone134m_cot3_eval_4090.sh入口，原3090后缀兼容入口原字节保留，调用同一模块故现在也提交4090。模型/递归/初始化/协议/评分/存储及18份核心和旧入口LF摘要均保持。

更新两README/sync清单，命令为远程RSLAM根git pull --ff-only后，分别bash code/RSmol/run_samsone356m_loopedqwen_eval_4090.sh mmau、mmar，以及run_samsone134m_cot3_eval_4090.sh mmau、mmar；各入口all也可一次提交该模型两项。四项同时申请四张卡，每项仅一张；可逐项复用。提交器原source身份仍完整检查，旧输出若因代码变化冲突则使用新的output-root保存，不强行绕过或覆盖。未自动stage/commit/push或提交GPU。

已有Entries提交参数/精确checkpoint和协议往返/CPU一次与失败零提交/真实Bash4090入口和无Torch无资产预览/HF身份恢复四项定向检查4/4通过0skip约8秒；不重复与资源修改无关的模型数值全测试，上一轮完整59项验证及历史继续保留。validator新增可选test-filter以记录本次确为Entries范围。两新入口与README六块Bash语法通过，两清单各445路径存在未忽略，diff/空白检查通过。沙箱拒读已有SoundFile和Bash信号管道后获准离线沙箱外检查，无安装联网。audit_reports/samsone_recursive_checkpoint_eval_4090_update.json记录修改前摘要、原交付报告和本次验证，原delivery更新当前摘要与资源范围；远程4090/CUDA/实际权重推理尚未运行。RM仅前插保留写入前全部原字节。

## 2026-12-06：交付Samsone356M LoopedQwen与134M CoT λ0.01两个checkpoint的四项可比eval

按用户批准方案隔离新增code/RSmol/samsone356m_loopedqwen_eval/和samsone134m_cot3_eval/，入口分别run_samsone356m_loopedqwen_eval_3090.sh、run_samsone134m_cot3_eval_3090.sh。固定356M route samsone356m_s2_l14_25x3_loopedqwen_fp32_3epochs_gbs64_v1/formal_20261205_232636931715154的step12789与134M route samsone134m_audiomcq_cot3_l11_25x4_lora8_gate_fp32_2epochs_gbs128_lambda0p01_v1/formal_20261205_121958817266841的step8912，均formal/checkpoints/model--step-STEP.ckpt，不查latest。继续本地Windows代码→GitHub→远程Linux权重/数据/执行；未自动git add/reset/commit/push、安装依赖或提交生产GPU。原训练、Samsone全套旧eval及共享vendor/存储/评分代码保持。

两个模型虽均schema4，分别按固定route/完整recipe与结构恢复，不能互换。原356M或134M初始化严格加载转FP32，安装正确训练模块后完整加载模型，最后启用cache；不在恢复后重装新增模块。检查保存合同自身checksum、实际rows对应完整geometry/总step/完成epoch游标、精度、初始化SHA、全部state键/shape/dtype/finite、冻结原值及冻结checksum、embedding/head别名/加载后逐值一致。历史源码SHA记溯源，不恢复optimizer/scheduler/RNG、不扫描训练集。LoopedQwen另核对AdapterConfig、max_passes8/t_max3及七槽条件表；CoT核对数值λ0.01和过滤policy，N直接读checkpoint，不硬编码旧570701/8918。总8912须对应每轮4456/完成[2,0]，N在相应ceil区间且与保存geometry全部字段一致；356M总12789/完成[3,0]，历史272824/4263每轮。

356M原32层960维/15:5GQA，固定T3及56逻辑KV槽：L1～13 anchor、L14～25第一遍core LoRA OFF、第二/三遍原WorkspaceEntry和12mixer/core LoRA ON、coda L26～32 LoRA ON、norm一次。条件(0,1)/(1,0)；所有audio/SEP/text统一递归，mixer读上一遍最终L25当前对应token，原RMSMatch顺序/仅gs的tanh/其他raw门控/六投影/七槽保持。原参数全冻结，新7,807,488；无Whisper中间记忆/音频特殊回注/concat gate。LoRA上下文按原contextmanager finally恢复，异常不串遍。

134M原30层576维/9:3GQA，答案路径75逻辑KV槽：L1～10→[L11～25+该遍独立LoRA+共享gate]四遍→L26～30基础层→norm/head一次。四套循环LoRA rank8/alpha16/七投影、原W+2*(B@A)有效矩阵和Parameter对象保持，gate在逻辑block25/40/55/70，首遍也融合。严格恢复循环LoRA4,884,480、步骤tail LoRA407,040和gate664,128；正式完全不调用步骤tail/三条辅助出口，不生成或拼接CoT，λ不是推理乘数。模型四循环75层区别于训练联合四出口90次block调用/四norm；答案正式一次norm。

各逻辑执行独立KV槽，参数共享、原物理layer_idx不变；prefill完整音频/SEP/text，增量只新增文本，旧audio/SEP留在各遍缓存，原音频每题一次编码。首题prefill+两增量对原训练decoder无cache完整重算，FP32 atol/rtol1e-4且top1相同；浅copy参考共享不可变权重，不额外复制完整GPU模型。有无观察的完整生成IDs/原文/prefix/题面tokens一致才继续，每步层/LoRA或gate轨迹、一次norm/等长KV/有限FP32 logits检查；异常清理hooks。新两包所有输出身份统一JSON round-trip，覆盖真实HF配置id2label整数键保存变字符串的续跑问题，不改旧评测、不删身份字段；真实变化仍拒绝。

评测协议严格沿用此前原134M/356M：FP32参数/前向、batch1/eval/inference_mode/无AMP和TF32/seed1234；SoundFile各声道先16k再mono/首30s或右补480000/原Whisper/50audio和两SEP，原题选项顺序、原生归一化和精确answer cue，题后无EOT/固定256补齐。原公开API/HF greedy单beam/cache/max100/EOS0/原decode-strip，生成原文直接原官方scorer，无likelihood/标签提取/改写。MMAU1000 Parquet物理序/官方ID/ID.wav优先否则原bytes；MMAR1000原metadata/空选项编号；空答计1000分母，坏题停止补缺。逐题参考比较成功native FP32的metadata/scorer/prompt/题序/音频内容，默认原134M成功根，也可reference-root显式选已成功原356M根，不跳过缺失/失败参考；模型规模/训练数据/监督差异仍记溯源。

每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1、mellow_c8204d8/Transformers4.54.1。两入口各mmau/mmar或all，一次all对本模型CPU加载一次再分别提交两任务；四项并发申请四卡，也可逐项复用。独立输出根samsone356m_loopedqwen_eval_fp32_step12789_v1与samsone134m_cot3_eval_fp32_step8912_v1，各下model/指定run/step/benchmark；日志按包隔离。原输出锁、完整身份/checksum/逐题fsync/partial尾备份/续跑补缺保持；完整1000后仍准入模型/输入但不再生成，只重跑官方评分。最终必须evaluation_report PASS/rows_completed1000/原官方reported_rows1000及PASS，SUBMITTED不代表完成。

最终离线CPU59/59通过、0skip、约260秒，原43项＋两包新增16项，报告audit_reports/samsone_recursive_checkpoint_eval_validation.json。首轮15项14过，一项评分后读取日志的测试漏import storage；修复测试并补充真实HF身份续跑测试后完整回归通过，保留历史。真实小native32/30、非零LoRA/门控，eager和SDPA三长度六增量及多token块hidden/logits对原训练重算；实际LoopQwen各module条件/上一遍最终记忆/异常context恢复、CoT四bank/四gate/步骤tail调用0/扰动tail不改回答/每bank影响输出/答案对joint最终出口；完整官方tokenizer/真实FP32 head/原公开生成/EOS100/hook清理、生产960/576 meta完整新增库存；真实schema4序列化/错误结构、条件表、λ、实际geometry、原值/别名/checksum拒绝；四组各1000合成题原官方scorer/25%夹具和250空答分母/恢复及参考拒绝，真实Bash参数链、无Torch无资产预览均通过。音频encoder/features、初始生产模型准入、封存检查和vc是明确夹具；本地Py3.13/Torch2.15CPU/TF4.54.1及测试专用torchaudio ABI适配不进入生产。远程实际checkpoint/CUDA/3090显存吞吐/真实分数尚未运行。

20份Python3.10源码、四Bash入口/README六块Bash、131原来源LF摘要保持、每包442项同步清单路径存在/Git未忽略及空白检查通过。沙箱拒读既有torchaudio/Bash信号管道后获准离线沙箱外验证，无安装联网。两README/sync_files与audit_reports/samsone_recursive_checkpoint_eval_delivery.json给固定checkpoint、训练/推理差异、同步/四项命令/参考/输出及恢复。用户本地按任一新包sync_files审阅commit/push后远程RSLAM根git pull --ff-only，分别bash code/RSmol/run_samsone356m_loopedqwen_eval_3090.sh mmau、mmar，以及run_samsone134m_cot3_eval_3090.sh mmau、mmar。RM仅前插保留写入前全部字节，初始982955字节尾部及其SHA同时核对。

## 2026-12-06：交付Eureka Instruct原生S2冻结底座LoopQwen L9～L21三遍训练，8×5090/2epochs/GBS32

按用户最终确认的配方新增独立code/RSmol/eureka_s2_l9_21x3_loopedqwen/及run_eureka_s2_l9_21x3_loopedqwen_8gpu_5090.sh。本地Windows代码→GitHub→远程Linux模型/封存数据/执行。复制Samsone已验证的LoopQwen可训练公式、DDP、checkpoint、staging基础后隔离改造；parent_sources.json记录六份复制前LF摘要，保留Jason Titus MIT和本地LoopQwen来源摘要。既有Eureka推理/eval/tracing/angular、全部Samsone训练与共享vendor未修改。未自动stage/commit/push、安装依赖或提交远程任务。

初始化固定当前models/Eureka的cslys1999/Eureka-Audio-Instruct；独立训练加载器绕过旧推理runtime的一可见GPU限制，CPU严格核对完整权重/配置/tokenizer/mel和active head别名，计算节点再次校验。原模型先移入目标设备，再记录Parameter身份和安装新增模块。Whisper、原MoE adaptor、embedding/绑定head、全部28层及原norm/QK norm完全冻结，原模块eval；新增可训练参数白名单、实际库存和优化器去重/原参数排除检查保持。

完整原Qwen3 28层，L1～8为Prelude、L9～21含端点为13层共享Core、L22～28为7层Coda；8+13×3+7=54逻辑block。原生全序列音频/模板/题目/答案统一处理。前端/Prelude/第一遍Core no_grad/detach且core LoRA OFF；第二遍Entry(A,M1)+13×Mixer(当前,M1)→原block+core LoRA得到M2；第三遍读取M2同结构得到M3；原Coda+coda LoRA、final norm/head各一次。M2不detach，共享梯度自然求和。直接适配Transformers4.57.6的Qwen3 block/mask/RoPE接口，不引入Qwen3.8混合注意力四层边界限制；不变更原物理层参数，不使用Whisper中间层或模态分支。

Entry/Mixer rank128，core/coda LoRA rank16/alpha32/dropout0，严格q/k/v/o/up/down六投影。保留max_passes8的七槽pass/rem表、t_max3，额外两遍上下文(0,1)/(1,0)；仅0/1槽有任务梯度，不宣称其他槽已训练。新增参数18340928=Entry851968+13Mixer7641088+core LoRA6389760+条件表17472+coda LoRA3440640，原可训练0。保留来源初始化/原始门控公式：state gate有tanh，其余门控无tanh；门控和offset0、LoRA B0、entry/mixer B std1e-3。T1控制绕过新增Entry/Mixer及全部LoRA，训练后仍可对照原单遍。训练禁用activation checkpoint和KV cache。

固定8×pdgpu-5090、64CPU、256G、单节点原镜像docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1及Eureka环境/Transformers4.57.6。micro1×GA4×8=GBS32，2epochs/seed1234。底座BF16，BF16 autocast覆盖新增低秩投影，新增参数/梯度/AdamW moments FP32；norm/RMS/门控融合/CE FP32，残差回BF16，无GradScaler/TF32。统一maxLR1e-4/min5e-6、ceil5% warmup后cosine；矩阵WD.01，新增norm/gate/pass-rem表WD0，新增梯度clip norm1。只在最终遍监督完整S2答案+单EOS；输出head前选择受监督前驱位置，64位置分块CE，避免构造prompt全词表logits。micro token mean→实际GA mean→活跃rank mean，尾批无重复补齐/丢弃。

数据仍为封存data/Mizar/s2_samsone_paths_filtered_v2原S2 StrongAC直接答案/AVQA，使用sample_key到原录音的验证映射及原始input/answer字符串，重新建立Eureka索引，不沿用Samsone小写/ASCII/BPE/30秒/audio50/500token设置。原生SoundFile FP32→mono/16k→pad1280→NumPy mel128→chunk3000完整录音；音频在user文本之前、原processor/chat template且enable_thinking=False。真实模板测试发现Omni对完成assistant历史与多模态user后的generation prefix渲染不同，已固定从原生推理prefix逐token续接答案/EOS151645；空think块及全部音频/user/前缀mask=-100。显式2D全有效mask，经原HF causal mask和位置编码处理，跨遍位置相同；每条loader新建NativeInputs，避免audio_info线程串行状态污染。超原生context带样本/path失败，不静默截断。

N按实际seal；历史272824时8526更新/轮、总17052、warmup853、尾批24各rank实际GA3，半轮保存4263/8526/12789/17052。新namespace为eureka_instruct_s2_l9_21x3_loopedqwen_bf16_2epochs_gbs32_8gpu5090_v1/formal_<timestamp>/formal。完整checkpoint含原/新增全部state、七槽表、具名AdamW、调度游标、各rank RNG及代码/数据/初始化/环境合同；仅同路线同合同原outer root最新完整未完成checkpoint可恢复。输出flock独占，durable metrics恢复保留备份，逐轮精确覆盖，最终冻结state与完整checkpoint重读一致才TRAINING_PASS。metrics含更新耗时、rank0峰值显存、loss/LR/梯度及定期门控RMS。旧28槽单遍evaluator不能直接加载此结构，后续生成需54逻辑cache。

默认共享原始录音读取，不强制消耗tmpfs。--audio-read-mode stage可开启去重原字节后台复制，全部完成后在更新边界切换；tmpfs/cgroup须容纳全量原始文件加64GiB余量，退出仅清理带本作业token的新命名空间。CPU只核metadata/seal/stat和新token索引，不解码全库；计算节点每个来源运行真实输入/T1对原HF/零初始化T3和三遍轨迹探针。

最终12/12离线CPU检查通过、0skip，约117秒，audit_reports/eureka_s2_loopedqwen_validation.json。生产配置meta实际库存/冻结dtype/优化器唯一入组、真实小Qwen3-28/Whisper2/MoE与完整Eureka tokenizer/template及WAV、原生前缀/答案mask/初始化T1=T3、训练后T1对原HF、masked CE独立对照、BF16反向/FP32新增梯度/原值保持/未用槽零梯度、FP64独立Entry/Mixer/条件LoRA公式全部梯度通过。独立复制两份Core展开的输出及共享梯度和/Entry-Mixer/coda梯度对照、因果性和异常上下文恢复通过。两真实CPU Gloo进程使用显式小几何运行生产trainer两轮，包含空rank尾批，轮内和轮边界恢复最终模型及AdamW逐tensor相同；正式CLI仍固定8rank。完整checkpoint/旧路线或精度/冻结值和槽形状损坏拒绝、stat-only预检、staging原字节/owner、真实Bash中CPU失败零提交/一次vc资源/torchrun8和空格路径通过。vc/conda/torchrun为显式夹具，CPU音频ABI适配仅测试使用；未加载生产权重或运行CUDA/NCCL/5090，不报告实际显存、吞吐或收敛。

14份源码Python3.10语法、两Bash入口及README四块Bash语法通过，新增文本LF/无尾空格，60项同步路径存在且未被Git忽略，复制前来源保持。首轮修正真实模板边界假设、warmup端点的浮点尾差和Windows Bash夹具PATH；最终全套通过。沙箱拒读已有测试依赖后获准沙箱外离线验证，无安装联网。用户本地git add --pathspec-from-file=code/RSmol/eureka_s2_l9_21x3_loopedqwen/sync_files.txt后审阅commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_eureka_s2_l9_21x3_loopedqwen_8gpu_5090.sh。支持--check-args/--preflight-only；恢复--resume-checkpoint原outer_root/formal/checkpoints/model--step-STEP.ckpt自动定位原root。RM只前插，以下写入前全部字节保留。

## 2026-12-05：交付Samsone356M S2原版LoopQwen gated_workspace全序列三遍训练

用户先要求调研并明确确认前不写训练代码，确认PLAN后授权复制隔离实现。新增code/RSmol/samsone356m_s2_l14_25x3_loopedqwen/及run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh；从原八卡frozen_adapter仅复用资产/原生数据/DDP/staging/完整恢复基础，架构按本地LoopQwen原版looped_qwen38.py移植，不改已有八卡/四卡/concat/full路线和共享vendor。301份来源LF摘要保持。工作区中其他任务已有layer_reversion等修改保持，RM仅前插保留下方当前全部字节。本地Windows核心代码→GitHub→远程Linux权重/数据/训练，未自动stage/commit/push、安装依赖或提交GPU。

固定来源looped_qwen38.py LF SHA7a0cb5a0e6d1d751a003555f74ef5df54156d783a0e09d36479039c1a964d77f，来源清单loopedqwen_sources.json包含trainer/vLLM公式/上游tests和license摘要；LICENSE.LoopQwen保留Jason Titus MIT。PyTorch可训练公式翻译，原Samsone32层SmolLM2/Llama与Whisper/projector/词表/mask/RoPE保持，不替换Qwen GDN/Flash/MoE/HC，不运行MLX/vLLM。原完整models/Samsone/samsone_356m_model_bf16.ckpt strict加载转FP32后安装新增模块，所有原参数/原norm/SEP/embedding/绑定head冻结且eval（projector dropout关闭），原可训练数0。

L1～13全序列anchor A→第一遍原L14～25（core LoRA关闭、无entry/mixer、no_grad/detach）M1→Entry(A,M1)+12层[mixer(当前,M1)→原层+core LoRA]得M2→Entry(A,M2)+同12层得M3→原L26～32+coda LoRA→final norm/head。32物理/56逻辑block、entry2/mixer24/coda一次/norm一次。第二/三遍及coda保留反向，M2不detach，适配共享参数自然两次求和不额外除2/3。整个序列audio/SEP/text统一处理，没有decoder模态切片、Whisper中间层hook/记忆、CA、额外FFN、音频特定projector/alpha或SEP单独reset；只用原音频最终输出/原pooler/projector构造原生50audio两SEP文本序列。

WorkspaceEntry：ns=Norm_s(Mprev)、na=Norm_a(A)，delta=Linear128→960(Linear1920→128(cat(ns,na)))，无bias/激活；X=A+tanh(gs)*(RMSMatch(ns,A)-A)+gm*delta。仅gs有tanh，gm直接使用。RMSMatch保留sqrt(mean(ref²)+eps)/sqrt(mean(src²)+eps)的原序、eps1e-6，新RMSNorm eps1e-5/scale1。每层mixer：u=Norm(Mprev_final_L25)，delta=B(A(u))960→128→960，Xmixed=X+delta_kappa*X+gamma*delta；gamma/dkappa不加tanh，dkappa初值0。entry/mixer A Gaussian std1/sqrt(in)、Bstd1e-3、全部gate/dkappa/offset0。门控为base+pass[p_idx]+rem[rem_idx]，静态通道向量广播全tokens。保留max_passes8/7槽、t_max3，第二遍(0,1)、第三遍(1,0)，只训练0/1槽，未训练槽不宣称已训练深度。raw gm/gamma/dkappa不保证硬有界，保留有限性/clip，来源探针与首步及每25更新记录RMS/有效门控幅度（rank0最后micro诊断）。

LoRA每层严格六投影q/k/v/o/up/down，不含MLP gate_proj；core12层rank16/alpha32/scale2/dropout0，第一遍OFF、额外两遍ON且共享A/B，并使用rank gate1+pass_delta+rem_delta。coda遵循min(12,len(coda))故L26～32七层同六投影rank16，无pass/rem，一次执行；原W全部冻结。LoRA A Gaussian std1/sqrt(in)、B0，条件表0。每次原层前向显式绑定上下文并finally恢复，异常/T1路径不串遍，本路线禁用activation checkpoint。T1控制关闭全部core/coda LoRA并绕过entry/mixer，训练后仍原单遍。

实际完整960维/MLP2560/KV320 meta库存新增7807488=7.807488M：entry399360、12mixers3306240、core LoRAAB2580480、core pass/rem16128、coda LoRAAB1505280。七槽全计、共享不乘三；audit核对库存/Parameter对象/tie、原参数ID和具名optimizer双排除。初始gate/B0导致首步部分任务梯度0正常，缺失或非finite梯度拒绝，后续分支学习/未用槽零梯度另测。

配方8×pdgpu-3090/64CPU/256G/1node，micro2/GA4/GBS64、3epochs/seed1234、mellow_c8204d8/原镜像。统一新增maxLR1e-4/min5e-6、ceil5% min→max warmup后cosine至最后真实更新min，跨epoch不重启。AdamW(.9,.999)/eps1e-8；矩阵WD.01，norm/gate/pass-rem scales（包括二维表）WD0，两个组LR相同。参数/前向/梯度/moments全FP32，无AMP/TF32/scaler/cache/gradientcheckpointing；GA/DDP归约后仅新增参数clip global norm1。最终遍仅原生答案EOS CE、coda一次，无KL/MTP/DFlash/LoopCD；这是循环架构复现，原coding/retention/变深度/LoRA独立LR训练配方不冒称完整复现。

只读复用封存data/Mizar/s2_samsone_paths_filtered_v2原S2 StrongAC直接答案＋AVQA，拒绝merged weak/CoT，不重建manifest/补回剔除行。完整360M tokenizer/BPE/34111映射、原录音路径/seal/stat、SoundFile各声道16k后mono/首30s或补480000、原native空pretext/50audio两SEP/精确answer cue/完整answer和一次EOS/500超限失败保持。microbatch token均值→实际GA均值→活跃rank均值、全轮shuffle无补齐丢尾保持。CPU只stat不全库解码；shared-first后台原字节去重复制/tmpfs+32GiB余量/完整后边界统一切本地/producer回收和owner-token清理保持，独立前缀samsone_s2_loopqwen_356m_l14_25x3_。

route/output/index根samsone356m_s2_l14_25x3_loopedqwen_fp32_3epochs_gbs64_v1，formal_<timestamp>/formal，log/samsone356m_s2_l14_25x3_loopedqwen。N取实际seal；历史272824时4263步/轮、总12789/warmup640/尾56每rank2+2+2+1；半轮保存2132/4263/6395/8526/10658/12789、keep4。schema4完整checkpoint含全部原/新增参数及7槽条件表、adapter_config、具名AdamW/moments/scheduler/游标/各rank RNG/完整代码数据初始化资产环境合同，仅本路线同合同原outer root最新完整未完成checkpoint full-resume；旧frozen_adapter/concat/full/槽位配置拒绝。结束需三轮覆盖/[3,0]/冻结state不变/最终完整checkpoint重读和复制完成通过，才TRAINING_PASS。旧evaluator不支持本结构，后续cache须56逻辑槽。

完整本地离线CPU16/16通过、0skip，约167秒，audit_reports/samsone356m_s2_loopedqwen_validation.json。真实小Whisper4/native32 eager/SDPA原生loss/causality、全序列entry/mixer/audio/SEP梯度/第一遍LoRAOFF且detach、额外遍/codaON、异常上下文恢复、无中间hook；初始化T1/T2/T3和已扰动adapter的T1对原单遍逐值一致。FP64原式独立entry/mixer/条件LoRA输出及全部梯度对照、两份独立适配core展开与共享梯度和/共享entry-mixer和coda梯度通过。实际960维15:5 GQA/core+coda+所有adapter反向、生产meta库存/optimizer唯一入组/原梯度0、首步zero init后学习与未用槽任务梯度0通过。两个真实CPU Gloo进程用明确小batch测试几何跑生产trainer三轮含空rank尾批，连续、轮内/轮边界恢复最终全部模型及AdamW逐tensor相同，max abs0；正式仍8rank。sealedS2/stat-only/merged拒绝、LR12789步/完整尾批覆盖、strict checkpoint/坏原值/旧route/坏条件表拒绝、staging原字节/owner清理、实际Bash预检/单次vc/CPU失败零提交/torchrun8/失败清理通过。小模型/合成mel及S2、vc/conda/CUDA是明确夹具；生产原checkpoint/CUDA/NCCL/3090显存吞吐及收敛未跑。

首批4项数值检查通过，交付git whitespace检查发现新文件CRLF；只规范新文本为LF后完整16项通过，未发生训练数值失败。沙箱阻止已有SoundFile后获准沙箱外离线验证，无联网安装。16份Python3.10源码、两Bash入口/README三块Bash、320项同步路径存在/Git未忽略、301来源LF保持、限定本路线空白/diff检查通过；用户其他工作区修改不纳入修复范围。README给完整架构/库存/配方/训练/恢复/边界，PLAN状态更新为已交付。

用户本地git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_loopedqwen/sync_files.txt后审阅commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh。可先--check-args或--preflight-only；首次不传resume，恢复--resume-checkpoint原outer_root/formal/checkpoints/model--step-STEP.ckpt自动定位原outer root。SUBMITTED/READY_FOR_GPU不当作训练完成。

## 2026-12-05：修复Samsone356M层回退实验worker身份JSON误判，输出改v2

用户回传all四rank均在worker加载/准入后、条件生成前报worker input/model/environment/source identity differs from coordinator。旧日志未保存字段差异；本地真实LlamaConfig/WhisperConfig立即复现必现缺陷：to_dict().id2label在内存为整数键0/1，run_config.json落盘读回为字符串键"0"/"1"，旧worker直接Python dict比较必定失败，即使全部权重/数据/环境相同。此前14项CPU测试以简化配置与绕过worker.main的条件调度夹具未覆盖这条边界，不能据其认定远程启动已通过。

admission.identity现在对包含全部字段的binding统一做JSON round-trip，记录identity_format=json_roundtrip_v1，CPU准入返回与GPUworker及保存run_config使用同一表示；不忽略id2label、不去除配置/权重SHA/音频catalog/源码/环境版本校验。新增严格JSON-pointer逐字段比较，保留类型、缺失与null差别；真实不一致仍在推理前拒绝，rank报告保存identity_mismatches的路径/expected/actual，并写identity_actual.json，报错包含字段路径。worker启动回归实际执行生产worker.main，四全新CPU子进程从真实HF配置、CPU准入写入ownership配置再经worker读回，GPU/模型加载/条件计算为明确夹具；同配置跨gate到达条件函数，错checkpoint保持拒绝且不进入推理，结构化诊断落盘。更改配置label值、两checkpoint/层bank/metadata/scorer/catalog/tokenizer/config/版本/源码/协议/窗口等继续拒绝。

默认namespace改samsone356m_full_s2_layer_reversion_mmar_fp32_step12789_v2，保留远程v1失败记录及目录，不删除、不强行续写旧source身份。修复后同一入口all（或4/8）自动新v2，用户原更正的full正式checkpoint与donor、54窗口/共享基线、原MMAR1000/原官方评分、FP32及四3090资源全部保持。README说明原因、新目录、诊断及旧测试限制；同步清单路径无需增加。用户本地审阅git add --pathspec-from-file=code/RSmol/samsone356m_layer_reversion/sync_files.txt后commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_layer_reversion_4gpu_3090.sh all，不传旧output-root/output-dir。

完整17/17离线CPU回归通过0skip，约148.3秒；旧55×1000四CPU进程/官方scorer/两图/续跑、真实小native32数值等继续通过，新增真实HF配置序列化与4个worker.main启动gate、真实变化拒绝三项。audit_reports/samsone356m_layer_reversion_validation.json保留旧14项历史，delivery更新摘要/修复范围/生产状态与旧交付历史；15份Python3.10语法、279份原来源LF摘要、330同步路径及diff检查通过，两Bash入口与此前验证源码相同。本地测试依赖沙箱拒读后获准离线复验，无安装联网。远程v1已由用户运行且失败；本修复v2实际CUDA/生产权重启动与准确率尚未验证，不声明远程已成功。未自动stage/commit/push或提交远程作业。RM本次只前插并保留写入前全部字节。

## 2026-12-05：Samsone356M 单程 full S2 MMAR 4/8层参数回退滑窗实验

按用户确认的全部32物理层及更正后的单程full checkpoint，实现独立code/RSmol/samsone356m_layer_reversion/与run_samsone356m_layer_reversion_4gpu_3090.sh。本地Windows只改代码，经GitHub同步远程Linux权重/数据/执行。微调权重固定samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261203_171653358432114/formal/checkpoints/model--step-12789.ckpt；donor固定models/Samsone/samsone_356m_model_bf16.ckpt。不用循环/concat gate。4层L1–4至L29–32共29窗口，8层L1–8至L25–32共25窗口，stride1。整block全部state含q/k/v/o、MLP与两个RMSNorm恢复发布值转FP32，保留微调projector/其他层/final norm/全部非block状态；原生L1→32与32KV槽。每条件前后及异常退出逐值核对并恢复完整微调基线，无累积回退。

原生356M加载后先克隆donor，再用现有schema1/full合同严格恢复step12789/cursor[3,0]/封存272824条3epochs/GBS64/FP32、初始化SHA、合同checksum、完整键/shape/dtype/finite、冻结原值/checksum及embedding/head tie。只恢复模型；训练源码仅历史溯源，不恢复optimizer/RNG或扫描训练集。MMAR原1000题顺序/空槽、SoundFile→各声道16k→mono→首30s/补480000、Whisper50/两SEP、原生题面/精确answer cue、FP32无AMP/TF32/seed1234、greedy/单beam/cache/max100/EOS0保持。每条件首题prefill+两增量对no-cache与有无观察生成一致；原回复直接原官方scorer，空答保留1000分母。成功原native FP32参考严格核对输入，默认134M原成功mmar，也可reference-root指定原356M成功根目录。

每target一个4×pdgpu-3090/32CPU/128G/1node原镜像/mellow_c8204d8作业，四卡各完整模型按条件rank::4独立推理，无梯度同步；导入Torch前绑定scheduler卡，四不同GPU UUID及完整覆盖验收。target4/8各独立width4/width8输出，各测基线，共56条件56000正式生成；all一个作业共用一次基线，55条件55000正式生成，另有首题对照。默认outputs/RSmol/samsone356m_full_s2_layer_reversion_mmar_fp32_step12789_v1/{width4,width8,all}。逐题raw/progress/fsync/partial备份、身份锁/补缺/错身份与坏完整行拒绝；源码变化应新namespace。完整后analysis输出两种宽度各一张准确率+基线虚线/下降pp+零线双面板PNG/SVG，并有CSV/JSON、四分类、排名及correct→wrong/wrong→correct逐题配对。drop=baseline−window，窗口重叠不可相加。CPU分析无Torch/权重/音频且只读raw；缺Matplotlib保留数字、状态PASS_NUMERIC_PLOTS_UNAVAILABLE/退出2，可在已有绘图库环境重画，无自动安装。

本地最终14/14离线CPU验证通过0skip，约158.2秒，audit_reports/samsone356m_layer_reversion_validation.json。真实小native32全54窗口/整层参数及norm/异常恢复/Parameter与tie保持、独立逐层load参考/eager及SDPA六增量与chunk/原公开生成cache与观察对照、真实schema1序列化恢复与拒绝通过。四真实CPU子进程用明确模型/GPU准入夹具跑完整55×1000合成MMAR并实际原官方评分、配对统计、两图PNG/SVG、完成续跑零新生成；真实fsync13+987/partial备份/错误progress与身份/篡改输入参考拒绝，无Torch CPU分析、真实Bash三target/空格参数/4卡资源链和CPU失败零vc、协调器CUDA隐藏/恢复及失败输出保护通过。夹具25%及±25pp不是生产分数。Python3.13.5/Torch2.15.0+cpu/Transformers4.54.1，本地测试专用torchaudio ABI适配不进入生产；未加载生产checkpoint/CUDA或运行远程3090，不报告真实准确率/显存/吞吐。

15份Python3.10语法、两个Bash及README 4块Bash、279份原来源LF摘要保持和同步路径/diff检查交付，详见audit_reports/samsone356m_layer_reversion_delivery.json与独立README/sync_files。本地按该sync_files审阅后git add/commit/push，远程RSLAM根git pull --ff-only；分别bash code/RSmol/run_samsone356m_layer_reversion_4gpu_3090.sh 4及8，或推荐all一个共享基线作业。未自动stage/commit/push或提交生产GPU。RM只前插，以下写入前原字节完整保留。

## 2026-12-05：Eureka已有raw回复新增纯CPU首选项字母评分

用户报告reply-only题面后很多回复只有选项字母，要求基于outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1/{mmau,mmar}/raw_generations.jsonl，只比较归一化后的第一个输出选项，不比较预测正文。本次独立新增code/RSmol/scripts/rescore_eureka_first_option.py，仅Python标准库，默认同时两项各完整1000题；直接读取raw sample的id/row_index/choices/answer及generation.generated_text，不读权重/音频/官方预测JSON、不导入Torch/Transformers/NumPy/SoundFile，不生成、不用vc、不依赖当前源码身份。脚本位于scripts独立文件，不在eureka_audio.common的生成source_files清单，不改变现有推理/eval或分析运行源码与身份。

预测用Unicode NFKC、casefold、空白和Markdown清理后，只识别开头独立字母及常见Answer/Option/Choice/the correct answer/答案是等前缀；支持B/b)/(B)/[B]/全角字母。只取首项，后面正文或其他字母全部忽略，不在解释正文找后续选项；首项超范围/空槽不改取后项。GT仅为取得原始选项槽，使用保存answer对choices的唯一规范化匹配，或明确GT字母/字母加对应原文；重复歧义不猜。MMAR空槽保留原编号；空输出、无法解析、超范围、空槽、GT歧义/未映射均保持1000分母计错并分别记录。坏JSON/重复ID/非连续行或题数不足直接报错，不修复或改写raw。

指标明确为custom_first_option_accuracy_not_official_text_score，与原官方文本评分并列。输出独立root/first_option_scores_v1/first_option_summary.json、mmau/mmar_first_option_report.json及各details.jsonl；终端打印correct/total和百分比、无法解析/无效槽/未映射GT。原raw_generations、evaluation_report、official_evaluation等文件保持。支持--root/--benchmark all|mmau|mmar/--output-dir，默认root为用户给的reply_only_v1；--expected-rows默认1000。

本地7/7针对性CPU标准库测试通过，约0.9秒：两项各1000合成回复50%及完整分母、首字母后错误正文仍按字母、预测正文不能救错字母、大小写/全角/常见前缀、首无效不改后项、空槽及GT歧义、坏JSON与重复ID拒绝；fresh -I进程用import guard禁止模型/音频依赖仍可完整运行，原输入和官方文件SHA全部不变。沙箱拒绝临时目录写入后获准沙箱外离线复验，无安装联网。两新源码Python3.10语法和58项eval同步路径/diff检查通过。真实远程回复和新准确率未读取或运行，不能报告真实分数。

README补规则/CPU命令/产物说明，eval sync_files补脚本和测试。用户本地按code/RSmol/eureka_eval/sync_files.txt审阅commit/push，远程RSLAM根git pull --ff-only，再python code/RSmol/scripts/rescore_eureka_first_option.py --root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1；可在登录节点任意Python3.10+运行，不提交GPU。未自动stage/commit/push或接入覆盖官方scorer。RM仅前插，以下原字节保留。

## 2026-12-05：Eureka MMAU/MMAR eval追加用户指定reply-only原句

用户明确要求完整MMAU/MMAR在问题和选项之后追加：Reply only with the correct option's letter and exact text, without any explanation or discussion of other options. 本次新增eureka_eval/prompt.py作为单一指令来源，精确保留大小写/撇号/标点，原问题选项后换行一次追加，放入原生user文本，不加system、不传GT。catalog/raw sample保存benchmark_prompt为追加前原题、prompt为真正传模型的完整文本；CPU提交准备与GPU逐题迭代使用同一构造，重复生成对照也用同一新增题面。

完整eval protocol schema3记录answer_instruction及placement，默认独立outputs/RSmol/eureka_instruct_eval_bf16_sdpa_t512_reply_only_v1/mmau和mmar，旧t512_v2等结果保留、旧protocol拒绝混写续跑。显式100也隔离为t100_reply_only_v1。默认仍512新token、BF16/两处SDPA/原生完整音频chat template/thinking关闭/greedy/单beam/cache/repetition1.05/EOS151645及PAD151643、原官方scorer和完整1000分母；原回复直接评分，不后处理提取或把字母替换正文。新题面需重新生成，不能仅对旧输出重评分。

benchmark及stage1共用submit按mode选择eval专用题面/协议/默认目录，原infer小样本及单音频仍原题面/原目录/原schema2。eureka_audio原模型/输入/生成/data/common和Samsone共享源码未改；eureka_analysis/tracing/angular运行源码也未改，不影响此前v2分析mask修复合同。仅给analysis同步清单补新eval文件依赖，并由eval同步清单一并交付这一txt变更，不改变分析计算源码身份。可选原Samsone成功参考改为核对benchmark_prompt与原prompt一致，同时校验新prompt恰为原题加指定句并记录已知差异，数据/选项/音频摘要/官方metadata/scorer等继续严格对比。

完整27/27离线CPU测试通过0skip，约48秒，audit_reports/eureka_eval_validation.json。新增指定句精确内容与placement、选项空槽/大小写及改GT不改prompt、真实Eureka tokenizer/template/音频mel一致，准备与迭代一致、旧prompt protocol拒绝、原参考题面及篡改后拒绝；原两项各1000合成题用原官方scorer仍25%夹具且250空答保留分母，1001次调用实际含新增句，13+987恢复、无Torch无权重/音频CPU重评分、原cache联合验收/原生小Qwen3/Whisper及真实Bash等继续通过。默认512和显式100/512六个eval提交参数往返通过，资源仍pdgpu-3090/1GPU/8CPU/32G、preview无Torch。测试用合成benchmark/模型准入及vc夹具，本地Py3.13/Torch2.15CPU/TF4.57.6及测试torchaudio ABI适配不代表远程生产权重或新题面GPU分数。

56项eval同步路径存在未忽略、38份Python3.10源码、原10份共享源码LF摘要保持和diff检查通过；audit_reports/eureka_eval_delivery.json更新最新摘要/验证和reply_only_prompt_update。README及两份推理/eval计划更新；未新增额外审计工具、安装依赖或自动stage/commit/push/提交GPU。用户本地git add --pathspec-from-file=code/RSmol/eureka_eval/sync_files.txt后审阅commit/push；远程RSLAM根git pull --ff-only，再bash code/RSmol/run_eureka_eval_3090.sh all --max-new-tokens 512，也可分别mmau/mmar，每项一个单卡3090作业。主要分数继续在evaluation_report.json及official_evaluation.txt。RM仅前插，以下原字节保留。

## 2026-12-05：修复Eureka tracing的None mask分派差异，分析输出改v2

用户回传旧v1 MMAR四rank和MMAU rank00/01均在screening首题controls抛same-shape prefill/capture/repeat equality failed。调用栈表明已进入实际worker前向对照，旧异常合并四项equal且未保存失败controls，无法仅凭这段确定是cache/no-cache、观察前后还是重复状态。不能把此前完整eval的BF16增量cache数值诊断直接当本次结论，也未认定FA2/环境缺失或OOM。

核对实际已安装Transformers4.57.6和官方同版masking_utils/sdpa_attention发现明确问题：attention_mask=None且past_key_values=None时，即使连续position_ids也始终生成packed_sequence_mask并禁止is_causal_skip，no-cache得到显式4D下三角mask；cache prefill有DynamicCache则跳过packed检测，可不传显式mask使用is_causal及GQA。旧CPU真实小模型数值碰巧相等，掩盖了不同GPU分派；现测试直接验证旧首层mask为[1,1,S,S]而cache为None，且实际可见性都是相同因果。这是已复现的实现差异，旧远程没有分项误差，不能断言它是唯一根因或已远程修复成功。

eureka_analysis/runtime统一在原生外层、clean/silence和所有backbone前向传入全1二维attention mask，固定batch1/完整连续序列和因果可见性，仍按原位置RoPE，旧None或含padding0的mask明确拒绝。无改SDPA后端/BF16/音频完整处理/问题/候选/筛选/RR/patch方式，无加allclose阈值/epsilon/clip或FP32替代。controls保留严格dtype/shape/finite/逐值相等，分开记录cache_prefill_logits、capture_logits、repeated_logits、repeated_states、native_prefill_logits、attention_dispatch、layer0_logits和last_layer_logits，首层实际mask/query/causal flag进入报告。AnalysisControlError携具体失败项和结构化误差，tracing/ angular在抛出前保存controls文件，并在rank error.json内嵌报告，避免只返回合并错误。

新protocol记录explicit_all_valid_2D_same_causal_dispatch_v2，四项默认output_name后缀改4gpu5090_v2；保留旧失败v1，不删除/覆盖/把旧源码身份强行续跑。题面/token/音频/顺序未变，完整原生输入manifest及input_protocol保持v1并复用；不要显式--output-dir指回旧v1。三项tracing和angular都通过共享runtime修复。README/两计划更新。原eureka_audio/eval/stage1和Samsone运行代码未改，已有512评测及prompt追加方案本轮不实施。

完整21/21离线CPU回归通过0skip，约142秒，audit_reports/eureka_analysis_validation.json。真实小28层Qwen3/Whisper/MoE/完整tokenizer/template、真实WAV与双mel分块、None mask分派差异及统一二维mask后严格控制通过；缓存logit、观察logit、重复logit/raw状态和native重放分别错误注入均拒绝且失败报告落盘，不通过放宽检查。原四真实CPU Gloo进程的完整筛选/空patchrank/7层中断恢复/56patch/再跑不重复/13题angular、全5000合成输入冻结、Parquet bytes/array、无Torch CPU重算/default2000bootstrap与绘图/真实Bash和vc夹具均继续通过。本地Py3.13/Torch2.15CPU/TF4.57.6，生产5090实际复跑仍待回传，不加载生产权重、不联网安装。102同步路径存在未忽略；变更源码Python3.10及diff检查通过。

本地按code/RSmol/eureka_analysis/sync_files.txt审阅后git add/commit/push；远程RSLAM根git pull --ff-only，再执行run_eureka_mmar_tracing_4gpu_5090.sh和run_eureka_mmau_tracing_4gpu_5090.sh，ReasonAQA/angular原入口也自动用v2。资源仍每项4×pdgpu-5090/32CPU/128G/原镜像/Eureka。未自动stage/commit/push或提交生产GPU；RM仅前插，以下原字节保留。

## 2026-12-05：交付Samsone356M S2 concat gate最终checkpoint两项可比eval

按用户批准计划隔离新增code/RSmol/samsone356m_s2_concat_gate_eval/及run_samsone356m_s2_concat_gate_eval_3090.sh。固定samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1/formal_20261204_162009193873395/formal/checkpoints/model--step-12789.ckpt，不查找latest。用户原路径.ckptt按讨论暂作笔误，默认.ckpt；如实际确为.ckptt可显式--checkpoint完整路径，无自动改名或回退。本地Windows代码→GitHub→远程Linux权重/数据/执行流程保持；未运行git add/reset/commit/push或提交生产GPU。

schema2，原封存S2 StrongAC直接答案＋AVQA/272824条/GBS64/3epochs/4263步每轮/完成[3,0]；完整原356M初始化转FP32后安装原训练concat gate模块，再严格恢复全部训练值，最后启用cache。L1～13→[L14～25＋共享gate]×3→L26～32，共32物理/56逻辑block。gate为共享Linear1920→960/1,844,160参数，三遍包括第一遍均融合当前完整core输入previous与candidate，gate在逻辑block25/37/49之后，作用所有当前序列位置；末尾norm一次。原projector/全部decoder/norm/gate均恢复，冻结Whisper/pooler/SEP/embedding及绑定head核验。无Frozen Adapter的Whisper记忆/LoRA/额外音频回注。

严格检查固定route/schema/完整recipe/geometry/step/cursor/FP32、保存合同自身checksum、原初始化SHA、全部state键/shape/dtype/finite、冻结参数逐值与冻结checksum、绑定embedding/head别名及恢复后逐值；训练源码SHA仅记历史溯源，不恢复optimizer/scheduler/RNG、不扫描训练集。56独立逻辑KV槽适配三次共享core，参数对象和物理layer_idx不变。首题prefill＋两增量对原训练no-cache完整重算，FP32 atol/rtol1e-4及top1一致；浅copy参考共享不可变权重避免额外复制完整GPU模型。正式原公开Samsone356M/HF生成，有无观察的完整IDs/原文/prefix/文本tokens一致；每步56层/三次gate位置/一次norm/等长cache/有限FP32 logits检查，用后清理hooks。

评测protocol与此前samsone356m_eval逐字段相同：FP32/批1/eval/inference_mode/无AMP和TF32/seed1234，SoundFile各声道16k→mono/首30s或补480000/原Whisper/50audio及两SEP，原题选项顺序/原生归一化/精确answer cue，题后无EOT/固定256补齐。原生greedy/单beam/cache/最多100新token/EOS0/decode-strip，原文直接原官方scorer，不用字母likelihood或答案改写。MMAU1000 Parquet物理序/官方ID及ID.wav优先否则原bytes，MMAR1000原metadata及空选项编号；空答仍计完整1000分母，坏题停止后补缺。

原成功native评测参考核对metadata/scorer/全题序/prompt/音频内容；默认仍134M FP32结果，可reference-root显式选已成功原356M结果，不跳过缺失/失败参考。新包和独立namespace避免影响此前full/Frozen Adapter四项源码身份/输出/续跑。每项pdgpu-3090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8/TF4.54.1；all一次CPU准入后提交两个任务，可分别mmau、mmar。默认outputs/RSmol/samsone356m_s2_concat_gate_eval_fp32_step12789_v1/l14_25x3_concat_gate/formal_20261204_162009193873395/step-12789/{mmau,mmar}。原输出锁/checksum/逐题fsync/partial尾备份/身份拒绝/补缺保持，完整后准入模型和输入但不再生成，仅重新官方评分。以evaluation_report PASS及完成1000/原官方1000分母PASS为准，SUBMITTED仅入队。

本地最终完整59/59 CPU验证通过0skip、约148秒，原43项＋新增16项；audit_reports/samsone356m_s2_concat_gate_eval_validation.json保留初轮16项及最终回归。真实小native32/56逻辑槽/nonconstant已学习gate、eager/SDPA三长度六步和多token增量hidden/logits对原训练重算、首轮与三轮gate输入及边界、原公开生成/原完整tokenizer/真实FP32 head/EOS100/异常hook清理、生产960维meta/15:5GQA库存和实际960维gate运算、实际schema2序列化/严格拒绝、两项各1000合成题原官方scorer/25%夹具及250空答分母/13＋987续跑/参考拒绝、实际Bash参数链和无Torch无资产预览通过。音频features/encoder、初始生产模型准入、封存数据检查和vc为明确夹具；本地Python3.13/Torch2.15CPU/TF4.54.1，测试专用torchaudio ABI适配不进入生产。远程checkpoint/CUDA/3090峰值显存吞吐/真实分数尚未运行。

11份Python3.10语法、两个Bash脚本及README三块Bash语法、111份原来源摘要保持、327项sync路径存在未忽略和空白/diff检查通过。沙箱拒读已有torchaudio/Bash信号管道后获准沙箱外离线检查，无联网安装。交付说明/sync_files及audit_reports/samsone356m_s2_concat_gate_eval_delivery.json给完整恢复范围和验证。用户本地审阅后commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_concat_gate_eval_3090.sh mmau及mmar；也可all一次提交两项。RM仅前插并保留写入前全部字节，包含其他任务刚新增的λ=0.01记录；原任务开始时942525字节仍逐字节为尾部，完整摘要见交付报告。

## 2026-12-05：Samsone四循环过程监督权重改为λ=0.01

按用户要求修改现有隔离训练samsone_cot3_l11_25x4_lora：总loss从La+0.1Lc改为La+0.01Lc，Lc仍为三次步骤loss平均。contract.PROCESS_SUPERVISION_WEIGHT=0.01为生产单一数值来源，model使用该值，RECIPE新增数值process_supervision_weight且loss描述同步。原四循环/LoRA8alpha16/辅助tail仅Lc/最终禁用tailLoRA、其他trainable总loss、无步骤EOS、学习率分组、8×3090/FP32/micro1×GA16/GBS128/2epochs及旧映射补查后未mapping过滤不变。

新route/defaultoutput/indexcache为samsone134m_audiomcq_cot3_l11_25x4_lora8_gate_fp32_2epochs_gbs128_lambda0p01_v1；入口文件名不变，--check-args显示La+0.01meanLc，新时间戳log。首次从原发布checkpoint重新训练，不传旧λ=0.1的resume；旧route/recipe/code不满足完整恢复合同，既有旧checkpoint/日志目录保留，不自动停止旧运行作业。新λ同合同checkpoint仍支持完整续训。CPU索引代码身份改变会自动新缓存，无需删旧目录。

本地18/18完整离线CPU复验通过0skip，audit_reports/samsone_cot3_l11_25x4_lora_validation.json保留所有历史；实际loss与逐参数梯度独立断言用0.01，步骤LoRA仅Lc/第四轮LoRA仅La保持；数值权重旧0.1的checkpoint即便重算自身checksum也拒绝。两真实CPU Gloo进程以过滤后的9条合成数据执行2epochs/尾空rank/轮内与轮边界恢复，最终模型/AdamW逐值一致及RNG一致、两轮18条。旧映射补查/丢弃清单hash、native30层/官方tokenizer、576维GQA/eager/SDPA、真实Bash8卡资源/一次vc/预检失败零提交等通过。未加载生产权重/CUDA/NCCL或远程3090训练，不安装联网。

交付核对原18母本文件保持，16份Python3.10语法、两个Bash入口/README四块Bash、117同步路径及diff/空白通过。README给λ/新namespace/首次不resume说明。用户本地按sync_files.txt审阅git add/commit/push后，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh。未自动stage/commit/push、提交GPU或停止旧任务。以下原RM字节前插保留，交付报告附本次原始bytes/SHA。

## 2026-12-04：CoT四循环训练复用旧AudioMCQ映射，未匹配行直接过滤

用户回传CPU索引对AudioCaps/audiocaps_audios/9T1QT2OQ0iM_560.wav报无精确封存映射，明确允许未mapping行直接丢弃，补充先尝试旧AudioMCQ映射。该异常只说明参考映射未覆盖，不能认定磁盘音频不存在。仅修改隔离samsone_cot3_l11_25x4_lora数据准入/汇总；模型/LoRA/loss/LR/8×3090/GBS128/2epochs保持，未自动stage/commit/push或远程提交。

优先查封存ac_full_avqa_merged_v1/provenance.jsonl；未找到时自动读取其binding.inputs.historical_audit指定的旧resolved_paths.tsv（生产为outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv）。核对旧表bytes/SHA256，复用原audit_paths，只接受field=audio_path、原始raw_path精确相等、唯一status=exists绝对路径。旧表不存在则用封存映射并过滤其余；存在但变化拒绝。歧义/失败旧记录不补回，不搜索推断文件名。仍未映射的原行直接排除，原生成manifest/seal不改写，其他schema/token/音频stat/解码损坏保持拒绝。

新增封存index/dropped_unmapped.jsonl逐条记录sample_key/source_manifest_index/source_dataset/id/audio_path/reason/metadata摘要；index.json.audio_mapping及CPU准入/config_audit/最终training_report记录input_rows/retained_rows/dropped_unmapped_rows/dropped_source_counts/retained_by_mapping/旧表状态，校验输入=保留+丢弃及各源/方法计数守恒。保持原序并重编连续索引，probe仅取保留行，全被丢弃则不提交GPU。每10000输入行打印扫描/保留/丢弃数；完成打印COT3_INDEX_COMPLETE和index_dir，缓存复用为COT3_INDEX_REUSED。

旧表身份/可用状态进入数据seal，新代码/过滤policy绑定索引，重跑自动新缓存，无需删旧失败缓存。geometry取保留N，sampling/epochs/warmup/LR/保存点/总更新数按实际重算，不再固定570701条/8918步；完成为training_report PASS且optimizer_steps=geometry.total_steps/日志TRAINING_PASS。README及--check-args更新，远程git pull --ff-only后重跑bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh即可，无新增必填参数。

最终18/18完整离线CPU验收通过0skip，报告audit_reports/samsone_cot3_l11_25x4_lora_validation.json保留旧15项、过滤17项、旧映射3项定向和最终18项实际执行记录。验证旧表补回/歧义失败排除/缺失退化/变更拒绝、丢弃hash/cache、跨来源消失后probe/原序/原生成字节保持、mapped目标损坏不得过滤、all-unmapped拒绝；129→127使实际准入总updates4→2。两真实CPU Gloo进程用11→9条合成数据执行生产联合训练/尾部空rank/轮内和轮边界恢复，最终模型/AdamW逐值相同及RNG一致，两轮记18条。其余真实native30层/官方tokenizer/576维9:3 GQA/四出口loss梯度等通过。已有依赖离线沙箱外运行，无安装联网；远程过滤数量/原权重/CUDA/NCCL/3090显存吞吐未验证。

交付检查18母本来源、16份Python3.10语法、2个Bash入口与README四块Bash/117同步路径存在未忽略/diff和空白通过。以下原RM全部字节前插保留，交付报告记录本次前插前bytes/SHA，包含此前已有编辑。

## 2026-12-04：交付Samsone356M S2两个最终checkpoint的四项可比eval

按用户批准方案隔离新增code/RSmol/samsone356m_s2_eval/和run_samsone356m_s2_eval_3090.sh。固定full/formal_20261203_171653358432114与l14_25x3_frozen_adapter/formal_20261204_160943771896231，均为用户指定完整route下model--step-12789.ckpt，不搜索latest。两者为封存S2 StrongAC直接答案＋AVQA，272824条/GBS64/3epochs/4263步每轮/完成[3,0]。继续本地Windows核心代码→GitHub→远程Linux权重/数据/执行，不自动commit/push或提交生产GPU；其他任务已有修改和暂存状态保留。

保持原samsone356m_eval协议完全相同：FP32参数/前向、batch1、eval/inference_mode、无AMP/TF32、seed1234；SoundFile各声道16k→mono/首30s或补480000/原Whisper，50audio/两SEP，原题与选项顺序、原生归一化及精确answer cue，题后无EOT/固定256补齐。原公开Samsone356M和HF greedy/cache/单beam/最多100新token/EOS0/decode-strip，生成原文直接交原官方scorer。MMAU Parquet物理序/官方ID/ID.wav优先否则原bytes及MMAR空选项编号保持，各完整1000，空答计分母，坏题停止补缺。

严格仅模型恢复schema1/full或schema3/Frozen Adapter：完整recipe/geometry/route/step/cursor/FP32、保存合同自身checksum、原356M初始化SHA、全部state键/shape/dtype/finite、冻结权重逐值与冻结checksum、embedding/head别名和加载后逐值检查。历史训练代码SHA只记溯源，不恢复optimizer/scheduler/RNG、不扫描训练集。full保持32层原cache。Frozen Adapter复用原八卡训练adapters/recurrent，原参数全冻结、新11,561,477含LoRA3,256,320；不套concat gate或另一路direct_4gpu。

每题原Whisper/pooler/projector正常一次，局部hook捕获四层raw block（第4层在final LN前），同窗池化150及原独立投影/归一化。完整prefill保留三轮音频回注/SEP重置、两文本entry/24mixer和一次final norm；56逻辑KV槽分离共享物理层的三遍。增量只处理新增文本，旧音频/SEP留在各轮cache，不重复追加音频；参数对象、物理layer_idx和已训练值不变。记忆/局部hook在正常或异常后清理。首题prefill＋两增量对原训练无cache完整重算，FP32 atol/rtol1e-4且top1相同；有无观察的完整IDs/原文/prefix/文本tokens及adapter Whisper记忆一致才继续。正式每步检查轨迹/有限FP32 logits/KV长度及adapter各模块次数。

复用原成功评测的完整输入比较：默认仍134M FP32结果，可显式reference-root选已成功356M原生结果；metadata/scorer/完整题序与音频内容必须一致，模型权重和prefix不要求相同，不绕过缺失或未成功参考。每模型CPU准入一次，再分别提交MMAU/MMAR。每项pdgpu-3090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1；all提交四项，也可单模型两项/单项。独立根outputs/RSmol/samsone356m_s2_eval_fp32_step12789_v1/<model>/<固定run>/step-12789/<benchmark>；逐题fsync/输出锁/checksum/partial备份/身份拒绝及补缺保持。完整后同命令不再生成、重新官方评分；最终必须evaluation_report PASS且1000完成/官方1000分母PASS，SUBMITTED不代表评测完成。

最终离线CPU59/59通过、0skip、约255秒，audit_reports/samsone356m_s2_eval_validation.json保留初轮夹具缺tokens_map失败、修复后14项复验及最终全回归。包含原43项和新16项：真实小Whisper4/32物理层/56槽、完整原tokenizer、打开gate与非零LoRA的eager/SDPA三长度六步及多token增量全新hidden/logits对原训练重算、真实FP32 head原公开生成及EOS100边界/记忆清理、生产960维meta库存/15:5 GQA、实际schema1/3序列化/严格拒绝、四组各1000合成题原官方scorer/空答分母/恢复、真实Bash参数链与无Torch无资产预览。mel、原始权重准入、输入封存准入和vc为明确夹具；本地Python3.13/Torch2.15CPU/TF4.54.1及测试专用torchaudio ABI适配不代表远程checkpoint/CUDA/3090显存吞吐/真实分数已通过。

11份Python3.10语法、两个Bash入口和README三块Bash语法通过；117份原来源摘要保持，308项同步清单和交付报告见samsone356m_s2_eval/sync_files.txt及audit_reports/samsone356m_s2_eval_delivery.json。本地审阅后按清单git add/commit/push；远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_eval_3090.sh all，或mmau/mmar分别带--model full和--model l14_25x3_frozen_adapter。README给完整命令/预检/参考切换/输出/恢复。RM仅前插，以下934535个原字节和初始已有编辑完整保留并核验SHA。

## 2026-12-04：交付Eureka三项tracing与ReasonAQA5000 angular（各4×5090）

按用户批准方案隔离新增code/RSmol/eureka_analysis/、eureka_tracing/、eureka_angular/和四条run_eureka_*_4gpu_5090.sh入口。复用并隔离复制Samsone356M的存储、四卡绑定、统计、Kneedle及绘图和Mizar的原始音频payload解析；原eureka_audio/eval及Samsone356M分析源码未改，原有无关Frozen Adapter直读路线修改保留。继续本地核心代码→GitHub→远程权重/数据/vc作业流程；未自动stage/commit/push或提交生产GPU。

每项pdgpu-5090/4GPU/32CPU/128G/1node，原镜像和Eureka环境。四进程导入Torch前各绑定一张scheduler可见卡，各完整模型，Gloo协调；四项同时提交共申请16GPU，也可依次复用四卡。CPU隐藏CUDA准备环境/完整原题池，实际BF16/SDPA加载及运行对照只在计算节点。默认模型/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka；默认source为data/mizar_mmar1000_letters_eot_v1、mizar_mmau1000_letters_eot_v1及data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1各manifest.json，不要求先运行Samsone，也不读取其他模型selection。ReasonAQA两项共享独立Eureka完整5000输入manifest。

原问题/选项大小写从question_original/choices_original或ReasonAQA original_record重建，保留原序/空槽/未映射GT/分组；原生Eureka音频全录音mono→16k→pad1280→mel→3000帧分块、chat template、thinking关闭。分析统一追加裸小写字母或yes/no指令，逐题完整上下文单token/边界校验；完整151936维FP32 logsoftmax/FP64 exp，不在候选间归一化。正式分析无生成/cache，已有512-token eval及官方scorer保持独立，分析准确率不当官方生成分数。

捕获原生音频注入后实际backbone embeddings，后续完整Qwen3 28层重放，避免外层重建embeddings覆盖干预；token_type_ids==3为音频，其余有效位置均为文本，包含模板/音频边界/助手起点。静音与每题源率/声道/样本数一致，经原Whisper/MoE，只替换音频位置并核对全部文本、补齐、mel分块和位置。静音音频embeddings缓存最多两项。同作业内检查原生prefill重放/同形状cacheprefill/观察及重复采集/RoPE、h0和L28末层恢复；逐题末层完整raw logits等于clean。未把此前BF16增量cache数值容差策略挪到分析对照。

tracing分别覆盖MMAR1000/MMAU1000/固定ReasonAQA5000，Eureka重筛clean正确、silence错误、GT概率下降；前两项追踪全部合格，Reason按seed1234全局顺序取前500后原序输出，不足500或零合格明确非零结束。筛选只存分数，最终入选才缓存28×T×2048原始BF16状态，按题有界读取和28层独立patch；T256时每题28MiB，500题约13.67GiB另加prefix。RR无epsilon/clip、逐题比值再平均，原分组/分位数/gap敏感性/2000按题bootstrap保持。angular全5000，每卡1250，一次正式clean前向采h0～h28共29边界并核对末层norm输入；29×29矩阵/span1～14/范数及相对更新、双向Kneedle和2000整题bootstrap，保留None/端点/shape caution。合并FP32状态约1.106GiB。

原子状态/metadata、逐行fsync、sealed journal、partial尾备份、输出锁及身份校验支持select→all和中断补缺。tracing完成标记/逐层完整覆盖、angular raw_complete/原始状态校验后才写最终报告。analyze/plot可只读原始结果在CPU重算，验证时禁止Torch导入仍通过默认2000统计及三类tracing/八类angular图导出；新bootstrap设置隔离统计子目录。默认输出outputs/RSmol/eureka_instruct_{tracing_mmar,tracing_mmau,tracing_reasonaqa,angular_reasonaqa}_native_bf16_sdpa_28layers_4gpu5090_v1，主要统计在analysis_b2000_seed1234；README列全部实际路径和恢复方式。

最终完整17/17 CPU测试通过、0skip，约132秒，报告audit_reports/eureka_analysis_validation.json。真实小28层Qwen3/两层Whisper/MoE、完整原生tokenizer/template和真实WAV验证独立hook patch、29 raw边界、原生prefill和31.25秒双分块不裁剪、同长静音、全151936分母；5000合成题输入冻结/源变更拒绝及MMAU合成Parquet bytes/array波形与ID通过。四真实CPU Gloo进程验证筛选/空patch rank/两入选题56patch、7层后中断及partial尾后恢复、完整再跑无重复、13题angular完整合并。分布式模型/GPU准入是明确合成夹具，不能当生产通过；本地Python3.13/Torch2.15CPU/TF4.57.6，torchaudio扩展ABI适配和缺图像视频processor仅测试。实际生产权重、5090 CUDA、峰值显存/吞吐/筛选数量/曲线尚待远程。

102项sync路径均存在且未忽略，33份生产Python3.10源码、五个Bash入口及空白检查通过；Bash读取依赖被沙箱拦截后获准离线沙箱外完成，无安装联网。本地git add --pathspec-from-file=code/RSmol/eureka_analysis/sync_files.txt，审阅后commit/push；远程RSLAM根git pull --ff-only，分别bash code/RSmol/run_eureka_mmar_tracing_4gpu_5090.sh、run_eureka_mmau_tracing_4gpu_5090.sh、run_eureka_reasonaqa_tracing500_4gpu_5090.sh、run_eureka_angular_reasonaqa5000_4gpu_5090.sh。SUBMITTED只代表入队，以最终完整覆盖和analysis_report为准。RM仅前插，以下原字节保留。

## 2026-12-04：Eureka三项tracing与ReasonAQA5000 angular规划为各4×5090

用户要求参照Samsone356M三项tracing和angular准备Eureka实验，本轮只调研与计划，未实现分析运行代码或提交GPU。新增code/RSmol/eureka_instruct/TRACING_ANGULAR_PLAN.md并在总计划前置链接；取代旧分析阶段暂按四张3090的建议。当前Samsone三项tracing实际入口已为_4gpu_3090，用户给的旧_8gpu_3090不再存在。每项计划pdgpu-5090/4GPU/32CPU/128G/1node、原镜像/Eureka环境，四完整独立模型与Gloo协调；四项同时排队总申请16GPU，可依次复用四卡。

保留原MMAR1000/MMAU1000/固定ReasonAQA5000和原组别；Eureka原生chat/full recording/BF16/SDPA/28层2048维。旧ReasonAQA prompt已小写化，需用original_record恢复原题；分析拟追加只答裸小写标签或yes/no指令、完整上下文单token校验、151936全词表FP32 logsoftmax/FP64 exp，tracing/angular同输入。512只影响已有生成eval，这四项不自回归生成。原生backbone输入边界捕获避免外层重建embeddings覆盖；token_type_ids==3为音频，其余有效位置为文本。静音源与每题同采样率/声道/样本数，经同一Whisper/MoE，仅换音频embeddings。

tracing由Eureka重新筛clean正确/silence错误/GT概率下降，Reason按原seed1234顺序前500，其余全部合格；28层独立文本恢复、无epsilon/clip的逐题RR及原2000bootstrap。先筛分数再仅缓存最终入选状态，按题/有界窗口读取，避免母本全部状态常驻内存。angular使用全部5000、h0～h28共29原始边界、29×29矩阵/span1～14和双向Kneedle/2000整题bootstrap。预期四条_4gpu_5090入口在新计划中明确标为尚不存在。只更新计划文档及本记录，不新增审计工具、不改已交付eval，不触碰其他任务现有修改；真实显存/筛选量/曲线和GPU验收仍待实施与远程运行。

## 2026-12-04：Eureka推理与完整eval默认生成上限改为512

本次完整CPU23/23通过、0skip，约73秒；默认512和显式100/512两项vc参数往返均正确且预览无Torch导入，默认t512_v2输出隔离。Python3.10、54同步路径/原共享10份LF摘要与diff检查通过，真实512完整评测仍待远程提交。

用户明确要求生成上限512并重新提供提交命令。本次将eureka_audio.common.parser的--max-new-tokens默认值、protocol默认limit、runtime.generate默认limit由100改512；仍允许显式100。配置/数据/原生模板/完整音频/BF16/SDPA/greedy/cache/repetition1.05/EOS/PAD和官方scorer全部保持，只有生成预算改变。独立默认输出eureka_instruct_eval_bf16_sdpa_t512_v2/mmau及mmar（试跑同t512），旧t100结果保留且不混写；不强行恢复旧源码身份目录。

实际命令远程RSLAM根：bash code/RSmol/run_eureka_eval_3090.sh all --max-new-tokens 512，分别提交两项各1000、每项pdgpu-3090/1GPU/8CPU/32G/1node、原容器/Eureka。README/两计划/推理说明同步更新。现有提交参数链测试期望512，原100预算评分/恢复夹具明确传100，不因默认值改变而掩盖历史恢复合同。本轮未新增审计工具、自动stage/commit/push或提交GPU，真实512分数待远程结果。

## 2026-12-04：交付 AudioMCQ 三步过程监督、Samsone134M 四循环 LoRA 训练

按用户确定计划，从 samsone_s2_l11_25x3_concat_gate 复制隔离新增 code/RSmol/samsone_cot3_l11_25x4_lora/ 及 run_samsone_cot3_l11_25x4_lora_3090.sh；18份母本 LF SHA256 保持。继续本地 Windows 核心代码→GitHub→远程 Linux 权重/数据/执行流程，未自动 stage/commit/push、安装依赖或提交远程GPU。

保留原物理30层，L1～10一次，共享L11～25四轮，各轮独立LoRA8/alpha16；原共享concat/channel gate每轮聚合，W0/bias−2，完整BPTT。前三轮聚合状态各经共享L26～30＋同一套步骤LoRA，监督question_analysis、audio_description_1、audio_description_2；辅助tail输出不回流。第四轮经原tail、禁用步骤LoRA，监督完整答案。七个q/k/v/o/gate/up/down矩阵覆盖，A Kaiming/B零，scale2/dropout0；新增LoRA5,291,520，原共享gate664,128。可微有效权重保留基础Parameter对象，四分支共享音频一次编码/投影，一次联合forward/backward，每数据每epoch只记一次。

总loss La+0.1*mean(Lc1,Lc2,Lc3)。所有可训练基础参数包括后五层基础权重/final norm接受总loss；步骤LoRA仅在Lc图，最终不用；第四轮循环LoRA仅La可达。原Whisper/pooler、SEP、embedding/tied head冻结，projector和其余decoder训练。步骤直接使用manifest保存的1～60个Samsone native IDs，不加EOS；答案完整归一化文本加一次EOS0，不截60。四个独立teacher-forcing目标流共用原问题/有序选项/native answer cue、50audio/两SEP，答案不读gold CoT；任一完整流>500直接失败。

默认数据为 outputs/RSmol/audiomcq_cot3_full_4x4090_v1/run_001 的完成seal和OK manifest，按用户回传训练570701条，361失败排除。原封存 ac_full_avqa_merged_v1 只供精确音频映射/stat，不供标签或额外AVQA样本。映射读封存provenance candidate，覆盖对S2去重后不在旧train.jsonl的S1相对路径；冲突/缺映射/变更拒绝，不猜basename。CPU索引重算原生tokenizer/34111映射核对步骤dict/IDs，只stat不全库解码；缓存绑定代码/数据/完整tokenizer。原SoundFile各声道16k→mono/首30s或补480000/Whisper、共享直读先行及全量后台原字节staging保持，tmpfs/cgroup需原音频＋32GiB余量，错误含sample_key/row/path。

资源8×pdgpu-3090、64CPU/256G/单节点，micro1×GA16×8=GBS128，2epochs/seed1234；固定FP32/无AMP/TF32/裁剪/cache/checkpointing。使用原mellow_c8204d8/Transformers4.54.1和原镜像，不能用Qwen生成环境。原LR分组保持：loopbase4e-5→2e-6，gate＋全部新LoRA8e-5→4e-6，其他2e-5→1e-6；原AdamW/.01WD及ceil5%warmup/cosine。N570701时4459updates/epoch、8918总、warm446、尾77，四保存点2230/4459/6689/8918。无补样丢尾，原micro token mean→实际GA mean→活跃rank mean规则保持。

独立route/output/index为 samsone134m_audiomcq_cot3_l11_25x4_lora8_gate_fp32_2epochs_gbs128_v1。schema4保存全部冻结/新增权重、具名AdamW/moments、LR/cursor、各rank RNG和代码/数据/环境/初始化合同，仅同路线最新未完成checkpoint完整恢复。原三循环checkpoint/错误bank/旧schema拒绝。四循环答案参考路径不使用步骤LoRA；之后eval需对应新适配器，不能直接套旧三循环loader。完成以formal/training_report.json PASS和日志TRAINING_PASS为准，SUBMITTED/READY_FOR_GPU不是训练成功。

本地最终15/15完整CPU验收通过、0skip、约176秒，报告 audit_reports/samsone_cot3_l11_25x4_lora_validation.json 保留初始映射失败和历次修复/复验。覆盖真实小30层FP32原生decoder/官方完整tokenizer/真实WAV、独立四分支递推和CE/causal prefix、总loss梯度线性组合、Lc对tailbase/norm可达而La对tailLoRA不可达、第四轮LoRA不受Lc、改tailLoRA不改La、A首步零梯度后学习、冻结和全checkpoint拒绝；真实576维9:3 GQA LoRA前后向及eager/SDPA全参数梯度对照。两真实CPU Gloo进程执行生产联合训练、空rank尾批、轮内和轮边界恢复，最终模型/AdamW逐值相同及Python/NumPy/CPU RNG一致，合成9条两轮总18条而非72。音频encoder/features/合成数据与vc/conda接口为明确夹具。沙箱拒读既有torchaudio/Bash信号管道后获准离线沙箱外运行，无安装联网；本地Torch2.15CPU/TF4.54.1及测试专用torchaudio ABI适配不代表远程CUDA/NCCL/3090显存吞吐/原checkpoint/真实收敛已验证。

交付检查16份Python3.10语法、两Bash入口/README四块Bash语法、117项同步存在/Git未忽略/空白/diff通过，audit_reports/samsone_cot3_l11_25x4_lora_delivery.json记录，原18文件保持。README给完整合同/环境/资源/数据映射/输出/恢复；本地 git add --pathspec-from-file=code/RSmol/samsone_cot3_l11_25x4_lora/sync_files.txt 后审阅commit/push，远程RSLAM根git pull --ff-only，再bash code/RSmol/run_samsone_cot3_l11_25x4_lora_3090.sh。支持--check-args/--preflight-only/--data-dir/--audio-reference-dir。RM仅前插，以下原全部字节按rm_before.json核验保持，包含任务开始前已有编辑。

## 2026-12-04：Eureka v2 两项各前5题真实推理通过，准备完整100-token eval

用户回传MMAU/MMAR均INFERENCE_PASS、completed5、error=None；两项首题cache_route=STRICT_FP32_WITH_NATIVE_BF16_TOP1、bf16_strict=FAILED，符合v2把BF16数值误差与缓存正确性分开的合同。长度停止分别MMAU3/5、MMAR1/5，说明100个Eureka新token预算下存在截断，不能记成全EOS完成或默认512已验证。用户要求完整eval命令，本次沿用已试跑的BF16/SDPA、greedy/cache、repetition1.05、max_new_tokens100及原生输入/官方评分；不隐式切512。正式MMAU/MMAR各1000仍未运行完成，试跑成功不当完整eval PASS。

已核对当前入口run_eureka_eval_3090.sh all --max-new-tokens 100通过eureka_eval.submit进入vc，分别提交两个pdgpu-3090/1GPU/8CPU/32G/1node作业、原容器/Eureka环境；正式默认输出eureka_instruct_eval_bf16_sdpa_t100_v2/mmau和mmar。远程RSLAM根可直接执行，无需再改运行代码；重复同命令按相同身份补缺，完整后CPU重评分。本轮仅新增本记录，未自动提交GPU或commit/push。

## 2026-12-04：交付Samsone356M Frozen Adapter四卡直读共享存储训练

按用户批准计划，从samsone356m_s2_l14_25x3_frozen_adapter复制隔离新增code/RSmol/samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu/及run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh。原八卡staging路线和共享依赖273份来源LF摘要保持。继续本地Windows核心代码→GitHub→远程Linux权重/封存数据/源音频/作业流程；未自动暂存、commit/push、安装依赖或提交远程GPU。

新资源pdgpu-3090/4GPU/32CPU/128G/1node，micro2×GA8×4=GBS64、3epochs/seed1234。CPU准入、recipe/geometry、vc -g4和torchrun4一致；原mellow_c8204d8/镜像保持。所有模型架构与训练规则保持：原参数全冻结/可训练0，新11.561477M；L14～25三遍/56block/三遍全序列LoRA16/音频alpha回注/Whisper1～4跨注意力/文本entry与12个text-only mixer，完整BPTT、原module eval及projector dropout关闭。model/adapters/recurrent/initialization/native文本六份计算与前处理源码对八卡逐LF相同。LRmax1e-4/min5e-6/ceil5% warmup+cosine、AdamW矩阵WD.01及gate/norm/biasWD0、FP32/无AMP/TF32/cache/gradientcheckpointing、新参数clip1保持。

计算节点直接打开封存索引中的/hpc_stor03/...原音频路径；登录节点仅CPU预检与提交，不作为音频转发服务或GPU训练节点。只读复用s2_samsone_paths_filtered_v2原S2 StrongAC直接答案＋AVQA，seal/stat/完整原序/原录音映射、拒绝merged weak/CoT不变，不重建manifest或补回剔除行。CPU不解码全库，元数据/token索引缓存保持。每rank默认4 loader线程按当前GA窗口读取；解码前后验证封存bytes/mtime，并比较同一次读取的完整节点stat，接受跨挂载device/inode差异，拒绝读取中替换；不可访问/损坏/变化带sample_key/row/path全rank失败。SoundFile各声道16k后mono/首30s或补480000/Whisper及原native50audio两SEP/精确answer cue/完整answer和一次EOS/仅答案EOS CE/500超限失败保持。

新包完全不含staging.py，无Stager导入/复制线程/tmpfs目录/容量检查/读取切换/暂存清理，不接受stage-root/stage-token/stage-workers；execute仅直读。config/recipe/admission、config_audit、metrics、checkpoint、最终report记录shared_direct或staging=false；启动拒绝错误模式和旧staging字段。CPU和计算节点仍要求源路径可访问，不自动换数据源。全程按原microbatch token均值→实际GA次数均值→活跃rank均值训练，精确shuffle无补齐丢尾。历史N272824时更新仍4263/12789/warmup640、六保存点和keep4不变；完整更新每rank16条/8次micro2，尾56每rank14条/7次micro2。四卡与八卡的micro分组/归约不同，不承诺逐位相同；单卡micro2显存不因减卡下降，共享存储吞吐待实测。

新route/output/index根samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_fp32_3epochs_gbs64_v1，formal_<timestamp>/formal，log/samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu独立。schema3完整checkpoint保存全部冻结/新增参数、具名AdamW/moments、scheduler、游标、四rank RNG、读取模式和代码数据初始化资产环境合同；仅本路线同合同原outer root最新完整未完成checkpoint full-resume，旧八卡staging/concat/单遍或错误读取模式拒绝。三轮覆盖/[3,0]/原权重不变/最终checkpoint重读和共享源seal/stat通过后才TRAINING_PASS，没有等待复制完成这一步。

本地18项CPU检查全部通过、0skip（分轮复验），audit_reports/samsone356m_s2_frozen_adapter_direct_4gpu_validation.json的acceptance汇总，previous_runs保留历史。首轮18项中17项通过，四进程训练成功结束后，新增测试读Windows子进程日志遇到UnicodeDecodeError；只修正测试日志读取后单独复验四进程连续/轮内/轮边界恢复项通过，生产身份e5737cdbd805705dd7de02344cff07c03856121dcced0ee418f9676b2d4fae62未变。四个真实CPU Gloo进程按生产4×micro2×GA8/GBS64执行65条合成S2三轮、空rank尾批；拦截copyfile/rmtree并逐rank检查全部实际音频路径来自原清单，全程无staging。轮内恢复最终模型/AdamW逐值相同；轮边界两者最大差异7.450580596923828e-09，在预设16×FP32epsilon相对/尺度绝对容差内；冻结值/更新计数/Python/NumPy/CPU RNG精确一致。

其余检查包括真实小Whisper4/native32 Llama的eager/SDPA原生loss/causality、音频三次回注/SEP隔离/24mixer/三遍梯度、首步zero init后学习与原参数冻结；完整960维生产meta库存、真实960维15:5 GQA与adapter反向、逐query显式融合CA及全部梯度对照、三份独立core梯度求和；direct源路径与坏文件/读取中替换拒绝、CPU stat-only/S2格式/旧route和mode拒绝、全部LR和四卡完整/尾批覆盖、真实Bash单次vc/CPU失败零提交/torchrun4/失败不触发staging清理。16份Python3.10语法、两Bash入口/README三块Bash、316项同步存在/Git未忽略、源码保持与空白/diff检查通过。沙箱阻止已有SoundFile后获准沙箱外离线验证，无联网安装。小模型/合成mel与S2、vc/conda/CUDA接口是明确夹具；生产原checkpoint/CUDA/NCCL/3090显存吞吐/共享存储速度及收敛未验证。

README给完整配方、直读语义、架构库存、同步/提交/完整恢复和边界。用户本地git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu/sync_files.txt后审阅commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu_3090.sh。支持--check-args预览、--preflight-only只CPU、--loader-workers和路径覆盖。首次不传resume；恢复传--resume-checkpoint原outer_root/formal/checkpoints/model--step-STEP.ckpt，入口自动定位原outer root。SUBMITTED/READY_FOR_GPU不表示训练完成。RM仅前插，下面原全部字节保持并核验SHA。

## 2026-12-04：Eureka两项远程诊断支持BF16形状数值差异，缓存验收改为v2

用户回传mmau/mmar各原序首题run20261204_090848_057473的三步简要诊断。两项step0完全相等；所有采样步原BF16/SDPA与BF16/math的top1、RoPE position、KV结构都正确。MMAU step1/2默认maxabs.5/.25、mean.08987845/.04285885，math max.46875/.25；MMAR默认max.375/.375、mean.05978079/.04650014，math max.375/.3125。FP32/math两项全步严格atol/rtol1e-4通过、top1一致，MMAU step1/2 max6.29425e-5/4.00543e-5，MMAR4.86374e-5/4.76837e-5；parameters_restored=True。此证据支持BF16不同形状的数值误差，固定math仍失败说明不能只归因默认SDPA kernel切换；未证明具体哪个算子，也不代表BF16全词表逐项等价或之后全程无cache生成相同。选取字段保存audit_reports/eureka_cache_remote_evidence.json，注明直接来自用户而非本地重跑或完整远程JSON。

现在显式区分数值对照与缓存正确性：原BF16 atol.125/rtol.02不增大，strict_bf16_status/各checks.allclose和超差统计保留。如果原严格检查通过，继续原验收；若仅数值超差，需要原prefill对完整重算及正式生成首步一致、原三步finite/原始top1/KV/RoPE正确、BF16 math也无结构/finite/top1问题、固定相同延长token的FP32 math严格1e-4全部通过且原参数/缓冲对象已恢复，才联合status=PASS，validation_route=STRICT_FP32_WITH_NATIVE_BF16_TOP1，numerical_drift_recorded=True、bf16_logits_equivalent_within_original_tolerance=False。仅FP32通过或仅top1相同不充分；任一结构错误、prefill不符、top1变更、FP32超差、诊断缺失/OOM/异常/超1024限制仍拒绝。FP32仅作首题文本参考，正式生成仍BF16/SDPA/cache/greedy与原生Eureka输入，没有自动切FP32/eager或关闭cache。

这属于有远程证据后的验收策略修订，不把旧FAILED改写成数值PASS。POLICY写入protocol schema2、complete_checks核对当前policy；默认输出namespace从t100_v1改t100_v2（512同理），防止旧失败/旧eval目录身份混用。首题联合报告进入inference/evaluation_report.cache_validation，完整生成仍需有无观察复现及原覆盖/评分检查。README/两计划/适配说明更新。建议同步后run_eureka_infer_3090.sh all跑各前5题v2，不是直接宣称正式eval成功。

完整CPU23/23通过、0skip，约65秒：BF16显式数值漂移经独立FP32参考通过且旧FAILED保留、实际FP32缓存错误即便top1相同仍拒绝、13种条件缺失/失败拒绝、原RoPE错误/诊断异常/参数逐值恢复/官方1000评分/13+987续跑/真实Bash保持。54同步路径、Python3.10语法、4个Bash/README6块、10份原共享代码LF摘要保持及diff检查通过。未自动stage/commit/push/提交GPU，用户回传为旧诊断版真实结果，新v2试跑和完整1000 eval仍待运行。

## 2026-12-04：Eureka远程首题缓存数值门槛失败，追加定位诊断

用户执行run_eureka_infer_3090.sh all后回传generation阶段缓存参考失败：step1、sequence_length289、max_abs_error0.375、mean_abs_error0.0597807839512825、argmax_equal=True、allclose=False，旧门槛atol0.125/rtol0.02。按实际代码顺序，完整权重加载、首题原生generate及其音频编码/cache结构检查已走过，失败位于其后的独立cache_reference；不能记INFERENCE_PASS/eval PASS。step0未先失败，差异始于单token增量对整段289位置重算。BF16计算形状/SDPA分派差异是合理候选，但仅top1相同不能排除cache/位置问题，尚无足够远程证据确定根因。没有把本例解释为缺环境/FA2问题，也未把0.375设成新容忍阈值。

本轮新增eureka_audio/cache_diagnostics.py，runtime.cache_reference委托后保持原BF16门槛。原检查改为保留三步（数值失败继续采集、结构/非finite失败停止）max/mean/RMS/分位误差、逐logit阈值违反数、top5/top1 margin/KL、真实rotary position_ids、首层mask/query形状和各层KV长度。原门槛失败时另做BF16固定SDPA MATH与同一已加载BF16文本权重精确升FP32/MATH（atol/rtol1e-4）的对照，共用原参考选择的两枚延长token；使用torch.func.functional_call保持生产参数/缓冲对象，不做model.float()来回转换。FP32只运行捕获的实际音频embeddings上的文本backbone，不是全模型/音频前端FP32。前缀>1024诊断明确未解决，不裁剪；诊断异常/OOM写ERROR，FP32通过仅支持低精度候选解释，绝不自动放行原BF16 eval。

cache_reference异常现携带结构化report、已生成首题文本/原IDs和首步logits；benchmark保存cache_reference_failure.json与failed_control_first_logits.pt，并在inference_report中嵌入cache_reference，completed_eval_row=False、journal仍不记失败题。避免旧行为仅丢出一个数字且丢失已完成的回答。同步后各前1题诊断：bash code/RSmol/run_eureka_infer_3090.sh all --samples 1；默认新时间戳run，保留旧失败。需要用户回传cache_reference_failure.json内cache_reference.diagnostics及原三步checks后再确定数值策略/修复，不声称GPU根因已查明或已修好。

本次完整CPU21/21通过、0skip，约68秒，报告更新audit_reports/eureka_eval_validation.json。新增显式同top1/概率分布不变但原logit门槛失败夹具、真实小模型BF16偏移→BF16 math失败/FP32 math通过仍抛CacheReferenceError、真实错误RoPE位置拒绝、诊断参数/缓冲对象及全部权重逐值恢复、失败保存原文/首步logits且journal0条、BF16 math异常不得误报低精度诊断成功；原完整eval/scorer/恢复/Bash检查仍通过。源码Python3.10/53同步文件/原共享10份LF摘要保持；Windows验证报告写出统一LF。生产GPU诊断仍待用户新作业结果。

## 2026-12-04：交付 Eureka-Audio-Instruct SDPA 推理与 MMAU/MMAR 完整 eval

用户确认“训练实现”为笔误，本轮仅推理/eval，未新增训练、tracing或angular。隔离新增code/RSmol/eureka_audio/（共享模型/音频/模板/生成/资产）、eureka_stage1/（单音频/原序小样本/提交）、eureka_eval/（完整1000题/恢复/官方评分/CPU重评分），外入口run_eureka_infer_3090.sh、run_eureka_eval_3090.sh。本地Windows维护代码→GitHub中转→远程Linux资产/执行不变，未自动stage/commit/push或提交GPU。未要求外部flash-attn/Toolkit；现有Eureka环境、原镜像和vc流程保持。

固定官方GitHub revision51dac590e0c6e3c48d8094a5b5431c7f86ff3be4与HF revision219761da53c9c6c5900a84a723d88ccc29db66d3，upstream原文/许可证/摘要与适配说明完整。显式EurekaSDPA类继承原理解模型，仅覆盖Whisper和Qwen3构造都选SDPA，不改远程资产或依赖外层参数/动态缓存。28层Qwen3/32层Whisper/MoE/权重名/BF16/HF生成保持。CPU meta模型对870键两分片头检查活动覆盖；17个理解类外音频分支/顶层head逐key列白名单。GPU完整SHA/loading_info/shape/BF16/finite及活动embedding/backbone.lm_head绑定和源值核对，缺活动权重或别名冲突停止。

明确SoundFile FP32解码，后续直接用官方mono→16k→1280点补齐→自带NumPy mel→3000帧完整分块，不套Samsone裁剪/固定50音频token。沿用原user先audio_url后text，实际Qwen3OmniMoeProcessor原模板/关闭thinking/原assistant起点/音频占位展开，原问题和a)/b)原序选项，MMAR空槽原编号保持，GT不入模型。不加ASR system/只答字母指令或Samsone归一化/answer cue。BF16/SDPA、batch1、greedy/单beam、cache、seed1234/TF32off、EOS151645/PAD151643、repetition1.05，默认100新token，显式512使用独立t512身份；记录与旧FP32/Samsone模板/前处理/tokenizer预算差异，不称受控仅换模型实验。

推理和eval共享runtime，正常每题一次音频编码，逐步28层cache/有限logits检查。首题采集实际backbone多模态embeddings，做prefill+两步受控增量对完整重算（BF16预设atol.125/rtol.02并要求top1相同，记录误差），避免公开顶层重建embeddings/清除mel造成错误参考；有无只读观察生成IDs/原文/输入一致，探针EOS后续写不改正式回答。保存原始151936词表IDs、decode IDs/过滤计数、tokenizer151676区别，保留原decode，不裁logits或清洗答案。

MMAU/MMAR各完整1000原序/原源音频/官方scorer通用代码只读复用；Eureka独立journal校验替代Samsone IDs<34111/EOS0，逐题fsync/锁/partial备份恢复/身份冲突拒绝，异常不跳题，空答计完整分母。完成后同命令自动CPU重评分，可--score-only，不导入Torch或读权重/原音频，官方schema预测原文直接评分。可选--reference-root只读核对旧FP32成功报告的逐题原内容并列协议差异。每项仅完整1000唯一ID及原官方scorer1000分母后eval PASS，SUBMITTED/READY_FOR_GPU不当作实验成功。

最终本地CPU16/16通过、0skip，约57秒，报告audit_reports/eureka_eval_validation.json：真实小Eureka/Qwen3/Whisper/MoE BF16 SDPA音频生成/cache与无观察一致，FP32 eager/SDPA和causal prefix，原生完整tokenizer/template与短多声道8k/44.1k、30.08s分块逐张量对官方输入算法，空/非finite拒绝；真实小权重序列化及绑定冲突、完整生产meta库存/仅头部；两项各合成1000原官方scorer实跑/25%夹具分数与空答分母、13+987恢复，独立新进程无Torch/权重/元数据/音频CPU重评分；真实Bash激活Eureka和参数传递、vc夹具两任务/失败零提交。生产环境未采用测试适配；本地CPU Torch2.15/Transformers4.57.6与远程Torch2.11不同，torchaudio扩展兼容和无图像视频processor为明确测试夹具，不能声称生产GPU/完整processor在本地已PASS。早期本地依赖/fixture及Git子进程配置错误已纠正后完整复验。

交付检查36份Python3.10语法、4个Bash入口、README六块Bash、52项同步路径存在/未忽略、10份原共享代码对Git HEAD的LF摘要保持通过，报告audit_reports/eureka_eval_delivery.json。原始upstream配置一处尾空格原样保留以维护来源SHA；本路线自编代码无尾空白，旧运行代码未改。README完整说明源改动、运行/输出/恢复和可比边界。本地git add --pathspec-from-file=code/RSmol/eureka_eval/sync_files.txt后审阅commit/push；远程RSLAM根git pull --ff-only，再bash code/RSmol/run_eureka_infer_3090.sh all（各前5），先确认INFERENCE_PASS与截断显存，再bash code/RSmol/run_eureka_eval_3090.sh all（各1000）。两类均每任务pdgpu-3090/1GPU/8CPU/32G/1node、原容器/Eureka；支持--check-args/--preflight-only。输出根eureka_instruct_infer_bf16_sdpa_t100_v1/各任务/时间戳与eureka_instruct_eval_bf16_sdpa_t100_v1/各任务；正式同命令续跑，--max-new-tokens512独立t512。生产权重GPU加载、真实音频推理、3090显存吞吐和正式分数仍待远程验证。

## 2026-12-03：用户确认 Eureka 改用 SDPA，完成推理与 eval 实现计划

用户明确不用 `flash_attention_2`，先规划推理和eval。本轮新增 `code/RSmol/eureka_instruct/INFERENCE_EVAL_PLAN.md`，同步更新同目录PLAN.md；仅修改文档，尚未实现运行模块、构建/安装CUDA Toolkit或执行Eureka GPU推理。此SDPA选择取代此前为外部FA2准备Toolkit/编译wheel的建议；此前Toolkit是否已由用户安装未知，无需为本路线要求安装或卸载。

计划隔离新增共享eureka_audio（固定官方源码派生/模型加载/音频/模板/生成）、eureka_stage1（单音频与MMAU/MMAR各前5试跑）和eureka_eval（各完整1000题），两外层入口run_eureka_infer_3090.sh/run_eureka_eval_3090.sh；当前均未实现。通过项目适配类加载远程models/Eureka，远程原始资产源码保持，Whisper与Qwen3构造均改为SDPA并检查实际attention配置；保留参数名/结构/BF16。完整核对理解路径加载、索引额外音频分支及head绑定，不能随机补建参数后继续。

现有Eureka环境、原容器与vc流程继续使用，每任务pdgpu-3090/1GPU/8CPU/32G/1node、batch1。明确SoundFile FP32解码→Eureka原mono→16k→1280点补齐→原NumPy mel/3000帧完整分块；不复用Samsone首30s/固定50token。原问题与a)/b)原序题面套Eureka模板，关闭thinking，无ASR system或Samsone文本归一化/answer cue；GT不进模型输入。greedy、cache、seed1234/TF32off、EOS151645/PAD151643、repetition1.05；正式生成上限建议100个Eureka新token（tokenizer单位不同），少量512诊断后在正式运行前冻结，变更协议使用新输出身份。

已读源码确认samsone_eval.storage.validate_generation和Journal写死Samsone IDs<34111/EOS0/100上限，需独立Eureka校验及journal，不能直接照搬。通用数据连接/原序/源音频与官方scorer可只读复用；官方原始生成文本评分，空回答仍计完整1000，异常停止后同身份续跑，逐题fsync/锁/partial恢复与CPU重评分。记录完整生成ID、过滤ID/计数、实际tokenizer151676与模型151936词表差别，不能截logits词表。试跑与正式eval共享runtime并验证真实多模态embeddings的缓存对照；不把清除mel后的顶层重算当参考。Samsone FP32与Eureka BF16/SDPA及前处理差异明确，不宣称受控同精度消融。tracing/angular/训练本轮不实现，先完成推理再正式eval。

## 2026-12-03：Eureka-Audio-Instruct 独立环境的 Python/processor 检查通过

用户确认远程 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka` 来源是 `cslys1999/Eureka-Audio-Instruct`，不是独立 Eureka-Audio-Base；Qwen3-1.7B-Base 是文本基座。继续本地 Windows 核心代码→GitHub→远程 Linux 权重/数据/作业流程。接入调研见 `code/RSmol/eureka_instruct/PLAN.md`；尚未实现 Eureka 推理、eval、tracing、angular 运行入口或执行 GPU 模型推理。

用户已从 mellow_c8204d8 克隆 conda 环境 `Eureka`，前缀 `/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/Eureka`。保留 torch/torchaudio2.11.0+cu128、torchvision0.26.0+cu128、Python3.10.20、CXX11 ABI=True，升级 Transformers4.57.6/tokenizers0.22.2，现有 hub0.36.2；补齐 loguru0.7.3、qwen-vl-utils0.0.14、ninja1.13.2。用户反馈安装与 pip check 无问题；CPU 离线 Qwen3/Qwen3OmniMoeProcessor 导入和 processor 本地加载通过，tokenizer151676、EOS151645、PAD151643、audio_start/end/pad151669/151670/151675。图像 fast processor 提示不构成音频检查失败。

FlashAttention2 尚未安装/验证。检查官方 v2.8.3/post1/post2 发布资产未找到 Torch2.11 wheel，不能安装其他 Torch minor 的 wheel。用户已按指导通过既有 vc submit 容器执行工具链 inventory：glibc2.31、/usr/bin/gcc 与 g++ 均9.4.0、ninja1.13.2，Torch2.11.0+cu128/ABI=True 导入正常；nvcc 不存在，CUDA_HOME/CC/CXX 均未设置，常见 /usr/local/cuda* 也未发现 nvcc，输出 TOOLCHAIN_INVENTORY_COMPLETE。此标记仅表示工具链清点完成，未运行 FA2 kernel 或模型推理。下一步指导在独立 Eureka 环境从 nvidia/label/cuda-12.8.1 安装 CUDA12.8开发组件，核对 nvcc/头文件后，在实际容器 G++9.4 下构建；安装尚未由用户回传确认。用户明确登录节点与计算节点容器不同，登录节点只配置共享 Python 环境，GPU/驱动/kernel 在现有 vc submit 容器中验证。CPU processor 成功不能记为模型加载/音频解码/推理 PASS。原 Samsone/Mizar/Mellow 路线和源环境不改，后续 Eureka wrapper 激活 `Eureka`。

## 2026-12-03：交付Samsone356M L14～25×3 Frozen Adapter训练（只训练新增11.561477M）

按用户最终确认，从现有samsone356m_s2_l14_25x3_concat_gate复制隔离新增code/RSmol/samsone356m_s2_l14_25x3_frozen_adapter/和run_samsone356m_s2_l14_25x3_frozen_adapter_3090.sh。继续本地Windows维护核心代码、GitHub中转，权重/封存S2/音频/输出仅在远程Linux。未自动暂存、commit/push或提交GPU。原concat-gate、356M单遍/评测及共享依赖244份来源LF摘要保持；只修改新路线和前插本条RM。

严格加载远程完整models/Samsone/samsone_356m_model_bf16.ckpt后转FP32，冻结全部原Parameter：Whisper、原projector、SEP、32层LM及所有norm、embedding/绑定head。原模块保持eval（原projector dropout不生效），原可训练参数0。优化器用新增参数具名白名单与原Parameter ID排除双重检查，每个共享参数只入一次；保存和结束核验全部原冻结state摘要。

32个原物理层保持对象身份，L1..13一次→共享L14..25三遍→L26..32一次，共56次block，final norm一次；原causal mask/RoPE不改。core七投影q/k/v/o/gate/up/down LoRA rank16/alpha32/scale2/dropout0，三遍对音频/SEP/文本均启用，共享A/B；原W不训练。完整三遍BPTT、不detach第一遍、不额外除3；core/coda虽冻结仍保留输入梯度图。上游Whisper/原projector/embedding/prelude可no_grad。

Whisper第1～4个block原始输出（第4也取final LN前）同10帧窗口平均池化150位置，然后四层独立bias-free Linear384→384再独立RMSNorm。上一遍文本经Norm_s后Linear960→4+bias、四个独立sigmoid产生逐token层权重，按相同时间位置加权聚合，无聚合后norm；Cross Attention内部384/6头×64、Q960→384/KV384→384/O384→960。实现分配bias-free KV映射，先加权sum logits再唯一softmax，数学等价逐query记忆先融合，不替换成各层单独softmax再混合。

第2/3遍共享文本entry：H13文本anchor，Norm_s(prev)/Norm_h(H13)拼接1920，经SwiGLU瓶颈384输出960回注残差；H + tanh(gs_r)*(原版RMSMatch(ns,H)-H)+tanh(gf_r)*FFN+tanh(ga_r)*CA。三类gate为每额外遍独立960维静态可学习向量，不是逐token linear。仅保留这里原RMSMatch additive eps1e-6，没有额外整段RMSMatch。12个物理core层各新增text-only rank128 mixer，在第2/3遍每层之前注入上一遍最终L25文本；各层独立权重、两遍gate，无delta_kappa。音频/SEP不进mixer。

音频Ain为进入L1前原projector输出，A13为prelude输出；新增独立P_in/P_loop Linear960x960单位阵初始化，跨三遍共享单一scalar sigmoid alpha初值.9。第1遍alpha*A13+(1-alpha)*P_in(Ain)，第2/3遍alpha*P_loop(prev_L25_audio)+(1-alpha)*P_in(Ain)，首次已回注原音频。P_in一次计算三遍复用，P_loop两遍共享。两枚SEP不参与两projector和alpha融合，每次入口恢复H13 SEP，随后正常参与core/LoRA；最后一遍全序列输出进入coda。首遍音频回注已改变原路径，不承诺初始化与原单遍逐值等同。

新增参数精确11561477=11.561477M：Whisper投影norm591360、depth head3844、CA1032192、文本FFN1843200、entry norms/gates7680、12mixers2983680、两个音频projector/alpha1843201、LoRA3256320；按GQA KV320统计，三遍不乘三。所有新增Linear无bias，只有depth head有bias；新norm只有scale。LoRA A Kaiming/Bzero，entry/mixer gatezero且分支非零，首步部分新增权重任务梯度0正常，缺失/非finite梯度拒绝。

配方8×3090/64CPU/256G/1node、micro2/GA4/GBS64、3epochs/seed1234。所有新增参数统一maxLR1e-4/min5e-6，ceil5% min→max warmup后全程cosine至最后真实更新min，不跨epoch重启。AdamW(.9,.999)/eps1e-8；矩阵WD.01、gate/norm/bias WD0，两个组LR相同。参数/前向/梯度/moments全FP32，无AMP/TF32/scaler/cache/gradientcheckpointing。每次GA/DDP完成后检查梯度有限，仅对新增参数clip global norm1.0，再step。

只读复用data/Mizar/s2_samsone_paths_filtered_v2封存S2 StrongAC直接答案＋AVQA，拒绝merged weak/CoT，不重筛/补行/重建manifest。原完整360M tokenizer/BPE/34111词表、原录音映射和seal/stat、SoundFile各声道16k后mono/首30s或补480000、空pretext/50audio两SEP/精确answer cue/完整answer和一次EOS/500超限失败/原生仅答案EOS shifted CE保持。保留母本microbatch token均值→实际GA均值→活跃rank均值及无补齐丢尾的完整shuffle。shared-first后台原字节去重复制、32GiB余量、完整后统一切本地、owner/token清理保持，新独立tmpfs前缀samsone_s2_frozen_356m_l14_25x3_。

实际步数来自seal；N272824时每轮4263/总12789/warmup640/尾56每rank2+2+2+1，半轮保存2132/4263/6395/8526/10658/12789、keep4。schema3完整checkpoint含全部原模型和新增参数、具名AdamW/moments/scheduler/游标/各rank RNG/代码数据初始化资产环境合同，仅本路线同合同、原outer root最新完整未完成checkpoint可full-resume，旧concat/单遍及其他配方拒绝。新route/output根samsone356m_s2_l14_25x3_frozen_adapter_fp32_3epochs_gbs64_v1，formal_<timestamp>/formal，独立index/log；源探针、冻结值和最终checkpoint重读/覆盖/复制检查通过后才TRAINING_PASS。

完整离线CPU16/16通过、0skip，约110秒，报告audit_reports/samsone356m_s2_frozen_adapter_validation.json。真实小四层Whisper+native32 Llama，eager/SDPA因果/prefix/原生labels，音频三次回注/SEP隔离/24mixer/首遍梯度；首步zero init后分支学习和原参数逐值冻结；逐query显式融合与优化CA的输出及全部梯度对照；三份独立core的LoRA梯度之和对共享梯度；真实960维15:5 GQA/所有adapter反向及完整生产meta库存。真实两CPU Gloo进程运行生产trainer（明确测试用2rank小批几何）三轮含空rank尾批，连续、轮内和轮边界恢复最终全部模型/AdamW逐值相同，max abs0；正式入口仍8rank。CPU预检/stat-only/S2格式、暂存owner清理、strict checkpoint坏原参数/旧route/坏moments拒绝、两组所有LR步及实际Bash单次vc/预检失败零提交/torchrun8/退出清理夹具通过。Python3.10语法、Bash/README命令、287项同步存在且Git未忽略、空白和diff检查通过。小模型/合成mel与数据、vc/conda/CUDA接口为夹具；生产原checkpoint/CUDA/NCCL/3090显存吞吐及收敛未跑，11.56M不等于三遍激活小。旧单遍evaluator不能直接加载新结构。

本地已有SoundFile与Git Bash信号管道被沙箱阻止后，获准在沙箱外离线验证；未安装联网，代码数值测试无失败。README含架构、库存、训练/提交/恢复和边界。用户本地git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_frozen_adapter/sync_files.txt，审阅后自行commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_l14_25x3_frozen_adapter_3090.sh。可先--check-args或--preflight-only；首次不传resume，恢复传--resume-checkpoint原outer_root/formal/checkpoints/model--step-STEP.ckpt。SUBMITTED/READY_FOR_GPU不是训练完成。

## 2026-12-03：恢复Samsone356M S2单遍全量训练为8×3090、GBS64

用户撤销四卡意图后确认实际代码仍四卡，并明确要求修改回八卡。本次仅恢复code/RSmol/samsone356m_s2_full_finetune及run_samsone356m_s2_full_finetune_3090.sh：WORLD_SIZE8、microbatch2、GA4，8×2×4=GBS64，vc -g8和torchrun8/生产校验/预览一致。pdgpu-3090/64CPU/256G/1node、原镜像/mellow_c8204d8、3epochs、LRmax1e-5/min1e-6、FP32及所有训练/冻结规则保持。原356M checkpoint、封存S2 StrongAC直接答案＋AVQA、原生模型/数据/音频/序列/归约/暂存实现未变。另一concat-gate循环训练路线的同期修改由其任务保留，本次不改写。

route/output/index根恢复为samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1，外入口名不变，默认新时间戳formal目录。完整生产代码身份77d6c9a6b659226afd7570bb48f6a2802de234e2145e37f94f4b2c69262d5ec7，与原2026-12-02通过59/59版本完全一致（LF源码及共享依赖/配置分词资产身份）。四卡checkpoint不能当八卡full-resume；原八卡checkpoint仍须同代码/数据/初始化/配置/环境合同及原outer root最新未完成checkpoint通过严格校验，不作无条件恢复承诺。历史N272824仍每轮4263/总12789更新、warmup640；尾56每rank7条按2+2+2+1、实际GA4，完整64每rank8条/4次micro2，保存点保持。

本次八卡恢复增量5/5通过、0skip，约92秒：8×micro2×GA4/GBS64完整及尾批精确覆盖、LR端点/12789步；生产拒绝四卡geometry/WORLD_SIZE；真实Bash预览/单次vc/CPU失败零提交/torchrun8/退出所有权清理。两个真实CPU Gloo进程以测试专用GBS16、micro2/GA4执行17条合成封存S2三轮、空rank尾批、轮内/轮边界完整恢复；逐rank加载后模型和AdamW逐tensor相同，Python/NumPy/CPU RNG精确恢复，本次最终模型与AdamW均逐值相同、boundary max abs0。八卡生产分片/调度作静态及入口验证，未在本地执行八卡CUDA/NCCL。小32层LM/audio features/encoder、合成数据及CUDA/vc/conda接口均明确夹具；不冒充生产checkpoint/3090显存吞吐或收敛已验证。

沙箱读取已有SoundFile被阻止后，获准沙箱外离线验收，无联网安装；本次测试无数值失败。原59项与四卡历史保留于audit_reports/samsone356m_s2_full_finetune_validation.json，8gpu_restore.json保存本次恢复范围/摘要/生产身份和旧RM保持核验。README、测试与sync_files已恢复八卡说明，原112份母本LF摘要保持，Python3.10、两Bash入口/README三块Bash、同步存在/Git未忽略/限定本路线diff与空白检查通过。RM仅前插，下面原全部字节保持并核验SHA。

仍本地Windows维护代码、GitHub中转、远程Linux保存权重数据输出；未自动stage/commit/push或提交GPU。用户本地git add --pathspec-from-file=code/RSmol/samsone356m_s2_full_finetune/sync_files.txt，审阅commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_full_finetune_3090.sh。可先加--check-args确认gpus8/micro2/GA4，再正式执行；常规入口仍CPU完整预检后单次提交。

## 2026-12-03：恢复Samsone356M L14～25×3 concat gate八卡训练，GBS64

按用户明确要求将本路线恢复为8×3090/microbatch2/GA4=GBS64：contract WORLD_SIZE8/ACCUMULATION4、vc -g8、torchrun8及生产CLI校验一致，64CPU/256G/1node、pdgpu-3090、原环境镜像保持。仅循环训练路线调整，独立单遍full_finetune配置保持。共享L14～25三遍/56次block/共享concat gate/完整BPTT梯度自然叠加、两组LR、FP32、三轮、封存S2与原数据复制保持。

恢复后的完整code_identity与原93/93通过的八卡运行代码完全一致（1b8962a1295e5bce34c0813f659004f12cb06aaeffd060ee52cd778e16087df6），复用该原验收数值证据，不冒充重复运行93项。本次stdlib离线另核对8×2×4几何、完整64条与尾56每rank2+2+2+1/多种不满rank尾批、原12789步/640warmup/六checkpoint点、两组LR端点、Python3.10 AST、真实Bash预览/两个入口与README语法、257同步文件存在且Git未忽略；记录在原validation/preservation报告resource_restore_8gpu_20261203。测试断言改回生产8卡，保留四进程CPU恢复测试时显式使用4×2×8测试几何。四卡调整历史保留。

入口和输出根名称不变；首次默认新时间戳目录，不传resume。四卡checkpoint不能作为八卡full-resume，原八卡checkpoint也必须满足原outer root及完整代码/数据/环境等合同。README更新提交说明。本地git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_concat_gate/sync_files.txt后审阅commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh。仍本地Windows维护核心代码、GitHub中转、远程Linux持权重数据输出。未自动暂存/commit/push、安装依赖或提交GPU；3090显存吞吐仍须实际作业验证。RM仅前插，下方原全部字节保持并核验SHA。

## 2026-12-03：Samsone356M L14～25×3 concat gate改为4×3090、GBS64

按用户要求仅调整当前隔离循环训练路线：WORLD_SIZE8→4、microbatch保持2、accumulation4→8，4×2×8=GBS64；vc申请4GPU，torchrun四进程，CPU准入/生产CLI/recipe一致。继续pdgpu-3090、64CPU/256G/1node，保留原CPU与内存供后台原字节复制使用，镜像和环境保持。入口run_samsone356m_s2_l14_25x3_concat_gate_3090.sh及输出根名称不变，默认新时间戳目录；完整checkpoint严格合同拒绝旧八卡GA4恢复。

GBS不变，历史N272824时仍每轮4263/总12789更新、warmup640、原半轮保存点；完整更新每卡16条/8次microbatch2，尾56每卡14条/7次microbatch2，无补齐或丢尾。两组LR/共享56次层与3gate/完整BPTT自然梯度叠加/FP32/3epochs/模型初始化/数据/staging和优化更新公式保持。相较调整前本路线运行文件仅contract.py、train.py的两条诊断及两个Bash资源参数改变。另发现独立full_finetune路线正在同期修改，保留其改动；来源清单共221份、9份同期差异逐项记录，其余摘要相符，不将同期修改归为本任务。

本地四卡增量验收9/9、0skip，约106秒：四个真实CPU Gloo进程用65条合成数据运行原生产trainer，4×micro2×GA8/GBS64完整更新及1真实+3空rank尾批，三轮195次样本暴露；连续训练、轮内及轮边界恢复的模型与AdamW moments按严格FP32容差数值一致，逐位相等标记和最大差异记录在resume_comparisons，冻结值及更新计数精确相等。首轮仅四进程边界恢复的逐位相等断言未过，追加量级审计后验收数值一致；生产实现未为此改变，不承诺四rank归约重启后逐位相同。四卡真实Bash预览/单次vc参数/CPU失败零提交/torchrun4/退出清理、CPU准入、分片覆盖、两组12789处LR和旧八卡合同拒绝通过。小native32模型/encoder/features与CUDA/vc为明确夹具，无生产checkpoint/CUDA/NCCL/3090显存吞吐验证。原93项验收保留作历史，本次增量写原报告resource_update_20261203。README更新配方/尾批/恢复说明；sync_files保持257项。

仍本地Windows改核心代码、GitHub中转、远程Linux权重/数据/输出。未自动暂存/commit/push、安装依赖或提交GPU。用户按原sync_files暂存同步，远程git pull --ff-only后执行bash code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh即提交四卡；首次不传resume。以下RM旧全部字节完整保留并核验SHA。

## 2026-12-03：Samsone356M S2 单遍全量训练改4×3090，维持GBS64

按用户要求仅更新本对话code/RSmol/samsone356m_s2_full_finetune及run_samsone356m_s2_full_finetune_3090.sh：4GPU×microbatch2×GA8=GBS64。vc -g4、torchrun4、WORLD_SIZE4、生产geometry校验与预览一致；64CPU/256G/1node、pdgpu-3090、原镜像/mellow_c8204d8保持。原356M checkpoint、封存S2 StrongAC直接答案＋AVQA、32层/projector/final norm训练、Whisper/SEP/embedding/tied head冻结、FP32、三轮及LR1e-5/1e-6、AdamW/音频/文本/原字节暂存逻辑不变。本地Windows改代码、GitHub中转、远程Linux持权重数据输出；未自动stage/commit/push或提交GPU。

新route/output/index根为samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_4gpu_v1，外入口名保持。原8卡checkpoint不能作本4卡完整恢复，同合同4卡未完成checkpoint继续支持resume。GBS不变，历史N272824仍每轮4263/三轮12789更新、warmup640、同六个半轮checkpoint；每轮尾56条现每rank14条，7个micro2，实际GA7；完整64条更新每rank16条/GA8，保留原实际micro次数归约，无补齐丢弃。

本次增量5/5离线CPU专项通过、0skip，约77秒：固定4×2×8几何/完整64和尾56/多种不满rank尾批全覆盖、LR端点和12789步不变；生产拒绝旧8卡geometry/WORLD_SIZE；真实Bash预览/单次vc/CPU失败零提交/torchrun4及退出owner清理。四个真实CPU Gloo进程执行生产trainer，65条合成封存S2三轮，完整GA8及一真三空rank尾批，连续、轮内中断、轮边界恢复完成。每rank在DDP前逐tensor核对恢复模型和完整AdamW，逐项核对Python/NumPy/CPU RNG恢复精确相等；最终rank CPU RNG一致。小32层LM和小音频features/encoder、合成数据及vc/conda接口是明确夹具，不代表生产checkpoint/CUDA/NCCL/3090显存吞吐实测。

四rank重建DDP归约bucket后，继续训练与连续路径出现FP32加法顺序舍入；最终模型max abs3.725290298461914e-9、AdamW max abs7.450580596923828e-9，在rtol1e-5/atol1e-8内。初始逐bit连续轨迹断言及随后过严1e-12绝对容差失败历史保留；实际checkpoint加载仍要求精确相等，未改生产归约算法或恢复逻辑。原59项全套验收保留为旧8卡历史，本次只跑受影响5项，不冒充59项重测。验收先因沙箱拒读已有torchaudio，经授权在沙箱外离线执行，无联网安装。数值通过后仅将本次测试文件CRLF转LF，AST相同，再单独完成交付检查。

README及sync_files同步；audit_reports/samsone356m_s2_full_finetune_validation.json保存本次和历史，samsone356m_s2_full_finetune_4gpu_update.json保存更改范围/摘要、数值边界和RM保持核验。原112份134M/356M评测/tracing/共享母本LF摘要仍相同，模型构造/data/model/checkpoint/staging等本路线数值实现保持。共享工作区另有并发concat-gate修改，本次未改写；交付diff检查限定本路线及其文档/报告。RM只前插，下面当时全部旧字节保留并核验SHA。

用户本地git add --pathspec-from-file=code/RSmol/samsone356m_s2_full_finetune/sync_files.txt，审阅后commit/push。远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_full_finetune_3090.sh；可加--check-args预览或--preflight-only只预检。正式提交命令入口不变，默认已为四卡。

## 2026-12-02：交付独立Samsone356M S2 L14～25三遍共享concat gate训练

按用户批准方案从samsone356m_s2_full_finetune复制隔离新增code/RSmol/samsone356m_s2_l14_25x3_concat_gate/与run_samsone356m_s2_l14_25x3_concat_gate_3090.sh，迁入原134M concat gate机制。仍本地Windows维护核心代码、GitHub中转，生产checkpoint/数据/音频/训练输出在远程Linux；未自动暂存、commit/push、安装依赖或提交GPU。原356M单遍、134M循环、共享依赖及评测221份来源LF摘要保持。

完整strict继承原models/Samsone/samsone_356m_model_bf16.ckpt并逐tensor转FP32，再安装循环。保留32个原物理层及Parameter对象、960维/MLP2560/15:5 GQA/原mask与RoPE/绑定embedding-head，initialization及配置完整tokenizer均与原356M逐字节相同。执行L1..13→[共享L14..25十二层完整块+共享gate]×3→L26..32，共56次block，gate在第25/37/49次block后，第一遍也融合；final norm一次。每轮以[candidate,previous]经同一Linear(1920,960)及sigmoid，hidden=g*candidate+(1-g)*previous；W0/b-2/初值.119202922，新增1844160参数。三遍完整BPTT不detach，共享层和gate梯度按计算图自然叠加，不额外除3，GA/DDP仍保持母本归约。

仅两个AdamW组：gate max4e-5/min2e-6，projector/全部32层（含循环层）/final norm统一max1e-5/min1e-6。各唯一Parameter只入optimizer一次；betas(.9,.999)/eps1e-8/WD.01含bias/norm、两组独立端点ceil5% min→max warmup/cosine到最后真实更新min，跨epoch不重启。冻结Whisper/pooler且eval、SEP、embedding与绑定head；projector/全LM/norm/gate训练，共317771520可训练参数meta库存。参数/前向/梯度/moments全FP32，无AMP/TF32/scaler/裁剪/cache/gradient checkpointing，原projector dropout.5。8×3090/micro2/GA4=GBS64、3epochs/seed1234、64CPU/256G/1node，原镜像和mellow_c8204d8。

只读复用data/Mizar/s2_samsone_paths_filtered_v2原S2 StrongAC直接答案＋AVQA，拒绝merged weak/CoT，不重筛/重建manifest/补回排除行。原data/staging/native文本与356M构造文件逐字节保持，stat-only索引/完整seal/原录音映射、34111词表/精确answer cue/50audio两SEP/完整answer+一次EOS/500上限/原生shifted CE保持。CPU不读全库音频内容；训练按需SoundFile各声道16k后mono/首30s或补480000，坏音频带sample_key/行/路径全rank失败。原shared-first去重原字节后台复制、tmpfs/cgroup加32GiB余量、完整后更新边界统一切本地、跨挂载bytes/mtime及同节点防替换、先回收producer再owner/token清理保持。

N取实际seal，历史272824时每轮4263/总12789更新/warmup640/尾56，每卡2+2+2+1；半轮保存2132/4263/6395/8526/10658/12789，keep4。schema2完整checkpoint保存全模型/gate、两组具名AdamW库存和moments、分组scheduler、游标/各rank RNG及代码/数据/初始化/资产/环境合同。仅新路线同合同原outer root最新完整未完成checkpoint可full-resume，旧单遍/134M/错范围/不同配方拒绝。完成须三轮精确覆盖、[3,0]、最终checkpoint重读/冻结状态/复制完成通过。

完整离线CPU 93/93通过、0skip，约457秒。真实小32层native LM/projector/loss、eager/SDPA非零gate独立56次递推/39处循环与门控输出任务梯度、全部32层/projector/norm/gate梯度；三份独立参数展开的每遍梯度之和与共享参数梯度对照通过，gate同样叠加，无除3。真实960维15:5两层GQA/projector及三次gate反向、原32×960生产meta库存、完整官方360M tokenizer/BPE与S2原录音/stat-only/merged拒绝、两组全部12789处LR和唯一optimizer入组、严格checkpoint/坏moments/RNG/frozen/alias/错组恢复拒绝通过。两个真实CPU Gloo进程运行生产trainer三轮micro2/GA4及空rank尾批，连续、轮内和轮边界完整恢复最终模型与AdamW moments逐值相同。真实Bash单次vc/CPU失败不提交/torchrun8/退出清理及未改原356M训练、stage1和356M评测回归通过。小encoder/features、合成输入与vc/conda/CUDA接口为明确夹具，原stage1另测真实音频/Whisper前端；不代表生产checkpoint/CUDA/NCCL/3090反向显存吞吐或收敛PASS。

首轮93项仅补充960维测试漏传原生projector的mask，补齐测试调用后完整复验通过；生产实现未因此改变，失败历史保留。沙箱阻止读取既有SoundFile后获准沙箱外离线验收，无安装联网。报告audit_reports/samsone356m_s2_l14_25x3_concat_gate_validation.json和preservation.json；README/sync_files给完整同步/CPU预览预检/正式提交/完整恢复与输出说明。新output根samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1，formal_<timestamp>/formal，独立index/log/tmpfs。旧单遍评测器不能直接加载新gate/56次结构，后续需单独适配。RM仅前插，下面全部旧字节保留并核验SHA。

用户本地git add --pathspec-from-file=code/RSmol/samsone356m_s2_l14_25x3_concat_gate/sync_files.txt，审阅后自行commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_l14_25x3_concat_gate_3090.sh。无需重做封存S2；可先--check-args或--preflight-only。首次不传resume；中断同入口--resume-checkpoint /原outer_root/formal/checkpoints/model--step-STEP.ckpt自动定位原outer root。SUBMITTED/READY_FOR_GPU不是训练完成。

## 2026-12-02：交付独立 Samsone356M S2 正式训练（GBS64、3轮、8×3090）

按用户最终修正从当前samsone_s2_full_finetune复制可复用实现，隔离新增code/RSmol/samsone356m_s2_full_finetune/和run_samsone356m_s2_full_finetune_3090.sh。固定8GPU×microbatch2×GA4=GBS64、3epochs、seed1234，max LR1e-5/min LR1e-6；其余采用已批准方案。仍本地Windows维护核心代码、GitHub中转，权重/数据/音频/训练输出在远程Linux。未自动暂存、commit/push、安装依赖、读取远程生产资产或提交GPU。

初始化/hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_356m_model_bf16.ckpt，initialization.py及官方360M配置/完整tokenizer/upstream_assets共5项与现有356M评测逐字节相同。完整strict继承Whisper/projector/学习SEP/32层960维、MLP2560、15:5 GQA、RoPE100000/原eps和34111词表；源BF16逐tensor校验后转FP32，不恢复发布checkpoint的优化器。训练projector、全部32层decoder和final norm，冻结Whisper/pooler并始终eval、SEP、embedding与原绑定head。生产meta库存projector1292160、LM314635200，共315927360个可训练参数。参数/前向/梯度/AdamW moments全FP32，无AMP/TF32/scaler/梯度裁剪/cache/gradient checkpointing；原projector dropout0.5。

本次数据已经用户明确为已封存S2 StrongAC直接答案＋AVQA，默认只读复用data/Mizar/s2_samsone_paths_filtered_v2。当前原参考入口已转完整merged AudioMCQ含weak/CoT，故新data.py接回原S2 verifier、train.json和sample_key音频映射；拒绝merged格式，不重筛、补回排除行或重建manifest。验证seal及全部产物、metadata原序/原完整直接答案、原录音映射和stat；AVQA旧chunk仅溯源。原生完整360M tokenizer/BPE及34111映射、空system、精确answer cue、两SEP+50audio+prompt+完整答案+一次EOS、仅答案/EOS shifted CE、500长度超限明确失败。CPU准备不读音频内容；训练按需SoundFile各声道16k后mono/首30秒/右补480000，坏音频带sample_key/行/路径全rank失败。原shared-first后台去重原字节复制、tmpfs/cgroup容量＋32GiB余量、完整后更新边界统一切换、跨节点bytes/mtime与同节点替换防护及producer回收/所有权清理保持。

AdamW单组betas(.9,.999)/eps1e-8/WD.01含bias/norm，ceil5% warmup从min到max后cosine，最后实际更新min，跨轮不重启。每轮完整确定性shuffle，无补齐、重复或丢尾；保留原HF答案token均值→实际microbatch次数均值→活跃rank均值，不改成整批token均值。历史回传N272824对应每轮4263/总12789更新、warmup640，尾56条每卡7条按2+2+2+1处理，三轮818472次样本暴露；所有步数由实际seal动态计算。每半轮完整更新后保存2132/4263/6395/8526/10658/12789并保留最新4份。完整checkpoint保存模型、具名AdamW/moments、scheduler、游标和各rank RNG及代码/数据/index/初始化/资产/环境合同；仅新路线同合同原outer root最新未完成checkpoint可full-resume，旧134M/merged/不同配置拒绝。完成要求三轮覆盖、[3,0]游标、最终完整checkpoint重读、冻结值和原字节复制通过后才输出training_report PASS/TRAINING_PASS。

资源pdgpu-3090/8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8；CPU完整预检后单次vc，同作业内做真实来源探针及首步全部32层/projector/final norm梯度检查。新output根samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1，formal_<timestamp>/formal，index_cache及log/samsone356m_s2_full_finetune独立。check-args无资产无Torch，preflight-only只做CPU不提交；支持checkpoint/data/config/output/worker覆盖及resume-checkpoint自动定位原outer root。

完整本地离线CPU59/59通过、0skip，约279秒。真实小32层FP32原生LM/projector/loss和所有32层/final norm梯度，eager/SDPA、完整360M分词及同shape错配置/同词表错BPE拒绝；生产32×960 meta库存和960维15:5两层真实原生训练反向通过。真实S2封存/原录音映射/stat-only索引/merged拒绝、尾批精确分片/学习率端点、checkpoint strict及冻结/绑定别名/AdamW/RNG损坏拒绝通过。两个真实CPU Gloo进程执行生产trainer的17条合成S2数据三轮、micro2/GA4及空rank尾批；连续、轮内中断恢复、轮边界中断恢复的全部模型tensor及AdamW moments逐值相同。真实Bash外入口/单次vc/CPU失败零提交/torchrun8/退出清理、原stage1及356M评测回归通过。小encoder/features、合成输入与vc/conda/CUDA接口是明确夹具；原stage1另测真实SoundFile/重采样/Whisper前端。此结果不代表生产checkpoint/CUDA/NCCL/3090反向显存吞吐或收敛通过。

首轮59项仅新BPE负例测试未显式UTF-8，导致先破坏词表并触发另一拒绝诊断；测试改UTF-8后通过。旧回归patch.dict(os.environ)在Windows恢复时丢空Git注入值，验收器改用执行前环境snapshot传Git，保留首轮记录后完整复验通过，未为这两个验收问题改变生产逻辑。沙箱阻止读取已有torchaudio后获准沙箱外离线验收，无联网安装。audit_reports/samsone356m_s2_full_finetune_validation.json保留两轮历史；16份Python3.10语法、两个Bash入口、README三块Bash命令通过。原训练/356M评测/tracing/共享依赖112份母本LF摘要保持，另有preservation报告。sync_files共208项现存文件，Git未忽略、空白和diff检查通过；不含权重/数据/环境。RM只前插，下面全部旧字节保持并核验SHA。

用户本地仓库根执行git add --pathspec-from-file=code/RSmol/samsone356m_s2_full_finetune/sync_files.txt，审阅后自行commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_s2_full_finetune_3090.sh。无需重新准备封存S2；可先用同入口--check-args或--preflight-only。中断后同入口--resume-checkpoint /原outer_root/formal/checkpoints/model--step-STEP.ckpt。SUBMITTED/READY_FOR_GPU不是训练完成。

## 2026-12-02：交付Samsone356M ReasonAQA5000 angular实验（4×3090）

按用户批准计划从samsone_angular复制隔离新增code/RSmol/samsone356m_angular/及run_samsone356m_angular_reasonaqa5000_4gpu_3090.sh。仅ReasonAQA固定原5000题全部，无答对/静音筛选、无训练/删层/循环/自由生成。原134M angular、356M tracing及共享路线142份母本LF摘要保持。仍本地Windows改核心代码、GitHub中转，生产权重/数据/输出在远程Linux；未自动暂存/commit/push、访问远程生产资产或提交GPU。

model.py、device.py、完整官方360M配置/分词资产及upstream_assets共6项与已成功356M四卡tracing逐字节相同。默认models/Samsone/samsone_356m_model_bf16.ckpt，strict完整恢复Whisper/projector/学习SEP/32层960维/MLP2560/15:5 GQA/RoPE100000/原eps及tied embedding-head/34111词表。CPU加载逐tensor核对后BF16驻留/前向，batch1/eval/inference_mode/noAMP/TF32off/seed1234。原SoundFile各声道16k后mono、首30秒或补480000、50audio两SEP动态文本、原生规范化精确answer cue，无题面EOT/固定256/PAD17；完整词表FP32 logsoftmax/FP64 exp决策只作答对错辅助分组。

默认只读复用data/samsone356m_tracing_reasonaqa_native_bf16_32layers_4gpu3090_v1/manifest.json完整5000池。若默认缺失，隔离CPU准备器从原data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json生成同一native完整清单，使用原tracing资产路径保持tokenizer_path身份，后续tracing可复用；不要求先运行GPU tracing。自定义缺失源明确拒绝，不换源。已有清单不重写，angular另存独立manifest；全量重核完整BPE/配置/prompt及candidate IDs、音频SHA与原序，不读取selection.json或采用入选500。

采集每题末有效输入token的h0..h32共33个原始边界；h0实际L1输入，hb原始Lb输出，h32与final norm实际输入逐值核对。各rank首题capture前后完整logits、cache/no-cache prefill、重复状态及首尾controls；正式每题一次clean LM前向。每题原始BF16原子缓存，合并精确转FP32（5000×33×960未压缩约604MiB）；CPU FP64逐题acos(clipped cosine)/pi后等题权mean，零范数/非finite拒绝。完整33×33距离矩阵、32相邻更新、span1..16曲线、norm及相对更新。原kneed0.8.5 BSD3及受限NumPy兼容层保持，二次/convex/decreasing/S1/online，前向32点和反向A32..A(e+1)，core为L(e+1)..L(32-d)，保留None/端点/空core/形状警告；敏感性及2000次整题bootstrap含失败比例/条件分位数保持，不冒充机制或最优循环区间。

资源pdgpu-3090/4GPU/32CPU/128G/1node、原镜像和mellow_c8204d8；torchrun4、导入Torch前四卡绑定、UUID/collective/分片/合并均按四份，每卡1250题。输出samsone356m_angular_reasonaqa5000_native_bf16_4gpu3090_v1，独立schema/身份/日志；逐题sealed journal/fsync、partial尾行备份、坏完整行/缓存/错分片/重复/进度/身份拒绝，同参数原目录补缺恢复，raw_complete后跳过提取。独立analyze/plot可仅用合并结果在CPU重算，无权重/音频/GPU依赖；更改bootstrap自动隔离统计子目录。

本实验本地完整CPU20/20通过、0skip，约208秒：真实小32层BF16 Llama eager/SDPA与原生prefix、33状态/final norm/完整logits/cache/重复/Parameter保持及异常hooks清理；960维15:5短两层实际capture、原完整32×960生产配置meta库存；完整官方360M分词、错135配置/同shape错计算/同词表错BPE拒绝；完整5000 native重核、缺默认源CPU准备/自定义缺失拒绝。四个全新CPU Gloo进程运行生产worker合成5000题完整提取、再跑不新增采集、完整原序合并/分组/CPU重放，另13题中断后只补7题；partial/坏行/缓存/进度/身份和不属于本输出拒绝、真实Bash入口及空格参数通过。模型/CUDA属性和小音频features/encoder/tokenizer为明确夹具，不登记生产权重或3090 PASS。

另用合成24题默认2000次bootstrap，八类共16份真实PNG/SVG导出并检查联系图；末端图轴明确L32，矩阵刻度无重叠。报告audit_reports/samsone356m_angular_validation.json、samsone356m_angular_plot_validation.json与samsone356m_angular_preservation.json。24份Python3.10语法、2个Bash入口及README3块Bash、192项同步文件存在/Git未忽略/空白检查通过。沙箱阻止PIL读取和Bash信号管道后获准沙箱外离线验收，无安装联网。RM仅前插，下面历史完整字节保留并核验SHA。

本地git add --pathspec-from-file=code/RSmol/samsone356m_angular/sync_files.txt，审阅后自行commit/push。远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/run_samsone356m_angular_reasonaqa5000_4gpu_3090.sh。支持--check-args无资产预览及--preflight-only CPU准备不提交；常规入口先CPU检查再单次vc。提交不代表实验完成，真实checkpoint/CUDA/显存吞吐和实测曲线以远程完整5000覆盖及analysis_report为准。

## 2026-12-02：交付原发布Samsone356M的MMAU／MMAR FP32完整评测

按用户批准计划新增独立code/RSmol/samsone356m_eval/和run_samsone356m_eval_3090.sh，默认models/Samsone/samsone_356m_model_bf16.ckpt，MMAU1000/MMAR1000两项，mmau/mmar单项或all。模型构造model.py与已跑通samsone356m_tracing/model.py逐字节相同，官方360M配置/完整tokenizer复制随新包交付并逐字节相同，upstream_assets保留来源与摘要；无基础360M权重下载。原134M训练/完整eval/已成功356M四卡tracing保持不改。

完整32层SmolLM2-360M，hidden960/MLP2560/15:5 GQA，原RoPE100000/epsilon/tied embedding-head/34111裁剪词表；Whisper-tiny/pooler、384→960→960 projector、学习SEP完整strict恢复。核对配置全部计算字段、完整BPE/normalizer/pre-tokenizer/49152词表及特殊ID/34111映射、全部tensor keys/shape/浮点dtype/finite/三绑定别名及加载逐值相同。checkpoint虽名BF16，完整参数逐值转FP32驻留及前向，batch1/eval/inference_mode/noAMP/TF32off/seed1234，不恢复optimizer或训练状态。

沿用原完整eval的samsone_eval.data/scoring/storage，协议仅model从Samsone134M变Samsone356M。SoundFile FP32→各声道16k→mono/首30秒或补480000→Whisper50audio＋两SEP；原题目原序选项经原生规范化后精确answer cue，无题面EOT/prompt256/PAD17。原公开Samsone356M→AudioLM→HF generate greedy/单beam/原生KV/max100新tokens/首EOS0/原decode skip_special_tokens及strip，生成原文交原官方evaluation.py，不抽取字母/替换正文/额外清洗。MMAU原parquet物理1000序/官方ID/WAV优先bytes回退，MMAR metadata原1000序/空槽，空答保留完整分母；错误停并续跑，不筛tracing子集、不跳题补抽。

将原134M只读生成观察复制隔离为32层版本，逐forward检查完整32层/FP32 logits/32等长KV/finite，每题正常一次音频编码。首题真实native音频prefix执行prefill＋两步增量，对照同权重原生LlamaModel完整无cache重算，logits atol/rtol1e-4与argmax相同才继续；探针EOS后续写仅验证缓存，不改变正式EOS停止。首题观察/无观察公开调用token IDs/text/prompt IDs/prefix完全一致；不修改模型结构、Parameter或physical layer_idx。

提交前及GPU节点只读核对原成功samsone134m_eval_fp32_v1/float32/{mmau,mmar}下run_config/input_catalog/evaluation_report：原PASS/1000/FP32协议、metadata/scorer SHA和逐题ID/顺序/问题选项/prompt/实际音频内容。跨模型明确允许checkpoint/模型配置不同，不要求356M checkpoint等于134M或prefix数值相同；原checkpoint SHA仅记录。356M自己的checkpoint/配置与输出身份完整绑定。缺失或不一致具体报文件/字段/题号，支持reference-root，不跳过比较或改写旧结果。

每项pdgpu-3090/1GPU/8CPU/32G/1node、原镜像和mellow_c8204d8；all先CPU完整模型预检一次，再逐任务输入比较/独立vc提交，单任务失败不阻断另一项，CPU失败零提交。支持check-args无资产无Torch、preflight-only无GPU、模型配置/数据/scorer/参考/输出路径覆盖。新根samsone356m_eval_fp32_v1/float32/{mmau,mmar}，log/samsone356m_eval独立；原run_config/input_catalog/raw/progress/predictions/official_evaluation/evaluation_report保存，fsync/锁/partial备份/完整坏行身份进度冲突拒绝/同命令补缺续跑/完成1000仅重评分保持。

最终完整本地CPU43/43通过、0skip，约134秒：新356M适配14＋原stage1/full eval29。真实FP32小32层Llama eager/SDPA、3/17/55prefix各六步cache对完整重算、原公开EOS/100token/无EOT/观察一致/Parameter值与层编号保持/hooks清理，真实960宽15:5 GQA/projector短序列缓存对照；正式32×960/MLP2560配置meta库存、完整官方360M分词及同shape错计算/BPE变更拒绝；真实完整小32层BF16 checkpoint序列化到FP32逐值strict加载及缺失/shape/nan/dtype/alias/额外state拒绝通过。

两项各完整1000合成cohort实际原官方scorer，原序/MMAR空槽/250空答仍完整分母、完整重跑零生成、两项各13+987恢复/partial备份、原音频差异拒绝；跨模型不同checkpoint通过，错protocol/metadata/scorer/题面顺序/音频/缺参考拒绝，模型CPU一次/失败零vc/单vc失败继续/CPU-only不vc及真实Bash入口/help/空格引用通过。小encoder/features/model tokenizer、合成1000题及模型准入为明确夹具，meta库存不分配生产权重；原stage1另测真实音频/完整分词，不登记生产checkpoint/CUDA PASS。

首轮43项仅一个提交编排测试comparison模拟未设返回值导致MagicMock无法JSON序列化；补齐测试返回值后完整复验43项通过，生产代码未为失败修改，audit_reports/samsone356m_eval_validation.json保留历史。10份Python3.10语法、两个Bash入口和README三块Bash命令、117项同步文件存在/Git未忽略/空白、新进程两项预览无Torch检查通过。69份旧tracing/原stage1/eval运行文件LF摘要保持，model.py及360M配置分词资产与已跑通tracing逐字节相同。沙箱拒读SoundFile及Bash信号管道后获准沙箱外离线验收，无安装/联网。

本地Windows改核心代码、GitHub中转、远程Linux权重数据结果；未自动暂存/commit/push、读取远程生产checkpoint/音频或提交GPU。README和sync_files给同步及两个提交命令，用户同步后在远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行bash code/RSmol/run_samsone356m_eval_3090.sh mmau及同入口mmar，也可all。生产FP32/CUDA/3090/真实分数仍由远程预检和作业内确认。RM仅前插，下方旧全部字节保留并核验SHA。

## 2026-12-02：Samsone-356M 三项 tracing 改为每任务4×3090

按用户要求直接修改现有隔离samsone356m_tracing路线，三个入口改名为run_samsone356m_{mmar_tracing,mmau_tracing,reasonaqa_tracing500}_4gpu_3090.sh，移除原三个356M的8gpu入口；134M原8gpu入口保持。单项资源现为pdgpu-3090/4GPU/32CPU/128G/1node，原镜像和mellow_c8204d8不变。config.WORLD=4统一用于torchrun四进程、导入Torch前GPU绑定、四UUID一致性检查、collective收集、screening及selected分片和最终合并；不是仅修改vc的GPU数。MMAR/MMAU各rank250题、Reason原5000池各1250题，入选500各rank125题；样本选择仍按同seed1234全局顺序，不因rank数改变选择口径。

新manifest/output目录samsone356m_tracing_{task}_native_bf16_32layers_4gpu3090_v1，protocol world4与8卡身份隔离；旧8卡manifest和输出不可直接作4卡续跑。模型构造/32层960维/BF16/原生音频及题面/34111字母和yesno likelihood/筛选/RR/bootstrap/缓存内容/绘图数值代码及配置分词资产共12项逐字节摘要保持。原134M与共享stage1/eval/analysis的83份母本LF摘要保持，未自动提交Git或远程GPU。

完整离线CPU验收46/46通过、0skip：在原45项基础上增加四卡反序可见GPU映射、错误8卡环境/重复GPU/错误rank拒绝、1000/5000/500/3题四分片全覆盖及旧8卡协议拒绝。实际四个新CPU Gloo进程执行生产worker完整1000筛选/32层patch/空rank、第8层注入中断后恢复跳过前7层、完整再跑零新增patch；三个真实4gpu Bash入口检查-p3090/-g4/-c32/-m128G/-n1和空格参数。原32层BF16/960维GQA/严格checkpoint/完整分词与音频前端/全量eval回归保持通过。模型/CUDA为明确测试夹具，不代表生产4卡CUDA吞吐或曲线PASS。沙箱拒读已有PIL后获准沙箱外离线验收，无安装联网。报告audit_reports/samsone356m_tracing_validation.json保留旧8卡验收及失败历史。

README同步全部4卡命令和新目录；sync_files仅列现存文件，git_add_paths另包含原三个tracked 8gpu入口的删除。用户本地git add -A --pathspec-from-file=code/RSmol/samsone356m_tracing/git_add_paths.txt、审阅后自行commit/push；远程仓库根git pull --ff-only后分别bash code/RSmol/run_samsone356m_mmar_tracing_4gpu_3090.sh、bash code/RSmol/run_samsone356m_mmau_tracing_4gpu_3090.sh、bash code/RSmol/run_samsone356m_reasonaqa_tracing500_4gpu_3090.sh。同命令--check-args预览，4卡版本中断用同参数同目录续跑。RM仅前插，下方旧全部字节保留并核验SHA。

## 2026-12-02：新增独立AudioMCQ全量4×4090版本，原8×3090保持

按用户要求从当前全量实现复制隔离为code/RSmol/audiomcq_cot3_full_4x4090/，新增run_audiomcq_cot3_full_4x4090.sh；pdgpu-4090/4GPU/32CPU/128G/1node、原容器和audiomcq_qwen35_pilot。独立模块/format/source身份/日志与输出根audiomcq_cot3_full_4x4090_v1，WORLD=4，eligible_index%4分片、四个worker/rank00..03、四卡startup协调和合并/恢复/repair全部按四份工作；不仅修改调度-g。使用新run目录，八卡未完成batch不能当作四卡恢复数据。原8卡3090包和外层入口15个文件与本次修改前字节SHA完全相同，其它训练/评测不变。

每卡batch8（合计最多32条）、BF16/SDPA/eval/greedy/单beam/cache/关闭thinking/seed1234/TF32off；原问题、原序选项、完整unstructured_cot三字段输入和prompt保持，只有最后一句得出答案的话移除、更早答案相关信息允许保留。removed_final_sentence仅字符串参考，不做原文/标点或步骤文字匹配。输入4096/输出1024 Qwen tokens、每条最多2次内容尝试、Samsone native规范化及34111映射后各步前60正文IDs保持；超长直接截断不请求改写，OOM拆4→2→1。四卡保留原子batch/fsync恢复、FAILED隔离/新目录只补失败、原成功记录逐行字节复用、原顺序唯一覆盖/200条review、raw_catalog及repair祖先摘要验证；未读音频、未生成训练序列。

离线CPU验收61/61、0skip，原单卡35项+四卡26项：正式本地Qwen tokenizer/chat模板与完整Samsone tokenizer/native映射、35条四份9/9/9/8分片及完整合并、245条过滤与固定200review、168条数据中rank1首8条落盘中断后只补34条、失败重试/隔离与only-failed补跑原成功字节保持、OOM拆batch不占内容次数、逐条EOS/PAD、日志/源/身份/原始回复及祖先漂移拒绝、四GPU UUID映射/单卡隔离、worker失败终止同伴、八可见GPU及八rank配置拒绝通过。真实Bash新外入口/CPU隐藏CUDA/launch保留、空格参数、无site-packages预览、Python3.10 AST和脚本/README语法通过。Qwen/CUDA/vc/conda为明确接口夹具；没有安装依赖、提交远程GPU或声称真实4090显存吞吐通过。

README给四卡提交、CPU预检/合并/验证/恢复和repair命令。parent_sources保存当前八卡母本代码LF摘要、15份共享原生/pilot依赖引用及原八卡15文件字节基线。sync_files.txt列41项本版本及必要共享依赖/测试/报告，不含权重、数据、环境或删除八卡入口。报告audit_reports/audiomcq_cot3_full_4x4090_validation.json与rm_preservation.json；RM仅前插，下面全部旧历史字节保留SHA核验。未实际git stage/commit/push。

用户本地git add --pathspec-from-file=code/RSmol/audiomcq_cot3_full_4x4090/sync_files.txt，审阅后commit/push；远程RSLAM git pull --ff-only，export AUDIOMCQ_COT3_ENV=audiomcq_qwen35_pilot，bash code/RSmol/run_audiomcq_cot3_full_4x4090.sh --run-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_full_4x4090_v1/run_001。内部CPU准备成功后单次提交四卡；原run_001不存在时用于首次运行，断点恢复使用相同目录和参数。

## 2026-12-02：LoopRes MMAU／MMAR评测统一每项1张3090

按用户要求仅修改本次samsone_loopres_eval：提交queue从pdgpu-4090改为pdgpu-3090，GPU仍每项1，8CPU/32G/1node、镜像与mellow_c8204d8保持。外层入口run_samsone_loopres_eval_4090.sh改名run_samsone_loopres_eval_3090.sh，arguments源码身份引用、既有入口测试和README同步更新。指定checkpoint、输出目录、FP32/原生greedy/max100/EOS/音频frontend/题目顺序/原官方评分/缓存与恢复实现均未改；其它模型评测资源不变。

参数预览分别mmau/mmar/all均核对3090/1GPU/8CPU/32G/1node，原protocol相等、不导入Torch；现有五项入口测试5/5通过，含真实Bash新入口、空格路径、CPU预检不提交和失败隔离。沙箱内首试3项临时目录拒读写，获准沙箱外离线复验通过，无生产逻辑修复。没有重复57项模型数值验收，原结果保留；报告resource_update_20261202独立记录本次5项。

sync_files更新为288项现存文件；新增git_add_paths.txt共289项，包含旧4090入口的删除路径，避免GitHub中转漏同步改名，README暂存命令改用此清单。77份原母本/训练源码LF摘要保持、三个修改Python文件3.10语法、288项存在/Git未忽略及diff检查通过。RM仅前插，原全部字节完整保留并核验。未自动暂存/commit/push或提交GPU；本地入口通过不表示生产3090推理已经运行。

用户本地git add --pathspec-from-file=code/RSmol/samsone_loopres_eval/git_add_paths.txt后审阅commit/push；远程仓库根git pull --ff-only，再分别bash code/RSmol/run_samsone_loopres_eval_3090.sh mmau与同入口mmar。以下旧记录保留。

## 2026-12-02：交付Samsone L11～22×3 LoopRes最终step12336的MMAU／MMAR评测

按用户批准计划新增独立code/RSmol/samsone_loopres_eval/及run_samsone_loopres_eval_4090.sh，复制隔离自samsone_ac_full_avqa_eval，仅本次schema3 LoopRes模型。精确绑定outputs/RSmol/samsone134m_ac_full_avqa_l11_22x3_loopres_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261201_162639566531639/formal/checkpoints/model--step-12336.ckpt；不扫描latest。mmau/mmar单项或all两项，模型默认l11_22x3_loopres，现有训练/concat-gate评测/原始评测代码保持。仍为本地Windows改核心代码、GitHub中转，权重数据输出在远程Linux；未自动暂存/commit/push、读取远程生产资产或提交GPU。

确认本路线合并完整AudioMCQ＋过滤AVQA、789456行/GBS128/每轮6168步/两轮12336、单LR3e-5→3e-6。执行L1..10→[共享L11..16/L17..22]×3→LoopRes readout→L23..30，30物理层/54层调用/六block/73次read/一次final norm，无concat gate；每block从U=None开始，累加attention/MLP更新，W1、P始终可读、第三轮不直接读第一轮，最终P/B2.1/B2.2/B3.1/B3.2。保留原训练LoopResLayer/LoopResRead和105984个已训练query/key/read norm/readout参数，不改子层公式。

原发布Samsone完整strict构造冻结参考→安装本路线原训练结构→strict覆盖全部schema3训练state。检查route/step12336/cursor[2,0]/FP32/数据格式/geometry/500训练长度及完整LoopRes结构源窗口合同、自身contract checksum和初始化checkpoint SHA；核对完整tensor keys/shape/dtype/finite、恢复逐值相同、冻结Whisper/pooler/SEP/embedding与原初始化相同、三份embedding/head别名及Parameter绑定。恢复projector/全部decoder/final norm/LoopRes；不创建/恢复optimizer/scheduler/RNG、不扫描训练全库，不以当前训练代码SHA作门槛，保存摘要与dataset seal只溯源。

新增仅评测实例的LoopRes缓存forward，54逻辑attention各独立KV槽，三轮物理权重共享、原layer_idx/Parameter/mask/RoPE保持。每forward重新构建当前token的P/历史block/当前U，read按token独立，跨token只保留attention KV；无源隐藏状态跨forward或跨题持久化。逐次检查54层/六block位置16、22、28、34、40、46/全部73次完整信息源/一次norm及KV等长增长。首题真实音频prefix/prefill＋两步增量与同权重原训练RecurrentDecoder无cache完整重算对照，logits atol/rtol1e-4、argmax相同；探针EOS后强制续写不改变正式首EOS停止。首题原公开生成观察/无观察token/text/prefix对照。

完整沿用此前samsone_eval FP32协议、data/scoring/storage：全参数/前向FP32，batch1/eval/inference_mode/noAMP/TF32off/seed1234；SoundFile FP32→各声道16k→mono/首30秒或右补480000→Whisper50audio/两SEP；原问题选项规范化后精确answer cue，无题面EOT/固定256/PAD17；原公开Samsone→AudioLM→HF generate greedy/单beam/cache/max100新token/首EOS0/原decode strip，原生成文本直接交原官方evaluation.py，不抽字母/替换正文/额外清洗CoT。MMAU1000原parquet物理序/ID/WAV优先bytes回退，MMAR1000原metadata序/空槽保持；空答完整分母、错误停并续跑不跳题补抽。训练含CoT也保持100token上限。

提交前及GPU节点只读核对samsone134m_eval_fp32_v1/float32/{mmau,mmar}的run_config/input_catalog/evaluation_report：PASS/1000、原协议/初始化checkpoint/metadata/scorer、逐题ID顺序/题面选项prompt/实际音频bytes；挂载别名可不同内容相同，reference-root可覆盖。all模式CPU完整模型预检一次，各任务对齐后独立vc提交，单项失败不阻断另一项。每项pdgpu-4090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8；无依赖安装。新输出根samsone134m_ac_full_avqa_l11_22x3_loopres_eval_fp32_step12336_v1，按model/run/step/benchmark隔离；log/samsone_loopres_eval独立。保留原逐题fsync/锁/partial先备份/坏完整行身份进度冲突拒绝、同命令补缺续跑/完成1000仅重评分，以及check-args和preflight-only。

最终完整本地CPU57/57通过、0skip，约166秒：新增16＋原stage1/full eval29＋LoopRes独立递推12。非零LoopRes参数下eager/SDPA、3/17/55长度/两样本padding/六步KV对原训练完整重算、54槽独立/完整73源轨迹/Parameter数值与物理编号保持；576维9:3 GQA/105984 adapter短前向通过。真实AdamW一步更新后用生产schema3 payload/save落盘并weights_only/mmap strict模型恢复、无optimizer恢复；错route/schema/步数/旧格式/geometry/窗口/分块/readout/gate/checksum/初始化、缺adapter/shape/dtype/nan/frozen/alias/额外gate拒绝。原生EOS和100token、无题面EOT/公开调用对照与hooks清理通过。

两项各完整1000合成cohort实际调用原官方scorer，原序/MMAR空槽/250空答仍完整分母、完成再跑零生成、两项各13+987恢复/partial备份/原音频差异拒绝、模型CPU一次/失败零vc/单vc失败继续/真实Bash入口及空格参数通过。首轮57项仅续跑测试MMAU/MMAR夹具共用临时目录，第二项建目录FileExistsError；修正测试路径加入benchmark后完整57项复验通过，生产代码未改，历史保留audit_reports/samsone_loopres_eval_validation.json。微型encoder/features/model tokenizer、合成cohort准入/最终训练步数元数据为明确夹具；原stage1另验真实音频前端/完整官方tokenizer，不登记生产checkpoint/CUDA PASS。

11份Python3.10语法、两个Bash入口/README三段Bash命令、287项同步文件存在且Git未忽略/无尾空白、新进程两项预览无Torch导入、77份母本/训练运行文件LF摘要保持检查通过。parent_sources.json记录基线，不作为训练SHA加载门槛。README/sync_files给完整提交/同步/参考目录/输出/续跑命令；RM仅前插，以下原全部字节保留并核验SHA。沙箱拒读已有torchaudio及Bash信号管道后获准沙箱外离线检查，无联网/安装。

用户同步后远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行bash code/RSmol/run_samsone_loopres_eval_4090.sh mmau及同入口mmar；也可all单次命令提交两项。生产checkpoint/CUDA/4090和真实分数由远程预检与作业确认，本地CPU通过不代表生产PASS。

## 2026-12-02：隔离交付 Samsone-356M 32层文本基座的三项静音恢复 tracing

按用户确认计划从samsone_analysis复制隔离新增code/RSmol/samsone356m_tracing/，三个入口run_samsone356m_{mmar_tracing,mmau_tracing,reasonaqa_tracing500}_8gpu_3090.sh。仅tracing，无训练/CKA/跳层/结构改造；原134M训练/评测/分析及83份母本运行文件LF摘要保持。仍本地Windows修改核心代码、GitHub中转，生产checkpoint/数据/输出在远程Linux；未实际暂存/commit/push、安装依赖、加载远程权重或提交GPU。

默认完整models/Samsone/samsone_356m_model_bf16.ckpt，32层/hidden960/MLP2560/15:5 GQA、原RoPE/epsilon/tied head；完整Whisper-tiny/pooler、384→960→960 projector与学习SEP按完整库存strict恢复，先CPU逐值FP32核验后全模型BF16驻留和前向，eval/inference_mode/无AMP/TF32off/seed1234。随代码交付SmolLM2-360M官方配置值与完整tokenizer，不需基础360M权重；两个分词文件原始Git blob ID与官方360M目录一致，配置仅JSON排版归一化。upstream_assets记录来源与SHA，CPU检查完整BPE/normalizer/pre-tokenizer/49152词表/特殊ID/34111映射，拒绝仅shape相同但激活/attention/RoPE/cache不同配置。沿用现有mellow_c8204d8、SoundFile/torchaudio16k→mono/首30s或补零480000、Whisper50audio/两SEP/动态文本、原生规范化与精确answer cue，无题面EOT/PAD17/prompt256。

只复用原Mizar MMAU1000/MMAR1000及ReasonAQA原固定5000 prepared pool的原题面/选项/GT/音频引用，356M重新分词和筛选，不使用134M筛选分数或状态。MCQ裸小写字母，yes/no保持；完整34111词表FP32 log_softmax后FP64 exp，空槽null/原序并列规则、原未映射GT全分母保持。MMAU三组331/230/439，MMAR四层43/404/412/141。clean正确、静音错误且Pclean>Psilence才合格；MMAU/MMAR用全部合格题，零题NO_QUALIFYING。ReasonAQA完整5000扫描，seed1234全局打乱顺序前500合格题后按原池排序；不足500保留证据并非零退出INSUFFICIENT_QUALIFYING。两模型入选子集可不同，不把条件子集当完整benchmark准确率。

静音零波形正常经同一frontend/encoder/projector，仅替换50audio；每题保存[32,T_i,960]原始BF16 post-block全文本状态，final norm前、不池化。每层1..32独立从同静音prefix重跑全部32层，只替换该层文本输出，audio/SEP保持corrupted路径，不累计/跳层/生成。检查capture和重复状态、cache/no-cache prefill、layer0静音和layer32全词表raw logits等于clean；每个入选题再查末层。patch形状必须覆盖全部文本位置且BF16/finite。逐题RR不加epsilon/clip，等题权mean/分位数/2000bootstrap95%CI/原分组/负值与>1计数/gap敏感性保持；N×32矩阵和完整1..32图轴。T256时每题15MiB，500约7.32GiB/1000约14.65GiB；Reason筛选缓存全部合格题，可能多于500，实际容量依T与N。

每项单次vc提交pdgpu-3090/8GPU/64CPU/256G/1node，原镜像/原环境；CPU环境、配置分词和原题池准入后提交，GPU节点完整strict加载。八进程各看一张继承GPU并各加载完整模型，Gloo同步阶段/结果而非训练DDP；同作业内controls通过继续，无独立GPU smoke。manifest/output/log/cache/run identity独立为samsone356m_tracing_*_native_bf16_32layers_8gpu3090_v1。保留逐题fsync/原子tensor/SHA/锁/partial备份/坏完整行与重复错分片/进度超前拒绝；同命令仅补缺失screening和patch，仍加载模型执行必要controls。--stage select后同目录默认命令继续；--check-args不读资产/模型或提交。README给全部提交/路径覆盖/续跑/绘图与同步命令。

本地完整CPU验收45/45通过、0skip：原stage1及full eval回归、本路线32层真实BF16小Llama eager/SDPA逐层独立hook参考、参数与层号保持、末层对照、真实960维15:5 GQA/projector短前向、32层生产配置meta库存、真实完整小模型strict序列化/绑定损坏拒绝、真实完整tokenizer及BPE变化拒绝、原1000题manifest只读复用、Reason500全局顺序/不足及零合格、unclipped RR/32层CSV和实际6份PNG+SVG、缓存/partial/进度/损坏和三个真实Bash入口通过。实际八个CPU进程Gloo执行生产worker的1000筛选、3题×32层patch、空rank，第8层前注入中断后父launcher终止其余rank，恢复跳过已完成前7层，完整再跑零新增patch。模型/CUDA为明确编排夹具，小encoder/features/tokenizer为数值夹具；原stage1另测真实音频前端，不冒充生产checkpoint/CUDA PASS。

早期完整44项一处负例重封时仍带旧manifest seal导致预期错误文字不符，修正测试；中断测试的Windows直接rank-env launcher未像生产torchrun结束其它rank而等待，补齐测试父进程failure handling后完整复验通过，历史保留audit_reports/samsone356m_tracing_validation.json。tokenizer原始merges与运行库序列化表示有差异，改为两份真实AutoTokenizer backend的同库规范化比较，保留完整BPE检查。沙箱拒读已有torchaudio后获准沙箱外离线CPU验收，无依赖安装/网络。原始RM全部字节完整保留并核验。

用户本地git add --pathspec-from-file=code/RSmol/samsone356m_tracing/sync_files.txt后审阅commit/push；远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM先git pull --ff-only，再分别bash code/RSmol/run_samsone356m_mmar_tracing_8gpu_3090.sh、run_samsone356m_mmau_tracing_8gpu_3090.sh、run_samsone356m_reasonaqa_tracing500_8gpu_3090.sh（后两条同code/RSmol路径）。生产356M checkpoint/CUDA BF16/3090显存吞吐和真实曲线仍由远程analysis_report确认。

## 2026-12-02：AudioMCQ 全量生成正式切换8×3090

按用户要求将全量入口从run_audiomcq_cot3_full_8x5090.sh重命名为run_audiomcq_cot3_full_8x3090.sh，提交队列切为pdgpu-3090，默认输出根改为outputs/RSmol/audiomcq_cot3_full_8x3090_v1。仍单次vc提交8GPU/64CPU/256G/1node、原容器和audiomcq_qwen35_pilot；每卡batch8、BF16/SDPA、greedy/cache/关闭thinking、内容最多2次、输入4096/输出1024 Qwen tokens和每步60 native tokens不变，OOM自动拆4→2→1保持。旧单卡3090/5090试跑入口保持。

全量runtime/worker/CPU准备/合并/launcher/参数入口/环境脚本七份文件与本次修改前字节SHA完全相同；prompt和原审计/分词依赖15项LF摘要仍相符，只改全量提交queue、输出root、外层入口名称及文档/资源断言。README与方案更新3090；新增git_add_paths.txt同时包含全部48个现存交付文件及旧5090全量入口删除路径，共49项，确保本地暂存后GitHub/远程能完整同步改名，sync_files只列现存文件。

本地完整离线CPU59/59、0skip，含8×3090/64CPU/256G/1node资源与新入口、原始模板/native分词、完整生成/恢复/失败补跑/封存/脚本回归。报告audit_reports/audiomcq_cot3_full_validation.json保留历史；GPU/调度仍为明确接口夹具，未声称真实3090显存吞吐通过。RM仅前插、旧全部字节保留SHA核验。未实际暂存/commit/push、安装环境或提交GPU。

本地git add --pathspec-from-file=code/RSmol/audiomcq_cot3_full/git_add_paths.txt，审阅后commit/push；远程RSLAM git pull --ff-only，export AUDIOMCQ_COT3_ENV=audiomcq_qwen35_pilot，bash code/RSmol/run_audiomcq_cot3_full_8x3090.sh --run-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audiomcq_cot3_full_8x3090_v1/run_001。该命令先CPU准备再单次提交八卡；使用新的3090运行目录，恢复仍须相同源码/配置与原目录身份。

## 本轮交付：AudioMCQ 三步 CoT 全量8×5090生成、原子batch恢复与失败补跑

按用户确认方案新增独立code/RSmol/audiomcq_cot3_full/和run_audiomcq_cot3_full_8x5090.sh。保持本地Windows改核心代码、GitHub中转、远程Linux存权重/数据/输出；未实际暂存/commit/push、安装依赖、修改远程环境或提交GPU。复用现有audiomcq_cot3的CPU审计/过滤、prompt、Samsone native文本规则及已跑通单卡模型加载；本轮不改这些运行逻辑。只将原单卡测试按通配符统计五个入口改为显式检查原五个入口，避免新增全量入口使计数断言误报；现有训练和评测代码不变。

正式入口内部先CPU准入再单次vc提交pdgpu-5090/8GPU/64CPU/256G/1node、原镜像和audiomcq_qwen35_pilot；精确环境prefix传入compute，不传CPU预检的空CUDA mask。父进程验证八个scheduler可见设备，八个子进程分别只看其中一个GPU，不DDP或跨卡拆模型。每卡完整Qwen3.5-4B/BF16/SDPA/eval/inference_mode，关闭thinking、greedy/单beam/cache、seed1234、TF32off、不量化，不新增vLLM或可选内核依赖。

CPU准备默认在新run/source_audit扫描七个原始JSONL；仅过滤答案strip后无法唯一匹配原选项的记录，strong/weak全保留、重复保留，不划train-test。无坏字段时预期571118-56=571062，实际从成功seal读取。Qwen只接收原question/原序choices/完整unstructured_cot，answer和structured_cot等仅作为原metadata保存，不读或stat音频。使用本地正式Qwen tokenizer/chat模板逐条计完整输入长度，默认4096，超限写input_overflow并在申请GPU前停止，不截原CoT。CPU准备冻结源码/prompt/数据审计/配置与模型分片stat/tokenizer/依赖/解码身份；八份tasks只存原始行引用、行SHA、eligible_index和Qwen输入长度，不额外生成CoT-only输入库。

按eligible_index%8固定分片，各卡256条窗口按长度分组，每卡batch8；输出上限1024 Qwen tokens。批量使用左padding及attention_mask，从共同输入宽度后切取生成部分，逐条首EOS终止并忽略后续PAD；不使用整批最后token判断早结束样本。每条内容至多2次，JSON/三步固定stage/非空/EOS/native映射失败时携错误再请求完整JSON；仍失败记FAILED并继续，原始回复/生成token IDs/耗时/错误都保留。removed_final_sentence仅为字符串参考，不做原文或步骤文字匹配；现有prompt原文保持，无60目标token要求。三步仍问题分析+两部分音频描述，仅删除最后一句得出答案的话，早先答案相关描述允许保留。

每步先完整执行原native lowercase/空白/ASCII/重复符号规范化、完整base词表及34111映射，再直接保留前60正文IDs，不含stage/EOS，不为缩短重试；保存完整生成/规范化文本、截断前后计数、丢弃数、base/native IDs、最终decode及回环诊断。OOM按batch拆4→2→1，不消耗内容重试；单条仍OOM/CUDA异常/源身份或输入长度不一致等系统错误停止。八卡同作业内各先至多16条正式样本，rank0额外至多16条batch1对照，记录BF16批量差异供review，不要求逐token相同；各卡就绪后同作业自动继续，不另提smoke。个体内容失败不拦截整库。

每个名义batch写临时文件、flush/fsync、原子rename，Linux同步目录，逐batch不可变且checksum封存；OOM微batch合并成一个名义batch结果再提交。各rank独立文件，无并发写同文件；恢复检查任务/原metadata/每次prompt/原始回复校验和最终分词，仅补缺失batch。未提交tmp保留，完整损坏/未知batch/进度超前/身份变化拒绝。正常父进程SIGTERM触发Python栈展开释放worker锁，系统故障终止同作业其它进程；SIGKILL或被卡住超时强杀仍可能留锁，先确认进程退出再人工处理。已完整封存的run再次提交只CPU验证，不调用vc或加载模型。

磁盘SQLite索引完成原顺序合并、全库唯一性/覆盖/metadata和native token校验，不把全库回复同时放内存，不对每个合并batch做SQLite commit以免共享盘事务开销。结果目录audiomcq_cot3_full_8x5090_v1/<run_id>/含manifest.jsonl（OK、原metadata+cot_steps）、results.jsonl（完整有效分母）、failed.jsonl、每rank原始不可变batch及任务/日志/进度、200条review/preview、来源题型/截断/重试/显存/吞吐报告和最终manifest.seal。raw_catalog绑定所有当前run原始batch的长度/SHA；verify验证这些文件及全部repair祖先链。eligible=OK+FAILED，全部成功为FULL_PASS，完整处理但少量内容失败为COMPLETED_WITH_FAILURES，均明确报告并正常退出；语义质量始终MANUAL_REVIEW_REQUIRED。

补跑通过--repair-from旧已封存run，在新run只生成FAILED，成功记录逐行字节保持、原回复与原run不覆盖；新run合并出完整全库结果，可再次repair并校验整个祖先链。无任务rank不加载模型，入口仍统一八卡。raw_reference指向原run，因此保留全部parent目录。旧pilot20不覆盖、不混入新身份。权重只核对配置/tokenizer摘要及分片size/mtime，未声称全内容SHA；吞吐明确为当前launcher调用（含启动对照/恢复检查、不含CPU准备与合并），内容尝试数不包含额外batch1诊断生成。

完整离线CPU验收最终59/59、0skip：原单卡35项+全量24项，实际使用官方Qwen2TokenizerFast/完整Qwen3.5 chat_template和Samsone49152/34111资产；真实CPU审计/全模板长度/八份任务/原序完整覆盖/封存/200条review/数据错误过滤，完整35条全流程、168条首batch中断后只补13条、失败隔离/仅失败补跑/原成功行逐字节复用、原始batch后改动及祖先raw漂移拒绝、半成tmp保留/进度超前/重复未知batch/源漂移拒绝通过。真实Bash入口/空格参数/CPU隐藏GPU与launch保留/无site-packages参数预览，Python3.10 AST、七份Bash与README命令语法通过。GPU模型/CUDA/vc/conda为明确接口夹具，测试不冒充生产Qwen forward或八卡显存吞吐；已有本地Qwen权重仅stat，未加载。

首轮54项仅旧脚本通配符固定计数5与新增后6不符，改为原五入口显式清单后后续完整57/58/59项通过，历史失败保留在audit_reports/audiomcq_cot3_full_validation.json。沙箱外使用既有runtime获准离线验收，不联网/装包。parent_sources记录15份既有运行依赖的LF摘要并核对不变；全量sync_files列47个交付路径，含共享依赖/测试/报告/文档、不含数据/权重/环境。RM仅前插，原全部历史字节保留及SHA核验，报告audiomcq_cot3_full_rm_preservation.json。

用户本地git add --pathspec-from-file=code/RSmol/audiomcq_cot3_full/sync_files.txt后审阅commit/push；远程RSLAM git pull --ff-only、export AUDIOMCQ_COT3_ENV=audiomcq_qwen35_pilot，bash code/RSmol/run_audiomcq_cot3_full_8x5090.sh --run-dir <新输出目录>。可先--preflight-only后同目录正式提交；恢复使用相同目录和原参数。CPU合并/验证为bash code/RSmol/audiomcq_cot3_full/run.sh merge|verify --run-dir ...；补跑新目录传--repair-from旧目录。README给全部命令与产物/恢复边界。尚未执行远程真实全量生成或GPU准入。

## 2026-12-01：删句参考字段不再做文本匹配校验；拟定8×5090全量生成计划

用户核对唯一失败样本，原句结尾为correct answer is "3.9s."，模型removed_final_sentence为correct answer is "3.9s".，只是句号/引号位置变化，明确要求删掉该字段校检。已删除原文精确proper-suffix匹配及由removed字段对步骤文本做子串重复检查；字段保留为字符串参考，不参与文本一致性门槛。JSON字段/三步固定stage/非空/正常EOS/Samsone native映射和60正文token规则保持，prompt原文保持。运行配置/汇总报告明确记录informational string only policy。原始CoT不是依据removed做字符串replace，因此此放宽不改变原数据，也不误删内容。

已有runtime离线CPU最终35/35、0skip：新增句号引号差异/非后缀/与步骤重叠均接受、非字符串仍拒绝，以及20条真实pilot编排使用参考删句差异时20次生成、零额外重试。原审计v2过滤/tokenizer/恢复/Bash及单卡接口验证保持。报告audit_reports/audiomcq_cot3_validation.json保留历史。用户已回传真实远程20条处理19OK/1FAILED/21尝试，失败是上述精确匹配；本地未执行GPU，不把旧结果原地改成PASS。由于原全包源码绑定身份，本次代码变更后旧审计/pilot不能混用，新正式代码冻结后一次新审计；旧结果保留。

新增FULL_GENERATION_PLAN.md待用户确认，尚未实现八卡或提交作业。建议同一vc作业8×5090/64CPU/256G/1node、既有audiomcq_qwen35_pilot与容器；8独立进程各一完整BF16 Qwen3.5-4B副本，沿用Transformers/SDPA/greedy/关闭thinking/KV cache。每卡初始batch8，OOM拆4→2→1，单条仍OOM或系统异常停止并保留进度；内容至多2次。输入4096/output1024为Qwen tokens，三步各60为生成后native Samsone tokens，不要求Qwen估算。完整模板输入先CPU计数，超长不截源文、明确报告。批量左padding/mask、共同prompt宽度切分、每条首EOS后PAD忽略，不能沿用batch1检查最后token的逻辑。

计划全量处理审计VALID（预期571062，实际从seal读取），strong/weak全部、不去重/不划train-test；eligible_index%8固定分片、按原序最终合并，256条窗口长度分组。正式作业内每卡先16条真实batch准入（合计128、纳入正式结果），第一批另作batch1对照，工程检查通过同作业继续，无另一次GPU提交；批量数值差异不承诺逐token等同。每batch原子提交/fsync、每rank独立文件，恢复只补缺失、覆盖和唯一性校验；FAILED独立repair轮次为待实现能力。所有原始metadata+新增cot_steps、长度/原文/映射ID，raw回复与重试单独归档；输出新audiomcq_cot3_full_8x5090_v1/<run_id>/，manifest只含OK，results完整分母，failed隔离、固定200条preview、覆盖/性能/截断/来源统计和最终seal。全量完成需eligible=OK+FAILED，全部成功与部分失败完成分开表示。耗时待实际吞吐，不拿20条数量推测速度。plan全文包含当前system/user/schema原样快照和详细设置供用户核对，sync_files已加该文档。

本轮仅已授权校验放宽、测试及文档，未新增全量可运行入口，未安装依赖/修改环境/commit/push或提交GPU。RM仅前插，以下历史完整字节保留核验。

## 2026-12-01：AudioMCQ 审计 v2 过滤答案不匹配记录；定位克隆环境尚未升级

用户回传远程原始数据审计571118行、56个错误，确认全部为answer无法唯一匹配原选项，并明确允许直接过滤。现仅将这一类改为可追溯FILTERED，不修改原始JSONL、不猜测答案；其它字段均检查通过后才执行过滤，避免掩盖坏标签/结构。支持零匹配或多匹配，保留strip-only判定。index仍记录每个物理行，过滤行另写filtered_rows.jsonl并在issues.jsonl记录原位置/原行SHA/问题/答案/选项/匹配数；报告区分rows、eligible_rows、filtered_rows、invalid_rows及来源计数。仅VALID进入20条reservoir与推理，过滤产物和政策纳入成功seal。AUDIT_FORMAT升为v2；旧失败现场不覆盖，远程新目录source_audit_v2重审，verify和submit同时传该目录。如确仅这56条，应eligible571062/filtered56/invalid0，但尚未远程执行v2，不能当作新验收结果。

用户在audiomcq_qwen35_pilot中仍ImportError；随后pip show确认实际transformers为4.54.1，位置确在新环境内。因此克隆已完成而升级未成功，不归因为CUDA或权重问题，也不猜测pip具体失败原因。指导用户直接在已克隆环境中固定当前torch==2.11.0+cu128、补装transformers==5.3.0及必要依赖、复核真实模型类及CPU env检查；无需重新clone，不修改mellow_c8204d8。README增加已克隆但仍旧版的处理说明。本地没有安装包、克隆环境、访问远程或提交GPU。

已有runtime离线CPU回归33/33、0skip；新增56条答案不匹配过滤/原始bytes不变/20条选择排除过滤行/已过滤记录禁止读入推理/过滤文件篡改拒绝，以及多选项匹配过滤/其它schema错误不被掩盖。原格式恢复/tokenizer/Bash/单卡资源等31项保持通过。报告audit_reports/audiomcq_cot3_validation.json保留历史运行；prompt、60-token规则、推理与其它训练路线保持。RM仅前插，旧全部字节保留校验。

## 2026-12-01：AudioMCQ 三步过程监督的 CPU 审计与 Qwen3.5 单卡 20 条试跑

按用户批准新增独立 code/RSmol/audiomcq_cot3/，CPU 入口 audit_audiomcq_cot3.sh，单卡入口 run_audiomcq_cot3_pilot_3090.sh／5090.sh。保持本地 Windows 修改核心代码、GitHub 中转、远程 Linux 保存数据/权重/输出的流程。未改动既有训练、评测或数据准备实现，未实际暂存/commit/push、克隆环境、安装依赖或提交 GPU。

源为远程 data/AudioMCQ/datasets 下七份 AudioMCQ_<source>.jsonl。标准库 CPU-only 流式审计显式隐藏 CUDA，不导入 ML 库、不加载权重、不读取或 stat 音频。检查真实 JSON/字段/四选项/答案唯一匹配/source/strong-weak；逐物理行保留原始偏移、长度、SHA 和状态，坏行完整报告，不默默跳过。相同 recording 的不同问题有效，完全重复 QA/CoT 报警但保留。有效审计最后发布封存 manifest；失败保留现场、不发布成功身份。固定 seed1234 分来源 reservoir 抽取前六来源各3、TACOS2，共20条并按原始全局顺序运行。pilot_selection 仅存原始行引用，按偏移取原 JSONL；不另建仅含 CoT 的输入库。

Qwen 仅接收 question、原序 choices、完整 unstructured_cot，不使用 structured_cot 或 answer。prompt 保持最小改写和原句优先，仅去掉最后一句得出答案的句子，更早出现的答案表述可保留。三步固定 question_analysis、audio_description_1、audio_description_2；后两步只是音频描述两部分，短描述拆分、长描述融合，不添加新音频事实。已删除 and aim to fit within 60 target-model tokens。程序端执行原生 lowercase/4+空白/ASCII/重复横线井号规范化，以完整 base tokenizer 和34111映射计正文token，直接保留每步前60 IDs，不含stage或EOS，不因超长让Qwen重写。保存原始生成、规范化全文、原始metadata、截断前后长度/标志、base与Samsone IDs及decode回环诊断。程序只校验结构/原文后缀/词表等，语义忠实度与是否完整删除末句仍须看preview人工检查。

默认先激活 mellow_c8204d8、既有 miniconda3 和原镜像；环境检查验证 Qwen3.5-4B 条件生成架构、分片存在/stat、真实类导入、AutoConfig/Tokenizer和关闭thinking模板、Samsone完整词表。CPU_READY不表示权重加载或CUDA通过。既有环境不兼容时不安装包、不提交GPU；独立clone_env.sh才会再检查并克隆至新audiomcq_qwen35_pilot环境，约束原torch，适配transformers==5.3.0并再查功能，不修改源训练环境。不自动升级torch/CUDA或编译可选内核。原资产缺失优先报artifact，不能靠复制环境解决。

试跑经CPU准入后单次vc提交1GPU/8CPU/32G/1node；两入口选其一。Qwen路径 models/Qwen4B；Samsone tokenizer路径 models/SmolLM2。BF16/SDPA/batch1/greedy/单beam/cache/关闭thinking；默认Qwen输入4096、输出1024，原始CoT超输入上限报错不截。每条默认至多2次，仅JSON/结构/映射/EOS不合格时重试，长于60直接截断不重试。生成异常停止保留现场；重试仍失败则记FAILED并完成其余选择，最终manifest仍20行。逐条fsync/校验封存/输出互斥锁，原文、prompt、模型stat、tokenizer、源码、依赖和解码身份绑定；支持7+13恢复，半行先备份、完整损坏/重复/进度超前/身份变化拒绝。20条完整重跑不加载模型；FAILED保留，需要改变参数或重试失败样本时换输出目录。

默认输出 outputs/RSmol/audiomcq_cot3_v1/{source_audit,pilot20}，后者含raw_generations.jsonl、pilot_manifest.jsonl、preview.md、pilot_report.json及环境/模型身份报告。PILOT_PASS仅为20条程序验证通过，始终标记MANUAL_REVIEW_REQUIRED。权重身份采用size/mtime，不声称全内容哈希。source审计核对实际数据数目，不套用旧训练view或官方参考数。

本地已有runtime离线CPU验收31/31、0skip，真实执行标准库七来源审计、UTF-8/CRLF原始行定位、损坏/冲突/重复诊断、选择稳定/只读复用/资产漂移拒绝、完整官方49152 tokenizer与34111 map及原native规范化对照、精确60/61边界、截断不重试、20条成功与失败保留、格式修复原始输出、7+13与partial恢复、完成后零生成、journal/身份/进度/原metadata冲突拒绝。真实Bash入口及空格参数、CPU隐藏CUDA/单卡可见性、已有环境适用不克隆、不适用仅改新环境、源环境保护、两队列单卡资源和只提交一次通过。Python3.10 AST、五份脚本及README Bash语法通过。Qwen生成/CUDA/model/conda/pip/vc为明确接口夹具，不冒充真实推理；本地Qwen4B仅确认config/文件清单与stat，未加载权重。初次沙箱临时目录拒读后获准离线验收；首轮零计数字段与测试UTF-8读取两处问题修复，历史记录保留。验收报告 audit_reports/audiomcq_cot3_validation.json。

README含全部命令/语义/产物/恢复与边界；parent_sources.json记录六份既有参考源码和分词依赖摘要、官方参考链接、本地Qwen清单；sync_files.txt给代码/文档/测试/报告同步清单，不含权重、数据或环境。RM仅前插，原全部历史字节保留并核验。

用户同步后在远程 /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM 执行 bash code/RSmol/audit_audiomcq_cot3.sh，再 bash code/RSmol/audiomcq_cot3/run.sh env，通过后 bash code/RSmol/run_audiomcq_cot3_pilot_3090.sh（或5090）。若env明确环境不兼容，再运行 bash code/RSmol/audiomcq_cot3/clone_env.sh，并 export AUDIOMCQ_COT3_ENV=audiomcq_qwen35_pilot 后复查/提交。尚未审计远程真实JSONL或验证生产Qwen/CUDA/3090/5090吞吐与显存。

## 2026-12-01：隔离交付 Samsone L11～22×3 LoopRes 训练，单学习率3e-5→3e-6

按用户确认方案从当前samsone_s2_l11_22x3_concat_gate复制隔离为code/RSmol/samsone_s2_l11_22x3_loopres/，新增入口run_samsone_s2_l11_22x3_loopres_3090.sh。原训练包、入口、测试及其它生产路线保持；parent_sources.json保存23份当前母本文件的LF摘要，最终逐份相符。仍为本地Windows改核心代码、GitHub中转、远程Linux权重/数据/输出。未自动暂存、commit、push、访问远程资产或提交GPU。

采用用户下载C:/Xlance/assets/LoopRes-main的官方架构：L1..10一次→[共享L11..16 / L17..22两个均匀六层block]×3→LoopRes readout→L23..30一次→原final norm/head。30个物理层、54次Transformer调用、72次子层read加1次readout，彻底去掉旧concat gate。B=2、W=1；每个block从U=None开始，attention/MLP输出累加到U，完成block输出就是U。子层读P、上一轮两个block、本轮已完成block以及当前U（存在时）；P为L10输出始终可读。各轮block入口依次(P)/(P,B1.1)/(P,B1.1,B1.2)/(P,B1.1,B1.2,B2.1)/(P,B2.1,B2.2)/(P,B2.1,B2.2,B3.1)。最终读(P,B2.1,B2.2,B3.1,B3.2)，最大5源。第三轮不直接读取第一轮，完整BPTT仍回传全部三轮，不detach；W限制直接源集合，不保证总训练激活显存恒定。

score=q_content·RMSNorm(value)+q_loop·static_key，逐token对源轴softmax后混合原始value。每物理core层四种query各轮独立、两read norm在三轮共享；P/block/U各静态key独立；readout独立query/content query/norm。query零、key N(0,1)、新norm scale1/原epsilon。新增184×hidden=105984参数。首步key/read norm任务梯度为零，第一轮首block首attention只有P，其两query任务梯度恒零均符合公式；所有可训练梯度必须存在且有限，不要求每个向量任务梯度非零。完整strict加载原Samsone后安装结构，逐值/Parameter对象/embedding-head绑定保持，无post_init重置。

官方Qwen3/旧HF适配为当前原生Llama/Transformers4.54.1 inputs_embeds、causal/padding mask与RoPE，不改物理layer_idx。read采用与官方CPU分支逐值相同的原生PyTorch FP32公式，只stack源logits而非完整源张量；未调用官方Triton kernel。reference/保留官方model/kernels/train/config/LICENSE/pyproject，生产不导入；upstream_sources.json记录本地来源、原始及LF摘要和适配差异，不声称未知源码revision。

所有可训练参数单AdamW组all：峰值3e-5/min3e-6，ceil5%从min warmup到max，之后cosine、最后实际更新min；显式返回warmup峰值配置，避免浮点末位误差。其它母本保持：betas(.9,.999)/eps1e-8/WD.01且query/key/norm/bias全部衰减（不采用官方向量WD0）、无梯度裁剪。参数/前向/梯度/moments全FP32、无AMP/TF32/GradScaler/cache/checkpointing。冻结Whisper/pooler始终eval、SEP、embedding/绑定head；训练projector/全部30层/final norm/LoopRes。projector dropout.5/seed1234、2epochs/8GPU×micro4×GA4=GBS128、pdgpu-3090/64CPU/256G/1node、原镜像/mellow_c8204d8保持。

数据/索引/完整两轮trainer/staging和原生文本预处理从母本保留，仅改命名空间和trainer日志读取的单LR组名。默认data/Mizar/ac_full_avqa_merged_v1，完整seal/map/text_audit/stat，不重新筛选去重或全库音频解码；保留S1/S2直接回答和CoT完整answer+EOS、SoundFile16k/mono/首30秒或480000补零、50audio+两SEP、动态文本/总上限500且不截断、原answer-only CE归约。实际N取seal；已报告789456对应6168步/epoch、12336总步、617warmup、每轮尾80、保存3084/6168/9252/12336。原shared-first后台原字节staging、容量/owner/统一边界切换及失败清理保持。

新route为samsone134m_ac_full_avqa_l11_22x3_loopres_frozen_embed_fp32_2epochs_gbs128_v1；output/index/log/tmpfs独立。完整checkpoint schema3，保留全模型/AdamW/scheduler/每rank RNG/游标/代码与数据资产环境合同。仅本路线同合同最新完整未完成checkpoint从原outer root恢复；旧concat-gate或其它结构不能full-resume，伪造route/schema/合同仍因inventory拒绝。新权重后续评测需对应LoopRes结构，本次交付训练及恢复。

完整本地CPU73/73通过、0skip：本路线16、LoopRes独立测试12、混合数据8、原stage1 21、未改母本训练16。覆盖官方CPU read逐值和独立FP64每输入梯度、非零query的eager/SDPA全递推及多长度/padding、全部73信息源/6block/54层/一次final norm、109处中间输出有限非零梯度、初始化零梯度及后续key学习、576维9:3 GQA短前向和105984计数、全部生产LR游标/单组及向量WD、有效AdamW更新后两路线完整落盘weights_only验证及跨路线/损坏拒绝。真实两进程CPU Gloo运行生产trainer两轮/8+1尾批与空rank，step1中断恢复后模型全部值与AdamW moments和连续训练逐值相同。真实官方完整tokenizer/音频前端；训练微型encoder/features、命令接口和mount-local stat为明确夹具。首次完整73项仅两处严格LR峰值相等断言因浮点末位失败，修正后全量复验通过，失败历史保留。Python3.10语法20份、Bash两入口、README三段Bash、208项同步文件存在且未忽略、whitespace均通过。

报告audit_reports/samsone_s2_l11_22x3_loopres_validation.json，README含实现/信息源表/全部命令；sync_files.txt包含新增文件及现有依赖，无权重数据环境临时文件。CPU使用现有本地测试环境，沙箱拒读音频依赖后获准离线沙箱外验证，未安装依赖。CPU PASS不代表生产checkpoint/CUDA/NCCL/3090显存、吞吐或收敛PASS；PyTorch read的远程性能尚待实际作业。RM仅前插，下方历史字节完整保留并核验。

本地git add --pathspec-from-file=code/RSmol/samsone_s2_l11_22x3_loopres/sync_files.txt，审阅后commit/push。远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM先git pull --ff-only，再bash code/RSmol/run_samsone_s2_l11_22x3_loopres_3090.sh。支持--check-args/--preflight-only；正式先CPU预检再单次vc提交8×3090。--resume-checkpoint指定本路线原outer_root/formal/checkpoints/model--step-STEP.ckpt自动推导原outer root。

## 2026-12-01：交付完整AudioMCQ＋过滤AVQA三个step12336 checkpoint的六项MMAU／MMAR评测

按用户批准计划新增独立code/RSmol/samsone_ac_full_avqa_eval/和run_samsone_ac_full_avqa_eval_4090.sh，从既有ranges evaluator复制隔离并复用单遍分支，保持现有训练和历史评测代码。绑定三个明确checkpoint：L11～25三轮formal_20261201_085427850546290、L11～22三轮formal_20261201_092517276599273、单遍formal_20261201_105252303734358，均formal/checkpoints/model--step-12336.ckpt；不扫描latest。all对应三模型各MMAU1000/MMAR1000，共六项。

确认三路线均为新ac_full_avqa_merged_v1训练、789456行/每轮6168步/两轮12336步/GBS128，冻结Whisper/pooler、SEP、embedding及绑定head，训练projector/全部30层decoder/final norm，循环版另训练共享gate。L11～25：L1..10→[共享L11..25＋gate]×3→L26..30，共60block，gate25/40/55；L11～22：L1..10→[共享L11..22＋gate]×3→L23..30，共54block，gate22/34/46；单遍30block/无gate。第一轮和最后一轮均门控，按[candidate,previous]和原公式融合各轮块输出与本轮块输入，final norm一次。

原发布Samsone完整strict构造冻结参考→循环版安装各自当前训练decoder→strict恢复完整训练state。检查route/schema2或单遍schema1/step12336/cursor[2,0]/FP32/合并数据格式/完整geometry/500训练长度和循环合同，校验保存合同自身checksum及初始化checkpoint SHA；不把当前训练源码SHA作为加载门槛。核对完整tensor inventory/shape/dtype/finite、加载逐值相同、冻结encoder/SEP/embedding与原初始化相同、三embedding/head别名和Parameter绑定，保留训练projector/decoder/norm/gate。模型恢复不创建/恢复optimizer/scheduler/RNG，不读取训练全库；只记录训练代码、合同与dataset seal溯源。

循环评测为60/54独立逻辑KV槽，物理层参数共享，原layer_idx/Parameter/mask/RoPE保持。每forward检查完整层顺序、三个gate精确位置、一norm及等长缓存。首题真实native prefix/prefill+两步增量与各自未改训练RecurrentDecoder无cache完整重算对照，logits atol/rtol1e-4和argmax相同才继续；探针EOS后强制续写不改正式EOS停止。单遍保留原生30层KV。三模型首题观察/无观察公开调用token/text/prefix对照保持。

固定原samsone_eval FP32协议、数据与官方scorer：参数/前向FP32，batch1/eval/noAMP/TF32off/seed1234；SoundFile各声道16k→mono/首30秒或补480000→Whisper50audio＋两SEP；原题面选项规范化后精确answer cue，无题面EOT、固定256/PAD17。原公开Samsone→AudioLM→HF generate greedy/单beam/cache/max100/首EOS0、原decode/strip、生成原文交原官方evaluation.py，不抽取字母或额外清洗CoT。新训练有CoT也保持100-token上限。MMAU原parquet物理1000序/官方ID/WAV优先bytes回退，MMAR原1000序/空槽，空答保留全分母；坏题停并续跑不跳过。

提交前及GPU节点只读核对原成功samsone134m_eval_fp32_v1/float32/{mmau,mmar}下run_config/input_catalog/evaluation_report：PASS/1000、原协议/初始化checkpoint/metadata/scorer、逐题ID顺序题面选项prompt和音频bytes，支持reference-root。输入差异或缺失具体报错，不跳过比较或改写旧结果。每模型CPU完整加载一次，再各benchmark校验/独立vc提交；模型或任务失败继续处理其它任务。每项pdgpu-4090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8，不安装环境。新输出根samsone134m_ac_full_avqa_eval_fp32_step12336_v1按model/run/step/benchmark隔离；支持check-args、preflight-only、单模型/单项、路径覆盖和原逐题fsync/进程锁/partial先备份/身份冲突拒绝/补缺续跑，完整1000仅重评分。

完整本地CPU47/47通过、0skip，202秒：新适配18项＋原stage1与原完整eval29项。两个长循环真实FP32小30层Llama、非恒定gate、eager/SDPA/三种prefix长度/六步KV对各自原训练完整重算、60/54KV独立/正确轨迹门控/Parameter值保持；576维/9heads/3KVheads/664128 gate短序列；三个模型真实AdamW更新后使用各自生产checkpoint.payload/save落盘、weights_only/mmap完整strict恢复且无optimizer恢复；错route/伪造route错范围/旧格式/错geometry/checksum/初始化/缺gate/shape/dtype/nan/frozen/alias拒绝。原生三模型EOS和100token、题面无EOT/公开调用对照通过。

六项各完整1000合成流程实际调用原官方scorer，原序/MMAR空槽/250空答仍完整分母、完成后零再生成通过；三个模型分别13+987恢复/partial备份/旧音频差异拒绝，CPU每模型一次/失败隔离/preflight-only无vc及真实Bash入口/help/空格参数引用通过。encoder/features/小tokenizer、生产最终步数和全量cohort/model准入为明确夹具；原stage1另测真实音频前端/官方完整tokenizer，不登记生产checkpoint/CUDA PASS。旧S2历史训练route随先前任务改名/数据切换，本次不维护旧S2测试，只复用其独立fixture helper。

验收报告audit_reports/samsone_ac_full_avqa_eval_validation.json。parent_sources.json记录101份当前母本/训练源码摘要并核对保持；新README与sync_files.txt给完整六项/每模型两项/单项/预览/CPU预检/参考目录/输出续跑命令。沙箱拒读已有SoundFile后获准沙箱外离线CPU验收，无依赖安装或联网。RM仅前插，下方原全部字节完整保留并核验。

本地Windows改核心代码经GitHub中转；未自动commit/push、访问远程生产权重或音频、提交GPU。用户同步后在远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行bash code/RSmol/run_samsone_ac_full_avqa_eval_4090.sh all。生产checkpoint/CUDA/4090和真实分数由远程作业确认。

## 2026-12-01：原L11～22两循环直接改为三循环，接入完整AudioMCQ＋过滤AVQA

按用户批准计划直接修改原实现并重命名，原code/RSmol/samsone_s2_l11_22x2_concat_gate/、run_samsone_s2_l11_22x2_concat_gate_3090.sh及四份训练测试/worker/validator迁移为l11_22x3；没有额外保留第二份同范围训练实现。原x2验收报告保留为历史。新正式入口code/RSmol/run_samsone_s2_l11_22x3_concat_gate_3090.sh。仍在本地Windows修改核心代码，通过GitHub中转；权重、音频和训练输出在远程Linux。其它训练路线生产代码、合并数据准备和共享adapter均未修改；只随重命名更新L11～25跨路线测试的导入及单遍/L11～25同步清单的路径与依赖引用。旧评测器不在本次维护范围。

模型执行L1..10→[共享L11..22十二层完整块+共享gate]×3→L23..30，零基循环10..21，30个物理层/54次block/3次gate，gate精确在第22/34/46次block后，final norm一次。十二层各执行三次、其余18层一次。每轮拼接[candidate,previous]，融合本轮完整块候选输出与本轮块输入；三轮共用Linear(1152,576)，W0/b-2/初值0.119202922，含第一轮和最后一轮。完整BPTT/no detach，原causal/padding/RoPE、Parameter对象及embedding/head绑定保持；不添加norm、轮次偏置或音频重注入。

默认/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1，接入此前完整验收的samsone_ac_avqa_training_data.py及合并数据verify。CPU构建索引、GPU准入和最终数据核验均切换新合同；逐行读train.jsonl/audio_path_map.jsonl，仅用sealed resolved_path，完整seal/文件摘要/provenance/duplicates/map/TSV/stat核验，不重新合并/筛选/去重。保留S1弱音频/直接回答/完整CoT及全部过滤S2原input/answer；不猜原S1路径、不使用旧chunk、不要求历史准备输入目录继续存在。

保持Samsone原生[SEP][audio50][SEP][问题及选项+精确 answer: ][完整答案][EOS]，原native预处理与34111映射、动态右padding、原生shifted CE及只有完整answer/EOS监督不变。索引逐条对照text_audit长度和prompt/answer token ID摘要；总长500含52audio/SEP，超长/漂移拒绝、不截断。按来源/stage/view做保留RNG的真实音频探针。准备/准入仍stat-only、NOT_CHECKED，无全库音频内容读取或解码；训练按需SoundFile各声道16k→mono/首30s或补480000→Whisper。坏音频带sample_key/行/路径全rank失败，不跳过或替换。

仍从原models/Samsone/samsone_134m_model_bf16.ckpt完整strict加载、逐值转FP32后安装gate，冻结Whisper/pooler并eval、SEP、文本embedding及绑定head；训练projector/全部30层decoder/final norm/gate。L11～22十二层max4e-5/min2e-6，gate8e-5/4e-6，projector/其余18层/final norm2e-5/1e-6；共享参数只进入AdamW一次。原betas(.9,.999)/eps1e-8/WD.01含bias、ceil5%warmup/cosine、seed1234、projector dropout.5及FP32/noAMP/TF32/裁剪/KV/重计算保持。8×3090/micro4/GA4/GBS128、pdgpu-3090/64CPU/256G/1node、原镜像和mellow_c8204d8保持。循环三次不改变2epochs和optimizer推进频率。

使用用户回传789456行时每epoch6168步、两轮12336、warmup617、尾80，保存3084/6168/9252/12336，最终model--step-12336.ckpt；实际N仍从seal动态算。保持确定性整库shuffle/尾批无补齐无丢弃/实际GA与活跃rank归约，以及shared-first后台去重原字节staging、唯一音频+32GiB/cgroup容量门槛、全量复制完成后optimizer边界同步切本地、owner清理与跨挂载bytes/mtime核验。

新route/output/index根samsone134m_ac_full_avqa_l11_22x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1，默认formal_<timestamp>/formal；日志log/samsone_s2_l11_22x3_concat_gate_ac_full_avqa，tmpfs前缀samsone_s2_ft_ac_full_avqa_l11_22x3_concat_gate_。首次从原Samsone初始化不传resume，旧两循环/旧S2 checkpoint及旧索引拒绝。仍使用schema2完整模型/具名optimizer/moments/scheduler/cursor/各rank RNG/代码与数据身份恢复，新源码身份包括共享adapter和合并数据校验依赖。

最终完整CPU75/75、0skip：本路线29、单遍16、原stage1 21、新混合数据8、L11～25跨路线checkpoint隔离回归1。真实FP32小30层Llama/native AudioLM/projector/34111完整词表/loss，eager/SDPA独立三轮递推、54次block/精确三gate位置/原Parameter与原值保持、576维短decoder/gate、36个循环层输出+3gate共39处有限非零中间梯度、全部30层/projector/final norm/gate梯度、冻结及native prefix/因果/padding隔离通过。三组全部实际生产LR位置和十二层具名高LR清单通过。真实两进程CPU Gloo生产trainer跑含S1/S2/CoT的9条两轮、8+1尾批及空rank、step1中断恢复，最终模型和AdamW状态与连续训练逐值相同；单遍回归也执行真实双进程恢复。

新索引与既有L11～25合并索引逐条完全相同，stat-only/映射/完整CoT token和labels、损坏映射/分词漂移/超长/旧数据旧索引拒绝通过。新checkpoint实际AdamW更新和落盘weights_only重载成功校验后，旧两循环/旧数据合同恢复拒绝，并拒绝只更换route的旧合同；其它范围路线真实AdamW checkpoint互相恢复及伪造route/contract后具名optimizer分组拒绝仍通过。初轮75项一处错误文案断言route|contract与实际identity mismatch不符，修正测试并加入有效当前checkpoint正向恢复后完整复验75项通过；生产代码未为测试变更。历史失败保留。

8份旧实现核心文件重命名后LF摘要保持，optimizer构造/采样/execute仅校验器import适配外AST保持，参数分组/冻结指纹/梯度审计/SharedChannelGate和install函数AST保持，原recipe除route/数据格式/三轮次数及schedule外全部字段相同。13份生产文件撤销层范围与命名差异后与已验证的L11～25合并路线完全相同；其它42份生产文件摘要保持，原L11～14历史母本22份摘要保持。基线和变更检查在audit_reports/samsone_s2_l11_22x3_training_changes.json，完整结果在audit_reports/samsone_s2_l11_22x3_concat_gate_validation.json。小encoder/features、vc/conda及历史checkpoint合同为明确夹具，不冒充远程资产结果。

当前实现和测试17份Python3.10、两个Bash入口及README三块Bash命令通过。sync_files.txt为176项现有文件；git_add_paths.txt同时列出22个已删除旧路径，共198项，真实git add --dry-run预演可正确暂存新增/修改/重命名删除。沙箱拒读已有torchaudio及Git index.lock后获准沙箱外离线验收与dry-run；没有安装依赖、联网或实际暂存/commit/push。RM仅前插，以下原全部797490字节完整保留并核验SHA。

本地用户执行git add --pathspec-from-file=code/RSmol/samsone_s2_l11_22x3_concat_gate/git_add_paths.txt、检查git diff --cached --stat后自行commit/push。远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行git pull --ff-only，再bash code/RSmol/run_samsone_s2_l11_22x3_concat_gate_3090.sh；内部完整CPU预检成功后单次vc提交8×3090，无独立smoke作业。原check-args/preflight-only/路径覆盖/完整恢复选项保持。未访问远程生产权重数据或提交GPU；本地CPU通过不代表生产checkpoint/CUDA/NCCL/3090显存吞吐或收敛PASS。

## 2026-12-01：两条Samsone正式训练接入完整AudioMCQ＋过滤AVQA，均2 epochs

用户回传MERGED_MANIFEST_PASS：output=/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/ac_full_avqa_merged_v1，rows789456、duplicates203892、audio_decode=NOT_CHECKED、training_adapter=REQUIRED。本次直接修改现有run_samsone_s2_l11_25x3_concat_gate_3090.sh及run_samsone_s2_full_finetune_3090.sh。用户写的code/RSLAM/code/RSmol后者路径在本地不存在，已对应到现有code/RSmol入口；远程仓库仍为/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM。本地Windows仅改核心代码，通过GitHub中转；生产数据/权重/输出留在远程。

新增共享code/RSmol/samsone_ac_avqa_training_data.py，复用现有合并数据完整seal/文件摘要/metadata/provenance/duplicates/map/TSV/stat校验器。CPU索引和GPU准入/最终核验均切换新校验器，不以旧S2-only校验器冒充接入。读取train.jsonl/audio_path_map.jsonl并逐行核对，只使用封存resolved_path；不重建manifest、不二次筛选去重、不读旧chunk或猜测原始S1路径，不要求历史源metadata目录继续存在。合并数据准备/格式/政策/产物及其它训练版本、评测、分析和Mizar代码均未修改。

保留原完整input/answer，包括S1直接回答、弱音频视图和完整CoT，原生lowercase/ASCII等处理、精确answer cue、34111映射和完整answer+EOS监督保持。原生分词逐条比较text_audit的长度及prompt/answer token ID摘要；总长500上限不变，漂移或超长拒绝、不截断。索引记录来源stage/view，按source/stage/view选实际音频探针。没有新增全库音频解码或内容hash；运行时仍按需SoundFile→各声道16k→mono/首30s或补480000→Whisper，坏音频全rank带身份失败、不跳过或替换。

两路线仍从原models/Samsone/samsone_134m_model_bf16.ckpt完整strict加载并逐值转FP32，冻结Whisper/pooler且eval、SEP、文本embedding及绑定head，训练projector/全部30层LM/final norm；循环版另训练共享gate。循环保持L1..10→[共享L11..25十五层+共享gate]×3→L26..30，30物理层/60block，gate位于第25/40/55次block后，W0/b-2/初值0.119202922，三轮含第一及最后均融合candidate与该轮输入。完整BPTT/no detach及原mask/RoPE/final norm保持。单遍统一max2e-5/min1e-6；循环loop4e-5/2e-6、gate8e-5/4e-6、other2e-5/1e-6。AdamW betas(.9,.999)/eps1e-8/WD.01含bias、ceil5%warmup后cosine、seed1234、projector dropout.5、FP32/noAMP/TF32/裁剪/KV/重计算全部保持。

两路线2epochs，8×3090/micro4/GA4/GBS128、pdgpu-3090/64CPU/256G/1node、原镜像与mellow_c8204d8保持。789456行对应每epoch6168步、总12336、warmup617、每轮尾80，保存3084/6168/9252/12336，最终model--step-12336.ckpt，两轮1578912行暴露。仍从实际seal动态算N，不把回传行数写成额外门槛。采样/尾批/梯度归约及原字节shared-first后台staging、唯一音频+32GiB/cgroup容量检查、全量完成后optimizer边界同步切换、owner清理均继承。

新route/output/index根分别为samsone134m_ac_full_avqa_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1和samsone134m_ac_full_avqa_l11_25x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1，日志目录加_ac_full_avqa，tmpfs以samsone_s2_ft_ac_full_avqa_起始。每次默认独立formal_<timestamp>/formal，首次不传resume，从原Samsone初始化；旧S2数据/索引/checkpoint拒绝，不接旧训练状态。保留现有完整模型/optimizer/scheduler/RNG/身份恢复和原checkpoint schema，源码身份新增共享adapter与合并校验依赖。

完整CPU最终74/74通过、0skip：循环29+单遍16+原stage1 21+新适配8。真实封存混合夹具覆盖原音频映射、S1/S2/CoT完整token及labels、坏map/分词漂移/超长/旧格式旧索引旧数据checkpoint拒绝，实际新N全LR位置及checkpoint预算。真实FP32小30层Llama/native AudioLM/projector/全34111词表/loss/梯度、独立eager/SDPA三轮递推、60block/25、40、55处gate、48处循环与gate中间梯度、三组具名LR、冻结保持及prefix/因果隔离通过。两路线分别两个真实CPU Gloo进程运行生产trainer两轮9条含CoT样本、8+1尾批空rank、step1中断恢复，最终模型和AdamW状态与连续训练逐值相同。

首次73项中两处断言仍预期旧输出名与旧214warmup/4264步，修正为新namespace及实际几何后新增配方保持测试，完整复验74项通过；历史失败保留。audit_reports/samsone_s2_l11_25x3_concat_gate_validation.json记录同次全部74项及两源码身份；单遍报告45项为同次实际单遍16+stage1 21+适配8的子集，不声称单独再运行。audio encoder/features及Bash vc/conda为明确小模型测试夹具，stage1另测真实前端；现有Torch/torchaudio ABI测试适配仅在测试进程。沙箱拒读已有SoundFile后获准沙箱外离线验收，未安装依赖或联网。

15份模型/循环/checkpoint/staging/native核心文件逐字节摘要保持；optimizer构造、采样、生产execute函数AST除数据校验器import外与修改前相同，全部原配方字段除数据格式/route身份外逐字段相同。变更基线和检查记录见audit_reports/samsone_ac_full_avqa_training_changes.json。原L11～14直接母本22项摘要仍通过；不修改旧评测器。两README更新，两个sync_files.txt为相同172项合并交付清单，含共享adapter、合并校验依赖、两路线及实际测试依赖和报告。

本地用户执行git add --pathspec-from-file=code/RSmol/samsone_s2_l11_25x3_concat_gate/sync_files.txt、检查暂存后自行commit/push。远程仓库根git pull --ff-only，再分别bash code/RSmol/run_samsone_s2_l11_25x3_concat_gate_3090.sh及bash code/RSmol/run_samsone_s2_full_finetune_3090.sh。各入口CPU预检通过后单次vc提交8×3090，不额外提交smoke。支持原check-args/preflight-only及路径参数。未自动commit/push、访问远程生产资产或提交GPU；CPU通过不代表生产checkpoint/CUDA/NCCL/3090显存吞吐或收敛已验证。RM仅前插，以下原全部字节完整保留并核验SHA。

## 2026-11-30：CPU-only准备全部历史AudioMCQ＋过滤后Stage 2的新manifest

用户批准完整S1 AudioMCQ与当前过滤S2合并计划，要求只交付CPU manifest代码和执行命令。新增独立code/RSmol/samsone_ac_avqa_data_prepare/及prepare_samsone_ac_avqa_data.sh，现有Samsone/Mizar训练、评测、分析、S2准备实现及原数据不改。本地Windows核心代码经GitHub中转，生产metadata/音频/tokenizer仍在远程Linux；没有访问生产文件或提交GPU。

默认读取data/Mizar/s1_stage1_hybrid_filtered.json，按原七来源历史计数核对1,477,492行，提取全部720,524条source=audiomcq，排除756,968条ReasonAQA。strong/weak、直接答案/CoT及其他已有视图原input/answer和完整原对象保留，不补原未过滤S1。S1音频只按原始audio_path精确复用outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_20261024_170403/resolved_paths.tsv的唯一成功记录；缺失/失败/冲突不猜路径。S2只读verify原data/Mizar/s2_samsone_paths_filtered_v2的seal/全部产物，复用audio_path_map.json中的原录音，AVQA旧chunk只溯源。当前272824行及246315 AudioMCQ/26509 AVQA是历史回传事实，程序以实际S2 seal为准。

先保留全部S2及原序，再追加S1 novel views；只有dataset/原sample ID/实际规范化原录音路径/视图/原序choices/按Samsone精确规范化的完整input和answer全部相同才合并S1重复，保留双方完整候选及指向溯源。S2原行不删，不按音频或题目模糊去重，不合并不同prompt或直接答案/CoT。新sample_key为s2:<旧key>或s1:audiomcq:<原行号>，原source/id/对象及digest/行号保留。同dataset/ID/原序选项/规范化问题出现不同gold或路径阻断发布，不以S1覆盖S2。候选初始如993348则仅作追加前分母，最终行数依严格去重，不预定747033。

逐唯一原音频仅stat普通非空文件、记录bytes/mtime_ns/device/inode，发布前同进程完整重查，跨挂载verify只比较bytes/mtime_ns。不打开音频内容、解码、做特征或复制音频，decode_status=NOT_CHECKED，不宣称实际可解码/GPU训练通过。SQLite临时磁盘索引处理百万级重复与逐行核验，metadata流式写出，原S2 verifier的内存行为继承；成功不把SQLite工作库发布。

全量正常metadata/映射候选以既有tokenizers backend做原生Samsone文本检查，不导入Torch/Transformers/音频库或加载模型权重。核对官方49152词表/特殊ID摘要、原prune34111/EOS0/空system；精确lowercase→四空白压缩→非ASCII移除→重复-/#合并，题面追加 answer: 、完整答案单独编码并追加EOS，计52audio/SEP。默认总长500，嵌入EOS、空规范化文本、词表错误、超长均报告，不截断或静默删行。verify-only/check-args只用标准库，不导入tokenizers。--max-sequence-tokens只改变新数据检查合同，不修改旧500-token训练器。

默认新目录data/Mizar/ac_full_avqa_merged_v1。产物manifest.json、train.jsonl、audio_path_map.jsonl、resolved_paths.tsv、provenance.jsonl、duplicates.jsonl、audio_audit.jsonl、issues.jsonl、token_length_report.json、dataset_report.json；保留原始候选对象，报告候选/保留/重复/阻断、来源/视图、唯一音频及字节数/长度直方图。候选=保留+重复+阻断，成功issues必须为空。任意缺映射/冲突/坏metadata/超长/配额错误/输入变化都拒绝正式publish，保留相邻*.building-*/全部可得诊断及failure.json；失败报告I/O不覆盖原异常。锁和CloudStor兼容no-replace原子发布继承；同输入/代码/长度合同只读复用，未知非空输出拒绝，不自动续写半成品。

新格式samsone_full_ac_filtered_s2_union_v1独立于旧S2 schema，提供verify.verify_dataset和iter_training_records作为后续适配边界。原S2-only训练器不能仅更换--data-dir直接使用；本交付不接训练或改模型，之后指定训练版本需接新接口，并根据实际新行数重算步数/warmup/保存点。数据文件的stat/token通过不是实际音频解码或生产训练PASS。

最终24/24本地CPU验收通过无skip。合成真实封存S2＋S1 strong/weak/direct/CoT、全原始metadata保留、同音频不同题/同题direct-CoT保留、严格重复溯源/实际样本唯一ID、缺映射/矛盾TSV/gold冲突/第二原录音/超长/嵌入EOS/空文本/坏choices/计数不符阻断、全音频Path.open禁止下完整prepare/verify、非空坏音频明确NOT_CHECKED、跨mount inode变接受而bytes/mtime变拒绝、源变/只读复用/未知目录/锁、tamper及重封错map拒绝、原S2各产物重新核验、诊断I/O保留原异常均通过。真实CLI verify/check-args无ML或tokenizers导入，真实Bash对conda/python为明确接口夹具；独立子进程用真实HF QATextDataset和完整官方tokenizer验证三种文本逐token摘要一致，该测试子进程才导入Torch/Transformers，不构造模型。测试主进程无Torch/Transformers/NumPy/音频库。

首轮沙箱因Windows临时目录权限未执行合并用例，沙箱外首轮夹具history.tsv同名复制报错后修正；随后21/21通过、加入HF原生对照22/22通过、补强来源S2产物和失败诊断后最终24/24。audit_reports/samsone_ac_avqa_data_prepare_validation.json保留实际完整结果和前次范围，development_validation_notes记录早期环境/夹具问题，不登记生产PASS。8份Python3.10语法、1入口与README四块Bash语法、39项Git同步清单存在/未忽略/空白通过；final_delivery_checks单列文档/清单静态复核，tested_source_identity仍匹配。RM仅前插，旧全部字节及历史段落完整保留并核验SHA。

本地用户按README执行git add --pathspec-from-file=code/RSmol/samsone_ac_avqa_data_prepare/sync_files.txt，检查cached stat后自行commit/push。远程仓库根/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM中git pull --ff-only，再bash code/RSmol/prepare_samsone_ac_avqa_data.sh；可先--check-args，成功后同命令加--verify-only。使用已有mellow_c8204d8与tokenizers，不安装依赖，不调用vc或申请GPU。成功事件MERGED_MANIFEST_PASS及MERGED_MANIFEST_VERIFIED；超长或其它阻断返回2，先检查building下token_length_report.json、issues.jsonl及dataset_report.json，再决定修复映射/标签或长序列合同，不能冒充完整数据成功。未自动commit/push或执行远程命令。以下原RM全部字节保留。

## 2026-11-30：隔离交付Samsone S2 L11～25十五层三循环与每轮共享门控

按用户批准计划，直接从既有L11～14三循环母本复制隔离code/RSmol/samsone_s2_l11_25x3_concat_gate/及run_samsone_s2_l11_25x3_concat_gate_3090.sh，新增独立测试、CPU worker、validator和报告。不是从L11～22两循环训练代码派生。parent_sources.json保存22份直接母本文件的LF归一化SHA并逐项核验未变；现有所有训练、评测、分析、S2准备与Mizar代码未改。仍在本地Windows只改核心代码，经GitHub中转，生产权重/音频/输出留在远程Linux。

执行L1..10→[共享L11..25十五层完整块+共享门控]×3→L26..30，零基循环10..24，30个物理层/60次block/3次gate。每轮在L11前保存previous，完整执行L25后将[candidate,previous]拼接，经同一个Linear(1152,576)逐token逐通道sigmoid门控融合；第25/40/55次block后融合，第一轮和第三轮均执行。W=0/b=-2、初值0.119202922、新增664128参数，三轮共享全部15层及gate Parameter；完整BPTT不detach、无新增norm/轮次偏置/音频重注入、native causal/padding/RoPE和最后一次final norm保持。完整strict加载原发布Samsone全部权重逐值FP32后才安装结构，不重置原权重或embedding/head绑定。

冻结Whisper/pooler且始终eval、独立SEP、文本embedding及绑定head；训练projector、全部30层decoder/final norm与gate。高LR组为L11～25十五层max4e-5/min2e-6，gate8e-5/4e-6，projector/其余15层/final norm2e-5/1e-6。其余配方逐字段同原母本：AdamW betas(.9,.999)/eps1e-8/WD.01含bias、三组同步ceil5% warmup/cosine、FP32参数前向梯度moments、无AMP/TF32/GradScaler/裁剪/KV/重计算、projector dropout.5、2epochs/seed1234、8×3090/micro4/GA4/GBS128、pdgpu-3090/64CPU/256G/1node、原镜像与mellow_c8204d8及全部原生音频/序列/完整answer+EOS loss。循环加深不额外推进optimizer或scheduler。

默认原models/Samsone/samsone_134m_model_bf16.ckpt及data/Mizar/s2_samsone_paths_filtered_v2，stat-only/seal/metadata核验、不重建manifest或全库解码；跨挂载bytes/mtime核验、同节点复制防替换、后台shared-first原字节staging和退出owner清理、早期failure报告均继承。独立output/index/log/tmpfs/route命名为l11_25x3_concat_gate，输出outputs/RSmol/samsone134m_s2_l11_25x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal。实际N依seal动态计算，272824行时2132步/epoch、4264总步、214warmup、尾56，保存1066/2132/3198/4264。首次不使用旧训练状态，本路线完整中断恢复仍沿原outer root。

最终66/66完整CPU验收通过、0skip（本路线29+原单遍16+stage1原21）。真实width16/完整34111词表/native AudioLM/projector/loss、独立eager/SDPA十五层三轮递推、实际60次轨迹/各循环层三次/其它层一次/25、40、55处门控、576维短decoder/gate、45个循环层输出+3个gate输出共48处有限非零任务梯度、全部30层/projector/final norm/gate梯度与冻结保持、native padding/答案prefix/未来因果隔离、三组全程LR/实际15层高LR具名清单通过。两个真实CPU Gloo进程执行完整生产trainer两轮/尾批空rank/step1中断恢复，最终模型和AdamW状态与连续训练逐值相同。

同L11～14三循环及L11～22两循环初始全部tensor逐值相同，各路线真实AdamW任务更新并生成完整checkpoint；六种跨路线恢复及六种伪造route/contract恢复均拒绝，后者由具名optimizer清单阻断。13份生产文件撤销范围/命名差异后同直接母本完全一致，两个native JSON原样相同，22份母本摘要保持。交叉恢复测试只调用已有12层版本夹具和模块，不改其实现。小模型音频encoder/features及vc/conda为明确夹具，stage1另测真实Whisper前端；Torch2.15CPU/Transformers4.54.1及既有torchaudio ABI适配仅测试进程，无安装/联网或生产环境修改。

报告audit_reports/samsone_s2_l11_25x3_concat_gate_validation.json的latest保留66项完整结果和代码身份；final_delivery_checks单列随后README/同步清单更新的静态复核，不声称再次重跑完整测试。15份Python3.10语法、两个Bash入口及README四块Bash命令通过；sync_files.txt包含本报告、实际共享依赖及交叉恢复测试所用L11～22版本文件共156项，存在/Git未忽略/空白检查通过。沙箱外离线验证仅使用已有SoundFile/Bash及本地依赖，无安装。RM仅前插，本次前全部字节及历史段落完整保留并核验SHA。

本地由用户执行git add --pathspec-from-file=code/RSmol/samsone_s2_l11_25x3_concat_gate/sync_files.txt，检查git diff --cached --stat后自行commit/push。远程从/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行git pull --ff-only，再bash code/RSmol/run_samsone_s2_l11_25x3_concat_gate_3090.sh。命令内部完整CPU预检成功后单次vc提交8×3090，无独立smoke作业；首次不传resume，自动独立新时间戳输出。可先--check-args或--preflight-only；恢复只使用本新路线的完整checkpoint与原outer root。

未自动commit/push、读取远程生产权重/音频/输出或提交GPU。CPU通过不表示生产checkpoint/CUDA/NCCL/3090显存吞吐及收敛PASS；60次block会增加计算和激活内存，仍按用户要求保留原batch/精度/资源，不自动降配。本次仅交付正式训练及完整恢复，不修改评测器。以下旧RM全部字节保留。

## 2026-11-30：交付Samsone末输入位置角距离／双向Kneedle，ReasonAQA完整5000与MMAU1000／8×5090

按用户确认计划新增隔离code/RSmol/samsone_angular/与run_samsone_angular_reasonaqa5000_8gpu_5090.sh、run_samsone_angular_mmau1000_8gpu_5090.sh，既有四类分析、S2训练/评测与原Mizar保持。默认原始完整samsone_134m_model_bf16.ckpt，不接S2循环权重；完整strict原生构造/BF16参数前向/noAMP/TF32off/eval/seed1234，SoundFile各声道16k后mono/开头30秒或补零480000、Whisper50audio/两学习SEP/动态文本/原规范化及精确 answer: 后缀，无题末EOT/PAD17/prompt256。

读取此前samsone_tracing_{reasonaqa,mmau}_native_bf16_8gpu3090_v1的完整native manifest，逐记录原样复制并重核完整tokenizer/每题prompt与候选ID/音频摘要；ReasonAQA全部5000，不用筛选500；MMAU完整1000/原331感知230语义439推理。无clean正确/静音错误筛选，无静音前向或自由生成；保留原字母/yesno完整34111词表FP32 logsoftmax与FP64 exp决策做次要答对/答错分组。原source/音频/结果只读，新manifest与输出隔离。

30个实际block输入hook+末block输出hook，采集最后有效输入token的31原始BF16边界h0..h30，h30在最终norm前；逐rank核对只读capture不改完整logits、cache prefill/no-cache精确相等、重复抓取、h0=embedding、h30=final norm实际输入，hooks异常也清理。每题一次clean前向，少量rank首题对照另计；保存BF16逐题张量并精确转FP32合并，非全token/非池化/非生成token。

CPU FP64逐题arccos(clip cosine[-1,1])/pi后等题权平均，零范数/非有限拒绝、不加epsilon；完整31×31与n1..15、L2norm/相对增量辅助，所有跨度来自同一前向。固定kneed v0.8.5公开BSD源码及许可证/原始适配SHA，仅把SciPy导入替换为受限NumPy order1/clip极值和原节点线性插值；其余拟合/变换/阈值/online源码逐字节保留，不安装kneed/SciPy。主Kneedle S1/convex/decreasing/degree2/polynomial/online，记录全部knees/拟合/差分/阈值/R²/形状警示；先正向A1..A30，再反向A30..A(e+1)用距末端坐标，显式映射encoder/core/decoder。None/端点/重叠/空core不强迫，几何有效与形状支持分列，不当融合结束或最佳循环结论。

默认2000次按整题曲线bootstrap，n1..15点态CI并每次双向重定位；保留失败/None频率和有效条件分位数。预定S.5/1/2、无多项式、去L1、正向L1..15/20/25敏感性；总体与三来源/三题组及答对/答错次要组分别统计。输出CSV/NPZ/逐题journal、boundaries.json与bootstrap边界、8类PNG+SVG；缺绘图库明确PASS_NUMERIC_PLOTS_UNAVAILABLE，数值保留。数值成功允许无可信拐点。

两项各pdgpu-5090/8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8，8rank分题/绑定先于Torch/5090名与八独立UUID核验。默认输出samsone_angular_reasonaqa5000_native_bf16_8gpu5090_v1及samsone_angular_mmau1000_native_bf16_8gpu5090_v1，统计analysis_b2000_seed1234，队列日志code/RSmol/log/samsone_angular，模型逐题torchrun.log。支持check-args无资产/无提交、preflight-only、prepare、CPU analyze及plot。按题状态先atomic持久化再sealed日志；partial尾先备份、坏完整行/错身份/重复/错分片/缓存和进度冲突拒绝；相同命令补剩余，raw_complete完整后跳过模型提取。CPU分析只需合并输出，不读权重或音频；新bootstrap参数使用独立统计目录。

最终15/15本地CPU验收无skip：真实BF16小30层Llama eager/SDPA原生prefix/逐层输入输出/final norm/Parameter与值保持/异常hooks清理、真实完整官方tokenizer与合成5000/1000完整清单、角度定义与等题权/零范数/整题bootstrap、上游源码逆向重建/NumPy兼容层/双向层号/失败频率、真实Bash两入口和prepare/analyze/plot帮助、提交预检失败不vc、torchrun失败及错身份不覆盖、坏行/partial/坏cache/进度。八个全新CPU进程执行生产worker真实Gloo/1000提取/完整续跑零新前向/CPU合并分析通过；另13题中断只补7题。CUDA与模型数据为明确夹具，不登记生产PASS。

另明确合成24题跑默认2000bootstrap，8类实际PNG+SVG及联系图检查通过；audit_reports/samsone_angular_plot_validation.json记录。首轮13项中静态函数测试夹具绑定错误修复后13/13，再新增恢复/失败检查及最终实现15/15通过，audit_reports保留历史。3个Bash入口、README5段Bash、20份Python3.10语法、132项同步清单存在/未忽略、49份母本摘要保持检查完成。沙箱阻止读取已有依赖/联网/Bash signal pipe后获准沙箱外离线验收与固定源码下载，无安装依赖；原分析/训练未改。

本地Windows经GitHub中转；未自动commit/push、读取远程生产权重音频或提交GPU。交付README/同步清单与两个提交命令，生产5090/CUDA和真实曲线待用户同步后作业验证。以下原RM全部字节保留。

## 2026-11-30：交付Samsone S2 L9～12／L16～19指定step4264的MMAU／MMAR四项评测

用户要求先调研清楚后直接实现，已核对当前两训练路线并新增独立code/RSmol/samsone_s2_ranges_eval/及run_samsone_s2_ranges_eval_4090.sh。复制隔离自已有晚层评测器，注册l9_12x3与l16_19x3，分别精确绑定samsone134m_s2_l9_12x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_161621627269866和samsone134m_s2_l16_19x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_161646501062335，各取formal/checkpoints/model--step-4264.ckpt，各跑MMAU1000/MMAR1000，共四项，不扫描latest。既有两训练路线、两循环/前批评测器、原Samsone/分析/S2准备/Mizar文件保持；parent_sources登记35份母本/训练/测试源码并确认未变。新运行时只导入当前L9～12/L16～19训练结构，不依赖已移走的L18～21/L23～26训练包。

L1..8→[共享L9..12+共享gate]×3→L13..30，或L1..15→[共享L16..19+共享gate]×3→L20..30，均30物理/38block/3gate，第一轮和最后一轮都门控。四层每层三次、其他层一次；按训练[candidate,previous]及g*candidate+(1-g)*previous融合，保留同一个已训练664128参数gate。对应gate位置分别为第12/16/20或19/23/27次block后，final norm仅一次。评测缓存按注册core/schedule选择38逻辑KV槽，同层三轮权重共享、缓存独立，不改物理layer_idx/Parameter/训练decoder；逐forward核验38层、3gate及实际位置、一norm、38槽等长。首题同真实prefix/prefill+两步缓存与该路线原训练decoder完整无cache重算对照，logits rtol/atol1e-4、argmax精确一致；另保留观察/无观察公开生成token/text/prefix对照，正式EOS停止不变。

原发布Samsone完整strict构造初始化参考→对应训练recurrent.install→strict覆盖完整训练checkpoint。schema2/route/step4264/cursor[2,0]/FP32和对应四层范围/三轮/38schedule/共享gate合同共同检查；两个模型state名称形状相同，错范围或伪造route但范围不匹配拒绝。完整tensor keys/shape/dtype/finite及恢复后逐值相同，冻结encoder/SEP/embedding与初始化相同，embedding/head三别名和Parameter绑定保持；保留训练后的projector/全部LM/norm/gate，不重置gate或post_init。只恢复模型，不创建恢复optimizer/scheduler/RNG，不读S2全库或设训练源码SHA门槛，训练code/contract摘要只记录。

继续使用原samsone_eval FP32协议及数据/音频/评分/journal：FP32参数前向、batch1/eval/noAMP/TF32off/seed1234，SoundFile各声道16k后mono/首30秒或补零480000/原Whisper50audio和两SEP，原完整问题选项规范化后精确追加 answer: ，不添加题面EOT或prompt256/PAD17。原公开Samsone→AudioLM→HF generate greedy/单beam/cache/max100/首EOS0、原decode/strip及生成原文官方evaluation.py保持，不改用BF16/字母likelihood。MMAU原parquet物理1000序/官方ID/WAV优先bytes回退，MMAR原metadata1000序/空槽与编号保持，GT仅元数据、空答计原1000分母，任何异常停并续跑，不跳题补抽。

提交前和GPU节点只读核对原成功Samsone FP32评测的run_config/input_catalog/evaluation_report：PASS/1000、同协议/原初始化checkpoint/metadata/scorer、逐题ID顺序题面选项及实际音频bytes摘要。默认samsone134m_eval_fp32_v1/float32/{mmau,mmar}，支持--reference-root；挂载audio_path别名可不同但内容一致，差异具体列文件/字段/题号，旧结果不改写，不要求新projector输出与原模型相同。

新入口all只提交本次四项，可all --model l9_12x3或l16_19x3各两项，mmau/mmar加单模型各一项；--check-args无资产/Torch导入、--preflight-only实际CPU检查不提交。每模型一次CPU完整严格加载预检，再逐任务数据/旧结果对齐与vc提交，模型或任务失败继续其它项。每项pdgpu-4090/1GPU/8CPU/32G/1node、原镜像与mellow_c8204d8，无自动装依赖。新输出根samsone134m_s2_ranges_eval_fp32_step4264_v1按model/注册run/step-4264/benchmark隔离，log/samsone_s2_ranges_eval独立。保留raw/progress/predictions/scorer/report、fsync、进程锁、partial先备份及完整坏行/进度/身份冲突拒绝；相同命令补缺失题、1000完成仅重评分，不混写旧结果。

最终56/56完整CPU回归通过无skip：本次两范围14项加原stage1 21/原full eval8/前批S2 eval13共42项。新两路线真实FP32 width16/30层Llama/projector/非恒定已训练gate，eager/SDPA三种prefix长度各六步cache与各自原训练完整重算、38槽/正确gate位置/物理执行计数/Parameter对象与值保持、576维9heads/3KVheads/664128 gate短序列、真实checkpoint序列化和strict完整恢复通过。错route/伪造route但错范围/坏步数/缺gate/dtype/nan/frozen/alias拒绝，原生公开EOS与100上限、无题面EOT、观察对照通过。
四项完整1000合成cohort实际调用原官方scorer，原序/MMAR空槽/250空答仍全1000分母、完成后重跑零生成，两模型分别13+987恢复/partial备份/旧音频差异拒绝，CPU每模型一次/独立失败/一vc失败继续和真实Bash入口/参数引用/help通过。小encoder/features/模型tokenizer及全量cohort/model准入为明确夹具，原stage1另测真实音频/Whisper/全词表；不登记生产checkpoint/CUDA PASS。Torch2.15CPU/Transformers4.54.1，既有torchaudio未用native扩展适配仅测试进程；沙箱拒读已有SoundFile后获准沙箱外离线验证，无安装联网。本轮直接完整验收一次56项，未重复单独适配套件。

11份Python3.10语法、2新Bash入口/README4块Bash命令、141项同步清单存在/Git未忽略/空白检查完成。报告audit_reports/samsone_s2_ranges_eval_validation.json保留实际结果，文档同步复核单列final_delivery_checks。README给全四项/每模型两项/单项/预览/CPU预检/参考路径和输出续跑命令。RM仅前插，旧全部字节保留并核验。未修改原训练或先前评测包。

本地Windows改核心代码经GitHub中转，生产资产在远程Linux；未自动commit/push、读取远程生产checkpoint/音频或提交GPU。用户同步后在远程仓库根执行bash code/RSmol/run_samsone_s2_ranges_eval_4090.sh all；真实checkpoint/CUDA/4090和benchmark分数仍由远程作业内确认，本地CPU夹具通过不等于生产PASS。以下旧RM完整保留。

## 2026-11-30：交付Samsone S2 L11～22两循环step4264的MMAU／MMAR评测

按用户批准计划新增独立code/RSmol/samsone_s2_l11_22x2_eval/和run_samsone_s2_l11_22x2_eval_4090.sh，从现有晚层评测代码复制隔离，只依赖当前samsone_s2_l11_22x2_concat_gate训练结构，不导入已移走的L18～21/L23～26包，不维护或修改旧晚层评测。固定checkpoint为outputs/RSmol/samsone134m_s2_l11_22x2_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_145348165513732/formal/checkpoints/model--step-4264.ckpt。默认模型l11_22x2，all只提交MMAU1000和MMAR1000两项，不扫描latest。此前训练/评测/分析/S2准备/Mizar实现保持；parent_sources登记31份母本/训练/原评测源码并核验未变。

完整strict原发布Samsone初始化参考→安装本路线训练decoder→strict覆盖全部训练state，保留训练后的projector/30层decoder/final norm/shared gate，不重置gate或post_init。核对schema2/route/step4264/cursor[2,0]/FP32、L11～22十二层两循环/42次schedule/两次共享gate及第一轮门控；完整tensor keys/shape/dtype/finite/恢复后逐值一致、冻结encoder/SEP/embedding与初始化相同、三embedding/head别名和Parameter绑定保持。只恢复模型，不创建恢复optimizer/scheduler/RNG，不读S2全库，不要求训练源码SHA一致，训练摘要仅溯源。

执行L1..10→[共享L11..22十二层完整块+共享gate]×2→L23..30，30物理层、42次block、两次gate，十二层各两次/其它各一次。按本轮块输入previous与candidate的[candidate,previous]及原门控公式融合，门控在第22和34次block后，final norm一次。评测专用forward mixin和42逻辑KV槽作用于当前实例，保留原物理layer_idx、Parameter对象、mask/RoPE；同层两轮权重共享、KV独立。每生成forward核对42层/两gate位置/一norm/42槽等长。第一题真实prefix/prefill+两步增量同本路线原训练RecurrentDecoder完整无cache重算对照，logits rtol/atol1e-4、argmax精确相同；另有观察/无观察公开生成逐token/prefix对照，不改变正式EOS停止。

沿用原成功samsone_eval FP32协议与数据/音频/官方评分/journal：FP32参数前向/batch1/eval/noAMP/TF32off/seed1234，SoundFile各声道16k后mono/首30秒或补零480000/原Whisper50audio/两SEP，原题面选项规范化后精确追加 answer: ，无题面EOT或prompt256/PAD17。原公开Samsone→AudioLM→HF generate greedy/单beam/cache/max100/首EOS0、原decode/strip和生成原文交官方evaluation.py，不使用内部分析BF16/字母likelihood。MMAU原物理parquet1000序/官方ID/WAV优先bytes回退，MMAR metadata原1000序/空槽保持，空答计全分母，异常停并续跑不跳题。

提交前及GPU节点只读核对原Samsone成功FP32结果run_config/input_catalog/evaluation_report的PASS/1000、同协议/初始化checkpoint/metadata/scorer、逐题ID顺序题面选项实际音频bytes；支持--reference-root，挂载路径别名可不同但内容相同。默认samsone134m_eval_fp32_v1/float32/{mmau,mmar}。缺失差异具体报文件/字段/题号并停止，不改写旧结果；新训练projector输出可变。comparison.py/preflight.py与母本逐字相同。

入口all做一次CPU严格模型预检，再分别数据/旧结果对齐后vc提交两项，一项失败继续另一项。每项pdgpu-4090/1GPU/8CPU/32G/1node、原镜像及mellow_c8204d8；不自动装环境。支持mmau/mmar单项、--check-args无资产/Torch读取、--preflight-only不提交及明确路径覆盖。输出新根samsone134m_s2_l11_22x2_eval_fp32_step4264_v1，按l11_22x2/注册run/step-4264/benchmark隔离，log/samsone_s2_l11_22x2_eval独立；raw/progress/predictions/scorer/report与身份、进程锁、fsync、partial备份及完整坏行/身份/进度冲突拒绝保持。相同命令补缺失题，全部生成完成只重评分，不改原入口。

最终56/56完整CPU回归通过无skip，新增两循环14项也单独14/14通过：原stage1 21+原完整eval8+原S2 eval13与新14。新真实FP32小30层Llama/projector/非恒定已训练gate的eager/SDPA三种prefix长度各六步42KV与原训练完整重算对照、每十二层两次/其他一次、gate22/34、原Parameter对象数值保持、576维9heads/3KVheads/664128 gate短序列、真实checkpoint序列化和完整strict恢复通过。错路线/步数/38次结构/三循环/第三gate/缺gate/dtype/nan/frozen/alias拒绝，原生EOS和100token上限、无题面EOT/公开调用对照通过。
两项完整1000合成流程实际调用原官方scorer，MMAU原物理序/MMAR空槽、250空答仍全1000分母、完整再跑零生成、13+987恢复/partial备份/原音频差异拒绝、CPU一次预检/失败零提交/一vc失败继续及真实Bash预览/help通过。小encoder/features/模型tokenizer及全量cohort/model准入为明确夹具；原stage1另覆盖真实音频/Whisper/全词表。旧晚层依赖已按另一用户任务改名，本次不执行其旧范围回归；新实现无该依赖。Torch2.15CPU/Transformers4.54.1和已有torchaudio未用native扩展适配仅测试进程，沙箱拒读已有SoundFile后获准沙箱外离线验收，无安装联网。

11份Python3.10语法、2新Bash入口/README3块Bash命令、128项同步清单存在/Git未忽略/空白检查及31份原源码未变核验通过。报告audit_reports/samsone_s2_l11_22x2_eval_validation.json保留两轮结果，文档同步检查单列final_delivery_checks。README给同步、两项/单项/预览/CPU预检/参考目录/输出续跑命令；RM仅前插，旧全部字节保留并核验。

本地Windows改核心代码经GitHub中转，权重数据结果在远程Linux；未自动commit/push、读取生产checkpoint/音频或提交GPU。用户同步后在远程仓库根执行bash code/RSmol/run_samsone_s2_l11_22x2_eval_4090.sh all；生产checkpoint/CUDA/4090与真实分数仍须远程作业确认，CPU夹具通过不登记生产PASS。以下原RM完整保留。

## 2026-11-30：原地改名L18～21→L9～12、L23～26→L16～19，四层三循环训练

用户最新明确不再复制隔离，而是在现有run_samsone_s2_l18_21x3_concat_gate_3090.sh和run_samsone_s2_l23_26x3_concat_gate_3090.sh对应实现上修改范围并改名，随后补充只处理新训练版本、不维护旧评测器。本条覆盖此前新增副本计划。已依次原地移动并修改为code/RSmol/samsone_s2_l9_12x3_concat_gate/、samsone_s2_l16_19x3_concat_gate/，入口分别run_samsone_s2_l9_12x3_concat_gate_3090.sh、run_samsone_s2_l16_19x3_concat_gate_3090.sh；对应tests、CPU worker、validator同步改名。旧两套训练包/入口整体移走，无旧范围兼容训练包。新命名保持同其它训练版本隔离；L11～14三循环、L11～22两循环、原单遍、S2准备及Mizar代码未改。

L9～12执行L1..8→[共享L9..12+共享门控]×3→L13..30，零基8..11；L16～19执行L1..15→[共享L16..19+共享门控]×3→L20..30，零基15..18。各30物理层/38次block/3次gate，第一轮和最后一轮均融合，保存该轮完整四层块输入previous，与本轮candidate按[candidate,previous]计算token/channel门控；W=0/b=-2、初值0.119202922、同一个Linear(1152,576)三轮共享、新增664128参数。原Parameter对象/权重/embedding-head绑定、native mask/RoPE、完整BPTT不detach、final norm一次保持。

高LR组严格跟随各自四个新循环层max4e-5/min2e-6，gate8e-5/4e-6，其余可训练参数2e-5/1e-6；实际optimizer具名清单核对，新L9～12与原L11～14有重叠时仅按新范围归组。冻结Whisper/pooler且始终eval、SEP、文本embedding及绑定head，训练projector/全部30层decoder/final norm/gate。其它训练配方逐字段同母本：原完整strict发布Samsone134M初始化后逐值FP32并安装结构、2epochs/seed1234、8×3090/micro4/GA4/GBS128、pdgpu-3090/64CPU/256G/1node、原镜像/mellow_c8204d8、AdamW(.9,.999)/eps1e-8/WD.01含bias、ceil5%同步warmup/cosine、无AMP/TF32/GradScaler/裁剪/KV/重计算及原生序列/音频/loss。

原models/Samsone/samsone_134m_model_bf16.ckpt和已发布data/Mizar/s2_samsone_paths_filtered_v2保持，权重/数据/输出仍在远程Linux，经GitHub中转本地Windows核心代码。只读seal/metadata/stat核验，不重建manifest或全库解码；原跨挂载bytes/mtime、同节点复制防替换、后台shared-first原字节staging及退出owner清理继承。新output分别samsone134m_s2_l9_12x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1和l16_19对应目录，index/log/tmpfs/route身份也同步改名；不会默认沿用旧训练输出或旧checkpoint状态。实际N依seal动态计算，272824行时仍2132步/epoch、4264总步、214warmup、尾56及1066/2132/3198/4264保存点。

两版各64/64完整CPU验收通过、0skip（各自27+原单遍16+stage1 21）。真实width16/30物理层/native AudioLM/projector/完整34111词表/loss、eager/SDPA独立递推、576维短decoder/gate、正确38次轨迹与三轮门控、15个循环/gate输出有限非零梯度、全部30层/projector/final norm/gate任务梯度、冻结保持、padding/答案prefix/未来因果隔离、三组全程LR/实际optimizer入组通过。各自真实两CPU Gloo进程执行完整生产trainer两轮/尾批空rank/step1中断恢复，最终模型与AdamW状态同连续训练逐值相同。音频encoder/features及vc/conda为明确夹具，stage1另测真实Whisper前端；Torch2.15CPU/Transformers4.54.1及既有torchaudio ABI适配仅测试进程，无安装/联网。

最终仅训练范围交叉验收tests/validate_samsone_s2_retargeted_ranges.py为3/3通过：L11～14母本与两个新范围初始tensor逐值相同，实际四层高LR具名清单分别正确；各自真实AdamW任务更新并形成完整checkpoint后，六种跨路线恢复和六种伪造route/contract恢复均拒绝，后者由具名optimizer清单阻断。13份生产文件逐一撤销范围/命名差异后同原母本一致；每版parent_sources保留原22份母本摘要并验证未改，新增in_place_range_change记录旧来源/新范围。code/RSmol/samsone_s2_range_change.json记录两组对应关系、原来源摘要和47个移走旧路径；旧范围audit报告保留历史，不冒充新范围结果。新两版及交叉报告分别audit_reports/samsone_s2_l9_12x3_concat_gate_validation.json、samsone_s2_l16_19x3_concat_gate_validation.json、samsone_s2_retargeted_ranges_validation.json。

按用户补充，最初为旧评测考虑的元数据/说明/兼容文件改动已全部撤回，评测实现文件保持原样，本轮不维护旧评测引用或交付评测兼容。初步交叉检查曾运行4项，收窄到训练范围后最终重跑3项；报告保留前次历史，latest仅代表最终训练3项。不将旧评测依赖仍可用作为本轮交付结论。

两版各15份、合计32份Python3.10语法通过，4份Bash脚本与README合计8块Bash命令通过；各路线当前存在同步清单133项，合并samsone_s2_ranges_sync_files.txt为162项。samsone_s2_ranges_git_paths.txt为209项=162项现存路径+47项已登记tracked删除，逐项核对同git ls-files --deleted集合精确相等、Git未忽略/空白通过；该Git清单配合git add -A才能同步旧路径移除和改名。报告latest保留实际完整测试，final_delivery_checks另列文档/清单静态复核，代码身份始终同验收版本。RM仅前插，旧全部字节及历史段落保留并核验SHA。

本地用户执行git add -A --pathspec-from-file=code/RSmol/samsone_s2_ranges_git_paths.txt，检查git diff --cached --stat后自行commit/push。远程从/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行git pull --ff-only，再分别bash code/RSmol/run_samsone_s2_l9_12x3_concat_gate_3090.sh和bash code/RSmol/run_samsone_s2_l16_19x3_concat_gate_3090.sh；每条内部完整CPU预检后单次vc提交8×3090。首次不用resume，默认各自新时间戳输出；可先--check-args或--preflight-only。恢复仅接受同新路线、同原outer root的完整checkpoint。

未自动commit/push、访问远程生产权重/音频/训练输出或提交GPU。CPU结果不等于生产checkpoint/CUDA/NCCL/3090显存吞吐或训练收敛PASS。本轮仅交付两个新范围正式训练及完整恢复。以下原RM全部字节保留。

## 2026-11-30：隔离交付Samsone S2 L18～21／L23～26最终step4264的MMAU/MMAR四项评测

按用户批准计划从已交付samsone_s2_eval复制隔离code/RSmol/samsone_s2_late_eval/与run_samsone_s2_late_eval_4090.sh，只注册l18_21x3、l23_26x3。分别精确绑定samsone134m_s2_l18_21x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_131111322100526和samsone134m_s2_l23_26x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_20261130_110904301092954，各取formal/checkpoints/model--step-4264.ckpt，各MMAU1000/MMAR1000共四项。不扫描latest、不重提前一批full/L11～14。此前评测器、两训练路线、其它训练/分析/S2准备/原Samsone及Mizar文件保持；parent_sources登记35份母本/训练源码并逐项确认未变。

复用原samsone_eval数据/音频/官方评分/逐题journal以及原FP32协议：batch1/eval/noAMP/TF32off/seed1234、SoundFile逐声道16k后mono/首30秒或补零480000/原Whisper/50audio及两学习SEP，原问题选项原生规范化后精确追加 answer: ，无题面EOT/prompt256/PAD17。保持原公开Samsone→AudioLM→HF generate greedy/单beam/KV cache/max100/首EOS0、原decode/strip和原文官方评分，不改用BF16或字母likelihood。MMAU原parquet物理1000序/ID关联/WAV优先bytes回退，MMAR原metadata1000序/空槽保持，空答计入原1000分母、异常停并续跑。

分别从原发布Samsone完整构造初始化参考，导入该路线自己的训练recurrent.install再strict覆盖完整训练状态。schema2/route/step4264/cursor[2,0]/FP32与对应循环范围、38次schedule/共享门控合同同时核对；两模型state名称形状相同，不能只凭strict keys判断路线。逐tensor检查完整names/shape/FP32/finite、加载后等值、冻结encoder/SEP/embedding及tied别名；保留已训练projector/全部LM/norm/gate，不重置gate或post_init。只恢复模型，不创建恢复optimizer/scheduler/RNG，不读S2全库，不设训练源码SHA门槛，训练摘要仅溯源。

缓存实现为评测专用forward mixin，按注册路线与其原训练decoder组合，仅改变当前实例类，不修改原训练类/Parameter/物理layer_idx。L1..17→[L18..21+gate]×3→L22..30，或L1..22→[L23..26+gate]×3→L27..30；都30物理/38block/3gate，第一轮也门控。权重共享而38逻辑执行位置KV独立，保留原mask/RoPE/共享concat公式/final norm一次。每生成forward核对对应38层轨迹、3gate及其位置（21/25/29或26/30/34次block后）、38槽等长。首题真实prefix/prefill+两步缓存同该路线原训练decoder完整无cache重算对照，logits rtol/atol1e-4、argmax精确一致；另有观察/无观察公开生成逐token/prefix对照，不改变正式EOS停止。

提交前与GPU节点继续只读核对原成功Samsone FP32结果run_config/input_catalog/evaluation_report：PASS/1000、原协议/初始化checkpoint/metadata/scorer及逐题ID顺序题面选项实际音频bytes摘要。默认samsone134m_eval_fp32_v1/float32/{mmau,mmar}，支持--reference-root；挂载audio_path别名可不同但内容和模型输入相同，差异给具体字段题号并停，不改写旧结果。comparison.py/preflight.py逐字同母本。

新入口all默认仅本次新增四项；all --model l18_21x3或l23_26x3各两项，mmau/mmar加模型为单项，支持--check-args/--preflight-only和明确路径覆盖。每模型一次CPU严格加载预检，再分别数据/旧结果对齐与vc提交，单失败继续其它项。各任务pdgpu-4090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8；不自动安装。输出新根samsone134m_s2_late_eval_fp32_step4264_v1，按model/注册run/step-4264/benchmark四目录隔离，log/samsone_s2_late_eval独立；保留raw/progress/predictions/scorer/report/身份和进程锁，partial先备份，坏完整行/进度/输出身份冲突拒绝。原run_samsone_s2_eval_4090.sh all仍只提交原四项。

最终56/56完整CPU回归通过无skip，新增晚层14项亦单独14/14通过：此前stage1/完整eval/前一批S2的42项原样复验；新增两路线真实FP32小30层Llama/projector/非恒定训练gate，eager/SDPA三种prefix长度各六步缓存vs原训练完整重算、物理调用计数/gate位置/38KV/Parameter对象数值保持、576维9heads/3KVheads/664128 gate短序列通过。真实checkpoint序列化/两路线strict加载/错route及伪造route但错范围/缺gate/dtype/nan/frozen/alias拒绝，原生公开生成EOS与100上限通过。
四项全1000合成流程实际调用原官方scorer、原序空槽/250空答全分母、完整重跑零生成，两模型分别13+987恢复/partial备份及旧音频差异拒绝，CPU每模型一次预检/失败独立/单vc失败继续、真实Bash预览/参数引用/help均通过。小模型encoder/features/tokenizer及全量cohort/model准入为明确夹具，原stage1另覆盖真实Whisper前端/完整词表；不登记生产权重/CUDA PASS。Torch2.15CPU/Transformers4.54.1，既有torchaudio未用native扩展适配仅测试进程，沙箱拒读已有SoundFile后获准沙箱外离线验收，无安装/联网。

11份Python3.10语法、两个新Bash入口/README四块Bash、114项同步清单存在/Git未忽略/空白检查完成。报告audit_reports/samsone_s2_late_eval_validation.json保留14与56两轮实际结果，final_delivery_checks单列文档静态复核。README给一次四项/按模型两项/四条单项/预览/CPU预检/参考根/续跑输出命令；RM仅前插，原全部字节保留并核验SHA。

本地Windows改代码经GitHub中转；未自动commit/push、读取远程生产checkpoint/音频或提交GPU。用户同步后在远程仓库根执行bash code/RSmol/run_samsone_s2_late_eval_4090.sh all；生产checkpoint/CUDA/4090与真实分数由远程作业内确认，CPU夹具通过不等于生产PASS。以下旧RM完整保留。

## 2026-11-30：隔离交付Samsone S2 L11～22十二层两循环与每轮共享门控

用户在批准L11～22方案时将循环次数从三次改为两次，本条为最终实现。直接从既有L11～14三循环母本复制隔离code/RSmol/samsone_s2_l11_22x2_concat_gate/及run_samsone_s2_l11_22x2_concat_gate_3090.sh，新增独立测试/CPU worker/验收报告，不创建L11～22三循环版本。parent_sources.json保存22份直接母本文件LF归一化SHA，交付前逐项核对未变；现有三种四层循环、原单遍训练、Samsone推理/分析/评测（含step4264评测器）、S2准备和Mizar代码均保持。仍按本地Windows修改核心代码、GitHub中转、远程Linux存放权重/数据/输出工作流。

执行L1..10→[共享L11..22十二层完整块+门控]×2→L23..30，零基范围10..21，30物理层/42次block/2次gate。每轮在L11前保留previous，完整L22后按[candidate,previous]经同一个Linear(1152,576)逐token逐通道sigmoid门控融合，第一轮也执行；W=0/b=-2、初值0.119202922、新增664128参数。共享原十二层模块/Parameter、原mask/RoPE、完整BPTT不detach、final norm最后一次保持；不是每层一次门控。完整strict加载原发布Samsone134M全部权重逐值FP32后才安装结构，不从已训练step4264初始化，不覆盖原权重/绑定。

冻结Whisper/pooler且始终eval、SEP、文本embedding及绑定head；训练projector、全部30层decoder/final norm与共享gate。高LR组扩为L11～22十二层max4e-5/min2e-6，gate8e-5/4e-6，projector/其余18层/final norm2e-5/1e-6。其它保持母本AdamW betas(.9,.999)/eps1e-8/WD.01含gate bias、三组同步ceil5% warmup/cosine、FP32参数/前向/梯度/moments、无AMP/TF32/GradScaler/裁剪/KV/重计算、projector dropout.5、2epochs/seed1234、8×3090/micro4/GA4/GBS128、pdgpu-3090/64CPU/256G/1node、原镜像/mellow_c8204d8与全部native音频/序列/answer+EOS loss。

默认原models/Samsone/samsone_134m_model_bf16.ckpt及已发布data/Mizar/s2_samsone_paths_filtered_v2，stat-only/seal/metadata核验、不重建manifest或全库解码；跨挂载bytes/mtime及同节点复制防替换、后台原字节shared-first staging、owner/token退出清理及early failure报告保留。output/index/log/tmpfs/route独立，输出outputs/RSmol/samsone134m_s2_l11_22x2_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal。N仍依seal动态计算，272824行时2132步/epoch、4264总步、214warmup、尾56、保存1066/2132/3198/4264。

66/66完整CPU验收通过无skip：本路线29项+原单遍16项+stage1原21项。真实小30层native AudioLM/projector/完整34111词表/loss、独立eager/SDPA十二层×两轮递推、实际42次轨迹和各循环层两次/其它层一次、两次共享gate、576维短decoder/gate、实际12层高LR具名清单、24个循环block输出+2个gate输出共26处有限非零任务梯度、全30层/projector/final norm梯度、冻结保持和native padding/答案prefix/未来因果隔离全部通过。原生实际两CPU Gloo进程运行完整生产trainer两轮/尾批空rank/step1中断恢复，最终模型和AdamW状态与连续训练逐值相同。

母本和新版本初始全部tensor逐值相同；双方真实AdamW任务更新并保存完整checkpoint后，两个方向跨路线恢复均拒绝，伪造route/contract后由具名optimizer清单再次拒绝。13份生产文件撤销循环范围、次数及命名差异后同母本完全相同，两个native JSON原样相同；训练配方除route及循环范围/次数/轨迹/门控调用数外逐字段相同。小模型音频encoder/features和vc/conda为明确夹具，stage1另覆盖真实Whisper前端；Torch2.15CPU/Transformers4.54.1及既有torchaudio ABI适配仅测试进程，无安装/联网或生产环境修改。

报告audit_reports/samsone_s2_l11_22x2_concat_gate_validation.json保留完整66项结果及代码身份；final_delivery_checks单列文档/清单更新后静态核验，不声称再次重跑完整测试。15份Python3.10语法、两个Bash入口和README四块Bash命令通过；本路线sync_files.txt包含报告与实际共享依赖共133项，存在/Git未忽略/空白检查通过。沙箱外离线验证获准读取既有SoundFile及使用Git Bash信号管道；无新依赖。RM仅前插，本次前全部字节及历史段落完整保留并核验SHA。

本地用户执行git add --pathspec-from-file=code/RSmol/samsone_s2_l11_22x2_concat_gate/sync_files.txt，查看git diff --cached --stat后自行commit/push。远程从/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行git pull --ff-only，再bash code/RSmol/run_samsone_s2_l11_22x2_concat_gate_3090.sh；可先--check-args或--preflight-only。正式命令内部完整CPU预检成功后单次vc提交8×3090，首次不加resume，自动独立新时间戳输出；中断只用本路线原outer root及本路线完整checkpoint恢复。

未自动commit/push、读取远程生产checkpoint/音频或提交GPU，不登记生产权重/CUDA/NCCL/3090显存吞吐及训练收敛PASS。已交付step4264评测器绑定单遍和L11～14三循环，不能直接评测本42次执行模型；后续需按新路线安装结构再strict加载。本次仅交付正式训练及完整恢复。以下旧RM全部字节保留。

## 2026-11-30：交付两个指定Samsone S2 step4264的MMAU/MMAR四项可比评测

按用户批准计划新增隔离code/RSmol/samsone_s2_eval/与run_samsone_s2_eval_4090.sh。精确绑定full单遍formal_20261130_094043356544866及L11～14三循环concat_gate formal_20261130_105534326247596，各取formal/checkpoints/model--step-4264.ckpt，分别MMAU1000/MMAR1000共四项。不扫描latest，不包含另外两个晚层模型。既有Samsone第一阶段/完整评测/分析、两训练路线和Mizar代码保持；本地Windows修改，经GitHub同步，生产资产留远程Linux。

沿用原samsone_eval数据/音频/官方评分/逐题journal，FP32/eval/noAMP/TF32off/seed1234/batch1、SoundFile逐声道16k后mono/首30秒或补零480000/原Whisper/50audio和两学习SEP、原生完整题面规范化后精确追加 answer: ，不加题面EOT、不固定prompt256/PAD17。原HF generate greedy/单beam/cache/max100/首EOS0、原decode skip_special_tokens/strip及原文交官方evaluation.py保持，不使用分析的字母likelihood或BF16。MMAU物理parquet顺序/原ID WAV优先bytes回退；MMAR metadata原序/空槽保持；全1000分母、空回答不丢，异常停并续跑。

模型只恢复完整state_dict，不调用训练checkpoint.validate，不创建恢复optimizer/scheduler/RNG，不读S2全库、不设训练源码SHA准入。先原发布Samsone完整strict构造作冻结参考，循环先安装对应训练结构，再逐tensor核对训练checkpoint完整names/shape/FP32/finite/绑定别名/frozen原值并strict覆盖，恢复后逐值相同；step4264/cursor[2,0]/schema1或2/route及架构核对。保留全部训练过的projector、30层LM、norm、gate，不重新初始化gate/post_init。训练code/contract摘要仅记录。

循环新增仅评测实例的CachedRecurrentDecoder，复用训练RecurrentDecoder全部Parameter和已训练门控，不改训练文件/全局类。每次attention的CacheSlot view映射物理层到38个逻辑执行位置，三轮共享四层权重但分别KV，不改物理layer_idx。38次block、3次共享concat gate（含第一轮）、原mask/RoPE、最后norm一次，每forward核对38槽等长。单遍generate直接委托原stage1 runtime；循环保持原Samsone公开音频/序列/HF生成，仅适配缓存和38步观察。每循环任务第一题同prefix/prefill+两步续写与原训练decoder无cache完整重算对照，logits rtol/atol1e-4、argmax精确一致；首题另有观察/无观察公开生成对照，正式EOS停机不变。

提交前及GPU节点只读核对原成功FP32评测的run_config/input_catalog/evaluation_report：PASS/1000、同原协议、原初始化checkpoint、metadata/scorer与逐题ID/原序/选项/题面/实际音频bytes摘要。默认outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}，可--reference-root定位旧实际结果；缺失或不一致给具体字段/题号并停止，不静默跳过，不改写旧产物。允许audio_path跨挂载别名但内容相同；不要求新训练模型projector输出等于原模型。

统一入口all默认四项，可all --model full或l11_14x3各两项，也可mmau/mmar加单模型。每模型CPU完整加载预检一次，分别数据/旧结果对齐后单项vc submit；模型/任务失败继续其它项。资源沿原pdgpu-4090/1GPU/8CPU/32G/1node、原镜像与mellow_c8204d8，不自动装环境。--check-args无资产读取/模型导入，--preflight-only不提交。输出新根samsone134m_s2_eval_fp32_step4264_v1，按model/注册run/step-4264/benchmark隔离；原journal的fsync/partial备份/完整坏行与身份进度冲突拒绝/进程锁保持。原数据/评分路径和参考根支持明确覆盖。

最终42/42 CPU回归通过无skip：原stage1 21+原full eval8+新增13。新真实width16/30层Llama/projector、非恒定训练gate的eager/SDPA三种prefix长度各六步缓存与训练完整重算对照、所有38槽长度/物理层ID/参数对象与数值保持、真实576维9heads/3KVheads/664128参数门控短序列、真实checkpoint序列化/strict恢复/错route-step-gate-dtype-shape-nan-frozen-alias拒绝、原生公开生成EOS及100上限通过。四项全1000合成cohort实际执行原官方评分子进程，原序/空答分母/1000完成后零再生成、13+987续跑/partial备份、旧结果协议/音频/评分/初始化差异拒绝、每模型一次预检/失败独立及真实Bash入口均通过。
音频encoder/features/模型tokenizer和全量任务model/metadata准入为明确夹具；原stage1另覆盖真实音频/Whisper及完整tokenizer。Torch2.15CPU/Transformers4.54.1，既有torchaudio未用native扩展适配仅测试进程。首轮25项含意外重复收集旧测试，help提前导入Torch/子进程依赖路径及MMAU顺序测试断言问题后修正；随后13/13适配、42/42完整回归通过，全部报告历史保留audit_reports/samsone_s2_eval_validation.json。沙箱拒读已有SoundFile/Bash信号管道后获准沙箱外离线验证，无安装/联网。

README交付全四项/分模型/单项/预览/CPU预检/参考根/输出续跑命令。11份Python3.10语法、2入口和README4块Bash语法、89项同步清单存在/Git未忽略/空白检查通过。RM仅前插，旧字节全部保留并核验。未自动commit/push、读取远程checkpoint/数据或提交GPU；生产权重/CUDA/4090数值与真实分数仍待用户同步提交确认，不以CPU夹具PASS登记生产PASS。以下原RM完整保留。

## 2026-11-30：依次隔离复制Samsone S2 L18～21与L23～26三循环训练

按用户批准计划，先从已交付L11～14母本直接复制隔离L18～21，完整验收后再从同一母本直接复制隔离L23～26；没有从第一个新版本再派生第二个。新增code/RSmol/samsone_s2_l18_21x3_concat_gate/与samsone_s2_l23_26x3_concat_gate/、各自run_samsone_s2_l*_3090.sh及独立测试。每版parent_sources.json保存22份直接母本文件LF归一化SHA并逐项确认未变；原L11～14、原单遍训练、S2准备、Samsone推理评测及Mizar代码保持。仍是本地Windows核心代码修改、GitHub中转、远程Linux权重/数据/输出。

L18～21执行L1..17→[L18..21+门控]×3→L22..30，对应零基17..20；L23～26执行L1..22→[L23..26+门控]×3→L27..30，对应零基22..25。两版均30物理层/38次block，三轮共享四层权重及同一个Linear(1152,576)门控，包括第一轮均融合；[candidate,previous]拼接、W=0/b=-2、初值0.119202922、新增664128参数、完整BPTT不detach和native mask/RoPE保持。13份生产文件逐一撤销范围与命名差异后同母本完全一致，两个native来源/template JSON原样相同。

冻结Whisper/pooler且eval、SEP、文本embedding及绑定head；训练projector、全部30层decoder/final norm及gate。高LR组只对应各自新循环四层max4e-5/min2e-6，gate8e-5/4e-6，其余2e-5/1e-6，原L11～14在两个新版本均回到other组。其余沿用母本FP32无AMP/TF32/GradScaler/裁剪/重计算/KV、AdamW WD.01含bias、betas(.9,.999)/eps1e-8、ceil5%同步warmup/cosine、2epochs/seed1234、8×3090/micro4/GA4/GBS128、pdgpu-3090/64CPU/256G/1node、原镜像/mellow_c8204d8及全部原生音频/序列/loss处理。

默认完整strict加载原models/Samsone/samsone_134m_model_bf16.ckpt再逐值FP32并安装门控；只读复用data/Mizar/s2_samsone_paths_filtered_v2，不重建数据或全库逐音频解码审计。原跨挂载bytes/mtime核验、同节点复制防替换、后台原字节shared-first staging和退出owner清理继承。输出分别为outputs/RSmol/samsone134m_s2_l18_21x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1与l23_26对应目录，log/index/tmpfs/route身份独立；实际N依seal计算，272824行时仍4264总更新/214warmup/尾56/保存1066、2132、3198、4264。

两版各64/64完整CPU验收通过无skip（各自27+原单遍16+stage1 21）。覆盖真实小30层native AudioLM/projector/完整34111词表/loss、eager/SDPA独立递推、576维短decoder/gate、三轮门控与15个循环中间梯度、全部层/projector/gate/final norm任务梯度、冻结保持、真实mask/答案prefix/因果隔离、全部生产LR位置及实际optimizer入组。各自真实两CPU Gloo进程跑完整生产trainer两轮/尾批空rank/step1中断恢复，最终模型及AdamW状态同连续训练逐值相同。小模型音频encoder/features和vc/conda是明确夹具，stage1另测真实Whisper前端；已有torchaudio ABI适配仅测试进程，无安装或生产环境修改。

独立tests/test_samsone_s2_late_ranges.py交叉验证3/3通过：三路线初始全部tensor逐值相同，实际高LR具名参数仅随范围迁移；每路线真实一次AdamW任务更新并保存完整checkpoint，六种跨路线恢复及六种伪造route/contract恢复均拒绝，后者由具名optimizer清单再次阻断。每版完整报告和交叉报告分别位于audit_reports/samsone_s2_l18_21x3_concat_gate_validation.json、samsone_s2_l23_26x3_concat_gate_validation.json、samsone_s2_late_ranges_validation.json。

两版各15份、合计新增32份Python3.10语法通过，4份Bash脚本及两README合计8块Bash命令语法通过；各版同步清单133项，合并code/RSmol/samsone_s2_late_ranges_sync_files.txt共160项，存在/Git未忽略/空白核验通过。报告latest保留实际完整测试结果，final_delivery_checks独立记录随后文档/同步清单的静态复核，不声称重跑完整测试。RM仅前插，本次前所有字节和历史段落完整保留并核验SHA。

本地由用户执行git add --pathspec-from-file=code/RSmol/samsone_s2_late_ranges_sync_files.txt，查看git diff --cached --stat后自行commit/push。远程从/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行git pull --ff-only，再分别执行bash code/RSmol/run_samsone_s2_l18_21x3_concat_gate_3090.sh和bash code/RSmol/run_samsone_s2_l23_26x3_concat_gate_3090.sh。每条内部先完整CPU预检再单次vc提交8×3090；首次不传resume，用各自新时间戳输出。可先分别--check-args或--preflight-only；恢复仅用同路线原outer root与本路线完整checkpoint。

未自动commit/push、读取远程生产资产或提交GPU。本地CPU通过不表示生产checkpoint/CUDA/NCCL/3090显存吞吐或训练收敛PASS；旧单遍评测器仍不能直接加载任一新循环checkpoint，后续评测须按对应范围安装结构再strict加载。本次仅交付两个正式训练及完整恢复实现。

## 2026-11-30：Samsone S2隔离L11～14三循环、三轮共享concat逐通道门控与分组LR

按用户批准计划新增独立code/RSmol/samsone_s2_l11_14x3_concat_gate/及run_samsone_s2_l11_14x3_concat_gate_3090.sh。原samsone_s2_full_finetune、Samsone推理/评测/分析、S2准备和Mizar实现保持；19份母本源码/入口/测试摘要登记parent_sources.json并核验。代码本地Windows修改，经GitHub中转，生产权重/数据/输出在远程Linux。
完整strict加载原Samsone134M全部权重并逐值转FP32后才安装循环decoder，保留原30层模块/Parameter/权重名和embedding-head绑定，不post_init覆盖。执行L1..10→[L11..14+门控]×3→L15..30，30物理/38次block。三轮共享同一Linear(1152,576)，按[candidate,previous]拼接，g=sigmoid(Wcat+b)，h=g*candidate+(1-g)*previous；W=0/b=-2，初值0.119202922，新增664128参数。第一轮也门控、所有序列位置逐token逐通道；完整BPTT不detach，无额外RMSNorm/轮次偏置/音频重注入，native causal/padding/RoPE保持，final norm仅最后一次。
冻结Whisper/pooler始终eval、SEP及共享embedding/head；projector、全部30层decoder/final norm和gate训练，前导/后缀保留任务梯度。三组AdamW LR：L11..14 max4e-5/min2e-6，gate8e-5/4e-6，其余2e-5/1e-6；所有可训练参数含gate bias沿用WD.01、betas(.9,.999)/eps1e-8。各唯一Parameter仅入组一次；同步ceil5% min→max warmup/cosine到末次真实更新min，跨epoch不重启，metrics/checkpoint按三组记录及校验。
其余保持母本FP32参数/前向/梯度/moments、无AMP/TF32/GradScaler/裁剪/重计算/KV、projector dropout.5、2epochs/seed1234、8GPU×micro4×GA4=GBS128、pdgpu-3090/64CPU/256G/1node、原镜像与mellow_c8204d8。原生Samsone AudioLM.forward/动态序列/真实mask/完整answer+EOS/500上限/34111映射及native HF shifted CE保持；SoundFile/逐声道16k/native mono/首30s或右补零保持。
只读复用已发布S2 v2 manifest，不重建或增加逐音频解码审计；跨挂载bytes/mtime核验和同节点复制防替换修复继承。后台原字节复制、shared-first、完整后optimizer边界八rank切本地、stop-reap-owner清理及早期failure建目录保留。新output/index/log/tmpfs身份隔离；原始272824条是用户已回传数据事实，对应2132步/epoch、4264总步、214warmup、尾56、保存1066/2132/3198/4264，实际仍由seal动态计算。
本路线schema2完整checkpoint含gate两项、三组具名optimizer/moments与scheduler、八rank RNG和epoch/update游标/代码数据资产环境身份。拒绝旧单遍/Mizar/错组/缺gate/冻结漂移/坏moments等完整恢复；本新路线中断后沿原outer root恢复。旧单遍Samsone loader不能直接评测新38层模型，需后续按本路线安装结构后strict加载，不允许丢弃gate。本轮只交付训练及完整恢复，不改既有评测器。
最终62/62 CPU回归通过无skip：新路线25+原单遍16+原stage1 21。真实width16/完整34111词表/native AudioLM/projector/loss、eager/SDPA独立递推、576维decoder/gate短序列夹具、15个循环/门控中间输出有限非零梯度、全30层/projector/gate/final norm梯度、冻结保持、首/第二答案prefix及未来因果隔离、全部生产LR位置/4264预算和保存点通过。真实两CPU Gloo进程跑完整trainer两轮/尾批空rank/step1中断恢复，最终模型及AdamW状态与连续训练逐值相同，三组metrics正确。音频encoder/features和Bash vc/conda为明确夹具；stage1另测真实Whisper前端。Torch2.15CPU/Transformers4.54.1及既有torchaudio未用native扩展适配仅测试进程，不改生产环境。
首轮61/61通过；补强后62/62通过，历史记录保留audit_reports/samsone_s2_l11_14x3_concat_gate_validation.json。沙箱拒读已有SoundFile及Git Bash signal pipe后获准沙箱外离线验证，未安装依赖。15份Python3.10语法、两Bash入口/README命令及110项Git同步清单核验通过。README给Git同步、CPU预览/预检、正式提交、恢复和输出命令。RM仅前插，旧全部字节保留。
用户经GitHub同步后，从/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行bash code/RSmol/run_samsone_s2_l11_14x3_concat_gate_3090.sh；首次不传resume，默认新时间戳目录，内部CPU预检后单次提交8×3090，无独立smoke。未自动commit/push、访问远程资产或提交GPU；生产权重、CUDA/NCCL、3090显存吞吐和正式训练收敛仍待远程验证，不登记GPU PASS。

## 2026-11-30：修复Samsone S2 GPU准入的跨挂载stat误判及早期failure报告目录缺失

用户回传8卡正式作业在GPU-node admission退出：S2 verify_dataset对/mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/AVQA/VGG10000/--EquRwM9IQ_8.wav报retained audio identity changed，随后写formal/failure_rank0.json时父目录未建又FileNotFoundError。发生于模型加载/optimizer更新之前，没有训练checkpoint。旧错误没有expected/actual，不能凭这段日志确认是device/inode还是大小/mtime差异，更不能当作音频损坏或已完成训练的证据。
已检查用户指定的已跑通run_mizar_s3_full_finetune_3090.sh路线：stage_data.copy_one用bytes/mtime_ns核验原音频；run.sh在torchrun前mkdir formal。借鉴这两点修复Samsone，本次不改Mizar路线，不改冻结策略/FP32/原生序列/学习率/2epochs/数据选择和数量。
新增samsone_s2_data_prepare.audio.AudioAuditor.verify_saved_stat：已封存音频跨节点/作业只比较精确bytes和mtime_ns，仍要求存在/普通非空；原device/inode保留溯源，不再当作跨挂载身份。verify_dataset及训练staging复制前后共用此检查；真正大小/mtime变化会输出changed_fields/expected/actual/checked_fields。准备进程内部check/recheck继续用完整stat；复制过程额外比较当前节点前后完整stat，仍可拒绝中途文件替换。全程不增加音频内容/hash/文件头读取或解码审计，既有v2 manifest/产物/配对/全部seal和metadata SHA检查保持，旧272824条发布集合无需重建或重封。
Samsone run.sh在torchrun前创建formal目录；train.report_failure也自行创建父目录，即使日志写入受权限/IO影响失败也只stderr提示写入错误，再抛原异常。原FileNotFoundError不再覆盖最早准入原因。
最终35/35项纯标准库数据回归通过无skip：已发布manifest/只读复用跨device/inode接受且不改产物、不读源音频，大小或纳秒mtime变化拒绝并列具体差异，同进程完整stat变化仍拒绝，缺失/空/权限等原回归保持。最终37/37项CPU训练回归通过无skip：本路线16+原stage1的21项，真实两Gloo进程每节点注入不同device/inode后执行完整生产GPU-node admission对应核验、两轮训练/尾批空rank、step1中断恢复和最终核验，模型与AdamW状态同连续训练逐值相同；真实raw copy跨node stamp接受、复制中同节点文件替换拒绝，early failure建目录与diagnostic I/O失败保留原异常、真实Bash单次提交/失败清理均通过。
首轮训练验收37项中1个测试夹具错误：新增marker断言把Windows子进程日志当严格UTF8，子进程本身返回0；mock main用patch.dict(os.environ)恢复时丢失Windows空Git配置值，导致后续sync git check报缺GIT_CONFIG_VALUE_0。现只替换Python environ mapping、日志断言容许替换解码；不涉及生产逻辑，完整重跑37项通过，报告保留中间失败。已有Torch/torchaudio本地ABI adapter仍仅测试进程，未安装依赖。数据报告35与训练报告37分别写audit_reports/samsone_s2_{data_prepare,full_finetune}_validation.json并保留原历史范围。
21份相关Python3.10语法、2个训练Bash入口及README命令块、87/21项训练/数据同步清单存在/Git未忽略与空白检查通过。RM本次只前插，旧字节完整保留。远程272824行及4264总更新/214warmup/最终step4264沿用已回传事实，不重复无变化的原S2全量token核对；未读取远程生产资产或提交GPU。
用户同步修复后，在/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM重新执行bash code/RSmol/run_samsone_s2_full_finetune_3090.sh，不传resume，不复用此次失败输出目录；默认生成新时间戳，训练索引按新代码身份自动生成，只做metadata/stat检查，不重新生成数据manifest或全库解码。若新版仍报大小/mtime差异，根据新详细值检查真实文件，不能无条件绕过。未自动commit/push、重提或登记远程训练PASS。以下原RM全部字节保留。

## 2026-11-30：最新训练补充——冻结文本embedding及原生绑定head，仅训练projector/30层LM与final norm

用户在正式代码交付前补充“冻结文本模型embedding，仅训练文本模型的权重和projector的权重”。本条优先于紧邻下方本轮先前“解除embedding冻结”的记录；此前实现未commit/push或提交远程训练。
新TrainingModel保留Samsone原生embedding与lm_head同一Parameter的绑定，冻结共享权重，不拆分或新增head。Whisper/pooler、学习SEP继续冻结；projector与全部30层decoder/final norm继续训练。模型trainability表、AdamW清单、梯度审计、冻结指纹及完整checkpoint验证均同步：embedding/head/embedding_layer所有state_dict别名均纳入冻结检查，不能被weight decay或恢复state改动。
输出与缓存route改为samsone134m_s2_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1，正式入口文件名仍run_samsone_s2_full_finetune_3090.sh。FP32无AMP/TF32/GradScaler、原生动态序列/完整answer+EOS/labels、音频路径、2epochs/maxLR2e-5/minLR1e-6/warmup5%ceil/GBS128等保持。远程已确认272824条仍对应2132步/epoch、4264总步、214warmup、尾批56，保存1066/2132/3198/4264。数据与预算从seal动态计算。
冻结版本最终34/34项CPU回归通过无skip，包含原stage1的21项；新增检查共享embedding/head无梯度、未进入optimizer、训练后逐值不变，以及恢复时任何embedding/head别名改动拒绝。projector与30层均有非零任务梯度。两个真实Gloo进程完整生产训练循环/尾批空rank/step1中断恢复继续通过，最终模型和AdamW moments与连续训练逐值一致。完整本地原S2 289952条仍由实际原生文本类验收，最长219token；不声称已检查远程272824条实际音频或已执行训练。
README/CLI预览/配方身份和验收报告已同步冻结策略，sync_files仍87项。原S2准备、Samsone推理/评测/分析、Mizar路线代码未改。用户经GitHub同步后在远程/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行bash code/RSmol/run_samsone_s2_full_finetune_3090.sh；可先--check-args或--preflight-only。完整CPU预检后才单次vc提交8×3090，GPU作业仍须实际确认CUDA/NCCL/显存与训练完成。未自动commit/push、访问远程或提交GPU。以下旧RM全部字节保留。

## 2026-11-30：交付Samsone S2完整微调，FP32／冻结Whisper与SEP／projector+全30层LM／2epochs

用户批准计划并明确改为FP32，要求遵循Samsone原生训练序列。新增独立code/RSmol/samsone_s2_full_finetune/及run_samsone_s2_full_finetune_3090.sh；复用既有samsone_stage1完整离线构造/严格加载/音频与未修改的native AudioLM.forward，参考Mizar S3入口的提交、原字节后台复制和完整恢复方式。旧Mizar、Samsone推理/评测/分析及S2准备实现均未修改。
完整Samsone134M checkpoint含Whisper/projector/SEP/LM全部严格加载；初始bf16文件逐值转换FP32，参数/前向/梯度/AdamW moments均FP32，无autocast/BF16/FP16/TF32/GradScaler。Whisper/pooler始终eval/冻结且无梯度图；独立576维SEP冻结。完整projector与LM30层、embedding、final norm及tied head训练；显式解除原生配置的embedding冻结，绑定参数只加入optimizer一次。保留projector dropout0.5，不引入LoRA/循环/GradNormTracker/梯度裁剪/KV cache/重计算。
AdamW全可训练参数统一max_lr2e-5/min_lr1e-6、betas(.9,.999)、eps1e-8、wd.01、amsgrad/maximize false，其余原生默认，无bias/norm免衰减分组。8×3090/64CPU/256G/1node、原镜像/mellow_c8204d8，micro4×GA4×8=GBS128，seed1234。每轮完整N条独立确定性全局permutation，保留尾批不补重复/不丢弃；2epochs，T=2ceil(N/128)，warmup=ceil(.05T)，从min线性到max再cosine，最后实际update使用min；scheduler按optimizer update推进、跨epoch不重启。
原生QATextDataset/文本预处理/空system template复制到新包，只有一个namespace import适配，native_sources.json登记来源。原始S2 metadata保留；运行时原生lowercase/空白/ASCII/重复符号处理，input精确追加 answer: ，完整answer+一次EOS分别tokenize后拼接及34111映射。直接native训练forward拼接SEP/audio50/SEP/text动态右padding/真实attention mask；labels仅完整answer和EOS，其他-100，EOS/PAD=0通过位置mask区分。500总长度含52音频/SEP，超长或缺词拒绝，不静默截断。loss为原生HF shifted CE有效答案token均值，继承参考actual microbatch/active-rank均值；空rank零loss上下文不统计训练行。
默认v2数据目录data/Mizar/s2_samsone_paths_filtered_v2，按sample_key读取audio_path_map，AVQA旧chunk仅溯源。CPU预检核验seal/全部产物/stat并生成带seal、mmap/offset的只读token路径index，完整CPU权重加载，不再逐音频解码审计、不自动重建或回退旧数据集。SoundFile解码/逐声道16k重采样/native mono/首30秒或补零480000/Whisper只在训练按需执行；坏音频记录sample_key/行/路径并全rank失败，不跳过或替换。GPU节点再次核验输入/index/配置/环境/初始化身份。
用户本轮回传远程S2_DATASET_PASS，保留272824、排除17128，audio_content_read=false/decode_status=NOT_CHECKED；AVQA26509、AudioCaps49486、Clotho1991、CompA-R48045、LP-MusicCaps-MTT7871、MusicCaps631、SpeechCraft113975、TACOS24316。本次几何核算每epoch2132步、总4264步、warmup214步、每轮尾批56条；保存1066/2132/3198/4264，最终model--step-4264.ckpt。代码仍从实际seal动态计算，不把回传数设为新准入门槛。此为远程数据发布证据，不是训练PASS。
CPU预检后单次vc提交，支持--check-args/--preflight-only及路径覆盖；不联网安装依赖。作业内按唯一真实路径后台复制原字节到本作业/dev/shm，容量覆盖全库+32GiB且共同检查tmpfs/cgroup；复制时共享源可立即训练，全复制完成后optimizer边界全rank统一切换。退出回收producer，所有权匹配才清理。每来源一条实际训练音频探针核对native labels/SEP/EOS、30层轨迹、prefix logits及未来答案因果隔离，保持RNG，不加单独smoke作业。
四个完整原生audio_lm.* checkpoint包含模型、具名optimizer清单/FP32 moments、scheduler/epoch/update游标、各rank Python/NumPy/CPU/CUDA RNG及数据/index/初始化/本路线代码/环境身份；NumPy RNG转安全tensor/基本类型，完整payload可由现有Samsone weights_only加载器读取。冻结漂移、别名冲突、moments/RNG/游标/recipe不符拒绝；GPU恢复再次拒绝排队期间出现的更新checkpoint。备份并截回checkpoint之后metrics，坏完整行拒绝；原root排他锁/fresh空目录，最终重载与两轮覆盖确认后才TRAINING_PASS。SHA仅用于本次训练与续训，不要求Samsone旧训练源码SHA。
最终本地34/34项CPU回归通过无skip：新增13项+原stage1的21项，真实原生30层小Llama/projector/完整词表/FP32 forward-backward/所有30层与embedding梯度/冻结状态/完整checkpoint及原生兼容加载，所有生产尺寸采样边界与LR端点、坏音频身份、stat-only索引、CPU预检、容量/复制失败/所有权、真实Bash单次提交/CPU失败不提交/GPU失败清理。两个真实CPU Gloo进程实际跑生产trainer的9条两轮、8+1尾批和空rank、step1中断再恢复，最终模型与AdamW状态同连续训练逐值一致。训练测试的音频encoder/features为明确小模型夹具，baseline另测实际Whisper前端；Bash vc/conda/python为接口夹具。Windows Gloo直接rank env绕开elastic缺libuv，生产Linux torchrun保持。
全量本地参考原始S2的289952条通过实际原生文本类/词表/EOS/500上限检查，最长完整219tokens，SHA bbe451927543a389c7f4e749cde1f728a139709e499b13debcab3c52ce3fb60e；未读取远程保留集合。13份Python3.10语法、2入口与README五块Bash语法、87项同步清单存在/Git未忽略、空白检查通过。首轮32项通过，补强CPU预检/清理/恢复边界后34项通过；报告audit_reports/samsone_s2_full_finetune_validation.json保留历史。已有Torch2.15CPU/torchaudio2.9CPU的ABI适配仅显式本地测试进程，生产无适配；沙箱外离线测试获准，未安装依赖。
README提供本地Git同步、CPU预览/预检、正式提交/恢复和输出。默认outputs/RSmol/samsone134m_s2_full_projector_lm_fp32_2epochs_gbs128_v1/formal_<timestamp>/formal/；用户同步后从/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM执行bash code/RSmol/run_samsone_s2_full_finetune_3090.sh。未自动commit/push、访问远程资产或提交GPU；生产checkpoint/CUDA/NCCL/3090显存吞吐及训练收敛仍待正式作业验证。以下旧RM全部字节保留。

## 2026-11-30：按用户要求取消Samsone S2逐文件解码，改为stat-only路径过滤

用户明确要求去掉逐音频解码以避免耗时；本条覆盖下方同日旧解码版交付记录。samsone_s2_data_prepare/audio.py已改为纯标准库路径与stat检查：存在、普通文件、非零字节、size/mtime/device/inode；每唯一路径缓存，发布前/核验/复用再检查stat。完全不打开音频内容、不读文件头、不计算音频内容或波形hash、不做解码/格式支持/重采样/mono/crop/pad/NaN/Inf/时长/静音检查；非空损坏音频会保留，可解码性留给后续训练读取。
S2监督、原对象/大小写/答案/选项顺序/行序、sample_key映射、已有S3配对证据核验、历史strong-direct与成功TSV、七来源规则、AVQA原ID/原序选项/gold/大小写敏感录音与起点核对保持。AVQA仍用可靠匹配的单原录音，旧chunk1/2与exact20 hash仅保留溯源。本次只取消音频内容检查；metadata/代码/产物hash和映射冲突/完整覆盖/锁/原子发布仍保留。
新版format=samsone_s2_original_recording_paths_filtered_v2；默认data/Mizar/s2_samsone_paths_filtered_v2。manifest/report/每音频audit/PASS与复用日志明确decode_status=NOT_CHECKED、audio_content_read=false；report及binding明确waveform_processing=NOT_RUN。旧v1产物不覆盖、不冒充新版复用。旧进程若仍在跑，需先停止并同步代码后重启；同步代码不会改变已导入的旧进程。
去除Samsone波形模块和音频第三方依赖，生产准备只需Python3.10+标准库；wrapper继续激活既有mellow_c8204d8并隐藏CUDA。共享旧S3/训练/评测实现未改；只导入旧S3 metadata verifier且check_audio=False，不实例化旧解码器。sync_files调整为21项，README同步新默认路径/检查边界/命令/产物。
本地最终32/32项回归通过无skip：prepare/verify/reuse在禁止打开源音频和禁用Torch/torchaudio/SoundFile/NumPy/TorchCodec/Transformers/Samsone模块下通过；七来源规则、封存S3配对/缺ID恢复/矛盾拒绝、缺失/零字节过滤、非空损坏内容保留、stat变化/权限错误、完整分母/原文、旧v1拒绝且不覆盖、重封report不能伪称已解码、真实CLI/Bash链均覆盖。S3是明确合成的历史metadata证据夹具，不执行旧解码流程；Bash conda/python为接口夹具。
完整本地参考S2仍为289952条、SHA bbe451927543a389c7f4e749cde1f728a139709e499b13debcab3c52ce3fb60e；结构/来源计数及与S3逐条身份/选项/gold/规范化文本核对通过。8份Python3.10语法、入口及README五块Bash语法、21项同步清单存在/Git未忽略和whitespace检查通过。报告audit_reports/samsone_s2_data_prepare_validation.json保留旧解码版结果及范围，当前结果明确stat-only。
首次沙箱执行因临时文件权限失败，沙箱外同一离线测试30项通过，补充隔离/标记回归后最终32项通过；未安装依赖。未读取远程生产音频/权重、未自动commit/push或提交作业。用户按GitHub工作流同步后，在/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM运行bash code/RSmol/prepare_samsone_s2_data.sh，完成后同命令加--verify-only；实际保留N以远程报告为准。以下旧RM全部字节保留。

## 2026-11-30：Samsone S2 CPU音频审计过滤、原录音映射及训练manifest

按用户批准计划新增隔离 code/RSmol/samsone_s2_data_prepare/ 与 prepare_samsone_s2_data.sh；仅CPU数据准备，不加载模型/Whisper/LM、不计算音频特征、不训练或提交GPU。既有Samsone推理/评测/分析与Mizar训练/映射/过滤实现保持。
S2是唯一监督，原对象/字段/大小写/问题/四选项/完整answer/顺序均保留，不抽样/补抽/重标/增CoT或新划分。原发布289952行：AudioMCQ256077、AVQA33875，最终保留N以服务器实际审计为准。
优先验证已有封存S3完整性，逐sample_key核对S2身份/来源/选项顺序/gold及仅大小写空白规范化的文本，只复用配对证据。AudioMCQ再用旧实际hybrid strong-direct与成功TSV；未覆盖/无成功audit可用S2显式原引用及既有来源规则恢复，不限制为旧训练成员。AudioCaps核对CSV的YouTube ID/起点，MusicCaps精确S2 mapping key，SpeechCraft保持split与已有混合音频版本；错录音名、冲突、失效旧成功路径不猜配或静默替换。历史答案不覆盖S2。
AVQA从原整数ID/原序选项/零基gold/Sound或Both/大小写敏感YouTube ID和起点连接四VGG目录唯一WAV。缺ID只允许封存S3同原录音引用及当前可靠anchor恢复，标签矛盾不回退。明确新输入为核实后的单原录音，经Samsone原生处理；S2旧chunk1/chunk2保留作溯源，不读旧chunk、不宣称exact20分块复现。
每唯一音频SoundFile分块完整解码，查空/NaN/Inf、采样率/声道/实际帧数/时长/峰值/RMS/静音/native波形SHA；再实际既有load_audio逐声道16k重采样与原生ToMono/CropOrPad480000，记录CPU FP32输入和mask指纹。完整检查读取成功文件两遍，native阶段一次驻留一份完整录音；多QA复用审计不重做。短/全零只统计，坏音频排除；依赖/格式支持/权限/系统I/O/CPU allocator或变换故障整体失败。无TorchCodec/FFmpeg，不改共享环境。旧audio_identity/formal_exact20哈希只作历史记录，不与新native/16k30s hash混比。
默认data/Mizar/s2_samsone_filtered_v1：原train.json、按sample_key的audio_path_map.json、逐题resolved TSV、selection/excluded/audio_audit、dataset_report及manifest seal。后续训练必须同时用原S2监督和新映射，不能直接open旧filepath1/2。保留+排除精确覆盖输入，所有保留项关联通过审计音频后，锁/同级building/CloudStor兼容no-replace发布；失败保留诊断，不覆盖旧产物。
相同完整身份只读复用，检查输入/代码/全部产物内容及保留音频stat，不重解码；新增/修复音频或需重查内容用新output。--verify-only不导入Torch/解码器、不加载模型。中断building仅供诊断，不提供半程音频审计恢复。SHA用于数据来源/续用完整性，无checkpoint训练源码准入门槛。
最终50/50 CPU回归无skip通过：新31项+原S3的19项。真实合成WAV/FLAC/MP3、实际native重采样/mono/first30/补零及30s后坏样本、七来源完整规则流程、封存S3与缺ID恢复/错误标签拒绝、同原引用冲突、原文与完整分母、缓存复用、损坏/重封错误映射/空音频清单拒绝、系统错误/锁/无幸存失败、真实CLI verify及Bash参数链。Bash conda/python为明确接口夹具，未模拟核心解码/过滤函数。
本地完整参考s2.json SHA bbe451927543a389c7f4e749cde1f728a139709e499b13debcab3c52ce3fb60e及289952各来源计数/结构通过，与S3逐条身份、选项、gold及规范化文本匹配；60条含非ASCII、无规范化空串/选项碰撞。这里只检查本地参考metadata，不冒充远程生产音频或实际N。
测试Torch2.15CPU/torchaudio2.9CPU/SoundFile0.14/libsndfile1.2.2；未用torchaudio native extension ABI适配仅显式本地validator进程，生产入口无适配。沙箱拒读已有依赖和Git Bash signal pipe后，获准沙箱外离线验证；首轮43项通过，补强后50项通过，报告保留历史和环境边界。
8份Python3.10语法、入口与README五块Bash语法、25项同步清单存在/Git未忽略及whitespace检查通过。README给Git同步、远程CPU执行/预览/核验、输出和训练读取接口；报告audit_reports/samsone_s2_data_prepare_validation.json。
本地Windows核心代码经GitHub中转；未自动commit/push、安装依赖、读取远程生产权重/音频或提交作业。远程根git pull --ff-only后运行bash code/RSmol/prepare_samsone_s2_data.sh，最终S2_DATASET_PASS和有效manifest才表示生产数据发布完成。以下原RM全部字节保留。

## 2026-11-29：交付Samsone四类内部分析，原生answer字母／无题面EOT／BF16／8×3090

用户确认完整MMAU/MMAR生成评测均已顺利完成，现明确授权实现内部分析：原生Samsone输入、answer: 后裸小写字母likelihood、不追加<|endoftext|>、BF16加载和前向、全部8卡3090。新增隔离code/RSmol/samsone_analysis/与八个run_samsone_*_8gpu_3090.sh；沿用成功的samsone_stage1构造/音频入口，既有Mizar、第一阶段和完整Samsone评测文件保持原样。

完整checkpoint严格加载Whisper/projector/LM/学习SEP，CPU FP32逐值校验后全参数BF16驻留/前向，无AMP、TF32off/eval/seed1234。SoundFile+torchaudio16k、重采样后mono、首30秒或右补零480000、原Whisper/50audio tokens保持；无TorchCodec/FFmpeg或Mizar32k/fixed20。截取公开原生调用传入HF generate的实际prefix/mask，保留SEP@0、audio@1:51、SEP@51、动态text@52:；分析prefix前向关闭KV，逐rank比较cache prefill完全相同。原完整题面经原生规范化精确追加 answer: ，不复用旧Mizar token IDs/PAD17/prompt256。MCQ裸小写字母，ReasonAQA原yes/no类保留yes/no；完整34111词表FP32 log_softmax后FP64 exp，不在候选内重归一化。

CKA复用原冻结100题ID/顺序/音频引用，各四数据集25题，全部30层raw post-block/最终norm之前；audio_mean严格排除SEP，valid_text_mean包括answer cue，answer_readout末位置。合并三个[30,100,576] FP32数组再CPU FP64计算standard/debiased及100次置换null，原metrics逐字节复制，不平均分卡CKA，允许负debiased值。
单层各MMAU/MMAR1000题，baseline+分别跳过2..29，共58000评分；三层各1000，baseline+[6,7,8]..[25,26,27]共42000评分。保持物理层ID/RoPE、全部token h_out=h_in，独立条件不累积删除，逐条件同步；对照全30层执行后替换目标输出为输入，并验证baseline精确恢复。

Tracing读取原ReasonAQA prepared固定5000池，用Samsone新筛clean正确/静音错误/Pclean>Psilence，按Random(1234)全局打乱顺序取前500，再原池排序；不足500保留INSUFFICIENT_QUALIFYING证据不补抽。MMAU/MMAR各筛完整1000，追踪全部合格题，零题NO_QUALIFYING。保留原MMAU 331/230/439三组及MMAR43/404/412/141，空选项null保留索引，原未映射GT计入1000分母但不入tracing。
静音由480000零样本经过同一原生frontend/encoder/projector，只替换50audio位置，SEP/文本不变。保存合格题全部[30,T_i,576]原始BF16文本状态，各层从原静音独立完整前向后仅恢复该层文本输出。逐题RR不加epsilon/不clip，均值/中位/分位/2000按题bootstrap95%CI/分组/小gap敏感性/负值与>1计数。capture、layer0、layer30、重复capture等精确对照；每个已选题layer30全词表raw logits与clean逐值相同，派生exp仅容许8ULP。

每任务独立pdgpu-3090/8GPU/64CPU/256G/1node，原镜像/mellow_c8204d8，先环境与输入预检，GPU节点严格加载模型。BF16 prefix/状态、逐rank sealed逐题journal和输出身份隔离；同命令补余下行，partial尾先备份，坏完整行/进度超出持久行/错分片/缓存/输出身份冲突拒绝。SHA仅用于本实验续跑配对，无旧训练源码准入门槛。CSV/JSONL/NPZ/row_map完整交付，matplotlib可用时PNG+SVG，缺失时明确UNAVAILABLE并保留数值。README给八项提交/预览/筛选后续跑/绘图/输出路径，sync_files列102项含实际依赖与native配置。

最终本地49/49 CPU回归通过无skip：原29项继续通过，新增真实BF16小30层Llama eager/SDPA全28单层及20三层参考/恢复、原生prefix、raw CKA三视图/全100合并/六矩阵、静音与30层patch、真实完整词表/裸字母和yesno IDs、固定池/筛选/原分母/统计/缓存/坏行/partial/进度/真实Bash八入口。八个新CPU进程用真实Gloo执行生产worker循环，1000题筛选、3题30层patch、空rank及完整重跑均通过；模型/CUDA操作为明确夹具。
中间失败包括Windows Bash路径转换、零输入特征夹具假设、缺matplotlib的测试预期/NPZ句柄、Windows torchrun无libuv及审计读旧中文需UTF8；均修正测试/记录边界，失败历史保留。Windows八进程测试直接配置rank env，不修改生产Linux torchrun；本地无matplotlib，真实图像尚未验收，数值和UNAVAILABLE路径已通过。17份Python3.10语法、9个Bash入口语法及102项同步清单存在/Git未忽略检查完成。

本地Windows代码经GitHub中转；未自动commit/push、安装依赖、读取远程生产权重/数据或提交GPU。生产checkpoint/CUDA BF16/八卡3090真实实验尚待用户同步后提交确认，不将本地夹具PASS当作远程实验PASS。以下原RM全部字节保留。

## 2026-11-29：交付Samsone-134M完整MMAU test-mini/MMAR各1000题评测

用户报告第一阶段INFERENCE_ONLY_PASS后，明确要求修改代码并交付完整两项评测。新增隔离code/RSmol/samsone_eval/与run_samsone_eval_4090.sh；复用已验证的samsone_stage1.runtime/environment/audio与随包Whisper配置，第一阶段及既有Mizar代码逐字节保持。
默认完整Samsone checkpoint/models/SmolLM2资产、mellow_c8204d8、FP32/batch1/SoundFile+torchaudio16k/先重采样后mono/首30s右补零/原Whisper与50音频token/30层LM/原prompt/greedy-cache-max100-EOS全部沿用。无训练、无自动依赖安装、无TorchCodec/FFmpeg。两项独立pdgpu-4090/1GPU/8CPU/32G/1node，原镜像。
MMAU逐条流式读取parquet物理1000行并按官方ID关联，原ID WAV优先、缺失使用原编码bytes；MMAR依原metadata1000条顺序，保留空选项及原序。完整数据目录默认与原Mizar一致；MMAU scorer为MMAU_test_mini/evaluation.py，MMAR为MMAR/code/evaluation.py，均核对已有官方资产/语义，不检查checkpoint训练源码SHA。
生成原文按实际scorer output_key写入完整官方schema，MMAU model_output、MMAR answer_prediction/model_prediction兼容；不去字母、不改写答案、不注入GT，空回答仍保留完整分母。执行原evaluation.py --input子进程并保留stdout/stderr、总分与分项，须返回0/合法总分/1000分母/完整1000生成且无skip才最终PASS。
独立输出outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}；run_config/input_catalog/raw_generations/progress/predictions/official_evaluation/evaluation_report完整保留。逐题fsync并以raw为恢复依据；13题中断补余下987，全部生成后重提只重评分。完整坏行/身份/进度冲突拒绝；仅未写完末行先备份partial bin再截回完整边界。checkpoint/数据/实际音频/配置/环境版本/代码/后端身份用于续跑配对，不混入旧五题结果；进程锁避免并发写。
提交器共享CPU严格模型预检一次，再逐项完整数据与scorer预检；失败不vc，单项数据/提交失败继续另一项。支持all/mmau/mmar、--check-args、--preflight-only、显式资产/单项数据覆盖和独立output-root；all拒绝歧义单项数据覆盖。GPU容器内再检查环境/模型/全量输入，不将CPU_READY/SUBMITTED当作评测PASS。
最终29/29本地CPU回归无skip通过：原21项真实模型/音频/入口继续通过，新增两项实际1000行流程/原官方脚本实际子进程、原文/空答分母/metadata映射/空选项、13+987中断及partial备份、1000复用不再生成、坏行/进度/错checkpoint拒绝、错误评分分母拒绝与MMAR HF字段、真实Bash/参数转发/4090资源/CPU不提交与vc单失败继续。默认scorer路径最终核对原Mizar入口后补入回归，最终整套重跑通过。
全量metadata/parquet/audio为合成夹具，GPU模型与资产准入为明确夹具；真实官方评分程序从已登记commit下载到本地忽略缓存，仅测试用，生产仍用远程原评分脚本。原21项另验证真实CPU小模型/音频；不以本地PASS冒充生产全量分数。验证记录audit_reports/samsone_eval_validation.json保留两轮结果。
README给完整同步/提交/续跑/目录与状态；sync_files共64项含第一阶段配置和实际共享helper依赖，全部存在且Git未忽略；Python3.10语法及Git whitespace检查通过。第一阶段/原Mizar/共享评分helper无修改。
本地Windows改代码经GitHub中转；未自动commit/push、安装依赖、读取远程生产权重/音频或提交GPU。用户同步后可bash code/RSmol/run_samsone_eval_4090.sh all启动两项，真实1000题覆盖和官方分数待远程结果确认。原RM全部字节保留。

## 2026-11-29：按用户要求将Samsone音频解码显式改为SoundFile，移除TorchCodec/FFmpeg运行依赖

用户GPU回传MMAU/MMAR均failed_phase=environment/rows_completed=0，TorchCodec缺FFmpeg libavutil56..60；用户确认原mellow环境没有FFmpeg包/共享库，明确要求改用已有音频路径并保持Samsone频率等设置。此前登录节点ENVIRONMENT_READY不覆盖GPU容器系统库；这两次GPU作业尚未加载模型。
新增隔离audio.py：SoundFile/libsndfile直接解码float32并保留[C,T]，各声道先用torchaudio.functional.resample到16000，再调用原生ToMono、开头30秒/右补零480000和Whisper特征。重采样固定sinc_interp_hann、width6、rolloff0.99；16k输入跳过重采样，空/非有限音频拒绝。没有调用torchaudio.load、旧Mizar32k/fixed20或自动后端回退。
vendored inference/models.py只精确替换解码import和波形读取调用；manifest保留原始SHA、适配SHA和两处source_edits，验收逐字节重建核对其余源码不变。原模型、tokenizer、Whisper encoder/projector/SEP、prompt、FP32/greedy/cache/max100/EOS保持；现有Mizar路线不改。
environment改查SoundFile并记录libsndfile版本，真实临时PCM8k双声道解码并重采样16k；不再导入或要求TorchCodec/FFmpeg，不安装环境。协议/环境/模型审计/逐题结果显式记录后端和重采样参数，参与续跑身份；不声称与官方FFmpeg逐波形或逐token等值。runtime声道审计hook移至ToMono之前，准确记录重采样后的原声道数。
本地完整21/21 CPU回归无skip通过：禁止TorchCodec导入时环境检查和真实PCM WAV/编码FLAC→原生Whisper前端通过，立体声重采样后mono/首30裁剪/短补零/16k免重采样/特征逐值对照/坏音频拒绝；公开生成现接入真实文件解码，微型LM/部分特征仍为明确模型夹具，EOS/cache/100上限和观察对照保持。原完整词表/34111映射/严格checkpoint/离线Whisper配置/真实Bash等回归继续通过。
首轮新增声道断言发现旧审计在mono后记录声道数，修正hook位置后完整重跑21项通过；失败历史保留。Python3.10语法、Git diff空白、47项同步清单存在/未忽略均通过；新增audio.py已入清单。README说明新后端及数值边界，audit_report记录全部证据。
本地Windows修改经GitHub中转；未自动commit/push、安装依赖、读取远程生产资产或提交GPU。用户同步后可原命令all重提（内部先CPU预检），仍默认FP32/MMAU与MMAR各前5题；生产权重加载和CUDA推理由远程重试验证。原RM全部字节保留。

## 2026-11-29：Samsone随代码交付Whisper配置，消除未准备远程目录的阻塞

用户回传新预检失败；ENVIRONMENT_READY及tokenizer/34111词映射/SmolLM2架构检查已通过，失败位于AutoConfig读取显式远程models/Samsone/whisper-tiny-config，无法获得config.json。尚未开始生产checkpoint加载，两任务vc_attempted=false。上次命令依赖该目录已手动准备，交付步骤未保证这一条件。
新增assets/whisper-tiny/config.json与preprocessor_config.json，按官方openai/whisper-tiny同revision 169d4a4341b33bc18d8881c4b69c2e104e1cc0af原始字节交付，共186973字节，包含官方mel滤波器表；来源URL/摘要登记在upstream_manifest独立whisper_configuration_assets。只增加配置，不下载或交付Whisper基础权重。
默认--whisper-dir现解析为本包assets/whisper-tiny，随GitHub同步即可离线读取，不需要远程联网/缓存/额外模型目录。显式自定义本地目录缺两个JSON时直接列出缺失文件并提示可省略覆盖；不静默替换用户路径。缓存HF ID覆盖继续支持。
README所有常规预检/提交命令移除旧whisper-dir，sync_files包含两个新JSON共46文件；全部音频编码参数仍由完整Samsone checkpoint严格加载。vendor数值源码、Mizar路线、环境与权重路径未改。
本地19/19 CPU回归无skip通过：新增默认官方配置读取/真实原生Whisper encoder无基础权重构造，真实官方前端音频特征与HF逐tensor相等，验证过程禁止下载；缺失/不完整显式目录错误检查。此前全部17项真实词表/34111映射/微型LM/checkpoint/入口/数据回归继续通过。两配置的原始文件摘要与固定官方来源一致；同步清单全存在且Git未忽略。
生产权重/真实数据/CUDA仍未本地验证；未自动commit/push、安装依赖或提交GPU。用户需同步含两个新增JSON的本地改动，省略旧whisper-dir重新CPU预检，再根据完整checkpoint加载结果决定下一步。原RM全部字节保留。

## 2026-11-29：修正Samsone参考词表摘要导致的预检误拒绝

用户远程报告现有mellow_c8204d8已ENVIRONMENT_READY：NumPy/Torch/Transformers/torchaudio/TorchCodec导入及真实PCM解码重采样通过；TorchCodec0.11.1+cpu、Torch2.11.0+cu128/Python3.10.20。模型预检停在tokenizer_contract，model=null，两任务vc_attempted=false。该报告不代表生产checkpoint已加载或GPU推理通过。
已用官方HuggingFaceTB/SmolLM2-135M的tokenizer.json/tokenizer_config.json离线AutoTokenizer复现旧错误；全49152词与本地官方Samsone Android tokenizer逐项token/ID一致，差异0。根因是本地upstream_manifest中参考词表摘要写错，不能据此认定远程tokenizer损坏或环境不兼容。
按common.sha(tokenizer.get_vocab())修正参考摘要为dcc17643dcf9d4db80450fa2d138f98424fed1ecc9165a1851c81c61032fb667，保留词表/特殊ID/原生34111词映射检查；错误报告增加实际路径、词表大小、摘要和特殊ID。未改vendor原生模型/音频/生成数值或现有Mizar路线。
新增真实完整上游tokenizer回归、原生裁剪映射逐项相等、同大小token-ID交换仍拒绝、Mizar PAD17特殊角色差异仍拒绝及错误诊断检查。本地完整17/17 CPU回归无skip通过；另实际官方AutoTokenizer修正后通过。此前微型tokenizer回归未覆盖错误基准，现补真实全词表验收。
README说明先同步修正后重跑原CPU预检；无需据此重新下载权重或重装环境。audit_reports/samsone_stage1_validation.json保留本地验证及用户报告边界。官方两个小tokenizer文件仅下载到本地忽略缓存用于核对，不下载权重、不安装依赖。
本地Windows修改经GitHub中转；未自动commit/push、读取远程权重/数据或提交GPU。生产tokenizer是否与修正基准一致、后续完整checkpoint加载和FP32推理仍须远程验证。原RM全部字节保留。

## 2026-11-29：修复Samsone环境检查env入口模块名错误

用户远程运行 run.sh env --report 报 No module named samsone_stage1.env，尚未执行环境检查。根因是run.sh把公开命令env直接拼成模块名，实际文件为environment.py；属于本地交付入口缺陷，不据此判断远程依赖状态。
现env显式映射environment，preflight/probe/submit仍映射原模块；参数与原环境/推理代码保持。新增真实Bash回归先复现同样报错，再核对四种公开mode的--help及真实env --report生成JSON；连同原提交预览入口共2项通过，无skip。
此前14项CPU回归未覆盖env实际命令，不能据其PASS证明该入口已验证；本次entrypoint_fix_followup单列报告，保留历史记录。README已说明，原远程命令不变；同步前可激活mellow_c8204d8后从code/RSmol直接运行python -m samsone_stage1.environment。
未安装或升级依赖、改模型/推理数值、读取远程资产、提交GPU或自动commit/push；原RM全部字节保留。

## 2026-11-29：Samsone-134M第一阶段，复用Mizar环境检查与FP32小规模原生推理

按用户确认，仅准备隔离 code/RSmol/samsone_stage1/ 与 run_samsone_stage1_4090.sh；先尝试原 mellow_c8204d8，不自动安装/升级或因官方最低版本声明拒绝旧环境。未接训练或1000题正式评分。
默认目标 /hpc_stor03/sjtu_home/jinwei.zhang/models/Samsone/samsone_134m_model_bf16.ckpt；完整继承Whisper encoder/projector/LM/学习SEP，strict keys/shape/dtype/finite/tied及加载后逐tensor等值。默认转FP32，不恢复optimizer/RNG/训练游标。
原生数值源码从本地 C:/Xlance/assets/someone/samsone-main 复制，独立包导出省略无关Lightning训练导入；upstream_manifest记录16项原文件/词表映射来源。CPU构造和资产路径适配在vendor外，不改变原模型/前处理/生成数学。
环境env实际导入NumPy/Torch/Transformers/torchaudio/TorchCodec并解码临时双声道8k WAV到16k，依赖或FFmpeg/ABI失败保留逐项traceback；无SoundFile回退，无环境变更。Whisper config/feature配置须已有离线缓存或显式目录，README给只下载两个配置文件的可选登录节点命令，不需要基础Whisper权重。
保留16k/mono/开头30s或短右补零480000、原Whisper特征/50音频token、学习SEP前后分隔、30独立LM层/34111词双向映射、原生小写ASCII规范化及精确 answer: 后缀；不套用Mizar EOS/PAD17/prompt256/prefix383/logit382。
默认FP32/eval/无autocast/TF32off，原HF generate/greedy/单beam/原生KV cache/argmax最多100/首EOS停，原skip_special_tokens与公开接口strip；另存strip前/含特殊token文本、裁剪和原词表ID、实际prefix/mask和音频特征指纹。
MMAU严格parquet物理前5题、metadata按ID/原序选项连接；原ID WAV优先否则原编码bytes。MMAR严格metadata前5题、保留空槽。GT不进模型，不筛选补抽；每任务第一题额外原生重复对照prefix/IDs/文本，共最多12次生成。
all仅提交两个pdgpu-4090/1GPU/8CPU/32G/1node作业，原镜像/原conda。CPU功能及完整模型预检一次，失败不vc，单项失败继续另一项；预览不读资产。独立输出 outputs/RSmol/samsone134m_stage1_fp32_v1/float32/{mmau,mmar}，独立日志/提交报告；同身份补剩余题，坏完整行/partial末行/身份冲突保留并拒绝。
INFERENCE_ONLY_PASS只证明执行/对照，不代表回答正确或官方1000分母PASS。README/sync_files给环境检查、离线资产、CPU预检、单/双任务提交与输出命令。
本地最终14/14 CPU回归无skip通过：真实小30层Llama/原AudioLM/projector和HF KV生成（含EOS及100上限）、BF16 torch.save/load转FP32逐值/坏库存与别名拒绝、真实原生Whisper特征与Transformers4.54.1逐值对照、真实裁剪/mono/padding、MMAU实际parquet原序/编码bytes、MMAR原序空槽、续跑/坏行、真实Bash参数链与模拟vc失败继续。报告 audit_reports/samsone_stage1_validation.json 保留此前失败。
Torch2.15CPU/Transformers4.54.1；本地缺TorchCodec，其导入及微型encoder/tokenizer/部分音频特征为明确夹具；未用torchaudio native扩展适配仅测试进程。Windows沙箱拒绝临时文件/依赖及Bash signal pipe后，获准沙箱外离线验证。两个Bash入口、README七段Bash、32份Python3.10语法/编译通过。
本地Windows改代码、GitHub中转；未自动commit/push、读取远程生产checkpoint/音频、安装依赖或提交GPU。现有Mizar环境是否满足真实TorchCodec/CUDA及Samsone FP32推理仍由远程报告确认；原Mizar训练/评测代码保持，以下原RM全部字节保留。

## 2026-11-29：step2132六项统一评测与step4264的MMAR前20题门控诊断

按用户批准计划扩展现有mizar_s3_residual_gate_eval，三个run绑定保持：L11–14 formal_20261129_000311502360580、L17–20 formal_20261129_004314236065729、L21–25 formal_20261129_004333523961568。
完整评测入口支持--step 2132/4264，默认仍4264；显式checkpoint自动识别步数，与--step同时给出须一致。2132游标(1,0)、4264游标(2,0)，仍为两轮训练/总4264/459模型state，不恢复优化器。
三个2132各MMAU1000/MMAR1000，共六个独立任务。继续直接import对应当前训练模型，不恢复训练源码SHA/contract SHA/frozen摘要/官方文件SHA准入门槛。
音频/题面/greedy/scorer公共数值函数保持AST一致：mono32k/中间20s/短右补零、10+10合whole CED每题一次、prompt256/EOS后缀/PAD17/SEP-EOS0/prefix383、FP32/batch1/seed1234/TF32off/无KV/argmax300/首EOS停/原官方评分。
新完整评测目录mizar_s3_residual_gate_eval_20261129_v2，按模型/任务/步数隔离；旧v1结果原处保留，新代码不混写旧raw。--output-root也按实际checkpoint步数命名。

新增run_mizar_s3_residual_gate_diagnostics_4090.sh与diagnostic.py，all提交三个step4264的MMAR20诊断。严格取metadata原顺序前20条，不排序/筛选，不注入标准答案；保存音频路径、题目、选项、GT、生成raw/token IDs。
保持原greedy函数与一次音频编码，两个只读gate hook读取真实sigmoid输出，生成后额外一次prefix+非EOS生成答案的完整因果前向，每位置仅计一次，覆盖300上限最后token；与生成期间已观测位置按atol/rtol1e-4比较并记录差异，不改生成结果。
第1遍无gate/loop_bias，明确N/A；第2/3遍分别输出audio126、有效题目+选项token、非EOS生成答案的count/mean/median/min/max。SEP/PAD/特殊token单列，推理PAD仍可见；空答案count0/其余null，偶数中位数取中间两值平均。
汇总区分合并token和等题权均值；全部位置gate值和区域索引写samples.jsonl。两个静态576维loop_bias分别给完整向量、有符号mean/median/min/max、mean_abs/max_abs/L2/RMS。
诊断独立目录mizar_s3_residual_gate_mmar20_20261129_v1/mmar/model--step-4264，含逐题/汇总CSV/JSON、loop_bias、diagnostic_report；可逐题续跑，拒绝坏完整行/身份冲突，仅恢复未写完末行。不执行20条官方评分。
九任务均pdgpu-4090/1GPU/8CPU/32G/1node，原镜像与mellow_c8204d8环境；CPU每模型一次预检，保留独立日志/提交报告。README和sync_files包含两个批量入口及单模型命令。

最终本地28/28 CPU回归通过无skip：2132真实torch.save/load与游标、六项/三项精确绑定、三路线真实小Llama eager/SDPA hook生成一致和因果门控、诊断与完整评测实际输入指纹一致/每题音频一次、空答案/300上限683位置、独立统计/偏置计算、MMAR20原序/中断7条后补13及输出CSV/JSON。原六项完整1000和中断续评夹具、真实tokenizer/音频、严格模型加载与无训练SHA回归继续通过。
Torch2.9CPU/Transformers4.54.1/torchaudio2.9CPU；沙箱拒读已有依赖后获准沙箱外离线检查，torchaudio未用native扩展适配仅测试进程。完整runner模型/音频/parquet与vc明确为夹具/模拟，不代表生产GPU通过。
Python3.10、三个Bash入口和README Bash块语法、Git diff空白、同步清单Git可见性均检查；未改三条训练模型或其它评测数值代码，原RM全部字节保留。
本地Windows改代码经GitHub中转；未自动commit/push、远程读取生产checkpoint/音频或提交GPU。远程真实权重/CUDA/4090资源与统计结果仍由用户服务器运行验证。

以下原RM全部字节保留。

<!-- mizar_s3_residual_gate_epoch_diagnostics_original_rm -->
## 2026-11-29：修复residual gate六项评测被训练源码SHA预检全部拦截

用户回传L11–14 MMAU提交FAILED/vc_attempted=false，error为checkpoint training source differs from registered source，并表示六项均未启动。
已确认失败点为评测器将本地固定training code SHA设成提交前门槛；日志未含远程实际SHA，未独立确认具体文件级差异。先前本地固定快照自洽测试未覆盖此生产差异。
用户进一步明确要求不要检查SHA，正常按指定checkpoint评测。因此按用户指示直接移除该前置门槛，不再要求提供SHA或恢复Git历史，不采用自动匹配SHA方案。

mizar_s3_residual_gate_eval直接import仓库中三个对应训练模型，不再Git show/源码快照/源文件摘要准入。source_manifest保留历史但执行不读取它；旧source cache不需要删除。
取消training code SHA/contract SHA/frozen digest/官方资产文件SHA的比较；记录值可不同或缺失，报告training_sha_gate=false。不创建/恢复训练optimizer/scheduler/RNG。
保留checkpoint与runtime实际内容配对、route/schema/step4264/两轮游标(2,0)、38/38/40层轨迹、gate2/bias2和459 state名称/shape/dtype/finite/tied严格加载。
官方构造资产只检查存在/非空，原native loader严格454初始化后覆盖459训练状态；冻结部分直接逐tensor与初始化比较，保留两个gate、两个bias及全部训练层，覆盖后不重置适配器。
模型代码实际import路径仍核对。--source-revision/--sources-cache从本入口移除，常规三模型/六单项/all命令不变。

音频/题面/greedy/scorer数值函数全部保持：中间20秒/短右补零、mono32k/whole CED/每题一次编码、题面空格EOS/prompt256/PAD17/SEP-EOS0/prefix383/logit382、FP32/batch1/seed1234/TF32off/无KV/argmax300/raw原样官方评分。
评测自身代码/输入/checkpoint指纹继续只用于同一输出续评身份，不与checkpoint训练SHA比较；避免改变模型实现后混写raw。原官方数据/scorer语义审计保持。
CPU每模型一次预检，失败不vc、其他模型继续；资源4090/1GPU/8CPU/32G/1node及输出目录不变。用户这次vc前失败不需要重训或删除旧缓存。

本地最终19/19 CPU回归通过无skip：新增三模型真实torch.save/load夹具中训练SHA不同或缺失、contract/frozen摘要缺失仍READY_FOR_GPU，无Git对象调用；错误route/架构/runtime仍拒绝。
原三模型eager/SDPA独立门控公式/38-38-40轨迹、479与383/384答案位置、严格训练值重载/冻结tensor漂移拒绝、真实tokenizer/24s音频/六项输入一致、六项完整1000/13题中断续评/坏行拒绝及真实Bash参数链全部再通过，GPU/权重资产及vc为明确CPU/接口夹具。
首轮有一条旧负例仍要求拒绝仅训练prompt_eos字段变化，现评测独立固定题面故移除该过时断言；最终全套重跑通过，旧失败记录保留validation_runs。
README说明当前直接加载和无训练SHA门槛，常规提交命令不变；Python3.10/whitespace/Git diff检查通过，两个Shell入口及README Bash命令逐字节保持，Bash参数链回归通过。
修改范围仅本评测包/相关两测试/报告/RM；原三训练路线/其他评测保持，原RM全部字节保留。未自动commit/push或远程提交GPU，实际生产权重/CUDA仍由远程运行验证。

以下原RM全部字节保留。

<!-- mizar_s3_residual_gate_eval_no_sha_original_rm -->
## 2026-11-29：三个S3 residual gate最终step4264的MMAU/MMAR六项统一评测

按用户批准计划新增隔离 code/RSmol/mizar_s3_residual_gate_eval/ 与 run_mizar_s3_residual_gate_eval_4090.sh，三模型各MMAU test-mini1000/MMAR1000共6项。
targets.json固定用户三个完整step4264路径：L11–14 run formal_20261129_000311502360580、L17–20 run formal_20261129_004314236065729、L21–25 run formal_20261129_004333523961568；自动同run formal/runtime.json，不扫描latest。
别名l11_14x3/l17_20x3/l21_25x3；支持单模型两项/单项/all六项、--check-args/--preflight-only，非标准副本须明确runtime/output且合同仍严格。

原各训练类完整加载：L1..10→(L11..14)x3→L15..30为38次，L1..16→(L17..20)x3→L21..30为38次，L1..20→(L21..25)x3→L26..30为40次。
第一遍普通F(H)无门控/bias；第二/三遍各自独立X=Hprev+repeat_bias，Hnext=X+sigmoid(Linear_r(RMSNorm(X)))*(F(X)-X)，无affine RMSNorm/原epsilon，gate及两个bias作用于全部token，无音频锚点重注入。
各自后接L15/L21/L26训练且单次执行。每完整解码forward重建状态，核验38/38/40轨迹、三遍入口、两个gate各一次/准确位置、两次门控更新、final norm一次，无跨forward状态。
官方18资产审计/原454strict继承后注册一次gate/bias，再strict覆盖459项checkpoint；覆盖后不重新enable_training/enable_adapters，保留全部已训练核心/后接层/两个gate/两个bias。
names/shape/dtype/finite/tied与恢复后逐tensor等值核验；各路线冻结CED/projector/embedding/tied head/其它层/final norm按parameter_role与官方逐值及digest一致；随后全模型FP32/eval/frozen。
CPU按原semantic_contract核对各route/合同SHA/源码SHA/S3八来源/选择seal，272796行两完整epoch、8×4×4、每轮2132/总4264、num_epochs2/最终游标(2,0)。只恢复模型，不创建/恢复optimizer/scheduler/训练RNG，不重新prepare数据，允许已完成checkpoint评测。

保持此前统一评测：长音频取中间连续20秒/短音频右补零，公共SoundFile→mono→resample32k→center20，10+10拼whole CED，每题编码一次。
沿公共eval_audio/audio_io/eval_text，原固定选项顺序/小写题面/空格EOS后缀/prompt256右截断右补PAD17/SEP-EOS0/prefix383/首logit382；不误用S3训练prompt无EOS/answer96。
FP32/eval/batch1/seed1234/无autocast/TF32off/原因果PAD可见/attention_mask=None，无KV/逐token完整重算/argmax最多300/首EOS停/raw decode原样交原官方scorer，无新增字母指令/likelihood。
音频/prompt/生成/原官方评分函数与此前S3 full evaluator AST保持，实际逐题prompt/mask/音频SHA固定；六项真实生成适配器输入指纹一致。
统一pdgpu-4090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1，无额外GPU smoke，不额外重跑baseline/ReasonAQA/MMSU。
source_manifest固定Git c5c81ed945547bf564c510939feb2a6f58d672c2中各路线全Python/Shell/release/外层入口/S3 prepare依赖39/38/38文件，L11额外包含原L9转发脚本；repo布局内容快照/逐文件SHA/原code_digest/实际transitive imports含llama_compat核验。
独立log/mizar_s3_residual_gate_eval_sources/<codeSHA>快照；三个checkpoint分别各run/eval/mizar_s3_residual_gate_eval_20261129_v1/{mmau,mmar}/model--step-4264输出。
每模型一次CPU admission，失败跳该模型两项但其它模型继续，单vc失败继续余项且整体非零；独立log/mizar_s3_residual_gate_eval/及每项输出/model_audit/evaluation_report/submission报告。
身份/输入指纹/逐题续评及坏完整行/冲突progress/错身份拒绝保持，未写完末行恢复，完整1000/无skip/官方scorer完整分母PASS才完成；续评/重评分仍保留模型加载核验。

最终17/17本地CPU测试全部通过无skip：真实小30层Llama三路线eager/SDPA非零独立gate/bias公式、全token偏置、38/38/40轨迹/后接层与final norm单次/无carry。
实际479与383/384相同token下前两答案logits/argmax及未来因果性、全部训练role严格重载/冻结漂移/坏库存/dtype/finite/tied拒绝通过；实际loader零初始化适配器覆盖非零训练值通过，官方资产/CUDA明确为CPU夹具。
真实本地release tokenizer验证公共EOS/右截断/PAD；真实24s双声道16k→mono32k中心20、短右补零、六项同实际输入指纹和一次音频编码通过。
六项完整1000runner原始预测/完整分母、各模型各任务13题中断补987/坏完整行/冲突进度/错身份拒绝为明确模型/音频/parquet夹具；真实Git object及外层依赖篡改拒绝、真实Bash六任务/空格参数/4090资源/CPU失败不提交/单vc失败继续通过，vc仅模拟。
Torch2.9CPU/Transformers4.54.1/torchaudio2.9CPU；沙箱依赖/Bash signal pipe受限后明确获准沙箱外离线检查，未用native扩展适配仅测试进程，生产环境不改。
Python3.10/Bash入口与README命令/whitespace/Git同步可见性/既有tracked源码SHA及原RM全部字节保持核验；报告audit_reports/mizar_s3_residual_gate_eval_validation.json，README/sync_files/reference_dependencies给本地同步、六条单项提交及all批量命令。
本地Windows仅改核心代码经GitHub中转；未自动commit/push、远程提交GPU或读取生产三checkpoint/音频；CPU结果不代表生产459tensor/CUDA/4090显存吞吐或正式分数通过。

以下原RM全部字节完整保留。

<!-- mizar_s3_residual_gate_eval_original_rm -->
## 2026-11-29：隔离S3 L21～25总共三遍＋可训练L26，独立残差门控和次数偏置

按用户修正并确认的计划，从 mizar_s3_l11_14x3_residual_gate 完整复制隔离 mizar_s3_l21_25x3_residual_gate，新增 run_mizar_s3_l21_25x3_residual_gate_5090.sh。
原参考训练/原L9转发入口/S3准备/其它路线保持；新入口直接运行本新路线。代码在本地Windows修改，经GitHub中转；生产资产/数据/输出在远程Linux。
L1..20→(L21..25)x3→L26→L27..30→原final norm/head，共30物理层/40次block。五层三遍共享Parameter，L26可训练且只执行一次。
第一遍普通F(H)，无gate/次数偏置；第二/第三遍独立 X=Hprev+pr，Hnext=X+sigmoid(Linear_r(RMSNorm(X)))*(F(X)-X)，F为完整五层块。
两个Linear(576,1)独立，W=0/b=-4.595，gate初始约.01；RMSNorm无affine/原epsilon，两个零初始化576维bias在重复遍次前加到所有token，进入gate/F/残差直通。
无音频锚点重注入；前20层no_grad、三遍完整BPTT、不detach，冻结后缀保留输入梯度，final norm仅最后一次，无KV/decoder checkpointing/跨forward状态。
完整strict继承官方final stage3_q4_seed20260905.ckpt的454项状态和18文件release SHA，再注册gate/bias到459项。
仅L21..26全部attention/MLP/norm及gate2/gate3/loop_bias训练；新增2306、可训练21242882，原冻结138059264，CED/projector/embedding/tied head/final norm冻结eval。

复用原完整封存S3 s3_full_filtered_v1 的train.json/resolved_paths.tsv，每轮全部272796行/8来源、两个完整epochs，不重建或改写数据。
与参考逐字节相同的23份Python数据/封存校验/index/资产/checkpoint等实现；train/optimizer_update/collective与LR/分片/保存数学AST保持。
运行时SoundFile→resample32k→mono→中心20秒→短音频右补零640000→10+10合整段在线CED；封存first20历史字段保留，运行时center20合同明确覆盖。
S3小写原序题面/选项、prompt256无EOS/answer96空格EOS、prefix383/总479/PAD17/SEP-EOS0、原causal/PAD可见/answer-only CE保持。
8GPU×micro4×GA4=GBS128，每轮2132更新/尾28行GA1，总4264；两轮独立确定性shuffle，全覆盖无drop或补齐重复。
warmup100真实更新、原.1max启动下限，后续分组cosine；gate+bias max6e-5/min6e-6，L21..25 max1.5e-5/min1.5e-6，L26 max5e-6/min1e-6。
FP32/无autocast/TF32off、AdamW/GradScaler/GradNormTracker/1e6应急阈值及loop_bias免decay保持。
保存1066/2132/3198/4264、keep4；完整模型/具名optimizer/scheduler/scaler/tracker/8rank RNG和epoch-update游标恢复，旧参考及其它路线checkpoint拒绝。
资源pdgpu-5090/8GPU/32CPU/256G/1node，原镜像/mellow_c8204d8/Transformers4.54.1与conda覆盖变量保持；单次正式vc，无额外GPU smoke。
新output/index/log/tmpfs独立：mizar_s3_l21_25x3_residual_gate_2epochs_gbs128_5090，日志mizar-s3-l21-25x3-gate，tmpfs /dev/shm/mizar_s3_l21_25x3_gate_<token>。
shared-first后台单producer/4workers原字节复制，全部文件/字节/stat核验后8rank optimizer边界MIN一致切本地；两轮复用，恢复重stage，退出先stop/reap再owner清理。

本地24/24项CPU测试通过无skip：真实小Llama eager/SDPA/native30逐值对照、40次轨迹与非零独立公式、全部token偏置、L26/final norm单次、15次core输出梯度和冻结保持。
实际479 CE/383与384 source probes/因果性、真实SoundFile/重采样/center20/padding、sealed S3/index只读复用与篡改拒绝、全池两轮分片/尾28/LR/保存通过。
真实生产trainer小fixture两轮12update及中途恢复最终权重逐值一致，checkpoint错误旧route/库存/moments/冻结漂移拒绝；两进程CPU Gloo GA4/GA1/空rank与参考对照通过。
真实Bash参数/单次模拟vc/quoted args/CPU预检失败不提交/producer生命周期通过；vc/torchrun为明确模拟，不代表GPU任务。
已有本地真实官方18文件SHA/454→459严格继承、576维native30/383prefix逐值一致、真实CED/projector合成静音479前反向及三组AdamW通过。
全部训练role、两个gate和两个bias有任务梯度并更新；官方冻结状态逐值不变，可训练21242882实测通过。
Torch2.15CPU/Transformers4.54.1；torchaudio2.9未用native扩展仅测试进程显式适配，生产无适配。沙箱阻止typing_extensions后获准沙箱外离线验证。
49份父参考文件SHA及任务开始4717份既有tracked源码/文档保持；另一会话前置L17～20记录，完整字节保留。Python3.10/Bash/README命令/交付Git可见性检查通过。
报告 audit_reports/mizar_s3_l21_25x3_residual_gate_validation.json；README/sync_files含本地Git同步、远程预检/正式提交/恢复及日志命令。
未自动commit/push、读取远程生产音频或提交GPU；本地CPU结果不代表八卡CUDA/NCCL/5090显存速度或正式收敛PASS。
以下当前RM全部字节完整保留。

<!-- mizar_s3_l21_25x3_residual_gate_original_rm -->
## 2026-11-29：S3 全量两轮 L17～20×3＋可训练L21，独立残差门控与循环次数偏置

按用户批准计划，从既有 code/RSmol/mizar_s3_l11_14x3_residual_gate/ 复制隔离新增 mizar_s3_l17_20x3_residual_gate/ 和 run_mizar_s3_l17_20x3_residual_gate_5090.sh。原L11～14包/入口及原L9兼容转发均保持，旧入口仍指向原L11～14实验。
物理路径 L1..16 → [L17..20]×3 → L21 → L22..30 → 原final norm，共38次block调用。L17～20三遍共享权重，L21可训练但仅执行一次。
第一遍普通F(H)，无gate/次数偏置；第二、三遍各自独立 X=Hprev+pr；Hnext=X+sigmoid(Linear_r(RMSNorm(X)))*(F(X)-X)。无affine RMSNorm/原epsilon，两个Linear(576,1)的W=0/b=-4.595，两个零初始化576维次数偏置，对全部token生效；无音频重注入，完整BPTT，冻结后缀保留输入梯度。
从原官方Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt完整strict继承454项FP32状态，再创建gate/bias，fresh optimizer/RNG/游标。仅L17..21和gate2/gate3/loop_bias训练，其余含CED/projector/embedding/tied head/final norm均冻结eval。新增2306、可训练17702786、冻结141599360，state459项。

数据与配方完整继承S3 L11～14参考：封存 /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s3_full_filtered_v1，272796行八来源，每轮全覆盖，共两个完整epoch，不重建数据。SoundFile→resample32k→mono→center20→右补零640000；原seal的first20历史字段保持，运行时明确center20覆盖。prompt256无EOS/answer96空格EOS，prefix383/总479，原答案CE与causal/PAD语义保持。
资源pdgpu-5090/8GPU/32CPU/256G/1node，沿用原镜像/mellow_c8204d8/Transformers4.54.1。FP32、TF32off，8×micro4×GA4=GBS128；每轮2132更新，总4264，末批28/GA1。warmup100真实更新；gate+bias max6e-5/min6e-6，L17～20 max1.5e-5/min1.5e-6，L21 max5e-6/min1e-6；原AdamW/裁剪/循环偏置不衰减保持。
保存1066/2132/3198/4264、keep4；完整模型/命名optimizer moments/scheduler/scaler/tracker/8rank RNG/epoch-update游标恢复。新route/source/index/output/log/tmpfs身份与旧路线隔离，拒绝旧L11～14或其它配方checkpoint。shared-first单producer、4worker原字节复制、全文件/字节/stat核验、八rank optimizer边界统一切换及owner/token清理原样继承。

本地25/25 CPU测试通过无skip：真实小30层Llama eager/SDPA、零gate native30逐值对照、独立非零公式/全部token偏置/单次L21与final norm、完整BPTT/冻结参数、479答案CE与383/384 source probes/因果性、实际音频中心裁剪、封存S3索引夹具、全池两轮覆盖与尾批/LR/保存点、真实两轮trainer中途恢复最终权重逐值相同、checkpoint错路线/命名库存/状态拒绝、Gloo GA4/GA1/空rank、Bash单次模拟vc/空格参数/预检失败不提交/producer生命周期。
真实本地官方18资产审计、454→459加载、17702786参数库存、native30逐值对照、实际CED/projector/LM479-token前向反向和AdamW通过；全部训练role及两个偏置有非零任务梯度且更新，冻结官方状态逐值保持。输入为合成静音，不能冒充远程生产音频或GPU验证。
Python3.10语法/3个Bash入口、131份未改动参考文件SHA通过。Torch2.15CPU/Transformers4.54.1；沙箱依赖读取及Bash signal pipe受限后获准离线CPU检查。torchaudio2.9仅测试进程关闭未用native扩展，不改生产代码/环境。
报告 audit_reports/mizar_s3_l17_20x3_residual_gate_validation.json；README和sync_files列Git同步、CPU预检、正式提交、恢复与日志命令，parent_sources/reference_dependencies记录隔离来源及运行依赖。
远程仓库根git pull --ff-only后，bash code/RSmol/run_mizar_s3_l17_20x3_residual_gate_5090.sh --preflight-only；正式提交去掉该flag。最终formal/checkpoints/model--step-4264.ckpt。旧L9/L11入口继续运行原实验，不能代替本新入口。
本轮只本地修改，未自动commit/push、远程访问生产音频或提交GPU。八卡CUDA/NCCL、5090显存/吞吐与训练收敛尚未验证。

以下原RM全部字节保留。

<!-- mizar_s3_l17_20x3_residual_gate_original_rm -->
## 2026-11-28：S3 全量两轮 L11～14×3 独立残差门控训练，音频中间20秒

按用户最终确认实施隔离 code/RSmol/mizar_s3_l11_14x3_residual_gate/ 和 run_mizar_s3_l11_14x3_residual_gate_5090.sh；原 run_mizar_l9_12x3_strong_reason_5090.sh 仅转发到新入口。原 strongAC 包、S3 全参数训练/数据准备/评测及其它既有源码保留。
物理路径 L1..10 → [L11..14]×3 → L15 → L16..30 → 原 final norm，共38次block调用；四层共享，L15解冻但只执行一次。第一遍原样 F(H)，只在第二/三遍用各自独立的门控。
第二/三遍先 X=Hprev+pr，再 Hnext=X+sigmoid(Linear_r(RMSNorm(X)))*(F(X)-X)。RMSNorm无affine、epsilon使用原LM；两个Linear(576,1)独立、W=0/b=-4.595，初始约.01000119，逐token标量广播所有通道，作用于音频/SEP/文本/PAD。只两个零初始化576维偏置，进入gate、F和残差直通分支。
没有音频锚点重注入；完整BPTT、冻结后缀保留输入梯度、无KV/gradient checkpointing。初始化额外循环影响约1%，不是与原模型严格相等或跳过计算。
完整strict继承官方Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt的454项FP32状态，再加gate/bias；不接续此前训练checkpoint。仅L11..15和两个gate/两个偏置训练，CED/projector/embedding/tied head/外层/final norm冻结eval。新增2306、可训练17702786、冻结141599360，state459项。

数据直接复用封存 /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s3_full_filtered_v1 的train.json/resolved_paths.tsv。全池272796行、每个epoch全覆盖：AVQA26481/AudioCaps49486/Clotho1991/CompA-R48045/LP-MusicCaps-MTT7871/MusicCaps631/SpeechCraft113975/TACOS24316。不重筛strongAC、不混ReasonAQA、不沿用参考S3的半轮预算。
新prepare_manifest仅只读调用既有S3封存验证；登录CPU prepare_index核验seal/来源/映射/全池text/EOS无截断，独立不可变cache，失败不提交GPU。
依用户最终要求，运行时SoundFile→resample32k→mono→超过20s取中间20s（start=floor((n-640000)/2)）→短音频右补零到640000，10+10拼整段在线CED。原S3元数据/audio_input_contract/seal的first20历史字段保留，本新route合同明确center20覆盖；原全参数S3处理规则不改。
S3题面question+原序a/b/c/d小写、prompt256无EOS、answer96空格EOS、禁止截断；audio126+SEP1+prompt256=383，总479，PAD17/EOS-SEP0，原causal/PAD可见/无attention mask、答案logits382..477的CE保持。

两完整epochs、GBS128=8GPU×micro4×GA4，FP32/无autocast/TF32off，每轮2132更新，总4264；末批28条GA1，八rank无补齐/无丢尾，每轮独立确定性打乱。前100真实更新warmup（沿用.1×max启动下限），随后分组cosine到各min。
gate+bias max6e-5/min6e-6，L11..14 max1.5e-5/min1.5e-6，L15 max5e-6/min1e-6。沿用AdamW/GradNormTracker/1e6应急阈值；循环偏置不weight decay。约每半epoch在1066/2132/3198/4264保存完整状态，keep4，严格数据/源码/环境/游标/命名optimizer库存恢复。
计算节点shared-first、单后台producer去重复制原音频，完成文件/字节/源stat核验后八rank在optimizer边界collective MIN切换到tmpfs，跨两轮复用；恢复重新stage。退出先停并reap producer再owner-token清理。资源pdgpu-5090/8GPU/32CPU/256G/1node，原镜像/mellow_c8204d8/Transformers4.54.1。

本地24/24 CPU测试无skip通过：真实小30层Llama eager/SDPA、零gate native30逐值对照、非零独立公式/全token偏置/单次L15/finalnorm、完整BPTT、479答案CE/推理前两logits/因果性、实际SoundFile/重采样/中心裁剪/短padding、封存S3+索引原字段不变/篡改拒绝、全池两轮8rank覆盖/尾28/LR/保存点、真实两轮trainer中途恢复最终权重逐值相同、完整checkpoint库存/状态/keep4、两进程Gloo GA4/GA1/空尾rank、Bash空格参数/单次模拟vc/失败不提交/producer生命周期。
本地真实官方18资产加载、454→459状态及17702786训练库存、383 native30逐值对照、真实CED/projector/LM479前向反向/三组AdamW、所有训练角色含两个gate/两个偏置有任务梯度且更新、冻结原状态逐值不变通过。实际音频输入为合成静音，不冒充远程生产数据。
最后统一新输出/index目录名称后，相关3项Bash提交/兼容入口回归再通过；模型与训练实现未改变。Python3.10语法/3个Bash入口、90参考文件SHA和其它4529既有tracked源码保持核验。Torch2.15CPU/Transformers4.54.1，torchaudio2.9仅测试进程关闭未用native扩展；沙箱依赖读取受限后获准离线CPU检查，生产代码不加兼容补丁。
报告audit_reports/mizar_s3_l11_14x3_residual_gate_validation.json，README含Git同步、远程CPU预检/正式提交/恢复/日志命令，sync_files与parent_sources/reference_dependencies记录交付依赖。新增/修改均在本地，未自动commit/push、远程GPU提交或读取生产音频；未验证八卡NCCL/显存/速度/收敛。
远程仓库根git pull --ff-only后，bash code/RSmol/run_mizar_s3_l11_14x3_residual_gate_5090.sh --preflight-only，再去掉该flag正式提交；旧入口同效。已有封存S3数据不重建，旧实验checkpoint不可用于本配方resume。主日志code/RSmol/log/mizar-s3-l11-14x3-gate.<时间>.JOB.log，最终formal/checkpoints/model--step-4264.ckpt。

以下原RM全部字节保留。

<!-- mizar_s3_l11_14x3_residual_gate_original_rm -->
## 2026-11-28：S3半轮全projector/LM微调step1066的MMAU、MMAR两项评测

按用户批准计划新增隔离 code/RSmol/mizar_s3_full_finetune_eval/ 与 run_mizar_s3_full_finetune_eval_4090.sh，仅MMAU test-mini1000和MMAR1000；原训练/数据准备/其它评测不改。
target.json固定 /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_final_s3_full_finetune_halfepoch_gbs128_3090/formal_20261128_194549346557872/formal/checkpoints/model--step-1066.ckpt；自动同run formal/runtime.json，不扫描latest。
CPU核验原route/schema/formal/合同SHA/完整源码SHA/过滤S3八来源计数及seal选择身份、272796池/136398半轮预算/8×4×4/1066步/num_epochs0.5/最终游标(0,1066)。
原生semantic_contract核对当前max5e-6/min1e-6/5%warmup配方；只恢复模型，允许已完成checkpoint评测，不创建/恢复optimizer/scheduler/训练RNG，不重新prepare训练数据。

完整454状态，原生30独立LM层各一次，无循环/gate/LoRA/新增参数。原官方release/构造资产审计后加载此次完整projector＋全LM含embedding/final norm/tied head。
strict names/shape/dtype/finite/tied、恢复后全部tensor逐值相等；按S3 parameter_role仅冻结CED等部分核对官方值与digest，projector/全LM必须保留训练后值。
全模型随后FP32/eval/frozen，每个完整解码forward审计30次顺序和final norm一次，无跨forward状态。
source_manifest固定Git f826bf9024138addaf5d2e3f8902b713d273fac2和codeSHA5059578543c1ea005bf6b0c8daf5adada696a1f560bd055a13dade60fc22767a；快照按repo目录覆盖训练包/release/外层入口/S3数据prepare依赖39份，逐文件SHA与原code_digest及实际transitive imports核验。

训练与评测输入明确分开：S3训练resample→mono→first20/prompt无EOS/answer96/总479保持在训练合同；此次评测沿此前统一mono→resample32k→center20、短音频右补零/题面空格EOS/greedy最多300。
独立eval_audio/audio_io/eval_text函数复制原评测数值行为，不误用S3训练data.fixed20或tokenize；原生成/音频pair/原官方scorer函数AST保持。
MMAU/MMAR各完整1000、原固定选项顺序/小写题面/raw生成原样交原官方scorer，不加仅字母指令或候选likelihood。
FP32/batch1/seed1234/无autocast/TF32off，10+10拼whole CED、每题音频只编码一次；PAD!/17/SEP-EOS0/prompt256/prefix383/首logit382，原因果PAD可见/attention_mask=None、无KV/逐token完整重算/argmax300/首EOS停/raw decode保持。
资源统一pdgpu-4090/1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8/Transformers4.54.1，无额外GPU smoke；训练3090不改变评测队列。
每次调用CPU预检一次，失败不vc；all单项vc失败继续另一项并整体非零。支持mmau/mmar/all、--check-args、--preflight-only。
输出同run eval/mizar_s3_full_finetune_eval_20261128_v1/{mmau,mmar}/model--step-1066；独立log/mizar_s3_full_finetune_eval/日志/submission报告。
固定checkpoint/runtime/源码/数据/scorer/协议与逐题prompt/audio输入指纹，相同单项命令仅补剩余题；坏完整行/冲突progress/错身份/不完整分母拒绝，未写完末行恢复。MMAU/MMAR重评分仍保留模型加载核验。

最终19/19本地CPU测试通过无skip。真实小30层Llama eager/SDPA与标准native逐值相等、30轨迹/final norm一次/无carry；实际原S3 Mellow/Decoder方法479与383/384同实际token下前两答案logits/argmax/未来因果性通过。
严格模型重载保留全mapper/LM/embedding/norm，冻结CED漂移/错库存/dtype/finite/tied拒绝；实际loader控制流官方资产/CUDA为明确CPU夹具。
真实本地release tokenizer对照原EOS/右截断/PAD与S3 noEOS差异；真实24秒双声道16k→mono32k中心20，与训练first20不同，路径/波形分支指纹一致及每题一次编码通过。
两项完整1000题runner/官方raw预测/评分分母/13题中断补987/坏行及冲突进度拒绝用明确合成模型/音频/parquet夹具；真实Git object、外层依赖篡改拒绝、真实Bash入口/空格参数/资源/CPU失败不提交通过，vc仅模拟。
Torch2.9CPU/Transformers4.54.1/torchaudio2.9CPU；沙箱依赖/Bash signal pipe受限后获准沙箱外离线验证，未用native扩展兼容仅测试进程，生产环境不改。
Python3.10/Bash入口与README命令/whitespace/Git可见性/既有tracked源码SHA和原RM字节保持核验；报告audit_reports/mizar_s3_full_finetune_eval_validation.json，README/sync_files/reference_dependencies给同步与两条提交命令。
本地Windows改核心源码经GitHub中转；未自动commit/push、远程提交GPU或读取生产checkpoint/音频；未验证远程454tensor/4090显存速度/正式分数。

以下原RM全部字节保留。

<!-- mizar_s3_full_finetune_eval_original_rm -->
## 2026-11-28：S3 半轮训练 max LR 调为5e-6、warmup调为5%

用户在远程gradient_norm失败后明确要求max_lr=5e-6、warm_up=5%；本轮仅修改这两项调度参数及相应提交预览/文档/测试。
code/RSmol/mizar_s3_full_finetune/contract.py统一mapper和全LM max LR5e-6，min LR保留1e-6，warmup比例.05；1066步实际训练round(1066*.05)=53步预热。
保留启动下限.1×max＝5e-7，第53个更新达到5e-6，随后cosine至最后真实更新1e-6；半轮136398样本/GBS128/尾批78/1066步/官方final初始化保持。
run_mizar_s3_full_finetune_3090.sh的check-args预览同步max_lr5e-6/warmup5pct/warmup_steps53；README说明从默认新输出启动，不以旧配方checkpoint续训。
既有source-probe容差修复、梯度有限性和1e6应急阈值/GradNormTracker不改；此次调LR和预热不能被记录为已定位或修复异常梯度的根因。
用户贴出的第二次远程作业job-179586008996083241740在gradient_norm失败：unscale后的裁剪前norm9788966912.0，裁剪系数4.3284911276202454e-10；该批optimizer.step前退出。
本地18/18 CPU测试无skip通过，覆盖生产尺寸53步warmup/峰值与末次LR、真实optimizer分组、实际trainer逐值恢复、两进程Gloo和Bash单次提交/预览/生命周期。
复制父文件SHA、Python3.10/Bash语法通过；Windows沙箱依赖权限失败后获准沙箱外本地CPU验证，未重新执行不受此配置改动影响的真实官方全模型检查，历史结果保留在报告previous_runs。
报告audit_reports/mizar_s3_full_finetune_validation.json记录本次新配方与源码身份；原RM所有字节保留。
经GitHub同步后远程仓库根执行bash code/RSmol/run_mizar_s3_full_finetune_3090.sh；使用默认全新目录，不传resume-checkpoint，已发布过滤数据无需重新准备。
未自动commit/push或提交GPU作业；新LR下远程梯度/收敛仍待正式作业结果。

<!-- mizar_s3_lr5e6_warmup5pct_original_rm -->
## 2026-11-28：修复 S3 正式训练 source_probes 跨长度 FP32 容差误拒绝

用户提供远程 job-179585004929361125311-jinwei-zhang-master-0 失败日志：rank0 source_probe 比较479与383/384前向的logits时触发assert_close，collective_run将错误广播八rank后退出，NCCL Destroy为后续清理。
12/49152个值超出原rtol1e-4/atol1e-5，报出的不匹配元素最大绝对差1.4748889952898026e-5；这是首次optimizer更新前的预检失败，staging复制进度不代表已训练。
判断为跨序列长度FP32数值比较的近零绝对容差过严；不同形状GEMM/SDPA舍入是合理解释，未在本地测量远程CUDA具体kernel，不能冒充GPU复现。
仅修改隔离mizar_s3_full_finetune/train.py探针：相对容差仍1e-4，绝对容差改1e-4；显式拒绝非有限/非FP32/不一致shape/超差，argmax仍要求完全一致。
同长度未来答案因果隔离仍逐值相同，native30/权重/数据映射/半轮预算/训练loss/LR/精度/optimizer/staging均保持。
新compare_probe_logits输出最大绝对误差/RMS/容差比/超差数及两侧argmax；每来源即时SOURCE_PROBE_PASS，同入config_audit.json，失败日志含比较位置与数值诊断。
新增4项故障回归：49152词表中12个约1.475e-5误差旧阈值拒绝而新阈值允许；更大误差仍拒绝；allclose范围内argmax翻转仍拒绝；NaN/Inf/shape/dtype拒绝与真实小Llama探针注入长度误差/未来泄漏覆盖。
本地18/18 CPU测试无skip通过，含eager/SDPA、实际trainer逐值恢复、真实双进程Gloo GA4/GA3与Bash生命周期；真实官方454状态加载、CED/projector/LM479前向反向/AdamW和冻结CED逐值保持再次通过。
Python3.10/Bash语法与复制父文件SHA核验通过；Windows沙箱再次阻止读取已有CPU依赖，获准沙箱外本地验证。报告audit_reports/mizar_s3_full_finetune_validation.json保留原验收历史并记录用户远程故障证据。
README说明重新提交：经GitHub同步后远程仓库根运行bash code/RSmol/run_mizar_s3_full_finetune_3090.sh，使用默认新输出，不传resume-checkpoint、不复用失败非空output。
已发布s3_full_filtered_v1不重建，源码身份更新会自动生成新CPU index并核验seal/映射/文本，无需重做原音频解码审计；该作业内tmpfs原字节复制会重新进行。
未自动commit/push或提交远程作业，修复后的八卡CUDA/NCCL与生产音频结果仍待用户重跑确认。

<!-- mizar_s3_probe_tolerance_fix_original_rm -->
## 2026-11-28：完整 Mizar 在过滤后 S3 池上训练 projector＋全 LM，半轮低 LR 隔离实现

用户提供远程真实 S3_DATASET_PASS：s3_full_filtered_v1 保留272796、排除17156；按此已完成数据准备继续实现训练，不重建过滤集。
新包 code/RSmol/mizar_s3_full_finetune/，新入口 run_mizar_s3_full_finetune_3090.sh；本地Windows改代码，GitHub中转，生产数据/权重/作业在远程Linux。
训练器/原字节后台staging/完整恢复从既有mizar_l14_17x3_strong_reason复制；标准models来自既有official CED训练副本，父路线和S3数据准备代码不改。
固定完整官方 models/Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt；18项release文件SHA、454 state entries/187628509 tensor elements严格核验并完整继承。
原生30层各执行一次，无循环/LoRA/gate/新增参数；完整mapper3365952＋全LM134515008＝137880960可训练，包含embedding/final norm/tied head；CED21418880冻结且始终eval。
以原S3 train.json metadata训练，通过同目录resolved_paths.tsv解析原filepath1；保留S3题面/选项/答案与修订gold，不回写S1答案。
严格池计数AVQA26481、AudioCaps49486、Clotho1991、CompA-R48045、LP-MusicCaps-MTT7871、MusicCaps631、SpeechCraft113975、TACOS24316。
CPU登录节点核验已有seal/输出SHA/选择覆盖/保留音频stat，再全池token审计和不可变index；不重解码/过滤/补抽，失败不调用vc。
全池272796行做seed1234全局permutation；0.5epoch预算136398唯一行，不生成子集manifest，不按来源采样、不做Q4选择。
8GPU×micro4×GA4＝GBS128；1066实际updates＝1065×128＋78；尾批rank为10/10/10/10/10/10/9/9，用GA3，不drop/pad重复。
max/min LR1e-5/1e-6统一作用mapper和全LM；3% round warmup32步、启动下限.1×max，cosine末次真实更新到min。
保留AdamW(.9,.999)/eps1e-8/WD.01且bias和低维不衰减，既有GradScaler/GradNormTracker；FP32、无autocast/TF32/KV/gradient checkpointing。
S3音频SoundFile→resample32k→mono→first20→右补零；两段10s进CED前重拼整20s，完整frontend，不复用S1中心裁剪或缓存特征。
S3 prompt小写固定256无EOS；answer小写加空格EOS固定96，无截断；audio126＋SEP1＋prompt256＝prefix383，总479，logits382..477做answer-only CE。
PAD既有!/17，EOS/SEP0；causal PAD可见，attention_mask=None；保持rank-local有效答案token均值→实际GA均值→active rank均值语义。
正式作业内8来源真实音频探针检查CE/30层轨迹、训练479与生成383/384的前两预测logits/argmax一致、未来答案因果隔离；探针保留RNG。
完整池原字节后台复制，共享路径立即训练，全部完成后8rank在optimizer边界统一切tmpfs；32GiB余量守卫，退出先stop/reap producer再按owner清理。
保存267/533/800/1066、保留4份；模型/optimizer named moments/scheduler/scaler/tracker/8rank RNG/样本游标与合同完整恢复，限原outer root、最新完整未完成checkpoint。
资源pdgpu-3090/8GPU/64CPU/256G/1node，沿用原镜像与mellow_c8204d8/Transformers4.54.1；单次formal提交，无额外GPU smoke。
默认输出 outputs/RSmol/mizar_final_s3_full_finetune_halfepoch_gbs128_3090/formal_<tag>/formal，最终checkpoints/model--step-1066.ckpt；以training_report.json PASS确认完成。
本地14/14 CPU回归无skip：真实小30层Llama eager/SDPA、479CE和梯度、音频重采样/first20、生产尺寸sampler和尾批、实际trainer恢复模型/moments/RNG逐值一致。
两个真实CPU Gloo进程验证GA4和GA3及不等microbatch大小；完整S3 seal/index用明确合成音频metadata夹具；真实Bash验证单vc/资源/含空格参数/预检失败不提交/producer回收。
真实官方完整权重CPU加载及真实CED/projector/LM合成静音479前向/反向/AdamW通过；mapper/全30层梯度非零，训练两role改变、冻结CED逐值不变。
本地全部289952参考S3候选文本审计通过，最长prompt128/answerEOS45、零截断；该参考检查不冒充远程过滤训练集运行。
Python3.10/Bash语法通过，38份复制父文件LF SHA一致；首轮tied-alias/mmap夹具失败修复后通过，沙箱依赖权限失败后获准本地CPU沙箱外验证。
报告 audit_reports/mizar_s3_full_finetune_validation.json 保留失败历史；README与sync_files提供精确Git同步/CPU预检/正式提交/原目录续训命令。
未读取远程生产音频、提交GPU作业或代为commit/push；CPU验证不代表CUDA/NCCL/3090显存吞吐、生产收敛或评测提升。

<!-- mizar_s3_full_finetune_original_rm -->
## 2026-11-28：S3完整候选池CPU审计、原音频映射与过滤manifest

用户确定以s3_candidates.json原metadata训练完整可用候选池，不采样、不做Q4选择；本轮仅实现第一阶段数据准备，不实现或提交训练。
新增独立code/RSmol/mizar_s3_data_prepare/与prepare_mizar_s3_data.sh；本地Windows改源码、GitHub中转，生产metadata/音频/过滤后数据留在远程Linux。
固定官方S3 SHA c4b1862f58148d2728dfad10ee8346974924badca6de6b82181ffe605225cc65与289952条：256077 strongAC直接答案+33875 AVQA，原字段/题面/答案/选项/顺序/路径均保留。
过滤后的train.json仍为原S3对象；audio_path_map.json/resolved_paths.tsv另外提供原filepath1到远程真实音频的精确映射，后续训练必须同时使用映射。
AVQA按原整数ID连接，核对选项顺序/零基gold、Sound或Both、YouTube ID及起始秒，四个VGG目录唯一WAV才保留；不按题目相似或模糊文件名猜测。
原标注缺ID时只允许复用完全相同S3 filepath1的已验证录音anchor，保留证据；标签/重复ID/同path录音冲突不能走回退，无法确认者明确排除、不补抽。
AudioMCQ按历史实际hybrid的strong直接答案成员身份/选项/录音名连接旧resolved_paths.tsv成功路径，SpeechCraft另查split，不改变旧映射。
本地参考全量检查发现43562条S3 AudioMCQ gold与S1不同；旧答案不参与录音连接、不覆盖S3，逐条证据与汇总保留差异，避免误过滤。
每唯一音频CPU SoundFile完整分块解码、检查空文件/NaN/Inf、记录原生float32波形SHA/时长/声道/采样率/静音；坏音频明确过滤，短或全零只统计，权限/依赖故障整体失败。
S3后续音频合同mono32k/first20右补零；不沿用S1中心裁剪，不重采样或改写音频、不构造CED特征/加载权重。
默认data/Mizar/s3_full_filtered_v1，输出train/selection/excluded/路径映射/逐音频审计/统计及manifest SHA seal；保留+排除恰覆盖全部输入，样本不重排。
输入/源码/decoder/音频库存身份、同输出核验复用、独占锁/同级building/fsync/no-replace发布/CloudStor兼容及失败诊断保持；无法复用时用新目录，不覆盖旧产物。
本地最终19/19 CPU回归通过无skip，真实合成WAV/SoundFile、完整prepare/filter/verify/reuse、错误匹配/答案/冲突/损坏拒绝及Bash入口（conda/python明确接口夹具）通过；Python3.10/Bash语法通过。
本地参考S3实际289952行结构通过，256077 AudioMCQ均与参考未过滤S1身份/选项/录音名匹配；AVQA参考31978标注，26842 ID/选项/gold一致、7033缺原ID，仅metadata证据不作为远程过滤配额。
Windows沙箱临时目录权限失败后获准沙箱外CPU验证；新增Bash夹具Windows PATH转换修正后全套通过，前轮失败保留验收报告previous_runs。
报告audit_reports/mizar_s3_data_prepare_validation.json；README/sync_files提供精确Git同步、CPU准备/核验和后续训练读取接口。
远程代码同步后仓库根执行bash code/RSmol/prepare_mizar_s3_data.sh；最终S3_DATASET_PASS及manifest.json才证明过滤数据发布成功。
未读取远程生产hybrid/TSV/WAV、未生成生产manifest、提交GPU或自动commit/push；实际保留N/生产音频齐备需服务器执行确认。

以下原RM全部字节保留。

## 2026-11-27：L10–14×3/A9 gate/三个bias/L15指定step2542的AU、AR两项评测

按用户批准计划新增隔离 code/RSmol/mizar_l10_14x3_eval/ 与 run_mizar_l10_14x3_eval_4090.sh，只做MMAU test-mini1000和MMAR1000，不提交ReasonAQA/MMSU或baseline。
target.json固定 /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_final_l10_14x3_strong_a9gate_bias3_l15_gbs128_5090/formal_20261127_171041273199107/formal/checkpoints/model--step-2542.ckpt，自动同run formal/runtime.json。
CPU核对step2542/原route/完整合同SHA/源码SHA/strong各源与直接答案CoT视图/8×4×4/1epoch及原游标。N与total动态从合同计算，不将原始strong上界当实测配额，不预设2542为最终步。
仅恢复模型，不创建/恢复optimizer/scheduler/训练RNG，合法中间与已完成游标均可评测，不重新prepare生产训练数据。

历史训练目录仍叫mizar_l9_12x3_strong_reason，实际route为mizar_final_l10_14x3_a9_gate_bias3_l15_strong_gbs128_v1。
source_manifest固定Git816b48e269c4e51235e8617892868eaa24a6cae9中30份Python/Shell/release文件SHA及code_digest fbe992cbb1a9bd1583f0ba6e38291946fe6dfebf82b8148be1f69bd7d1b2ce95；从匹配Git object建立独立内容快照并核对transitive import路径。
GPU按原loader完整继承官方454状态→仅一次注册gate2/bias矩阵1→strict覆盖457项训练状态，覆盖后不再次enable_training/enable_adapters，训练后的L10–15/gate/三bias完整保留。
严格检查names/shape/dtype/finite/tied embedding和冻结tensor逐值/digest；随后全模型FP32/eval/frozen。
原L1..9→(L10..14)x3→L15→L16..30，共40次block，A9取L9 raw audio126；后两轮A9+tanh(Linear(previous_audio))*previous_audio，先重构后全token加对应bias，非音频正常carry。
每个完整解码forward重新构建A9，审计40层轨迹/共享gate两次/三轮bias入口/final norm一次，无跨题状态。

复用原AU/AR完整1000题/固定原选项顺序/小写题面，raw生成原样交原官方scorer，不添加仅字母指令或候选likelihood。
保持FP32/batch1/seed1234/无autocast/TF32off、SoundFile/mono32k/fixed20中心裁20s右补零/10+10合回whole CED/每题音频编码一次。
原空格EOS后缀/prompt256/PAD17/SEP-EOS0/prefix383/首logit382，原因果PAD可见/attention_mask=None，无KV/逐token完整重算/argmax300/首EOS停止/raw decode。
资源原pdgpu-4090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8，训练队列5090不影响评测4090，无额外GPU smoke。
每次调用CPU admission一次，失败不vc；all提交两项且单vc失败继续另一项并整体非零。--check-args仅打印，--preflight-only仅CPU。
默认同run eval/mizar_l10_14x3_a9gate_bias3_l15_eval_20261127_v1/{mmau,mmar}/model--step-2542；独立log/mizar_l10_14x3_eval/日志与submission报告。
固定checkpoint/runtime/源码/数据/scorer/协议身份、实际逐题prompt和音频指纹，相同命令只补剩余题，坏完整行/冲突progress拒绝，未写完末行恢复，完整1000/无skip才评分。
MMAU/MMAR续评/重评分保留原模型加载核验；evaluation_report PASS与完整官方分母才表示评测完成，SUBMITTED不代表GPU PASS。

本地最终16/16 CPU测试通过无skip：真实小30层Llama eager/SDPA非零gate/bias独立公式及40执行/两gate/三bias/final norm、无carry；训练683/推理383首和第二答案logits/argmax/因果性通过。
真实模型严格重载/冻结漂移/坏状态拒绝、实际loader零适配初始化后覆盖非零已训练适配参数通过（官方资产和CUDA为明确CPU夹具）。
真实SoundFile16k双声道→mono32k/fixed20与AU/AR一次音频编码、真实Git object快照/篡改拒绝、真实Bash入口/空格参数/两项4090资源通过，vc仅模拟。
AU/AR完整各1000真实runner用明确模型/音频/parquet夹具，raw原样官方预测/1000分母、13题中断后987补齐/坏完整行/冲突进度及CPU失败不提交通过。
初轮夹具CoT计数超过原上界被正确拒绝，仅修正夹具计数，生产合同未放宽；最终全部重跑，失败历史保留。
Torch2.9CPU/Transformers4.54.1/torchaudio2.9CPU；沙箱依赖/Bash signal pipe受限后明确获准沙箱外离线验收，未用native扩展兼容仅测试进程。
Python3.10/Bash入口与README命令/Git可见性/whitespace/既有tracked文件SHA及原RM字节保持核验；报告audit_reports/mizar_l10_14x3_eval_validation.json，README/sync_files/reference_dependencies给同步和两条提交命令。
本地Windows改代码、GitHub中转；未自动commit/push或远程提交GPU，未验证生产checkpoint/音频/CUDA/4090显存速度或正式分数。

以下原RM全部字节保留。

<!-- mizar_l10_14x3_eval_original_rm -->
## 2026-11-27：原入口改L10–14×3/A9门控重构/三bias/训练L15，strongAC单轮分组LR

用户确认公式 A9+tanh(Linear(previous_audio))*previous_audio，门控两处共享，偏置为3个向量（非4个），并授权实现。
在原code/RSmol/run_mizar_l9_12x3_strong_reason_5090.sh及其现有包中修改，保留历史文件名；其它路线/评测/共享映射代码不改。
本地Windows改代码经GitHub同步；生产历史hybrid/音频/新manifest/输出在远程Linux。未自动commit/push或提交GPU作业。

完整官方Mizar final stage3_q4_seed20260905.ckpt原454状态继承CED/已训练projector/30层文本基座；18文件SHA/大小固定。
strict继承后才注册一个Linear(576,1)及loop_bias[3,576]，门控weight/bias与三个独立向量全零，新增2305参数/3状态，最终457状态。
原始1..9→(10..14)x3→15→16..30→final norm，40次block；第10..14五层共享三轮，L15单次且训练。
A9是L9原raw post-block前126音频token，位于b1前；prefix1..9冻结no_grad，bias与gate加入在prefix no_grad以外。
第一轮X1=H9+b1；后两轮先audio=A9+tanh(Linear(Yprev_audio))*Yprev_audio，other=Yprev_other，然后全部token加当前br。
gate条件取未加本轮偏置的上一轮音频输出；b1/b2/b3覆盖audio/SEP/prompt/answer/PAD，先重构后加bias。
零gate初始第二/三轮音频从A9+br开始，文本正常继承前一轮再加br；无直接额外SEP/text注入、无跨forward状态。
原final norm仅L30后一次；无KV/decoder checkpointing，三轮完整BPTT，冻结L16..30保留输入梯度。
只训练L10..14共17700480、L15共3540096、gate577+bias1728，总21242881；原冻结138059264参数与buffer/eval保持。

分组max/min：gate+三个bias=5e-5/5e-6；共享五层=1.5e-5/1.5e-6；L15=5e-6/1e-6。
前100个实际optimizer update warmup、第100步到各组max，后续各组独立cosine到最后真实update各自min，L15比0.2其余0.1分别处理。
保留参考warmup0.1max下限（生产total>100）；小型fixture才截为total-1。不再使用百分比warmup。
AdamW betas/eps/WD与原bias一维免decay保持，loop_bias虽存二维但作为bias免decay；optimizer/state/scheduler恢复逐组验证role/lr_group/min_lr/initial_lr/实际LR。
metrics增加lr_used_by_group/lr_next_by_group，config audit保留每个参数组名称/数目/两端LR。

CPU新manifest从旧实际训练 s1_stage1_hybrid_filtered.json（1477492行/各源旧计数校验）只保留audio_contribution=strong的AudioMCQ原行。
直接答案/额外CoT均保留原字段/答案/顺序，排除全部weak和756968 ReasonAQA，不抽样，不从原未过滤S1补回历史缺失引用。
实际strongN远程测量，原始S1上界325648不作为配额；各源/视图上界与仅strong/零weak/零Reason写入sealed manifest并校验。
仅选中strong音频stat/映射/staging，weak/Reason文件不检查；沿用旧hybrid audit成功原路径，现缺失/空/冲突报错不静默丢行或换文件。
默认data/Mizar/l10_14x3_strong_a9gate_bias3_v1，train/selection/resolved TSV/dataset_report/manifest四文件SHA seal与输入身份。
报告精确各源/直接答案CoT/strong数、排除weak/Reason数、唯一音频/字节数；每10万行及末尾映射每2万打印进度，原子no-replace/同身份幂等/失败诊断保持。
生产数据在远程，本地只实际生成验证合成小fixture；不能声称本地已生成生产manifest或已知过滤后N。

1epoch、8GPU×micro4×GA4=GBS128，总ceil(N/128)，真实尾批/空rank不丢行不padding重复，实际GA缩放与active-rank mean保持。
每0.25epoch后的首个完整update保存，最多最新4完整checkpoint；model/optimizer/scheduler/scaler/tracker/8rank RNG/样本游标完整恢复。
新route/model/data/LR身份拒绝旧x4/旧gate实验checkpoint跨配方resume；新目录不覆盖旧manifest/输出。
FP32/无autocast/TF32off、GradScaler/GradNormTracker、mono32k/fixed20中心裁20s右补零/在线CED、683token/原EOS-PAD/answer-only loss保持。
原队列pdgpu-5090/8GPU/32CPU/256G/单节点、镜像/conda/覆盖变量不变，无额外GPU smoke。
原入口--prepare-only生成/核验新manifest，普通命令ensure→CPU index→release/admission→单次vc，--check-args纯打印新配方及三组LR。
单producer stage选中strong去重原音频到/dev/shm/mizar_l10_14x3_strong_<token>，shared-first→完整文件/字节校验→八rank optimizer边界MIN切换。
退出先stop/wait再owner cleanup、失败阶段/rank/staging诊断保持，恢复重新staging。
新输出outputs/RSmol/mizar_final_l10_14x3_strong_a9gate_bias3_l15_gbs128_5090/formal_<tag>/formal；log/mizar-strong-l10-14x3.<tag>.<JOB>.log。

本地最终23项CPU回归全部通过无skip：真实小30层Llama eager/SDPA native30层对照、40调用/共享门控两次/三个bias顺序、零gate重启与文本carry、非零gate独立公式。
真实三轮BPTT、所有bias行/gate/L10..15与冻结后缀输入梯度、冻结state AdamW更新后不变、因果性；生产meta21242881参数通过。
实际strong-only manifest CLI/原路径/强弱Reason排除/错误历史-view-gold-缺映射拒绝/幂等seal与index；任意N分片与尾批/quarter点通过。
optimizer真实逐步LR核对100warmup/三组不同终点/L15比例0.2，checkpoint组身份与坏矩/冻结state/游标拒绝、最多保留4份通过。
真实trainer一epoch81行/6updates及中途完整恢复最终权重bitwise一致；DDP使用明确小模型/单进程夹具，正式训练同一更新路径。
另真实两进程CPU Gloo GA4/GA1以及空rank零任务梯度与独立参考更新一致；真实Bash prepare-only/CPU失败不提交/空格参数/资源/producer stop-reap-cleanup（flock/vc/torchrun模拟）通过。
已有完整官方18文件实际SHA/454继承→457状态，576维native30层383prefix bitwise对照、实际CED/projector静音fixture683token40调用/CE/反传、所有bias行任务梯度、AdamW冻结保持通过。
审计audit_reports/mizar_l10_14x3_strong_gate_bias_validation.json，原配方报告保留历史含义；README/sync_files/执行/提交/恢复/日志命令更新。
首轮探索测试因验证期间新增分组LR日志使源码SHA前后不一致，final reload正确拒绝；固定源码后最终全套重跑通过，未绕过身份校验。
测试Torch2.15CPU/Transformers4.54.1；既有torchaudio未用native扩展适配仅测试进程，生产不改环境。未验证远程音频齐备/CUDA/NCCL/5090显存吞吐或正式收敛。
以下原RM全部字节完整保留。

## 2026-11-27：完整Mizar连续三层窗口消融6～25，MMAU/MMAR各1000题，八卡3090

用户确认窗口步长1、起点6..25共20组，随后授权实现并指定8卡3090。
新增隔离code/RSmol/mizar_triplet_ablation/，入口run_mizar_mmau_triplet_ablation_8gpu_3090.sh和run_mizar_mmar_triplet_ablation_8gpu_3090.sh。
原单层消融/letters/cutoff/剪层等103份既有文件normalized-LF SHA保持，125份复用源码固定；未修改已有tracing或训练。
本地Windows仅改源码、经GitHub同步；生产模型/音频/缓存与正式输出仍在远程Linux。

每个任务完整1000题，先全30层baseline，然后依次[6,7,8],[7,8,9],...,[25,26,27]，共21组/21000题目决策，两个任务合计42000。
每个选中完整decoder block h_out=h_in，残差增量归零；实际路由其余27个原始模块，不清零hidden本身或只清attention/MLP。
各条件独立从完整原模块集合选择、无累计删层；前1..5和末28..30保护，原self_attn layer_idx/位置/RoPE/参数保持。
不重训、不转换或导出剪枝权重；音频/SEP/文本token全部保留，不静音、不使用tracing筛选子集。

严格原Mizar final stage3_q4_seed20260905.ckpt，原encoder/已训练projector/30独立LM；FP32源参数/BF16前向/FP32frontend和GPU log_softmax/TF32off。
原SoundFile/32k先resample再mono/first20右补零、compact lowercase+空格EOT后prompt256/PAD17可见、prefix383/首logit382保持，无KV/生成。
单次prefix前向读取各纯小写单字母loglikelihood、有效原slot argmax，MMAR真实选项数/空槽null/5未映射GT完整分母计错保持。
MMAU27子类映射perception331/semantic230/reasoning439；MMAR Signal43/Perception404/Semantic412/Cultural141保持。
完整源题单ID/原序/选项/GT/audio指纹保持，不重新抽样。

CPU manifest优先只读旧letters_eot1000；不存在则只读旧body1000转换；均无则调用旧builder仅返回数据写新路径，不在旧目录发布。
实际release tokenizer核对单普通字母token；新manifest保留每行源记录SHA和文件身份；存在但不匹配的旧manifest明确拒绝。
新输入data/mizar_{mmau,mmar}1000_triplet_inputs_v1/manifest.json，与旧题单/正式输出分离。
每rank固定global_index%8的125题，新独立BF16 prefix各题encoder/projector一次并跨21组复用，原子/fsync及身份检查保持。
八卡共同完成同一条件、合并精确1000题/落盘打印/barrier后切下一窗口；逐题续跑/partial-tail恢复/输出锁/错身份拒绝。
同作业内每卡首题对6/15/25三个窗口核对27层轨迹，与完整30层执行但三个block分别输出其输入的独立hook实现比较全词表logits逐值相同；恢复baseline保持。
每次真实前向hooks检查原层执行顺序/无cache；最终审计模型、runtime checks、125缓存库存、8rank各21条件完整覆盖。

资源pdgpu-3090/8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8/原Miniconda与RSMOL_CONDA_BASE覆盖。
两条入口各单次vc；默认输出outputs/RSmol/mizar_{mmau,mmar}_triplet06_25_letters_eot_bf16_8gpu3090_v1。
日志code/RSmol/log/mizar-triplet-{mmau,mmar}.<tag>.1.log；提交返回确切log_path/manifest/output/submission报告。
每组BASELINE_DONE/TRIPLET_DONE打印实际drop三层、总体/分组正确率与baseline差值/耗时。
输出逐题字母分数/配对改变、总体与各组accuracy/baseline百分点变化、新增正确/错误/预测变化数、并列排名、CSV/JSON。
窗口准确率及delta、三/四组曲线PNG/SVG；MMAR另四宫格absolute/delta，两任务共12图文件，横轴明确原起止层和步长1。
高acc排名表示该三层一起删去后保留性能较好，不把窗口联合掉分当单层贡献或单层掉分之和。
README及25份sync_files给出两个CPU manifest/两个3090提交/预览/续跑/日志/重画图命令，最终analysis_report PASS才表示完成。

本地15/15通过无跳过，另最终audit加强负例定向复验1项通过；报告audit_reports/mizar_triplet_ablation_validation.json。
真实30层小Llama eager/SDPA/BF16/383prefix全部20窗口、native baseline、原self_attn层号保持/参数不变/不累积/三窗口独立identity等价通过；另576维短prefix控制通过。
真实release tokenizer/本地2000标注核对MMAU27重复正文及三类，MMAR4空槽/5未映射/最多6槽及四层级；null分数不进入argmax。
真实125份BF16 prefix保存加载/每题一次编码/续用不重编码/错身份及篡改拒绝；音频encoder在缓存测试中为明确夹具，原SoundFile路径复用不改。
实际manifest build/ensure/load/源文件只读、body和isolated fallback、篡改拒绝通过。
完整42000决策finalizer/分组CSV/排名/paired变化/作图、8rank条件同步和续跑为明确合成模型与集体通信夹具；最终大缓存审计用明确合成内容。
实际最终audit读1000份库存/8rank报告通过，resealed少一个窗口报告20拒绝、正确21恢复、缓存字节篡改拒绝。
真实Bash三入口/conda激活夹具/两个3090单次vc资源和空格参数/mock vc参数链、Python3.10与whitespace通过，合成图布局目视检查。
Windows依赖/临时目录权限沿已有工具批准沙箱外CPU验证；测试报告不冒充生产Mizar/CUDA/3090显存速度或8卡Gloo通过。
未远程读取生产权重/音频或提交GPU作业、commit/push；以下RM既有全部字节完整保留。

## 2026-11-27：三个指定AudioMCQ四循环最终checkpoint的九项4090评测

按用户最新范围新增隔离 mizar_core4_eval/ 与 run_mizar_core4_eval_4090.sh，三个模型各 MMAU1000/MMAR1000/MMSU5000，共9项；不做ReasonAQA、不重跑官方baseline。
targets.json固定用户指定三个完整路径：L9–12 run formal_20261127_014210339558630（5090训练），L14–17 run formal_20261127_021300367682028、L19–22 run formal_20261127_021312627006100（3090训练），均formal/checkpoints/model--step-16890.ckpt。
别名l9_12x4/l14_17x4/l19_22x4；自动绑定同run formal/runtime.json，不扫描latest。all提交9项，单别名提交3项，单benchmark可续评。

原训练源目录仍保留x3_strong_reason历史文件名，当前合同为AudioMCQ-only/四循环/720524行/3epochs/16890步；最终游标(3,0)允许model-only评测，不创建/恢复optimizer/scheduler/训练RNG。
30物理层/42次执行、四轮完整hidden直传、原final norm仅一次；454状态无新增gate/anchor/injection/参数。
source_manifest固定Git 9575eafd0901c481fbd934cc90514f8b2554eaa3中三路线全部Python/Shell/release文件SHA及训练code_digest；只从匹配Git object建立独立内容校验快照，核对完整实际import路径。
GPU严格官方release构建CED/projector/LM后strict覆盖已训练完整状态，核验shape/dtype/finite/tied及冻结tensor逐值和digest，随后全模型eval/frozen，每次完整LM forward核验原生42次轨迹。

MMAU/MMAR原1000、固定选项原题面、小写、raw生成原样交原官方scorer；MMSU5000使用当前紧凑小写四槽/null保留及mmsu_answer_text_contains_v2/原官方汇总。
FP32/batch1/seed1234/无autocast/TF32off、mono32k/fixed20中心裁剪右补零/10+10合回whole CED、每题仅一次音频编码保持。
原EOS后缀/prompt256/PAD17/SEP-EOS0/prefix383/首logit382、原因果PAD可见/attention_mask=None、无KV/逐token完整重算/argmax300/首EOS停/raw decode保持。
资源统一原pdgpu-4090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8；无额外GPU smoke。CPU每模型预检一次，失败该模型三项不提交，其他模型继续；单vc失败继续后续并整体非零。
独立run/eval/mizar_core4_audiomcq_eval_20261127_v1/<task>/model--step-16890；身份/源码/数据/scorer固定，逐题输入指纹、续评和完整分母后评分。新benchmark入口拒绝坏完整raw/progress行及冲突事件，仅恢复未写完末行；旧评测不修改。
只读compare支持新三模型和已有official_mizar baseline，共有协议/数据/共享代码/逐题实际输入严格一致，分别记录42/30执行；不为旧三循环checkpoint冒用新身份。

最终本地20/20项CPU回归通过、无skip：真实小30层Llama eager/SDPA三路线42次执行/独立递推/无carry/final norm、训练683与推理383及第二答案对齐/因果性，训练值重载/冻结漂移/坏库存及合同拒绝。
实际loader控制流用明确微型模型/官方资产/CUDA夹具；真实SoundFile双声道16k解码/32k重采样/fixed20及三个实际生成适配器每题一次编码通过。
三组1000/1000/5000完整runner用明确合成模型/音频/parquet夹具，原始预测/实际MMSU官方scorer/完整分母、13题中断续评/坏行/比较基线30次及重复预测拒绝通过。
真实Git object/快照篡改拒绝、真实Bash入口和空格参数、九任务绑定/4090资源/CPU失败不提交/vc失败继续通过；vc仅模拟。
Torch2.9CPU/Transformers4.54.1/torchaudio2.9CPU；Windows沙箱依赖/signal-pipe权限受限后获准沙箱外离线验收，未用native扩展仅测试进程适配。初增负例误写异常类型，仅修正测试，全部验证历史保留。
Python3.10语法/Bash入口与README代码块/Git可同步性/whitespace通过；4218个既有tracked源码文件摘要保持，RM原622102字节保留。
报告audit_reports/mizar_core4_eval_validation.json；README/sync_files/reference_dependencies提供本地Git同步和远程all/分模型/单项/CPU预检/比较命令。
本地Windows只改核心代码、GitHub中转，生产权重/数据在远程Linux；未自动commit/push或实际提交GPU，未验证远程checkpoint/音频/CUDA/4090显存速度及正式分数。

以下原RM全部字节完整保留。

<!-- mizar_core4_eval_original_rm -->
## 2026-11-27：原L14–17入口改四轮纯循环，完整AudioMCQ三epoch，3090/64CPU

用户确认计划并指定pdgpu-3090/8GPU/64CPU/256G，原地更新 run_mizar_l14_17x3_strong_reason_5090.sh 及原包，保留历史文件名。
实际新route为 mizar_final_l14_17x4_audiomcq_gbs128_3epochs_v1；原L9–12参考实现/共享模型/已有评测不修改。
本地Windows改代码、GitHub中转，生产权重/音频/输出在远程Linux；未自动commit/push或提交GPU作业。

完整strict继承原Mizar final stage3_q4_seed20260905.ckpt的454项FP32状态，含原CED/已训练projector/30层LM；18个release文件大小/SHA继续固定。
1-based轨迹1..13,(14..17)x4,18..30，共30物理/42次block；四轮总共四次，每轮完整hidden直接输入下一轮。
仅14–17四层全部attention/MLP/norm训练，共14160384参数；其余145139456原参数/缓冲冻结eval，原454项无新增key。
无额外注入/门控/LoRA/router；前13层no_grad，冻结后缀保留输入梯度，完整四轮BPTT，无KV/decoder checkpointing，原final norm只一次。

对齐当前L9–12的完整历史AudioMCQ配方：720524行/epoch，ReasonAQA0，strong/weak/直接答案/CoT及原字段/顺序全部保留，不重抽样。
用户回传manifest reusing verified /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/Mizar/l9_12x4_audiomcq_only_v1；此为用户远程日志证据，本地未独立读远程数据。
新入口默认使用上述路径，prepare_manifest.py与当前L9–12逐字节相同，保持preparer SHA和原format/seal，存在即只读核验复用。
实际测试用原参考preparer发布小fixture，再由L14新入口复用，全目录字节保持；CLI/index/admission均保留内容身份校验，旧混合数据拒绝。
新CPU index绑定本路线源码及原dataset seal，独立cache；原历史hybrid/audit成功路径及缺失/空/冲突拒绝保持，Reason音频不参与。

8GPU×micro4×GA4=GBS128，3epochs，每epoch5630更新=5629完整128+12尾批；尾批前4rank各2条/后4rank各1条GA1，无drop或重复补齐。
总16890更新；max/minLR2e-5/2e-6，round全局3%warmup507，单条全局cosine最后真实更新到min，epoch不重启。
每四分之一epoch后首个完整update保存，共12点：1408/2815/4223/5630/7038/8445/9853/11260/12668/14075/15483/16890，保留最新4份。
AdamW betas(.9,.999)/eps1e-8/WD.01及低维bias免decay、FP32/无autocast/TF32off、GradScaler/GradNorm保持。
原fixed20中心裁剪/右补零/mono32k/10+10在线CED/projector、683位置/PAD17/EOS0/空格EOT截断和answer-only shifted CE/原归约保持。
每轮seed1234+epoch分片及完整覆盖检查，epoch内和边界均按真实游标恢复，完整model/optimizer moments/scheduler/scaler/tracker/8rank RNG保存恢复。
旧L14三循环checkpoint不能完整resume到新合同；新训练从官方final和step0新状态开始，新任务中断后才按本路线原runroot恢复。

保留原mellow_c8204d8/Transformers4.54.1/镜像和conda覆盖；实际vc参数pdgpu-3090/-c64/-m256G/-g8/-n1，单次formal，无额外GPU smoke。
默认output为 outputs/RSmol/mizar_final_l14_17x4_audiomcq_gbs128_3epochs_3090/formal_<tag>/formal/；log为mizar-l14-audiomcq-x4.<tag>.<JOB>.log。
新tmpfs /dev/shm/mizar_l14_17x4_mcq_<token>与生产路径守卫同步；共享盘立即训练/后台4workers复制/完整后8rank MIN边界切本地/先stop-reap再owner cleanup保持。
三epoch一次staging，恢复重新stage；最终formal/checkpoints/model--step-16890.ckpt，training_report PASS/3epochs/覆盖/最终重读及producer清理才表示完成。

本地24项CPU回归全部通过无skip：真实小30层Llama eager/SDPA的native单遍及独立42次对照、16次核心梯度/冻结后缀输入梯度/因果性，生产meta14160384参数。
真实trainer三epoch17行/6updates，分别从epoch内step1/step3和边界step2恢复，最终模型及AdamW moments逐值相同；错误旧route/moment/库存/冻结state拒绝。
真实2进程Gloo GA4/GA1与独立参考对照及空rank零任务梯度通过；720524行三轮8rank分片/尾批/507warmup/12保存点/保留4份通过。
真实Bash参数链验证3090/64CPU/8GPU/256G/1node和既有manifest路径；prepare-only/CPU失败不提交/空格参数/单vc/producer回收清理及实际tmpfs赋值守卫通过。
已有本地官方18文件SHA/454 strict加载、576维30层383prefix native bitwise对照、真实CED/projector合成静音683token四轮前向/反传/AdamW后冻结保持通过。
测试Torch2.15CPU/Transformers4.54.1，torchaudio2.9未用native扩展仅测试进程显式适配；Windows沙箱依赖权限获准沙箱外离线验收。
首次全局guard遇到并发L19–22文件删除/变化，其精确摘要单列concurrent_source_changes_x4.json；24项及完整官方CPU检查本身均通过，最终guard/语法定向复核通过，历史结果保留previous_runs。
source_guard_x4.json保留任务开始基线，source_guard.json及旧报告保留历史；并发L19–22改动完整保留，不由本任务修改或暂存。
报告 audit_reports/mizar_l14_17x4_audiomcq_3090_validation.json；未验证真实远程音频/CUDA/NCCL/3090显存吞吐或正式收敛。
README/sync_files已给本地精确Git清单、直接复用manifest的正式提交与完整恢复命令；原RM全部字节保留。

<!-- mizar_l14_17x4_audiomcq_original_rm -->
## 2026-11-27：L19–22原入口改为四循环、完整AudioMCQ三轮，3090/8GPU/64CPU/256G

按用户确认计划，原地修改 run_mizar_l19_22x3_strong_reason_5090.sh 及既有包，保留历史文件名。
实际资源 pdgpu-3090/8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8保持；无额外GPU smoke。
本地Windows代码经GitHub中转，正式数据/权重/输出位于远程Linux；未自动commit/push或提交正式GPU作业。

从官方Mizar final stage3_q4_seed20260905.ckpt重新初始化，18文件SHA/大小及454状态strict继承。
1..18→(19..22)x4→23..30，总42次block；四次是总执行次数，同四层共享Parameter。
仅19–22全部attention/MLP/norm训练，合计14160384；其余145139456冻结eval。
无anchor/audio_gate/额外注入/新增参数；原层内残差及gate_proj保持。前18层no_grad，四轮完整BPTT，冻结后缀保留输入梯度。
final norm仅最后一次，无KV/decoder checkpointing/跨forward状态；旧x3及其他路线checkpoint拒绝跨合同续训。

训练/数据对齐当前L9–12参考入口：全部720524历史AudioMCQ，strong/weak与直接答案/CoT全部原视图，ReasonAQA=0。
用户已回传manifest reusing verified，默认路径 /mnt/cloudstorfs/sjtu_home/jinwei.zhang/data/Mizar/l9_12x4_audiomcq_only_v1。
已有manifest走--verify-only，核验seal/各文件SHA大小/七来源配额，不重新扫描旧hybrid、不生成或改写数据。
prepare_manifest.py逐字节继承当前参考，preparer身份兼容；CPU index/release/admission通过后才单次vc正式提交。
本地未独立访问远程生产manifest；远程ready信息来自用户回传，真实音频完整性由远程实际检查。

8GPU×micro4×GA4=GBS128，3epochs×5630=16890updates；每轮完整5629步+12行尾批GA1，无drop或补齐重复。
max/minLR2e-5/2e-6，round全局3%warmup507，cosine跨epoch不重置；保留原AdamW/GradScaler/GradNormTracker。
每0.25epoch后首个完整update保存，共12点，最新4份；最终model--step-16890.ckpt。
完整恢复模型/optimizer/scheduler/scaler/tracker/8rank RNG及epoch内游标，epoch边界正确续下一轮。
FP32/无autocast/TF32off、mono32k/fixed20中心裁剪右补零/10+10在线CED/projector、683位置与answer-only CE保持。
训练/optimizer更新AST及LR/分片/保存数学与当前参考保持；23份其余Python文件逐字节相同。
新output/index/log/tmpfs均独立，mizar_final_l19_22x4_audiomcq_gbs128_3epochs_3090与/dev/shm/mizar_l19_22x4_mcq_<token>。
先shared立即训练，后台仅stage当前AudioMCQ，完整后8rank在optimizer边界共同切本地；三epoch复用，退出先stop/reap再owner cleanup。

本地21/21项CPU测试通过、无skip：真实小Llama eager/SDPA/native/独立42次递推、16次core输出梯度、冻结后缀梯度及参数保持。
真实trainer三轮17行/6update与epoch边界完整resume最终权重一致；720524三轮八rank分片/尾批/LR/保存数学通过。
真实两进程Gloo GA4/GA1/空rank零任务loss、完整checkpoint恢复/坏合同拒绝、manifest/index/只读复用、CPU admission通过。
实际Bash3090/64CPU单提交/quoted args/预检失败不提交/stop-reap-cleanup与实际tmpfs守卫通过（vc/torchrun为明确模拟）。
已有本地官方18文件SHA/454严格load、原576维30层383prefix native逐值一致、实际CED/projector合成静音683token四循环CPU前反向/AdamW后冻结保持通过。
测试Torch2.15CPU/Transformers4.54.1，torchaudio2.9未用native扩展仅测试进程兼容适配，生产无适配；获准沙箱外本地离线验收。
初轮功能/官方检查均通过，唯一隔离失败是另一会话并发删除L14旧previous_training.py；精确登记其before/after SHA后复验，历史报告保留previous_runs。
source_guard_x4保护4258份既有范围外文件及RM原字节；旧source_guard与旧x3报告保留，另一会话L14工作完整保留。
新报告 audit_reports/mizar_l19_22x4_audiomcq_validation.json，README/sync_files提供Git同步、正式提交、恢复与输出说明。
未验证远程CUDA/NCCL/3090显存吞吐或正式收敛，CPU结果不代表GPU PASS。旧三循环评测器未注册本四循环模型。
以下原RM全部字节完整保留。

<!-- mizar_l19_22x4_original_rm -->
## 2026-11-27：原入口改为完整AudioMCQ / L9–12纯循环四次 / 3epochs / LR2e-5

用户确认计划后在原 run_mizar_l9_12x3_strong_reason_5090.sh 和其既有包内原地修改；文件名保留，当前配方已为x4/AudioMCQ-only。
本地代码经GitHub中转，正式音频/旧hybrid/权重/输出在远程Linux；未自动commit/push或提交GPU作业。

新CPU manifest从原完整训练 s1_stage1_hybrid_filtered.json 的1477492原行中保留全部720524 AudioMCQ，删除756968 ReasonAQA。
AudioCaps113844、Clotho4798、MusicCaps3221、CompA-R249161、LP-MusicCaps-MTT19632、SpeechCraft287727、TACOS42141。
strong/weak、直接答案/CoT等全部历史视图/原字段/答案/顺序保持，不抽样、不只限strong，不从未过滤S1引回历史缺失引用。
复用原hybrid audit TSV exists成功路径，旧已用文件现缺失/空或映射冲突即失败，Reason音频不stat/staging；不改共享映射脚本或规则。
默认新数据 data/Mizar/l9_12x4_audiomcq_only_v1，train/selection/resolved TSV/dataset_report/manifest seal；绑定旧hybrid/TSV大小内容身份与preparer。
CPU不解码/复制/前向模型，每10万行打印扫描/保留/排除数，末尾映射每2万引用打印，失败保留building诊断，成功原子no-replace发布、同身份幂等复用。
旧strong+Reason数据与训练输出不覆盖。生产720524行manifest因远程原数据仅由用户远程运行CPU命令生成，本地只实际生成/验证明确小fixture。
入口新增--prepare-only先生成/核验新manifest不申请GPU；普通入口自动ensure manifest→CPU index→release/admission→单次vc。--check-args仍纯打印。

完整官方Mizar final原454状态继承CED/已训练projector/30层文本基座：1..8→(9..12)x4→13..30，42次block，四轮总共四次。
每轮完整输出直接为下一轮输入，删除A8捕获/残差注入/额外Linear/tanh/两条gate状态；原Llama MLP gate_proj保留。
仅共享9..12四层全部含norm参数训练，14160384参数；原冻结145139456参数及buffer/eval保持，冻结后缀保留输入梯度，完整四轮BPTT。
无KV/decoder checkpointing/跨forward隐状态，final norm仅最后一次。完整454状态无新增key，strict官方loader继续验证finite/FP32/tied。

8GPU×micro4×GA4=GBS128，3epochs，每轮5630步=5629完整128更新+12条尾批，尾批前4rank各2条/后4rank各1条GA1，无drop/padding重复。
总16890步，全局一条scheduler，maxLR2e-5/min2e-6、round总步数3%warmup507，epoch不重启，最后真实update到min。
保留原AdamW betas/eps/WD与一维bias免decay、FP32/无autocast/TF32off、GradScaler/GradNormTracker、fixed20/在线CED/projector/683位置/原文本与answer-only loss口径。
epoch每轮seed1234+epoch随机分片，按真实epoch内游标恢复；每轮边界先检查精确分片覆盖，再发布完整checkpoint；最终核验三轮所有(epochs,row)覆盖。
每0.25epoch后首个完整optimizer step保存：第一轮1408/2815/4223/5630，第二轮7038/8445/9853/11260，第三轮12668/14075/15483/16890。
共12保存点、最多最新4份；最终保留12668/14075/15483/16890，最终model--step-16890.ckpt。
完整checkpoint保存model/optimizer/scheduler/scaler/tracker/每卡RNG和下一个epoch/epoch内step；epoch边界恢复从下轮0步开始，LR不重置。
新route/model/data/recipe身份拒绝旧三轮门控checkpoint续训；保持原runroot/最新完整点/日志备份回退/源码环境数据身份检查。

pdgpu-5090/8GPU/32CPU/256G/1node、原镜像/conda/覆盖变量不变；无额外GPU smoke。
一次后台producer仅复制当前AudioMCQ去重原文件，先shared后complete八rank MIN边界切换本地，三轮复用本地；恢复重新stage。
新tmpfs前缀 /dev/shm/mizar_l9_12x4_mcq_<token>，先stop/reap再owner cleanup保持。
新输出 outputs/RSmol/mizar_final_l9_12x4_audiomcq_gbs128_3epochs_5090/formal_<tag>/formal；log/mizar-audiomcq-x4.<tag>.<JOB>.log。
metrics新增epoch/epoch_update/epoch_fraction，epochN_rankR覆盖JSON，最终PASS要求3epochs/16890updates/完整覆盖与最终重读一致。

本地17项最终回归通过无skip：真实30层小Llama eager/SDPA native一致、42次调用/完整输出直传/四轮BPTT/冻结/因果；生产meta14160384参数。
实际小fixture CPU manifest CLI/全强弱及CoT/Reason0/原路径/幂等seal/index及tamper拒绝；720524三轮八rank分片/尾批/不同shuffle/quarter保存与507warmup。
实际trainer.train三轮完整小模型17行/6updates与epoch1边界恢复，最终权重bitwise相同；完整checkpoint游标与最多保留4份通过。
真实2进程CPU Gloo的GA4/GA1与独立参考更新一致；真实Bash prepare-only/CPU失败不提交/空格参数链/单vc和stop-reap-cleanup通过（flock/vc/torchrun明确模拟）。
已有官方18文件实际SHA/454严格load、原576维30层383prefix native bitwise对照、实际CED/projector合成静音683token四轮前向/反传/AdamW后冻结保持通过。
审计 audit_reports/mizar_l9_12x4_audiomcq_validation.json；旧报告保留历史配方。测试Torch2.15CPU/Transformers4.54.1，显式仅测试torchaudio未用native扩展适配沿用。
初轮两处测试夹具问题（误将Llama gate_proj判为新增gate、optimizer/model实例不配对）修复后最终回归通过，无生产参数因此改动。
未验证远程生产hybrid音频齐备、CUDA/NCCL/5090显存吞吐或正式收敛。README/sync_files/提交/恢复命令更新。
以下原RM全部字节完整保留。

## 2026-11-26：原始 Mizar baseline 与 L9–12/L14–17/L19–22 三循环 checkpoint 的四项4090评测

按用户确认计划新增隔离 code/RSmol/mizar_core3_eval/ 与 run_mizar_core3_eval_4090.sh。
四模型各 ReasonAQA5000/MMAU test-mini/MMAR/MMSU，共16项；先独立提交官方baseline，
三个训练产物由 --checkpoint 显式传入，不猜最终路径/步数、不扫描latest。
prepare_mizar_l9_12x3_strong_reason.sh 是训练数据准备入口，不是第四个训练模型，无需为评测重做prepare。

baseline严格复用官方final release loader，默认 models/Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt，
完整30层单遍及已训练CED/projector/LM；18文件release大小/SHA在远程CPU admission核验。
三训练目标直接使用各自未修改模型：L9–12保留A8 anchor/已训练共享gate，456状态；
L14–17与L19–22无额外注入，各454状态，30物理层/38次执行，全参数strict覆盖后冻结eval。
CPU核对同run runtime/route/contract/source、动态geometry及完整中间/最终游标；
GPU再查所有张量shape/dtype/finite/tied及全部冻结状态与官方来源逐值一致。
不套用训练resume已完成拒绝，不创建/恢复optimizer、scheduler或训练RNG。
实际L14–17合同为 mizar_final_l14_17x3_strong_reason_gbs128_v2_previous_training，
其 added_injection/gate/added_parameters 字段与L19–22不同，按各路线原semantic_contract核验，不能猜字段。

Reason复用原seed1234固定5000manifest及完整答案exact；MMAU/MMAR各原1000、原始生成直接交原官方scorer；
MMSU原5000、最新紧凑全小写四槽/null保持、原mmsu_answer_text_contains_v2及官方汇总。
FP32/eval/batch1/seed1234/无autocast/TF32off，mono32k/fixed20中心裁剪右补零/10+10/whole CED；
原EOS后缀、prompt256、PAD17/SEP-EOS0/prefix383/首logit382，原因果可见PAD、无KV、
逐token完整重算/argmax300/首EOS停止与raw decode保持；每题音频编码一次。
每完整forward按30/38真实轨迹审计，三循环状态及A8每次重建，不跨题/生成forward持久化。

source_manifest固定三路线全部Python/Shell及release manifest，CPU预检制作内容校验的不可变快照；
可显式 --source-revision 从匹配Git object读取，不切分支、不放宽源码；完整import图核对实际快照路径。
独立CPU预检每模型一次、失败四项均不申请GPU，单vc失败继续其余项并整体非零。
全部pdgpu-4090/1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8及conda覆盖，无新增GPU smoke。
模型/任务/checkpoint输出隔离，同身份逐题持久化/剩余题续跑、坏完整行拒绝和完整覆盖后评分保持。
新compare核对共同数据/协议/共享代码/完整分母与原始预测，比较实际逐题输入指纹，记录30/38执行。

最终本地23/23 CPU回归通过，无skip。真实30层小Llama eager/SDPA三路线38次执行与独立递推、
训练后gate/state保持、383/683首/第二答案对齐与因果性、严格状态/冻结漂移拒绝通过。
实际加载控制流使用真实微型模型和明确生产资产/CUDA夹具，三路线strict覆盖后值保持；
原30层native baseline、真实旧baseline prefix接口及四模型四个实际生成适配器/每题一次编码通过。
真实SoundFile双声道16k解码/32k重采样/fixed20通过；四组5000/1000/1000/5000完整尺寸流程、
完整答案/原MMSU scorer/原始官方预测、13题中断后补齐及损坏/输入指纹差异拒绝为明确合成夹具。
真实Git HEAD源码读取/快照篡改拒绝、Bash入口/空格参数、16计划/4090资源/短job/预检失败不提交及vc失败继续通过。
初轮合同手写字段误配L14–17及漏审计元字段已修正为原合同生成器/明确属性；新增CUDA夹具种子接口遗漏已修正，
所有失败和定向复验保留validation_runs，最后完整23项复验通过；原训练/旧评测未为这些问题改动。
本地Torch2.9 CPU/Transformers4.54.1/torchaudio2.9，未用音频native扩展仅测试进程适配，生产无适配。
Windows沙箱临时目录/Bash signal pipe权限阻止后，获准沙箱外本地离线验收。
未读取远程生产权重/音频，未提交真实GPU作业或commit/push，CPU结果不代表CUDA/4090显存吞吐或实际分数PASS。

验收 audit_reports/mizar_core3_eval_validation.json；完整提交/单项/预览/CPU预检/恢复/日志/比较与精确Git命令见新包README。
28份交付见sync_files.txt，194项既有依赖见reference_dependencies.txt，需随GitHub代码同步已存在。
本次仅前置本条，以下RM既有全部字节完整保留。

## 2026-11-26：原始Mizar L19–22共享三轮，仅四层训练、无额外注入

按用户确认计划，从L9–12完整复制隔离code/RSmol/mizar_l19_22x3_strong_reason/，新增run_mizar_l19_22x3_strong_reason_5090.sh。
本地Windows改代码、GitHub中转，正式权重/音频/输出仍在远程Linux；未代为commit/push、连接远程资产或提交GPU作业。
任务开始4116份既有Python/Shell/JSON/Markdown的normalized-LF基线保持；RM原文完整保留。
工作期间另一会话前置L14–17记录，已在source_guard登记其精确前缀SHA并完整保留，未修改该路线。

完整严格继承官方Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt的454状态及已训练CED/projector/全部30层LM，18个release文件SHA/大小校验保持。
原始1-based轨迹1..18,(19..22)x3,23..30，共30物理层/38次block；同一组四层参数共享三轮，完整683位置。
仅19–22全部attention/MLP/层内norm可训练，每层3540096，合计14160384；其余145139456冻结eval，embedding/head保持绑定。
移除A8/anchor、共享audio_gate及循环间额外残差，不新增模型参数，state_dict恰为原454项。
前18层no_grad；三轮完整BPTT不detach；冻结后缀23–30、最终norm/head保留输入梯度，final norm仅第30层后一次。
无跨forward隐藏状态、KV或decoder gradient checkpointing；正常Transformer层内残差保留。

默认复用原data/Mizar/l9_12x3_strong_reason_v1封存数据与旧训练成员修复，数据格式/成员/顺序/原音频路径/CoT不改，不重抽题。
旧未使用才过滤、旧使用复用audit路径且失效拒绝；保留strong视图N配ReasonAQA N，总2N，实际N仍由远程prepare确认。
独立CPU index绑定本路线源码与原dataset seal；26份数据/加载/检查点等文件逐字节继承，完整train/optimizer_update与LR/分片数学AST保持。
原8GPU×micro4×GA4=最大GBS128、1epoch、ceil(2N/128)更新，动态尾批/空rank、无drop/补齐重复保持。
原AdamW max/min1e-4/1e-5、betas(.9,.999)/eps1e-8/WD.01与低维免decay、round5%warmup/cosine最后真实更新到min、GradScaler/GradNorm保持。
FP32/无autocast/TF32off；fixed20中心截20s/右补零/mono32k/10+10在线CED，126+1+256+300=683、PAD17/EOS0、原EOT截断和answer-only shifted CE保持。
每卡micro有效token mean→实际GA mean→活跃rank mean，空rank零任务损失仅通信；原seed及精确恢复分片保持。

pdgpu-5090/8GPU/32CPU/256G/1node，原镜像/mellow_c8204d8/Transformers4.54.1和conda覆盖，直接单次formal，无额外GPU smoke。
独立output/log/index/tmpfs及route身份；/dev/shm/mizar_l19_22x3_sr_<token>与真实路径守卫一致，先stop/reap producer再owner/token清理。
共享盘立即训练、后台4workers复制、完整文件/字节校验后optimizer边界8rank MIN共同切本地；恢复重新staging。
每500及真实最后步完整保存、保留3份；同本路线同源码/资产/数据/环境/配方在原run root完整恢复，旧L9–12及其他路线拒绝。
完整模型/具名AdamW moments/scheduler/scaler/tracker/8rank RNG/数据游标、日志备份回退、最终checkpoint重读及PASS完成判定保持。

最终本地28/28 CPU回归通过、无skip：真实小30层Llama eager/SDPA的native单遍、独立38次纯循环、三轮直接衔接、12次core输出任务梯度与冻结后缀输入梯度/因果性。
真实两进程Gloo GA4/尾GA1及空rank零任务梯度对照、完整AdamW恢复下一更新逐值一致、错旧route/额外gate库存/nonfinite/frozen漂移拒绝通过。
真实fixture manifest CLI/历史成员与等量/任意尾批/封存index幂等及篡改拒绝、实际CPU admission/旧路线拒绝、Bash单次提交/空格参数/生命周期与真实tmpfs赋值及owner清理守卫通过。
已有本地官方18文件SHA/454严格继承、原576维30层383prefix native逐值一致、真实CED/projector+683token静音CPU前反向/AdamW后冻结状态不变通过。
首轮一项新增断言误匹配标准MLP gate_proj已修正；次轮26项及官方模型通过，RM并发前置触发守卫，登记精确并发记录后最终完整28项及官方复验通过。
报告保留previous_runs及原因；生产代码未因这些测试/并发问题改变。Windows沙箱依赖/Bash权限获准沙箱外离线验收。
32份Python3.10语法、2Shell/4README Bash块、44份交付/34项既有准备依赖的Git可见性及新增文件whitespace通过。
测试Torch2.15 CPU/Transformers4.54.1，torchaudio2.9未用native扩展仅测试进程明确适配；生产代码无适配。
未验证远程真实音频齐备、CUDA/NCCL/5090显存吞吐或收敛，不将CPU结果写为GPU PASS。
报告audit_reports/mizar_l19_22x3_strong_reason_validation.json；完整Git同步、数据复用、正式提交/恢复和输出说明见新包README.md/sync_files.txt。
GitHub同步后，远程仓库根执行bash code/RSmol/run_mizar_l19_22x3_strong_reason_5090.sh；若原数据未成功prepare，先执行原prepare_mizar_l9_12x3_strong_reason.sh。
以下原RM全部字节完整保留。

<!-- mizar_l19_22x3_original_rm -->
## 2026-11-26：原始Mizar L14–17共享三轮，仅四层训练、无额外注入

按用户确认方案复制隔离 code/RSmol/mizar_l14_17x3_strong_reason/，新增 run_mizar_l14_17x3_strong_reason_5090.sh。
原L9–12训练/准备/测试/报告及本任务开始3950份tracked Python/Shell/JSON/RM的normalized-LF SHA保持；RM仅前置本条，原全部字节保留。
本地Windows改代码、GitHub中转，生产权重/音频/输出仍在远程Linux；未代为commit/push或提交GPU作业。

完整严格继承原Mizar final stage3_q4_seed20260905.ckpt的454项状态及已训练CED/projector/全部30层LM；18个release文件SHA/大小固定。
原始1-based层轨迹1..13,(14..17)x3,18..30，共30物理/38次block执行；四层共享一份参数、完整683位置与三轮BPTT。
只训练14–17全部attention/MLP/norm，每层3540096、合计14160384参数；其余145139456冻结eval。
彻底移除原A8捕获/共享audio_gate/两次音频残差注入，不新增模块或参数，state_dict恰为原454项。
前13层no_grad；冻结后缀18–30及最终norm/head保留输入梯度；三轮不detach、无KV/decoder checkpointing，final norm只在30层后一次。

数据准备及数据/音频/loss/optimizer更新循环逐字节或AST保持；默认只读复用原l9_12x3_strong_reason_v1目录及v2 sealed manifest。
旧训练未使用才过滤/已使用复用旧audit路径/失效拒绝规则保持；实际strong视图N配ReasonAQA N，总2N，不能把218引用当QA行数相减。
新CPU index绑定本路线源码和原dataset seal，独立cache；未访问远程旧hybrid/音频，不猜实际N。
8GPU×micro4×GA4=最大GBS128，完整1epoch、ceil(2N/128)真实更新，任意尾批/空rank、无drop或重复保持。
原1e-4/1e-5、round5%warmup/cosine最后更新到min、AdamW(.9,.999)/eps1e-8/WD.01与低维免decay、GradScaler/GradNorm保持。
FP32/无autocast/TF32off；fixed20中心截取/右补零/mono32k/10+10在线CED；126+1+256+300=683，PAD17/EOS0、原EOT截断及answer-only shifted CE保持。
每卡micro有效token mean→实际GA mean→活跃rank mean；空rank零任务损失只参加通信，原固定seed和分片保持。

pdgpu-5090/8GPU/32CPU/256G/1node、原镜像/mellow_c8204d8/Transformers4.54.1与conda覆盖保持。
单次vc formal，无额外GPU smoke；CPU seal/index/release/resume校验失败不提交。
独立output/log/index/tmpfs身份；/dev/shm/mizar_l14_17x3_sr_<token>与真实路径守卫同时更新，先stop/reap producer后按owner/token清理。
共享盘立即训练/后台4workers复制/optimizer边界8rank MIN共同切本地保持；恢复重建staging。
每500步及真实最后一步完整保存、保留3份；同本路线源码/模型/数据/环境/配方在原run-root完整resume，旧L9–12及其他路线拒绝。
模型/具名optimizer moments/scheduler/scaler/tracker/8rank RNG/游标、metrics备份恢复和最终checkpoint重读及PASS完成检查保持。

最终本地29/29 CPU回归通过、无skip：真实30层小Llama eager/SDPA的native单遍及独立38次纯循环对照，三轮全位置直接衔接、12次核心梯度及冻结后缀输入梯度/因果性。
真实2进程Gloo GA4/尾GA1与空rank零任务梯度对照、完整AdamW恢复下一步逐值一致、错旧route/库存/非有限/冻结state拒绝通过。
真实fixture manifest CLI/历史成员过滤/动态等量/任意尾批覆盖与恢复、seal/index篡改拒绝、Bash单次提交/空格参数/生命周期、实际tmpfs赋值与生产清理守卫通过。
已有本地完整官方18文件SHA/454继承、576维原30层383prefix native逐值一致、真实CED/projector+683token静音前向/反传/AdamW后冻结状态保持通过。
初轮新增POSIX测试夹具read_text漏接encoding参数，一项ERROR；修正夹具后完整29项及官方检查复验通过，历史失败保留previous_runs，生产代码不因此变动。
Torch2.15 CPU/Transformers4.54.1，已有torchaudio2.9未用native扩展仅测试进程适配；Windows沙箱依赖权限获准沙箱外离线验收。
报告audit_reports/mizar_l14_17x3_strong_reason_validation.json；实际生产音频/CUDA/NCCL/5090显存吞吐/收敛仍待远程，不将CPU结果写为GPU PASS。
代码、精确Git同步清单、数据复用、正式提交/完整恢复及输出位置见新包README.md和sync_files.txt。
GitHub同步后远程仓库根执行 bash code/RSmol/run_mizar_l14_17x3_strong_reason_5090.sh。
以下原RM全部字节完整保留。

<!-- mizar_l14_17x3_original_rm -->
## 2026-11-26：L9–12训练manifest的218个未解析引用，按旧训练使用证据过滤并动态配额

远程CPU prepare报218个不同音频引用未解析，不是218条训练行：202 AudioCaps候选文件缺失、15 MusicCaps旧S2记录不可用、1 Clotho basename歧义。
preparing rule日志是正常初始化；此次尚未提交GPU。不能根据这些摘要声称所有文件物理不存在或旧训练全部未用过。
用户确认条件：旧完整AudioMCQ训练也没用过的直接过滤，用过的按以前路径；保持ReasonAQA与实际strongAC视图等量。
参考完整训练入口确实使用 s1_stage1_hybrid_filtered.json（1477492行）及原hybrid audit TSV，而初版从1477976原S1取全部strong，遗漏历史筛选成员核对。

新增隔离 previous_training.py，CPU读取旧hybrid并核对参考配方各源计数；强制所有旧使用引用有exists audit，记录原manifest SHA及原始完整strong行多重集合SHA。
原始S1仍固定release SHA/1477976总量/756968 Reason候选/原strong视图上限；只保留旧训练使用的完整原strong行，原字段/直接答案/CoT保持。
仅证明旧训练未使用的行可过滤；相同引用旧训练用过而strong行变化/缺失则拒绝，避免把历史输入不一致伪装为可过滤。
旧用过音频必须复用旧audit成功路径；路径现在失效/空文件仍报错，不猜文件、换音频或静默删除。原有audit脚本/JSON映射及所有其它训练路线不修改。
新增 excluded_strong_rows.jsonl 保留逐行原索引/ID/视图/原行SHA/raw引用/旧未使用证据与原audit记录；报告直接/CoT过滤数与唯一引用数。
manifest schema v2绑定原始及旧训练来源、动态source/view配额、五文件SHA；旧失败building目录保留，不需清理即可重跑。
设保留strong视图N，Reason无放回采N，总2N；保留seed1234/canonical原录音轮转尽量多样，实际N须远程读取旧manifest得出，不凭218直接相减。
CPU日志 PREVIOUS_TRAINING_COUNTS/RETAINED_DATASET_COUNTS 输出精确配额；index/训练合同/checkpoint总步数/warmup/保存最后一步均按sealed真实行数派生。
去除固定325648/651296/5089在当前生产配额与完成判定中的限制；这些数保留为原始元数据上界与旧版回归参照。
8GPU×micro4×GA4=最大GBS128、1epoch、max1e-4/min1e-5及模型架构保持；尾批支持每卡1..4条及空rank，无sampler padding/drop。
空rank只用零损失上下文参加相同DDP通信，不计样本消费/任务梯度；真实非空rank的micro loss均值→实际GA均值，完整batch行为不变。
balanced连续分片/精确恢复覆盖所有真实行；最后LR到min。index key新增dataset seal，防同正文/不同历史筛选证据复用缓存。
路由身份v2_previous_training，旧配方不跨版本resume；本次CPU失败尚无新GPU训练，可直接重新生成manifest后新目录训练。

本地最终26项CPU回归全部通过无skip：原20项+旧成员过滤/等量、旧路径复用及失效拒绝、坏history/audit/变化行拒绝、动态配额/任意尾批覆盖与恢复、真实两进程Gloo空rank零任务梯度对照。
最终cache seal key补充后定向复跑实际CLI/manifest发布/幂等/index篡改拒绝与不同seal重建，1项通过，是已有用例加强而非新增独立用例。
第一次新增history测试揭示CoT为0时Counter与缺key字典比较问题，已按两种视图显式归零修复后最终26项通过。
当前报告 audit_reports/mizar_l9_12x3_previous_training_fix_validation.json；初版完整官方模型验证报告保留，模型/loader本次未改。
测试Torch2.15 CPU/Transformers4.54.1，沿用明确音频测试适配；未访问远程旧manifest/音频，实际保留数与218引用旧成员身份由远程新版prepare确认。
README/sync_files/执行及提交命令已更新；不自动commit/push或提交GPU。以下原RM全部字节保留。

## 2026-11-26：原始 Mizar L9–12共享三轮 + 零初始化音频门控，strongAC/ReasonAQA，GBS128

用户确认后实现隔离 code/RSmol/mizar_l9_12x3_strong_reason/，新增 prepare_mizar_l9_12x3_strong_reason.sh 与 run_mizar_l9_12x3_strong_reason_5090.sh。
本地改代码、GitHub中转，正式数据/权重/输出在远程Linux；未自动commit/push、连接远程音频或提交GPU作业。
原有4231份代码/测试/RM基线normalized-LF SHA校验保持；RM仅前置本记录，原全部字节保持。

完整严格继承 models/Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt 的454状态，包括已训练CED/projector/全部30层文本基座。
18个官方release文件SHA/大小固定，454源状态加载完才新增门控，不混用旧recursive checkpoint或随机projector。
原始1..8、(9..12)x3、13..30，共38次block；四层共享参数和两次共享Linear(576,1)，weight/bias全0初始化。
A8为第8层raw post-block音频前126位置；第2/3轮前 H_audio += tanh(Linear(H_audio))*A8，条件取前一轮音频输出，注入下一轮输入。
SEP/text不直接加残差，final norm仅第30层后一次；无跨forward状态、无KV/decoder checkpointing，三轮完整BPTT。
仅四层全部参数含norm和577门控参数可训练，总14,160,961；其余145,139,456原参数冻结且eval，冻结后缀保留输入梯度。

CPU manifest从原始S1 1,477,976行开始，强制原始release SHA，拒绝旧filtered S1。
strongAC直接答案257,892 + 额外CoT 67,756 =325,648；ReasonAQA单原始音频候选756,968，固定无放回抽325,648，总651,296。
Reason按canonical resolved原录音分组，seed1234打乱组内QA并逐轮打乱活跃录音组、每组每轮一个QA，尽量覆盖不同录音。
历史filepath2只是处理后第二chunk；只有显式第二原录音才算多音频。保留完整原字段/答案/两个strong视图。
复用原hybrid audit TSV与原audit脚本/S2 hybrid mapping fallback；任一候选原音频缺失/空/歧义或配额不符即停止，不丢行、不补weak。
train.jsonl、selection.jsonl溯源、resolved_paths.tsv、dataset_report.json与SHA seal；tokenizer实际审计直接答案/CoT截断及EOS。
独占准备锁、同级临时目录、no-replace整体发布、相同输入幂等复用；失败保存unresolved_audio/failure诊断。

一完整epoch，8GPU x micro4 x GA4=GBS128；5088个128更新+最后32条/每卡4条GA1，共5089次更新，无drop/补齐重复。
AdamW全训练参数max1e-4/min1e-5，原betas/eps/WD及bias/一维免decay，warmup254，cosine最后真实更新到min。
保留FP32/无autocast/TF32off、GradScaler/GradNormTracker；原fixed20中心截20s/右补零/mono32k，在线CED/projector。
126audio+SEP1+prompt256+answer300=683，PAD17/EOS0、空格EOT后截断、不补回EOS、PAD可见因果注意力、answer-only shifted CE。
每卡micro有效token mean→实际GA mean→DDP mean，尾批独立缩放。

提交前CPU seal/index/完整release/resume身份校验，失败不提交；正式单次vc，pdgpu-5090/8GPU/32CPU/256G/1node，原镜像及mellow_c8204d8。
原conda路径与RSMOL_CONDA_BASE/MELLOW_CONDA_BASE覆盖，要求Transformers4.54.1，不改共享环境，无独立GPU smoke。
单后台producer仅复制本manifest去重原音频到 /dev/shm/mizar_l9_12x3_sr_<token>；先读共享盘，完整文件/字节校验后八rank在optimizer边界MIN集合切换本地。
检查producer/心跳/错误/容量；退出先stop/wait回收producer再按root/token清理。恢复重新staging。
每500步及5089完整保存，保留3份；full resume严格同源码/数据/模型/环境/recipe/命名optimizer moments/游标/RNG/scaler/tracker。
恢复保持原外层run root，拒绝比所选更新的完整checkpoint；日志较新行/partial tail原样备份后回退，损坏完整行拒绝。
逐角色任务梯度/冻结state、真实source probes、确定性完整分片消费、final checkpoint重读与PASS训练报告；rank/shell/staging失败诊断保留。

本地20项最终测试通过、无skip：真实小30层Llama eager/SDPA、单遍native一致、38次调用、注入数学/位置/共享、因果性、完整BPTT/冻结保持。
实际2进程CPU Gloo的GA4/GA1与独立单进程平均梯度更新对照通过，完整checkpoint恢复下一步bitwise一致，坏moment/optimizer/scheduler/frozen state拒绝。
实际小fixture manifest CLI原子发布/幂等/immutable index与seal篡改拒绝；shared-first完整切换/失败检查、真实Bash参数及成功/训练失败/配置失败stop-reap-cleanup时序通过。
本地完整原始S1实际抽样核验651296精确各源配额；以raw路径分组覆盖全部53,673录音组，远程仍须canonical resolved路径重分组，不声称声学去重。
本地已有官方完整18文件SHA/454继承和原576维30层383prefix native bitwise对照通过；真实CED/projector+683token静音fixture前向/反传/AdamW后所有冻结状态不变。
审计 audit_reports/mizar_l9_12x3_strong_reason_validation.json；代码/执行/提交/恢复/输出位置见包内README与sync_files.txt。
测试Torch2.15 CPU/Transformers4.54.1；本地torchaudio2.9 native扩展ABI不匹配，仅测试进程禁用未用native扩展，SoundFile和PyTorch音频变换真实，生产代码无适配。
Git Bash无flock，生命周期夹具显式模拟flock/vc/torchrun；未验证远程音频齐备、CUDA/NCCL/5090显存吞吐和实际收敛。
以下原RM全部字节完整保留。

<!-- mizar_l9_12x3_strong_reason_original_rm -->
## 2026-11-26：MMAU/MMAR完整1000题静音tracing，所有合格题及三类/四层级分析

用户确认计划后新增隔离code/RSmol/mizar_benchmark_tracing/，共用干预核心、两个独立任务和输出。
顶层run_mizar_mmau_tracing_8gpu_5090.sh、run_mizar_mmar_tracing_8gpu_5090.sh，各单次vc提交。
原ReasonAQA tracing/500、cutoff/剪层/CKA/MMAU/MMAR ablation与letters实验138份已有文件normalized-LF SHA保持，158份复用依赖固定。
本地代码经GitHub同步；生产权重/数据/输出仍在远程，无自动commit/push或GPU提交。

两个任务各自完整1000题、seed1234打乱、每卡125题；每题均运行clean与silence，不因clean错误而跳过silence。
筛选clean字母正确、silence字母错误且目标Pclean>Pcorrupted，保留所有合格题N，无500/1000入选配额、不补抽/分组配额。
完整1000题总体/分组clean与silence正确率、入选数/比例及clean_wrong/silence_correct/nonpositive_gap/unmapped_gold独立报告。
选中manifest按原数据行号排序，保留ID/原slot/分类/shuffle位置/全部候选分数和概率/audio和cache指纹。
N=0正常完成筛选，NO_QUALIFYING退出0、输出完整基线/空manifest/解释性空图，不做patch；分组n=0指标null/图例标注。

MMAU沿用用户27子类映射perception331/semantic230/reasoning439；MMAR Signal43/Perception404/Semantic412/Cultural141。
MMAU原重复正文和GT槽位保持；MMAR原2..6等实际选项数及空槽保持，不连续重标，空选项null且不参与argmax。
MMAR原5题GT无法唯一映射，完整1000分母计错，target概率null、按unmapped_gold排除RR。
真实release tokenizer核对各实际纯小写候选字母为单普通token，完整词表FP32 log_softmax后FP64 exp，不在候选内重归一化。
readout的log_softmax在CPU计算，沿ReasonAQA tracing实现；派生exp最多8FP64 ULP，预测/logprob等严格，原保存数值不重写。

完整原Mizar final encoder+已训练projector+30独立LM，FP32源参数/BF16前向/FP32 frontend/TF32off/math SDPA或eager。
SoundFile/resample32k→mono/first20右补零；compact lowercase+空格EOT后prompt256/可见PAD17，126audio+SEP0+256text=383，首logit382。
静音640000零波形正常通过encoder/projector，每rank编码一次并校验8卡一致，不直接清零音频embedding。
clean临时capture30个raw post-block文本状态，位于residual后/final norm前；仅合格题缓存精确30x256x576与两份prefix，保留实际dtype。
各题audio encoder/projector一次并跨30个patch复用；每层从原静音prefix重启，仅目标层text127:383全256位置替换，audio/SEP保持。
每卡按selected_index%8分配动态N题，同一layer全部N合并/打印/barrier后换层，共30N patched决策。
空分片仍参加通信；N<8时空分片rank读取共享入选probe做同样controls，不伪造其patch行。
原capture/native、layer0=corrupt、layer30=clean、cache=重新capture完整logits/raw状态bitwise对照保持。
逐题RR用FP64概率差比，不加epsilon/clip；总体逐题mean及median/分位/2000次点态bootstrap CI、各组RR/acc/P、小gap敏感性保持。
最后层是readout正对照；所选clean100%/silence0%为条件子集，不当完整1000分数。

CPU prepare优先只读旧letters_eot1000 manifest；缺失则只读旧body manifest转换；两者均缺失则调用旧builder只把返回数据写新路径。
不调用旧ensure在旧目录发布文件，不静默忽略存在但不匹配的旧manifest。
新输入data/mizar_{mmau,mmar}1000_tracing_inputs_v1/manifest.json；CPUprepare不做模型前向。
GPU任务自动ensure输入、完整筛选、动态N缓存/逐题恢复/最终审计与作图；支持--stage select后同目录默认命令续跑。
原子缓存、每题fsync journal/partial tail恢复、完整1000覆盖、输出锁及模型/源码/数据/环境身份保持。
源冻结保留逐行原记录SHA；rank错误error/traceback/phase收集到analysis_report，减少只看到torchrun汇总。

pdgpu-5090/8GPU/64CPU/256G/1node，原镜像与mellow_c8204d8/原Miniconda和RSMOL_CONDA_BASE覆盖。
默认输出outputs/RSmol/mizar_{mmau,mmar}_tracing_all_eligible_letters_eot_bf16_8gpu5090_v1。
日志code/RSmol/log/mizar-tracing-{mmau,mmar}.<tag>.1.log；提交打印log_path/input/selected manifest/output/submission报告。
输出screening_summary.csv/完整1000逐题clean与silence/selection_report/selected manifest/30层逐题RR和统计/总与分组CSV及JSON。
四类图各PNG+SVG：总体RR、三/四组RR与patched acc、目标概率、分组热图；热图组内按原序号并输出heatmap_row_map题ID对照。
正文README/sync_files列CPU准备、两个提交、预览、仅筛选、续跑、自定义路径、日志和CPU重画图命令。
26份交付文件；analysis_report.json PASS才代表正式完成，N0为NO_QUALIFYING。

本地24项独立验证通过无跳过（首轮23+补充新续跑用例1；其余补充是加强/复验已有用例），报告audit_reports/mizar_benchmark_tracing_validation.json。
真实2000题本地标注与release tokenizer核对三/四分母、MMAU27重复正文、MMAR4空槽/5未映射/最多6槽；所有候选决策与旧字母口径逐题一致。
实际CPU input build/ensure/load与只读旧manifest/原路径不发布、两种fallback、wrong identity/字段篡改拒绝通过。
真实30层小Llama eager/SDPA/BF16/383prefix捕获与全部30patch、不累积/权重保持，空槽/完整词表概率；另原576维/缓存/SoundFile first20回归通过。
完整1000筛选/各组基线/任意N分片/同层8rank汇总/续跑不重做/idle probe/N0图表与审计为明确合成模型/分布式夹具。
真实合格题BF16缓存保存读取及prefix音频/文本隔离通过；完整两数据集30层finalizer/CSV/8图与分组heatmap映射合成验证通过。
真实Bash三个入口/conda激活夹具/两个单次5090提交参数及mock vc参数链/Python3.10/whitespace通过，图形布局目视核验。
补充测试从仓库根python -m unittest曾因既有code包遮蔽stdlib code导致Torch导入失败，从tests目录复跑两项均通过；未改生产路径。
Windows依赖权限沿已有工具批准在沙箱外CPU验证。QA图明确标记合成，不代表Mizar实际性能。
未读取远程生产权重/音频/实际结果、提交GPU作业或commit/push；实际CUDA与八卡通信仍需远程运行。
本条仅前置，以下RM原有全部字节完整保留。

## 2026-11-26：ReasonAQA500读取旧概率的严格浮点字典比较修复

用户执行CPU manifest时，source.validate_history调用原validate_outcome→validate_decision报
saved prediction/probability disagrees with candidate logprobs，尚未进入模型推理或写新500题manifest。
代码定位为原saved dict与当前math.exp(logprob)复算dict要求完全相等，exp派生概率1个FP64 ULP差异即可误报。
本地明确复现1ULP错误并验证修复；未收到原始失败decision，故不声称已独立测得该远程样本的具体误差。

仅改隔离mizar_reasonaqa_tracing500，新增validation.py；原1000题包与顶层入口17份SHA继续保持。
对candidate_probabilities/target_probability仅允许8个FP64 ULP以内，0/1端点仍完全相同，不用固定absolute epsilon。
候选logprobs/target_logprob、预测标签/索引/argmax/tie/正确性/字段类型仍严格；目标概率必须等于其自身保存的GT候选概率。
source导入继续验证seal、原数据/模型/环境、shuffle/acceptance顺序、原3项资格/gap/缓存SHA；不调用旧严格浮点dict检查。
保留原保存概率，不重算或改写源文件；first500成员、clean/corrupt基准与原gap不变。
超过容差报具体题ID/字段/保存与复算decimal和hex/abs误差及允许值，真实预测/logprob不一致仍拒绝。

同类校验同时用于500题runtime.controls与逐题结果；核心load/forward/from_logits等仍直接引用原实现，BF16/题面/音频/patch无改。
full-vocabulary logits与raw clean states对照仍逐值相等；candidate logprobs仍要求与原保存值完全一致。
第30层按其实际概率计算并保存RR，允许exp末位造成接近1的偏差，不把RR强制设1、不增加epsilon或clip。
源码身份包含新validator；默认报错发生于新500题输出claim前，更新整个500题包后重跑原CPU manifest/提交命令即可。
旧5000题pool、730份筛选缓存不重建、不重跑；未放宽原模型/源码身份或样本资格。
README与sync_files已补新模块和修复说明。

本地完整19/19通过无跳过：1/4/8 ULP通过与32ULP拒绝、tiny probability/零端点/错误预测/logprob/目标内部对应拒绝；
原5000/730合成来源带ULP偏移的实际first500导入与原目录全文件保持，15000调度/续跑/汇总/八图回归通过。
真实30层Llama BF16/SDPA原始状态和logits对照加保存概率1ULP偏移通过，修改完整logits/raw states仍拒绝；原eager/SDPA/576维回归保持。
第30层RR末位偏差实际保留、不同目标概率仍拒绝；原1000源码17份保护/新98份身份、Python3.10和真实Bash入口解析通过。
初次4个stdlib测试body无断言失败，但Windows沙箱临时目录清理报错，获准沙箱外完整复验，记录见validation report。
报告audit_reports/mizar_reasonaqa_tracing500_validation.json保留先前验证；测试产生的4份SVG时间戳/随机ID变动已还原为任务开始版本。
未读取远程原始失败decision/生产缓存或权重、提交GPU作业、commit/push；生产重试仍待用户远程执行。
本条仅前置，以下RM原有全部字节完整保留。

## 2026-11-26：ReasonAQA静音tracing仅730题合格，按用户要求复用first500继续

用户回传selection_report（本地未独立读远程）：原5000全部扫描，clean正确3921，silence_correct3190、clean_wrong1079、
accepted730、nonpositive_probability_gap1；原required1000故INSUFFICIENT_QUALIFYING，属于按既定筛选规则停止。
来源identity dd573f8424a5a3b692620b5f80e84e9abf79b586c5709a32058e7f908b652ff4。
用户明确“不够1000条就用500条”，本轮新增隔离mizar_reasonaqa_tracing500及run_mizar_reasonaqa_tracing500_8gpu_5090.sh。
原mizar_reasonaqa_tracing全部16份生产源码/guard与原顶层入口共17份normalized-LF SHA固定且不改，保留旧pool和缓存身份。
不直接修改原TARGET/放宽旧身份，也不删除旧结果或重新筛选5000题。

CPU只读验证原run_config/完整screening journal/selection_report及sealed内容、原5000pool、环境、严格完整Mizar模型资产。
按原shuffle中acceptance_order0..499选最先合格500，再按test.json原行号排序输出独立selected/manifest.json。
保留原来源/打乱/入选序号、候选token/题面、clean/corrupt概率和原audio/cache SHA；不按置信度或原行号先挑500。
逐一核对原30x256x576原始文本状态和prefix缓存SHA/shape/dtype，GPU仍用原cache.load直接读取旧路径，不复制数GiB状态。
来源目录完全只读；partial-tail也报错保留，不调用旧journal恢复器截断。旧任务合格<500则明确拒绝。

模型加载/原BF16干预/评分/capture/control函数直接引用原包，FP32源参数/前20s/EOT/单字母或yesno/全词表目标概率保持。
第1..30层post-block替换全部text127:383，audio/SEP静音状态保持，各条件独立，不跳层或累积；逐题RR不clip不加epsilon。
每rank62/63题，同一layer精确500题汇总/打印/barrier后切下一层，共15000次patched前向，无新筛选前向。
每卡一次静音encoder对照和首题clean重现/native/layer0/layer30/cache对照仍执行，不冒充完全零额外对照计算。
总/三来源RR与acc/概率/CI/small-gap敏感性、CSV/JSON和8份PNG+SVG；新coordinator把rank error/traceback/phase并入analysis_report。
新身份引用原identity及三份原结果文件SHA，源码/模型/环境/来源数据与缓存不符拒绝续跑。

默认来源outputs/RSmol/mizar_reasonaqa_tracing1000_letters_eot_bf16_8gpu5090_v1；
默认新输出outputs/RSmol/mizar_reasonaqa_tracing500_letters_eot_bf16_8gpu5090_v1，manifest在selected/manifest.json。
CPU可执行bash mizar_reasonaqa_tracing500/run.sh manifest，提交bash run_mizar_reasonaqa_tracing500_8gpu_5090.sh，作业内自动导入也支持。
单次vc pdgpu-5090/8GPU/64CPU/256G/1node/原镜像/mellow_c8204d8，原Miniconda路径与RSMOL_CONDA_BASE覆盖保持。
日志code/RSmol/log/mizar-reasonaqa-tracing500.<tag>.1.log，提交打印确切路径，新analysis_report PASS才表示正式完成。
新包README/sync_files含执行/自定义来源和输出/续跑/重画图命令；旧1000任务无需重提。

本地13项通过无跳过（主12+新增审计1），报告audit_reports/mizar_reasonaqa_tracing500_validation.json。
模拟原5000/730有序筛选结果的真实导入/CPU出版/原目录全文件字节保持/first500/不足与partial拒绝、源码固定通过。
实际500题x30层worker调度/62与63分片/续跑不重复/15000结果finalizer与8图为明确合成模型夹具。
真实BF16全状态保存载入保持；原真实30层小Llama eager/SDPA/BF16、576维、独立patch/控制和SoundFile测试复验通过。
新增最终audit实际检查500份原来源引用、八rank完成记录和错误63题覆盖拒绝（大缓存/音频字节为明确夹具）。
真实Bash两入口/conda激活夹具/5090单次提交参数解析、Python3.10语法通过，合成图布局已目视验证。
未修改旧生产源码、远程提交作业、commit/push或读取真实730题生产缓存/模型；生产CUDA与实际缓存重现待远程执行。
本条仅前置，以下RM既有全部字节完整保留。

## 2026-11-26：ReasonAQA 原5000中筛选1000合格题并逐层静音activation patching

按用户确认方案新增隔离code/RSmol/mizar_reasonaqa_tracing/与run_mizar_reasonaqa_tracing_8gpu_5090.sh。
参考Causal Tracing of Audio-Text Fusion in Large Audio Language Models arXiv2603.13768v2 §3。
原有剪层、cutoff、CKA、MMAU/MMAR ablation及字母EOT实验120份源码normalized-LF SHA保持，63份复用依赖固定。

候选池只读原reasonaqa/test_close_ended_sample5000_seed1234_v1/manifest.json，不重新采样。
CPU prepare冻结同5000题的原ID/原行号/原始题/音频路径与stat/tokenizer/源码指纹及独立seed1234打乱序列。
本地真实元数据重建与release tokenizer核对：AudioCaps2108/Clotho2369/yesno523，4477 MCQ显式GT标签可解析，全部单录音。
原5000 ID列表SHA183e34c08d34b4ad0e82088da250cf5f952425208527a4953acefda7a34e74d1。
GPU按shuffle顺序筛选clean分类正确、silence分类错误且Pclean>Pcorrupted；继续筛满1000，不保留仅clean正确但不合格题。
每窗口min(8,还差合格数,池剩余数)，按序commit，无超过最终第1000合格题的推测前向。
5000用尽不足1000则保存INSUFFICIENT_QUALIFYING/逐题审计，失败退出、不开始正式patch、不补池或放宽。
最终selected/manifest.json按原test.json行号升序，保留源5000索引/shuffle位置/入选顺序/新selected_index与clean/corrupt分数。

完整原Mizar final encoder/已训练projector/30物理层；FP32源权重/BF16前向/FP32frontend与log_softmax/TF32off。
SoundFile/32k先resample再mono/first20右补零；原紧凑小写题面加空格EOT后右截断补256、可见PAD17保持。
126audio+SEP0+prompt256=383，首答案logit382、无KV/无生成；MCQ纯a/b/c/d、yesno纯yes/no，强制单普通token。
正确目标概率取全词表softmax，不在候选集内重新归一化；分类则候选argmax。

静音在640000点波形上归零后正常通过encoder/projector，每rank/device一次编码并验证八卡一致；不直接清零音频embedding。
Clean capture为每个block残差后的原始text[127:383]全部256位置、final norm之前的30x256x576未池化精确tensor。
包括EOT/可见PAD/readout，保留实际dtype（BF16约8.24GiB/1000，若FP32约16.48GiB），逐题lossless cache。
Patched每次从原静音prefix重新执行所有30层，仅目标1..30层post-block替换text，不碰audio/SEP、不累积patch。
FP32 log_softmax后FP64 exp/概率差/RR，不加epsilon/不clip；mean逐题RR为主，不是ratio of means。
另median/分位/按题bootstrap2000次点态CI/三来源分组/acc/目标概率与small-gap敏感性，保留负值和>1。
每rank首个入选题检查capture/native完整logits逐值一致、layer0=corrupt、layer30=clean、cache=重新capture。
最后层RR1是readout恢复正对照；所选clean100%/corrupt0%是条件子集，不当全5000准确率。

一个vc作业内串行筛选及patch；pdgpu-5090/8GPU/64CPU/256G/1node，原镜像与mellow_c8204d8。
每rank125入选题，prefix和full clean states本卡复用，所有卡同一layer合并/打印/barrier后切下一层，正式30000 patched决策。
完整候选outcome与commit/逐题patch日志fsync/partial-tail恢复/身份与音频缓存SHA/输出锁；--stage select支持先选后续跑。
默认pool data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json；原5000manifest保持。
默认输出outputs/RSmol/mizar_reasonaqa_tracing1000_letters_eot_bf16_8gpu5090_v1；入选manifest在selected/manifest.json。
日志code/RSmol/log/mizar-reasonaqa-tracing.<tag>.1.log，提交打印确切log_path/output/manifest及submission report。
输出逐层逐题RR/三来源统计/CSV/JSON/八份PNG+SVG，最终看analysis_report.json的PASS；CPU画图可独立重跑。
执行/提交/分阶段/续跑/日志命令见新README；24份交付文件见包内sync_files.txt。

本地最终19/19通过、无跳过：真实release tokenizer/原5000元数据与pool builder/只读源保证、真实SoundFile/重采样first20；
真实30层小Llama eager/SDPA/BF16全部30个patch与独立hook、参数不变/不累积/raw末层norm之前/0和30对照；另真实576维短prefix。
真实full-state tensor保存载入/错身份和篡改拒绝，pending candidate缓存续用不重复前向。
八rank线程集体调度夹具验证实际select循环按序停满/不足/续跑，实际层调度125/1000题与续跑不重复。
完整30000逐题结果、240rank日志、finalizer/audit/图表为明确合成数据；大缓存/音频字节审计在该全量夹具中显式替代。
真实Bash两入口/conda激活夹具/单次vc参数链mock通过，Python3.10语法通过，合成图布局已目视核对。
报告audit_reports/mizar_reasonaqa_tracing_validation.json，保留初轮18项PASS；Windows依赖沙箱不可读后获准沙箱外CPU验证。
Torch2.9.0+cpu/Transformers4.54.1，不冒充远程生产Mizar/CUDA或真实八卡通过；未读生产权重、commit/push或提交GPU作业。
本条仅前置，以下RM既有全部字节保留。

## 2026-11-25：三个诊断实验重做为小写字母likelihood＋题面EOT，八卡5090

用户明确只改评分目标为纯小写a/b/c/d（无括号/空格/正文/答案EOS）以及原题面结尾加空格EOT再tokenize；
保持BF16与前20秒音频，不改成中心裁剪。新隔离code/RSmol/mizar_letter_analysis/及三份letters_eot_8gpu_5090顶层入口。
原cutoff1000、MMAU/MMAR ablation、CKA和剪层搜索相关88份文件normalized-LF SHA保持。
复用原strict final模型加载、audio+SEP mask和单层bypass、prefix音频前处理，不修改训练或正式四项eval。

三个任务分别为cutoff：原四数据集各250的同1000题，baseline+cutoff3..28共27组；
mmau：原完整1000题，baseline+单层bypass2..29共29组；mmar：原完整1000题，同29组。
合计85000决策、三个独立vc作业，全部pdgpu-5090/8GPU/64CPU/256G/1node，原镜像与mellow_c8204d8。
每题只做一次383prefix LM forward，读取logit382的FP32全词表log_softmax，再gather各有效纯字母token。
实际release tokenizer逐字母严格检查单普通token/不同ID；题面仍包含原问题与全部选项，不增加only-letter指令。
MMAR非四选保留真实a..f等范围，空槽排除argmax且分数null，5题未映射GT继续保留分母计错。
MMAU重复正文选项/原GT槽位保持，MMAR官方matcher诊断另存，不替换主字母acc。

原冻结manifest直接转换，不重抽题、不改ID/顺序/audio/GT/选项，记录原manifest SHA和每行source_record SHA。
原manifest存在时只读；不存在则先调用原生成器，保留原seed与资格规则。
题面整体追加' <|endoftext|>'后按正式tokenize右截断/补齐到256；若长题截掉EOT，显式保存retained/truncated审计。
新manifest data/mizar_{cutoff,mmau,mmar}1000_letters_eot_v1/manifest.json，独立新prefix缓存/输出/逐题恢复身份。
cutoff仍rank0预计算1000prefix，各卡读；ablation仍每卡预计算本卡125题；各题encoder/projector一次跨全条件复用。
八卡同一条件精确合并1000后打印/落盘/barrier再切换，源FP32/BF16/first20/可见PAD17/原RoPE/无KV/无自由生成保持。

MMAU按原用户27子类8/8/11映射直接输出perception331/semantic230/reasoning439；
MMAR保留Signal43/Perception404/Semantic412/Cultural141。分组按题数加权，不平均子类准确率。
输出总与分组baseline/逐层acc/百分点变化/paired题目/并列排名/CSV/JSON/PNG/SVG及原始字母分数。
默认outputs/RSmol/mizar_audio_sep_cutoff03_28_1000_letters_eot_bf16_8gpu5090_v1，
mizar_mmau_ablation_letters_eot_bf16_8gpu5090_v1，mizar_mmar_ablation_letters_eot_bf16_8gpu5090_v1。
日志code/RSmol/log/mizar-letters-{cutoff,mmau,mmar}.<tag>.JOB.log，提交打印确切路径。
三个提交命令、CPU manifest转换、日志与输出说明见新README；精确同步清单sync_files.txt。

本地19/19通过、无跳过：真实30层小Llama eager/SDPA/BF16/383prefix单次forward字母gather与独立log_softmax逐值一致，
无正文token输入、空槽最高logit仍排除、全部27/29轨迹、native baseline、3/28 cutoff隔离及2/29 identity等价、参数保持。
原题单转换与旧文件字节不变、真实本地MMAU27重复正文/三分类和MMAR4空槽/5未映射GT/六选项核对。
真实BF16本卡125prefix和rank0缓存复用、错身份/篡改拒绝；三任务85000决策/8rank条件调度及续跑为明确合成夹具。
Python3.10、真实Bash三入口/5090资源/单次提交计划通过，合成图布局目视核对；Windows隔离Torch沙箱问题获准外部CPU复验。
报告audit_reports/mizar_letter_analysis_validation.json保留早期沙箱失败；Torch2.9.0+cpu/Transformers4.54.1。
未读取远程生产权重或音频、commit/push或提交GPU作业；实际release tokenizer与生产CUDA仍由远程验证。
本条仅前置，以下全部原RM字节保留。

## 2026-11-25：完整Mizar在MMAR1000上四类逐层消融，八卡5090隔离实现

按用户确认计划复制原mizar_layer_analysis_common/mizar_layer_ablation，新增独立
code/RSmol/mizar_layer_ablation_mmar/及run_mizar_layer_ablation_mmar_8gpu_5090.sh。
旧MMAU ablation、CKA、cutoff1000与剪层搜索的71份相关文件normalized-LF SHA保持，原输出保留。

完整原始Mizar final checkpoint含encoder/已训练projector/30层LM；baseline首先，随后逐一跳过原始1-based第2..29层。
消融h_out=h_in、每次从全层集合选一层、不累积、第1/30层保护；共29条件/29000题目决策。
原FP32源参数、BF16 autocast、音频前处理/log_softmax/正文累加FP32、TF32off保持。
原SoundFile/resample32k→mono→first20右补零、compact lowercase/无问题EOT/prompt256/PAD17可见/
126audio+SEP0+prompt256=383/原position与RoPE/无KV保持；全文正文sum likelihood取最大，不自由生成。

新manifest完整保留MMAR原1000唯一ID及顺序，固定category Signal43/Perception404/Semantic412/Cultural141。
4题空选项保留原标签槽位，不重新编号；空token/分数null、不进入argmax，避免空串sum0错误胜出。
5题GT不能唯一对应完整选项，gold_index=null、保留全1000分母并计错，不自动模糊修正。
主分数严格选项匹配；同一likelihood预测另交原MMAR string_match，诊断分数单独保存，不进入主图/排名。
官方函数实现保持，与远程evaluation.py函数AST核对且绑定文件SHA，不执行外部脚本。
CPU冻结音频/文件/token/源码指纹并记录异常，缺音频/坏题/分类分母变化硬失败、不筛除补抽。

单次vc提交pdgpu-5090/8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8。
每卡global_index%8负责125题，encoder/projector prefix各题一次、本卡BF16缓存跨29组复用。
8卡共同完成一个条件，rank0完整合并落盘/打印总体四类分数/barrier后切换；durable journal逐题续跑。
默认manifest data/mizar_mmar1000_likelihood_v1/manifest.json；输出outputs/RSmol/mizar_mmar_ablation_bf16_8gpu5090_v1。
日志code/RSmol/log/mizar-layer-ablation-mmar.<tag>.JOB.log；生成/提交/查看日志命令见新README。
四类主acc/baseline差值/paired变化，另子类/模态/语言统计；原始分数/总与四类并列排名/CSV/JSON。
三组图均PNG+SVG：总体双面板、四类绝对acc、四类相对baseline百分点变化，标明43/404/412/141分母。

本地19/19通过、无跳过：真实30层小Llama eager/SDPA/BF16 baseline/全部28跳层轨迹/参数不变/
第2与29层跳过-输出替换等价、prefix383逐token LL右移和空槽不推理；125份真实BF16缓存一次编码及续跑。
真实SoundFile stereo16k→32k/mono/first20/pad；只读真实MMAR1000标注与原matcher AST核对。
1000题manifest builder/异常GT与空槽/来源和篡改拒绝、8rank同条件与恢复、完整29000决策/六图为显式合成夹具。
Python3.10语法、真实Bash+模拟conda的5090资源/一次提交检查通过，合成图布局目视检查完成。
Windows沙箱隔离Torch读取异常获准沙箱外复验，早期失败保留在报告。
报告audit_reports/mizar_layer_ablation_mmar_validation.json；精确同步清单包内sync_files.txt。
未读取远程生产权重/音频、commit/push或提交真实GPU作业；生产CUDA与八卡运行仍待远程验证。
本条仅前置，以下全部原RM字节保持。

## 2026-11-25：三循环audio8/read3与HRM BP5 PrefixLM两个checkpoint的八项4090评测

用户按只读调研计划授权实现，新增隔离code/RSmol/ced_eval_20261125/及run_ced_eval_20261125_4090.sh。
固定targets.json完整绑定用户两个step34626：audio8/read3 formal_20261124_002101117114787，
HRM PrefixLM formal_20261124_184519991594964，各ReasonAQA5000/MMAU test-mini/MMAR/MMSU，共8项。
别名audio8_read3、hrm_prefixlm；pdgpu-4090、1GPU/8CPU/32G/1node、原镜像和mellow_c8204d8。
未修改既有训练/共享模型/旧评测源码，不将其他旧任务加入本轮。

固定训练源码：audio8/read3=2c7d4485979f30f23c96196533c6de5914c47888，code_sha256=3c3a4619d3ab1d019fd9d3fc288c2f4ebe81d8d6c3cf707b3af64d18627e7f2d；
HRM=ee6f54474139fa5b86a9189617a2d2c0b9c84492，code_sha256=0814180a787ab29ab439403fff5befab2b870e4bb6b6cb50b07822a677c1ca58。
仅git archive必要训练后端/共享源码到log/ced_eval_20261125_sources；逐文件/库存/训练与共享摘要固定核对。
HRM还绑定原顶层训练Shell及两HRM包所有直接Python源码/原raw_audio审计器；真实合同导入与完整训练导入图路径核验。
CPU预检每checkpoint一次header/step/合同/geometry8,4,4/源码/真实函数签名后再申请GPU；失败目标不申请，其余继续。
GPU再核对source text/CED资产和完整state_dict库存/shape/dtype/finite、tied aliases、冻结CED及HRM固定zL_init来源值。
只加载完整音频模型权重，文本源作bootstrap/tokenizer/资产校验；不恢复训练optimizer/RNG/EMA，不重置已训练参数。

audio8/read3显式MizarText7_14x3_7MeshForCausalLM，28物理/56执行，四组write/read原六槽，前三音频read八槽，最后六槽。
只读A4/A8槽6/7、两独立CED4/8 MLP，每题编码一次，显式pair传入每次LM完整forward。
11router/22张量/41544参数；三轮各98共294投影、588矩阵/3419136 LoRA参数，总新增5876760。
真实validate_audio_read3(model)只传model，不传fresh；三轮scope每次finally复位，memory每forward重建。

HRM复用训练AudioPrefixHRMForCausalLM和Decoder.inference_logits；20物理/50执行，P5+(L5x3 H5)x2+C5，固定BP5。
保留MagicNorm/已训练attention gates/固定zL_init和tied head；全量音频checkpoint覆盖构造初值后再冻结eval。
原生PrefixLM383：有效audio/SEP/prompt双向、prefix不能看answer，answer看有效prefix和当前/以前answer。
prompt padding按tokenizer validity屏蔽K/V，query382即使PAD也保留计算；生成历史token按native接口有效。
每生成token传原prompt IDs/validity和全已生成IDs，完整重算50次；每forward从固定zL_init和Prelude结果开始，无跨题/跨token隐藏状态carry。
不套旧attention_mask=None；只读hooks核对全部50次同一正确4D mask、padding/边界/轨迹/无cache及无任务梯度。

共同评测口径保持：FP32/eval/batch1/seed1234/TF32off/无autocast，mono32k/fixed20中心裁剪右补零/10+10再whole CED，
原EOS后缀/PAD!/prompt256/prefix383/首logit382，argmax/无KV/全序列重算/最多300/首EOS停和原raw decode。
Reason原固定seed1234的5000manifest及完整答案exact；MMAU/MMAR各1000原raw官方评分；
MMSU最新紧凑全小写四槽/无only-letter指令、原答案文本包含v2与官方5000分母，GT不进生成。
原预处理、生成适配器、causal循环及评分核心AST对照保持；报告按模型真实记录mask/padding，避免将HRM写成可见PAD。
比较工具核对共同benchmark协议/数据/输入fingerprint/原scorer与共享评分代码，同时独立验证并展示注册的native attention/padding。
支持本批次及注册的历史完整结果；拒绝旧MMSU题面、不同token上限、错模型协议/不完整覆盖/原始生成和评分矛盾。

新结果<run>/eval/ced_eval_20261125_v1/<task>/model--step-34626/；MMSU task=mmsu_compact_lowercase_v1。
提交报告/GPU日志code/RSmol/log/ced_eval_20261125；READY_FOR_GPU/SUBMITTED不是推理PASS，最终看evaluation_report.json。
新旧目录隔离；本批次同模型/数据/代码/协议身份可续跑剩余题，完整raw可重评分。无额外GPU smoke作业。
GitHub完整同步后远程根执行bash code/RSmol/run_ced_eval_20261125_4090.sh all，或README八条单项命令择一。
32份精确同步清单code/RSmol/ced_eval_20261125/sync_files.txt，包含新包/入口/测试/报告/RM；共享Reason/MMSU/原scripts依赖也须已同步。

最终联合38/38通过、无跳过：6真实CPU用例覆盖两架构生产576维实际审计、原native read3/LoRA与50次PrefixLM，
非初始参数重载、首/第二答案训练-推理logits/argmax、未来答案隔离、padding/query382、跨题无carry，
真实训练完整导入图/合成WAV解码重采样/四种实际生成适配器每题一次encoder与正确context。
两组各Reason5000/MMAU1000/MMAR1000/MMSU5000完整尺寸合成流程、续跑/原评分、真实Git/Bash参数链/mock vc，
严格合同/加载控制流（含错误固定zL_init拒绝）、比较策略、7项MMSU紧凑题面回归通过。
全尺寸流程模型/音频/Parquet/CUDA及bulk fsync明确fixture；生产CED encoder在实际生成适配器测试中为显式夹具。
本地Python3.13.5/Torch2.9.0+cpu/Transformers4.54.1/Torchaudio2.9.0+cpu/SoundFile0.14.0；不冒充远程Torch2.11/CUDA生产PASS。
Python3.10、两入口/README6块Bash、whitespace和Git可见性通过；现有本地依赖复用，不修改共享环境。
首轮测试库存数量误用全仓预期已修正；工作期间另一实验提交42f7fdf更新audio_cutoff1000的identity/submit两文件，
本轮保留并精确登记audit_reports/ced_eval_20261125_concurrent_sources.json；3130份任务开始已有生产源码中其余3128保持。
旧失败快照/各轮验收结果保留，完整复验通过。报告audit_reports/ced_eval_20261125_validation.json。
未代为commit/push、读取远程生产资产或提交真实GPU作业。本条仅前置，以下RM既有全部字节保留。

## 2026-11-25：1000题音频cutoff增加八卡5090入口

新增code/RSmol/run_mizar_audio_cutoff1000_8gpu_5090.sh，单次vc提交pdgpu-5090/8GPU/64CPU/256G/1node。
默认输出outputs/RSmol/mizar_audio_sep_cutoff03_28_1000_bf16_v1_8gpu5090；原3090/4090入口保留。
提交层单独解析--partition并显式转交最终output-dir，评测/BF16/缓存/27组条件不改。
manifest生成依赖14份源码SHA保持，无需重建已有1000题manifest。
补充6项提交合同及三入口真实Bash/资源解析检查通过；报告audit_reports/mizar_audio_cutoff1000_5090_validation.json。
Windows沙箱临时目录清理限制获准在沙箱外复验，未提交真实GPU作业。

## 2026-11-25：完整 Mizar 四类各250题音频访问截断，范围扩为第3～28层

用户授权扩大原100题实验并扩展截止层范围。复制原音频cutoff，新增独立
code/RSmol/mizar_audio_cutoff1000/及run_mizar_audio_cutoff1000_8gpu_3090.sh、run_mizar_audio_cutoff1000_4090.sh。
原100题包、manifest、结果及剪层搜索源码保持；41份原实验文件normalized-LF SHA逐一核对。

CPU manifest固定seed1234，MMAU test-mini/MMSU/MMAR/ReasonAQA各250、合计1000。
沿原规范化/唯一选项/唯一GT/token资格，MMSU删除null选项后连续重标并保留原slot；
ReasonAQA仅两类test单录音MCQ。各数据集独立无放回、保存来源顺序，不强制包含或排除旧100。
选中音频缺失/解码失败硬失败，不补抽；SoundFile和原first20/32k/mono/右补零保持。
新manifest独立schema/源码和文件SHA，支持可选旧manifest交集审计，不修改历史manifest校验。
默认data/mizar_audio_cutoff_balanced1000_seed1234_v1/manifest.json；可独立CPU生成，作业内也可自动ensure。

完整原30层final checkpoint（encoder+已训练projector），baseline首先，再cutoff03..28共27组/27000题目决策。
从进入1-based第L层前起，L..30层文本query>=127不能访问audio126+SEP1的key0..126。
保留audio/SEP自己合法causal行、文本早期已吸收信息、全部层执行、原position/RoPE及序列长度。
源权重FP32、前向BF16 autocast、音频前处理/log_softmax/正文累加FP32、TF32off。
原compact lowercase/no question EOT/prompt256/PAD17可见/prefix383/无KV及正文sum likelihood保持；无自由生成。
rank0预计算1000份BF16 prefix，各题encoder/projector一次并跨27组复用。
8卡共同跑同一条件，每卡global_index%8的125题，完整合并/落盘/打印/barrier后切换；单卡每条件1000。
总/四子集acc、baseline差值、paired变化、完整候选分数、并列排名、CSV/JSON/PNG/SVG及逐题恢复/身份检查保持。

8卡pdgpu-3090/64CPU/256G/1node；单卡pdgpu-4090/8CPU/32G/1node；原镜像与mellow_c8204d8。
默认outputs/RSmol/mizar_audio_sep_cutoff03_28_1000_bf16_v1_{8gpu3090,1gpu4090}，
日志code/RSmol/log/mizar-audio-cutoff1000.<tag>.JOB.log。CPU生成及提交命令见新README。
本地26/26通过、无跳过：真实30层小Llama eager/SDPA/BF16 prefix383/全部27条件/3与28边界隔离、
sum likelihood右移/参数保持，真实BF16缓存序列化和无需重编码恢复；抽样/manifest builder/1与8卡调度/27000完整汇总为显式合成夹具。
Python3.10语法及真实Bash+模拟conda/资源解析通过；初次缺少远程MMSU资产的测试夹具已修正，历史保留在报告。
报告audit_reports/mizar_audio_cutoff1000_validation.json；精确同步清单在包内sync_files.txt。
未读取远程生产资产、提交GPU作业或commit/push；远程真实数据/CUDA/3090八卡仍待执行。
本条仅前置，以下原RM记录完整保留。

## 2026-11-24：HRM H2L3固定BP5、CED-small PrefixLM隔离音频正式训练

用户明确从HRM文本最终raw权重开始音频训练，并最终指定LM max/min6e-4/3e-5、mapper8e-4/6e-5。
完整复制隔离参考mizar_s1_gbs128_text71427_mesh_ced_small，新增
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_hrm_bp5_prefixlm_ced_small/
及run_mizar_s1_gbs128_hrm_bp5_prefixlm_ced_small_3090.sh；既有音频/HRM文本/评测代码不改。

默认来源/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/text_hrm_reinit3600_bp5/formal_20261122_200554_2644345/checkpoint-step-009244。
CPU核对原reinit3600 BP5 seed1完整9244身份；GPU校验根部raw文件SHA与全部FP32 tensor库存/形状/finite/值及tied绑定。
不读EMA权重、不反序列化文本training_state，不继承文本优化器/RNG/游标；不重新转换/折叠Norm/清gate/补偿o_proj。
继承P5/L5/H5/C5、20物理层/50执行、H2L3、MagicNorm、已训练gate与固定zL_init；无MeSH/LoRA。
音频CED-small严格离线冻结eval，原freq_merge_126 mapper随机训练、外置Identity；whole fixed20 mel/BN及正确时频重排保持。
删除母本默认旧音频step34626初始化入口；音频AdamW/scheduler/Scaler/GradNorm/RNG/数据游标从step0新建。

全程BP5：H1/L4/L5/L6/H2记录梯度，Prelude/Coda正常求导，E不detach；保留loss→H1→E/Prelude→mapper路径。
首micro及首完整GA4累积unscale后、clip/optimizer/WD前审计前五物理层逐层任务梯度，存在/finite且每层聚合L2>0。
边界/prelude/entry/H1/H2/L4..L6及mapper梯度、冻结CED无梯度检查保持；立即释放retain_grad引用，每更新继续全参数finite/缺失检查。

保留audio126+SEP1+prompt256+answer300=683，prefix383；所有50次层执行共用同一显式PrefixLM mask。
audio/SEP/prompt之间双向，prefix完全不能读任何answer；answer读全部有效prefix及当前/以前answer。
prompt/answer PAD按tokenizer mask屏蔽K/V，query382即使为prompt PAD也保留计算，继续预测首答案，不把整行mask/清零。
原S1 prompt/answer EOS、256/300截断/右pad、PAD!且不扩词表、模板/小写/CoT规则保持。
外部answer-only shifted CE仍logits382..681对齐300答案，rank-local有效token mean→GA4→DDP平均。
正式第一个source探针核对完整683与prefix383首答案logits/argmax，以及改变answer后prefix输出逐值不变；非独立smoke。
Decoder提供PrefixLM一致的无cache inference_logits；旧通用generate/benchmark本次未适配。

8GPU×micro4×GA4=GBS128，原hybrid1477492行，3epochs/每epoch11542/总34626更新，warmup1731。
LM max/min6e-4/3e-5，mapper8e-4/6e-5；预热保留startup最低.1×max，之后分别cosine到.05/.075下限。
scheduler在optimizer之后更新，cosine分母total-1-warmup，最后一次真实更新即使用指定最小LR。
AdamW beta(.9,.999)/eps1e-8/WD.01及bias/ndim≤1不衰减，原FP32/GradScaler/GradNorm/TF32off保持；不沿用文本Adam-atan2/EMA/BF16。
pdgpu-3090/64CPU/256G/8GPU/1node，原镜像/mellow_c8204d8；resolved config与trainer核对Transformers4.54.1，不自动更改共享环境。
保留CPU index、共享音频立即训练、4workers后台复制及optimizer边界8rank MIN共同切本地；先stop/reap再owner/token清理。
tmpfs为/dev/shm/mizar_s1_gbs256_hrm_prefixlm_<token>，其中gbs256仅保留原安全守卫前缀。

输出/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_hrm_bp5_prefixlm_ced_small_3090/formal_<timestamp>/formal/。
保存5771/11542/17313/23084/28855/34626和epoch3；完整模型/具名optimizer库存及moments、scheduler/Scaler/GradNorm/8rank RNG/下一epoch-update游标。
同新路线/源码/文本与CED资产/数据/依赖/PrefixLM/BP5/LR合同在同外层run-root完整恢复；拒绝错路线、错库存/顺序/dtype/非有限、错LR/步数、冻结CED或固定初值变化。
写checkpoint或source探针/首micro审计失败集体报错；metrics异常也关闭。直接formal，无额外GPU smoke或人工PASS前置。

本地最终22/22通过、无跳过：10路线/脚本/staging、11真实CPU张量/音频、1真实双进程Gloo/DDP。
真实HRM/SDPA/mapper/autograd验证50次mask、双向影响/答案未来泄漏隔离、padding/query382、首答案训练-推理对照、逐层Prelude/mapper梯度；
源raw各tensor/非零gate继承且旧optimizer不反序列化，缺失/多余/dtype/nonfinite/tied冲突拒绝；两角色全部34627个LR位置对照。
完整checkpoint/RNG/GradNorm/AdamW恢复后下一更新逐值一致；实际训练函数128行合成夹具三epoch×一步、每步4micro，之后从step1走实际resume到step3，最终参数逐值一致。
CUDA、八rank及生产CED encoder在上述完整流程中明确fixture；另真实两进程Gloo使用实际HRM/Decoder和原mapper/loss精确AST，梯度差约2.98e-8。
合成WAV真实解码/fixed20/whole mel/时频排列通过，真实Bash+模拟vc/torchrun检查3090资源/含空格参数/失败清理，复制完成前继续训练的原staging线程测试通过。
音频CPU环境Python3.13.5/Torch2.9.0+cpu/Transformers4.54.1/torchaudio2.9.0+cpu/soundfile.14；Torch2.9 Windows Gloo初始化unsupported，
双进程另用已有Torch2.15.0+cpu，版本和限制单列。torchaudio/soundfile仅装到忽略的.hrm_test_runtime/audio_packages，不改共享环境。
早期Bash夹具cwd、CE舍入断言和模拟encoder闭包deepcopy已修正，失败历史在报告保留；未修改旧测试或历史快照。
3701份本任务开始tracked Python/Shell/JSON normalized-LF SHA保持；14份数据/索引/staging/CED源码逐字节继承，Mellow两类及answer_loss/GradNorm AST保持，HRM recurrence AST保持。
Python3.10、两Shell、README四块Bash、whitespace和精确Git同步清单通过；报告audit_reports/audio_hrm_prefixlm_validation.json及包内sync_files.txt。
未访问远程生产资产、提交真实GPU作业或commit/push；生产来源/CED加载、Torch2.11/CUDA、3090显存与八卡训练仍待远程验证。
GitHub同步后远程仓库根运行bash code/RSmol/run_mizar_s1_gbs128_hrm_bp5_prefixlm_ced_small_3090.sh；精确提交和完整恢复命令见新README。
本条仅前置，以下原RM全部字节及用户已有记录完整保留。

## 2026-11-24：三循环71437 CED4/8 write-value融合与三轮独立LoRA r8隔离训练

用户按确认计划授权复制隔离后实现。新增
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71437_mesh_ced48_wfuse_lora_r8/
及run_mizar_s1_gbs128_text71437_mesh_ced48_wfuse_lora_r8_3090.sh。
完整复制三循环CED-small母本，迁入二循环wfuse的原两处value融合、具名优化器库存及完整恢复。
既有三循环/二循环wfuse训练、共享文本模型和所有评测实现保持；并行audio8/read3改动保留。

初始化固定为/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x3_7_mesh/
formal_reinit1200_seed1_20261119_084545_3432609/checkpoint-009244。
严格核对9244完整标记、全部schedule别名/来源映射、FP32 safetensors及16个已训练router张量，
注册新模块前后核对全部继承值/Parameter对象/tied embedding-head；不读文本training_state.pt。
音频optimizer/scheduler/GradScaler/GradNorm/RNG/游标从step0新建，不继承文本seed1或BF16配方。

28物理层/56执行，0..6、(7..20)三次、21..27；六槽全683位置memory每forward新建，
四组write/read、八独立router/16张量/27696参数保持；四边界7/21/35/49原读写完整执行。
仅边界7将prefix output前126位置与A4融合，边界21将第一轮output前126位置与A8融合。
两个独立无bias Linear1152→576，输入[边界hidden;CED MLP输出]、初始[I576,0]、整个矩阵训练。
只替换write value；prefix query仍prefix output，循环query仍该轮input，SEP/text value保持。
边界35/49原output直接写入，第三轮无新增融合，但仍可使用先前进入memory的音频信息。
无额外seed槽、listen router、gate或hidden残差；CED单次冻结eval提取final和完整block4/8 norm前输出，
原freq_merge_126 mapper与两个独立1536-576-576 MLP保持，正确时频排列及MLP在no_grad外。

物理7..20七投影三轮独立LoRA r8/alpha16/scale2/dropout0，294对/588矩阵/3419136参数；
基础W共享并全量训练，前后七层无LoRA；逐调用finally复位、无KV、拒绝decoder gradient checkpointing。
加两MLP2443776与融合1327104，相对普通三循环CED新增7190016。
首次三轮边界反传和全部16router梯度审计后立即释放引用；融合Encoder半初值0时MLP首步任务梯度0、
LoRA B零时A首步任务梯度0均按预期检查；新增10角色32次真实更新内全rank累计解锁并保存恢复。

原hybrid1477492行/fixed20/原S1 EOS/PAD/683布局、answer-only shifted CE、
rank-local token mean→GA4→DDP、FP32/GradScaler/AdamW/LambdaLR/GradNorm/TF32关闭保持。
pdgpu-3090/64CPU/256G/8GPU/1node，micro4×GA4=GBS128，3epochs/34626更新/warmup1731。
LM/原router maxLR3e-4；mapper/MLP/fusion/三轮LoRA6e-4。CPU index/共享音频立即训练、
4workers后台复制、optimizer边界8rank MIN集体切换及先reap再owner/token清理保持；直接formal。
默认输出outputs/RSmol/mizar_s1_ced48_wfuse_lora_r8_gbs128_text71437_mesh_3090/formal_<timestamp>/formal/。
保存5771/11542/17313/23084/28855/34626及epoch3；完整模型/AdamW具名库存和moments、scheduler/
Scaler/GradNorm/8rank RNG/下一数据游标/解锁状态；只接受本新路线同源码/资产/数据/依赖/配方完整恢复。

最终联合139项，111执行通过、28缺torchaudio/soundfile音频依赖明确跳过；新路线57通过/11跳过。
复用既有本地依赖，6项真实CPU核心覆盖严格继承/初始logits和梯度、56调用/683位置/三轮反传/16router、
588矩阵独立与第三轮选择、非零两次融合且后两次value原样、完整模型/AdamW moments/RNG恢复后下一更新逐值一致。
CPU collective/CUDA RNG为显式fixture，NumPy及Bash/mock vc覆盖四次读写、优化器/恢复拒绝/启动清理；
15份data/staging与三循环母本字节一致，CED/mapper/接口与wfuse母本字节一致，核心函数及完整epoch更新AST对照通过。
Python3.10、两Shell、README两块Bash、48份Git可见文件和新增whitespace通过。
本任务开始3654份tracked Python/Shell/JSON中3652保持，两份并行audio8/read3修改单列concurrent_source_changes.json。
初次两母本历史摘要守卫已在任务前过时，原失败报告保留；新validator只以本任务库存替代这两条旧断言，旧测试/快照不改。
后续测试入口的stdlib code遮蔽和runpy测试路径问题已修正，previous_runs保留失败过程。
本地Python3.13.5/Torch2.9.0+cpu/Transformers4.54.1，与远程Torch2.11/CUDA不同；不冒充3090/八卡PASS。
报告audit_reports/mizar_s1_text71437_ced48_wfuse_lora_r8_validation.json；Windows临时目录/Bash限制获准沙箱外离线验证。
GitHub同步后远程仓库根执行bash code/RSmol/run_mizar_s1_gbs128_text71437_mesh_ced48_wfuse_lora_r8_3090.sh。
精确Git清单、提交/完整恢复、输出及验证说明见新包README和sync_files.txt；既有评测器需后续独立适配。
未代为commit/push、读取远程生产资产或提交真实GPU作业。本条仅前置，以下全部RM字节完整保留。

## 2026-11-23：7–14×3–7 CED4/8 音频八槽read3及三套LoRA r8隔离正式训练

按用户确认计划复制三循环CED-small母本，新增独立
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71437_mesh_ced48_audio8_read3_lora_r8/
及run_mizar_s1_gbs128_text71437_mesh_ced48_audio8_read3_lora_r8_3090.sh。
迁入双循环audio7_read2的CED特征/只读seed/LoRA机制；用户明确三轮前均读A4/A8。
原双循环、普通三循环、共享文本模型与全部既有评测源码保持，3609份本任务开始时tracked Python/Shell/JSON normalized-LF SHA保护。

默认严格继承/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x3_7_mesh/formal_reinit1200_seed1_20261119_084545_3432609/checkpoint-009244。
不重新转换，校验完整9244步/完成标记/全部schedule别名、FP32/finite/全部safetensors及16个已训练router张量。
先strict加载，再注册新read/LoRA，复核原值、Parameter对象及embedding/head绑定；不读文本training_state.pt。
音频optimizer/scheduler/Scaler/GradNorm/RNG/数据游标从step0新建，文本seed1/来源1200不成为音频训练游标。

28物理层/56执行，0..6,(7..20)三次,21..27；suffix逻辑起点49。
每forward在prefix前重建audio8 [E,0,0,0,0,0,A4,A8]及SEP/text6 [E,0,0,0,0,0]。
四个原write均只更新前六槽；三个新audio read在累计7/21/35层后读取八槽，49层后最终audio read仍为原六槽read3。
A4/A8槽6/7全程只读，不加gate/listen/residual或重复注入。prefix query/value为prefix输出，循环query为本轮输入、write value为输出。
三新read分别复制对应原read0/1/2：前六行W保持、bias减log2；新两行W/b均取对应原第0行，独立存储/CPU RNG保护。
原六槽内部相对概率保持、新两槽初始等权，组概率随query变化，不固定为1/2、1/4、1/4。

CED-small严格离线/冻结eval，每批一次whole20编码捕获完整block4/8 final norm前输出；正确时频排列、原freq_merge_126主mapper、
两套1536-576-576 MLP及其no_grad外梯度保持。主mapper随机训练；不是继承旧双循环音频权重。
物理7..20七投影挂三套独立r8/alpha16/scale2/dropout0 LoRA，A Kaiming/B零，基础W共享且全量训练。
588矩阵/3419136 LoRA参数，三个read13848、两MLP2443776，总新增5876760（主mapper另计）。
全部routers 11模块/22张量/41544参数；三轮各98共294次投影，逐调用选轮次且finally复位，无KV/decoder checkpointing。

原hybrid1477492行、fixed20中心裁剪/右补零、683布局、EOS/PAD及answer-only shifted CE和rank-local token mean→GA4→DDP保持。
pdgpu-3090/64CPU/256G/8GPU/1node，micro4×GA4=GBS128，3epochs/34626更新/warmup1731。
基础LM/原routers maxLR3e-4，mapper/两MLP/三新read/三套LoRA6e-4；原AdamW/GradNorm/LambdaLR/GradScaler、FP32/无autocast/TF32off保持。
15份数据/索引/staging运行文件逐字节继承，完整epoch更新循环与read2母本AST保持，仅三轮错误提示修正。
保留CPU index、共享立即训练/默认4worker后台复制、optimizer边界八rank MIN共同切换；tmpfs保留mizar_s1_gbs256_守卫前缀及独立token，
先stop/reap producer后owner/token清理。直接formal，无额外GPU smoke前置。

独立输出/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced48_audio8_read3_lora_r8_gbs128_text71437_3090/formal_<timestamp>/formal/。
每5771及最终保存5771/11542/17313/23084/28855/34626和epoch3。
完整resume保存/校验模型全部分支、具名optimizer库存与顺序/moments、scheduler/Scaler/GradNorm、8rank RNG和数据/梯度审计游标；
同新路线/源码/资产/配方在原外层run-root恢复到总34626，恢复不重置已训练read或LoRA，其他路线及已完成run拒绝。

最终联合96项：78执行通过、18真实张量缺Torch/Transformers/Torchaudio/Soundfile/Safetensors明确跳过（新路线9、原回归9）。
包含实际生产forward/LoRA/stack的NumPy独立递推、三轮非零分支/有限差分/294调用及scope清理、只读seed/六槽最后read、
16router分片库存/缺失重复shape/dtype/nonfinite/tied拒绝、真实optimizer分组588矩阵/13角色/34627个LR位置、
实际checkpoint writer/8rank字段、完整恢复分支第三LoRA/read值/各rank RNG及拒绝条件、真实Bash+模拟vc/torchrun、CPU index/复制/清理路径守卫。
首轮77执行通过后补充恢复回归，历史结果保存在报告previous_runs；早期fixture.events遗漏已修正，Windows临时目录受限后获准沙箱外离线复验。
Python3.10/Bash及README命令语法通过，Git同步清单核对无忽略遗漏。报告audit_reports/mizar_s1_text71437_ced48_audio8_read3_validation.json。
真实Torch/autograd、生产资产加载、3090显存与八卡训练未执行，不声明GPU PASS；未代为commit/push或远程提交。

经GitHub同步后，远程仓库根执行bash code/RSmol/run_mizar_s1_gbs128_text71437_mesh_ced48_audio8_read3_lora_r8_3090.sh。
完整提交、显式输出、同run恢复和精确Git清单见新包README；既有评测器尚未登记新合同。
本条仅前置，以下原RM全部字节完整保留。

## 2026-11-23：隔离实现 MyEval MMAR8 三模型全排列评测及 A4/A8 零 seed 干预

用户授权按既定计划复制隔离后实现。新增 code/RSmol/myeval_mmar8/、run_myeval_mmar8_4090.sh，
复制既有 ced_eval_20261122 的严格历史源码/模型加载及生成流程；既有正式评测、训练、模型文件均保持。
本轮开始时 3529 份 tracked Python/Shell/JSON 的 normalized-LF SHA 全部保持，库存见本包 source_guard.json。

固定 base 为 mizar_s1_ced_small_gbs128_text71427_mesh_3090/formal_20261119_141531507533438，
read2 为 mizar_s1_ced48_audio7_read2_lora_r8_gbs128_text71427_3090/formal_20261120_111448563391250，
均 /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/ 下 formal/checkpoints/model--step-34626.ckpt；
第三模型 read2_zero48 使用同一 read2 checkpoint，完整参数严格覆盖/审计后，仅将投影后的 A4/A8 只读 seed 值置零。
保留最终音频 prefix、七槽及原七路 softmax 分母、全部原五槽读写、两轮 LoRA 的392矩阵和28物理/42执行；
不删槽、不重新归一化、不改权重、不训练。每题显式独立 context，每token forward 核查本题零context身份，拒绝跨题陈旧值。

标注本地 C:\Xlance\assets\MMAU analysis\MyEval\mmar8selected.jsonl，远程 /hpc_stor03/sjtu_home/jinwei.zhang/data/MyEval/mmar8selected.jsonl。
normalized-LF SHA a670c97eef24859c6dc015ba137e723fa2e7205d198a0b4d234ced0e642b7815；8音频/67自定义题，
53选择题（P29/S11/W7/R6）和14开放题（含caption），只用 questions 的题目/选项，原MMAR问题和旧模型回答不进自定义推理。
按选项索引全排列并重新标a..e；2选需2/2，3选需6/6，4选至少21/24，5选按用户明确要求至少115/120。
734次排列+14开放=每模型748次生成；按原题通过与否统计四维和总ACC（分母53），不是按734次排列加权。
开放题只生成不评分，保存逐题raw及三模型并排MD/JSONL。保留原MMAR来源分类，不自动等同于新题能力维度。

四个独立作业为三模型各MyEval8，及read2_zero48额外完整1000题MMAR；共3244次生成。
完整MMAR使用原问题/原固定选项及官方完整评分，不对其1000题另做全排列。
每排列仍按约定将原始生成直接交官方MMAR string_match，不增加字母parser、EOS清洗或语义打分。
官方词集合匹配忽略词序和角色；已查出6道自定义题存在错误选项与正确答案词集合相同，
README/验收报告及scores.json逐题标明；全排列不能消除此评分局限，后续严格parser须另立版本。
另5段音频超过20秒，保持原中心裁剪/右补零后10+10协议，dataset_audit记录标注推算裁剪区间，可能丢失首尾证据。

FP32/eval/seed1234/TF32off、mono32k/fixed20、紧凑整体小写题面、原EOS后缀/PAD!、prompt256/prefix383/首logit382，
无mask/无KV/每token全序列重算/argmax最多300及首EOS停止保持。实际prompt token和解码音频指纹逐题记录，比较时一致性核对。
两checkpoint均绑定历史训练Git 8a9f1f76722e77cba4be429a578c63fdcf6ee527；不能用已演进的当前同名base训练目录。
只git archive指定训练后端和共享源码到新 log/myeval_mmar8_sources，逐文件/训练code_digest校验，旧正式缓存不变。
提交前八音频标注/路径CPU预检、两checkpoint各一次mmap合同/源码预检，失败目标不提交、其他继续。
全部pdgpu-4090、1GPU/8CPU/32G/1node、原镜像和mellow_c8204d8，无额外GPU smoke。

默认输出 <run>/eval/myeval_mmar8_v1/<alias>/<myeval8|mmar>/model--step-34626/；四目录隔离。
源码/权重/runtime/标注/任务/音频文件/scorer/门槛/干预身份锁定，追加raw/fsync/断点续跑，完整坏行拒绝，未完成不出完整分数。
compare/rescore仅CPU读取完整保存产物、校验raw/输入/scorer/代码并重算；源评测目录只读，不改其进度/分数/报告。
GitHub同步后远程仓库根 bash code/RSmol/run_myeval_mmar8_4090.sh all 提交四项；单项/预览/预检/续跑/比较和精确同步清单见本包README。

本地联合33项最终32通过，1真实微型CPU模型测试缺Torch/Transformers/Safetensors明确跳过；
覆盖3x748及额外1000完整尺寸合成流程、四门槛、同源题分母、数据隔离、真实Git/Bash、原核心AST、断点恢复、
真实未改MMAR官方scorer CLI及既有loader/hooks的5项回归。NumPy执行实际生产七槽混合/读写方法核对零seed与7路分母。
官方CLI测试仅补齐未调用的tqdm显示导入依赖，评分实现不替换；生成/解码/CUDA及bulk fsync在批量合成测试明确模拟。
初次发现重复排列ID检查缺口已补齐；随后评分测试缺tqdm及Windows环境变量测试夹具恢复问题已修正，最终复验通过，运行报告保留历史失败。
报告 audit_reports/myeval_mmar8_validation.json；未读取远程生产权重/音频、提交真实vc作业或commit/push，不声称生产4090 PASS。
本条仅前置，以下原RM的525110字节完整保留，原SHA256为1d1fcb12826d97ed479e48e682ec577dacad70c009c89c184164aa81980e7110。

## 2026-11-23：修复audio7_read2校验接口，新增三循环71437及两checkpoint八项4090评测

用户授权按计划实现。原read2报错由评测器向历史validate_audio_read2(model)误传fresh=False导致，
本地从固定Git真实函数复现相同TypeError；普通read2校验本就只检查训练后结构/存储，不需要fresh。
修正text71427_ced_eval/runtime.py及ced_eval_20261122/runtime.py各新增5行明确read2分支，只传model；
ar6/wfuse支持fresh的原调用保持，训练源码/权重加载/数据/生成/评分不改，不捕获异常跳过审计。

新增独立code/RSmol/ced_eval_20261123/及run_ced_eval_20261123_4090.sh。
固定targets.json为用户指定71437 formal_20261121_150120579947686及read2 formal_20261120_111448563391250，
均formal/checkpoints/model--step-34626.ckpt，各ReasonAQA5000/MMAU test-mini/MMAR/MMSU，共8项；旧19项不自动重投。
别名mesh_71437、audio7_read2。全部pdgpu-4090、1GPU/8CPU/32G/1node，原镜像/mellow_c8204d8。

三循环显式MizarText7_14x3_7MeshForCausalLM，28物理层/56执行，0..6,7..20三次,21..27；
六槽memory，四组write/read共8独立Linear(576,6)，16张量/27696参数；路由在执行7/21/35/49层后。
read2保留42执行、392矩阵两轮LoRA、CED4/8两个独立MLP/两七槽audio read，完整新增参数4731278。
严格源码/架构/来源/资产/完整state_dict、FP32/finite/绑定及训练后值审计；不恢复或重新初始化optimizer/RNG。
只读forward hooks核对56次轨迹及4组router边界；read2复用原42次/LoRA hooks，memory每完整forward重建。

三循环训练后端固定75dcda3a7bcd8765044b14ecd4e408fe33dfdda6，code_digest=ea3677917df06121dfb0cbbc6254f2cd5b707ea4787bfd3eb9e5f4daa1fece9d；
read2固定8a9f1f76722e77cba4be429a578c63fdcf6ee527，原f0ab5b...code_digest保持。
仅git archive各训练目录/对应x2或x3共享模型/合同/release到新共享log/ced_eval_20261123_sources，逐文件SHA/库存固定。
动态隔离x2/x3共享包并核对实际导入路径；不扩写旧按revision缓存清单。当前评测器及紧凑MMSU保持当前checkout。
CPU预检每checkpoint一次，核对合同/源码及真实函数签名再申请GPU；失败目标不提交，其他继续；GPU再严格模型审计。

推理/评分与上一版核心函数AST对齐：FP32/eval/seed1234/TF32off、mono32k/fixed20、prefix383/首logit382、
PAD!/EOS0/原EOS后缀分词顺序、无mask/无KV/全序列重算/argmax最多300及首EOS停止。
Reason原seed1234固定5000及完整答案exact；MMAU/MMAR各1000原raw官方评分；
MMSU最新紧凑全小写四槽，原答案文本包含v2/官方5000分母不改；GT不进生成输入。
完整覆盖、身份/进程锁、raw坏行拒绝与断点续跑保持。

新输出<run>/eval/ced_eval_20261123_v1/<task>/model--step-34626/，MMSU task=mmsu_compact_lowercase_v1。
旧失败/半程输出保留，read2本次从新目录重跑；本批次之后中断同身份可续跑。
日志/提交报告code/RSmol/log/ced_eval_20261123，最终状态看各evaluation_report.json；READY_FOR_GPU/SUBMITTED不代表推理PASS。
GitHub同步后远程根执行bash code/RSmol/run_ced_eval_20261123_4090.sh all提交8项，或README八条单项命令择一。
无额外GPU smoke作业；未代为commit/push、远程读取生产权重/数据或提交真实作业。

首轮新包30项全通过。最终联合39项37通过2真实CPU张量因缺Torch/Transformers/Safetensors跳过；
包含实际audit_model及真实固定源码router/LoRA/parameter_audit函数（明确元数据张量/模块夹具，非模拟审计返回值），
原fresh错误/修复、两个旧入口、错层/形状/共享存储/LoRA未复位/dtype/来源拒绝，56次hooks和架构源码合同，
真实Git/Bash参数链、mock vc、两组各Reason5000/MMAU1000/MMAR1000/MMSU5000完整尺寸合成流程及续跑、原官方scorer。
联合初次一项历史整文件SHA守卫因本轮授权read2修复失败；保留历史报告，compatibility_reference登记精确前后SHA，
并确认其他函数AST不变；修正对应测试后7项MMSU回归及完整39项复验通过，初次失败记录保留。
2927份其他已有生产源码normalized-LF SHA保持，仅两旧runtime本轮授权修复；Python3.10/两入口/README5块Bash/whitespace通过。
报告audit_reports/ced_eval_20261123_validation.json；音频/Parquet/CUDA/生成及bulk fsync在全量合成流程明确模拟，不冒充生产4090 PASS。
本条仅前置，以下RM既有全部字节完整保留。

## 2026-11-22：HRM raw step3600重新完整9244步，seed1/BP5/升温后cosine隔离正式训练

按用户确认计划新增code/RSmol/text_hrm_reinit3600_bp5/，复用原text_hrm_h2l3模型/数据/官方Adam-atan2/真实DDP累积。
默认来源为用户指定/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/text_hrm_h2l3/formal_20261122_000344_4005340/checkpoint-step-003600。
只用根部raw权重/tokenizer，继承已训练gate、全部20层、Norm、tied embedding/head和固定zL_init。
不重新转换/折叠gamma/清gate/乘o_proj；优化器动量与计数从0建立，EMA.9999从加载的raw开始，RNG/数据游标重建。
来源3600仅作初始化血缘，本轮从1完整训练到9244；本轮中断后才用本新路线完整resume并继续总计9244。

P5/L5/H5/C5、H2L3、20物理/50执行、MagicNorm和causal padding保持；全程BP5：H1/L4/L5/L6/H2求导。
Prelude五层全部trainable/进入optimizer，E不detach，保留H1到E/Prelude的任务梯度路径。
首micro和首64micro完整累积后、optimizer/weight decay前，分别审计边界和每个Prelude物理层；grad存在/finite、每层聚合L2>0。
任何rank审计失败集体报错；每更新继续全参数缺失/非有限检查，不以weight decay造成的参数变化冒充任务梯度。

8GPU×micro2×GA64=GBS1024；Adam-atan2 beta(.9,.95)、全部唯一可训练参数WD.1、EMA.9999。
第1步3e-4，第462步6e-4，第9244步6e-5；前5%=round(9244*.05)=462，线性含首尾，之后cosine。
精确公式：s<=462为3e-4+3e-4*(s-1)/461；其后6e-5+2.7e-4*(1+cos(pi*(s-462)/8782))，optimizer更新前设置。
FP32主参数/状态/残差、BF16前向、FP32 Norm/CE、TF32off；不裁剪/无GradScaler/GradNorm/异常跳步。
原85片Parquet全局shuffle与rank分配用data seed1，rank内buffer4096用1+1009*rank；max1024/动态右pad/不packing。
全8rank/64micro统一有效next-token平均；固定L初值继承不随data seed改变；9465856名义样本，不承诺每篇文档恰好一次。

新入口run_text_hrm_reinit3600_bp5_3090.sh，CPU准备scripts/prepare_text_hrm_reinit3600_bp5.sh，GPU运行scripts/train_text_hrm_reinit3600_bp5_ddp.sh。
正式wrapper先校验原完整checkpoint SHA，在CPU仅复制raw模型/tokenizer到独立外部快照，成功后才vc submit；不反序列化旧training_state。
默认快照models/SmolLM2-HRM-H2L3-reinit3600-raw，记录完整来源marker/binding；同来源已验证快照可重复用，源随后清理不影响训练。
不存在源且无快照则拒绝，不换别的step；失败不提交GPU，无新增GPU smoke或全量CPU数据内容扫描前置。
pdgpu-3090/64CPU/256G/8GPU/1node、原镜像/rsmol；环境仅RSMOL_HRM3600_*，不继承旧resume变量。
默认输出/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/text_hrm_reinit3600_bp5/formal_<timestamp>_<pid>/。
每400及9244保存raw/独立ema/、完整optimizer/8rank RNG/数据游标/合同，最近3份正常为8800/9200/9244。
本轮完整resume必须新路线相同代码/依赖/配方/初始化/数据seed，输出到新目录；不恢复旧step3600训练态，不重置本轮已存状态。

本地联合42/42通过、无跳过：新路线13项及原HRM29项，含真实CPU raw3600合成checkpoint及非零gate继承、新optimizer/EMA状态，
全部9244个LR/BP位置、seed1真实Parquet顺序/重放、462/463边界完整恢复后下一更新逐值相同、保留/损坏/错路线/错LR/参数次序拒绝。
真实两进程Gloo/DDP全局梯度对照与逐层Prelude审计通过；实际正式启动+首64micro更新CPU控制流通过，CUDA/八rank通信明确模拟。
真实Bash→模拟prepare/vc/torchrun验证3090资源/含空格参数、准备失败不提交、resume跳过原来源准备。
原历史全仓guard早于后续已授权MMSU修改，报告明确用本任务开始时3280份tracked Python/Shell摘要替代该历史库存断言；全部保持。
首轮两项异常类型断言不符已修正；补查修正startup审计顺序并加入实际启动回归。原HRM及其他既有源码/测试不改。
Python3.10语法、三Bash与README四块命令语法、全部新增文件whitespace/Git可见性通过；Windows受限测试获准沙箱外离线运行。
环境Python3.13.5/Torch2.15.0+cpu/Transformers4.54.1，与远程Torch2.11/CUDA不同；不冒充3090/真实八卡/生产checkpoint PASS。
报告audit_reports/text_hrm_reinit3600_bp5_validation.json，精确Git同步与初始化/正式提交/完整resume命令见新包README。
未读取远程生产资产、提交作业或commit/push；以下RM既有全部字节完整保留。

## 2026-11-22：七个指定checkpoint的19项统一4090评测适配完成

用户授权按计划实现，新增独立code/RSmol/ced_eval_20261122/及run_ced_eval_20261122_4090.sh。
固定targets.json完整绑定七个用户路径，均step34626；MMSU7项，ReasonAQA5000/MMAU test-mini/MMAR各4项，共19项。
mesh_original/listen/loop_lora仅MMSU；audio7_read2/wfuse/mesh_reinit/smol_gbs128四项。
audio7_read2两组需求去重，其四任务从本批次新目录重跑，旧半程目录保留。
全部pdgpu-4090、单卡8CPU/32G/1node，原镜像与mellow_c8204d8。

所有目标复用当前同一评测数值和评分实现，MMSU统一最新紧凑全小写四槽，无只答字母指令。
FP32/eval/seed1234/TF32off、fixed20/32k、prefix383/首logit382、PAD!/EOS0、无mask/无KV/argmax300保持。
Reason固定5000manifest及完整答案exact；MMAU/MMAR原raw官方评分各1000；MMSU原答案文本包含v2及官方5000分母。
完整分母、坏行拒绝、身份锁/进程锁及断点续跑保持；真实生成/预处理/runner核心函数AST对齐原实现。

前五目标训练源码固定8a9f1f76722e77cba4be429a578c63fdcf6ee527，重训/普通Smol固定75dcda3a7bcd8765044b14ecd4e408fe33dfdda6。
仅git archive所需训练后端到共享log/ced_eval_20261122_sources，逐文件SHA/库存及各训练code_digest固定核对。
旧/重训MeSH同route但不同源码，严格区分；不放宽checkpoint/source合同，不用历史评测器覆盖最新MMSU题面。
每目标提交前CPU mmap合同预检一次，失败目标不申请GPU，其他目标继续；GPU再严格加载完整state并核对资产/架构。
MeSH保留28物理/42执行及各自音频分支/LoRA；普通Smol为标准HF LlamaForCausalLM的30独立层/0..29，无MeSH/LoRA。
重训额外核对原音频仅权重初始化来源与2e-4/2e-5配方；eval不初始化或恢复optimizer/RNG。
并发读取已核对源码快照不争用准备锁；run_identity/model_audit显式记录目标、训练route与源码revision。

新输出<run>/eval/ced_eval_20261122_v1/<task>/model--step-34626/，MMSU task为mmsu_compact_lowercase_v1。
提交报告和GPU日志在code/RSmol/log/ced_eval_20261122；各输出evaluation_report.json才是评测完成依据。
GitHub同步后，远程仓库根运行bash code/RSmol/run_ced_eval_20261122_4090.sh all提交19项；
或七个目标逐条提交，不能与all重复；README同时给出19条单项命令、预览/CPU预检/日志/只读比较方式。

最终新包35项28通过7真实CPU张量缺Torch/Transformers/Safetensors跳过；另7项紧凑MMSU回归全通过，总42项35通过7跳过。
覆盖真实Git快照/训练合同、七架构加载控制流/错route或同route错源码拒绝、真实Bash参数链和mock vc，
四组Reason5000、四组MMAU1000/四组MMAR1000、七组MMSU5000完整尺寸合成流程、原官方scorer和中断续跑。
2898份本轮开始前生产源码normalized-LF SHA保持，Python3.10/两入口/README5块Bash和whitespace通过。
首轮2项夹具错误已修正；长测期间曾修改缓存锁源码，旧身份保护如预期拒绝重评分；固定源码后完整重测通过，记录保留。
报告audit_reports/ced_eval_20261122_validation.json；模型/音频/Parquet/CUDA和bulk fsync合成模拟，未声称生产GPU PASS。
未读取远程权重/数据、提交真实作业、commit/push。本条仅前置，以下RM原字节完整保留。

## 2026-11-22：MMSU正式输入修正为紧凑格式＋全小写，等待用户指定重评范围

用户明确授权修正实现，后续具体待测模型/checkpoint再提供；本轮未挑选目标、未变动历史targets/excluded或提交真实作业。
共享mizar_s1_ced_mmsu_eval/dataset.prompt改为question a) choice_a b) choice_b c) choice_c d) choice_d整体lower。
逐字符对齐已有MMAU build_fixed_order_prompt(...).lower()及真实三题诊断compact_lowercase。
问题/选项外侧strip，保留全部四槽原顺序，null输入占位none；无新增Question/Choices前缀、模板换行或字母指令；GT/分类不入输入。
通用MMSU38个已有variant与text71427六路线共用同模板；原始元数据和raw不改写大小写。
原官方模板保留为dataset.official_prompt，仅诊断工具显式使用；历史Git快照无此函数时仍取该快照旧prompt。

两套MMSU protocol统一升级mmsu_compact_lowercase_ced_fixed20_raw_greedy_answer_text_v3，prompt_policy明确紧凑小写。
评分仍mmsu_answer_text_contains_v2，原解析/官方scorer/完整5000分母保持。
音频、模型类/权重严格加载、28/42或各自架构分支、FP32/无autocast/TF32off、PAD!/EOS0、prefix383/首logit382、无KV/argmax300保持。
真实生成/音频/runner核心函数AST保持；训练目录、共享模型、MMAU/MMAR/ReasonAQA数值实现未改。

通用MMSU默认eval/mmsu_compact_lowercase_v1/stepN；selected5/mesh48快捷入口同步新命名空间，官方release用mmsu_compact_lowercase_v1。
text71427 MMSU默认eval/text71427_ced_v2/mmsu_compact_lowercase_v1/<ckpt-stem>，显式output-root也使用新任务目录名。
其他三个任务默认目录保持。旧模板目录显式传入也在模型加载前被身份拒绝，raw/报告不覆盖；同版新协议继续原续跑。
旧rescore/detailed report及历史rescore_selected5路径保持，旧raw重新评分不能代替新模板重新生成。
剩余27目标调度器按新prompt_policy拒绝旧结果，原历史排除清单不代表新题面已完成，具体重评范围等待用户。

本地联合134独立用例最终125通过、9真实ML/音频/Parquet依赖缺失跳过；第一轮47项针对检查通过。
覆盖题面与MMAU精确对齐/GT不泄漏/null不重排、通用38+六路线新协议与新默认路径、旧输出拒绝且字节保留、
通用5000题和六路线5000题合成流程逐行题面检查、断点续跑、旧raw离线重评分、原官方scorer、真实Bash+模拟vc资源/参数链。
联合初次1项旧源码保护未组合此前selected4/init0904授权注册；明确组合已有注册审计和本次前后摘要后，8项定向复验全部通过。
初次失败和后续通过均保留报告，不重复计数；mmsu_v2_audit的生产源码保护不再把历史测试脚本演进当作模型/benchmark改动。
2886份范围外生产源码normalized-LF SHA保持，12份明确授权生产实现/入口变更；旧快照不覆盖，compact_prompt_reference单列前后摘要。
Python3.10、Bash参数链与git diff --check通过；沙箱临时目录受限后获准沙箱外完成离线测试。
报告audit_reports/mmsu_compact_lowercase_validation.json；本地模型/音频/Parquet及bulk fsync明确模拟，未声称新模板全量生产GPU通过。
细节code/RSmol/mizar_s1_ced_mmsu_eval/COMPACT_PROMPT.md和各README；当前base旧权重仍要求匹配历史源码，未放宽strict source。
未commit/push或远程提交。本条仅前置，以下RM既有字节及用户本轮开始前修改完整保留。

## 2026-11-22：MMSU三题真实回传确认题面触发退化，数值布局对照通过

用户回传71427 base step34626三题对照，远程报告为：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced_small_gbs128_text71427_mesh_3090/formal_20261119_141531507533438/eval/mmsu_probe_20261122_112042_1279907/diagnostic_report.json。
证据来自用户粘贴日志，本地未独立读取服务器完整报告；不覆盖原本地NOT_RUN记录。
三题runner_parity均true，四题面共12项training_layout_passed均true，最终PASS_NUMERICAL_PARITY。
按工具实现，最终PASS还要求两音频解码器一致；训练683与推理383/384的首/第二答案位置logits在容差内一致且argmax相同，首自由生成token一致。
这些证据仅覆盖本checkpoint/三题的对应检查，不推广为所有token/所有模型无bug，也不代表答案正确。

官方原大小写题面重现ppe/ibe循环及无关文本；仅改小写仍混乱/复述反驳指令；紧凑原大小写仍输出south continent/dered sibling/humour。
紧凑全小写分别生成c) india、a) new zealand、c) singapore，均正常EOS结束。
此前用户提供GT分别India、New Zealand、Australia，按原v2解析核对为true/true/false；第三题仅格式恢复、仍答错。
官方小写第三题同时提australia与singapore，原v2会命中文本，但不能据此认为生成正常。
三题是已知异常样本而非随机抽样，不把2/3当完整MMSU分数。

同权重/音频/生成设置的受控题面变化足以触发或解除这三题的退化，支持输入模板/大小写适配问题。
仅lowercase不够，四case未独立拆分instruction/换行/Question/选项符号，不能单独断言某一项是唯一原因。
新旧MMSU实现一致只保证复现旧口径，未保证官方模板适配普通QA小写训练分布；此前仅复用旧模板的评测适配不充分。
正式处理方向为统一MMAU构造器的紧凑小写题面、原模型/音频/greedy和评分保持，并另立协议/新目录，所有比较模型统一重评。
本轮用户询问结果含义，仅记录与解释，尚未改正式评测题面、提交作业或重跑5000题。
README及audit_reports/mmsu_inference_review_validation.json追加user_supplied_remote_followup；原本地验收和生产代码保持。
RM仅前置，以下原字节完整保留，未commit/push。

## 2026-11-22：HRM转换layer5逐层校验误拒绝修正

用户远程转换在阶段2的target layer5报max_abs=1.52587890625e-5；旧校验为逐元素allclose(atol3e-6,rtol3e-5)。
gamma折叠使(RMS(x)*gamma)@W.T变为RMS(x)@(W*gamma).T，实数等价但FP32乘加次序与存储舍入不同；
接近零的输出元素可能触发原绝对容差。之前微型hidden16测试未充分覆盖生产576维和训练后数值规模。
本地真实576/1536维、GQA9:3合成block已复现旧allclose拒绝，max_abs约2.24e-5；独立FP64参考通过。
这支持舍入误报判断，真实远程权重仍需重跑新校验，不宣称实际生产转换已经通过。

仅修改本路线conversion.py的审计，不改变模型forward、权重转换公式、训练配方或其他路线。
先逐张量精确校验20层映射、无参数Norm类型/eps、QKV/gate-up gamma列折叠、零attention gate与o_proj×2。
FP32逐元素预算采用3e-6+3e-5*(当前token源输出RMS+abs(当前源元素))，另检查每token误差RMS预算3e-6+3e-5*源RMS。
不以全batch极值扩大其他token容差；若旧逐元素allclose未通过，额外独立FP64 Norm/投影/RoPE/causal attention/MLP，
分别比较源FP32、目标FP32与各自FP64参考，以及实际已存储折叠权重的FP64前后差（更严3e-7/3e-6预算）。
不能仅调用model.double()冒充全FP64参考，因为现有Norm内部会强制float32。模型参数和生产计算dtype不改。
conversion_audit.json保留每层误差/预算比、旧allclose状态及必要FP64复核；真正的张量或forward错误继续硬拒绝。

新增三项回归：生产维度舍入压力及FP64参考；gate/o_proj/gamma/层映射/eps/非有限故障拒绝；正确张量但错误forward拒绝。
本地CPU完整30/30通过、无跳过，含原两进程DDP、转换重载、checkpoint和数据恢复；3237份原源码摘要保持。
Python3.10语法、Bash/README语法、git diff --check通过；环境仍Python3.13.5/Torch2.15.0+cpu/Transformers4.54.1。
报告audit_reports/text_hrm_h2l3_validation.json已更新；Windows临时目录/Bash受限后获准沙箱外进行合成离线测试。
该远程失败发生在staging创建/目标发布之前，正常Python异常的finally会释放conversion lock；无须删除权重或目录。
本地提交修复并GitHub同步后，远程git pull --ff-only，再运行bash code/RSmol/scripts/convert_text_hrm_h2l3.sh；
转换通过后才提交bash code/RSmol/run_text_hrm_h2l3_3090.sh。未替用户commit/push/远程转换或提交训练。
本条仅前置，以下既有RM字节完整保留。

## 2026-11-21：20层P5/L5/H5/C5 HRM H2L3隔离文本转换与正式训练实现

按用户最终确认，先文本后音频；本次仅新增`code/RSmol/text_hrm_h2l3/`及三份独立Shell入口。
从远程原30层SmolLM2取零基层号0,1,2,3,4,5,7,9,11,13,15,17,19,21,23,25,26,27,28,29；
目标P0..4/L5..9/H10..14/C15..19，20物理层、50次执行、102420288独立参数。
E=无参数RMSNorm(Prelude(embedding))，H0=E/L0=固定向量；两轮各L三次后H一次，末H进Coda/原norm/head。
独立L/H权重各自跨调用复用；hidden576/MLP1536/GQA9:3/RoPE100000/tied head保持。
中段MagicNorm无参数PreNorm保留源eps1e-5，L/H出口及Prelude入口eps1e-6；
逐通道sigmoid attention gate在o_proj前，零gate及o_proj×2；源Norm gamma折叠进QKV/gate-up列。
固定L按官方fmod截断近似、CPU seed0生成FP32持久buffer；不训练、不逐次采样、不跨batch carry。
严格转换验证源库存/finite/绑定、逐层折叠补偿、实际50次轨迹/Norm调用/因果性、保存重载tensor/logits/tokenizer；
原源SHA复核，拒绝已有输出，不覆盖共享资产。整体HRM不宣称与原30层logits等价。

全部causal与真实padding mask，所有有效next-token监督，原85片Parquet/seed0分rank/buffer4096、max1024/动态padding/无packing。
8GPU×micro2×GA64=GBS1024，9244更新；官方Adam-atan2 beta(.9,.95)、全部唯一参数WD.1、EMA.9999。
第s次更新前LR=3e-4*min(s/3000,1)，3000步后恒定；无cosine、梯度裁剪、GradScaler或spike skipping。
BP：1..924为H1/L6/H2，925..1848加L5，1849..9244再加L4；E不全局detach，Prelude从首步收到任务梯度。
FP32参数/优化器/残差，BF16前向、FP32 Norm/CE，TF32关闭；loss为全8rank及64micro有效目标token的统一平均。
每400及9244保存raw HF、独立ema/、全部optimizer与8rank RNG/游标/合同，最近3份正常为8800/9200/9244。
完整resume用新output目录、同源码/数据/依赖/配方，继续总计9244；当前shard起始RNG重放恢复shuffle buffer。
数据身份为名称/大小/mtime_ns，不做全24GB内容哈希，不承诺所有有效文档恰好一次或CUDA bitwise exact。

入口：`scripts/convert_text_hrm_h2l3.sh`、`scripts/train_text_hrm_h2l3_ddp.sh`和`run_text_hrm_h2l3_3090.sh`，均位于code/RSmol。
pdgpu-3090/64CPU/256G/8GPU/1node，原容器、rsmol；直接formal，无新增历史smoke或全量CPU数据扫描前置。
默认转换产物`/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2-HRM-H2L3-P5-L5-H5-C5`；
训练输出`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/text_hrm_h2l3/formal_<timestamp>_<pid>/`。
音频训练、MeSH、旧评测适配均未加入本路线；既有模型/训练实现不改。

本地真实CPU回归27/27通过、无跳过；包括实际两进程Gloo/DDP生产累积BP3/4/5与独立全局梯度对照，
真实微型Llama转换/重载/因果性/Prelude梯度、非平凡gamma、完整optimizer/EMA/RNG恢复后下一更新一致、
Parquet跨buffer/shard/epoch重放、85片manifest启动路径、checkpoint最近3份保留及损坏拒绝、真实Bash模拟vc/torchrun。
生产参数量用meta device核对；Python3.10语法、Bash及README命令语法、全部新增文件whitespace检查通过。
3237份原tracked Python/Shell normalized-LF SHA保持；原辅助函数AST保持；官方optimizer仅清两处空行尾空格、算法AST保持。
验证用Python3.13.5/Torch2.15.0+cpu/Transformers4.54.1，与远程Torch2.11/CUDA不同；不冒充3090/八卡GPU PASS。
报告`audit_reports/text_hrm_h2l3_validation.json`，详细Git清单、转换/提交/完整恢复命令见新包README。
Windows测试临时目录/Bash管道受沙箱限制，获准沙箱外运行同一离线合成测试。
未读取远程生产权重/数据、未提交作业或commit/push；3090显存与真实八卡运行仍待远程验证。
本条仅前置，以下RM既有全部字节保留，包括用户本次任务开始前的修改。

## 2026-11-21：MMSU低分/重复生成复核，新增题面与真实训练logits三题诊断

用户反馈多个架构MMSU个位数、三题accent_identification生成无关内容与重复，补充同checkpoint其他benchmark回答正常。
源码逐函数AST确认：text71427新旧MMSU的read_audio/decode_audio/generate/prefix_and_decode一致，
execute/run/summarize一致，dataset/parsing/scorer复用同对象；未发现新适配器改动这些生成或评分步骤。
核对六训练路线：普通QA经text_pair小写转换；训练EOS后缀、PAD!、prompt256、prefix383、attention_mask=None，
answer_loss取382:-1预测answer300，推理取prefix最后logit382，无静态off-by-one；完整683与增量前缀的真实数值仍需GPU验证。
音频mono32k/fixed20及whole CED、FP32/无autocast/TF32off、无cache全重算和完整模型/分支同训练类；eval关闭mapper dropout为预期。
明确差异：MMSU保留官方原大小写/Question:/换行/A.选项及only A/B/C/D指令，而其他正常MMAU/MMAR使用紧凑小写a)格式。
既有v2忽略生成字母、按完整GT文本包含评分，与字母指令不协调；该旧口径此前由用户明确指定，未暗改指标。
格式冲突可解释纯字母被判错，但不能单独解释无关重复生成。题面分布敏感是待实测假设，不宣称根因/修复已确认。

新增隔离code/RSmol/mizar_mmsu_inference_probe/及run_mmsu_inference_probe_4090.sh。
支持text71427和legacy已有MMSU后端，默认精确三题ID；官方/紧凑两格式×原大小写/小写四对照，保留全部选项与None。
每题四次自由生成后，再独立用GT做teacher-forced诊断，GT不进入任何自由生成或正式预测。
比较真实Mellow.forward的683长logits[382]/[383]与prefix383及prefix+首答案embedding的LM调用，记录max差/argmax/首token。
另比较同一小写官方题面的MMSU和MMAU runner token IDs、两音频解码器、prompt IDs/mask、prefix/波形SHA和实际模型审计。
每个4090单卡8CPU/32G作业最多15条自由生成，无benchmark分数；PASS_NUMERICAL_PARITY仅表示数值/runner/音频一致。
新增输出必须不存在，不覆盖或续跑正式结果；生产评测/训练/模型及旧诊断完全不改。

当前base训练目录已改重训LR2e-4新配方，旧34626需要历史匹配源码，严格source hash不放宽。
提交器可--source-revision 8a9f1f76722e77cba4be429a578c63fdcf6ee527，将Git code/RSmol快照解包到共享log子目录；
该revision的26份base .py/.sh与原评测protected_sources一致，真实ckpt合同仍由原loader核验。
--implementation-root选择历史code/RSmol后端，并验证导入路径；不切换当前训练源码/分支，不把登录/tmp交给GPU节点。
以用户此前71427 base的formal_20261119_141531507533438/model--step-34626为例的精确提交命令见新README。

本地联合40项：39通过，1真实CPU小型MeSH测试缺Torch/Transformers/Safetensors/Torchaudio/Soundfile跳过。
新工具12项定向复验11通过/1跳过；原MMSU22项及旧三题诊断6项通过，2880份既有Python/Shell/JSON normalized-LF SHA保持。
真实Bash→Python预览+模拟vc、含空格参数/4090资源、Git历史快照独立进程导入、合成数值错位/首token不符拒绝通过。
Python3.10/Bash语法和git diff --check通过；沙箱临时目录受限后获准沙箱外执行离线测试。
报告audit_reports/mmsu_inference_review_validation.json；模型/音频/GPU在本地诊断测试中明确模拟，真实权重/服务器结果未执行。
未远程提交、commit/push；正式MMSU题面及分数尚未更改。本条仅前置，以下RM原字节完整保留。

## 2026-11-21：原始SmolLM2 + CED-small隔离GBS128正式训练，3090/64CPU

按用户确认计划，从原普通CED-small GBS256完整复制隔离，新增
`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs128_3epochs_ced_small/`
和入口`code/RSmol/run_mizar_s1_ced_small_gbs128_3090.sh`。
用户补充指定pdgpu-3090、64CPU、256G、8GPU、单节点；原镜像和mellow_c8204d8保持。
原GBS256训练/入口、其他路线、共享模型与全部已有评测代码不改，3166份tracked源码LF SHA保护。

文本仍从`/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2`初始化，原始30个独立物理层、hidden576、
全量LM训练，无递归/MeSH/LoRA。冻结eval CED-small、原官方freq_merge_126 mapper和外置Identity保持；
不加载既有音频checkpoint作为初始化。唯一训练配方变化为micro8→4：8GPU×micro4×GA4=GBS128，
3epochs/每epoch11542更新/总34626，沿用round(5%)得到warmup1731；每epoch消耗1477376行、丢弃116行。
LM max/min LR3e-4/3e-5，mapper6e-4/6e-5；原AdamW/GradScaler/GradNorm/LambdaLR/FP32和TF32关闭保持。
原hybrid1477492行、来源范围/顺序/seed、fixed20中心裁剪、整段mel/BN/时频排列、683布局、
S1 prompt/answer EOS、PAD!/EOS0、attention_mask=None及answer-only shifted CE、rank内token mean→GA4→DDP保持。
21份模型/数据/优化器/staging等文件normalized-LF一致，完整trainer仅描述/报错字符串变化，更新计算完全继承。

保存5771/11542/17313/23084/28855/34626及model--epo-3.ckpt；run.sh完整34626步PASS检查同步。
新route为ced_small_mizar_s1_fixed20_gbs128_v1，独立output/log/job/index-cache/tmpfs和resume身份。
默认输出`outputs/RSmol/mizar_s1_ced_small_gbs128_3090/formal_<timestamp>/formal/`。
CPU index、共享音频立即训练/默认4workers后台复制、optimizer边界8rank MIN一致切换、先reap再owner/token清理保持；
tmpfs保留原守卫前缀`/dev/shm/mizar_s1_gbs256_ced_small_gbs128_<token>`，实际GBS128由合同明确记录。
直接formal，无新增smoke前置；完整恢复保存原模型/optimizer/scheduler/scaler/GradNorm/8rank RNG和数据游标，
只接受本新路线相同源码/资产/数据/依赖/配方checkpoint，沿用原run root，拒绝旧GBS256完整恢复。

本地`python -B tests/validate_mizar_s1_ced_gbs128.py`：56项执行通过、15项真实CPU张量测试因缺依赖明确跳过。
通过实际runtime配置/六保存点、训练geometry拦截、真实checkpoint writer全状态/8rank字段、实际恢复代码rank选择/跨合同拒绝、
16样本rank游标、原正式完成检查、真实Bash模拟vc资源/含空格路径/失败清理、真实tmpfs守卫和原GBS256回归。
Python3.10、2份Bash及4块README命令语法与Git同步清单通过；3166份原源码摘要保持。
官方mapper AST、文本/RNG1344组、tokenizer8组、34627个LR位置误差0、GradNorm10000组对照通过。
Windows沙箱拒绝测试临时目录后获准沙箱外完成同一离线回归；fixture不冒充真实autograd或8GPU恢复。
报告`audit_reports/mizar_s1_ced_gbs128_validation.json`，包内reference_audit为本次审计、parent_reference_audit仅母本历史；
original_files_sha256及两份审计JSON明确放行普通Git同步。完整实现、精确Git提交及恢复命令见包内README。
未读取远程权重/数据、提交真实训练或commit/push；3090显存、生产权重加载及真实训练结果待远程执行。
本条仅前置，原RM字节完整保留。代码经GitHub同步后，远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_gbs128_3090.sh
```

## 2026-11-21：已训练7–14×3–7六槽MeSH接原CED-small/projector，隔离GBS128/3090音频训练

按用户确认计划，从原mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small完整复制隔离，新增
`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71437_mesh_ced_small/`
及入口`code/RSmol/run_mizar_s1_gbs128_text71437_mesh_ced_small_3090.sh`。
默认文本来源为用户指定的
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x3_7_mesh/formal_reinit1200_seed1_20261119_084545_3432609/checkpoint-009244`。
无需重新转换，显式MizarText7_14x3_7MeshForCausalLM加载全部LM/tokenizer及四组已训练routers；
校验完成标记/9244步/四种schedule别名/来源映射，逐张量核对FP32/finite/库存及embedding-head绑定。
28物理层/56执行，0..6、(7..20)×3、21..27；六槽全683位置瞬时memory，八router/16张量/27696参数。
原prefix输出query/value、loop输入query/输出value保持；不重置routers，不读文本training_state.pt。
音频optimizer/scheduler/GradScaler/GradNorm/RNG/游标从step0新建，seed1234及1234+rank。

原CED-small离线strict/冻结eval、whole20 mel/BN分段及正确时频排列、逐样本dB保持；
原freq_merge_126 mapper随机训练，含完整频率MLP/global/位置/audio-type/refinement，dropout.05、resampleFalse、外置Identity。
原hybrid1477492行、fixed20中心裁剪、S1 prompt/answer EOS及原截断/PAD、683布局和answer-only shifted CE保持。
用户确认pdgpu-3090/64CPU/256G/8GPU单节点，micro4×GA4=GBS128，3epochs/34626更新/warmup1731。
LM/routers maxLR3e-4、mapper6e-4；原FP32/无autocast/TF32关闭/GradScaler/AdamW/LambdaLR/GradNorm保持。
loss仍rank-local有效token mean→GA4→DDP均值；不继承文本seed1/BF16或其他音频的统一LR2e-4配方。

独立route/output/log/index/tmpfs；原CPU index、共享音频立即训练/4worker后台复制、optimizer边界8rank MIN集体切换保持。
tmpfs保留mizar_s1_gbs256_安全前缀及text71437独立后缀/token，停止reap producer后再核对owner清理。
直接formal，无新增smoke/人工放行前置；保留真实来源探针，首micro审计三轮输入输出梯度后立即释放引用，检查全部16router梯度。
保存5771/11542/17313/23084/28855/34626及epoch3，完整模型/AdamW/scheduler/Scaler/GradNorm/八rank RNG和下一数据游标。
恢复须本新路线同源码/资产/文本来源/数据/依赖/配方、原外层run-root；恢复前检查完整字段/合同SHA/几何/游标及八rank RNG。
原路线和共享文本实现不改，旧评测器尚未登记本新合同，需后续单独适配。

本地75项执行通过、32项真实ML依赖测试明确跳过，PASS_LOCAL_WITH_SKIPS；3166份原tracked源码LF SHA保持。
包括实际生产forward控制流的独立NumPy三循环/六槽递推、分片16router库存/错误tensor拒绝、恢复实际分支/rank3 RNG、
原完整epoch更新循环/优化器/数据AST、真实Bash+模拟vc、CPU index/后台复制/失败清理及真实tmpfs守卫。
官方mapper AST、文本/RNG1344组、分词8组、34627个LR位置误差0、GradNorm10000标量对照通过。
Python3.10/Bash及README命令语法通过；Windows沙箱阻止临时目录/Bash管道后获准沙箱外执行离线回归。
报告`audit_reports/mizar_s1_text71437_ced_small_validation.json`及包内reference_audit.json；源快照JSON明确Git放行。
真实生产权重加载、3090显存、八卡训练/恢复未执行；未访问远程资产、提交作业或commit/push。
本条仅前置，以下RM既有字节完整保留。完整配置、同run恢复及精确Git同步清单见新包README。
GitHub同步后在远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71437_mesh_ced_small_3090.sh
```

## 2026-11-21：普通71427 CED音频从step34626仅权重重训3epochs，全局LR2e-4/2e-5

按用户要求直接修改现有`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced_small_3090.sh`及其配套训练代码，
默认`--init-checkpoint`为：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced_small_gbs128_text71427_mesh_3090/formal_20261119_141531507533438/formal/checkpoints/model--step-34626.ckpt`。
这是新一轮训练：完整继承音频projector、全部LM/已训练routers及冻结CED，重新建立optimizer/scheduler/
GradScaler/GradNorm/RNG/数据游标，从step0重新warmup1731并完整训练3epochs、34626更新。
来源34626/epoch3只作权重来源记录，不跳过本轮训练，不恢复其AdamW动量、LR、RNG等训练状态。

所有可训练参数（LM/router/projector）统一max_lr=2e-4、min_lr=2e-5，不再对mapper使用两倍LR。
原8GPU×micro4×GA4=GBS128、pdgpu-3090/64CPU/256G/单节点、镜像和mellow_c8204d8、
FP32/原GradScaler/AdamW/GradNorm/LambdaLR、S1 prompt和answer EOS、fixed20中心裁剪、数据及staging保持。
默认新run目录为`formal_reinit34626_lr2e4_<timestamp>`；保存点仍5771/11542/17313/23084/28855/34626和epoch3。

新增包内audio_initialization.py：登录CPU只读源run的formal/runtime.json/合同/文件metadata，不反序列化权重；
计算节点绑定checkpoint/runtime SHA和来源步数，CPU mmap checkpoint后只使用state_dict，在优化器创建前strict加载。
逐张量校验完整inventory/shape/dtype/finite、冻结CED与配置assets一致、embedding/head源值及绑定、12router及projector完整；
加载后全部模型值精确相等，记录AUDIO_WEIGHTS_INIT_PASS和model_initialization。
来源旧LR和源码hash允许与新配方不同，但checkpoint内部合同SHA必须与其自己同run runtime一致；
缺失/错误架构、分支模型、伪造步数或矛盾别名均拒绝。文本9244仍作结构/tokenizer bootstrap，最终值由音频权重覆盖。
--resume-checkpoint仍为本次新配方同run完整恢复（须相同init来源），不会重新执行权重初始化；
旧配方checkpoint只可用于权重初始化，完整恢复/严格历史评测须用与其保存时匹配的Git源码版本。

本地回归64项通过，33项真实Torch/Transformers/Torchaudio等依赖测试明确跳过。
新增权重初始化/源合同、final checkpoint可作为新起点、统一LR实际分组与起终点、config绑定和Bash参数链验证；
新增两项真实小模型测试覆盖projector/LM/router继承、旧状态不恢复、新optimizer/step0及两步新训练、
缺张量/dtype/nonfinite/tied冲突和源文件保护，本机缺依赖未执行。
3187份本任务范围外tracked源码LF SHA保持，原文本模型/其他训练分支/评测源码不改；Python3.10/Bash语法和git diff --check通过。
原官方函数对照继续通过（mapper AST、文本/RNG1344、tokenize8、LR34627位置及GradNorm10000）；
参考审计明确记录本次统一LR及音频仅权重初始化差异，不再声称优化器LR与母本相同。
报告audit_reports/mizar_s1_text71427_ced_small_validation.json；沙箱外本地离线测试获准执行。
未读取远程资产、提交真实训练或commit/push；实际源权重/3090显存及重训结果仍由服务器任务确认。
本条仅前置，以下RM既有字节完整保留。GitHub同步后正式提交：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced_small_3090.sh
```

## 2026-11-21：修复四模型评测提交的别名错配，新增CPU预检与4090入口

用户报告MMAU/MMAR/MMSU在checkpoint身份校验阶段失败，MMSU generated=0。
用户补充的listen runtime.json为正确的listen/formal路线；其失败报告却记录eval_variant=base、training_route为普通base。
据此确认listen被按base模型提交并拒绝；不据此推定其他所有失败的具体字段或权重损坏。
保留严格合同校验，新增逐字段expected/actual及checkpoint/runtime模型别名诊断；不放宽为接受其他路线。
提交器默认在申请GPU前做CPU预检：runtime/ckpt header/step/合同及训练、共享源码；同一checkpoint四任务只读一次。
CPU通过后仍由原GPU loader严格审计资产与完整张量；CPU不构造模型、不读optimizer张量值、不使用CUDA。
显式错误alias拒绝；可选auto按runtime.json精确注册route/完整formal合同SHA识别，再核验ckpt内部route。
新增run_text71427_ced_eval_4090.sh；旧5090入口兼容，所有任务均默认pdgpu-4090/单卡8CPU/32G。
默认输出改为<run-root>/eval/text71427_ced_v2/<task>/<checkpoint-stem>，保留旧v1失败记录与身份锁。
原推理、预处理、题面、manifest、greedy和评分函数不变，训练目录、共享模型、旧评测源码保持。

本次用户先评测四个model--step-34626.ckpt，固定清单code/RSmol/text71427_ced_eval/rerun_20261121.json：
base formal_20261119_141531507533438；audio7_read2 formal_20261120_111448563391250；
listen formal_20261119_141724655549596；loop_lora formal_20261119_141712678007968。
全部完整绝对路径取自用户；wfuse/ar6不在这次16项重跑清单。产物内容/远程训练与评测PASS未代为核验。
远程仓库根执行：bash code/RSmol/run_text71427_ced_eval_4090.sh batch all --targets-json "$PWD/code/RSmol/text71427_ced_eval/rerun_20261121.json"。
也可将all分别换为reasonaqa5000、mmau、mmar、mmsu，各提交四模型；两种方式择一。
--preflight-only仅做CPU检查；READY_FOR_GPU不是推理通过，SUBMITTED仅代表vc提交成功。
日志/提交诊断在code/RSmol/log/text71427_ced_eval，完整结果在各run的v2 evaluation_report.json。

本地完整验收50项：44通过，6真实CPU张量因缺Torch/Transformers/Safetensors明确跳过。
覆盖本次base/listen错误复现、提交前拦截、auto精确绑定、实际CPU预检控制流、16项清单/4090参数、
失败继续/单checkpoint只预检一次、真实Bash参数链、六模型四任务完整尺寸合成流程与续跑、原函数AST和协议对齐。
3239份原源码normalized-LF SHA保持，Python3.10/Bash语法及git diff --check通过。
Windows沙箱再次阻止测试临时目录后，获准沙箱外完成离线回归；不读取远程资产或提交真实作业。
报告audit_reports/text71427_ced_eval_debug_validation.json；原验收与4090队列记录保留并链接本次报告。
未commit/push；本条仅前置，以下既有RM原字节完整保留。

## 2026-11-21：六模型四项评测全部默认改为pdgpu-4090

按用户要求，将text71427_ced_eval/submit.py统一默认队列改为pdgpu-4090，覆盖六模型的
ReasonAQA5000、MMAU test-mini、MMAR、MMSU全部24种组合及批量提交。
保留原run_text71427_ced_eval_5090.sh兼容入口名，现有命令直接使用，无需额外传--queue。
单卡/8CPU/32G/1node、模型/数据/推理/评分实现保持；显式queue覆盖功能仍保留。
README和原有队列断言同步，新增实际vc参数的4090断言。
12项定向回归全部通过，含24种绑定、真实Bash参数链、模拟vc失败继续、3239份原源码SHA及原协议/AST保护。
Python3.10语法和git diff --check通过；使用已确认的沙箱外临时目录测试，不访问远程或提交真实作业。
原38项完整验收结果保留，队列复验单列audit_reports/text71427_ced_eval_validation.json的queue_4090_followup。
本条仅前置，以下既有RM字节完整保留；未commit/push。

## 2026-11-20：六条7–14×2–7 CED路线接入四项隔离评测，checkpoint显式传入

新增独立包`code/RSmol/text71427_ced_eval/`及入口
`code/RSmol/run_text71427_ced_eval_5090.sh`，不修改六个训练目录、共享模型或任何旧评测源码。
模型别名base、loop_lora、listen、audio7_read2、wfuse、audio7_read2_ar6，分别对应用户指定的
六条GBS128/text71427/3090音频训练路线；全部28物理层/42执行，完整保留各自MeSH、音频分支和两轮LoRA。
复用原ReasonAQA5000同一manifest/完整答案精确匹配、MMAU与MMAR原始输出官方评分、
MMSU官方大小写题面及mmsu_answer_text_contains_v2，不改变原数值推理或评分设置。

FP32/eval/seed1234/TF32off、fixed20/32k、126+1+256 prefix383、PAD!/EOS0、
原EOS后缀分词/截断、attention_mask=None、无KV完整重算、纯argmax300/首EOS停止保持。
后五条每题编码一次并显式逐forward传入(A4,A8)，每forward重建memory；七槽seed5/6只读。
严格加载完整音频state_dict，核对来源/代码/资产/runtime/geometry与张量库存/shape/dtype/finite、
绑定embedding/head；训练后分支fresh=False审计在推理冻结前完成，不重置已训练参数。
只读hooks核对42层轨迹、router/分支边界与两轮各98次LoRA投影，保留196调用/392矩阵区别。

所有checkpoint必须显式--checkpoint，不扫描latest、不固定最终step，也不假设正在训练的run已完成。
标准路径自动推导外层run root及同run formal/runtime.json；step文件核对payload，epoch文件从payload取得step。
接受已完整保存的中间及最终checkpoint；非标准路径须显式runtime-config/output-dir。
评测仅使用模型状态，不恢复训练optimizer等状态，不使用训练resume的“已完成不可恢复”门槛阻止最终评测。
独立输出为<run-root>/eval/text71427_ced_v1/<任务>/<checkpoint-stem>/，身份/进程锁/坏行检查及剩余题续跑保留。
支持单项、单模型all四项及显式JSON清单；失败继续其他任务并整体非零，SUBMITTED只表示提交成功。
默认ReasonAQA5000为4090，其余5090，均1GPU/8CPU/32G/1node、原镜像/mellow_c8204d8；支持显式queue覆盖。
完整四项及六模型提交、参数预览、续跑/CPU比较和精确Git同步命令见新包README。

最终本地`python -B tests/validate_text71427_ced_eval.py`：38项中32项执行通过、6项真实CPU模型
因缺Torch/Transformers/Safetensors明确跳过，PASS_LOCAL_WITH_SKIPS；3239份原tracked源码LF SHA保持。
通过24种绑定与完整尺寸合成流程、原生成/预处理/评分输入函数AST及协议对照、严格加载顺序/错误张量拒绝、
42层/两轮LoRA hooks、同题context、5000与1000完整分母、13题中断续跑、固定官方MMSU scorer及汇总错误拒绝。
实际Bash→Python参数链与模拟vc通过，job完整名小于60位，Python3.10语法与Git可同步清单通过。
模型/音频/Parquet/CUDA在合成流程中明确模拟，bulk fsync加速模拟，不冒充真实autograd或GPU验收。
Windows沙箱临时目录与Git index.lock受限后获准沙箱外完成离线检查；报告audit_reports/text71427_ced_eval_validation.json。
未访问远程生产权重/数据、提交真实作业或commit/push；实际权重加载、显存与正式分数仍待服务器执行。
本条仅前置，以下RM既有历史字节完整保留。

## 2026-11-20：ar6音频训练用户报告step5771后失败，给出同run完整恢复命令

用户提供checkpoint：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced48_audio7_read2_ar6_lora_r8_gbs128_text71427_3090/formal_20261120_124034240740261/formal/checkpoints/model--step-5771.ckpt`。
用户报告任务到此失败；仅据用户信息记录推进到5771及该产物路径，失败原因/文件完整性未远程核验，不登记完整训练PASS。
恢复沿用原run root `formal_20261120_124034240740261`（不追加内层formal），使用原训练源码/资产/配置，
原ar6入口传`--output-dir <原run root> --resume-checkpoint <上述ckpt>`，恢复模型、优化器等全状态及8rank RNG/游标，继续至总计34626步。
本次仅核对本地入口/README并提供命令，未代为提交远程任务；训练实现及原历史字节保持。

## 2026-11-20：7–14×2–7 CED4/8 原write value拼接融合，恒等初始化＋两轮独立LoRA r8

按用户最终确认，从listen+LoRA母本完整复制隔离，新增
`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71427_mesh_ced48_wfuse_lora_r8/`
及入口`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_wfuse_lora_r8_3090.sh`。
母本、共享模型、其他路线不改；142份已纳入Git的母本/参考/共享文件normalized-LF SHA保护。
新快照及历史参考JSON明确放行Git同步；旧路线两份未跟踪snapshot不作为新路线验收依赖。

默认仍严格继承
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x2_7_mesh/formal_reinit1000_lr6e4_20261118_112042_3963870/checkpoint-009244`。
完成标记/config/全部FP32 safetensors及原六router严格核验后再注册新模块，复核继承值/Parameter对象和embedding-head绑定。
只加载文本权重/config/tokenizer，音频optimizer等从step0新建，不读文本training_state.pt。

28物理层/42执行与五槽全683位置memory保持；原六router/12张量/17310参数保持。
两套独立无bias Linear1152→576，输入顺序[边界音频hidden;对应CED MLP输出]，权重精确[I576,0]，整个矩阵训练。
逻辑边界7：prefix输出前126位置与A4融合，作为write0 value；边界21：第一轮输出前126位置与A8融合，作为write1 value。
write/read query完整沿用原规则：prefix用prefix output，循环用该轮input；第三次write value仍第二轮output。
SEP/文本value不变，非原地构造value，不覆盖query/循环边界hidden；不保留额外listen router/gate或额外memory写入。
初始融合等价原value，LoRA B零，数学上等价同文本权重/主mapper/输入的原五槽CED+MeSH；更新后不要求训练轨迹相同。

CED冻结/eval，一次编码提取final与完整block4/8 norm前输出；正确时频排列、官方freq_merge_126主mapper、两独立1536-576-576 MLP保持。
原392矩阵/2279424参数的两轮LoRA r8保持，基础W共享并全量训练；无KV，拒绝decoder gradient checkpointing。
融合矩阵1327104、两MLP2443776，加LoRA相对普通71427 CED母本新增6050304；比listen母本多1320180。
首步Encoder半矩阵可有任务梯度，因该半块初值零，两MLP首步任务梯度零是预期；零B时LoRA A梯度零同理。
分别审计融合矩阵两半、原router及两轮LoRA；保留母本32次真实更新累计解锁并随checkpoint保存。
metrics记录融合前后/变化RMS、Encoder半矩阵L2及hidden半矩阵偏离I的L2，不把WD变化当任务梯度。

原hybrid1477492行、fixed20中心裁剪、EOS/PAD、683布局、answer-only shifted CE、rank-local token mean→GA4→DDP保持。
pdgpu-3090/64CPU/256G/单节点8GPU，micro4×GA4=GBS128，3epochs/34626更新/warmup1731。
LM/原router maxLR3e-4，mapper/MLP/fusion/LoRA6e-4；原FP32/GradScaler/AdamW/LambdaLR/GradNorm保持。
原数据、CED/mapper、LoRA和staging源码逐字节继承；完整epoch更新循环仅分支诊断不同。
独立output/log/index/tmpfs，保留CPU index、共享立即训练/后台复制/optimizer边界8rank集体切换和owner/token安全清理。
直接formal，无新增smoke前置；每5771更新及epoch3最终保存。
完整resume保存全部模型/分支、具名optimizer库存与顺序、scheduler/Scaler/GradNorm、8rank RNG及下一数据/审计游标，
严格检查路线/代码/资产/数据/配方、LR/WD/步数、moment和模型张量shape/dtype/finite，不重置已训练融合矩阵。

本地便携验收103项通过、21项真实张量测试缺Torch/Transformers/Torchaudio/Soundfile/Safetensors明确跳过。
覆盖实际forward NumPy独立递推/初始等价/正确query与value范围、有限差分、初始化RNG、真实checkpoint writer的8rank字段、
具名恢复拒绝、梯度解锁、Bash+模拟vc、CPU index/后台复制/失败清理、原音频和文本回归及Git可同步性。
此前另跑20项需本地历史snapshot的旧路线回归通过，不计入最终便携验收103项。
官方文本/RNG1344次、tokenize8组、34627个LR位置误差0、10000次GradNorm标量与mapper AST对照通过；142份原源码摘要保持。
Python3.10/Bash语法通过；Windows沙箱阻止临时目录后，获准在沙箱外完成本地离线测试。
报告`audit_reports/mizar_s1_text71427_ced48_wfuse_lora_r8_validation.json`及包内`reference_audit.json`。
真实CPU autograd/生产checkpoint和数据、3090显存及8GPU训练未验证；未访问远程、提交真实作业或commit/push。
本条仅前置，以下既有RM字节完整保留；模型、输出、完整恢复和精确Git同步命令见新包README。
GitHub同步后远程执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_wfuse_lora_r8_3090.sh
```

## 2026-11-20：audio7 read2隔离六个独立音频routers，五槽write/read2与七槽read0/1，全部LR6e-4

按用户确认计划完整复制母本audio7_read2，新增独立包
`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71427_mesh_ced48_audio7_read2_ar6_lora_r8/`
及入口`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_audio7_read2_ar6_lora_r8_3090.sh`。
ar6表示六个独立audio routers。母本、原入口及共享文本模型不改，144份原文件normalized-LF SHA保护。

仍严格继承文本来源
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x2_7_mesh/formal_reinit1000_lr6e4_20261118_112042_3963870/checkpoint-009244`。
先核验完成标记/config/tokenizer、全部FP32 safetensors及原六router，再安装音频副本与LoRA；
复核原tensor值、Parameter对象及embedding/head绑定。只继承权重，音频optimizer等从step0新建，不读文本training_state.pt。
三个audio write分别完整复制原write0/1/2，audio read2完整复制原read2的weight/bias；
audio read0/1仍按母本扩展七槽：W[:5]=W_text，b[:5]=b_text-log(2)，两新行均取W_text[0]/b_text[0]。
十二个router模块/24张量存储完全独立，CPU fork_rng保持外部RNG；实际loader逐张量检查六个音频分支初值。

每forward prefix前仍初始化audio7 `[E,0,0,0,0,A4,A8]`、SEP/text5 `[E,0,0,0,0]`。
前126位置的三个write均为独立五槽，只写前五槽；read维度7/7/5；位置126起由原六个五槽text routers处理。
A4/A8槽5/6整次forward只读；prefix query/value均为prefix输出，循环query取该轮输入、write value取该轮输出。
用户明确选择全部六个audio router最大LR6e-4，文本router/基础LM仍3e-4；
因此相对母本同时改变四处参数共享与其音频副本的LR。audio routers共19,618参数，全部routers36,928；
较母本额外11,540；加两MLP/两轮LoRA共新增4,742,818，主mapper另计。

CED/mapper/两MLP/392矩阵LoRA及28物理层42执行保持；完整trainer AST只允许router审计及报告计数变化。
原hybrid1,477,492行、fixed20、683布局、EOS/PAD、answer-only CE、rank-local token mean→GA4→DDP保持。
FP32/GradScaler/AdamW/LambdaLR/GradNorm保持；pdgpu-3090/64CPU/256G/8GPU，micro4×GA4=GBS128，
3epochs/34626更新/warmup1731、每5771更新及epoch3最终保存保持。直接formal，无额外smoke前置。
独立route/output/log/index/tmpfs；保留CPU index、共享音频立即训练/后台复制/optimizer边界8rank共同切换及owner/token安全清理。
完整resume保存全部audio routers及原模型/分支、具名optimizer库存、scheduler/Scaler/GradNorm、8rank RNG和数据/审计游标；
拒绝母本或其他路线完整恢复，严格检查新增六角色/6e-4、24个router梯度及模型库存，恢复后不重置初值。

本地`python -B tests/validate_mizar_s1_text71427_ced48_audio7_read2_ar6.py`：142项执行通过、20项真实张量缺依赖明确跳过。
其中新路线41项通过/11项跳过，包含原母本及相关路线回归；实际源码NumPy初始前向对齐、
十二router局部分支独立扰动、六audio router有限差分、正确query/只读seed、实际优化器分组、
24张量梯度审计、全状态writer/八rank RNG/恢复拒绝、真实Bash模拟vc、CPU index/后台复制/失败清理通过。
144份原源码摘要保持，Python3.10及Bash语法通过；Windows沙箱阻止临时目录后获准沙箱外离线验证。
报告`audit_reports/mizar_s1_text71427_ced48_audio7_read2_ar6_validation.json`及包内`reference_audit.json`。
真实CPU用例另覆盖HF分片加载/初值/独立存储、683位置反传/局部梯度隔离、具名优化器/GradNorm/RNG下一步恢复，
本机缺Torch/Transformers/Torchaudio/Soundfile/Safetensors未执行，不能记为真实GPU PASS。
未访问生产权重/数据、提交真实作业或commit/push。RM仅前置，以下旧内容字节完整保留。
本地Git提交、模型配置、输出与同run完整恢复命令见新包README。GitHub同步后远程执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_audio7_read2_ar6_lora_r8_3090.sh
```

## 2026-11-20：7–14×2–7 / CED4、8 七槽只读初始化 / 两个循环前音频read / 独立LoRA r8

按本会话用户最终确认，新增独立正式路线：
`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71427_mesh_ced48_audio7_read2_lora_r8/`
及入口`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_audio7_read2_lora_r8_3090.sh`。
复制text71427 CED-small母本，沿用已有CED4/8特征与14层两轮LoRA实现；原路线和共享模型不改。
104份母本/参考/入口/共享文件normalized-LF摘要见包内`protected_sources.sha256`。

默认文本权重/config/tokenizer来源为
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x2_7_mesh/formal_reinit1000_lr6e4_20261118_112042_3963870/checkpoint-009244`。
先校验完成标记/config/全部FP32 safetensors/原六router及绑定embedding/head，再安装新分支；
复核继承值及Parameter对象不变。只继承权重，音频optimizer等从step0开始，不读取文本training_state.pt。

仍为28物理层/42次执行，schedule为0..6、7..20、7..20、21..27。
每完整forward在prefix前初始化audio7 `[E,0,0,0,0,A4,A8]` 与SEP/text5 `[E,0,0,0,0]`。
仅前126音频位置、prefix后/第一轮后（第二轮前）的read0/read1扩为七槽；文本read0/read1及全部read2保持原五槽。
三个write均用原五槽参数并仅更新前五槽，A4/A8槽5/6整次forward只读，不重复注入/无gate或额外交互。
prefix query/value均为prefix输出；循环交互query为该轮输入，write value为该轮输出。
两个独立新read严格执行最终公式：W_new[:5]=W_text，b_new[:5]=b_text-log(2)，
W_new[5/6]=W_text[0]，b_new[5/6]=b_text[0]（用户最后将原讨论中的bias[2]改为bias[0]）。
同query原五槽内部相对分布保持，两新槽初始等权；组质量随query变化，用户明确接受不固定1/2、1/4、1/4。
新增read共8,078参数；全部router共8模块/16张量/25,388参数。

CED-small离线/冻结/eval，一次编码取得最终及完整block4/8输出（final norm前）；主mapper仍官方freq_merge_126。
两个独立1536-576-576 MLP产生A4/A8，时频reshape正确，保留反向梯度；主mapper/MLP在no_grad外。
仅物理层7..20的q/k/v/o/gate/up/down安装两轮独立LoRA，r8/alpha16/scale2/dropout0，A Kaiming/B零。
原主干共享且全量训练，392矩阵/2,279,424参数；加两MLP2,443,776与两read8,078，总新增4,731,278。
逐调用选择loop并finally复位，拒绝decoder gradient checkpointing与KV cache。

资源pdgpu-3090/单节点8GPU/64CPU/256G；micro4×GA4=GBS128，hybrid1,477,492行，3epochs/34,626更新/warmup1,731。
基础LM/原router最大LR3e-4；mapper/新MLP/read/LoRA6e-4。原FP32/GradScaler/AdamW/LambdaLR/GradNorm、
683布局/EOS/PAD/answer-only shifted CE及rank-local token mean→GA4→DDP保持。
独立output/log/index/tmpfs，CPU index及共享音频立即训练/后台复制/optimizer边界8rank集体切换、安全清理保持。
直接formal，不附加smoke前置。保存每5771更新及epoch3最终文件。
完整恢复绑定新路线代码/资产/数据/配方，保存所有分支、AdamW/scheduler/Scaler/GradNorm、8rank RNG和数据/审计游标，
检查具名参数库存/顺序/LR/WD/步数和模型张量shape/dtype/finite，恢复后不重置新read或LoRA。
前两步及每25步检查missing/nonfinite和LoRA轨迹；零梯度作诊断，B零时A任务梯度为零符合预期；无gate解锁期限。

本地101项回归通过、9项真实张量检查因缺Torch/Torchaudio/Transformers/Soundfile/Safetensors明确跳过。
实际源码NumPy前向核对三个交互、只读seed、完整重建、指定概率公式与RNG；
实际checkpoint writer/八rank RNG字段、具名库存恢复拒绝、梯度审计、真实Bash+模拟vc提交、
CPU index/后台复制/失败清理及原音频/文本回归通过，104份原源码摘要保持；Python3.10及Bash语法通过。
Windows沙箱阻止临时目录/Bash后获准在沙箱外进行离线验证。
报告`audit_reports/mizar_s1_text71427_ced48_audio7_read2_validation.json`。
真实CPU autograd、生产checkpoint/数据、显存和8GPU训练未验证；未访问远程或提交作业，未commit/push。
以下已有RM字节保留。完整模型/恢复说明见新包README；代码同步到GitHub后在远程执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_audio7_read2_lora_r8_3090.sh
```


## 2026-11-19：7–14×2–7 CED4/8 listen + 两轮独立LoRA r8，隔离GBS128正式音频路线

按用户确认，复制3090/GBS128的text71427 CED-small母本，新增隔离包
`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71427_mesh_ced48_listen_lora_r8/`
及入口`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_listen_lora_r8_3090.sh`。
指定checkpoint-009244模型/config/tokenizer及六个原MeSH router的12张量完整继承，音频optimizer从step0新训练。
不读取文本training_state.pt。严格loading_info/全部safetensors逐张量精确继承检查后才注册新分支，
再检查继承值及Parameter对象、embedding/head绑定保持。

本包模型源独立复制共享71427模型，保留28物理层/42执行、五槽全683位置memory及原write/read查询规则。
一次冻结/eval CED-small forward取得最终特征和第4/8完整block输出（final norm前）；
最终特征保留原freq_merge_126主mapper，第4/8层各有独立1536-576-576 projector。
边界7/21执行“原write → listen写memory音频位置 → 原read”，分别接CED4/8；
gate/listen router查询前段输出/第一轮输出，原循环router继续查询该轮输入，write value为该轮输出。
非原地写入原五槽，仅前126音频位置，无第三次listen、额外gamma或除以4。
gate全零；listen router正态std=sqrt(2/(5*576))后clamp±3std、bias零，非trunc_normal重采样。

仅物理层7..20七投影q/k/v/o/gate/up/down加入两轮独立LoRA，基础W共享且全量训练；
rank8/alpha16/scale2/dropout0，A Kaiming/B零，392矩阵、2,279,424参数。
两个projector/gate/listen新增2,450,700参数，合计新增4,730,124。CPU fork_rng保持外部RNG，拒绝decoder gradient checkpointing。
原数据/中心fixed20/EOS/PAD/683布局/answer-only CE/原损失归约、FP32/AdamW/LambdaLR/GradNorm/GradScaler保持。
pdgpu-3090/64CPU/256G/8GPU，micro4×GA4=GBS128，3epoch/34626步/warmup1731；
基础LM/原routers最大LR3e-4，其余新分支与主mapper6e-4，原保存节奏保持。
独立output/log/index/tmpfs，保留CPU index及共享音频立即训练/后台复制/optimizer边界集体切换和安全清理。
完整音频resume保存全部新增分支、优化器等全状态、8rank RNG/数据游标及累计梯度解锁状态，严格核对身份/库存/LR/游标。
首次microbatch审计两轮边界后释放；首步允许零gate/B的预期零任务梯度，全部新角色需32次真实更新内全rank累计解锁。

本地回归87项通过、19项缺Torch/Transformers/Torchaudio等真实ML依赖明确跳过。
通过实际Bash+模拟vc、CPU index/后台复制/失败清理、生产listen/LoRA NumPy数值/有限差分、
12角色梯度审计、完整恢复拒绝条件及原音频/文本回归；103份母本/参考/共享文件normalized-LF SHA保持。
官方对照1344次文本/RNG、8组tokenize、34627个LR位置误差0、10000次GradNorm标量及mapper AST一致。
新增真实CPU测试覆盖CED hooks/梯度、严格继承、零分支等价、392独立矩阵、42调用/683/两轮反传、
answer shift和完整恢复后下一步一致；本机缺依赖未执行，不记作GPU PASS。
报告`audit_reports/mizar_s1_text71427_ced48_listen_lora_r8_validation.json`及包内`reference_audit.json`。
Windows沙箱阻止临时目录/Bash后获准沙箱外离线回归；未访问远程权重/数据、提交GPU作业或commit/push。
本条仅前置，以下已有RM字节完整保留；提交与完整恢复命令见新包README。GitHub同步后远程执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_listen_lora_r8_3090.sh
```

## 2026-11-19：7–14×2–7 MeSH接CED4→8注入与两轮独立LoRA r8，GBS128/3090

按用户批准方案，完整复制隔离现有text71427 CED-small音频包，新增
`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71427_mesh_ced48_loop_lora_r8/`
及入口`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_loop_lora_r8_3090.sh`。
用户再次确认GBS128（8GPU×micro4×GA4）、3epoch/34626步，并选择最新RM配置pdgpu-3090/64CPU/256G/单节点8GPU。

严格从指定文本来源
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x2_7_mesh/formal_reinit1000_lr6e4_20261118_112042_3962870/checkpoint-009244`
继承全部文本/routers，先逐张量核对safetensors，再加入新模块并核验原值不变。只继承权重，音频step0新训，
不读取文本training_state.pt，不重做抽层或初始化routers。保留28物理层/42执行、五槽、六router模块/12张量/17310参数及绑定embedding/head。

冻结/eval CED-small单次编码获得最终特征及block4/8完整输出（final norm之前）；主输入保持官方freq_merge_126 mapper、dropout0.05、外置Identity。
两套独立LN1536→Linear1536→576→GELU→Dropout0→Linear576→576→LN576 MLP；两套零初始化tanh逐token gate，
在MeSH read0/read1之后、逻辑7/21处、两轮14层之前分别注入A4/A8，仅直接写前126个音频位置。
循环router查询各自注入后的输入、写入循环输出，原memory规则保留。

LoRA仅覆盖物理7..20的q/k/v/o与gate/up/down七projection，rank8/alpha16/scale2/dropout0；
每层每projection每轮A/B独立，基础W共享并全量训练，前后各7层无LoRA。392个矩阵/2279424参数；
音频MLP/gate共2444930参数，较无注入母本新增4724354参数。主mapper/新分支/LoRA最大LR6e-4，LM/router3e-4。
新模块隔离CPU RNG初始化；use_cache=False，不支持decoder gradient checkpointing。A4/A8显式随每次forward传递。

保留原hybrid1477492行、S1 prompt/answer EOS、中心裁剪fixed20、整段mel/BN/逐样本dB、683位置、answer-only shifted CE、
rank内microbatch token mean→GA4→DDP均值、FP32/GradScaler/无autocast无TF32、原AdamW/LambdaLR/GradNorm及1731步warmup。
保留CPU index、共享立即训练/4worker后台复制、完成后optimizer边界8rank集体切换、停止/reap producer后owner/token清理。
tmpfs前缀`/dev/shm/mizar_s1_gbs256_text71427_mesh_ced48_loop_lora_r8_`满足原安全守卫，实际GBS128。
route/output/index/job/log/resume隔离；输出根`outputs/RSmol/mizar_s1_ced48_loop_lora_r8_gbs128_text71427_mesh_3090/formal_<timestamp>`，
实际训练在其formal/。保存5771/11542/17313/23084/28855/34626及model--epo-3.ckpt，完整恢复模型/新模块/优化器等状态、8rank RNG和下一数据游标。

保留母本42调用/683位置memory、两轮边界及12router梯度审计，加入首步零B/零gate与第二步梯度打开、两轮LoRA trace及gate统计。
63份母本/共享依赖normalized-LF SHA未变；剥离明确新增分支后完整骨干及train函数AST一致，公共训练语义合同一致。
本地验证`python -B tests/validate_mizar_s1_text71427_ced48_loop_lora.py`：109项已执行通过，33项真实ML张量测试因缺Torch等明确跳过。
报告`audit_reports/mizar_s1_text71427_ced48_loop_lora_validation.json`及包内reference_audit.json。
包含实际Bash+模拟vc参数、后台复制/失败清理、CPU index、非零LoRA和read后注入的NumPy行为检查、原音频/文本回归。
Windows沙箱阻止临时目录/Git Bash后获准在沙箱外运行离线测试；未读取远程资产、未真实提交训练、未commit/push。
远程实际权重加载、3090峰值显存和正式训练结果尚待计算节点执行；formal直接提交，无额外smoke前置。

GitHub同步后在远程仓库根执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced48_loop_lora_r8_3090.sh
```
完整恢复命令与合同见新增包README。本条仅前置，以下既有RM字节保留。


## 2026-11-19：7–14×2–7 CED-small音频训练切换3090队列/64CPU

按用户补充要求，本次新增音频路线改为pdgpu-3090、64CPU、256G、8GPU、单节点。
提交入口重命名为`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced_small_3090.sh`；
默认output/index namespace同步改为mizar_s1_ced_small_gbs128_text71427_mesh_3090。
指定文本checkpoint-009244、GBS128（micro4/GA4）、模型/音频/优化器/34626步等合同保持。
只同步新入口、runtime提示、README、测试及参考审计源码身份；旧GBS256路线不改。
58项本地回归通过，31项缺真实ML依赖明确跳过，实际Bash+模拟vc确认-p pdgpu-3090和-c 64。
未实际提交训练或commit/push；本条仅前置，以下历史字节保留。
GitHub同步后远程执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced_small_3090.sh
```

## 2026-11-19：CED-small接已训练7–14×2–7 MeSH，隔离GBS128正式音频路线

用户指定文本权重来源：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x2_7_mesh/formal_reinit1000_lr6e4_20261118_112042_3963870/checkpoint-009244`。
新增隔离包`code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_gbs128_text71427_mesh_ced_small/`
及入口`code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced_small_5090.sh`。
母本为既有GBS256 recursive_mesh_ced_small；原路线、旧入口和共享文本模型源码均不修改。

只读调研用户提供的本地Mizar源码，确认S1训练prompt/answer共用追加EOS函数、fixed20中心裁剪；
公开推理入口才是prompt无EOS/单音频前20秒。用户最终明确选择严格保留S1训练EOS和中心裁剪。
原text_pair/模板/CoT规则、截断后不补回EOS、PAD已有!、SEP/EOS0、固定683序列及answer-only CE均保持。
原single录音路径恢复规则保持，历史processed filepath2不视为第二条原录音。

显式MizarText7_14x2_7MeshForCausalLM加载28物理层/42执行、五槽/三组write-read（六模块、12张量、17310参数）；
完整继承checkpoint-009244文本权重及已训练routers。不读取training_state.pt，不恢复文本优化器等状态，
音频optimizer从step0新训练，不需再转换或重新初始化routers。校验完成标记/config/全部schedule与来源映射、
严格loading_info、全部safetensors逐张量精确一致及router SHA；只允许省略一个tied embedding/head别名。
共享模型、其contract及release manifest均纳入音频完整resume源码身份。

CED-small原资产严格离线加载、冻结/eval，保持原FP32在线编码、整段mel/BN/1012帧分段与逐样本dB。
新随机训练官方freq_merge_126 mapper（384×4→126×576、dropout0.05、resampleFalse、外置Identity）；
全LM/routers训练。用户因显存顾虑指定8GPU×micro4×GA4=GBS128；3epoch保持，1477492行得到
每epoch11542步/共34626步、warmup1731、每epoch丢弃116行。
LM/router最大LR3e-4、mapper6e-4，原AdamW/LambdaLR/GradNorm/GradScaler/FP32无autocast无TF32保持。
保存5771/11542/17313/23084/28855/34626及model--epo-3；完整状态、8rank RNG和数据游标恢复保持。

沿用pdgpu-5090/8GPU/32CPU/256G/原镜像/mellow_c8204d8，通过vc submit正式提交，无独立smoke前置。
保留CPU index、共享音频立即训练/默认4线程后台复制、完成后optimizer边界8rank MIN集体切换。
新tmpfs使用mizar_s1_gbs256_text71427_mesh_ced_small_前缀以满足原安全守卫（实际GBS128），
保留停止/reap producer后owner/token校验清理，job完整名含后缀小于60字符。
正式任务内部审计实际42次前向/683位置memory及首次两轮边界和12router梯度，及时释放保留张量。

本地回归58项通过，31项真实Torch/Transformers/Torchaudio等依赖检查明确跳过。
通过Python3.10/Bash语法、真实Bash+模拟vc提交参数、CPU index、后台复制/失败清理及原音频/文本回归；
35份母本/共享文件normalized-LF SHA保持。与本地官方源码比较1344次文本/RNG、8组tokenize、
34627个LR位置（误差0）、10000次GradNorm标量及mapper类AST一致。
报告`audit_reports/mizar_s1_text71427_ced_small_validation.json`及包内`reference_audit.json`。
新增真实小模型测试覆盖权重/router继承与缺失拒绝、42调用/683位置、两轮梯度、answer shift及完整恢复；
因本机缺ML依赖未执行，未记为GPU PASS。Windows沙箱阻止测试临时目录/Git Bash后获准沙箱外离线回归。
未读取远程权重/数据，未提交真实训练，未commit/push；远程加载、显存及正式训练结果待服务器执行。

本次RM只前置，以下既有历史字节完整保留。GitHub同步后，在远程仓库根正式提交：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs128_text71427_mesh_ced_small_5090.sh
```
完整配置、输出位置及同run root完整resume命令见新包README。

## 2026-11-19：三循环从checkpoint-001200权重重新训练9244步，seed1换序

用户指定初始化来源：
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x3_7_mesh/formal_20261118_182750_1375514/checkpoint-001200`。
原三循环提交入口、runtime和trainer默认改为该路径，仅加载模型/config/tokenizer，
完整继承LM与四组routers；新建AdamW/scheduler/RNG/数据游标，optimizer step0起完整9244步。
不读取旧training_state.pt，不恢复旧optimizer/RNG/cursor，不需重新转换，不加LayerNorm。
三循环28物理层/56执行/六槽、LR6e-4/6e-5、warmup463、GBS1024、每400步保存保持。

默认seed由0改为1，新增提交入口--seed选项并传到计算节点；原数据管线不改，
seed同时控制分片打乱/分配和片内buffer4096打乱，seed+rank控制训练RNG。
日志与run_manifest记录来源step1200、新起点0、seed及不恢复旧训练状态。
默认新目录formal_reinit1200_seed1_<timestamp_pid>；完整resume仍需匹配旧seed和训练配置。
提交命令显式micro4/GA32及--seed 1并清空可能遗留的RESUME_FROM；脚本micro8/GA16默认仍可选。
正式入口无新增smoke/审查报告/人工放行条件；保持正常模型身份/完成标记及防覆盖检查。
换seed不能保证消除此前nonfinite gradient norm；本次不宣称已解决数值稳定性根因。

二、三循环回归共55项：35通过、20缺Torch等真实张量依赖明确跳过。
通过项含不可反序列化旧training_state的仅权重输入、错误架构/不完整标记拒绝、
分片及片内换序可复现、Bash语法/default与seed覆盖/dry-run/模拟vc参数传递和隔离。
新增真实小模型测试验证已训练routers逐张量继承、新optimizer空状态、起点0和两步新训练，
本机缺依赖未执行。Windows沙箱阻止临时目录/Bash后获准沙箱外执行本地回归。
未修改二循环、三循环模型/转换器/数据代码，未访问远程资产、实际提交训练或commit/push。
本条仅前置，保留既有RM历史字节；完整用法见本路线README。

## 2026-11-18：三循环文本checkpoint改为每400步保存

用户报告三循环在打印step410后再次出现nonfinite gradient norm，暂不加LayerNorm，
计划重新运行取得step400 checkpoint，再以其模型权重重新启动完整9244步。
本次按要求仅把三循环保存间隔由500改为400，同步runtime shell、trainer默认值及
FORMAL配置限制、recipe、既有测试和README。首次保存checkpoint-000400，最终仍保存9244。
最近三个checkpoint保留策略保持，完整运行最后保留8800/9200/9244；长期使用400权重需另存。
本次没有改变模型结构、初始化来源、LR6e-4/6e-5、warmup463或总步数。
从400权重重新训练的默认路径尚未配置；不能把完整resume当作从零重新训练。
三循环回归25项：16通过、9缺Torch等真实张量依赖跳过；模拟vc及Bash检查通过。
未执行远程训练，实际checkpoint-000400产出仍待用户重新提交后的结果。

## 2026-11-18：MMSU补充独立CPU细分类报告

用户询问为何MMSU只有Perception/Reasoning×Linguistics/Paralinguistics四组，
是否能输出更细分类。核对本地固定官方scorer及官方GitHub：评分脚本仅读取
category和sub-category聚合；官方README描述三层分类、47个任务，数据及我们
原始输出已保留sub-sub-category、linguistics_sub_discipline和task_name。

新增code/RSmol/mizar_mmsu_detailed_report/，直接读取任意架构完整5000条旧结果，
优先逐行哈希校验raw，或在raw不存在时读取原始predictions_official.jsonl。
不读权重/音频/Parquet，不启动GPU，复用原mmsu_answer_text_contains_v2和固定
官方scorer。独立子目录detailed_mmsu_answer_text_v2输出JSON/CSV/Markdown及评分副本。
七种视图：category、原四组、三层taxonomy、完整路径discipline、task_name、
完整路径task、榜单六维category×Semantics/Phonology/Paralinguistics。
每组输出正确数/错误数/样本数/准确率，各view必须汇总为5000和相同总正确数，
原四组和总分核对官方scorer；历史成功v2总分也核对，失配拒绝成功报告。
空分类不丢题、未知榜单标签列Unmapped并警告；任务数按实际字段统计，不硬凑47。
分类依据官方字段，判分仍为本项目既有v2文本包含协议，不宣称更换为榜单字母协议。

入口bash code/RSmol/mizar_mmsu_detailed_report/run.sh --source-output-dir <原MMSU输出目录>；
可重复传入source批量处理，不需要vc提交。默认各自独立子目录，支持新output-dir，
同身份可重复运行、错误身份/完整性损坏/忙锁拒绝，发布前复核来源。生产评测代码、
旧原始回答/报告及续跑身份均未改；RM本条仅前置，原历史字节保留。

15项本地测试全部通过、无跳过，包含真实固定官方scorer对合成5000条结果评分、
所有分组/47任务/六维/计数守恒、原v2边界行为、CSV/Markdown/JSON、重复运行、
历史总分和源文件保护、损坏/部分/重复/外部修改拒绝、多源失败继续、无推理依赖导入、
真实Bash入口+模拟conda。Python3.10语法通过；1768份原源码raw/LF SHA及此前三题
诊断5份文件LF SHA保持。报告audit_reports/mizar_mmsu_detailed_report_validation.json。
Windows沙箱此前阻止临时目录和Bash，本次获准沙箱外运行本地测试；无远程资产、
生产结果处理、GPU、真实作业提交或commit/push。真实结果需用户在Linux服务器执行。

## 2026-11-18：7–14×3–7文本训练LR同步降至6e-4/6e-5

用户确认三循环OOM发生在正式训练的`loss_sum.backward()`，显存23.57GiB、
额外申请1.50GiB失败；转换脚本不涉及该OOM。现按用户要求修改原三循环入口及
配套runtime shell、trainer默认值/参数限制和recipe为max_lr=6e-4、min_lr=6e-5。
保持初始化产物、GBS1024、9244步、warmup463；建议显式micro4/GA32提交以降低显存。
正式入口无新增smoke/审查前置条件。转换产物可直接复用，无需重新转换；
新训练从三循环转换产物开始，完整resume仍要求LR及其余训练合同一致。
三循环回归25项：16通过、9因缺Torch等真实张量依赖明确跳过；Bash语法、默认与
micro4/GA32 dry-run均确认新LR，模拟vc通过。未提交真实GPU任务，二循环本次未修改。

## 2026-11-18：7–14×2–7文本从step1000权重重新训练，LR降至6e-4

用户报告二循环文本run `formal_20261117_202454_1706253`已产出
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_7_14x2_7_mesh/formal_20261117_202454_1706253/checkpoint-001000`，
随后在打印step1070的有限loss/gradient日志后出现`RuntimeError('nonfinite gradient norm')`。
片段不能确定失败的精确step及非有限值来源；NCCL Destroy是退出清理，不登记为通信根因。

按用户要求直接修改原入口`code/RSmol/run_stage4_mizar_text_7_14x2_7_mesh_training_5090.sh`：
默认从上述checkpoint仅加载完整模型及tokenizer（保留已训练routers），不读取旧training_state.pt；
新AdamW/scheduler/RNG/数据游标、optimizer step0起，完整训练9244次更新。
max_lr=6e-4、min_lr=6e-5，warmup463、GBS1024、BF16 forward及原数据策略保持；
输出到新的`formal_reinit1000_lr6e4_<timestamp_pid>`目录，不覆盖或清理旧run。
不需重新转换，不增加smoke/审查报告/人工放行前置条件，非有限值失败机制保留。
本次仅模型初始化允许旧8e-4/8e-5 checkpoint；完整`--resume-from`仍严格匹配当前训练超参。
三循环模型、转换、训练及提交代码保持不变，仍使用8e-4/8e-5；只更新其历史复制快照测试说明，
允许二循环后续独立演进，而不再要求二循环源码永远匹配复制日SHA。

本地二、三循环回归51项：32通过，19因缺Torch等真实张量依赖明确跳过。
覆盖checkpoint仅权重初始化（不可读取旧pickle不影响）、新LR调度、Bash语法/dry-run、模拟vc及隔离。
新增真实小模型测试覆盖已训练routers继承、新optimizer空状态、两步新训练及不读取旧训练状态，
因本地缺依赖尚未执行。远程权重加载及新GPU训练待用户运行，不记作远程PASS。
提交命令和完整语义见`code/RSmol/mizar_text_7_14x2_7_mesh/README.md`。

## 2026-11-17：MeSH四循环MMSU异常的独立三题诊断

用户反馈recursive_mesh_5_10x4_5的MMAU/MMAR正常、MMSU约1%。其提供的三条
accent_identification原始response出现naive开头、重复短语/无关词及300token截断，
属于生成退化，不能仅以评分器不识别字母解释；尚未确认根因，不登记修复完成。
用户提供服务器forward audit：649923次检查通过，最后一次完整50次层调用，
0..4,(5..14)×4,15..19，5/15/25/35/45五组write/read，无cache，4090。
空branch事件符合本路线；片段未附checkpoint/runtime/源码身份，仍需核对。

新增隔离包code/RSmol/mizar_mmsu_meshx4_diagnostics/，精确绑定mesh_x4的
formal_20261103_093224843011222/step34626及同run runtime、训练geometry8,4,4。
选定用户报告的三题，比较原MMSU题面/小写/原MMAU紧凑小写及两runner同输入；
复用原严格loader、全部四循环与router审计、FP32/greedy300/无cache等生成设置。
另比较原MMAU音频bytes解码结果，保存原始回答、tokens、音频与模型/来源审计。
诊断输出必须是新目录，不评分、不覆盖原结果，PASS只代表runner及音频一致。
pdgpu-4090单卡/8CPU/32G/1node提交命令见包README，job包含时间/PID后缀小于60位。

6项新增本地测试全部通过，覆盖精确绑定/题面对照、runner差异、三题覆盖、旧目录
拒绝覆盖、错误数据拒绝加载及真实CLI无资产预览；Python3.10与Bash语法通过。
1768份既有源码raw/LF SHA保持，原MMSU/MMAU/MMAR/训练/模型及已有入口均未改。
报告audit_reports/mizar_meshx4_mmsu_diagnostics_validation.json。真实张量/GPU明确模拟；
Windows临时目录权限阻止测试后，获准沙箱外执行本地合成验证。
未访问远程权重、提交真实作业或commit/push，真实三题对照仍待远程运行。
本条仅前置，原RM历史字节完整保留。

## 2026-11-16：MMSU27项完整job名缩短至52位

用户要求包含后缀的完整job参数名严格小于60位。检查发现原最长一项恰好60位，
现仅将新MMSU27项提交器job别名截断从40改为32：mmsu27-别名-12位摘要，
含前缀/分隔符/摘要后缀完整最多52个ASCII字符。时间与PID继续只参与摘要，
摘要仍绑定完整目标名与批次，长别名截断后不混淆；4090资源/模型/推理/评分配置不变。
更新本包两组测试及README；22项本地测试全部通过，无跳过，真实Bash+模拟vc通过。
核对27项实际-j和4种批次长度共108个名称，全部最长52且互异；Python3.10语法通过。
后续结果单列audit_reports/mizar_mmsu_remaining_eval_validation.json的job_name_followup，
此前195项联合验收计数保留。未提交真实作业，原提交命令继续使用。
本条仅前置，原RM历史字节完整保留。

## 2026-11-16：剩余27项MMSU新增pdgpu-4090单卡入口

用户确认此前11项MMSU均已完成并排除，授权为剩余所有已适配版本新增入口，统一pdgpu-4090。
当前MMSU支持38项，固定38减11为27项；精确别名/variant/run/训练route/step/geometry
见code/RSmol/mizar_s1_ced_mmsu_remaining_eval/targets.json，排除清单见excluded.json。
新增入口code/RSmol/run_mizar_mmsu_remaining_4090.sh和独立包，不修改训练/模型、原MMSU/
MMAU/MMAR或ReasonAQA源码，新包不进入原MMSU的源码身份集合。

每项目标一个vc submit作业：pdgpu-4090/1GPU/8CPU/32G/1node，同镜像、mellow_c8204d8
和离线环境，job名最多60字符。24项step17313/训练geometry8,8,4；mesh_x4、
official_serial84_r8和official_input_only为step34626/8,4,4。精确读取model--step-N.ckpt
和同run的formal/runtime.json，不扫描latest，中间checkpoint不干扰；推理始终batch1。
mesh_inject48沿用候选run，提交前原validator做CPU合同预检，失败继续其余目标；
可显式更正该候选run，CPU通过不代替计算节点strict全模型加载。

计算节点直接执行原mizar_s1_ced_mmsu_eval/run.sh，复用全部原架构context和严格loader，
保留音频中间层注入、crossattention/query32、MeSH memory/router及LoRA分支。
原完整5000题顺序与官方大小写题面、mono32k/fixed20、prompt256/prefix383、FP32、
seed1234/TF32off、无cache完整重算、greedy300/首次EOS不变。
评分继续mmsu_answer_text_contains_v2、原固定官方scorer与完整5000分母，原raw不变。
结果沿用各run的eval/mmsu_step17313或eval/mmsu_step34626。

批次先只读核验既有产物：完整v2跳过；完整raw但缺有效v2分数走CPU离线重评，
同身份partial交原runner续跑；忙锁跳过，错误身份/坏完整行保留源文件并失败。
新ledger在code/RSmol/log/mmsu_remaining4090_admissions，SUBMITTING/SUBMITTED
阻止同绑定重复入队，不声称查询集群；旧job已停后单项--retry-submitted显式重提。
inspect仅写独立状态报告，不改评测源产物；compare核对全5000记录/协议/共有代码并输出27行。

本地验证tests/validate_mizar_mmsu_remaining_eval.py，报告
 audit_reports/mizar_mmsu_remaining_eval_validation.json：195项中181通过、14项缺真实
Torch/Transformers/音频/Parquet等依赖明确跳过，PASS_LOCAL_WITH_SKIPS；新增20项全部通过。
覆盖实际Bash+模拟vc、27项目标/资源/排除、完整5000评分/重评/恢复、只读/锁/身份/
失败继续/重复提交和原架构回归。1768份原源码raw/LF SHA保持，Python3.10与两份Bash语法通过。
Windows沙箱拒绝临时目录/Bash，获准沙箱外执行本地合成验证；真实模型/GPU明确模拟。
未读取远程生产权重、提交真实作业或commit/push，不登记远程GPU PASS。

用户经GitHub同步后，在远程仓库根执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_mmsu_remaining_4090.sh all --check-args
bash code/RSmol/run_mizar_mmsu_remaining_4090.sh all
```
完成后bash code/RSmol/mizar_s1_ced_mmsu_remaining_eval/run.sh compare，默认
outputs/RSmol/mmsu_remaining27_4090_v2.csv和同名JSON；未完成项分数留空，全部完整才PASS。
单项可用ca36912等别名；详细范围、纠正/续跑/汇总及Git文件清单见新包README.md。
本条仅前置，全部RM历史字节完整保留。

## 2026-11-16：原七项ReasonAQA5000新增pdgpu-4090单卡入口

用户询问七项能否以4090单卡提交，并授权必要修改。现有七项入口硬编码8卡3090，
因此新增独立包code/RSmol/mizar_s1_ced_reasonaqa5000_selected7_single_eval/及入口
code/RSmol/run_reasonaqa5000_selected7_1gpu_4090.sh，不修改已有8卡或原30项源码。
all只提交原七项，继续排除official_mizar；每项一个vc submit作业：
pdgpu-4090/1GPU/8CPU/32G/1node，同镜像、conda mellow_c8204d8与离线配置。
job采用raqa7s-短别名-12位摘要，完整长度最多60个ASCII字符。

直接复用原七项精确checkpoint/run/route、step17313、runtime与训练geometry=8,8,4，
实际推理单卡batch1，不启动torchrun。沿用原严格loader和FP32/seed1234/TF32off/
fixed20/prefix383/greedy300/无cache及逐样本context，不改变完整答案规范化精确匹配。
复用同一5000条manifest，不重新抽样；独立输出目录
eval/reasonaqa_close_ended_sample5000_seed1234_step17313_1gpu4090_v1/，
逐题fsync、同身份续跑、完整5000后计分及无模型重评分，保留原8卡结果。

本地25项全部通过，无跳过，PASS_LOCAL；1120份原文件SHA保持，Python3.10与两份Bash语法通过。
验证入口tests/validate_reasonaqa5000_selected7_single_eval.py，报告
audit_reports/reasonaqa5000_selected7_single_eval_validation.json。
验证包含精确七项绑定、单卡资源/短job名、原单卡生成循环AST一致、
完整5000合成评测/计分/比较/重评分、中断13后续跑4987、身份变化拒绝、
真实Bash入口与模拟vc批次及失败继续，并复核原8卡/数据/计分测试和旧源码SHA。
Windows沙箱拒绝临时目录读写，获准在沙箱外重跑本地合成验证；真实模型/GPU明确模拟。
本次未访问远程生产资产、提交真实作业或commit/push；不登记远程GPU已通过。

代码经GitHub同步后，在远程仓库根执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_reasonaqa5000_selected7_1gpu_4090.sh all --check-args
bash code/RSmol/run_reasonaqa5000_selected7_1gpu_4090.sh all
```

完成后bash code/RSmol/mizar_s1_ced_reasonaqa5000_selected7_single_eval/run.sh compare，
默认outputs/RSmol/reasonaqa5000_selected7_seed1234_1gpu4090_v1.csv及同名JSON。
详细说明见新包README.md。本条仅前置，全部RM历史字节完整保留。

## 2026-11-16：ReasonAQA sample5000补充原七项、每目标8卡3090

用户确认official_mizar仍不测，原先已在完整集合测过的七项需要用同一5000条版本重测。
新增独立包code/RSmol/mizar_s1_ced_reasonaqa5000_selected7_8gpu_eval/及入口
code/RSmol/run_reasonaqa5000_selected7_8gpu_3090.sh；all只补交这七项，
与原30项合计37项，不重新提交原30项。原30项可能正在运行，因此原评测源码及入口、
完整ReasonAQA、MMAU/MMAR/MMSU、训练/模型源码均保持原字节，避免破坏运行身份。

七项固定别名：base、recursive_5_10_5、serial84、serial48_lora_r8、
serial84_lora_r8、recursive_mesh、mesh48_lora_r8。
targets.json完整绑定最初七项的精确run/训练route，均step17313、geometry=8,8,4，
runtime固定同run的formal/runtime.json；不自动选latest、不允许模型身份覆盖。
各路线复用原严格loader和原逐样本context，数值策略与既有sample5000版本保持一致。
复用data/reasonaqa/test_close_ended_sample5000_seed1234_v1/manifest.json，
不重新抽样；唯一指标仍是完整答案规范化精确匹配。

每项一个vc submit作业：pdgpu-3090/8GPU/64CPU/256G/1node。
复用八进程分片协议，导入Torch前屏蔽GPU、manifest索引mod8，每rank625题，
逐题fsync、断点恢复，精确完整5000题后才合并评分；任何rank失败不输出部分分母。
job为raqa7g-<最多40字符别名>-<12位摘要>，整体不超过60个ASCII字符。
输出在各自run的eval/reasonaqa_close_ended_sample5000_seed1234_step17313_8gpu_v1/，
与原30项run及旧完整七项评测目录不冲突。新增独立七项compare入口及CSV/JSON。

本地联合验证236项中221通过、15项因缺真实依赖跳过，PASS_LOCAL_WITH_SKIPS。
验证器tests/validate_reasonaqa5000_selected7_8gpu_eval.py及报告
audit_reports/reasonaqa5000_selected7_8gpu_eval_validation.json。
新16项回归覆盖七项精确绑定、与原30项互斥合计37项、原推理函数AST/协议一致、
8个真实OS进程运行实际worker（Torch/CUDA/模型明确模拟）、完整5000题合并/评分/比较、
rank中断13后只补612、坏raw/错覆盖/重复GPU/身份变化拒绝、
真实Bash入口与模拟vc七项提交及失败继续；同时运行既有评测回归并检查1104份旧源码SHA、
Python3.10与7份Bash语法。真实依赖缺失的原测试明确跳过，不能视为生产GPU通过。
本次仅在本地实现和合成验证，未读取远程生产资产、提交真实作业或commit/push。
完整目标表、同步和操作说明见新增包README.md。

代码经GitHub同步后，在远程仓库根补交这七项：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_reasonaqa5000_selected7_8gpu_3090.sh all --check-args
bash code/RSmol/run_reasonaqa5000_selected7_8gpu_3090.sh all
```

无需重新生成已有manifest。完成后：
bash code/RSmol/mizar_s1_ced_reasonaqa5000_selected7_8gpu_eval/run.sh compare
默认输出outputs/RSmol/reasonaqa5000_selected7_seed1234_8gpu_v1.csv和同名JSON。
原30项仍按原入口和比较命令运行。补交单项用上面的七项别名替换all。
本条仅前置，全部RM历史字节完整保留。

## 2026-11-16：ReasonAQA sample5000每目标8卡、pdgpu-3090独立评测

用户已撤下上一轮作业，批准按8卡计划实现并重新提供提交命令。
新增隔离包code/RSmol/mizar_s1_ced_reasonaqa5000_8gpu_eval/及入口
code/RSmol/run_reasonaqa5000_eval_8gpu_3090.sh；每目标一个pdgpu-3090作业，
8GPU/64CPU/256G/1node，原镜像、mellow_c8204d8、离线配置不变；all提交30项。
复用原固定targets.json和同一seed1234的5000条manifest，继续排除official_mizar与旧七项。
候选mesh_inject48继续CPU合同校验，失败记录并继续其余29项；可按原参数明确更正run。
原单卡/完整ReasonAQA、MMAU/MMAR/MMSU、训练和模型代码保持原字节。

父进程预检/认领独立输出后，以同一Python的torch.distributed.run启动单节点8进程，
standalone、nproc-per-node=8、max-restarts=0。推理不包装训练梯度DDP，不做逐题collective。
worker导入Torch前按LOCAL_RANK屏蔽为一张继承可见GPU，原cuda:0严格loader映射到各自卡；
同时保留原CUBLAS配置、seed1234、FP32、eval、TF32off、每卡batch1、fixed20/prefix383、
原题小写、greedy300/EOS、无cache完整重算、逐题真实context和唯一全答案精确匹配。

按manifest索引mod8无shuffle/补齐分片，每rank恰625题，独立raw/progress/模型审计/锁。
8rank均PASS后校验625各覆盖、完整记录/生成SHA、不同GPU与同一可见卡映射，再恢复原顺序；
必须覆盖原5000个ID且无重漏才评分。父进程合并前复核源码/模型/manifest/源JSON/音频元信息。
任何rank错误或torchrun非零均整体FAILED，不以部分分母输出正确率。
各rank逐题fsync；断点重提仅生成剩余题，已完成rank不加载模型；全部rank完成后重新汇总
不启动torchrun。完整坏行/错误身份拒绝，仅截断未完成末尾写。
默认新输出eval/reasonaqa_close_ended_sample5000_seed1234_step<step>_8gpu_v1/，
rank00至rank07在ranks/下，旧单卡目录不复用、不删除。
job采用raqa8g-<最多40字符别名>-<12位摘要>，整体至多60字符。
--check-args打印30项完整绑定及vc_args，确认3090/8GPU资源且不读资产或提交。

本地python -B tests/validate_reasonaqa5000_8gpu_eval.py：220项中205通过、15项因缺
真实Torch/音频/Parquet等依赖明确跳过，PASS_LOCAL_WITH_SKIPS。
14项新增回归覆盖实际8个OS进程运行worker（Torch/CUDA/模型明确模拟）、5000合并/精确计分/
比较/无模型重评分、rank3中断13后仅补612、坏raw/错覆盖/重复GPU/身份变化拒绝、
30项资源/别名及完整variant解析、60字符job、真实Bash入口和模拟vc及候选失败继续。
1090份原源码SHA保持，Python3.10、5份Bash语法和diff检查通过；完整说明见新包README。
报告audit_reports/reasonaqa5000_8gpu_eval_validation.json。
Windows沙箱阻止临时目录/Bash，获准在沙箱外运行本地合成回归；未读取生产资产、
提交真实GPU作业或commit/push，不登记远程8卡PASS。

代码经GitHub同步后，在远程仓库根重新完整提交：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_reasonaqa5000_eval_8gpu_3090.sh all --check-args
bash code/RSmol/run_reasonaqa5000_eval_8gpu_3090.sh all
```

已有5000条manifest直接复用，无需重新生成。完成后运行：
bash code/RSmol/mizar_s1_ced_reasonaqa5000_8gpu_eval/run.sh compare
默认输出outputs/RSmol/reasonaqa5000_remaining30_seed1234_8gpu_v1.csv和同名JSON。
本条仅前置，全部RM历史字节完整保留。

## 2026-11-15：修复ReasonAQA sample5000提交job名超60字符

用户已删除上一轮提交作业，报告部分vc submit的job参数超过60位。
此前仅截目标别名到36字符，完整时间戳/PID仍拼入job名，导致整体可能超限。
仅修改本隔离提交器的-j命名为raqa5k-<最多40字符别名>-<12位SHA256摘要>，
完整名称最多60个ASCII字符；摘要绑定完整批次tag与完整目标别名，
下划线转连字符；日志保留原完整批次标记/别名，资源继续pdgpu-4090。
同步README及已有提交断言，新增2项回归：30项实际命令在不同长度PID/tag下
均不超过60字符且互异；长目标相同可见前缀及不同批次仍可区分。
两项本地回归通过，Python3.10语法和diff检查通过；未提交真实作业或commit/push。
同步到远程后用bash code/RSmol/run_reasonaqa5000_eval_5090.sh all重新完整提交。
本条仅前置，全部RM历史字节完整保留。

## 2026-11-15：ReasonAQA sample5000评测改用pdgpu-4090

按用户要求，仅将mizar_s1_ced_reasonaqa5000_eval/submit.py中的vc submit分区改为
pdgpu-4090，同步README和既有提交测试期望。兼容原命令，入口文件名仍为
code/RSmol/run_reasonaqa5000_eval_5090.sh；实际30项目标均提交到4090。
核对30项实际command()参数均为4090，1GPU/8CPU/32G/1node及原镜像保持；
两份改动Python文件通过Python3.10语法检查。未提交真实作业或commit/push。
本条仅前置，全部RM历史字节保留。

## 2026-11-15：ReasonAQA test 固定随机5000条及其余30项checkpoint独立评测

新增隔离包 code/RSmol/mizar_s1_ced_reasonaqa5000_eval/，以及数据入口
generate_reasonaqa_test5000.sh、提交入口 run_reasonaqa5000_eval_5090.sh。
本地Windows仅改代码，GitHub中转；原始test.json、音频、权重及GPU推理仍在远程Linux。
不改原完整ReasonAQA七项及MMAU/MMAR/MMSU实现，也不改训练/模型代码。

候选池按用户确认严格核对55379条：AudioCaps-MCQ23672、Clotho-MCQ26031、
ClothoAQA标准答案yes/no5676；独立random.Random(1234)全池均匀无放回抽5000条，
再按原始行号排序，不分层、不去重题目，不改变原记录。所有目标共用保存的manifest，
保留源test SHA、算法、原行号/ID、原始记录及各类别实际入选数；每次启动复核源与抽样。
默认目录 data/reasonaqa/test_close_ended_sample5000_seed1234_v1/，生成manifest.json、
sampled_test.json、selected_records.jsonl、dataset_audit.json；幂等，拒绝异源覆盖。

目标固定为当前MMAU已适配38路减official_mizar和之前七项，共30项。
完整别名/variant/run/route/step/geometry见targets.json与README表格。
official_input_only、official_serial84_r8、mesh_x4使用34626步、8/4/4训练geometry，
其余17313步、8/8/4；评测始终单卡batch1，不自动找latest。
recursive_mesh_layer4_8_inject采用用户暂定run：
mizar_s1_ced_small_gbs256_recursive_mesh_layer4_8_inject_5090/formal_20261030_172359752928500，
checkpoint为formal/checkpoints/model--step-17313.ckpt，runtime推定同run的formal/runtime.json。
提交该候选项前CPU读取并调用原训练route validator核对源码/合同/step/geometry/runtime；
错误则明确FAILED并继续其余29项，批量最终返回非零，不声称该路径已获远程核实。
提供inspect_checkpoint独立核对与候选run显式更正；CPU通过不代替GPU strict load。

沿用原fixed20、mono/32k、单文件20秒分半或双文件各10秒、原input小写/256token，
prefix383、FP32、eval、seed1234、TF32off、greedy300/EOS、无cache完整重算；
各架构通过原runtime传入真实音频/context和所需prompt mask，GT/caption不进入模型。
唯一指标保持完整答案规范化精确匹配（去空白/一个末尾EOS/casefold/合并空白）；
保留字母/正文/括号/标点，完整5000条后才评分，不跳题缩小分母。
原始生成逐题fsync，锁/身份保护、坏末尾恢复、进度重建、剩余题续跑与完整raw重评分；
逐题保存实际prompt tokens/mask/音频波形指纹，汇总严格比对共同数据/协议/代码/输入。
每run输出eval/reasonaqa_close_ended_sample5000_seed1234_step<step>_v1/。
提交器用原pdgpu-5090/1GPU/8CPU/32G/1node和镜像/conda，逐项保存submission报告。
新增脚本名避开原完整ReasonAQA的身份glob，不使旧结果仅因新增入口而失效。

远程同步代码后，仓库根执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/generate_reasonaqa_test5000.sh
bash code/RSmol/run_reasonaqa5000_eval_5090.sh all --check-args
bash code/RSmol/run_reasonaqa5000_eval_5090.sh all
```

30项完成后bash code/RSmol/mizar_s1_ced_reasonaqa5000_eval/run.sh compare，
默认CSV为outputs/RSmol/reasonaqa5000_remaining30_seed1234_v1.csv及同名JSON。
若改了候选run，比较时显式列出真实report-dir；失败单项按别名补交，避免重提整个all。

本地python -B tests/validate_reasonaqa5000_eval.py：204项中189通过，
15项因缺真实Torch/音频/Parquet等依赖明确跳过，PASS_LOCAL_WITH_SKIPS；
包含20项新回归：55379行池与固定5000抽样、完整5000流程/精确计分、
中断13条后续跑4987、清单/身份/坏记录拒绝、30路context及真实Bash模拟提交和失败继续。
1070份原源码SHA不变，旧数据/评分字节与数值策略AST保持，Python3.10/Bash检查通过。
报告audit_reports/reasonaqa5000_eval_validation.json，完整操作见隔离包README.md。
Windows临时目录受限，经批准在沙箱外跑本地合成验证；未读取生产权重、
生成真实采样集、提交GPU作业或commit/push，不登记远程PASS。
本条仅前置，全部RM历史字节完整保留。

## 2026-11-15：init0904 串行 CED8→4 双循环 LoRA r8 三项评测扩展

已将 mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8 接入共享 multilayer
评测注册及现有 MMAU/MMAR 提交器；MMSU 通过原动态注册表复用同一模型加载和解码。
variant=recursive_5_10_5_init0904_layer8_4_audio_reinject_loop_lora_r8，固定 run 为
mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8_gbs256_5090/
formal_20261113_221451337688842，精确选择 model--step-17313.ckpt、同 run 的 runtime.json，
训练 geometry=8,8,4；其他中间 checkpoint 不参与选择。
实际导入隔离训练模型，保留 (A4,A8) 接口、input→CED8 / input→CED4 顺序、30次层执行、
双循环七投影 LoRA r8 和完整训练 state_dict strict=True 加载；不重置已训练 gate/LoRA。
生成/输入/评分函数不变：固定20秒、prefix383、FP32 batch1、无cache完整重算、argmax、
300token/EOS；MMAU test-mini与MMAR各1000条沿用小写题面和原官方scorer，MMSU5000条
沿用官方原大小写题面及现行 mmsu_answer_text_contains_v2 评分，原始输出独立保留。
历史SHA快照不改；新扩展引用记录精确新增块和前后SHA，内存剥离后继续原源码审计，
额外保护31份本路线训练源码/启动器；训练/模型/转换源码及生产合同SHA校验未修改。
本地回归175项：161通过、14项因缺少真实tensor/音频/Parquet依赖明确跳过；新增12项覆盖
三入口真实Bash模拟提交、严格加载/错误身份拒绝、注入/双LoRA执行hooks、1000+1000+5000
合成流程和续跑。5项新增真实小模型logits/最终权重测试已提供但因缺Torch/Transformers跳过。
报告 audit_reports/mizar_init0904_lora_eval_validation.json；完整说明及三条远程提交命令见
code/RSmol/scripts/README_mizar_init0904_lora_eval.md。Windows临时目录受沙箱限制，
经批准在沙箱外运行本地合成回归；未访问生产权重、提交GPU作业或commit/push。
本条仅前置，RM历史字节完整保留。

## 2026-11-13：纯三循环音频启动兼容文本checkpoint遗留的双循环冗余schedule字段

用户重提mizar_s1_ced_small_text_x3_layer4_8_audio_reinject_loop_lora_r8音频训练后，write_config.py
报recursive_logical_to_physical_schedule contradicts the fixed schedule。原始5-10-5转换器写入四个
schedule字段，纯x3转换器deep-copy后只更新三个，漏掉recursive_logical_to_physical_schedule；
该冗余别名继承30次x2序列，真正执行使用的logical_to_physical及40/20/3模型/metadata均为三循环。
此前音频入口把全部别名一律要求相同，阻断了这个有效的已训练文本checkpoint。

仅修改本条隔离音频路线contract.py和models/recursive_text.py：
只允许recursive_logical_to_physical_schedule恰为原始0..4,(5..14)×2,15..19历史序列，且主字段
logical_to_physical必须完整为0..4,(5..14)×3,15..19；其他别名/架构/40逻辑20物理3循环/源层映射/
非MeSH/完整9244步来源检查保留。runtime.json的contract.recursive_text_checkpoint.
schedule_metadata_compatibility记录原值/规范值/原因及source_checkpoint_modified=false。
严格加载完整权重并校验实际20个独立物理模块和40次执行后，只在内存中将冗余别名规范到40次。
不改写远程源checkpoint/config/权重/训练状态，不重转或重训文本；shared文本模型和转换器保持原字节。
音频mapper/三组LoRA、input5/15/25和CED4/8入口5/15、数据/损失/更新/配方保持原样。

本地回归python -B tests/validate_mizar_s1_ced_text_x3_loop_lora.py：48项通过，7项真实tensor因缺少
Torch/Transformers明确跳过，报告PASS_LOCAL_WITH_SKIPS。新增4项身份回归，执行实际旧转换器→x3转换器
重现残留字段、只兼容已知别名/仍拒绝真实x2和其他错别名、源文件不修改、实际模型审核后仅内存规范；
原shared-start的write_config合成链路改用真实历史形态，runtime.json生成并记录兼容审计。
可选真实strict loader tensor检查追加历史别名/全部原权重一致/源config字节不变/内存规范断言。
36份母本/共享SHA和16份继承源码保持，完整train() AST对照通过；Python3.10/shell/README语法通过。
更新reference_audit.json及audit_reports/mizar_s1_ced_text_x3_loop_lora_validation.json。
Windows临时目录/Bash受沙箱限制，经批准沙箱外运行本地合成回归；未访问生产权重、提交GPU作业或commit/push。

失败在write_config.py、torchrun前，因此没有该run的音频更新或checkpoint；同步修复后直接重提，
沿用原文本checkpoint和原训练配方，使用默认新时间戳目录，不能将失败run作为resume或复用非空output-dir：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_text_x3_layer4_8_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
```

完整说明和精确Git提交命令见该隔离路线README。本条仅前置，全部RM旧字节保留。

## 2026-11-13：init0904 CED8→4双LoRA音频作业中断及fresh重启目录保护诊断

用户报告run_mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8_5090.sh
日志仅有fresh formal directory is not empty，目标run为
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8_gbs256_5090/formal_20261113_144012025494116。
只读检查本地launcher/run.sh/train.py后，请用户提供远程目录和metrics证据。

用户实际目录包含runtime/config_audit、全部8rank的first/opened_gate梯度审计文件、metrics和staging报告，
说明曾进入真实八卡训练，而不是首次启动即失败。用户22:11:14和22:11:44两次读取均为step250，
loss1.00848484、gradient_l2_before_clip0.88760376、gradient_common_scale1、GradScaler65536，
staging_complete=true、audio_read_mode=local、local_switch_step17，
实际串行轨迹input→CED8/input→CED4及双LoRA轮次符合预期。checkpoints目录total0。
以上仅确认训练曾推进到250步，不表示完成17313步或整体远程PASS。

用户补充集群部分卡掉线、训练运行约40分钟后回到Pending。最可能是平台重启了原fresh命令，
复用同一个run root，随后计算入口的非空目录保护拒绝再次从step0覆盖既有产物。
这是结合用户平台现象作出的推断，尚无平台重启事件记录，不登记为已验证根因。
原代码首次保存点为2886，当前无完整checkpoint，metrics不能代替训练状态，无法从250完整恢复。

建议先在平台终止旧Pending/重试作业，再沿用原入口提交新的自动时间戳run，不传旧--output-dir或--resume-checkpoint：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/run_mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
```

重新严格继承原指定formal-maxlr8e-4-resume4500-20260904_154711/checkpoint-step-009244文本权重，
音频从step0新建所有训练状态；保持全部模型/训练配方及源码身份。
本次不修改训练实现、不放宽空目录保护、不删除远程旧目录；未代为取消或提交作业、commit/push。
本条仅前置，全部RM历史字节完整保留。

## 2026-11-13：六槽三循环MeSH改用指定双循环已训练routers，干净SmolLM2主干重新训练

用户报告run_stage4_5_10x3_5_mesh_6slot_formal_3090.sh首步nonfinite gradient norm，批准更换初始化方案。
只扩展本路线转换.py/.sh及训练入口的初始化来源校验/实际加载核验/报告；模型结构、MeSH记忆与query、
三循环执行、数据/损失/梯度归一化/裁剪/优化器/调度/保存恢复计算均保持原样。
本地Windows维护核心代码、GitHub中转，权重/数据/输出和GPU训练仍在远程Linux。

文本主干/tokenizer仍来自干净SmolLM2，默认models/SmolLM2-5-10-5原始权重抽层产物，也支持原始30层
models/SmolLM2固定抽层。独立router来源默认固定为：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x2_5_mesh_6slot/formal_1epoch_fp32_20261031_124955519529617/checkpoint-009244。
新增--router-checkpoint和RSMOL_5_10X3_5_MESH_6SLOT_ROUTER_CHECKPOINT，与主干来源分开校验。
源x2仍为六槽/三组/6模块/12参数张量，目标x3为六槽/四组/8模块/16参数张量/27696参数。
按执行顺序复制为w_pre,r_pre,w0,r_pre,w0,r0,w1,r1；write索引[0,1,1,2]，read索引[0,0,1,2]。
weight/bias一起copy到独立目标Parameters，重复来源不绑定/冻结，后续全部训练；memory每次forward新建。

新增code/RSmol/text_5_10x3_5_mesh_6slot/router_transfer.py：验证源架构/FP32训练合同、9244步完整
metadata/manifest/complete文件；只从safetensors materialize所需12个router，不加载源LM/tokenizer或
training_state.pt。检查形状/dtype/finite/缺失重复额外键；无随机回退。
转换产物固定FP32，避免BF16主干源导致FP32 router降精度；主干继承逐元素核验、router迁移逐元素与SHA核验、
目标存储独立、40次执行、保存重载tensor/logits和tokenizer一致后原子发布。config与mesh_conversion_metadata
记录双来源、文件与router SHA及精确映射；不再声称fresh_router_tensors随机初始化。
训练fresh校验拒绝旧随机产物，严格from_pretrained后再次核对16个实际router值、FP32、独立存储及可训练性。
完整resume沿用checkpoint实际参数，不用初始donor覆盖更新后的router；报告保留初始化来源。

本地提交推送后，远程登录节点重新转换并提交新训练（旧三循环转换目录已由用户删除）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/scripts/convert_stepwise_5_10x3_5_mesh_6slot.sh &&
  RSMOL_5_10X3_5_MESH_6SLOT_FORMAL_RESUME_FROM='' bash code/RSmol/run_stage4_5_10x3_5_mesh_6slot_formal_3090.sh
```

转换CPU8线程/离线；产物仍models/SmolLM2-5-10x3-5-mesh-6slot，不覆盖已有目录。
新时间戳训练输出保持outputs/RSmol/stage4_5_10x3_5_mesh_6slot/formal_1epoch_bf16_<timestamp>/，
从step0新建optimizer/scheduler/RNG/数据游标；GBS1024=8×micro4×GA32，context1024，1epoch/9244步、
463warmup、max/minLR8e-4/8e-5，FP32参数/状态、BF16 autocast、FP32 CE、无GradScaler、TF32关闭，
原pdgpu-3090/8GPU/64CPU/256G/1node及rsmol环境不变；不新增smoke前置。
完整转换/训练/恢复及精确Git提交命令见code/RSmol/text_5_10x3_5_mesh_6slot/README.md。

python -B tests/validate_text_x3_routes.py --output audit_reports/text_x3_mesh6_router_transfer_validation.json：
46项中36项本地合成回归通过，10项真实Torch/Transformers/safetensors/tokenizers CPU检查因缺依赖明确跳过，
报告PASS_LOCAL_WITH_SKIPS。包含10项新增router迁移回归及原两条路线回归：映射与数值、独立存储/别名和冻结
拒绝、仅获取12个tensor/不读训练状态、错误来源/缺失重复/非有限/dtype拒绝、Python默认与覆盖、
Bash双来源参数/空格路径和提交几何、实际初始化元数据、原stream/LR/梯度更新/优化器/恢复合同。
28份母本/模型/纯三循环/双循环/提交源码LF摘要不变，记录router_transfer_source_guard.json；
Python3.10语法、相关shell及README命令语法通过。Windows沙箱临时目录/Bash限制，经批准沙箱外验证。
未改动工作区其他Huginn路线已有编辑，Git命令只纳入本次文件；未代为commit/push、读取生产权重或提交GPU作业。
保留nonfinite gradient norm硬检查；不宣称新router初始化已解决真实首步报错或完成远程训练。
本条仅前置，全部RM旧字节保留。

## 2026-11-13：原地更新 Huginn 音频训练，增加循环前后共享 RMSNorm 与失败诊断

用户报告音频作业在train.py的nonfinite/emergency gradient norm保护处退出。
该检查同时涵盖非有限范数、有限范数达到1e6、异常裁剪系数，现有日志不足以证明梯度本身为inf。
用户明确要求不再复制隔离，直接修改现有Huginn音频实现；本轮保留原入口、route、输出命名与文本来源。
本地Windows只维护代码，GitHub同步，生产权重/数据及GPU执行均在远程Linux。

原入口仍为code/RSmol/run_mizar_s1_ced_small_huginn_text_epoch1_5090.sh，
实现/运行/提交/恢复命令见
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_huginn_text_epoch1/README.md。
默认仍严格从
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_5_10x2_5_huginn_gbs1024/epoch1/checkpoint-step-009244
开始全新音频训练，不读文本training_state.pt，不使用旧音频checkpoint恢复。

先显式from_pretrained严格加载完整原文本LM含训练后的A，此时不注册新Norm槽位，
missing/unexpected/mismatched/error仍全部拒绝；校验后新增两个LlamaRMSNorm(576)，再校验新模块。
recurrent_input_norm位于每次共享A后、Core十层前；recurrent_output_norm位于每次Core后、下一次A或Coda前。
两个Norm相互独立且各自在两轮共享，沿hidden维作用于全部683位置，weight全1、无bias、
epsilon沿用文本rms_norm_eps，新增1152参数。注册不消耗RNG、不改变已加载基础LM/A/绑定embedding/head；
新增Norm使用LM maxLR3e-4及低维WD0，全部LM/A/新Norm均全量训练。
E=Prelude(X)，S0仍每forward一次±3σ截断高斯/σ√(2/5)，
Si=Norm_out(Core(Norm_in(A(cat([Si-1,E])))))，i=1,2；S2直接进入原Coda/FinalNorm/head。
20物理层/30执行、同一A两次、相同E、不detach完整反传均保持。
全1Norm并非恒等映射，音频阶段从文本权重适配新增归一化；原共享文本模型及转换/训练路线不改。

contract/runtime/config_audit登记audio_boundary_normalization；完整音频state_dict保存新Norm，
HF normalized config也支持重建槽位。源码/合同哈希改变，严格拒绝旧的无边界Norm音频checkpoint完整恢复；
README恢复命令只适用于本次修改后、相同源码/资产/数据/配方的完整音频checkpoint。

新增gradient_diagnostics.py及失败前诊断，不改变原GradNormTracker算术/裁剪结果/1e6阈值或GradScaler。
正常步不做FP64扫描；异常时在unscale后、裁剪前检查逐参数有限性/FP64 L2/最大值，
保留前20项及非有限参数清单，写formal/gradient_failure_rank<N>_step<XXXXXX>.json，
记录rank/待更新步/已完成步/loss/LR/scaler/样本，区分真实非有限梯度、FP32范数溢出及有限超阈值。
首次梯度审计失败也落诊断；仍在optimizer更新前集体退出。JSON用字符串表示inf/nan，不输出非标准数值。

原CED/mapper/decoder及全部data/index/staging逐字节不变。原train.py完整AST去除新增审计/诊断后
与母本一致；optim.py去除失败诊断后保持原算术、裁剪状态更新和优化器分组；
音频Huginn去除三个Norm挂载/边界扩展后与原共享文本模型AST一致，audit_reference.py验证以上受限差异。
35份原始参考源码SHA继续通过。保持此前修好的mizar_s1_gbs256_临时目录前缀。
全部原音频配方不改：hybrid1477492行/fixed20/冻结eval CED/新mapper/683位置，
answer-only rank-local token mean→GA4→DDP均值，8×micro8×GA4=GBS256，3epochs/17313步/866warmup，
LM3e-4/mapper6e-4、AdamW(.9,.999)/eps1e-8/WD.01、LambdaLR floor.1、GradNormTracker、
FP32无autocast/TF32、保留GradScaler、seed1234及rank1234+rank；原资源/环境/共享音频后台复制均保持。

本地提交推送后，远程登录节点执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_huginn_text_epoch1_5090.sh --stage-workers 4
```
使用默认新时间戳输出，不传旧音频--resume-checkpoint，原CED资产及CPU index准备后直接formal。

python -B tests/validate_mizar_s1_ced_huginn_text_epoch1.py：51项本地通过、9项真实CPU tensor缺依赖跳过；
报告audit_reports/mizar_s1_ced_huginn_text_epoch1_validation.json。
新增NumPy执行真实模型循环AST/全部683位置/两轮Norm顺序/归一化状态回注，
真实安装/严格加载顺序/新旧恢复身份/诊断写盘CPU fixture，以及真实GradNormTracker受控数值对照。
可选Torch用例补齐新Norm反传及LR/WD/更新、完整checkpoint下一随机步往返、
HF原文本全部tensor继承与训练A保留/缺A拒绝、Norm注册RNG不变/幂等、normalized HF保存重载。
NumPy/fixture不代表Torch autograd验证；Windows沙箱临时目录及Bash限制下经授权沙箱外执行同一检查。
未代为commit/push、访问远程资产或提交真实GPU作业，不登记稳定训练或8rank恢复PASS。
本条前置，原RM字节完整保留；其他并发路线改动不触碰。

## 2026-11-13：纯三循环文本 checkpoint 初始化 CED4→8／三轮 input 重注入／三组 LoRA r8 音频训练

按用户批准计划，完整复制双循环 layer4_8_inject_audio_reinject_loop_lora_r8 音频母本后隔离扩展。
新入口 code/RSmol/run_mizar_s1_ced_small_text_x3_layer4_8_audio_reinject_loop_lora_r8_5090.sh；
实现、Git提交推送、正式训练及完整恢复命令见
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_text_x3_layer4_8_audio_reinject_loop_lora_r8/README.md。
继续本地Windows维护核心代码、GitHub中转；生产权重/数据/输出及GPU执行均在远程Linux。

默认文本来源固定为：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x3_5/formal_1epoch_bf16_20261109_153922858684473/checkpoint-009244。
无需重新转换；严格加载纯非MeSH的全部LM权重和同目录tokenizer，20物理层/40次执行，
0..4,(5..14)×3,15..19，保留原抽层映射、hidden576及embedding/head绑定。
校验config和metadata/manifest/complete的纯三循环身份及最终9244步；不反序列化文本training_state.pt。
音频mapper、注入模块、三组LoRA及optimizer/scheduler/GradScaler/GradNorm/RNG/数据游标从step0新建。

CED-Small冻结eval，每批一次encoder提取final与完整block4/8 norm前输出，原freq_merge_126 mapper和
两个独立CED MLP/gate保持。原mapped E作为126音频token输入；每次完整LM forward一次共享audio_linear(E)，
不detach。逻辑索引5：共享input残差→CED4；索引15：共享input残差→CED8；索引25：仅共享input残差。
两个CED gate读取post-input hidden；所有音频残差仅直接作用前126位置。
仅物理层5..14七投影q/k/v/o及gate/up/down增加三套独立A/B，按(logical_index-5)//10选组；
r8/alpha16/scale2/dropout0，独立CPU RNG、A Kaiming/B零、基础W/bias共享且全量训练；前后五层无LoRA。
三组LoRA为420张量/2442240参数，串行音频分支保持2777859，两者合计5220099，mapper另计。
无KV，关闭decoder gradient checkpointing，保留每次调用/异常后的轮次清理，梯度审计覆盖三组A/B。

原hybrid1477492行及fixed20，126audio+SEP1+prompt256+answer300=683，PAD!/17、EOS/SEP0，maskNone；
answer-only rank-local microbatch token mean→GA4均值→DDP均值。8GPU×micro8×GA4=GBS256，
3epochs/每epoch5771/总17313/866warmup；LM maxLR3e-4，mapper/音频分支/三组LoRA maxLR6e-4；
原AdamW(.9,.999)/eps1e-8、矩阵WD.01/bias低维WD0、LambdaLR floor.1、GradNormTracker保持。
FP32无autocast/TF32、保留GradScaler，seed1234和1234+rank；共享音频立即训练、4workers后台复制，
optimizer边界全rank共同切换，producer停止reap后清理。原mellow_c8204d8/镜像、pdgpu-5090、
32CPU/256G/8GPU/1node；原CED资产检查和CPU索引后直接formal，无新增smoke前置。

独立route ced_small_mizar_s1_fixed20_gbs256_text_x3_layer4_8_audio_reinject_loop_lora_r8_v1；
默认输出outputs/RSmol/mizar_s1_ced_small_text_x3_layer4_8_audio_reinject_loop_lora_r8_gbs256_5090/formal_<timestamp>/，
实际训练再追加formal/，最终formal/checkpoints/model--step-17313.ckpt及model--epo-3.ckpt。
日志/job/index-cache/tmpfs及full-resume身份隔离；tmpfs保留原mizar_s1_gbs256_守卫前缀。
完整音频恢复保留全部LM/三组LoRA/音频参数与训练状态、八rank RNG和数据游标，只接受本新路线
同源码/文本来源/资产/数据/依赖/配方并沿用原run root。

本地提交推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_text_x3_layer4_8_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
```

python -B tests/validate_mizar_s1_ced_text_x3_loop_lora.py：44项本地检查通过，7项真实CPU tensor因缺少
Torch/Transformers明确跳过，报告PASS_LOCAL_WITH_SKIPS。覆盖36份母本/共享SHA、16份逐字节继承源码、
完整train() AST和loss/更新/保存恢复语义、17314个LR位置、实际纯三循环转换config兼容、最终checkpoint
身份/错误来源拒绝、step0新状态和完整恢复rank3 RNG/游标、非零三组LoRA数值与第三轮错误轨迹拒绝、
真实Bash配合假vc及tmpfs守卫、并发复制/集体切换/失败清理。Python按远程3.10语法检查，新2个shell及
README Bash命令语法通过。报告audit_reports/mizar_s1_ced_text_x3_loop_lora_validation.json。
source_guard.json保护原文件，reference_audit.json为本路线当前审计，parent_reference_audit.json仅为母本历史。
Windows沙箱拒绝临时目录/Bash signal pipe后，经批准沙箱外运行同一合成验证；可手动加--require-tensors，
不读生产资产/不用CUDA/不提交作业，不作formal前置。未代为commit/push、访问远程资产或提交真实GPU训练，
不声明生产权重加载/八卡训练/八rank恢复PASS。现有评测尚未登记本新路线合同，后续另行适配。
本条仅前置，全部旧RM字节保留。

## 2026-11-13：init0904 文本 checkpoint 初始化 CED8→4／input重注入／双LoRA r8 音频训练

按用户确认计划完整复制指定非MeSH CED8→4串行音频注入和双LoRA r8母本。
新入口 code/RSmol/run_mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8_5090.sh；
实现、Git同步、正式提交及完整恢复命令见
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8/README.md。
继续本地Windows维护核心代码、GitHub中转，生产权重/数据/输出/GPU执行均在远程Linux。

默认文本来源固定为：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10_5/formal-maxlr8e-4-resume4500-20260904_154711/checkpoint-step-009244。
无需重新转换；显式RecursiveLlamaForCausalLM严格加载完整非MeSH LM和同目录tokenizer，
保留hidden576、20物理层/30次执行、0..14,5..14,15..19及原抽层映射和embedding/head绑定。
先加载文本权重再注册新音频模块/LoRA，不反序列化文本training_state.pt；
音频optimizer/scheduler/GradScaler/GradNormTracker/各rank RNG/数据游标从step0新建。

CED-small由原models/CED_small严格加载、冻结eval，每批一次编码取final与完整block4/8 norm前输出。
原freq_merge_126 mapper新初始化；E仍作为126音频token输入，每完整LM forward一次共享audio_linear(E)，不detach。
逻辑索引5：共享input残差→CED8残差；索引15：同一input残差→CED4残差；CED gate读取post-input hidden。
残差直接作用前126位置，原两个独立CED MLP/gate和共享input投影/gate保持，三个gate零初始化。
仅物理层5..14七投影q/k/v/o、gate/up/down新增两套独立A/B，r8/alpha16/scale2/dropout0，
A Kaiming/B零；基础W/bias共享且全量训练，前后五层无LoRA。保留独立CPU RNG初始化、
每层/异常清理轮次、无KV和禁用decoder gradient checkpointing；首步B和更新后A/B任务梯度审计保持。
LoRA新增1628160参数，串行音频分支2777859，相对普通CED母本合计4406019。

train.py、optim.py、write_config.py及全部model/LoRA/CED/data/index/staging共24份运行源码逐字节继承。
contract.py只改route/默认文本路径，run.sh只改入口提示/tmpfs名称，launcher只改来源及隔离命名。
独立route ced_small_mizar_s1_fixed20_gbs256_init0904_layer8_4_audio_reinject_loop_lora_r8_v1；
代码/output/log/job/index-cache/tmpfs/full-resume身份隔离。source_guard.json保护69份母本、
共享模型和原普通init0904路线文件；本次reference_audit.json为新路线源码审计，
parent_reference_audit.json仅为母本历史审计；目录.gitignore明确放行三份JSON。
tmpfs使用/dev/shm/mizar_s1_gbs256_ced_init0904_in84_loop_lora_r8_<token>，
保留原守卫前缀，回归直接执行shell实际赋值及原validate_stage_root/cleanup和owner/token检查。

原hybrid1477492行、fixed20、126audio+SEP1+prompt256+answer300=683token、PAD!/17、EOS/SEP0、
attention_mask=None及answer-only rank-local token mean→GA4均值→DDP均值保持。
8GPU×micro8×GA4=GBS256；3epochs/5771updates每epoch/17313total/866warmup；
LM maxLR3e-4，mapper/全部音频分支/双LoRA maxLR6e-4；原AdamW(.9,.999)/eps1e-8、
矩阵WD.01/bias低维WD0、LambdaLR floor.1、GradNormTracker、FP32无autocast/TF32及GradScaler保持。
共享音频立即训练、默认4workers后台复制、optimizer边界全rank共同切换、先reap再清理保持。
原mellow_c8204d8、原镜像、pdgpu-5090/32CPU/256G/8GPU/1node，原CED资产检查和CPU索引后直接formal，无新增smoke前置。

本地提交推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
```

默认输出outputs/RSmol/mizar_s1_ced_small_init0904_layer8_4_audio_reinject_loop_lora_r8_gbs256_5090/formal_<timestamp>/，
沿母本再追加formal/；最终formal/checkpoints/model--step-17313.ckpt及model--epo-3.ckpt。
完整音频恢复包括LM、双LoRA、音频分支及所有训练状态/八rank RNG/游标，不重置已训练参数，
只接受本路线同源码/资产/数据/依赖/配方并沿用原run root；拒绝其他路线的full resume。

python -B tests/validate_mizar_s1_ced_init0904_loop_lora.py：
46项本地检查通过，7项真实CPU tensor因缺Torch/Transformers明确跳过，报告PASS_LOCAL_WITH_SKIPS。
覆盖69份参考SHA、完整源码差异白名单和semantic配方、17314个LR位置、实际step0/全状态恢复与rank3 RNG选择、
严格加载和错身份拒绝、非零双LoRA和post-input串行数值/有限差分/梯度失败审计、
实际并发复制/共享切换/失败清理、真实Bash配合假vc/torchrun及真实路径守卫、Git审计文件可提交性。
源码按远程Python3.10语法检查；报告audit_reports/mizar_s1_ced_init0904_loop_lora_validation.json。
Windows沙箱限制临时目录及Bash signal pipe后，经批准在沙箱外运行同一合成验证通过。
可手动加--require-tensors，合成CPU模型、不读生产资产/不跑CUDA/不提交作业，不作formal前置。
未代为commit/push、访问远程资产或提交真实GPU作业，不登记真实权重加载/八卡训练/真实8rank恢复PASS。
现有评测尚未登记本新路线合同，后续单独接入；原训练及评测均未修改。本条仅前置，全部旧RM字节保留。

## 2026-11-13：指定MeSH 4→8注入/Loop-LoRA r8的MMSU固定目标入口

按用户给定checkpoint扩展MMSU提交，精确绑定
mizar_s1_ced_small_gbs256_recursive_mesh_layer4_8_inject_loop_lora_r8_5090/
formal_20261104_161727489909082/formal/checkpoints/model--step-17313.ckpt，
配套同run的formal/runtime.json，expected step17313和训练geometry8,8,4。
核对原MMAU/MMAR分支与共享multilayer registry，variant为
recursive_mesh_layer4_8_inject_loop_lora_r8，原MeSH五槽/两循环/4→8注入与Loop-LoRA r8
适配已完整存在；MMSU通用入口原本已支持，无需改loader、模型或评测核心。

新增code/RSmol/run_mizar_mmsu_mesh48_lora_r8_5090.sh，固定模型身份，仅允许数据/scorer/
输出路径及Parquet I/O batch-size覆盖；支持--check-args纯参数检查。
提交原通用MMSU入口，完整5000题，pdgpu-5090/1GPU/8CPU/32G/1node，原镜像和conda，
保留音频fixed20/32k、FP32、prompt256、greedy300、无KV及官方题面。
沿用已确认mmsu_answer_text_contains_v2，经原官方scorer汇总，完整分母5000。
默认结果写本run的eval/mmsu_step17313/，原始生成/评分副本/解析审计均按现有MMSU链路保存。
原五目标快捷入口和离线all保持原样。说明、远程提交与本地Git同步见
code/RSmol/mizar_s1_ced_mmsu_eval/MESH48_LORA_R8.md。

python -B -m unittest discover -s tests -p test_mizar_mmsu_mesh48_lora_r8.py -v：
7项全部通过，无跳过，执行真实新入口/原通用提交/计算shell和实际参数解析，
仅vc/conda为显式fixture，核验精确身份、资源、空格路径、只解析不提交、错误参数拦截。
132份现有评测文件摘要与105份训练源码LF摘要保持；新shell及Python3.10语法通过。
报告audit_reports/mizar_mmsu_mesh48_lora_r8_validation.json。
经授权在Windows沙箱外运行本地合成检查，未访问远程权重或提交真实GPU作业，
未代为commit/push，不声明远程推理PASS。本条仅前置，全部RM历史字节完整保留。

## 2026-11-13：MMSU完整答案文本包含评分及五份已有生成的CPU离线重评

用户确认忽略生成的选项字母，只检查归一化后生成中是否包含完整answer_gt文本。
评分版本mmsu_answer_text_contains_v2：去首尾空白、末尾一个EOS和开头选项格式标记，
对生成/GT做Unicode casefold及连续空白合并，保留标点，并对答案两端词字符检查边界。
完整文本命中才从原始选项元数据找到精确等于GT的第一个字母，作为官方格式编码；
生成字母不参与判分。未命中/空回答/只有字母但无答案文本，向官方scorer写空字符串计错。
解释、否定句或多候选中出现GT也会命中，这是用户选定的文本包含指标，不是选项字母准确率。

新增MMSU parsing与rescore CPU链路；后续evaluate自动使用同一转换，原始生成/token IDs及
predictions_official.jsonl不改，另存predictions_normalized.jsonl、response_parsing.jsonl、
parsing_report.json。官方scoring.py与外部mmsu_evaluation.py原样，固定LF SHA
b6d5d35d2755244019a78e601495ea74e722681bf6f7e1fd0179bab7cabca3eb；
执行官方CLI和原函数并核对分母5000、总体正确率等于文本命中数/5000。
音频/官方题面/FP32/prompt256/greedy300及已有模型loader、训练、MMAU/MMAR设置均保持。

离线入口code/RSmol/rescore_mizar_mmsu_selected5.sh支持official_mizar、base、
recursive_5_10_5、serial84_lora_r8、recursive_mesh和all。五个源目录精确复用原提交预设，
all会尝试全部目标，某份失败仍处理其余份。直接CPU运行，不用vc/GPU，不读权重/音频/Parquet。
优先校验完整raw的5000条连续行号、唯一ID、元数据与record/generation SHA，
有原预测时逐行交叉核验；仅raw不存在时允许预测文件回退，损坏raw不绕过。
不截断/修补源文件，不覆盖旧报告；新结果分别写各源目录的rescore_mmsu_answer_text_v2/。
保留生成进程锁与严格源码/来源/协议身份。同版本可重复评分；旧v1完整结果用离线入口，
未完成旧生成先沿用原代码完成再重评，不放宽断点身份。完整操作与Git同步命令见
code/RSmol/mizar_s1_ced_mmsu_eval/RESCORE.md。

本地验证python -B tests/validate_mizar_s1_ced_reasonaqa_eval.py --report
audit_reports/mizar_mmsu_answer_text_v2_validation.json：180项中170通过、10项因缺少
Torch/音频/Parquet依赖明确跳过，报告PASS。含16项新回归：真实官方scorer/5000条合成
结果、文本包含/错误字母忽略/分母、离线重复/源文件保留/损坏拒绝、五路径/真实Bash CPU
入口/无模型导入及未来完整生成流程；原MMAU/MMAR/MMSU/ReasonAQA回归通过。
10份相关Python源码符合Python3.10语法，新2个shell语法通过。保留ReasonAQA原132份
历史snapshot，normalization_reference.json单列4份授权MMSU文件前后SHA，其余128份
字节一致。旧MMSU validator恢复原字节，新测试接入综合validator，不改历史基线。
Windows沙箱外经授权运行本地合成测试；未读取远程资产、代为commit/push或提交真实作业，
不声明五个远程模型评分已完成。本条仅前置，原RM全部历史字节保留。

## 2026-11-13：独立 ReasonAQA test close-ended 评测及七目标提交

按用户确认范围，仅纳入 AudioCaps-MCQ.json、Clotho-MCQ.json 全部行，以及 ClothoAQA.json
中 strip/casefold 后标准答案严格为 yes/no 的行。其余行统计排除数量，保留原 JSON 顺序和
原始行号，不去重、不跳过失败样本。唯一指标为完整答案规范化精确匹配：去首尾空白、
移除末尾一个 <|endoftext|>、Unicode casefold、连续空白合并；保留字母、括号、正文和标点。
不抽取字母、不作子串/语义匹配，空回答算错且保留分母。输出 overall 微平均及三类别统计。

新增隔离包 code/RSmol/mizar_s1_ced_reasonaqa_eval/，默认读取
/hpc_stor03/sjtu_home/jinwei.zhang/data/reasonaqa/test.json，音频按项目原有 AudioCaps/Clotho/
ClothoAQA 根映射，支持反斜杠、空格、ClothoAQA 唯一规范化 stem；缺失/歧义/越界均失败。
只把原 input 小写后送入训练 tokenizer，不追加指令、不把 caption/GT/task 元数据送入模型。
使用原训练 mono/resample32k/fixed20，单文件整段20秒后分10秒，双文件分别10秒；保存实际
音频波形SHA与prompt token IDs指纹。FP32/eval、seed1234、TF32关闭、prompt256/prefix383、
纯greedy300/完整重算/无KV/LM mask=None与原CED协议一致；只调用已有严格loader和decoder，
保留递归/MeSH/注入/reinjection/Loop-LoRA每样本context，不修改训练及模型源码。

七个固定目标为 base、recursive_5_10_5、serial84、serial48_lora_r8、serial84_lora_r8、
recursive_mesh、mesh48_lora_r8；精确绑定用户所列七个run的model--step-17313.ckpt及配套
formal/runtime.json，训练geometry8,8,4，不自动选择latest。提交入口
code/RSmol/run_mizar_reasonaqa_selected7_5090.sh支持单目标和all七个独立完整作业；通用入口
run_mizar_s1_ced_small_reasonaqa_eval_5090.sh。每作业pdgpu-5090/1GPU/8CPU/32G/1node，
沿用原镜像、mellow_c8204d8及离线环境，不加自动smoke。--check-args只解析、不提交或读资产。

默认各自run下eval/reasonaqa_close_ended_step17313_v1/，输出完整raw generations/token IDs、
筛选/路径/模型审计、逐题正确性、accuracy及evaluation_report。checkpoint/runtime/test/
音频stat/源码/协议严格绑定；进程锁、append+fsync、raw权威恢复，只截断未完成末尾写入，
完整损坏记录硬失败，身份改变不覆盖原报告。完整raw重评分不加载模型。
compare模块对七个完成结果验证PASS、相同test/筛选/协议/评测源码、完整覆盖、原始hash、
重算分数及逐题实际模型输入指纹后输出CSV/JSON。详细协议、七条/一键提交、Git同步和
续跑/汇总命令见code/RSmol/mizar_s1_ced_reasonaqa_eval/README.md。

python -B tests/validate_mizar_s1_ced_reasonaqa_eval.py：164项中154通过、10项因本地缺少
Torch/音频/Parquet等依赖明确跳过，报告PASS；含22项新ReasonAQA测试（21通过/1跳过）
及原MMAU/MMAR/MMSU回归。验证真实Bash入口+模拟vc/conda、七目标精确路径/资源/引用、
筛选/完整答案计分/数值预处理fixture/题面隔离/断点恢复/损坏拦截/比较一致性；3个shell语法
与Python语法通过。132份原评测文件字节SHA保持，snapshot记录在新包reference_audit.json。
报告audit_reports/mizar_s1_ced_reasonaqa_eval_validation.json。Windows沙箱临时目录受限，
经授权在沙箱外运行本地合成回归；未访问远程生产权重或数据，未代为commit/push或提交GPU作业，
不声明远程推理PASS。本条仅前置，全部RM历史字节保留。

## 2026-11-13：四个指定新 checkpoint 的 MMAU / MMAR / MMSU 评测适配

按用户批准计划扩展 init0904、普通 text_epoch1、text_epoch1 CED4→8/audio reinjection/双 LoRA r8、
以及继承文本 epoch1 已训练双 LoRA 的 ced48 四个明确音频 checkpoint，全部 step17313、训练 geometry8,8,4。
普通两条加入 mizar_s1_ced_recursive_eval_runtime.py；后两条加入 multilayer runtime，分别绑定自己的
训练 route、目录、run 和文本合同。第四条使用其原训练构造器严格继承已训练 A/B，最终仍以完整音频
checkpoint state_dict 为准，不重置 LoRA、不用文本初始化覆盖最终权重；报告区分2777859个新音频参数
与1628160个继承的 LoRA 参数。严格合同、源码/资产摘要、实际类及执行顺序校验全部保留。

扩展原 MMAU/MMAR 5090 提交入口的新分支；MMSU 自动复用共享 registry，题面/音频处理/FP32/
prompt256/greedy300/原始response/官方scorer和完整1000/1000/5000题口径保持。
新增 code/RSmol/run_mizar_selected4_benchmarks_5090.sh，四个 TARGET 为 init0904、text_epoch1、
text_epoch1_serial48_lora_r8、text_lora_epoch1_serial48_r8；BENCHMARK 为 mmau/mmar/mmsu/all。
all 各提交三个独立完整作业，共12项，某次提交失败仍尝试剩余项；模型身份固定并覆盖残留模型环境变量。
--check-args 仅打印有效命令而不提交或读取生产资产；单项允许数据/评分器/输出路径覆盖。
输出分别为各自 run 下 eval/mmau_test_mini_step17313、eval/mmar_step17313、eval/mmsu_step17313。
原五目标 MMSU 预设保留。完整映射、四条批量/十二条单项提交、本地Git同步命令见
code/RSmol/mizar_selected4_eval/README.md。

保存105份训练源码摘要，训练目录和模型源码未修改。原28份MMSU历史母本SHA基线保持原样，
新增 reference_audit 显式登记4份获准评测扩展的前后摘要；原默认 shell 分支、registry/constants、
17个runtime函数及原模型审计主体/字段另做源码/AST保护。旧测试的路线数量和获准摘要断言同步更新。
共享 adapter 摘要随扩展改变，已有未完成旧评测应沿用原代码版本续跑，不放宽断点身份或混合预测。

python -B tests/validate_mizar_s1_ced_mmsu_eval.py --report audit_reports/mizar_selected4_eval_validation.json：
142项中133通过、9项因本地缺少Torch/音频/Parquet依赖明确跳过，报告PASS。
含十二项真实Bash入口/模拟vc及实际参数解析、错误路线/合同拦截、完整state严格加载先于冻结、
继承参数报告、物理schedule/串行4→8/双LoRA hooks、旧路线和官方scorer/断点回归；3个shell语法通过。
新增真实tiny CPU final-audio LoRA加载及logits等值测试，因缺Torch等依赖明确跳过，不声明已执行。
Windows沙箱临时目录限制下经授权在沙箱外执行本地合成回归。未访问远程权重、代为commit/push或提交GPU作业。
本条仅前置，RM全部历史字节完整保留。

## 2026-11-13：为用户指定的五个 Mizar 目标准备 MMSU 提交预设

用户选择官方 Mizar 本身，以及 base / 普通 recursive_5_10_5 /
recursive_5_10_5_layer8_4_inject_audio_reinject_loop_lora_r8 / 原始 recursive_mesh
四个明确的 model--step-17313.ckpt，要求复用已存在的 MMAU/MMAR 适配并提供提交命令。
已逐一核对旧提交分支、runtime 注册、训练 contract 与官方 release manifest。
官方 Mizar 本身对应 /hpc_stor03/sjtu_home/jinwei.zhang/models/Mizar159M/
checkpoints/final/stage3_q4_seed20260905.ckpt，使用既有严格发布包 loader；
其余四条 total_step=17313、geometry=8,8,4，沿用各自 run 下 formal/runtime.json。

新增 code/RSmol/run_mizar_mmsu_selected5_5090.sh，五个 TARGET 为：
official_mizar、base、recursive_5_10_5、serial84_lora_r8、recursive_mesh。
其固定训练 run 分别对应用户所列 20261026_193830617147305、20261028_160823559722647、
20261103_165410438279511、20261027_081123150934256；checkpoint 路径、route 目录、
step、geometry 和独立输出均显式绑定，最终调用原通用 MMSU 提交入口。
仅允许数据路径、scorer 路径、output-dir、Parquet I/O batch-size 与 --check-args；
目标模型身份参数固定，其余架构继续使用通用入口。

五条均为完整5000题、pdgpu-5090、1GPU/8CPU/32G/1node、原镜像/conda/离线协议。
官方输出为 outputs/RSmol/mizar_official_stage3_q4_seed20260905_matched_ced_v1/mmsu；
四条训练目标分别写入各自 run 的 eval/mmsu_step17313。
说明与可直接复制的五条远程提交、本地Git同步命令：
code/RSmol/mizar_s1_ced_mmsu_eval/SELECTED5.md。
旧官方Mizar MMAU/MMAR的4090提交分支保持；本次MMSU按已有通用入口走5090。

tests/test_mizar_mmsu_selected5.py执行真实新入口、通用提交和计算shell与参数解析，
仅vc/conda为显式fixture，核验全部目标的精确路径/geometry、资源、独立输出、
路径空格、只检查不提交和错误参数拦截，并与原官方发布manifest核对。
联合已有MMSU shell回归与28份母本SHA检查，8项全部通过，接入原完整MMSU validator。
报告 audit_reports/mizar_mmsu_selected5_validation.json；Windows沙箱外运行本地合成检查。
原MMSU推理/评分实现、通用提交脚本、MMAU/MMAR、训练及模型文件均未修改。
仅进行本地代码准备，未访问远程生产权重、代为commit/push或提交真实GPU作业。
本条仅前置，全部RM旧内容字节保留。

## 2026-11-13：新增独立 MMSU 完整测评链路

按用户确认方案实现 MMSU 官方大小写题面，保留项目现有 CED 的数值与推理参数。
正式入口：code/RSmol/run_mizar_s1_ced_small_mmsu_eval_5090.sh。
实现与详细参数模板：code/RSmol/mizar_s1_ced_mmsu_eval/README.md。
本地 Windows 只维护代码，经 GitHub 同步；生产权重和 GPU 推理仍在远程 Linux。
未预选架构、训练 run、checkpoint、step 或 geometry，全部由后续目标显式指定。

新增隔离 dataset/runtime/storage/scoring/evaluate 与计算入口；导入原有严格模型 loader、
greedy decoder 和每样本交互 context，支持现有 base、mesh、简单递归、multilayer 注册路线，
以及既有官方最终 release loader；尚未被原 runtime 支持的新架构不自动推断。
原 MMAU/MMAR 的入口、runner、runtime、训练和模型文件均不修改，28 份原评测文件字节 SHA 一致。

默认读取 /hpc_stor03/sjtu_home/jinwei.zhang/data/MMSU 下 MMSU data 和 MMSU code，
保持含空格路径的完整引用，依次遍历三份 train parquet 的 1667/1667/1666 行。
核验 5000 个唯一 ID、schema、原始选项/null 和文本 GT；GT/分类不进入模型题面。
音频优先嵌入 bytes，按 SoundFile 实际解码采样率/长度，先 mono 后 torchaudio 32k resample，
训练 fixed20 整段居中裁剪/右补零后分两个10秒；FP32、prompt256、prefix383、300 token
纯 greedy/完整重算/无 KV/无 attention mask、原始 EOS 解码等保持已有口径。

官方 mmsu_evaluation.py 原样外部执行，CLI 使用位置参数 JSONL，LF SHA 固定为
b6d5d35d2755244019a78e601495ea74e722681bf6f7e1fd0179bab7cabca3eb。
response 不转大写、不抽取字母、不删 EOS；保留官方对部分格式错误回答排除分母的行为。
仅满 5000 条唯一生成后评分；分开记录推理覆盖、scorer 执行、实际分母。
scorer 正常退出但实际分母不足5000时保留官方分数/输出，整轮仍 FAILED、返回1。

输出包含 run_config、progress、raw_generations、model_audit、predictions_official.jsonl、
official_evaluation.txt、evaluation_report.json。严格绑定 checkpoint/runtime/data/scorer/code/protocol；
OS进程锁防并发写，raw 为恢复依据，追加并 fsync；只恢复未完成末尾写，不吞完整损坏记录。
出错停止、不跳题，匹配身份后续跑剩余条目，完整 raw 重评分不再加载模型。
提交默认完整评测，不增加自动 smoke 或额外 GPU 测试；沿用5090的1卡/8CPU/32G/原镜像/原conda。

python -B tests/validate_mizar_s1_ced_mmsu_eval.py --assets-root C:/Xlance/assets/MMSU：
122项中119通过，3项真实Torch/torchaudio检查因本地缺依赖明确跳过。
含完整5000条fixture控制流、中断续跑、原官方scorer、真实Bash模拟vc、原有MMAU/MMAR相关回归。
独立临时依赖目录提供PyArrow/SoundFile，未修改原Python环境；实际核验5000条/47任务元数据，
并真实解码全部5000音频：8种采样率、450段双声道，时长0.302至35.915秒，
145段会被fixed20截断，4855段需补零；298段头部帧数与实际解码不同，以实际解码为准。
修正验证入口选用Git Bash以避免WindowsApps WSL别名；两个新增脚本bash -n通过。
报告：audit_reports/mizar_s1_ced_mmsu_eval_validation.json。
不声明真实模型/远程推理通过；未访问远程生产权重、提交真实作业或代为commit/push。
本条仅前置，原RM全部历史字节完整保留。

## 2026-11-12：已训练文本双LoRA epoch1音频路线的tmpfs前缀自查与修复

用户要求自查run_mizar_s1_ced48_text_epoch1_loop_lora_r8_5090.sh是否存在隔离目录前缀问题。
已确认其调用的mizar_s1_ced48_text_epoch1_loop_lora_r8/run.sh原STAGE_ROOT为
/dev/shm/mizar_s1_ced48_text_epoch1_loop_lora_r8_<token>，与未改的stage_data.py
validate_stage_root要求的mizar_s1_gbs256_前缀不符；启动和EXIT cleanup均会先被同一校验拒绝。
仅将实际运行路径修正为/dev/shm/mizar_s1_gbs256_ced48_text_epoch1_loop_lora_r8_<token>。
保留路线后缀、每作业token及/dev/shm直属/非软链接/解析路径一致/owner检查；
stage_data.py、文本checkpoint及已训练A/B继承、音频模型和训练配方均不改。

新增tests/test_mizar_s1_ced48_text_epoch1_loop_lora_r8_staging_roots.py的4项回归：
执行run.sh真实Bash赋值，再执行原validate_stage_root/cleanup函数；
修复前复现旧目录启动/清理失败，修复后通过，验证不同token的独立目录、
不存在目录的安全清理、匹配owner才允许rmtree、越界/嵌套/软链接/解析别名及错误owner/token拒绝。
POSIX文件查询及rmtree为显式fixture，不创建或删除真实/dev/shm目录。
此前假staging进程遗漏了此接口校验，本次补齐；validator接入新suite，原路径断言同步。
README补充故障原因、修正路径和重提说明，reference_audit.json按新源码重新生成。

python -B tests/validate_mizar_s1_ced48_text_epoch1_loop_lora_r8.py：42项本地检查通过、6项真实CPU tensor缺依赖跳过。
报告audit_reports/mizar_s1_ced48_text_epoch1_loop_lora_r8_validation.json；37份母本SHA及音频配方对照通过。
Windows沙箱阻止Bash信号管道，经授权在沙箱外运行同一本地回归及整套验证。
未读取远程权重/数据、提交真实作业或代为commit/push，不声明远程训练PASS。
若旧作业只在该校验处失败且未进入torchrun，同步后用原入口重新提交到新输出目录即可。
仅前置本条，原RM所有内容逐字节保留；其他并行路线修改保持。

## 2026-11-12：自查并修复 Huginn 文本 epoch1 音频路线 tmpfs 前缀

用户提醒其他路线出现staging目录前缀不兼容后，自查确认Huginn入口也有同样问题。
入口run_mizar_s1_ced_small_huginn_text_epoch1_5090.sh调用独立目录run.sh；
旧STAGE_ROOT=/dev/shm/mizar_s1_ced_small_huginn_text_epoch1_<token>，
而stage_data.py的validate_stage_root及cleanup只允许mizar_s1_gbs256_前缀。
此前模拟staging进程的检查未覆盖真实路径守卫，导致该启动/清理兼容问题漏检。

仅将本路线run.sh的生产代码一行改为：
/dev/shm/mizar_s1_gbs256_ced_small_huginn_text_epoch1_<token>。
保留Huginn专属后缀及唯一token，stage_data.py及所有路径/软链接/所有权保护不改；
指定Huginn checkpoint、模型、训练设置、staging/清理时序、输出目录与作业入口均保持。

新增tests/test_mizar_s1_ced_huginn_text_epoch1_staging_roots.py，
从真实run.sh执行Bash路径赋值，直接执行stage_data.py中实际validate_stage_root/cleanup函数。
修复前重现启动及清理拒绝，修复后验证新路径及独立token、错误token/root、越界/嵌套/软链接/解析别名拒绝。
Windows仅POSIX文件查询和rmtree为显式fixture，无真实/dev/shm目录创建或删除。
Huginn validator新增staging_roots四项回归；原目录差异断言同步，README更新说明和Git文件清单。
python -B tests/validate_mizar_s1_ced_huginn_text_epoch1.py：46项本地通过、7项真实CPU tensor缺依赖跳过；
报告audit_reports/mizar_s1_ced_huginn_text_epoch1_validation.json。
Windows沙箱阻止Bash信号管道后，经授权在沙箱外运行同一检查；未访问生产资产或提交真实训练。

本地提交推送并在远程git pull --ff-only后，沿用原入口：
bash code/RSmol/run_mizar_s1_ced_small_huginn_text_epoch1_5090.sh --stage-workers 4。
本轮只修复Huginn路线，不改工作区其他路线的已有修改；仅前置本条，旧RM字节完整保留。

## 2026-11-12：修复普通文本 epoch1 两条音频路线的 tmpfs staging 前缀

用户提供普通CED及CED4→8串行音频注入/双LoRA两条正式作业的启动日志。
直接原因：复制隔离时run.sh改为mizar_s1_ced_*临时目录名，而未修改的stage_data.py
只允许/dev/shm直属、非软链接、解析路径不变且名称以mizar_s1_gbs256_开头的目录。
producer在创建目录/发布TRAINING_READY前退出，随后wait_for_start与EXIT清理连锁报错；
日志未进入torchrun，重新提交为全新音频训练，不使用resume。

仅修正以下两条运行脚本的STAGE_ROOT命名：
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_text_epoch1/run.sh：
/dev/shm/mizar_s1_gbs256_ced_small_text_epoch1_<token>
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_text_epoch1_layer4_8_audio_reinject_loop_lora_r8/run.sh：
/dev/shm/mizar_s1_gbs256_ced_text_e1_in48_loop_lora_r8_<token>
两路线的后缀及token仍独立。stage_data.py及路径/软链接/所有权保护保持母本原样，
checkpoint来源、模型、optimizer、GBS、epochs、学习率、音频处理及数据/staging实现均不修改。

新增tests/test_mizar_s1_ced_text_epoch1_staging_roots.py：
执行真实run.sh中的Bash赋值，将实际输出交给原validate_stage_root及cleanup函数；
Windows仅POSIX路径文件查询/rmtree使用显式fixture，不创建/删除真实/dev/shm目录。
修复前重现两条路径在启动/清理校验失败，修复后通过；
同时验证目录隔离、越界/嵌套/软链接/解析别名拒绝、错误token/root拒绝。
原先模拟staging进程而漏检目录前缀的覆盖缺口现由该回归覆盖。
两个validator已接入此四项用例，路径断言与LoRA源码审计同步。
普通版49项本地通过/3项真实tensor缺依赖跳过；LoRA版44项本地通过/7项真实tensor缺依赖跳过。
Windows沙箱阻止Bash管道及测试临时目录后，经授权在沙箱外执行同一本地合成验证。
报告为audit_reports/mizar_s1_ced_text_epoch1_validation.json及mizar_s1_ced_text_epoch1_loop_lora_validation.json。
两个README同步路径、失败原因及联合Git提交命令，LoRA reference_audit.json已按实际新源码重新生成。

本地修复提交推送后，远程仓库根分别重新提交，自动使用新的时间戳输出目录：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_text_epoch1_5090.sh --stage-workers 4
bash code/RSmol/run_mizar_s1_ced_small_text_epoch1_layer4_8_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
```
此轮未修改其他隔离路线，未访问远程生产权重/数据、未提交真实GPU作业或代为commit/push。
仅前置本条，之前RM内容字节完整保留。

## 2026-11-11：Huginn 文本 epoch1 checkpoint 初始化 CED-Small 音频 S1

按用户确认方案复制隔离原CED-Small音频S1完整路线；正式入口：
code/RSmol/run_mizar_s1_ced_small_huginn_text_epoch1_5090.sh。
实现及正式提交/完整恢复/Git命令见
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_huginn_text_epoch1/README.md。
本地Windows维护核心代码，经GitHub同步；权重、数据和GPU执行保留在远程Linux。

默认直接使用：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_5_10x2_5_huginn_gbs1024/epoch1/checkpoint-step-009244。
显式MizarHuginnForCausalLM严格加载全部HF权重及训练后的共享A，不重新初始化A；
无需重新转换或先训文本epoch2。只读HF权重/tokenizer/JSON，不反序列化文本training_state.pt；
音频optimizer/scheduler/scaler/GradNormTracker/各rank RNG及游标从step0新建。
20物理层/30次执行，E=Prelude(完整683位置多模态embedding)，S0逐元素±3σ截断高斯，
σ=√(2/5)，每forward只采样一次；S1=Core(A([S0,E]))，S2=Core(A([S1,E]))，
S2直接进入后五层/final norm/head。同一无bias1152→576投影两次，663552参数，
拼接顺序[state,prelude]；E和S1不detach，固定两轮完整反传，全部LM含A全量训练。
模型副本models/huginn.py仅调整合同导入路径，避免Torch已加载stdlib code导致包名冲突；
模型计算/参数名/checkpoint格式与既有文本Huginn实现一致，原共享文本模型保持不变。

母本为run_mizar_s1_gbs256_recursive_5_10_5_ced_small_5090.sh及对应完整目录。
train.py、optim.py、原decoder/CED/mapper和全部data/index/staging源码逐字节继承；
更改集中于专用loader/合同、配置说明与隔离命名，35份参考源码LF SHA记录于source_guard.json。
.gitignore放行source_guard.json和parent_reference_audit.json；后者仅为母本历史记录。
新route ced_small_mizar_s1_fixed20_gbs256_huginn_text_epoch1_v1；
代码/output/log/job/index-cache/tmpfs/完整恢复身份隔离，其他既有路线不改。

严格保持hybrid1477492行、fixed20、冻结eval CED-Small及新初始化的freq_merge_126 mapper。
126audio+1SEP+256prompt+300answer=683，PAD为已有!、EOS/SEP0，attention_mask=None、无KV。
answer-only rank-local有效token均值→GA4均值→DDP均值；保留原seed1234及每rank1234+rank。
8GPU×micro8×GA4=GBS256，3epochs、5771updates/epoch、17313total、866warmup。
LM含A maxLR3e-4，mapper6e-4；原LambdaLR floor.1、AdamW(.9,.999)/eps1e-8、
矩阵WD.01/bias低维WD0、GradNormTracker、FP32前向/无autocast/GradScaler/TF32关闭保持。
共享音频立即训练、后台默认4workers复制、optimizer边界全rank共同切换、先reap再清理保持。
完整音频恢复含模型/A/mapper和所有训练状态、8rank RNG及游标，沿用同run输出根，拒绝其他路线。
保留mellow_c8204d8、原镜像、pdgpu-5090/32CPU/256G/8GPU/1node；
原CED资产检查及CPU索引准备后直接formal，无新增自动smoke或tensor前置。

代码提交推送后远程登录节点执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_huginn_text_epoch1_5090.sh --stage-workers 4
```
默认outputs/RSmol/mizar_s1_ced_small_huginn_text_epoch1_gbs256_5090/formal_<timestamp>/，
沿母本追加formal/；最终formal/checkpoints/model--step-17313.ckpt和model--epo-3.ckpt。
README含显式来源/输出、同run完整恢复及精确Git命令；RM按块仅选本条。

python -B tests/validate_mizar_s1_ced_huginn_text_epoch1.py：42项本地检查通过，7项真实CPU tensor缺依赖跳过。
覆盖35份参考SHA、逐文件差异、完整semantic配方/17314个LR位置、严格加载/新音频step0、
A形状/训练分组/绑定权重、错误checkpoint及跨路线恢复拒绝、导入兼容、共享音频/后台复制/切换/清理、
Bash模拟vc资源和参数、Git审计清单可提交性；报告audit_reports/mizar_s1_ced_huginn_text_epoch1_validation.json。
可在远程mellow_c8204d8可选加--require-tensors检查合成CPU模型梯度、A继承/更新和随机恢复；不作formal前置。
Windows沙箱阻止临时目录及Bash管道后，经授权在沙箱外运行同一本地验证。
未代为commit/push、访问远程生产资产或提交真实作业；不登记真实权重加载/GPU训练/8rank恢复PASS。
仅前置本条，之前RM所有内容字节完整保留。

## 2026-11-11：已训练文本双LoRA epoch1 → CED4→8 音频 S1（A/B原值继承）

按用户确认方案复制隔离指定CED4→8双LoRA母本，直接继承已训练文本LoRA进入音频阶段。
本地Windows仅维护核心代码，通过GitHub同步；权重、数据、输出及GPU执行均在远程Linux。
新入口 code/RSmol/run_mizar_s1_ced48_text_epoch1_loop_lora_r8_5090.sh；
实现/提交/恢复/Git命令见
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced48_text_epoch1_loop_lora_r8/README.md。

母本为run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer4_8_inject_audio_reinject_loop_lora_r8_5090.sh及对应完整目录。
默认文本来源严格为：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_5_10x2_5_loop_lora_r8_gbs1024/epoch1/checkpoint-step-009244。
无需转换或先完成文本epoch2。此路线继承文本checkpoint中的全部基础LM及已训练双LoRA，
区别于下方从普通文本epoch1再新建LoRA的另一条隔离路线。

20物理层/30次执行、前5→中10第0轮→中10第1轮→后5；中间物理层5..14七投影
q/k/v/o与gate/up/down使用r8/alpha16/scale2/dropout0两套独立A/B；前后五层无LoRA。
280个A/B张量、1,628,160参数与全部基础LM、embedding/head绑定直接继承并继续全量训练。
模型构造时先注册LoRA槽位，再由HF加载基础权重及完整A/B；加载后不重新安装/初始化LoRA。
HF missing/unexpected/mismatched/error均拒绝，添加音频模块前后两次逐项核验所有源tensor
名称/形状/FP32原值/有限性、绑定关系及全部280个LoRA；保存base/LoRA SHA审计。
来源文本lr_policy=same_as_base保留为元数据，音频optimizer采用母本分组学习率。

新初始化原freq_merge_126 mapper、两套CED4/8 MLP和gate、共享input投影及gate，三个gate零初始化。
冻结eval CED从原models/CED_small加载；每批一次编码取得final及完整block4/8输出。
逻辑索引5：共享input残差后CED4；索引15：同一input残差后CED8，CED门读取post-input hidden。
共享input投影每forward只计算一次，不detach；音频残差直接作用前126位置，LoRA作用完整序列。
保留逐层/异常清理轮次、无KV、禁用decoder gradient checkpointing。
首步保留训练后的非零B，相应两轮A/B均须有效任务梯度；新音频gate仍须从零开始，保留打开gate后审计。
只读HF权重/tokenizer和JSON元数据，不反序列化文本training_state.pt；
音频optimizer/scheduler/scaler/GradNormTracker/各rank RNG/数据游标从step0新建。

严格保留母本整个音频前向和训练更新循环；train.py仅增加继承审计、取消初始B必须全零的旧断言。
数据/CED/mapper/optimizer/staging等18份运行源码逐字节不变，37份原始参考文件LF SHA保护。
source_guard.json与parent_reference_audit.json通过本目录.gitignore例外同步；
reference_audit.json为本次源码对照，parent_reference_audit.json仅为母本历史记录。
新route ced_small_mizar_s1_ced48_text_epoch1_loop_lora_r8_v1，代码/output/log/job/index-cache/tmpfs及恢复身份隔离。

原hybrid1,477,492行、fixed20、126audio+1SEP+256prompt+300answer=683token、
PAD!/17、EOS/SEP0、attention_mask=None、answer-only rank-local token mean→GA4→DDP均值保持。
8GPU×micro8×GA4=GBS256，3epochs/5771updates每epoch/17313total/866warmup；
基础LM maxLR3e-4，双LoRA及全部音频可训练模块maxLR6e-4；原AdamW(.9,.999)/eps1e-8、
矩阵WD.01/bias低维WD0、LambdaLR floor.1、GradNormTracker、FP32无autocast/TF32、GradScaler保持。
共享音频立即训练，后台默认4workers复制，optimizer边界全rank共同切换，先stop/reap再清理。
完整音频恢复保留LM/双LoRA/音频模块及全部训练状态、8rank RNG和游标；拒绝其他路线恢复。
保持mellow_c8204d8、原镜像、pdgpu-5090/32CPU/256G/8GPU/1node；原CED资产及CPU索引准备后直接formal，无新增smoke前置。

本地提交推送后，远程登录节点执行：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced48_text_epoch1_loop_lora_r8_5090.sh --stage-workers 4
```
输出根outputs/RSmol/mizar_s1_ced48_text_epoch1_loop_lora_r8_5090/formal_<timestamp>/，
沿母本追加formal/；最终formal/checkpoints/model--step-17313.ckpt及model--epo-3.ckpt。
README含显式来源/固定输出和同run完整恢复命令，Git命令只暂存本路线新文件；RM按块只选本条。

python -B tests/validate_mizar_s1_ced48_text_epoch1_loop_lora_r8.py：38项通过、6项真实CPU tensor因缺依赖跳过。
涵盖完整母本源码/配方、17314个LR位置、非零A/B继承数值检查、严格加载顺序/失败、step0不读文本状态、
初始梯度及跨路线恢复拒绝、共享读取/并发复制/切换/失败清理、Bash假vc资源与参数。
真实tensor用例补齐非零双A/B文本类保存→音频公开loader加载（含shards/tied）、零音频gate logits对齐、
缺A/B拒绝、音频注册保留RNG/预训练值且禁止重置、实际反传/optimizer及CPU完整checkpoint下一步往返。
报告audit_reports/mizar_s1_ced48_text_epoch1_loop_lora_r8_validation.json；远程有依赖时可选--require-tensors，
仅合成CPU模型，无生产资产/CUDA/真实作业，不作为formal前置；collective/scaler为明确CPU fixture。
Windows沙箱曾阻止临时目录及Bash管道，经授权在沙箱外运行同一本地验证。
未代为commit/push、访问远程资产或提交GPU作业，不登记真实权重加载、GPU训练或8rank恢复PASS。
仅前置本条，工作区其他未提交路线记录及全部原RM内容字节保留。

## 2026-11-11：文本 epoch1 初始化 CED4→8 串行音频注入＋两轮独立 LoRA r8

按用户确认方案复制隔离指定完整LoRA母本；正式入口：
code/RSmol/run_mizar_s1_ced_small_text_epoch1_layer4_8_audio_reinject_loop_lora_r8_5090.sh。
实现及提交/恢复/Git命令见
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_text_epoch1_layer4_8_audio_reinject_loop_lora_r8/README.md。
本地Windows维护核心代码、GitHub同步，模型/数据/输出及GPU执行位于远程Linux。

母本为run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer4_8_inject_audio_reinject_loop_lora_r8_5090.sh及对应训练目录。
默认直接继承/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_5_10x2_5_gbs1024/epoch1/checkpoint-step-009244，
显式严格加载完整非MeSH文本LM及tokenizer后，再注册CED层注入、共享input音频再注入及LoRA。
20物理层/30次执行、前5→中10→中10→后5、全部基础权重及embedding/head绑定保持；
只读HF权重/tokenizer，不读文本training_state.pt，音频optimizer/scheduler/scaler/tracker/RNG/游标从step0新建。

CED-Small冻结eval，每批一次编码取final及完整block4/8的final norm前输出；
原freq_merge_126 mapper生成E [B,126,576]，A_input=audio_linear(E)每次完整forward只算一次不detach。
零基逻辑索引5：共享input残差→CED4残差；索引15：同一input残差→CED8残差。
CED门控读取post-input hidden，直接残差限前126位置；两个CED MLP/gate独立，三个gate零初始化。
仅物理层5..14的q/k/v/o、gate/up/down七投影新增两轮独立LoRA A/B，
r8/alpha16/scale2/dropout0，A Kaiming/B零，基础W/bias共享且全量训练，前后五层全量训练无LoRA。
LoRA新增1,628,160参数，保留音频分支2,777,859参数；独立CPU RNG、
每层及异常时轮次清理、无KV、关闭decoder gradient checkpointing、首步/打开门控梯度审计保持。

严格保留母本train.py、optim.py及全部models/data/staging/index/CED配置等24份运行源码逐字节一致。
contract.py只改ROUTE和默认文本路径，run.sh只改入口提示和tmpfs前缀；
提交器只改目录/来源/输出/log/job/index-cache及提示。
audit_reference.py为此次直接母本的精确差异检查，不参与训练；35份原始文件LF SHA记录于source_guard.json。
.gitignore仅放行新增source_guard.json，确保普通Git提交包含该清单。
母本历史reference_audit.json不复制，本目录新reference_audit.json仅记录本地精确源码/配方验证。
新route为ced_small_mizar_s1_fixed20_gbs256_text_epoch1_layer4_8_audio_reinject_loop_lora_r8_v1；
与旧LoRA母本、普通CED epoch1版本分别隔离，原入口及共享模型均保持。

原hybrid1,477,492行、fixed20、126audio+1SEP+256prompt+300answer=683token、
PAD!/17、EOS/SEP0、attention_mask=None、answer-only rank-local token mean→GA4→DDP平均保持。
8GPU×micro8×GA4=GBS256，3epochs/5771updates每epoch/17313total/866warmup；
基础LM maxLR3e-4，mapper、音频分支及两套LoRA maxLR6e-4；
原AdamW(.9,.999)/eps1e-8/矩阵WD.01/bias低维不衰减、LambdaLR floor.1、GradNormTracker、
FP32/无autocast/保留GradScaler/关闭TF32、seed1234和rank+seed、原数据顺序均保持。
共享音频立即训练、后台默认4workers复制、optimizer边界全rank共同切换、producer先reap再清理保持。
完整音频恢复含基础模型/音频分支/两套LoRA、所有训练状态、8rank RNG及游标；
严格拒绝其他路线或不同源码/资产/数据/配方恢复。

远程仓库根同步后：
```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_text_epoch1_layer4_8_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
```
原CED资产/CPU索引准备后直接vc submit，无额外smoke/tensor前置；
mellow_c8204d8/原镜像/pdgpu-5090/32CPU/256G/8GPU/1node保持。
默认输出outputs/RSmol/mizar_s1_ced_small_text_epoch1_layer4_8_audio_reinject_loop_lora_r8_gbs256_5090/formal_<timestamp>/，
沿母本追加formal/；最终formal/checkpoints/model--step-17313.ckpt和model--epo-3.ckpt。
README含显式初始化/输出路径及同run完整恢复命令，Git命令只暂存此次新路线；
RM.md已有其他记录，需git add -p仅选本条。

python -B tests/validate_mizar_s1_ced_text_epoch1_loop_lora.py：40项本地检查通过、7项真实CPU tensor缺依赖跳过。
覆盖35份母本SHA、完整源码差异白名单、整个semantic recipe及17314个LR位置、
文本epoch1配置兼容/实际step0初始化、严格加载后注册、恢复拒绝、
非零按轮LoRA/scale2/post-input gate/梯度审计、共享读取/复制/切换/失败清理、Bash模拟提交资源与参数。
报告audit_reports/mizar_s1_ced_text_epoch1_loop_lora_validation.json。
Windows沙箱拒绝测试临时目录及Bash信号管道后，经授权在沙箱外运行同一本地检查。
可在远程mellow_c8204d8可选加--require-tensors执行合成CPU用例，不依赖生产资产，不作为训练前置。
未代为git commit/push或提交真实vc作业，未读取远程权重/数据；不登记真实GPU训练或八rank恢复PASS。
仅前置本条，之前RM内容字节完整保留。

## 2026-11-11：SmolLM2 非MeSH 文本 init0904 初始化 CED-small 音频 S1

按用户确认计划复制隔离，说明与提交/恢复命令见：
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_init0904/README.md。
本地Windows维护核心代码、GitHub中转，权重/数据/生产执行均在远程Linux。

完整复制 run_mizar_s1_gbs256_recursive_5_10_5_ced_small_5090.sh 对应训练路线。
新入口 run_mizar_s1_gbs256_recursive_5_10_5_ced_small_init0904_5090.sh 默认文本来源为：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10_5/formal-maxlr8e-4-resume4500-20260904_154711/checkpoint-step-009244。
无需重新转换；显式非MeSH RecursiveLlamaForCausalLM 严格加载完整LM和同目录tokenizer，
保留hidden576、20物理层/30次执行、固定5+10×2+5和原抽层映射，无MeSH/router/LoRA/音频重注入。
只继承文本权重/tokenizer，不读取文本training_state.pt；音频训练step0重新建立optimizer/scheduler/
GradScaler/GradNormTracker/各rank RNG/数据游标。CED-small从原资产冻结eval加载，原freq_merge_126
mapper按母本顺序随机初始化并训练，完整LM继续全量训练。

train.py、optim.py、write_config.py、全部model/data/索引/staging保持母本原实现；
contract.py只改ROUTE及默认文本路径，run.sh只改入口提示和tmpfs前缀。
新route ced_small_mizar_s1_fixed20_gbs256_recursive_5_10_5_init0904_v1；入口/output/log/job/
index-cache/tmpfs及完整恢复身份隔离，原母本/共享模型/现有评测不改。
38份母本/参考文件归一化LF SHA见source_guard.json；parent_reference_audit.json为原路线历史审计，
其PASS和源码身份仅指原路线，不冒充本次新路线生产验证。

保持hybrid1,477,492条、fixed20、audio126+SEP1+prompt256+answer300=683token，
原模板/PAD!/EOS与SEP0/attention_mask=None/无KV/answer-only loss保持。
loss为rank-local microbatch有效token均值→GA4均值→DDP均值，不改成全局token归一化。
8×micro8×GA4=GBS256、3epochs/5771updates每epoch/17313总步/866warmup，
LM maxLR3e-4及mapper6e-4、原LambdaLR floor.1、AdamW(.9,.999)/eps1e-8/WD.01、
bias/低维不衰减、原GradNormTracker、FP32前向/无autocast/GradScaler/TF32关闭保持。
共享原始音频立即训练，单producer默认4workers后台复制，完成后optimizer边界全rank MIN切换；
退出先stop/reap再清理本token tmpfs；每次resume重建staging从shared开始。
原mellow_c8204d8/镜像/pdgpu-5090/32CPU/256G/8GPU/1node；直接formal，无自动smoke/tensor前置任务。

本地代码提交推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs256_recursive_5_10_5_ced_small_init0904_5090.sh --stage-workers 4
```

输出根outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_init0904_5090/formal_<timestamp>/，
其下formal/checkpoints/model--step-17313.ckpt及model--epo-3.ckpt为最终产物。
完整恢复沿用原run root，要求本init0904同代码/资产/依赖/数据/配方；拒绝原路线音频checkpoint完整恢复。
README提供显式输出、同run恢复、可选CPU验证及精确git提交命令，RM.md按块只暂存本条记录。

python -B tests/validate_mizar_s1_ced_init0904.py：42项实际本地检查通过，3项真实CPU tensor缺依赖跳过。
覆盖38份母本SHA、整份trainer/loader/数据/优化器及复制受限差异、完整semantic合同和17314个LR位置，
执行真实fresh/resume初始化代码块验证step0不读旧状态、旧route/错身份拒绝及八rank状态选择，
严格加载和tokenizer检查、实际并发后台复制/共享读取/集体切换/失败清理、Bash假vc及torchrun入口验证。
报告audit_reports/mizar_s1_ced_init0904_validation.json；远程依赖完整时可手动加--require-tensors，
仅合成CPU模型、无生产资产/CUDA/作业提交，不作为formal前置。
Windows沙箱阻止临时目录和Bash signal pipe后，经批准在沙箱外运行同一验证通过。
未代为git commit/push、读取远程生产资产或提交GPU作业，不登记真实权重加载/八卡训练/八rank恢复PASS。
工作区另一条Mizar文本epoch1音频路线记录及此前RM内容完整保留，仅前置本条。

## 2026-11-11：Mizar 文本 epoch1 checkpoint 初始化 CED-Small 音频 S1

按用户确认方案复制隔离正式音频路线，说明与提交/恢复命令见：
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_s1_ced_small_text_epoch1/README.md。
继续本地 Windows 维护核心代码、GitHub 中转、远程 Linux 保存权重/数据并执行 GPU 作业。

母本为 run_mizar_s1_gbs256_recursive_5_10_5_ced_small_5090.sh 及对应完整训练目录。
新入口 run_mizar_s1_ced_small_text_epoch1_5090.sh，默认直接使用：
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_text_5_10x2_5_gbs1024/epoch1/checkpoint-step-009244。
无需再次转换或先训练文本 epoch2；严格显式加载原非MeSH RecursiveLlamaForCausalLM 与对应 tokenizer，
保留20物理层/30次执行、前5→中10→中10→后5、已训练LM全部权重及embedding/head绑定。
只读取HF文本权重/tokenizer，不读取文本training_state.pt；音频optimizer/scheduler/GradScaler/
GradNormTracker/各rank RNG/数据进度从step0重新开始。CED仍由models/CED_small加载冻结eval，
官方freq_merge_126 mapper沿用母本随机初始化，完整mapper和完整LM全量训练。

严格保持原训练实现：train.py、optim.py、全部模型/数据/音频预处理/离线CED配置/索引/staging逐字节一致。
contract.py只修改ROUTE和默认文本路径；run.sh只修改入口提示和tmpfs前缀；
提交器只修改代码目录/文本初始化/输出/log/job/index-cache名称和提示。35份参考文件LF SHA见source_guard.json。
独立身份ced_small_mizar_s1_fixed20_gbs256_text_epoch1_5_10x2_5_v1；原入口、共享模型和文本路线未修改。

原hybrid 1,477,492行、fixed20、126audio+1SEP+256prompt+300answer=683token、
PAD为已有!、EOS/SEP0、attention_mask=None/无KV、answer-only rank-local token mean→GA4→DDP平均保持。
8×micro8×GA4=GBS256、3epochs/5771steps每epoch/17313updates/866warmup；
LM maxLR3e-4、mapper maxLR6e-4、原LambdaLR floor.1、AdamW(.9,.999)/eps1e-8/WD.01、
bias/低维不衰减、GradNormTracker、FP32 forward/无autocast/GradScaler/关闭TF32保持。
共享音频立即训练、后台默认4workers复制、optimizer边界全rank MIN切换及先reap再清理保持。
原完整音频checkpoint/八rank RNG及采样游标恢复保持，拒绝旧路线或不同源资产/代码/数据/配方恢复。
不增加smoke或CPU张量测试前置；保留原CED配置检查和CPU index准备后直接vc submit。
原mellow_c8204d8环境、镜像、pdgpu-5090/32CPU/256G/8GPU/1node保持。

GitHub同步后远程仓库根执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_mizar_s1_ced_small_text_epoch1_5090.sh --stage-workers 4
```

默认输出outputs/RSmol/mizar_s1_ced_small_text_epoch1_gbs256_5090/formal_<timestamp>/，
沿母本再追加formal/；最终formal/checkpoints/model--step-17313.ckpt与model--epo-3.ckpt。
index-cache/log/job/tmpfs命名独立；README含显式文本来源、新输出路径、同run完整恢复及精确git提交命令。

python -B tests/validate_mizar_s1_ced_text_epoch1.py：45项本地检查通过，3项真实CPU tensor缺依赖跳过。
覆盖35份母本SHA、全部未调整文件逐字节一致、整个semantic recipe、17314个LR位置、
GradNorm数值、实际step0初始化不读文本状态、旧音频恢复拒绝、严格LM加载与tokenizer、
共享读取/后台复制/切换/失败清理、Bash正式提交资源和参数及原完整更新循环继承。
报告audit_reports/mizar_s1_ced_text_epoch1_validation.json；可在远程mellow_c8204d8可选加--require-tensors，
仅使用合成CPU模型，不要求生产权重/数据，也不作为训练前置。Windows沙箱拒绝临时目录和Bash管道后，
经授权在沙箱外运行同一本地检查。未代为git commit/push、读取远程生产资产或提交GPU作业，
不登记远程权重加载、真实训练或八rank恢复PASS。仅前置本条，原RM内容字节完整保留。

## 2026-11-09：Mizar 文本 Huginn 类共享状态投影，两次独立单 epoch 训练

按已确认方案复制并隔离新路线，说明与执行/提交命令见 code/RSmol/mizar_text_5_10x2_5_huginn/README.md。
本地 Windows 维护核心代码、GitHub 中转、远程 Linux 保存权重/数据/输出并执行任务。
保留原 Mizar 文本、LoRA 及其他路线，16 份母本文件的归一化 LF SHA256 记录于 source_guard.json。

独立模型 recursive_model_mizar_text_5_10x2_5_huginn.MizarHuginnForCausalLM：
20 物理层/30 次 Transformer 执行，E=前5层输出；S0 为 [B,L,576] 独立逐元素截断高斯，
底层 σ=√(2/5)、±3σ 截断，每次完整 forward 只采样一次；S0 为临时激活，不是模型参数或持久状态。
S1=Core(A(cat([S0,E])))，S2=Core(A(cat([S1,E])))，S2 直接进入后5层/final norm/head。
同一 Linear(1152,576,bias=False) 调用两次，新增663,552参数；拼接顺序固定[state,prelude]。
E 和 S1 不 detach，固定两轮完整反传，所有继承权重及A全量训练；沿用原 norm/attention/RoPE/30槽cache。
A采用 σ=√(2/(5×576))、±3σ 截断正态，在独立CPU seed0 RNG上下文中初始化，不改变调用者RNG。
投影在BF16 autocast后转回原FP32 residual dtype；不引入MeSH、LoRA、sandwich norm、可变深度或截断BPTT。

CPU离线转换8线程，严格从 Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt 的 caption_decoder.lm.* 抽取，
不使用 assets/smollm2-135m/model.safetensors；仅核验最终checkpoint及文本assets的官方release SHA和tensor inventory。
沿用前1..5、中6/8/10/12/14/16/18/20/22/24、后26..30的一基选层；逐项核验继承tensor并严格组装唯一新增A。
验证30次物理trace、A两次调用、保存重载全部tensor含A、绑定权重、固定同一噪声实现的logits和tokenizer。
显式新模型类加载，无全局AutoModel注册；默认模型 models/Mizar159M-text-5-10x2-5-huginn，拒绝覆盖，失败staging保留。

沿用原8×micro8×GA16=GBS1024、9244updates/9244scheduler domain/463warmup、每次单epoch。
epoch1 max/min LR=8e-4/8e-5，epoch2=2e-4/2e-5；用户手动将 --model-dir 指向epoch1完整checkpoint-step-009244。
第二epoch严格继承全部训练权重含A，不读training_state.pt；optimizer/scheduler/RNG/计数/游标重新开始、seed0从头读。
保留85片seed0 shuffle后连续分rank、buffer4096、片尾不足micro8丢弃、context1024/动态padding/不packing。
FP32参数及AdamW状态、BF16仅forward、FP32 CE、单组AdamW(.9,.95)/eps1e-8/WD.1/clip1、全局有效token加权梯度均保留。
每500步及最终保存，保留8500/9000/9244；名义每epoch9,465,856样本，不声明严格遍历全部有效文本恰好一次。

模型Torch CPU/CUDA RNG按seed+1009×rank独立，结构审计保护RNG；完整checkpoint收集每rank的Python/NumPy/CPU/当前CUDA RNG。
同epoch --resume-from要求相同LR、新空输出目录，按rank恢复RNG、optimizer/scheduler/计数/数据游标，累计到9244。
仍不保存bounded-shuffle buffer内容，不声称数据逐样本连续或八rank训练bitwise exact。
正式入口直接vc submit，无数据扫描/Gate B/smoke前置；沿用pdgpu-5090/32CPU/256G/8GPU/1node及原镜像/rsmol环境。
新模型/输出/log/job/环境前缀RSMOL_MIZAR_TEXT_5_10X2_5_HUGINN完全隔离，转换CONVERT_OUTPUT_DIR与训练OUTPUT_DIR分开。

远程仓库根 /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM 同步后：

```bash
bash code/RSmol/scripts/convert_mizar_text_5_10x2_5_huginn.sh
bash code/RSmol/run_stage4_mizar_text_5_10x2_5_huginn_training_5090.sh --max-lr 8e-4 --min-lr 8e-5
```

本地 python -B tests/validate_mizar_text_5_10x2_5_huginn.py：33项通过，13项真实CPU tensor因缺Torch等依赖跳过。
涵盖母本SHA、原更新/数据/损失/attention/cache AST、全9245点LR、第二epoch实际控制流、完整RNG合同拒绝错误恢复、
NumPy执行模型实际循环并对照两轮递推公式、真实Bash模拟vc→torchrun资源/转义/旧环境隔离/失败传递。
NumPy不等于PyTorch autograd验证；可在远程rsmol运行 --require-tensors 的小模型CPU测试，无需生产资产、不作为训练前置。
张量测试覆盖共享A与完整梯度、分布/初始化RNG、固定噪声数值/BF16 residual、训练后A保存重载/缺A严格拒绝、
固定每token噪声的30槽cache、每rank RNG审计保护及完整checkpoint序列化往返恢复。
报告 audit_reports/mizar_text_5_10x2_5_huginn_validation.json；Windows沙箱临时目录受限后在获准的沙箱外运行同一本地检查。
未代为git commit/push、访问远程生产资产、执行真实转换或提交GPU作业，不登记远程转换/训练/八rank恢复PASS。
原RM内容及工作区另一条LoRA记录完整保留；提交命令精确列出Huginn文件，RM.md按块仅选本条记录。

## 2026-11-09：Mizar 文本中间两轮独立 LoRA rank8/alpha16 隔离实现

按用户确认计划，在既有 Mizar 文本 5＋10×2＋5 路线基础上复制隔离。
说明与执行/提交命令：code/RSmol/mizar_text_5_10x2_5_loop_lora_r8/README.md。
保持本地 Windows 维护核心代码、GitHub 中转、远程 Linux 保存全部权重/数据并执行任务。
原模型/转换/trainer/提交脚本不改，18 份参考源文件的归一化 LF SHA256 已记录并验证。

专用模型 recursive_model_mizar_text_5_10x2_5_loop_lora_r8.MizarTextLoopLoRAR8ForCausalLM，
20 物理层执行前5→中10第0轮→中10第1轮→后5，共30次；沿用原选层、attention/RoPE/30逻辑cache。
仅中间物理层5..14（零基）的 q/k/v/o、gate/up/down 七投影新增按轮独立 A/B，
rank8、alpha16、scale2、dropout0、A Kaiming/B零；140对、280 tensor、1,628,160新增参数。
各层/投影/轮次独立，基础W共享且继续训练，前后五层无LoRA；所有参数同LR、单组AdamW WD.1。
原W/bias对象与state_dict名称保留，初始化隔离CPU RNG；显式模型类加载，不调用全局AutoModel注册。
关闭decoder gradient checkpointing，明确拒绝启用，保证按轮作用域与autograd选中参数一致。

CPU离线转换8线程，源为Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt的caption_decoder.lm.*，
不从assets/smollm2-135m/model.safetensors取权重；只核验final checkpoint及文本assets官方release SHA。
严格加载源LM并逐项继承选中权重，检查LoRA范围/数量、30次trace、全量可训练、绑定embedding/head；
零B logits与相同继承权重的原循环模型精确比较，保存重载全部tensor（含A/B）、logits、tokenizer。
拒绝覆盖，失败staging保留；默认模型models/Mizar159M-text-5-10x2-5-loop-lora-r8。

复制母本完整训练更新循环、数据流和优化方法：8×micro8×GA16=GBS1024，
每次单epoch 9244updates/9244scheduler domain/463warmup；epoch1 max/min8e-4/8e-5，epoch2为2e-4/2e-5。
用户手动用 --model-dir 指向epoch1完整checkpoint-step-009244提交epoch2，完整继承基础权重及两套已训练A/B，
不读取training_state.pt；optimizer/scheduler/RNG/计数/游标重置、seed0从头读。
同epoch --resume-from恢复完整状态并要求同LR、新空输出目录，累计至9244；旧路线/缺失A/B拒绝。
保留FP32参数和AdamW状态、BF16仅forward、FP32 CE、全局token归一化、无额外GA除法、clip1。
85片seed0 shuffle后连续分rank（11×5+10×3），buffer4096、片尾不足micro8丢弃、动态padding/context1024/无packing。
每500步及最终保存，保留8500/9000/9244；全恢复保留母本shuffle buffer未保存、仅rank0模型RNG快照限制，
不声称逐样本连续或八rank bitwise exact。

正式入口直接vc submit，无CPU数据扫描/Gate B/smoke前置；沿用pdgpu-5090/32CPU/256G/8GPU/1node、原镜像和rsmol。
模型/输出/log/job/环境变量完全隔离，转换CONVERT_OUTPUT_DIR和训练OUTPUT_DIR分开。
远程仓库根/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM同步后CPU转换和正式提交：

```bash
bash code/RSmol/scripts/convert_mizar_text_5_10x2_5_loop_lora_r8.sh
bash code/RSmol/run_stage4_mizar_text_5_10x2_5_loop_lora_r8_training_5090.sh --max-lr 8e-4 --min-lr 8e-5
```

本地 python -B tests/validate_mizar_text_5_10x2_5_loop_lora_r8.py：34项通过，10项真实CPU tensor因缺Torch等依赖跳过。
包含参考源SHA、完整更新/数据/attention/cache AST、两组各9245点LR、第二epoch实际启动不反序列化旧状态、
NumPy执行真实LoRA前向/有限差分/异常作用域清理、真实Bash vc→torchrun转义/资源/新旧环境隔离/失败传递。
NumPy不等同验证PyTorch autograd。10项tensor测试留给远程rsmol --require-tensors，可运行合成CPU模型，
覆盖任务梯度两轮A/B、初始化RNG与继承权重、训练后非零LoRA保存重载、缺A/B严格拒绝、30槽cache、
完整checkpoint optimizer moments/RNG/指定rank游标恢复；无需生产模型/数据，不作为训练前置门槛。
报告audit_reports/mizar_text_5_10x2_5_loop_lora_r8_validation.json；Windows沙箱拒绝测试临时目录后在获准的沙箱外运行。
未代为git commit/push、访问远程生产资产、执行生产转换或提交GPU作业，不登记远程转换/训练/八rank恢复PASS。
本条仅前置项目记录，原RM内容完整保留。

## 2026-11-09：Mizar 最终文本权重抽层循环与单 epoch 文本训练

按用户确认方案完成独立代码，说明见 code/RSmol/mizar_text_5_10x2_5/README.md。
继续本地 Windows 维护核心代码、GitHub 中转、远程 Linux 保存全部权重/数据和执行任务。
原 5＋10×2＋5 与 5＋20×2＋5 及其他既有路线保持不变；十份母本归一化 LF SHA 记录于新路线 source_guard.json。

CPU 转换从 models/Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt
提取 caption_decoder.lm.*，不使用 assets/smollm2-135m/model.safetensors 作为训练权重。
只校验最终 checkpoint 和文本配置/tokenizer 的官方 release SHA，不要求音频资产或构造 CED/mapper。
前五/后五层保留，中间原二十层沿用隔层取十层：一基 6,8,10,12,14,16,18,20,22,24；
20 物理层，执行前5→中10→中10→后5共30次，中间参数共享，无 MeSH/router/LoRA/音频分支。
使用原 recursive_model_5_10_5.RecursiveLlamaForCausalLM 显式加载，不调用全局 AutoModel 注册。
转换检查源 LM 严格加载、绑定 embedding/head、全部继承 tensor、30次 trace、保存重载 tensor/logits/tokenizer，
CPU 离线8线程、拒绝覆盖、失败 staging 保留；默认输出 models/Mizar159M-text-5-10x2-5。

独立单 epoch trainer 复制较新无审计文本入口，恢复原 8×micro8×GA16=GBS1024、
9244 updates/9244 scheduler domain/463 warmup，保留原完整更新循环、全局有效 token 加权 CE、
FP32 参数/AdamW 状态、BF16 仅 forward、FP32 CE、单组 AdamW(.9,.95)/eps1e-8/WD.1/clip1。
原85片 seed0 shuffle后连续分给八rank、片内 buffer4096/片尾不足8丢弃、动态padding/context1024/不packing保持。
每次名义额度9,465,856样本，不保证严格完整数据遍历恰好一次；每500步及最终保存，保留8500/9000/9244。
显式 --max-lr/--min-lr，min默认0.1×max；epoch1为8e-4/8e-5，epoch2为2e-4/2e-5。
用户手动以 --model-dir 指向 epoch1 的完整 checkpoint-step-009244 开始 epoch2，
只加载模型，不读 training_state.pt；优化器/scheduler/RNG/计数/数据游标重置，seed0 从头读取。
两个 epoch 各自 min→max warmup，再cosine回min，不合并成18488步scheduler。
同epoch --resume-from 要求本路线完整checkpoint和相同LR，累计到9244，使用新空输出目录。
恢复继承原母本限制：保存八rank游标但无shuffle buffer，模型RNG仅rank0快照，不声称八rank bitwise exact。

正式入口直接 vc submit，无CPU数据扫描/Gate B/smoke前置；沿用 pdgpu-5090/32CPU/256G/8GPU/1node、原容器和rsmol环境。
新路线模型/输出/log/job/环境变量隔离，转换 CONVERT_OUTPUT_DIR 和训练 OUTPUT_DIR 分开。
远程仓库根目录 /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM 同步后：

```bash
bash code/RSmol/scripts/convert_mizar_text_5_10x2_5.sh
bash code/RSmol/run_stage4_mizar_text_5_10x2_5_training_5090.sh --max-lr 8e-4 --min-lr 8e-5
```

README含固定epoch1/epoch2输出、手动第二epoch、完整恢复、执行和精确git add/commit/push命令。
python -B tests/validate_mizar_text_5_10x2_5.py：28项本地检查通过，5项真实CPU tensor因缺Torch等依赖跳过。
覆盖母本SHA、完整更新循环/数据/损失AST、所有9245点LR、最终权重初始化和错路线拒绝、
实际FORMAL启动不加载旧训练状态、原micro8片尾规则、Bash vc→torchrun转义/资源/显式LR/失败传递。
报告 audit_reports/mizar_text_5_10x2_5_validation.json；远程rsmol可选加 --require-tensors 验证合成CPU张量。
Windows沙箱拒绝临时目录后，经授权在沙箱外运行同一本地验证。
未代为git commit/push、读取远程生产资产、执行生产转换或提交GPU作业，不登记远程转换/训练/恢复PASS。
本条仅前置项目记录，原RM内容完整保留。

## 2026-11-09：新增两条隔离的固定三循环文本完整一轮训练

按用户确认方案落代码：纯5＋10×3＋5，以及5＋10×3＋5 MeSH六槽、四组write/read routers（8个独立Linear模块）。
两条均20物理层、40逻辑执行/缓存槽，中间十层共享参数执行三次；MeSH每forward重建[B,6,L,576]激活，
槽0原始embedding、其余五槽零，prelude query/value均用prelude输出，三轮query用各轮输入、value用各轮输出。
8个Linear(576,6,bias=True)共16个tensor/27,696参数；router softmax FP32，诊断非致命，无辅助loss。
继续本地Windows编辑核心代码、GitHub同步、远程Linux保存全部权重/数据和运行任务。

新增模型recursive_model_5_10x3_5.py、recursive_model_5_10x3_5_mesh_6slot.py，
各自独立convert_stepwise、train_stage4_ddp、CPU转换shell、vc FORMAL提交器和完整恢复入口。
默认干净models/SmolLM2-5-10-5二十层直接继承；亦支持原始models/SmolLM2三十层固定20层映射。
不从旧训练checkpoint或已有MeSH/新递归路线初始化；转换CPU离线8线程，拒绝覆盖，验证继承tensor、
40次forward、保存重载tensor/logits/tokenizer后发布，失败staging保留。两条使用专用模型类，无全局AutoModel注册调用。

两条训练均独立复制七槽v2较新完整epoch母本：8×micro4×GA32=GBS1024，9244updates、9244scheduler、463warmup、
epochs1/context1024/seed0/maxLR8e-4/minLR8e-5；FP32参数和AdamW状态、BF16仅forward、FP32 CE、
全局有效token归一化梯度、clip1、无GradScaler/TF32。AdamW(.9,.95)/eps1e-8，矩阵WD.1、bias/norm/低维WD0。
两条统一85片按文件名排序后index%8分rank、第一轮顺序读取、动态padding、不packing；沿用母本shard尾不足batch保留规则。
此读取和decay分组与历史x2纯文本不同，已按用户确认统一两条新路线。
项目一轮名义额度9244×1024=9,465,856，不声明严格遍历全部有效文本恰好一次。

正式入口直接vc submit：pdgpu-3090/8GPU/64CPU/256G/1node，不加CPU数据扫描、Gate B或smoke前置门槛。
模型目录/训练输出/日志/job/env/架构和训练合同完全分开；转换CONVERT_OUTPUT_DIR与训练OUTPUT_DIR分开。
每500步和最终保存，保留8500/9000/9244三个完整checkpoint；完整恢复要求同路线同FORMAL配置，
保存全部rank游标/Python/CPU/CUDA RNG、optimizer、scheduler、manifest，使用新空输出目录累计训练到9244。

纯路线说明：code/RSmol/text_5_10x3_5/README.md；MeSH路线说明：code/RSmol/text_5_10x3_5_mesh_6slot/README.md。
文档包含CPU转换、vc正式提交、同路线恢复、远程CPU验证和精确Git add/commit/push命令。
远程同步后，分别执行（仓库根目录/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM）：

```bash
bash code/RSmol/scripts/convert_stepwise_5_10x3_5.sh
bash code/RSmol/run_stage4_5_10x3_5_formal_3090.sh
bash code/RSmol/scripts/convert_stepwise_5_10x3_5_mesh_6slot.sh
bash code/RSmol/run_stage4_5_10x3_5_mesh_6slot_formal_3090.sh
```

python -B tests/validate_text_x3_routes.py：26项本地合同/游标/Bash模拟提交检查通过，9项真实CPU tensor因缺Torch等依赖跳过。
含母本十文件归一化LF SHA保护、attention/cache/MeSH读写AST继承、两路线读取/更新主体一致性、
全9245点LR曲线、错路线/错配方拒绝、实际row cursor跳过、vc环境转义和互不串线等检查。
报告audit_reports/text_x3_routes_validation.json；远程rsmol可加--require-tensors跑合成CPU转换/梯度/cache/训练/恢复验证。
临时目录/Bash测试因沙箱权限失败后，经授权在沙箱外执行相同本地验证。
未代为git commit/push、读取生产权重/数据或提交真实GPU作业，不登记远程转换/训练/八rank恢复PASS。
原母本不变，工作区既有Mizar评测改动未覆盖；本文仅前置本条记录，原内容和用户既有修改完整保留。

## 2026-11-09：三层音频CA＋input重注入、官方input-only的MMAU/MMAR评测

原两个CED评测入口已扩展至26条交互/MeSH/官方循环路线，见
[精确产物映射、协议和四条提交命令](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)。
继续本地Windows维护核心代码、GitHub同步，权重/数据与GPU作业均在远程Linux。

新增recursive_5_10_5_layer4812_crossattn_audio_reinject绑定formal_20261109_005039335295104的step17313；
短训练目录in_ca4812，20物理/30执行，CED单次编码提取raw4/8/12，逻辑5/15执行input→音频CA，
完整加载4,334,405参数/32份分支tensor，三个audio banks和input投影每完整LM forward各一次。
新增official_final_s1_5_20x2_5_input_only绑定formal_20261107_220147075105401的step34626；
独立input-only模型、30物理/50执行，逻辑5/25只注入input，完整训练state458份tensor；
GPU可用runtime构建后必须用训练checkpoint覆盖初始化bundle，不加载LoRA/中间层分支。

评测侧规范化两项/三项prefix返回值，增加只读编码/真实交互/投影/物理层调用hooks；
原训练、转换与模型源码及其生产SHA合同不改。精确选择对应step和同run的formal/runtime.json，
同目录中间checkpoint不参与默认选择。训练geometry分别8,8,4与8,4,4；评测仍单GPU/batch1。
原CED协议、数据及选项顺序、32k/fixed20、256prompt/383prefix/首logit382、FP32/seed1234/TF32关闭、
mask=None/无KV/完整重算argmax/max300/EOS、原始输出/官方scorer/1000分母/零skip保持。

python -B tests/validate_mizar_s1_ced_multilayer_eval.py：317项实际本地检查通过，
39项真实CPU tensor检查缺Torch/Transformers跳过（本次新增4项）。覆盖两路线实际合同与加载顺序、
CA真实源码NumPy数值行为、完整52种千条模拟流程、原续跑/评分/旧分支回归及Bash假提交。
报告audit_reports/mizar_s1_ced_multilayer_eval_validation.json；--require-tensors要求无张量跳过。
Windows沙箱临时目录受限后，经授权在沙箱外运行相同本地流程。
未执行git commit/push、远程checkpoint/runtime读取或真实GPU作业提交，不登记远程评测PASS。

## 2026-11-09：修复纯文本5＋20×2＋5启动，取消新增CPU数据审计

用户远程日志已完成模型forward_trace_done，随后被初版新增的
validate_cpu_audit中的“CPU audit dataset directory mismatch”阻断，尚未进入第一步训练。
该判断比较历史报告data_dir与当前容器目录，不能据此认定实际数据不匹配；原5+10×2+5文本母本无此检查。
按用户要求撤掉新增流程，继续本地Windows改核心代码、GitHub同步、远程Linux保存资产和执行训练。

正式launcher现在和原文本提交器一样直接vc submit，不再调用prepare_text_5_20x2_5.py，
不自动运行Gate B、扫描85片footer、分词三个sample shard或比较报告目录/tokenizer文件。
训练默认无需--audit-report；使用原discover_parquet_files/assign_shards，从当前数据目录或其data/子目录
发现85个shard并按seed0分给八卡，然后直接进入原streaming训练。旧报告若显式提供仅存历史记录，
不参与路径/容量匹配、不提供训练文件路径；缺失/损坏说明后继续。当前dataset_audit明确NOT_RUN，
不将历史报告记成本次审计PASS。手动prepare旧命令仅检查模型配置，不再生成或要求CPU报告。

模型/转换文件未改；30物理/50执行、8×micro4×GA16=GBS512、18488updates/925warmup，
FP32参数/BF16前向/FP32 CE、全局有效token加权loss、AdamW及完整更新主体保持。
本次失败无已训练checkpoint需要恢复，既有转换模型直接复用，不必再次转换；同步修复后执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_stage4_5_20x2_5_training_5090.sh
```

python -B tests/validate_text_5_20x2_5.py：50项本地检查通过，8项真实CPU tensor因缺依赖跳过。
新增实际FORMAL启动控制流回归（替换GPU/模型执行），无报告/旧报告异挂载路径均从forward_trace_done进入run_training；
八rank manifest广播、可选报告缺失/损坏、原85片发现/分配、Bash直接vc→torchrun无CPU preflight均通过，
母本SHA和原更新/读取/损失/attention/cache AST对照通过。报告audit_reports/text_5_20x2_5_validation.json。
按既有授权在沙箱外运行临时目录/Bash测试；本次未读取远程资产、提交真实作业或验证GPU训练完成。
以下初版记录的自动CPU审计/匹配流程由本条修复取代，最新用法见[README](code/RSmol/text_5_20x2_5/README.md)。

## 2026-11-09：纯文本 SmolLM2 5＋20×2＋5，GBS512 正式训练

按已确认计划实现独立非MeSH纯文本路线，见[转换、正式训练与恢复说明](code/RSmol/text_5_20x2_5/README.md)。
继续保持本地Windows只改核心代码、GitHub中转、远程Linux保存权重/数据和执行训练。
母本为run_stage4_5_10_5_5090.sh；原training_5090同名入口只是该母本的兼容别名。
原模型/转换/训练/CPU审计等10个文件SHA256记录于text_5_20x2_5/source_guard.json，母本均未修改。

从远程models/SmolLM2原始30层初始化，源层0..29一一继承，不抽层、不平均。
新recursive_model_5_20x2_5.py保存30物理层，执行0..4、5..24、5..24、25..29，共50次。
两轮中间20层复用同一参数；KV分50逻辑槽，前后5层只执行一次。
embedding/final norm/lm_head/权重绑定/tokenizer/RoPE与attention配置继承；全量训练，无MeSH/router/memory/LoRA/音频。
转换器CPU离线8线程，拒绝已有输出和递归/训练源；严格tensor继承、源模型单遍30层一致性、50次trace、
保存重载权重/logits/tokenizer检查后发布。失败staging保留诊断，显式专用模型类加载，不改全局AutoModel注册。

8×micro4×GA16=GBS512，18,488updates/18,488 scheduler domain/925warmup，
保持9,465,856样本预算（原9,244×1,024）。max/minLR8e-4/8e-5，原FP32参数/BF16 autocast/FP32 CE，
context1024、单组AdamW(0.9,0.95)/eps1e-8/WD0.1/amsgrad false、clip1.0、seed0/buffer4096/workers0保持。
原85片分配/片内shuffle/tokenize/padding及完整更新主体AST对照一致；
文本loss仍为跨所有rank与16次累积的有效token总数加权，无额外GA除法；不采用音频microbatch均值损失。
每片末尾不足microbatch仍丢弃；micro4可改变片尾丢弃数，因此保持样本预算与读取规则，不保证逐样本/token数完全一致。
每500步及最终保存，保留最新3个完整checkpoint；正常最终保留17500、18000、18488。

远程同步本地代码后，在登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash scripts/convert_stepwise_5_20x2_5.sh
bash run_stage4_5_20x2_5_training_5090.sh
```

转换默认models/SmolLM2-5-20x2-5；训练默认outputs/RSmol/text_5_20x2_5_gbs512/formal_<timestamp>_<pid>/formal/。
可用--audit-report复用兼容原CPU Gate B报告，否则先运行原CPU审计再提交一个FORMAL；
检查85片路径/大小/行记录、tokenizer当前文件一致性、context与数据目录，重建seed0八卡分配并核对正式raw容量。
采样内容不冒充全量有效行数证明。无自动GPU smoke，显式FORMAL，不会沿旧默认进入十步Gate D。
独立模型/输出/log/job/tmp和RSMOL_5_20X2_5_环境变量；原rsmol、原容器、pdgpu-5090/32CPU/256G/8GPU/1node。
最终formal/checkpoint-step-018488/；--resume-from指定本路线FORMAL完整checkpoint，--output-dir用新的空外部目录。
恢复模型/optimizer/scheduler/计数/manifest/各rank cursor，拒绝旧5+10×2+5、MeSH、Gate D/E和不同配方。
沿用文本母本限制：bounded shuffle不保存buffer，模型Python/Torch/CUDA RNG只存rank0，
并非八rank独立RNG恢复；bounded_shuffle_bitwise_exact=false，不承诺逐样本连续或bitwise exact。

python -B tests/validate_text_5_20x2_5.py：45项实际本地检查通过，8项真实CPU tensor检查缺依赖跳过。
覆盖母本SHA、原更新/损失/数据及模型forward/attention/cache AST、50槽实际helper、全部18,489个LR位置、
配方/恢复拒绝、真实micro4迭代/审计复用，以及实际Bash假vc/conda/torchrun转换/正式/恢复/失败传递。
Windows沙箱临时目录受限后，经授权在沙箱外运行相同测试；报告audit_reports/text_5_20x2_5_validation.json。
手动--require-tensors要求真实tensor用例无skip；未执行git commit/push、远程生产资产读取、模型转换或GPU作业提交，
不登记生产转换、八卡训练或八卡恢复PASS。

## 2026-11-08：非MeSH CED4/8/12，input后串行音频CA正式训练

按用户确认方案从原layer36912_crossattn完整复制隔离，串行input重注入参考8→4路线。
见[架构、正式提交与完整恢复](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_recursive_5_10_5_ced_small_in_ca4812/README.md)。
本地Windows维护核心代码、GitHub中转，权重/数据/正式GPU作业均在远程Linux。
内部in_ca4812短路径兼容Windows；独立route/launcher/output/job/log/index-cache/tmpfs/resume身份。

CED冻结/eval，单次编码提取raw block4/8/12（零基3/7/11，final LN前）。
各自保留affine LN1536→Linear1536→576→affine LN576；三个bank每完整forward计算一次。
原final mapper及20物理/30逻辑、5+10×2+5 schedule保持，无MeSH/memory/LoRA。
原input音频E0经共享Linear576→576每forward只投影一次，不detach。
逻辑5/15分别先用raw pre-input audio hidden的tanh gate注入input，再由post-input hidden
逐音频token生成126组三层softmax，同时间混合三层作K/V；Q为LN(post-input audio hidden)，
CA gate读取raw post-input hidden。MHA576/9heads/dropout0，每Q可看126音频K/V。
两次残差都只写回0..125；SEP126及文本位置保留。删除轮次偏置、CA输出Norm及残差系数。
全部新增模块两处共享；两个残差gate和depth gate零初始化；CA输出weight非零，CPU RNG隔离。
相对普通CED循环母本新增4,334,405参数/32份tensor，全部新增及mapper maxLR6e-4，原LM3e-4。

原hybrid1,477,492行/fixed20/683token/FP32/无autocast/TF32关闭/GradScaler保持；
8×micro8×GA4=GBS256，3epochs/17313updates/866warmup；原AdamW/LambdaLR/GradNorm、
answer-only rank-local token mean→GA→DDP、数据顺序、共享启动/默认4workers后台复制、
optimizer边界全rank MIN切换、先reap后清理、完整checkpoint及八rank RNG恢复合同保持。
首步审计两残差gate，开门后逐分支梯度审计；记录两轮depth权重和input/CA残差RMS。

本地新增实现提交推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer4812_crossattn_audio_reinject_5090.sh --stage-workers 4
```

直接一个formal，无自动smoke/tensor前置作业；原容器/mellow_c8204d8，pdgpu-5090/32CPU/256G/8GPU/1node。
默认outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_layer4812_crossattn_audio_reinject_5090/formal_<timestamp>/formal/，
最终checkpoints/model--step-17313.ckpt及model--epo-3.ckpt；完整恢复仅同路线/源码/资产/数据/依赖/配方及原run root。
原36912与串行8→4checkpoint不可full resume；既有MMAU/MMAR evaluator需另行适配新合同/state_dict。

python -B tests/validate_mizar_s1_ced_ca4812_audio_reinject.py：118项实际本地检查通过，
39项真实CPU tensor检查因缺Torch等依赖跳过（新路线12项）。覆盖原文件SHA保护、复制源码inventory、
骨干/mapper/预处理/整个更新循环AST、实际NumPy逐token混合/raw gate输入/音频写回/CA幅度/因果性、
LR与模块/梯度失败审计、真实Bash模拟提交/共享启动/后台复制/集体切换/清理及旧路线回归。
Windows沙箱临时目录受限后，经授权在沙箱外运行同流程；报告audit_reports/mizar_s1_ced_ca4812_audio_reinject_validation.json。
手动--require-tensors要求无skip。未执行git commit/push、生产资产读取、GPU训练、八卡恢复或作业提交，不登记远程PASS。

<!-- CA4812_RECORD_END -->
## 2026-11-08：七条新增训练产物的 MMAU test-mini / MMAR 评测适配

已扩展既有两个CED评测提交入口，详细映射、精确默认run和14项提交命令见
[二十四路线评测说明](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md#2026-11-08新增七条路线共14项评测)。
保持本地Windows改代码、GitHub同步、远程Linux保存权重/数据与执行评测。

新增variant为recursive_mesh_4slot、recursive_mesh_6slot、recursive_mesh_7slot_v2，
非MeSH串行8→4的loop_lora_r4、loop_attn_shared_mlp_modality_lora_r8、
loop_attn_shared_mlp_shared_modality_lora_r8，以及official_final_s1_5_20x2_5。
前三条指向用户提供的3090产物run；前六条精确读取step17313，官方版本step34626，
同run配套formal/runtime.json，不搜索latest或中间checkpoint。

直接复用训练模型，严格加载完整音频checkpoint；4/6/7槽为全序列memory，
七槽v2保留最终9244步文本来源校验。两种Attention共享LoRA保留不同family布局，
MLP共享+模态独立分支各scale1并行相加；rank4为alpha8/scale2。
官方路线独立GPU-safe加载与manifest审计后严格覆盖1038份训练state，
保留30物理层/50次执行、逻辑5/25的串行8→4和两轮r8 LoRA。
训练源码、共享模型和生产身份SHA检查均未修改。

原fixed20、383-token prefix、FP32/seed1234/TF32关闭、无KV cache、完整重算argmax、
最多300新token/首次EOS停止及原始输出直接交官方scorer保持；各benchmark完整1000条。
仍提交pdgpu-5090/8CPU/32G/1GPU/1node、mellow_c8204d8。

python -B tests/validate_mizar_s1_ced_multilayer_eval.py：293项本地检查通过，
35项真实CPU tensor检查因缺Torch/Transformers跳过（新增3项）。
覆盖七条实际合同、全部跨路线拒绝、严格加载/冻结顺序、逐步执行与LoRA family验证、
实际源码NumPy非零LoRA与缩放/基础投影一次、14项Bash假提交及checkpoint覆盖，
全部24个variant双benchmark的1000条合成流程，以及旧路线回归。
Windows沙箱临时目录/Bash受限后，在获准的沙箱外执行完整校验；报告
 audit_reports/mizar_s1_ced_multilayer_eval_validation.json。
--require-tensors要求真实张量检查无跳过。未执行git commit/push、远程权重/runtime读取或评测提交，
未登记远程GPU评测PASS。

## 2026-11-07：非MeSH CED8→4，Attention共享＋MLP共享/模态独立并行LoRA

按用户确认计划从Attention共享、MLP模态独立r8路线完整复制隔离，见[正式训练实现、提交与完整恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_recursive_5_10_5_ced_small_in84_loop_attn_shared_mlp_both_lora_r8/README.md)。
本地Windows维护代码，经GitHub同步；权重、数据和真实GPU训练均在远程Linux。
内部in84/mlp_both缩写兼容Windows路径长度，both表示shared＋modality，正式launcher保留完整名称。

仅中间十个物理层5..14的q/k/v/o保持Audio/Text shared rank8/alpha16/scale2；
gate/up/down改为shared＋Audio private＋Text private三条独立LoRA，各rank8/alpha8/scale1。
每个MLP token使用共享与自身private两条残差，从同一投影输入并行相加，基础Linear仅一次。
显式系数之和1＋1=2，不保证独立残差实际幅度或更新量与原scale2单分支相同。
不同层/投影/轮次A/B均独立，原W/bias共享且全量训练，前后五层、mapper/音频MLP/input/gates不新增LoRA。
固定Audio0..125、Text126起含SEP；无模态学习router，原causal attention/RoPE/SwiGLU保持。

Attention614,400；MLP shared/audio/text各1,013,760，LoRA共3,655,680，较直接母版多1,013,760。
260对A/B即520份独立tensor；加原串行音频分支2,777,859，相对普通CED循环母本共新增6,433,539。
合同按family记录alpha/scaling，优化器以target＋branch区分attention_shared与mlp_shared；共24角色，8组LoRA A/B梯度审计。
每完整forward重置调用/形状/分支计数，要求140基础投影、260 LoRA分支和正确scope复位。

保持非MeSH20物理/30逻辑、prelude后input→CED8、loop1后input→CED4、loop2后直接suffix。
每forward一次input projection，CED gate仍读post-input hidden，CED冻结/eval及原mapper保持。
strict原非MeSH文本checkpoint-step-009244初始化；A Kaiming/B零/隔离CPU RNG；基础与音频初值及调用者RNG不被LoRA初始化扰动。
骨干/loader整个AST与母版一致，train更新函数整个AST相等；原hybrid1,477,492、683-token、FP32/无autocast/TF32关闭，
GradScaler、8×micro8×GA4=GBS256、3epochs/17313updates/866warmup，LM maxLR3e-4及LoRA/mapper/音频分支6e-4，
AdamW/LambdaLR/GradNorm、数据顺序、共享启动/后台staging、checkpoint及完整恢复流程保持。

本地代码通过GitHub提交推送后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_attn_shared_mlp_shared_modality_lora_r8_5090.sh --stage-workers 4
```

独立训练目录/launcher/route/output/job/log/index-cache/tmpfs/resume身份，直接提交一个formal，无自动smoke/tensor前置任务。
沿mellow_c8204d8、原容器、pdgpu-5090/32CPU/256G/8GPU/1node。
最终本run下formal/checkpoints/model--step-17313.ckpt及model--epo-3.ckpt。
full resume仅接受本路线同源码/资产/数据/依赖/配方和原run root，直接母版即使private矩阵形状一致也因缺MLP shared及alpha不同而拒绝。
现有MMAU/MMAR evaluator需为本新合同/state_dict单独适配。

python -B tests/validate_mizar_s1_attn_shared_mlp_both_lora_r8.py：152项实际本地检查通过，45项真实CPU tensor检查缺依赖跳过（新版10项）。
Python/Bash语法、257原文件SHA保护、20复制源码除命名外一致、整个骨干/loader/train更新函数AST及原配方对照通过。
实际源码NumPy并行两分支/scale1/base一次、共享MLP双模态梯度相加、125/126与轮次隔离、有限差分、post-input gate、
24角色/全LR/8组梯度审计失败、分支调用/scale/边界/scope拒绝、Bash模拟提交/参数转发及shared/staging/失败清理接口通过，含直接母版和原r8两顺序回归。
此前已确认Windows沙箱临时目录/Bash限制，本次完整流程经批准在沙箱外执行；报告audit_reports/mizar_s1_attn_shared_mlp_both_lora_r8_validation.json。
手动--require-tensors禁止skip；未执行git commit/push、远程生产资产读取、真实GPU训练或八卡恢复，不登记远程PASS。

## 2026-11-07：非 MeSH CED8→4，两轮独立 LoRA rank4 / alpha8

按用户确认计划，从原rank8/alpha16完整复制隔离，见[正式训练、提交与完整恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_lora_r4/README.md)。
保持本地Windows维护代码、GitHub中转、远程Linux保存权重/数据并执行真实训练。
新训练目录/launcher/route/output/job/log/index-cache/tmpfs/resume身份独立，原r8/r16及其他路线保持。

仅将中间十个物理层5..14七个投影的LoRA改为rank4、alpha8，scale仍2、dropout仍0。
q/k/v/o及gate/up/down每层每投影各有两轮独立A/B；同轮Audio/Text共享该投影LoRA，基础W/bias共享且全量训练。
140对A/B即280份独立tensor，实际GQA形状下两轮LoRA共814,080参数，较r8少814,080；
原串行音频分支2,777,859保持，相对普通CED循环母本共新增3,591,939。
A Kaiming/B零及隔离CPU RNG保持，严格加载原非MeSH文本checkpoint-step-009244后注册LoRA和原音频模块。

保留20物理/30逻辑、非MeSH无memory/router；prelude后input→CED8、loop1后input→CED4、loop2后直接suffix。
每forward一次共享input projection，CED gate仍读取post-input hidden。train/optim/骨干/文本loader完整AST与r8相等。
原hybrid1,477,492、683-token、FP32/无autocast/TF32关闭、GradScaler、8×micro8×GA4=GBS256，
3epochs/17313updates/866warmup，基础LM maxLR3e-4及LoRA/mapper/音频分支6e-4，
原AdamW/LambdaLR/GradNorm、12类梯度角色、数据顺序、共享启动/后台staging、保存与完整恢复保持。
完整恢复仅接受本r4同源码/资产/数据/依赖/配方checkpoint和原run root，原r8/r16形状不同不能full resume。

本地代码提交并推送GitHub后，在远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_lora_r4_5090.sh --stage-workers 4
```

直接提交一个formal，无自动smoke/tensor前置任务；沿mellow_c8204d8、原容器、pdgpu-5090/32CPU/256G/8GPU/1node。
默认outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_layer8_4_inject_audio_reinject_loop_lora_r4_5090/formal_<timestamp>/，
最终formal/checkpoints/model--step-17313.ckpt及model--epo-3.ckpt。

`python -B tests/validate_mizar_s1_ced_loop_lora_r4.py`：108项实际本地检查通过，33项真实CPU tensor检查缺依赖跳过（新版7项）。
Python/Bash语法、218原文件SHA保护、26复制源码受限差异、22源码除隔离命名外一致、完整骨干/loader/train/optim AST与训练配方对照通过。
实际源码NumPy非零LoRA、轮次/scale2/有限差分/post-input gate、全部12类LR/梯度审计、跨rank恢复拒绝、
真实Bash模拟提交/参数转发、共享启动/后台复制/失败清理/集体切换，以及原r8两顺序和串行母本回归通过。
Windows沙箱临时目录/Bash受限后，获准在沙箱外同流程复验通过；报告audit_reports/mizar_s1_ced_loop_lora_r4_validation.json。
手动加--require-tensors可要求真实CPU tensor用例无skip；不作为formal前置。未执行git commit/push、远程生产资产读取、GPU训练或八卡恢复，不登记远程PASS。
本r4/alpha8新合同的MMAU/MMAR评测器需另行适配。

## 2026-11-07：非 MeSH CED8→4，Attention共享/Transformer MLP模态独立的两轮LoRA

按已确认计划从`run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_lora_r8_5090.sh`
完整复制隔离，见[正式训练实现、提交与完整恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_recursive_5_10_5_ced_small_in84_loop_attn_shared_mlp_modality_lora_r8/README.md)。
保持本地Windows改核心代码、GitHub中转、远程Linux保存权重/数据和执行GPU作业的方式。
内部目录用in84缩写兼容Windows路径长度，正式launcher保留完整架构名称；原训练与评测代码保持。

仅中间十个物理层5..14加LoRA：q/k/v/o每投影每轮Audio/Text共享一对A/B，
gate/up/down每投影每轮Audio/Text分别独立；不同层、投影和轮次的LoRA不共享。
全部rank8/alpha16/scale2/dropout0，基础W/bias仍共享且全量训练，前五/后五层及其他模块不新增LoRA。
MLP位置0..125选audio，126起（含SEP、prompt、answer/PAD/生成）选text；无学习模态router，完整causal attention/RoPE保持。
Attention614,400、MLP audio1,013,760、MLP text1,013,760，LoRA共2,641,920参数，
200对A/B即400份独立tensor，比母本多1,013,760；相对普通CED循环母本加串行分支共新增5,419,779。

保持20物理层/30次执行、非MeSH无memory/router、每forward一次input projection、
prelude后input→CED8、loop1后input→CED4、loop2后直接suffix；CED gate仍读取post-input hidden。
原CED冻结/eval、mapper/音频MLP/gates/完整LM可训练，strict原非MeSH文本checkpoint-step-009244初始化，A Kaiming/B零及隔离CPU RNG。
683-token、hybrid1,477,492、FP32/无autocast/TF32关闭、原GradScaler、8×8×4=GBS256、3epochs/17313updates/866warmup，
LM maxLR3e-4及全部LoRA/mapper/音频新增模块6e-4，原AdamW/LambdaLR/GradNorm/数据顺序/共享启动及后台staging/保存恢复保持。
20类参数角色分别审计两轮Attention shared/MLP audio/MLP text的A/B梯度、参数变化和完整保存；
每forward重置轻量调用元数据，要求140次基础投影/200次LoRA分支、正确模态边界与finally scope复位。

本地代码提交推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_attn_shared_mlp_modality_lora_r8_5090.sh --stage-workers 4
```

直接提交一个formal，无自动smoke/tensor前置任务；沿mellow_c8204d8、原容器、pdgpu-5090/32CPU/256G/8GPU/1node。
训练目录/route/output/job/log/index-cache/tmpfs/resume身份独立；最终formal/checkpoints/model--step-17313.ckpt及model--epo-3.ckpt。
full resume仅接受本路线同源码/资产/数据/依赖/配方，旧两套/四套LoRA或MeSH/textmesh checkpoint不能直接完整恢复；
现有MMAU/MMAR evaluator需另行适配本合同和新state_dict。

`python -B tests/validate_mizar_s1_attn_shared_mlp_modality_lora_r8.py`：113项实际本地检查通过，35项真实CPU tensor检查缺依赖跳过（新版9项）。
覆盖Attention共享两段梯度相加、MLP125/126边界/有限差分/轮次、真实源码循环及post-input gate、梯度/调用拒绝、
真实Bash假提交/参数转发/共享启动/失败清理/集体切换和原母本回归；Python/Bash语法、146原文件SHA保护、
19复制源文件除命名外一致、完整骨干/train受限AST对照及原数据/更新/保存恢复合同通过。
报告`audit_reports/mizar_s1_attn_shared_mlp_modality_lora_r8_validation.json`；手动加`--require-tensors`禁止skip。
未执行git commit/push、远程生产资产读取、真实GPU训练、八卡恢复或作业提交，不登记远程PASS。

## 2026-11-07：官方 Mizar final，仅 input 重注入，5+20×2+5 CPU转换与GBS128正式训练

按用户已确认计划，从官方完整Mizar循环模型/训练器复制隔离实现；见[CPU审计与转换](code/RSmol/mizar_official_recursive_5_20x2_5_input_only/README.md)及[正式训练与恢复](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_official_final_s1_gbs128_5_20x2_5_input_only/README.md)。
保持本地Windows只改核心代码、GitHub中转、远程Linux保留权重/数据与执行的工作方式。
原serial84+LoRA模型、转换与训练代码不改；新模型/训练目录、route/output/log/job/index-cache/tmpfs和resume身份独立。

来源为完整官方models/Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt及其assets，
不从旧LoRA转换产物拆权重。保留30物理层、prelude0–4、中段5–24共享权重循环两次、coda25–29，
执行0..24,5..24,25..29共50次。只保留共享Linear(576,576) input projection和Linear(576,1) gate：
原final mapper输出A0只投影一次R，在逻辑5/25各自循环前H_audio += tanh(gate(H_audio))*R，
仅直接更新音频0–125；gate每轮读取当前hidden，R不detach。projection weight沿母本初始化、bias0，gate weight/bias0，
保留input初始化分配顺序及隔离CPU RNG。无LoRA、encoder中间层注入/MLP/gate/capture、memory或router。
CED冻结/eval，每音频批次只提取一次最终特征；原已训练mapper与完整LM继续训练。
新增332,929参数，总独立参数159,632,769；454原state加4份新增，共458份。

转换入口CPU-only/offline/8threads，直接终端运行、不提交GPU作业、不读训练数据；
保留完整来源SHA、454份strict继承、单遍30层对齐、合成fixed20音频683token完整50次前向，
保存后458份tensor精确重载及683token logits精确相等，最后原子发布；含CloudStor发布兼容及publish续发布。
默认新产物models/Mizar159M-5-20x2-5-input-reinject；已有目录拒绝覆盖。

本地提交并推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/scripts/mizar_official_recursive_5_20x2_5_input_only.sh convert --seed 0 --threads 8
```

转换成功后正式提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_official_final_s1_gbs128_5_20x2_5_input_only_5090.sh --stage-workers 4
```

训练strict加载全部458份state，GPU loader不调用会清空CUDA的CPU转换入口。
循环基础参数（含norm）和input新增参数maxLR6e-4；原mapper、prelude/coda、embedding/最终norm/lm_head为3e-4。
原S1 hybrid1,477,492条、3epochs、8×micro4×GA4=GBS128；11542updates/epoch、34626总步、1731warmup。
原FP32前向、无autocast/TF32、GradScaler/AdamW/LambdaLR/GradNorm、683token、answer-only CE和模板均保持。
loss仍为rank-local microbatch有效token均值→GA均值→DDP均值。首步gate有梯度/投影task梯度零，第二步检查投影梯度解锁。

沿母本initial_steps=0，计算节点只等本次owner/path metadata；共享原始音频立即训练，
单producer/默认4workers后台复制raw bytes，全部文件/字节通过后八rank在optimizer边界、取microbatches前
all_reduce(MIN)统一切到节点/dev/shm。producer异常中止，先停止/reap后只清理本token独立tmpfs。
半epoch保存5771/11542/17313/23084/28855/34626及epoch3final，完整保存八rank RNG/游标/optimizer/scheduler/scaler/GradNorm。
full resume只接受本路线同代码/依赖/资产/数据/配方、原output root；每次恢复重建staging并重新shared启动。
正式入口直接提交一个formal，无自动smoke/tensor前置任务；沿pdgpu-5090/32CPU/256G/8GPU/1node、原容器、mellow_c8204d8。
默认outputs/RSmol/mizar_official_final_s1_gbs128_5_20x2_5_input_only_5090/formal_<timestamp>/formal/。

python -B tests/validate_mizar_input_only.py：63项实际本地检查通过，12项真实CPU tensor检查缺依赖跳过。
含45原文件SHA保护、复制数据/工具字节一致、完整microbatch更新/保存RNG/GradNorm AST、所有34627个LR位置、
resume拒绝、被阻塞真实copier线程共享启动及完成切换、真实Bash假提交/CPU wrapper/计算入口先训练后复制完成/先reap后清理。
Python/Bash/LF检查通过；报告audit_reports/mizar_input_only_validation.json，--require-tensors禁止skip。
Windows沙箱临时目录/Bash受限后，沙箱外同流程复验通过。未执行commit/push、远程生产资产读取/转换、GPU训练、八卡恢复或作业提交，不登记远程PASS。

## 2026-11-07：七槽 v2，两阶段隔离转换、BF16文本训练与CED-small音频训练

按用户确认计划从当前四槽两阶段实现复制隔离，见[七槽v2转换、文本正式训练与音频衔接](code/RSmol/text_5_10x2_5_mesh_7slot_v2/README.md)和[七槽v2音频正式训练与恢复](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_7slot_v2_ced_small/README.md)。
本地仅维护代码，GitHub中转；权重、数据、CPU生产转换和真实GPU作业均在远程Linux。
原四/六槽、历史七槽3081步路线、音频七槽/文本五槽特征槽实验及评测器保持原样。
新类为RecursiveLlama5_10x2_5Mesh7SlotV2ForCausalLM，架构合同logical_30_physical_20_5_10x2_5_mesh_7slot_v2_3router，
新模型/源码/环境变量/训练合同/output/job/log/index-cache/tmpfs及恢复身份均独立。

hidden576、20物理/30逻辑、5+10×2+5、两轮中段共享保持；每forward重建[B,7,L,576]，
slot0原始embeddings，其余六槽零。三组write/read、六个独立Linear(576,7)、12份参数共24,234；
prefix output-query/value和loop input-query/output-value、原读写公式保持，初始化std=sqrt(2/(7×hidden))。
转换默认从干净models/SmolLM2-5-10-5，亦接受原30层SmolLM2；保留30→20映射，20层来源不再次抽层。
逐tensor继承核对、tied alias与tokenizer保持，只新建七槽routers；CPU/offline，默认拒绝已有目标/训练态来源/checkout模型输出。
默认产物models/SmolLM2-5-10x2-5-mesh-7slot-v2。

文本为FP32参数/AdamW状态+BF16 autocast前向，FP32 loss/router softmax，无GradScaler、TF32关闭，
CE/全局token归一化/backward在autocast外；必须CUDA BF16，CPU只允许Gate A诊断。
沿四槽8×micro8×GA16=GBS1024、context1024、完整一轮9244步/463warmup、LR8e-4→8e-5、原AdamW/clip1。
原Parquet/shard/行序和全局有效token归一化保持，每500步及最终保存、保留三份；完整各rank游标/RNG恢复。
正式入口直接提交，提供独立可选10+2诊断，不作为正式前置门槛。

音频入口必须显式--text-model-dir指向本次最终checkpoint-009244。登录节点CPU预检最终9244步、
本v2架构/训练合同、完整一轮BF16 precision policy、完整manifest/marker/文件；计算节点再查并绑定模型/tokenizer/config SHA及provenance。
strict/offline FP32加载LM和已训练routers，仅作新音频初始化，不恢复文本optimizer/scheduler/RNG/游标。
CED-small冻结/eval，官方freq_merge_126 mapper随机初始化训练；全LM/router训练。
原hybrid1477492、fixed20、audio126+SEP1+prompt256+answer300、answer-only CE、PAD/EOS、attention_mask=None及use_cache=False保持。
音频仍FP32前向、无autocast、原GradScaler/AdamW/LambdaLR/GradNorm/TF32关闭；文本BF16不改变音频配方。
8×micro8×GA4=GBS256，3epochs/17313步/866warmup，LM/router maxLR3e-4及mapper6e-4；
loss保持rank-local microbatch有效token均值→GA均值→DDP均值。七槽memory覆盖完整683个多模态位置。
沿母本initial_steps=0共享路径立即训练、后台单producer默认4workers复制raw bytes，全部文件/字节检查完成后，
八rank在optimizer边界、读取四个microbatch前all_reduce(MIN)一致切换本地；producer失败/死亡/心跳异常中止，先reap再清理本token tmpfs。
每次resume重新staging并从shared开始；音频完整恢复只接受本v2同代码/资产/数据/配方，使用原output root和原文本绝对路径。

本地提交推送GitHub后，远程登录节点执行转换：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/scripts/convert_stepwise_5_10x2_5_mesh_7slot_v2.sh
```

转换成功后提交文本正式训练，并保存TEXT_RUN：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
TEXT_RUN="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x2_5_mesh_7slot_v2/formal_1epoch_bf16_$(date +%Y%m%d_%H%M%S%N)"
RSMOL_5_10X2_5_MESH_7SLOT_V2_OUTPUT_DIR="$TEXT_RUN" \
bash run_stage4_5_10x2_5_mesh_7slot_v2_formal_3090.sh
printf 'Audio text initialization: %s/checkpoint-009244\n' "$TEXT_RUN"
```

确认文本实际完成后，使用同一TEXT_RUN提交音频（新shell需手动恢复实际路径）：

```bash
bash run_mizar_s1_gbs256_recursive_mesh_7slot_v2_ced_small_3090.sh \
  --text-model-dir "$TEXT_RUN/checkpoint-009244" \
  --stage-workers 4
```

两阶段均pdgpu-3090/64CPU/256G/8GPU/1node、原容器；文本rsmol，音频mellow_c8204d8。
音频默认outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_7slot_v2_3090/formal_<timestamp>/，
最终formal/checkpoints/model--step-17313.ckpt和model--epo-3.ckpt；恢复命令见README。

python -B tests/validate_mesh_7slot_v2.py：116项实际本地检查通过，52项真实tensor检查缺依赖跳过（新路线26、四槽回归26）。
覆盖实际文本checkpoint writer→音频CPU preflight/runtime、错槽/历史七槽/短训练/精度/不完整产物拒绝、
完整model/converter/text trainer与音频更新循环受限AST对照、206原文件SHA保护、22复制文件一致、
真实Bash假提交/资源/参数转发/共享启动/失败清理/集体切换、四槽与历史七槽回归；Python/Bash/LF及文档命令语法检查通过。
报告audit_reports/mesh_7slot_v2_validation.json；--require-tensors禁止所有tensor skip（含CUDA）。
首次Windows沙箱临时目录权限失败后，沙箱外同流程复验通过。未执行commit/push、远程生产资产读取/转换、GPU训练或八卡恢复，不登记远程PASS。

## 2026-11-07：四槽 MeSH + CED-small，GBS256独立音频正式训练

按已确认计划从六槽音频母本完整复制隔离，见[四槽音频正式训练与恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_4slot_ced_small/README.md)。
默认文本初始化固定为用户指定的
`stage4_5_10x2_5_mesh_4slot/formal_1epoch_bf16_20261106_103531451890103/checkpoint-009244`，
显式使用既有 `recursive_model_5_10x2_5_mesh_4slot.py`，offline/FP32严格加载完整LM和已训练routers。
无需重新转换，禁止截取六槽权重或重新初始化已训练routers；检查真实20层和六个独立router及weight[4,576]/bias[4]。
文本阶段BF16 autocast的参数和保存权重仍为FP32；本音频训练按母本使用FP32前向、无autocast、
原GradScaler/AdamW/LambdaLR/GradNorm、TF32关闭。仅继承文本模型/tokenizer，不继承文本优化器/调度/RNG/游标。

hidden576、20物理层/30次执行、`5+10×2+5` 保持，四槽瞬时memory覆盖完整多模态序列，
训练为[B,4,683,576]，首槽原始input embeddings、其余三槽零；三组write/read、六routers、
12份参数共13,848；prefix output-query/value、loop input-query/output-value与读写公式保持。
CED-small冻结/eval，官方freq_merge_126 mapper随机初始化并训练，完整LM/router继续训练；构建顺序沿母本。
原hybrid1,477,492行、fixed20、audio126/SEP1/prompt256/answer300、原answer-only CE/PAD/EOS/attention保持。
loss仍为rank-local microbatch有效token均值→四次GA均值→DDP均值，不引入文本预训练的全局token归一化。
8×8×4=GBS256、3epochs/17313updates/866warmup、LM/router maxLR3e-4及mapper6e-4、原保存点与数据顺序保持。

当前共享路径启动流程原样保留：登录节点CPU索引准备，计算节点initial_steps=0，无音频prefill等待；
共享原始音频立即用于训练，单producer/默认4workers后台复制raw bytes；完整文件/字节校验后，
八rank在optimizer边界、读取四个microbatch前all_reduce(MIN)，一致切换至节点本地。
producer失败/死亡/心跳异常中止；先停止并reap producer再清理本token拥有tmpfs；每次resume重新staging且从shared开始。
新训练目录、route/output/log/job/index-cache/tmpfs与恢复身份独立；原五/六槽、四槽文本和评测代码保持。

本地代码提交并推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_4slot_ced_small_3090.sh --stage-workers 4
```

沿用mellow_c8204d8、原容器及pdgpu-3090/64CPU/256G/8GPU/1node，直接提交一个formal，无自动smoke/tensor前置任务。
默认输出`outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_4slot_3090/formal_<timestamp>/`，
最终为其下`formal/checkpoints/model--step-17313.ckpt`与`model--epo-3.ckpt`。
完整resume只接受本四槽音频路线同代码/资产/数据/配方的完整正式checkpoint，按README传原run root和--resume-checkpoint；
指定文本checkpoint及旧五/六槽音频checkpoint均不能当音频full resume。

`python -B tests/validate_mizar_s1_mesh_4slot_ced_small.py`：64项实际本地检查通过，
47项真实tensor检查缺依赖跳过（四槽音频5、继承runtime16、六槽音频21、四槽文本5）。
覆盖真实Bash假提交、严格加载/错槽与dtype拒绝、共享启动/失败清理/集体切换、全部17314个LR位置与保存恢复合同；
94个当前Git原文件SHA保护、22个复制文件一致性及完整trainer/loader/contract受限AST对照通过。
快照以本轮开始时当前源码为准，包括先前已更新的两个评测入口；母本历史快照不修改。
六槽route/shared-start/tensor参与回归，旧behavior的历史评测SHA条款由新94文件快照覆盖。
报告`audit_reports/mizar_s1_mesh_4slot_ced_small_validation.json`；--require-tensors可禁止skip。
Windows沙箱临时目录访问失败后，沙箱外同一流程复验通过。未执行git commit/push、远程生产资产读取、
真实GPU训练或八卡恢复，不登记远程PASS。现有MMAU/MMAR evaluator仍需单独适配四槽音频合同。

## 2026-11-06：非 MeSH rank16、textmesh rank16与四套模态rank8的MMAU/MMAR评测

按用户授权扩展原评测入口，见[评测实现与六条提交命令](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)。
继续本地改核心代码、GitHub同步、远程Linux保存权重/数据与执行评测。
新增三个variant及默认formal run：

| variant | 默认formal run |
|---|---|
| recursive_5_10_5_layer8_4_inject_audio_reinject_loop_lora_r16 | 20261105_173212933623545 |
| recursive_textmesh_layer8_4_inject_audio_reinject_loop_lora_r16 | 20261105_154241055340068 |
| recursive_textmesh_layer8_4_inject_audio_reinject_loop_modality_lora_r8 | 20261105_173710754949913 |

均精确选择各run的formal/checkpoints/model--step-17313.ckpt和formal/runtime.json，中间checkpoint不参与选择。
第二个相对outputs路径按训练启动器补全到/hpc_stor03/sjtu_home/jinwei.zhang/下。
真实训练模型直接导入，完整state_dict strict加载，route/runtime/资产/训练及模型源码SHA/step/geometry严格校验保持。
三条均保留30次执行、共享input投影一次、边界5的input→CED8及边界15的input→CED4，CED gate读取post-input hidden。
两套rank16/alpha32为280份A/B；四套模态rank8/alpha16为560份A/B；LoRA均3,256,320、串行分支共6,034,179参数。
textmesh仅位置126起的SEP/文本/padding/生成答案进入五槽memory，音频绕过memory/router；
每完整forward重建[B,5,L-126,576]，六routers保持prelude-output及loop-input query、loop-output write。
四套模态LoRA按固定音频126/文本L-126选择；每forward验证140投影/280低秩分支、四套各70次及索引复位。

原fixed20、prompt256/prefix383、首答案logit382、FP32/单GPU/batch1/seed1234/TF32关闭、
无cache/attention_mask=None/argmax/300tokens/首EOS停止、原始输出和官方scorer/各1000条保持。
沿用mellow_c8204d8和pdgpu-5090/8CPU/32G/1GPU/1node，无自动前置测试作业。
输出为各run的eval/mmau_test_mini_step17313/与eval/mmar_step17313/。

python -B tests/validate_mizar_s1_ced_multilayer_eval.py：282项实际检查通过，32项真实tensor检查缺Torch/Transformers跳过，
含当前适配23项、旧回归9项；覆盖17路线/34种千条模拟流程与假提交、训练源码NumPy行为、原协议AST及旧分支回归。
两条textmesh历史训练快照含本次获授权修改的四个评测文件，统一验证明确替代该历史快照条款，
其余185/117文件字节保护和完整训练AST/配方对照通过；不改训练快照或生产源码SHA检查。
报告audit_reports/mizar_s1_ced_multilayer_eval_validation.json；--require-tensors可禁止skip。
本地Windows沙箱临时目录受限后，沙箱外同流程验证通过。
未执行git commit/push、远程checkpoint/runtime读取、真实GPU评测或作业提交，不登记远程PASS。

## 2026-11-06：官方 Mizar final 5+20×2+5，S1 GBS128独立训练实现

按用户授权实施，见[正式训练与恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_official_final_s1_gbs128_5_20x2_5/README.md)。
继续本地改代码、GitHub中转、远程Linux保存权重/数据与运行训练。原转换包与参考训练路线保持原样。

从完整 `models/Mizar159M-5-20x2-5-serial84-looplora-r8` 初始化，严格加载全部1038份state，
完整保留官方final的LM/mapper/CED和转换时保存的新参数，不重新初始化覆盖LoRA/MLP/gates。
GPU-safe加载入口与CPU转换入口分开，不调用会清空CUDA_VISIBLE_DEVICES的转换dependencies/reload_verified。
30物理层、50次执行、逻辑5/25串行input→CED8/4、两套独立rank8/alpha16 LoRA、CED冻结/eval保持。

循环基础权重（包括norm）及全部新增参数maxLR6e-4；原mapper、prelude/coda、embedding/最终norm/lm_head为3e-4。
原S1 hybrid1,477,492条、3epochs，8×microbatch4×GA4=GBS128，11542updates/epoch、34626总步、1731warmup。
FP32、无autocast/TF32、参考GradScaler/AdamW/LambdaLR/GradNorm保留；683token及原answer-only CE保持：
rank-local microbatch有效token均值→四次GA均值→DDP均值，不改成全局有效token加权。

按用户再次强调的要求：计算节点只等待本次路径metadata/owner就绪，initial_steps=0，
先直接读共享原始音频训练，同时单producer/默认4workers后台复制raw bytes到独立tmpfs。
producer全部完成且文件/字节计数通过后，八rank在optimizer边界、取microbatches之前all_reduce(MIN)，共同切到节点本地。
无音频prefill/watermark等待；producer失败/死亡/心跳异常中止；先停止/reap producer再清理本token拥有的tmpfs。

六个半epoch保存点5771/11542/17313/23084/28855/34626及epoch3 final均存完整状态；
同代码/依赖/资产/数据/配方/本路线和原output root才可full resume，保存八rank RNG与明确游标。
恢复时重建当前节点staging，重新从shared开始，不接受旧分配report；校验参数名/顺序、moments、LR/scheduler/GradNorm。
launcher直接提交formal，无自动smoke/tensor前置作业，沿参考pdgpu-5090/32CPU/256G/8GPU/1node与mellow_c8204d8。
训练目录、输出、日志、job、index-cache、tmpfs与resume身份独立。

本地代码提交并推送GitHub后，在远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_official_final_s1_gbs128_5_20x2_5_5090.sh --stage-workers 4
```

默认输出为`outputs/RSmol/mizar_official_final_s1_gbs128_5_20x2_5_5090/formal_<timestamp>/formal/`。
恢复入口同脚本，传`--resume-checkpoint /原root/formal/checkpoints/model--step-5771.ckpt`，自动推导原output root。
`python -B tests/validate_mizar_official_training.py`检查实际文件/后台线程协议、真实Bash夹具、原50文件SHA保护、
数据/loss/clipping AST、所有调度位置与恢复合同；`--require-tensors`要求真实小尺寸CPU tensor检查且禁止skip。
本机缺Torch/Transformers/audio依赖，真实tensor检查明确跳过；不登记远程完整模型/八卡GPU/收敛/恢复PASS。
报告`audit_reports/mizar_official_training_validation.json`。Windows沙箱临时目录/Bash受限后，在沙箱外复验。
既有转换产物training_intent.implemented=False保留其历史含义，实际trainer合同另存；旧MMAU/MMAR evaluator仍需单独适配。
本轮未执行commit/push、远程数据/权重访问、真实作业提交或训练。

## 2026-11-06：官方 Mizar 5+20×2+5，第6步CloudStor发布兼容与续发布

用户新日志已到第6步，staging为 `Mizar159M-5-20x2-5-serial84-looplora-r8.staging-q492wvyj`，
随后目录发布报 `[Errno 22] Invalid argument`。按控制流，模型完整转换、首次前向及保存重载全部已完成；
正式目录发布尚未通过，不登记整条流程最终PASS。错误符合CloudStor不支持renameat2的RENAME_NOREPLACE标志。

`atomic_publish()`对EINVAL/ENOSYS/EOPNOTSUPP增加兼容：独占mkdir全新空目标，再用普通POSIX rename
原子替换本进程占位。已有目标拒绝；权限等错误不回退；失败只rmdir仍归自己的空占位，保留非空/被替换目录。
新增独立 `publish --staging ...`，只验证已有文件/完成验收记录并发布，不导入Torch、不重跑模型、不复制模型权重。
恢复仅允许conversion.py/audit.py/__main__.py的发布相关身份迁移，模型/合同/所有其他身份需一致；
原manifest/report/failure先备份到旁边publication-backup目录，再记录迁移；失败恢复原元数据。
要求strict、1038 tensor及683-token logits完整重载记录，因此旧第5步失败stage不可复用。

经GitHub同步修复后，远程仓库根目录执行：

```bash
bash code/RSmol/scripts/mizar_official_recursive_5_20x2_5.sh publish --staging /mnt/cloudstorfs/sjtu_home/jinwei.zhang/models/Mizar159M-5-20x2-5-serial84-looplora-r8.staging-q492wvyj
bash code/RSmol/scripts/mizar_official_recursive_5_20x2_5.sh verify
```

本地39项通过、11项真实依赖检查跳过，15个Python/Bash语法与原母本保护检查通过。
新增覆盖Linux不支持标志模拟、空占位/外部内容保护、失败恢复、完成记录/字节/模型身份拒绝、旧stage兼容与无Torch CLI。
Windows对POSIX替换空目录调用有适配模拟，尚未实测CloudStor发布，不冒充远程PASS。
未执行commit/push、远程命令或训练。诊断应cat目录内的failure.json，不能cat staging目录本身。

## 2026-11-06：官方 Mizar 5+20×2+5，第5步配置重载失败修复

用户反馈远程转换进入第5步后报 `recursive config must preserve every original source config field`，
失败staging为 `Mizar159M-5-20x2-5-serial84-looplora-r8.staging-aaic8a79`，最终目录尚未发布。
按现有控制流，反馈日志表示来源校验、官方严格加载及首次单遍对齐/完整50次执行前向已完成；
完整保存重载和发布尚未通过，不能登记整条转换PASS。

原因：`config_from_dict()` 将待保存字典直接传入 Transformers，库的from_dict会原地加入
`attn_implementation` 等运行时字段，导致随后保存的配置与严格预期不一致。
修复为传入deepcopy；保留完整字段校验，并在保存前提前校验，报错列出extra/missing/changed。
新增3项本地回归（含可变配置构造→JSON保存→真实文件审计）及2项可选真实Transformers配置测试。
本地27项通过、11项真实依赖检查因缺Torch/Transformers跳过，Python/Bash及原母本保护检查通过。
报告仍为 `audit_reports/mizar_official_recursive_conversion_validation.json`。

修复经GitHub同步后重跑原CPU `convert --seed 0 --threads 8`；旧staging可保留，不需删原始Mizar。
不手动改旧manifest/配置来绕过实现身份与完整字段检查。远程本次重跑、重载和发布仍待用户执行确认。
未执行commit/push、远程命令或训练。

## 2026-11-06：官方 Mizar final → 5+20×2+5，首阶段审计与转换代码

见[官方完整Mizar递归转换说明](code/RSmol/mizar_official_recursive_5_20x2_5/README.md)。
本次仅交付独立模型定义、来源/产物审计、CPU转换和严格重载接口；trainer与现有评测器接入留待下一阶段。
继续遵循本地仅代码、远程Linux存权重/数据、GitHub同步流程。

来源固定为远程 `models/Mizar159M/checkpoints/final/stage3_q4_seed20260905.ckpt`，
完整继承官方final的LM、mapper、CED，不用assets中的基础LM权重替代final。
保留30个物理层与identity映射，前5层、中20层两轮、后5层，执行顺序 `0..24,5..24,25..29` 共50次。
中段5..24的七种投影加两套独立rank8/alpha16/scale2/dropout0 LoRA，A Kaiming、B零，基础权重也训练。
逻辑5/25仅音频位置0..125依次注入共享input残差，再分别注入CED8/CED4残差；
CED gate读取post-input hidden。输入取原final mapper输出，共享projection每LM forward一次；
CED每批一次，4/8块独立MLP，CED冻结/eval，无memory/router。
LoRA新增3,256,320、音频新增2,777,859，共6,034,179；完整模型165,334,019独立参数、1038份state tensor。

已记录用户确认的未来训练配置：S1 hybrid 1,477,492条、3epochs、8×4×4=GBS128，
11,542updates/epoch、34,626总步、1,731warmup；FP32及683-token布局沿参考。
循环基础权重（含norm）与全部新增参数maxLR6e-4；原mapper、prelude/coda、embedding/最终norm/lm_head为3e-4。
本轮仅提供参数角色审计，不构造训练optimizer或启动训练。

转换强制核对18个官方文件SHA/大小、454份plain state、严格加载后才注册新增模块，逐tensor核对继承值；
分别检查同30层单遍数值对齐、真实50次执行轨迹、完整20秒音频/683-token前向，保存后重构并精确核对全部tensor和logits。
零gate/B不意味着递归50次等于官方30次。产物打包原CED构造资产/tokenizer、完整model-only权重与报告/manifest；
不含optimizer、scheduler、训练RNG或游标。默认拒绝覆盖、源目标嵌套及Git checkout内权重输出；
独占锁、私有staging、Linux no-replace原子发布，失败保留诊断且不发布最终目录。

代码经GitHub同步后，远程checkout根目录执行：

```bash
bash code/RSmol/scripts/mizar_official_recursive_5_20x2_5.sh audit
bash code/RSmol/scripts/mizar_official_recursive_5_20x2_5.sh convert --seed 0 --threads 8
bash code/RSmol/scripts/mizar_official_recursive_5_20x2_5.sh verify --tensors --threads 8
```

wrapper沿用mellow_c8204d8 / Transformers4.54.1，强制离线、CPU、无调度器；默认输出远程
`models/Mizar159M-5-20x2-5-serial84-looplora-r8`，可用`--source/--output`指定独立目录。
显式`reload_verified()`重载，不能用标准AutoModel直接读取递归产物；旧MMAU/MMAR evaluator尚未适配。

`python -B tests/validate_mizar_official_recursive_conversion.py`：24项实际本地文件/合同检查通过，
9项真实CPU tensor检查因本机缺Torch/Transformers跳过；15个Python语法及Bash语法/LF通过。
覆盖官方mapper AST、30层映射/LR边界、真实文件SHA/篡改/缺失、路径安全、拒绝覆盖/原子发布、完整配置与产物身份。
Windows沙箱临时目录和Bash signal pipe受限后，在沙箱外同流程验证通过。
报告`audit_reports/mizar_official_recursive_conversion_validation.json`；`--require-tensors`禁止任何tensor skip。
未执行git commit/push、远程真实权重读取/生产转换、GPU训练，不登记远程PASS。

## 2026-11-06：两循环、四记忆槽 MeSH 文本转换与 BF16 完整一轮训练

从六槽文本路线完整复制隔离，见[四槽文本转换、正式训练及恢复说明](code/RSmol/text_5_10x2_5_mesh_4slot/README.md)。
新增独立 `recursive_model_5_10x2_5_mesh_4slot.py`、转换/训练器及四个提交入口；
类名、架构/训练/精度合同、`RSMOL_5_10X2_5_MESH_4SLOT_*`、模型、输出与日志隔离。
hidden576、20物理层/30次执行、`5+10×2+5` 保持；memory 为 `[B,4,L,576]`，
首槽取原始 input embeddings，其余三槽为零，每 forward 重建。三组 write/read、六个独立
`Linear(576,4)`、12份权重/偏置共13,848参数；初始化仍为 `sqrt(2/(slots×hidden))`。
保留 prefix output-query/value、循环 input-query/output-value 及原记忆读写公式。

采用历史五槽 BF16 autocast 方式：FP32 参数/AdamW 状态，模型前向 BF16 autocast，
FP32 CE/router softmax、无 GradScaler、TF32关闭；CE/归一化与 backward 在 autocast 外。
启动检查 CUDA BF16 支持；正式/短验证训练不允许 CPU 或静默精度回退，Gate A 可显式CPU诊断。
FP32 embedding/residual/memory 语义保留；checkpoint 的 `config.torch_dtype=float32` 是权重精度，
完整 precision policy 另存于 metadata/training state/report。旧五槽和六槽当前仍为FP32，未修改。

默认从远程干净的 `models/SmolLM2-5-10-5` 转换，亦支持原30层 `models/SmolLM2`；
保持原30→20层映射，20层源不二次抽层。只新初始化四槽 routers，逐tensor核对继承权重和tied embedding，
保留 tokenizer；默认拒绝训练态/已有MeSH源、Git checkout产物及已有模型目录覆盖。
转换wrapper激活 `rsmol`、离线且清空 `CUDA_VISIBLE_DEVICES`，仅CPU运行。

正式训练保留原Parquet/分片/行序、全局有效token CE归一化、AdamW和梯度裁剪、
8×8×16=GBS1024、context1024、9244updates/1epoch、463warmup、LR8e-4→8e-5、save500/retain3。
按已确认计划使用 `pdgpu-3090 / 64 CPU / 256G / 8 GPU / 1 node`，原容器与rsmol。
直接提交formal，无自动smoke/tensor前置任务。只接受同四槽BF16合同的完整formal checkpoint恢复；
校验precision policy、每rank游标/RNG、manifest、batch与调度。fresh只接受干净四槽转换来源。

本地代码提交并推送GitHub后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/scripts/convert_stepwise_5_10x2_5_mesh_4slot.sh
cd code/RSmol
bash run_stage4_5_10x2_5_mesh_4slot_formal_3090.sh
```

转换产物为 `models/SmolLM2-5-10x2-5-mesh-4slot`；正式输出为
`outputs/RSmol/stage4_5_10x2_5_mesh_4slot/formal_1epoch_bf16_<timestamp>/checkpoint-009244`。
这些路径均以 `/hpc_stor03/sjtu_home/jinwei.zhang/` 为根。

`python -B tests/validate_text_mesh_4slot_bf16.py`：50项实际本地检查通过（四槽27、原六槽23），
8项真实tensor检查因本地缺Torch/Transformers/safetensors跳过（四槽5、六槽3）。
覆盖真实Bash模拟转换/提交、CPU-only转换、64CPU、精度/旧路线隔离及正式恢复拒绝、
Parquet游标、全9244步LR、原骨干/数据核心AST对照；8个Python与6个四槽Bash语法/LF检查通过，
14个母本原文件SHA保持。报告为 `audit_reports/text_mesh_4slot_bf16_validation.json`。
Windows沙箱临时目录访问失败后，在沙箱外同一流程复验通过；可加 `--require-tensors` 禁止任何skip。
未执行git commit/push、远程生产权重读取/转换、真实BF16 GPU训练或八卡恢复，不登记远程PASS。
四槽音频训练及现有MMAU/MMAR evaluator适配不包含在本轮。

## 2026-11-05：仅文本 MeSH + 音频串行8→4，四套模态/循环 LoRA rank8

从 `run_mizar_s1_gbs256_recursive_textmesh_ced_small_layer8_4_inject_audio_reinject_loop_lora_r16_5090.sh`
对应实现完整复制隔离，见[正式训练实现、提交及恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_textmesh_ced_small_layer8_4_inject_audio_reinject_loop_modality_lora_r8/README.md)。
只将每轮完整序列的一套rank16/alpha32改为独立audio/text两套rank8/alpha16；两轮共四套。
物理层5..14的q/k/v/o、gate/up/down按位置0..125选audio，126起（含SEP）选text，按轮次索引0/1；
无需可学习的LoRA模态router，基础W共享并继续全量训练，self-attention仍覆盖完整多模态序列。
四套各814,080参数，共3,256,320参数/560份独立A/B张量，与母本两套rank16总参数量相同。

原文本五槽MeSH、六routers、三次write/read、prefix output-query/value及loop input-query/output-value全部保留；
音频不进memory/router，prelude输出后input→CED8，loop1输出后input→CED4，loop2输出直接进suffix。
共享input projection每forward一次，CED gate仍读取post-input hidden；20物理层/30次执行、683-token布局、
FP32、8×8×4=GBS256、3epochs/17313updates/866warmup、原数据/AdamW/LambdaLR/GradNorm/staging/保存恢复保持。
四套LoRA均使用maxLR6e-4、scale2/dropout0、A Kaiming/B零，纳入独立优化器角色、梯度及完整保存恢复。
保留原初始化资产：MeSH文本checkpoint-009244与CED-small；不从母本rank16音频checkpoint恢复。

本地代码提交并推送至GitHub后，在远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_textmesh_ced_small_layer8_4_inject_audio_reinject_loop_modality_lora_r8_5090.sh --stage-workers 4
```

沿用mellow_c8204d8、pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，直接提交一个formal，无自动smoke/tensor前置任务。
新训练目录、launcher、route、output、job、日志、index-cache、tmpfs和resume身份独立；原版训练与评测保持。
母本textmesh rank16等旧checkpoint不能full resume到本路线；现有MMAU/MMAR evaluator需要单独适配四套LoRA。

`python -B tests/validate_mizar_s1_textmesh_modality_lora_r8.py`：92项实际本地检查通过，
24项真实CPU tensor检查因缺依赖跳过（新版9项）。覆盖真实Bash模拟提交、位置125/126边界、四分支有限差分、
梯度/调用审计及原母本回归；Python/Bash语法、121原文件SHA保护、19复制文件除名称外一致、完整骨干/train AST对照通过。
报告为`audit_reports/mizar_s1_textmesh_modality_lora_r8_validation.json`；手动加`--require-tensors`可禁止skip。
本轮未执行git commit/push、远程权重读取、真实GPU训练或八卡恢复，不登记远程PASS。

## 2026-11-05：六槽 MeSH + CED-small / 官方 mapper，GBS256 独立正式训练

从原五槽 `mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small` 完整复制隔离，
见[六槽音频训练实现、GitHub同步与提交/恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_6slot_ced_small/README.md)。
文本初始化固定为用户指定的
`stage4_5_10x2_5_mesh_6slot/formal_1epoch_fp32_20261031_124955519529617/checkpoint-009244`，
显式使用既有 `recursive_model_5_10x2_5_mesh_6slot.py`，FP32严格加载完整LM与已训练routers。
hidden576、20物理层/30次执行、两次中段循环、六个瞬时memory槽、三组write/read及六个独立routers；
memory覆盖完整多模态序列，训练为`[B,6,683,576]`，首槽为原始input embeddings，其余五槽为零。
保持prelude output-query/value、循环input-query/output-value及三次write/read。
只加载文本模型/tokenizer作为新音频训练初始化，不恢复文本optimizer、scheduler、RNG或数据游标。

CED冻结/eval、官方freq_merge_126 mapper随机初始化并训练，完整LM/router可训练；
hybrid 1,477,492行、fixed20、683-token布局、原answer-only CE/PAD/EOS/attention、
FP32/GradScaler、8×8×4=GBS256、3epochs/17313updates/866warmup、
原AdamW/LambdaLR/GradNorm、数据顺序、保存与后台staging全部保留。
按用户要求资源改为`pdgpu-3090 / 64 CPU / 256G / 8 GPU / 1 node`，沿用mellow_c8204d8及原容器。
新目录、入口、route、output、job、日志、index-cache、tmpfs与resume身份隔离；
原五槽训练、六槽文本实现及现有评测器保持原样。

本地改动提交/推送至GitHub后，在远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_6slot_ced_small_3090.sh --stage-workers 4
```

直接提交一个formal，无自动smoke/tensor前置任务。默认输出为
`outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_6slot_3090/formal_<timestamp>/`，
最终产物为其下`formal/checkpoints/model--step-17313.ckpt`及`model--epo-3.ckpt`。
完整resume只接受本六槽音频路线相同源码/资产/数据/配方的正式checkpoint和原run输出root；
上述文本checkpoint及旧五槽音频checkpoint均不能当完整resume。

`python -B tests/validate_mizar_s1_mesh_6slot_ced_small.py`：56项实际检查通过，
24项真实CPU tensor检查因缺依赖跳过（新音频路线5项、继承runtime16项、六槽文本3项）。
Python/Bash语法、真实Bash假提交/拒绝、43个原文件SHA保护、23个复制文件一致性、
完整train/contract受限AST对照、全17314个LR位置、严格加载/实际router形状拒绝、
staging与原五槽回归通过。首次沙箱运行遇Windows临时目录权限问题，沙箱外同命令复验通过。
报告为`audit_reports/mizar_s1_mesh_6slot_ced_small_validation.json`，手动加`--require-tensors`可禁止skip。
未执行git commit/push、远程checkpoint读取、真实GPU训练或八卡恢复，不登记远程PASS。
现有五槽MMAU/MMAR evaluator尚未适配六槽合同，需要另行扩展。

## 2026-11-05：仅文本 MeSH 五槽 + 音频串行8→4 + 双循环 LoRA rank16

从原 MeSH `layer4_8_inject_loop_lora_r8` 母本完整复制隔离，
见[实现、恢复说明与正式提交命令](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_textmesh_ced_small_layer8_4_inject_audio_reinject_loop_lora_r16/README.md)。
同一20物理层/30次执行的模型中，仅位置126起的SEP及文本参与五槽memory和六个routers；
memory实际为`[B,5,L-126,576]`，slot0取原始文本侧embeddings，其余为零，每次forward重建。
保留三次write/read；prelude query/value均为prefix文本输出，后两组query为循环输入、write value为循环输出。
音频不分配memory、不调用routers、不直接参与记忆读写；prelude audio输出先input残差再CED8，
第一轮audio输出先input残差再CED4，第二轮audio输出直接进入末五层。
共享input projection/gate、每次LM forward一次投影，CED4/8 MLP/gate独立，CED gate读取post-input hidden。
两轮中间十层七种投影使用独立LoRA，rank16/alpha32/scale2/dropout0，共3,256,320参数；
基础W共享且全量训练，六个文本routers继续训练；串行音频2,777,859与LoRA共新增6,034,179参数。

数据、FP32、8×8×4=GBS256、3epochs/17313updates/866warmup及原优化器/调度/GradNorm、保存和staging保持。
严格加载原MeSH文本checkpoint-009244及routers后注册新增模块，隔离CPU RNG；默认从文本初始化开始音频训练。
12类优化器角色、三门控及双LoRA梯度解锁、实际memory/router形状、注入/轮次轨迹纳入审计。
新目录、启动器、route、output、job、日志、index-cache、tmpfs与恢复合同全部隔离，旧音频checkpoint不能full resume。

本地代码经GitHub提交/推送后，在远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_textmesh_ced_small_layer8_4_inject_audio_reinject_loop_lora_r16_5090.sh --stage-workers 4
```

沿用mellow_c8204d8、pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，直接提交formal，无自动smoke/tensor前置任务。
`python -B tests/validate_mizar_s1_textmesh_ced_loop_lora_r16.py`：85项实际检查通过，22项真实CPU tensor检查因缺依赖跳过（新路线8项）。
Python/Bash语法、真实Bash假提交/拒绝、189原文件SHA保护、18复制源码受限差异、完整train AST及母本/rank16回归通过。
NumPy执行真实源码验证文本memory/query/write、音频串行门控及最终直通、LoRA轮次和梯度审计失败用例；不冒充PyTorch autograd。
报告为`audit_reports/mizar_s1_textmesh_ced_loop_lora_r16_validation.json`；可手动加`--require-tensors`禁止skip。
未执行git commit/push、远程权重读取、真实GPU训练或八卡恢复，不登记远程PASS。
现有MMAU/MMAR evaluator尚未适配该hybrid/rank16合同，需要单独适配。

## 2026-11-05：非 MeSH 串行8→4双循环 LoRA 扩展为 rank16 / alpha32

从原8→4的rank8/alpha16正式训练路线完整复制隔离，
见[实现、恢复说明与正式提交命令](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_lora_r16/README.md)。
仅物理层5..14的q/k/v/o和gate/up/down增加两套独立LoRA，两轮基础W共享且全量训练。
rank16、alpha32、scale2、dropout0、LoRA max_lr6e-4；两套LoRA共3,256,320参数，
加原串行音频分支2,777,859后，相对普通CED循环母本新增合计6,034,179。
保留两轮input→CED8 / input→CED4、post-input gate、全部初始化与训练流程。
数据、FP32、8×8×4=GBS256、3epochs/17313updates/866warmup、原优化器/调度/GradNorm及保存/staging保持。
新目录、启动器、route、output、job、日志、index-cache、tmpfs与恢复合同均隔离。
原rank8两顺序、MeSH路线、共享模型和现有评测实现保持原样。

本地代码经GitHub提交/推送后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_lora_r16_5090.sh --stage-workers 4
```

沿用mellow_c8204d8、pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，直接提交formal。
从原文本checkpoint-step-009244初始化，rank8音频checkpoint不能直接full resume。
`python -B tests/validate_mizar_s1_ced_loop_lora_r16.py`：108项实际检查通过，
33项真实CPU tensor检查因缺依赖跳过（新版7项）。Python/Bash语法、179原文件SHA保护、
26复制源码文件受限差异校验及完整train/optim/骨干/loader AST对照通过。
报告为 `audit_reports/mizar_s1_ced_loop_lora_r16_validation.json`；手动加 `--require-tensors` 禁止skip。
本次未执行git commit/push、远程资产读取、真实GPU训练或分布式恢复，不登记远程PASS。
现有MMAU/MMAR评测器需要另行适配rank16/alpha32合同。

## 2026-11-05：非 MeSH 串行4→8与 MeSH 4→8 的双 LoRA MMAU/MMAR 评测

两个原 CED 评测入口新增以下路线，见[完整说明与四项提交命令](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)：

| variant | 默认 formal run |
|---|---|
| recursive_5_10_5_layer4_8_inject_audio_reinject_loop_lora_r8 | 20261104_131843931946322 |
| recursive_mesh_layer4_8_inject_loop_lora_r8 | 20261104_161727489909082 |

均精确读取各自 `formal/checkpoints/model--step-17313.ckpt` 和同 run 的 `formal/runtime.json`；
中间 checkpoint 不参与默认选择，训练 geometry 仍为8×8×4，评测为单GPU/batch1。
直接导入各自实际训练模型并 strict 加载全部已训练参数，训练目录/共享模型及源码 SHA 校验保持。
非 MeSH 保留每次 forward 一次 input projection、边界5的 input→CED4、边界15的 input→CED8，
CED gate 读取 post-input hidden。MeSH 保留五槽瞬时 memory、六个独立 routers 与三次 write/read，
首组 query/value 为 prefix output，后两组 query 为循环输入、write value 为循环输出，
仅前两次 read 后注入 A4/A8，无额外 input 残差分支。
两路线每次完整 forward 均检查30次层调用及中间十层七种投影的双 LoRA：两轮各70次调用、
280份独立 A/B、rank8/scale2/dropout0与索引复位；禁止cache、gradient checkpointing及adapter merge。
音频只直接注入前126位置，LoRA作用于完整序列。新增参数总计分别为4,406,019、4,073,090。

fixed20、256-token prompt/383 prefix、单GPU/batch1/FP32/seed1234/TF32关闭、无cache、
argmax/300tokens/首EOS停止、完整原始输出、官方 scorer及两个benchmark各1000条的原协议保持。
沿用 mellow_c8204d8 与 pdgpu-5090 / 8CPU / 32G / 1GPU / 1node，无自动前置任务。
每个训练 run 各自产出 `eval/mmau_test_mini_step17313/` 与 `eval/mmar_step17313/`。

`python -B tests/validate_mizar_s1_ced_multilayer_eval.py` 本地223项检查通过，
28项真实 tensor 检查因缺 Torch/Transformers 跳过（当前适配19项、旧回归9项），Python/Bash语法通过。
覆盖十四路线/28种完整千条模拟流程与假提交、非MeSH两种串行顺序及MeSH双LoRA的实际训练源码NumPy行为、
strict加载接口、错轮/漏调用/重复调用/索引残留/错误router-gate顺序拒绝及旧路线回归。
真实 tensor 用例另覆盖两条新路线的adapter/direct logits/token、首答案对齐、完整权重恢复、
非零LoRA禁用/交换对照、post-input/post-read gate数值、MeSH memory/query/write来源及跨样本隔离。
报告为 `audit_reports/mizar_s1_ced_multilayer_eval_validation.json`；可手动加 `--require-tensors` 禁止skip。
本轮未执行git commit/push、远程checkpoint/runtime读取或真实GPU评测，不登记远程PASS。

## 2026-11-04：非 MeSH 串行8→4 + 双循环 LoRA 的 MMAU/MMAR 评测

两个原 CED 评测入口新增 `recursive_5_10_5_layer8_4_inject_audio_reinject_loop_lora_r8`，
见[实现与两项提交命令](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)。
默认绑定 `mizar_s1_ced_small_gbs256_recursive_5_10_5_layer8_4_inject_audio_reinject_loop_lora_r8_5090/formal_20261103_165410438279511`，
精确读取同 run 的 `formal/checkpoints/model--step-17313.ckpt` 和 `formal/runtime.json`。
直接导入非 MeSH 真实训练模型，strict 加载全部 mapper、A4/A8 MLP、input projection/gates、
共享 LM 基础权重与两轮 LoRA；训练源码/共享模型与原 SHA 身份校验保持。
每次 forward 保留 input→CED8 / input→CED4、一次 input 投影及30次物理层调用；
中间十层七种投影使用两轮各70次 LoRA，检查280份独立 A/B、rank8/scale2、调用复位及禁止 gradient checkpointing。
音频分支2,777,859与LoRA1,628,160合计4,406,019新增参数，基础W不重复计数。

fixed20、256-token prompt/383 prefix、单GPU/batch1/FP32、无cache、argmax/300tokens/首EOS停止、
原始输出与官方 scorer，以及两个 benchmark 各完整1000条的原协议保持。
沿用 mellow_c8204d8 与 pdgpu-5090 / 8CPU / 32G / 1GPU / 1node，无自动前置作业。
结果在该训练 run 的 `eval/mmau_test_mini_step17313/` 与 `eval/mmar_step17313/`。

`python -B tests/validate_mizar_s1_ced_multilayer_eval.py` 本地192项检查通过，
26项真实 tensor 检查因缺 Torch/Transformers 跳过（当前适配17项、旧回归9项），Python/Bash语法通过。
覆盖十二路线/24种千条模拟流程与假提交、LoRA真实源码NumPy数值行为、错轮/漏调用/重复调用/残留索引拒绝、原评测回归；
真实 tensor 用例覆盖已训练共享W/两套A/B strict restore、非零LoRA数值、首答案对齐和跨样本/异常隔离。
报告为 `audit_reports/mizar_s1_ced_multilayer_eval_validation.json`，可手动加 `--require-tensors` 禁止skip。
本轮未执行git commit/push、远程权重/runtime读取或真实GPU评测，不登记远程PASS。
非 MeSH 4→8双LoRA及MeSH 4→8双LoRA已于2026-11-05完成原MMAU/MMAR评测适配。

## 2026-11-03：MeSH CED4→8 注入 + 中间十层两套独立 LoRA

从 MeSH `layer4_8_inject` 母本完整复制隔离一个正式训练版本，
见[实现、恢复说明与提交命令](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer4_8_inject_loop_lora_r8/README.md)。
仅物理层5..14的q/k/v/o与gate/up/down投影加两套独立LoRA，按两轮分别选择；
基础W共享且继续全量训练，前五层、后五层和六个routers不加LoRA。
rank8、alpha16、scale2、dropout0、LoRA max_lr6e-4，两套新增1,628,160参数。
原五槽/六router、三次memory write/read及read后CED4→8注入保持；
router query仍为各轮输入，写入值为各轮中段output。

严格加载原MeSH文本checkpoint及全部routers后再注册gate与LoRA，
新增初始化隔离CPU RNG，B零初始化；两套LoRA纳入优化器、梯度审计、GradNorm和完整保存/恢复。
新目录、启动器、route、output、job、日志、index cache和tmpfs隔离。
母本、共享模型及上一轮两个非MeSH LoRA版本保持不变。
原数据、FP32、8×8×4=GBS256、3epochs/17313updates/866warmup及训练配方保持。

本地代码经GitHub提交/推送后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer4_8_inject_loop_lora_r8_5090.sh --stage-workers 4
```

沿用mellow_c8204d8及pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，直接提交formal。
统一验证 `python -B tests/validate_mizar_s1_mesh_ced_loop_lora.py`：100项实际检查通过，
23项真实CPU tensor检查因缺依赖跳过（新版本7项）。Python/Bash语法、102原文件SHA保护、
完整MeSH骨干/train函数AST对照和母本回归通过。
报告为 `audit_reports/mizar_s1_mesh_ced_loop_lora_validation.json`；可手动加 `--require-tensors` 禁止skip。
本次未执行git commit/push、远程资产加载、真实GPU训练或分布式恢复，不登记远程PASS。
本路线双LoRA已于2026-11-05接入原MMAU/MMAR评测器，见上方最新说明。

## 2026-11-03：非 MeSH 串行音频注入 + 中间十层两套独立 LoRA

从原 `layer8_4_inject_audio_reinject` 完整复制两条正式训练路线，
见[双 LoRA 实现、隔离说明与提交命令](code/RSmol/scripts/README_mizar_s1_ced_loop_lora.md)。
仅物理层5..14的q/k/v/o与gate/up/down投影加两套独立LoRA；
两轮共享基础W且继续全量训练，前五层/后五层不加LoRA。
rank8、alpha16、scale2、dropout0、LoRA maxLR6e-4；两套新增1,628,160参数。
两版分别保持 input→CED8 / input→CED4，以及 input→CED4 / input→CED8，
中间gate读取post-input hidden，input投影/gate共享，A4/A8 MLP/gate独立。

严格加载原文本checkpoint后再注册LoRA；CPU RNG隔离，B零初始化，
新增四类LoRA A/B参数角色，纳入优化器、首步/更新后梯度审计、GradNorm、保存及完整恢复。
两个目录/启动器/route/output/log/job/index-cache/tmpfs/resume身份完全隔离。
母本及共享模型未修改；原数据、FP32、GBS256（8×8×4）、3epochs/17313updates/866warmup、
原loss、AdamW/LambdaLR/GradScaler/GradNorm、保存与后台staging配置保持。

本地代码经GitHub提交/推送同步后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
# 8→4 + 两套 LoRA
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
# 4→8 + 两套 LoRA
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer4_8_inject_audio_reinject_loop_lora_r8_5090.sh --stage-workers 4
```

两命令各提交一个formal作业；沿用mellow_c8204d8及pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，
无自动smoke/tensor前置任务。只能从对应新版本、同源码/资产/数据/配方的完整checkpoint恢复。
非 MeSH 8→4双LoRA已于2026-11-04适配原MMAU/MMAR评测；4→8双LoRA于2026-11-05完成适配。

统一验证 `python -B tests/validate_mizar_s1_ced_loop_lora.py`：149项实际检查通过，
51项真实CPU tensor检查因缺依赖跳过（新版本共14项）。Python/Bash语法、
两启动器假提交、非零LoRA数值/轮次对照、有限差分、梯度审计失败用例、
12类优化器分组、跨路线恢复拒绝及母本回归通过。
34个母本原文件SHA保护，完整骨干和train函数经过明确新增节点剥离后的AST对照通过。
报告为 `audit_reports/mizar_s1_ced_loop_lora_validation.json`；可手动加 `--require-tensors` 禁止skip。
本次未执行git commit/push、远程资产加载、八卡训练或真实分布式恢复，未登记远程PASS。

## 2026-11-03：补充 MeSH 8→4 注入的默认评测产物

两个原 CED MMAU/MMAR 入口的 `recursive_mesh_layer8_4_inject` 已绑定
`mizar_s1_ced_small_gbs256_recursive_mesh_layer8_4_inject_5090/formal_20261102_112040402999384`，
精确选择同 run 的 `formal/checkpoints/model--step-17313.ckpt` 和 `formal/runtime.json`。
复用已支持的真实训练模型与 adapter，保持 read 后先 A8 再 A4 注入、五槽/六router，
原推理和评分协议保持。完整命令见[评测说明](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)。
本次复验15项评测合同/上下文检查及9项Bash假提交检查全部通过；未读取远程权重或提交真实作业。

## 2026-11-03：扩展 MMAU/MMAR，支持 prompt_mix、串行8→4与四循环 MeSH

原两个 CED 评测提交入口已扩展为十一条路线，见
[完整实现说明、默认产物和八项提交命令](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)。
本次四份产物均精确绑定同 run 的 formal/checkpoints 和 formal/runtime.json：

| variant | 默认 formal run 时间戳 | step / 训练 geometry |
|---|---|---|
| recursive_mesh_layer4_8_audio7slot_split3_inject | 20261102_002211827036990 | 17313 / 8,8,4 |
| recursive_mesh_layer4_8_audio7slot_split3_prompt_mix | 20261102_132232677352730 | 17313 / 8,8,4 |
| recursive_5_10_5_layer8_4_inject_audio_reinject | 20261102_112121702891801 | 17313 / 8,8,4 |
| recursive_mesh_5_10x4_5 | 20261103_093224843011222 | 34626 / 8,4,4 |

直接导入各路线真实训练模型并 strict 加载完整音频训练 checkpoint，训练源码/共享模型及 SHA 校验保持。
prompt_mix 使用有效 prompt 输入 embedding 计算一次三路权重，E_mix 作 prefix，
每个完整 LM forward 显式传入相同三份加权 seeds 重建音频七槽/文本五槽；不重复加权。
串行8→4保留每次 forward 一次原 mapper prefix 投影，以及边界5/15的
input→CED8、input→CED4顺序。四循环保留20物理层/50次执行、全序列七槽和10个 routers，禁止两循环 ablation。

fixed20、256-token prompt、383 prefix、FP32/batch1/单GPU、无KV cache、argmax/300 tokens、
首次EOS停止、原始输出及官方 scorer 均保持；两个 benchmark 各完整1000条、零skip。
沿用 mellow_c8204d8 和 pdgpu-5090 / 8CPU / 32G / 1GPU / 1node，无自动前置测试作业。
中间 checkpoint 不参与默认选择；四循环输出目录带 step34626，其余带 step17313。

本地验证入口仍为 `python -B tests/validate_mizar_s1_ced_multilayer_eval.py`，
覆盖十一条路线、22种千条模拟流程/提交组合、实际训练源码 NumPy/stdlib 行为及旧评测回归，
177项实际检查通过，23项真实 tensor 检查因缺 Torch/Transformers 跳过，Python/Bash语法通过。
报告为 audit_reports/mizar_s1_ced_multilayer_eval_validation.json。
缺少 Torch/Transformers 的真实 tensor 检查明确记录 skip；可手动加 --require-tensors 禁止跳过。
本轮未读取远程权重或提交真实作业，服务器上的完整权重加载和八项 full 评测尚待执行。

## 2026-11-02：四循环 MeSH + CED-small / 官方 mapper，GBS128 正式训练

完整复制CED MeSH母本，新增
[四循环CED训练路线、GitHub同步及提交/恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs128_3epochs_recursive_mesh_5_10x4_5_ced_small/README.md)。
文本采用现有x4严格loader及stage4_5_10x4_5_mesh的checkpoint-018488初始化：
hidden576、20物理层、50次逻辑执行、`0..4,(5..14)×4,15..19`、7个瞬时memory槽和10个独立router。
CED冻结/eval，官方freq_merge_126 mapper随机初始化并全量训练，完整LM与router可训练。

除文本架构/初始化源和GBS改为128（8 GPU×microbatch4×GA4）外，
沿用原CED的hybrid 1,477,492行、683-token布局、answer-only CE、FP32/GradScaler、
AdamW、GradNorm、LM/router maxLR3e-4、mapper maxLR6e-4、3epochs和后台staging。
对应11,542updates/epoch、34,626total、1,731warmup（沿用round规则）、每epoch丢弃116行。
route/output/log/job/index-cache/tmpfs和恢复身份独立，原启动器/原路线/共享模型未修改。

本地代码经GitHub提交并同步后，远程登录节点直接提交formal：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs128_recursive_mesh_5_10x4_5_ced_small_5090.sh --stage-workers 4
```

保持mellow_c8204d8及pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，无自动smoke/tensor前置任务。
默认输出根为
`outputs/RSmol/mizar_s1_ced_small_gbs128_recursive_mesh_5_10x4_5_5090/formal_<timestamp>/`，
最终文件在其formal/checkpoints/model--step-34626.ckpt及model--epo-3.ckpt。
完整恢复须使用本新路线相同源码/资产/数据/合同checkpoint和原输出根目录；现有评测器需独立适配。

统一检查入口 `python -B tests/validate_mizar_s1_mesh_x4_ced_small.py`：
本地63项实际测试及Python/Bash语法通过；21项真实CPU tensor检查因缺依赖跳过。
覆盖strict loader、四循环trace、全部LR位置、GBS128 staging与恢复身份、Bash模拟提交和原路线回归。
53个原文件normalized-LF SHA保护、完整训练更新循环和CED配方对照通过；
报告为audit_reports/mizar_s1_mesh_x4_ced_small_validation.json，可手动加--require-tensors禁止skip。
本轮未执行git commit/push、远程真实权重加载、八卡训练或真实分布式恢复，未登记远程PASS。

## 2026-11-02：有效 prompt 条件的 E/A4/A8 输入融合，MeSH 七槽 split3 独立训练

从clean split3完整复制新增
[七槽 prompt_mix 正式路线与提交/恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer4_8_audio7slot_split3_prompt_mix/README.md)。
原256-token prompt的有效input embeddings均值，经过新增Linear576→576/GELU/Linear576→3和softmax，
得到每样本E/A4/A8三个权重。池化只用tokenizer attention_mask去掉padding，
保留有效!及EOS，不使用answer、SEP或contextual hidden，梯度不detach。
prelude音频输入为E_mix=αE·E+α4·A4+α8·A8；
七槽memory为[αE·E,0,0,0,0,α4·A4,α8·A8]，三份加权tensor只计算一次。
六个音频router初始概率仍为[p0/3,p1,p2,p3,p4,p0/3,p0/3]，文本仍五槽。
后续仅原MeSH all-slot write/read，无残差重注入或×3补偿。
新prompt MLP334,083参数，相对普通CED MeSH新增合计2,802,093。

原文本MeSH checkpoint-009244初始化、hybrid数据、683-token布局、FP32、
GBS256（8×8×4）、3epochs/17313updates/866warmup、AdamW/LambdaLR/GradNorm/GradScaler、
数据顺序及后台staging保持；新MLP同音频分支maxLR6e-4，LM/文本router仍3e-4。
route/output/log/job/index-cache/tmpfs/完整恢复身份隔离，旧路线与共享模型未修改。

本地代码经GitHub提交并同步后，远程登录节点直接提交formal：

~~~bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer4_8_audio7slot_split3_prompt_mix_5090.sh --stage-workers 4
~~~

沿用mellow_c8204d8及pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，无自动smoke/tensor前置任务。
默认输出为
outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_layer4_8_audio7slot_split3_prompt_mix_5090/formal_<timestamp>/，
最终文件在其formal/checkpoints/model--step-17313.ckpt与model--epo-3.ckpt。
仅支持本新路线同源码/资产/数据/配方完整checkpoint恢复，现有评测器需独立适配。

检查入口 python -B tests/validate_mizar_s1_mesh_ced_audio7slot_split3_prompt_mix.py：
90项实际测试通过，30项真实CPU tensor检查因缺依赖跳过（本路线17项）。
实际NumPy代码执行、finite difference、训练推理前缀/种子一致、原路线回归、Bash模拟提交及staging检查通过。
1978个原文件normalized-LF SHA保持，整个trainer/MeSH主体/优化器/恢复及原训练合同对照通过。
报告为audit_reports/mizar_s1_mesh_ced_audio7slot_split3_prompt_mix_validation.json；
可手动加--require-tensors禁止tensor skip。
尚未执行远程真实权重加载、八卡训练或完整恢复，未登记远程PASS。

## 2026-11-02：官方 Mizar final 权重沿用现有 CED MMAU/MMAR 协议评测

新增[独立官方 Mizar 评测目录与完整说明](code/RSmol/mizar_official_eval/README.md)。
默认读取已上传的 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Mizar159M`，
使用官方 `checkpoints/final/stage3_q4_seed20260905.ckpt`：Stage3 / Q4 / seed20260905 / update200，
159,299,840 独立参数。checkpoint、15 个 base assets、model_info 和 provenance
共18个文件固定大小/SHA256；不需要训练数据 manifest 或项目训练 runtime.json。

通过现有非递归 CED 模型构造标准30个独立LM层，FP32下严格全量加载官方 plain state_dict；
不替换训练模型、不重初始化已训练 mapper。直接复用原 evaluator 的音频、prompt、
generate/greedy、预测写入和官方评分函数对象，保留中心裁20s、256-token prompt及EOS后缀、
383 prefix、PAD17/EOS0、batch1/FP32/TF32关闭、无KV cache、纯argmax/300tokens、
原始EOS与空格，以及两个benchmark各1000条、零跳过、官方评分分母1000。
只读hooks核验每次forward依次执行0..29，不改变输出。

两个旧提交脚本各只增加 `official_mizar` 分支；默认base和全部旧训练版本评测保持。
本地改动经GitHub提交并同步后，远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
RSMOL_MIZAR_CED_EVAL_VARIANT=official_mizar bash run_mizar_s1_ced_small_mmau_eval_5090.sh
RSMOL_MIZAR_CED_EVAL_VARIANT=official_mizar bash run_mizar_s1_ced_small_mmar_eval_5090.sh
```

使用 `mellow_c8204d8`、`vc submit`、pdgpu-4090 / 8CPU / 32G / 1GPU / 1node，
保留原 `_5090.sh` 入口文件名，`official_mizar` 分支实际提交到 `pdgpu-4090`。
无自动smoke/tensor前置作业。独立输出根为
`outputs/RSmol/mizar_official_stage3_q4_seed20260905_matched_ced_v1/{mmau_test_mini,mmar}`，
同目录重提可恢复JSONL；改动权重/资产/模型源码/评测代码/协议等身份时拒绝混用。
新环境变量使用 `RSMOL_MIZAR_OFFICIAL_*`；路径覆盖及产物字段见目录README。
结果应标记“官方Stage3 final在本项目相同协议下的对照”，不等同于论文9k/五seed原生评测复现。

验证入口 `python -B tests/validate_mizar_official_eval.py`：
本地149项实际检查通过，22项真实CPU tensor检查因缺Torch/Transformers跳过（本扩展3项）。
覆盖strict loader、官方mapper源码AST一致性、两类1000条模拟流程、断点恢复、评分分母、
真实Bash假提交及原各CED评测回归；另只读核验本地已下载18个文件SHA256全部通过。
报告为 `audit_reports/mizar_official_eval_validation.json`；
可手动加 `--model-dir <已下载目录>` 检查资产，或 `--require-tensors` 禁止tensor skip。
本轮未提交远程作业，真实权重tensor加载及GPU完整评测尚未执行，未登记远程PASS。

## 2026-11-02：非 MeSH input embeddings → CED 8→4 串行注入正式训练

已完整复制非 MeSH 8→4 路线，新增
[串行组合路线及完整提交/恢复说明](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject/README.md)。
每次 LM forward 从原 mapper 音频前缀一次计算共享 A_input。
在零基逻辑索引5/15，先用共享 input gate 注入 A_input，再用更新后的 hidden
计算独立 gate8/gate4，分别注入 A8/A4。实际轨迹
`[[5,"input"],[5,"layer8"],[15,"input"],[15,"layer4"]]`。
CED仍每批一次编码提取最终层与完整第4/8层；原mapper和两套MLP保持。
三个gate全零，input投影沿用原随机初始化/零bias；
中间MLP/gate注册顺序仍4、8，新增input模块单独CPU RNG隔离。
相对普通CED循环母本新增合计2,777,859参数。

保留原文本 stage4_5_10_5 checkpoint-step-009244 初始化、20物理层/30次执行、
hybrid数据、683-token布局、原loss、FP32、GBS256（8×8×4）、
3epochs/17313updates/866warmup和原优化器/调度/GradNorm/staging。
LM maxLR3e-4；mapper、input投影、两套MLP与三个gate maxLR6e-4。
新route/output/log/job/index-cache/tmpfs和恢复身份隔离，只接受本组合路线的完整正式checkpoint。

本地代码经GitHub同步后，在远程登录节点直接提交formal：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_audio_reinject_5090.sh --stage-workers 4
```

沿用mellow_c8204d8和pdgpu-5090 / 32CPU / 256G / 8GPU / 1node，无自动smoke或tensor前置任务。
默认输出根为
`outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_layer8_4_inject_audio_reinject_5090/formal_<timestamp>/`，
最终为其下formal/checkpoints/model--epo-3.ckpt及model--step-17313.ckpt。

统一检查入口`python -B tests/validate_mizar_s1_ced_layer84_audio_reinject.py`：
本地109项实际检查通过，37项真实CPU tensor检查因缺依赖跳过（新路线12项）。
Python/Bash语法、非零gate串行数值/有限差分、关闭单分支对照、梯度审计、
模拟提交及原8→4/audio_reinject/4→8/普通CED循环回归通过。
源码对照保护137个原文件，完整模型和train函数只保留明确新增注入及合同/诊断差异；
报告为audit_reports/mizar_s1_ced_layer84_audio_reinject_validation.json。
具备原依赖时可手动加--require-tensors禁止skip。
未执行远程真实权重加载、八卡训练和完整恢复，未登记远程PASS；现有评测器需独立适配。

## 2026-11-02：扩展原 MMAU/MMAR evaluator，支持七槽 split3、split3_inject 和 MeSH 8→4

两个原提交入口 `code/RSmol/run_mizar_s1_ced_small_mmau_eval_5090.sh`、
`code/RSmol/run_mizar_s1_ced_small_mmar_eval_5090.sh` 现支持八条多层交互路线。
新增 `recursive_mesh_layer4_8_audio7slot_split3`、
`recursive_mesh_layer4_8_audio7slot_split3_inject` 和 `recursive_mesh_layer8_4_inject`；
四层 `recursive_mesh_layer36912_listen` 继续使用原 v2 适配。
详见[评测说明及完整提交命令](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)。

本次两份默认产物为四层 listen 的 `formal_20261101_113133327944502` 和
split3 的 `formal_20261101_170211458358358`，均精确读取同 run 的
`formal/checkpoints/model--step-17313.ckpt` 和 `formal/runtime.json`。
后两条训练完成后显式传入 `--run-root` 即可，无需再改代码；不自动扫描 latest。

直接导入各路线训练模型、严格加载完整 state_dict，训练源码及 SHA 校验保持。
七槽路线保留音频7槽/文本5槽及12个独立 routers；加载后用 `fresh=False`
校验已训练参数，不重新三等分 router 或清零 gate。
split3_inject 同时保留种子memory和read后4→8残差；8→4路线仍传 `(A4,A8)`，
由训练模型按 `[[5,8],[15,4]]` 注入。每步完整forward重建memory。
原 fixed20、256-token prompt、383 prefix、FP32/batch1、无KV cache、
argmax/300-token/EOS及官方scorer设置均保持，两个benchmark各完整1000条。

本地统一验证入口 `python -B tests/validate_mizar_s1_ced_multilayer_eval.py`：
125项实际检查通过，19项真实CPU tensor检查因缺 Torch/Transformers 跳过；
Python/Bash语法、八路线合同/上下文/16种1000条模拟流程、提交参数和旧评测回归通过。
报告为 `audit_reports/mizar_s1_ced_multilayer_eval_validation.json`。
本轮未读取远程权重或提交作业，真实checkpoint加载和full评测需在服务器执行。

## 2026-11-02：MeSH CED 第 8→4 层 read 后残差注入独立训练路线

已完整复制原 MeSH 第4→8层注入路线，新增
[MeSH 8→4 隔离路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer8_4_inject/README.md)。
唯一模型计算变化为：`read_routers[0]` 的 memory read 后、第一次中段循环前使用 A8/gate8；
`read_routers[1]` 的 memory read 后、第二次中段循环前使用 A4/gate4，实际轨迹 `[[5,8],[15,4]]`。
CED仍一次编码提取第4/8层，MLP/gate注册与初始化顺序仍为4、8，显式接口仍为`(A4,A8)`。
原final-layer mapper、残差公式、零gate、CPU RNG、20物理层/30次执行、五槽/六router、
循环input-query/output-value与第三次read后不注入均保持；新增参数仍为2,444,930。

沿用原MeSH文本`formal_round2_lr2e-4_2e-5_resume5000_20260908/checkpoint-009244`初始化，
保留hybrid 1,477,492行、683-token布局、loss/attention、FP32、GBS256（8×8×4）、
3epochs/17,313updates/866warmup、LM/routers LR3e-4与mapper/MLP/gate LR6e-4、
AdamW/LambdaLR/GradNorm/GradScaler、数据顺序、后台staging及完整恢复。
新route/output/log/index-cache/tmpfs和resume身份独立，原4→8、普通MeSH CED、非MeSH路线和共享模型未修改。

本地代码经GitHub同步后，在远程登录节点直接提交formal，无自动smoke或tensor前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer8_4_inject_5090.sh --stage-workers 4
```

沿用`mellow_c8204d8`与`pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`。
默认输出根为`outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_layer8_4_inject_5090/formal_<timestamp>/`，
内部最终为`formal/checkpoints/model--epo-3.ckpt`和`model--step-17313.ckpt`。
仅接受本8→4路线的完整正式checkpoint恢复，拒绝原4→8、普通MeSH或非MeSHcheckpoint full resume；
详细产物、恢复命令与架构见路线README。当前MMAU/MMAR evaluator尚未适配本新路线。

统一检查入口`python -B tests/validate_mizar_s1_mesh_ced_layer84.py`：98项实际检查通过，
26项真实CPU tensor检查因缺依赖跳过（新路线10项、原MeSH 4→8 9项、非MeSH 4→8 7项），
Python/Bash语法、完整源码/AST差异白名单、105个原文件保护和模拟提交检查通过。
报告为`audit_reports/mizar_s1_mesh_ced_layer84_validation.json`；路线内`reference_audit.json`记录母本对照。
具备原依赖时可手动加`--require-tensors`禁止skip；不下载资产、不用CUDA、不提交作业，不是formal前置任务。
真实远程权重加载、CPU tensor、8GPU训练与完整恢复尚未执行，未登记远程PASS。

## 2026-11-02：音频七槽 split3 + read 后零门控残差的独立训练

已从 split3 完整复制隔离出
[split3_inject 正式训练路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer4_8_audio7slot_split3_inject/README.md)。
保留音频七槽/文本五槽、六个音频 router 的 slot0 三等分初始化及两套 MLP。
同一对 A4/A8 先初始化音频 memory 槽5/6，再在 pre/loop0 memory read 后、
第一/第二轮循环前分别做残差注入；gate 输入明确为 memory read 后的音频 hidden：
`h_audio += tanh(Linear(h_audio)) * A`。
两个独立 Linear(576,1) 的 weight/bias 均为0，每个音频token一个标量；
仅音频前126位置直接注入，无第三次注入或额外 memory write。
循环后 query 仍取含残差的循环输入，write value 仍取循环输出。

仅增加1,154个gate参数；相对原五槽CED MeSH新增合计2,469,164。
原LM/文本router maxLR3e-4；mapper/MLP/音频router/两个gate maxLR6e-4。
零gate时初始forward与split3对齐；MLP仍可经已有memory路径取得首步梯度。
CED冻结/eval且每批一次编码，A4/A8的MLP不重复计算。
数据、FP32、683-token布局、loss、GBS256（8×8×4）、3epochs/17313updates/866warmup、
优化器/调度/GradNorm、后台staging和完整恢复配方保留。
原split3、K7、48listen、旧inject及共享模型未修改。

本地代码经GitHub同步后，在远程登录节点直接提交formal，无自动smoke前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer4_8_audio7slot_split3_inject_5090.sh --stage-workers 4
```

资源仍为 `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`，环境 `mellow_c8204d8`。
默认输出根为
`outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_layer4_8_audio7slot_split3_inject_5090/formal_<timestamp>/`，
内部最终 `formal/checkpoints/model--epo-3.ckpt` 和 `model--step-17313.ckpt`。
新route/output/log/index-cache/tmpfs/resume身份隔离，只接受本路线完整checkpoint恢复；
恢复不会清零已训练gate或重新三等分router。默认仍从原文本checkpoint初始化，
未实现已训练split3音频checkpoint权重迁移；现有评测器需要独立适配。
首两次及每25次update记录两gate幅度/符号/饱和比例/残差范数比及梯度。

统一验证入口 `python -B tests/validate_mizar_s1_mesh_ced_audio7slot_split3_inject.py`。
本地70项实际检查通过、Python/Bash语法通过；16项真实CPU tensor检查因缺依赖跳过。
实际forward/gate的NumPy检查覆盖零gate母本对照、非零gate读取post-read hidden、
两次注入边界、音频范围和普通memory写入；完整训练循环AST对照及母本回归通过。
报告 `audit_reports/mizar_s1_mesh_ced_audio7slot_split3_inject_validation.json`。
依赖齐备时可手动加 `--require-tensors` 禁止skip，不下载资产、不用CUDA、不提交作业，
不是formal前置任务。远程真实权重加载、8GPU训练与恢复未执行，不登记远程PASS。

## 2026-11-01：音频七槽 split3 独立训练——原第一槽概率三等分

已完整复制K=7七槽版本，新增[独立 split3 正式训练路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer4_8_audio7slot_split3/README.md)。
六个音频write/read router分别从对应原五路router初始化：原第一行权重复制到零基行0/5/6，
这三行bias均为原第一行bias减log(3)；原行1..4保持不变。
相同query下初始概率为`[p0/3,p1,p2,p3,p4,p0/3,p0/3]`，其他四槽及softmax分母不变。
三行可独立训练，不再使用K或新增行零权重；六个文本router仍为原五槽。
音频memory仍在prelude前初始化`[E,0,0,0,0,A4,A8]`，不是把新增槽内容改为E。
后续无encoder重复注入，保留全部槽普通write/read；不对三等分产生的读写贡献变化额外补偿乘3。

原六个文本router/LM maxLR3e-4，mapper/两套MLP/六个音频router maxLR6e-4；
数据、loss、FP32、GBS256（8×8×4）、3epochs/17313updates/866warmup、优化器/调度/GradNorm、
staging和完整恢复配方与K=7版本保持一致。模型主forward和memory交互代码对照相同，
新增参数量仍为2,468,010。新route/output/log/index-cache/tmpfs和resume身份隔离，
原K=7、48listen、CED MeSH及共享模型未修改。

本地改动经GitHub同步后，在远程登录节点直接提交formal，无自动smoke前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer4_8_audio7slot_split3_5090.sh --stage-workers 4
```

资源仍为`pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`，环境`mellow_c8204d8`。
默认输出根为`outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_layer4_8_audio7slot_split3_5090/formal_<timestamp>/`，
内部最终`formal/checkpoints/model--epo-3.ckpt`和`model--step-17313.ckpt`。
只接受本split3路线的完整checkpoint恢复，不重置已训练的三行；原K=7音频checkpoint不能full resume。
诊断增加槽0/5/6合计概率及差异，概率无固定上限。完整提交、记录和恢复说明见路线README。

本地统一入口`python -B tests/validate_mizar_s1_mesh_ced_audio7slot_split3.py`，
51项实际检查通过、Python/Bash语法通过；13项真实CPU tensor检查因缺依赖跳过。
报告`audit_reports/mizar_s1_mesh_ced_audio7slot_split3_validation.json`。
具备原依赖时可手动加`--require-tensors`禁止skip；不下载资产、不用CUDA、不提交作业，不是formal前置任务。
远程真实权重加载、8GPU正式训练和完整恢复尚未执行，不登记远程PASS；现有评测器需要独立适配。

## 2026-11-01：CED4/8 初始音频七槽、文本五槽的独立正式训练路线

已复制48listen并实现[隔离 audio7slot 路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer4_8_audio7slot/README.md)。
冻结CED一次提取第4/8层，经原两套独立MLP得到A4/A8，在prelude前与input embedding同时初始化：
音频七槽`[embedding,0,0,0,0,A4,A8]`，SEP/文本仍五槽。
六个新增音频write/read router分别复制对应原router前五行，新增两行weight=0、bias=-7；
原六个router继续仅用于SEP/文本。删除旧gate/两次listen注入，七槽后续均参与普通write/read。
保留30次层执行、三次交互及循环input-query/output-value语义，每个完整forward重建memory，无KV cache。

原LM及六个文本router maxLR3e-4；原mapper、两套MLP和六个新增音频router maxLR6e-4；
共新增2,468,010参数。原数据/683-token布局/loss/FP32/AdamW/LambdaLR/GradNorm/GradScaler、
GBS256（8×8×4）/3epochs/17,313updates/866warmup、后台staging和完整恢复配方保留。
源码AST核验原训练循环仅增加诊断，原CED MeSH、48listen和共享模型未修改。
新route/output/log/index-cache/tmpfs/resume身份隔离；完整恢复不会把已训练新行重置为0/-7。
首两次update和每25次记录七槽概率、两新槽合计阈值比例及梯度/RMS；K只控制初始化，不限制后续学习。

经GitHub同步后，在远程登录节点直接提交formal，无自动smoke前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer4_8_audio7slot_5090.sh --stage-workers 4
```

资源仍为`pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`，环境`mellow_c8204d8`。
默认输出`outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_layer4_8_audio7slot_5090/formal_<timestamp>/`，
其内最终`formal/checkpoints/model--epo-3.ckpt`及`model--step-17313.ckpt`。
完整结构、诊断字段和恢复命令见路线README；原评测器需后续适配。

统一检查入口`python -B tests/validate_mizar_s1_mesh_ced_audio7slot.py`，报告
`audit_reports/mizar_s1_mesh_ced_audio7slot_validation.json`；本地34项实际检查通过、Python/Bash语法通过，
12项真实CPU tensor检查因缺依赖明确skip，
具备原依赖的环境可手动加`--require-tensors`禁止skip。无资产下载/CUDA/作业提交，不是formal前置任务。
本地检查不等于远程真实权重、8 GPU正式训练或完整恢复通过。

## 2026-11-01：音频七槽设计的原五槽 MeSH 文本 router K 标定工具

新增独立的[第一阶段文本生成与K标定工具](code/RSmol/scripts/README_mesh_text_router_k.md)，
不修改训练路线或共享MeSH实现。使用两条MeSH CED训练入口共同的原文本初始化
`formal_round2_lr2e-4_2e-5_resume5000_20260908/checkpoint-009244`，
显式读取用户填写的十条`id/prompt` JSONL，FP32/eval、纯argmax、无KV cache、
每条最多100个新token、首次EOS停止；不加载CED或音频checkpoint，不注册七槽模块。
只读hooks记录原六个router的逐token logits、五槽概率和logsumexp，
每位置只记一次，另加末token观察前向但不生成第101个token。

按假设扩展`[z1..z5,-K,-K]`计算两新增槽**合计**概率，默认全部记录位置/六个router
均低于0.5%，取最坏位置边界再加1.0 logit余量、向上取整至0.1作为共用K。
报告保留每router差异、prompt/生成段统计和1%/0.5%候选边界；纯文本结果不保证音频输入上界。
模板创建/输入检查/CSV离线重算只用标准库。远程填好十条prompt后从`code/RSmol/`提交：

```bash
bash run_mesh_text_router_k_5090.sh \
  --prompts-jsonl /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mesh_text_router_k_5090/inputs/prompts.jsonl
```

单卡`pdgpu-5090 / 8 CPU / 32G / 1 GPU / 1 node`、`mellow_c8204d8`，
输出默认`outputs/RSmol/mesh_text_router_k_5090/run_<timestamp>/`，无smoke前置任务。
模板填写、完整提交和结果文件见上述README。统一验证入口为
`python -B tests/validate_mesh_text_router_k.py`，本地22项实际检查通过、
5项真实CPU tensor检查因缺torch/transformers跳过，Python/Bash语法通过；
报告为`audit_reports/mesh_text_router_k_validation.json`。
远程真实权重、文本生成和K数值尚未执行，不登记远程PASS。

## 2026-10-31：五条 CED 多层交互 checkpoint 的 MMAU / MMAR 评测扩展

已扩展两个现有提交入口 `run_mizar_s1_ced_small_mmau_eval_5090.sh`、
`run_mizar_s1_ced_small_mmar_eval_5090.sh`，新增五个 `RSMOL_MIZAR_CED_EVAL_VARIANT`：
`recursive_5_10_5_layer36912_crossattn`、`recursive_5_10_5_layer36912_query32_crossattn`、
`recursive_mesh_layer4_8_inject`、`recursive_mesh_layer4_8_listen`、
`recursive_mesh_layer36912_listen`。
模型适配、统一runner及compute wrapper位于训练目录之外；训练源码、共享递归模型和旧评测实现未修改。

三条已有产物分别默认绑定用户提供的 `formal_20261030_140459065784533`、
`formal_20261030_162028139130855`、`formal_20261030_172450546025072`，
加载各自 `formal/checkpoints/model--step-17313.ckpt` 与同run的 `formal/runtime.json`。
MeSH layer4_8_inject、layer36912_listen没有猜测默认run，须显式指定实际run或完整路径。

统一保留原CED的fixed20/32kHz mono、固定选项顺序和小写prompt、126+1+256 prefix383、
FP32/eval/inference mode/TF32关闭、attention_mask=None、无KV cache/逐token完整重算/纯argmax、
最多300新tokens/首次EOS停止、完整原样输出及原官方scorer；MMAU/MMAR各1000条、零skip。
每样本CED只编码一次；额外grids/(A4,A8)/prompt mask按各训练接口显式逐步传递，
LM内投影/query32压缩照常每次forward执行，MeSH memory每次完整forward重建。
query32输入prefix仍为383，实际合同为v1；四层MeSH listen加载逐token gate v2，无固定γ或/4缩放。

strict加载完整音频checkpoint并校验route/runtime/源码/资产/训练geometry和实际结构，
只读hooks检查30次物理层执行、两次交互、routers调用和query32压缩；不修改训练forward。
资源仍为pdgpu-5090 / 8 CPU / 32G / 1 GPU / 1 node、mellow_c8204d8，直接full评测。
三份现有checkpoint的六条提交命令、另外两条完成后的四条命令、输出和续跑说明见
[五路线评测说明](code/RSmol/scripts/README_mizar_s1_ced_multilayer_eval.md)。

本地汇总入口 `python -B tests/validate_mizar_s1_ced_multilayer_eval.py`：
93项实际检查通过，18项真实CPU tensor检查因缺Torch/Transformers跳过（新路线9项、旧回归9项），
Python/Bash语法通过。包含十种1000条模拟流程、断点续跑、原始输出/官方scorer分母、
十种提交组合与路径覆盖、旧评测回归。报告为
`audit_reports/mizar_s1_ced_multilayer_eval_validation.json`。
具备原依赖的环境可手动加 `--require-tensors` 禁止任何tensor跳过；无下载、无CUDA、无作业提交，
不作为full评测自动前置任务。三份远程权重内部合同/runtime、真实GPU推理和正式分数仍待服务器核验，
未登记远程PASS。

## 2026-10-30：MeSH CED 第 4→8 层在两次 memory read 后残差注入

新增 [MeSH CED 4→8 隔离路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer4_8_inject/README.md)，
完整复制自 `mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small`。
保留20物理层/30逻辑执行、两次循环、5个瞬时memory slots和6个routers。
冻结CED在一次编码中提取第4、8个block最终LN之前的完整输出，经两套独立
`LN1536 -> Linear1536/576 -> GELU -> Dropout0 -> Linear576/576 -> LN576` 得到A4/A8。
在 `read_routers[0]`、`read_routers[1]` 的memory read之后，分别按原非MeSH 4→8方法
`h_audio += tanh(Linear576/1(h_audio)) * A` 注入前126个音频位置，再进入对应中段循环。
两个gate独立且weight/bias全零；第三次read后不注入，SEP/文本不直接注入。

新增2,444,930个参数；新增MLP/gate和原mapper maxLR6e-4，原LM/routers maxLR3e-4。
保留母本683-token布局、hybrid 1,477,492行、FP32、GBS256（8×8×4）、3epochs /
17,313updates / 866warmup、loss、优化器/调度/GradNorm、数据顺序、后台staging和完整恢复。
新实现、入口、输出、日志、index cache、tmpfs与resume身份隔离；原两条路线及共享MeSH实现未修改。

经GitHub同步后，在远程登录节点直接提交formal，无smoke前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer4_8_inject_5090.sh --stage-workers 4
```

沿用mellow_c8204d8和pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node。
默认输出根为 `outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_layer4_8_inject_5090/formal_<timestamp>/`，
最终产物为其中 `formal/checkpoints/model--epo-3.ckpt`，同时保留 `model--step-17313.ckpt`。
仅支持本新路线完整checkpoint resume；现有普通MeSH CED evaluator尚未适配新架构。

本地汇总：`python -B tests/validate_mizar_s1_mesh_ced_layer48.py`，66项实际检查通过，
16项真实CPU tensor检查因缺依赖跳过（新路线9项、原4→8路线7项）。Python/Bash语法通过。
报告为 `audit_reports/mizar_s1_mesh_ced_layer48_validation.json`。
远程可手动加 `--require-tensors` 禁止跳过；不下载资产、不用CUDA、不提交作业，不作为formal前置任务。
真实权重、远程tensor、8 GPU训练及完整恢复待服务器确认，不登记远程PASS。

## 2026-10-30：MeSH CED 四层 audio listen 更新为逐音频 token gate v2

已从 `run_mizar_s1_gbs256_recursive_mesh_ced_small_5090.sh` 的母本复制隔离，完成
[四层 listen 路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small_layer36912_listen/README.md)。
原最终层mapper及MeSH主路径、20物理层/30逻辑执行、五槽与三组原write/read routers保留。
单次冻结CED编码提取第3/6/9/12个block的最终LN前状态，按segment/time/frequency排列为
`[B,126,1536]`，四套独立非affine LN1536→Linear1536x576→非affine LN576生成音频bank。
Prelude后与第一次循环后，分别用有效prompt的归一化masked mean、独立Linear576x4及sigmoid
聚合四路特征；两个独立softmax listen routers写入原记忆前126个audio位置。
顺序为原write→listen→原read；循环2后仍只有原write/read。
原循环router仍用循环输入计算权重，循环输出作为原写入值。

原入口和实现就地更新：两个标量β替换成两套独立 `Linear(576,1) → tanh`，分别直接读取
Prelude和第一次循环输出的原始音频潜状态，为每个音频token产生幅度，weight/bias均全零。
保留四路聚合A_r和原 `LN_query → Linear(576,5) → softmax` 槽位概率P_r，
写入为 `delta_M[r,s,t] = tanh(W_r H_audio[r,t] + b_r) * P_r[t,s] * A_r[t]`。
**删除固定γ和/4缩放**，初始新增写入仍为零。初版γ=0.3的RMS界限不再适用；
不额外添加缩放、归一化或梯度裁剪。
新增分支共3,552,788个参数、20个tensors，比标量初版增加1,152个参数；
全部新增LN非affine、eps1e-5；新参数max LR6e-4，矩阵decay0.01/bias不衰减沿用原分组。
保留原LM LR3e-4、mapper LR6e-4、loss、AdamW/LambdaLR/GradNorm、FP32、683-token布局、
hybrid 1,477,492行、GBS256（8×8×4）、3 epochs/17,313 updates/866 warmup及后台staging。
新增模块在原文本权重strict加载后注册并隔离CPU RNG；保留初版投影/router精确初值。
入口、输出、日志、index cache、tmpfs及resume身份独立。
完整恢复额外保存/校验梯度解锁状态与optimizer步数；完成checkpoint可审计但不能重新resume。
架构身份为 `ced_small_mizar_s1_fixed20_gbs256_recursive_mesh_layer36912_listen_v2`；
旧标量gate checkpoint不能完整resume，从原文本checkpoint在新的空输出目录开始训练。

GitHub同步后，在远程登录节点直接提交formal，无smoke或tensor检查自动前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_layer36912_listen_5090.sh --stage-workers 4
```

资源为 `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`、`mellow_c8204d8`。
默认run根为 `outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_layer36912_listen_5090/formal_<timestamp>/`，
最终为其中 `formal/checkpoints/model--epo-3.ckpt` 与 `model--step-17313.ckpt`。
恢复命令及诊断字段见路线README；原母本和共享MeSH实现未修改，普通CED evaluator尚未适配新架构。

本地统一入口 `python -B tests/validate_mizar_s1_mesh_ced_listen.py`，结果见
`audit_reports/mizar_s1_mesh_ced_listen_validation.json`：49项实际检查通过，32项真实CPU tensor检查因缺依赖跳过；
另通过Python/Bash语法及母本源码对照。远程可手动加 `--require-tensors` 强制tensor全部实际运行，
不下载资产、不用CUDA训练、不提交作业。真实权重、8 GPU稳定性与恢复仍待远程确认，不登记远程PASS。

## 2026-10-30：四条非 MeSH CED checkpoint 的 MMAU / MMAR 评测扩展

两个既有入口 `run_mizar_s1_ced_small_mmau_eval_5090.sh`、
`run_mizar_s1_ced_small_mmar_eval_5090.sh` 新增四个
`RSMOL_MIZAR_CED_EVAL_VARIANT`：`recursive_5_10_5`、
`recursive_5_10_5_layer8_4_inject`、`recursive_5_10_5_layer4_8_inject`、
`recursive_5_10_5_audio_reinject`。分别绑定用户指定的四个step17313 checkpoint及同run的
`formal/runtime.json`；默认base和已有recursive_mesh仍走原实现。
新增runner/adapter/compute wrapper位于训练目录之外，四条训练路线与共享递归实现未改。

保持原CED的fixed20、126+1+256 prefix383、FP32/eval/TF32关闭、
attention_mask=None、逐token完整重算/无KV cache/纯argmax、最多300新tokens/首次EOS停止，
保留完整生成原样评分，MMAU/MMAR各1000条及原官方scorer。
两条层注入路线每样本编码一次，始终传原顺序(A4,A8)；8→4选择由模型内部完成。
strict加载完整音频权重，并核对训练/runtime/源码/资产身份和实际30层轨迹、注入顺序。
资源仍为pdgpu-5090 / 8 CPU / 32G / 1 GPU / 1 node、mellow_c8204d8；
直接full评测，无smoke前置任务。四层cross attention不在本次评测适配范围。

八条提交命令、四个完整run路径、结果目录、续跑与覆盖参数见
[非MeSH CED评测交付](code/RSmol/scripts/README_mizar_s1_ced_recursive_eval.md)。
本地汇总 `python -B tests/validate_mizar_s1_ced_recursive_eval.py`：
65项实际检查通过（新增28项、原CED/MeSH37项），9项真实CPU tensor检查因缺依赖跳过，
Python及Bash语法通过。报告为 `audit_reports/mizar_s1_ced_recursive_eval_validation.json`。
远程可手动加`--require-tensors`要求tensor实际运行；不下载、不用CUDA、不提交作业，
不作为full自动前置任务。真实checkpoint/配套runtime/资产一致性、GPU推理与官方分数待远程确认，
不登记远程PASS。

## 2026-10-30：四层 CED cross attention 的分支归一化与固定注入尺度 v2

同日最新调整：按用户要求将固定 γ 从0.1改为 **0.3**，以下描述已同步。
其余架构与训练配置不变；旧γ=0.1 checkpoint因合同/源码身份不同，不能直接full resume。

用户反馈原四层 cross attention 训练可以运行，但出现注意力残差放大及梯度爆炸。
已在[现有隔离路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer36912_crossattn/README.md)落实两项架构调整：
四个深度各自采用 `LN1536 -> Linear(1536,576) -> LN576`；
共享 `LN_text(T)` 仅供有效prompt的Gate1池化、Gate2和CA query使用，原T仍作为残差基底。
CA输出经过共享且 `elementwise_affine=False` 的LN，按
`T_new = T + 0.3 * tanh(Gate2(LN_text(T))) * LN_out(CA(...))` 注入。
轮次偏置仍只在文本LN之后加入query，Gate2仍全零初始化，CA输出投影保持原随机初始化。
所有LN的eps为1e-5，其余LN可训练weight=1/bias=0；两轮共享文本/输出LN、CA及两个gate。
每个token的实际注入RMS在数值有限时不超过约0.3，不代表主路径的30%或全部梯度稳定性证明。

新增18,048个LN参数，交互模块共4,892,741个参数；新增LN沿用分支max LR6e-4、
一维参数不衰减。原LM LR3e-4、mapper LR6e-4、AdamW/LambdaLR/GradNormTracker、
loss、数据顺序、FP32、GBS256（8×8×4）、3 epochs / 17,313 updates / 866 warmup、
683-token布局、后台staging、保存节点和提交资源全部保留。
runtime/checkpoint架构身份升级为 `ced_small_mizar_s1_fixed20_gbs256_recursive_5_10_5_layer36912_crossattn_v2`，
拒绝旧v1音频checkpoint的完整resume；从原文本checkpoint重新初始化，使用新的空输出目录。

经GitHub同步后，在远程登录节点直接提交formal，不传resume参数，无smoke前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer36912_crossattn_5090.sh --stage-workers 4
```

默认新时间戳run中的最终产物仍为 `formal/checkpoints/model--epo-3.ckpt` 和
`model--step-17313.ckpt`。metrics区分原始CA输出RMS、归一化后RMS、实际残差RMS，
并记录 `residual_token_rms_max` 与固定 `residual_scale=0.3`。
本地58项实际检查通过、15项真实CPU tensor检查因缺少依赖跳过，汇总入口仍为
`python tests/validate_mizar_s1_ced_multilayer_crossattn.py`。
v2真实tensor、远程权重加载、8 GPU训练稳定性与完整恢复待远程确认，不登记远程PASS。
旧路线与共享递归实现未修改；现有普通CED evaluator仍未适配本架构。

## 2026-10-29：CED 第 3/6/9/12 层选择与两轮共享 cross attention

已接续完成从非 MeSH CED 母本复制隔离的
[四层 cross attention 路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer36912_crossattn/README.md)。
冻结 CED，在同一次编码中提取第 3/6/9/12 个 block 最终 LayerNorm 之前的输出，
分别按 segment/time/frequency 顺序整理为 `[B,126,1536]`，经四个独立 Linear 得到 `[B,126,576]`。
原最终层 mapper 和音频 prefix 主路径保留。

prelude 五层后及第一次中段循环后（零基逻辑索引 5、15），
共享 Gate1 对有效 prompt 的 masked mean 产生四层 softmax 权重，混合音频作为 K/V；
当前全部文本位置作为 Q 输入，共享 hidden576 / 9-head / dropout0 cross attention。
两个独立零初值轮次偏置仅加到 Q 输入；共享逐文本 token 的 tanh Gate2 零初始化，
将 cross attention 输出残差加到文本位置，audio/SEP 不直接注入。
Gate1 不读取 answer，LM 保留 `attention_mask=None`，推理要求完整 prefix 重算、无 KV cache。
共新增 4,874,693 个参数；新增参数及原 mapper max LR6e-4，原 LM max LR3e-4。

保持母本 hybrid 1,477,492 行、683-token 布局、FP32、GBS256（8×8×4）、
3 epochs / 17,313 updates / 866 warmup、原 loss/AdamW/LambdaLR/GradNorm、
后台 staging 和完整恢复。新代码、入口、输出、日志、index cache、tmpfs 与 resume 身份隔离；
母本及共享递归实现未修改。现有普通 CED evaluator 尚未适配本架构。

经 GitHub 同步后，在远程登录节点直接提交 formal，无 smoke 前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
cd code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer36912_crossattn_5090.sh --stage-workers 4
```

沿用 `mellow_c8204d8`、`pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`。
默认输出为 `outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_layer36912_crossattn_5090/formal_<timestamp>/`；
最终产物为其中 `formal/checkpoints/model--epo-3.ckpt`，同时保留 `model--step-17313.ckpt`。

本地汇总入口：`python tests/validate_mizar_s1_ced_multilayer_crossattn.py`。
56 项实际检查通过，14 项真实 CPU tensor 检查因缺少依赖跳过；
包括 Python/Bash 语法、NumPy 行为/因果性、strict loader、参数/LR、Bash 模拟提交、
共享启动及退出清理、母本源码/AST 对齐和母本回归。
收尾修正了未执行 tensor 测试对首步 LR 的错误假设：母本实际从 0.1 倍 max LR 起步，
Gate2 首次更新后即可在下一次反向传递上游梯度；修正不代表 tensor 测试已通过。
真实权重加载及 8 GPU 训练/恢复待远程确认，不登记远程 PASS。
远程可手动执行 `python tests/validate_mizar_s1_ced_multilayer_crossattn.py --require-tensors`，
不下载资产、不运行 CUDA、不提交训练，不作为 formal 自动前置任务。

## 2026-10-29：CED 第 8→4 层递归注入独立训练路线

完整复制隔离自 `mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer4_8_inject`，
新路线为 `mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer8_4_inject`。
唯一训练语义变化：prelude 五层输出 h0 后、第一次中段循环前注入 CED 第 8 层 A8；
第一次中段循环输出 h1 后、第二次循环前注入 CED 第 4 层 A4。
对应零基逻辑索引为 5、15，实际审计轨迹为 `[[5,8],[15,4]]`。
特征接口仍为 `(A4,A8)`；A8 使用第 8 层独立 MLP/gate，A4 使用第 4 层独立 MLP/gate。
两套模块的注册、初始化顺序保持 4、8，零初始化 gate、参数量及原 CPU RNG 行为不变。

冻结 CED、原 final-layer mapper、683-token 布局、非 MeSH `5+10×2+5`、hybrid 1,477,492 行、
FP32、GBS256（8×8×4）、3 epochs / 17,313 updates / 866 warmup、LM LR3e-4、
mapper/MLP/gate LR6e-4、loss、优化器、调度、GradNorm、后台 staging 和完整恢复均保留母本。
新 route、输出、日志、index cache、tmpfs 和 checkpoint resume 身份隔离，拒绝原 4→8 路线 checkpoint。
原 4→8 路线及共享递归实现未修改；现有评测入口尚未适配新路线。

经 GitHub 同步后，在远程登录节点提交 formal，无 smoke 前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
git pull --ff-only
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer8_4_inject_5090.sh --stage-workers 4
```

资源为 `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`，沿用 `mellow_c8204d8`。
默认输出根为 `outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_layer8_4_inject_5090/formal_<timestamp>/`，
最终产物为该 run 内的 `formal/checkpoints/model--epo-3.ckpt`，同时保留 `model--step-17313.ckpt`。
完整结构、恢复和可选验证命令见
[8→4 路线 README](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_layer8_4_inject/README.md)。

本地验证：`python tests/validate_mizar_s1_ced_layer84.py --output audit_reports/mizar_s1_ced_layer84_validation.json`，
共 67 项实际执行通过（含原 4→8 及普通 CED 母本回归），18 项真实 CPU tensor 检查因缺少依赖跳过；
Python 编译、两份 Bash 语法、模拟提交和 4→8 母本完整源码语义对照审计通过。
真实远程权重加载与 8 GPU 训练尚未验证，不登记远程 PASS。
可在远程仓库根目录手动执行 `python tests/validate_mizar_s1_ced_layer84.py --require-tensors`，
该命令不下载资产、不运行 CUDA、不提交训练，也不会在 formal 前自动执行。

### 2026-10-29：CED 第 4、8 层递归注入路线

已基于 `run_mizar_s1_gbs256_recursive_5_10_5_ced_small_5090.sh`
复制建立独立训练路线，实现代码、输出目录及 checkpoint 身份校验均已隔离。

正式训练入口：
`code/RSmol/run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer4_8_inject_5090.sh`

架构与训练配置：

- 保留原有 CED 最终层、mapper 和 LM 主干前向流程。
- 冻结 CED-small，额外提取第 4、8 层潜状态。
- 中间状态从 `[2B,252,384]` 按原 mapper 的时间顺序整理为
  `[B,126,1536]`，分别经独立 MLP 转换为 `[B,126,576]`。
- prelude 五层输出 h0，在第一次循环前注入 A4；
  第一次循环输出 h1，在第二次循环前注入 A8。
- 注入公式为 `h_audio += tanh(Linear(h_audio)) * A`。
  每个 audio token 使用一个标量门控，文本及 SEP 位置保持原有流程。
- 两个 gate 的权重和偏置均初始化为零。
- mapper、新增 MLP 和 gate 的 max LR 均为 `6e-4`；
  LM 的 max LR 为 `3e-4`。
- 沿用母本 GBS 256、3 epochs 和学习率调度。

验证状态：

- 本地验证结果：49 项通过，10 项因缺少 PyTorch 等依赖而跳过。
- 真实张量、远程权重及 GPU 训练尚未验证。
- 尚未执行 Git commit、push 或远程训练提交。
- 当前不包含这条新增架构的独立评测入口。

本地只维护核心代码；模型权重、数据集和正式训练环境位于远程
Linux 服务器，继续通过 GitHub 同步代码。

远程仓库更新后，正式提交命令：

```bash
git pull --ff-only
bash code/RSmol/run_mizar_s1_gbs256_recursive_5_10_5_ced_small_layer4_8_inject_5090.sh
```

入口通过现有作业包装器申请单节点 8 张 5090。

如需先补齐依赖实际张量计算的验证，可在具备项目依赖的服务器环境执行：

```bash
python tests/validate_mizar_s1_ced_layer48.py --require-tensors
```


## 2026-10-28：CED 非 MeSH 5+10×2+5 的两次循环前音频残差注入

新增 [audio_reinject 隔离路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small_audio_reinject/README.md)，完整复制自非 MeSH CED 朴素循环母本。原20个物理层、30次逻辑执行和 `0..14,5..14,15..19` 轨迹不变。原 mapper 输出的 `[B,126,576]` 音频 embeddings 额外经一个共享 `Linear(576,576)` 得到 A；分别在前五层后、第一次中段循环后，用同一个 `tanh(Linear(576,1)(h_audio))` 逐音频 token 标量门控乘 A，残差加回前126个音频位置，再进入对应中段循环。A 每次 forward 只计算一次，SEP/文本位置不直接注入，第二次循环后不注入；不加额外归一化、dropout 或 detach。

投影权重随机初始化、bias为零，gate weight/bias全零，共新增332,929个参数；初始化隔离CPU RNG，先严格加载原文本权重再注册新模块。新增两组参数采用mapper的LR6e-4，原LM LR3e-4及所有原参数分组规则不变。保持冻结CED、官方freq_merge_126、683-token布局、原answer-only loss、hybrid 1,477,492行、FP32、8 GPU × microbatch8 × accumulation4、3epochs / 17,313updates / 866warmup，以及原优化器、调度、GradNorm、数据顺序、后台staging、保存节点和完整恢复行为。母本和共享递归模型未修改。

经GitHub同步后，从远程登录节点直接提交formal，无smoke前置任务：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_audio_reinject_5090.sh --stage-workers 4
```

使用 `mellow_c8204d8`、`pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`。输出、日志、index cache、tmpfs与resume身份独立，默认输出根为 `outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_audio_reinject_5090/`，最终产物为run下的 `formal/checkpoints/model--epo-3.ckpt`，也保留 `model--step-17313.ckpt`。

本地49项行为/合同/NumPy数值/Bash mock及母本回归检查、Python编译和Bash语法检查通过；7项新路线及3项母本真实CPU tensor测试因依赖缺失跳过，继承的16项runtime checks未执行。汇总入口为 `python tests/validate_mizar_s1_ced_audio_reinject.py`；远程可加 `--require-tensors` 禁止依赖缺失或跳过被误判为张量验收通过。真实权重加载和8GPU训练尚未验证，未登记远程PASS；原有评测入口尚未适配新架构。详细结构、梯度预期、对齐审计、正式提交和恢复命令见路线README。

## 2026-10-28?CED-Small / ? MeSH 5+10?2+5 / Mizar S1 GBS256 ????

??[? MeSH CED ????](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small/README.md)?????? MeSH CED ??????? MeSH ??? loader?????????????????? `stage4_5_10_5/formal-epoch2-continue-20260902_184936/checkpoint-step-009244`?20 ???????30 ???????? `0..14,5..14,15..19`?? router / memory slots??? mapper ? LM ???????? CED ???? HTSAT ? MeSH ?????????????

? `run_mizar_s1_ced_small_gbs256_5090.sh`?`run_mizar_s1_gbs256_recursive_mesh_ced_small_5090.sh` ?????????? eval ? CED-Small??? freq_merge_126??? fixed20 ?? FP32 ???683-token ??/prefix383?hybrid 1,477,492 ??8 GPU ? microbatch8 ? accumulation4?3 epochs / 17,313 updates / 866 warmup?AdamW/LambdaLR/GradNorm?????/????/????????? MeSH masked answer-only CE??? tokenizer mask ???? CED ? ignore-PAD CE ????????? loss/???????S1 ???????????????index cache?tmpfs ? resume ?????

? GitHub ??????????????? formal?? smoke ?????

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_s1_gbs256_recursive_5_10_5_ced_small_5090.sh \
  --ced-model-dir /hpc_stor03/sjtu_home/jinwei.zhang/models/CED_small \
  --stage-workers 4 \
  --output-dir "/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_5_10_5_5090/formal_$(date +%Y%m%d_%H%M%S%N)"
```

?? `mellow_c8204d8`?????? `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`???????? output-dir ?? `formal/checkpoints/model--epo-3.ckpt`????? `model--step-17313.ckpt`????? resume ???????????/??/??/??? checkpoint????????????? tensor ????? README?

??33?stdlib/??/Bash mock???49?????????/?????????3??????CPU tensor?????????????16?????tensor??????????8 GPU??????????????????PASS?????????????????????evaluator?????checkpoint?

## 2026-10-27：两次循环、六记忆槽 MeSH 文本完整一轮训练

新增 [六槽隔离文本路线](code/RSmol/text_5_10x2_5_mesh_6slot/README.md)。模型与转换器复制自 `text_5_10x2_5_mesh_7slot`，保留 20 个物理层、30 次逻辑执行、`5+10×2+5` 和三组独立 write/read routers；仅将 memory slots 和 router 输出维度改为六，router 初始化按原公式使用 `sqrt(2/(6×hidden_size))`。从干净的 `models/SmolLM2-5-10-5` 或原始 SmolLM2 转换，逐 tensor 检查继承权重；不用已有五槽/七槽训练 checkpoint 初始化。

训练结合五槽 FP32 实现：8 GPU × microbatch 8 × accumulation 16 = GBS1024、context 1024、完整 1 epoch / 9,244 updates、463 warmup、max LR `8e-4` / min LR `8e-5`，保留原 AdamW 分组、全局有效 token 加权文本 NTP loss、clip 1.0、persistent Parquet 分片/首轮顺序、每 500 步及最终步保存并保留最近三份。采用五槽已有的实际跳行恢复，补齐各 rank Python/CPU/CUDA RNG，拒绝跨槽位/精度/调度合同 resume。五槽、七槽和音频路线代码未改。

GitHub 同步后在远程登录节点 CPU-only 转换：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
bash code/RSmol/scripts/convert_stepwise_5_10x2_5_mesh_6slot.sh
```

随后直接提交正式训练（无 smoke 报告前置门槛）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_stage4_5_10x2_5_mesh_6slot_formal_3090.sh
```

使用 `rsmol` 和 `pdgpu-3090 / 32 CPU / 256G / 8 GPU / 1 node`。转换默认输出 `models/SmolLM2-5-10x2-5-mesh-6slot`，训练默认写入 `outputs/RSmol/stage4_5_10x2_5_mesh_6slot/formal_1epoch_fp32_<timestamp>/`，最终为其中的 `checkpoint-009244/` 与 `stage4_gate_FORMAL_audit.json`。另保留独立 10+2 短验证入口和显式 formal resume，详细命令见路线 README。

本地新增 23 项依赖轻量行为/合同/Bash mock 检查和现有 23 项五槽/七槽回归通过；另提供 3 项真实小模型 CPU tensor 检查，本地缺少 Torch/Transformers，均跳过，留待远程 `rsmol` 执行。转换权重和真实 8 GPU 训练尚无远程执行证据，不登记为远程 PASS。

## 2026-10-27：Mizar S1 / MeSH 改用 2026-09-07 checkpoint 初始化

新增 [MeSH init0907 隔离训练路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_init0907/README.md)，完整复制自 `mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh`。仅将默认文本初始化改为：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x2_5_mesh/formal_resume_000500_nonfatal_router_20260907_115533/checkpoint-009244
```

其余模型、HTSAT/c2l/projection、hybrid 1,477,492 行数据、fixed20、815-token 序列、padding/loss、FP32、优化器、LR、GradNorm、staging 和保存/恢复实现均沿用母本。仍为 8 GPU × microbatch 8 × accumulation 4、3 epochs、17,313 updates、866 warmup。只加载文本模型和 tokenizer 开始新的音频训练，optimizer/scheduler/RNG/数据游标从头开始；原路线及共享 MeSH 实现未修改。

新入口与输出、日志、index cache、tmpfs、resume 身份独立；直接提交 formal，不增加 smoke 或审计前置任务。GitHub 同步后，在远程登录节点执行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_init0907_5090.sh --stage-workers 4
```

资源保持 `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`、`mellow_c8204d8`。默认输出为 `outputs/RSmol/mizar_s1_htsat_gbs256_recursive_mesh_init0907_5090/formal_<timestamp>/`，最终产物为其下的 `formal/checkpoints/model--epo-3.ckpt`，同时保存 `model--step-17313.ckpt`。详细提交和恢复命令见路线 README。本地 Python 编译、两份 Bash 语法检查及 31 项现有回归检查通过。继承的 `reference_audit.json` 仅为母本历史记录；本地不据此声明新 checkpoint 的权重加载或 GPU 训练 PASS，真实执行以远程作业为准。

## 2026-10-27：USAD2-Small + 两次循环 MeSH / Mizar S1 / GBS256

新增 [USAD2-Small + MeSH 正式训练路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_usad2_small/README.md)，复制隔离自原 `mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh`。音频、mapper、数据及 staging 等 16 个文件与普通 USAD2 路线逐字节一致：整段 fixed20 波形一次编码，999 帧前加均值摘要，经原 Mellow projection 后仅对时间帧做相邻 4 帧均值，输出 251 audio tokens，prefix 508，完整序列 808。

文本端从既有 `checkpoint-009244` 初始化全量 MeSH：hidden 576、20 个物理层、30 个逻辑层、5+10×2+5、5 个临时 memory slots、6 个独立 routers；共享 MeSH 实现未修改。S1 optimizer/scheduler/RNG 重新开始，USAD2 冻结。保留 hybrid 1,477,492 行、8 GPU × microbatch 8 × accumulation 4、3 epochs / 17,313 updates / 866 warmup，以及普通 USAD2 的全部公共训练设置、保存步数和完整状态恢复。比较结果同时包含文本结构与初始化差异。

新入口为 `code/RSmol/run_mizar_s1_gbs256_recursive_mesh_usad2_small_5090.sh`，默认使用 `mellow_c8204d8`、远程 USAD2、MeSH checkpoint 和普通 SmolLM2 tokenizer；输出、日志、tmpfs、index cache 和 resume 身份隔离。启动时检查严格权重加载、tokenizer 一致性、真实循环调度与六个 routers 的梯度。详细提交、恢复和验证命令见上方路线 README。新增 32 项 stdlib 回归检查及官方/母版对照审计；远程 CPU tensor 检查与真实 8 GPU 训练仍须在服务器执行，本地未宣称通过。

## 2026-10-27：USAD2-Small / Mizar S1 / GBS256 独立训练路线

新增 [USAD2-Small 路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_usad2_small/README.md)，完整复制隔离自 `mizar_stage1_fixed20_gbs256_3epochs`。保留原始 fixed20 音频构造，整段 20 秒波形从 32 kHz 重采样至 16 kHz，再一次输入冻结且始终 eval 的 USAD2-Small。本地包从远程 `/hpc_stor03/sjtu_home/jinwei.zhang/models/USAD2` 显式导入，严格加载 safetensors，避开 HF 动态模块缓存缺失传递依赖的问题；沿用已验证的 `mellow_c8204d8` 环境，无需升级依赖。

用户已实测 20s 输出 `x=(1,999,384)`、`x_lengths=[999]`、`mel=(1,1998,128)`。mapper 在原始特征前加一枚有效帧均值作为全局摘要，使用母版 Mellow `384→576` projection，再仅对时间帧做相邻 4 帧均值；最后 3 帧按 3 帧平均。输出 `1+250=251` 个音频 token；完整布局为 `251 audio + 1 SEP + 256 prompt + 300 answer = 808`，prefix 为 508，无卷积或额外可训练 CLS。

其余设置与 HTSAT 母版对齐：hybrid 1,477,492 行、8 GPU × microbatch 8 × accumulation 4、3 epochs / 17,313 updates / 866 warmup、FP32、全量 base SmolLM2、mapper LR 6e-4 / LM LR 3e-4、原 AdamW/LambdaLR/GradNorm、answer-only CE、共享音频立即训练与后台复制切换，以及完整 checkpoint/resume。原路线未修改；新输出、日志、index cache、tmpfs 和 resume 身份均隔离。

GitHub 同步后，在远程登录节点提交正式训练：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_s1_usad2_small_gbs256_5090.sh \
  --usad2-model-dir /hpc_stor03/sjtu_home/jinwei.zhang/models/USAD2 \
  --stage-workers 4 \
  --output-dir "/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_usad2_small_gbs256_5090/formal_$(date +%Y%m%d_%H%M%S%N)"
```

资源为 `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`。本地新增 24 项检查及母版 18 项回归检查通过，官方文本/RNG、LR、GradNorm 与母版 AST 审计通过；本地无 PyTorch、真实权重和数据，额外 11 项 CPU tensor 检查及真实 GPU 集成训练待远程执行，不能记录为训练 PASS。正式任务内含真实来源探针、首次梯度检查及冻结 USAD2 状态不变校验。交付、可选 tensor 检查、resume 和产物路径见路线 README；现有 HTSAT 评测入口尚未接入此路线。

## CED-Small / 两次循环 MeSH checkpoint 的 MMAU / MMAR 对齐评测

现有 `run_mizar_s1_ced_small_mmau_eval_5090.sh`、`run_mizar_s1_ced_small_mmar_eval_5090.sh` 新增 `RSMOL_MIZAR_CED_EVAL_VARIANT=recursive_mesh`，默认加载 `mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_20261027_081123150934256` 的 `formal/checkpoints/model--step-17313.ckpt` 与配套 `formal/runtime.json`。未设置 variant 或使用 `base` 时仍走原普通 CED 路线。详细说明见 [MeSH CED 评测交付](code/RSmol/scripts/README_mizar_s1_ced_recursive_mesh_eval.md)。

使用独立 MeSH runner、adapter 和 Bash wrapper；原 CED Python runner、adapter、运行脚本，以及两条 CED 训练路线和共享 MeSH 实现均未修改。完整音频 checkpoint 严格覆盖 CED、mapper、LM 和 routers；启动核对训练/runtime/资产/源码身份、hidden576、20物理层/30逻辑执行、两次循环、5个临时memory slots、6个独立routers，每次真实forward只读核对固定调度与无KV cache。

原评测设置保持一致：各完整1000条、固定官方选项和prompt、fixed20、CED small + freq_merge_126、prefix383、FP32/eval/TF32关闭、argmax完整重算/无cache/最多300新tokens/首次EOS停止、原始输出及EOS保留、原官方评分与续跑身份。每项仍为 `pdgpu-5090 / 8 CPU / 32G / 1 GPU / 1 node`，沿用原容器与 `mellow_c8204d8`。

GitHub同步后在远程登录节点提交：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
RSMOL_MIZAR_CED_EVAL_VARIANT=recursive_mesh bash run_mizar_s1_ced_small_mmau_eval_5090.sh
RSMOL_MIZAR_CED_EVAL_VARIANT=recursive_mesh bash run_mizar_s1_ced_small_mmar_eval_5090.sh
```

结果分别位于上述MeSH run下的 `eval/mmau_test_mini_step17313/`、`eval/mmar_step17313/`。本地新增25项检查和原CED评测12项回归通过，18个runner函数AST、greedy_decode及生成协议一致，Python/Bash语法通过；两项真实小模型CPU检查因本地缺少Torch/Transformers跳过，真实权重加载、GPU生成与官方评分待远程作业验证。

## 2026-10-27：CED small checkpoint 的 MMAU / MMAR 对齐评测

新增两条独立的 CED-Small Mizar S1 评测入口，不改动原有 HTSAT 评测脚本：
`run_mizar_s1_ced_small_mmau_eval_5090.sh` 和 `run_mizar_s1_ced_small_mmar_eval_5090.sh`。
它们默认加载正式 checkpoint
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced_small_gbs256_5090/formal_20261026_193830617147305/formal/checkpoints/model--step-17313.ckpt`
及该 run 的 `formal/runtime.json`，使用隔离的 `evaluate_mizar_s1_ced_benchmark.py` 和
`mizar_s1_ced_eval_runtime.py`。

评测保持原 MMAU/MMAR 数据遍历、固定 choice 顺序、fixed20 音频处理、原始生成文本保存和官方 scorer 不变；仅按训练合同切换到 CED-Small 在线 FP32 encoder 与 `freq_merge_126` mapper：
`126 audio + 1 SEP + 256 prompt = 383 prefix`，`attention_mask=None`，全量重算、无 KV cache、argmax、最多300个新 token，首个 answer logit 位于382。运行：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_s1_ced_small_mmau_eval_5090.sh
bash run_mizar_s1_ced_small_mmar_eval_5090.sh
```

默认结果分别写入该 run 下的 `eval/mmau_test_mini_step17313/` 与 `eval/mmar_step17313/`，包含 `raw_generations.jsonl`、`predictions_*.json`、`evaluation_report.json` 和 `official_evaluation.txt`。入口支持 `RSMOL_MIZAR_CED_RUN_ROOT`、`RSMOL_MIZAR_CED_CHECKPOINT`、`RSMOL_MIZAR_CED_RUNTIME_CONFIG`、`RSMOL_MIZAR_CED_ROUTE_ROOT` 与对应数据集/输出目录变量覆盖路径。

每项评测提交一个 `pdgpu-5090 / 8 CPU / 32G / 1 GPU / 1 node` 作业，使用与原入口相同的容器和 `mellow_c8204d8` 环境。新增12项CPU合同/控制流测试及现有35项评测、CED路线、离线配置回归通过，Python编译、Bash语法和diff检查通过；本地没有真实权重、数据或PyTorch，真实GPU加载、1000条生成和官方评分尚需远程作业验证。

## 2026-10-27：CED small + MeSH 5+10×2+5 的隔离训练路线

新增 [MeSH CED 路线](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small/README.md)，从原 `mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh` 完整复制隔离。保留 `checkpoint-009244` 的20物理层/30逻辑层、2 loops、5 memory slots、6 routers，以及原 tokenizer/checkpoint 校验；音频侧统一为与 `run_mizar_s1_ced_small_gbs256_5090.sh` 相同的冻结 CED small、官方 `freq_merge_126` mapper 和 `126+1+256+300=683` 单音频布局。原MeSH、标准CED及非MeSH 5-10-5路线均未修改。

两条CED路线的16个音频/数据/优化文件一致，prefix/forward、共同训练合同和完整optimizer循环通过AST/配置对照；原MeSH的11个数据/staging文件、answer-only CE和checkpoint游标保持一致。MeSH保留按answer mask与非PAD共同选目标的原CE，实际tokenizer padding条件下与标准CED的ignore-PAD CE选取相同目标。正式配置仍为hybrid 1,477,492行、8 GPU × microbatch8 × accumulation4、3 epochs / 17,313 updates / 866 warmup，FP32、LM LR3e-4、mapper LR6e-4；独立输出、日志、index cache、tmpfs与resume身份。

本地新增21项stdlib测试、现有CED/离线loader/MeSH的36项回归检查通过；官方mapper类AST、文本/RNG、LR和GradNorm审计通过。Python编译与Bash语法检查另行执行。本地没有torch/torchaudio/transformers、真实权重或数据；tensor检查和真实GPU训练仍需远程执行，未登记训练PASS。

经GitHub同步后，在远程登录节点提交（只提交formal，没有smoke前置任务）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_s1_gbs256_recursive_mesh_ced_small_5090.sh \
  --ced-model-dir /hpc_stor03/sjtu_home/jinwei.zhang/models/CED_small \
  --stage-workers 4 \
  --output-dir "/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced_small_gbs256_recursive_mesh_5090/formal_$(date +%Y%m%d_%H%M%S%N)"
```

资源为 `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`。最终产物位于输出root的 `formal/checkpoints/model--epo-3.ckpt`，也保存 `model--step-17313.ckpt`。详细流程、对比边界、resume及可选tensor检查见路线README。现有HTSAT评测入口尚未接入此新CED路线。

## 2026-10-26：CED small 离线配置加载修复

远程报错停在 CED 初始化：上游 `configuration_ced.py` 的 `CedConfig.__init__` 在 outputdim=527 时，无条件调用 `cached_file("topel/ConvNeXt-Tiny-AT", "class_labels_indices.csv")`；即使权重和代码都已在本地，离线环境仍会因缺少这张外部 CSV 失败。此前仅检查本地六个资产文件没有覆盖这一隐藏依赖。

CED 隔离路线新增 `models/ced_offline.py`：复用本地 `config.json` 中完整527项 `id2label` 生成临时标签表，仅在原版配置及模型加载期间，将 CED 配置模块内的 CSV 解析指向该表，再显式将原版配置实例交给 AutoModel。完成或异常时恢复模块函数绑定并删除临时文件；不修改权重目录、HF缓存源码、全局Hub函数或训练参数。保留重复显示名称的真实索引和原始 label2id；提交前增加标签完整性检查，不需要另行下载 CSV。

23项本地检查通过，另用真实上游 CedConfig 类和官方发布的 config.json 执行 stdlib 配置回归：原错误可复现，修复后额外 Hub 标签请求为0，保留527项 id2label / 524项 label2id。该回归使用 PretrainedConfig stand-in，不加载真实权重或 tensor，远程 GPU 仍需重跑确认。经 GitHub 同步后使用下方正式提交命令的新时间戳输出目录重新开始；本次错误发生在模型初始化，无需 resume，旧目录和缓存无需删除。代码SHA变化会正常选择新 CPU index cache。详细说明见 [CED路线 README](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_ced_small/README.md)。

## 2026-10-26：Mizar S1 / CED small + 官方 mapper / GBS256 正式训练

新增独立路线 [mizar_stage1_fixed20_gbs256_3epochs_ced_small](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_ced_small/README.md)，完整复制隔离自 `mizar_stage1_fixed20_gbs256_3epochs`。音频侧替换为冻结且始终 eval 的 CED small，以及可训练的官方 `freq_merge_126` mapper；保留原始30层 SmolLM2 全量训练。CED 从 `/hpc_stor03/sjtu_home/jinwei.zhang/models/CED_small` 离线严格加载 `model.safetensors` 和目录内模型代码，不使用 ONNX。

固定20秒波形先整段重采样、计算 mel 和冻结 BN，再按1012帧切分；正确保留 segment/frequency/time 顺序，mapper 输出126个576维音频 token。新的布局为 `126 audio + 1 SEP + 256 prompt + 300 answer = 683`，prefix383；采用逐样本 dB 截断，避免在线 batch 不同响度之间相互影响。官方 mapper 结构及初始化不变，在线 FP32 hidden 与官方 FP16 hidden cache 的差异已写入路线文档。

hybrid 1,477,492行数据、fixed20读取策略、Mizar padding/answer-only CE、AdamW/LambdaLR/GradNorm、共享音频立即训练及后台复制切换、完整 checkpoint/resume 均继承母本。正式训练仍为8 GPU × microbatch8 × accumulation4 = GBS256，3 epochs / 17,313 updates / 866 warmup。原路线未修改；新路线使用独立输出、日志、index cache 和 tmpfs 目录。

经 GitHub 同步代码至远程后，从远程登录节点提交（没有 smoke 前置任务）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
bash run_mizar_s1_ced_small_gbs256_5090.sh \
  --ced-model-dir /hpc_stor03/sjtu_home/jinwei.zhang/models/CED_small \
  --stage-workers 4 \
  --output-dir "/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_ced_small_gbs256_5090/formal_$(date +%Y%m%d_%H%M%S%N)"
```

资源保持 `pdgpu-5090 / 32 CPU / 256G / 8 GPU / 1 node`。本地新路线17项检查与母本18项回归检查通过，官方源码对齐审计通过；本地无 PyTorch/CUDA、远程权重或数据，真实 tensor、权重加载及 GPU 训练仍待远程执行，不能将 CPU 结果记为训练 PASS。恢复限制、产物路径和可选 tensor 检查见上述路线 README。

## 2026-10-26: Non-MeSH 5-10-5 two-epoch Core SFT baseline

New isolated route: [mizar_stage1_fixed20_gbs256_2epochs_recursive_5_10_5_core_sft](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_2epochs_recursive_5_10_5_core_sft/README.md). It initializes the complete audio model from `model--step-17313.ckpt` in the completed non-MeSH route, restarts all optimizer/scheduler/RNG/data state, freezes HTSAT, c2l, projection, embeddings, outer physical layers, final norm and lm_head, and trains only shared physical layers 5..14. The fixed `0..14, 5..14, 15..19` schedule executes the middle ten layers twice.

The formal contract is 8 GPUs x microbatch 8 x accumulation 4, global batch 256, 2 epochs, 11,542 optimizer updates, max/min LR 5e-5/5e-6, Mizar padding with `attention_mask=None`, and answer-only CE including answer EOS while masking answer PAD. Submit from `code/RSmol`:

```bash
bash run_mizar_s1_recursive_5_10_5_core_sft_gbs256_5090.sh --stage-workers 4 --output-dir "/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_recursive_5_10_5_core_sft_gbs256_5090/formal_$(date +%Y%m%d_%H%M%S%N)"
```

# RSM_bridge：Recursive SmolLM / Audio MeSH 项目交接

## 2026-10-26：非 MeSH 5+10×2+5 checkpoint 的 MMAU / MMAR 官方评测

两个现有评测入口新增 `RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_5_10_5`，默认选择训练路线 `mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5`，加载以下 run 的 `formal/checkpoints/model--step-17313.ckpt` 和 `formal/runtime.json`：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs256_recursive_5_10_5_5090/formal_20261025_160348996763174
```

评测 adapter 按 route 选择 `recursive_model_5_10_5.py`，保留 checkpoint/runtime、训练源码 SHA、原始组件资产、词表和完整 state_dict 严格校验。完整音频权重加载后，再执行该训练路线真实的 `validate_loaded_model`：验证 30 logical / 20 独立 physical / middle-only 2 loops，以及参数和 buffer 中没有 router、memory-slot 或 MeSH 状态。MeSH 分支继续使用自己的实现及 5 memory slots / 6 routers 审计。

经 GitHub 同步到远程后，在 `code/RSmol/` 直接提交两个完整评测作业：

```bash
RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_5_10_5 bash run_mizar_s1_mmau_eval_5090.sh
RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_5_10_5 bash run_mizar_s1_mmar_eval_5090.sh
```

每个作业使用 `pdgpu-5090 / -c 8 -m 32G -g 1 -n 1`。两项评测共用此前的 fixed20 在线音频、`129+129+1+256` prefix、固定 answer 起点 515、FP32、可见 padding / `attention_mask=None`、无 KV cache 的确定性 argmax、EOS 停止和最多 300 new tokens。完整生成保留 EOS，不截取、不 trim、不提取选项，只交给各自官方 scorer；不执行额外 rescore，也不增加 smoke 前置门槛。

结果分别写到上述 run 下的 `eval/mmau_test_mini_step17313/` 和 `eval/mmar_step17313/`，包含 `raw_generations.jsonl`、`evaluation_report.json` 和 `official_evaluation.txt`。本地 CPU 验证覆盖真实训练审计函数调用、错误模型状态拒绝、checkpoint 合同，以及两个 Bash 入口的四种 variant 与资源参数；远程真实权重加载和 GPU 生成仍由评测作业验证。

## 2026-10-26：Mizar S1 / 5-10x4-5 MeSH 因 OOM 调整为 GBS128

现有隔离路线 [mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_5_10x4_5](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_5_10x4_5/README.md) 在远程 GBS256 运行中发生 OOM，按用户要求改为 **8 GPU × microbatch 4 × accumulation 4 = GBS128**。减半 microbatch 以降低单次前向/反向激活显存；仅减半 accumulation 不能降低原 microbatch 的激活峰值。总显存还包含参数与优化器状态，不能保证总峰值减半。

文本初始化仍为 `stage4_5_10x4_5_mesh/formal_2epochs_18488steps_20261007_004959_3090_v1/checkpoint-018488`，4 loops / 7 memory slots；HTSAT、fixed20、数据、815-token 序列、FP32、answer-only loss、AdamW 各组 LR 和 GradNorm 均保留。3 epochs 重新计算为 **11,542 updates/epoch、34,626 total、1,731 warmup**，每 epoch 仍丢弃 116 行。保存步骤和训练结束校验同步使用新总步数。

目录和提交脚本保留历史 `gbs256` 文件名；runtime/checkpoint route 已改为 `htsat_mizar_s1_fixed20_gbs128_recursive_mesh_5_10x4_5_v1`，输出/日志改为 GBS128。提交脚本同步远程实际资源 `pdgpu-3090 / 64 CPU / 256G / 8 GPU`，并缩短 job 名以满足 60 位上限。经 GitHub 同步后，在 `code/RSmol/` 执行：

```bash
bash run_mizar_s1_gbs256_recursive_mesh_5_10x4_5_5090.sh --stage-workers 4
```

默认写入新的 `outputs/RSmol/mizar_s1_htsat_gbs128_recursive_mesh_5_10x4_5_3090/formal_<时间戳>/`，从指定文本 checkpoint 重新初始化，不使用 OOM 任务的音频 checkpoint resume。真实 GPU 显存和训练仍需远程运行确认。

## 2026-10-27：GBS128 5-10x4-5 MeSH checkpoint 的 MMAU / MMAR 官方评测

已将两个既有 Mizar S1 官方评测入口扩展为独立的
`RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_mesh_gbs128` 变体。原有的
`gbs32`、`gbs256`、`recursive_mesh` 和 `recursive_5_10_5` 变体保持不变。

新变体固定选择：

```text
checkpoint:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs128_recursive_mesh_5_10x4_5_3090/formal_20261026_003638413364331/formal/checkpoints/model--step-34626.ckpt

runtime:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs128_recursive_mesh_5_10x4_5_3090/formal_20261026_003638413364331/formal/runtime.json

route:
mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_5_10x4_5

step / geometry:
34626 / 8,4,4
```

推理和评分协议保持原评测实现：fixed20 音频、`129+129+1+256` prefix、
`attention_mask=None`、FP32、关闭 TF32、纯 argmax、`use_cache=False`、
最多 300 个新 token、保留 EOS，以及官方 MMAU/MMAR scorer。x4 loader 额外
校验 50 logical / 20 physical / 4 loops / 7 memory slots / 10 routers、
router 独立对象、瞬时 MeSH memory、strict state_dict、tokenizer 和训练
contract。GBS128 的训练 geometry 只用于 checkpoint 身份校验，不改变推理
batch 或评分设置。

远程同步后，在 `code/RSmol/` 分别提交两个独立的单卡评测作业：

```bash
RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_mesh_gbs128 \
bash run_mizar_s1_mmau_eval_5090.sh

RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_mesh_gbs128 \
bash run_mizar_s1_mmar_eval_5090.sh
```

结果分别写入：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs128_recursive_mesh_5_10x4_5_3090/formal_20261026_003638413364331/eval/mmau_test_mini_step34626/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs128_recursive_mesh_5_10x4_5_3090/formal_20261026_003638413364331/eval/mmar_step34626/
```

两项评测继续提交到 `pdgpu-5090` 的单 GPU、8 CPU、32G 作业；输出目录
与旧 step-17313 结果隔离。评测链路本地 CPU 合同测试共 23 项通过，真实
checkpoint 加载、GPU 推理和官方评分仍需远程执行确认。

## 2026-10-25：Mizar S1 / GBS256 非 MeSH 5+10×2+5 文本初始化消融

新增隔离路线 [mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5/README.md)。它从已修复的 Mizar MeSH GBS256 路线复制，只把文本模型初始化替换为远程 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10_5/formal-epoch2-continue-20260902_184936/checkpoint-step-009244
```

该 checkpoint 使用 `code/RSmol/recursive_model_5_10_5.py` 的非 MeSH 实现：20 个独立物理层，逻辑执行为 `0..14, 5..14, 15..19`，即固定 `5+10×2+5`。loader 显式导入该类，不依赖全局 AutoModel 注册，并拒绝 router、memory-slot 或 MeSH 参数/缓冲区。文本权重只作为初始化载入；optimizer、scheduler、RNG、数据游标和音频侧模块均从新的 Mizar S1 GBS256 训练开始。

除文本模型加载、模型审计和路线身份外，数据 manifest、在线 fixed20、HTSAT、`129+129+1+256+300` 序列、Mizar padding/`attention_mask=None`、answer-only rank-local CE、AdamW/LambdaLR/GradNorm、后台 staging、checkpoint 与 resume 合同都保持修复后的 MeSH 母本一致。CPU 对齐审计已通过，母本训练/数据/优化文件逐字节一致；本地没有远程权重、数据或 CUDA，因此真实 GPU 加载和训练仍需远程执行。

远程同步后，先可运行 tokenizer/config CPU 检查，再从 `code/RSmol/` 提交正式训练：

```bash
bash run_mizar_s1_gbs256_recursive_5_10_5_5090.sh \
  --stage-workers 4 \
  --output-dir "/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs256_recursive_5_10_5_5090/formal_$(date +%Y%m%d_%H%M%S%N)"
```

## 2026-10-25：Mizar S1 / GBS256 MeSH tokenizer 审计修正

隔离路线 [mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh/README.md) 仅替换 GBS256 母本的文本模型初始化，加载既有 MeSH 文本 `checkpoint-009244`。用户远程 CPU 检查确认：canonical SmolLM2 和该 checkpoint 的完整词表及 token ID 一致，词表 SHA256 均为 `d59adeae1bb1c383e51bcf30fd8ad05a2b82f7e752f72106f0f94c324cdb44b6`；执行 Mizar 的 `add_special_tokens({"pad_token": "!"})` 返回 1，但词表大小不变，并与模型配置一致。此前将返回值误当作新增词表行数的审计已修正；现在检查实际词表大小和 `!` ID 前后不变、checkpoint `config.vocab_size` 及加载后的 embedding 行数。源 tokenizer 的 EOS-as-PAD 元数据由原 Mizar 调用覆盖。

本次只修审计及启动日志，不扩 embedding。固定 padding、`attention_mask=None`、answer-only loss、数据、优化器和正式训练步数保持原路线实现。正式提交入口为 `code/RSmol/run_mizar_s1_gbs256_recursive_mesh_5090.sh`，8 GPU × microbatch 8 × accumulation 4，3 epochs / 17,313 updates；使用新输出目录重新提交。本地 MeSH 审计 13 项、GBS256 母本 7 项、共享读取/后台 staging 11 项，共 31 项 CPU 测试通过。远程 tokenizer CPU 检查已确认兼容，真实 GPU 加载及训练仍待执行，不能把 CPU 结果记为训练 PASS。

## 2026-10-24：扩展 Mizar S1 音频范围后的完整 CPU 审计

当前数据准备重新从原始 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s1.json` 出发，**MusicCaps 和 SpeechCraft train-other-500 均纳入使用范围**。hybrid manifest 现已接入 GBS256 训练入口；旧的 `s1_stage1_filtered.json` 和旧审计 TSV 不再用于该路线，下面历史段落保留旧实验记录。

新增 `code/RSmol/scripts/mizar_s1_audio_mapping_s2_hybrid.json`，保留既有各来源映射。AudioMCQ AudioCaps 继续用 `audiocaps_v2` CSV 校验 YouTube ID/start-time，优先复用原 `audiocaps_v2` 文件，只在缺失时查补充 `data/AudioCaps`。MusicCaps 继续通过 `data/AudioMCQ/audio_mapping.s2.jsonl` 的精确原始 key 和实际文件名查 `data/MusicCaps`。SpeechCraft 三个 split 改为精确相对路径映射：

- `train-clean-100` → `/hpc_stor03/public/shared/data/tts/LibriTTS/train-clean-100`。
- `train-clean-360` → `/hpc_stor03/public/shared/data/tts/LibriTTS/train-clean-360`。
- `train-other-500` → `/hpc_stor03/sjtu_home/jinwei.zhang/data/SpeechCraft/libritts_r_audios/train-other-500`，使用从学长 S2 传输、已解压的 LibriTTS-R。

clean100/360 使用原始 LibriTTS、other500 使用 LibriTTS-R，是用户选择的混合音频版本；路径存在性审计不能证明两种版本的波形或音质相同。新审计参数 `--require-all-sources` 将所有来源的缺失、歧义和无法映射都正常报错，不再豁免 MusicCaps/other500；不加该参数仍兼容旧策略。新增 `speechcraft_by_split` 统计，保留 `resolved_paths.tsv`、按真实路径去重的 `unique_files.tsv`、文件总字节数及容量检查；对重复引用复用文件大小检查，减少共享文件系统请求。脚本拒绝写入非空审计目录。

GitHub 同步后，在远程登录节点执行（不需要 GPU 或额外 Python 包）：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
audit_dir="/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_audio_audit_s2_hybrid_$(date +%Y%m%d_%H%M%S)"
audit_log="${audit_dir}.log"
if python -u scripts/audit_mizar_s1_raw_audio.py \
  --manifest /hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s1.json \
  --mapping-json scripts/mizar_s1_audio_mapping_s2_hybrid.json \
  --output-dir "$audit_dir" \
  --require-all-sources \
  --canonicalize-resolved-paths \
  --max-unique-audio-gib 256 \
  --progress-every 100000 >"$audit_log" 2>&1; then
  audit_status=0
else
  audit_status=$?
fi
echo "audit_exit=$audit_status"
echo "audit_dir=$audit_dir"
echo "audit_log=$audit_log"
if [ -f "$audit_dir/summary.json" ]; then
  python -c 'import json,sys; d=json.load(open(sys.argv[1])); k=("counts","source_status","speechcraft_by_split","method_rows","unique_resolved_files","unique_resolved_audio_gib","capacity_check"); print(json.dumps({x:d.get(x) for x in k},ensure_ascii=False,indent=2))' "$audit_dir/summary.json"
else
  tail -n 40 "$audit_log"
fi
```

本命令只核对路径和文件大小，不解码、不复制音频、不生成过滤 manifest。退出码 2 表示还有待处理数据问题，3 表示唯一音频总大小超过 256 GiB；两者仍会写出审计报告。唯一大小按真实路径去重，不做全库内容哈希，不能识别任意不同路径下的相同波形；AudioCaps 两来源复用原文件由优先映射保证。后续过滤如使用现有 `filter_mizar_s1_manifest.py`，必须显式保留 MusicCaps 与 other500（`--keep-musiccaps --keep-train-other-500`），并使用新的输出文件名；本次尚未执行过滤。新增混合映射、已有 AudioCaps/S2 映射共 20 项本地 CPU 测试通过；远程完整数据审计待用户执行。

## 2026-10-25：Mizar S1 / hybrid GBS256 checkpoint 的 MMAU / MMAR 官方评测

`code/RSmol/run_mizar_s1_mmau_eval_5090.sh` 和 `code/RSmol/run_mizar_s1_mmar_eval_5090.sh` 都支持 `RSMOL_MIZAR_S1_EVAL_VARIANT=gbs256`，默认仍为 GBS32。GBS256 自动选择 `mizar_stage1_fixed20_gbs256_3epochs`、`formal_hybrid_gbs256_v1/formal/runtime.json` 和 `model--step-17313.ckpt`，校验训练几何 `8×8×4` 及累积训练的 loss 标识。checkpoint/runtime 合同、源码 SHA、组件资产和模型 strict loading 校验继续执行；不要求训练 staging 目录仍存在。

经 GitHub 同步到远程后，在 `code/RSmol/` 执行：

```bash
RSMOL_MIZAR_S1_EVAL_VARIANT=gbs256 bash run_mizar_s1_mmau_eval_5090.sh
```

同一路线的 MMAR 评测提交：

```bash
RSMOL_MIZAR_S1_EVAL_VARIANT=gbs256 bash run_mizar_s1_mmar_eval_5090.sh
```

两项评测均为单卡、完整 1,000 行、确定性 greedy、EOS 停止且最多 300 new tokens；音频读取/重采样/fixed20 和 `129+129+1+256` prefix 与选中训练路线一致。完整生成原样交给各自官方 scorer，不做标签截取或文本预处理。默认结果分别位于：

- MMAU：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs256_5090/formal_hybrid_gbs256_v1/eval/mmau_test_mini_step17313/`。
- MMAR：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs256_5090/formal_hybrid_gbs256_v1/eval/mmar_step17313/`。

本次两项结果均以各自目录中的 `evaluation_report.json` 和 `official_evaluation.txt` 为准；`raw_generations.jsonl` 只作为生成审计，不执行额外标签重评分。实现经本地 CPU 合同和两种 variant 的 Bash 提交参数模拟验证，真实 checkpoint 加载及 GPU 推理仍需远程作业验证。

## 2026-10-25：Mizar S1 / recursive MeSH GBS256 checkpoint 的 MMAU / MMAR 官方评测

现已将 recursive MeSH route 接入同一官方评测器。使用 `RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_mesh` 时，两个入口自动选择 route `mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh`、step `17313` 的 checkpoint/runtime，以及独立输出目录。加载时额外校验 recursive route contract、`recursive_model_5_10x2_5_mesh.py` 源码 SHA、文本 checkpoint config/tokenizer 文件、30 logical / 20 physical / 2 loop / 5 memory slot / 6 router 参数审计和 strict state_dict。

远程同步后提交：

```bash
RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_mesh bash run_mizar_s1_mmau_eval_5090.sh
RSMOL_MIZAR_S1_EVAL_VARIANT=recursive_mesh bash run_mizar_s1_mmar_eval_5090.sh
```

recursive MeSH 与普通 GBS256 评测共用 fixed20 音频、`129+129+1+256+300` 序列、FP32、`attention_mask=None`、纯 argmax greedy、最多 300 new tokens 和各自官方 scorer；差异只在文本 decoder route。默认输出为：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs256_recursive_mesh_5090/formal_recursive_mesh_padfix_20261025_003124507033014/eval/mmau_test_mini_step17313/
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs256_recursive_mesh_5090/formal_recursive_mesh_padfix_20261025_003124507033014/eval/mmar_step17313/
```

## 2026-10-23：独立的 Mizar Stage 1 / GBS256 消融线

新增隔离副本 [mizar_stage1_fixed20_gbs256_3epochs](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_gbs256_3epochs/README.md) 和提交入口 [run_mizar_s1_gbs256_5090.sh](code/RSmol/run_mizar_s1_gbs256_5090.sh)。它保留 GBS32 路线的 HTSAT + c2l + projection + SmolLM2、固定20在线音频、已过滤的 1,311,334 行数据及 Mizar Stage 1 优化设置；改为 8 GPU × microbatch 8 × accumulation 4，GBS256。原 GBS32 路线和 checkpoint 合同不变。

每 epoch **5,122** 次 optimizer update，3 epochs 共 **15,366** 次，5% warmup 为 **768** 次；每 epoch 消耗 1,311,232 行、丢弃 102 行。用户反馈三次未能启动后，GBS256 已改为：提交前在登录节点用标准库准备/复用 metadata 与去重文件索引；GPU 作业直接读原始共享音频开始 formal，同时默认 4 线程后台复制；全部复制完成后，在 optimizer update 边界八卡 MIN all-reduce 确认并切换到本地音频。取消预拷贝和跨 epoch staging 水位等待；不做 smoke。原数据、在线 fixed20、优化器/累积/LR/GradNorm 配方不变。

远程 GitHub 同步后，在 code/RSmol/ 提交：

~~~bash
bash run_mizar_s1_gbs256_5090.sh \
  --stage-workers 4 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_gbs256_5090/formal_sharedstart_v2
~~~

首次 CPU 索引扫描可能耗时数分钟，此时还未申请 GPU；默认共享缓存为 `outputs/RSmol/mizar_s1_htsat_gbs256_5090/index_cache/<signature>/`，同代码/manifest/TSV 的重试直接复用。远程曾因旧版路径/大小/mtime 整体比较而报输入身份不一致；现改用 schema 2 的大小与内容 SHA256，时间戳和内容相同的路径别名不使校验失败，真实内容变化则列出具体输入、预期/当前路径、大小及 SHA256。新版本在申请 GPU 前自动建立新的 CPU 索引，不需删除旧缓存；GPU 启动仅校验两个 metadata 输入，不重扫音频。模型与权重加载仍需时间；共享读取期间训练与后台复制竞争带宽，不能据此保证平台不终止任务。日志 `AUDIO_READ_SWITCH` 与 metrics 的 `audio_read_mode`/`local_switch_step` 记录切换。本机没有 PyTorch/CUDA 与真实数据，验证仅限 CPU/stdlib、并发与脚本模拟。改前 GBS256 checkpoint 因代码 SHA 改变不能直接 resume；GBS32 checkpoint 也不能使用。

## 2026-10-21：HTSAT 架构采用 Mizar Stage 1，8×4×1，3 epochs

当前新增隔离路线 [mizar_stage1_fixed20_3epochs](code/RSmol/mellow_official_training_c8204d8_adamw_cosine/mizar_stage1_fixed20_3epochs/README.md)，从用户指定的 `reasonaqa_global_batch256_lr_ablation_5epochs` 保留 HTSAT + c2l + residual projection + 完整 SmolLM2 架构，移植官方 Mizar S1 的文本、分词、answer-only rank-local CE、AdamW 分组、5% warmup/cosine 和 GradNormTracker。既有 ReasonAQA 路线不改动。

固定使用远程 `/hpc_stor03/sjtu_home/jinwei.zhang/data/Mizar/s1_stage1_filtered.json` 的 **1,311,334** 行，通过已有审计 TSV 的原始字段/路径映射；保留计算节点 staging 原始音频后在线解码。单文件 fixed20 中心裁剪/右补零后拆成两个 10 秒；HTSAT 各输出 129 tokens，两段之间去掉 SEP，最终 `audio[258] → SEP[1] → prompt[256] → answer[300]`，prefix 515、全序列 815。MusicCaps、SpeechCraft train-other-500 已过滤；SpeechCraft 使用原始 LibriTTS clean100/360。

用户最新确定为 **8 GPUs × microbatch 4 × accumulation 1 = GBS32**；3 epochs 共 **122,937** 次更新，warmup **6,147** 次。按用户要求直接 formal，不要求 smoke PASS 报告，也不自动先跑 smoke；默认模式已改为 formal。远程同步代码后，在 `code/RSmol/` 执行：

```bash
bash run_mizar_s1_5090.sh --mode formal \
  --stage-start-steps 512 --stage-workers 16 \
  --output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mizar_s1_htsat_5090/formal_async_v1
```

启动仍核对本次配置、数据映射、权重身份和 staging 就绪状态；不读取或比较历史 smoke 报告。checkpoint 恢复、输出文件和详细配方见新路线 README。官方 CED 的 126 个音频 tokens、缓存特征与这里的 HTSAT/在线解码有明确差异；8×4 和官方 4×8 保持 GBS32，但不保证相同参数轨迹。

远程 8 项小型张量检查已由用户确认通过（PyTorch 2.11.0+cu128 / CUDA 12.8，8 卡可见），按用户要求注释掉自动执行入口，保留手动诊断脚本；8 次真实 optimizer update 的端到端 smoke 仅在显式指定 `--mode smoke` 时运行。staging 只映射、检查容量/文件大小、复制原始音频字节，不解码或预处理。每来源 1 行前向探针和训练批次都在 trainer 启动后在线解码；formal 最终复制全部保留行引用的文件。

目前改为按实际训练顺序后台 staging：第 1 epoch 的私有 shuffle、八个连续 rank 分片决定文件首次使用的 batch，先准备前 **512 个 global steps** 与来源探针的音频，再启动真实训练，同时后台继续复制全量文件。用 `--stage-start-steps N` / `--stage-workers N` 调整启动门槛和线程数，日志给出 128/256/512/1024/2048 等档位的实际去重文件数/字节数。文件先写 `.partial`，检查大小后原子发布；训练在取下一批前检查八卡共同就绪状态，追上后台时等待，复制失败/进程退出/心跳或等待超时则报错。全量完成后后续 epoch 直接复用；resume 则按 checkpoint 的 epoch/batch 游标安排复制优先级。启动前仍需建立完整 metadata 索引，全量音频仍约 **333,510 文件 / 173.48 GiB**，没有额外完整归档副本。

远程 `smoke_v2` 曾被错误的 PAD=0 预检阻断，修正 PAD=17 / EOS=SEP=0 后用户确认 `smoke_v3` 的 8 次真实更新已 PASS。formal 随后在全量复制至约 215,040/333,510 文件时无 traceback 中止，GPU 空闲回收是用户的经验判断，尚无平台退出原因证明。本次采用后台 staging 后直接开始正式训练，无需重跑 smoke；原有 8 项小型张量测试仍不会自动执行。

后台 staging 实现时本地标准库单元验证共 **33 项通过**；本次移除 smoke 门槛后重新通过路线与后台 staging 的 **22 项测试**，验证不提供 smoke 报告即可生成完整 formal 配置，以及 formal 启动/失败清理流程。其他覆盖包括跨预拷贝边界等待、后续 epoch 等待全量、复制故障、死进程、心跳/等待超时、原子发布、八卡分片与 resume 优先级；此前已按官方源码比较文本/随机状态 1,344 次、tokenizer 参数 8 次、完整 LR 曲线 122,938 个位置与 GradNorm 标量策略 10,000 次。后台 staging 版本的真实 8 卡训练尚待远程执行：本地没有 PyTorch、权重、数据或 CUDA，不能将上述检查当作 GPU 训练通过。现有统一 evaluator 尚未接入该路线。

## 2026-10-20：LR10 路线复制出的 30-epoch、max_lr=4e-5 训练线

新增隔离路线 `code/RSmol/mellow_official_training_c8204d8_adamw_cosine/reasonaqa_global_batch256_lr_ablation_30epochs/`，完整复制自 `reasonaqa_global_batch256_lr_ablation_10epochs/`。保留其数据/固定 padding/因果注意力、随机第二音频槽、HTSAT eval/no_grad、global clip 0.5、GBS256、AdamW、FP32 与其他实现；训练 horizon 改为 30 epochs，提交 max_lr=4e-5，min_lr 自动为 4e-6。新 route、runtime、checkpoint、job 和输出目录均与 LR10 隔离。

远端 GitHub 同步后，在 `code/RSmol/` 正式提交（不需要 smoke）：

```bash
bash run_mellow_official_reasonaqa_gbs256_lr_ablation_30epochs_5090.sh --max-lr 4e-5
```

数据仍为 968,059 条时预期约 3,781 updates/epoch、113,430 total updates 和 5,672 warmup updates；训练器会按实际数据重新计算。新路线 route_variant 为 `lr_ablation_30epochs_htsat_frozen_global_clip`，runtime 为 `runtime_30epochs.yaml`，最终 checkpoint 为 `model--epo-30.ckpt`。只允许从本路线、相同 LR 和 30-epoch horizon 的 checkpoint resume。当前专用训练评测链路尚未登记这个 30-epoch route；训练线交付不包含评测适配。实际训练仍需检查远端 job log 和 checkpoint 审计结果。

## 2026-10-18：10-epoch LR 消融重新以完整 LR5 代码为母本

按用户最新确认，重新完整复制 `reasonaqa_global_batch256_lr_ablation_5epochs` 到 `reasonaqa_global_batch256_lr_ablation_10epochs`。本节覆盖下方 2026-10-17 关于此入口仍基于 formal30 compact 文本的描述。训练差异仅三项：10 epochs；采用 `htsat_frozen_5epochs` 的 HTSAT eval/no_grad 实现（c2l、projection 可训练）；采用 `global_clip_5epochs` 的全局 L2 硬裁剪 0.5 及配套保存/恢复处理。目录、job、输出路径和路线标识作相应隔离。

数据集、collate、decoder 保留 LR5 原文件：260 audio + 129 prompt + 250 answer 固定布局，分词前追加 EOS，保留原截断和 padding；传给 LM 的 `attention_mask=None`，保留因果掩码，prompt PAD 与 answer PAD 不额外做 attention 屏蔽，answer PAD 不计 loss。单音频空槽仍随机填充。GBS256、FP32、seed 1234、AdamW、global-token loss、5% warmup/cosine、显式 max LR 和 `min_lr=0.1*max_lr` 均保持母本。

经 GitHub 同步后，在远端 `code/RSmol/` 提交正式训练：

```bash
bash run_mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090.sh --max-lr 1e-3
```

新的路线标识为 `lr_ablation_10epochs_htsat_frozen_global_clip`，默认 run 目录前缀为 `formal_10epochs_lr5_frozen_clip_maxlr_`。每次独立 staging 并在退出时清理，不比较旧节点或已删除的 staging 路径；resume 只接受本新路线同 LR、同 10-epoch schedule 的完整 checkpoint。上一轮额外评测改动已撤回，当前统一 evaluator 仍是旧 compact 路线合同，尚未适配此次重建的 checkpoint。具体实现与模板见新路线 README；本地验证与远程实际训练分开记录。

远端首次启动在 staging 路径检查时退出，尚未复制音频或开始训练：启动脚本使用了 `...gbs256_lr10_...`，而完整复制的 staging 工具要求 `...gbs256_lr_` 前缀。已将启动路径修正为 `/dev/shm/mellow_adamw_cosine_reasonaqa_gbs256_lr_10epochs_frozen_clip_<run-id>`，工具本身及训练配置未改。同步后用原 max LR 和新输出目录重新提交，无需 resume。

本地现为 8 项复制/合同检查通过，新增用实际 staging 路径校验函数验证 runner 目录名，覆盖不同 run ID 并复现旧前缀拒绝；Python 与两份 Bash 脚本语法检查、提交参数模拟及 checkpoint 审计样例检查通过。数据集和 decoder 为保留原文件字节一致性，未清理其母本自带行尾空格。未执行 smoke 或远程训练，本机没有 PyTorch、权重和数据。

## 2026-10-18：两套音频评分均使用完整模型输出

更新统一评测入口 `code/RSmol/submit_mellow_formal30_eval_5090.sh` 对应实现：去掉官方 scorer 输入前删除 `a)` 至 `j)` 的预处理，官方 scorer 与选项前缀评分现在均直接接收同一份完整 `generated_text`，保留标签、括号、大小写和前后空白。前缀评分仍执行 `prediction.split(')')[0].lower()`，不额外 trim；官方脚本自身逻辑保持原样。checkpoint 审计、生成与第二音频槽复用合同保持不变。协议与默认输出目录升为 `eval_mellow_unified_v5`，避免与旧去标签评分结果混写；原提交命令继续适用，显式 `--output-dir` 应选择新目录。

Epoch-16 静音第二槽提交 wrapper 从 CRLF 的 `checkpoints.tsv` 读取别名路径时，Bash 会把行末 `\r` 保留进路径，导致存在的 checkpoint 被报告为不存在。wrapper 现清理该行尾字符，模拟测试改为 CRLF 别名表并验证三个别名均能提交 MMAU/MMAR；旧 v5 wrapper 和别名表不受影响。同步此修复后重提三模型命令。

Epoch-16 静音评测启动阶段移除全量音频预扫描：不再逐个 `stat`/哈希 1,000 个 WAV，也不再完整读取 MMAU parquet 求 SHA-256；metadata 与 scorer 的哈希/语义校验仍保留。音频在样本实际处理时按需解码并记录 waveform hash，MMAR 使用隔离入口内的轻量 artifact audit，旧共享 evaluator 未修改。checkpoint 完整加载后不再额外顺序读取整个文件计算 SHA-256，身份记录改用文件大小和修改时间。新协议与默认输出目录升为 v2，避免与包含全量音频哈希的旧身份文件冲突。重同步后使用原三条 `both` 提交命令即可。

## 2026-10-17：统一 Mellow 评测支持 10-epoch LR 消融 checkpoint

更新 `code/RSmol/mellow_formal30_eval/` 与 `submit_mellow_formal30_eval_5090.sh`：除既有 formal30 checkpoint 外，可显式传入 `run_mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090.sh` 产出的任意 1–10 epoch SmolLM2 checkpoint。评测器按 `route_variant` 选择隔离模型实现，验证 GBS256、训练策略、checkpoint 与 `runtime_10epochs.yaml` 的任意 max LR 和 `min_lr=0.1*max_lr` 一致；staging 和节点信息不作为评测门槛。统一评测输入现将第一音频 waveform 同时传入两个音频槽，各槽仍独立执行模型编码；协议和输出目录升为 v4，旧静音槽评测结果不会被续写。

远端同步代码后，在 `code/RSmol/` 提交 MMAU test-mini：

```bash
bash submit_mellow_formal30_eval_5090.sh mmau_test_mini \
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090/<run-root>/checkpoints/<job-dir>/model--epo-10.ckpt \
  --runtime-config /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090/<run-root>/runtime_10epochs.yaml
```

将 checkpoint 文件名替换为任意已保存 epoch。评测 README 见 `code/RSmol/mellow_formal30_eval/README.md`；本地合同回归测试通过后，远端权重加载和实际评分仍以正式作业为准。

## 2026-10-17：formal30 基础上的 10-epoch 学习率消融

新增独立路线 `code/RSmol/mellow_official_training_c8204d8_adamw_cosine/reasonaqa_global_batch256_lr_ablation_10epochs/` 和入口 `code/RSmol/run_mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090.sh`。母本是 `run_mellow_official_reasonaqa_gbs256_formal30_5090.sh` 对应的 formal30 实现；保留其 GBS256、FP32、AdamW、5% warmup/cosine、全局裁剪 0.5、compact 文本/EOS/padding/mask/loss、HTSAT 冻结和资源配置，仅改为 10 epochs、显式 `--max-lr`（`min_lr=0.1*max_lr`），以及单音频样本按历史 LR 消融路线随机填充第二音频槽。原 formal30 与 5-epoch 路线未修改。

代码经 GitHub 同步到远端 `code/RSmol/` 后提交：

```bash
bash run_mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090.sh --max-lr 1e-3
```

不同学习率使用独立输出根目录和 job；本地已加入静态合同测试，远程权重、staging 和正式训练结果仍需以作业日志与 `model--epo-10.ckpt` 审计为准。

## 2026-10-17：三条 formal30 训练线的统一 MMAU / MMAR 评测

新增隔离目录 `code/RSmol/mellow_formal30_eval/` 与入口 `code/RSmol/submit_mellow_formal30_eval_5090.sh`，仅用于本次 SmolLM2、5-10×2-5 MeSH、5-10×4-5 MeSH 的完整 30-epoch 音频 checkpoint。用户确认 SmolLM2 已完成并提供其最终路径；x2/x4 路径是用户指定的预期最终产物，提交前仍需实际存在。三种 checkpoint 别名和路径记录在新目录 `checkpoints.tsv`。

统一合同：FP32、关闭 autocast/TF32、单 GPU / batch 1、第二音频槽为零 waveform 且独立编码、260-token 双槽音频 prefix、问题和选项正文保持原始大小写、按原顺序添加小写 `a)` 至 `j)`（按实际选项数截取）。直接调用 formal30 的 prompt 分词方法，最多 129 tokens、强制保留最终 EOS、不补齐 prompt，EOS 后立即生成答案。MMAU 和 MMAR **均最多生成 300 tokens**，固定 top-p 0.8 过滤后 argmax、temperature 1、use_cache=False。MMAU 优先使用 `<id>.wav`，缺失时按既有 evaluator 规则回退 parquet 内嵌音频，并按样本 ID 固定种子裁剪；MMAR 沿用首 10 秒/短音频补零。

每个任务完整 1000 条，并同时输出首个 `)` 前标签分数和官方 scorer 分数；前者使用原始生成，不额外 trim，后者只去掉开头 `a)` 至 `j)` 标签再运行官方脚本。记录原始生成、prompt token IDs、输入音频片段 hash、完整分母、checkpoint 和评测身份。训练 staging 路径、节点/PID 不参加启动检查。三种架构仅切换加载 route，训练实现及旧 evaluator 未改动。

在远端 `code/RSmol/` 同步代码后直接提交正式评测，不要求 smoke；每条命令各提交 MMAU、MMAR 两个单卡作业，资源固定 `pdgpu-5090 -c 8 -m 32G -g 1 -n 1`：

```bash
bash submit_mellow_formal30_eval_5090.sh both smollm2
bash submit_mellow_formal30_eval_5090.sh both mesh_x2
bash submit_mellow_formal30_eval_5090.sh both mesh_x4
```

默认输出为各训练 run root 下 `eval_formal30_unified_v1/<task>/<checkpoint-job>/model--epo-30/full/`。详情和结果核对命令见 `code/RSmol/mellow_formal30_eval/README.md`。`compare.py` 会拒绝协议、实际 prompt token/音频片段、环境、非架构 LM 配置不一致的三模型结果。本地仅验证 dependency-light 测试、语法和 mock 提交，远端权重、FP32 CUDA 推理、完整 scorer 执行仍待实际作业验证；不能把实现已存在当作评测成功。下方历史 evaluator 和“formal30 尚未实现评测”描述为当时状态。

## 2026-10-15：formal30 的 5-10×2-5 MeSH 文本骨干对比线

新增隔离路线 `code/RSmol/mellow_official_training_c8204d8_adamw_cosine/reasonaqa_global_batch256_formal_30epochs_5_10x2_5_mesh/`，母本是当前 `run_mellow_official_reasonaqa_gbs256_formal30_5090.sh` 对应的 formal30。仅把文本骨干换成 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x2_5_mesh/formal_round2_lr2e-4_2e-5_resume5000_20260908/checkpoint-009244` 的文本权重；音频模型、canonical SmolLM2 tokenizer、260 位前缀、文本拼接/mask/answer-EOS loss、GBS256、30 epochs、FP32、AdamW、`4e-5 → 4e-6`、5% warmup/cosine 和全局硬裁剪 0.5 保持基准合同。旧路线和共享递归实现未改动。

按用户要求直接准备正式训练，不新增或运行 smoke。经 GitHub 同步后，从远端 `code/RSmol/` 提交：

```bash
bash run_mellow_official_reasonaqa_gbs256_formal30_5_10x2_5_mesh_5090.sh
```

同一 `pdgpu-5090` 资源/容器与 `mellow_c8204d8` 环境，独立输出根目录 `outputs/RSmol/mellow_official_reasonaqa_gbs256_formal30_5_10x2_5_mesh_5090/`。启动校验源码/配置等价、tokenizer 兼容、完整 FP32 文本加载和音频初值/CPU RNG 精确对齐，记录权重/代码/数据/环境身份并拒绝跨路线 resume。cache/attention 使用基准实际设置，不直接沿用旧 adapter。详细提交、输出与恢复限制见新路线 README。

首次远端提交 staging 已 PASS，随后因原 SmolLM2 wrapper 的固化字节哈希不符而在生成配置前退出，尚未训练。已把该检查收窄：核心训练 Python、配置生成和 staging 实现用 AST 校验；wrapper、注释/格式及未使用模块的字节差异仅记录到 `provenance_only_changes`。源码检查提前到 staging 前。身份比较保留实际训练代码、权重、tokenizer 和软件/精度设置，排除节点名、PID、时间戳、输出目录和 staging 路径；换节点重新 staging、旧 staging 被退出清理后均可重新提交/恢复，最终 checkpoint 审计也不依赖旧 staging。训练循环与超参未改；本地 20 项测试通过，修复后的远端执行仍待确认。

此处记录本地实现，不代表远端加载或训练完成。递归实现目标 Transformers 4.54.1，旧环境快照为 4.47.1；实际环境兼容性和训练须以远端正式日志为准，不自动升级或改超参。该 checkpoint 有额外文本训练历史，因此属于文本骨干替换对比，不能把结果单独归因于架构。新路线 evaluator 尚未实现。

## 2026-10-15：x4 checkpoint-018488 的一致单卡 Stage 3 文本评测

新增独立入口 `code/RSmol/run_stage3_eval_5_10x4_5_mesh_5090.sh`，默认评测 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x4_5_mesh/formal_2epochs_18488steps_20261007_004959_3090_v1/checkpoint-018488`。它调用 `scripts/evaluate_stage3_5_10x4_5_mesh.sh` 和同名 Python evaluator，参考原 x2 的 `run_stage3_eval_5_10x2_5_mesh_5090.sh`，原 x2 文件保持不变。

评测配置沿用 x2：`pdgpu-5090` 单 GPU、8 CPU、32G；`cuda:0`、BF16、batch size 1、seed 0；完整 HellaSwag、MMLU、GSM8K、ARC-Easy、ARC-Challenge。MMLU/GSM8K 均为 5-shot；复用相同的离线 benchmark 路径、固定依赖版本校验，以及官方任务 YAML 的 prompt、数据处理、生成和评分协议。评测 BF16 设置与最近修改的 FP32 文本训练设置各自独立。`max_new_tokens=2` 只用于模型 preflight 的生成检查，不会限制 GSM8K 正式生成长度。

仅将模型结构审计适配到原 x4：20 个物理层、50 次逻辑执行（5 + 10×4 + 5）、7 个 transient memory slots、5 组/10 个 router 模块及 50 个逻辑 KV cache 槽位。保留 no-cache/prefill、增量解码、greedy generation、save/reload 检查及 router 失衡非致命诊断。

代码经 GitHub 同步后，在远端 `code/RSmol/` 提交：

```bash
bash run_stage3_eval_5_10x4_5_mesh_5090.sh
```

默认结果目录为 `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage3_eval_5_10x4_5_mesh_018488/`，包含 `audit_report.json`、`summary.json`、`summary.csv` 和各任务的 `lm_eval_results.json`、样本日志及 `task_protocol.json`。日志位于 `outputs/RSmol/eval_logs/stage3_5_10x4_5_mesh_018488/`，缓存位于 `outputs/RSmol/eval_cache/stage3_5_10x4_5_mesh_018488/`，均与 x2 隔离。可通过 `RSMOL_STAGE3_5_10X4_5_MESH_*` 环境变量覆盖模型、结果路径或评测配置；比较时应与 x2 使用相同配置。本地仅完成代码与 mock 检查，远端权重加载、CUDA 审计及完整 benchmark 结果尚未验证。

## 2026-10-15：文本 x2 / x4 从历史权重开始 FP32 三分之一轮续训（当前设置）

直接修改原 Stage 4 文本训练路线。用户已确认 x2 也只加载权重、使用新 AdamW；两条路线均将指定 checkpoint 的模型权重加载为 FP32，并从本段 optimizer step 0 开始。旧 optimizer、scheduler、RNG、数据游标和历史步数均不恢复；tokenizer 默认从同一 checkpoint 加载，数据从原首轮顺序的起点读取。

| 路线 | 权重初始化目录 | batch geometry |
|---|---|---|
| x2，5 slots | `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x2_5_mesh/formal_round2_lr2e-4_2e-5_resume5000_20260908/checkpoint-009244` | 8 GPU × microbatch 8 × GA 16 = GBS 1024 |
| x4，7 slots | `/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x4_5_mesh/formal_2epochs_18488steps_20261007_004959_3090_v1/checkpoint-018488` | 8 GPU × microbatch 4 × GA 32 = GBS 1024 |

完整 epoch 仍固定为 9,244 步，本段取 `9244 // 3 = 3081` 个新 optimizer steps。前 `ceil(3081 × 5%) = 155` 步 warmup 到 `2e-4`，之后沿用原 cosine 公式，min LR 为 `1e-5`；scheduler 总步数为 3,081。强制 FP32 加载、参数和前反向，关闭 BF16 autocast 及 CUDA/cuDNN TF32。其余设置保持：context 1024、原 AdamW 分组/betas/weight decay/eps、全局有效 token 加权梯度、梯度裁剪 1.0、persistent Parquet 直接读取、每 500 步及最终步保存、保留最近三份。

将代码经 GitHub 同步到远端后，在远端 `code/RSmol/` 目录分别提交：

```bash
RSMOL_5_10X2_5_MESH_STAGE4_GATE=FORMAL \
RSMOL_5_10X2_5_MESH_MODEL_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x2_5_mesh/formal_round2_lr2e-4_2e-5_resume5000_20260908/checkpoint-009244 \
RSMOL_5_10X2_5_MESH_RESUME_FROM= \
RSMOL_5_10X2_5_MESH_MAX_LR=2e-4 \
RSMOL_5_10X2_5_MESH_MIN_LR=1e-5 \
bash run_stage4_5_10x2_5_mesh_3090.sh

bash run_stage4_5_10x4_5_mesh_formal_3090.sh
```

两个正式入口均提交到 `pdgpu-3090`。x2 默认输出为 `formal_continue_3081steps_fp32_from009244_<timestamp>`，x4 为 `formal_continue_3081steps_fp32_from018488_<timestamp>_3090_v1`，分别位于各自原输出根目录；本段最终 checkpoint 为 `checkpoint-003081`。x4 的历史 4090 wrapper 也使用相同训练配置，仅队列和输出后缀不同。

`MODEL_DIR` 是本次加载历史权重的入口，`RESUME_FROM` 仅用于恢复本次新训练段被中断后的完整训练状态；不要将上述历史 checkpoint 填入 `RESUME_FROM`。启动日志和 gate report 的 `initialization` 会记录加载路径、`weights_only_new_training_state` 和起始步数 0。此处记录本地实现，尚未启动远程训练；显存、吞吐及训练结果须以远程日志和 checkpoint 为准。下方单轮和两轮配置均为历史快照。

## 2026-10-15：历史快照：原 7-slot 文本 x4 MeSH 改为 FP32 单轮训练

当前 x4 文本入口为 `code/RSmol/run_stage4_5_10x4_5_mesh_formal_3090.sh`；历史 `run_stage4_5_10x4_5_mesh_formal_4090.sh` 调用相同 trainer，仅队列不同。两个正式入口现均为 1 epoch、9,244 optimizer steps、463-step warmup（ceil(5% × 9244)）、max LR `8e-4`、min LR `2e-5`，随后沿用原 cosine 公式。强制 FP32 参数与前反向，关闭 BF16 autocast 和 TF32，并在启动日志、诊断及 checkpoint 中记录。

其余合同保持：20 个物理层执行 50 个逻辑层（5 + 10×4 + 5）、7 slots、5 组 write/read routers；8 GPU × microbatch 4 × GA 32 = GBS 1024、context 1024、原 AdamW 分组和全局有效 token 加权梯度、裁剪 1.0、persistent Parquet 直接读取、每 500 步及最终步保存、保留最近三份。默认初始化为 `/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2-5-10x4-5-mesh`。旧 BF16／两轮调度 checkpoint 不能作为本次正式训练的 resume。

代码经 GitHub 同步到远端后，在远端 `code/RSmol/` 目录运行：

```bash
bash run_stage4_5_10x4_5_mesh_formal_3090.sh
```

正式 wrapper 显式指定 LR 并清空 resume，默认输出名为 `formal_1epoch_9244steps_fp32_<timestamp>_3090_v1`；4090 入口对应后缀为 `_4090_v1`。此次仅完成本地代码和检查，远程 FP32 显存、吞吐及训练结果尚待验证。下方 x4 两轮描述均为历史快照，当前设置以本节及路线 README 为准。

## 2026-10-15：历史快照：原 5-slot 文本 x2 MeSH 改为 FP32 单轮训练

直接更新原入口 `code/RSmol/run_stage4_5_10x2_5_mesh_3090.sh` 及其 Stage 4 trainer，没有新建训练路线。按最新确认，`FORMAL` 只训练 1 epoch，共 9,244 个 optimizer steps；固定使用 FP32 参数和前反向，关闭 BF16 autocast 和 TF32。全局前 463 steps（ceil(5% × 9244)）warmup，之后沿用原 cosine 公式，max LR `8e-4`、min LR `2e-5`，scheduler 总步数同为 9,244。保留原 rank 分片分配、首轮分片顺序和分片内行顺序，第 9,244 步结束后停止，不进入第二轮。

其他合同保留：8 GPU、每卡 microbatch 8、GA 16（GBS 1024）、context length 1024、全局有效 token 加权梯度、AdamW betas (0.9, 0.95)、weight decay 0.1（原有 no-decay 分组）、eps 1e-8、梯度裁剪 1.0；每 500 steps 和最终步保存，只保留最近三份。默认初始化仍是远程 `/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2-5-10x2-5-mesh`，数据路径不变。checkpoint 保留 FP32 和 epoch 合同，游标保存 epoch、分片顺序和行位置；resume 会实际跳过已消费行，并校验训练配置与 manifest，旧 BF16 或两轮调度的 checkpoint 不能作为本轮的 resume。

代码经 GitHub 同步到远端后，在远端 `code/RSmol/` 目录提交新的正式训练（清空 resume，显式指定本轮 LR）：

```bash
RSMOL_5_10X2_5_MESH_STAGE4_GATE=FORMAL \
RSMOL_5_10X2_5_MESH_RESUME_FROM= \
RSMOL_5_10X2_5_MESH_MAX_LR=8e-4 \
RSMOL_5_10X2_5_MESH_MIN_LR=2e-5 \
bash run_stage4_5_10x2_5_mesh_3090.sh
```

默认队列为 `pdgpu-3090`，输出为 `outputs/RSmol/stage4_5_10x2_5_mesh/formal_fp32_<timestamp>/`。本地验证不等于远程训练完成，实际 FP32 显存、吞吐和训练结果须以远程日志与 checkpoint 为准。

## 2026-10-13：标准 Mellow gbs256 完整 30-epoch ReasonAQA 训练代码准备

在 `code/RSmol/mellow_official_training_c8204d8_adamw_cosine/reasonaqa_global_batch256_formal_30epochs/` 新增独立薄覆盖路线，提交入口为 `code/RSmol/run_mellow_official_reasonaqa_gbs256_formal30_5090.sh`。训练合同：8 GPU × 每卡 batch 8 × 累积 4 = GBS 256；从 HTSAT/SmolLM2 预训练组件重新开始，bridge 和 LM 共用 AdamW 的 max LR `4e-5`、min LR `4e-6`，按 optimizer step 做 5% warmup + cosine，30 epochs，FP32，全局梯度 L2 范数硬裁剪 0.5。HTSAT eval/no-grad 冻结，`c2l`、投影和 LM 可训练；空第二音频槽输入静音。文本序列为 260 位双音频前缀 + 不补齐的 prompt/EOS + answer/EOS，只有 answer/EOS 后才右填充；padding 不参与注意力，只监督 answer 与其 EOS，按全局有效目标 token 数归一化。prompt/answer 分别保留 129/250 token 上限并保留 EOS。代码已在本地准备，远程训练结果尚待提交与确认；该路线评测尚未实现。详情见路线 README。

## 2026-10-12：标准 Mellow gbs256 四条独立五 epoch 消融训练路线

在 `code/RSmol/mellow_official_training_c8204d8_adamw_cosine/` 下新增四个薄覆盖目录，均以 `reasonaqa_global_batch256_lr_ablation_5epochs/` 为共同基线，并通过各自的 `PYTHONPATH` 优先加载覆盖文件。每条路线只复制训练必需且需要隔离的入口、trainer、配置生成器和脚本；未复制权重、数据或评测实现。原基线代码未修改。

| 路线目录后缀 | 唯一训练语义改动 | `code/RSmol/` 下的提交入口 |
|---|---|---|
| `reasonaqa_global_batch256_global_clip_5epochs` | 全模型可训练参数的梯度全局 L2 范数硬裁剪至 0.5；不使用 EMA 梯度范数跟踪器 | `run_mellow_official_reasonaqa_adamw_cosine_gbs256_global_clip_1e-3_5epochs_5090.sh` |
| `reasonaqa_global_batch256_attention_mask_5epochs` | 音频前缀全有效，prompt 和 answer padding 无效；因果模型屏蔽未来 token，loss 仍仅计 answer token 与 EOS | `run_mellow_official_reasonaqa_adamw_cosine_gbs256_attention_mask_1e-3_5epochs_5090.sh` |
| `reasonaqa_global_batch256_htsat_frozen_5epochs` | HTSAT 参数冻结，前向处于 eval/no_grad；c2l 与投影保持可训练 | `run_mellow_official_reasonaqa_adamw_cosine_gbs256_htsat_frozen_1e-3_5epochs_5090.sh` |
| `reasonaqa_global_batch256_zero_audio2_5epochs` | 仅原始 `filepath2 == ''` 时第二路输入改为 10 秒、32 kHz 的零波形；读音频失败的回退逻辑不变 | `run_mellow_official_reasonaqa_adamw_cosine_gbs256_zero_audio2_1e-3_5epochs_5090.sh` |

四条线均固定 8 GPU × 每卡 microbatch 8 × 累积 4 = global batch 256、5 epochs、FP32、AdamW、max LR 1e-3、min LR 1e-4、5% warmup 和按优化步的 cosine 调度。将代码经 GitHub 同步到远端后，从远端 `code/RSmol/` 目录分别运行对应脚本并传入 `--max-lr 1e-3`；脚本通过 `vc submit` 提交到 `pdgpu-5090`，使用各自独立的输出目录。2026-10-12 收到的首个 `global_clip` 作业日志显示，共用 staging 脚本因临时目录缺少 `mellow_adamw_cosine_reasonaqa_gbs256_lr_` 前缀而拒绝启动；四条路线的临时目录名现已改为该前缀后接各自路线与 RUN_ID。该作业尚未进入训练，修复后的远端训练结果仍待验证；这四条线的评测尚未实现。

## 2026-10-10：补充交接——标准 Mellow gbs256 学习率／损失归一化消融与统一 MMAU 评测

本段记录标准 mellow_official_training_c8204d8_adamw_cosine 线路，与紧随其后的 Mellow-v0 两阶段 5 + 10×2 + 5 MeSH 主线并行且完全隔离。下方 Mellow-v0 两阶段段落仍是该主线的当前状态；不能把两条线路的模型目录、runtime YAML、checkpoint 或 MMAU evaluator 交叉使用。

### 标准 Mellow 的 gbs256、五 epoch ReasonAQA 学习率消融

- 路线根目录：

  ~~~text
  code/RSmol/mellow_official_training_c8204d8_adamw_cosine/reasonaqa_global_batch256_lr_ablation_5epochs/
  ~~~

- 这是完整 ReasonAQA 训练线路，不是 MCQ。合同固定为 8 ranks、每 rank microbatch 8、gradient accumulation 4、effective global batch 256、5 epochs、FP32、AdamW betas (0.9, 0.95)、weight decay 1e-4、5% warmup 和按 optimizer step 的 cosine 衰减。max_lr 由提交 wrapper 显式传入，min_lr = 0.1 × max_lr；该消融计划覆盖 2e-3、1e-3、8e-4、4e-4、2e-4。
- 训练提交入口是 code/RSmol/run_mellow_official_reasonaqa_adamw_cosine_gbs256_lr_ablation_5epochs_5090.sh，提交到 pdgpu-5090、8 GPU、32 CPU、256G。checkpoint 写入 loss_reduction = global_token_mean。
- 本会话用于 MMAU 的已知目标 checkpoint 是用户提供的：

  ~~~text
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_adamw_cosine_gbs256_lr_ablation_5090/formal_5epochs_maxlr_1e-3_20261009_151832898359917/checkpoints/mellow_adamw_cosine_reasonaqa_gbs256_lr_formal_20_20261009_074133259050800/model--epo-5.ckpt
  ~~~

  本地工作区无法替代远程文件系统确认该 artifact 当前可用；后续操作前应在远程检查文件、同一 run root 下的 runtime_5epochs.yaml 和作业日志。

### 同几何的旧 microbatch 均值损失消融

- 隔离路线根目录：

  ~~~text
  code/RSmol/mellow_official_training_c8204d8_adamw_cosine/reasonaqa_global_batch256_old_microbatch_mean_5epochs/
  ~~~

- 它与 global-token 基线保持同一模型、数据、batch geometry、优化器和 scheduler，只改变损失归一化。8 个 rank、每 rank 4 个累积 microbatch 时使用：

  ~~~text
  L_old = (1 / (R G)) sum_r sum_g [ sum_t CE[r,g,t] / N[r,g] ], R=8, G=4
  ~~~

  即先在每个 microbatch 内对有效答案 token 平均，再对累积步和 DDP ranks 平均；它不是基线的全局有效 token 加权平均。checkpoint 写入 loss_reduction = equal_microbatch_token_mean，因此拒绝从 global_token_mean checkpoint 恢复，反之亦然。
- 提交入口是 code/RSmol/run_mellow_official_reasonaqa_adamw_cosine_gbs256_old_microbatch_mean_1e-3_5epochs_3090.sh。该消融固定 max_lr = 1e-3、min_lr = 1e-4，提交到 pdgpu-3090（8 GPU、32 CPU、256G），默认输出根为：

  ~~~text
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_adamw_cosine_gbs256_old_microbatch_mean_3090/
  ~~~

  从远程 code/RSmol 目录提交：

  ~~~bash
  bash run_mellow_official_reasonaqa_adamw_cosine_gbs256_old_microbatch_mean_1e-3_5epochs_3090.sh --max-lr 1e-3
  ~~~

### 两种 gbs256 checkpoint 共用的 MMAU test-mini evaluator

以下四个文件已经落地，服务于标准 Mellow gbs256 的五 epoch 旧路线和 LR5-based 10 epoch 学习率消融路线：

~~~text
code/RSmol/scripts/evaluate_mmau_test_mini_mellow_gbs256.py
code/RSmol/scripts/evaluate_mmau_test_mini_mellow_gbs256.sh
code/RSmol/submit_mmau_test_mini_mellow_gbs256_3090.sh
code/RSmol/submit_mmau_test_mini_mellow_gbs256_ablation_3090.sh
~~~

- evaluator 对旧路线保留五 epoch 合同；对 `lr_ablation_10epochs_htsat_frozen_global_clip` 接受 `1 <= epoch_completed <= 10` 的 schema-v2 checkpoint，并核对 batch geometry 为 8 × 8 × 4 = 256、AdamW betas、5% warmup、step cosine、min_lr = 0.1 × max_lr、global clip 0.5、冻结 HTSAT 和同一 run root 下的 `runtime_10epochs.yaml`。
- 它根据 checkpoint 的 loss_reduction 自动选择训练代码根：global_token_mean 对应学习率消融路线，equal_microbatch_token_mean 对应旧 microbatch 均值路线。手工传入不匹配的 route-root 会失败，避免错误加载模型代码。
- 生成和评分委托给既有标准 Mellow MMAU 实现，保留 Mellow author-reply prompt／音频协议、按实际选项数量顺序生成 `a)`、`b)`…标签、FP32、129-token prompt、300 个新 token 与官方 MMAU scorer；官方 scorer 和 author-reply scorer 都接收未经标签截断的 raw generation。它不适用于 Mellow-v0 两阶段 checkpoint；后者必须使用已有专用 evaluator。
- 提交 wrapper 使用 pdgpu-3090、1 GPU、16 CPU、64G。checkpoint、runtime YAML 与其 SHA256 的 identity 写在 output directory 同级的 `.<output-dir-name>.gbs256_eval_identity.json` sidecar 中，避免抢占底层 official evaluator 在 output directory 内的 `run_config.json` 所有权记录。旧版目录内 `gbs256_eval_identity.json` 会在内容匹配时自动迁移为 sidecar；非空但没有有效 identity 的目录，或 identity 与本次输入不一致时会拒绝继续，防止不同 checkpoint 的生成混写。

对 LR10 checkpoint 做完整 1000 条评测，从远程 code/RSmol 目录运行：

~~~bash
bash submit_mmau_test_mini_mellow_gbs256_3090.sh \
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090/formal_10epochs_lr5_frozen_clip_maxlr_2e-5_20261018_181826682119766/checkpoints/mellow_adamw_cosine_reasonaqa_gbs256_lr10_frozen_clip_20_20261018_101831978638346/model--epo-10.ckpt
~~~

full 是默认模式。wrapper 优先从 checkpoint 所属 run root 读取 `runtime_10epochs.yaml`，旧五 epoch run 才回退到 `runtime_5epochs.yaml`，并将该例输出到：

~~~text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_gbs256_lr_ablation_10epochs_5090/formal_10epochs_lr5_frozen_clip_maxlr_2e-5_20261018_181826682119766/eval_mmau_test_mini/mellow_adamw_cosine_reasonaqa_gbs256_lr10_frozen_clip_20_20261018_101831978638346/model--epo-10/full
~~~

复用命令只需替换第一个位置参数为另一个 LR10 `model--epo-<n>.ckpt` 路径：

~~~bash
bash submit_mmau_test_mini_mellow_gbs256_3090.sh /complete/path/to/model--epo-10.ckpt
~~~

可选位置参数依次为 runtime-config、output-dir、full|smoke、dataset-dir、route-root；通常不要手传 route-root，让 evaluator 从 checkpoint 合同自动选择。正式结果必须以输出目录的 evaluation_report.json、官方 scorer 输出和 job log 为准。

当前两个 LR10 checkpoint 已固化在批量入口中。它逐个调用上述单 checkpoint wrapper，因此每个模型使用自己 run root 的 `runtime_10epochs.yaml` 和独立输出目录；单个提交失败会报告失败但不会阻止另一个提交：

~~~bash
bash submit_mmau_test_mini_mellow_gbs256_ablation_3090.sh
~~~

默认是 full；该批量脚本提交两个独立的 1-GPU pdgpu-3090 作业，不等待它们完成。需要临时检查提交链路时才传入 `smoke`。

### 当前可证实状态与下一位 agent 的起点

- 以上训练和评测代码已完成本地静态检查：相关 Python 文件可解析、Bash 语法通过，并以 mock checkpoint／mock vc submit 覆盖了 batch、学习率、loss-reduction、路径派生和输出 identity 的关键拒绝条件。
- 本地工作区没有可用于证明远程训练或 MMAU full job 已完成的回传报告。不要因为代码已经存在就推断远程训练或评测已成功；先检查远程 checkpoint、同级 `.gbs256_eval_identity.json` sidecar、output directory 内的 `run_config.json` 与 `evaluation_report.json`、官方 scorer 输出和提交日志。
- 接手时先区分标准 Mellow c8204d8、Mellow-v0 两阶段 MeSH、以及更下方的历史音频／文本路线；保留所有历史说明，按目标 checkpoint 的合同选择同一路线的 loader、runtime config 和 evaluator。

### 同日补充：其他近期隔离路线索引

以下路线均与标准 Mellow gbs256、以及紧随其后的 Mellow-v0 两阶段主线隔离。除明确给出的用户提供 checkpoint 外，本地代码存在不等于远程训练、生成或 full evaluation 已完成；接手时先查目标输出目录中的报告和 job log。

- **x5、9-slot 文本与音频链路。** 文本路线是 code/RSmol/text_5_10x5_5_mesh_9slot/，核心实现为 recursive_model_5_10x5_5_mesh_9slot.py、convert_stepwise_5_10x5_5_mesh_9slot.py、train_stage4_5_10x5_5_mesh_9slot_ddp.py 和 run_stage4_5_10x5_5_mesh_9slot_formal_3090.sh。固定合同为 20 个物理层、60 次逻辑执行（5 + 10×5 + 5）、9 个 transient memory slots、6 组 router、12 个 router 模块，contract 为 logical_60_physical_20_5_10x5_5_mesh_9slot_6router。它从干净的 SmolLM2-5-10-5 CPU 转换到 /hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2-5-10x5-5-mesh-9slot；formal 文本训练为 pdgpu-3090、8 GPU、microbatch 4、GA 32、3,081 steps。
- **9-slot 音频续训与 MMAU。** 音频路线为 code/RSmol/audio_5_10x5_5_mesh_9slot_mellow_shared_store_configurable_epochs/，从以下 text checkpoint 初始化，且只载入模型／tokenizer，不继承文本 optimizer、scheduler、RNG 或数据游标：

  ~~~text
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x5_5_mesh_9slot/formal_third_epoch_3081steps_20261005_212437_3090_v1/checkpoint-003081
  ~~~

  它沿用 fixed-260 shared-store、runtime-zero 第二音频槽、8 GPU × microbatch 8 × GA 4、3 epochs、LR 1e-3 → 1e-4 的音频合同；formal wrapper 是 run_audio_shared_store_formal_configurable_epochs_5_10x5_5_mesh_9slot_mellow_3090.sh。9-slot MMAU 的专用入口是 run_mmau_test_mini_audio_mesh_9slot_3090.sh，默认 checkpoint 是：

  ~~~text
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x5_5_mesh_9slot_mellow_shared_store_configurable_epochs/formal_3epochs_20261006_054353274259875-20/checkpoint-011343
  ~~~

  它强制 route=x5_9slot、full、pdgpu-3090 单 GPU，默认输出在 outputs/RSmol/mmau_audio_mesh_zero_slot/x5_9slot/ 下；不得让 x2/x4/x5-7slot evaluator 加载此 checkpoint。
- **x4 文本的当前两 epoch 合同。** code/RSmol/text_5_10x4_5_mesh/ 仍是 20 个物理层、50 次逻辑执行、7 slots、5 组 router 的路线，但当前 formal 合同已经是从 /hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2-5-10x4-5-mesh 初始化，pdgpu-3090、8 GPU、microbatch 4、GA 32、global batch 1024、直接 persistent Parquet 读取、两 epoch 共 18,488 steps。第二 epoch 仅确定性打乱每个 rank 的 shard 顺序，shard 所属和 shard 内行顺序不变；LR 925-step warmup 到 1e-3，再在全程降到 5e-5。当前 formal 入口是 run_stage4_5_10x4_5_mesh_formal_3090.sh，默认输出名为 formal_2epochs_18488steps_<timestamp>_3090_v1。更下方 2026-09-27 的描述是历史快照，不能覆盖这里的 batch、读取方式、队列和 LR 合同。
- **x4 两循环 ReasonAQA generation 探究。** scripts/generate_reasonaqa_x4_two_loop_ablation.py、scripts/generate_reasonaqa_x4_two_loop_ablation.sh、run_reasonaqa_x4_two_loop_ablation_generation_3090.sh 构成独立推理路线。它使用 x4/7-slot checkpoint-011343 的前五个 ReasonAQA test 行，执行 prefix 与前两次中段循环；第二次写入后由 read_routers[4] 读取，再执行最后五层，第三、四次中段循环跳过。该实验不会修改 checkpoint 或训练实现；输出为独立 timestamp 目录中的 samples.jsonl 和 generation_report.json。
- **router／循环相似性分析指标已替换。** run_analyze_audio_mesh_router_loop_similarity_3090.sh 调用 scripts/analyze_audio_mesh_router_loop_similarity.py，在 pdgpu-3090 单 GPU 上比较 x2/x3/x4 的五个固定 ReasonAQA 样本。router 输出的 7 维 softmax 分布使用以 2 为底的 Jensen-Shannon divergence，升序输出；循环模块与 router 参数展平后使用对称 Relative L2 distance：2×||θ1-θ2||₂ / (||θ1||₂ + ||θ2||₂)。旧 cosine similarity 与普通 L2 similarity 已不再是该分析输出指标。
- **标准 Mellow gbs32 训练。** code/RSmol/mellow_official_training_c8204d8_adamw_cosine/reasonaqa_global_batch32_10epochs/ 是完整 ReasonAQA、全局有效答案 token 平均 CE 的隔离副本。目录名保留 10epochs 兼容历史，但当前实际训练是 5 epochs：8 ranks、microbatch 4、GA 1、global batch 32、FP32、AdamW betas (0.9, 0.95)、5% warmup、1e-3 → 5e-5 step cosine、pdgpu-5090。提交入口是 run_mellow_official_reasonaqa_adamw_cosine_gbs32_10epochs_5090.sh。
- 该路线的 MMAU test-mini 独立评测入口为 code/RSmol/submit_mmau_test_mini_mellow_gbs32_3090.sh。它固定校验 schema-v2、5 epochs、4 × 8 × 1 = global batch 32、global_token_mean、AdamW betas (0.9, 0.95)、1e-3 → 5e-5 scheduler，并复用标准 Mellow 的 129-token prompt、FP32、最多 300 token 生成和官方 scorer。默认 checkpoint 是：
  ~~~text
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_adamw_cosine_gbs32_5090/formal_5epochs_20261009_111354/checkpoints/mellow_adamw_cosine_reasonaqa_gbs32_formal_20_20261009_031412485900644/model--epo-5.ckpt
  ~~~
  从远程 code/RSmol 目录提交 full evaluation：`bash submit_mmau_test_mini_mellow_gbs32_3090.sh`；也可以把第一个参数替换成同一路线的其他完整 checkpoint。输出目录和该 checkpoint 所属 run root 隔离，identity 使用 `.gbs32_eval_identity.json` sidecar。
- **5-10×2-5 官方 Mellow MeSH 的独立 full evaluator。** code/RSmol/mellow_official_training_adamw_cosine_5_10x2_5_mesh/ 下的 run_mmau_test_mini_mellow_official_training_adamw_cosine_5_10x2_5_mesh_full_3090.sh 和 run_mmar_mellow_official_training_adamw_cosine_5_10x2_5_mesh_full_3090.sh 分别是 MMAU、MMAR full 入口。它们只接收该 route-root 的 checkpoint 与 runtime config，使用 pdgpu-3090 单 GPU；脚本中的 30-epoch 默认路径必须先在远程验证存在，不能把它当成已完成作业的证明。

## 2026-10-10：最新交接补充（优先于所有下方历史快照）

本节记录当前会话结束时已知的最新事实。它只覆盖同一事项的旧状态，不删除下方任何仍有参考价值的历史路线、实验背景或旧产物记录。下一位 agent 应先读本节，再读取目标隔离路线内的文档、远程 runtime config、checkpoint 审计和作业日志；远程证据优先于本地静态检查。

### 当前活跃路线：Mellow-v0 初始化的两阶段 ReasonAQA 训练

当前需要重点区分的路线为：

~~~text
code/RSmol/mellow_official_training_mellow_v0_two_stage_adamw_cosine_5_10x2_5_mesh/
~~~

它是从原生 Mellow-v0 初始化的 5 + 10×2 + 5、5-memory-slot、3 组 write/read router 的递归 MeSH 路线；它与下列旧路线相互隔离，不能混用模型、runtime config、checkpoint 或 evaluator：

~~~text
code/RSmol/mellow_official_training_adamw_cosine_5_10x2_5_mesh/
code/RSmol/mellow_official_training_c8204d8_adamw_cosine/
code/RSmol/mellow_official_training_c8204d8/
~~~

训练主调用链为：

~~~text
submit_stage{1,2}_{smoke,resume,formal}_3090.sh
  -> submit_reasonaqa_stage_3090.sh
  -> scripts/rsmol/run_reasonaqa_8gpu_stage.sh
  -> stage_reasonaqa_raw_audio.py
  -> write_reasonaqa_runtime_config.py
  -> torchrun --nproc_per_node=8 train.py
  -> training/trainer.py
~~~

每次训练仍在计算节点的 /dev/shm 重新 staging 原始音频；正式训练必须从 pdgpu-3090 的 8-GPU wrapper 提交，不能在登录节点直接运行 CUDA 训练。

### Mellow-v0 来源、审计与当前初始化产物

- Mellow 权重快照只有 config.json 和 v0.ckpt，位于：
  /hpc_stor03/sjtu_home/jinwei.zhang/models/mellow-main/Mellow-v0/models--soham97--mellow/snapshots/83672db0dae28764e283210d5bb732621e903d8a/
- Mellow 源码 checkout 不是上述 snapshot；审计所需的 mellow/config/v0_local.yaml 位于：
  /hpc_stor03/sjtu_home/jinwei.zhang/models/mellow-main/mellow-main/。此前把 snapshot 当作 source root 导致的 v0_local.yaml 缺失错误已经解释清楚，不应再次将两类目录混用。
- CPU 初始化审计已通过：原生文本 decoder 为 30 层、hidden size 576、vocab 49152；目标模型为 30 个逻辑层、20 个物理层、2 次中间循环、5 个 memory slots、6 个 router 对象，即 3 组 write/read routers。逻辑到物理层 schedule 为 0..14, 5..14, 15..19。
- 当前训练必须使用 router-transfer 初始化目录：

  ~~~text
  /hpc_stor03/sjtu_home/jinwei.zhang/models/mellow-main/converted/mellow_v0_5_10x2_5_mesh_epoch17_routers
  ~~~

  其中需要同时存在 text_model/ 与 mellow_v0_5_10x2_5_mesh_init.pt。
- 该初始化 checkpoint 有 401 个 state tensors、160,374,966 个参数；其中 389 个 tensor 继承 Mellow-v0，12 个 router tensor 精确来自以下 epoch-17 checkpoint：

  ~~~text
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_adamw_cosine_5_10x2_5_mesh_5090/formal_30epochs_20261005_175504/checkpoints/mellow_adamw_cosine_reasonaqa_mesh_formal_20_20261005_095511181778133/model--epo-17.ckpt
  ~~~

  router source SHA256 为 3eeed406c6125056d3bc2be4b9d136085a1ded7864e174f18fa83fefb657e4b9。因此当前模型参数均有明确来源，并没有 fresh-random router；5 个 memory slots 是 forward 中的运行时状态，首槽按模型合同承载原始 input embeddings，并不是待初始化的独立参数。
- 初始化同时复制 Mellow-v0 的 HTSAT、c2l 和 bridge 权重；训练合同只冻结 HTSAT backbone，c2l、bridge、文本 decoder 和 routers 均可训练。初始化 artifact 不携带 optimizer、scheduler 或 RNG state。
- 转换报告为 mellow_v0_5_10x2_5_mesh_epoch17_routers_conversion.json，位于远程 outputs/RSmol/mellow_v0/preflight/；转换工具是 code/RSmol/scripts/initialize_mellow_v0_to_5_10x2_5_mesh.py。部分已有报告打印 /mnt/cloudstorfs/... 前缀，实际提交前应以当前机器上可解析的路径和 wrapper 默认的 /hpc_stor03/... 初始化根目录为准。

### 两阶段训练合同与已产生的 checkpoint

| 项目 | Stage 1 | Stage 2（当前默认版本） |
|---|---|---|
| 初始化 | epoch-17-router Mellow-v0 初始化 artifact | 仅加载 Stage 1 的模型权重 |
| 训练时长 | ReasonAQA 5 epochs | 额外、独立的 ReasonAQA 5 epochs |
| HTSAT | 冻结 | 冻结 |
| 其他可训练部分 | c2l、bridge、text decoder、routers | c2l、bridge、text decoder、routers |
| 学习率 | routers 1e-3 -> 1e-4；其他 1e-4 -> 1e-5 | 单一参数组 5e-4 -> 5e-5 |
| scheduler | 5% optimizer-step warmup，随后 step-level cosine | 同左 |
| 每 rank batch / GA | 8 / 4 | 4 / 1 |
| effective global batch（8 GPUs） | 256 | 32 |
| 精度 | FP32，use_mixed_precision 为 false | FP32，use_mixed_precision 为 false |
| optimizer / scheduler / RNG | 新建 | 新建；不恢复 Stage 1 的 optimizer、scheduler 或 RNG |

write_reasonaqa_runtime_config.py 会拒绝不符合上述 batch geometry 的输入；当前 Stage 2 代码默认是 global batch 32。曾运行过 global-batch-256 或 diagnostic 的 Stage 2 变体，它们是历史实验，不能当作当前 Stage 2 默认合同。

已确认存在并被后续流程使用的正式 checkpoint：

~~~text
# Stage 1，epoch-17 routers 初始化，5 epochs
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_v0_two_stage_reasonaqa/stage1_formal_5epochs_epoch17_routers/checkpoints/mellow_v0_two_stage_stage1_formal_20_20261007_045627285353623/model--epo-5.ckpt

# Stage 2，global batch 32，5 epochs
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_v0_two_stage_reasonaqa/stage2_formal_5epochs_gbs32_20261009_111507/checkpoints/mellow_v0_two_stage_stage2_formal_20_20261009_031515074161572/model--epo-5.ckpt
~~~

Stage 1 的 20-step smoke retry 已通过，产物在 stage1_smoke_20steps_retry1 下的 model--step-20.ckpt。每个 schema-v2 full checkpoint 都应由 scripts/rsmol/audit_stage_checkpoint.py 审计其 route、stage、batch geometry、trainability、parameter groups、scheduler 和 completion contract；不要仅按文件名判断来源。

### 当前评测与未解决的质量回退

- 两阶段路线的 MMAU test-mini evaluator 是 scripts/rsmol/evaluate_mmau_test_mini_mellow_v0_two_stage.py 与 scripts/rsmol/evaluate_mmau_test_mini_mellow_v0_two_stage.sh。
- 通用提交入口 submit_mmau_test_mini_mellow_v0_two_stage_3090.sh 对应 Stage 1 风格调用；当前 global-batch-32 Stage 2 checkpoint 的专用入口是 submit_mmau_test_mini_stage2_gbs32_3090.sh，默认输出目录为：
  /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_v0_two_stage_reasonaqa/eval_stage2_formal_epoch5_mmau_test_mini_20261009_gbs32。
- 用户已观察到：当前 Stage 2 的选项正确率低于 Stage 1，文本生成质量也下降。这是未解决的回退问题；目前没有证据能够归因于训练实现、初始化、数据/staging、checkpoint/evaluator 不匹配或学习率选择中的任一单项。不得把它描述为已修复或已定位。
- 曾为吞吐异常加入 training/runtime_diagnostics.py。仅在提交时显式设置 MELLOW_RUNTIME_DIAGNOSTICS_STEPS=30 才会启用；它默认关闭，且诊断窗口会额外同步 CUDA stream，不应使用启用诊断的短窗口衡量正式训练吞吐。此前 Stage 1/2 出现的约三倍速度差尚无确定根因结论。
- 当前下一步是对完整训练链做独立代码审查，优先顺序：submission/wrapper、run_reasonaqa_8gpu_stage.sh、staging、runtime config writer、training/trainer.py、training/runtime_diagnostics.py、dataset/sampler、distributed helper、audio/recursive model 和 checkpoint audit。审查尚未产出结论，因此不要更改历史实验的解释或删除任何 checkpoint。

### 已新增的 CPU-only Mellow 对照 case 分析

已新增无模型导入、无 GPU 的脚本：

~~~text
code/RSmol/scripts/compare_mmau_mellow_reproduction_cases.py
~~~

它比较以下两份 raw_generations.jsonl：

~~~text
# 复现模型
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_official_reasonaqa_adamw_cosine_5090/formal_30epochs_20261001_003838/eval/mmau_test_mini_official_training_v1/raw_generations.jsonl

# 原生 Mellow
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_v0/mmau_test_mini_mellow_author_reply_matched_smollm2_113430_v2/raw_generations.jsonl
~~~

脚本按 row_index + id 对齐，验证题目、选项和 gold metadata，并只列出原生 Mellow 正确、复现模型错误的样本。它生成两份独立 Markdown 报告：

~~~text
mellow_correct_reproduction_wrong_choice_letter.md
mellow_correct_reproduction_wrong_official_text.md
~~~

前者严格按 Mellow author-reply 规则比较首个 ) 前的 choice label，转小写且不额外 trim；后者复现并 SHA256 校验 MMAU 官方 scorer 的 token-set string_match。它还输出 comparison_audit.json。截至本次 README 同步，脚本已落地但其远程运行结果尚未回传，不能假定报告已生成或完整。

### 新 agent 的最短接手顺序

1. 先读本节和 code/RSmol/mellow_official_training_mellow_v0_two_stage_adamw_cosine_5_10x2_5_mesh/ADAMW_COSINE_ROUTE.md。
2. 读取本次目标 checkpoint 同目录的 runtime_stage*.yaml、staging_report.json、作业日志和 audit_stage_checkpoint.py 输出。
3. 明确目标究竟是旧 MeSH 官方路线、Mellow-v0 两阶段路线，还是原生 Mellow 评测；三者不可交叉引用配置。
4. 对性能或质量问题先记录证据，不基于历史聊天推断远程状态；如更新本 README，请在本节上方添加新的带日期补充，而不是删除历史路线说明。

## 2026-10-03：交接补充（历史快照；已由 2026-10-10 更新覆盖）

本节只补充最近已经完成的路线和会影响下一次任务判断的当前事实。后面的按日期排列的小节仍然保留历史实验记录；如果历史快照与本节冲突，以本节、目标路线目录中的 README、远程 runtime config/report 和最终 checkpoint 审计为准。

### 当前工作边界和远程资源

- 本地工作区是 C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge；远程代码仓库是 /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM，RSmol 代码位于 /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol。
- 权重、原始音频、parquet 数据和训练输出只在远程服务器；本地主要保存核心代码、脚本、测试和文档。通过 GitHub 在本地和远程之间同步。
- GPU 任务必须使用远程 vc submit/wrapper 入口；不要在登录节点直接运行 CUDA 训练。
- 主要队列是 pdgpu-3090（文本、MeSH 音频和 official Mellow 路线）；AdamW/cosine 对比线和部分旧评测使用 pdgpu-5090。单 GPU 最多 8 个 CPU 核、32G 内存；完整约 70G 原始音频 staging 需要 8 卡节点约 256G。
- 原始音频 staging 是每次作业在计算节点 /dev/shm 中重新建立的临时副本，作业结束后清理，不能理解为一次 staging 后永久可用。

### 最近新增的文本路线：8 memory slots

最近已经新增两条与既有 7-slot 路线隔离的文本路线；本地 Python 静态检查和 contract/schedule 检查已通过，但本交接时没有远程转换、smoke 或 formal PASS 证据：

| 路线 | 逻辑轨迹 | memory slots | router groups | contract |
|---|---:|---:|---:|---|
| text_5_10x4_5_mesh_8slot | 5 + 10×4 + 5 = 50 | 8 | 5 | logical_50_physical_20_5_10x4_5_mesh_8slot_5router |
| text_5_10x5_5_mesh_8slot | 5 + 10×5 + 5 = 60 | 8 | 6 | logical_60_physical_20_5_10x5_5_mesh_8slot_6router |

对应文件分别使用独立的 _8slot 名称，例如：

    code/RSmol/recursive_model_5_10x4_5_mesh_8slot.py
    code/RSmol/scripts/convert_stepwise_5_10x4_5_mesh_8slot.py
    code/RSmol/scripts/convert_stepwise_5_10x4_5_mesh_8slot.sh
    code/RSmol/scripts/train_stage4_5_10x4_5_mesh_8slot_ddp.py
    code/RSmol/scripts/train_stage4_5_10x4_5_mesh_8slot_ddp.sh
    code/RSmol/run_stage4_5_10x4_5_mesh_8slot_formal_3090.sh
    code/RSmol/text_5_10x4_5_mesh_8slot/README.md

    code/RSmol/recursive_model_5_10x5_5_mesh_8slot.py
    code/RSmol/scripts/convert_stepwise_5_10x5_5_mesh_8slot.py
    code/RSmol/scripts/convert_stepwise_5_10x5_5_mesh_8slot.sh
    code/RSmol/scripts/train_stage4_5_10x5_5_mesh_8slot_ddp.py
    code/RSmol/scripts/train_stage4_5_10x5_5_mesh_8slot_ddp.sh
    code/RSmol/run_stage4_5_10x5_5_mesh_8slot_formal_3090.sh
    code/RSmol/text_5_10x5_5_mesh_8slot/README.md

转换器从干净的 /hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2-5-10-5 出发；训练器会检查逻辑层数、物理层数、slot 数、router group 数和 contract。远程执行时要分别使用 x4/x5 的模型输出目录和训练输出目录，不要交叉使用 checkpoint。

共同文本配置仍按这组 MeSH 文本线的合同：pdgpu-3090、8 ranks、microbatch 4、GA 32、effective global batch 1024、context 1024、BF16、AdamW betas (0.9, 0.95)、weight decay 0.1、1e-3 -> 1e-4 step-level cosine、三分之一参考 epoch 为 3,081 optimizer steps。具体以对应 wrapper 生成的 runtime config 为准。

### 官方 Mellow 路线的当前状态

官方 training 分支已经复制到并隔离在：

    code/RSmol/mellow_official_training_c8204d8/
    code/RSmol/mellow_official_training_c8204d8_adamw_cosine/

目标 commit 为 c8204d8eb99b4384fd7a76ad57995731e0c0c2bf。此前 2026-09-29 历史快照中“尚未 vendoring”的表述已经过时：当前官方代码、独立环境适配、8 卡 staging、answer-token loss、full-checkpoint resume 修复和提交 wrapper 均已落地。官方 8 卡 staging smoke 和 full-checkpoint resume smoke 已由远程报告确认通过；30 epoch formal 是否完成仍必须查看远程最新报告，不能由 smoke 推断。

官方路线保留官方数据/模型训练主语义，项目适配主要是远程路径、vc submit/8 卡 torchrun、每作业 raw-audio staging、输出目录和可恢复 checkpoint。音频 loss 使用右移后的 token-aligned NTP，只对 answer token（包括 EOS）计算；audio prefix 和 prompt 参与 attention，但 label mask 为 -100，padding 也不计 loss。

官方路线环境为 mellow_c8204d8；AdamW/cosine 对比线只改变优化器和 scheduler：AdamW、betas (0.9,0.95)、weight decay 1e-4、max LR 1e-3、warmup 为 optimizer steps 的 5%、step-level cosine、min LR 5e-5。两条路线的模型、数据、staging、DDP、精度和 checkpoint 语义保持隔离。

### 当前 MeSH 音频和评测约定

已确认的 3-epoch 音频 checkpoint 包括：

    /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_7slot_mellow_shared_store_configurable_epochs/formal_3epochs_20261002_metadatafix_v1/checkpoint-011343
    /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x4_5_mesh_mellow_shared_store_configurable_epochs/formal_3epochs_20261002_configfix_v3/checkpoint-011343
    /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x5_5_mesh_7slot_mellow_shared_store_configurable_epochs/formal_3epochs_20261002_151018142328161-20/checkpoint-011343

MeSH fixed-260 音频路线通常使用 8 GPU × microbatch 8 × GA 4 = effective global batch 256；raw audio 从本次作业 staging 的 /dev/shm 读取。单音频样本第二个 audio slot 按当前 runtime_zero 合同使用 GPU 上创建的全零 waveform，不复制第一条真实音频；双音频样本使用两条真实音频。

`text_5_10x3_5_mesh_7slot` 和 `audio_5_10x3_5_mesh_7slot_mellow_shared_store_configurable_epochs` 也有隔离实现；本交接时没有确认 x3 音频路线的最终正式 checkpoint，不要把它与下方已有 x2/x4/x5 checkpoint 混用或默认为已验证完成。

code/RSmol/scripts/evaluate_mmau_test_mini_audio_mesh_shared_store.py 支持 x2_7slot、x4 和 x5_7slot 路线，当前评测约定为 FP32、fixed-260、单音频第二槽 GPU zero waveform、prompt 最大 129、最多生成 300 token，并同时保存 Mellow 作者回复计分和官方 MMAU 诊断。评测和 smoke 也必须通过 pdgpu-3090 wrapper；不要把旧 evaluator 的“第二槽复用第一音频”语义带到这条新合同。

### 新会话最先做什么

1. 先确认任务属于哪条隔离路线：循环次数、memory slots、router groups、文本或音频阶段。
2. 读取目标路线目录内 README、model/converter/trainer/evaluator 和 wrapper；不要只依赖历史段落。
3. 检查远程当前 checkpoint、runtime config、staging report 和 job 日志；本地静态检查不能记为远程 PASS。
4. 新实验使用独立的模型输出、训练输出和评测输出目录；resume 必须是 schema-version 正确的 full checkpoint。
5. 训练或评测完成后，把远程 report、checkpoint 和状态补回本 README。

## 2026-10-01：文本 5-10x2-5、7 memory slots / 3 router groups 隔离路线（历史记录）

新增独立路线 `text_5_10x2_5_mesh_7slot`，不修改原 5-slot 的 5-10x2-5，亦不修改
5-10x4-5 或 5-10x6-5。模型为 20 个物理层、30 个逻辑层，轨迹 `5 + 10×2 + 5`；
每次 forward 有 7 个瞬时记忆槽和 3 组独立 write/read routers（6 个线性模块）。转换沿用
现有 30→20 源层映射，router 按 7-slot 初始化合同新建。

转换程序为 `scripts/convert_stepwise_5_10x2_5_mesh_7slot.sh`（CPU-only）；模型定义、转换器、
训练器及 smoke/resume/formal wrapper 都使用 `_7slot` 独立命名。训练使用 `pdgpu-3090`、
8 ranks、microbatch 4、GA 32、effective global batch 1024、1024-token context、BF16、
AdamW 和 1e-3→1e-4 step-level cosine。直接读取持久 parquet，不做 `/dev/shm` staging；
正式目标为参考 9,244 optimizer steps 的三分之一，即 3,081 steps，warmup 155 steps，
每 500 步及最后一步保存，保留最近 3 个完整 checkpoint。

本地新增静态合同测试已通过；这段记录反映该路线刚落地时的状态。后续已产生对应文本
初始化 checkpoint，具体当前路径和远程状态以路线 README、checkpoint audit 和最新报告为准。
远程执行顺序、路径和配置见
`code/RSmol/text_5_10x2_5_mesh_7slot/README.md`。远程 PASS 只能依据作业日志、report 和
checkpoint audit 记录，不能由本地检查推断。

## 2026-09-29：Qwen2-Audio-Instruct MMAU/MMAR 隔离对比评测

新增一条不转换权重、不影响现有 RSmol/Mellow 评测的 Qwen2-Audio-Instruct 隔离路线。
远程默认权重为
`/hpc_stor03/sjtu_home/jinwei.zhang/models/Qwen2Audio-Instruct`；加载固定使用本地
Hugging Face artifact、单张 `cuda:0` 和 BF16，不再包含 FP32 或显存试探分支。
三个执行入口默认使用
`/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/rsmol/bin/python`，不会继承登录
shell 的 `base` Python；可用 `RSMOL_QWEN2_AUDIO_PYTHON` 覆盖。

MMAU test-mini 完全复用当前
`audio_5_10x2_5_mesh_mellow_shared_store_configurable_epochs` 的 Mellow 作者回复协议：
parquet 物理顺序、官方 ID WAV 优先、小写固定选项 prompt、129-token 上限、32 kHz
repeat/random 10 秒裁剪、300-token top-p filter 后 argmax，以及完整 1000 条官方分母。
Qwen 专用作者 choice-label scorer 接受 `A)`/`a)` 或 `(A)`/`(a)`，大小写不敏感；这项
语义只作用于 Qwen2-Audio 路线，其他评测版本保持原逻辑。
MMAR 完全复用官方 metadata 顺序、固定选项、32 kHz 首 10 秒/右补零、32-token greedy、
动态 prediction key 与完整分母。两条路线都将同一份未经预解析的 Qwen decoded prediction
同时交给 `)` 前 choice-label-prefix scorer 和对应官方 scorer。

代码入口为 `run_mmau_test_mini_qwen2_audio_instruct_3090.sh`、
`run_mmar_qwen2_audio_instruct_3090.sh` 和 CPU artifact 预检
`run_qwen2_audio_instruct_eval_preflight.sh`。当前只登记本地代码与静态检查就绪；远程权重
preflight、GPU smoke/full 和正式分数尚未运行，不能记为 PASS。完整合同、输出文件和
smoke→full 命令见 `code/RSmol/qwen2_audio_instruct_eval/README.md`。

## 2026-09-29：交接状态历史快照（已由 2026-10-03 补充覆盖）

### 仓库、远程环境与状态边界

- 本地仓库只保存核心代码，不保存模型权重、正式数据集或远程训练输出。远程代码目录是 `/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol`，现有主环境是 `/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/rsmol`；代码通过 GitHub 在本地与远程之间同步。
- 本次 README 更新前，`main` 与 `origin/main` 都位于 `a984b96`，工作区干净。该提交已经包含 physical-batch-32 probe 的短 job 名修复；本节 README 更新本身仍需由后续操作者按正常流程提交并推送。
- 本节记录的是 2026-09-29 当时的状态，保留用于解释后续改动；当前状态请以本文最上方的 2026-10-03 补充、对应隔离路线 README 和最新远程 report/checkpoint 为准。

### 当前主线一：Mellow `official-faithful-v2` shared-store

- 隔离路线目录为 `code/RSmol/audio_smollm2_135m_mellow_official_faithful_v2_shared_store_configurable_epochs/`，锁定官方 Mellow training commit `c8204d8eb99b4384fd7a76ad57995731e0c0c2bf`。它保持 HTSAT 参数冻结但模块处于 train mode，使用 separator token ID 0，并使用官方逐参数 `GradNormTracker`。不要与旧 Mellow-faithful 路线混用 checkpoint 或 report。
- 当前 formal 配置仍是 `8 GPU × microbatch 8 × GA 4 = effective global batch 256`、30 epochs、113,430 optimizer steps。这种梯度累积不与官方每 rank physical batch 32、GA 1 的一次大 batch 严格等价，尤其 HTSAT 处于 train mode 时，BatchNorm、SpecAugment 和随机状态都会按 microbatch 分别执行。
- 第一轮 formal 已实际运行到 `step=3780/113430`，随后在第一个 epoch 边界的 `broadcast_epoch_state()` 中因 NCCL 直接广播非连续 tensor 而报 `ValueError: Tensors must be contiguous`。提交 `700dca5` 已修复：连续 tensor 直接广播；非连续 model/optimizer state 先复制到连续 staging tensor，广播后再 copy back，并记录 staging 审计。由于保存间隔是 5000 步，该轮在失败前没有 checkpoint，只能从头重跑。用户随后确认 formal 已重新跑起来，但截至交接时尚无完整训练 PASS。
- 为评估严格 physical batch 32 方案的显存和速度，已新增完全隔离、只跑两步、不写 checkpoint 的 probe：每 rank microbatch 32、GA 1、8 GPU、FP32，并记录各 rank 峰值显存和吞吐。入口是 `code/RSmol/run_audio_smollm2_mellow_official_faithful_v2_physical_batch32_probe_3090.sh`。提交 `d4fdd32` 修复了参数传递中出现的字面量 `+`，提交 `a984b96` 将 job 名缩短到 60 字符限制以内。尚未收到远程 probe report，不能据此断言 physical batch 32 可用。
- probe 建议从远程 `code/RSmol` 目录运行：

```bash
PROBE_OUTPUT=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_smollm2_135m_mellow_official_faithful_v2_physical_batch32_probe/probe_$(date +%Y%m%d_%H%M%S)
bash run_audio_smollm2_mellow_official_faithful_v2_physical_batch32_probe_3090.sh --output-dir "$PROBE_OUTPUT"
```

### 当前主线二：文本 `5-10x6-5` 恢复训练

- 已有 checkpoint：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x6_5_mesh/formal_third_epoch_3081steps_20260928_3090_v1/checkpoint-002000`，目标仍是恢复后训练到总计 3,081 optimizer steps，而不是再训练 3,081 步。
- `run_stage4_5_10x6_5_mesh_formal_3090.sh` 已支持显式 `--resume-from`，底层 wrapper 会把 checkpoint 传给 trainer；队列保持 `pdgpu-3090`。
- 恢复训练曾在最初窗口出现 `nonfinite gradient norm`。当前实现保留 `clip_grad_norm_(..., 1.0)`，并将任一 rank 检测到非有限梯度后的整段 GA accumulation window 在所有 rank 上同步丢弃：清空梯度、消费下一段数据、保持 optimizer step 不变，然后重试同一个目标 step。跳过次数写入 diagnostics、report 和 checkpoint，并有连续及累计上限，避免无限静默跳过。
- 后续一次作业出现 C10d rendezvous store 连接超时；结合日志判断更像节点或硬件故障。用户已重新提交 `text_x6_formal`，截至交接时没有最终 `checkpoint-003081` 完成证明。不要把 rendezvous 故障和训练器的非有限梯度策略混为一类问题。

### 下一条独立路线：直接使用 Mellow 官方 `training` 分支

- 用户决定另开一条与现有 RSmol v2 完全隔离的路线，直接以官方仓库 `soham97/mellow` 的 `training` 分支为基础做全面复现。已确认和审计的目标 commit 同样是 `c8204d8eb99b4384fd7a76ad57995731e0c0c2bf`。本条是 2026-09-29 的历史记录；官方源码、环境适配、staging、loss、resume 修复和 wrapper 后续已在本文顶部补充中落地。
- 计划是在远程保留官方训练核心语义，只做基础设施适配：独立环境、远程文本模型和 HTSAT checkpoint 路径、ReasonAQA 数据路径、单节点 8-GPU `torchrun`、`vc submit` 的 `pdgpu-3090` 入口、日志与输出目录，以及将官方代码实际读取的原始音频文件预加载到节点共享 `/dev/shm`。
- 严格官方复现线不要直接复用当前 v2 的预解码 waveform store，因为官方 dataset 在运行时通过音频文件路径加载、重采样和裁剪；改用 waveform store 会改变数据管线语义。现有 JSONL manifest 也未必符合官方 dataset 预期的 JSON 结构，需要先逐字段核对并生成独立的官方格式数据文件。
- 不要直接修改现有 `rsmol` 环境。优先创建独立环境或克隆环境后审计依赖；官方 `requirements.txt` 带有平台和旧版本约束，不能在 Linux 上盲目整文件安装。也不要在未记录的情况下修复官方 sampler、batch、optimizer、scheduler、HTSAT mode、随机音频选择或 resume 语义，否则失去“直接官方代码复现”的可审计性。
- 当时新聊天接手后的下一项工作是完成上述官方源码、配置、dataset、DDP launcher 和依赖审计；该阶段已经推进到本文顶部记录的 vendored/staging/smoke/resume 状态。旧命令和旧状态保留作历史依据，不应覆盖当前路线 README 和远程 report。

### 新聊天的建议阅读顺序

1. 本 README 的本节。
2. `code/RSmol/audio_smollm2_135m_mellow_official_faithful_v2_shared_store_configurable_epochs/README.md`。
3. `code/RSmol/text_5_10x6_5_mesh/README.md`。
4. 最近五个提交：`457fdcf`、`700dca5`、`11036bc`、`d4fdd32`、`a984b96`。
5. 再开始官方 Mellow `training` 分支的独立复现路线；不要继续修改正在运行的现有 formal 训练线，除非新的远程日志证明存在必须修复的问题。

## 2026-09-28：Mellow official-faithful-v2 SmolLM2 shared-store 隔离训练线（历史记录）

新增完全隔离的 audio_smollm2_135m_mellow_official_faithful_v2_shared_store_configurable_epochs 路线。它修正旧 Mellow-faithful 路线相对官方运行时合同的三项偏差：冻结 HTSAT 参数但保持 HTSAT train mode、两个音频分隔符固定使用 token ID 0，以及使用锁定 Mellow commit c8204d8eb99b4384fd7a76ad57995731e0c0c2bf 的逐参数 GradNormTracker 代替固定 0.5 梯度裁剪。旧路线的 package、trainer、checkpoint 和 report 保持原合同，不能与 v2 混用。

v2 checkpoint 保存各 rank 的 HTSAT mutable buffers 和 GradNormTracker running_norm；resume 在首个恢复 forward 前加载本 rank buffer，并保留 DataLoader iterator 创建后的第二次 RNG 恢复。普通 train-mode BatchNorm 在 epoch 内可按 rank 分化；每个完整 epoch 结束后从 rank 0 广播模型状态与 optimizer tensor state。fresh smoke 固定运行 0 到 20，resume 固定运行 20 到 22；formal 必须同时读取本路线两个 PASS report。qualification 为 8 GPU × microbatch 4 × GA 1，formal 为 8 GPU × microbatch 8 × GA 4、30 epochs、每 5000 步保存并保留最新 4 份。所有提交 wrapper 使用 pdgpu-3090。

截至 2026-09-29，formal 已实际运行到首个 epoch 边界，暴露并修复了非连续 tensor 的 NCCL 广播问题；修复后的 formal 已从头重新启动，但 30-epoch 完成状态仍待远程 report 与最终 checkpoint 证明。另有隔离的 physical-batch-32 两步显存 probe 已就绪，远程结果尚未回传。完整合同和命令见 code/RSmol/audio_smollm2_135m_mellow_official_faithful_v2_shared_store_configurable_epochs/README.md。

## 2026-09-28：x4 MeSH 音频 shared-store 隔离训练线（历史记录）

新增隔离路线 audio_5_10x4_5_mesh_mellow_shared_store_configurable_epochs。
文本模型从 x4 三分之一 epoch 的 checkpoint-003081 仅加载模型与 tokenizer，音频训练
从 global step 0 开始，不继承文本 optimizer、scheduler、RNG 或数据游标。HTSAT 保持
冻结；Mellow c2l、原有 768→576→576 映射层和完整 x4 文本模型参与训练。固定保留两个
129-token 音频槽和两个分隔符：结构性单音频行的第二槽使用 GPU 运行时创建的全零
waveform，不复用第一槽真实音频；双音频行正常使用两个真实输入。训练使用完整 unique
waveform store、全 manifest shuffle、8 GPU × microbatch 8 × GA 4、3 epochs、
LR 1e-3→1e-4、每 500 步保存并保留最新 4 份。smoke、resume 和 formal 提交入口全部
使用 pdgpu-3090。完整合同与命令见
code/RSmol/audio_5_10x4_5_mesh_mellow_shared_store_configurable_epochs/README.md。

## 2026-09-28：文本 5-10x6-5 MeSH 隔离训练线

在已成功启动的文本 5-10x4-5 最终 direct-parquet 路线基础上，新增完全隔离的 5-10x6-5 MeSH 路线：20 个物理 decoder 层执行 70 个逻辑层，十层中段循环六次；每次 forward 使用 7 个瞬时记忆槽，前段结束后和六次中段循环后分别使用一组独立 write/read routers，共 7 组、14 个 router 模块。20 个继承物理层继续使用 5-10x2-5/x4 相同的 30→20 层映射，新 routers 按七槽合同确定性初始化。

模型转换仍从干净的 /hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2-5-10-5 在 CPU 终端执行。训练保持 x4 最终合同：8 ranks、每卡 microbatch 4、GA 32、effective global batch 1024、context 1024；直接流式读取远程挂载 parquet，按排序后 shard index modulo 8 固定分片，不在正式训练中复制到 /dev/shm。训练目标为三分之一历史 epoch，即 3,081 optimizer steps；warmup 155 steps，LR 从 1e-3 cosine 降至 1e-4；每 500 步和最终步保存，只保留最近 3 个完整 checkpoint。Stage-1、smoke、resume 和 formal 提交入口均使用 pdgpu-3090。完整合同和命令见 code/RSmol/text_5_10x6_5_mesh/README.md。

## 2026-09-27：文本 5-10x4-5 MeSH 隔离训练线代码就绪

新增隔离文本路线 5-10x4-5-mesh：20 个物理层执行 50 个逻辑层，十层中段循环四次，使用 7 个瞬时记忆槽和 5 组独立 write/read routers。训练保持旧文本 5-10x2-5 的 8-rank 固定 parquet 分片分配、microbatch 8、GA 16 和 1024-token 合同；正式训练固定为 2 个 epoch，每 epoch 9,244 optimizer steps，总计 18,488 steps，925-step warmup，LR 从 1e-3 cosine 降至 1e-4。每 500 steps 和最终步保存 checkpoint，只保留最近三份。

模型转换只在 CPU 终端直接执行，不提供提交 wrapper。所有审计、smoke、resume 和 formal GPU 作业使用 pdgpu-4090。每个训练作业会先把约 24G 的完整 parquet 数据只复制一份到节点共享 /dev/shm，对源目录与 staged copy 做逐 shard footer、行数、字节数和 SHA256 一致性检查，然后 8 个 rank 共同读取。完整命令、文件清单和远程 PASS 边界见 code/RSmol/text_5_10x4_5_mesh/README.md。

## 2026-09-26：原生 Mellow-v0 的 MMAU/MMAR 公平对比评测

原生 Mellow-v0 的 MMAU test-mini 评测已重新锁定到与
`formal_30epochs_20260923_v1/checkpoint-113430` 对照结果相同的协议：使用
MMAU-v05.15.25 的 1000 条完整分母，同时执行 Mellow 作者回复中的小写固定选项 prompt、
129-token prompt、32 kHz/10 秒 MellowWrapper 音频处理、最多 300 tokens 的
top-p filter 后 argmax，并把同一份未预解析预测分别交给作者 choice-label scorer 和新版
MMAU 官方 scorer。新的默认输出目录为
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_v0/mmau_test_mini_mellow_author_reply_matched_smollm2_113430_v2`，避免复用旧结果。

此前没有原生 Mellow-v0 的 MMAR 入口；现在新增
`scripts/evaluate_mmar_mellow_v0.py`、运行脚本和 `pdgpu-4090` 提交入口。它与
`mmar_checkpoint_113430_dual_scoring_v1` 共享官方 MMAR metadata 顺序、完整分母、
固定选项 prompt、首 10 秒音频、32-token 生成上限、动态探测的官方 prediction key，
并将同一份原始预测同时交给官方 MMAR scorer 与 choice-label-prefix scorer。原生
Mellow-v0 固有的 129-token prompt 和 FP32 推理与对照 checkpoint 的 476-token/BF16
能力差异会明确写入 report，不会伪装成完全相同的模型运行合同。两条评测都要求先运行
`run_mellow_v0_artifact_preflight.sh`，当前状态仅为本地代码和静态检查就绪，远程 GPU
分数仍以各自 `evaluation_report.json` 为准。

## 2026-09-26：隔离的 Mellow-faithful SmolLM2 shared-store 路线代码就绪

仅修改 audio_smollm2_135m_mellow_shared_store_configurable_epochs 路线，旧 SmolLM2 fixed-260 shared-store 与全部 MeSH 路线保持原实现。新路线锁定 Mellow training 分支 commit c8204d8eb99b4384fd7a76ad57995731e0c0c2bf，使用完整变长 32 kHz 单声道 waveform store、运行时独立随机 10 秒裁剪、缺失音频槽的随机 filepath1 音频、固定 639-token 布局、Adam 与 epoch-level cosine。

按最新确认改为 Mellow 的 global-batch 几何：8 GPU × microbatch 4 × GA 1，effective global batch 32；968,059 条数据每 epoch 30,251 optimizer steps，30 epochs 共 907,530 steps。每个 epoch 保存 checkpoint，但只保留最后三份。正式训练前必须完成 fresh smoke20、独立 uninterrupted reference22、从 step 20 恢复到 step 22 的精确对照，以及 formal gate。当前状态仅为本地代码与静态检查就绪，远程 GPU 尚未登记 PASS。完整生成和提交命令见 code/RSmol/audio_smollm2_135m_mellow_shared_store_configurable_epochs/README.md。

## 2026-09-25：2～10 次共享递归训练阶段 5～8 代码就绪

从 fixed-T=2 shared-store `checkpoint-011343` 迁移得到的可变递归深度路线，阶段 1～4
（初始化迁移、全深度结构/抽样梯度审计、T=10 正式配置显存预检）已由用户确认远程 PASS。
阶段 5～8 现已使用独立 trainer 和提交入口准备完成，不修改原 fixed-T=2 shared-store 线。
训练时每个 micro-step 由 rank 0 使用独立 CPU generator 均匀采样一个
`T ∈ {2,...,10}`，广播到全部 8 个 rank，并完整反向传播。由于 `T=2` 不使用
`refine_read`，新 trainer 不跨不同 T 使用 DDP `no_sync`；每个 micro-step 都单独完成梯度
同步，再进行 GA=4 累积，避免最后一个 micro-step 恰为 T=2 时早先的 `refine_read` 梯度
停留在 rank 本地。

阶段划分为：阶段 5 隔离训练器与 shared-store staging；阶段 6 fresh smoke20；阶段 7 从
`checkpoint-000020` 精确恢复并续跑到 step 22；阶段 8 仅接受本路线阶段 6/7 PASS report
的 7-epoch formal。深度采样器的 generator state、draw cursor、histogram、8-rank 一致性摘要
与各 rank RNG 一同进入 checkpoint；resume 会逐项校验。968,059 行正式数据对应
3,781 step/epoch、26,467 总 optimizer steps、1,324 warmup steps。远程阶段 6～8 尚未执行，
当前状态只能记为“本地代码与静态检查就绪”，不能记为 GPU PASS。完整命令和文件清单见
`code/RSmol/audio_5_10x2to10_5_mesh_mellow_shared_store/README.md`。

## 2026-09-25：30-epoch shared-store checkpoint-113430 的 MMAU/MMAR 评测

MeSH 与原始 30 层 SmolLM2 shared-store 对比线的默认评测 checkpoint 已切换到各自的
`formal_30epochs_20260923_v1/checkpoint-113430`。checkpoint 仍可通过命令行
`--checkpoint` 或提交 wrapper 的环境变量传入，评测器不再把 epochs、warmup、总步数或
checkpoint 编号写成固定放行标准；shared-store 审计只保留可迁移的完成性证明：
`checkpoint-<step>` 目录名、completion marker、training-state cursor、8-rank RNG、固定
260-token 双槽、shared-store/模型架构合同，以及非空的 bridge/c2l 权重。

MMAU 对两条线均使用 Mellow 作者回复协议：小写 prompt、129-token prompt 截断、最长 300
tokens、FP32、`top_p=0.8` filter 后 argmax、单音频复用 audio1 HTSAT embedding 并分别执行
两次 bridge；原始预测不删除开头标签，同时写出作者字母分数和新版官方诊断。MMAR 同样把
同一份原始预测直接交给两套 scorer：`choice_label_prefix_evaluation.{json,txt}` 比较首个
`)` 前的标签，`official_evaluation.txt` 使用官方 MMAR scorer。answer 无法精确映射 choice、
空预测和逐样本 skip 都保留在完整分母内并计错，不因单行 metadata 问题终止整个评分。

单 GPU 提交入口继续限制为最多 8 CPU、32G MEM：

```bash
bash code/RSmol/run_mmau_test_mini_audio_5_10x2_5_mesh_mellow_shared_store_4090.sh
bash code/RSmol/run_mmar_audio_5_10x2_5_mesh_mellow_shared_store_5090.sh
bash code/RSmol/run_mmau_test_mini_audio_smollm2_5090.sh
bash code/RSmol/run_mmar_audio_smollm2_5090.sh
```

## 2026-09-23：MMAU 改为 Mellow 作者回复协议并保留新版官方诊断

Mellow 原生线与 10-epoch shared-store checkpoint-037810 的 MMAU test-mini 评测已切换到
Mellow 作者在 GitHub issue #5 中给出的复现协议：问题末字符替换为 `?`、拼接小写
`a) ... b) ...` 选项并将整个 prompt 转小写；prompt 按 MellowWrapper 截断到 129 tokens；
音频使用 MellowWrapper 的 32 kHz/10 秒策略，短音频重复后截断，长音频随机截取；生成
最多 300 tokens，执行 `top_p=0.8`、`temperature=1.0` 的 nucleus filter 后 argmax，
不是随机采样。主要比较分数使用作者回复的选择字母规则，即比较预测和带标签答案在首个
`)` 之前的前缀。1000 条仍全部进入分母，skip 仍写空预测并计错。

当前 `MMAU-v05.15.25` 的官方 `evaluation.py` 使用答案正文 token-set `string_match`，与
作者回复的字母 scorer 不同；评测会同时保存两套结果：
`mellow_author_reply_evaluation.{json,txt}` 是与 Mellow 论文/issue 比较的主结果，
`official_evaluation.txt` 和 report 中的 `mmau_v051525_evaluation` 是新版官方诊断结果。
作者字母 scorer 若遇到 answer 因前后空格等 metadata 问题而无法精确映射到 choices，不再
中止整个任务；该行保留在完整分母中、按错误计分，并记录到 `record_errors`。
需要注意，issue 发布于 2025-04-16，而 `MMAU-v05.15.25` 发布于 2025-05-15，后者约修改
25% 问答和 5% 音频；因此这是“作者推理/计分协议在新版数据上的复现”，不能声称精确复现
论文中的 52.11。

shared-store 评测仅改变 MMAU 输入/生成/评分协议，模型槽位仍严格保持训练合同：同一个
audio1 的 Mellow/HTSAT embedding 复用到第二槽，然后 bridge 分别执行两次。Mellow-v0
原生评测仍将同一音频源分别走两个 MellowWrapper 风格预处理与 audio encoder。两条路线
均使用新的输出目录，禁止续用旧 32-token/新版 scorer 输出。

如需先判断旧输出到底有多少差异来自 scorer，可在不加载模型、不重新推理的情况下离线重算
作者字母规则（这不等于完整协议复现）：

```bash
python code/RSmol/scripts/rescore_mmau_mellow_author_reply.py \
  /path/to/old_output/predictions_fixed_order.json \
  --expected-rows 1000 \
  --output-dir /path/to/old_output/author_reply_rescore
```

## 2026-09-23：Mellow-v0 原生 MMAU test-mini 隔离评测线

新增一条不转换权重、不影响现有 RSmol 评测的原生 Mellow-v0 路线。执行顺序固定为：
CPU-only artifact preflight → MMAU parquet 物理顺序前 5 条 smoke → 同一输出目录继续 full
1000 条并调用官方 `evaluation.py`。preflight 从本地 GitHub checkout 构造原生 Mellow，
离线加载本地 SmolLM2-135M 和完整 `v0.ckpt`，严格覆盖 HTSAT、c2l、projection 与
text decoder；只检查 artifact，不运行仓库中的两个 example 音频。

评测沿用当前 MMAU 的官方 metadata/scorer artifact 审计、append-only resume 和完整分母
语义，但推理与主评分改为上节所述 Mellow 作者回复协议。优先读取
`test-mini-audios/<id>.wav`；目录或单个 WAV 缺失时，回退到经 ID/选项审计的 parquet 内嵌
音频。MMAU 单音频源分别执行两次 MellowWrapper 风格 repeat/random-crop，再分别调用
audio encoder；prefix 为 `129 + 1 + 129 + 1 + 129 = 389` tokens。推理使用 FP32、
`top_p=0.8` filter 后 argmax、`temperature=1.0`、LM 默认 cache 参数、最多 300 tokens；
解码文本不删除开头 `a)`--`d)`。
smoke 未请求官方 scorer，因此只能是 `INFERENCE_ONLY_PASS`；full 才能产生可比较的
官方 `PASS`。成功 smoke 会持久化独立 gate；full 缺少该 gate 或 artifact identity 已变化时
会拒绝启动，full 中断后则仍可依靠同一 gate 和 append-only progress 继续。GPU 提交入口
统一为 `pdgpu-4090`、1 GPU、8 CPU、32G MEM：

```bash
bash code/RSmol/run_mellow_v0_artifact_preflight.sh
bash code/RSmol/run_mmau_test_mini_mellow_v0_smoke_4090.sh
bash code/RSmol/run_mmau_test_mini_mellow_v0_full_4090.sh
```

默认输出目录为
`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/mellow_v0/mmau_test_mini_mellow_author_reply_protocol_v1`；
full 会复用 smoke 已完成的前 5 条，不重新推理。远程 preflight/smoke/full 尚未运行，
本地静态检查不能写成远程 GPU PASS。

集群上的同一共享存储可能在不同节点分别解析为 `/hpc_stor03/...` 与
`/mnt/cloudstorfs/...`。preflight gate 将这两个前缀视为同一存储别名，但不会仅凭路径
放行：运行时仍重新核对完整 checkpoint SHA256、snapshot config SHA256、Mellow 源码
逐文件 SHA256 和本地 SmolLM2 config/tokenizer inventory。

## 2026-09-23：文本 5-10-5 Adjacent-layer Average 隔离消融线

新增不训练、直接评测的文本初始化消融线
`SmolLM2-5-10-5-adjacent-average`。它保持原固定 5-10-5 的 20 个物理层、
30 个逻辑层和精确 `0..14,5..14,15..19` 执行轨迹不变；源 SmolLM2-135M
的 0--4 与 25--29 层精确复制，中间层按 `(5,6),(7,8),...,(23,24)`
逐张量使用 FP32 算术平均后转换回原 dtype。转换元数据强制记录 10 组 source
pair、FP32 accumulator 和 0--29 每层恰好使用一次；旧单层抽取 mapping 字段为空，
因此新旧 evaluator 会互相拒绝错误 checkpoint。独立 Stage 3 评测继续使用
HellaSwag、MMLU、GSM8K、ARC-Easy 和 ARC-Challenge 的既有离线官方协议。
转换与评测提交入口均固定 `pdgpu-3090`、单 GPU、8 CPU、32G MEM。代码入口为：

```text
code/RSmol/recursive_model_5_10_5_adjacent_average.py
code/RSmol/scripts/convert_stepwise_5_10_5_adjacent_average.py
code/RSmol/scripts/convert_stepwise_5_10_5_adjacent_average.sh
code/RSmol/run_convert_stepwise_5_10_5_adjacent_average_3090.sh
code/RSmol/scripts/evaluate_stage3_5_10_5_adjacent_average.py
code/RSmol/scripts/evaluate_stage3_5_10_5_adjacent_average.sh
code/RSmol/run_stage3_eval_5_10_5_adjacent_average_3090.sh
```

## 2026-09-23：shared-store 可传 epochs 的隔离训练副本

在不修改原 3-epoch shared-store 入口和当前作业的前提下，新增隔离的
configurable-epochs 提交线。新入口要求显式传入正整数 `--epochs`；模型、完整 manifest
shuffle、固定 260-token prefix、单音频复用 audio1 HTSAT embedding 后两次独立 bridge、
answer-EOS、8×8×GA4、LR `1e-3 -> 1e-4`、checkpoint/resume 和 formal gate 均保持不变。
真实调度按 `steps_per_epoch=floor(rows/256)`、`total_steps=steps_per_epoch*epochs`、
`warmup_steps=ceil(total_steps*0.05)` 计算。当前 968,059 条数据传 `--epochs 10` 时为
3,781 step/epoch、37,810 总步数、1,891 warmup steps。10-epoch smoke20、resume2 和 formal
必须全部显式传 `--epochs 10`；旧 3-epoch report/checkpoint 会因 epochs、shape、warmup 或
checkpoint config 不一致而被拒绝。完整命令见
`code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/README.md`。该路线当前是本地代码就绪，
不表示 10-epoch 远程 smoke/formal 已 PASS。

## 2026-09-22：隔离的整库 node-shared `/dev/shm` 全量打乱训练线

在 shared-store PERF20 通过后，新增隔离训练线
`code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/`。它把完整 v3 unique waveform
store 在每个作业开始时只复制一次到该计算节点的 `/dev/shm`，8 个 rank 通过 mmap
共享同一个 `waveforms.f32` inode；不会给每个 rank 克隆一份完整 waveform store。
metadata/index 与 waveform store 一起暂存，canonical manifest 单独暂存并通过 SHA256
与 store metadata 绑定。训练使用完整 manifest 上的 `DistributedSampler(shuffle=True)`，
每个 epoch 重新生成全局排列后分配互不重叠的 rank slice，不使用六分区 schedule。

该路线恢复旧 3-epoch 的音频槽语义：Mellow HTSAT/c2l/bridge、固定
260-token single/dual prefix、answer-only loss 和受监督的终止
`<|endoftext|>`。独立合同是
`node_shared_unique_store_fullshuffle_fixed260_audio_reuse_answer_eos_v2`，拥有自己的 trainer、
checkpoint config、report、20+2 精确 resume gate、输出根目录与 `pdgpu-5090` 三个提交入口，
不会修改六分区或 online trainer。单音频第二槽复用 audio1 的 HTSAT embedding，再由 bridge 分别计算；正式入口固定 3 epochs、LR `1e-3 -> 1e-4`、5% warmup
向上取整、每 500 step 保存、保留 4 个 checkpoint。完整命令和审计合同见
`code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/README.md`。用户已确认改动前的共享存储
smoke/resume 跑通；本次 fixed260 合同尚待远程重新运行 20+2，旧 compact report/checkpoint
不能用于本次放行或续训。本地检查不代表新合同 GPU PASS。

## 2026-09-21：隔离的固定 260-token 运行时静音槽实验

新增隔离训练线 `code/RSmol/audio_5_10x2_5_mesh_mellow_silence_slot/`。每条样本固定保留两个音频槽和 260-token prefix；单音频样本的第二槽使用模型 forward 内在 GPU 即时创建的全零 waveform，每个含单音频样本的 microbatch 只编码一个静音 waveform，再在 trainable bridge 前展开。它不会新增静音文件、partition store 条目或 CPU→GPU 静音传输。显式双音频样本仍使用两个真实槽；显式相同路径可以复用第一路 HTSAT embedding，但不会被当作静音槽。

独立训练合同为 `component_partitions6_rank_ram_fixed260_runtime_silence_second_slot_answer_eos_v2`，LR 为 `1e-3` 经 5% warmup 后 cosine decay 到 `1e-4`。该线拥有独立 model/data 模块、trainer、checkpoint config、20+2 smoke 门禁、report、输出目录和 `pdgpu-5090` 提交入口；拒绝 compact MeSH、SmolLM2 和 recursive checkpoint 跨合同 resume。完整命令和审计项见 `code/RSmol/audio_5_10x2_5_mesh_mellow_silence_slot/README.md`。

> 历史同步：2026-09-23。本文件仍是新 Codex 会话的首要交接依据，但当前状态以本文最上方的 2026-10-03 补充、当前代码行为和最新远程 report 为准。

## 历史状态快照（截至 2026-09-23；当前状态先读 2026-10-03 补充）

> 状态口径：`远程 PASS` 只表示已有真实 report/log/checkpoint 证据；`代码就绪` 表示本地实现和静态检查完成，不能写成 GPU PASS。新 Codex 必须先读本节，再读对应路线的代码和测试。

项目最初在 SmolLM2-135M 上研究循环语言模型，目前唯一默认主线是 ReasonAQA 音频训练：

```text
已解码 waveform（mono、32 kHz、10 s、float32）
  -> 冻结的 HTSAT AudioSet backbone
  -> 可训练的 Mellow c2l(527->768)
  -> 可训练的 Mellow bridge(768->576->576, avgpool8)
  -> 单音频 130-token / 双音频 260-token prefix
  -> 5-10x2-5 MeSH / SmolLM2-135M
  -> 只对 answer token 计算 causal-LM loss
```

当前默认正式训练是六个连通分量 waveform partition；online full-shuffle 和 node-shared `/dev/shm` 是独立对照/实验路线。早期 64-shard mmap 不再是正式方案。

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/
rsmol_reasonaqa_train_component_partitions6_32k_10s_f32_v2
```

每次只加载一个 partition。每个 DDP rank 将该 partition 的全部唯一 waveform 克隆到自己的匿名 CPU RAM，训练完该 partition 后严格释放并核对每 rank RSS 与 cgroup anon 回落，通过后才加载下一 partition。

当前关键状态：

- 六分区物化：远程 `PASS`，共 968,059 条 QA、54,046 条唯一音频、64.42785263061523 GiB waveform；跨 partition 音频复制为 0。
- partition PERF20：p0、p2 均已远程跑通；完整预加载后稳态训练约 1.6–1.7 秒/step。
- 正式训练前的旧 v1（答案未追加 EOS）smoke：用户已确认两次均 `PASS`：
  - p2 加载 → 10 步 → 释放；p0 加载 → 10 步 → 释放；保存 step-20 checkpoint。
  - 从 step-20 checkpoint resume；p1 加载 → 2 步 → 释放；保存 step-22 checkpoint。
- 2026-09-18 已把训练合同升级为 `component_partitions6_rank_ram_compact_audio_answer_eos_v2`：每条 answer 最后恰好有一个受监督的 `<|endoftext|>`。由于输入/标签合同发生改变，旧 v1 smoke 不能放行 v2 正式训练，必须按相同 20+2 流程重跑。
- 正式训练：准备采用 10 epochs；EOS v2 smoke 和正式作业均尚未登记远程完成。
- 最新新增的 shared-store 路线已完成本地代码、package README 和静态合同测试，但远程 smoke20/resume2/formal 尚未运行；它不影响六分区或 online trainer。
- shared-store `/dev/shm` PERF20 已有远程 `PASS`：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/perf20_shared_waveform_store_tmpfs_20260922_024229830446654-20/perf20_report.json`。该 report 证明共享 store 链路和稳态读取可运行；4090/pdgpu 变更属于当次性能作业，不能直接当作 5090 正式训练结果。
- 正式训练入口会重新读取两个 smoke report，验证训练合同、step 游标、resume 关联、MeSH 30 层轨迹和全部 8 rank 内存释放；验证不通过则拒绝启动。
- 原始 SmolLM2-135M 音频对比线已在本地改造成同一套六分区、compact-prefix、answer-EOS-v2、10-epoch 训练合同，训练 wrapper 使用 `pdgpu-3090`；当前状态为代码就绪，新的 20+2 smoke 与正式训练均尚未登记远程 PASS。
- 2026-09-23 新增原始 SmolLM2-135M 的独立 shared-store configurable-epochs 对比线：从本地 Hugging Face SmolLM2-135M 初始化，使用完整 v3 waveform store、全量 manifest shuffle、固定 260-token 双槽、单音频复用 audio1 HTSAT embedding、双音频分别编码，训练配置目标为 30 epochs（113,430 optimizer steps，5% warmup 为 5,672 steps）。该线使用独立 package/trainer/checkpoint/report/output root 和 `pdgpu-3090` 8-GPU wrapper，仍要求本路线真实 20+2 smoke PASS；当前仅本地代码与静态检查就绪，远程尚未运行。
- 固定 5-10-5 recursive 音频对比线也已改造成六分区、compact-prefix、answer-EOS-v2、10-epoch 合同；保持 20 个物理层和精确 `5-10-10-5` 逻辑轨迹、无 MeSH router/memory，训练 wrapper 使用 `pdgpu-5090`。用户已提供 `partition_formal_eos_v2_10epochs_20260919/checkpoint-037810` 作为完成训练产物；其独立 MMAU/MMAR full 评测代码已就绪，远程 artifact 审计与正式分数尚待评测作业确认。

路线隔离摘要：

| 路线 | 数据/模型定义 | 当前用途 |
|---|---|---|
| MeSH 六分区 | partition store、rank-local CPU RAM preload/release | 默认正式训练 |
| MeSH shared-store | 完整 v3 store 一次复制到节点 `/dev/shm`，8 rank 共享 mmap，全量 manifest shuffle | 新性能/数据生命周期实验 |
| MeSH online | 原始音频在线 decode/resample/crop/pad，完整 manifest shuffle | 速度和初始化后续训对照 |
| MeSH silence-slot | 六分区 + 固定 260，单音频第二槽 GPU 内 zero waveform | 独立槽位实验 |
| SmolLM2 shared-store | 原始 30 层 SmolLM2 + 完整 v3 `/dev/shm` store + 固定 260 双槽 | 30-epoch 同配置对比线 |
| SmolLM2 partition / fixed recursive | 各自文本 backbone 和独立 checkpoint contract | 历史/结构对比基线 |

文本模型默认初始化自第二轮低学习率 MeSH checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
stage4_5_10x2_5_mesh/formal_round2_lr2e-4_2e-5_resume5000_20260908/checkpoint-009244
```

初始化边界必须说清楚：

- MeSH/SmolLM2 文本模型、routers 和 memory 参数：从上述 checkpoint 加载。
- HTSAT：从 AudioSet checkpoint 加载并完全冻结。
- `c2l(527->768)`：随机初始化并训练。
- bridge `768->576->576`：随机初始化并训练；线性层 Xavier uniform，LayerNorm weight=1/bias=0。
- `--mesh-checkpoint` 表示从文本模型开始一次新的音频训练。
- `--resume-from` 只接受本分区音频训练器生成的完整复合 checkpoint，会恢复 LLM、c2l、bridge、optimizer、scheduler、游标和所有 rank RNG，不会重新随机初始化 mapper。

## 1. 工作方式和不可违反的边界

本项目采用“本地代码、远程资产”工作流：

- 本地 Windows 工作区只保存 Python、Shell、测试和文档。
- 模型权重、原始数据、manifest、waveform store、日志和 checkpoint 都在远程 Linux。
- GitHub 只中转代码，不提交音频、权重、parquet、checkpoint 或大日志。
- 本地可做代码修改、`py_compile`、静态测试和 diff 审查；真实 CUDA、HTSAT、数据与内存释放必须以远程 report 为证据。
- 所有 GPU 作业必须通过仓库中的 `vc submit` wrapper；不要在登录节点直接运行 CUDA Python 或 `torchrun`。
- 保留各实验路线隔离。不要把 MeSH、固定 recursive、Parcae、Poisson recursion 或原始 SmolLM2 基线的模型/checkpoint/脚本互相替换。
- 不得因本地测试通过就声称远程 `PASS`。

状态术语：

- **远程 PASS**：用户提供过明确 PASS report、日志或真实 checkpoint。
- **代码就绪**：本地实现和检查通过，但远程尚未确认。
- **历史/对照**：保留用于复现或比较，不是默认主线。

## 2. 环境和远程路径

### 2.1 工作区、环境和资源

```text
本地仓库:
C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge

远程仓库:
/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM

项目代码目录（提交命令通常在这里执行）:
/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol

conda 环境:
/hpc_stor03/sjtu_home/jinwei.zhang/env/miniconda3/envs/rsmol

输出根目录:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol
```

已知远程环境：Python 3.10、PyTorch 2.11.0+cu128、Transformers 4.54.1。

当前正式 wrapper 资源：

```text
queue: route-specific; current MeSH text/audio and official Mellow use pdgpu-3090, while selected comparison/evaluation routes use pdgpu-5090
image: docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1
resources: -c 32 -m 256G -g 8 -n 1
```

### 2.2 模型与外部代码

```text
原始 SmolLM2:
/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2

当前文本 MeSH 初始化 checkpoint:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10x2_5_mesh/
formal_round2_lr2e-4_2e-5_resume5000_20260908/checkpoint-009244

Mellow 官方代码（历史 checkout；当前 vendored 训练目录见上方 2026-10-03 补充）:
/hpc_stor03/sjtu_home/jinwei.zhang/code/mellow-main

当前 vendored Mellow training:
/hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol/mellow_official_training_c8204d8

HTSAT 官方代码:
/hpc_stor03/sjtu_home/jinwei.zhang/code/HTS-Audio-Transformer-main

HTSAT AudioSet checkpoint:
/hpc_stor03/sjtu_home/jinwei.zhang/models/HTSAT/HTSAT_AudioSet_Saved_1.ckpt
```

### 2.3 数据、manifest 和当前 partition store

```text
ReasonAQA metadata:
/hpc_stor03/sjtu_home/jinwei.zhang/data/reasonaqa/{train,val,test}.json

AudioCaps:
/hpc_stor03/sjtu_home/jinwei.zhang/data/audiocaps_v2/{train,val,test}

Clotho v2.1:
/hpc_stor03/sjtu_home/jinwei.zhang/data/clotho_v2_1/{development,validation,evaluation}

ClothoAQA audio:
/hpc_stor03/sjtu_home/jinwei.zhang/data/clotho_aqa_audio/audio_files

最终 drop12 train manifest:
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10_5_mellow/preflight/
stage1_with_clotho_aqa_v2_drop12/reasonaqa_train.jsonl

当前六分区 waveform store:
/hpc_stor03/sjtu_home/jinwei.zhang/data/
rsmol_reasonaqa_train_component_partitions6_32k_10s_f32_v2
```

完整 unique waveform store（shared-store 路线）：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/
rsmol_reasonaqa_train_unique_waveforms_32k_10s_f32_v3
```

v3 store 的固定文件是 `metadata.json`、`index.jsonl` 和 `waveforms.f32`；metadata 必须为 `status=PASS`、`format=manifest_unique_fixed_waveform_store_v1`，并记录 manifest/index/waveform identity。v3 是预处理 waveform，不是 HTSAT feature。shared-store 作业会把它连同 metadata/index 复制到本节点 `/dev/shm`，不会修改 persistent store。

## 3. 当前文本 backbone：5-10x2-5 MeSH

核心实现：

```text
code/RSmol/recursive_model_5_10x2_5_mesh.py
```

结构合同：

- SmolLM2-135M hidden size 576。
- 20 个物理 decoder layers：prefix 5 + shared middle 10 + suffix 5。
- 30 个逻辑执行位置：`5 + 10 + 10 + 5`。
- 中间 10 个物理层固定循环两次；不是 Poisson 动态深度。
- 5 个 memory slots。
- 三个阶段分别有 3 个 write routers 和 3 个 read routers，共 6 个独立线性 router。
- memory 是单次 forward 内的状态，不跨样本、batch 或 optimizer step 持久化。
- 训练 forward 使用 `use_cache=False`。

首个真实 optimizer step 会审计：

- 逻辑层轨迹精确匹配 `5-10-10-5`。
- 两次 middle loop 输入/输出都有有限梯度。
- 6 个 router 都有有限梯度。
- 10 个 shared middle 物理层都获得有限梯度。

PERF20 和当前 partition trainer 为避免 router 统计中的额外 GPU→CPU 同步，关闭逐 forward router 数值统计，但仍保留首步 router 参数梯度与完整逻辑轨迹审计。router/memory 参数本身仍正常训练。

## 4. 当前音频模型与精确序列合同

核心文件：

```text
code/RSmol/audio_5_10x2_5_mesh_mellow/model.py
code/RSmol/audio_5_10x2_5_mesh_mellow/data.py
```

### 4.1 Waveform 和 HTSAT

当前 partition 中保存的不是 HTSAT tokens，而是已经完成以下预处理的 waveform：

- mono；
- 32 kHz；
- 取前 10 秒，过短右侧补零；
- 固定 `[1, 320000]`；
- little-endian float32；
- 每条 waveform 1,280,000 bytes。

训练时 waveform 仍会进入 HTSAT。HTSAT backbone 全部 `requires_grad=False` 且保持 `eval()`；不能把 waveform store 描述成“已经离线算好 HTSAT feature”。

HTSAT/Mellow 路径输出 latent/CLS 等价特征和 527 类 framewise event-presence，Mellow `c2l` 将 527 维映射到 768 维。

### 4.2 Mapper

可训练 mapper 包括：

```text
c2l: Linear(527 -> 768)
bridge:
  Linear(768 -> 576, bias=False)
  + GELU
  + Dropout(0.5)
  + Linear(576 -> 576, bias=False)
  + residual
  + LayerNorm
  + CLS-preserving temporal avgpool8
```

每段音频输出精确 129 tokens：1 个 CLS/global token + 128 个下采样 frame tokens。

### 4.3 单/双音频 prefix

新的 partition 训练路线启用 `compact_single_audio_prefix=True`：

```text
真实单音频样本:
[audio1:129] [separator:1] [prompt] [answer]
prefix = 130

双音频样本:
[audio1:129] [separator:1] [audio2:129] [separator:1] [prompt] [answer]
prefix = 260
```

单槽/双槽按 manifest 的结构字段判断，不仅看两个路径是否相同：

- manifest 缺少第二音频、`audio2_reused=true`：真实单槽，prefix 130。
- manifest 明确存在两个槽，即使路径相同：仍是双槽，prefix 260；允许复用相同 waveform/embedding 计算，但不删除第二槽。

separator 从 tokenizer/model 词表解析，SmolLM2 当前通常使用 `!`，代码不硬编码词表 ID。

### 4.4 Prompt、answer、padding 和 loss

```text
prompt/question: 最多 129 tokens，add_special_tokens=True
answer 正文:     最多 249 tokens，add_special_tokens=False
answer 终止:     手动追加且只追加一个 <|endoftext|>
answer 总长:     最多 250 tokens（包含终止符）
```

代码要求 tokenizer 的 `<|endoftext|>` ID 与 `eos_token_id` 完全相同。若原始 answer 尾部已经含一个或多个 EOS，会先去掉尾部 EOS，再追加一个，保证每条 answer 恰好以一个 EOS 结束。EOS 位于 answer 区间内，`attention=1` 且 label 是真实 token ID，因此参与 causal-LM loss。即使 tokenizer 用 EOS 兼任 pad token，右侧 batch padding 仍为 `attention=0, label=-100`，不会进入 loss。

上下文上限：

```text
单音频最大: 130 + 129 + 250 = 509
双音频最大: 260 + 129 + 250 = 639
模型保护上限: 768
```

每条样本先独立构造真实 `prompt + answer`，之后才做 batch 右侧 padding。单/双音频可自然混在同一个 batch；每条样本先按自己的 130/260 prefix 拼接，再将完整多模态序列右侧补齐。

直接参与 loss 的区域严格如下：

| 区域 | attention | label |
|---|---:|---:|
| audio prefix | 1 | `-100` |
| separator | 1 | `-100` |
| prompt/question | 1 | `-100` |
| answer 正文及末尾 `<|endoftext|>` | 1 | 真实 token ID |
| batch padding | 0 | `-100` |

底层 Hugging Face causal-LM loss 做正常 one-token shift：第一个 answer token 由最后一个 prompt token预测，之后逐 token 自回归。audio 与 prompt 不作为监督目标，但它们是预测 answer 的上下文，因此 answer loss 会经由它们向 mapper 和 LLM 传播梯度；这是预期语义。

### 4.5 冻结和可训练参数

冻结：

- HTSAT backbone 全部参数；
- Mellow wrapper 中除 `c2l` 外的全部参数。

训练：

- `c2l(527->768)`；
- 768→576→576 bridge；
- 完整 MeSH/SmolLM2，包括 embeddings、20 个物理层、routers、memory 参数和 LM head。

optimizer 只接收 `requires_grad=True` 的参数。启动时 `trainable_parameter_audit()` 会硬检查 HTSAT frozen、wrapper 只有 c2l 可训练、c2l/bridge/MeSH 均处于训练模式。

## 5. ReasonAQA manifest 和六分区数据

最终用于分区规划的 train manifest SHA256：

```text
14cd324e4c78ba289c1d6b2ac26ba702f70d86ffc069536327bbd7cbd935c055
```

相关统计：

```text
QA rows:                    968,059
same-audio rows:            764,494（早期路径相同统计；结构单槽以 manifest 字段为准）
distinct two-audio rows:    203,565
unique audio:               54,046
total QA audio incidences:  1,171,624
```

构建方法：

1. 统计双音频关联图。
2. 对音频图做 union-find，完整连通分量不能拆开。
3. 将连通分量装箱到 6 个 partition。
4. 每条 QA 只属于一个 partition；其引用的所有音频都在本区。
5. 每个唯一音频只物化一次，跨 partition 复制为 0。
6. 从原唯一 waveform store 顺序复制成六个自包含 fixed-stride store。
7. 校验 manifest/index/waveform SHA256、payload 总字节数和抽样字节一致性。

远程 v2 物化结果：

```text
status: PASS
duplicated_audio: 0
total waveform: 64.42785263061523 GiB
source_payload_sha256_reverified: true

partition 0: 278,680 QA, 3,839 audio, 约 4.576 GiB
partition 1-5: 各约 137,876 QA、约 10,040 audio、约 11.97 GiB
```

partition 0 对应不可拆分的大型 Clotho 连通分量，因此在零复制条件下六份 QA 数量不可能严格均衡；这是已知且由用户接受的结果，不是物化错误。

规划与物化脚本保留用于审计/复现：

```text
code/RSmol/scripts/prepare_unique_audio_waveform_store.py
code/RSmol/scripts/plan_reasonaqa_component_partitions.py
code/RSmol/scripts/materialize_reasonaqa_component_partitions.py
```

### 5.1 三种数据读取链路（必须区分）

| 路线 | 完整 waveform 的位置 | rank 如何取样 | 当前用途 |
|---|---|---|---|
| online | 远程/本地文件系统的原始 wav | 完整 manifest 上的 `DistributedSampler` | 速度对照、初始化后在线训练 |
| six-partition | 每次加载一个 partition；每个 rank clone 到自己的匿名 CPU RAM | partition schedule + rank-local row slice | 当前默认正式训练 |
| shared-store | 完整 v3 store 一次复制到本节点 `/dev/shm`；8 rank mmap 同一文件 inode | 完整 manifest 上的 `DistributedSampler(shuffle=True)` | 新的共享内存/全量 shuffle 实验 |

shared-store 的完整链路是：

```text
远程 persistent v3 store + canonical manifest
  -> 作业启动时复制到 /dev/shm/rsmol_shared_train_<RUN_ID>
  -> metadata/index/manifest SHA256、格式、文件大小审计
  -> 8 rank mmap 同一个 waveforms.f32 inode
  -> 每个 epoch set_epoch，完整 manifest 全局打乱并分发互斥 row indices
  -> 每个 rank 当前 microbatch 读取 8 条 waveform，stack 成小型 CPU batch
  -> CPU batch 搬到本 rank GPU，进入 HTSAT/c2l/bridge/文本模型
```

这里“共享一份”指完整 `waveforms.f32` 的底层 `/dev/shm` 文件和 mmap inode 共享；每个 rank 仍有自己的 manifest/index Python 对象、DataLoader、当前 CPU batch 和 GPU tensor。shared-store 固定 `num_workers=0`，不会有 DataLoader worker 预取历史 batch；当前 microbatch 结束后 waveform batch 失去引用并由 allocator 复用。allocator 不保证 RSS 立刻下降，但不应随 step 线性增长。GA=4 累积的是 GPU 参数梯度，不是四份 CPU waveform。

## 6. 当前正式训练合同：MeSH 六分区默认主线

默认六分区正式入口：

```text
code/RSmol/scripts/train_audio_partitioned_5_10x2_5_mesh_mellow_ddp.py
code/RSmol/scripts/train_audio_partition_formal_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/run_audio_partition_formal_5_10x2_5_mesh_mellow_5090.sh
```

六分区训练器是默认主线。`train_audio_5_10x2_5_mesh_mellow_ddp.py --gate FORMAL` 是独立的 online full-shuffle 对照入口；它与六分区的 store、数据生命周期、smoke gate、checkpoint contract 不同，不要混用。

### 6.1 Batch、优化器与调度器

```text
world size:                  8
micro batch per GPU:         8
gradient accumulation:       4
effective global batch:      8 * 8 * 4 = 256
precision:                   BF16 autocast
optimizer:                   AdamW
betas:                       (0.9, 0.95)
weight decay:                0.1
max LR:                      1e-3
min LR:                      0
warmup:                      ceil(total optimizer steps * 5%)
after warmup:                cosine decay to min LR
gradient clipping:           0.5, error_if_nonfinite=True
DDP broadcast_buffers:       False
DDP find_unused_parameters:  False
NCCL timeout:                30 minutes
NCCL async error handling:   enabled in shell wrapper
```

当前计划的 10 epochs：

```text
optimizer steps/epoch:  floor(968059 / 256) = 3781
total optimizer steps:  3781 * 10 = 37810
warmup steps:           ceil(37810 * 0.05) = 1891
```

如果显式传 `--warmup-steps`，必须精确等于上述公式，否则硬失败。

当前 loss reduction 需要准确描述：每个 rank 的每个 microbatch 由 HF 对所有非 `-100` answer tokens 求 mean，再除以 GA=4 反传；DDP 对 rank 梯度平均。因此目标是各 microbatch token-mean 的等权组合，不是把整个 256 样本的全部 answer token 先求总和再除以全局 token 数。除非用户明确决定改变目标函数，不要擅自重写 reduction。

### 6.2 Epoch、partition 顺序和分区内 shuffle

每 epoch 固定 3781 optimizer steps：

- partition 0：`floor(278680/256)=1088` 步，即 278,528 条；shuffle 后丢弃 152 条，不重复。
- partition 1–5：合计 2693 步；用累计平衡分配 538/539 步。
- 如果某个小 partition 的配额比实际 QA 多，缺额只从该 partition 本 epoch 已打乱序列的开头补齐；绝不跨 partition。
- 每个 partition 内所有 QA 统一 shuffle；单槽和双槽自然混合，不分池。
- 每个 epoch 重新生成确定性 partition 顺序和分区内 shuffle。
- partition 0 只能出现在位置 0–4，绝不放在最后。
- shuffle plan 会计算 SHA256；中途 resume 必须重新生成相同 plan 并匹配 hash。

默认 `seed=0` 时前三个 epoch 的分区顺序：

```text
epoch 1: [2, 1, 4, 3, 0, 5]
epoch 2: [0, 2, 1, 5, 4, 3]
epoch 3: [4, 5, 3, 0, 2, 1]
```

### 6.3 一个 partition 的完整生命周期

1. 验证根 materialization report 和当前 partition metadata。
2. 验证 `PASS`、零复制、ID、manifest/index SHA256、waveform 文件字节数。
3. 每个 rank 打开当前 partition store。
4. 每个 rank 按本地 audio ID 顺序将所有 waveform `.clone()` 到本进程匿名 CPU RAM。
5. 检查 resident audio 数、总字节、miss 数且 eviction=0。
6. 8 rank barrier；打印 `[partition-train] loaded ...`。
7. 构造该 epoch/partition 的确定性全局 QA shuffle 和 optimizer-window plan。
8. 每个 global step 的 256 条按 rank 切成 32 条；每 rank 再运行 4 个 microbatch，每个 8 条。
9. BF16 forward、answer-only loss、GA backward、clip、AdamW、scheduler。
10. 分区训练期间 waveform cache 的 miss/clone/resident 数必须不变，即不再读 store。
11. 分区结束 CUDA synchronize，删除 batch/plan/cache/dataset/tensor 引用，关闭 mmap。
12. 执行 `gc.collect()` 和 Linux `malloc_trim(0)`。
13. barrier 后最多轮询 120 秒。
14. 每 rank RSS 至少下降 `partition waveform bytes * 70%`。
15. cgroup anon 至少下降 `partition waveform bytes * 8 * 70%`。
16. 任一释放检查失败即硬失败，绝不加载下一 partition。

### 6.4 日志

rank 0 在以下时机打印 step 日志：

- 全局 step 是 10 的倍数；
- 当前 partition 最后一步（即使不是 10 的倍数）。

格式：

```text
[partition-train] step=180/37810 p2 180/538 loss=1.234567 lr=0.000095238 1.993s
```

其中：

- `loss` 是 rank 0 上当前 optimizer step 四个 microbatch loss 的算术平均，不是 8 rank 聚合的全局 loss。
- `lr` 是该 optimizer step 在 `optimizer.step()` 时实际使用的 LR。
- JSON report 仍保存每一步的 loss、LR、耗时和单/双/混合槽型标记。
- partition 加载完成和释放完成另有日志；完整内存/cgroup 数据写入 `partition_training_report.json`。

### 6.5 Checkpoint、保留与 resume

```text
save_every:           500 optimizer steps
checkpoint_retention: 4
final step:           always saved
```

checkpoint 使用临时目录完整写入并检查 required files 后原子发布。保存内容：

- 完整 MeSH/SmolLM2；
- c2l 与 bridge；
- optimizer、scheduler；
- global step 和 segment/partition-step 游标；
- 当前 plan hash；
- 8 个 rank 的 Python/Torch/CUDA RNG；
- partition inventory、hash、完整 schedule；
- prefix、batch、LR、warmup、timeout、释放阈值；
- HTSAT/Mellow 路径与 Mellow 源码 SHA256。

可在 partition 中间 resume。resume 必须使用新的空 output dir，并保持 epochs、seed、batch、LR、保存策略、timeout、释放阈值、partition inventory 和 Mellow provenance 完全一致。旧固定-260 prefix 音频 checkpoint、旧 Stage 7 checkpoint、文本 checkpoint 均不能作为本训练器的 `--resume-from`。

### 6.6 正式训练前 smoke gate

Smoke 入口：

```text
code/RSmol/scripts/train_audio_partitioned_5_10x2_5_mesh_mellow_ddp.py --mode smoke
code/RSmol/run_audio_partition_smoke20_5_10x2_5_mesh_mellow_5090.sh
```

固定 smoke schedule：

```text
p2: preload -> train 10 -> strict release
p0: preload -> train 10 -> strict release
save checkpoint-000020

new job/output dir, resume checkpoint-000020
p1: preload -> train 2 -> strict release
save checkpoint-000022
```

旧 v1 的两次 smoke 已由用户确认远程通过，但它们没有 EOS 标签，不能用于当前 v2 正式 gate。必须用当前代码重新运行上述两次 smoke，并从新的输出目录传入 v2 report：

```text
--smoke20-report .../partition_training_report.json
--smoke-resume-report .../partition_training_report.json
```

正式 gate 会核对：`training_contract=component_partitions6_rank_ram_compact_audio_answer_eos_v2`、status、mode、inventory、seed、0→20 与 20→22 游标、segment 步数、30 层轨迹、每段 8-rank RSS/cgroup release，以及 resume report 是否确实指向第一次的 checkpoint-000020。

### 6.7 10 epochs 正式提交模板

必须将 smoke report 替换为远程真实 PASS 路径：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol

SMOKE20_REPORT=/actual/eos_v2_smoke20/output/partition_training_report.json
SMOKE_RESUME_REPORT=/actual/eos_v2_resume2/output/partition_training_report.json
FORMAL_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/partition_formal_eos_v2_10epochs_20260918

bash run_audio_partition_formal_5_10x2_5_mesh_mellow_5090.sh \
  --output-dir "$FORMAL_DIR" \
  --epochs 10 \
  --smoke20-report "$SMOKE20_REPORT" \
  --smoke-resume-report "$SMOKE_RESUME_REPORT"
```

默认 seed 为 0。如果 smoke 使用了其他 seed，正式命令必须传同一 `--seed`。

### 6.8 从六分区 checkpoint 仅初始化权重的在线训练对照

在线入口新增 `--init-from-audio-checkpoint`，它与 `--resume-from` 互斥。初始化源必须是完整的 `component_partitions6_rank_ram_compact_audio_answer_eos_v2` checkpoint；入口严格核对 completion marker、MeSH/mapper、130/260 prefix、answer EOS、HTSAT/Mellow 路径与 provenance、checkpoint 目录名/marker/training-state/cursor 的 global step 一致性。

该模式只加载 `mesh_model`、bridge 和 c2l；HTSAT 仍从当前命令指定的外部 checkpoint 加载并冻结，不加载源 checkpoint 的 optimizer、scheduler、RNG 或训练游标，新训练从 global step 0 开始。数据仍由 `ReasonAQADataset` 在线解码、mono、重采样到 32 kHz、截取前 10 秒并右侧补零；`DistributedSampler(shuffle=True)` 每个 epoch 对完整 manifest 全局重排，再为各 rank 分配互斥样本，不使用六分区 store。

FORMAL 的 8 GPU、microbatch 8、GA 4、save every 500 和 retention 4 仍固定；`--epochs`、`--max-lr`、`--min-lr` 现在是显式可传超参数，warmup 强制为 `ceil(actual_total_optimizer_steps * 0.05)`。这一入口生成的新 checkpoint 合同为 `online_reasonaqa_full_shuffle_compact_audio_answer_eos_v2`，可以用 `--resume-from` 完整恢复，但旧在线 checkpoint 不能冒充新合同 resume。

当前两轮对照训练的目标初始化源是：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/
partition_formal_answer_eos_v2_10epochs_20260918/checkpoint-037810
```

提交命令：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol

INIT_CHECKPOINT=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/partition_formal_answer_eos_v2_10epochs_20260918/checkpoint-037810
TRAIN_MANIFEST=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10_5_mellow/preflight/stage1_with_clotho_aqa_v2_drop12/reasonaqa_train.jsonl
OUTPUT_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/online_fullshuffle_init037810_2epochs_lr2e-4_2e-5_20260920

bash run_audio_formal_5_10x2_5_mesh_mellow_5090.sh \
  --init-from-audio-checkpoint "$INIT_CHECKPOINT" \
  --train-manifest "$TRAIN_MANIFEST" \
  --output-dir "$OUTPUT_DIR" \
  --epochs 2 \
  --max-lr 2e-4 \
  --min-lr 2e-5
```

在当前 968,059 条 manifest、8×8×GA4 配置下，预期每 epoch 3,781 个 optimizer steps，两轮共 7,562 steps，warmup 自动计算为 379 steps。不要传 `--resume-from`，也无需手动传 `--warmup-steps`。

### 6.9 Shared-store 全量 shuffle 隔离训练线

当前实验直接复用这条独立路线，合同为 `node_shared_unique_store_fullshuffle_fixed260_audio_reuse_answer_eos_v2`。恢复旧 3-epoch 的固定 260-token 双槽，单音频复用 HTSAT embedding 后分别调用同一个 bridge（保留两次 dropout），并保留 answer-EOS 监督。完整 v3 unique store 每个作业只复制一次到节点 `/dev/shm`，8 个 rank mmap 同一个 `waveforms.f32` inode；不使用六分区 schedule，不给每个 rank 克隆完整 store，不重复解码/重采样/crop/pad。

实现和完整合同：

```text
code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/README.md
code/RSmol/scripts/stage_audio_shared_store_5_10x2_5_mesh_mellow.sh
code/RSmol/scripts/train_audio_shared_store_5_10x2_5_mesh_mellow_ddp.py
code/RSmol/run_audio_shared_store_smoke20_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/run_audio_shared_store_resume2_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/run_audio_shared_store_formal_5_10x2_5_mesh_mellow_5090.sh
```

入口：

```text
code/RSmol/run_audio_shared_store_smoke20_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/run_audio_shared_store_resume2_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/run_audio_shared_store_formal_5_10x2_5_mesh_mellow_5090.sh
```

smoke 初始运行固定 step 0→20，发布 `checkpoint-000020`；resume 必须从 `epoch=0,batch_in_epoch=80,global_step=20` 开始，恢复 optimizer/scheduler/RNG，运行 20→22 并发布 `checkpoint-000022`。formal gate 检查两个 report 的合同、store identity、seed、初始化源、调度、MeSH 轨迹/梯度审计和 answer-only/EOS mask。三种运行均固定 3 epochs 调度、max LR `1e-3`、min LR `1e-4`、5% warmup 向上取整；当前 968,059 条数据对应 3,781 step/epoch、11,343 总步数、568 warmup steps。formal 从文本 MeSH 初始化重新训练，每 500 step 保存、保留 4 个 checkpoint。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
SHARED=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow_shared_store

bash run_audio_shared_store_smoke20_5_10x2_5_mesh_mellow_5090.sh \
  --output-dir "$SHARED/smoke20_YYYYMMDD"

bash run_audio_shared_store_resume2_5_10x2_5_mesh_mellow_5090.sh \
  --resume-from "$SHARED/smoke20_YYYYMMDD/checkpoint-000020" \
  --output-dir "$SHARED/resume2_YYYYMMDD"

bash run_audio_shared_store_formal_5_10x2_5_mesh_mellow_5090.sh \
  --smoke20-report "$SHARED/smoke20_YYYYMMDD/shared_store_training_report.json" \
  --smoke-resume-report "$SHARED/resume2_YYYYMMDD/shared_store_training_report.json" \
  --output-dir "$SHARED/formal_3epochs_YYYYMMDD"
```

本路线本地已通过 Python 编译和独立静态合同测试；用户确认旧 compact 共享路线 smoke/resume 跑通，本次 fixed260 版本须用新输出目录重新运行，formal 从头初始化，不能延续旧 10-epoch 音频权重。staging 时间单独写入 report，不计入 optimizer step timing；退出时只删除本次精确的 `/dev/shm/rsmol_shared_train_<RUN_ID>` 目录。

## 7. 性能优化实验：保留的结论

详细历史 report 位于远程输出目录和旧聊天，本文只保留对当前设计有用的因果结论。

### 7.1 为什么不继续在线读取

原始在线读取具有严重且随机的 rank 长尾：data/forward/backward 的慢 rank 在不同 step/rank 间漂移，整个 DDP step 被最慢 rank 拖住。DataLoader `num_workers=2/rank`、64 CPU 核没有改善，反而受共享存储并发与调度影响。

四组 warm/cold 对照表明，主要损失来自 waveform 及时供应，不是文本 tokenization/collate：

- 在线路径稳态约 18.9 秒/step。
- waveform/full preload 可到约 1.6–1.7 秒/step。
- waveform preload 与 full preload 仅约 0.7 秒差异，优先解决 waveform I/O 是正确方向。

### 7.2 被放弃或仅保留复现的方案

- 64 个随机 waveform shard + mmap：约 27.5 秒/step，跨 shard 随机访问/page fault 很差；不用于当前正式训练。
- 一个 64.4 GiB 共享 mmap + rank0 page-cache warm：仍产生大量 major/minor faults与 rank 长尾；不用于正式训练。
- 小容量在线 LRU/prefetch：音频命中率低且 producer/consumer 争用，曾约 60 秒/step；不用于正式训练。
- 完整全量 waveform 每 rank 预加载：训练快但 8 rank 内存总量不可接受。
- 完整 v3 store 暂存到节点 `/dev/shm`、8 rank 共享同一 mmap inode 的 shared-store PERF20 已通过；这证明链路可运行，但不等于正式训练已 PASS，也不等于每 rank 有匿名 RAM 副本。

该 PERF20 report 的关键解读：初始化/首次访问开销集中在前几步，稳态 step time 约 0.537 s/step，rank 间平衡良好；它测量的是共享 store 输入链路，不包含正式 trainer 的 20+2 gate、长程 checkpoint 或 10-epoch 训练证明。

### 7.3 当前方案的依据

双音频关联图的完整连通分量允许把全部 64.4 GiB waveform 零复制切成六份。每个 rank 同时只持有一个 partition：

- p0 约 4.576 GiB/rank；
- 最大 partition 约 11.97 GiB/rank；
- 8 rank waveform 总驻留最大约 95.8 GiB，加模型/进程/caches 后在 256 GiB cgroup 中已通过 smoke。

partition PERF20 观测：第一步包含初始化开销，第二步下降，第三步起进入约 1.x 秒稳态。p0/p2 都证明完整分区加载后训练速度接近全量 preload 下限，因此转为当前正式生命周期设计。

### 7.4 PERF20 仍可用于诊断

历史性能入口仍保留：

```text
code/RSmol/scripts/train_audio_5_10x2_5_mesh_mellow_ddp.py --gate PERF20
code/RSmol/scripts/train_audio_perf20_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/run_audio_perf20_5_10x2_5_mesh_mellow_5090.sh
```

它支持 online、warm、waveform/full preload、shared store、rank RAM preload/prefetch、partition rank RAM 等隔离模式及 torch.profiler。它是诊断工具，不是当前正式训练入口。

## 8. 评测与生成

### 8.1 ReasonAQA samples generation 与 router CSV

MeSH 音频 checkpoint 的 ReasonAQA generation 入口：

```text
code/RSmol/scripts/generate_audio_checkpoint_reasonaqa.py
code/RSmol/scripts/generate_audio_checkpoint_reasonaqa.sh
code/RSmol/run_audio_checkpoint_reasonaqa_generation_3090.sh
```

支持默认前五个或 `--sample-indices` 指定 zero-based manifest 行号，并可导出所有 token 位置的 5 个 memory slots × 3 组 × write/read router 权重到 CSV。该入口现已兼容 partition-v2 checkpoint：严格核对 `component_partitions6_rank_ram_compact_audio_answer_eos_v2`、completion marker、130/260 prefix 和 answer-EOS 合同；结构单音频使用 `audio1 + separator1` 的 130-token prefix，显式双音频使用 260-token prefix，router CSV 也按每条样本的真实 prefix 标注 token region。当前默认 checkpoint 为：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/partition_formal_answer_eos_v2_10epochs_20260918/checkpoint-037810
```

### 8.2 MMAU test mini

MeSH 音频 MMAU test mini 已升级到当前 partition-v2 checkpoint，并调用官方 `evaluation.py --input ...`。入口在运行前严格审计 `MMAU-v05.15.25` 的 1000 条 metadata、ID/任务/难度分布、metadata 与 scorer SHA256；模型侧严格核对 compact 130-token 单音频 prefix、768 context、checkpoint completion marker 与 Mellow/HTSAT provenance。正式结果固定保留官方 1000 条分母：完整遍历后的逐样本 skip 会写入空 `model_output` 并由官方 scorer 计错，同时在 report 中保留原因；只有 metadata/parquet 未完整遍历、终态不足 1000 条或其他全局故障才会阻止官方计分。

answer-EOS v2 模型的正常输出是 `c) It is plausible<|endoftext|>`；解码后的 `generated_text` 是 `c) It is plausible`。MMAU/MMAR prompt 已与 ReasonAQA 对齐为 `问题 a) ... b) ... c) ...`，不添加 `Choices:`；MMAR 的五、六选项自动使用 `e)`、`f)`。官方 scorer 使用词集合匹配而不是稳定的选择题字母解析，因此当前协议只在输出开头精确移除 `a)`/`b)`/`c)`/`d)`，再将剩余文本写入 MMAU 的 `model_output` 或 MMAR 自动探测出的官方预测字段；不猜选项、不改正文。原始 `generated_text` 与带特殊 token 的 `generated_text_raw` 均保存在 append-only 审计 JSONL 中。最大生成长度统一为 32 tokens。MMAU 的 parquet/metadata 选项核对只在 parquet 一侧按当前位置移除显式标签，避免把 `F. Scott Fitzgerald`、`J.D. Salinger`、`E-guitar`、`E-bass`、`B:maj/1` 等正文误判为选项标签。

当前 MeSH 文件：

```text
code/RSmol/scripts/evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py
code/RSmol/scripts/evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.sh
code/RSmol/run_mmau_test_mini_5_10x2_5_mesh_mellow_5090.sh
```

默认 checkpoint 是本节 8.1 的 `checkpoint-037810`，队列为 `pdgpu-5090`。smoke 与正式评测必须复用同一 output dir；第二次提交会从前 5 条继续，绝不重复推理已完成样本：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
EVAL_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/mmau_test_mini_checkpoint_037810_strip_label_max32_v2

RSMOL_MMAU_MODE=smoke RSMOL_MMAU_OUTPUT_DIR="$EVAL_DIR" \
  bash run_mmau_test_mini_5_10x2_5_mesh_mellow_5090.sh

# smoke PASS 后，以同一目录续跑全部 1000 条并执行官方计分
RSMOL_MMAU_MODE=full RSMOL_MMAU_OUTPUT_DIR="$EVAL_DIR" \
  bash run_mmau_test_mini_5_10x2_5_mesh_mellow_5090.sh
```

### 8.3 MMAR

MMAR 使用 Hugging Face 下载的 `MMAR-meta.json`、已解压的 `mmar-audio/audio/*.wav` 和下载包内官方 `code/evaluation.py`。HF JSON 与 GitHub JSONL 在顺序、canonical artifact 和预测字段上可能不同；入口会审计官方 ID 集合、modality/category 分布、音频存在性、scorer AST 语义和当前实际 output key，并把预测写成 scorer 可直接接受的 schema。不能手工把 `model_prediction` 或 `answer_prediction` 当作固定字段。音频统一为 32 kHz，短音频补零、长音频取开头 10 秒；选择顺序不打乱。输出保持完整记录，由官方 scorer 原样计分；逐样本 skip 保留在完整官方分母中，只有全局 pipeline failure 才阻断 scorer。

```text
code/RSmol/scripts/evaluate_mmar_5_10x2_5_mesh_mellow.py
code/RSmol/scripts/evaluate_mmar_5_10x2_5_mesh_mellow.sh
code/RSmol/run_mmar_5_10x2_5_mesh_mellow_5090.sh
```

同样使用 `pdgpu-5090`，smoke→full 复用同一个目录完成续跑测试和正式评测：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol
EVAL_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_5_10x2_5_mesh_mellow/mmar_checkpoint_037810_strip_label_max32_v2

RSMOL_MMAR_MODE=smoke RSMOL_MMAR_OUTPUT_DIR="$EVAL_DIR" \
  bash run_mmar_5_10x2_5_mesh_mellow_5090.sh

# smoke PASS 后，以同一目录续跑全部 1000 条并执行官方计分
RSMOL_MMAR_MODE=full RSMOL_MMAR_OUTPUT_DIR="$EVAL_DIR" \
  bash run_mmar_5_10x2_5_mesh_mellow_5090.sh
```

两套评测均写出 `run_config.json`、`progress.jsonl`、`raw_generations.jsonl`、`skipped.jsonl`、`smoke_first5.jsonl`、`official_evaluation.txt` 与 `evaluation_report.json`。MMAU 的官方输入是 `predictions_fixed_order.json`；MMAR 的官方输入是动态字段名的 `predictions_official.json`。若 full 在 scorer 前发生全局故障，代码会覆盖 smoke 留下的 `official_evaluation.txt` 并写入阻断原因，不再保留容易误认成 full 分数的 5 条旧日志。新会话仍应先用以下命令核实文件没有改名：

```bash
rg --files code/RSmol | rg 'mmau|MMAU|mmar|MMAR'
```

### 8.4 原始 SmolLM2 音频基线

当前 partition-v2 训练入口：

```text
code/RSmol/scripts/train_audio_partitioned_smollm2_135m_mellow_ddp.py
code/RSmol/run_audio_smollm2_135m_mellow_smoke20_3090.sh
code/RSmol/run_audio_smollm2_135m_mellow_resume2_3090.sh
code/RSmol/run_audio_smollm2_135m_mellow_formal_3090.sh
```

训练合同为 `smollm2_component_partitions6_rank_ram_compact_audio_answer_eos_v2`。除文本 backbone 是原始 30 个独立物理层的 SmolLM2-135M、没有 MeSH router/memory 外，六分区数据生命周期、130/260 compact prefix、answer EOS、batch/优化器/LR、20+2 smoke、严格内存释放、checkpoint/resume 和 10-epoch 正式配置均与当前 MeSH 主线一致。正式训练同样必须由本路线两个真实 PASS smoke report 放行。

新增的 shared-store configurable-epochs 线与上述 partition-v2 线完全隔离。它从
`/hpc_stor03/sjtu_home/jinwei.zhang/models/SmolLM2` 的标准 30 层模型初始化，复用当前
MeSH shared-store 的完整 v3 `/dev/shm` store、全量 manifest shuffle、8 GPU × microbatch 8 ×
GA 4、AdamW、`1e-3 -> 1e-4` cosine 和 save-500 配置，但固定使用 260-token 双槽：单音频只算
一次 audio1 HTSAT embedding 再分别通过两次 bridge，双音频分别计算 HTSAT embedding。30 epochs
对应 113,430 个 optimizer steps，warmup 严格为 `ceil(113430 * 0.05) = 5672`。独立合同为
`smollm2_node_shared_unique_store_fullshuffle_fixed260_audio_reuse_answer_eos_v2`，没有 MeSH
router/memory、递归或共享层，不能与 partition、MeSH 或 recursive checkpoint/report 混用。

```text
code/RSmol/audio_smollm2_135m_mellow_shared_store/README.md
code/RSmol/scripts/train_audio_smollm2_shared_store_135m_mellow_ddp.py
code/RSmol/scripts/train_audio_smollm2_shared_store_configurable_epochs_135m_mellow_ddp.py
code/RSmol/run_audio_smollm2_shared_store_smoke20_configurable_epochs_135m_mellow_5090.sh
code/RSmol/run_audio_smollm2_shared_store_resume2_configurable_epochs_135m_mellow_5090.sh
code/RSmol/run_audio_smollm2_shared_store_formal_configurable_epochs_135m_mellow_5090.sh
```

这条新线当前是“本地代码就绪”，远程 smoke20、resume2 和 30-epoch formal 均尚未登记 PASS。

当前 MMAU/MMAR 对比评测 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_smollm2_135m_mellow/
partition_formal_eos_v2_10epochs_20260918/checkpoint-037810
```

基线评测与 MeSH 评测共享同一套官方数据审计、ReasonAQA 小写选项 prompt、开头 `a)`-`d)` 去标签、32-token 生成上限、完整官方分母和 append-only resume 协议；原始生成文本仍完整留在审计记录中。模型后端独立审计标准 30 层 SmolLM2 partition-v2 artifact，并构造 130-token 单音频 compact prefix。两个提交入口均使用 `pdgpu-5090`：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM/code/RSmol

MMAU_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_smollm2_135m_mellow/mmau_test_mini_checkpoint_037810_strip_label_max32_v2
RSMOL_MMAU_MODE=smoke RSMOL_MMAU_SMOLLM2_OUTPUT_DIR="$MMAU_DIR" \
  bash run_mmau_test_mini_audio_smollm2_5090.sh
# smoke PASS 后复用同一目录续跑 1000 条
RSMOL_MMAU_MODE=full RSMOL_MMAU_SMOLLM2_OUTPUT_DIR="$MMAU_DIR" \
  bash run_mmau_test_mini_audio_smollm2_5090.sh

MMAR_DIR=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_smollm2_135m_mellow/mmar_checkpoint_037810_strip_label_max32_v2
RSMOL_MMAR_MODE=smoke RSMOL_MMAR_SMOLLM2_OUTPUT_DIR="$MMAR_DIR" \
  bash run_mmar_audio_smollm2_5090.sh
# smoke PASS 后复用同一目录续跑 1000 条
RSMOL_MMAR_MODE=full RSMOL_MMAR_SMOLLM2_OUTPUT_DIR="$MMAR_DIR" \
  bash run_mmar_audio_smollm2_5090.sh
```

旧的三 epoch、固定 260-prefix checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/audio_smollm2_135m_mellow/
formal_20260911_v1/checkpoint-011343
```

该 checkpoint 只用于历史 generation，不能作为新 partition-v2 trainer 的 `--resume-from`，也不能交给当前 partition-v2 MMAU/MMAR evaluator：

```text
code/RSmol/scripts/generate_audio_smollm2_checkpoint_reasonaqa.py
code/RSmol/run_audio_smollm2_checkpoint_reasonaqa_generation_3090.sh
```

## 9. 历史与对照路线

以下内容保留为必要背景，但不是当前默认工作目标。

| 路线 | 定义 | 当前用途 |
|---|---|---|
| 原始 SmolLM2-135M | Hugging Face 原模型 | 音频基线与转换来源 |
| 15R recursive | 早期循环层实验 | 历史 |
| 固定 5-10-5 | 20 物理层，中间 10 层循环两次，无 MeSH | 独立音频对照 |
| 5-10-5 linear | 非递归线性对照 | 历史 |
| 5-10x7-5 | 中间层固定运行 7 次 | 历史 |
| 5-10xr-5 | 直接 recursion，可用 Poisson 深度 | 历史动态深度对照 |
| 5-10xpoisson-parcae | Parcae 注入递归 | 已完成历史路线 |
| 5-10x2-5 MeSH | 20 物理/30 逻辑、5 memory slots | 当前文本 backbone |
| Audio SmolLM2 | 不循环文本模型 + 同类音频 mapper | 当前对比基线 |

关键隔离规则：

- Parcae 的 `A_bar(h)+B_bar(u)`、特殊 `h0` 和 Poisson 深度不能带入 MeSH。
- 直接 recursion 的 `h0=e` 不能冒充 Parcae。
- 当前 MeSH 音频路线必须使用 `recursive_model_5_10x2_5_mesh.py`。
- 固定 5-10-5 音频对照使用 `recursive_model_5_10_5.py`，无 router/memory。
- 旧 `audio_5_10_5_mellow` 名称主要承载 manifest/HTSAT preflight，不代表当前 MeSH 正式 backbone 是固定 5-10-5。

固定 5-10-5 音频对照曾从以下 checkpoint 初始化并继续训练：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/stage4_5_10_5/
formal-epoch2-continue-20260902_184936/checkpoint-step-009244
```

当前该路线使用新的 partition-v2 trainer，但仍从上述文本 checkpoint 初始化：

```text
code/RSmol/scripts/train_audio_partitioned_5_10_5_recursive_mellow_ddp.py
code/RSmol/run_audio_5_10_5_recursive_mellow_smoke20_5090.sh
code/RSmol/run_audio_5_10_5_recursive_mellow_resume2_5090.sh
code/RSmol/run_audio_5_10_5_recursive_mellow_formal_5090.sh
```

训练合同为 `recursive_5_10_5_component_partitions6_rank_ram_compact_audio_answer_eos_v2`。它必须先完成本路线自己的 EOS-v2 20+2 smoke；旧三轮 composite checkpoint、MeSH/SmolLM2 smoke report 或文本初始化 checkpoint 都不能放行正式训练或作为新训练器的 resume source。

Parcae 历史完成 checkpoint：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/
stage4_5_10xpoisson_parcae_lr8e-4_mb2_ga64_20260903_172047/checkpoint-009244
```

Parcae 的历史运维合同仍被静态测试引用，保留以下最小信息：提交入口是 `run_stage4_5_10xpoisson_parcae_3090.sh`；转换时需要显式设置类似 `RSMOL_5_10XPOISSON_PARCAE_SOURCE_CHECKPOINT=/hpc_stor03/...` 的来源变量；Shell 批量审计范围包括 `scripts/*.sh`。正式训练 report 每个 optimizer step 保存 compact scalar metric per optimizer step，并用 `total_grad_norm_finite_nonzero` 记录梯度范数有限且非零。这些字段属于历史 Parcae 合同，不应复制进当前 partition 音频训练。

## 10. 当前主线文件地图

### 10.1 必读实现

```text
README.md
code/RSmol/recursive_model_5_10x2_5_mesh.py
code/RSmol/audio_5_10x2_5_mesh_mellow/model.py
code/RSmol/audio_5_10x2_5_mesh_mellow/data.py
code/RSmol/audio_5_10x2_5_mesh_mellow_silence_slot/README.md
code/RSmol/audio_5_10x2_5_mesh_mellow_silence_slot/data.py
code/RSmol/audio_5_10x2_5_mesh_mellow_silence_slot/model.py
code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/README.md
code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/data.py
code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/model.py
code/RSmol/scripts/train_audio_partitioned_5_10x2_5_mesh_mellow_ddp.py
code/RSmol/scripts/train_audio_partition_smoke20_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/scripts/train_audio_partition_formal_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/run_audio_partition_smoke20_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/run_audio_partition_formal_5_10x2_5_mesh_mellow_5090.sh
tests/test_audio_partition_training_static.py
tests/test_audio_5_10x2_5_mesh_mellow_static.py
```

### 10.2 数据和性能工具

```text
code/RSmol/scripts/prepare_unique_audio_waveform_store.py
code/RSmol/scripts/plan_reasonaqa_component_partitions.py
code/RSmol/scripts/materialize_reasonaqa_component_partitions.py
code/RSmol/scripts/train_audio_5_10x2_5_mesh_mellow_ddp.py
code/RSmol/scripts/stage_audio_shared_store_5_10x2_5_mesh_mellow.sh
code/RSmol/scripts/train_audio_shared_store_5_10x2_5_mesh_mellow_ddp.py
code/RSmol/scripts/stage_audio_shared_store_configurable_epochs_5_10x2_5_mesh_mellow.sh
code/RSmol/scripts/train_audio_shared_store_configurable_epochs_5_10x2_5_mesh_mellow_ddp.py
code/RSmol/scripts/train_audio_shared_store_smoke20_configurable_epochs_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/scripts/train_audio_shared_store_resume2_configurable_epochs_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/scripts/train_audio_shared_store_formal_configurable_epochs_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/run_audio_shared_store_smoke20_configurable_epochs_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/run_audio_shared_store_resume2_configurable_epochs_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/run_audio_shared_store_formal_configurable_epochs_5_10x2_5_mesh_mellow_5090.sh
code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/README.md
code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/data.py
code/RSmol/audio_5_10x2_5_mesh_mellow_shared_store/model.py
code/RSmol/scripts/stage_audio_smollm2_shared_store_configurable_epochs_135m_mellow.sh
code/RSmol/scripts/train_audio_smollm2_shared_store_135m_mellow_ddp.py
code/RSmol/scripts/train_audio_smollm2_shared_store_configurable_epochs_135m_mellow_ddp.py
code/RSmol/scripts/train_audio_smollm2_shared_store_smoke20_configurable_epochs_135m_mellow_ddp.sh
code/RSmol/scripts/train_audio_smollm2_shared_store_resume2_configurable_epochs_135m_mellow_ddp.sh
code/RSmol/scripts/train_audio_smollm2_shared_store_formal_configurable_epochs_135m_mellow_ddp.sh
code/RSmol/run_audio_smollm2_shared_store_smoke20_configurable_epochs_135m_mellow_5090.sh
code/RSmol/run_audio_smollm2_shared_store_resume2_configurable_epochs_135m_mellow_5090.sh
code/RSmol/run_audio_smollm2_shared_store_formal_configurable_epochs_135m_mellow_5090.sh
code/RSmol/audio_smollm2_135m_mellow_shared_store/README.md
code/RSmol/scripts/train_audio_perf20_5_10x2_5_mesh_mellow_ddp.sh
code/RSmol/run_audio_perf20_5_10x2_5_mesh_mellow_5090.sh
tests/test_audio_perf20_static.py
tests/test_audio_waveform_cache_perf20_static.py
tests/test_audio_shared_store_training_static.py
tests/test_audio_shared_store_configurable_epochs_static.py
tests/test_audio_smollm2_shared_store_configurable_epochs_static.py
tests/test_reasonaqa_component_partitions.py
tests/test_reasonaqa_partition_materialization.py
```

### 10.3 原始 SmolLM2 partition 对比线

```text
code/RSmol/audio_smollm2_135m_mellow/model.py
code/RSmol/audio_smollm2_135m_mellow/data.py
code/RSmol/scripts/train_audio_partitioned_smollm2_135m_mellow_ddp.py
code/RSmol/scripts/train_audio_smollm2_135m_mellow_smoke20_ddp.sh
code/RSmol/scripts/train_audio_smollm2_135m_mellow_resume2_ddp.sh
code/RSmol/scripts/train_audio_smollm2_135m_mellow_formal_ddp.sh
code/RSmol/run_audio_smollm2_135m_mellow_smoke20_3090.sh
code/RSmol/run_audio_smollm2_135m_mellow_resume2_3090.sh
code/RSmol/run_audio_smollm2_135m_mellow_formal_3090.sh
tests/test_audio_smollm2_partition_training_static.py
tests/test_audio_smollm2_135m_mellow_static.py
```

### 10.4 固定 5-10-5 recursive partition 对比线

```text
code/RSmol/audio_5_10_5_recursive_mellow/model.py
code/RSmol/audio_5_10_5_recursive_mellow/data.py
code/RSmol/scripts/train_audio_partitioned_5_10_5_recursive_mellow_ddp.py
code/RSmol/scripts/train_audio_5_10_5_recursive_mellow_smoke20_ddp.sh
code/RSmol/scripts/train_audio_5_10_5_recursive_mellow_resume2_ddp.sh
code/RSmol/scripts/train_audio_5_10_5_recursive_mellow_formal_ddp.sh
code/RSmol/run_audio_5_10_5_recursive_mellow_smoke20_5090.sh
code/RSmol/run_audio_5_10_5_recursive_mellow_resume2_5090.sh
code/RSmol/run_audio_5_10_5_recursive_mellow_formal_5090.sh
tests/test_audio_5_10_5_recursive_partition_training_static.py
tests/test_audio_5_10_5_recursive_mellow_static.py
```

该路线的 MMAU test-mini / MMAR 专用 full 评测入口也已单独新增，默认使用 `partition_formal_eos_v2_10epochs_20260919/checkpoint-037810`，不复用 MeSH 或 SmolLM2 的 checkpoint 加载器与输出目录。官方数据/scorer 层复用既有实现；每个生成 token 核对精确的 `0..14,5..14,15..19` 物理层轨迹，单音频为 130-token prefix、greedy、`use_cache=False`、最多 32 tokens。代码入口及提交命令见 `code/RSmol/audio_5_10_5_recursive_mellow/README.md`；远程评测结果尚未登记。

## 11. 已处理故障与不要重复的误诊

1. SmolLM2 tied embedding 导致转换时缺 `lm_head.weight`：转换器已按 tied-weight 语义处理。
2. MeSH meta tensor `.item()`：router 初始化已改为 meta-safe。
3. 文本 parquet 真正 shard 在 `SmolLM2-135M-10Bsubset/data`。
4. 某次 step 520 NCCL timeout 的根因是单 rank router-collapse 硬检查先退出，不是已经证明的网络故障；collapse 已改 diagnostic/warning。
5. prompt 和 answer 分别 padding 会把 pad 插到二者之间；当前已改为每条真实拼接后再 batch padding。
6. HTSAT checkpoint 必须加载 Mellow wrapper 对应的 child；曾经 official fallback 产生大量 missing/unexpected，当前严格拒绝 mismatch。
7. HTSAT frozen 不等于整条 wrapper `no_grad`：c2l 必须获得梯度，因此 forward 不能用全 wrapper `torch.no_grad()`。
8. 旧 mapper 不是严格 Mellow；当前已使用 c2l、CLS+frames、bias-free residual bridge、dropout 0.5、LayerNorm、CLS-preserving avgpool8。
9. 64-shard mmap 慢不是因为单纯 shard 数量，而是跨文件随机访问/page faults/共享存储长尾；当前正式路线已弃用。
10. shared mmap 被 rank0 warm 不等于每 rank 匿名 RAM；后者才在 PERF20 中达到理想稳态。
11. cgroup 路径可能是 v1/v2 混合；当前代码使用已有 hybrid-safe 探测，正式释放审计要求取得 anon 指标，否则拒绝下一 partition。
12. NCCL 日志停在 `Connected all rings` 不一定挂死：旧 smoke 在首次完整分区加载前没有进度打印，加载最大 partition 可持续数分钟；应先查作业状态与最早 Python exception，不要只看末尾 socket shutdown warning。
13. `loss≈1` 不能证明 prompt 被计入 loss；标签 mask 才是判断依据。模型是否真正利用音频应做正确/置零/打乱音频对照。

## 12. 当前风险与后续注意事项

- 旧 v1 两个 smoke 已由用户确认 PASS；当前 answer-EOS v2 合同必须重新跑 20+2 smoke，旧 report 会被正式 gate 拒绝。
- 原始 SmolLM2 partition 对比线同样必须先在 `pdgpu-3090` 重跑本路线 EOS-v2 的 20+2 smoke；旧三 epoch checkpoint、旧 STAGE7 report 或 MeSH smoke report 都不能放行该路线正式训练。
- 固定 5-10-5 recursive partition 路线已有用户提供的 10-epoch `checkpoint-037810`；新 MMAU/MMAR evaluator 会重新审计其本路线 EOS-v2 合同、37,810 step 完整游标、20-physical/30-logical 结构和 bridge/c2l hash，不会接受旧三轮 composite、文本或其他路线 checkpoint。
- MeSH/SmolLM2 等其余正式训练的远程完成状态仍以对应 checkpoint/report 为准；看到新结果后及时写入 job、output dir、最终 checkpoint 和 report 状态。
- 当前日志 loss 只是 rank 0 的四个 microbatch 平均，不是 8 rank 全局聚合 loss。
- 当前训练没有周期性 validation；模型选择需要另行设计只读评测，不要把 train report 当验证集表现。
- ReasonAQA samples generation、MMAU test-mini 与 MMAR 均已兼容 partition-v2 compact 130-token 单音频 prefix；远程正式分数仍以各自 `evaluation_report.json` 和 `official_evaluation.txt` 为准。
- HTSAT checkpoint 和 Mellow 源码不打包进复合 checkpoint；远程清理外部文件会导致 resume 失败。
- 10 epochs 很长；resume 时必须使用相同 epochs=10 和全部训练合同，否则 checkpoint 校验会拒绝。
- output dir 必须是新的空目录；脚本拒绝覆盖已有输出。
- 若正式训练某个分区 release 失败，不要放宽阈值后直接继续；先检查该 rank 是否仍持有 batch/cache/tensor 引用以及 cgroup anon/RSS 证据。
- shared-store 的 `/dev/shm` staging、mmap 和 persistent store identity 失败时不要退回到六分区或在线路径“顺便继续”；先保留独立 output/report，修复本路线问题后重新从 smoke20 开始。

## 13. 本地质量检查

修改当前主线后至少执行：

```powershell
python -m py_compile code/RSmol/recursive_model_5_10x2_5_mesh.py
python -m py_compile code/RSmol/audio_5_10x2_5_mesh_mellow/data.py
python -m py_compile code/RSmol/audio_5_10x2_5_mesh_mellow/model.py
python -m py_compile code/RSmol/scripts/train_audio_partitioned_5_10x2_5_mesh_mellow_ddp.py
python -m py_compile code/RSmol/scripts/train_audio_shared_store_5_10x2_5_mesh_mellow_ddp.py
python -m py_compile code/RSmol/scripts/train_audio_shared_store_configurable_epochs_5_10x2_5_mesh_mellow_ddp.py
python -m py_compile code/RSmol/scripts/train_audio_smollm2_shared_store_135m_mellow_ddp.py
python -m py_compile code/RSmol/scripts/train_audio_smollm2_shared_store_configurable_epochs_135m_mellow_ddp.py
python -m unittest discover -s tests -p "test_audio_partition_training_static.py"
python -m unittest discover -s tests -p "test_audio_5_10x2_5_mesh_mellow_static.py"
python -m unittest discover -s tests -p "test_audio_shared_store_training_static.py"
python -m unittest discover -s tests -p "test_audio_shared_store_configurable_epochs_static.py"
python -m unittest discover -s tests -p "test_audio_smollm2_shared_store_configurable_epochs_static.py"
python -m unittest discover -s tests -p "test_unique_audio_waveform_store_static.py"
git diff --check
```

本地缺少 Torch/Mellow/HTSAT 或远程权重时，只能说明相关运行测试未执行，不能写成 GPU PASS。

## 14. 新 Codex 会话接手清单

1. 完整阅读本文，先看第 0 节的路线状态和实验边界。
2. 执行 `git status --short`，保护用户已有修改；不要 reset/checkout 覆盖。
3. 阅读目标路线的 model/data/trainer/README/static test，不要只根据 README 猜代码。
4. 明确任务属于六分区正式训练、shared-store、online、silence-slot、历史 PERF20、评测，还是固定 5-10-5/SmolLM2 对照。
5. 旧六分区/固定 MeSH 音频训练默认文本初始化是第二轮 MeSH `checkpoint-009244`；新 7-slot/8-slot 文本转换和各音频路线必须按各自 README 指定的来源 checkpoint，已有音频 checkpoint 只能按其 contract 作为 init/resume。
6. 区分 `--model-path`、`--init-from-audio-checkpoint` 与 `--resume-from`。
7. 六分区仍是历史默认训练主线；shared-store、online、official Mellow 以及新的 7/8-slot 文本/音频路线都是隔离路线，不要交叉使用 smoke report 或 checkpoint。
8. shared-store 必须确认 v3 store、manifest SHA、`/dev/shm` 空间和 8 rank 同 inode 审计。
9. 任何正式提交都要核对两个同路线 smoke report 的实际绝对路径、seed、contract 和 `PASS`。
10. 远程失败时先找最早的 Python traceback/rank；末尾 NCCL `ChildFailedError` 通常只是连带结果。
11. 新的远程 PASS、job、output dir、checkpoint 或超参数确认后立即更新本文。

## 15. 参考资料

- MeSH：<https://arxiv.org/pdf/2510.07739>
- MeSH 官方仓库：<https://github.com/LivingFutureLab/MeSH/>
- Mellow：<https://arxiv.org/pdf/2503.08540>
- HTSAT：<https://github.com/RetroCirce/HTS-Audio-Transformer>
- Parcae：<https://arxiv.org/pdf/2604.12946>

外部论文用于解释设计；当前仓库代码、checkpoint config 和最新远程 report 决定实际实验合同。
