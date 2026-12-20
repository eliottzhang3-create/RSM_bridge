# Samsone356M 发布权重直接Stage2：MMAU-Pro MCQ独立评测

Windows本地核心代码→用户GitHub→远程Linux权重/数据/实际执行。本包复制隔离现有4592题MMAU-Pro评测，接入已验证的schema457模型恢复合同，原454/455评测及训练代码保持不变。无需重新准备音频或manifest，不自动安装、下载、Git提交或远程提交。

## 固定模型和恢复合同

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1/formal_20261220_183725605510456/formal/checkpoints/model--step-4264.ckpt
```

schema457 / MESH_STAGE2_FROM_RELEASED / 两轮最终4264 / cursor[2,0]，五槽MeSH、32物理层47次执行。核完整训练recipe（含Stage1 LR训练设定）、实际行数geometry/context8192/完成scheduler元数据及合同checksum。训练LR只用于来源合同核验，不是推理参数。

`initialization`必须对应原发布Samsone356M bytes/SHA：`8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，没有项目Stage1/base_initialization字段组合。先从发布356M构造和核冻结参照，再安装对应训练decoder并strict加载目标完整FP32 state；已学Projector/LM32/FinalNorm/六路由器weight-bias全部继承。核全键shape/finite、冻结逐值与checksum、embedding-head别名、五具名参数库存、载入后逐tensor相等；不重置路由器、不读取Stage1 checkpoint/训练库，不构造恢复optimizer、moments、训练scheduler、RNG或训练游标。训练schema454/455/456与457不同合同相互拒绝，不查latest。

## 与现有MMAU-Pro评测相同的输入、生成和评分

默认数据根 `/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAUpro`，直接复用 `manifests/mcq_textmatch_v1`、test.parquet和原data/...音频。固定5305源行/4592MCQ/713排除/5039唯一音频/0非法记录及用户回传seal：

```text
ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42
```

调用未修改的manifest.verify重核所有来源/记录摘要、筛选/题序/prompt/音频路径大小。选项2至11槽a)..k)、空/重复选项、GT和原metadata完整保留，不二次筛题。模型只接原问题+题选prompt与有序音频路径，GT/transcription/kwargs不入生成。

音频encoded SHA和文件头/原采样率声道帧数时长CPU审计约读取49GB，正式worker重新核验并在每题解码前后核内容；损坏/非有限/解码失败带ID/路径停止，可修复后续跑，不跳题。路径按完整相对路径+内容SHA支持hpc_stor03/cloudstorfs挂载别名。可覆盖dataset-dir/manifest-dir/parquet/audio-root/audio-zip，仍须同一seal和源内容。原manifest绑定ZIP时，保留同身份data.zip。

FP32、batch1、seed1234、eval/inference_mode、noAMP/noTF32，greedy单beam/max100新tokens/EOS0，逐token完整前缀重算，无KV；MeSH每forward重建五槽，无跨token或题记忆。L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head；每forward核47层/六router/零cache。原native lowercase/ASCII/prune、原题选顺序、精确末尾 ` answer: `、decode/strip；无CoT或强制字母指令。

4162单、413双、17三音频题均按原顺序走原生多音频API：逐段SoundFile FP32→各声道16k sinc→平均mono→各段首30秒或右补480000→Whisper50；encoder/projector每题批处理一次，LM batch1。原生`SEP+audio1+SEP+audio2+SEP...+prompt`，prefix长度`1+51*N+prompt_tokens`，完整prefix+100≤8192，不截断题选。首题、首个双/三音频题进行3步独立五槽公式参考及开关观察hook的完整生成一致核验。长音频只用各段前30秒，spatial_audio325题使用mono，不解释为完整长音频/保留双耳空间信息条件下的成绩。

评分原样复用既有 `data/MMAR/code/evaluation.py` 的 `string_match`，登记GitHub/HF源SHA和函数AST准入；原生成字符串、原GT和全choices传入4592题CPU封装。空答计错，原始完整分母，不先抽字母/映射标签/改正文或以GT映射情况筛题。结果是 **MMAU-Pro MCQ / transferred string-match**，非官方NV-Embed评分/5305总分，不需NV-Embed/Qwen/NLTK。输出总体correct/4592、accuracy、category/audio_count/原始length_type/choices_count分组与空答/max100停止数。可用evaluation-script指定同一受支持MMAR scorer内容的另一挂载路径。

## 本地同步

仓库根审阅sync_files后自行执行，列表包含本包及所需已有运行/测试依赖、证据和RM，不含数据、权重、临时文件或历史删除。

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema457 direct Stage2 MMAU-Pro MCQ evaluation"
git push
```

## 远程提交一个单3090任务

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only

bash code/RSmol/run_samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval_3090.sh mesh --check-args
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval_3090.sh mesh
```

默认已绑定上述checkpoint。check-args仅标准库，不读资产；正式命令先CPU数据和模型准入，释放模型后才一次vc提交。独立`pdgpu-3090/1GPU/8CPU/32G/1node`、原镜像`docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`、mellow_c8204d8/Transformers4.54.1。CPU准入失败零vc。GPU导入Torch前保留容器CUDA隔离，必要时采用GPU_DEVICE_ORDINAL；实际CUDA可用且只见一张卡后才使用cuda0，不猜宿主序号。

只运行完整CPU准入可用：

```bash
bash code/RSmol/run_samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval_3090.sh mesh --preflight-only
```

all是mesh的单任务别名，仍只提交本checkpoint一个任务；二选一，不重复提交。checkpoint/output-dir覆盖使用mesh目标。运行中保持checkout不变。

## 独立输出、恢复和CPU汇总

默认输出：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval_fp32_step4264_v1/mesh/formal_20261220_183725605510456/step-4264/mmau_pro_mcq
```

日志/submission：`code/RSmol/log/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/mesh`，job前缀`356m-rel-s2-pro-mesh`。输出保留run_config/input_catalog/raw_generations/progress/evaluation_report/predictions_textmatch.json和.csv/scoring_report。锁及身份绑定schema457/run/route/checkpoint/manifest/catalog/原生prompt/scorer/source；原454/455或不同权重/数据目录不能混写。逐题fsync-checksum、partial尾备份恢复、同身份只补连续缺失后缀，已完成重提不重生成。中断后重提同一mesh命令即可。

本模型完成PASS后单独汇总，不依赖前两个模型的输出：

```bash
bash code/RSmol/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/run.sh summarize
```

输出根下生成evaluation_summary.json/csv，核完整4592条raw/摘要/单双三音频参考anchor/457合同及prompt准入摘要、复算评分与报告一致；不输出baseline差值。CPU重评分命令：

```bash
RESULT=/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval_fp32_step4264_v1/mesh/formal_20261220_183725605510456/step-4264/mmau_pro_mcq
bash code/RSmol/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/run.sh score --source-output-dir "$RESULT"
```

score和summarize仅标准库，不加载模型、CUDA、PyArrow或音频。

## 本地验证

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests/validate_samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval.py --dependency-dir .hrm_test_runtime/Lib/site-packages --dependency-dir .hrm_test_runtime/audio_packages
```

实际schema457训练producer小模型经真实FP32更新并通过原checkpoint validator，明确合成最终4264元数据；strict全state恢复/已学router继承、错误schema-route-recipe/init/frozen/tie/inventory拒绝。真实小MeSH47 eager/SDPA独立公式、真实WAV/重采样/逐段首30s/mono/多段SEP、完整BPE/>500 prompt/context guard、原MMAR matcher和真实Parquet/5305源行/5039微型WAV/4592完整生成夹具、journal/续跑/来源冲突、禁ML CPU score/summary/preview及真实Bash接口。小encoder/features、发布构造、全量模型生成、CUDA选择和vc为明确夹具；未读远程生产权重/完整音频或跑CUDA显存吞吐与真实准确率，不将夹具分数当实测。已有本地TorchAudio扩展适配仅测试启动器，不替换生产音频后端。
