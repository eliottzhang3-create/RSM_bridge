# Eureka-Audio-Instruct：四卡5090 tracing / angular

四项实验使用原发布 Instruct 模型和已跑通的 `eureka_audio` BF16/SDPA路径。核心代码在本地修改，经GitHub同步；生产权重、数据和结果留在远程Linux。每项单次提交 `pdgpu-5090 / 4GPU / 32CPU / 128G / 1node`，原容器 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，激活已有 `Eureka` 环境，无自动安装。

## 实验定义

| 任务 | 输入与分析 |
|---|---|
| MMAR tracing | 原1000题、四层级；重新筛选全部合格题，28层分别恢复 |
| MMAU tracing | 原test-mini1000题、原perception331/semantic230/reasoning439；全部合格题，28层分别恢复 |
| ReasonAQA tracing500 | 原固定5000池；seed1234全局打乱顺序的前500个合格题，按原池顺序输出 |
| ReasonAQA angular5000 | 同一固定5000池全部使用，最后有效输入位置的29个raw边界 |

tracing由Eureka重新筛选：clean正确、同长静音错误、Pclean(GT)>Psilence(GT)。不足500或无合格题明确报告并非零退出，不补抽、不更换条件。angular不读取tracing的selection，不按正确性筛选；每卡1250题。四项同时提交总申请16张卡，也可依次复用四卡。

原模型完整加载到每个worker各自的一张卡；导入Torch前绑定scheduler可见GPU，Gloo只同步阶段/结果，不进行模型并行或训练DDP。Whisper-large-v3、原MoE、完整Qwen3 28层/2048维均保留。

## 输入、读出与干预

SoundFile FP32解码后沿用Eureka原生mono→16k→pad1280→NumPy mel→3000帧分块，使用完整录音。原生user音频在前、文本在后，完整chat template、enable_thinking=False。保留原问题/选项大小写及原序；旧ReasonAQA prompt已小写化，从`original_record`重建；其余从`question_original/choices_original`恢复。不使用Samsone固定audio50/首30秒/ASCII规范化/answer cue或Mizar PAD17/固定256/EOT。

分析MCQ追加`Answer with only the lowercase option letter.`，yes/no追加`Answer with only yes or no.`；tracing/angular共享同一分析manifest和题面，GT只供判断。逐题确认完整模板后候选是一个普通token、追加候选不改变prefix边界。保持原空槽/编号，无效候选不参与argmax，未映射GT留在完整分母计错。概率为完整151936词表FP32 logsoftmax后取候选，再FP64 exp；不做候选内归一化。

分析在助手生成起点直接读取候选概率，不进行自回归生成。当前512-token完整eval、其原QA题面和官方scorer保持独立；分析准确率不是官方自由生成准确率。

在原生外层forward完成音频注入后捕获真正送入backbone的embeddings。后续直接调用原Qwen3完整前向，避免外层重建embeddings覆盖干预。音频位置由token_type_ids==3确定，其余有效位置全部为文本（包括聊天/音频边界/助手起点），每题记录具体位置。BF16和精度上下文沿用已有Eureka runtime，eval/inference_mode、seed1234、TF32off；正式分析use_cache=False。

静音按每题源采样率、声道和样本数生成全零波形，通过同一原生音频处理、Whisper和MoE；验证重采样/补齐长度、mel分块、token位置和文本embeddings一致。只替换音频位置，不直接清零embeddings。长度相关静音音频embeddings使用最多两个条目的有界缓存。

tracing每次从相同silence输入完整执行28层，只恢复一个目标层的全部文本raw输出；音频位置保持当前corrupted状态，不累计patch。保存 `[28,T_i,2048]` 原始BF16文本状态；先筛概率、确定selection后仅缓存最终入选题，按题读取和执行28层patch，不常驻全部状态。T=256时状态每题28MiB，500题约13.67GiB，另有两个prefix和文件开销。

每rank首题同作业内核对原生外层prefill/backbone重放、同形状cache/no-cache prefill、观察前后及重复采集一致、实际RoPE、文本h0不变、末层恢复；每个入选题L28恢复须与clean完整raw logits相同。不是增量cache逐token对照，不套用此前BF16形状差异的FP32联合验收；没有独立额外GPU检查作业。

RR逐题 `(Ppatch-Psilence)/(Pclean-Psilence)`，无epsilon或clip，等题权平均；保留原组别、分位数、负值/>1数量、gap敏感性、2000次整题bootstrap95%CI。候选概率和原始状态均保存。

angular采集h0…h28，其中h0是L1实际输入，h28是L28输出且核对最终RMSNorm输入。最后有效输入token、不池化；29×29角距离矩阵、span1…14、相邻28点、范数与相对更新均先逐题FP64计算再平均。双向Kneedle沿用vendored kneed0.8.5/二次多项式/convex-decreasing/online/S1及敏感性，2000次整题bootstrap重新检测；保留None、端点、空core和形状警示，不强迫边界。合并FP32状态约1.106GiB，逐题BF16约0.553GiB。

## 同步与四条提交命令

本地PowerShell，仓库根：

```powershell
git add --pathspec-from-file=code/RSmol/eureka_analysis/sync_files.txt
git diff --cached --stat
git commit -m "Add Eureka tracing and angular experiments on 4x5090"
git push
```

远程仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_mmar_tracing_4gpu_5090.sh
bash code/RSmol/run_eureka_mmau_tracing_4gpu_5090.sh
bash code/RSmol/run_eureka_reasonaqa_tracing500_4gpu_5090.sh
bash code/RSmol/run_eureka_angular_reasonaqa5000_4gpu_5090.sh
```

入口先在CPU隐藏CUDA检查环境、模型资产及完整输入，再调用vc。生产模型加载和运行对照在分配节点完成。默认模型：`/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`。

默认原source manifest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/data/mizar_mmar1000_letters_eot_v1/manifest.json
/hpc_stor03/sjtu_home/jinwei.zhang/data/mizar_mmau1000_letters_eot_v1/manifest.json
/hpc_stor03/sjtu_home/jinwei.zhang/data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json
```

直接只读使用已准备的完整原题池；不要求先运行Samsone tracing。自定义来源需有原题字段和完整题数，不能传selection500。Eureka独立manifest在`data/eureka_instruct_analysis_<task><n>_native_bf16_sdpa_28layers_4gpu5090_v1/manifest.json`，ReasonAQA两项共享同一份输入。源缺失明确报路径，不重新抽题或偷偷改用别的池。

`--source-manifest/--manifest/--model-dir/--output-dir`支持覆盖实际路径；`EUREKA_CONDA_BASE`可覆盖已有conda根目录。

```bash
# 仅参数预览，不读资产、不导入Torch、不提交
bash code/RSmol/run_eureka_mmar_tracing_4gpu_5090.sh --check-args
# 完整CPU准备，不提交
bash code/RSmol/run_eureka_angular_reasonaqa5000_4gpu_5090.sh --preflight-only
# 可只筛选，完成后用原命令继续28层patch
bash code/RSmol/run_eureka_reasonaqa_tracing500_4gpu_5090.sh --stage select
```

## 结果、进度和恢复

独立输出根为`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/`下：

```text
eureka_instruct_tracing_mmar_native_bf16_sdpa_28layers_4gpu5090_v1/
eureka_instruct_tracing_mmau_native_bf16_sdpa_28layers_4gpu5090_v1/
eureka_instruct_tracing_reasonaqa_native_bf16_sdpa_28layers_4gpu5090_v1/
eureka_instruct_angular_reasonaqa_native_bf16_sdpa_28layers_4gpu5090_v1/
```

提交日志及报告在远程仓库`code/RSmol/log/eureka_analysis/`；实际运行日志为每项输出下`torchrun.log`，事件`SCREENING_SAMPLE_DONE/TRACING_SAMPLE_DONE/ANGULAR_SAMPLE_DONE`。四rank各保存model_report、controls、progress、done；输出顶层analysis_report.json给最终状态。

tracing保存完整screening.jsonl、selection.json、按题cache和每rank的28份patch journal；默认`analysis_b2000_seed1234/`内有restoration.csv、probabilities.csv、gap_sensitivity.csv、rr_matrix.npy、row_map.json、逐层raw/rr JSONL及三类PNG/SVG。矩阵为入选题数×28；完整1000/5000筛选分母及条件子集大小在selection中明确保留。

angular保存逐题boundaries、last_token_states.npz、decisions.jsonl、row_map.json、raw_complete.json；默认统计子目录含curves.csv、mean_distance_matrix.csv、norms.csv、angular_distances.npz、boundaries.json、bootstrap_boundaries.csv及八类PNG/SVG。

原子tensor/metadata写入、逐行fsync、checksum/代码模型环境身份、partial尾备份恢复和输出锁用于中断恢复。旧作业停止后，重复同一提交命令和相同参数/输出目录，只补缺失行；不能并发写同一输出，不混用Samsone或不同模型/源码的旧结果。只筛选→完整patch可沿用同一输出；缺题/重复/错分片/超前progress/坏缓存明确失败。

仅CPU重算，不读权重或音频、不提交GPU：

```bash
bash code/RSmol/eureka_analysis/run.sh analyze --method tracing --task mmar
bash code/RSmol/eureka_analysis/run.sh analyze --method tracing --task mmau
bash code/RSmol/eureka_analysis/run.sh analyze --method tracing --task reasonaqa
bash code/RSmol/eureka_analysis/run.sh analyze --method angular --task reasonaqa
# 新统计设置使用独立子目录
bash code/RSmol/eureka_analysis/run.sh analyze --method angular --task reasonaqa --bootstrap-repeats 4000
```

`plot`入口目前与analyze相同，会从原始结果完整复算并重画。matplotlib不可用时保留完整数值，状态明确为PASS_NUMERIC_PLOTS_UNAVAILABLE；之后可在已有绘图环境重算，不自动安装。

SUBMITTED只是入队；最终以完整筛选/28层或全5000覆盖及analysis_report为准。实际5090显存、吞吐、生产音频、合格题数量和曲线需远程运行确认。

## 本地验证与复用来源

最终完整17/17项CPU测试通过、0skip，约132秒；102项同步路径、33份生产Python3.10源码和五个Bash入口语法检查通过。真实GPU任务尚未提交。

```powershell
.\.hrm_test_runtime\Scripts\python.exe -B tests\validate_eureka_analysis.py
```

目标验证使用真实小28层Qwen3、两层Whisper和原MoE、完整Eureka tokenizer/template、真实PCM/WAV、独立hook干预和原始边界参考。四进程CPU Gloo验证筛选、空patch分片、中断后补缺、原子缓存、完整合并和完成再跑；分布式部分模型/GPU准入为明确合成夹具。完整5000题输入为合成题面及真实tokenizer，不等于远程数据验收。已有本地torchaudio扩展ABI适配和缺失图像/视频processor组件仅用于测试；生产加载完整processor。报告在`audit_reports/eureka_analysis_validation.json`，不代表生产CUDA/NCCL或真实5090通过。

隔离复制来源：`samsone356m_angular/{metrics,knees,results,plot,worker,storage}.py`及vendor，`samsone356m_tracing/{results,plot,device}.py`及MMAU映射，`mizar_layer_pair_search/{storage,audio}.py`。复制后改为28层并对接Eureka，无旧固定时长音频处理；vendor保留原BSD许可证与provenance。原共享推理/eval及Samsone源文件未修改。
