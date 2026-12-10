# Eureka Instruct：MMAR两路径注意力敲除，单卡3090

独立实验，参考Samsone full_s2注意力敲除，使用原始发布版 `/hpc_stor03/sjtu_home/jinwei.zhang/models/Eureka`。本地Windows修改代码，经用户GitHub同步，权重、正式MMAR/音频与GPU运行均在远程Linux。原Eureka训练/评测/tracing和Samsone实验不修改；复制前来源LF摘要见parent_sources.json。

## 固定协议

- 1×pdgpu-3090、8 CPU、32G、1 node，原镜像和已有Eureka环境，Transformers4.57.6。
- 完整原始Eureka Instruct，28层Qwen3/hidden2048/16:8 GQA/head_dim128/原QK norm/RoPE/151936词表/绑定头；BF16、原SDPA、eval/inference_mode，全部冻结，无LoRA、训练、cache或自回归生成。
- 完整录音经原SoundFile FP32/mono/16k/pad1280/mel128/chunk3000/Whisper/MoE。音频tokens变长，由token_type_ids==3定位；不包含audio_start/end。每题音频编码及MoE各一次，全部57条件复用。本路线不计算源音频、waveform或mel内容SHA；共享前端不改。
- 读取完整MMAR1000及原官方scorer artifact，沿用参考GT唯一映射规则；保留原序、空槽和至少两个非空选项，不按模型正确性筛题。当前已知同metadata保留995、排除5，远程以重新核验的实际M为准，完整排除审计落盘。
- 原大小写题目和原序a)/b)选项后加 `Reply only with the correct option letter.`，原生audio-first chat、enable_thinking=False。完整after-audio文本编码的offset定位选项；不单独重编码片段、不加入Samsone小写/ASCII/answer提示，不使用eval的letter+exact text长指令。
- Answer读出是原生空think块后的最后双换行token，预测首个裸小写候选字母；GT不进入输入。不是完整答案生成、官方MMAR自由生成分数或对所有生成token的敲除。

| path | Query | Key |
|---|---|---|
| audio_to_options | 全部有效选项的标签/分隔符/正文tokens | 实际音频tokens，排除边界 |
| options_to_answer | 最后有效原生生成前缀位置 | 全部有效选项tokens |

所有16个Query heads在softmax前屏蔽指定边为负无穷，其余允许边重新归一化。标准因果、原位置及其余计算不变。正式baseline与KO同形4D additive mask/SDPA；hook成功或异常均清理，不改权重、不累积KO。

k固定9，中心L1～L28，两端裁剪：L1→L1–5、L14→L10–18、L28→L24–28。每题baseline1+两路径各28=57条件，995题时56715次正式decoder前向，首题诊断另计。单进程逐题顺序执行；head只计算最后位置完整词表，不分配所有位置的词表logits，不保存attention矩阵或所有层状态。

## 诊断与统计

原生2D参考、重复/无观察、反向因果已屏蔽路径、末层L28 audio_to_options及恢复对照记录数值差异、top1和逐值相等性；沿用参考敲除最新diagnostic_only_no_thresholds，不用allclose/top1门槛中止。mask/shape/位置/正式输出NaN或Inf、参数/tie变化或缓存出现仍是实际错误。controls.status=PASS表示结构和状态检查通过，不冒充所有数值诊断相等。

主指标100×mean(p_KO(gold)-p_baseline(gold))，p在每题有效裸字母候选间重归一化，空槽不进分母；负值表示KO削弱正确标签支持。保存候选logits/probabilities、完整151936词表正确标签概率、label mass、受限标签accuracy、margin和correct↔wrong。按题paired bootstrap10000/seed1234/点态95%CI；重复canonical音频路径另出path-cluster CI，不用内容哈希分组；报告分类均值和实际窗口宽度。敲除保留其他间接信息通路。

## 本地同步与正式提交

在本地仓库根目录审阅提交：

```bash
git add --pathspec-from-file=code/RSmol/eureka_mmar_attention_knockout/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated single-GPU Eureka MMAR attention knockout"
git push
```

远程仓库根目录：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_eureka_mmar_attention_knockout_3090.sh mmar
```

先登录节点CPU环境/metadata/全token跨度/完整BF16模型准入，释放CPU模型后仅一次vc提交单卡任务，计算节点复核后独立worker运行。没有torchrun/DDP，登录节点不执行CUDA，不安装依赖或联网下载。

```bash
# 参数预览：不读模型/数据、不提交
bash code/RSmol/run_eureka_mmar_attention_knockout_3090.sh mmar --check-args
# 仅CPU准入，不提交GPU
bash code/RSmol/run_eureka_mmar_attention_knockout_3090.sh mmar --preflight-only
```

默认结果：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/eureka_instruct_mmar_attention_knockout_bf16_k9_1gpu3090_v1/original/mmar/
```

manifest独立位于data/同namespace/mmar/manifest.json，日志在code/RSmol/log/eureka_mmar_attention_knockout。支持--model-dir、--metadata-json、--audio-root、--evaluation-script、--output-root、--output-dir、--manifest、--bootstrap-repeats；需要改变输入或计算源码时使用新目录和新manifest，不强行续写旧身份。共享代码目录有运行作业时应先等其完成或使用独立checkout后同步。

## 结果、恢复与CPU重画

每个条件samples.jsonl与progress逐行fsync/checksum，保存原题ID与原序；中断后同命令只补缺失条件，partial尾先备份，完整坏行/不同权重或输入/代码/协议拒绝。运行输出flock独占。完成后重复命令会验证完整结果并跳过worker；CPU分析可直接运行：

```bash
bash code/RSmol/eureka_mmar_attention_knockout/run.sh analyze mmar
```

最终检查experiment_report.json的status=PASS、rows=M、conditions=57，以及ranks/rank00/worker_report.json的status=PASS、rows=57*M。失败先看worker.log及该worker_report，环境/输入/加载/逐题事件即时记录。报告含峰值CUDA分配显存；不承诺GPU时间或显存峰值。

analysis_b10000_seed1234/输出：

- mmar_audio_to_options_k9.png/svg、mmar_options_to_answer_k9.png/svg，两张独立主图；mmar_groups_k9.png/svg分类图。
- window_metrics.csv：56个窗口的真实范围/宽度、概率变化/CI、accuracy和配对计数。
- paired_probabilities.jsonl、paired_deltas.npz、row_map.json、summary.json、analysis_report.json。

若现有环境缺Matplotlib，保留数字、状态PASS_NUMERIC_PLOTS_UNAVAILABLE和退出2；用已有绘图库环境CPU重画，不自动安装。

## 本地验证边界

tests/validate_eureka_mmar_attention_knockout.py验证真实小Qwen3-28/Whisper2/MoE、完整原tokenizer/template、真实WAV和超过30秒分块；独立FP32 Q/K norm/RoPE/softmax/FFN公式、实际BF16掩码轨迹、首答案读出、音频一次、状态与异常hook恢复、完整MMAR995同题池/选项跨度、概率/统计、生产journal的13条件中断/恢复/完成零重算、分析图、单卡资源/CPU失败零提交/单次vc及Bash环境。

报告在audit_reports/eureka_mmar_attention_knockout_validation.json和delivery.json。本地GPU身份/环境准入/vc是明确夹具；小模型数值测试不代表生产权重或CUDA已验证。生产权重、3090显存吞吐、实际模型曲线及远程任务均待服务器正式运行。
