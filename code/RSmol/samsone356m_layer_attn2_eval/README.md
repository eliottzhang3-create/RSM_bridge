# Samsone356M schema8：17层内双attention checkpoint的三个评测

本包固定评测下列完成checkpoint，不搜索latest：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_s2_layer_attn2_suffix_kv_gate_m2_fp32_2epochs_gbs64_v1/formal_20261208_194635847672569/formal/checkpoints/model--step-8526.ckpt
```

模型key为 `layer_attn2_suffix_kv_gate_m2`。独立新增本包与 `run_samsone356m_layer_attn2_eval_3090.sh`，从已修复跨挂载catalog的singlepass评测复制通用流程，保留原reader、scorer、journal、预检与提交逻辑。原训练、singlepass及其它旧评测注册、共享vendor、ADQA评分v3均不修改。仍Windows本地维护代码→GitHub同步→远程Linux读取权重/数据/音频并执行。

## 严格模型恢复

先完整strict加载原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 并逐值转FP32，安装schema8原训练 `LayerAttentionDecoder`、LoRA和门控，随后恢复本训练checkpoint的完整模型state。

- 32个不同物理层，hidden960、MLP2560、15:5GQA、原RoPE、34111裁剪词表、绑定embedding/head。
- 全32层七投影primary LoRA，rank16/alpha32/dropout0，共224个投影。
- 第10、13、14、15、17、18、19、22～31层，共17层，q/k/v/o另有独立 `attn_t2` LoRA，rank8/alpha16/dropout0.05，共68个投影。
- 17份每层 `[1,1,960]` 门控logit及完整训练后的projector全部恢复；`-2`只是初始化，不能替换checkpoint学得值。所有dropout进入eval，包含second bank和projector。

检查schema8、精确route、step8526、2epochs与完成游标[2,0]、完整recipe、依据保存实际rows重算geometry且总8526步、合同自身checksum、完整AdapterConfig与初始发布权重SHA。全部state键/shape/dtype/finite、冻结原state与冻结checksum、绑定embedding aliases、strict恢复后逐值相同全部验证。错schema7/6、错bank/rank/门控shape、缺失或额外state、冻结值变化均拒绝。

只恢复模型，不恢复optimizer/moments/scheduler/RNG，不扫描S2训练库；历史code和dataset seal只记录溯源。CPU weights_only/mmap读取训练checkpoint，加载与哈希前后stat稳定性检查，记录真实内容SHA。推理缓存适配保留所有Parameter对象和数值，不合并或重置LoRA/门控，不复制第二套完整GPU模型。

## 双attention与49槽缓存

每层先执行首次attention并加残差。选中17层在此后、FFN之前，仅对Suffix再次attention，再乘本层学得sigmoid门控并加一次残差：

```text
Z = X + Attention_primary(input_norm(X))
Zs2 = Zs + sigmoid(alpha_layer) * Attention_attn_t2(input_norm(Zs))
Y = concat(Zp, Zs2) + FFN_primary(post_attention_norm(concat(Zp, Zs2)))
```

其余层直接 `Y=Z+FFN_primary(post_attention_norm(Z))`。每个forward是 **49次attention、32次FFN、一次final norm**，没有重复整个block。门控乘第二attention的o_proj后分支，FFN仅primary一组。

每题对完整原生prompt一次BPE取offset，Question/Options边界与公开token IDs逐值一致。Prefix是SEP/audio50/SEP/Question；Suffix是Options/answer cue/生成答案。

每代新建一个 `AttentionCache`：32份primary完整历史与17份attention2独立Suffix历史，按真实attention顺序共49个逻辑槽。选中层只捕获本层第一次primary attention的post-RoPE Prefix KV，clone后固定；第二attention拼该Prefix及自己的历史，不能含primary Suffix KV、不能改写或跨题复用Prefix。所有slot有效KV长度为原完整序列长度，第二slot实际保存的Suffix长度为总长减Prefix宽。primary与attn_t2使用同一原全局RoPE/cache位置，增量只计算新token；保持物理layer_idx，通过slot适配器映射逻辑cache，不移号或复制物理层。

每个forward核对49个实际attention的bank轨迹、32个实际FFN、17个gate、一次norm、各槽长度与Prefix来源、FP32有限logits。bank上下文finally恢复primary，生成finally清理hook和generate覆盖，不把某题cache保留在模型上。

首题prefill＋两步增量，对共享只读参数的原schema8训练decoder无cache完整重算，rtol/atol1e-4且top1相同；不再分配完整模型。另比较有/无只读观察的完整tokens/文本/prompt IDs/prefix。正式保持原8192上下文、prompt+100准入，保留参考decoder1000宽保护；不套训练500上限、不截断。正常每题音频一次编码和投影；首题参考和重复观察另计。

## 与前面评测一致的设置

FP32参数/前向、batch1、seed1234、eval/inference_mode、无AMP或TF32；SoundFile FP32→各声道先16k重采样→mono→首30秒或右补480000→原Whisper50与两learned SEP。原题/原序a)..e)选项、原生小写/ASCII规范化、精确 ` answer: `；无额外聊天或reply-only指令、题后EOS、固定256padding。原公开Samsone API/HF greedy、单beam、KV缓存、最多100新token、EOS0、原token映射/decode/strip；GT不传入generate。

| target | 完整输入 | 评分 |
|---|---|---|
| `mmau` | MMAU test-mini1000，原Parquet物理序、官方ID与原音频优先/fallback规则 | 原官方evaluation.py，原生成文本原样交付 |
| `mmar` | MMAR1000，原metadata序与空槽编号 | 原官方code/evaluation.py，原生成文本原样交付 |
| `adqa` | ADQA eval3000，完整原序、空槽和重复项 | 原 `adqa_choice_exact_text_or_explicit_label_v3` 本地Top1，非官方脚本 |

ADQA空槽保留原编号，选中空槽计无效而不抛异常；同文重复位置均按同文答案处理；音乐音名完整正文优先，唯一原生规范化候选别名映射回原正文，解析不读GT，CSV保留原Unicode候选。未知/冲突/多答/解释/空答都计错，完整3000分母，CSV不猜答案。

MMAU/MMAR继续检查原成功FP32参考，默认 `outputs/RSmol/samsone134m_eval_fp32_v1/float32/{mmau,mmar}`，需要各自完整1000及官方评分PASS的run_config/input_catalog/evaluation_report。也可 `--reference-root` 指定成功原356M结果根。metadata、scorer、原题/选项/GT/顺序/prompt/音频内容与协议保持严格比较，不要求不同模型checkpoint或projector输出相同，不绕过缺失参考。

catalog沿用修复后的完整audio_root/dataset-relative音频路径＋scope＋编码内容SHA，实际读取路径逐题从当前节点解析，避免 `/hpc_stor03/...` 与 `/mnt/cloudstorfs/...` 别名产生错误。根外文件仍绝对身份，不按basename匹配。ADQA原相对路径不变。源码/metadata/scorer/checkpoint/catalog/native prompt都在CPU绑定并由计算节点复核，错误显示expected/actual。

## 同步与远程提交

本地仓库根审阅清单后自行提交，工具不自动stage/commit/push：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_layer_attn2_eval/sync_files.txt
git diff --cached --stat
git commit -m "Add schema8 layer attention2 checkpoint evaluation on MMAU MMAR and ADQA"
git push
```

每项 **pdgpu-3090 / 1GPU / 8CPU / 32G / 1node**，原镜像 `docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1`，既有 `mellow_c8204d8` / Transformers4.54.1。通过vc wrapper提交，不在登录节点直接执行CUDA。

一次三个独立单卡任务，共申请3张卡：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_layer_attn2_eval_3090.sh all
```

或分别提交，与all二选一避免重复：

```bash
bash code/RSmol/run_samsone356m_layer_attn2_eval_3090.sh mmau
bash code/RSmol/run_samsone356m_layer_attn2_eval_3090.sh mmar
bash code/RSmol/run_samsone356m_layer_attn2_eval_3090.sh adqa
```

参数预览不读权重/数据、不导入ML，或只CPU准入不提交：

```bash
bash code/RSmol/run_samsone356m_layer_attn2_eval_3090.sh all --check-args
bash code/RSmol/run_samsone356m_layer_attn2_eval_3090.sh all --preflight-only
```

all共享一次CPU模型完整加载，逐数据集全catalog和全题切分准入，释放CPU模型后分别提交；共享模型失败零vc，单数据集/参考/提交失败独立记录，其余通过项继续。数据准入保留原必要内容指纹，但不全库预解码。支持全局checkpoint/initial-checkpoint/text-model-dir/whisper-dir/reference-root/output-root，单target可覆盖metadata/dataset/audio-root/parquet/evaluation-script/output-dir；ADQA拒绝不适用的音频root/parquet/scorer覆盖。checkpoint覆盖也必须满足注册schema8/route/step/recipe，不能拿schema7直接替换。

## 输出、恢复与评分

独立默认总根：

```text
/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_layer_attn2_eval_fp32_step8526_v1/layer_attn2_suffix_kv_gate_m2/formal_20261208_194635847672569/step-8526/{mmau,mmar,adqa}/
```

log与submission报告位于 `code/RSmol/log/samsone356m_layer_attn2_eval/`。每项保存run_config/input_catalog/raw_generations/progress/evaluation_report；MMAU/MMAR有原官方预测与official_evaluation.txt，ADQA有predictions.json/csv和scoring_report。

原storage的输出锁、逐题fsync/checksum、partial尾先备份、raw/progress崩溃恢复与完整身份拒绝保持，HF配置以JSON往返统一表示。中断重跑相同单项命令只补缺，完成后不重生成；数据/权重/源码/环境真实变化需新output-root，旧记录不覆盖。本包独立文件不改变旧评测的source身份。

ADQA完整结果支持无模型/音频/ML的CPU重评分，仍用同一v3：

```bash
bash code/RSmol/samsone356m_layer_attn2_eval/run.sh score \
  --source-output-dir /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone356m_layer_attn2_eval_fp32_step8526_v1/layer_attn2_suffix_kv_gate_m2/formal_20261208_194635847672569/step-8526/adqa
```

完成需evaluation_report PASS、rows_completed1000/1000/3000、MMAU/MMAR official_evaluation PASS及reported_rows1000、ADQA scoring PASS及total3000。READY_FOR_GPU只是CPU准入、SUBMITTED只是入队，PASS只代表完整流程，准确率和CSV有效性单独报告。

## 验证及边界

完整CPU入口 `tests/validate_samsone356m_layer_attn2_eval.py`，真实ADQA入口 `tests/validate_samsone356m_layer_attn2_eval_real_adqa.py`，官方MMAU/MMAR metadata入口 `tests/audit_samsone356m_layer_attn2_eval_local_prompts.py`。报告位于 `audit_reports/samsone356m_layer_attn2_eval_{validation,real_adqa,local_prompts,delivery}.json`。

检查真实小native32、完整BPE/34111头、非零primary/attn_t2和非恒定通道门控；独立显式QKV/RoPE/因果softmax/门控/FFN参考；eager/SDPA多长度六步及多token增量对原训练完整重算；Prefix确实来自本层primary、17份只读且次Suffix独立、49attention/32FFN/一次norm；bank异常恢复/损坏cache拒绝；实际schema8完整序列化/strict恢复及错schema/gate/bank/冻结值拒绝；生产meta库存与实际960维15:5GQA/双attention/projector；真实WAV前端/公开HF EOS/max100/观察不改输出/音频一次及hook清理。

三套实际reader/scorer/journal完整1000+1000+3000合成cohort、全部分母、各13行中断/partial补跑/完整续跑不重生成、原参考匹配与拒绝、CPU一次模型加载、提交绑定和失败隔离、实际Bash入口与无ML预览、MMAU/MMAR双root摘要一致及跨root完整运行/恢复继续验证。真实ADQA读用户本地同副本，metadata/编码音频SHA catalog和原题面tokens与原审计一致，11913非空选项五类解析、空槽原编号及完整3000评分/续跑复核；MMAU/MMAR本地官方2000题全原生分词/切分，不声称本地音频或Parquet已完整审计。

真实生产权重/初始加载准入、整cohort生成、环境/vc/conda和部分audio features/encoder是明确夹具；夹具计数不是模型准确率。本地torchaudio只用测试进程ABI检测适配，不改生产依赖；无依赖安装或网络。未运行远程checkpoint/CUDA/真实3090，不声明显存吞吐、真实分数或远程任务成功。

最终源码完整CPU回归 **22/22通过、0skip**（334.46秒），真实ADQA3000验收通过（104.58秒），MMAU/MMAR各1000题官方metadata及原生题面切分通过。测试期间及交付时源码摘要一致；649份既有来源原字节保持。完整RM历史仅前插保留，交付检查另核验同步清单、Python3.10语法、Bash入口和文档命令。上述为本地CPU及真实输入证据，远程生产权重加载、GPU运行与实际准确率仍须服务器执行确认。
