# Samsone356M MeSH：发布初始化，S2-v3 ADQA1000隔离训练

复制 `samsone356m_mesh_l14_28x2_stage2_from_released`（schema457），仅适配新版数据与独立运行身份。原训练、评测、v2及v3数据准备工具保持。代码在本地Windows维护，经用户审阅GitHub同步；权重、正式数据/音频、输出和GPU训练都在远程Linux。

## 初始化、模型和配方

- 新schema484、stage `MESH_DIRECT_S2_ADQA1000`，route `samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_5slot_fp32_2epochs_gbs128_s1lr_v1`。
- 原发布 `models/Samsone/samsone_356m_model_bf16.ckpt` 完整strict继承后转FP32，SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`。只初始化模型，新增原始五槽六router；不读取项目Stage1或旧最终4264，不恢复旧optimizer/scheduler/RNG。
- 原32层/960宽/FF2560/15:5GQA/34111绑定词表，L1–13→共享L14–28两遍→L29–32→一次FinalNorm/head，32物理47逻辑；新增28830参数，原router零weight/bias，无U、ChoiceCE、额外Norm或辅助loss。
- 2epochs、seed1234、8GPU×micro4×GA4=GBS128、FP32/noAMP/noTF32/noScaler/dropout0/noKV/noactivationcheckpoint。Whisper/pooler eval、SEP、绑定embedding/head冻结，Projector/LM32及FinalNorm/routers训练。
- 原native完整答案/EOS shifted CE，rank-local micro有效目标token均值→实际micro均值→活跃rank均值，保持原归约，不改成整update统一token均值。
- 原五组AdamW(.9,.999),eps1e-8；Projector/LM矩阵WD.01，norm/bias/routerWD0，GA/DDP后一次globalclip1。起点全1e-6，峰Projector3e-5、LM5e-5、router1e-4，末10%峰；ceil5%warmup后cosine跨两轮连续。
- 272824题对应每轮2132更新、总4264、warmup214、尾56条（每rank7，micro4+3，实际GA2）、两轮545648曝光。仍按实际seal动态计算，无丢尾/补齐/跨轮拼尾。

model/recurrent/initialization/optimization/checkpoint/train/native_text/native_preprocessing八核心文件与母本原字节相同。新代码只增加v3只读校验，改变data的格式/映射接入与ADQA来源view，以及运行/暂存命名空间。smoke只更正为S2-v3最长样本文案，计算保持。

## 数据与staging

默认且仅接受已封存 `data/Mizar/s2_samsone_adqa1000_replace_avqa_v3`，用户真实回传已VERIFIED272824：StrongAC246315、AVQA25509、ADQA1000。AVQA原Both26373中固定替换1000，Sound134和未知2未参与；这些为用户回传事实，CPU训练入口再核实际seal和组成，不重抽样、不重复准备清单。

新训练校验器仅从v3目录读取完整封存产物，核format/policy/seal、全部metadata摘要、1000替换对照、1000/2000原ADQA划分、固定seed选择证明、StrongAC位置摘要、原S2和新增ADQA记录schema、train/selection/TSV/map/audit完整覆盖与组成。保留producer源码和原输入SHA作溯源，不拿新训练源码去匹配旧producer源码，不重新打开v2、ADQA原eval或AVQA原标注，不stat/open/decode全库音频。manifest被改写、坏产物或v2格式明确拒绝。

直接消费保存的input/answer，经原native小写/ASCII/空白/重复字符预处理和34111 tokenizer/prune、精确 ` answer: `。SEP/audio50/SEP/prompt/full答案+唯一EOS0，只有答案及EOS监督，动态右padding/PAD0由mask与EOS0区分。上下文8192，不套500/1024、不截断、不增CoT指令。ADQA2～5原槽/空槽/重复按原题保留；本路线生成CE只用保存目标，不重新推断gold或增加候选字母loss。原Unicode metadata保留，模型输入仍沿母本native ASCII处理；不会另创文本规范化。

统一从v3最终map/audit建立index，source view分别为audiomcq_mcq、avqa_direct、adqa_direct。每条都有实际原录音路径和封存stat，ADQA不走旁路。rank0按最终所有来源的唯一文件后台复制raw bytes到本作业 `/dev/shm/samsone356m_mesh_adqa1000_s2_<token>`，共享盘立即训练；**全部来源（含ADQA）完整复制成功后，optimizer边界全rank统一切本地**。两个epoch共一份副本。

保持母本检查范围：源复制前后bytes/mtime、同节点完整stat稳定，目标size核验；预算为唯一原字节总量+32GiB余量并核tmpfs/cgroup。不会声称额外做了内容SHA核验。后台错误集体失败，不跳行、不自动降batch/精度。退出先停止/reap producer和解码线程，再owner/token精确清理；不删除原音频。实际SoundFileFP32→逐声道16k→mono→首30秒/右补480000→Whisper前端保持。

同一8卡作业内先各来源真实labels/SEP/EOS/47层及因果探针（包括ADQA），最长完整序列actualmicro4/GA4执行两临时更新覆盖Adam moments后，精确恢复模型/RNG并清临时optimizer，正式step0不被消费。不另提smoke作业。

## Git同步与正式提交

本地仓库根，审阅新sync_files后自行提交推送：

```powershell
git add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000/sync_files.txt
git commit -m "Train isolated Samsone MeSH on S2 ADQA1000 manifest"
git push
```

远程RSLAM仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_3090.sh
```

默认数据/发布初始化/环境已指定，首次不传旧checkpoint或resume。CPU完整metadata/text/model准入成功后仅一次vc submit：pdgpu-3090/8GPU/64CPU/256G/1node，原镜像和mellow_c8204d8/Transformers4.54.1。不在登录节点直接torchrun；不安装依赖。预览无需ML导入/生产资产读取，可选只CPU准入且零提交：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_3090.sh --preflight-only
```

不需重新运行已VERIFIED的manifest生成或音频审计。运行旧作业时不要同步更换其源码；新作业排队/执行期间同样保持对应checkout不变。

## 输出、恢复和完成判据

默认新outer为 `outputs/RSmol/<新route>/formal_<timestamp>/formal`，独立index_cache、log `code/RSmol/log/samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000`。每更新记录CE、实际GBS、五LR、clip前后norm、六router概率/熵和音频读取模式；config_audit含ADQA来源探针，index记录三类来源计数和完整音频预算。

保存214/1000/2000/2132/3000/4000/4264（实际N动态重算），保留warmup/轮边界/最终三关键点和最近两份普通checkpoint。完整模型含学得routers、五组具名Adam moments-nextLR、游标和每rank Python/NumPy/CPU/CUDA RNG及数据/代码/发布/环境合同。仅本schema484同route、原outer、完整合同的最新未完成快照可恢复，不接受457或其他来源，恢复后不重置routers。

恢复命令，将路径替换为本路线真实最新未完成文件：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_3090.sh \
  --resume-checkpoint /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/ROUTE/formal_RUN/formal/checkpoints/model--step-STEP.ckpt
```

wrapper由该checkpoint推导原outer。metrics超快照后缀先备份回退，完整坏行拒绝。完成必须training_report PASS/TRAINING_PASS、完整两轮覆盖/545648曝光、4264更新、冻结不变及最终model--step-4264.ckpt完整逐值重读一致。SUBMITTED/READY_FOR_GPU不表示训练完成。

现有schema457评测入口不会自动接受新484；训练后需另行适配对应评测。使用此数据训练后的ADQA完整3000只作参考，明确1000已入训，不混作独立留出主成绩。

## 本地验收边界

验证脚本 `tests/validate_samsone356m_mesh_adqa1000.py` 使用既有离线环境：真实小32层模型/完整tokenizer/真实小WAV及原生音频处理、真实producer的封存清单、两Gloo进程恢复与实际raw staging。缩小cohort用于训练控制流；另测完整ADQA3000/1000替换的数据合同，不把缩小数目冒充生产数目。生产权重、完整生产音频、CUDA/NCCL、8×3090显存吞吐及收敛以远程实跑为准。
