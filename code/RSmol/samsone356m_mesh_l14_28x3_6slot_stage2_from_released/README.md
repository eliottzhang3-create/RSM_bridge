# Samsone356M 三循环六槽：原地升级为第二epoch选项重排

当前公共入口仍为 `code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh`，运行包仍是本目录，没有新增另一套训练包或入口。当前训练身份schema497 / MESH_L3_B6_EPOCH2_PERMUTE_DIRECT_S2，experiment_id=MESH_L3_B6_EPOCH2_PERMUTE。

本次回到原 `data/Mizar/s2_samsone_paths_filtered_v2`（StrongAC+AVQA），不使用ADQA-v3。旧数据和已有ADQA实验产物保持，不重新生成或覆盖manifest。

## 模型及训练配方

L1–13→共享L14–28执行三遍→L29–32→一次FinalNorm/head；32物理/62逻辑、六槽、八独立Linear960→6，共46128新增参数。每forward重建slot0原多模态embedding及其余五零槽，全槽加性可写。pre query/value=Prelude输出；各轮write/read query=对应Core输入、write value=对应Core输出，最后write_2再read_final进Coda。原ROUTER_INIT_BIAS_L3_B6完整保持、weight全零；主网络、初始化、optimizer和checkpoint数学保持。

仍完整strict继承原发布 `models/Samsone/samsone_356m_model_bf16.ckpt`，SHA256 `8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8`，BF16来源转FP32，再初始化fresh八router；新AdamW/schedule/RNG/step0。首次不传旧训练checkpoint/resume。

仅原S2完整封存集合，两轮/seed1234/8GPU×micro4×GA4=GBS128，逐轮randperm(seed+epoch)，不补齐/丢尾或跨轮拼尾。272824题时2132更新/轮、4264总更新、warmup214、尾56条、545648曝光；代码按实际seal动态计算。

FP32参数/激活/梯度/Adam moments，dropout0/noAMP/noTF32/noScaler/noKV/noactivation checkpoint；Whisper/pooler eval、SEP及绑定embed-head冻结，Projector/全LM32/FinalNorm/八router训练。原micro有效答案EOS token均值→实际micro/活跃rank均值CE，最终出口一次，无ChoiceCE/辅助loss。

五具名AdamW(.9,.999)/eps1e-8/foreach-fusedFalse，矩阵WD.01、norm/bias/routerWD0，GA/DDP后一次clip1。全组首1e-6，峰Projector3e-5、LM5e-5、router1e-4，末峰10%；5%linear warmup+cosine跨两轮连续，与旧466及两循环495逐update相同。

## 第二训练epoch的选项视图

精确沿用 `samsone356m_mesh_l14_28x2_epoch2_permute` 的data.py、epoch_views.py、train.py、smoke.py；保留本模型原来的三循环decoder和8×8路由统计。

- 第一epoch原题选顺序；第二epoch为原S2每题（StrongAC和AVQA）固定取一个全24排列，包含自然恒等，不强制正确项移动，不扩增样本数。
- 排列来自seed1234+dataset seal+sample_key+epoch2的SHA256 rejection sampling，不消费全局/rank/worker RNG；与两循环495逐题完全相同，恢复不重抽。
- 按原gold_option_index逆映射新位置，更新题面/gold index/letter，答案只改标签字符，完整原答案正文保持。重复正文按原槽身份，不用文本搜索重定gold。
- CPU准入自动建立新的私有index，records保存两个完整native token/mask视图，permutation_plan.jsonl保存逐题new_to_old、原新gold和文本/metadata摘要；保存24类计数、identity/changed、两轮gold分布和长度。
- 原manifest/seal/音频映射只读，两视图均检查8192/no500/禁截断，模型文本仍native小写ASCII/prune/精确answer cue，SEP/audio50/SEP/完整答案EOS0保持。
- 每来源的两个epoch都做labels/SEP/EOS/62层/因果探针；最长探针跨两视图选row/epoch，以actualmicro4/GA4两临时更新覆盖Adam moments，再恢复epoch/model/RNG，正式step0不被消费。

这里是第二个训练epoch改变题面选项，不是只在第三遍Core重排。每次模型forward始终完整执行三遍Core。

## 音频staging

SoundFileFP32→逐声道16k→mono→首30秒/右补480000→Whisper50保持。两个文本视图引用同一原录音，staging文件库存和预算不翻倍；CPU只核metadata/text，不重扫解全库音频。

继续shared-first后台原字节复制，完整复制成功后optimizer边界全rank统一切local，两轮共用私有 `/dev/shm/samsone356m_mesh_l3_b6_epoch2_s2_<token>`。源前后stat/目标size、raw+32GiB余量/tmpfs-cgroup检查、停止并reap producer/读取线程后owner-token清理保持；不删除原音频，不自动降batch精度或跳题。

## 同步与提交

本地Windows代码→用户审阅后GitHub→远程Linux权重/数据/GPU。同步清单在本目录sync_files.txt；不要在依赖旧checkout的作业执行中更新共享代码。

```powershell
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x3_6slot_stage2_from_released/sync_files.txt
git diff --cached --stat
git commit -m "Use epoch-two option permutations in existing three-loop MeSH training"
git push
```

远程RSLAM仓库根：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh
```

确认预览schema497、L14-28x3/physical32 logical62/slots6 routers8 params46128、text_epochs=original,uniform24及原S2路径。默认权重和数据都已指定，无需另行生成manifest。原pdgpu-3090/8GPU64CPU256G/1node/原镜像/mellow_c8204d8/Transformers4.54.1；CPU完整准入成功后一次vc submit，不在登录节点直接torchrun，不安装依赖。

可选仅CPU准入、零GPU提交：

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh --preflight-only
```

## 新结果与恢复

route为 `samsone356m_mesh_l14_28x3_6slot_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1`，输出默认 `outputs/RSmol/<route>/formal_<timestamp>/formal`，独立index_cache/job/log（原包名加_epoch2_permute）和tmpfs。代码目录原地升级，实验输出使用新身份，不覆盖旧466结果。

只本497同route/完整policy/两视图index/data/code/environment/发布来源、原outer最新完整未完成断点可fullresume，完整恢复model/已学router、五组Adam moments-nextLR/游标和每rank RNG，正确选择恢复epoch的固定视图，拒旧466或其他路线。metrics超checkpoint后缀先备份回退。

```bash
bash code/RSmol/run_samsone356m_mesh_l14_28x3_6slot_3090.sh \
  --resume-checkpoint /absolute/original_outer/formal/checkpoints/model--step-STEP.ckpt
```

272824题时保存214/1000/2000/2132/3000/4000/4264，保留三关键和最近两普通。完成必须training_report PASS/TRAINING_PASS、完整2N覆盖、动态总步数、冻结保持及最终model--step-4264完整逐值重读。日志含text_epoch/TEXT_EPOCH_VIEW及原八router统计，最终报告含text_view_policy/permutation_audit。

## 旧466评测兼容与本地验收

contract_466.py是升级前合同的原字节快照，只用于历史schema466评测溯源。旧direct_s2_loop_variants_eval仍固定原466 checkpoint，明确改读该快照；其原parent_sources.json保留，authorized_training_upgrade.json只为本次已授权变化登记旧/新SHA，其他源码仍严格核验，模型数学及生成评分协议保持。更新后的source身份不会冒充旧作业producer，正在运行的旧评测完成后再同步；已有raw若绑定旧source仍遵守原拒混写规则。新497最终checkpoint需后续专用评测适配。

验收入口tests/validate_samsone356m_mesh_l3_b6_epoch2.py覆盖原三循环数学/所有梯度、exact495双视图及原答案、全24/重复槽/RNG独立、原manifest保持、最长视图恢复、真实双Gloo/两轮尾批及轮内轮边界恢复、raw staging/local切换、旧466模型-only严格恢复和新旧互拒。既有离线依赖、小32层模型/小音频encoder-features及生产发布构造/conda-vc为显式夹具；不读取生产权重/全库真实音频，不冒称CUDA/NCCL/3090显存吞吐收敛准确率已验证。
