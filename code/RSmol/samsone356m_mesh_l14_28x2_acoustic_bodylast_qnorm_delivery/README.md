# 选项正文末 token 声学检索训练交付

独立 [训练包说明](../samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm/README.md)：从496逐token声学版本复制，498仅在每个选项正文最后一个有效token，用Core1直接输出经RMSNorm生成Query，并仅注入同位置的Core2入口。
不广播到前面的token；正文归一化后为空则保留样本和监督、该选项不检索也不注入。
当前按用户授权**原地修改同一个入口**，从原498的`formal_20261223_015051626117189/formal/checkpoints/model--step-214.ckpt`完整模型初始化，重新两epoch；全部已学参数继承，源optimizer/scheduler/RNG/游标不载入，新step0/空Adam/学习率1e-6重新warmup。
L14–28两遍/五槽/六router、正文末token同位置注入、直接S2两epoch、T2第二轮重排、GBS128/FP32和七组LR保持。
原版及697份已有来源受SHA保护。输出、日志、索引、tmpfs与恢复身份独立，禁止使用496旧断点初始化或恢复此实验。

在本地审阅 [同步清单](sync_files.txt) 后执行；本轮未自动暂存、commit或push：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Initialize body-last acoustic training from step214 for two fresh epochs"
git push
```

远程RSLAM仓库根提交一次训练：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_3090.sh
```

默认8GPU64CPU256G/pdgpu-3090，先CPU准入后一次vc。首次不传resume，默认step-214完整路径已指定；不需重建manifest，入口自动准备本版两视图index并记录空正文/Query数量。
新任务自动使用新formal时间戳目录，完整训练2ceil(N/128)步；N272824时新任务4264步。不要把源step214文件作为`--resume-checkpoint`。
完整继承FP32模型/六routers/QKVO/gamma，不重新归零O或重置gamma；以后只可恢复这次新run的完整快照。
`audit_reports/samsone356m_acoustic_bodylast_reinit214_before.json`记录本次授权前27个文件和原producer代码/recipe，`source_contract_498.json`保存原source合同；原697来源保护摘要不改。
`--check-args`只预览，不提交；正式命令执行一次即可。
已修正远程CPU准入的`inherited values changed`：先从step214载入并校验原生tensor，再安装MeSH，最后完整加载已学routers/声学参数。原严格校验和训练配方不变；本次失败发生在CPU准入、尚未vc提交。同步修复后重跑上述入口即可，不使用resume，不重建原manifest；源码身份更新会自动新建私有index。
后续`embed_tokens.weight`误拒绝已复现并修正：发布配置生成BF16目标，source是FP32。现在加载/校验前先将目标模型转FP32，完整继承原FP32值。新增真实CPU准入/构造/Whisper前向整链测试，避免只测替代构造器；初始来源与训练参数保持不变。
本地检查为离线CPU/Gloo和明确微型夹具，生产资产、GPU显存吞吐及效果留待远程验证。现有evaluator需另行适配498。
