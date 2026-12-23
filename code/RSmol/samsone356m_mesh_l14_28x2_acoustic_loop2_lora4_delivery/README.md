# MeSH495初始化＋声学＋第二遍LoRA，四轮两阶段训练交付

[训练实现和配置](../samsone356m_mesh_l14_28x2_acoustic_loop2_lora4/README.md)。从496复制隔离，完整继承用户指定495 step4264模型及routers；新增声学和仅第二遍L14–28的7投影LoRA(r8/alpha16)，四个新epoch，阶段B extras起始LR5e-6。
前两轮数据精确兼容原序/原uniform24，后两轮最大化正确位置差异；前两轮base冻结、后两轮整体主体开放，保留extras的Adam。先计算节点staging全部完成，再训练。

用户审阅sync_files后本地执行，本轮未自动暂存commitpush：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add four-epoch acoustic and second-loop LoRA training from trained MeSH"
git push
```

远程提交一次：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh --check-args
bash code/RSmol/run_samsone356m_mesh_l14_28x2_acoustic_loop2_lora4_3090.sh
```

默认source495完整路径已指定，首次不要传resume。新step0/新Adam训练四轮，不恢复source4264 optimizer。N272824时新8528更新，阶段边界4264，warmup各214。
默认8GPU64CPU256G/pdgpu3090，原S2 manifest无需重建，四视图index自动CPU建立，695份原来源保护。新输出日志缓存tmpfs与原版本隔离。
本地CPU/Gloo用明确微型夹具；远程生产权重、GPU显存吞吐效果仍待服务器实测。schema500评测需后续另行适配。
