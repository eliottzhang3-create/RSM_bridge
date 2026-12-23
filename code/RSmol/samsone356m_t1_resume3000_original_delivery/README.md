# T1 step-3000 原选项顺序续训交付

[训练实现说明](../samsone356m_t1_resume3000_original/README.md)。新schema499，从原T1/schema491精确step3000恢复完整模型、四组Adam、nextLR、RNG与数据游标；剩余第二轮使用原始选项顺序，完成原4264步目标。
先计算节点raw staging全部完成，再开始本地副本训练；原T1实现、旧run/评测及616份保护来源保持。

用户审阅同步清单后在本地执行，本轮未自动暂存、commit或push：

```powershell
cd C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git --literal-pathspecs add --pathspec-from-file=code/RSmol/samsone356m_t1_resume3000_original_delivery/sync_files.txt
git diff --cached --stat
git commit -m "Add isolated T1 step3000 full-state continuation with original options"
git push
```

远程提交一次续训：

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
bash code/RSmol/run_samsone356m_t1_resume3000_original_3090.sh --check-args
bash code/RSmol/run_samsone356m_t1_resume3000_original_3090.sh
```

默认原source完整路径已指定，无需额外传参。首次用新入口直接运行；中断后仅对新499目录的快照使用`--resume-checkpoint`。
原manifest和音频不用重准备，新索引自动建立；默认8GPU64CPU256G/pdgpu3090。新独立formal目录保护原T1历史，并允许明确从3000分支，即使源run已有4264。
首次是完整恢复原Adam/LR/RNG，而非模型初始化重训。总步数仍4264、余1264次/161720曝光；source3000前的重排历史保留。
本地检查仅CPU/Gloo/明确微型夹具，远程真实GPU和权重可用性待服务器准入。
