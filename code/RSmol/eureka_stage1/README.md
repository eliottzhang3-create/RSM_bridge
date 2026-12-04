# Eureka SDPA 推理

单音频推理、MMAU/MMAR原序小样本与完整eval共用 `eureka_audio`。完整说明、环境、同步、vc提交、输出与恢复命令见 [eureka_eval/README.md](../eureka_eval/README.md)。

从远程仓库根使用 `bash code/RSmol/run_eureka_infer_3090.sh all` 提交两个各前5题的单卡作业。单音频目标为 `audio --audio /absolute/file.wav --question 'Your question'`。默认100新token，显式512有独立输出身份。正式eval入口为 `bash code/RSmol/run_eureka_eval_3090.sh all`，先确认真实试跑成功。
