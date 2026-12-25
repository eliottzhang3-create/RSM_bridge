## 2026-12-25：T1交付入口预览文字核正，当前源码重新完整验收

最终--check-args复核发现T1旧模板尾部all initial1e-6与已正确打印/实现的Whisper1e-7不一致，只将该文字改为shared_initial1e-6 audio_initial1e-7，真实参数组和训练算法完全未变。为保持当前源码与交付证据身份一致，T1随后重新完整CPU/Gloo14/14、0skip、241.146秒，source_stable_during_tests=True、1665旧来源未变；当前code身份36f046e2554a58920f95053c3dda83a5bc432ab8a3a2a227d4f74658ada3d2a5。T2/T3保持各自完整14/14、258.415/305.073秒报告与源代码，最终三个latest合计42项均PASS_LOCAL_CPU。此前260.555秒的T1完整报告及全部历史运行保留，不冒充最后预览文字版本。交付README和公共delivery/sync清单已刷新。未运行真实权重/全库音频/CUDA/NCCL或远程vc；三个默认发布初始化/原S2/两轮4264步/独立staging与七checkpoint规则保持。写入前重读最新RM，仅前插并保留全部同期内容和历史字节。

