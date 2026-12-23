# 两套独立实验的共享基础设施

CA 的模型、条件和 Query 策略只定义在 samsone356m_ca_branch_analysis；MMAU 的整条音频替换、循环顺序和机制条件只定义在 samsone356m_mmau_internal_analysis。这里仅复用配置、原生前端缓存、真实 R2 状态分支、持久化、准入、vc 提交与紧凑打包。

保留已有训练包、严格加载器与历史内部分析包，不修改共享旧文件。最终 checkpoint、来源、原生 BPE/提示、数据、donor、源码、环境均绑定；source_identity 对 parent_sources.json 中的继承文件逐个核验 LF 规范化摘要。当前 GPU UUID 不参与输出所有权，GPU 型号和计算环境仍绑定，避免换卡无法续跑。

SMOKE 与正式输出隔离。正式 pack 独立验证1000题、准确条件清单、同题内容映射、NLL/概率恒等式、实际层/Router/FinalNorm路径、CPU准入的逐视图 BPE、实际音频与 donor 来源、逐题和数组摘要及原生参考覆盖。恢复时保留截断尾部备份，完整行损坏拒绝继续。

前端缓存不回传；逐 token Router 概率属于紧凑统计输入，会回传，供本地精确计算数据集均值 JS。完整隐藏状态、prefix/KV cache、音频与权重不回传。

本地测试证据见 LOCAL_VALIDATION.json，只代表小模型/合成输入的功能验证。生产 checkpoint 与数据仅在远程，正式结果须由计算节点生成。
