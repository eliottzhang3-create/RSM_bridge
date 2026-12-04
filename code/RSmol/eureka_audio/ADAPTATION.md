# 固定源码与适配说明

`upstream/sources.json`记录原文URL、SHA和HF/GitHub各自revision。`upstream`中的原模型、配置、API、音频文件保持原文（允许源码LF转换），保留Apache许可证。

- `model.py`继承发布CausalLM，覆盖两个构造方法，Whisper与Qwen3实际attention均选择SDPA。其余MoE/embedding注入/forward/HF生成/cache更新/loss方法继承原实现；本路线只调用推理。
- `reference_api.py`与`upstream/official_api.py`只有音频工具import路径差异。生产 `NativeInputs` 继承该API的原`_prepare_inputs`，不调用其下载/原FA2构造器；覆盖音频加载阶段为明确SoundFile解码，剩余mono/resample/pad/mel调用固定官方函数。
- 增加音频占位/shape/finite/上下文检查、显式greedy/EOS/cache/精度设置、只读观察、实际backbone embeddings缓存参考、权重加载审计和结果保存。原生成ID过滤保留，原始IDs同时存档。
- HF公开CausalLM.forward重建inputs_embeds，故缓存对照直接调用原backbone，不调用会丢失音频的外层forward。受控后EOS续写仅作探针，不改变正式生成停止规则。
- 远程原始模型目录代码不改；完整权重通过项目类from_pretrained加载。此路线没有外部flash-attn依赖和全局AutoModel monkey patch。
- 2026-12-04：cache_diagnostics.py仅在原数值门槛失败后追加BF16 math与FP32权重映射诊断，保存实际位置/KV/mask与分布误差；使用固定同一延长token序列。FP32只运行在同一音频embeddings的文本backbone，不能称为完整模型FP32推理，也不改BF16正式生成/通过条件。生产参数对象保持；异常诊断不记已完成行。
