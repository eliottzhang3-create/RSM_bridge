# 固定源码与适配说明

`upstream/sources.json`记录原文URL、SHA和HF/GitHub各自revision。`upstream`中的原模型、配置、API、音频文件保持原文（允许源码LF转换），保留Apache许可证。

- `model.py`继承发布CausalLM，覆盖两个构造方法，Whisper与Qwen3实际attention均选择SDPA。其余MoE/embedding注入/forward/HF生成/cache更新/loss方法继承原实现；本路线只调用推理。
- `reference_api.py`与`upstream/official_api.py`只有音频工具import路径差异。生产 `NativeInputs` 继承该API的原`_prepare_inputs`，不调用其下载/原FA2构造器；覆盖音频加载阶段为明确SoundFile解码，剩余mono/resample/pad/mel调用固定官方函数。
- 增加音频占位/shape/finite/上下文检查、显式greedy/EOS/cache/精度设置、只读观察、实际backbone embeddings缓存参考、权重加载审计和结果保存。原生成ID过滤保留，原始IDs同时存档。
- HF公开CausalLM.forward重建inputs_embeds，故缓存对照直接调用原backbone，不调用会丢失音频的外层forward。受控后EOS续写仅作探针，不改变正式生成停止规则。
- 远程原始模型目录代码不改；完整权重通过项目类from_pretrained加载。此路线没有外部flash-attn依赖和全局AutoModel monkey patch。
- 2026-12-04 v2：根据用户提供的两benchmark三步BF16/math失败而严格FP32/math通过证据，cache_diagnostics.py分离数值与缓存正确性。保留原BF16逐项误差和strict_bf16_status；结构、finite、prefill、BF16三步top1与BF16 math行为、严格FP32 math及原参数对象恢复全部通过时可走独立验收路径，不宣称BF16 logits已allclose。此验收策略与原仅诊断阶段不同，写入schema2与默认v2输出。实际BF16正式生成/数据/模板/预算不改；FP32仅在同一音频embeddings的文本backbone作首题参考，异常/不足证据仍不记已完成行。
