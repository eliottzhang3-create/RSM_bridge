## 2026-12-16：修复Mizar循环出口分析MMAU第731题八选项被六选项上限误拒绝

用户回传mesh作业LOOP_EXIT_FAILURE，dataset.prepare→normalize报invalid mmau record at 731，发生在模型载入和run_config认领前，未生成推理题。本轮在本地C:/Xlance/assets/MMAU-main/MMAU-main/mmau-test-mini.json完整复现，文件SHA9f18fda99f8dbc2bc5ecd6323fb5063309f54969810b5c6f1caeb3b8d904cf1c与原官方审计一致：唯一失败原行731、ID7a1dcecc-d303-4759-940b-5d02d2a8c77e，实际有8个choices。原代码误套MMAR最多6项上限；真实GT为原slot index3/A motorsport racing event，候选字母d。

修复仅本分析包dataset.py和相应测试/文档：原槽数支持2～26、按实际数量产生a…z单token候选，抽出candidate_tokens并保持不同普通单token校验；不改原题/原八段choices、不修看似拼接字符串、不删题裁槽或重编号，不触碰训练/共享decoder/旧benchmark代码。非法行错误改报ID、official index、choice count/类型及空字段，input_manifest新增option_layout_audit记录原槽/有效槽数量分布、>6项题、空槽和GT未映射数。新增原官方行731夹具回归、八槽H/NLL/argmax、候选数边界和非法token拒绝；原真实383位置CPU小模型测试扩大为八槽并保留空槽。

完整本地实际2000题只读metadata/原生tokenizer审计通过：MMAU1000原槽数2:27、4:948、5:24、8:1，所有GT可映射；MMAR1000为2:171、3:10、4:815、5:3、6:1，原5个GT无唯一映射保留计错/GT NLL null政策保持。MMAU三组331/230/439、MMAR四组43/404/412/141保持。使用本地Mizar159M/assets/smollm2-135m真实49152 tokenizer，PAD17/EOS0，隔离执行包内原AudioTextDataset.tokenize方法，完整2000题含EOS/256可见padding和实际选项数分词通过；八选题a…h均为不同普通单token。未读波形/权重或运行CUDA；metadata顺序检查不冒充远程parquet物理顺序验证。audit_reports/mizar_ced_loop_exit_analysis_official_inputs.json保存完整SHA/数量/分组/分词指纹和行731证据，复现脚本tests/audit_mizar_ced_loop_exit_official_inputs.py。

本地完整31项回归全部通过零跳过，含真实小型eager/SDPA T2/native等价、MeSH query/提前出口隔离、历史源码94文件校验、基线FP32严格加载、合成2000题/12000决策导出和续跑；验证报告mizar_ced_loop_exit_analysis_validation.json为PASS_LOCAL。Python3.10语法和diff检查通过。继续本地代码→用户GitHub同步→远程执行，未自动commit/push或提交生产GPU。三个target共用同一预处理，修复完整同步后原bash code/RSmol/run_mizar_ced_loop_exit_analysis_3090.sh all可重提，仍pdgpu-3090三项单卡/每项2000题/六出口12000决策，原默认输出根可用于本次模型前失败；真实生产GPU结果待回传。


