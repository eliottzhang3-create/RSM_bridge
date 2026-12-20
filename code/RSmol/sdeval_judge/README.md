# SD-Eval test-emo: CPU / urllib judge

本地 Windows 写核心代码，经 GitHub 同步到远程 Linux 执行。纯 Python3.10+ 标准库，无需安装 `openai`、Torch 或其他包；不加载checkpoint、不读取/解码音频、不申请GPU、不调用vc。独立于正在运行或已经完成的 `samsone_speech_sdeval_generation`，只读已有生成文件及封存metadata。

用户已回传两模型生成各1289行、0skip：cot全部合法/eos；token_gate1288合法/eos，1条预算耗尽且answer未闭合，按生成阶段固定解析导出空回复。本评分器不修复或重生成该题，不删分母，不预置0分；和其他题一样将空字符串发送给裁判，由裁判在官方1–10尺度评分。

## 官方协议与中转接口

来源：[SD-Eval llm_eval.py](https://github.com/AmphionTeam/SD-Eval/blob/main/llm_eval.py) 与 [prompts.py](https://github.com/AmphionTeam/SD-Eval/blob/main/prompts.py)，原始字节及Apache2.0许可证封存在 `official/`。2026-12-20下载；GitHub API查询commit被403限流，未虚构commit，使用文件SHA固定版本：

- prompts.py：`661e19c2d13de3f4a185e96d1fd8cb5eed228c7704abfdd731297a1542667f36`
- llm_eval.py：`a9047afd3e34a7bdec137fe4b01a3ad113f19f7435619b00c835dd937f2d7442`

运行时只AST提取原 `emotion_sys`、`emotion_user_input` 及 `find_number_in_brackets` 函数，不执行官方CLI、SDK导入或其API代码。保持模板原空白/英文全文/情绪 `info.title()`，输入仅原transcript、info和生成阶段固定导出的final reply；不发送音频、模型名、checkpoint路径、think或五条reference。不增加评分指令、JSON模式、max_tokens或max_completion_tokens。请求 `temperature=0`、`seed=1337`、非stream，与官方参数语义一致。评分用原官方解析函数，并加有限值/1–10范围校验；原函数的解析优先级/宽松括号和fallback保留，未另造解析规则。

默认 `base_url=https://api.xi-ai.cn/v1`、请求模型 `gpt-4o`，强制核验返回model为用户连通测试得到的 `gpt-4o-2024-11-20`。 实际alias试评出现返回model交替为别名/日期标识；随后显式请求 `gpt-4o-2024-11-20` 的cot三条已全部PILOT_PASS。以下付费/汇总命令均显式传日期版本并使用独立日期版本输出根，避免混入旧alias试评；Python默认值保持不变以兼容已有绑定。这标识由中转站返回，不代表我们独立验证过上游身份；`seed`和temperature被接受也不保证跨时间输出完全一致。每次保存返回model、system_fingerprint、完整评分解释、request ID和usage。fingerprint变化会汇总披露，不自动选掉某一批分数。

默认请求串行、间隔0.5秒、timeout60秒，每题每次执行最多3次传输尝试。408/409/425/429/部分5xx及网络故障有限指数退避，退避最多30秒，参考数字Retry-After；401/403/400等停止对应模型，不改参数重试。返回模型变化/内容非文本/拒答/finish_reason不是stop/无合法评分时保存原文并停止，不自动换模型、删题、补评分或为获得更好分数重抽。只有两模型各1289个有效分数才给全量平均值。

## 默认路径

生成根：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/samsone_speech_sdeval_generation_fp32_step3879_v1`

| target | 相对生成目录 |
| --- | --- |
| cot | `cot/formal_20261217_221829678912941/step-3879/test-emo` |
| token_gate | `token_gate/formal_20261218_003639208904676/step-3879/test-emo` |

metadata读取 `data/SDeval/prepared/test_emo_audio_v1/provenance/test-emo.json`，固定SHA `feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac`，并检查prepared manifest seal `aad84d2552a5508206b95d002426c90037406a513ae16e6d7db98ef851c72a3e`及inputs.jsonl绑定。只读这些JSON文件，不运行原音频verify/decode，不打开Parquet/TAR/音频或checkpoint。metadata独立官方来源未核实、镜像等价NOT_PROVEN继续披露。

六个生成artifact必须齐全；核run_config/protocol/203或204最终3879恢复记录、progress/report PASS1289/0skip/完整source counts、预测/原始生成文件SHA、每条journal校验和与绑定、全部原序ID、固定answer解析等于预测，复算格式/stop/token统计。两个模型还核原输入waveform/features/prompt指纹、生成source及协议一致。生成文件损坏、未完成、缺题、重复ID或任意不一致均在付费请求前失败；不修复任何生成文件。根路径可通过参数换挂载别名，绑定内容而不是跨节点inode。

Python默认judge输出根（旧alias试评）：`/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/sdeval_judge_gpt4o_step3879_v1`，其下仍按model/各自formal源run/step-3879/test-emo分目录。下面显式日期版本命令使用独立根 `sdeval_judge_gpt4o_20241120_step3879_v1`，后续pilot/judge/summarize始终保持该参数。

## 第一步：本地同步

在仓库根PowerShell审阅后执行。清单只含本judge和必要的两个已有标准库生成辅助文件，不包含大权重或音频。本轮没有自动暂存、commit或push。

```powershell
Set-Location C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge
git add --pathspec-from-file=code/RSmol/sdeval_judge/sync_files.txt
git diff --cached --stat
git diff --cached --check
git commit -m "Add CPU urllib SD-Eval judge with resumable official scoring"
git push
```

## 第二步：远程只读检查，零API请求

已有mellow_c8204d8环境可以直接使用；无需另建环境或pip安装。

```bash
cd /hpc_stor03/sjtu_home/jinwei.zhang/code/RSLAM
git pull --ff-only
python -B -u code/RSmol/judge_sdeval_test_emo.py check all
```

应出现两条 `INPUT_VERIFIED` 和最后 `READY_FOR_JUDGE`，cot empty_replies0、token_gate1。`check` 无需key、不访问网络、不创建评分输出。只预览路径/参数可用：

```bash
python -B code/RSmol/judge_sdeval_test_emo.py pilot all --check-args
```

## 第三步：密钥仅终端隐藏输入

如果仍在之前测试时已export密钥的终端，可继续使用。新终端执行以下三行；按回车后key仅当前终端及其子进程可用，不打印、不写源文件或Git，不用命令行参数传key。

```bash
read -r -s -p "请输入中转站 API Key: " SD_EVAL_API_KEY
printf '\n'
export SD_EVAL_API_KEY
```

## 第四步：试评，每模型三条，共六个基础请求

```bash
python -B -u code/RSmol/judge_sdeval_test_emo.py pilot all \
  --model gpt-4o-2024-11-20 \
  --expected-response-model gpt-4o-2024-11-20 \
  --output-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/sdeval_judge_gpt4o_20241120_step3879_v1
```

自动选官方原序中每个source的第一条，即索引0/80/464，不按预测好坏或GT筛选。两模型用同三条ID，使用正式完全相同提示词与参数。每条打印 `JUDGE_RESULT`，两模型各应得到 `PILOT_PASS`、scored_rows3、sd_eval_score null（不能把试评分当完整SD-Eval结果）。返回模型不同会失败并保留原响应，先核中转站，不静默降低检查。

试评原响应及分数已写同一评分journal，正式全量时复用六条，不重新请求。建议先把两个试评末尾JSON输出回传核对；不要用试评分调整提示词、筛选题或挑分数。

## 第五步：全量评分

试评正常后执行：

```bash
python -B -u code/RSmol/judge_sdeval_test_emo.py judge all \
  --model gpt-4o-2024-11-20 \
  --expected-response-model gpt-4o-2024-11-20 \
  --output-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/sdeval_judge_gpt4o_20241120_step3879_v1
```

两个模型顺序评分，各保留完整1289分母，共2578个基础请求，包含已缓存的6次试评。传输重试会增加实际调用数和可能费用，单价以实验室中转站为准；usage记录可核消耗，本工具不猜价格。也支持将 `all` 换成 `cot` 或 `token_gate` 单独执行。同一目标有进程锁，不要并发重复跑同一target。

每模型只有收齐全部1289个有效评分才输出 `SD_EVAL_JUDGE_PASS` 和 `sd_eval_score`。空回复会得到裁判实际评分并计入。任何未解决题都保持 `JUDGE_INCOMPLETE`、sd_eval_score null，不以成功子集均值冒充全量分数。

全量完成后，纯本地CPU汇总两个模型：

```bash
python -B -u code/RSmol/judge_sdeval_test_emo.py summarize all \
  --model gpt-4o-2024-11-20 \
  --expected-response-model gpt-4o-2024-11-20 \
  --output-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/sdeval_judge_gpt4o_20241120_step3879_v1
```

重新验证生成输入、评分配置、全部请求journal与原评分解析后，写 `comparison_summary.json` 和 `paired_scores.csv`，含cot/token_gate各均分及token_gate减cot的1–10评分点差；不是准确率百分比，不自动宣称统计显著或架构因果优势。

## 续跑与错误

正常中断后重复原 `pilot` / `judge` 命令，已持久保存的成功题不重复调用。输出绑定生成文件内容SHA、metadata、官方prompt/parser版本、endpoint、请求/返回模型、judge源码及传输参数；配置变化或混入其他模型拒绝续写。需要换模型/协议实验请指定新 `--output-root`，不要删掉旧结果来冒充同一实验。

每次发送前先fsync记录request_started，每个HTTP结果/失败再append+fsync/checksum。崩溃时只有start没有finish的请求可能已在服务端计费；默认不自动重发。judge journal无换行的尾部会先备份再截断，完整坏行拒绝；不修复原生成journal。断线/超时的自动有限重试也可能在服务端已完成，因此不能保证网络异常时绝对只计费一次。

此前已失败/含糊的题，或无合法分数/版本变化/鉴权问题，不会在重复命令时默默重新抽分。检查 `request_journal.jsonl` 和中转站状态后，若明确需要新一次付费尝试：

```bash
python -B -u code/RSmol/judge_sdeval_test_emo.py judge all --retry-failed \
  --model gpt-4o-2024-11-20 \
  --expected-response-model gpt-4o-2024-11-20 \
  --output-root /hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/sdeval_judge_gpt4o_20241120_step3879_v1
```

该参数只补未成功题，已成功分数保持；本次每题仍最多3次传输尝试。不得以该参数挑选更高分。无合法评分会停下保留原文，仍不能跳题或补0分。key改变无需新目录；endpoint、model或其他绑定参数改变需要新目录。

`urllib`默认验证HTTPS证书，禁止HTTP重定向以避免凭据被转发。密钥只在Authorization请求头内，响应/错误中的同值文本会脱敏。不把key放入run_config、journal或stdout。

## 输出文件

- `judge_config.json` / `input_catalog.json`：评分身份及实际文本输入快照（无key、think、refs）。
- `request_journal.jsonl`：逐次请求intent、payload摘要、原始响应/错误、usage/model/fingerprint、解析评分及校验和。
- `scores.jsonl`：官方兼容 `utt_id/score/rate_details`，试评/中断阶段仅含已成功题，完整性看报告。
- `per_utterance.csv`：全部1289题含source、生成格式状态、是否空reply、评分/未解决标记。
- `progress.json` / `evaluation_report.json`：完成量、请求次数、分组成绩、返回版本/指纹和限制；完整分数只在PASS时发布。

## 本地验证

```powershell
python -B tests/validate_sdeval_judge.py
```

全部测试仅标准库：真实临时文件/JSON/SHA/锁/fsync/断点journal/官方snapshot AST/prompt及原parser/CLI，urllib Request和HTTP错误通过模拟响应验证。完整两模型2578条生成与评分、checkpoint审计字段、返回模型和usage均为明确合成夹具；没有读取远程生产输出或发送真实付费请求，夹具7分不是模型实测成绩。真实连通依据是用户此前HTTP200/API_OK/model gpt-4o-2024-11-20的回传。生成代码与音频准备代码原字节保持。
