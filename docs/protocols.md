# Benchmark 协议与数据目录

全量评测使用八个基准各自完整的评测集。可以通过 `--bench` 选择基准，使用 `--limit` 调试时需另存结果。各基准的 `samples.jsonl` 应已放入 `data/`，缺失时程序在加载模型前报错。

| 能力 | 基准 |
|---|---|
| 3D 场景感知 | MindCube、ERQA |
| 运动与物理量理解 | QuantiPhy |
| 物理规律与事件推理 | IntPhys 2、PAI-Bench-U、LingoQA |
| 通用能力 | MMMU、MME |

## 总览

| Benchmark | 样本清单路径 | 数据规模 | 输入与生成 | 官方解析与指标 |
|---|---|---|---|---|
| QuantiPhy | `data/quantiphy-uniform16/samples.jsonl` | 158 QA / 24 视频 | 等距最多 16 帧 JPEG 置于题前；3D 题附 `depth_info`；greedy，`max_new_tokens=100000`；解析为 NaN 最多重试 5 次（0 值即停） | `vendor/quantiphy_parser.py`；10 阈值 MRA、S2/D2/S3/D3 宏平均、bg/obj 分组、`invalid_percentage`、`official` |
| IntPhys 2 | `data/intphys2/samples.jsonl` | 1,012 视频 / 253 场景 | 1 FPS 偶帧（4–768）；3 个官方 system prompt × 2 次 repeat（每题 6 次）；greedy，`max_new_tokens=512` | 大小写敏感子串匹配（`yes/Yes` 先于 `no/No`，`1` 先于 `0`，不认 `YES`）；全部 trial 准确率/无效率，各分组独立取最优并记录 `selected_trials` |
| ERQA | `data/erqa/samples.jsonl` | 400 QA | TFRecord 解码，按 `visual_indices` 字符偏移穿插图文；greedy，`max_new_tokens=300` | 精确匹配 `text.replace('.', '').strip().lower()`；overall、`question_type`（首标签）、单/多图 accuracy |
| PAI-Bench-U | `data/paibench_u/samples.jsonl` | 1,214 QA | 2 FPS 偶帧（4–768）后均匀截断至 32 帧，按截断前帧数算动态像素上限 `180633600`；greedy，`max_new_tokens=32, num_beams=1` | `vendor/paibench_u_parser.py` + `lmms_mcq_extract.py`（失败随机选 A–E）；overall、`category`、`subcategory`、`random_fallback_count`、`score_seed` |
| MindCube | `data/mindcube/samples.jsonl` | 21,154 QA（full） | 2–4 张多视角图按发布顺序置于题前 + Raw-QA 模板；greedy，`max_new_tokens=4096` | `vendor/mindcube_answer.py` 多级正则优先级；overall、Among / Around（合并 aroundnew）/ Rotation、`unparsed_count` |
| MMMU | `data/mmmu/samples.jsonl` | 900 QA / 30 学科 | 按 `<image 1..7>` 原位图文交错 + `vendor/mmmu_prompt.yaml`；greedy，`max_new_tokens=128` | `vendor/mmmu_eval.py`（MCQ 含随机选，开放题数字归一化）；overall、6 领域、30 学科、`question_type` |
| MME | `data/mme/samples.jsonl` | 2,374 QA / 14 任务 | 单图 + 原题 Yes/No（每图 2 题）；greedy，`max_new_tokens=16` | lowercase 不 strip、只看前 4 字符；14 任务 `acc` / `acc_plus` / `score=100×(acc+acc_plus)`、Perception & Cognition 总分及 `official` 混淆矩阵 |
| LingoQA | `data/lingoqa/samples.jsonl` | 500 QA / 100 场景 | 按原顺序输入 5 帧图和原题，每题贪心生成一次，`max_new_tokens=512` | 卸载 VLM 后在第一张可见 GPU（默认 `cuda:0`）上加载本地 `Lingo-Judge`（`data/lingoqa/judge` 或 `judge.path`），双参考取最大 logit，`> 0` 判对，报告 `lingo_judge_accuracy` |

## 协议固定版本与特殊规则

- **QuantiPhy**：`PaulineLi/QuantiPhy-validation@2d56ff31c22c12bf377b2c2092ff229d291fd830`（上游代码 `aa8daa7`）。采用 16 帧等距采样（不足 16 帧全保留）；保留发布文件名首空格清理及 `video_source="segmentaion"` 拼写兼容；仅四类齐全时输出宏平均，目标为 0 的题不计入 MRA 均值。
- **IntPhys 2**：`facebook/IntPhys2@a077a2f94e25889016fc6e5983cf21e2ddc25fb2`（上游代码 `7f3f589`）。官方难度表仅覆盖 840 条（Easy 104 / Medium 400 / Hard 336），其余 172 条保留在 overall / property / camera 中。
- **ERQA**：`embodiedreasoning/ERQA@5bba488252c5b345a43335bfb9239b6bf12bd91c`。保留原题文本，不追加答题指令，不从长句中抽取字母。
- **PAI-Bench-U**：`shi-labs/physical-ai-bench-understanding@28f4a96d0637b7ddc0eb322227b1d39067012b26`；解析器取自 `lmms-eval@abf4805`。`subcategory` 取冒号前段。
- **MindCube**：`MLL-Lab/MindCube@9c941b46a6bd65b6914669ef7a579948fc9c8467`（上游代码 `b8b7062`）。`subset: full` 仅读 `MindCube.jsonl`（Among 18,204 / Around 1,869 / Rotation 1,081）；`subset: tiny` 读 `MindCube_tinybench.jsonl`（1,050 题）。
- **MMMU**：`MMMU/MMMU@876ce5cb130f7f7e290ce4d9984357737d4db5cf`（上游代码 `b26bdef`）。仅下载 `*/validation-*.parquet`，`mmmu_eval.py` 导入期含 `random.seed(42)`，由 runner 先导入再设 `score_seed`。
- **MME**：`darkyarding/MME@7056f44dac19de35e510b62d734bb2f7a6f64739`（上游代码 `dd29509`）。保留前 4 字符判定（如 `none` 判 `no`，`"   yes"` 判 `other`）。
- **LingoQA** 使用 `official-lingo-judge-project-greedy-question-max512` 协议。题目来自 `wayveai/LingoQA@39d86b1`，裁判模型为 `wayveai/Lingo-Judge@a1a6e21`。评测模型最多生成 512 个 token。评分时，参考答案和预测转为小写并去除首尾空白，问题保留原大小写。裁判分词器将每组问题、参考答案和预测组成的输入截断至最多 128 个 token（`max_length=128`）。

## 本地原始数据目录（如需重新执行 `prepare`）

在 `configs/benchmarks/<name>.yaml` 中设置本地路径后，调用对应模块的 `prepare(config, destination)` 生成 `samples.jsonl`。

| Benchmark | 配置字段 | 目录内容要求 |
|---|---|---|
| QuantiPhy | `source_dir` | `validation_dataset.csv`、`validation_videos/*.mp4` |
| IntPhys 2 | `source_dir` | `Main/metadata.csv` 及引用的视频 |
| ERQA | `tfrecord` | 指向 `erqa.tfrecord` 文件 |
| PAI-Bench-U | `source_dir` | `data/test-*.parquet`、`videos/` |
| MindCube | `source_dir` | 解压后的 `data/` 目录（含 `raw/MindCube.jsonl` 与图像） |
| MMMU | `source_dir` | 30 个 subject 子目录及各自 `validation-*.parquet` |
| MME | `source_dir` | `MME_Benchmark/` 目录（含 14 个任务子目录） |
| LingoQA | `source_dir`、`judge.path` | `val.parquet`、已解压 `images/val/` 及本地 `Lingo-Judge` 目录 |
