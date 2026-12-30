# 评测协议与数据目录

当前只使用 v2 评分规则。各基准的 `protocol` 标识来自 [configs/benchmarks/](../configs/benchmarks/)。旧版实现保存在 Git 标签 `official_eval`。升级后请指定新的 `--output` 文件重新评测，保留历史结果原有的协议名和分数。即使仅选择部分基准，续评时发现结果文件中已有基准的协议与当前套件不一致，或模型权重路径、LoRA 路径发生变化，程序也会停止。

## 输入与生成

默认运行八个基准各自完整的评测集。`--bench` 选择基准，`--limit` 仅用于调试并需另存结果。样本清单位于 `data/<目录>/samples.jsonl`。各项均使用贪心解码，表中生成上限为单次回答的 `max_new_tokens`。

| 基准与样本目录 | 规模 | 输入 | 生成上限 | 协议标识 |
|---|---|---|---:|---|
| QuantiPhy · `quantiphy-uniform16` | 158 题，24 段视频 | 等距抽取最多 16 帧 JPEG 放在题前，3D 题附 `depth_info` | 100,000 | `v2-quantiphy-zero-shot-uniform-16-frames` |
| IntPhys 2 · `intphys2` | 1,012 段视频，253 个场景 | 按 1 FPS 等距抽帧，三条系统提示各生成两次 | 512 | `v2-intphys2-main-1fps-3prompts-2repeats-mean` |
| ERQA · `erqa` | 400 题 | 解码 TFRecord，按 `visual_indices` 字符偏移穿插图文，保留原题 | 300 | `v2-erqa-choice` |
| PAI-Bench-U · `paibench_u` | 1,214 题 | 按 2 FPS 抽帧，再均匀选取最多 32 帧，按截断前帧数计算每帧像素上限 | 32 | `v2-paibench-u-direct-hf-32frames` |
| MindCube · `mindcube` | 21,154 题 | 按原顺序将 2–4 张多视角图片放在题前，使用 Raw-QA 模板 | 4,096 | `v2-mindcube-raw-qa-full` |
| MMMU · `mmmu` | 900 题，30 个学科 | 使用 `vendor/mmmu_prompt.yaml`，在 `<image 1>` 至 `<image 7>` 的位置插入对应图片 | 2,048 | `v2-mmmu-validation-zero-shot-max2048` |
| MME · `mme` | 2,374 题，14 项任务 | 单图加原题，每图两道 Yes/No 题 | 16 | `v2-mme-paired` |
| LingoQA · `lingoqa` | 500 题，100 个场景 | 按原顺序输入 5 帧图和原题 | 512 | `v2-lingo-judge-greedy-question-max512` |

IntPhys 2 和 PAI-Bench-U 的抽帧数量按偶数确定，通常为 4–768 帧，短视频受实际帧数限制。PAI-Bench-U 的总像素预算为 180,633,600。

## 答案解析与计分

评分前去掉 `<think>…</think>` 中的推理，包括未闭合标签后的内容。除了 LingoQA，评分器还识别 `<answer>…</answer>`、`Final Answer: …` 和 `\boxed{…}` 等明确结论。未解析的选择题和二分类题均计错，保留在准确率分母中。

### ERQA、PAI-Bench-U、MindCube 和 MMMU 选择题

只在当前题目提供的选项中识别一个答案。`B`、`(B)`、`B)` 和 `The answer is B.` 均可表示 B。按选项全文匹配时，优先区分大小写，例如遗传学题中的 `XAXA` 和 `XAXa`。精确匹配失败后才尝试忽略大小写。单个有效字母优先按选项编号解释。字母和选项正文冲突时计错。`A or B`、`B is incorrect` 或超出选项范围的字母均无法确定答案。四项都报告总体准确率和 `unparsed_count`。

- ERQA 按 `question_type` 的首个标签、单图和多图统计准确率。
- PAI-Bench-U 按 `category` 和 `subcategory` 统计准确率，子类别取冒号前的部分。
- MindCube 分别统计 Among、Around（含 aroundnew）和 Rotation 的准确率。
- MMMU 同时包含开放题，按六个领域、30 个学科和题型统计准确率。选择题中正文完全相同的重复选项按同一答案计分。开放题比较完整的最终答案，支持多个参考答案。参考值未注明单位时，按题目要求的数值比较。数值按等值关系比较，例如 `1/4`、`0.25` 和 `25%` 等价。`0.004` 与 `0` 不等价。

### QuantiPhy

按题目指定的单位换算回答并取绝对值。回答只含数字时默认使用题目要求的单位。四道未指定单位的直径题直接使用回答中的数值。若题目要求 `cm/s^2`，则 `-9 cm/s^2`、`-9 cm/s²` 和 `-0.09 m/s²` 均得到 `9`。模型只给出数值时，视为使用了题目要求的单位。题目未指定单位时直接使用回答的数值，不从背景信息推断单位。

无法解析或单位不兼容时只重试该题，每题含首次在内最多生成五次。解析出零值时立即停止。零值和最终仍无法解析的回答计入 `invalid_percentage`，在标准答案为正的题上记零分。

单题 MRA 为相对误差严格小于以下十个阈值的比例，阈值依次为 5%、10%、20%、30%、40%、50%、60%、70%、80%、90%。例如标准答案为 11、预测值为 9 时，相对误差约为 18.18%，单题 MRA 为 80%。误差恰为 20% 时，单题 MRA 为 70%。

先分别计算 S2、D2、S3、D3 的平均 MRA，再对四类等权求平均得到 `mra_average`。背景和对象分组也采用四类宏平均。仅标准答案为正的题计入 MRA 均值。缺少任一类有效参考值时，宏平均记为 `null`。`metrics` 中的 MRA 以百分数表示，`official` 字段中的 MRA 为 0 至 1 的比例。

### IntPhys 2 与 MME

Yes/No 不区分大小写，允许首尾空白和常见标点，识别明确的结论。`YES` 有效，`none` 和 `yesterday` 均无效。

- IntPhys 2 的三条提示按顺序要求 Yes/No、1/0、Yes/No。数字题要求独立的 `0` 或 `1`，`frame 10` 无效。每条提示重复两次，记录六次试验各自的准确率和无效率。总体及各属性、难度、相机分组的 `accuracy` 取六次准确率的算术平均，`n` 为对应的视频数。
- MME 的 `acc` 按题统计，`acc_plus` 按同一任务、同一图片的完整题对统计，只有两题都对才计为正确。使用 `--limit` 时，未配对的问题仍计入 `acc`。任务得分等于两项百分数相加，满分 200。某任务没有完整题对时，该任务的 `acc_plus` 和得分，以及对应领域的得分均为 `null`。分别汇总 Perception 和 Cognition 得分，`official` 字段保留各任务统计与混淆矩阵。

### LingoQA

推理模型释放后，Lingo-Judge 复用第一张可见 GPU（默认 `cuda:0`），每批最多处理 32 题。裁判使用去掉推理内容后的回答，空白回答直接计错。问题保留原大小写，参考答案和预测转为小写并去除首尾空白。每组问题、参考答案与预测合计最多 128 个 token。对两条参考答案分别评分，最大 logit 严格大于 0 时判对，报告 `lingo_judge_accuracy`。

## 数据来源与固定版本

- **QuantiPhy** 使用 `PaulineLi/QuantiPhy-validation@2d56ff31c22c12bf377b2c2092ff229d291fd830`（上游代码 `aa8daa7`）。兼容发布文件名的前导空格和 `video_source="segmentaion"` 拼写。
- **IntPhys 2** 使用 `facebook/IntPhys2@a077a2f94e25889016fc6e5983cf21e2ddc25fb2`（上游代码 `7f3f589`）。官方难度表覆盖 840 条（Easy 104 / Medium 400 / Hard 336），其余 172 条保留在总体、属性和相机统计中。
- **ERQA** 使用 `embodiedreasoning/ERQA@5bba488252c5b345a43335bfb9239b6bf12bd91c`。
- **PAI-Bench-U** 使用 `shi-labs/physical-ai-bench-understanding@28f4a96d0637b7ddc0eb322227b1d39067012b26`。
- **MindCube** 使用 `MLL-Lab/MindCube@9c941b46a6bd65b6914669ef7a579948fc9c8467`（上游代码 `b8b7062`）。全量评测读取 `MindCube.jsonl`，包括 Among 18,204 题、Around 1,869 题和 Rotation 1,081 题。
- **MMMU** 使用 `MMMU/MMMU@876ce5cb130f7f7e290ce4d9984357737d4db5cf`（上游代码 `b26bdef`）。只下载 `*/validation-*.parquet`。
- **MME** 使用 `darkyarding/MME@7056f44dac19de35e510b62d734bb2f7a6f64739`（上游代码 `dd29509`）。
- **LingoQA** 的题目来自 `wayveai/LingoQA@39d86b1`，裁判模型为 `wayveai/Lingo-Judge@a1a6e21`。本地权重位于 `data/lingoqa/judge` 或 `judge.path` 指定的目录。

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
