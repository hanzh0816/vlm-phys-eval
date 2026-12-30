# VLM physical understanding evaluation

项目只保留[全量评测](configs/full.yaml)。八个基准按四类能力展示，各自使用完整评测集。一次运行评测一个模型，所有可见 GPU 共同处理当前基准，主进程按基准将结果写入同一个 JSON 文件。

**八项评测统一使用 [v2 评分协议](docs/protocols.md)。** 旧版代码保存在 Git 标签 `official_eval`。升级后请为每个模型指定新的 `--output` 并重新评测。原结果只保存汇总指标，无法从中重新计算新分数。新旧结果分开保存、导出和比较。

评测数据、提示词、抽帧和评分属于 benchmark；权重加载、chat template、张量处理和生成属于 model adapter。第一版提供 Qwen3-VL 的 base、PEFT LoRA 和 merged checkpoint 加载，新增其他 VLM 只需按约定实现一个模型适配器。

## 使用

以下命令在项目根目录执行。按所用推理引擎选择 vLLM 或 Transformers 的安装方式。两种环境都包含数据准备、评分和测试所需的依赖。

`configs/models/vllm.yaml`、`base.yaml` 和 `finetuned.yaml` 默认从 `~/models/Qwen3-VL-4B-Instruct/` 加载基础模型。`finetuned.yaml` 还从 `~/models/MJCF-Full/checkpoint-190/` 加载 LoRA。若权重放在其他位置，修改所用 YAML 中的 `model_path` 和 `adapter_path`，或用 `--adapter` 指定 LoRA 目录。

评测前需要准备好所选基准的 `data/<bench>/samples.jsonl`。具体步骤见[安装与数据准备](docs/server-setup.html)。

### vLLM 离线并行推理

安装 [vLLM 0.19.0](https://docs.vllm.ai/en/v0.19.0/getting_started/installation/gpu/) 的评测环境。以下命令为 PyTorch 2.10.0 选择 CUDA 12.8 构建。已有对应环境时可直接运行评测，无需启动推理服务。

```bash
python3.11 -m venv .venv-vllm
source .venv-vllm/bin/activate
python3 -m pip install uv
uv pip install --torch-backend=cu128 -e '.[vllm]'
```

按可用卡号修改 `CUDA_VISIBLE_DEVICES`。省略 `--bench` 和 `--limit` 即可运行八项全量评测。

```bash
# 可选，在四张卡上试跑 MME 前 128 题
CUDA_VISIBLE_DEVICES=0,1,2,3 vlm-phys-eval \
  --model configs/models/vllm.yaml --bench mme --limit 128 \
  --output outputs/v2/smoke-mme-uni.json

# 四卡评测基础模型，默认每卡最多同时调度 4 条序列
CUDA_VISIBLE_DEVICES=0,1,2,3 vlm-phys-eval \
  --model configs/models/vllm.yaml --output outputs/v2/base-uni.json

# 八卡评测同一份 LoRA
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 vlm-phys-eval \
  --model configs/models/vllm.yaml --batch-size 4 \
  --adapter ~/models/MJCF-Full/checkpoint-190 --name MJCF-Full-190 \
  --output outputs/v2/mjcf-full-190-uni.json
```

选择分配给本次评测的 GPU。程序按可见卡数设置原生数据并行（DP），每张卡加载一份完整模型（TP=PP=1）。`distributed_executor_backend: uni` 让每个副本的 EngineCore 直接执行推理，省去额外的 GPU worker 子进程。CPU 线程并发准备媒体并按题提交请求，vLLM 动态分配请求，各卡独立执行连续批处理。

`--batch-size` 指定每卡同时调度的序列数上限，默认 4。四卡合计上限为 16 条，八卡为 32 条。`data_parallel_size` 和 `max_num_seqs` 由程序传入，请勿在 YAML 的 `vllm` 下重复填写。

[默认配置](configs/models/vllm.yaml) 使用 BF16、eager 执行和 `TORCH_SDPA` 视觉注意力，显存预算为每张卡总显存的 50%，关闭前缀缓存。`max_num_batched_tokens: 2048` 限制每卡每个调度步骤处理的 token 总数。每题的生成上限仍由基准的 `max_new_tokens` 决定，包括 QuantiPhy 的 100,000 token。两种引擎共用对话模板、媒体顺序、抽帧和缩放代码，均使用贪心解码。

### Transformers 批量推理

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .

# 每个基准的前 2 题
CUDA_VISIBLE_DEVICES=0 vlm-phys-eval \
  --model configs/models/base.yaml \
  --limit 2 --output outputs/v2/smoke-base.json

# 八张卡共同评测基础模型，每张卡每批最多处理两条样本
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 vlm-phys-eval \
  --model configs/models/base.yaml --batch-size 2 \
  --output outputs/v2/base-full.json

# 在所有可见 GPU 上评测同一份 LoRA
vlm-phys-eval \
  --model configs/models/base.yaml \
  --adapter ~/models/MJCF-Full/checkpoint-190 --name MJCF-Full-190 \
  --output outputs/v2/mjcf-full-190.json
```

MJCF-Full 使用 Pilot 训练集的 24,240 个视角，经过 190 次参数更新，学习根据 RGB-D 图像生成静态 MJCF。评测已合并的权重时，参考 `configs/models/merged.example.yaml`。用 `--name` 指定结果中的模型名。

用 `CUDA_VISIBLE_DEVICES` 指定可见 GPU，例如 `0,2,5`。只选一张卡时，程序在当前进程中推理。选择多张卡时，程序为每张卡启动一个进程，各自加载一份完整模型，跨基准复用。每个进程完成一批后就领取下一批。

`--batch-size` 指定每张卡每批最多处理的样本数，默认为 1。设为 1 时仍可使用多张卡。批量推理时，程序将图片数量相近的题目排在一起。实际显存占用还取决于分辨率、视频帧数和回答长度。需要为不同基准设置不同批量时，可分次使用 `--bench`，将同一模型的结果写入同一个 `--output`。

### 评分与续评

MMMU 每题最多生成 2,048 个 token，给需要计算的题目留出生成最终答案的空间。主进程按原题序汇总当前基准的全部预测。评分时忽略 `<think>` 中的推理内容。选择题只接受题目提供的选项，支持明确的选项字母或唯一匹配的选项全文。无法确定选择时计错，并计入 `unparsed_count`。IntPhys 2 每段视频使用三条提示，每条生成两次，总体与分组准确率都取六次结果的均值。

QuantiPhy 读取 `data/quantiphy-uniform16/samples.jsonl`，等距采样最多 16 帧。按题目指定的单位换算数值并取绝对值，零值无效且立即停止。无法解析或单位不兼容时重试，每题总计最多生成五次。

使用 `--bench quantiphy --bench mme` 可以只跑 QuantiPhy 和 MME，每项仍覆盖完整评测集。`--limit` 只用于调试，结果单独保存，不导入看板。若更改了 `--limit` 或切换到全量评测，请另选 `--output` 文件。

只有 [LingoQA](configs/benchmarks/lingoqa.yaml) 需要 GPU 评分。两种推理引擎都对原题贪心解码，每题最多生成 512 个 token。所有基准完成推理并释放评测模型后，Lingo-Judge 复用第一张可见 GPU（`cuda:0`），无需预留显卡。每批最多处理 32 题。去除推理内容后为空的回答计错，其他回答取两条参考答案对应的最大 logit，大于 0 时判对。

每完成一项评分，程序就把指标写入结果文件。中断后重跑同一命令，已写入的基准会跳过，未完成的基准从头评测。即使只指定一项 `--bench`，文件中已有基准的协议与当前套件不一致时，程序也会拒绝续评。更换基础模型或合并权重的路径、LoRA 绝对路径时，程序也会拒绝续评。更换推理引擎或评测配置时，请使用新的 `--output` 文件。

## 覆盖范围

| 能力 | 基准 | 全量规模 | 主要输出 |
|---|---|---:|---|
| 3D 场景感知 | MindCube full | 21,154 题 | 总体和 Among、Around、Rotation 准确率，未解析数 |
| 3D 场景感知 | ERQA | 400 题 | 总体、分题型、单图和多图准确率，未解析数 |
| 运动与物理量理解 | QuantiPhy validation | 158 题 / 24 段视频 | S2、D2、S3、D3 四类 MRA 及宏平均，背景和对象分组，无效答案比例 |
| 物理规律与事件推理 | IntPhys 2 Main | 1,012 段视频 / 253 个场景 | 六次试验各自的准确率和无效率，总体及按属性、难度、相机分组的平均准确率 |
| 物理规律与事件推理 | PAI-Bench-U | 1,214 题 | 总体、类别和子类别准确率，未解析数 |
| 物理规律与事件推理 | LingoQA evaluation | 500 题 / 100 个场景 | Lingo-Judge 准确率 |
| 通用能力 | MMMU validation | 900 题 / 30 个学科 | 总体、六个领域、30 个学科和各题型准确率，未解析数 |
| 通用能力 | MME | 2,374 题 / 14 项任务 | 各任务逐题准确率 acc、完整题对中两题都答对的比例 acc+，感知和认知两项得分 |

各基准独立计分。详细规则、固定版本与数据目录见 [docs/protocols.md](docs/protocols.md)，完整结构说明见 [docs/project-guide.html](docs/project-guide.html)。

## 结果文件

默认写入 `outputs/<model_name>.json`。下例为结果结构节选，省略了各项 `metrics` 的内容和部分汇总字段。QuantiPhy 和 MME 保留 `official` 字段名以便导出，评分规则以 `protocol` 为准。

```json
{
  "model": "MJCF-Full-190",
  "model_config": { "...": "..." },
  "limit": null,
  "experiment": {
    "training": {
      "samples": 24240, "seed": 42, "learning_rate": 0.0001,
      "gpus": 8, "batch_per_device": 1, "gradient_accumulation": 16, "effective_batch_size": 128
    }
  },
  "benchmarks": {
    "quantiphy": { "protocol": "v2-quantiphy-zero-shot-uniform-16-frames", "n": 158, "metrics": [] },
    "intphys2": { "protocol": "v2-intphys2-main-1fps-3prompts-2repeats-mean", "n": 1012, "metrics": [], "aggregation": "mean accuracy across prompts and repeats" }
  }
}
```

### PhysSpec 训练参数

使用 `--adapter` 或模型 YAML 的 `adapter_path` 加载 LoRA 时，程序从权重目录的父目录读取以下训练记录。目录名可以自定。没有训练记录或未指定 LoRA 时，评测照常进行，结果默认省略训练信息。

| 训练目录中的文件 | 用途 |
|---|---|
| `args.json` | 读取训练时的进程数（每卡一个进程）、单卡批量、梯度累积步数、学习率和随机种子。前三项相乘得到有效批量。 |
| SFT 的 `config.json`、`data/train.jsonl` | 配置摘要提供学习率和有效批量。训练清单的记录数为训练样本数。 |
| CE / DPO 的 `settings.json` | `observations` 为本阶段的训练样本数，每个偏好对计一条。`swift` 提供本次训练的参数，若与 `args.json` 重复，以后者为准。 |

训练样本数表示本阶段训练集的大小。程序默认省略优化步数。导入看板前可在结果 JSON 中手动填写 `experiment.training.steps`，续评和导出都会保留已填写的值。

若同一协议的结果缺少训练信息，可用相同的 checkpoint、基准和输出路径重跑原评测命令。已完成的基准不会重复推理。评测使用的 GPU 数和批量大小与 `experiment.training` 中的训练参数相互独立。

## 导入评测看板

将全量评测结果导入 [PhysSpec · VLM 评测看板](https://physspec-vlm-eval.hanzhonghui0816.chatgpt.site) 时，可用 [scripts/print_result.py](scripts/print_result.py) 指定方法名和基础模型。每条命令输出一行 JSON，包含各项成绩和已有的训练参数。将对应的一整行粘贴到看板中即可。脚本仍能导出旧版结果，保留原协议和已有的历史评分字段，导出时不重新计分。

```bash
python3 scripts/print_result.py outputs/v2/base-full.json \
  --name Base --base-model Qwen3-VL-4B-Instruct
python3 scripts/print_result.py outputs/v2/mjcf-full-190.json \
  --name MJCF-Full --base-model Qwen3-VL-4B-Instruct
python3 scripts/print_result.py outputs/v2/physevolve.json \
  --name PhysEvolve --base-model Qwen3-VL-8B-Instruct
```

`--base-model` 填写微调前的模型名称。直接评测原始模型时填写它自身的名称。该参数只设置导出 JSON 中的 `experiment.base_model`，不会修改原文件。省略参数时，脚本保留原文件中已有的 `experiment.base_model`。旧结果缺少此字段时仍可导出，看板会显示「未记录」。

直接导入单个结果文件时，也可在导入窗口填写「基础模型」。要为看板中的旧实验补充基础模型，可从「实验详情」下载该实验的 JSON，重新导入时只填写「基础模型」。看板会在原记录上补充缺失的字段，保留实验 ID 和成绩。

看板在每个方法名下显示基础模型。切换对照模型只改变分差的计算参照。基础模型不同的两种方法之间的分差以灰色显示。要衡量 PhysEvolve 的微调收益，应在相同评测协议下与未经微调的 Qwen3-VL-8B-Instruct 比较。

## 扩展与验证

[接口约定](docs/adapter-contract.md) 描述模型适配器与 benchmark 接口。接入新模型时实现 `Model(config)`、`generate(messages, generation)` 和 `close()`，使用固定批次时还需实现 `generate_batch(conversations, generation)`。在模型 YAML 中用 `adapter: package.module:Model` 指定适配器。新增 benchmark 时在 `benchmarks/<name>.py` 实现预测与评分，并加入套件配置。

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖进程间的 GPU 分配、模拟 vLLM 引擎的请求调度、批量预测与题序恢复、多图顺序、视频采样、多轮生成、各类答案解析与指标计算、按基准续评和 Lingo-Judge 批量评分。
