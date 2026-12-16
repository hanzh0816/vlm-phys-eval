# VLM physical understanding evaluation

项目只保留[全量评测](configs/full.yaml)。八个基准按四类能力展示，各自使用完整评测集和官方指标。一次运行加载一个模型，结果按基准写入同一个 JSON 文件。

评测数据、提示词、抽帧和评分属于 benchmark；权重加载、chat template、张量处理和生成属于 model adapter。第一版提供 Qwen3-VL 的 base、PEFT LoRA 和 merged checkpoint 加载，新增其他 VLM 只需按约定实现一个模型适配器。

## 使用

使用 Python 3.11 或更高版本创建虚拟环境。默认安装包含模型推理、数据准备、评分和测试所需的依赖。

```bash
cd ~/code/vlm-phys-eval
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

在评测机器上准备模型和数据。`configs/models/base.yaml` 和 `configs/models/finetuned.yaml` 默认从 `~/models/Qwen3-VL-4B-Instruct/` 加载基础模型。后者还从 `~/models/MJCF-Full/checkpoint-190/` 加载 LoRA。`~` 代表当前用户的主目录。若权重放在其他位置，修改所用 YAML 中的 `model_path` 和 `adapter_path`，或用 `--adapter` 指定 LoRA 目录。

评测前需要准备好所选基准的 `data/<bench>/samples.jsonl`。具体步骤见[安装与数据准备](docs/server-setup.html)。

```bash
# 小样本检查，每个 benchmark 前 2 个问题
CUDA_VISIBLE_DEVICES=0 vlm-phys-eval \
  --model configs/models/base.yaml \
  --limit 2 --output outputs/smoke-base.json

# 正式运行基础模型
CUDA_VISIBLE_DEVICES=0 vlm-phys-eval \
  --model configs/models/base.yaml \
  --output outputs/base-full.json

# 直接在基础配置上挂载任意 LoRA checkpoint
CUDA_VISIBLE_DEVICES=0 vlm-phys-eval \
  --model configs/models/base.yaml \
  --adapter ~/models/MJCF-Full/checkpoint-190 --name MJCF-Full-190 \
  --output outputs/mjcf-full-190.json
```

MJCF-Full 使用 Pilot 训练集的 24,240 个视角，经过 190 次参数更新，学习根据 RGB-D 图像生成静态 MJCF。评测已合并的权重时，参考 `configs/models/merged.example.yaml`。用 `CUDA_VISIBLE_DEVICES` 选择 GPU，`--name` 指定结果中的模型名。

QuantiPhy 采用 16 帧等距采样，读取 `data/quantiphy-uniform16/samples.jsonl`。

使用 `--bench quantiphy --bench mme` 可以只跑 QuantiPhy 和 MME，每项仍覆盖完整评测集。`--limit` 只用于调试，结果单独保存，不导入看板。若更改了 `--limit` 或切换到全量评测，请另选 `--output` 文件。

每完成一项，程序就把指标写入结果文件。中断后用相同的模型和输出路径重跑，程序会跳过已完成的项目。更换检查点或迁移到其他机器后，如果 LoRA 的绝对路径发生变化，请用 `--output` 指定新的结果文件。LingoQA 在 VLM 释放显存后调用 Lingo-Judge 评分。

## 覆盖范围

| 能力 | 基准 | 全量规模 | 主要输出 |
|---|---|---:|---|
| 3D 场景感知 | MindCube full | 21,154 题 | 总体和 Among、Around、Rotation 准确率，未解析数 |
| 3D 场景感知 | ERQA | 400 题 | 总体、分题型、单图和多图准确率 |
| 运动与物理量理解 | QuantiPhy validation | 158 题 / 24 段视频 | S2、D2、S3、D3 四类 MRA 及宏平均，背景和对象分组，无效答案比例 |
| 物理规律与事件推理 | IntPhys 2 Main | 1,012 段视频 / 253 个场景 | 六次试验的准确率和无效率，各指标最优试验，按属性、难度、相机分组 |
| 物理规律与事件推理 | PAI-Bench-U | 1,214 题 | 总体、类别和子类别准确率，随机回退数 |
| 物理规律与事件推理 | LingoQA evaluation | 500 题 / 100 个场景 | Lingo-Judge 准确率 |
| 通用能力 | MMMU validation | 900 题 / 30 个学科 | 总体、六个领域、30 个学科和各题型准确率 |
| 通用能力 | MME | 2,374 题 / 14 项任务 | 各任务 acc、acc+，感知和认知两项得分 |

所有指标保留原单位和分母，不合并成一个“物理能力总分”。详细协议、固定版本与数据目录见 [docs/protocols.md](docs/protocols.md)，完整结构说明见 [docs/project-guide.html](docs/project-guide.html)。

## 结果文件

默认输出到 `outputs/<model_name>.json`（可用 `--output` 指定路径）：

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
    "quantiphy": { "protocol": "...", "n": 158, "metrics": [...], "official": {...} },
    "intphys2": { "protocol": "...", "n": 1012, "metrics": [...], "selected_trials": {...} }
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

若旧结果缺少训练信息，可用相同的 checkpoint、基准和输出路径重跑原评测命令。已完成的基准不会重复推理。

## 导入评测看板

[PhysSpec · VLM 评测看板](https://physspec-vlm-eval.hanzhonghui0816.chatgpt.site) 由 GPT Sites 独立维护。直接导入全量评测的 JSON 即可同时导入成绩和训练参数。也可以运行 [scripts/print_result.py](scripts/print_result.py)，将输出的整行 JSON 粘贴到看板中。

```bash
python3 scripts/print_result.py outputs/mjcf-full-190.json
```

## 扩展与验证

[接口约定](docs/adapter-contract.md) 描述模型适配器与 benchmark 接口。接入新模型只需实现 `Model(config)`、`generate(messages, generation) -> str`、`close()`，在模型 YAML 中用 `adapter: package.module:Model` 指定即可；新增 benchmark 在 `benchmarks/<name>.py` 实现 `prepare/predict/score` 并加入套件配置。

```bash
.venv/bin/python -m unittest discover -s tests -v
```

测试覆盖官方评分器对照、已发布输出回归、多图插入顺序、视频采样、缺失数据报错、按 bench 增量保存与跳过，以及 GPU 评分器延后执行。
