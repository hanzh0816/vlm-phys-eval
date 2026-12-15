# VLM physical understanding evaluation

独立的科研评测项目：指定一个模型配置（ckpt 与对应适配器），单流程依次评测六个物理理解 benchmark 和两个通用能力 benchmark，按各 benchmark 约定计算官方指标，写入单个结果 JSON 文件。

评测数据、提示词、抽帧和评分属于 benchmark；权重加载、chat template、张量处理和生成属于 model adapter。第一版提供 Qwen3-VL 的 base、PEFT LoRA 和 merged checkpoint 加载，新增其他 VLM 只需按约定实现一个模型适配器。

## 使用

使用 Python 3.11 或更高版本创建虚拟环境。默认安装包含模型推理、数据准备、评分和测试所需的依赖。

```bash
cd ~/code/vlm-phys-eval
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e .
```

评测默认所有选中的 benchmark 数据已经准备好（存在 `data/<bench>/samples.jsonl`），缺失时在加载模型前直接报错。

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
  --adapter /path/to/checkpoint --name finetuned \
  --output outputs/finetuned-full.json
```

先修改 `configs/models/*.yaml` 中的权重路径。`base.yaml` 加载基础权重，`finetuned.yaml` 加载基础权重和指定的 LoRA，`merged.example.yaml` 加载已合并的权重。用 `CUDA_VISIBLE_DEVICES` 选择评测用的 GPU，`--adapter` 和 `--name` 可以覆盖 LoRA 路径和结果中的模型名。

QuantiPhy 采用 16 帧等距采样，读取 `data/quantiphy-uniform16/samples.jsonl`。

使用 `--bench quantiphy --bench mme` 可以只跑 QuantiPhy 和 MME，每项仍覆盖完整评测集。`--limit` 只用于调试，结果单独保存，不导入看板。若更改了 `--limit` 或切换到全量评测，请另选 `--output` 文件。

每完成一项，程序就把指标写入结果文件。中断后用相同的模型和输出路径重跑，程序会跳过已完成的项目。评测不同的 checkpoint 时，请分别指定输出文件。LingoQA 在 VLM 释放显存后调用 Lingo-Judge 评分。

## 覆盖范围

| Benchmark | 正式数据 | 主要输出 |
|---|---:|---|
| QuantiPhy-val | 158 QA / 24 videos | 四类 S2/D2/S3/D3 MRA、宏平均、背景/对象分组、invalid |
| IntPhys 2 Main | 1,012 videos / 253 scenes | 六次试验的 accuracy/invalid、逐指标最优 trial、物理属性/难度/相机分组 |
| ERQA | 400 QA | overall、question type、单图/多图 accuracy |
| PAI-Bench-U | 1,214 QA | overall、category、subcategory accuracy；随机解析回退计数 |
| MindCube full | 21,154 QA | overall、Among/Around/Rotation accuracy；未解析计数 |
| MMMU validation | 900 QA / 30 subjects | overall、六学科领域、30 subject、题型 accuracy |
| MME | 2,374 QA / 14 tasks | task acc/acc+、Perception/Cognition score |
| LingoQA evaluation | 500 QA / 100 scenarios | 官方 Lingo-Judge accuracy |

所有指标保留原单位和分母，不合并成一个“物理能力总分”。详细协议、固定版本与数据目录见 [docs/protocols.md](docs/protocols.md)，完整结构说明见 [docs/project-guide.html](docs/project-guide.html)。

## 结果文件

默认输出到 `outputs/<model_name>.json`（可用 `--output` 指定路径）：

```json
{
  "model": "qwen3-vl-4b-base",
  "model_config": { "...": "..." },
  "limit": null,
  "benchmarks": {
    "quantiphy": { "protocol": "...", "n": 158, "metrics": [...], "official": {...} },
    "intphys2": { "protocol": "...", "n": 1012, "metrics": [...], "selected_trials": {...} }
  }
}
```

## 扩展与验证

[接口约定](docs/adapter-contract.md) 描述模型适配器与 benchmark 接口。接入新模型只需实现 `Model(config)`、`generate(messages, generation) -> str`、`close()`，在模型 YAML 中用 `adapter: package.module:Model` 指定即可；新增 benchmark 在 `benchmarks/<name>.py` 实现 `prepare/predict/score` 并加入套件配置。

```bash
# 仅在 Delta 执行。
.venv/bin/python -m unittest discover -s tests -v
```

测试覆盖官方评分器对照、已发布输出回归、多图插入顺序、视频采样、缺失数据报错、按 bench 增量保存与跳过，以及 GPU 评分器延后执行。
