# 接口约定

## Benchmark 模块（`src/vlm_phys_eval/benchmarks/<name>.py`）

- `prepare(config, destination)`：将原始数据整理为 `destination/samples.jsonl` 并返回含 `n` 的 provenance 字典（评测流程默认数据已就绪，不自动调用）。
- 单请求基准使用 `predict = predict_once`。处理一条样本时调用 `model.generate`，处理多条时将每条样本的 `messages` 按顺序交给 `model.generate_batch`。
- 多轮基准实现 `predict(sample, model, config)` 和 `predict_batch(samples, model, config)`。后者为每条样本返回一项预测。IntPhys 2 为每段视频保留三种提示下各两次生成的结果。QuantiPhy 每轮只重试尚未解析出数值的样本，每条样本至多生成五次。
- `score(samples, predictions, config)`：接收对齐的 `(samples, predictions)`，返回 `{"metrics": [...], "samples": [...], ...}`；`runner` 移除 `"samples"` 后将剩余字段写入结果 JSON。
- 主进程按原题序汇总预测，对每个基准调用一次 `score`。需要 GPU 评分的模块（如 `lingoqa.py`）声明 `GPU_SCORER = True`，等所有推理进程释放模型后再评分。

## Model Adapter（`src/vlm_phys_eval/models/<name>.py`）

模型在各基准间复用。Transformers 单卡时在当前进程中加载模型。多卡时程序通过 `spawn` 启动子进程，每个子进程在加载模型前设置自己的 `CUDA_VISIBLE_DEVICES`，进程内的 GPU 编号为 0。

`qwen3_vl_vllm` 在一个异步引擎中使用 vLLM 原生数据并行。`runner` 根据可见 GPU 数设置 `data_parallel_size`，根据 `--batch-size` 设置每张卡的 `max_num_seqs`。各 CPU 线程调用基准的单题 `predict`，通过 `generate` 独立提交请求。引擎执行连续批处理，主进程按样本原始下标保存返回值。

两个 Qwen3-VL 适配器共用 `prepare_chat`、`prepare_image` 和 `prepare_video`。vLLM 收到预先缩放的 RGB 帧、原始帧索引和帧率，关闭二次抽帧和缩放。它通过包含路径和采样参数的媒体标识复用多模态处理结果，并启用前缀缓存。当前八项基准均使用贪心解码，vLLM 使用 `temperature=0`，将 `max_new_tokens` 原样传给 `max_tokens`。

- `Model(config)` 加载当前进程的模型，`close()` 释放模型与相关资源。
- `generate(messages, generation) -> str` 处理一条对话。使用固定批次时还需实现 `generate_batch(conversations, generation) -> list[str]`，其中 `conversations` 是多条 `messages` 组成的列表，回答顺序与输入一致。最后一批可能只有一条样本。

- `messages` 为有序角色与内容块列表，块类型为 `{"type": "text", "text": ...}`、`{"type": "image", "path": ...}` 或 `{"type": "video", "path": ..., "sampling": {...}}`。
- 视频块调用 `vlm_phys_eval.media.read_video(block)` 按协议抽帧，不在模型侧二次抽帧。
- 模型的生成接口只接收对话与生成参数，评分用的 `target` 和 `metadata` 留在基准模块中。
- 在模型 YAML 中用 `adapter: package.module:Model` 指定类路径。

## 核心数据结构

- **样本（`samples.jsonl`）**：`{"id": str, "messages": list, "target": ..., "metadata": dict}`，媒体路径均为绝对路径。
- **指标（`metric`）**：`{"name": str, "group": str, "value": number|null, "unit": "percent"|"points"|"count", "n": int}`。
- **随机种子**：`runner` 先导入 benchmark 模块，再在 `_score()` 中执行 `random.seed(score_seed)`（默认 0）。
