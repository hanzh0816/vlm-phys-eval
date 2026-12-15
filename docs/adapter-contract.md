# 接口约定

## Benchmark 模块（`src/vlm_phys_eval/benchmarks/<name>.py`）

- `prepare(config, destination)`：将原始数据整理为 `destination/samples.jsonl` 并返回含 `n` 的 provenance 字典（评测流程默认数据已就绪，不自动调用）。
- `predict(sample, model, config)`：单请求项直接赋值 `predict = predict_once`；多轮协议（如 IntPhys 2、QuantiPhy）自行循环调用 `model.generate(messages, generation)`。
- `score(samples, predictions, config)`：接收对齐的 `(samples, predictions)`，返回 `{"metrics": [...], "samples": [...], ...}`；`runner` 移除 `"samples"` 后将剩余字段写入结果 JSON。
- 需要 GPU 评分的模块（如 `lingoqa.py`）声明 `GPU_SCORER = True`，由 `runner` 在 `model.close()` 之后执行评分。

## Model Adapter（`src/vlm_phys_eval/models/<name>.py`）

实现 `Model(config)`、`generate(messages, generation) -> str`、`close()`：

- `messages` 为有序角色与内容块列表，块类型为 `{"type": "text", "text": ...}`、`{"type": "image", "path": ...}` 或 `{"type": "video", "path": ..., "sampling": {...}}`。
- 视频块调用 `vlm_phys_eval.media.read_video(block)` 按协议抽帧，不在模型侧二次抽帧。
- `target` 与 `metadata` 不进入 `generate()`。
- 在模型 YAML 中用 `adapter: package.module:Model` 指定类路径。

## 核心数据结构

- **样本（`samples.jsonl`）**：`{"id": str, "messages": list, "target": ..., "metadata": dict}`，媒体路径均为绝对路径。
- **指标（`metric`）**：`{"name": str, "group": str, "value": number|null, "unit": "percent"|"points"|"count", "n": int}`。
- **随机种子**：`runner` 先导入 benchmark 模块，再在 `_score()` 中执行 `random.seed(score_seed)`（默认 0）。
