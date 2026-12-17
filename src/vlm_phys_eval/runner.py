"""Distribute prediction batches across GPUs and score each benchmark in order."""

import atexit
import json
import multiprocessing
import os
import random
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path

from . import registry
from .common import predict_once
from .data import read_jsonl, write_json
from .training import checkpoint_training


def _visible_devices():
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    import torch
    return [str(i) for i in range(torch.cuda.device_count())]


def _init_worker(devices, config):
    global _worker_model
    os.environ["CUDA_VISIBLE_DEVICES"] = devices.get()
    _worker_model = registry.model(config)
    atexit.register(_worker_model.close)


def _predict(bench, batch, model=None):
    if model is None:
        model = _worker_model
    module = registry.benchmark(bench["name"])
    if len(batch) == 1:
        return [module.predict(batch[0], model, bench)]
    if module.predict is predict_once:
        return model.generate_batch([s["messages"] for s in batch], bench["generation"])
    return module.predict_batch(batch, model, bench)


@contextmanager
def _predictor(config):
    devices = _visible_devices()
    if len(devices) <= 1:
        with closing(registry.model(config)) as model:
            yield lambda bench, batches: map(partial(_predict, bench, model=model), batches)
        return

    ctx = multiprocessing.get_context("spawn")
    available = ctx.SimpleQueue()
    for device in devices:
        available.put(device)
    with ProcessPoolExecutor(len(devices), mp_context=ctx, initializer=_init_worker,
                             initargs=(available, config)) as pool:
        yield lambda bench, batches: pool.map(partial(_predict, bench), batches)


def _predictions(predict, bench, samples, batch_size):
    # Group similar image counts to reduce padding. Dispatch larger batches first.
    order = list(range(len(samples)))
    if batch_size > 1:
        order.sort(key=lambda i: sum(block["type"] == "image" for msg in samples[i]["messages"]
                                     for block in msg["content"]), reverse=True)
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    batches = ([samples[i] for i in group] for group in groups)
    predictions = [None] * len(samples)
    done = 0
    for group, answers in zip(groups, predict(bench, batches)):
        for i, answer in zip(group, answers):
            predictions[i] = answer
        done += len(group)
        print(f"{bench['name']} {done}/{len(samples)}", flush=True)
    return predictions


def _adapter_path(config):
    path = config.get("adapter_path")
    return Path(path).expanduser().resolve() if path else None


def _score(module, benchmark, samples, predictions):
    random.seed(benchmark["score_seed"])
    result = module.score(samples, predictions, benchmark)
    result.pop("samples", None)
    return {"protocol": benchmark["protocol"], "n": len(samples), **result}


def evaluate(suite, model_config, output_path=None, limit=None, *, batch_size=1):
    output = Path(output_path or Path(suite["output_root"]) / f"{model_config['name']}.json").resolve()
    adapter = _adapter_path(model_config)
    if output.exists():
        results = json.loads(output.read_text(encoding="utf-8"))
        if results.get("limit") != limit or results.get("experiment", {}).get("split", "full") != "full":
            raise ValueError("Incompatible evaluation split or --limit. Use a different --output file.")
        if _adapter_path(results.get("model_config", {})) != adapter:
            raise ValueError("Different LoRA checkpoint. Use a different --output file.")
    else:
        recorded = {**model_config, "adapter_path": str(adapter)} if adapter else model_config
        results = {"model": model_config["name"], "model_config": recorded, "limit": limit, "benchmarks": {}}

    pending = [bench for bench in suite["benchmarks"] if bench["name"] not in results["benchmarks"]]
    training = checkpoint_training(adapter)
    if training:
        experiment = results.setdefault("experiment", {})
        previous = experiment.get("training", {})
        experiment["training"] = previous | training
        if not pending and experiment["training"] != previous:
            write_json(output, results)
    if not pending:
        return output

    for bench in pending:
        samples_path = Path(bench["data_dir"]) / "samples.jsonl"
        if not samples_path.is_file():
            raise FileNotFoundError(f"Prepared benchmark data not found: {samples_path}")

    deferred = []
    with _predictor(model_config) as predict:
        for bench in pending:
            name = bench["name"]
            module = registry.benchmark(name)
            samples = read_jsonl(Path(bench["data_dir"]) / "samples.jsonl")
            if limit is not None:
                samples = samples[:limit]
            predictions = _predictions(predict, bench, samples, batch_size)
            if getattr(module, "GPU_SCORER", False):
                deferred.append((module, bench, samples, predictions))
            else:
                results["benchmarks"][name] = _score(module, bench, samples, predictions)
                write_json(output, results)
                print(f"Scored {name}: {len(samples)} samples", flush=True)

    for module, bench, samples, predictions in deferred:
        name = bench["name"]
        results["benchmarks"][name] = _score(module, bench, samples, predictions)
        write_json(output, results)
        print(f"Scored {name}: {len(samples)} samples", flush=True)
    return output
