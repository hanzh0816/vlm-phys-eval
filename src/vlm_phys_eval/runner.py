"""Distribute inference across GPUs and score each benchmark in order."""

import atexit
import json
import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from functools import partial
from itertools import islice
from pathlib import Path

from . import registry
from .common import predict_once
from .data import read_jsonl, write_json
from .training import checkpoint_training

DEFAULT_VLLM_MAX_SEQS = 4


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


def _continuous_predictions(model, workers, bench, samples):
    # Each thread follows one sample's protocol, including any dependent retries.
    predict = registry.benchmark(bench["name"]).predict
    queue = iter(enumerate(samples))
    predictions = [None] * len(samples)
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        pending = {}
        while done < len(samples):
            for i, sample in islice(queue, workers - len(pending)):
                pending[pool.submit(predict, sample, model, bench)] = i
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                predictions[pending.pop(future)] = future.result()
            done += len(completed)
            print(f"{bench['name']} {done}/{len(samples)}", flush=True)
    return predictions


@contextmanager
def _predictor(config, batch_size):
    devices = _visible_devices()
    if config.get("adapter") == "qwen3_vl_vllm":
        replicas = len(devices)
        concurrency = batch_size or DEFAULT_VLLM_MAX_SEQS
        options = {**config, "data_parallel_size": replicas, "max_num_seqs": concurrency}
        with closing(registry.model(options)) as model:
            # Two additional slots per GPU let media loading overlap decoding.
            yield partial(_continuous_predictions, model, replicas * (concurrency + 2))
        return

    batch_size = batch_size or 1
    if len(devices) <= 1:
        with closing(registry.model(config)) as model:
            yield partial(_predictions, map, model, batch_size)
        return

    ctx = multiprocessing.get_context("spawn")
    available = ctx.SimpleQueue()
    for device in devices:
        available.put(device)
    with ProcessPoolExecutor(len(devices), mp_context=ctx, initializer=_init_worker,
                             initargs=(available, config)) as pool:
        yield partial(_predictions, pool.map, None, batch_size)


def _predictions(map_batches, model, batch_size, bench, samples):
    # Group similar image counts to reduce padding. Dispatch larger batches first.
    order = list(range(len(samples)))
    if batch_size > 1:
        order.sort(key=lambda i: sum(block["type"] == "image" for msg in samples[i]["messages"]
                                     for block in msg["content"]), reverse=True)
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    batches = ([samples[i] for i in group] for group in groups)
    predictions = [None] * len(samples)
    done = 0
    for group, answers in zip(groups, map_batches(partial(_predict, bench, model=model), batches)):
        for i, answer in zip(group, answers):
            predictions[i] = answer
        done += len(group)
        print(f"{bench['name']} {done}/{len(samples)}", flush=True)
    return predictions


def _adapter_path(config):
    path = config.get("adapter_path")
    return Path(path).expanduser().resolve() if path else None


def _score(module, benchmark, samples, predictions):
    result = module.score(samples, predictions, benchmark)
    result.pop("samples", None)
    return {"protocol": benchmark["protocol"], "n": len(samples), **result}


def evaluate(suite, model_config, output_path=None, limit=None, *, batch_size=None):
    output = Path(output_path or Path(suite["output_root"]) / f"{model_config['name']}.json").resolve()
    adapter = _adapter_path(model_config)
    if output.exists():
        results = json.loads(output.read_text(encoding="utf-8"))
        if results.get("limit") != limit or results.get("experiment", {}).get("split", "full") != "full":
            raise ValueError("Incompatible evaluation split or --limit. Use a different --output file.")
        protocols = suite.get("protocols") or {b["name"]: b["protocol"] for b in suite["benchmarks"]}
        for name, previous in results["benchmarks"].items():
            if name in protocols and previous.get("protocol") != protocols[name]:
                raise ValueError(f"Different {name} scoring protocol. Use a different --output file.")
        previous_model = results.get("model_config", {})
        if previous_model.get("model_path") != model_config.get("model_path"):
            raise ValueError("Different model weights. Use a different --output file.")
        if _adapter_path(previous_model) != adapter:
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
    with _predictor(model_config, batch_size) as predict:
        for bench in pending:
            name = bench["name"]
            module = registry.benchmark(name)
            samples = read_jsonl(Path(bench["data_dir"]) / "samples.jsonl")
            if limit is not None:
                samples = samples[:limit]
            predictions = predict(bench, samples)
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
