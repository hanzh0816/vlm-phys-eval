"""Single-flow sequential benchmark evaluation."""

import json
import random
from pathlib import Path

from . import registry
from .data import read_jsonl, write_json


def _score(module, benchmark, samples, predictions):
    random.seed(benchmark["score_seed"])
    result = module.score(samples, predictions, benchmark)
    result.pop("samples", None)
    return {"protocol": benchmark["protocol"], "n": len(samples), **result}


def evaluate(suite, model_config, output_path=None, limit=None):
    output = Path(output_path or Path(suite["output_root"]) / f"{model_config['name']}.json").resolve()
    if output.exists():
        results = json.loads(output.read_text(encoding="utf-8"))
        if results.get("limit") != limit or results.get("experiment", {}).get("split", "full") != "full":
            raise ValueError("Incompatible evaluation split or --limit. Use a different --output file.")
    else:
        results = {"model": model_config["name"], "model_config": model_config, "limit": limit, "benchmarks": {}}

    pending = [bench for bench in suite["benchmarks"] if bench["name"] not in results["benchmarks"]]
    if not pending:
        return output

    for bench in pending:
        samples_path = Path(bench["data_dir"]) / "samples.jsonl"
        if not samples_path.is_file():
            raise FileNotFoundError(f"Prepared benchmark data not found: {samples_path}")

    model = registry.model(model_config)
    deferred = []
    try:
        for bench in pending:
            name = bench["name"]
            module = registry.benchmark(name)
            samples = read_jsonl(Path(bench["data_dir"]) / "samples.jsonl")
            if limit is not None:
                samples = samples[:limit]
            predictions = []
            for index, sample in enumerate(samples):
                predictions.append(module.predict(sample, model, bench))
                print(f"{name} {index + 1}/{len(samples)} {sample['id']}", flush=True)
            if getattr(module, "GPU_SCORER", False):
                deferred.append((module, bench, samples, predictions))
            else:
                results["benchmarks"][name] = _score(module, bench, samples, predictions)
                write_json(output, results)
                print(f"Scored {name}: {len(samples)} samples", flush=True)
    finally:
        model.close()

    for module, bench, samples, predictions in deferred:
        name = bench["name"]
        results["benchmarks"][name] = _score(module, bench, samples, predictions)
        write_json(output, results)
        print(f"Scored {name}: {len(samples)} samples", flush=True)
    return output
