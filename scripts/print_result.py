#!/usr/bin/env python3
"""Print one aggregate vlm-phys-eval result as a single JSON line, offline."""

import argparse
from datetime import date
import json
from pathlib import Path
import re


FULL_SIZES = {"erqa": 400, "intphys2": 1012, "lingoqa": 500, "mindcube": 21154,
    "mme": 2374, "mmmu": 900, "paibench_u": 1214, "quantiphy": 158}


def label(value, field, limit=512):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"expected nonempty {field} (max {limit} characters)")
    return value.strip()


def model_name(value):
    model = label(value, "model")
    if model.startswith(("/", "~", "\\")) or re.match(r"^[A-Za-z]:[/\\]", model):
        raise ValueError("expected a model name, not a local path")
    return model


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer")
    return value


def metric(row):
    if not isinstance(row, dict) or row.get("unit") not in ("percent", "points", "count"):
        raise ValueError("invalid metric or unit")
    if row["value"] is not None and type(row["value"]) not in (int, float):
        raise ValueError("metric value must be numeric or null")
    return dict(name=label(row["name"], "metric"), group=label(row["group"], "group"),
                value=row["value"], unit=row["unit"], n=None if row["n"] is None else count(row["n"]))


def aggregate(bench):
    if not isinstance(bench, dict) or not isinstance(bench.get("metrics"), list) or not bench["metrics"]:
        raise ValueError("expected nonempty metrics in a runner results.json")
    result = dict(protocol=label(bench["protocol"], "protocol"), n=count(bench["n"]),
                  metrics=[metric(row) for row in bench["metrics"]])
    if "score_seed" in bench:
        result["score_seed"] = count(bench["score_seed"])
    if "aggregation" in bench:
        result["aggregation"] = label(bench["aggregation"], "aggregation")
    for key in ("official", "selected_trials"):
        if key not in bench:
            continue
        block = bench[key]
        if not isinstance(block, dict):
            raise ValueError(f"invalid {key}")
        for entry in block.values():
            fields = entry if isinstance(entry, dict) else {"value": entry}
            for field, value in fields.items():
                if key == "selected_trials" and field == "trial" and re.fullmatch(r"p\d+/r\d+", str(value)):
                    continue
                if value is not None and type(value) not in (int, float):
                    raise ValueError(f"unexpected non-numeric field in {key}")
        result[key] = block
    return result


def export(args):
    source = args.results.read_bytes()
    raw = json.loads(source)
    if not isinstance(raw, dict) or not isinstance(raw.get("benchmarks"), dict) or not raw["benchmarks"]:
        raise ValueError("expected runner results.json with completed benchmarks")
    model = model_name(raw["model"])
    experiment = raw.get("experiment", {})
    benches = {label(k, "benchmark"): aggregate(v) for k, v in raw["benchmarks"].items()}
    if raw.get("limit") is not None or experiment.get("split", "full") != "full":
        raise ValueError("only full benchmark results are accepted")
    for key, bench in benches.items():
        if key not in FULL_SIZES or bench["n"] != FULL_SIZES[key]:
            raise ValueError(f"unknown benchmark or incomplete coverage for {key}")
    info = dict(name=label(args.name if args.name is not None else model, "name", 120), split="full")
    base_model = args.base_model if args.base_model is not None else experiment.get("base_model")
    if base_model is not None:
        info["base_model"] = model_name(base_model)
    if args.id is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", args.id):
            raise ValueError("invalid experiment id")
        info["id"] = args.id
    if args.date is not None:
        info["date"] = date.fromisoformat(args.date).isoformat()
    if args.notes is not None:
        info["notes"] = label(args.notes, "notes", 4000)
    if args.run_json:
        if args.run_json.resolve().parent != args.results.resolve().parent:
            raise ValueError("select the run.json next to results.json")
        run = json.loads(args.run_json.read_bytes())
        suite = Path(run.get("suite", {}).get("suite_path", "")).stem
        if suite and suite != "full":
            raise ValueError("expected the full suite in run.json")
        if not isinstance(run, dict) or run.get("model_config") != raw.get("model_config"):
            raise ValueError("run.json and results.json have different model configurations")
    values = json.loads(args.training_json.read_text()) if args.training_json else {}
    values.update(experiment.get("training", {}))
    if values or args.training_json:
        fields = ("samples", "steps", "effective_batch_size", "seed", "learning_rate",
                  "gpus", "batch_per_device", "gradient_accumulation")
        info["training"] = {k: values[k] for k in fields if k in values}
        if not info["training"]:
            raise ValueError("missing training parameters")
    result = dict(model=model, limit=None,
                  benchmarks=benches, experiment=info)
    if "score_seed" in raw:
        result["score_seed"] = count(raw["score_seed"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="runner results.json")
    parser.add_argument("--name", help="display name (defaults to model)")
    parser.add_argument("--base-model", help="base model identifier (defaults to experiment.base_model)")
    parser.add_argument("--id", help="stable experiment identifier")
    parser.add_argument("--date", help="YYYY-MM-DD")
    parser.add_argument("--notes")
    parser.add_argument("--run-json", type=Path, help="check the suite and model against run.json")
    parser.add_argument("--training-json", type=Path, help="supply missing training fields for older results")
    try:
        print(json.dumps(export(parser.parse_args()), allow_nan=False, separators=(",", ":")))
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        parser.error(f"cannot export evaluation result: {exc}")
