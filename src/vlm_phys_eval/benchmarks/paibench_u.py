"""PAI-Bench-U direct video understanding protocol."""

import random
from pathlib import Path

from ..common import accuracy_metrics, metric, predict_once
from ..data import hf_snapshot, write_jsonl
from ..vendor.paibench_u_parser import parse_multi_choice_response


DATASET = "shi-labs/physical-ai-bench-understanding"
REVISION = "28f4a96d0637b7ddc0eb322227b1d39067012b26"
SCORER_REVISION = "abf4805859a7382588be1b3e22f7546d1bfd71c0"
POST_PROMPT = "\nOnly give the best option.\nBest option: ("


def make_sample(row, index, source_dir):
    options = [f"{key}. {row['index2ans'][key]}" for key in sorted(row["index2ans"])
               if row["index2ans"][key] is not None]
    prompt = row["question"] + "\n" + "\n".join(options) + POST_PROMPT
    return {
        "id": f"paibench_u/{index:04d}",
        "messages": [{"role": "user", "content": [
            {"type": "video", "path": str((Path(source_dir) / row["video_path"]).resolve()),
             "sampling": {"mode": "fps", "fps": 2.0, "min_frames": 4, "max_frames": 768,
                          "frame_factor": 2, "uniform_cap": 32},
             "min_pixels": 200704, "max_pixels": 602112, "total_pixels_budget": 180633600},
            {"type": "text", "text": prompt},
        ]}],
        "target": row["answer"],
        "metadata": {
            "source_index": index, "question": row["question"], "video_path": row["video_path"],
            "category": row["category"], "subcategory": row["subcategory"].split(":")[0],
            "subcategory_original": row["subcategory"],
        },
    }


def prepare(config, destination):
    import pyarrow.parquet as parquet

    destination = Path(destination)
    source = Path(config["source_dir"]) if config.get("source_dir") else hf_snapshot(
        config.get("dataset", DATASET), destination / "source",
        allow_patterns=["data/test-*.parquet", "videos/**", "README.md"],
        revision=config.get("revision", REVISION),
    )
    rows = [row for path in sorted((source / "data").glob("test-*.parquet"))
            for row in parquet.read_table(path).to_pylist()]
    samples = [make_sample(row, index, source) for index, row in enumerate(rows)]
    write_jsonl(destination / "samples.jsonl", samples)
    return {
        "dataset": config.get("dataset", DATASET), "revision": config.get("revision", REVISION),
        "source_dir": str(source.resolve()), "split": "test", "n": len(samples),
        "scorer_repository": "EvolvingLMMs-Lab/lmms-eval", "scorer_revision": SCORER_REVISION,
        "video_sampling": "qwen default 2fps, even 4..768 frames, then uniform cap 32",
        "min_pixels": 200704, "max_pixels": 602112, "total_pixels_budget": 180633600,
    }


predict = predict_once


def score(samples, predictions, config):
    rows = []
    for sample, prediction in zip(samples, predictions):
        state = random.getstate()
        answer = parse_multi_choice_response(prediction)
        used_random = random.getstate() != state
        rows.append({
            "id": sample["id"], "prediction": prediction,
            "parsed_answer": answer, "target": sample["target"],
            "correct": answer == sample["target"],
            "parse_status": "random_fallback" if used_random else "parsed",
            "metadata": sample["metadata"],
        })
    metrics = accuracy_metrics(rows, groups=("category", "subcategory"))
    fallback_count = sum(row["parse_status"] == "random_fallback" for row in rows)
    metrics.append(metric("random_fallback_count", fallback_count, len(rows), unit="count"))
    return {"metrics": metrics, "samples": rows, "score_seed": config.get("score_seed", 0)}
