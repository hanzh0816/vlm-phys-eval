"""PAI-Bench-U direct video understanding protocol."""

from pathlib import Path

from ..choice import score_choices
from ..common import predict_once
from ..data import hf_snapshot, write_jsonl


DATASET = "shi-labs/physical-ai-bench-understanding"
REVISION = "28f4a96d0637b7ddc0eb322227b1d39067012b26"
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
        "video_sampling": "qwen default 2fps, even 4..768 frames, then uniform cap 32",
        "min_pixels": 200704, "max_pixels": 602112, "total_pixels_budget": 180633600,
    }


predict = predict_once


def _choices(sample):
    prompt = sample["messages"][0]["content"][-1]["text"]
    # The option itself can start with a second label, e.g. "C. B: Panning left".
    options = prompt.removeprefix(sample["metadata"]["question"]).removesuffix(POST_PROMPT)
    return dict(line.split(". ", 1) for line in options.strip().splitlines())


def score(samples, predictions, config):
    return score_choices(samples, predictions, _choices, ("category", "subcategory"))
