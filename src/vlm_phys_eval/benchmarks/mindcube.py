"""Official MindCube full/tiny release with the Raw-QA prompt."""

from collections import Counter
from pathlib import Path

from ..common import accuracy_metrics, metric, predict_once
from ..data import extract, hf_snapshot, read_jsonl, write_jsonl
from ..vendor.mindcube_answer import extract_answer


DATASET = "MLL-Lab/MindCube"
REVISION = "9c941b46a6bd65b6914669ef7a579948fc9c8467"
CODE_REVISION = "b8b7062adf6d3e49d588a7d014a0a787553d09ec"
ANNOTATIONS = {"full": "MindCube.jsonl", "tiny": "MindCube_tinybench.jsonl"}

# Official src/prompt_generation/templates.py, RawQATemplate (MIT).
RAW_QA_BACKGROUND_INSTRUCTION = """[Task]
Your task is to analyze the spatial arrangement of objects in the scene by examining the provided images, which show the scene from different viewpoints.
[Answer Instruction]
You only need to provide *ONE* correct answer selecting from the options listed below. For example, if you think the correct answer is 'A. Above' from 'A. Above B. Under C. Front D. Behind', your response should **only** be '<answer>A. Above</answer>'.
"""


def make_sample(row, source_dir):
    # The official raw release has no <image> placeholders. Keep its image list
    # order; no scaffold generation or ground-truth cognitive map is needed.
    content = [{"type": "image", "path": str((Path(source_dir) / path).resolve())}
               for path in row["images"]]
    content.append({"type": "text", "text": RAW_QA_BACKGROUND_INSTRUCTION + "\n[Question]\n" + row["question"]})
    question_type = row["id"].split("_", 1)[0]
    if question_type == "aroundnew":
        question_type = "around"
    return {
        "id": row["id"], "messages": [{"role": "user", "content": content}],
        "target": row["gt_answer"],
        "metadata": {
            "question_type": question_type, "settings": row["category"],
            "frame_type": row["type"], "num_images": len(row["images"]),
        },
    }


def prepare(config, destination):
    destination = Path(destination)
    if config.get("source_dir"):
        source = Path(config["source_dir"])
    else:
        snapshot = hf_snapshot(
            config.get("dataset", DATASET), destination / "source",
            allow_patterns=["data.zip", "README.md"], revision=config.get("revision", REVISION),
        )
        source = destination / "source" / "data"
        if not (source / "raw" / "MindCube.jsonl").exists():
            extract(snapshot / "data.zip", destination / "source")
    subset = config.get("subset", "full")
    annotation = source / "raw" / ANNOTATIONS[subset]
    samples = [make_sample(row, source) for row in read_jsonl(annotation)]
    write_jsonl(destination / "samples.jsonl", samples)
    return {
        "dataset": config.get("dataset", DATASET), "revision": config.get("revision", REVISION),
        "source_dir": str(source.resolve()), "annotation": str(annotation.resolve()),
        "subset": subset, "n": len(samples),
        "question_types": dict(Counter(sample["metadata"]["question_type"] for sample in samples)),
        "prompt": "official raw_qa", "code_revision": CODE_REVISION,
    }


predict = predict_once


def score(samples, predictions, config):
    rows = []
    for sample, prediction in zip(samples, predictions):
        answer = extract_answer(prediction.strip())
        rows.append({
            "id": sample["id"], "prediction": prediction,
            "parsed_answer": answer, "target": sample["target"],
            "correct": answer == sample["target"],
            "metadata": sample["metadata"],
        })
    metrics = accuracy_metrics(rows, groups=("question_type",))
    metrics.append(metric("unparsed_count", sum(row["parsed_answer"] is None for row in rows),
                          len(rows), unit="count"))
    return {"metrics": metrics, "samples": rows}
