"""LingoQA evaluation split and local Lingo-Judge scoring.

Scoring protocol: wayveai/LingoQA@39d86b14b681cbb766aaa32cbb2d4a8f5a0ed636.
The model answers the original question greedily with up to 512 new tokens.
"""

import math
from collections import defaultdict
from pathlib import Path

from ..common import metric, predict_once, strip_thinking
from ..data import extract, hf_snapshot, write_jsonl


SOURCE_COMMIT = "39d86b14b681cbb766aaa32cbb2d4a8f5a0ed636"
ANNOTATIONS_ID = "1I8u6uYysQUstoVYZapyRQkXmOwr-AG3d"
IMAGES_ID = "1U5tBTZjw0rH9ID1JuuWsOmIp2HNvQvQo"
JUDGE_REVISION = "a1a6e2194fd1aedaba02bde82316a6b73753d1d5"
GPU_SCORER = True


def samples_from_rows(rows, image_root):
    """Two reference rows become one question and one ordered five-frame input."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["question_id"], row["segment_id"], row["question"])].append(row)
    samples = []
    for (question_id, segment_id, question), references in sorted(grouped.items()):
        content = [{"type": "image", "path": str((Path(image_root) / path).resolve())}
                   for path in references[0]["images"]]
        content.append({"type": "text", "text": question})
        samples.append({
            "id": f"{question_id}/{segment_id}",
            "messages": [{"role": "user", "content": content}],
            "target": [row["answer"] for row in references],
            "metadata": {"question_id": question_id, "segment_id": segment_id, "question": question},
        })
    return samples


def prepare(config, destination):
    import pyarrow.parquet as parquet

    destination = Path(destination).resolve()
    if config.get("source_dir"):
        source = Path(config["source_dir"]).resolve()
    else:
        import gdown

        source = destination / "raw"
        source.mkdir(parents=True, exist_ok=True)
        annotations = source / "val.parquet"
        if not annotations.exists():
            gdown.download(id=ANNOTATIONS_ID, output=str(annotations), quiet=False)
    annotation_rows = parquet.read_table(source / "val.parquet").to_pylist()
    if not config.get("source_dir"):
        archive = source / "images.zip"
        if not archive.exists():
            gdown.download(id=IMAGES_ID, output=str(archive), quiet=False)
        if not (source / "images/val").exists():
            extract(source / "images.zip", source)
    samples = samples_from_rows(annotation_rows, source)
    write_jsonl(destination / "samples.jsonl", samples)
    judge_config = config.get("judge", {})
    judge_path = (Path(judge_config["path"]).resolve() if judge_config.get("path") else
                  hf_snapshot(judge_config.get("model", "wayveai/Lingo-Judge"), destination / "judge",
                              revision=judge_config.get("revision", JUDGE_REVISION), repo_type="model"))
    return {"source_dir": str(source), "source_commit": SOURCE_COMMIT, "annotations_drive_id": ANNOTATIONS_ID,
            "images_drive_id": IMAGES_ID, "n": len(samples),
            "judge_path": str(judge_path),
            "judge_model": judge_config.get("model", "wayveai/Lingo-Judge"),
            "judge_revision": judge_config.get("revision", JUDGE_REVISION)}


predict = predict_once


def judge_inputs(question, references, prediction, cls_token):
    """Give the judge the visible answer without hidden reasoning tokens."""
    prediction = strip_thinking(prediction).lower().strip()
    return [f"{cls_token}\nQuestion: {question}\nAnswer: {str(reference).lower().strip()}\nStudent: {prediction}"
            for reference in references]


def judge_logits(samples, predictions, config):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    judge_config = config.get("judge", {})
    path = judge_config.get("path") or str(Path(config["data_dir"]) / "judge")
    device = judge_config.get("device", "cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval().to(device)
    batch_size = 32
    logits = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            texts = []
            for i, sample in enumerate(samples[start:start + batch_size], start):
                texts.extend(judge_inputs(sample["metadata"]["question"], sample["target"],
                                          predictions[i], tokenizer.cls_token))
            encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
            output = model(**{key: value.to(device) for key, value in encoded.items()})
            # Each question has two consecutive references in the flattened batch.
            logits.extend(output.logits.reshape(-1, 2).cpu().tolist())
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return logits


def score_from_logits(samples, predictions, logits):
    rows = []
    for sample, prediction, reference_logits in zip(samples, predictions, logits):
        best = max(reference_logits)
        probability = (1 / (1 + math.exp(-best)) if best >= 0
                       else math.exp(best) / (1 + math.exp(best)))
        rows.append({"id": sample["id"], "prediction": prediction, "target": sample["target"],
                     "reference_logits": reference_logits, "score": best, "probability": probability,
                     "correct": bool(strip_thinking(prediction).strip()) and best > 0,
                     "metadata": sample["metadata"]})
    return {"metrics": [metric("lingo_judge_accuracy", 100 * sum(row["correct"] for row in rows) / len(rows), len(rows))],
            "samples": rows}


def score(samples, predictions, config):
    return score_from_logits(samples, predictions, judge_logits(samples, predictions, config))
