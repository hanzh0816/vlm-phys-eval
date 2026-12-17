"""QuantiPhy validation: Original zero-shot, uniform frame sampling, official MRA."""

import csv
import math
from collections import defaultdict
from pathlib import Path

from ..common import generate_batch, metric
from ..data import hf_snapshot, write_jsonl
from ..vendor.quantiphy_parser import build_context_prefix, parse_number

SOURCE_COMMIT = "aa8daa7a5736ce3514ed985189ad27ef4a2e6e68"
DATA_REVISION = "2d56ff31c22c12bf377b2c2092ff229d291fd830"
CATEGORIES = ("S2", "D2", "S3", "D3")
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
SYSTEM_PROMPT = (
    "You are an expert video analyst specializing in physics measurements.\n"
    "Analyze the video frames carefully and provide ONLY the numerical answer with units. No explanation or reasoning needed.\n"
    "Format your response as: [value] [unit]\n"
    "Example: 2.5 cm\n"
    "Be as accurate as possible with measurements and calculations. Please give me an estimated answer even if you are not sure."
)


def build_messages(row, frame_paths):
    depth = row.get("depth_info") if row["video_type"][1] == "3" else None
    context = build_context_prefix(row["ground_truth_prior"], depth)
    prompt = context + row["question"] + "\n\nPlease answer the question with numbers and units ONLY. No explanation needed."
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            *[{"type": "image", "path": str(path)} for path in frame_paths],
            {"type": "text", "text": prompt},
        ]},
    ]


def extract_uniform_frames(video_path, destination, num_frames):
    import cv2
    import numpy as np

    destination.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    paths = []
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            raise ValueError(f"No frames in {video_path}")
        indices = np.linspace(0, total - 1, min(num_frames, total)).round().astype(int)
        for index in indices.tolist():
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            path = destination / f"{index:06d}.jpg"
            if not ok or not cv2.imwrite(str(path), frame):
                raise OSError(f"Could not extract frame {index} from {video_path} to {path}")
            paths.append(path)
    finally:
        capture.release()
    return paths


def prepare(config, destination):
    destination = Path(destination).resolve()
    revision = config.get("revision", DATA_REVISION)
    num_frames = config["num_frames"]
    source = Path(config["source_dir"]).resolve() if config.get("source_dir") else hf_snapshot(
        "PaulineLi/QuantiPhy-validation", destination / "source",
        allow_patterns=["validation_dataset.csv", "validation_videos/*"], revision=revision,
    )
    with (source / "validation_dataset.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    # The published release contains `validation_videos/ captured_0041x.mp4`.
    videos = {path.stem.strip(): path for path in (source / "validation_videos").glob("*.mp4")}
    frames = {}
    samples = []
    for row in rows:
        video_id = row["video_id"]
        if video_id not in frames:
            frames[video_id] = extract_uniform_frames(
                videos[video_id], destination / "frames" / video_id, num_frames,
            )
        paths = frames[video_id]
        sample_id = str(row[next(iter(row))])
        samples.append({
            "id": sample_id, "messages": build_messages(row, paths),
            "target": float(row["ground_truth_posterior"]),
            "metadata": {"video_id": video_id, "video_source": row["video_source"],
                         "video_type": row["video_type"], "inference_type": row["inference_type"],
                         "frame_count": len(paths)},
        })
    write_jsonl(destination / "samples.jsonl", samples)
    return {"repo": "PaulineLi/QuantiPhy-validation", "revision": revision,
            "source_commit": SOURCE_COMMIT, "n": len(samples), "videos": len(frames),
            "protocol": f"Original zero-shot; up to {num_frames} uniform frames as ordered images; five total numeric attempts"}


def predict(sample, model, config):
    return predict_batch([sample], model, config)[0]


def predict_batch(samples, model, config):
    values = [None] * len(samples)
    pending = list(range(len(samples)))
    for _ in range(5):
        answers = generate_batch(model, [samples[i]["messages"] for i in pending], config)
        for i, answer in zip(pending, answers):
            value = parse_number(answer)
            if not math.isnan(value):
                values[i] = value
        pending = [i for i in pending if values[i] is None]
        if not pending:
            break
    return values


def _mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def _macro(rows):
    categories = {category: [row["mra"] for row in rows if row["category"] == category]
                  for category in CATEGORIES}
    means = [_mean(values) for values in categories.values()]
    return sum(means) / 4 if all(value is not None for value in means) else None


def score(samples, predictions, config):
    rows = []
    for sample, raw in zip(samples, predictions):
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        target = float(sample["target"])
        metadata = sample["metadata"]
        video_type = metadata["video_type"]
        if metadata.get("video_source") in ("segmentation", "segmentaion"):
            video_type = video_type[:-1] + "X"
        mra = sum(abs(abs(value) - target) / target < 1 - theta for theta in THRESHOLDS) / 10 if target != 0 and not math.isnan(target) else None
        rows.append({"id": sample["id"],
                     "parsed_value": None if math.isnan(value) else abs(value), "target": target,
                     "mra": mra, "invalid": math.isnan(value) or value == 0,
                     "category": metadata["inference_type"][0] + video_type[1],
                     "bg": video_type[-1], "obj": {"S": "single", "M": "multiple"}.get(video_type[2]),
                     "metadata": metadata})
    official = {"invalid_percentage": 100 * sum(row["invalid"] for row in rows) / len(rows),
                "mra_average": _macro(rows)}
    metrics = [metric("invalid_percentage", official["invalid_percentage"], len(rows)),
               metric("mra_average", None if official["mra_average"] is None else 100 * official["mra_average"], len(rows))]
    for category in CATEGORIES:
        group_rows = [row for row in rows if row["category"] == category]
        value = _mean([row["mra"] for row in group_rows])
        official[f"mra_{category}"] = value
        metrics.append(metric("mra", None if value is None else 100 * value, len(group_rows), f"category/{category}"))
    for field in ("bg", "obj"):
        buckets = defaultdict(list)
        for row in rows:
            if row[field] is not None:
                buckets[row[field]].append(row)
        for group, group_rows in sorted(buckets.items()):
            value = _macro(group_rows)
            official[f"mra_{field}_{group}"] = value
            metrics.append(metric("mra_average", None if value is None else 100 * value, len(group_rows), f"{field}/{group}"))
    return {"metrics": metrics, "samples": rows, "official": official}
