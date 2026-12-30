"""MME: binary question accuracy and paired accuracy by image."""

from collections import defaultdict
from pathlib import Path

from ..common import metric, predict_once
from ..data import download, extract, write_jsonl
from .binary import binary_answer

SOURCE_COMMIT = "dd2950902889cd614d4edf606827240166d29381"
DATA_REVISION = "7056f44dac19de35e510b62d734bb2f7a6f64739"
DOMAINS = {
    "Perception": ["existence", "count", "position", "color", "posters", "celebrity", "scene", "landmark", "artwork", "OCR"],
    "Cognition": ["commonsense_reasoning", "numerical_calculation", "text_translation", "code_reasoning"],
}


def prepare(config, destination):
    destination = Path(destination).resolve()
    if config.get("source_dir"):
        root = Path(config["source_dir"]).resolve()
    else:
        url = f"https://huggingface.co/datasets/darkyarding/MME/resolve/{config.get('revision', DATA_REVISION)}/MME_Benchmark_release_version.zip"
        archive = download(url, destination / "source" / "MME_Benchmark_release_version.zip")
        root = extract(archive, destination / "source") / "MME_Benchmark_release_version" / "MME_Benchmark"
    samples = []
    for domain, categories in DOMAINS.items():
        for category in categories:
            directory = root / category
            images = {path.stem: path for path in directory.rglob("*") if path.suffix.lower() in (".jpg", ".jpeg", ".png")}
            for question_path in sorted(directory.rglob("*.txt")):
                image_path = images[question_path.stem]
                for index, line in enumerate(question_path.read_text(encoding="utf-8").splitlines()):
                    question, answer = line.split("\t")
                    samples.append({
                        "id": f"{category}/{question_path.stem}/q{index}",
                        "messages": [{"role": "user", "content": [
                            {"type": "image", "path": str(image_path)},
                            {"type": "text", "text": question},
                        ]}], "target": answer.strip().lower(),
                        "metadata": {"category": category, "domain": domain,
                                     "image_id": f"{category}/{question_path.stem}", "question": question},
                    })
    write_jsonl(destination / "samples.jsonl", samples)
    return {"repo": "darkyarding/MME", "revision": config.get("revision", DATA_REVISION),
            "source_commit": SOURCE_COMMIT, "n": len(samples),
            "protocol": "Original release questions; two questions per image"}


predict = predict_once


def parse_answer(response):
    return binary_answer(response) or "other"


def score(samples, predictions, config):
    rows, buckets = [], defaultdict(list)
    for sample, response in zip(samples, predictions):
        parsed = parse_answer(response)
        row = {"id": sample["id"], "prediction": response, "parsed_prediction": parsed,
               "target": sample["target"], "correct": parsed == sample["target"], "metadata": sample["metadata"]}
        rows.append(row)
        buckets[sample["metadata"]["category"]].append(row)
    metrics, official = [], {}
    for domain, categories in DOMAINS.items():
        scores = []
        domain_n = 0
        for category in categories:
            if category not in buckets:
                continue
            group_rows = buckets[category]
            images = defaultdict(list)
            for row in group_rows:
                images[row["metadata"]["image_id"]].append(row["correct"])
            acc = sum(row["correct"] for row in group_rows) / len(group_rows)
            # A debug limit can leave only the first question of the last image.
            pairs = [all(correct) for correct in images.values() if len(correct) == 2]
            acc_plus = sum(pairs) / len(pairs) if pairs else None
            score_value = 100 * (acc + acc_plus) if pairs else None
            tp = sum(row["target"] == "yes" and row["parsed_prediction"] == "yes" for row in group_rows)
            fp = sum(row["target"] == "no" and row["parsed_prediction"] == "yes" for row in group_rows)
            fn = sum(row["target"] == "yes" and row["parsed_prediction"] == "no" for row in group_rows)
            tn = sum(row["target"] == "no" and row["parsed_prediction"] == "no" for row in group_rows)
            other = sum(row["parsed_prediction"] == "other" for row in group_rows)
            positives = sum(row["target"] == "yes" for row in group_rows)
            official[category] = {"acc": acc, "acc_plus": acc_plus, "score": score_value,
                                  "TP": tp, "FP": fp, "FN": fn, "TN": tn, "other_num": other,
                                  "precision": tp / (tp + fp) if tp + fp else 0.0,
                                  "recall": tp / positives if positives else 0.0}
            metrics.extend([
                metric("acc", 100 * acc, len(group_rows), f"category/{category}"),
                metric("acc_plus", 100 * acc_plus if pairs else None, len(pairs), f"category/{category}"),
                metric("score", score_value, len(group_rows), f"category/{category}", "points"),
            ])
            scores.append(score_value)
            domain_n += len(group_rows)
        domain_score = sum(scores) if scores and None not in scores else None
        metrics.append(metric("score", domain_score, domain_n, domain, "points"))
        official[domain] = domain_score
    return {"metrics": metrics, "samples": rows, "official": official}
