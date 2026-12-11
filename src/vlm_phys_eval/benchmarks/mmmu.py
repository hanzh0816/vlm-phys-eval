"""MMMU validation, released zero-shot prompts and exact official parsers."""

import ast
import re
from io import BytesIO
from pathlib import Path

import yaml

from ..common import accuracy_metrics, predict_once
from ..data import hf_snapshot, write_jsonl
from ..vendor.mmmu_eval import eval_multi_choice, eval_open, parse_multi_choice_response, parse_open_response

SOURCE_COMMIT = "b26bdefc7e5e007962fde8f93b2bb53c99c8d13d"
DATA_REVISION = "876ce5cb130f7f7e290ce4d9984357737d4db5cf"
PROMPT_FORMATS = yaml.safe_load((Path(__file__).parent.parent / "vendor" / "mmmu_prompt.yaml").read_text())
DOMAINS = {
    "Art and Design": ["Art", "Art_Theory", "Design", "Music"],
    "Business": ["Accounting", "Economics", "Finance", "Manage", "Marketing"],
    "Science": ["Biology", "Chemistry", "Geography", "Math", "Physics"],
    "Health and Medicine": ["Basic_Medical_Science", "Clinical_Medicine", "Diagnostics_and_Laboratory_Medicine", "Pharmacy", "Public_Health"],
    "Humanities and Social Science": ["History", "Literature", "Sociology", "Psychology"],
    "Tech and Engineering": ["Agriculture", "Architecture_and_Engineering", "Computer_Science", "Electronics", "Energy_and_Power", "Materials", "Mechanical_Engineering"],
}


def build_prompt(row):
    options = ast.literal_eval(row["options"]) if isinstance(row["options"], str) else row["options"]
    index2ans = {chr(ord("A") + index): option for index, option in enumerate(options)}
    if row["question_type"] == "multiple-choice":
        rendered = "".join(f"({letter}) {option}\n" for letter, option in index2ans.items())
        prompt = PROMPT_FORMATS["multi_choice_example_format"][0].format(row["question"], rendered)
    else:
        prompt = PROMPT_FORMATS["short_ans_example_format"][0].format(row["question"])
    return prompt, index2ans


def interleave_images(prompt, images):
    """Resolve the release's numbered image markers in question/options order."""
    blocks = []
    for text in re.split(r"(<image [1-7]>)", prompt):
        match = re.fullmatch(r"<image ([1-7])>", text)
        if match:
            blocks.append({"type": "image", "path": str(images[int(match.group(1))])})
        elif text:
            blocks.append({"type": "text", "text": text})
    return blocks


def prepare(config, destination):
    import pyarrow.parquet as pq
    from PIL import Image

    destination = Path(destination).resolve()
    revision = config.get("revision", DATA_REVISION)
    source = Path(config["source_dir"]).resolve() if config.get("source_dir") else hf_snapshot(
        config.get("dataset", "MMMU/MMMU"), destination / "source",
        allow_patterns=["*/validation-*.parquet"], revision=revision,
    )
    media_dir = destination / "images"
    media_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for domain, subjects in DOMAINS.items():
        for subject in subjects:
            dataset = (row for path in sorted((source / subject).glob("validation-*.parquet"))
                       for row in pq.read_table(path).to_pylist())
            for row in dataset:
                prompt, index2ans = build_prompt(row)
                images = {}
                for index in sorted({int(value) for value in re.findall(r"<image ([1-7])>", prompt)}):
                    path = media_dir / f"{row['id']}_{index}.png"
                    Image.open(BytesIO(row[f"image_{index}"]["bytes"])).convert("RGB").save(path)
                    images[index] = path
                samples.append({
                    "id": row["id"], "messages": [{"role": "user", "content": interleave_images(prompt, images)}],
                    "target": row["answer"],
                    "metadata": {"subject": subject, "domain": domain,
                                 "question_type": row["question_type"], "index2ans": index2ans,
                                 "all_choices": list(index2ans)},
                })
    write_jsonl(destination / "samples.jsonl", samples)
    return {"repo": "MMMU/MMMU", "revision": revision, "source_commit": SOURCE_COMMIT,
            "n": len(samples), "protocol": "Validation; official zero-shot prompt; ordered image placeholders"}


predict = predict_once


def score(samples, predictions, config):
    rows = []
    for sample, response in zip(samples, predictions):
        metadata = sample["metadata"]
        if metadata["question_type"] == "multiple-choice":
            parsed = parse_multi_choice_response(response, metadata["all_choices"], metadata["index2ans"])
            correct = eval_multi_choice(sample["target"], parsed)
        else:
            parsed = parse_open_response(response)
            correct = eval_open(sample["target"], parsed)
        rows.append({"id": sample["id"], "prediction": response, "parsed_prediction": parsed,
                     "target": sample["target"], "correct": correct, "metadata": metadata})
    return {"metrics": accuracy_metrics(rows, ("domain", "subject", "question_type")), "samples": rows}
