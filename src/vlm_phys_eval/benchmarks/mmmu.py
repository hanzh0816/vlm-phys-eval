"""MMMU validation with the released zero-shot prompts and one answer per question."""

import ast
import re
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import yaml

from ..choice import parse_choice
from ..common import accuracy_metrics, final_answer, metric, predict_once
from ..data import hf_snapshot, write_jsonl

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
                                 "question_type": row["question_type"], "index2ans": index2ans},
                })
    write_jsonl(destination / "samples.jsonl", samples)
    return {"repo": "MMMU/MMMU", "revision": revision, "source_commit": SOURCE_COMMIT,
            "n": len(samples), "protocol": "Validation; official zero-shot prompt; ordered image placeholders"}


predict = predict_once


def parse_open_response(response):
    text = final_answer(response)
    text = re.sub(r"^(?:therefore,?\s+)?(?:the\s+)?(?:answer|result)\s*(?:is\b\s*:?|[:=])\s*",
                  "", text, flags=re.IGNORECASE)
    return text.strip().rstrip(".!").strip("*` ") or None


def _answer_key(answer):
    """Compare a whole phrase or a single scalar, never numbers inside a guess or explanation."""
    text = " ".join(answer.casefold().replace("−", "-").split())
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    text = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", text)
    number = re.fullmatch(
        r"\$?\s*([+-]?(?:\d+/0*[1-9]\d*|(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:e[+-]?\d{1,3})?))"
        r"\s*(%|°|degrees?|a|v|w|ω|ohms?|cm|mm|m|g|kg|kn|amu|mbps|dollars?|usd)?", text)
    if not number:
        return text, None
    # Preserve small probabilities and compare finite decimals to equivalent fractions.
    value = Fraction(number[1].replace(",", ""))
    if number[2] == "%":
        return value / 100, None
    unit = number[2] or ("usd" if text.startswith("$") else None)
    aliases = {"ohm": "ω", "ohms": "ω", "dollar": "usd", "dollars": "usd", "degrees": "°", "degree": "°"}
    return value, aliases.get(unit, unit)


def _matches_open(parsed, answers):
    value, unit = _answer_key(parsed)
    for reference in answers:
        expected, expected_unit = _answer_key(reference)
        if value == expected and (not expected_unit or not unit or unit == expected_unit):
            return True
    return False


def score(samples, predictions, config):
    rows = []
    for sample, response in zip(samples, predictions):
        metadata = sample["metadata"]
        target = sample["target"]
        if metadata["question_type"] == "multiple-choice":
            choices = metadata["index2ans"]
            parsed = parse_choice(response, choices)
            correct = parsed is not None and choices[parsed] == choices[target]
        else:
            # Some validation labels store the alternative answers as a Python list literal.
            if isinstance(target, str) and target.startswith(("['", '["')):
                target = ast.literal_eval(target)
            answers = target if isinstance(target, list) else [target]
            parsed = parse_open_response(response)
            correct = parsed is not None and _matches_open(parsed, answers)
        rows.append({"id": sample["id"], "prediction": response, "parsed_prediction": parsed,
                     "target": sample["target"], "correct": correct, "metadata": metadata})
    metrics = accuracy_metrics(rows, ("domain", "subject", "question_type"))
    metrics.append(metric("unparsed_count", sum(r["parsed_prediction"] is None for r in rows), len(rows), unit="count"))
    return {"metrics": metrics, "samples": rows}
