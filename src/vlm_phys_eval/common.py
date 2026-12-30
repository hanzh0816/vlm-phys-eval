"""Shared prediction, answer extraction and metric formatting."""

import re
from collections import defaultdict


def strip_thinking(text):
    """Discard reasoning, including a truncated think block or an implicit opening tag."""
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.I | re.S)
    return re.split(r"</think>", text, flags=re.I)[-1].strip()


def final_answer(text):
    """Read a declared conclusion before a task-specific parser sees the response."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", strip_thinking(text), flags=re.S)
    if re.search(r"<answer>", text, re.I):
        answers = re.findall(r"<answer>(.*?)</answer>", text, re.I | re.S)
        if len(answers) != 1:
            return ""
        text = answers[0].strip()
    text = re.split(r"(?:^|[.!?。！？\n]\s*|\b(?:thus|therefore|so),?\s+)(?:✅\s*)?"
                    r"(?:(?:the|my)\s+)?(?:(?:final|correct|best)\s+)?answer\s*"
                    r"(?:is\b\s*[:：]?|[:：=])\s*", text, flags=re.I)[-1].strip()
    text = re.sub(r"\n\s*-{3,}$", "", text).strip()
    boxed = re.search(r"(?:^|[.!?\n]\s*)(?:\${1,2}|\\[([])?\s*\\boxed\{(.*)\}"
                      r"\s*(?:\${1,2}|\\[)\]])?\.?$", text, flags=re.S)
    if boxed and text.count(r"\boxed") == 1:
        text = boxed[1]
    return text.strip()


def predict_once(sample, model, config):
    return model.generate(sample["messages"], config["generation"])


def generate_batch(model, conversations, config):
    if len(conversations) == 1:
        return [model.generate(conversations[0], config["generation"])]
    return model.generate_batch(conversations, config["generation"])


def metric(name, value, n, group="overall", unit="percent"):
    return {"name": name, "group": str(group), "value": value, "unit": unit, "n": int(n)}


def accuracy_metrics(rows, groups=()):
    metrics = [metric("accuracy", 100 * sum(row["correct"] for row in rows) / len(rows), len(rows))]
    for field in groups:
        buckets = defaultdict(list)
        for row in rows:
            buckets[row["metadata"][field]].append(row)
        for value, group_rows in sorted(buckets.items()):
            metrics.append(metric(
                "accuracy", 100 * sum(row["correct"] for row in group_rows) / len(group_rows),
                len(group_rows), f"{field}/{value}",
            ))
    return metrics
