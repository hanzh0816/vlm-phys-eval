"""Shared one-request prediction and metric formatting."""

from collections import defaultdict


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
