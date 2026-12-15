"""Read training metadata next to a PhysSpec LoRA checkpoint."""

import json
from pathlib import Path


def checkpoint_training(checkpoint):
    if not checkpoint:
        return {}
    run = Path(checkpoint).parent
    # SFT writes config.json, CE/DPO write settings.json. Swift saves the resolved arguments.
    config = run / "config.json"
    settings = run / "settings.json"
    args = run / "args.json"
    summary = json.loads(config.read_text()) if config.is_file() else {}
    continuation = json.loads(settings.read_text()) if settings.is_file() else {}
    swift = continuation.get("swift", {})
    if args.is_file():
        swift.update(json.loads(args.read_text()))

    samples = continuation.get("observations")
    manifest = run / "data" / "train.jsonl"
    if samples is None and manifest.is_file():
        with manifest.open("rb") as rows:
            samples = sum(1 for row in rows if row.strip())

    gpus = swift.get("global_world_size") or swift.get("local_world_size")
    batch = swift.get("per_device_train_batch_size")
    accumulation = swift.get("gradient_accumulation_steps")
    effective = summary.get("effective_batch_size")
    if gpus and batch and accumulation:
        effective = gpus * batch * accumulation

    training = {
        "samples": samples,
        "seed": swift.get("seed"),
        "learning_rate": swift.get("learning_rate", summary.get("learning_rate")),
        "gpus": gpus,
        "batch_per_device": batch,
        "gradient_accumulation": accumulation,
        "effective_batch_size": effective,
    }
    return {k: v for k, v in training.items() if v is not None}
