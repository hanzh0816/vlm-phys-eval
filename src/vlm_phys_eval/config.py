"""Small YAML configuration loader; paths are relative to the suite file."""

import os
from pathlib import Path

import yaml

def expand_environment(value):
    if isinstance(value, dict):
        return {key: expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_environment(item) for item in value]
    return os.path.expandvars(os.path.expanduser(value)) if isinstance(value, str) else value


def read_config(path):
    return expand_environment(yaml.safe_load(Path(path).read_text()))


def load_suite(path, names=None):
    path = Path(path).resolve()
    suite = read_config(path)
    suite["suite_path"] = str(path)
    for key in ("data_root", "output_root"):
        suite[key] = str((path.parent / suite[key]).resolve())
    benchmarks = {}
    for filename in suite["benchmarks"]:
        config = read_config(path.parent / filename)
        config["data_dir"] = str(Path(suite["data_root"]) / config.get("data_subdir", config["name"]))
        benchmarks[config["name"]] = config
    suite["protocols"] = {name: config["protocol"] for name, config in benchmarks.items()}
    suite["benchmarks"] = [benchmarks[name] for name in names or benchmarks]
    return suite
