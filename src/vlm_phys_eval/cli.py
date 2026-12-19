import argparse
from pathlib import Path

from .config import load_suite, read_config
from .runner import DEFAULT_VLLM_MAX_SEQS, evaluate


def main():
    parser = argparse.ArgumentParser(description="Evaluate one VLM on all visible GPUs")
    parser.add_argument("--model", required=True, help="Model YAML configuration")
    parser.add_argument("--suite", default="configs/full.yaml", help="Benchmark suite YAML")
    parser.add_argument("--bench", action="append", help="Select a benchmark; repeat for multiple")
    parser.add_argument("--adapter", help="Load this PEFT checkpoint on the configured base model")
    parser.add_argument("--name", help="Override the model name recorded in the result file")
    parser.add_argument("--output", help="Result JSON file path (default: <output_root>/<model>.json)")
    parser.add_argument("--limit", type=int, help="First N samples per benchmark, for smoke testing")
    parser.add_argument("--batch-size", type=int,
                        help="Per GPU: Transformers batch size (default 1) or "
                             f"vLLM max sequences (default {DEFAULT_VLLM_MAX_SEQS})")
    args = parser.parse_args()

    suite = load_suite(args.suite, args.bench)
    model = read_config(args.model)
    if args.adapter:
        model["adapter_path"] = str(Path(args.adapter).expanduser().resolve())
        model["name"] += "-" + Path(model["adapter_path"]).name
    if args.name:
        model["name"] = args.name
    output = evaluate(suite, model, args.output, args.limit, batch_size=args.batch_size)
    print(f"Results: {output}", flush=True)
