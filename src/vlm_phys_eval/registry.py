from importlib import import_module


MODELS = {
    "qwen3_vl": "vlm_phys_eval.models.qwen3_vl:Model",
    "qwen3_vl_vllm": "vlm_phys_eval.models.qwen3_vl_vllm:Model",
}


def benchmark(name):
    return import_module(f"vlm_phys_eval.benchmarks.{name}")


def model(config):
    module_name, class_name = MODELS.get(config["adapter"], config["adapter"]).split(":")
    return getattr(import_module(module_name), class_name)(config)
