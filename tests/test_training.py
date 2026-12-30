import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from vlm_phys_eval.common import metric
from vlm_phys_eval.data import write_json, write_jsonl
from vlm_phys_eval.runner import evaluate
from vlm_phys_eval.training import checkpoint_training


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)

    def test_sft_metadata_does_not_infer_steps(self):
        run = self.run_dir
        write_json(run / "config.json", {"effective_batch_size": 128, "max_steps": -1})
        write_json(run / "args.json", {
            "global_world_size": 8, "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16, "learning_rate": 1e-4, "seed": 42,
        })
        write_jsonl(run / "data/train.jsonl", [{"id": 1}, {"id": 2}])
        write_jsonl(run / "logging.jsonl", [{"global_step": 190}])
        for name in ("checkpoint-50", "my-lora"):
            with self.subTest(name=name):
                self.assertEqual(checkpoint_training(run / name), {
                    "samples": 2, "gpus": 8, "batch_per_device": 1,
                    "gradient_accumulation": 16, "effective_batch_size": 128,
                    "learning_rate": 1e-4, "seed": 42,
                })

    def test_continuation_uses_observations_and_resolved_swift_arguments(self):
        run = self.run_dir
        write_json(run / "settings.json", {"observations": 24, "swift": {
            "per_device_train_batch_size": 1, "gradient_accumulation_steps": 4,
            "seed": 0, "learning_rate": 1e-5,
        }})
        write_json(run / "args.json", {"local_world_size": 2, "learning_rate": 2e-5})
        self.assertEqual(checkpoint_training(run / "checkpoint-3"), {
            "samples": 24, "gpus": 2, "batch_per_device": 1,
            "gradient_accumulation": 4, "effective_batch_size": 8,
            "learning_rate": 2e-5, "seed": 0,
        })

    def test_standalone_checkpoint_and_unrelated_models(self):
        self.assertEqual(checkpoint_training(None), {})
        self.assertEqual(checkpoint_training(self.run_dir / "my-lora-42"), {})
        self.assertEqual(checkpoint_training(self.run_dir / "checkpoint-42"), {})

    def test_export_base_model(self):
        output = self.run_dir / "results.json"
        command = [sys.executable, str(Path(__file__).parents[1] / "scripts/print_result.py"), str(output)]
        results = {
            "model": "checkpoint-100",
            "model_config": {"model_path": "/models/merged"},
            "benchmarks": {"erqa": {"protocol": "p", "n": 400, "metrics": [metric("accuracy", 50, 400)]}},
        }
        write_json(output, results)
        self.assertNotIn("base_model", json.loads(subprocess.check_output(command))["experiment"])

        results["experiment"] = {"base_model": "Qwen3-VL-4B-Instruct"}
        write_json(output, results)
        exported = json.loads(subprocess.check_output(command))
        self.assertEqual(exported["experiment"]["base_model"], "Qwen3-VL-4B-Instruct")
        override = json.loads(subprocess.check_output(command + ["--base-model", "Qwen3-VL-8B-Instruct"]))
        self.assertEqual(override["experiment"]["base_model"], "Qwen3-VL-8B-Instruct")
        self.assertEqual(override["model"], results["model"])
        self.assertEqual(override["benchmarks"], results["benchmarks"])

    def test_completed_run_can_pick_up_training_fields_without_repeating_inference(self):
        run = self.run_dir
        output = run / "results.json"
        model = {"name": "test", "adapter_path": str(run / "checkpoint-50")}
        benchmarks = {"quantiphy": {"n": 158, "protocol": "p"}}
        write_json(output, {"model_config": model, "benchmarks": benchmarks,
                            "experiment": {"training": {"steps": 27, "seed": 42}}})
        write_json(run / "config.json", {"effective_batch_size": 128})
        with patch("vlm_phys_eval.runner.registry.model") as load:
            evaluate({"benchmarks": [{"name": "quantiphy", "protocol": "p"}]}, model, output)
            load.assert_not_called()
        saved = json.loads(output.read_text())
        self.assertEqual(saved["benchmarks"], benchmarks)
        self.assertEqual(saved["experiment"]["training"], {"steps": 27, "seed": 42, "effective_batch_size": 128})

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    def test_runner_and_export_only_include_steps_when_supplied(self):
        run = self.run_dir
        output = run / "results.json"
        model = {"name": "test", "adapter_path": str(run / "checkpoint-50")}
        bench = {"name": "quantiphy", "data_dir": str(run), "protocol": "p"}
        suite = {"benchmarks": [bench]}
        write_jsonl(run / "samples.jsonl", [{"id": i} for i in range(158)])
        write_json(run / "config.json", {"learning_rate": 1e-4})
        with patch("vlm_phys_eval.runner.registry.model"), patch("builtins.print"), \
                patch("vlm_phys_eval.runner.registry.benchmark") as benchmark:
            benchmark.return_value.GPU_SCORER = False
            benchmark.return_value.score.return_value = {"metrics": [metric("accuracy", 100, 158)]}
            evaluate(suite, model, output)
        expected = {"learning_rate": 1e-4}
        self.assertEqual(json.loads(output.read_text())["experiment"]["training"], expected)
        with self.assertRaisesRegex(ValueError, "--output"):
            evaluate(suite, {**model, "adapter_path": str(run / "checkpoint-190")}, output)

        script = Path(__file__).parents[1] / "scripts/print_result.py"
        command = [sys.executable, str(script), str(output)]
        exported = json.loads(subprocess.check_output(command))
        self.assertEqual(exported["experiment"]["training"], expected)
        self.assertNotIn("model_config", exported)
        write_json(run / "legacy.json", {"steps": 190, "seed": 42})
        exported = json.loads(subprocess.check_output(command + ["--training-json", str(run / "legacy.json")]))
        self.assertEqual(exported["experiment"]["training"], {**expected, "steps": 190, "seed": 42})
