import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vlm_phys_eval.cli import main
from vlm_phys_eval.common import metric
from vlm_phys_eval.config import load_suite, read_config
from vlm_phys_eval.data import write_jsonl
from vlm_phys_eval.media import frame_indices
from vlm_phys_eval.runner import evaluate


class FakeModel:
    def __init__(self):
        self.calls = []
        self.closed = False

    def generate(self, messages, generation):
        self.calls.append((messages, generation))
        return str(len(self.calls))

    def close(self):
        self.closed = True


class EchoModel:
    """A spawn-importable adapter that records worker lifetime without requiring GPUs."""

    def __init__(self, config):
        self.device = Path(config["directory"]) / os.environ["CUDA_VISIBLE_DEVICES"]
        self.device.touch(exist_ok=False)

    def generate(self, messages, generation):
        return messages[0]["content"][-1]["text"]

    def generate_batch(self, conversations, generation):
        return [self.generate(messages, generation) for messages in conversations]

    def close(self):
        self.device.with_suffix(".closed").touch()


class ParallelTests(unittest.TestCase):
    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,7")
    def test_workers_restore_order_limit_once_and_release_before_judge(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            samples = []
            for i, count in enumerate([1, 3, 1, 2, 2, 4]):
                content = [{"type": "image", "path": "unused"}] * count
                answer = "ABCDAB"[i]
                content.append({"type": "text", "text": answer})
                samples.append({"id": str(i), "messages": [{"role": "user", "content": content}],
                                "target": answer, "metadata": {"question_type": "x", "image_mode": "multi",
                                "question": "Choices: A. red B. blue C. black D. white"}})
            write_jsonl(root / "samples.jsonl", samples)
            suite = {"benchmarks": [
                {"name": name, "protocol": "test", "data_dir": path, "generation": {}}
                for name in ("erqa", "lingoqa")
            ]}
            config = {"name": "echo", "adapter": f"{__name__}:EchoModel", "directory": path}

            def judge(rows, predictions, bench):
                self.assertEqual({p.stem for p in root.glob("*.closed")}, {"3", "7"})
                self.assertEqual(predictions, list("ABCDA"))
                return {"metrics": [metric("score", 100, len(rows))]}

            with patch("vlm_phys_eval.benchmarks.lingoqa.score", side_effect=judge):
                output = evaluate(suite, config, root / "result.json", limit=5, batch_size=2)
            results = json.loads(output.read_text())["benchmarks"]
            self.assertEqual(results["erqa"]["n"], 5)
            self.assertEqual(results["erqa"]["metrics"][0]["value"], 100)
            self.assertEqual(results["lingoqa"]["n"], 5)


@patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")
class RunnerTests(unittest.TestCase):
    def test_resume_cannot_mix_smoke_or_subset_results_with_full_evaluation(self):
        with tempfile.TemporaryDirectory() as path:
            output = Path(path) / "results.json"
            for previous, limit in [
                ({"limit": 2}, None),
                ({"limit": None}, 2),
                ({"experiment": {"split": "subset"}}, None),
            ]:
                with self.subTest(previous=previous, limit=limit):
                    output.write_text(json.dumps({**previous, "benchmarks": {}}))
                    with self.assertRaisesRegex(ValueError, "--output"):
                        evaluate({"benchmarks": []}, {"name": "fake"}, output, limit)

    def test_resuming_cannot_mix_base_or_merged_weights_without_lora(self):
        with tempfile.TemporaryDirectory() as path:
            output = Path(path) / "results.json"
            output.write_text(json.dumps({"model_config": {"model_path": "base-4b"}, "benchmarks": {}}))
            with self.assertRaisesRegex(ValueError, "Different model weights"):
                evaluate({"benchmarks": []}, {"model_path": "base-8b"}, output)

    def test_partial_rerun_cannot_mix_old_and_new_protocols(self):
        suite = load_suite(Path(__file__).parents[1] / "configs/full.yaml", ["mme"])
        with tempfile.TemporaryDirectory() as path:
            output = Path(path) / "results.json"
            output.write_text(json.dumps({"benchmarks": {"erqa": {"protocol": "old"}}}))
            with self.assertRaisesRegex(ValueError, "erqa scoring protocol"):
                evaluate(suite, {"name": "fake"}, output)

    def test_evaluate_fails_fast_when_prepared_data_missing_without_loading_model(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            suite = {
                "output_root": str(root / "outputs"),
                "benchmarks": [{"name": "missing", "protocol": "p", "data_dir": str(root / "missing"), "generation": {}}],
            }
            with patch("vlm_phys_eval.runner.registry.model", side_effect=AssertionError("model loaded despite missing data")):
                with self.assertRaises(FileNotFoundError):
                    evaluate(suite, {"name": "fake"}, root / "results.json")

    def test_evaluate_saves_per_benchmark_and_skips_completed_on_rerun(self):
        class OkBench:
            def __init__(self):
                self.predict_calls = 0

            def predict(self, sample, model, config):
                self.predict_calls += 1
                return model.generate(sample["messages"], config["generation"])

            def score(self, samples, predictions, config):
                return {"metrics": [metric("accuracy", 100.0, len(samples))], "samples": [{"id": s["id"]} for s in samples]}

        class FailingBench(OkBench):
            def predict(self, sample, model, config):
                raise RuntimeError("simulated crash on second benchmark")

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            for name in ("first", "second"):
                write_jsonl(root / "data" / name / "samples.jsonl", [
                    {"id": f"{name}-1", "messages": [{"role": "user", "content": []}], "target": "secret"},
                ])
            suite = {
                "output_root": str(root / "outputs"),
                "benchmarks": [
                    {"name": "first", "protocol": "p1", "data_dir": str(root / "data/first"), "generation": {}},
                    {"name": "second", "protocol": "p2", "data_dir": str(root / "data/second"), "generation": {}},
                ],
            }
            output = root / "results.json"
            first_bench, failing_bench = OkBench(), FailingBench()
            first_model = FakeModel()
            modules = {"first": first_bench, "second": failing_bench}
            with patch("vlm_phys_eval.runner.registry.model", return_value=first_model), patch("vlm_phys_eval.runner.registry.benchmark", side_effect=modules.__getitem__):
                with self.assertRaisesRegex(RuntimeError, "simulated crash"):
                    evaluate(suite, {"name": "fake"}, output)
            self.assertTrue(first_model.closed)
            partial = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(list(partial["benchmarks"]), ["first"])
            self.assertNotIn("samples", partial["benchmarks"]["first"])
            self.assertEqual(partial["benchmarks"]["first"]["metrics"][0]["value"], 100.0)

            second_bench = OkBench()
            resumed_model = FakeModel()
            modules["second"] = second_bench
            with patch("vlm_phys_eval.runner.registry.model", return_value=resumed_model), patch("vlm_phys_eval.runner.registry.benchmark", side_effect=modules.__getitem__):
                evaluate(suite, {"name": "fake"}, output)
            self.assertEqual(first_bench.predict_calls, 1)
            self.assertEqual(second_bench.predict_calls, 1)
            self.assertTrue(resumed_model.closed)
            final = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(set(final["benchmarks"]), {"first", "second"})

            # Re-running when everything is already done does not even load the model.
            with patch("vlm_phys_eval.runner.registry.model", side_effect=AssertionError("model loaded unnecessarily")):
                evaluate(suite, {"name": "fake"}, output)

    def test_gpu_scorer_runs_after_model_close(self):
        model = FakeModel()

        class GpuScoredBench:
            GPU_SCORER = True

            def predict(self, sample, loaded_model, config):
                return loaded_model.generate(sample["messages"], config["generation"])

            def score(self, samples, predictions, config):
                self.model_closed_during_score = model.closed
                return {"metrics": [metric("accuracy", 50.0, len(samples))], "samples": []}

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            write_jsonl(root / "data/gpu_bench/samples.jsonl", [
                {"id": "q1", "messages": [{"role": "user", "content": []}], "target": "A"},
                {"id": "q2", "messages": [{"role": "user", "content": []}], "target": "B"},
            ])
            suite = {
                "output_root": str(root / "outputs"),
                "benchmarks": [
                    {"name": "gpu_bench", "protocol": "p", "data_dir": str(root / "data/gpu_bench"), "generation": {}},
                ],
            }
            bench = GpuScoredBench()

            output = root / "results.json"
            with patch("vlm_phys_eval.runner.registry.model", return_value=model), patch("vlm_phys_eval.runner.registry.benchmark", return_value=bench):
                evaluate(suite, {"name": "fake"}, output)
            self.assertTrue(bench.model_closed_during_score)
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["benchmarks"]["gpu_bench"]["metrics"][0]["value"], 50.0)

    def test_benchmark_selection_uses_requested_names_and_rejects_typos(self):
        suite = Path(__file__).parents[1] / "configs/full.yaml"
        selected = load_suite(suite, ["quantiphy", "mme", "erqa"])["benchmarks"]
        self.assertEqual([row["name"] for row in selected], ["quantiphy", "mme", "erqa"])
        self.assertEqual(Path(selected[0]["data_dir"]).name, "quantiphy-uniform16")
        with self.assertRaises(KeyError):
            load_suite(suite, ["mmee"])

    def test_cli_adapter_override_preserves_base_config_and_passes_output(self):
        config = Path(__file__).parents[1] / "configs/models/base.yaml"
        argv = ["vlm-phys-eval", "--model", str(config), "--adapter", "/tmp/checkpoint-42",
                "--name", "finetuned", "--output", "/tmp/results.json", "--limit", "2", "--batch-size", "4"]
        with patch("sys.argv", argv), patch("vlm_phys_eval.cli.load_suite", return_value={}), patch("vlm_phys_eval.cli.evaluate", return_value=Path("/tmp/results.json")) as run:
            main()
        _, model, output, limit = run.call_args.args
        expected = {**read_config(config), "adapter_path": "/tmp/checkpoint-42", "name": "finetuned"}
        self.assertEqual(model, expected)
        self.assertEqual(output, "/tmp/results.json")
        self.assertEqual(limit, 2)
        self.assertEqual(run.call_args.kwargs["batch_size"], 4)

    def test_fps_sampling_preserves_indices_and_pre_cap_count(self):
        self.assertEqual(frame_indices(1, 30, {"fps": 1, "frame_factor": 2}), ([0], 1))
        self.assertEqual(frame_indices(120, 30, {"mode": "fps", "fps": 1, "frame_factor": 2, "min_frames": 4, "max_frames": 768}), ([0, 40, 79, 119], 4))
        # The PAI HF path samples at 2 fps, then caps that sequence, using floor
        # indices for the second selection rather than resampling the source.
        self.assertEqual(frame_indices(120, 30, {"mode": "fps", "fps": 2, "frame_factor": 2, "min_frames": 4, "uniform_cap": 3}), ([0, 51, 119], 8))


if __name__ == "__main__":
    unittest.main()
