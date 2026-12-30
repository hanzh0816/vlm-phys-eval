import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vlm_phys_eval.config import load_suite, read_config
from vlm_phys_eval.data import write_jsonl
from vlm_phys_eval.runner import _predictor, evaluate


CONFIGS = Path(__file__).parents[1] / "configs"


@patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,7")
class OfflineInferenceTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(CONFIGS / "models/vllm.yaml")
        self.engine = Mock()
        self.vllm = Mock()
        self.vllm.AsyncLLMEngine.from_engine_args.return_value = self.engine
        self.vllm.SamplingParams = SimpleNamespace
        self.lora = Mock()
        transformers = Mock()
        processor = transformers.AutoProcessor.from_pretrained.return_value
        processor.apply_chat_template.side_effect = lambda chat, **kwargs: chat
        self.enterContext(patch.dict(sys.modules, {
            "transformers": transformers, "vllm": self.vllm, "vllm.lora.request": self.lora,
            "vllm.sampling_params": Mock(),
        }))

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2,3,4,6")
    def test_native_dp_uses_all_cards_then_releases_them_before_lingo_judge(self):
        suite = load_suite(CONFIGS / "full.yaml", ["lingoqa"])
        sample = {"id": "1", "messages": [{"role": "user", "content": [{"type": "text", "text": "?"}]}],
                  "target": ["yes", "yes"], "metadata": {"question": "?"}}

        async def generate(prompt, params, request_id, lora_request):
            self.assertEqual((params.temperature, params.max_tokens), (0, 512))
            yield Mock(outputs=[Mock(text="yes")])

        def judge(samples, predictions, config):
            self.engine.shutdown.assert_called_once()
            self.assertEqual(config["judge"]["device"], "cuda:0")
            self.assertEqual(predictions, ["yes"])
            return [[1.0, 1.0]]

        self.engine.generate = generate
        with tempfile.TemporaryDirectory() as path:
            suite["benchmarks"][0]["data_dir"] = path
            write_jsonl(Path(path) / "samples.jsonl", [sample])
            with patch("vlm_phys_eval.benchmarks.lingoqa.judge_logits", side_effect=judge) as logits:
                output = evaluate(suite, self.config, Path(path) / "result.json")
            logits.assert_called_once()
            result = json.loads(output.read_text())["benchmarks"]["lingoqa"]
            self.assertEqual(result["protocol"], "v2-lingo-judge-greedy-question-max512")

        self.vllm.AsyncEngineArgs.assert_called_once_with(
            model=self.config["model_path"], dtype="bfloat16", enable_lora=False,
            data_parallel_size=4, max_num_seqs=4, distributed_executor_backend="uni",
            tensor_parallel_size=1, pipeline_parallel_size=1, enforce_eager=True,
            mm_encoder_attn_backend="TORCH_SDPA", gpu_memory_utilization=0.5,
            max_num_batched_tokens=2048, enable_prefix_caching=False,
        )

    def test_mmmu_generation_budget_and_late_conclusion(self):
        from vlm_phys_eval.benchmarks import mmmu

        bench = load_suite(CONFIGS / "full.yaml", ["mmmu"])["benchmarks"][0]
        sample = {"id": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "?"}]}],
                  "target": "B", "metadata": {"subject": "Math", "domain": "Science",
                  "question_type": "multiple-choice", "index2ans": {"A": "0", "B": "1"}}}

        async def generate(prompt, params, request_id, lora_request):
            self.assertEqual(params.max_tokens, 2048)
            yield Mock(outputs=[Mock(text="Consider (A). " * 150 + "\nFinal Answer: (B)")])

        self.engine.generate = generate
        with _predictor(self.config, 1) as predict:
            predictions = predict(bench, [sample])
        self.assertTrue(mmmu.score([sample], predictions, bench)["samples"][0]["correct"])

    def test_next_sample_starts_before_long_answer_and_order_is_restored(self):
        bench = load_suite(CONFIGS / "full.yaml", ["erqa"])["benchmarks"][0]
        samples = [
            {"messages": [{"role": "user", "content": [{"type": "text", "text": str(i)}]}],
             "metadata": {"ignored": True}, "target": "secret"} for i in range(10)
        ]
        last_started = asyncio.Event()

        async def generate(prompt, params, request_id, lora_request):
            self.assertEqual(set(prompt), {"prompt"})
            text = prompt["prompt"][0]["content"][0]["text"]
            if text == "0":
                await asyncio.wait_for(last_started.wait(), timeout=5)
            if text == "9":
                last_started.set()
            self.assertIsNone(lora_request)
            self.assertEqual((params.temperature, params.max_tokens), (0, 300))
            yield Mock(outputs=[Mock(text=text)])

        self.engine.generate = generate
        with _predictor(self.config, 2) as predict:
            self.assertEqual(predict(bench, samples), [str(i) for i in range(10)])
        options = self.vllm.AsyncEngineArgs.call_args.kwargs
        self.assertEqual((options["data_parallel_size"], options["max_num_seqs"]), (2, 2))
        self.engine.shutdown.assert_called_once()

    @patch("vlm_phys_eval.models.qwen3_vl_vllm.prepare_video")
    def test_six_lora_requests_reuse_presampled_video(self, prepare_video):
        bench = load_suite(CONFIGS / "full.yaml", ["intphys2"])["benchmarks"][0]
        video = {"type": "video", "path": "clip", "sampling": {"fps": 1}}
        sample = {"messages": [{"role": "user", "content": [video]}]}
        meta = {"fps": 30, "frames_indices": [0, 40, 79, 119], "total_num_frames": 120}
        frames = np.zeros((4, 32, 64, 3), dtype=np.uint8)
        prepare_video.return_value = frames, meta
        requests = set()

        async def generate(prompt, params, request_id, lora_request):
            requests.add(request_id)
            self.assertIs(lora_request, self.lora.LoRARequest.return_value)
            self.assertEqual(params.max_tokens, 512)
            self.assertFalse(prompt["mm_processor_kwargs"]["do_resize"])
            array, metadata = prompt["multi_modal_data"]["video"][0]
            self.assertIs(array, frames)
            self.assertEqual(metadata, {**meta, "duration": 4, "do_sample_frames": False})
            yield Mock(outputs=[Mock(text="Yes")])

        self.engine.generate = generate
        with _predictor({**self.config, "adapter_path": "checkpoint-190"}, None) as predict:
            trials, = predict(bench, [sample])
        self.assertEqual([(t["prompt"], t["repeat"]) for t in trials],
                         [(p, r) for p in range(3) for r in (1, 2)])
        self.assertEqual(len(requests), 6)
        self.assertTrue(self.vllm.AsyncEngineArgs.call_args.kwargs["enable_lora"])
        self.lora.LoRARequest.assert_called_once_with("physspec", 1, "checkpoint-190")
        prepare_video.assert_called_once_with(video)

    @patch("vlm_phys_eval.models.qwen3_vl_vllm.prepare_image", side_effect=lambda block: block["path"])
    def test_uniform_frames_and_numeric_retry(self, prepare_image):
        bench = load_suite(CONFIGS / "full.yaml", ["quantiphy"])["benchmarks"][0]
        frames = [{"type": "image", "path": str(i)} for i in range(16)]
        sample = {"messages": [{"role": "user", "content": frames + [{"type": "text", "text": "?"}]}]}
        answers = iter(["unknown", "0"])

        async def generate(prompt, params, request_id, lora_request):
            self.assertEqual(params.max_tokens, 100000)
            self.assertEqual(prompt["multi_modal_data"]["image"], [str(i) for i in range(16)])
            yield Mock(outputs=[Mock(text=next(answers))])

        self.engine.generate = generate
        with _predictor(self.config, None) as predict:
            self.assertEqual(predict(bench, [sample]), [0])
        self.assertEqual(prepare_image.call_count, 16)
