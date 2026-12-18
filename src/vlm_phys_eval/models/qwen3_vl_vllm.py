"""Offline Qwen3-VL inference with one vLLM replica per GPU."""

import asyncio
import json
import os
import threading
from itertools import count

from .qwen3_vl import prepare_chat, prepare_image, prepare_video


def _media(images, videos):
    if not images and not videos:
        return {}
    data, uuids = {}, {}
    if images:
        data["image"] = [prepare_image(block) for block in images]
        uuids["image"] = [json.dumps(block, sort_keys=True) for block in images]
    if videos:
        data["video"] = []
        for block in videos:
            frames, meta = prepare_video(block)
            data["video"].append((frames, {
                **meta, "duration": meta["total_num_frames"] / meta["fps"], "do_sample_frames": False,
            }))
        uuids["video"] = [json.dumps(block, sort_keys=True) for block in videos]
    return {"multi_modal_data": data, "multi_modal_uuids": uuids, "mm_processor_kwargs": {"do_resize": False}}


class Model:
    def __init__(self, config):
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

        from transformers import AutoProcessor
        from vllm import AsyncEngineArgs, AsyncLLMEngine
        from vllm.lora.request import LoRARequest

        self.processor = AutoProcessor.from_pretrained(config["model_path"])
        adapter = config.get("adapter_path")
        self.lora = LoRARequest("physspec", 1, adapter) if adapter else None
        args = AsyncEngineArgs(
            model=config["model_path"], dtype=config["dtype"], enable_lora=bool(adapter),
            data_parallel_size=config["data_parallel_size"], max_num_seqs=config["max_num_seqs"],
            **config["vllm"],
        )
        self.engine = AsyncLLMEngine.from_engine_args(args)
        self.cache = threading.local()
        self.ids = count()
        # Benchmark functions are synchronous. All threads submit to one engine loop.
        self.runner = asyncio.Runner()
        self.loop = self.runner.get_loop()
        self.thread = threading.Thread(target=self.loop.run_forever)
        self.thread.start()

    def generate(self, messages, generation):
        text, images, videos = prepare_chat(self.processor, messages)
        # Reuse frames across prompts and retries within one sample.
        if getattr(self.cache, "blocks", None) != (images, videos):
            self.cache.media = _media(images, videos)
            self.cache.blocks = images, videos
        prompt = {"prompt": text, **self.cache.media}
        request = self._generate(prompt, generation["max_new_tokens"])
        return asyncio.run_coroutine_threadsafe(request, self.loop).result()

    async def _generate(self, prompt, max_tokens):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(temperature=0, max_tokens=max_tokens, output_kind=RequestOutputKind.FINAL_ONLY)
        async for output in self.engine.generate(prompt, params, str(next(self.ids)), lora_request=self.lora):
            answer = output.outputs[0].text
        return answer

    def close(self):
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()
        self.engine.shutdown()
        del self.engine
        self.runner.close()
