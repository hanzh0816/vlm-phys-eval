"""Qwen3-VL HF weights, optional PEFT adapter, and model-specific processing."""

import gc
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from ..media import read_video


def prepare_chat(processor, messages):
    chat, images, videos = [], [], []
    for message in messages:
        content = []
        for block in message["content"]:
            kind = block["type"]
            if kind == "text":
                content.append(block)
            else:
                content.append({"type": kind, kind: block["path"]})
                if kind == "image":
                    images.append(block)
                elif kind == "video":
                    videos.append(block)
        chat.append({"role": message["role"], "content": content})
    text = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    return text, images, videos


def prepare_image(block):
    from qwen_vl_utils import fetch_image

    size = {key: block[key] for key in ("min_pixels", "max_pixels") if key in block}
    return fetch_image({"image": block["path"], **size}, image_patch_size=16)


def prepare_video(block):
    import numpy as np
    from qwen_vl_utils import fetch_image

    frames, metadata, before_cap = read_video(block)
    # Apply the benchmark's per-frame budget before rounding to the patch grid.
    min_pixels = block.get("min_pixels", 128 * 32 * 32)
    max_pixels = block.get("max_pixels", 768 * 32 * 32)
    if "total_pixels_budget" in block:
        max_pixels = min(max_pixels, max(int(min_pixels * 1.05),
                         block["total_pixels_budget"] / before_cap))
    resized = [fetch_image({
        "image": frame, "min_pixels": min_pixels, "max_pixels": max_pixels,
    }, image_patch_size=16) for frame in frames]
    return np.stack(resized), metadata


class Model:
    def __init__(self, config):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(config["model_path"])
        self.processor.tokenizer.padding_side = "left"
        self._video_blocks = []
        self._videos = []
        self._media_pool = ThreadPoolExecutor(max_workers=4)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            config["model_path"], dtype=getattr(torch, config.get("dtype", "bfloat16")),
            device_map=config.get("device_map", "auto"),
            attn_implementation=config.get("attn_implementation", "sdpa"),
            max_memory=config.get("max_memory"),
        )
        if config.get("adapter_path"):
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, config["adapter_path"])
        self.model.eval()

    def generate(self, messages, generation):
        return self.generate_batch([messages], generation)[0]

    def generate_batch(self, conversations, generation):
        import torch

        texts, images, video_blocks = [], [], []
        for messages in conversations:
            text, image_blocks, videos = prepare_chat(self.processor, messages)
            texts.append(text)
            images.extend(self._media_pool.submit(prepare_image, block) for block in image_blocks)
            video_blocks.extend(videos)

        # IntPhys 2 reuses the same video batch for all six generations.
        if video_blocks != self._video_blocks:
            self._videos = list(self._media_pool.map(prepare_video, video_blocks))
            self._video_blocks = video_blocks
        media_inputs = {}
        if images:
            media_inputs["images"] = [image.result() for image in images]
        if self._videos:
            media_inputs.update(videos=[torch.from_numpy(v).permute(0, 3, 1, 2) for v, _ in self._videos],
                                do_sample_frames=False,
                                video_metadata=[deepcopy(m) for _, m in self._videos])
        inputs = self.processor(text=texts, padding=True, return_tensors="pt", do_resize=False, **media_inputs)
        for key in ("pixel_values", "pixel_values_videos"):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=self.model.dtype)
        inputs = inputs.to(self.model.device)
        inputs.pop("token_type_ids", None)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **generation)
        output = generated[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def close(self):
        import torch

        self._media_pool.shutdown()
        del self.model, self.processor
        self._videos.clear()
        gc.collect()
        torch.cuda.empty_cache()
