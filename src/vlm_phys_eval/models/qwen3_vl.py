"""Qwen3-VL HF weights, optional PEFT adapter, and model-specific processing."""

import gc

from ..media import read_video


class Model:
    def __init__(self, config):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(config["model_path"])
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
        import numpy as np
        import torch
        from qwen_vl_utils import fetch_image

        chat_messages, images, videos, video_metadata = [], [], [], []
        for message in messages:
            content = []
            for block in message["content"]:
                if block["type"] == "text":
                    content.append({"type": "text", "text": block["text"]})
                elif block["type"] == "image":
                    image = fetch_image({"image": block["path"], **{
                        key: block[key] for key in ("min_pixels", "max_pixels") if key in block
                    }}, image_patch_size=16)
                    images.append(image)
                    content.append({"type": "image", "image": block["path"]})
                elif block["type"] == "video":
                    frames, metadata, before_cap = read_video(block)
                    # A per-frame budget is part of the benchmark protocol. The model
                    # only rounds spatial dimensions to its 16 * 2 patch grid.
                    min_pixels = block.get("min_pixels", 128 * 32 * 32)
                    max_pixels = block.get("max_pixels", 768 * 32 * 32)
                    if "total_pixels_budget" in block:
                        max_pixels = min(max_pixels, max(int(min_pixels * 1.05),
                            block["total_pixels_budget"] / before_cap))
                    resized = [fetch_image({
                        "image": frame, "min_pixels": min_pixels, "max_pixels": max_pixels,
                    }, image_patch_size=16) for frame in frames]
                    videos.append(torch.from_numpy(np.stack([np.asarray(frame) for frame in resized])).permute(0, 3, 1, 2))
                    video_metadata.append(metadata)
                    content.append({"type": "video", "video": block["path"]})
            chat_messages.append({"role": message["role"], "content": content})

        text = self.processor.apply_chat_template(chat_messages, tokenize=False, add_generation_prompt=True)
        media_inputs = {}
        if images:
            media_inputs["images"] = images
        if videos:
            media_inputs.update(videos=videos, video_metadata=video_metadata, do_sample_frames=False)
        inputs = self.processor(text=[text], return_tensors="pt", do_resize=False, **media_inputs)
        for key in ("pixel_values", "pixel_values_videos"):
            if key in inputs:
                inputs[key] = inputs[key].to(dtype=self.model.dtype)
        inputs = inputs.to(self.model.device)
        inputs.pop("token_type_ids", None)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **generation)
        output = generated[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def close(self):
        import torch

        del self.model, self.processor
        gc.collect()
        torch.cuda.empty_cache()
