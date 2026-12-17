import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from vlm_phys_eval.models.qwen3_vl import Model


class QwenBatchTests(unittest.TestCase):
    def setUp(self):
        utils = MagicMock()
        utils.fetch_image.side_effect = lambda block, **kwargs: block["image"]
        self.enterContext(patch.dict(sys.modules, transformers=MagicMock(), qwen_vl_utils=utils))
        self.adapter = Model({"model_path": "unused"})
        self.addCleanup(self.adapter.close)
        self.processor = self.adapter.processor
        self.processor.apply_chat_template.side_effect = lambda chat, **kwargs: chat

    def test_media_order_and_padded_prompt_width(self):
        def image(path):
            return {"type": "image", "path": path}

        question = {"type": "text", "text": "Compare"}
        conversations = [
            [{"role": "user", "content": [image("a"), question, image("b")]}],
            [{"role": "user", "content": [image("c")]}],
        ]
        ids = torch.tensor([[1, 2, 3], [0, 0, 4]])
        self.processor.return_value.to.return_value = {"input_ids": ids}
        self.adapter.model.generate.return_value = torch.tensor([[1, 2, 3, 5], [0, 0, 4, 6]])
        self.processor.batch_decode.return_value = ["one", "two"]
        self.assertEqual(self.adapter.generate_batch(conversations, {}), ["one", "two"])
        args = self.processor.call_args.kwargs
        self.assertEqual(self.processor.tokenizer.padding_side, "left")
        self.assertTrue(args["padding"])
        self.assertEqual(args["images"], ["a", "b", "c"])
        self.assertEqual(args["text"][0][0]["content"][1], question)
        self.assertEqual(self.processor.batch_decode.call_args.args[0].tolist(), [[5], [6]])

    @patch("vlm_phys_eval.models.qwen3_vl.read_video")
    def test_reuse_decoded_frames_but_generate_every_trial(self, read_video):
        read_video.return_value = ([np.zeros((32, 32, 3))], {"frames_indices": [0]}, 1)
        self.processor.return_value.to.return_value = {"input_ids": torch.tensor([[1]])}
        self.adapter.model.generate.return_value = torch.tensor([[1, 2]])
        self.processor.batch_decode.return_value = ["yes"]
        video = {"type": "video", "path": "v.mp4", "sampling": {"fps": 1}}
        for trial in range(6):
            content = [{"type": "text", "text": str(trial)}, video]
            self.assertEqual(self.adapter.generate([{"role": "user", "content": content}], {}), "yes")
            args = self.processor.call_args.kwargs
            self.assertFalse(args["do_sample_frames"])
            self.assertEqual(args["video_metadata"][0]["frames_indices"].pop(), 0)
        self.assertEqual(self.adapter.model.generate.call_count, 6)
        read_video.assert_called_once_with(video)
        other = dict(video, sampling={"fps": 2})
        self.adapter.generate([{"role": "user", "content": [other]}], {})
        self.assertEqual(read_video.call_count, 2)
