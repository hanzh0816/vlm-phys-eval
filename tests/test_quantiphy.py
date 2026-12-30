import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vlm_phys_eval.benchmarks import quantiphy


def sample_with_question(question):
    return {"messages": [{"role": "user", "content": [{"type": "text", "text": question}]}]}


class QuantiPhyTests(unittest.TestCase):
    def test_one_magnitude_and_its_unit(self):
        for text, value in [
            ("0 m/s^2", 0), ("-9 cm/s^2", 9), ("3.5 m/s^2", 3.5), ("Final Answer: 1 m/s^2", 1),
            ("-9 cm/s²", 9), ("-9 cm/s2", 9), ("-9", 9), ("0 m/s²", 0), ("-9 cm/s2.", 9),
            ("Final Answer: -9 cm/s^{2}", 9), ("1.2e-3 m", 0.0012), ("1,200 m", 1200),
            ("A length of 10 cm. Answer: -4.2 cm", 4.2), ("1 m/s/s", 1),
            (r"\(\boxed{9}\)", 9), (r"\boxed{-9\,\mathrm{cm/s}^{2}}", 9), ("−9 cm s⁻²", 9),
            ("<think>9</think>**Answer:** 4.5 cm", 4.5), ("<answer>0.1 cm/s</answer>", 0.1),
        ]:
            with self.subTest(text=text):
                self.assertAlmostEqual(quantiphy.parse_number(text), value)
        for text in ["", "cannot estimate", "m/s^2", "2 or 9 m", "1e400 m", "1.2.3 cm", "1,2,3", "3**2 m",
                     "<think>3 m</think>", "<think>3", "5 m^2", "9.2 ± 0.3 cm", "approx 1 or 2"]:
            with self.subTest(text=text):
                self.assertTrue(math.isnan(quantiphy.parse_number(text)))

    def test_unit_conversion_uses_the_question_not_the_prior(self):
        self.assertEqual(quantiphy.parse_number("100 cm", "m"), 1)
        self.assertEqual(quantiphy.parse_number("0.09 m/s²", "cm/s2"), 9)
        self.assertEqual(quantiphy.parse_number("36 km/h", "m/s"), 10)
        self.assertEqual(quantiphy.parse_number("9", "cm/s2"), 9)
        self.assertTrue(math.isnan(quantiphy.parse_number("9 m/s", "m/s2")))
        self.assertIsNone(quantiphy.requested_unit(sample_with_question("Given that v = 0.5 m/s. Which diameter?")))
        model = Mock()
        model.generate.side_effect = ["9 cm/s", "-0.09 m/s²"]
        sample = sample_with_question("Given that d = 3 cm. What is the acceleration in cm/s^2？")
        self.assertEqual(quantiphy.predict(sample, model, {"generation": {}}), 9)
        self.assertEqual(model.generate.call_count, 2)

    def test_mra_examples_invalid_values_and_strict_boundaries(self):
        values = [("401", 0.339, 0, 0), ("2276", 11, 9, 0.8), ("old", 11, 2, 0.1),
                  ("boundary", 10, 7, 0.6), ("near", 10, 7.01, 0.7),
                  ("nonfinite", 1, math.inf, 0), ("failed", 1, None, 0), ("perfect", 10, 10, 1)]
        items = [{"id": name, "target": target, "metadata": {"inference_type": "DS", "video_type": "S2MC"}}
                 for name, target, _, _ in values]
        result = quantiphy.score(items, [x[2] for x in values], {})
        self.assertEqual([r["mra"] for r in result["samples"]], [x[3] for x in values])
        self.assertEqual(result["official"]["invalid_percentage"], 37.5)
        self.assertIsNone(result["official"]["mra_average"])

    def test_full_question_units_and_equal_category_weights(self):
        with (Path(__file__).parent / "fixtures/quantiphy_validation.csv").open(newline="") as stream:
            source = list(csv.DictReader(stream))
        samples, predictions, units = [], [], []
        for row in source:
            sample = {"id": row[""], "messages": quantiphy.build_messages(row, []),
                      "target": float(row["ground_truth_posterior"]), "metadata": row}
            samples.append(sample)
            units.append(quantiphy.requested_unit(sample))
            predictions.append(sample["target"] if row["inference_type"][0] == "S" else 0)
        self.assertEqual(units.count(None), 4)
        self.assertEqual(units.count("m/s2") + units.count("cm/s2"), 12)
        self.assertEqual(quantiphy.score(samples, predictions, {})["official"]["mra_average"], 0.5)

    def test_extracts_uniform_frames_with_endpoints_and_keeps_short_clips(self):
        import cv2

        expected = [0, 28, 57, 85, 114, 142, 171, 199, 228, 256, 285, 313, 342, 370, 399, 427]
        for total, indices in ((428, expected), (5, list(range(5)))):
            with self.subTest(total=total), tempfile.TemporaryDirectory() as directory:
                with patch("cv2.VideoCapture") as capture, patch("cv2.imwrite", return_value=True):
                    video = capture.return_value
                    video.get.return_value = total
                    video.read.return_value = (True, None)
                    paths = quantiphy.extract_uniform_frames("video.mp4", Path(directory), 16)
                self.assertEqual([call.args for call in video.set.call_args_list],
                                 [(cv2.CAP_PROP_POS_FRAMES, index) for index in indices])
                self.assertEqual([path.stem for path in paths], [f"{index:06d}" for index in indices])

    def test_original_prompt_uses_depth_only_for_3d_and_keeps_frame_order(self):
        row = {"video_type": "S2MC", "ground_truth_prior": "ruler calibre = 1 cm",
               "depth_info": "SECRET_DEPTH", "question": "What is the length?"}
        messages = quantiphy.build_messages(row, ["one.jpg", "two.jpg", "three.jpg"])
        blocks = messages[1]["content"]
        self.assertEqual([block["path"] for block in blocks[:-1]], ["one.jpg", "two.jpg", "three.jpg"])
        self.assertNotIn("SECRET_DEPTH", blocks[-1]["text"])
        row["video_type"] = "V3SX"
        self.assertIn("SECRET_DEPTH", quantiphy.build_messages(row, ["one.jpg"])[1]["content"][-1]["text"])

    def test_nan_retry_is_five_total_and_zero_stops(self):
        sample = sample_with_question("Length in cm?")

        class StubModel:
            def __init__(self, reply):
                self.reply = reply
                self.calls = 0

            def generate(self, messages, generation):
                self.calls += 1
                return self.reply

        invalid_model = StubModel("cannot estimate")
        self.assertIsNone(quantiphy.predict(sample, invalid_model, {"generation": {}}))
        self.assertEqual(invalid_model.calls, 5)
        zero_model = StubModel("0 cm")
        self.assertEqual(quantiphy.predict(sample, zero_model, {"generation": {}}), 0.0)
        self.assertEqual(zero_model.calls, 1)

    def test_batched_retries_only_repeat_unparsed_answers(self):
        model = Mock()
        model.generate_batch.side_effect = [["?", "0", "?"], ["?", "2"]]
        model.generate.return_value = "?"
        samples = [sample_with_question(f"Question {i} in meters?") for i in range(3)]
        answers = quantiphy.predict_batch(samples, model, {"generation": {}})
        self.assertEqual(answers, [None, 0, 2])
        self.assertEqual(model.generate_batch.call_args.args[0], [samples[i]["messages"] for i in (0, 2)])
        self.assertEqual([call.args[0] for call in model.generate.call_args_list], [samples[0]["messages"]] * 3)
