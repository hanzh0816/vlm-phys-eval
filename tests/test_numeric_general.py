"""Protocol regression against published scorer code and released example outputs."""

import csv
import io
import json
import math
import random
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from vlm_phys_eval.benchmarks import mme, mmmu, quantiphy

FIXTURES = Path(__file__).parent / "fixtures"
VENDOR = Path(quantiphy.__file__).parent.parent / "vendor"


def score_legacy_csv(predictions_path, ground_truth_path):
    """Re-score historical QuantiPhy tables with the released ID-to-GT mapping."""
    with Path(ground_truth_path).open(newline="", encoding="utf-8-sig") as stream:
        ground_truth = {row[next(iter(row))]: row for row in csv.DictReader(stream)}
    with Path(predictions_path).open(newline="", encoding="utf-8-sig") as stream:
        predicted = list(csv.DictReader(stream))
    samples, predictions = [], []
    for row in predicted:
        sample_id = str(int(float(row[next(iter(row))])))
        gt = ground_truth[sample_id]
        samples.append({"id": sample_id, "target": float(gt["ground_truth_posterior"]), "metadata": row})
        predictions.append(row["parsed_value"])
    return quantiphy.score(samples, predictions, {})


class QuantiPhyTests(unittest.TestCase):
    def test_published_parser_delimiters_units_and_absolute_value(self):
        examples = {
            "-2.5 m/s²": 2.5,
            "A length of 10 cm. Answer: -4.2 cm": 4.2,
            "1.2e-3 m": 0.0012,
            "Final Answer: 1 m/s^2": 2.0,  # Retain the released heuristic's unit-removal order.
            "No estimate is possible": None,
            "": None,
        }
        for response, expected in examples.items():
            parsed = quantiphy.parse_number(response)
            if expected is None:
                self.assertTrue(math.isnan(parsed))
            else:
                self.assertEqual(parsed, expected)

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
        sample = {"id": "q", "messages": [], "metadata": {}}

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
        samples = [{"messages": [i]} for i in range(3)]
        answers = quantiphy.predict_batch(samples, model, {"generation": {}})
        self.assertEqual(answers, [None, 0, 2])
        self.assertEqual(model.generate_batch.call_args.args[0], [[0], [2]])
        self.assertEqual([call.args[0] for call in model.generate.call_args_list], [[0]] * 3)

    def test_adapter_matches_unmodified_official_csv_evaluator(self):
        with (FIXTURES / "quantiphy_validation.csv").open(newline="") as stream:
            source = list(csv.DictReader(stream))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, outputs = root / "input", root / "output"
            inputs.mkdir()
            csv_path = inputs / "fixture.csv"
            fieldnames = list(source[0]) + ["parsed_value", "raw_response"]
            with csv_path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                for index, item in enumerate(source):
                    target = float(item["ground_truth_posterior"])
                    values = [target, -target, target * 1.25, target * 1.9, 0, "bad", ""]
                    writer.writerow({**item, "parsed_value": values[index % len(values)], "raw_response": ""})
            subprocess.run([sys.executable, str(FIXTURES / "quantiphy_evaluator.py"), str(inputs), str(outputs),
                            "--gt_file", str(FIXTURES / "quantiphy_validation.csv")], check=True, capture_output=True, text=True)
            with (outputs / "all_model_results.csv").open(newline="") as stream:
                official = next(csv.DictReader(stream))
            actual = score_legacy_csv(csv_path, FIXTURES / "quantiphy_validation.csv")["official"]
            for name, expected in official.items():
                if name == "model":
                    continue
                if expected == "":
                    self.assertIsNone(actual[name])
                else:
                    self.assertAlmostEqual(actual[name], float(expected), places=12)


class MMMUTests(unittest.TestCase):
    def test_prepare_reads_embedded_parquet_images_in_prompt_order(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image

        images = []
        for color in ((255, 0, 0), (0, 0, 255)):
            buffer = io.BytesIO()
            Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
            images.append({"bytes": buffer.getvalue(), "path": None})
        row = {"id": "validation_Accounting_1", "question_type": "multiple-choice",
               "question": "Compare <image 2> with <image 1>.", "options": "['same', 'different']",
               "answer": "B", "image_1": images[0], "image_2": images[1]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subject = root / "source" / "Accounting"
            subject.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([row]), subject / "validation-00000-of-00001.parquet")
            with patch.object(mmmu, "DOMAINS", {"Business": ["Accounting"]}):
                provenance = mmmu.prepare({"source_dir": str(subject.parent)}, root / "prepared")
            samples = [json.loads(line) for line in (root / "prepared" / "samples.jsonl").read_text().splitlines()]
            self.assertEqual(provenance["n"], 1)
            self.assertEqual(samples[0]["target"], "B")
            blocks = samples[0]["messages"][0]["content"]
            paths = [block["path"] for block in blocks if block["type"] == "image"]
            self.assertEqual([Image.open(path).getpixel((0, 0)) for path in paths], [(0, 0, 255), (255, 0, 0)])

    def test_prompt_matches_published_prompt_constructor(self):
        import yaml

        construct_prompt = runpy.run_path(str(FIXTURES / "mmmu_data.py"))["construct_prompt"]
        with (VENDOR / "mmmu_prompt.yaml").open() as stream:
            config = {key: value[0] for key, value in yaml.safe_load(stream).items()}
        for question_type in ("multiple-choice", "open"):
            row = {"id": "fixture", "question_type": question_type, "question": "Read <image 2> then <image 1>.",
                   "options": "['one', 'two']", "answer": "A"}
            prompt, choices = mmmu.build_prompt(row)
            self.assertEqual(prompt, construct_prompt(row, config)["final_input_prompt"])
            blocks = mmmu.interleave_images(prompt, {1: "one.png", 2: "two.png"})
            self.assertEqual([block["path"] for block in blocks if block["type"] == "image"], ["two.png", "one.png"])
            self.assertEqual(choices, {"A": "one", "B": "two"})

    def test_published_qwen_accounting_outputs_match_official_evaluate(self):
        from vlm_phys_eval.vendor.mmmu_eval import evaluate, parse_multi_choice_response, parse_open_response

        source = json.loads((FIXTURES / "mmmu_accounting_qwen_vl.json").read_text())
        samples, predictions, reference = [], [], []
        random.seed(0)
        for row in source:
            metadata = {"subject": "Accounting", "domain": "Business", "question_type": row["question_type"],
                        "all_choices": row.get("all_choices", []), "index2ans": row.get("index2ans", {})}
            samples.append({"id": row["id"], "target": row["answer"], "metadata": metadata})
            predictions.append(row["response"])
            parsed = parse_multi_choice_response(row["response"], row["all_choices"], row["index2ans"]) if row["question_type"] == "multiple-choice" else parse_open_response(row["response"])
            reference.append({**row, "parsed_pred": parsed})
        _, expected = evaluate(reference)
        random.seed(0)
        actual = mmmu.score(samples, predictions, {})
        self.assertAlmostEqual(actual["metrics"][0]["value"], expected["acc"] * 100)
        self.assertEqual(len(actual["samples"]), 30)

    def test_official_open_normalization_and_random_fallback(self):
        from vlm_phys_eval.vendor.mmmu_eval import eval_open, parse_multi_choice_response, parse_open_response

        self.assertTrue(eval_open("0.12", parse_open_response("Therefore the result is 0.1234.")))
        self.assertTrue(eval_open("1,234", parse_open_response("The answer is 1,234.")))
        random.seed(0)
        expected = random.choice(["A", "B", "C", "D"])
        random.seed(0)
        self.assertEqual(parse_multi_choice_response("unknown", ["A", "B", "C", "D"], {}), expected)
        self.assertEqual(parse_multi_choice_response("First (A), finally (C).", ["A", "B", "C", "D"], {}), "C")


class MMETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_directory = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(FIXTURES / "mme_eval_tool.zip") as archive:
            archive.extractall(cls.fixture_directory.name)
        cls.tool_dir = Path(cls.fixture_directory.name) / "eval_tool"
        cls.reference_calculator = runpy.run_path(str(cls.tool_dir / "calculation.py"))["calculate_metrics"]

    @classmethod
    def tearDownClass(cls):
        cls.fixture_directory.cleanup()

    def test_parser_preserves_first_four_characters_without_strip(self):
        official = self.reference_calculator()
        for answer in ("Yes", "no, not here", "yes indeed", "I say yes", "   yes", "none", "not sure"):
            self.assertEqual(mme.parse_answer(answer), official.parse_pred_ans(answer.lower()))
        self.assertEqual(mme.parse_answer("none"), "no")
        self.assertEqual(mme.parse_answer("   yes"), "other")

    def test_published_lavin_outputs_match_official_category_and_domain_scores(self):
        samples, predictions = [], []
        result_dir = self.tool_dir / "LaVIN"
        for domain, categories in mme.DOMAINS.items():
            for category in categories:
                for index, line in enumerate((result_dir / f"{category}.txt").read_text().splitlines(keepends=True)):
                    image, question, target, response = line.split("\t")
                    sample_id = f"{category}/{index}"
                    samples.append({"id": sample_id, "target": target.lower(),
                                    "metadata": {"category": category, "domain": domain, "image_id": f"{category}/{image}"}})
                    predictions.append(response)
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.reference_calculator().process_result(str(result_dir))
        actual = mme.score(samples, predictions, {})["official"]
        category_scores = re.findall(r"^[ \t]+(\w+)[ \t]+score:[ \t]+([0-9.]+)", stdout.getvalue(), re.MULTILINE)
        self.assertEqual(len(category_scores), 14)
        for category, expected in category_scores:
            self.assertAlmostEqual(actual[category]["score"], float(expected), places=10)
        totals = [float(value) for value in re.findall(r"total score:\s+([0-9.]+)", stdout.getvalue())]
        self.assertEqual(len(totals), 2)
        self.assertAlmostEqual(actual["Perception"], totals[0], places=10)
        self.assertAlmostEqual(actual["Cognition"], totals[1], places=10)
        self.assertEqual(len(samples), 2374)

    def test_acc_plus_keeps_two_questions_of_each_image_together(self):
        samples = [{"id": str(index), "target": target, "metadata": {"category": "existence", "image_id": image}}
                   for index, (image, target) in enumerate([("a", "yes"), ("b", "yes"), ("a", "no"), ("b", "no")])]
        predictions = ["yes", "yes", "no", "yes"]
        actual = mme.score(samples, predictions, {})["official"]["existence"]
        self.assertEqual(actual["acc"], 0.75)
        self.assertEqual(actual["acc_plus"], 0.5)
        self.assertEqual(actual["score"], 125)


if __name__ == "__main__":
    unittest.main()
