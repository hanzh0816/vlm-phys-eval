import io
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vlm_phys_eval.benchmarks import mmmu
from vlm_phys_eval.data import read_jsonl

FIXTURES = Path(__file__).parent / "fixtures"


class MMMUTests(unittest.TestCase):
    def test_prepare_interleaves_question_and_option_images_including_repeated_references(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image

        images = []
        for color in ((255, 0, 0), (0, 0, 255)):
            buffer = io.BytesIO()
            Image.new("RGB", (2, 2), color).save(buffer, format="PNG")
            images.append({"bytes": buffer.getvalue(), "path": None})
        row = {"id": "validation_Accounting_1", "question_type": "multiple-choice",
               "question": "Compare <image 2> with <image 1>.", "options": "['same as <image 2>', 'different']",
               "answer": "B", "image_1": images[0], "image_2": images[1], "explanation": "hidden rationale"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subject = root / "source" / "Accounting"
            subject.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([row]), subject / "validation-00000-of-00001.parquet")
            with patch.object(mmmu, "DOMAINS", {"Business": ["Accounting"]}):
                provenance = mmmu.prepare({"source_dir": str(subject.parent)}, root / "prepared")
            sample, = read_jsonl(root / "prepared" / "samples.jsonl")
            self.assertEqual(provenance["n"], 1)
            self.assertEqual(sample["target"], "B")
            self.assertNotIn(row["explanation"], json.dumps(sample["messages"]))
            blocks = sample["messages"][0]["content"]
            self.assertEqual([b["type"] for b in blocks], ["text", "image", "text", "image", "text", "image", "text"])
            colors = []
            for block in blocks:
                if block["type"] == "image":
                    with Image.open(block["path"]) as image:
                        colors.append(image.getpixel((0, 0)))
            self.assertEqual(colors, [(0, 0, 255), (255, 0, 0), (0, 0, 255)])

    def test_prompt_matches_published_prompt_constructor(self):
        construct_prompt = runpy.run_path(str(FIXTURES / "mmmu_data.py"))["construct_prompt"]
        config = {key: value[0] for key, value in mmmu.PROMPT_FORMATS.items()}
        for question_type in ("multiple-choice", "open"):
            row = {"id": "fixture", "question_type": question_type, "question": "Read <image 2> then <image 1>.",
                   "options": "['one', 'two']", "answer": "A"}
            prompt, choices = mmmu.build_prompt(row)
            self.assertEqual(prompt, construct_prompt(row, config)["final_input_prompt"])
            blocks = mmmu.interleave_images(prompt, {1: "one.png", 2: "two.png"})
            self.assertEqual([block["path"] for block in blocks if block["type"] == "image"], ["two.png", "one.png"])
            self.assertEqual(choices, {"A": "one", "B": "two"})

    def test_published_accounting_answers_and_no_random_credit(self):
        source = json.loads((FIXTURES / "mmmu_accounting_qwen_vl.json").read_text())
        samples = [{"id": row["id"], "target": row["answer"],
                    "metadata": {"subject": "Accounting", "domain": "Business", "question_type": "multiple-choice",
                                 "index2ans": row["index2ans"]}} for row in source]
        result = mmmu.score(samples, [row["response"] for row in source], {})
        self.assertEqual(len(result["samples"]), 30)
        self.assertEqual(result["samples"][1]["parsed_prediction"], "D")
        self.assertFalse(result["samples"][1]["correct"])
        self.assertTrue(result["samples"][2]["correct"])
        invalid = mmmu.score(samples, ["I don't know"] * len(samples), {})
        self.assertEqual(invalid["metrics"][0]["value"], 0.0)
        self.assertEqual(next(m["value"] for m in invalid["metrics"] if m["name"] == "unparsed_count"), 30)
        self.assertTrue(all(row["parsed_prediction"] is None for row in invalid["samples"]))

    def test_identical_options_are_equivalent(self):
        sample = {"id": "electronics", "target": "C", "metadata": {
            "subject": "Electronics", "domain": "Tech", "question_type": "multiple-choice",
            "index2ans": {"A": "x+1", "B": "x+2", "C": "x+1"},
        }}
        rows = mmmu.score([sample] * 4, ["A", "C", "x+1", "B"], {})["samples"]
        self.assertEqual([r["correct"] for r in rows], [True, True, True, False])

    def test_open_answers_compare_the_complete_conclusion(self):
        examples = [
            ("0.12", "Therefore the result is 0.1200.", True),
            ("0.001", "0.004", False),
            ("0.001", "1e-3", True),
            ("3", "1e-3", False),
            ("-3", "1e-3", False),
            ("1,234", "The answer is 1234.", True),
            ("527.89", "$527.890", True),
            ("-141", "−141°", True),
            ("0.963", "96.3%", True),
            ("5 cm", "5 kg", False),
            ("5 cm", "5.0 cm", True),
            ("5 Ω", "5 ohms", True),
            ("1/64", r"\boxed{\frac{1}{64}}", True),
            ("0.963", "0.963%", False),
            ("1234", "1,2,3,4", False),
            ("1/64", "0.015625", True),
            ("1/64", r"$\frac{1}{64}$", True),
            ("1", "1/0", False),
            ("8", "Either 8 or 9", False),
            ("8", "Answer: 8, 11, 9", False),
            ("8", "The first result is 8.\nFinal answer: 7.", False),
            ("7", "The first result is 8.\nFinal answer: 7.", True),
            ("Transformation", "Transformations", False),
            ("Transformation", "not a transformation", False),
            ("Transformation", "The answer is **TRANSFORMATION**.", True),
            ("A", "A different answer", False),
            ("A", "a", True),
            ("A", "", False),
            ("['Tampa', 'Florida']", "Florida", True),
            ("['Tampa', 'Florida']", "Florid", False),
            ("['$MgS$', 'MgS']", "MgS", True),
            ("['24/7', '3.429']", "3.429", True),
            (["24/7", "3.429"], "24/7", True),
        ]
        for target, prediction, correct in examples:
            with self.subTest(target=target, prediction=prediction):
                sample = {"id": "example", "target": target,
                          "metadata": {"subject": "Math", "domain": "Science", "question_type": "open"}}
                row = mmmu.score([sample], [prediction], {})["samples"][0]
                self.assertEqual(row["correct"], correct)

    def test_subject_domain_and_type_use_each_question_once(self):
        samples = [
            {"id": "1", "target": "A", "metadata": {"subject": "Math", "domain": "Science",
             "question_type": "multiple-choice", "index2ans": {"A": "circle", "B": "square"}}},
            {"id": "2", "target": "8", "metadata": {"subject": "Math", "domain": "Science", "question_type": "open"}},
            {"id": "3", "target": "9", "metadata": {"subject": "Art", "domain": "Art and Design", "question_type": "open"}},
        ]
        result = mmmu.score(samples, ["A", "9", "9"], {})
        scores = {m["group"]: (m["n"], m["value"]) for m in result["metrics"] if m["name"] == "accuracy"}
        self.assertEqual(scores["overall"], (3, 200 / 3))
        self.assertEqual(scores["domain/Science"], (2, 50.0))
        self.assertEqual(scores["subject/Art"], (1, 100.0))
        self.assertEqual(scores["question_type/open"], (2, 50.0))
