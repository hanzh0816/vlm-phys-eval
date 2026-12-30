import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from vlm_phys_eval.benchmarks import erqa, mindcube, paibench_u
from vlm_phys_eval.choice import parse_choice
from vlm_phys_eval.data import read_jsonl


def pai_row(**changes):
    row = {
        "question": "Which object moves?",
        "index2ans": {"D": "A book", "A": "A ball", "B": "A cup", "C": None},
        "answer": "D", "video_path": "videos/clips/one.mp4", "category": "motion",
        "subcategory": "object motion: first scenario",
    }
    row.update(changes)
    return row


def mind_row(**changes):
    # The published raw release uses relative image paths and unadorned question
    # text, and keeps these scoring/scaffold fields out of Raw-QA messages.
    row = {
        "id": "among_group002_q0_1_1",
        "category": ["perpendicular", "P-P", "meanwhile", "self"], "type": "0_frame",
        "meta_info": [["secret ground-truth object layout"]],
        "question": "Where did I move? A. Left B. Right C. Front D. Back",
        "images": ["other_all_image/among/group/front.jpg", "other_all_image/among/group/left.jpg"],
        "gt_answer": "C", "reasoning_chain": "secret reasoning", "grounded_cogmap": "secret map",
    }
    row.update(changes)
    return row


class ChoiceTests(unittest.TestCase):
    def test_explicit_or_unique_choices_only(self):
        options = {"A": "Left", "B": "A book", "C": "Right"}
        for response in ["b.", "B)", "(B)", "[B]", "Option B", "B. A book", "A book",
                         "I considered A.\nFinal answer: **B**", "The best answer is (B)",
                         "A. Left\n<Answer>My answer is B</Answer>", r"\boxed{B}",
                         "<think>Answer: A</think>B", "(B) is correct.", "B, because it moved."]:
            with self.subTest(response=response):
                self.assertEqual(parse_choice(response, options), "B")
        for response in ["", "Cannot decide", "AB.", "A car is moving.", "Not A.", "A is not correct",
                         "It could be (B)", "B or C", "(A) and (B)", "A. Left\nC. Right", "A. Right",
                         "The wrong option is B", "I doubt the correct option is B", "The wrong answer is A",
                         "B. A book\nFinal answer: D", "<answer>Unknown</answer>", "<think>B"]:
            with self.subTest(response=response):
                self.assertIsNone(parse_choice(response, options))
        self.assertIsNone(parse_choice(r"Not \boxed{B}", options))
        self.assertIsNone(parse_choice(r"\boxed{A} or B", options))
        self.assertEqual(parse_choice(r"\[\boxed{B}\]", options), "B")
        self.assertEqual(parse_choice("Answer: C. Right\n✅ Correct option: **C**", options), "C")
        self.assertIsNone(parse_choice("LEFT", {"A": "Left", "B": "left"}))
        self.assertEqual(parse_choice(".5", {"A": ".5", "B": "5"}), "A")

    def test_mmmu_genotypes_require_case_when_options_differ_only_in_case(self):
        options = {"A": "AA", "B": "Aa", "C": "Aa or AA", "D": "XAXA",
                   "E": "XAXa", "F": "XAXA or XAXa", "G": "XaXa"}
        for letter, genotype in options.items():
            self.assertEqual(parse_choice(genotype, options), letter)
            self.assertEqual(parse_choice(f"{letter}. {genotype}", options), letter)
        self.assertIsNone(parse_choice("D. XAXa", options))
        self.assertIsNone(parse_choice("xaxa", options))
        self.assertEqual(parse_choice("B", {"A": "B", "B": "A"}), "B")

    def test_math_operators_are_not_markdown(self):
        options = {"A": "s", "B": "s+", "C": "s*"}
        self.assertEqual(parse_choice("s*", options), "C")
        self.assertIsNone(parse_choice("A. s*", options))
        self.assertEqual(parse_choice("Therefore, the correct answer is:\n**(C) s***\n---", options), "C")

    def test_erqa_point_options_accept_labels_and_coordinates(self):
        for question, expected in [
            ("You have the following options. A: [638 481] B: [643 397] C: [453 562] D: [518 394]", "[643 397]"),
            ("Which point can be used to stir eggs? A) [633 567] B) [840 745] C) [715 223] D) [725 237]", "[840 745]"),
        ]:
            sample = {"id": "q", "target": "B", "metadata": {
                "question": question + " Please answer directly with the letter only.",
                "question_type": "point", "image_mode": "single",
            }}
            result = erqa.score([sample] * 4, ["B", expected, "B: " + expected, "A) " + expected], {})
            self.assertEqual([r["parsed_answer"] for r in result["samples"]], ["B", "B", "B", None])

    def test_erqa_letters_in_option_text(self):
        question = "Notes? Choices: A. F-sharp. B. E. C. F. D. D. Please answer directly."
        opts = erqa._choices({"metadata": {"question": question}})
        self.assertEqual(opts, {"A": "F-sharp.", "B": "E.", "C": "F.", "D": "D."})
        self.assertEqual(parse_choice("B. E", opts), "B")
        self.assertEqual(parse_choice("E", opts), "B")

    def test_erqa_choices_in_original_question(self):
        question = ("Visible? Choices: A. No. B. Yes. "
                    "Please answer directly with only the letter of the correct option and nothing else.")
        sample = {"id": "q", "target": "B", "metadata": {
            "question": question, "question_type": "spatial", "image_mode": "single",
        }}
        result = erqa.score([sample] * 4, ["Yes", "B. Yes.", "C", "A"], {})
        self.assertEqual([r["parsed_answer"] for r in result["samples"]], ["B", "B", None, "A"])
        self.assertEqual(result["metrics"][0]["value"], 50)
        self.assertEqual(result["metrics"][-1]["value"], 1)


class PAIBenchTests(unittest.TestCase):
    def test_official_prompt_and_video_protocol(self):
        sample = paibench_u.make_sample(pai_row(), 7, "/tmp/source")
        video, text = sample["messages"][0]["content"]
        self.assertEqual(sample["id"], "paibench_u/0007")
        self.assertEqual(video["sampling"], {"mode": "fps", "fps": 2.0, "min_frames": 4,
                                              "max_frames": 768, "frame_factor": 2, "uniform_cap": 32})
        self.assertEqual(video["min_pixels"], 200704)
        self.assertEqual(video["max_pixels"], 602112)
        self.assertEqual(video["total_pixels_budget"], 180633600)
        self.assertEqual(video["path"], "/tmp/source/videos/clips/one.mp4")
        self.assertEqual(text["text"],
                         "Which object moves?\nA. A ball\nB. A cup\nD. A book"
                         "\nOnly give the best option.\nBest option: (")
        self.assertEqual(sample["metadata"]["subcategory"], "object motion")

    def test_outer_labels_survive_embedded_labels(self):
        options = {"A": "B: Moving Down", "B": "A: Moving Up"}
        sample = paibench_u.make_sample(pai_row(index2ans=options, answer="B"), 0, "/tmp")
        self.assertEqual(paibench_u._choices(sample), options)
        self.assertEqual(parse_choice("B. A: Moving Up", options), "B")
        self.assertIsNone(parse_choice("A. A: Moving Up", options))

    def test_only_offered_choices_can_be_selected(self):
        sample = paibench_u.make_sample(pai_row(), 0, "/tmp/source")
        answers = ["D. A book", "a book", "D)", "C", "E", "Cannot determine"]
        result = paibench_u.score([sample] * len(answers), answers, {})
        self.assertEqual([r["parsed_answer"] for r in result["samples"]],
                         ["D", "D", "D", None, None, None])

    def test_category_aggregation_counts_invalid_responses_as_wrong(self):
        samples = [paibench_u.make_sample(pai_row(), 0, "/tmp/source"),
                   paibench_u.make_sample(pai_row(subcategory="object motion: second scenario"),
                                         1, "/tmp/source")]
        predictions = ["D. A book", "cannot determine"]
        result = paibench_u.score(samples, predictions, {})
        self.assertIsNone(result["samples"][1]["parsed_answer"])
        metrics = {(row["name"], row["group"]): row for row in result["metrics"]}
        self.assertEqual(metrics["accuracy", "subcategory/object motion"]["n"], 2)
        self.assertEqual(metrics["accuracy", "overall"]["value"], 50.0)
        self.assertEqual(metrics["unparsed_count", "overall"]["value"], 1)

    def test_prepare_reads_published_parquet_schema(self):
        import pyarrow as pa
        import pyarrow.parquet as parquet

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            (source / "data").mkdir(parents=True)
            # Published video_path already includes videos/ and is relative to
            # the snapshot root, not to the snapshot's videos directory.
            video = source / "videos/clips/one.mp4"
            video.parent.mkdir(parents=True)
            video.touch()
            parquet.write_table(pa.Table.from_pylist([pai_row()]),
                                source / "data/test-00000-of-00001.parquet")
            output = Path(directory) / "prepared"
            provenance = paibench_u.prepare({"source_dir": str(source)}, output)
            samples = read_jsonl(output / "samples.jsonl")
            self.assertEqual(provenance["n"], 1)
            self.assertEqual(samples[0]["target"], "D")
            self.assertEqual(samples[0]["metadata"]["subcategory_original"],
                             "object motion: first scenario")
            prepared_video = Path(samples[0]["messages"][0]["content"][0]["path"])
            self.assertEqual(prepared_video, video.resolve())
            self.assertTrue(prepared_video.is_file())


class MindCubeTests(unittest.TestCase):
    def test_raw_qa_uses_native_image_order_and_no_ground_truth(self):
        sample = mindcube.make_sample(mind_row(), "/tmp/mindcube")
        content = sample["messages"][0]["content"]
        self.assertEqual([block["type"] for block in content], ["image", "image", "text"])
        self.assertTrue(content[0]["path"].endswith("/front.jpg"))
        self.assertTrue(content[1]["path"].endswith("/left.jpg"))
        prompt = content[-1]["text"]
        self.assertTrue(prompt.startswith("[Task]\nYour task is to analyze the spatial arrangement"))
        self.assertIn("\n\n[Question]\nWhere did I move?", prompt)
        self.assertNotIn("secret", json.dumps(sample["messages"]))
        self.assertNotIn("gt_answer", json.dumps(sample["messages"]))

    def test_damaged_markup_requires_one_consistent_answer(self):
        choices = {"A": "Yes", "B": "No"}
        for text in ("<B. No</answer>", "<B. No>", "<B. No</B>"):
            self.assertEqual(parse_choice(text, choices), "B")
        for text in ("<B. Yes</B>", "<A. No</answer>", "<B. No</A>", "<B. No><A. Yes>"):
            self.assertIsNone(parse_choice(text, choices))

    def test_example_options_are_not_offered_choices(self):
        sample = mindcube.make_sample(mind_row(question="Where? A. Left B. Right", gt_answer="B"), "/tmp")
        predictions = ["A. Left\n<answer>B. Right</answer>", "Right", "Front", "C", "D. Behind"]
        result = mindcube.score([sample] * len(predictions), predictions, {})
        self.assertEqual([r["parsed_answer"] for r in result["samples"]], ["B", "B", None, None, None])

    def test_aroundnew_and_around_are_one_group(self):
        samples = [mindcube.make_sample(mind_row(id="aroundnew_scene_q0"), "/tmp/source"),
                   mindcube.make_sample(mind_row(id="around_scene_q1"), "/tmp/source")]
        predictions = ["<answer>C. Front</answer>", "unable to determine"]
        result = mindcube.score(samples, predictions, {})
        metrics = {(row["name"], row["group"]): row for row in result["metrics"]}
        self.assertEqual(metrics["accuracy", "question_type/around"]["n"], 2)
        self.assertEqual(metrics["accuracy", "question_type/around"]["value"], 50.0)
        self.assertEqual(metrics["unparsed_count", "overall"]["value"], 1)

    def test_official_zip_layout_and_full_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "snapshot"
            snapshot.mkdir()
            with zipfile.ZipFile(snapshot / "data.zip", "w") as archive:
                archive.writestr("data/raw/MindCube.jsonl", json.dumps(mind_row()) + "\n")
                archive.writestr("data/raw/MindCube_tinybench.jsonl",
                                 json.dumps(mind_row(id="rotation_tiny_q0")) + "\n")
            output = Path(directory) / "prepared"
            with patch.object(mindcube, "hf_snapshot", return_value=snapshot):
                provenance = mindcube.prepare({"subset": "full"}, output)
            samples = read_jsonl(output / "samples.jsonl")
            self.assertEqual([sample["id"] for sample in samples], ["among_group002_q0_1_1"])
            self.assertEqual(provenance["n"], 1)
            self.assertEqual(provenance["question_types"], {"among": 1})
            self.assertEqual(provenance["subset"], "full")
            self.assertTrue(samples[0]["messages"][0]["content"][0]["path"].startswith(
                str(output / "source/data/other_all_image")))

    def test_tiny_is_an_explicit_separate_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "data"
            (source / "raw").mkdir(parents=True)
            (source / "raw/MindCube.jsonl").write_text(json.dumps(mind_row()) + "\n")
            (source / "raw/MindCube_tinybench.jsonl").write_text(
                json.dumps(mind_row(id="rotation_tiny_q0")) + "\n")
            output = Path(directory) / "prepared"
            provenance = mindcube.prepare({"source_dir": str(source), "subset": "tiny"}, output)
            self.assertEqual(provenance["n"], 1)
            self.assertEqual(provenance["subset"], "tiny")
            self.assertEqual(read_jsonl(output / "samples.jsonl")[0]["id"], "rotation_tiny_q0")


if __name__ == "__main__":
    unittest.main()
