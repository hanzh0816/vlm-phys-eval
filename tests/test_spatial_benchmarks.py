import json
import random
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from vlm_phys_eval.benchmarks import mindcube, paibench_u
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

    def test_published_parser_and_random_fallback(self):
        parse = paibench_u.parse_multi_choice_response
        self.assertEqual(parse("D. A book"), "D")
        self.assertEqual(parse("The best answer is (B)"), "B")
        self.assertEqual(parse("I first considered A.\n\nFinal answer: C"), "C")
        random.seed(11)
        expected = random.choice(list("ABCDE"))
        random.seed(11)
        self.assertEqual(parse("cannot determine"), expected)

    def test_category_aggregation_and_fallback_status(self):
        samples = [paibench_u.make_sample(pai_row(), 0, "/tmp/source"),
                   paibench_u.make_sample(pai_row(subcategory="object motion: second scenario"),
                                         1, "/tmp/source")]
        predictions = ["D. A book", "cannot determine"]
        random.seed(0)  # Official fallback chooses D for this seed.
        result = paibench_u.score(samples, predictions, {"score_seed": 0})
        self.assertEqual(result["samples"][1]["parse_status"], "random_fallback")
        self.assertEqual(result["samples"][0]["parse_status"], "parsed")
        metrics = {(row["name"], row["group"]): row for row in result["metrics"]}
        self.assertEqual(metrics["accuracy", "subcategory/object motion"]["n"], 2)
        self.assertEqual(metrics["accuracy", "overall"]["value"], 100.0)
        self.assertEqual(metrics["random_fallback_count", "overall"]["value"], 1)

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

    def test_exact_official_answer_priority(self):
        parse = mindcube.extract_answer
        self.assertEqual(parse("A. Left\n<Answer>My answer is B</Answer>"), "A")
        self.assertEqual(parse("A. Left\nC. Front"), "C")
        self.assertEqual(parse("<Answer>My answer is B</Answer>"), "B")
        self.assertEqual(parse("<answer>C. Front</answer>"), "C")
        self.assertIsNone(parse("unable to determine"))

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
