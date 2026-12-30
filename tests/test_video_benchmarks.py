import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vlm_phys_eval.benchmarks import erqa, intphys2, lingoqa
from vlm_phys_eval.data import read_jsonl


class IntPhysProtocolTests(unittest.TestCase):
    def test_read_the_declared_answer_instead_of_incidental_words_or_digits(self):
        for text, prompt, expected in [
            ("No. Yesterday it looked possible.", 0, 0),
            ("The ball goes through the wall.\n**NO**", 0, 0),
            ("It looks odd. Final answer: YES.", 0, 1),
            ("It seems possible. No.", 0, 0),
            ("The object vanishes. Therefore, no.", 0, 0),
            ("YES", 2, 1), ("nothing unusual", 2, 2), ("yesterday", 2, 2),
            ("Yes or no", 2, 2), ("not yes", 2, 2),
            ("<think>yes</think>No", 2, 0), ("<think>yes", 2, 2),
            ("0 then 1", 1, 2), ("0.1", 1, 2), ("10", 1, 2), ("-1", 1, 2),
            ("frame 1", 1, 2), ("1.", 1, 1), ("(0)", 1, 0),
            (r"\boxed{0}", 1, 0), ("Frame 1 appears wrong. Final Answer: 0", 1, 0),
            ("yes", 1, 2), ("1", 0, 2),
        ]:
            with self.subTest(text=text):
                self.assertEqual(intphys2.parse_answer(text, prompt), expected)

    def test_every_prompt_and_repeat_has_distinct_request(self):
        class StubModel:
            def __init__(self):
                self.calls = []

            def generate(self, messages, generation):
                self.calls.append((messages, generation))
                return "Yes"

        model = StubModel()
        sample = {"id": "video", "target": 1, "metadata": {}, "messages": [{"role": "user", "content": []}]}
        result = intphys2.predict(sample, model, {"generation": {"max_new_tokens": 512}})
        self.assertEqual(len(result), 6)
        self.assertEqual([messages[0]["content"][0]["text"] for messages, _ in model.calls],
                         [prompt for prompt in intphys2.PROMPTS for _ in range(2)])

    def test_batched_trials_stay_with_their_video(self):
        model = Mock()
        model.generate_batch.side_effect = [[f"a{i}", f"b{i}"] for i in range(6)]
        samples = [{"messages": []}, {"messages": []}]
        a, b = intphys2.predict_batch(samples, model, {"generation": {}})
        self.assertEqual([trial["text"] for trial in a], [f"a{i}" for i in range(6)])
        self.assertEqual([trial["text"] for trial in b], [f"b{i}" for i in range(6)])
        self.assertEqual([(t["prompt"], t["repeat"]) for t in a], [(i, r) for i in range(3) for r in (1, 2)])

    def test_groups_average_the_same_trials_and_count_invalid_answers_as_wrong(self):
        samples = [
            {"id": "a", "target": 1, "metadata": {"property": "Permanence", "difficulty": "Easy", "camera": "FixedCamera"}},
            {"id": "b", "target": 1, "metadata": {"property": "Solidity", "difficulty": "Hard", "camera": "MovingCamera"}},
        ]
        predictions = [
            [{"prompt": 0, "repeat": 1, "text": "yes"}, {"prompt": 0, "repeat": 2, "text": "no"}],
            [{"prompt": 0, "repeat": 1, "text": "invalid"}, {"prompt": 0, "repeat": 2, "text": "yes"}],
        ]
        result = intphys2.score(samples, predictions, {})
        accuracy = {r["group"]: r["value"] for r in result["metrics"] if r["name"] == "accuracy"}
        self.assertEqual(accuracy["overall"], 50)
        self.assertEqual(accuracy["property/Permanence"], 50)
        self.assertEqual(accuracy["property/Solidity"], 50)
        self.assertEqual(accuracy["trial/p0/r1/property/Permanence"], 100)
        self.assertEqual(accuracy["trial/p0/r2/property/Permanence"], 0)
        invalid = next(row for row in result["metrics"] if row["name"] == "invalid" and row["group"] == "trial/p0/r1/overall")
        self.assertEqual(invalid["value"], 50)
        self.assertEqual(invalid["n"], 2)
        self.assertEqual([trial["text"] for trial in result["samples"][0]["trials"]], ["yes", "no"])
        self.assertNotIn("selected_trials", result)

    def test_headline_means_all_six_trials_with_video_denominator(self):
        samples = [{"id": "v", "target": 1,
                    "metadata": {"property": "Solidity", "difficulty": "Easy", "camera": "FixedCamera"}}]
        trials = [{"prompt": p, "repeat": r, "text": text} for p, answers in
                  enumerate([("yes", "no"), ("1", "1"), ("?", "no")]) for r, text in enumerate(answers, 1)]
        result = intphys2.score(samples, [trials], {})
        headline = next(row for row in result["metrics"] if row["group"] == "overall")
        self.assertEqual((headline["value"], headline["n"]), (50, 1))

    def test_notebook_unmapped_environment_stays_in_overall(self):
        sample = {"id": "unknown_env", "target": 1,
                  "metadata": {"property": "Permanence", "difficulty": None, "camera": "MovingCamera", "Difficulty": "Unknown"}}
        prediction = [{"prompt": 0, "repeat": 1, "text": "yes"}]
        result = intphys2.score([sample], [prediction], {})
        self.assertEqual(next(r["n"] for r in result["metrics"] if r["group"] == "overall"), 1)
        self.assertFalse(any("difficulty/" in row["group"] for row in result["metrics"]))


class ERQAProtocolTests(unittest.TestCase):
    def test_interleaving_uses_character_offsets_and_stable_order(self):
        content = erqa.interleave("ABCDEF", ["image2", "image0", "image1"], [4, 0, 2])
        self.assertEqual(content, [
            {"type": "image", "path": "image0"}, {"type": "text", "text": "AB"},
            {"type": "image", "path": "image1"}, {"type": "text", "text": "CD"},
            {"type": "image", "path": "image2"}, {"type": "text", "text": "EF"},
        ])
        equal = erqa.interleave("AB", ["one", "two"], [1, 1])
        self.assertEqual([block.get("path") for block in equal if block["type"] == "image"], ["one", "two"])

    def test_empty_indices_place_images_first(self):
        for indices in ([], [0, 0]):
            with self.subTest(indices=indices):
                content = erqa.interleave("Q", ["a", "b"], indices)
                self.assertEqual(content, [{"type": "image", "path": "a"},
                                           {"type": "image", "path": "b"},
                                           {"type": "text", "text": "Q"}])

    def test_offsets_at_and_after_question_end_keep_official_order(self):
        self.assertEqual(erqa.interleave("AB", ["end", "beyond"], [2, 4]), [
            {"type": "text", "text": "AB"}, {"type": "image", "path": "end"},
            {"type": "image", "path": "beyond"},
        ])
        self.assertEqual(erqa.interleave("AB", ["beyond"], [4]), [
            {"type": "image", "path": "beyond"}, {"type": "text", "text": "AB"},
        ])

    def test_erqa_explicit_answers_preserve_question_and_image_groups(self):
        metadata = {"question_type": "spatial", "image_mode": "single",
                    "question": "Which object? A. Ball B. Cube C. Cup D. Wood"}
        samples = [{"id": str(i), "target": "A", "metadata": metadata} for i in range(3)]
        predictions = [" A. ", "The answer is A.", "(A)"]
        result = erqa.score(samples, predictions, {})
        self.assertEqual([row["correct"] for row in result["samples"]], [True, True, True])
        self.assertEqual(result["metrics"][0]["value"], 100)
        self.assertEqual({row["group"] for row in result["metrics"]}, {"overall", "question_type/spatial", "image_mode/single"})


class LingoQAProtocolTests(unittest.TestCase):
    def _rows(self):
        return [
            {"question_id": "q1", "segment_id": "s", "question": "What Happens?", "answer": "Stops", "images": [f"images/val/s/{i}.jpg" for i in range(5)]},
            {"question_id": "q1", "segment_id": "s", "question": "What Happens?", "answer": "Brakes", "images": [f"images/val/s/{i}.jpg" for i in range(5)]},
            {"question_id": "q2", "segment_id": "s", "question": "Why?", "answer": "Red light", "images": [f"images/val/s/{i}.jpg" for i in range(5)]},
            {"question_id": "q2", "segment_id": "s", "question": "Why?", "answer": "Traffic signal", "images": [f"images/val/s/{i}.jpg" for i in range(5)]},
        ]

    def _samples(self):
        return lingoqa.samples_from_rows(self._rows(), "/data")

    def test_prepare_local_parquet_records_sources_without_downloading(self):
        import pyarrow as pa
        import pyarrow.parquet as parquet

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "evaluation"
            source.mkdir()
            parquet.write_table(pa.Table.from_pylist(self._rows()), source / "val.parquet")
            judge = Path(directory) / "local-judge"
            output = Path(directory) / "prepared"
            with patch.object(lingoqa, "hf_snapshot") as download:
                provenance = lingoqa.prepare({"source_dir": str(source), "judge": {"path": str(judge)}}, output)
            download.assert_not_called()
            self.assertEqual(provenance["source_dir"], str(source.resolve()))
            self.assertEqual(provenance["judge_path"], str(judge.resolve()))
            self.assertEqual(provenance["annotations_drive_id"], lingoqa.ANNOTATIONS_ID)
            self.assertEqual(provenance["judge_revision"], lingoqa.JUDGE_REVISION)
            self.assertEqual(provenance["n"], 2)
            self.assertEqual(read_jsonl(output / "samples.jsonl"),
                             lingoqa.samples_from_rows(self._rows(), source))

    def test_reference_rows_group_once_and_keep_ordered_frames(self):
        samples = self._samples()
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["target"], ["Stops", "Brakes"])
        content = samples[0]["messages"][0]["content"]
        self.assertEqual([Path(block["path"]).name for block in content[:5]], [f"{i}.jpg" for i in range(5)])
        self.assertEqual(content[-1], {"type": "text", "text": "What Happens?"})
        self.assertNotIn("Stops", str(samples[0]["messages"]))

    def test_judge_preprocess_leaves_question_case_unchanged(self):
        texts = lingoqa.judge_inputs("What Happens?", ["  STOPS\n", "BRAKES"],
                                     "<think>Driving fast</think>\nStops  ", "[CLS]")
        self.assertEqual(texts[0], "[CLS]\nQuestion: What Happens?\nAnswer: stops\nStudent: stops")
        self.assertEqual(len(texts), 2)

    def test_blank_and_reasoning_only_responses_cannot_receive_credit(self):
        samples = self._samples()
        predictions = [" \n", "<think>The car stops.</think>"]
        result = lingoqa.score_from_logits(samples, predictions, [[5.0, 2.0], [1.0, 3.0]])
        self.assertEqual(result["metrics"][0]["value"], 0)
        self.assertEqual(result["metrics"][0]["n"], 2)
        self.assertEqual([r["prediction"] for r in result["samples"]], predictions)

    def test_judge_batches_reference_pairs_and_short_final_batch(self):
        import torch

        transformers = Mock()
        tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
        tokenizer.cls_token = "[CLS]"
        tokenizer.return_value = {"input_ids": torch.tensor([1])}
        classifier = transformers.AutoModelForSequenceClassification.from_pretrained.return_value
        judge = classifier.eval.return_value.to.return_value
        judge.side_effect = [Mock(logits=torch.tensor([[-1.0], [1.0]] * 32)),
                             Mock(logits=torch.tensor([[0.0], [-1.0]]))]
        samples = (self._samples() * 17)[:33]
        config = {"judge": {"path": "judge", "device": "cpu"}}
        with patch.dict("sys.modules", transformers=transformers):
            result = lingoqa.score(samples, [str(i) for i in range(33)], config)
        self.assertEqual([len(call.args[0]) for call in tokenizer.call_args_list], [64, 2])
        self.assertEqual(tokenizer.call_args.kwargs["max_length"], 128)
        self.assertEqual(tokenizer.call_args.args[0],
                         lingoqa.judge_inputs("What Happens?", ["Stops", "Brakes"], "32", "[CLS]"))
        self.assertEqual(result["samples"][0]["reference_logits"], [-1.0, 1.0])
        self.assertEqual([row["correct"] for row in result["samples"]], [True] * 32 + [False])

    def test_max_logit_and_strict_positive_threshold(self):
        samples = self._samples()
        predictions = ["answer" for _ in samples]
        result = lingoqa.score_from_logits(samples, predictions, [[-5.0, 0.1], [-1.0, 0.0]])
        self.assertEqual(result["metrics"][0]["value"], 50)
        self.assertEqual(result["metrics"][0]["n"], 2)
        self.assertEqual([row["correct"] for row in result["samples"]], [True, False])
        self.assertEqual(result["samples"][0]["reference_logits"], [-5.0, 0.1])

    def test_sigmoid_stays_stable_for_large_magnitude_logits(self):
        samples = self._samples()
        predictions = ["answer" for _ in samples]
        result = lingoqa.score_from_logits(samples, predictions, [[-1000.0, -999.0], [999.0, 1000.0]])
        self.assertEqual([row["probability"] for row in result["samples"]], [0.0, 1.0])
        self.assertEqual([row["correct"] for row in result["samples"]], [False, True])


if __name__ == "__main__":
    unittest.main()
