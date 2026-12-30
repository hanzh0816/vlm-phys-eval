import unittest

from vlm_phys_eval.benchmarks import mme


def question(image, target, category="existence"):
    return {"id": f"{category}/{image}/{target}", "target": target,
            "metadata": {"category": category, "image_id": f"{category}/{image}"}}


class MMETests(unittest.TestCase):
    def test_clear_yes_no_answers_and_abstentions(self):
        for response, expected in [
            ("   yEs", "yes"), ("**NO**.", "no"), ("Yes, there is.", "yes"),
            ("I say yes.", "yes"), ("yes indeed", "yes"), ("no because it is green", "no"),
            ("No. It is blue.", "no"), ("The answer is Yes.", "yes"),
            ("<think>yes</think>Final answer: no", "no"),
            ("none", "other"), ("not sure", "other"), ("yesterday", "other"),
            ("not yes", "other"), ("yes/no", "other"), ("", "other"),
        ]:
            with self.subTest(response=response):
                self.assertEqual(mme.parse_answer(response), expected)

    def test_pairs_are_grouped_by_image_even_when_interleaved(self):
        samples = [question("a", "yes"), question("b", "yes"), question("a", "no"), question("b", "no")]
        result = mme.score(samples, ["yes", "yes", "no", "yes"], {})
        actual = result["official"]["existence"]
        self.assertEqual((actual["acc"], actual["acc_plus"], actual["score"]), (0.75, 0.5, 125))
        self.assertEqual([m["n"] for m in result["metrics"][:3]], [4, 2, 4])

    def test_unparsed_positive_counts_as_a_miss_in_recall(self):
        samples = [question("a", "yes"), question("a", "no"), question("b", "yes"), question("b", "no")]
        result = mme.score(samples, ["yes", "no", "unsure", "no"], {})
        actual = result["official"]["existence"]
        self.assertEqual((actual["precision"], actual["recall"]), (1, 0.5))
        self.assertEqual((actual["TP"], actual["TN"], actual["other_num"]), (1, 2, 1))
        self.assertEqual(actual["score"], 125)

    def test_partial_images_only_count_in_question_accuracy(self):
        samples = [question("a", "yes"), question("a", "no"), question("b", "yes")]
        result = mme.score(samples, ["yes", "no", "no"], {})
        actual = result["official"]["existence"]
        self.assertEqual((actual["acc"], actual["acc_plus"]), (2 / 3, 1))
        self.assertEqual(result["metrics"][1]["n"], 1)
        single = mme.score(samples[:1], ["yes"], {})["official"]
        self.assertEqual(single["existence"]["acc"], 1)
        self.assertIsNone(single["existence"]["acc_plus"])
        self.assertIsNone(single["Perception"])
        self.assertIsNone(single["Cognition"])

    def test_all_fourteen_perfect_categories_produce_the_two_domain_maxima(self):
        samples = [question("image", target, category) for categories in mme.DOMAINS.values()
                   for category in categories for target in ("yes", "no")]
        result = mme.score(samples, [s["target"] for s in samples], {})
        self.assertEqual(result["official"]["Perception"], 2000)
        self.assertEqual(result["official"]["Cognition"], 800)
        self.assertEqual(len(result["metrics"]), 44)
