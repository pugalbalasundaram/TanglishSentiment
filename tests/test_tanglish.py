import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from tanglish import classify, classify_batch  # noqa: E402


class TestClassify(unittest.TestCase):
    def test_positive_tanglish(self):
        self.assertEqual(classify("padam semma nalla iruku")["label"], "positive")

    def test_negative_tanglish(self):
        self.assertEqual(classify("sappa padam, mokka, waste")["label"], "negative")

    def test_neutral(self):
        r = classify("meeting naalaikku 3 manikku")
        self.assertEqual(r["label"], "neutral")
        self.assertEqual(r["score"], 0.0)

    def test_postposed_negation(self):
        # "nalla illa" = not good
        self.assertEqual(classify("padam nalla illa")["label"], "negative")

    def test_preposed_negation(self):
        self.assertEqual(classify("this is not good")["label"], "negative")

    def test_intensifier_amplifies(self):
        plain = classify("kashtam")["score"]
        strong = classify("romba kashtam")["score"]
        self.assertLess(strong, plain)

    def test_diminisher_reduces(self):
        self.assertLess(abs(classify("konjam kashtam")["score"]),
                        abs(classify("kashtam")["score"]))

    def test_elongated_letters(self):
        self.assertEqual(classify("superrrrr padam")["label"], "positive")

    def test_emoji(self):
        self.assertEqual(classify("semma 🔥🔥")["label"], "positive")

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            classify("   ")

    def test_contributions_explain_score(self):
        r = classify("nalla padam, super acting")
        self.assertTrue(r["contributions"])
        self.assertAlmostEqual(sum(c["applied"] for c in r["contributions"]),
                               r["score"], places=1)


class TestBatchAndSamples(unittest.TestCase):
    def test_batch_summary(self):
        batch = classify_batch(["super nalla", "mokka waste", "train 6 manikku"])
        self.assertEqual(batch["total"], 3)
        self.assertEqual(batch["summary"],
                         {"positive": 1, "negative": 1, "neutral": 1})

    def test_sample_dataset_accuracy(self):
        samples = json.loads(
            (Path(__file__).parent.parent / "examples" / "samples.json")
            .read_text(encoding="utf-8"))
        correct = sum(classify(s["text"])["label"] == s["label"] for s in samples)
        self.assertGreaterEqual(correct / len(samples), 0.9,
                                f"only {correct}/{len(samples)} samples correct")


if __name__ == "__main__":
    unittest.main()
