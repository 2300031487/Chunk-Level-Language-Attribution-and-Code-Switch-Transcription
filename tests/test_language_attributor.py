from __future__ import annotations

import copy
import unittest

from src.language_attributor import (
    annotate_transcription,
    attribute_word_language,
    validate_attribution,
)


class LanguageAttributorTests(unittest.TestCase):
    def test_script_based_word_labels(self) -> None:
        examples = {
            "आज": "hi",
            "हम": "hi",
            "Machine": "en",
            "Learning": "en",
            "123": "other",
            "&": "other",
            "Machine,": "en",
            "आज,": "hi",
            "123.45": "other",
            "": "other",
        }

        for word, expected in examples.items():
            with self.subTest(word=word):
                self.assertEqual(attribute_word_language(word), expected)

    def test_mixed_script_majority_and_ambiguous_tokens(self) -> None:
        self.assertEqual(attribute_word_language("abcदे"), "en")
        self.assertEqual(attribute_word_language("abदे"), "other")
        self.assertEqual(attribute_word_language("gnu/लिनक्स"), "hi")

    def test_annotate_transcription_adds_labels_and_stats(self) -> None:
        baseline = {
            "metadata": {"model": "base"},
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 2.0,
                    "text": "आज Machine 123",
                    "words": [
                        {"word": "आज", "start": 0.0, "end": 0.5, "probability": 0.9},
                        {"word": "Machine", "start": 0.5, "end": 1.2, "probability": 0.8},
                        {"word": "123", "start": 1.2, "end": 1.5, "probability": 0.7},
                    ],
                }
            ],
        }
        original = copy.deepcopy(baseline)

        annotated = annotate_transcription(baseline)
        stats = annotated["language_attribution"]["stats"]

        self.assertEqual([word["language"] for word in annotated["segments"][0]["words"]], ["hi", "en", "other"])
        self.assertEqual(stats["total_words"], 3)
        self.assertEqual(stats["hi_words"], 1)
        self.assertEqual(stats["en_words"], 1)
        self.assertEqual(stats["other_words"], 1)
        self.assertEqual(stats["min_word_probability"], 0.7)
        self.assertEqual(stats["max_word_probability"], 0.9)
        self.assertAlmostEqual(stats["mean_word_probability"], 0.8)
        self.assertEqual(baseline, original)

    def test_validation_preserves_counts_timestamps_and_probability(self) -> None:
        baseline = {
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 1.0,
                    "words": [{"word": "हम", "start": 0.0, "end": 1.0, "probability": 0.5}],
                }
            ]
        }

        annotated = annotate_transcription(baseline)

        self.assertEqual(validate_attribution(baseline, annotated), [])
        self.assertEqual(len(baseline["segments"]), len(annotated["segments"]))
        self.assertEqual(len(baseline["segments"][0]["words"]), len(annotated["segments"][0]["words"]))
        self.assertEqual(baseline["segments"][0]["words"][0]["start"], annotated["segments"][0]["words"][0]["start"])
        self.assertEqual(baseline["segments"][0]["words"][0]["end"], annotated["segments"][0]["words"][0]["end"])
        self.assertEqual(
            baseline["segments"][0]["words"][0]["probability"],
            annotated["segments"][0]["words"][0]["probability"],
        )


if __name__ == "__main__":
    unittest.main()

