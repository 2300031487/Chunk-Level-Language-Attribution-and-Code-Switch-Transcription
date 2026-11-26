from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.language_attribution import (
    aggregate_metrics,
    attribute_tokens,
    compare_with_stage3_1,
    english_transliteration_match,
    is_english_lexicon_match,
    is_hindi_lexicon_match,
    run_analysis,
)
from src.stage3_analysis import classify_script


class LanguageAttributionTests(unittest.TestCase):
    def test_devanagari_script_detection(self) -> None:
        self.assertEqual(classify_script("में"), "hi")

    def test_latin_script_detection(self) -> None:
        self.assertEqual(classify_script("slide"), "en")

    def test_english_lexical_match(self) -> None:
        self.assertTrue(is_english_lexicon_match("slide"))

    def test_hindi_lexical_match(self) -> None:
        self.assertTrue(is_hindi_lexicon_match("में"))

    def test_transliteration_match(self) -> None:
        self.assertEqual(english_transliteration_match("स्लाइड"), "slide")

    def test_technical_term_detection(self) -> None:
        token = attribute_tokens("Linux")[0]

        self.assertEqual(token["language"], "en")
        self.assertIn("technical_term", token["evidence"])
        self.assertIn("proper_noun_or_technical_term", token["evidence"])

    def test_score_calculation_for_devanagari_transliterated_english(self) -> None:
        token = attribute_tokens("स्लाइड")[0]

        self.assertEqual(token["script"], "hi")
        self.assertEqual(token["language"], "en")
        self.assertGreater(token["en_score"], token["hi_score"])
        self.assertIn("english_transliteration_match", token["evidence"])

    def test_ambiguity_handling(self) -> None:
        token = attribute_tokens("is")[0]

        self.assertTrue(token["ambiguous"])
        self.assertLess(token["attribution_confidence"], 0.99)

    def test_confidence_calculation(self) -> None:
        token = attribute_tokens("slide")[0]

        self.assertGreaterEqual(token["attribution_confidence"], 0.45)
        self.assertIn(token["confidence_band"], {"high", "medium", "low"})

    def test_context_support(self) -> None:
        tokens = attribute_tokens("slide master डिजाइन")
        design = tokens[2]

        self.assertGreater(design["context_en_support"], 0)
        self.assertIn("context_en_support", design["evidence"])

    def test_final_language_decision_hindi(self) -> None:
        token = attribute_tokens("में")[0]

        self.assertEqual(token["language"], "hi")
        self.assertIn("hindi_lexicon", token["evidence"])

    def test_other_token_handling(self) -> None:
        token = attribute_tokens("123")[0]

        self.assertEqual(token["language"], "other")
        self.assertIn("other_token", token["evidence"])

    def test_stage3_1_comparison(self) -> None:
        segment_attributions = [
            {
                "utt_id": "utt1",
                "reference": "",
                "prediction": "स्लाइड",
                "tokens": attribute_tokens("स्लाइड"),
            }
        ]

        comparison = compare_with_stage3_1(segment_attributions)

        self.assertEqual(comparison["changed_hi_to_en"], 1)
        self.assertEqual(comparison["devanagari_script_tokens_attributed_english"], 1)

    def test_deterministic_output(self) -> None:
        first = attribute_tokens("इस slide में")
        second = attribute_tokens("इस slide में")

        self.assertEqual(first, second)

    def test_no_qwen_dependency(self) -> None:
        self.assertNotIn("qwen_asr", sys.modules)

    def test_output_schema(self) -> None:
        token = attribute_tokens("slide")[0]
        required = {
            "token",
            "normalized_token",
            "position",
            "script",
            "hi_score",
            "en_score",
            "other_score",
            "language",
            "attribution_confidence",
            "evidence",
            "ambiguous",
            "previous_tokens",
            "next_tokens",
        }

        self.assertTrue(required.issubset(token))

    def test_aggregate_schema(self) -> None:
        segments = [
            {
                "utt_id": "utt1",
                "reference": "",
                "prediction": "इस slide में",
                "tokens": attribute_tokens("इस slide में"),
            }
        ]

        aggregate = aggregate_metrics(segments)

        self.assertEqual(aggregate["segments_analyzed"], 1)
        self.assertEqual(aggregate["total_tokens"], 3)
        self.assertIn("script_language_counts", aggregate)

    def test_run_analysis_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "segment_results.json"
            output_dir = temp_path / "stage3_2"
            input_path.write_text(
                json.dumps(
                    [
                        {
                            "utt_id": "utt1",
                            "reference": "इस slide में",
                            "prediction": "इस slide में",
                            "status": "success",
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            aggregate = run_analysis(input_path, output_dir)

            self.assertEqual(aggregate["segments_analyzed"], 1)
            self.assertTrue((output_dir / "segment_attributions.json").exists())
            self.assertTrue((output_dir / "aggregate_metrics.json").exists())
            self.assertTrue((output_dir / "comparison_with_stage3_1.json").exists())
            self.assertTrue((output_dir / "representative_examples.json").exists())
            self.assertTrue((output_dir / "summary.txt").exists())


if __name__ == "__main__":
    unittest.main()
