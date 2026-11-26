from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.lexical_normalization import (
    CLASSIFICATIONS,
    compare_tokens,
    edit_distance,
    extract_cross_script_pairs,
    normalize_token,
    normalized_similarity,
    run_analysis,
    seed_lexicon_lookup,
    transliterate_token,
)
from src.stage3_analysis import classify_script


class LexicalNormalizationTests(unittest.TestCase):
    def test_normalize_token_preserves_script_identity(self) -> None:
        self.assertEqual(normalize_token(" Slide,"), "slide")
        self.assertEqual(normalize_token(" स्लाइड।"), "स्लाइड")

    def test_script_detection_reused_from_stage3(self) -> None:
        self.assertEqual(classify_script("स्लाइड"), "hi")
        self.assertEqual(classify_script("slide"), "en")
        self.assertEqual(classify_script("123"), "other")

    def test_transliteration_is_deterministic_and_latinized(self) -> None:
        first = transliterate_token("स्लाइड")
        second = transliterate_token("स्लाइड")

        self.assertEqual(first, second)
        self.assertTrue(first)
        self.assertTrue(all(ord(char) < 128 for char in first))

    def test_edit_distance_and_similarity(self) -> None:
        self.assertEqual(edit_distance("slide", "slide"), 0)
        self.assertEqual(edit_distance("slide", "slid"), 1)
        self.assertEqual(normalized_similarity("slide", "slide"), 1.0)
        self.assertEqual(normalized_similarity("slide", "xxxxx"), 0.0)

    def test_seed_matching_works_in_both_directions(self) -> None:
        self.assertTrue(seed_lexicon_lookup("slide", "स्लाइड"))
        self.assertTrue(seed_lexicon_lookup("स्लाइड", "slide"))
        self.assertFalse(seed_lexicon_lookup("window", "स्लाइड"))

    def test_seed_pair_classifies_as_likely_same_item(self) -> None:
        result = compare_tokens("slide", "स्लाइड", "en", "hi")

        self.assertTrue(result["seed_lexicon_match"])
        self.assertEqual(result["classification"], "likely_same_lexical_item")
        self.assertEqual(result["confidence"], 0.95)

    def test_low_similarity_pair_classifies_as_different(self) -> None:
        result = compare_tokens("window", "सीखेंगे", "en", "hi", use_seed_lexicon=False)

        self.assertEqual(result["classification"], "different_lexical_item")

    def test_medium_similarity_pair_can_remain_uncertain_or_likely(self) -> None:
        result = compare_tokens("master", "मास्तर", "en", "hi", use_seed_lexicon=False)

        self.assertIn(result["classification"], CLASSIFICATIONS)
        self.assertNotEqual(result["classification"], "different_lexical_item")

    def test_extract_cross_script_pairs_reconstructs_full_alignment(self) -> None:
        segments = [
            {
                "utt_id": "utt1",
                "reference": "slide master सीखेंगे",
                "prediction": "स्लाइड master सीखेंगे",
            }
        ]

        pairs = extract_cross_script_pairs(segments)

        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["utt_id"], "utt1")
        self.assertEqual(pairs[0]["direction"], "en_to_hi")

    def test_run_analysis_writes_expected_schema(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "segment_analysis.json"
            output_dir = temp_path / "stage3_2a"
            input_path.write_text(
                json.dumps(
                    [
                        {
                            "utt_id": "utt1",
                            "reference": "slide master",
                            "prediction": "स्लाइड master",
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            aggregate = run_analysis(input_path, output_dir)

            self.assertEqual(aggregate["total_cross_script_substitutions"], 1)
            self.assertTrue((output_dir / "cross_script_pairs.json").exists())
            self.assertTrue((output_dir / "aggregate_metrics.json").exists())
            self.assertTrue((output_dir / "direction_breakdown.json").exists())
            self.assertTrue((output_dir / "representative_examples.json").exists())
            self.assertTrue((output_dir / "seed_lexicon.json").exists())
            pairs = json.loads((output_dir / "cross_script_pairs.json").read_text(encoding="utf-8"))
            required = {
                "utt_id",
                "reference_token",
                "prediction_token",
                "normalized_reference",
                "normalized_prediction",
                "transliterated_reference",
                "transliterated_prediction",
                "character_similarity",
                "edit_distance",
                "normalized_similarity",
                "seed_lexicon_match",
                "classification",
                "confidence",
                "lexical_similarity_score",
                "reason",
            }
            self.assertTrue(required.issubset(pairs[0]))

    def test_no_qwen_dependency_imported(self) -> None:
        self.assertNotIn("qwen_asr", sys.modules)


if __name__ == "__main__":
    unittest.main()
