from __future__ import annotations

import unittest

from src.asr_evaluator import (
    edit_operations,
    evaluate_transcript,
    normalize_for_asr_eval,
    qualitative_analysis,
    script_token_counts,
    tokenize_for_wer,
)


class AsrEvaluatorTests(unittest.TestCase):
    def test_normalization_preserves_script_identity(self) -> None:
        self.assertEqual(normalize_for_asr_eval("लिबर ऑफिस!"), "लिबर ऑफिस")
        self.assertEqual(normalize_for_asr_eval("Libber Office!"), "libber office")
        self.assertNotEqual(normalize_for_asr_eval("लिबर ऑफिस"), normalize_for_asr_eval("Libber Office"))

    def test_tokenization_keeps_devanagari_and_latin_distinct(self) -> None:
        self.assertEqual(tokenize_for_wer("लिबर ऑफिस impress"), ["लिबर", "ऑफिस", "impress"])

    def test_evaluate_transcript_computes_wer_and_cer(self) -> None:
        metrics = evaluate_transcript("आज Machine Learning", "आज Machine")

        self.assertEqual(metrics["reference_word_count"], 3)
        self.assertEqual(metrics["prediction_word_count"], 2)
        self.assertEqual(metrics["word_deletions"], 1)
        self.assertEqual(metrics["word_insertions"], 0)
        self.assertEqual(metrics["word_substitutions"], 0)
        self.assertAlmostEqual(metrics["wer"], 1 / 3)
        self.assertGreater(metrics["cer"], 0)

    def test_edit_operations_counts_substitution_deletion_and_insertion(self) -> None:
        ops = edit_operations(["a", "b", "c"], ["a", "x", "c", "d"])

        self.assertEqual(ops["substitutions"], 1)
        self.assertEqual(ops["deletions"], 0)
        self.assertEqual(ops["insertions"], 1)

    def test_script_token_counts(self) -> None:
        counts = script_token_counts("आज Machine 123 gnu/लिनक्स")

        self.assertEqual(counts["hi"], 2)
        self.assertEqual(counts["latin"], 2)
        self.assertEqual(counts["other"], 1)
        self.assertEqual(counts["mixed"], 0)

    def test_qualitative_analysis_flags_english_normalization(self) -> None:
        analysis = qualitative_analysis("आपका स्वागत है slide", "we welcome you slide")

        self.assertTrue(analysis["hindi_appears_translated_or_normalized_to_english"])
        self.assertIn("slide", analysis["english_terms_preserved_sample"])


if __name__ == "__main__":
    unittest.main()
