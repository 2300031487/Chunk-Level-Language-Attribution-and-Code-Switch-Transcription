from __future__ import annotations

import unittest

from src.stage3_analysis import (
    aggregate_analysis,
    align_tokens,
    analyze_segment,
    classify_alignment_item,
    classify_script,
    confusion_matrix,
    is_transliteration_equivalent,
    representative_examples,
    script_transitions,
    tokenize,
)


class Stage3AnalysisTests(unittest.TestCase):
    def test_script_detection(self) -> None:
        self.assertEqual(classify_script("लिबर"), "hi")
        self.assertEqual(classify_script("slide"), "en")
        self.assertEqual(classify_script("slideस्लाइड"), "mixed")
        self.assertEqual(classify_script("123"), "other")

    def test_tokenization(self) -> None:
        self.assertEqual(tokenize("लिबर ऑफिस impress, slide!"), ["लिबर", "ऑफिस", "impress", ",", "slide", "!"])

    def test_script_transition_detection(self) -> None:
        self.assertEqual(script_transitions(["लिबर", "impress", "पर", "slide"]), 3)

    def test_alignment_parsing(self) -> None:
        alignment = align_tokens(["स्लाइड", "करें"], ["slide", "करें"])

        self.assertEqual(alignment[0]["operation"], "substitution")
        self.assertEqual(alignment[0]["reference_script"], "hi")
        self.assertEqual(alignment[0]["prediction_script"], "en")
        self.assertEqual(alignment[1]["operation"], "equal")

    def test_substitution_classification_cross_and_same_script(self) -> None:
        cross = align_tokens(["स्लाइड"], ["slide"])[0]
        same = align_tokens(["करें"], ["करे"])[0]

        self.assertIn("cross_script_substitution", classify_alignment_item(cross))
        self.assertIn("same_script_substitution", classify_alignment_item(same))

    def test_deletion_and_insertion_classification(self) -> None:
        deletion = align_tokens(["slide"], [])[0]
        insertion = align_tokens([], ["स्लाइड"])[0]

        self.assertIn("English_token_deletion", classify_alignment_item(deletion))
        self.assertIn("Hindi_token_insertion", classify_alignment_item(insertion))

    def test_transliteration_diagnostic(self) -> None:
        self.assertTrue(is_transliteration_equivalent("slide", "स्लाइड"))
        self.assertTrue(is_transliteration_equivalent("डिजाइन", "design"))
        self.assertFalse(is_transliteration_equivalent("करे", "slide"))

    def test_analyze_segment_schema(self) -> None:
        result = analyze_segment({"utt_id": "utt", "reference": "स्लाइड insert करें", "prediction": "slide insert करें"})

        self.assertEqual(result["utt_id"], "utt")
        self.assertIn("reference_script_counts", result)
        self.assertEqual(result["cross_script_substitutions"], 1)
        self.assertEqual(result["alignment_statistics"]["equal"], 2)

    def test_aggregate_metric_calculation(self) -> None:
        segments = [
            analyze_segment({"utt_id": "a", "reference": "स्लाइड insert", "prediction": "slide insert"}),
            analyze_segment({"utt_id": "b", "reference": "font", "prediction": "फॉन्ट"}),
        ]

        aggregate = aggregate_analysis(segments, "input.json", "model")

        self.assertEqual(aggregate["segments_analyzed"], 2)
        self.assertEqual(aggregate["cross_script"]["hi_to_en"], 1)
        self.assertEqual(aggregate["cross_script"]["en_to_hi"], 1)
        self.assertIn("latin_script_f1", aggregate["script_only_metrics"])

    def test_confusion_matrix(self) -> None:
        segments = [analyze_segment({"utt_id": "a", "reference": "स्लाइड insert", "prediction": "slide insert"})]
        matrix = confusion_matrix(segments)

        self.assertEqual(matrix["hi"]["en"], 1)
        self.assertEqual(matrix["en"]["en"], 1)

    def test_deterministic_representative_examples(self) -> None:
        segments = [
            analyze_segment({"utt_id": "a", "reference": "स्लाइड insert", "prediction": "slide insert"}),
            analyze_segment({"utt_id": "b", "reference": "font", "prediction": "फॉन्ट"}),
        ]

        first = representative_examples(segments)
        second = representative_examples(segments)

        self.assertEqual(first, second)
        self.assertIn("cross_script_substitution", first)


if __name__ == "__main__":
    unittest.main()

