"""Tests for Code-Switch Boundary Detection."""

import unittest
from src.code_switch_detection import process_code_switches, build_language_chunks, detect_boundaries

class CodeSwitchDetectionTests(unittest.TestCase):
    
    def _make_word(self, word: str, language: str, start: float = None, end: float = None) -> dict:
        return {
            "word": word,
            "language": language,
            "start": start,
            "end": end,
            "confidence": 0.95
        }

    def test_1_no_language_switch(self):
        # hi hi hi
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "hi"),
            self._make_word("w3", "hi"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["boundaries"]), 0)
        self.assertEqual(len(res["chunks"]), 1)
        self.assertEqual(res["chunks"][0]["language"], "hi")

    def test_2_one_switch(self):
        # hi hi en en
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "hi"),
            self._make_word("w3", "en"),
            self._make_word("w4", "en"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["boundaries"]), 1)
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(res["boundaries"][0]["from_language"], "hi")
        self.assertEqual(res["boundaries"][0]["to_language"], "en")
        
    def test_3_multiple_switches(self):
        # hi en hi en
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "en"),
            self._make_word("w3", "hi"),
            self._make_word("w4", "en"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["boundaries"]), 3)
        self.assertEqual(len(res["chunks"]), 4)
        self.assertEqual([c["language"] for c in res["chunks"]], ["hi", "en", "hi", "en"])
        
    def test_4_english_only(self):
        # en en en
        words = [
            self._make_word("w1", "en"),
            self._make_word("w2", "en"),
            self._make_word("w3", "en"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["boundaries"]), 0)
        self.assertEqual(len(res["chunks"]), 1)
        self.assertEqual(res["chunks"][0]["language"], "en")

    def test_5_hindi_only(self):
        # hi hi hi
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "hi"),
            self._make_word("w3", "hi"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["boundaries"]), 0)
        self.assertEqual(len(res["chunks"]), 1)
        self.assertEqual(res["chunks"][0]["language"], "hi")
        
    def test_6_other_token_between_languages(self):
        # hi other en
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "other"),
            self._make_word("w3", "en"),
        ]
        res = process_code_switches(words)
        # Should not create chunk for other. 'other' belongs to 'hi' chunk.
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(len(res["boundaries"]), 1)
        self.assertEqual(res["chunks"][0]["language"], "hi")
        self.assertEqual(res["chunks"][0]["word_count"], 2) # w1 and w2
        self.assertEqual(res["chunks"][1]["language"], "en")
        self.assertEqual(res["boundaries"][0]["left_word"], "w2")
        self.assertEqual(res["boundaries"][0]["right_word"], "w3")
        
    def test_7_uncertain_token_between_languages(self):
        # hi uncertain en
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "uncertain"),
            self._make_word("w3", "en"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(len(res["boundaries"]), 1)
        self.assertEqual(res["chunks"][0]["language"], "hi")
        
    def test_8_consecutive_other_tokens(self):
        # hi other other en
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "other"),
            self._make_word("w3", "other"),
            self._make_word("w4", "en"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(res["chunks"][0]["word_count"], 3)
        self.assertEqual(res["chunks"][1]["word_count"], 1)

    def test_9_single_word_language_insertion(self):
        # hi hi en hi hi (Isolated switch policy will come in Phase C, but here we just test boundary creation)
        words = [
            self._make_word("w1", "hi"),
            self._make_word("w2", "hi"),
            self._make_word("w3", "en"),
            self._make_word("w4", "hi"),
            self._make_word("w5", "hi"),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["boundaries"]), 2)
        self.assertEqual(len(res["chunks"]), 3)
        self.assertEqual([c["language"] for c in res["chunks"]], ["hi", "en", "hi"])

    def test_10_timestamp_handling(self):
        # Timestamp derivation
        words = [
            self._make_word("w1", "hi", 0.0, 1.0),
            self._make_word("w2", "en", 1.2, 2.0)
        ]
        res = process_code_switches(words)
        self.assertEqual(res["boundaries"][0]["boundary_time"], 1.1)
        
        # Missing end time
        words2 = [
            self._make_word("w1", "hi", 0.0, None),
            self._make_word("w2", "en", 1.2, 2.0)
        ]
        res2 = process_code_switches(words2)
        self.assertEqual(res2["boundaries"][0]["boundary_time"], 1.2)
        
        # Missing start time
        words3 = [
            self._make_word("w1", "hi", 0.0, 1.0),
            self._make_word("w2", "en", None, 2.0)
        ]
        res3 = process_code_switches(words3)
        self.assertEqual(res3["boundaries"][0]["boundary_time"], 1.0)
        
    def test_11_empty_input(self):
        res = process_code_switches([])
        self.assertEqual(res["chunks"], [])
        self.assertEqual(res["boundaries"], [])
        
    def test_12_single_word(self):
        res = process_code_switches([self._make_word("w1", "hi")])
        self.assertEqual(len(res["chunks"]), 1)
        self.assertEqual(len(res["boundaries"]), 0)
        
    def test_13_missing_invalid_timestamps(self):
        words = [
            self._make_word("w1", "hi", None, None),
            self._make_word("w2", "en", None, None)
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(len(res["boundaries"]), 1)
        self.assertIsNone(res["boundaries"][0]["boundary_time"])
        
    def test_14_existing_v2_output_compatibility(self):
        # Simulated V2 output
        words = [
            {"token": "इस", "language": "hi", "position": 1},
            {"token": "tutorial", "language": "en", "position": 2}
        ]
        # In V2, the field is 'token', not 'word'. We should support both or normalize before passing.
        # Let's write a small adapter in the test or ensure code_switch_detection handles dicts generically.
        # In code_switch_detection.py, we use w.get("word") but V2 might provide w.get("token")
        # Let's assume the caller normalizes it or code_switch_detection handles both.
        # Update code_switch_detection to fallback to "token" if "word" is missing.
        for w in words:
            if "word" not in w and "token" in w:
                w["word"] = w["token"]
        res = process_code_switches(words)
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(res["chunks"][0]["text"], "इस")
        self.assertEqual(res["chunks"][1]["text"], "tutorial")

    def test_15_normal_chunk_unchanged_timestamps(self):
        """A normal chunk with valid chronological timestamps retains exact start and end timestamps."""
        words = [
            self._make_word("यह", "hi", 1.0, 1.5),
            self._make_word("एक", "hi", 1.5, 2.2),
            self._make_word("बॉक्स", "hi", 2.2, 3.0),
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["chunks"]), 1)
        chunk = res["chunks"][0]

        # Aggregate span matches first start and last end exactly
        self.assertEqual(chunk["start"], 1.0)
        self.assertEqual(chunk["end"], 3.0)
        self.assertLessEqual(chunk["start"], chunk["end"])
        self.assertFalse(chunk.get("review_required", False))
        self.assertFalse(chunk.get("uncertain_aggregate_span", False))

        # Word timestamps and transcript order are strictly preserved
        self.assertEqual(words[0]["start"], 1.0)
        self.assertEqual(words[0]["end"], 1.5)
        self.assertEqual(words[1]["start"], 1.5)
        self.assertEqual(words[1]["end"], 2.2)
        self.assertEqual(words[2]["start"], 2.2)
        self.assertEqual(words[2]["end"], 3.0)

    def test_16_chunk_with_flagged_word_level_seam_conflict(self):
        """A chunk containing words with seam conflict flags propagates review_required and uncertain_boundary_conflict."""
        words = [
            {
                "word": "चुनें",
                "language": "hi",
                "start": 87.54,
                "end": 87.54,
                "review_required": True,
                "uncertain_boundary_conflict": True,
            },
            {
                "word": "इसमें",
                "language": "hi",
                "start": 86.55,
                "end": 88.84,
                "review_required": True,
                "uncertain_boundary_conflict": True,
            },
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["chunks"]), 1)
        chunk = res["chunks"][0]

        # Review and conflict flags must be propagated to chunk
        self.assertTrue(chunk.get("review_required"))
        self.assertTrue(chunk.get("uncertain_boundary_conflict"))
        self.assertTrue(chunk.get("uncertain_aggregate_span"))

        # Chunk span must be safe and valid: start <= end
        self.assertLessEqual(chunk["start"], chunk["end"])
        self.assertEqual(chunk["start"], 86.55)
        self.assertEqual(chunk["end"], 88.84)

        # Original word timestamps and transcript order must be strictly preserved
        self.assertEqual(words[0]["start"], 87.54)
        self.assertEqual(words[0]["end"], 87.54)
        self.assertEqual(words[1]["start"], 86.55)
        self.assertEqual(words[1]["end"], 88.84)
        self.assertEqual([w["word"] for w in words], ["चुनें", "इसमें"])

    def test_17_invalid_aggregate_span_not_emitted(self):
        """An invalid aggregate span (where naive start > end) must NEVER be emitted; start <= end must hold."""
        # Naive first-start / last-end would yield [10.0, 9.6] (10.0 > 9.6)
        words = [
            {"word": "word1", "language": "en", "start": 10.0, "end": 10.8},
            {"word": "word2", "language": "en", "start": 9.2, "end": 9.6},
        ]
        res = process_code_switches(words)
        self.assertEqual(len(res["chunks"]), 1)
        chunk = res["chunks"][0]

        # Emitted chunk MUST satisfy start <= end
        self.assertIsNotNone(chunk["start"])
        self.assertIsNotNone(chunk["end"])
        self.assertLessEqual(chunk["start"], chunk["end"])
        self.assertEqual(chunk["start"], 9.2)
        self.assertEqual(chunk["end"], 10.8)

        # Flagged for human review and uncertain span
        self.assertTrue(chunk.get("review_required"))
        self.assertTrue(chunk.get("uncertain_aggregate_span"))

        # Word timestamps and transcript order must remain intact
        self.assertEqual(words[0]["start"], 10.0)
        self.assertEqual(words[0]["end"], 10.8)
        self.assertEqual(words[1]["start"], 9.2)
        self.assertEqual(words[1]["end"], 9.6)


if __name__ == "__main__":
    unittest.main()
