"""Tests for Language Sequence Smoothing."""

import unittest
from src.language_sequence_smoothing import smooth_language_sequence, SmoothingConfig

class LanguageSequenceSmoothingTests(unittest.TestCase):

    def _make_words(self, langs: list[str], confs: list[float] = None) -> list[dict]:
        words = []
        for i, lang in enumerate(langs):
            w = {
                "word": f"w{i}",
                "language": lang,
                "start": i * 1.0,
                "end": i * 1.0 + 0.5,
                "duration": 0.5
            }
            if confs and i < len(confs):
                w["confidence"] = confs[i]
            else:
                w["confidence"] = 0.9  # default high conf
            words.append(w)
        return words

    def test_1_empty_input(self):
        res = smooth_language_sequence([])
        self.assertEqual(res["smoothed_words"], [])
        self.assertEqual(res["events"], [])

    def test_2_single_word(self):
        words = self._make_words(["hi"])
        res = smooth_language_sequence(words)
        self.assertEqual(res["smoothed_words"][0]["smoothed_language"], "hi")

    def test_3_no_switches(self):
        words = self._make_words(["hi", "hi", "hi"])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

    def test_4_one_isolated_low_confidence_switch(self):
        words = self._make_words(["hi", "hi", "en", "hi", "hi"], [0.9, 0.9, 0.4, 0.9, 0.9])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 1)
        self.assertEqual(res["events"][0]["reason"], "isolated_low_confidence_switch")
        self.assertEqual([w["smoothed_language"] for w in res["smoothed_words"]], ["hi", "hi", "hi", "hi", "hi"])

    def test_5_one_isolated_high_confidence_switch(self):
        words = self._make_words(["hi", "hi", "en", "hi", "hi"], [0.9, 0.9, 0.95, 0.9, 0.9])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)
        self.assertEqual([w["smoothed_language"] for w in res["smoothed_words"]], ["hi", "hi", "en", "hi", "hi"])

    def test_6_two_token_switch(self):
        words = self._make_words(["hi", "en", "en", "hi"])
        res = smooth_language_sequence(words)
        # Default config allows minimum_run_length_to_preserve=2
        self.assertEqual(len(res["events"]), 0)

    def test_7_multi_token_genuine_switch(self):
        words = self._make_words(["hi", "hi", "en", "en", "en", "hi", "hi"])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

    def test_8_multiple_genuine_switches(self):
        words = self._make_words(["hi", "hi", "en", "en", "hi", "hi"])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

    def test_9_other_between_two_languages(self):
        words = self._make_words(["hi", "other", "en"])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

    def test_10_uncertain_between_two_languages(self):
        words = self._make_words(["hi", "uncertain", "en"])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

    def test_11_consecutive_other_tokens(self):
        words = self._make_words(["hi", "other", "other", "en"])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

    def test_12_consecutive_uncertain_tokens(self):
        words = self._make_words(["hi", "uncertain", "uncertain", "en"])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

    def test_13_missing_confidence(self):
        words = self._make_words(["hi", "hi", "en", "hi", "hi"])
        # Remove confidence
        for w in words:
            del w["confidence"]
        res = smooth_language_sequence(words)
        # Missing conf -> 0.0 -> smooth it!
        self.assertEqual(len(res["events"]), 1)
        self.assertEqual(res["smoothed_words"][2]["smoothed_language"], "hi")

    def test_14_confidence_boundary_conditions(self):
        config = SmoothingConfig(minimum_confidence_to_preserve_switch=0.85)
        words1 = self._make_words(["hi", "en", "hi"], [0.9, 0.849, 0.9])
        res1 = smooth_language_sequence(words1, config)
        self.assertEqual(len(res1["events"]), 1)
        
        words2 = self._make_words(["hi", "en", "hi"], [0.9, 0.85, 0.9])
        res2 = smooth_language_sequence(words2, config)
        self.assertEqual(len(res2["events"]), 0)

    def test_15_missing_language(self):
        words = self._make_words(["hi", "hi"])
        del words[1]["language"]
        res = smooth_language_sequence(words)
        self.assertEqual(res["smoothed_words"][1]["raw_language"], "unknown")

    def test_16_invalid_language(self):
        words = self._make_words(["hi", "fr", "hi"])
        res = smooth_language_sequence(words)
        # "fr" is invalid and ignored by default
        self.assertEqual(len(res["events"]), 0)

    def test_17_preservation_of_original_fields(self):
        words = self._make_words(["hi"])
        words[0]["custom_field"] = "test"
        res = smooth_language_sequence(words)
        self.assertEqual(res["smoothed_words"][0]["custom_field"], "test")

    def test_18_preservation_of_timestamps(self):
        words = self._make_words(["hi", "en", "hi"], [0.9, 0.1, 0.9])
        res = smooth_language_sequence(words)
        self.assertEqual(res["smoothed_words"][1]["start"], 1.0)
        self.assertEqual(res["smoothed_words"][1]["end"], 1.5)

    def test_19_raw_language_remains_recoverable(self):
        words = self._make_words(["hi", "en", "hi"], [0.9, 0.1, 0.9])
        res = smooth_language_sequence(words)
        self.assertEqual(res["smoothed_words"][1]["raw_language"], "en")
        self.assertEqual(res["smoothed_words"][1]["smoothed_language"], "hi")
        self.assertEqual(res["smoothed_words"][1]["language"], "hi") # updated for downstream

    def test_20_smoothing_event_contains_explainable_reason(self):
        words = self._make_words(["hi", "en", "hi"], [0.9, 0.1, 0.9])
        res = smooth_language_sequence(words)
        self.assertEqual(res["events"][0]["reason"], "isolated_low_confidence_switch")

    def test_21_v2_output_compatibility(self):
        words = [
            {"token": "word", "language": "en", "attribution_confidence": 0.1, "position": 1},
            {"token": "word2", "language": "hi", "attribution_confidence": 0.9, "position": 2},
            {"token": "word3", "language": "en", "attribution_confidence": 0.1, "position": 3},
            {"token": "word4", "language": "hi", "attribution_confidence": 0.9, "position": 4}
        ]
        res = smooth_language_sequence(words)
        self.assertEqual(res["smoothed_words"][2]["smoothed_language"], "hi")

    def test_22_no_mutation_of_original_input_list(self):
        words = self._make_words(["hi", "en", "hi"], [0.9, 0.1, 0.9])
        orig_en_lang = words[1]["language"]
        res = smooth_language_sequence(words)
        self.assertEqual(words[1]["language"], orig_en_lang)
        self.assertEqual(res["smoothed_words"][1]["language"], "hi")

    def test_23_configurable_threshold_behavior(self):
        config = SmoothingConfig(allow_single_token_switch=False)
        words = self._make_words(["hi", "en", "hi"], [0.9, 0.99, 0.9])
        res = smooth_language_sequence(words, config)
        # Even with high conf, single token switch is smoothed
        self.assertEqual(len(res["events"]), 1)
        self.assertEqual(res["events"][0]["reason"], "isolated_short_run")

    def test_24_high_confidence_genuine_short_switch_is_not_automatically_removed(self):
        words = self._make_words(["hi", "en", "hi"], [0.9, 0.99, 0.9])
        res = smooth_language_sequence(words)
        self.assertEqual(len(res["events"]), 0)

if __name__ == "__main__":
    unittest.main()
