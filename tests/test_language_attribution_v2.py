from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.language_attribution_v2 import (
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

    def test_transliteration_match(self):
        self.assertEqual(english_transliteration_match("स्लाइड"), ("slide", 1.0))
        self.assertIsNone(english_transliteration_match("यह"))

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
        self.assertIn("english_transliteration_exact", token["evidence"])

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

    def test_canonical_romanized_hindi_attribution(self) -> None:
        tokens = attribute_tokens("mai jodh dhiyah hai dhyan ne ki suchi ke aap liye")
        for t in tokens:
            self.assertEqual(t["language"], "hi", f"Token {t['token']} should be attributed as hi")
            self.assertIn("romanized_hindi_lexicon", t["evidence"])
            self.assertIsNotNone(t["devanagari"], f"Token {t['token']} should have a devanagari mapping")
            self.assertEqual(t["transliteration_confidence"], 0.95)
            # Distinct confidence, not an arbitrary 0.99
            self.assertLess(t["attribution_confidence"], 0.99)
            self.assertGreater(t["attribution_confidence"], 0.50)
            self.assertEqual(t["display_token"], t["devanagari"])

    def test_genuine_english_technical_vocabulary(self) -> None:
        tokens = attribute_tokens("Play button Shift key Preview default properties")
        for t in tokens:
            self.assertEqual(t["language"], "en", f"Technical term {t['token']} should be attributed as en")
            self.assertIsNone(t["devanagari"])
            self.assertEqual(t["transliteration_confidence"], 0.0)
            self.assertEqual(t["display_token"], t["token"])

    def test_ambiguous_tokens_handling(self) -> None:
        for word in ["me", "is", "in", "to", "us", "or"]:
            token = attribute_tokens(word)[0]
            self.assertTrue(token["ambiguous"], f"Word {word} should be marked ambiguous")
            self.assertTrue(token["review_required"], f"Word {word} should require review")
            self.assertLessEqual(token["attribution_confidence"], 0.60)
            # Original token must be retained for display when ambiguous
            self.assertEqual(token["display_token"], word)

    def test_mixed_code_switched_pipeline(self) -> None:
        from src.pipeline import UnifiedPipeline
        pipeline = UnifiedPipeline()
        asr_words = [
            {"word": "animation", "start": 0.0, "end": 0.5, "probability": 0.95},
            {"word": "box", "start": 0.5, "end": 0.9, "probability": 0.94},
            {"word": "mein", "start": 1.0, "end": 1.3, "probability": 0.91},
            {"word": "jod", "start": 1.4, "end": 1.8, "probability": 0.88},
            {"word": "diya", "start": 1.9, "end": 2.2, "probability": 0.89},
            {"word": "gaya", "start": 2.3, "end": 2.6, "probability": 0.92},
            {"word": "hai", "start": 2.7, "end": 3.0, "probability": 0.96},
        ]
        res = pipeline.run_from_asr(asr_words)
        self.assertEqual(res["pipeline_status"], "success")
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(res["chunks"][0]["language"], "en")
        self.assertEqual(res["chunks"][1]["language"], "hi")
        self.assertEqual(len(res["boundaries"]), 1)
        self.assertEqual(res["boundaries"][0]["from_language"], "en")
        self.assertEqual(res["boundaries"][0]["to_language"], "hi")

        # Traceability & confidence checks
        words = res["words"]
        self.assertEqual(words[2]["original_word"], "mein")
        self.assertEqual(words[2]["word"], "में")
        self.assertEqual(words[3]["original_word"], "jod")
        self.assertEqual(words[3]["word"], "जोड़")
        self.assertEqual(words[3]["start"], 1.4)
        self.assertEqual(words[3]["end"], 1.8)
        self.assertAlmostEqual(words[3]["duration"], 0.4)
        self.assertEqual(words[3]["asr_confidence"], 0.88)
        self.assertIn("calibrated_confidence", words[3])
        self.assertIn("attribution_confidence", words[3])
        self.assertIn("transliteration_confidence", words[3])

    def test_language_tag_corrections_and_regression_cases(self) -> None:
        """Verify targeted corrections for observed language mismatches and edge cases."""
        from src.language_sequence_smoothing import smooth_language_sequence
        from src.pipeline import UnifiedPipeline

        # 1. "टैब": Devanagari transliteration of English "tab" (script=hi, language=en)
        tab_token = attribute_tokens("टैब")[0]
        self.assertEqual(tab_token["script"], "hi")
        self.assertEqual(tab_token["language"], "en")
        self.assertIn("english_transliteration_exact", tab_token["evidence"])
        # Preserved through smoothing in Hindi context
        tab_seq = attribute_tokens("इस टैब पर क्लिक करें")
        tab_smoothed = smooth_language_sequence(tab_seq)["smoothed_words"]
        self.assertEqual(tab_smoothed[1]["smoothed_language"], "en")

        # 2. "direction": English technical word in Hindi context
        dir_seq = attribute_tokens("direction चुनें")
        dir_smoothed = smooth_language_sequence(dir_seq)["smoothed_words"]
        self.assertEqual(dir_smoothed[0]["language"], "en")
        self.assertEqual(dir_smoothed[0]["smoothed_language"], "en")
        self.assertIn("technical_term", dir_seq[0]["evidence"])

        # 3. "second": English time-unit term
        sec_seq = attribute_tokens("5 second के लिए")
        sec_smoothed = smooth_language_sequence(sec_seq)["smoothed_words"]
        self.assertEqual(sec_smoothed[1]["language"], "en")
        self.assertEqual(sec_smoothed[1]["smoothed_language"], "en")

        # 4. "set" and "ok" in technical contexts
        set_seq = attribute_tokens("properties को set करें")
        set_smoothed = smooth_language_sequence(set_seq)["smoothed_words"]
        self.assertEqual(set_smoothed[2]["language"], "en")
        self.assertEqual(set_smoothed[2]["smoothed_language"], "en")

        ok_seq = attribute_tokens("dialog box में ok करें")
        ok_smoothed = smooth_language_sequence(ok_seq)["smoothed_words"]
        self.assertEqual(ok_smoothed[3]["language"], "en")
        self.assertEqual(ok_smoothed[3]["smoothed_language"], "en")

        # 5. "किया": genuine Hindi verb must never be tagged en
        kiya_seq = attribute_tokens("click किया button")
        kiya_smoothed = smooth_language_sequence(kiya_seq)["smoothed_words"]
        self.assertEqual(kiya_smoothed[1]["language"], "hi")
        self.assertEqual(kiya_smoothed[1]["smoothed_language"], "hi")
        self.assertIn("hindi_lexicon", kiya_seq[1]["evidence"])

        # 6. Numeric tokens: contextual disambiguation with uncertainty preserved
        # English context: "windows 10 में"
        w10_seq = attribute_tokens("windows 10 में")
        self.assertEqual(w10_seq[1]["language"], "en")
        self.assertTrue(w10_seq[1]["ambiguous"])
        self.assertTrue(w10_seq[1]["review_required"])
        self.assertLessEqual(w10_seq[1]["attribution_confidence"], 0.65)

        # Hindi context: "10 मिनट बाद"
        h10_seq = attribute_tokens("10 मिनट बाद")
        self.assertEqual(h10_seq[0]["language"], "hi")
        self.assertTrue(h10_seq[0]["ambiguous"])
        self.assertTrue(h10_seq[0]["review_required"])

        # Isolated: "123"
        iso_seq = attribute_tokens("123")
        self.assertEqual(iso_seq[0]["language"], "other")
        self.assertTrue(iso_seq[0]["ambiguous"])
        self.assertTrue(iso_seq[0]["review_required"])

        # 7. Legitimate repeated words preserved
        rep_seq = attribute_tokens("custom animation custom animation")
        rep_smoothed = smooth_language_sequence(rep_seq)["smoothed_words"]
        self.assertEqual([w["smoothed_language"] for w in rep_smoothed], ["en", "en", "en", "en"])

        hi_rep_seq = attribute_tokens("एक एक करके")
        hi_rep_smoothed = smooth_language_sequence(hi_rep_seq)["smoothed_words"]
        self.assertEqual([w["smoothed_language"] for w in hi_rep_smoothed], ["hi", "hi", "hi"])

        # 8. Pipeline chunk and boundary regeneration
        pipeline = UnifiedPipeline()
        asr_words = [
            {"word": "windows", "start": 0.0, "end": 0.5},
            {"word": "10", "start": 0.5, "end": 0.9},
            {"word": "में", "start": 1.0, "end": 1.4},
        ]
        res = pipeline.run_from_asr(asr_words)
        self.assertEqual(len(res["chunks"]), 2)
        self.assertEqual(res["chunks"][0]["language"], "en")
        self.assertEqual(res["chunks"][0]["text"], "windows 10")
        self.assertEqual(res["chunks"][1]["language"], "hi")
        self.assertEqual(res["chunks"][1]["text"], "में")
        self.assertEqual(len(res["boundaries"]), 1)
        self.assertEqual(res["boundaries"][0]["left_word"], "10")
        self.assertEqual(res["boundaries"][0]["right_word"], "में")
        self.assertEqual(res["boundaries"][0]["from_language"], "en")
        self.assertEqual(res["boundaries"][0]["to_language"], "hi")

    def test_devanagari_technical_transliteration_regression(self) -> None:
        """Regression tests for verified Devanagari transliterations of English technical terms:
        बॉक्स (box), प्रिव्यू (preview), बटन (button), ऑप्शन (option), डायलॉग (dialog), प्रोजेक्ट (project)
        and surrounding Hindi grammar.
        """
        from src.language_sequence_smoothing import smooth_language_sequence
        from src.pipeline import UnifiedPipeline

        # 1. Isolated terms are attributed as en with technical_term evidence
        target_terms = {
            "बॉक्स": "box",
            "प्रिव्यू": "preview",
            "बटन": "button",
            "ऑप्शन": "option",
            "डायलॉग": "dialog",
            "प्रोजेक्ट": "project",
        }
        for dev_term, eng_canonical in target_terms.items():
            tok = attribute_tokens(dev_term)[0]
            self.assertEqual(tok["language"], "en", f"{dev_term} should be attributed as en")
            self.assertEqual(tok["script"], "hi", f"{dev_term} is written in Devanagari script")
            self.assertIn("devanagari_script_residual", tok["evidence"])
            self.assertIn("english_transliteration_exact", tok["evidence"])
            self.assertIn("technical_term", tok["evidence"])
            self.assertEqual(tok["transliteration_match"], eng_canonical)
            self.assertGreaterEqual(tok["attribution_confidence"], 0.85)

        # 2. Contextual Hindi grammar combinations:
        # "बॉक्स में" -> बॉक्स (en) + में (hi)
        box_seq = attribute_tokens("बॉक्स में")
        box_sm = smooth_language_sequence(box_seq)["smoothed_words"]
        self.assertEqual(box_sm[0]["smoothed_language"], "en")
        self.assertEqual(box_sm[1]["smoothed_language"], "hi")

        # "बटन दबाएं" -> बटन (en) + दबाएं (hi)
        btn_seq = attribute_tokens("बटन दबाएं")
        btn_sm = smooth_language_sequence(btn_seq)["smoothed_words"]
        self.assertEqual(btn_sm[0]["smoothed_language"], "en")
        self.assertEqual(btn_sm[1]["smoothed_language"], "hi")

        # "प्रिव्यू के लिए" -> प्रिव्यू (en) + के (hi) + लिए (hi)
        prev_seq = attribute_tokens("प्रिव्यू के लिए")
        prev_sm = smooth_language_sequence(prev_seq)["smoothed_words"]
        self.assertEqual(prev_sm[0]["smoothed_language"], "en")
        self.assertEqual(prev_sm[1]["smoothed_language"], "hi")
        self.assertEqual(prev_sm[2]["smoothed_language"], "hi")

        # "यह ऑप्शन चुनें" -> यह (hi) + ऑप्शन (en) + चुनें (hi)
        opt_seq = attribute_tokens("यह ऑप्शन चुनें")
        opt_sm = smooth_language_sequence(opt_seq)["smoothed_words"]
        self.assertEqual(opt_sm[0]["smoothed_language"], "hi")
        self.assertEqual(opt_sm[1]["smoothed_language"], "en")
        self.assertEqual(opt_sm[2]["smoothed_language"], "hi")

        # "डायलॉग बॉक्स खोलें" -> डायलॉग (en) + बॉक्स (en) + खोलें (hi)
        dlg_seq = attribute_tokens("डायलॉग बॉक्स खोलें")
        dlg_sm = smooth_language_sequence(dlg_seq)["smoothed_words"]
        self.assertEqual(dlg_sm[0]["smoothed_language"], "en")
        self.assertEqual(dlg_sm[1]["smoothed_language"], "en")
        self.assertEqual(dlg_sm[2]["smoothed_language"], "hi")

        # "प्रोजेक्ट शुरू करें" -> प्रोजेक्ट (en) + शुरू (hi) + करें (hi)
        proj_seq = attribute_tokens("प्रोजेक्ट शुरू करें")
        proj_sm = smooth_language_sequence(proj_seq)["smoothed_words"]
        self.assertEqual(proj_sm[0]["smoothed_language"], "en")
        self.assertEqual(proj_sm[1]["smoothed_language"], "hi")
        self.assertEqual(proj_sm[2]["smoothed_language"], "hi")

        # 3. Pipeline Chunking & Code-Switch Boundary Check:
        # "डायलॉग बॉक्स खोलें" should produce 1 boundary between 'बॉक्स' and 'खोलें'
        pipeline = UnifiedPipeline()
        asr_words = [
            {"word": "डायलॉग", "start": 0.0, "end": 0.5},
            {"word": "बॉक्स", "start": 0.5, "end": 1.0},
            {"word": "खोलें", "start": 1.0, "end": 1.5},
        ]
        pipe_res = pipeline.run_from_asr(asr_words)
        self.assertEqual(len(pipe_res["chunks"]), 2)
        self.assertEqual(pipe_res["chunks"][0]["language"], "en")
        self.assertEqual(pipe_res["chunks"][0]["text"], "डायलॉग बॉक्स")
        self.assertEqual(pipe_res["chunks"][1]["language"], "hi")
        self.assertEqual(pipe_res["chunks"][1]["text"], "खोलें")
        self.assertEqual(len(pipe_res["boundaries"]), 1)
        self.assertEqual(pipe_res["boundaries"][0]["left_word"], "बॉक्स")
        self.assertEqual(pipe_res["boundaries"][0]["right_word"], "खोलें")
        self.assertEqual(pipe_res["boundaries"][0]["from_language"], "en")
        self.assertEqual(pipe_res["boundaries"][0]["to_language"], "hi")

    def test_kuchh_delay_dropdown_animate_regression(self) -> None:
        """Regression tests for:
        1. 'कुछ' labeled 'hi' in 'कुछ default properties'
        2. 'delay' labeled 'en' in 'delay को'
        3. 'ड्रॉपडाउन' labeled 'en' in 'direction ड्रॉपडाउन पर'
        4. 'एनीमेट' labeled 'en' in 'text को एनीमेट करने के लिए'
        5. 'प्रोजेक्ट' labeled 'en' in direct test
        6. Preservation of surrounding Hindi grammar
        """
        from src.language_sequence_smoothing import smooth_language_sequence
        from src.pipeline import UnifiedPipeline

        # 1. 'कुछ' in 'कुछ default properties' and full sentence
        kuchh_seq = attribute_tokens("कुछ default properties")
        kuchh_sm = smooth_language_sequence(kuchh_seq)["smoothed_words"]
        self.assertEqual(kuchh_sm[0]["smoothed_language"], "hi")
        self.assertIn("hindi_lexicon", kuchh_seq[0]["evidence"])
        self.assertEqual(kuchh_sm[1]["smoothed_language"], "en")
        self.assertEqual(kuchh_sm[2]["smoothed_language"], "en")

        full_kuchh_seq = attribute_tokens("प्रत्येक animation कुछ default properties के साथ शुरू होता है")
        full_kuchh_sm = smooth_language_sequence(full_kuchh_seq)["smoothed_words"]
        self.assertEqual(full_kuchh_sm[2]["token"], "कुछ")
        self.assertEqual(full_kuchh_sm[2]["smoothed_language"], "hi")
        self.assertEqual(full_kuchh_sm[5]["token"], "के")
        self.assertEqual(full_kuchh_sm[5]["smoothed_language"], "hi")
        self.assertEqual(full_kuchh_sm[6]["token"], "साथ")
        self.assertEqual(full_kuchh_sm[6]["smoothed_language"], "hi")

        # 2. 'delay' in 'delay को' and context
        delay_seq = attribute_tokens("delay को")
        delay_sm = smooth_language_sequence(delay_seq)["smoothed_words"]
        self.assertEqual(delay_sm[0]["smoothed_language"], "en")
        self.assertIn("english_lexicon", delay_seq[0]["evidence"])
        self.assertIn("technical_term", delay_seq[0]["evidence"])
        self.assertEqual(delay_sm[1]["smoothed_language"], "hi")

        full_delay_seq = attribute_tokens("delay field में delay को 10 sec तक बढाएँ")
        full_delay_sm = smooth_language_sequence(full_delay_seq)["smoothed_words"]
        self.assertEqual(full_delay_sm[0]["token"], "delay")
        self.assertEqual(full_delay_sm[0]["smoothed_language"], "en")
        self.assertEqual(full_delay_sm[2]["token"], "में")
        self.assertEqual(full_delay_sm[2]["smoothed_language"], "hi")
        self.assertEqual(full_delay_sm[3]["token"], "delay")
        self.assertEqual(full_delay_sm[3]["smoothed_language"], "en")
        self.assertEqual(full_delay_sm[4]["token"], "को")
        self.assertEqual(full_delay_sm[4]["smoothed_language"], "hi")

        # 3. 'ड्रॉपडाउन' in 'direction ड्रॉपडाउन पर'
        dropdown_tok = attribute_tokens("ड्रॉपडाउन")[0]
        self.assertEqual(dropdown_tok["language"], "en")
        self.assertIn("english_transliteration_exact", dropdown_tok["evidence"])
        self.assertEqual(dropdown_tok["transliteration_match"], "dropdown")

        drop_seq = attribute_tokens("direction ड्रॉपडाउन पर")
        drop_sm = smooth_language_sequence(drop_seq)["smoothed_words"]
        self.assertEqual(drop_sm[0]["smoothed_language"], "en")
        self.assertEqual(drop_sm[1]["smoothed_language"], "en")
        self.assertEqual(drop_sm[2]["smoothed_language"], "hi")

        # 4. 'एनीमेट' in 'text को एनीमेट करने के लिए'
        animate_tok = attribute_tokens("एनीमेट")[0]
        self.assertEqual(animate_tok["language"], "en")
        self.assertIn("english_transliteration_exact", animate_tok["evidence"])
        self.assertEqual(animate_tok["transliteration_match"], "animate")

        anim_seq = attribute_tokens("text को एनीमेट करने के लिए")
        anim_sm = smooth_language_sequence(anim_seq)["smoothed_words"]
        self.assertEqual(anim_sm[0]["token"], "text")
        self.assertEqual(anim_sm[0]["smoothed_language"], "en")
        self.assertEqual(anim_sm[1]["token"], "को")
        self.assertEqual(anim_sm[1]["smoothed_language"], "hi")
        self.assertEqual(anim_sm[2]["token"], "एनीमेट")
        self.assertEqual(anim_sm[2]["smoothed_language"], "en")
        self.assertEqual(anim_sm[3]["token"], "करने")
        self.assertEqual(anim_sm[3]["smoothed_language"], "hi")
        self.assertEqual(anim_sm[4]["token"], "के")
        self.assertEqual(anim_sm[4]["smoothed_language"], "hi")
        self.assertEqual(anim_sm[5]["token"], "लिए")
        self.assertEqual(anim_sm[5]["smoothed_language"], "hi")

        # 5. Direct test on 'प्रोजेक्ट'
        proj_tok = attribute_tokens("प्रोजेक्ट")[0]
        self.assertEqual(proj_tok["language"], "en")
        self.assertIn("english_transliteration_exact", proj_tok["evidence"])
        self.assertEqual(proj_tok["transliteration_match"], "project")
        self.assertGreaterEqual(proj_tok["attribution_confidence"], 0.85)


if __name__ == "__main__":
    unittest.main()
