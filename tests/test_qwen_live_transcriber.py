"""
Unit tests for QwenLiveTranscriber, silence-aware chunking, and background job endpoints.
"""

import unittest
import numpy as np
from unittest.mock import MagicMock, patch

from src.qwen_live_transcriber import (
    find_silence_aware_chunks,
    QwenLiveTranscriber,
    QwenTranscriptionConfig,
    deduplicate_seam_words,
)


class TestSilenceAwareChunking(unittest.TestCase):
    """Test adaptive chunking on synthesized waveforms."""

    def test_short_audio_returns_single_chunk(self):
        """Audio shorter than max_chunk_sec must return exactly one chunk."""
        sr = 16000
        duration = 5.0
        audio = np.random.randn(int(sr * duration)).astype(np.float32) * 0.1
        
        chunks = find_silence_aware_chunks(
            audio,
            sr=sr,
            target_chunk_sec=10.0,
            min_chunk_sec=6.0,
            max_chunk_sec=12.0
        )
        self.assertEqual(len(chunks), 1)
        self.assertAlmostEqual(chunks[0][0], 0.0, places=2)
        self.assertAlmostEqual(chunks[0][1], duration, places=2)

    def test_multi_chunk_with_silence_valley(self):
        """Audio with a clear silence valley at ~9.5s should split near that valley."""
        sr = 16000
        duration = 20.0
        audio = np.ones(int(sr * duration), dtype=np.float32) * 0.5
        
        # Inject silence at 9.0s to 10.0s (within [min_chunk_sec=6, max_chunk_sec=12])
        silence_start = int(9.0 * sr)
        silence_end = int(10.0 * sr)
        audio[silence_start:silence_end] = 0.00001
        
        chunks = find_silence_aware_chunks(
            audio,
            sr=sr,
            target_chunk_sec=10.0,
            min_chunk_sec=6.0,
            max_chunk_sec=12.0
        )
        
        self.assertGreaterEqual(len(chunks), 2)
        self.assertAlmostEqual(chunks[0][0], 0.0, places=2)
        split_point = chunks[0][1]
        self.assertTrue(8.5 <= split_point <= 10.5, f"Split point {split_point} not near silence valley")
        self.assertAlmostEqual(chunks[1][0], split_point, places=2)
        self.assertAlmostEqual(chunks[-1][1], duration, places=2)

    def test_uniform_audio_no_pauses(self):
        """Audio with uniform tone should split safely without hanging or throwing."""
        sr = 16000
        duration = 25.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        
        chunks = find_silence_aware_chunks(
            audio,
            sr=sr,
            target_chunk_sec=10.0,
            min_chunk_sec=6.0,
            max_chunk_sec=12.0
        )
        
        self.assertGreaterEqual(len(chunks), 2)
        # Verify contiguous coverage from 0 to 25s
        self.assertAlmostEqual(chunks[0][0], 0.0, places=2)
        self.assertAlmostEqual(chunks[-1][1], duration, places=2)
        for i in range(len(chunks) - 1):
            self.assertAlmostEqual(chunks[i][1], chunks[i + 1][0], places=2)

    def test_prefers_speech_pause_near_target_over_distant_minimum(self):
        """When an audio window has a natural pause near 9.0s and a deeper valley at 11.5s,
        the chunker should select the pause near target (9.0s) rather than splitting at the tail."""
        sr = 16000
        duration = 20.0
        audio = np.ones(int(sr * duration), dtype=np.float32) * 0.5
        
        # Pause 1: near target (8.8s to 9.3s), low energy (1e-6)
        p1_st = int(8.8 * sr)
        p1_en = int(9.3 * sr)
        audio[p1_st:p1_en] = 1e-6

        # Speech burst from 9.3s to 11.0s
        # Pause 2: distant near search window boundary (11.4s to 11.8s), slightly deeper energy (1e-9)
        p2_st = int(11.4 * sr)
        p2_en = int(11.8 * sr)
        audio[p2_st:p2_en] = 1e-9

        chunks = find_silence_aware_chunks(
            audio,
            sr=sr,
            target_chunk_sec=10.0,
            min_chunk_sec=6.0,
            max_chunk_sec=12.0
        )

        split_point = chunks[0][1]
        self.assertTrue(8.7 <= split_point <= 9.4, f"Split point {split_point} did not prefer natural pause near 9.0s")


class TestAlignmentSafeguards(unittest.TestCase):
    """Test zero-duration flagging and seam smoothing logic."""

    def test_zero_duration_flagging_and_seam_smoothing(self):
        """Mocked transcribe_and_align verifies zero duration is marked uncertain and seams smoothed."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig())
        
        # Mock internal qwen and aligner
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()
        
        mock_result = MagicMock()
        mock_result.text = "पहला शून्य दूसरा"
        transcriber._qwen_model.transcribe.return_value = [mock_result]
        
        # Return words including one zero-duration word
        transcriber._aligner.align_transcript_to_audio.return_value = (
            [
                {"word": "पहला", "start": 0.0, "end": 1.0, "alignment_score": 0.95, "alignment_status": "aligned"},
                {"word": "शून्य", "start": 1.0, "end": 1.0, "alignment_score": 0.80, "alignment_status": "aligned"},
                {"word": "दूसरा", "start": 1.2, "end": 2.0, "alignment_score": 0.90, "alignment_status": "aligned"},
            ],
            0.15,
        )
        
        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 5, dtype=np.float32)
        
        result = transcriber.transcribe_and_align(samples, metadata)
        
        self.assertEqual(result["model"], "qwen3-asr-0.6b-hinglish")
        self.assertEqual(len(result["words"]), 3)
        self.assertEqual(result["zero_duration_count"], 1)
        
        # Word 0: normal
        self.assertEqual(result["words"][0]["alignment_status"], "aligned")
        self.assertFalse(result["words"][0]["review_required"])
        
        # Word 1: zero-duration
        self.assertEqual(result["words"][1]["alignment_status"], "uncertain_zero_duration")
        self.assertTrue(result["words"][1]["review_required"])
        # Truthful timestamps preserved (start == end, not fabricated)
        self.assertEqual(result["words"][1]["start"], 1.0)
        self.assertEqual(result["words"][1]["end"], 1.0)

    def test_seam_overlap_smoothing(self):
        """Verify that overlapping words across chunks are resolved by midpoint smoothing."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig())
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        # Two chunks simulation
        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="chunk one")],
            [MagicMock(text="chunk two")],
        ]
        
        # Chunk 1 ends at 10.2s, Chunk 2 starts at 9.8s (overlap across seam)
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([{"word": "one", "start": 9.0, "end": 10.2, "alignment_score": 0.9}], 0.1),
            ([{"word": "two", "start": 9.8, "end": 11.5, "alignment_score": 0.9}], 0.1),
        ]
        
        metadata = MagicMock()
        metadata.sample_rate = 16000
        # 18 seconds of audio splits into 2 chunks
        samples = np.zeros(16000 * 18, dtype=np.float32)
        
        result = transcriber.transcribe_and_align(samples, metadata)
        words = result["words"]
        self.assertEqual(len(words), 2)
        
        # Overlap resolved: word 0 end == word 1 start == midpoint (10.0)
        self.assertAlmostEqual(words[0]["end"], 10.0, places=2)
        self.assertAlmostEqual(words[1]["start"], 10.0, places=2)
        self.assertLessEqual(words[0]["end"], words[1]["start"])


class TestOverlapAndDeduplication(unittest.TestCase):
    """Regression tests for chunk overlap, deduplication, and timestamp offset preservation."""

    def test_phrase_crossing_chunk_boundary(self):
        """A phrase crossing chunk seam is preserved with chronological recording-relative timestamps."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=1.2))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        # Chunk 0 has the start of phrase; Chunk 1 has the rest of phrase across the seam
        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="सूची के एनीमेशन क्रमबद्ध हैं")],
            [MagicMock(text="दूसरे एनीमेशन को चुनें play button")],
        ]

        transcriber._aligner.align_transcript_to_audio.side_effect = [
            (
                [
                    {"word": "सूची", "start": 3.5, "end": 4.1, "alignment_status": "aligned"},
                    {"word": "के", "start": 4.1, "end": 4.3, "alignment_status": "aligned"},
                    {"word": "एनीमेशन", "start": 4.3, "end": 4.9, "alignment_status": "aligned"},
                    {"word": "क्रमबद्ध", "start": 4.9, "end": 5.4, "alignment_status": "aligned"},
                    {"word": "हैं", "start": 5.4, "end": 6.0, "alignment_status": "aligned"},
                ],
                0.1,
            ),
            (
                [
                    {"word": "दूसरे", "start": 9.8, "end": 10.3, "alignment_status": "aligned"},
                    {"word": "एनीमेशन", "start": 10.3, "end": 10.7, "alignment_status": "aligned"},
                    {"word": "को", "start": 10.7, "end": 10.9, "alignment_status": "aligned"},
                    {"word": "चुनें", "start": 10.9, "end": 11.2, "alignment_status": "aligned"},
                    {"word": "play", "start": 11.2, "end": 12.0, "alignment_status": "aligned"},
                    {"word": "button", "start": 12.0, "end": 12.5, "alignment_status": "aligned"},
                ],
                0.1,
            ),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 18, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        # All 11 words must be present in sequence
        self.assertEqual(len(words), 11)
        word_texts = [w["word"] for w in words]
        self.assertIn("दूसरे", word_texts)
        self.assertIn("चुनें", word_texts)
        self.assertIn("play", word_texts)

        # Timestamps must be monotonic and strictly non-decreasing
        for i in range(len(words) - 1):
            self.assertLessEqual(words[i]["end"], words[i + 1]["start"])

    def test_duplicate_removal_overlapping_chunks(self):
        """Acoustic duplicates introduced by chunk overlap are identified and removed."""
        prev_words = [
            {"word": "animation", "start": 9.9, "end": 10.4, "alignment_status": "aligned"},
            {"word": "box", "start": 10.4, "end": 10.8, "alignment_status": "aligned"},
        ]
        next_words = [
            {"word": "animation", "start": 9.95, "end": 10.42, "alignment_status": "aligned"},
            {"word": "box", "start": 10.42, "end": 10.85, "alignment_status": "aligned"},
            {"word": "selected", "start": 10.9, "end": 11.4, "alignment_status": "aligned"},
        ]

        clean_prev, clean_next = deduplicate_seam_words(
            prev_words, next_words, overlap_start=9.8, overlap_end=11.0
        )
        # Prev duplicate words should be dropped in favor of next chunk words
        self.assertEqual(len(clean_prev), 0)
        self.assertEqual(len(clean_next), 3)
        self.assertEqual([w["word"] for w in clean_next], ["animation", "box", "selected"])

    def test_repeated_legitimate_words_preserved(self):
        """Legitimate sequential repetitions (e.g. 'custom animation custom animation') are NOT removed."""
        prev_words = [
            {"word": "custom", "start": 8.5, "end": 8.9, "alignment_status": "aligned"},
            {"word": "animation", "start": 8.95, "end": 9.4, "alignment_status": "aligned"},
        ]
        next_words = [
            {"word": "custom", "start": 9.5, "end": 9.9, "alignment_status": "aligned"},
            {"word": "animation", "start": 9.95, "end": 10.4, "alignment_status": "aligned"},
        ]

        clean_prev, clean_next = deduplicate_seam_words(
            prev_words, next_words, overlap_start=9.0, overlap_end=10.5
        )
        # Sequential repetitions must NOT be deleted
        self.assertEqual(len(clean_prev), 2)
        self.assertEqual(len(clean_next), 2)
        self.assertEqual([w["word"] for w in clean_prev], ["custom", "animation"])
        self.assertEqual([w["word"] for w in clean_next], ["custom", "animation"])

    def test_timestamp_offsets_applied_once(self):
        """Chunk offsets are applied exactly once and words remain strictly recording-relative."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=1.2))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="wordA")],
            [MagicMock(text="wordB")],
        ]
        # In DPWordAligner, start_time is already added. Aligner returns recording-relative times.
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([{"word": "wordA", "start": 2.0, "end": 2.5, "alignment_status": "aligned"}], 0.1),
            ([{"word": "wordB", "start": 10.2, "end": 10.8, "alignment_status": "aligned"}], 0.1),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 18, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        self.assertEqual(len(words), 2)
        # Offsets must match exactly what aligner returned without double-offset addition
        self.assertAlmostEqual(words[0]["start"], 2.0)
        self.assertAlmostEqual(words[0]["end"], 2.5)
        self.assertAlmostEqual(words[1]["start"], 10.2)
        self.assertAlmostEqual(words[1]["end"], 10.8)

    def test_zero_duration_words_preserved_and_resolved(self):
        """Uncertain zero-duration words are preserved truthfully without timestamp fabrication,
        and resolved if an overlapping chunk provided a valid acoustic duration."""
        # Case 1: Standalone zero-duration word preserved without fabrication
        p_zero = [{"word": "यह", "start": 5.0, "end": 5.0, "alignment_status": "uncertain_zero_duration", "review_required": True}]
        n_other = [{"word": "अन्य", "start": 6.0, "end": 6.5, "alignment_status": "aligned", "review_required": False}]

        cp, cn = deduplicate_seam_words(p_zero, n_other, overlap_start=4.5, overlap_end=6.5)
        self.assertEqual(len(cp), 1)
        self.assertEqual(cp[0]["alignment_status"], "uncertain_zero_duration")
        self.assertEqual(cp[0]["start"], 5.0)
        self.assertEqual(cp[0]["end"], 5.0)

        # Case 2: Zero-duration word in Chunk k resolved by valid aligned word in Chunk k+1
        p_dup_zero = [{"word": "animation", "start": 9.8, "end": 9.8, "alignment_status": "uncertain_zero_duration"}]
        n_dup_valid = [{"word": "animation", "start": 9.8, "end": 10.3, "alignment_status": "aligned"}]

        cp2, cn2 = deduplicate_seam_words(p_dup_zero, n_dup_valid, overlap_start=9.5, overlap_end=10.5)
        self.assertEqual(len(cp2), 0)
        self.assertEqual(len(cn2), 1)
        self.assertEqual(cn2[0]["alignment_status"], "aligned")
        self.assertAlmostEqual(cn2[0]["end"] - cn2[0]["start"], 0.5)

    def test_seam_snapping_prevents_timestamp_inversion(self):
        """Seam snapping must strictly prevent start > end even when midpoint exceeds next word's end."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=1.2))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="alpha")],
            [MagicMock(text="beta")],
        ]
        # Chunk 0 word ends at 10.5; Chunk 1 word ends at 10.2 (midpoint 10.25 would invert beta)
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([{"word": "alpha", "start": 9.8, "end": 10.5, "alignment_status": "aligned"}], 0.1),
            ([{"word": "beta", "start": 10.0, "end": 10.2, "alignment_status": "aligned"}], 0.1),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 18, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        self.assertEqual(len(words), 2)
        w0, w1 = words[0], words[1]

        # Inversion must NEVER occur: start <= end for every word
        self.assertLessEqual(w0["start"], w0["end"])
        self.assertLessEqual(w1["start"], w1["end"])
        # Words must be non-inverted in output
        self.assertTrue(all(w["start"] <= w["end"] for w in words))

    def test_boundary_hallucination_conflict_flagged(self):
        """Severe boundary hallucinations (next word ends before current word starts) are flagged for review."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=1.2))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="current_word")],
            [MagicMock(text="hallucinated_prefix")],
        ]
        # Hallucinated prefix has timestamps earlier than current word's start (en_n < st_c)
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([{"word": "current_word", "start": 10.0, "end": 10.8, "alignment_status": "aligned"}], 0.1),
            ([{"word": "hallucinated_prefix", "start": 9.2, "end": 9.6, "alignment_status": "aligned"}], 0.1),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 18, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        self.assertEqual(len(words), 2)
        w_curr, w_next = words[0], words[1]

        # Conflict must be flagged truthfully without fabricating positive duration
        self.assertEqual(w_next["alignment_status"], "uncertain_boundary_conflict")
        self.assertTrue(w_next["review_required"])
        self.assertTrue(w_curr["review_required"])
        # No inverted timestamps allowed
        self.assertLessEqual(w_curr["start"], w_curr["end"])
        self.assertLessEqual(w_next["start"], w_next["end"])

    def test_cross_chunk_inversion_chune_scenario(self):
        """Cross-chunk boundary where next word starts before current word starts (like reported 'चुनें' [87.54, 87.54]

        followed by 'इसमें' [86.55, 88.84]) must NEVER create inverted timestamps (start > end) or silently move words."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=1.2))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="चुनें")],
            [MagicMock(text="इसमें")],
        ]
        # Chunk 0 has 'चुनें' at 87.54-87.54 (zero duration); Chunk 1 has 'इसमें' starting at 86.55 (earlier than 87.54)
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([{"word": "चुनें", "start": 87.54, "end": 87.54, "alignment_status": "uncertain_zero_duration"}], 0.1),
            ([{"word": "इसमें", "start": 86.55, "end": 88.84, "alignment_status": "aligned"}], 0.1),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 18, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        self.assertEqual(len(words), 2)
        w_chune, w_isme = words[0], words[1]

        # 1. Inversion strictly prohibited: start <= end
        self.assertLessEqual(w_chune["start"], w_chune["end"])
        self.assertLessEqual(w_isme["start"], w_isme["end"])
        self.assertEqual(w_chune["start"], 87.54)
        self.assertEqual(w_chune["end"], 87.54)

        # 2. Zero-duration uncertainty truthfully preserved without positive duration fabrication
        self.assertEqual(w_chune["alignment_status"], "uncertain_zero_duration")
        self.assertTrue(w_chune["review_required"])

        # 3. Cross-chunk boundary conflict flagged on both words
        self.assertTrue(w_chune.get("uncertain_boundary_conflict"))
        self.assertTrue(w_isme.get("uncertain_boundary_conflict"))
        self.assertEqual(w_isme["alignment_status"], "uncertain_boundary_conflict")
        self.assertTrue(w_isme["review_required"])

    def test_word_start_equals_end_preserved_without_fabrication(self):
        """A word whose start equals its end (zero duration) preserves uncertainty flags and does not fabricate duration."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=0.0))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="यह animation")],
        ]
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([
                {"word": "यह", "start": 0.0, "end": 0.0, "alignment_status": "uncertain_zero_duration"},
                {"word": "animation", "start": 0.5, "end": 1.2, "alignment_status": "aligned"},
            ], 0.1),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 5, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        self.assertEqual(len(words), 2)
        w0, w1 = words[0], words[1]

        self.assertEqual(w0["word"], "यह")
        self.assertEqual(w0["start"], 0.0)
        self.assertEqual(w0["end"], 0.0)
        self.assertEqual(w0["alignment_status"], "uncertain_zero_duration")
        self.assertTrue(w0["review_required"])

        self.assertEqual(w1["word"], "animation")
        self.assertEqual(w1["start"], 0.5)
        self.assertEqual(w1["end"], 1.2)
        self.assertEqual(w1["alignment_status"], "aligned")
        self.assertFalse(w1["review_required"])

    def test_normal_seam_valid_timestamps_preserved(self):
        """A normal seam with non-conflicting chronological timestamps preserves exact timestamps without review flags."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=0.0))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="बटन")],
            [MagicMock(text="दबाएं")],
        ]
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([{"word": "बटन", "start": 2.0, "end": 2.8, "alignment_status": "aligned"}], 0.1),
            ([{"word": "दबाएं", "start": 3.0, "end": 3.6, "alignment_status": "aligned"}], 0.1),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 18, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        self.assertEqual(len(words), 2)
        w0, w1 = words[0], words[1]

        self.assertEqual(w0["word"], "बटन")
        self.assertEqual(w0["start"], 2.0)
        self.assertEqual(w0["end"], 2.8)
        self.assertEqual(w0["alignment_status"], "aligned")
        self.assertFalse(w0["review_required"])

        self.assertEqual(w1["word"], "दबाएं")
        self.assertEqual(w1["start"], 3.0)
        self.assertEqual(w1["end"], 3.6)
        self.assertEqual(w1["alignment_status"], "aligned")
        self.assertFalse(w1["review_required"])

    def test_boundary_conflict_unresolvable_flags_review(self):
        """Unresolvable overlap where next word starts before current word starts preserves valid timestamps and flags review."""
        transcriber = QwenLiveTranscriber(QwenTranscriptionConfig(overlap_sec=1.2))
        transcriber._qwen_model = MagicMock()
        transcriber._aligner = MagicMock()

        transcriber._qwen_model.transcribe.side_effect = [
            [MagicMock(text="पहला")],
            [MagicMock(text="दूसरा")],
        ]
        # st_n (14.5) < st_c (15.0)
        transcriber._aligner.align_transcript_to_audio.side_effect = [
            ([{"word": "पहला", "start": 15.0, "end": 15.8, "alignment_status": "aligned"}], 0.1),
            ([{"word": "दूसरा", "start": 14.5, "end": 16.0, "alignment_status": "aligned"}], 0.1),
        ]

        metadata = MagicMock()
        metadata.sample_rate = 16000
        samples = np.zeros(16000 * 18, dtype=np.float32)

        res = transcriber.transcribe_and_align(samples, metadata)
        words = res["words"]

        self.assertEqual(len(words), 2)
        w0, w1 = words[0], words[1]

        # Valid intervals preserved: start <= end
        self.assertLessEqual(w0["start"], w0["end"])
        self.assertLessEqual(w1["start"], w1["end"])
        self.assertEqual(w0["start"], 15.0)
        self.assertEqual(w0["end"], 15.8)
        self.assertEqual(w1["start"], 14.5)
        self.assertEqual(w1["end"], 16.0)

        # Conflict review flags set
        self.assertTrue(w0["review_required"])
        self.assertTrue(w1["review_required"])
        self.assertTrue(w0.get("uncertain_boundary_conflict"))
        self.assertTrue(w1.get("uncertain_boundary_conflict"))
        self.assertEqual(w1["alignment_status"], "uncertain_boundary_conflict")



class TestQwenJobEndpoints(unittest.TestCase):
    """Test FastAPI background job endpoints."""

    def setUp(self):
        from fastapi.testclient import TestClient
        from src.api import app
        self.client = TestClient(app)

    def test_nonexistent_job_returns_404(self):
        resp = self.client.get("/api/jobs/nonexistent-job-uuid-123")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_job_submit_validation(self):
        """Submit without file must fail with 422/400."""
        resp = self.client.post("/api/jobs/submit")
        self.assertIn(resp.status_code, [400, 422])


if __name__ == "__main__":
    unittest.main()

