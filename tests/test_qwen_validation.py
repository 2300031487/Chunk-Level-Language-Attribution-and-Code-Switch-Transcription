from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.qwen_validation import (
    MUCSSegment,
    assign_categories,
    dataset_safety_snapshot,
    ensure_dataset_preserved,
    evaluate_segment,
    load_mucs_segments,
    parse_segments,
    parse_text,
    parse_utt2spk,
    parse_wav_scp,
    script_statistics,
    select_representative_segments,
    validate_timestamps,
)


class QwenValidationTests(unittest.TestCase):
    def test_metadata_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "wav.scp").write_text("rec1 rec1.wav\n", encoding="utf-8")
            (root / "segments").write_text("utt1 rec1 1.0 3.5\n", encoding="utf-8")
            (root / "text").write_text("utt1 लिबर ऑफिस impress\n", encoding="utf-8")
            (root / "utt2spk").write_text("utt1 spk1\n", encoding="utf-8")

            self.assertEqual(parse_wav_scp(root / "wav.scp"), {"rec1": "rec1.wav"})
            self.assertEqual(parse_segments(root / "segments"), [("utt1", "rec1", 1.0, 3.5)])
            self.assertEqual(parse_text(root / "text"), {"utt1": "लिबर ऑफिस impress"})
            self.assertEqual(parse_utt2spk(root / "utt2spk"), {"utt1": "spk1"})

    def test_timestamp_validation_and_duration(self) -> None:
        validate_timestamps(0.0, 1.0, "utt")
        with self.assertRaises(ValueError):
            validate_timestamps(2.0, 1.0, "bad")
        segment = MUCSSegment("utt", "rec", "spk", 1.0, 3.25, "text")
        self.assertEqual(segment.duration, 2.25)

    def test_load_mucs_segments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcripts = root / "transcripts"
            transcripts.mkdir()
            (transcripts / "wav.scp").write_text("rec1 rec1.wav\n", encoding="utf-8")
            (transcripts / "segments").write_text("utt1 rec1 0.0 2.0\n", encoding="utf-8")
            (transcripts / "text").write_text("utt1 आज slide\n", encoding="utf-8")
            (transcripts / "utt2spk").write_text("utt1 spk1\n", encoding="utf-8")

            wav_map, segments = load_mucs_segments(root)

            self.assertEqual(wav_map["rec1"], "rec1.wav")
            self.assertEqual(segments[0].utt_id, "utt1")
            self.assertEqual(segments[0].speaker_id, "spk1")

    def test_deterministic_selection(self) -> None:
        segments = [
            MUCSSegment(f"utt{i}", f"rec{i % 3}", f"spk{i % 3}", 0.0, 1.0, "आज slide master")
            for i in range(20)
        ]

        first = [segment.utt_id for segment in select_representative_segments(segments, 8, 42)]
        second = [segment.utt_id for segment in select_representative_segments(segments, 8, 42)]

        self.assertEqual(first, second)
        self.assertEqual(len(first), 8)

    def test_category_assignment(self) -> None:
        hindi = MUCSSegment("h", "r", "s", 0.0, 1.0, "आज हम यहाँ हैं")
        mixed = MUCSSegment("m", "r", "s", 0.0, 1.0, "आज slide master सीखेंगे")
        latin = MUCSSegment("l", "r", "s", 0.0, 1.0, "slide master design tutorial")

        self.assertIn("hindi_dominant", assign_categories(hindi))
        self.assertIn("mixed", assign_categories(mixed))
        self.assertIn("technical", assign_categories(mixed))
        self.assertIn("latin_heavy", assign_categories(latin))

    def test_script_statistics_and_code_switch(self) -> None:
        stats = script_statistics("आज slide master सीखेंगे")

        self.assertEqual(stats["devanagari_tokens"], 2)
        self.assertEqual(stats["latin_tokens"], 2)
        self.assertTrue(stats["has_code_switch"])
        self.assertGreaterEqual(stats["script_transitions"], 1)

    def test_output_schema_from_evaluate_segment(self) -> None:
        segment = MUCSSegment("utt", "rec", "spk", 0.0, 2.0, "आज slide")
        result = evaluate_segment(segment, "आज slide", ["mixed"])

        for key in [
            "utt_id",
            "recording_id",
            "speaker_id",
            "start",
            "end",
            "reference",
            "prediction",
            "wer",
            "cer",
            "reference_has_code_switch",
            "status",
        ]:
            self.assertIn(key, result)
        self.assertEqual(result["status"], "success")

    def test_dataset_preservation_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            transcripts = root / "transcripts"
            transcripts.mkdir()
            for name in ["wav.scp", "segments", "text", "utt2spk", "spk2utt", "spkr_list"]:
                (transcripts / name).write_text("x\n", encoding="utf-8")

            snapshot = dataset_safety_snapshot(root)

            self.assertTrue(ensure_dataset_preserved(root, snapshot))


if __name__ == "__main__":
    unittest.main()

