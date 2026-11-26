"""Objective 1 (O1) Annotation Application and Management CLI.

Provides unified capabilities to:
1. Load and resume annotation sessions from annotations/annotation_manifest.csv
2. Inspect utterance metadata and extract audio context slices for playback
3. Annotate or edit word text, timestamps, language labels, and confidence
4. Annotate or edit code-switch boundaries between words
5. Update utterance status: pending -> annotated | needs_review | unusable
6. Explicitly record unusable samples with structured reasons
7. Maintain manifest-annotation consistency
8. Validate annotations on-the-fly
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import soundfile as sf

from validate_annotations import (
    VALID_CONFIDENCES,
    VALID_LANGUAGES,
    VALID_STATUSES,
    VALID_TRANSITIONS,
    load_boundaries_csv,
    load_manifest_csv,
    load_words_csv,
    validate_annotations_data,
)


class AnnotationApp:
    def __init__(self, annotations_dir: str | Path = "annotations", dataset_dir: str | Path = "dataset/Hindi-English_test/test"):
        self.ann_dir = Path(annotations_dir)
        self.dataset_dir = Path(dataset_dir)
        self.manifest_path = self.ann_dir / "annotation_manifest.csv"
        self.manifest_json_path = self.ann_dir / "annotation_manifest.json"
        self.words_path = self.ann_dir / "ground_truth_words.csv"
        self.boundaries_path = self.ann_dir / "ground_truth_boundaries.csv"

        self._ensure_files()

    def _ensure_files(self) -> None:
        self.ann_dir.mkdir(parents=True, exist_ok=True)
        if not self.words_path.exists():
            self.words_path.write_text(
                "utterance_id,word_idx,word,start_time,end_time,duration,language,confidence,annotator,notes\n",
                encoding="utf-8",
            )
        if not self.boundaries_path.exists():
            self.boundaries_path.write_text(
                "utterance_id,left_word_idx,right_word_idx,left_word,right_word,boundary_time,transition,confidence,annotator,notes\n",
                encoding="utf-8",
            )

    def load_manifest(self) -> List[Dict[str, Any]]:
        return load_manifest_csv(self.manifest_path)

    def load_words(self) -> List[Dict[str, Any]]:
        return load_words_csv(self.words_path)

    def load_boundaries(self) -> List[Dict[str, Any]]:
        return load_boundaries_csv(self.boundaries_path)

    def save_manifest(self, rows: List[Dict[str, Any]]) -> None:
        temp_file = self.manifest_path.with_suffix(".csv.tmp")
        with open(temp_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "utterance_id",
                "recording_id",
                "speaker_id",
                "start_time",
                "end_time",
                "duration",
                "reference_text",
                "status",
                "annotator",
                "notes",
            ])
            for r in rows:
                writer.writerow([
                    r["utterance_id"],
                    r["recording_id"],
                    r["speaker_id"],
                    f"{r['start_time']:.2f}",
                    f"{r['end_time']:.2f}",
                    f"{r['duration']:.2f}",
                    r.get("reference_text", ""),
                    r.get("status", "pending"),
                    r.get("annotator", ""),
                    r.get("notes", ""),
                ])
        temp_file.replace(self.manifest_path)

    def save_words(self, rows: List[Dict[str, Any]]) -> None:
        temp_file = self.words_path.with_suffix(".csv.tmp")
        with open(temp_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "utterance_id",
                "word_idx",
                "word",
                "start_time",
                "end_time",
                "duration",
                "language",
                "confidence",
                "annotator",
                "notes",
            ])
            for r in rows:
                st = f"{r['start_time']:.2f}" if r.get("start_time") is not None else ""
                et = f"{r['end_time']:.2f}" if r.get("end_time") is not None else ""
                dur = f"{r['duration']:.2f}" if r.get("duration") is not None else ""
                writer.writerow([
                    r["utterance_id"],
                    r["word_idx"],
                    r["word"],
                    st,
                    et,
                    dur,
                    r["language"],
                    r["confidence"],
                    r.get("annotator", ""),
                    r.get("notes", ""),
                ])
        temp_file.replace(self.words_path)

    def save_boundaries(self, rows: List[Dict[str, Any]]) -> None:
        temp_file = self.boundaries_path.with_suffix(".csv.tmp")
        with open(temp_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "utterance_id",
                "left_word_idx",
                "right_word_idx",
                "left_word",
                "right_word",
                "boundary_time",
                "transition",
                "confidence",
                "annotator",
                "notes",
            ])
            for r in rows:
                bt = f"{r['boundary_time']:.2f}" if r.get("boundary_time") is not None else ""
                writer.writerow([
                    r["utterance_id"],
                    r["left_word_idx"],
                    r["right_word_idx"],
                    r["left_word"],
                    r["right_word"],
                    bt,
                    r["transition"],
                    r["confidence"],
                    r.get("annotator", ""),
                    r.get("notes", ""),
                ])
        temp_file.replace(self.boundaries_path)

    def update_utterance_status(
        self,
        utterance_id: str,
        status: str,
        annotator: str = "",
        notes: str = "",
    ) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_STATUSES}")

        manifest = self.load_manifest()
        found = False
        for m in manifest:
            if m["utterance_id"] == utterance_id:
                m["status"] = status
                if annotator:
                    m["annotator"] = annotator
                if notes:
                    m["notes"] = notes
                found = True
                break

        if not found:
            raise KeyError(f"Utterance '{utterance_id}' not found in manifest.")
        self.save_manifest(manifest)
        print(f"Updated utterance {utterance_id} -> status='{status}'")

    def annotate_word(
        self,
        utterance_id: str,
        word_idx: int,
        word: str,
        start_time: float,
        end_time: float,
        language: str,
        confidence: str,
        annotator: str,
        notes: str = "",
    ) -> None:
        if language not in VALID_LANGUAGES:
            raise ValueError(f"Invalid language '{language}'. Must be one of {VALID_LANGUAGES}")
        if confidence not in VALID_CONFIDENCES:
            raise ValueError(f"Invalid confidence '{confidence}'. Must be one of {VALID_CONFIDENCES}")
        if not annotator:
            raise ValueError("Annotator identity is required.")
        if end_time <= start_time:
            raise ValueError(f"End time ({end_time}) must be strictly greater than start time ({start_time}).")

        words = self.load_words()
        duration = round(end_time - start_time, 2)
        new_row = {
            "utterance_id": utterance_id,
            "word_idx": word_idx,
            "word": word,
            "start_time": start_time,
            "end_time": end_time,
            "duration": duration,
            "language": language,
            "confidence": confidence,
            "annotator": annotator,
            "notes": notes,
        }

        # Update or append
        replaced = False
        for i, w in enumerate(words):
            if w["utterance_id"] == utterance_id and w["word_idx"] == word_idx:
                words[i] = new_row
                replaced = True
                break
        if not replaced:
            words.append(new_row)

        words.sort(key=lambda x: (x["utterance_id"], x["word_idx"]))
        self.save_words(words)
        safe_word = word.encode("ascii", "backslashreplace").decode("ascii")
        print(f"Saved word {utterance_id}[{word_idx}] '{safe_word}' ({language}, {confidence})")

    def annotate_boundary(
        self,
        utterance_id: str,
        left_word_idx: int,
        right_word_idx: int,
        left_word: str,
        right_word: str,
        boundary_time: float,
        transition: str,
        confidence: str,
        annotator: str,
        notes: str = "",
    ) -> None:
        if transition not in VALID_TRANSITIONS:
            raise ValueError(f"Invalid transition '{transition}'. Must be one of {VALID_TRANSITIONS}")
        if confidence not in VALID_CONFIDENCES:
            raise ValueError(f"Invalid confidence '{confidence}'. Must be one of {VALID_CONFIDENCES}")
        if not annotator:
            raise ValueError("Annotator identity is required.")

        boundaries = self.load_boundaries()
        new_row = {
            "utterance_id": utterance_id,
            "left_word_idx": left_word_idx,
            "right_word_idx": right_word_idx,
            "left_word": left_word,
            "right_word": right_word,
            "boundary_time": boundary_time,
            "transition": transition,
            "confidence": confidence,
            "annotator": annotator,
            "notes": notes,
        }

        replaced = False
        for i, b in enumerate(boundaries):
            if b["utterance_id"] == utterance_id and b["left_word_idx"] == left_word_idx and b["right_word_idx"] == right_word_idx:
                boundaries[i] = new_row
                replaced = True
                break
        if not replaced:
            boundaries.append(new_row)

        boundaries.sort(key=lambda x: (x["utterance_id"], x["left_word_idx"]))
        self.save_boundaries(boundaries)
        print(f"Saved boundary {utterance_id}[{left_word_idx}->{right_word_idx}] {transition} at {boundary_time:.2f}s")

    def extract_audio_slice(self, utterance_id: str, output_path: str | Path, padding_sec: float = 0.2) -> Path:
        manifest = self.load_manifest()
        m_row = next((m for m in manifest if m["utterance_id"] == utterance_id), None)
        if not m_row:
            raise KeyError(f"Utterance '{utterance_id}' not found in manifest.")

        rec_id = m_row["recording_id"]
        wav_path = self.dataset_dir / f"{rec_id}.wav"
        if not wav_path.exists():
            # Check wav.scp
            wav_scp = self.dataset_dir / "transcripts" / "wav.scp"
            if wav_scp.exists():
                for line in wav_scp.read_text(encoding="utf-8").splitlines():
                    if line.startswith(f"{rec_id} "):
                        wav_path = self.dataset_dir / line.split(maxsplit=1)[1]
                        break

        if not wav_path.exists():
            raise FileNotFoundError(f"Audio file for recording {rec_id} not found at {wav_path}")

        samples, sr = sf.read(str(wav_path), dtype="float32")
        start_samp = max(0, int((m_row["start_time"] - padding_sec) * sr))
        end_samp = min(len(samples), int((m_row["end_time"] + padding_sec) * sr))

        slice_data = samples[start_samp:end_samp]
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_file), slice_data, sr)
        print(f"Extracted audio slice for {utterance_id} ({len(slice_data)/sr:.2f}s) to {out_file}")
        return out_file

    def get_status_summary(self) -> Dict[str, Any]:
        manifest = self.load_manifest()
        words = self.load_words()
        boundaries = self.load_boundaries()

        status_counts = {"pending": 0, "annotated": 0, "needs_review": 0, "unusable": 0}
        for m in manifest:
            st = m.get("status", "pending")
            status_counts[st] = status_counts.get(st, 0) + 1

        lang_counts = {"hi": 0, "en": 0, "other": 0}
        for w in words:
            l = w.get("language")
            if l in lang_counts:
                lang_counts[l] += 1

        return {
            "total_utterances": len(manifest),
            "status_distribution": status_counts,
            "total_words_annotated": len(words),
            "language_distribution": lang_counts,
            "total_boundaries_annotated": len(boundaries),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotation App & Management CLI")
    subparsers = parser.add_subparsers(dest="command")

    # status
    subparsers.add_parser("status", help="Show annotation progress and manifest status")

    # mark-unusable
    unusable_p = subparsers.add_parser("mark-unusable", help="Mark sample as unusable with reason")
    unusable_p.add_argument("--utterance", required=True)
    unusable_p.add_argument("--reason", required=True)
    unusable_p.add_argument("--annotator", default="annotator_1")

    # mark-review
    review_p = subparsers.add_parser("mark-review", help="Mark sample as needs_review with notes")
    review_p.add_argument("--utterance", required=True)
    review_p.add_argument("--reason", required=True)
    review_p.add_argument("--annotator", default="annotator_1")

    # annotate-word
    word_p = subparsers.add_parser("annotate-word", help="Save word annotation")
    word_p.add_argument("--utterance", required=True)
    word_p.add_argument("--word-idx", type=int, required=True)
    word_p.add_argument("--word", required=True)
    word_p.add_argument("--start", type=float, required=True)
    word_p.add_argument("--end", type=float, required=True)
    word_p.add_argument("--lang", choices=list(VALID_LANGUAGES), required=True)
    word_p.add_argument("--conf", choices=list(VALID_CONFIDENCES), default="high")
    word_p.add_argument("--annotator", required=True)
    word_p.add_argument("--notes", default="")

    # annotate-boundary
    bound_p = subparsers.add_parser("annotate-boundary", help="Save code-switch boundary annotation")
    bound_p.add_argument("--utterance", required=True)
    bound_p.add_argument("--left-idx", type=int, required=True)
    bound_p.add_argument("--right-idx", type=int, required=True)
    bound_p.add_argument("--left-word", required=True)
    bound_p.add_argument("--right-word", required=True)
    bound_p.add_argument("--time", type=float, required=True)
    bound_p.add_argument("--transition", choices=list(VALID_TRANSITIONS), required=True)
    bound_p.add_argument("--conf", choices=list(VALID_CONFIDENCES), default="high")
    bound_p.add_argument("--annotator", required=True)
    bound_p.add_argument("--notes", default="")

    # extract-audio
    audio_p = subparsers.add_parser("extract-audio", help="Extract audio context for playback")
    audio_p.add_argument("--utterance", required=True)
    audio_p.add_argument("--out", default="scratch/temp_utterance.wav")

    # validate
    subparsers.add_parser("validate", help="Run validation checks on annotations")

    args = parser.parse_args()
    app = AnnotationApp()

    if args.command == "status":
        summ = app.get_status_summary()
        print("=== Annotation Progress Summary ===")
        print(json.dumps(summ, indent=2))

    elif args.command == "mark-unusable":
        app.update_utterance_status(args.utterance, "unusable", annotator=args.annotator, notes=args.reason)

    elif args.command == "mark-review":
        app.update_utterance_status(args.utterance, "needs_review", annotator=args.annotator, notes=args.reason)

    elif args.command == "annotate-word":
        app.annotate_word(
            utterance_id=args.utterance,
            word_idx=args.word_idx,
            word=args.word,
            start_time=args.start,
            end_time=args.end,
            language=args.lang,
            confidence=args.conf,
            annotator=args.annotator,
            notes=args.notes,
        )

    elif args.command == "annotate-boundary":
        app.annotate_boundary(
            utterance_id=args.utterance,
            left_word_idx=args.left_idx,
            right_word_idx=args.right_idx,
            left_word=args.left_word,
            right_word=args.right_word,
            boundary_time=args.time,
            transition=args.transition,
            confidence=args.conf,
            annotator=args.annotator,
            notes=args.notes,
        )

    elif args.command == "extract-audio":
        app.extract_audio_slice(args.utterance, args.out)

    elif args.command == "validate":
        manifest = app.load_manifest()
        words = app.load_words()
        boundaries = app.load_boundaries()
        res = validate_annotations_data(manifest, words, boundaries)
        print(f"Valid: {res['is_valid']}, Errors: {res['error_count']}, Warnings: {res['warning_count']}")
        for err in res["errors"]:
            print("ERROR:", err)
        for warn in res["warnings"]:
            print("WARN:", warn)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
