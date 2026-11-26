"""Output helpers for Whisper baseline transcription results."""

from __future__ import annotations

import json
from pathlib import Path


def write_outputs(result: dict, output_dir: str | Path, stem: str) -> tuple[Path, Path]:
    """Write structured JSON and readable TXT outputs."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_path = output_path / f"{stem}.json"
    txt_path = output_path / f"{stem}.txt"

    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    txt_path.write_text(format_transcript_text(result), encoding="utf-8")
    return json_path, txt_path


def format_transcript_text(result: dict) -> str:
    blocks: list[str] = []
    for segment in result.get("segments", []):
        start = _format_timestamp(segment.get("start"))
        end = _format_timestamp(segment.get("end"))
        text = segment.get("text", "").strip()
        blocks.append(f"[{start} --> {end}]\n{text}")

    if not blocks and result.get("text"):
        blocks.append(result["text"].strip())

    return "\n\n".join(blocks).strip() + "\n"


def _format_timestamp(value: float | int | None) -> str:
    if value is None:
        return "??:??.???"
    total_milliseconds = int(round(float(value) * 1000))
    minutes, milliseconds = divmod(total_milliseconds, 60_000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{minutes:02d}:{seconds:02d}.{milliseconds:03d}"

