"""Human annotation workflow for word-level language ground truth.

This module creates a small, deterministic annotation subset from existing
Qwen validation outputs. It never runs ASR and never pre-fills gold labels from
Stage 3.1 or Stage 3.2 predictions.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.stage3_analysis import classify_script


ANNOTATION_VERSION = "1.0"
DEFAULT_SEED = 42
DEFAULT_REQUESTED_SEGMENTS = 30
DEFAULT_GOLD_TOKENS = 200
VALID_LABELS = {"hi", "en", "other", "uncertain"}
VALID_CONFIDENCE = {"high", "medium", "low"}
VALID_STATUS = {"pending", "in_progress", "complete"}
TECHNICAL_TERMS = {
    "background",
    "box",
    "button",
    "canvas",
    "click",
    "command",
    "connection",
    "copy",
    "design",
    "dialog",
    "file",
    "font",
    "format",
    "impress",
    "insert",
    "layout",
    "libreoffice",
    "linux",
    "menu",
    "operating",
    "option",
    "proxy",
    "save",
    "settings",
    "slide",
    "system",
    "thumbnail",
    "tutorial",
    "ubuntu",
    "window",
}


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def whitespace_tokens(text: str) -> list[str]:
    return text.split() if text else []


def local_context(tokens: list[str], position: int, window: int = 3) -> dict[str, list[str] | str]:
    return {
        "previous_tokens": tokens[max(0, position - window) : position],
        "current_token": tokens[position],
        "next_tokens": tokens[position + 1 : position + 1 + window],
    }


def token_id(utt_id: str, position: int) -> str:
    return f"{utt_id}::tok_{position:04d}"


def segment_id(segment: dict[str, Any]) -> str:
    return segment.get("segment_id") or segment.get("utt_id")


def build_stage3_2_index(stage3_2_segments: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    index: dict[str, dict[int, dict[str, Any]]] = {}
    for segment in stage3_2_segments:
        index[segment["utt_id"]] = {token["position"]: token for token in segment.get("tokens", [])}
    return index


def build_cross_script_index(cross_script_pairs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "likely_same_lexical_item": 0, "examples": []})
    for pair in cross_script_pairs:
        item = grouped[pair["utt_id"]]
        item["count"] += 1
        if pair.get("classification") == "likely_same_lexical_item":
            item["likely_same_lexical_item"] += 1
        if len(item["examples"]) < 5:
            item["examples"].append(
                {
                    "reference_token": pair["reference_token"],
                    "prediction_token": pair["prediction_token"],
                    "direction": pair["direction"],
                    "classification": pair["classification"],
                }
            )
    return dict(grouped)


def segment_features(
    segment: dict[str, Any],
    stage3_2_index: dict[str, dict[int, dict[str, Any]]],
    cross_script_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    utt_id = segment["utt_id"]
    stage_tokens = stage3_2_index.get(utt_id, {})
    disagreements = [
        token
        for token in stage_tokens.values()
        if token.get("script") in {"hi", "en"} and token.get("language") != token.get("script")
    ]
    dev_english_candidates = [
        token
        for token in stage_tokens.values()
        if token.get("script") == "hi" and token.get("language") == "en"
    ]
    cross = cross_script_index.get(utt_id, {"count": 0, "likely_same_lexical_item": 0, "examples": []})
    categories = set(segment.get("categories") or [segment.get("category")] if segment.get("category") else [])
    return {
        "utt_id": utt_id,
        "categories": sorted(category for category in categories if category),
        "has_hindi_dominant": "hindi_dominant" in categories,
        "has_mixed": "mixed" in categories,
        "has_latin_heavy": "latin_heavy" in categories,
        "has_frequent_switch": "frequent_switch" in categories,
        "has_technical": "technical" in categories,
        "cross_script_substitutions": cross["count"],
        "likely_transliteration_equivalents": cross["likely_same_lexical_item"],
        "stage3_1_stage3_2_disagreements": len(disagreements),
        "devanagari_technical_english_candidates": len(dev_english_candidates),
        "selection_score": selection_score(segment, cross["count"], cross["likely_same_lexical_item"], len(disagreements), len(dev_english_candidates)),
    }


def selection_score(
    segment: dict[str, Any],
    cross_script_count: int,
    likely_equivalents: int,
    disagreements: int,
    dev_english_candidates: int,
) -> int:
    categories = set(segment.get("categories") or [])
    score = 0
    score += 5 if "mixed" in categories else 0
    score += 4 if "frequent_switch" in categories else 0
    score += 4 if "technical" in categories else 0
    score += 3 if "latin_heavy" in categories else 0
    score += 2 if "hindi_dominant" in categories else 0
    score += min(cross_script_count, 10) * 2
    score += likely_equivalents * 3
    score += disagreements * 5
    score += dev_english_candidates * 5
    return score


def select_segments(
    qwen_segments: list[dict[str, Any]],
    stage3_2_segments: list[dict[str, Any]],
    cross_script_pairs: list[dict[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    requested_segments: int = DEFAULT_REQUESTED_SEGMENTS,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    successful = [segment for segment in qwen_segments if segment.get("status", "success") == "success"]
    stage3_2_index = build_stage3_2_index(stage3_2_segments)
    cross_script_index = build_cross_script_index(cross_script_pairs)
    features = {
        segment["utt_id"]: segment_features(segment, stage3_2_index, cross_script_index)
        for segment in successful
    }

    rng = random.Random(seed)
    shuffled = list(successful)
    rng.shuffle(shuffled)
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    criteria = [
        ("hindi_dominant", lambda feature: feature["has_hindi_dominant"]),
        ("mixed", lambda feature: feature["has_mixed"]),
        ("latin_heavy", lambda feature: feature["has_latin_heavy"]),
        ("frequent_switch", lambda feature: feature["has_frequent_switch"]),
        ("technical", lambda feature: feature["has_technical"]),
        ("cross_script_substitutions", lambda feature: feature["cross_script_substitutions"] > 0),
        ("likely_transliteration_equivalents", lambda feature: feature["likely_transliteration_equivalents"] > 0),
        ("stage3_disagreements", lambda feature: feature["stage3_1_stage3_2_disagreements"] > 0),
        ("devanagari_technical_english_candidates", lambda feature: feature["devanagari_technical_english_candidates"] > 0),
    ]

    for _name, predicate in criteria:
        candidates = [
            segment
            for segment in shuffled
            if segment["utt_id"] not in selected_ids and predicate(features[segment["utt_id"]])
        ]
        if candidates:
            best = max(candidates, key=lambda segment: (features[segment["utt_id"]]["selection_score"], segment["utt_id"]))
            selected.append(best)
            selected_ids.add(best["utt_id"])

    remaining = [segment for segment in shuffled if segment["utt_id"] not in selected_ids]
    remaining.sort(key=lambda segment: (-features[segment["utt_id"]]["selection_score"], segment["utt_id"]))
    for segment in remaining:
        if len(selected) >= requested_segments:
            break
        selected.append(segment)
        selected_ids.add(segment["utt_id"])

    selected.sort(key=lambda segment: segment["utt_id"])
    return selected[:requested_segments], features


def create_selection_manifest(
    selected_segments: list[dict[str, Any]],
    features: dict[str, dict[str, Any]],
    *,
    seed: int,
    requested_segments: int,
) -> dict[str, Any]:
    return {
        "seed": seed,
        "requested_segments": requested_segments,
        "selected_segments": [
            {
                "utt_id": segment["utt_id"],
                "speaker_id": segment.get("speaker_id"),
                "recording_id": segment.get("recording_id"),
                "start": segment.get("start"),
                "end": segment.get("end"),
                "categories": segment.get("categories", []),
            }
            for segment in selected_segments
        ],
        "selection_reasons": {
            segment["utt_id"]: {
                "categories": features[segment["utt_id"]]["categories"],
                "cross_script_substitutions": features[segment["utt_id"]]["cross_script_substitutions"],
                "likely_transliteration_equivalents": features[segment["utt_id"]]["likely_transliteration_equivalents"],
                "stage3_1_stage3_2_disagreements": features[segment["utt_id"]]["stage3_1_stage3_2_disagreements"],
                "devanagari_technical_english_candidates": features[segment["utt_id"]]["devanagari_technical_english_candidates"],
                "selection_score": features[segment["utt_id"]]["selection_score"],
            }
            for segment in selected_segments
        },
    }


def create_annotation_document(
    selected_segments: list[dict[str, Any]],
    stage3_2_segments: list[dict[str, Any]],
    *,
    seed: int,
    annotator: str = "annotator_1",
) -> dict[str, Any]:
    stage3_2_index = build_stage3_2_index(stage3_2_segments)
    return {
        "metadata": {
            "version": ANNOTATION_VERSION,
            "seed": seed,
            "annotator": "primary",
            "annotators": [annotator],
            "labels": ["hi", "en", "other", "uncertain"],
            "confidence_values": ["high", "medium", "low"],
            "note": "Gold labels are intentionally blank. Stage predictions are comparison aids only, not ground truth.",
        },
        "segments": [create_annotation_segment(segment, stage3_2_index, annotator) for segment in selected_segments],
    }


def create_annotation_segment(
    segment: dict[str, Any],
    stage3_2_index: dict[str, dict[int, dict[str, Any]]],
    annotator: str,
) -> dict[str, Any]:
    tokens = whitespace_tokens(segment.get("prediction", ""))
    stage_tokens = stage3_2_index.get(segment["utt_id"], {})
    return {
        "utt_id": segment["utt_id"],
        "speaker_id": segment.get("speaker_id"),
        "recording_id": segment.get("recording_id"),
        "start": segment.get("start"),
        "end": segment.get("end"),
        "categories": segment.get("categories", []),
        "status": "pending",
        "reference": segment.get("reference", ""),
        "prediction": segment.get("prediction", ""),
        "tokens": [
            create_annotation_token(segment["utt_id"], tokens, position, stage_tokens.get(position, {}), annotator)
            for position in range(len(tokens))
        ],
    }


def create_annotation_token(
    utt_id: str,
    tokens: list[str],
    position: int,
    stage3_2_token: dict[str, Any],
    annotator: str,
) -> dict[str, Any]:
    token = tokens[position]
    script = classify_script(token)
    stage3_2_language = stage3_2_token.get("language")
    return {
        "token_id": token_id(utt_id, position),
        "position": position,
        "token": token,
        "script": script,
        "stage3_1_prediction": script,
        "stage3_2_prediction": stage3_2_language,
        "stage3_2_confidence": stage3_2_token.get("attribution_confidence"),
        "context": local_context(tokens, position),
        "gold_language": None,
        "annotator_confidence": None,
        "notes": "",
        "annotations": {
            annotator: {
                "label": None,
                "confidence": None,
                "notes": "",
            }
        },
    }


def validate_annotations(annotation_doc: dict[str, Any], *, require_complete: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    seen_token_ids: set[str] = set()
    if "segments" not in annotation_doc or not isinstance(annotation_doc["segments"], list):
        errors.append("Missing or malformed segments list.")
        return {"valid": False, "errors": errors, "warnings": warnings}

    for segment_index, segment in enumerate(annotation_doc["segments"]):
        utt_id = segment.get("utt_id")
        if not utt_id:
            errors.append(f"Segment {segment_index} missing utt_id.")
        if segment.get("status") not in VALID_STATUS:
            errors.append(f"Segment {utt_id or segment_index} has invalid status: {segment.get('status')}")
        tokens = segment.get("tokens")
        if not isinstance(tokens, list):
            errors.append(f"Segment {utt_id or segment_index} missing tokens list.")
            continue
        for expected_position, token in enumerate(tokens):
            current_id = token.get("token_id")
            if not current_id:
                errors.append(f"Segment {utt_id} token {expected_position} missing token_id.")
            elif current_id in seen_token_ids:
                errors.append(f"Duplicate token_id: {current_id}")
            else:
                seen_token_ids.add(current_id)
            if token.get("position") != expected_position:
                errors.append(f"Token {current_id} has inconsistent position {token.get('position')} expected {expected_position}.")
            label = token.get("gold_language")
            confidence = token.get("annotator_confidence")
            if label is not None and label not in VALID_LABELS:
                errors.append(f"Token {current_id} has invalid gold_language: {label}")
            if confidence is not None and confidence not in VALID_CONFIDENCE:
                errors.append(f"Token {current_id} has invalid annotator_confidence: {confidence}")
            if require_complete and label is None:
                errors.append(f"Token {current_id} is missing gold_language.")
            annotations = token.get("annotations", {})
            if not isinstance(annotations, dict):
                errors.append(f"Token {current_id} has malformed annotations field.")
            else:
                for annotator, payload in annotations.items():
                    annotator_label = payload.get("label")
                    annotator_confidence = payload.get("confidence")
                    if annotator_label is not None and annotator_label not in VALID_LABELS:
                        errors.append(f"Token {current_id} annotator {annotator} has invalid label: {annotator_label}")
                    if annotator_confidence is not None and annotator_confidence not in VALID_CONFIDENCE:
                        errors.append(f"Token {current_id} annotator {annotator} has invalid confidence: {annotator_confidence}")
        status = infer_segment_status(segment)
        if segment.get("status") != status:
            warnings.append(f"Segment {utt_id} status is {segment.get('status')} but inferred status is {status}.")
    return {"valid": not errors, "errors": errors, "warnings": warnings}


def infer_segment_status(segment: dict[str, Any]) -> str:
    tokens = segment.get("tokens", [])
    labels = [token.get("gold_language") for token in tokens]
    if not tokens or all(label is None for label in labels):
        return "pending"
    if all(label in VALID_LABELS for label in labels):
        return "complete"
    return "in_progress"


def refresh_statuses(annotation_doc: dict[str, Any]) -> dict[str, Any]:
    for segment in annotation_doc.get("segments", []):
        segment["status"] = infer_segment_status(segment)
    return annotation_doc


def update_token_annotation(
    annotation_doc: dict[str, Any],
    token_id_value: str,
    label: str,
    confidence: str,
    *,
    annotator: str = "annotator_1",
    notes: str = "",
) -> dict[str, Any]:
    if label not in VALID_LABELS:
        raise ValueError(f"Invalid label: {label}")
    if confidence not in VALID_CONFIDENCE:
        raise ValueError(f"Invalid confidence: {confidence}")
    for segment in annotation_doc.get("segments", []):
        for token in segment.get("tokens", []):
            if token.get("token_id") == token_id_value:
                token["gold_language"] = label
                token["annotator_confidence"] = confidence
                token["notes"] = notes
                token.setdefault("annotations", {})[annotator] = {
                    "label": label,
                    "confidence": confidence,
                    "notes": notes,
                }
                refresh_statuses(annotation_doc)
                return annotation_doc
    raise KeyError(f"Token not found: {token_id_value}")


def normalize_token_text(value: str | None) -> str:
    return re.sub(r"^\W+|\W+$", "", value or "", flags=re.UNICODE).lower()


def build_cross_script_pair_index(cross_script_pairs: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    index: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for pair in cross_script_pairs:
        utt_id = pair.get("utt_id")
        if not utt_id:
            continue
        for key in ("reference_token", "prediction_token"):
            normalized = normalize_token_text(pair.get(key))
            if normalized:
                index[utt_id][normalized].append(pair)
    return {utt_id: dict(tokens) for utt_id, tokens in index.items()}


def flatten_annotation_tokens(annotation_doc: dict[str, Any]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for segment in annotation_doc.get("segments", []):
        for token in segment.get("tokens", []):
            item = dict(token)
            item["segment_id"] = segment_id(segment)
            item["utt_id"] = segment.get("utt_id")
            item["speaker_id"] = segment.get("speaker_id")
            item["recording_id"] = segment.get("recording_id")
            item["start"] = segment.get("start")
            item["end"] = segment.get("end")
            item["segment_categories"] = list(segment.get("categories", []))
            item["reference"] = segment.get("reference", "")
            item["prediction"] = segment.get("prediction", "")
            flattened.append(item)
    return flattened


def gold_token_categories(
    token: dict[str, Any],
    cross_script_index: dict[str, dict[str, list[dict[str, Any]]]],
) -> tuple[list[str], list[dict[str, Any]]]:
    categories: set[str] = set()
    script = token.get("script")
    stage3_2 = token.get("stage3_2_prediction")
    stage3_1 = token.get("stage3_1_prediction")
    if script:
        categories.add(f"script_{script}")
    if script in {"hi", "en"} and stage3_2 in {"hi", "en", "other"}:
        categories.add(f"stage3_2_{stage3_2}_script_{script}")
    if script == "hi" and stage3_2 == "en":
        categories.add("english_devanagari_candidate")
    if script == "en" and stage3_2 == "hi":
        categories.add("romanized_hindi_candidate")
    if script == "other" or stage3_2 == "other":
        categories.add("other_numeric_punctuation")
    if stage3_1 != stage3_2:
        categories.add("stage3_disagreement")

    segment_categories = set(token.get("segment_categories", []))
    if "mixed" in segment_categories:
        categories.add("mixed_segment")
    if "frequent_switch" in segment_categories:
        categories.add("frequent_switch_segment")
    if "technical" in segment_categories:
        categories.add("technical_segment")

    normalized = normalize_token_text(token.get("token"))
    if normalized in TECHNICAL_TERMS:
        categories.add("technical_token")

    lexical_pairs = cross_script_index.get(token.get("utt_id"), {}).get(normalized, [])
    if lexical_pairs:
        categories.add("cross_script")
        for pair in lexical_pairs:
            classification = pair.get("classification")
            if classification:
                categories.add(f"lexical_{classification}")

    if token.get("stage3_2_confidence") is not None and token.get("stage3_2_confidence") < 0.8:
        categories.add("low_stage3_2_confidence")

    return sorted(categories), lexical_pairs


def gold_selection_score(token: dict[str, Any]) -> int:
    categories = set(token.get("selection_categories", []))
    score = 0
    weights = {
        "stage3_disagreement": 12,
        "cross_script": 10,
        "lexical_likely_same_lexical_item": 10,
        "lexical_uncertain": 9,
        "lexical_different_lexical_item": 7,
        "english_devanagari_candidate": 11,
        "romanized_hindi_candidate": 11,
        "technical_token": 8,
        "technical_segment": 3,
        "frequent_switch_segment": 5,
        "mixed_segment": 3,
        "low_stage3_2_confidence": 4,
        "other_numeric_punctuation": 6,
    }
    for category, weight in weights.items():
        if category in categories:
            score += weight
    return score


def prepare_gold_candidates(
    source_annotation_doc: dict[str, Any],
    cross_script_pairs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    cross_script_index = build_cross_script_pair_index(cross_script_pairs or [])
    candidates = []
    for token in flatten_annotation_tokens(source_annotation_doc):
        categories, lexical_pairs = gold_token_categories(token, cross_script_index)
        token["selection_categories"] = categories
        token["lexical_normalization"] = [
            {
                "reference_token": pair.get("reference_token"),
                "prediction_token": pair.get("prediction_token"),
                "direction": pair.get("direction"),
                "classification": pair.get("classification"),
                "confidence": pair.get("confidence"),
                "lexical_similarity_score": pair.get("lexical_similarity_score"),
                "reason": pair.get("reason"),
            }
            for pair in lexical_pairs
        ]
        token["selection_score"] = gold_selection_score(token)
        candidates.append(token)
    return candidates


def select_gold_tokens(
    source_annotation_doc: dict[str, Any],
    cross_script_pairs: list[dict[str, Any]] | None = None,
    *,
    seed: int = DEFAULT_SEED,
    requested_tokens: int = DEFAULT_GOLD_TOKENS,
) -> list[dict[str, Any]]:
    candidates = prepare_gold_candidates(source_annotation_doc, cross_script_pairs)
    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    by_id = {token["token_id"]: token for token in shuffled}
    selected_ids: list[str] = []
    seen: set[str] = set()

    quotas = [
        ("stage3_disagreement", 40),
        ("cross_script", 45),
        ("lexical_likely_same_lexical_item", 20),
        ("lexical_uncertain", 15),
        ("lexical_different_lexical_item", 20),
        ("english_devanagari_candidate", 25),
        ("romanized_hindi_candidate", 15),
        ("technical_token", 45),
        ("other_numeric_punctuation", 10),
        ("stage3_2_hi_script_hi", 35),
        ("stage3_2_en_script_en", 35),
        ("mixed_segment", 45),
        ("frequent_switch_segment", 45),
    ]

    def add_from_pool(category: str, count: int) -> None:
        pool = [
            token
            for token in shuffled
            if token["token_id"] not in seen and category in token.get("selection_categories", [])
        ]
        pool.sort(key=lambda token: (-token["selection_score"], token["segment_id"], token["position"], token["token_id"]))
        for token in pool[:count]:
            if len(selected_ids) >= requested_tokens:
                return
            seen.add(token["token_id"])
            selected_ids.append(token["token_id"])

    for category, count in quotas:
        add_from_pool(category, count)
        if len(selected_ids) >= requested_tokens:
            break

    remaining = [token for token in shuffled if token["token_id"] not in seen]
    remaining.sort(key=lambda token: (-token["selection_score"], token["segment_id"], token["position"], token["token_id"]))
    for token in remaining:
        if len(selected_ids) >= requested_tokens:
            break
        seen.add(token["token_id"])
        selected_ids.append(token["token_id"])

    selected = [by_id[token_id_value] for token_id_value in selected_ids[:requested_tokens]]
    selected.sort(key=lambda token: (token["segment_id"], token["position"], token["token_id"]))
    return selected


def create_gold_token(token: dict[str, Any]) -> dict[str, Any]:
    return {
        "token_id": token["token_id"],
        "segment_id": token["segment_id"],
        "utt_id": token.get("utt_id"),
        "speaker_id": token.get("speaker_id"),
        "recording_id": token.get("recording_id"),
        "start": token.get("start"),
        "end": token.get("end"),
        "position": token.get("position"),
        "token": token.get("token"),
        "script": token.get("script"),
        "stage3_1_prediction": token.get("stage3_1_prediction"),
        "stage3_2_prediction": token.get("stage3_2_prediction"),
        "stage3_2_confidence": token.get("stage3_2_confidence"),
        "context": token.get("context", {}),
        "reference": token.get("reference", ""),
        "prediction": token.get("prediction", ""),
        "segment_categories": token.get("segment_categories", []),
        "selection_categories": token.get("selection_categories", []),
        "selection_score": token.get("selection_score", 0),
        "lexical_normalization": token.get("lexical_normalization", []),
        "gold_language": None,
        "annotator_confidence": None,
        "notes": "",
        "status": "pending",
    }


def create_gold_annotation_document(selected_tokens: list[dict[str, Any]], *, seed: int) -> dict[str, Any]:
    return {
        "metadata": {
            "version": "gold-1.0",
            "source": "outputs/annotation/annotations.json",
            "seed": seed,
            "labels": ["hi", "en", "other", "uncertain"],
            "confidence_values": ["high", "medium", "low"],
            "status_values": ["pending", "in_progress", "complete"],
            "note": "Gold labels are intentionally blank. Stage 3.1 and Stage 3.2 predictions are system outputs, not annotation answers.",
        },
        "tokens": [create_gold_token(token) for token in selected_tokens],
    }


def gold_annotation_status(gold_doc: dict[str, Any]) -> dict[str, Any]:
    tokens = gold_doc.get("tokens", [])
    label_counts = Counter()
    status_counts = Counter()
    for token in tokens:
        status_counts[token.get("status", "pending")] += 1
        label = token.get("gold_language")
        label_counts[label if label is not None else "unlabeled"] += 1
    completed = sum(1 for token in tokens if token.get("gold_language") is not None)
    return {
        "total_gold_subset_tokens": len(tokens),
        "completed": completed,
        "pending": len(tokens) - completed,
        "status_distribution": dict(status_counts),
        "label_distribution": dict(label_counts),
    }


def validate_gold_annotations(gold_doc: dict[str, Any], *, require_complete: bool = False) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    tokens = gold_doc.get("tokens")
    if not isinstance(tokens, list):
        return {"valid": False, "errors": ["Missing or malformed tokens list."], "warnings": warnings}
    seen_ids: set[str] = set()
    required = {
        "token_id",
        "segment_id",
        "position",
        "token",
        "script",
        "stage3_1_prediction",
        "stage3_2_prediction",
        "gold_language",
        "annotator_confidence",
        "notes",
        "status",
    }
    for index, token in enumerate(tokens):
        missing = sorted(field for field in required if field not in token)
        if missing:
            errors.append(f"Token {index} missing required fields: {', '.join(missing)}")
        token_id_value = token.get("token_id")
        if not token_id_value:
            errors.append(f"Token {index} missing token_id.")
        elif token_id_value in seen_ids:
            errors.append(f"Duplicate token_id: {token_id_value}")
        else:
            seen_ids.add(token_id_value)
        label = token.get("gold_language")
        confidence = token.get("annotator_confidence")
        status = token.get("status")
        if label is not None and label not in VALID_LABELS:
            errors.append(f"Token {token_id_value} has invalid gold_language: {label}")
        if confidence is not None and confidence not in VALID_CONFIDENCE:
            errors.append(f"Token {token_id_value} has invalid annotator_confidence: {confidence}")
        if status not in VALID_STATUS:
            errors.append(f"Token {token_id_value} has invalid status: {status}")
        inferred = "complete" if label in VALID_LABELS else "pending"
        if label is None and status == "complete":
            warnings.append(f"Token {token_id_value} is complete but has no gold_language.")
        if require_complete and label is None:
            errors.append(f"Token {token_id_value} is missing gold_language.")
        if label is not None and status != inferred and status != "in_progress":
            warnings.append(f"Token {token_id_value} status is {status} but inferred status is {inferred}.")
    return {"valid": not errors, "errors": errors, "warnings": warnings}


def compare_gold_annotation_documents(
    template_doc: dict[str, Any],
    candidate_doc: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    template_tokens = template_doc.get("tokens", [])
    candidate_tokens = candidate_doc.get("tokens", [])
    if len(template_tokens) != len(candidate_tokens):
        errors.append(f"Token count differs: template={len(template_tokens)} candidate={len(candidate_tokens)}")

    template_ids = [token.get("token_id") for token in template_tokens]
    candidate_ids = [token.get("token_id") for token in candidate_tokens]
    for name, ids in (("template", template_ids), ("candidate", candidate_ids)):
        duplicates = [token_id_value for token_id_value, count in Counter(ids).items() if count > 1]
        if duplicates:
            errors.append(f"{name} duplicate token IDs: {duplicates}")
        if None in ids:
            errors.append(f"{name} has missing token_id")

    if set(template_ids) != set(candidate_ids):
        errors.append(
            f"Token ID sets differ: template_only={len(set(template_ids) - set(candidate_ids))} "
            f"candidate_only={len(set(candidate_ids) - set(template_ids))}"
        )
    if template_ids != candidate_ids:
        errors.append("Position/token ordering differs.")

    immutable_fields = ["token_id", "token", "segment_id", "position", "stage3_1_prediction", "stage3_2_prediction"]
    for index, (template_token, candidate_token) in enumerate(zip(template_tokens, candidate_tokens)):
        token_id_value = template_token.get("token_id") or candidate_token.get("token_id") or f"index {index}"
        for field in immutable_fields:
            if template_token.get(field) != candidate_token.get(field):
                errors.append(
                    f"{token_id_value}: {field} differs: "
                    f"{template_token.get(field)!r} != {candidate_token.get(field)!r}"
                )

    validation = validate_gold_annotations(candidate_doc, require_complete=True)
    errors.extend(validation["errors"])
    for token in candidate_tokens:
        if token.get("status") != "complete":
            errors.append(f"{token.get('token_id')}: status is {token.get('status')!r}, expected 'complete'")

    summary = gold_annotation_status(candidate_doc)
    return {"valid": not errors, "errors": errors, "warnings": validation["warnings"], "summary": summary}


def gold_subset_statistics(gold_doc: dict[str, Any]) -> dict[str, Any]:
    tokens = gold_doc.get("tokens", [])
    category_counts = Counter(category for token in tokens for category in token.get("selection_categories", []))
    lexical_counts = Counter(
        item.get("classification")
        for token in tokens
        for item in token.get("lexical_normalization", [])
        if item.get("classification")
    )
    stage3_1_distribution = Counter(token.get("stage3_1_prediction") for token in tokens)
    stage3_2_distribution = Counter(token.get("stage3_2_prediction") for token in tokens)
    return {
        "total_tokens": len(tokens),
        "total_segments": len({token.get("segment_id") for token in tokens}),
        "script_distribution": dict(Counter(token.get("script") for token in tokens)),
        "stage3_1_distribution": dict(stage3_1_distribution),
        "stage3_2_distribution": dict(stage3_2_distribution),
        "cross_script_count": category_counts.get("cross_script", 0),
        "stage3_disagreement_count": category_counts.get("stage3_disagreement", 0),
        "technical_count": category_counts.get("technical_token", 0),
        "mixed_segment_count": category_counts.get("mixed_segment", 0),
        "frequent_switch_count": category_counts.get("frequent_switch_segment", 0),
        "lexical_normalization_counts": dict(lexical_counts),
        "multi_category_token_count": sum(1 for token in tokens if len(token.get("selection_categories", [])) > 1),
        "selection_category_distribution": dict(category_counts),
    }


def create_gold_selection_manifest(selected_tokens: list[dict[str, Any]], *, seed: int, requested_tokens: int) -> dict[str, Any]:
    return {
        "seed": seed,
        "requested_tokens": requested_tokens,
        "selected_tokens": [
            {
                "token_id": token["token_id"],
                "segment_id": token["segment_id"],
                "position": token.get("position"),
                "token": token.get("token"),
                "selection_categories": token.get("selection_categories", []),
                "selection_score": token.get("selection_score", 0),
            }
            for token in selected_tokens
        ],
    }


def gold_annotation_guidelines() -> str:
    return """Gold Language-Attribution Annotation Guidelines
==============================================

Core rule:
Annotate the language of the lexical item, not the Unicode script.

Valid gold_language labels:
- hi
- en
- other
- uncertain

Valid confidence values:
- high
- medium
- low

Examples:
- नमस्कार -> hi
- है -> hi
- tutorial -> en
- slide -> en
- स्लाइड -> en
- इन्सर्ट -> en
- कॉपी -> en
- फॉन्ट -> en
- फॉर्मेट -> en
- mera -> hi
- hai -> hi
- mein -> hi
- 334 -> other
- & -> other

Use uncertain only when the token cannot be confidently classified even after considering context or audio. Do not guess.

Important separation from predictions:
Stage 3.1 prediction != gold.
Stage 3.2 prediction != gold.

The prediction fields are system outputs that will later be evaluated against human annotation. Do not use them as annotation answers, and do not prefill gold labels from either system.

ASR and lexical normalization note:
Cross-script pairs such as स्लाइड/slide, इन्सर्ट/insert, कॉपी/copy, and फॉन्ट/font may represent the same English lexical item in different scripts. This guideline does not redefine WER or mark such pairs as ASR errors. It only governs human gold language-attribution labels.
"""


def run_create_gold(
    source_annotations: str | Path,
    cross_script_file: str | Path,
    output_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    requested_tokens: int = DEFAULT_GOLD_TOKENS,
) -> dict[str, Any]:
    source_doc = load_json(source_annotations)
    cross_script_pairs = load_json(cross_script_file) if Path(cross_script_file).exists() else []
    selected = select_gold_tokens(source_doc, cross_script_pairs, seed=seed, requested_tokens=requested_tokens)
    gold_doc = create_gold_annotation_document(selected, seed=seed)
    manifest = create_gold_selection_manifest(selected, seed=seed, requested_tokens=requested_tokens)
    stats = gold_subset_statistics(gold_doc)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    write_json(output_path / "gold_annotations.json", gold_doc)
    write_json(output_path / "selection_manifest.json", manifest)
    write_json(output_path / "subset_statistics.json", stats)
    (output_path / "annotation_guidelines.txt").write_text(gold_annotation_guidelines(), encoding="utf-8")
    return {"manifest": manifest, "statistics": stats, "validation": validate_gold_annotations(gold_doc)}


def annotation_status(annotation_doc: dict[str, Any]) -> dict[str, Any]:
    segment_statuses = Counter(segment.get("status") for segment in annotation_doc.get("segments", []))
    token_labels = Counter()
    total_tokens = 0
    labeled_tokens = 0
    for segment in annotation_doc.get("segments", []):
        for token in segment.get("tokens", []):
            total_tokens += 1
            label = token.get("gold_language")
            if label is None:
                token_labels["unlabeled"] += 1
            else:
                labeled_tokens += 1
                token_labels[label] += 1
    return {
        "segments": dict(segment_statuses),
        "total_segments": len(annotation_doc.get("segments", [])),
        "total_tokens": total_tokens,
        "labeled_tokens": labeled_tokens,
        "pending_tokens": total_tokens - labeled_tokens,
        "labels": dict(token_labels),
    }


def subset_statistics(selected_segments: list[dict[str, Any]], features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    category_counts = Counter(category for segment in selected_segments for category in segment.get("categories", []))
    total_tokens = sum(len(whitespace_tokens(segment.get("prediction", ""))) for segment in selected_segments)
    return {
        "selected_segments": len(selected_segments),
        "total_tokens": total_tokens,
        "category_distribution": dict(category_counts),
        "segments_containing_cross_script_substitutions": sum(
            1 for segment in selected_segments if features[segment["utt_id"]]["cross_script_substitutions"] > 0
        ),
        "segments_containing_stage3_1_stage3_2_disagreements": sum(
            1 for segment in selected_segments if features[segment["utt_id"]]["stage3_1_stage3_2_disagreements"] > 0
        ),
        "segments_containing_likely_transliteration_equivalents": sum(
            1 for segment in selected_segments if features[segment["utt_id"]]["likely_transliteration_equivalents"] > 0
        ),
        "segments_containing_devanagari_technical_english_candidates": sum(
            1 for segment in selected_segments if features[segment["utt_id"]]["devanagari_technical_english_candidates"] > 0
        ),
    }


def annotation_guidelines() -> str:
    return """Word-Level Language Annotation Guidelines
========================================

Labels:
- hi: Hindi lexical/language content, regardless of script.
- en: English lexical/language content, regardless of script.
- other: punctuation, symbols, standalone numbers, non-linguistic material, or non-Hindi/non-English material.
- uncertain: use only when the token cannot be confidently assigned from audio/context.

Core rule:
Script is not language. Do not automatically label Devanagari as hi or Latin as en.

Transliterated English:
Devanagari tokens such as स्लाइड, इन्सर्ट, कॉपी, फॉन्ट, डिजाइन, ट्यूटोरियल, मास्टर, लिनक्स may be English lexical items written in Devanagari. Label them en when the spoken lexical item is English.

Romanized Hindi:
Latin tokens such as mera, hai, kaise, mein may be Hindi lexical items written in Latin script. Label them hi when the spoken lexical item is Hindi.

Technical vocabulary:
Tokens such as slide, master, design, font, tutorial, background, layout, system are generally en when they are English technical terms.

Proper nouns/product names:
Linux, LibreOffice, GNU, Impress and similar product names should be labeled by spoken lexical identity, usually en, but use context and audio.

Numbers and punctuation:
Standalone numbers such as 334, 12, 16 and punctuation/symbols are normally other.

Audio and context:
Use the Qwen transcript, local token context, MUCS reference transcript, and the original audio segment identified by recording_id/start/end. MUCS reference is supporting context only; it must not be copied blindly into gold labels.

Stage predictions:
Stage 3.1 and Stage 3.2 columns are comparison aids. They are not ground truth and must not be accepted automatically.
"""


def run_create(
    qwen_file: str | Path,
    stage3_2_file: str | Path,
    cross_script_file: str | Path,
    output_dir: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    requested_segments: int = DEFAULT_REQUESTED_SEGMENTS,
) -> dict[str, Any]:
    qwen_segments = load_json(qwen_file)
    stage3_2_segments = load_json(stage3_2_file)
    cross_script_pairs = load_json(cross_script_file)
    selected, features = select_segments(
        qwen_segments,
        stage3_2_segments,
        cross_script_pairs,
        seed=seed,
        requested_segments=requested_segments,
    )
    manifest = create_selection_manifest(selected, features, seed=seed, requested_segments=requested_segments)
    annotations = create_annotation_document(selected, stage3_2_segments, seed=seed)
    stats = subset_statistics(selected, features)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    write_json(output_path / "selection_manifest.json", manifest)
    write_json(output_path / "annotations.json", annotations)
    write_json(output_path / "subset_statistics.json", stats)
    (output_path / "annotation_guidelines.txt").write_text(annotation_guidelines(), encoding="utf-8")
    return {"manifest": manifest, "statistics": stats, "validation": validate_annotations(annotations)}
