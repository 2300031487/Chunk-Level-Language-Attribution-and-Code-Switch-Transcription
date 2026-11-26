"""Stage 3.2A controlled cross-script lexical-normalization analysis.

This module is an analysis tool only. It classifies cross-script substitutions
from the Stage 3.1 token alignment into coarse lexical-equivalence categories.
It does not implement language attribution, code-switch detection, or ASR.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.stage3_analysis import analyze_segment, classify_script


ANALYSIS_VERSION = "stage3.2a-controlled-lexical-normalization-v1"
CLASSIFICATIONS = ["likely_same_lexical_item", "different_lexical_item", "uncertain"]
DIRECTIONS = ["hi_to_en", "en_to_hi", "hi_to_other", "en_to_other", "other_to_hi", "other_to_en"]

SEED_LEXICON: list[dict[str, Any]] = [
    {"latin": "slide", "devanagari": ["स्लाइड", "सलाईड", "सलाईड़"]},
    {"latin": "insert", "devanagari": ["इन्सर्ट", "इंसर्ट"]},
    {"latin": "copy", "devanagari": ["कॉपी"]},
    {"latin": "font", "devanagari": ["फॉन्ट"]},
    {"latin": "design", "devanagari": ["डिजाइन", "डिज़ाइन"]},
    {"latin": "tutorial", "devanagari": ["ट्यूटोरियल", "टिटोरियल"]},
    {"latin": "spoken", "devanagari": ["स्पोकन", "इस्पोकेन"]},
    {"latin": "background", "devanagari": ["बैकग्राउंड", "बैकग्राउंड्स"]},
    {"latin": "layout", "devanagari": ["लेआउट"]},
    {"latin": "master", "devanagari": ["मास्टर", "मास्तर"]},
    {"latin": "linux", "devanagari": ["लिनक्स"]},
    {"latin": "system", "devanagari": ["सिस्टम"]},
    {"latin": "tab", "devanagari": ["टैब", "टेब"]},
    {"latin": "click", "devanagari": ["क्लिक"]},
    {"latin": "ubuntu", "devanagari": ["उबंटु"]},
    {"latin": "animation", "devanagari": ["एनीमेशन", "एनिमेशन"]},
    {"latin": "box", "devanagari": ["बॉक्स", "बाक्स"]},
    {"latin": "preview", "devanagari": ["प्रिव्यू", "प्रीव्यू"]},
    {"latin": "button", "devanagari": ["बटन", "बटन्स"]},
    {"latin": "option", "devanagari": ["ऑप्शन", "आप्शन", "ऑप्शन्स", "ऑप्शंस"]},
    {"latin": "dialog", "devanagari": ["डायलॉग", "डायलाग"]},
    {"latin": "project", "devanagari": ["प्रोजेक्ट", "प्राजेक्ट"]},
    {"latin": "dropdown", "devanagari": ["ड्रॉपडाउन", "ड्रापडाउन"]},
    {"latin": "animate", "devanagari": ["एनीमेट", "एनिमेट"]},
]

DEPENDENT_VOWELS = {
    "\u093e": "a",
    "\u093f": "i",
    "\u0940": "i",
    "\u0941": "u",
    "\u0942": "u",
    "\u0943": "ri",
    "\u0947": "e",
    "\u0948": "ai",
    "\u094b": "o",
    "\u094c": "au",
    "\u0949": "o",
}

INDEPENDENT_VOWELS = {
    "अ": "a",
    "आ": "a",
    "इ": "i",
    "ई": "i",
    "उ": "u",
    "ऊ": "u",
    "ऋ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
}

CONSONANTS = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "ch",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "f",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
    "क़": "q",
    "ख़": "kh",
    "ग़": "g",
    "ज़": "z",
    "ड़": "d",
    "ढ़": "dh",
    "फ़": "f",
    "य़": "y",
}

NUKTA_FORMS = {
    "क़": "q",
    "ख़": "kh",
    "ग़": "g",
    "ज़": "z",
    "ड़": "d",
    "ढ़": "dh",
    "फ़": "f",
    "य़": "y",
}

SIGNS = {
    "\u0902": "n",
    "\u0901": "n",
    "\u0903": "h",
    "\u093c": "",
    "\u094d": "",
}


def normalize_token(token: str) -> str:
    """Normalize text without transliterating away script identity."""

    normalized = unicodedata.normalize("NFC", token or "").casefold().strip()
    while normalized and unicodedata.category(normalized[0])[0] in {"P", "S"}:
        normalized = normalized[1:]
    while normalized and unicodedata.category(normalized[-1])[0] in {"P", "S"}:
        normalized = normalized[:-1]
    return unicodedata.normalize("NFC", normalized)


def transliterate_token(token: str) -> str:
    """Return a deterministic Latin approximation for lexical comparison."""

    token = normalize_token(token)
    if classify_script(token) == "en":
        return token
    output: list[str] = []
    i = 0
    while i < len(token):
        pair = token[i : i + 2]
        if pair in NUKTA_FORMS:
            output.append(NUKTA_FORMS[pair])
            i += 2
            continue

        char = token[i]
        next_char = token[i + 1] if i + 1 < len(token) else ""
        if char in INDEPENDENT_VOWELS:
            output.append(INDEPENDENT_VOWELS[char])
        elif char in CONSONANTS:
            output.append(CONSONANTS[char])
            if next_char in DEPENDENT_VOWELS:
                output.append(DEPENDENT_VOWELS[next_char])
                i += 1
            elif next_char == "\u094d":
                i += 1
            else:
                output.append("a")
        elif char in DEPENDENT_VOWELS:
            output.append(DEPENDENT_VOWELS[char])
        elif char in SIGNS:
            output.append(SIGNS[char])
        elif char.isascii() and char.isalnum():
            output.append(char)
        i += 1

    transliterated = "".join(output)
    return reduce_transliteration_noise(transliterated)


def reduce_transliteration_noise(text: str) -> str:
    replacements = {
        "aa": "a",
        "ee": "i",
        "oo": "u",
        "v": "w",
        "sh": "s",
        "ph": "f",
        "th": "t",
        "dh": "d",
    }
    reduced = text
    for source, target in replacements.items():
        reduced = reduced.replace(source, target)
    return reduced


def edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


def normalized_similarity(left: str, right: str) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    distance = edit_distance(left, right)
    return max(0.0, 1.0 - distance / max(len(left), len(right)))


def character_similarity(left: str, right: str) -> float:
    if not left and not right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def seed_lexicon_lookup(reference_token: str, prediction_token: str) -> bool:
    left = normalize_token(reference_token)
    right = normalize_token(prediction_token)
    for entry in SEED_LEXICON:
        latin = normalize_token(entry["latin"])
        devanagari = {normalize_token(value) for value in entry["devanagari"]}
        if (left == latin and right in devanagari) or (right == latin and left in devanagari):
            return True
    return False


def compare_tokens(
    reference_token: str,
    prediction_token: str,
    reference_script: str,
    prediction_script: str,
    *,
    use_seed_lexicon: bool = True,
) -> dict[str, Any]:
    normalized_reference = normalize_token(reference_token)
    normalized_prediction = normalize_token(prediction_token)
    transliterated_reference = transliterate_token(normalized_reference)
    transliterated_prediction = transliterate_token(normalized_prediction)
    distance = edit_distance(transliterated_reference, transliterated_prediction)
    norm_similarity = normalized_similarity(transliterated_reference, transliterated_prediction)
    char_similarity = character_similarity(transliterated_reference, transliterated_prediction)
    lexical_similarity_score = max(norm_similarity, char_similarity)
    seed_match = seed_lexicon_lookup(reference_token, prediction_token) if use_seed_lexicon else False

    classification, confidence, reason = classify_pair(
        reference_script,
        prediction_script,
        lexical_similarity_score,
        seed_match,
    )

    return {
        "reference_token": reference_token,
        "prediction_token": prediction_token,
        "reference_script": reference_script,
        "prediction_script": prediction_script,
        "direction": f"{reference_script}_to_{prediction_script}",
        "normalized_reference": normalized_reference,
        "normalized_prediction": normalized_prediction,
        "transliterated_reference": transliterated_reference,
        "transliterated_prediction": transliterated_prediction,
        "character_similarity": char_similarity,
        "edit_distance": distance,
        "normalized_similarity": norm_similarity,
        "seed_lexicon_match": seed_match,
        "classification": classification,
        "confidence": confidence,
        "lexical_similarity_score": lexical_similarity_score,
        "reason": reason,
    }


def classify_pair(reference_script: str, prediction_script: str, score: float, seed_match: bool) -> tuple[str, float, str]:
    if seed_match:
        return "likely_same_lexical_item", 0.95, "exact seed lexicon cross-script match"
    if reference_script not in {"hi", "en"} or prediction_script not in {"hi", "en"}:
        if score >= 0.80:
            return "uncertain", round(score, 4), "unsupported/other script with high transliteration similarity"
        return "different_lexical_item", round(1 - score, 4), "unsupported/other script and low transliteration similarity"
    if score >= 0.82:
        return "likely_same_lexical_item", round(score, 4), "high transliteration string similarity"
    if score >= 0.55:
        return "uncertain", round(score, 4), "medium transliteration similarity"
    return "different_lexical_item", round(1 - score, 4), "low transliteration string similarity"


def extract_cross_script_pairs(stage3_segments: list[dict[str, Any]], *, use_seed_lexicon: bool = True) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for segment in stage3_segments:
        reconstructed = analyze_segment(segment)
        for item in reconstructed["alignment"]:
            if item["operation"] != "substitution" or not item["cross_script_substitution"]:
                continue
            reference_script = item["reference_script"]
            prediction_script = item["prediction_script"]
            direction = f"{reference_script}_to_{prediction_script}"
            if direction not in DIRECTIONS:
                continue
            comparison = compare_tokens(
                item["reference_token"],
                item["prediction_token"],
                reference_script,
                prediction_script,
                use_seed_lexicon=use_seed_lexicon,
            )
            comparison["utt_id"] = segment["utt_id"]
            pairs.append(order_pair_record(comparison))
    return pairs


def order_pair_record(record: dict[str, Any]) -> dict[str, Any]:
    ordered_keys = [
        "utt_id",
        "reference_token",
        "prediction_token",
        "reference_script",
        "prediction_script",
        "direction",
        "normalized_reference",
        "normalized_prediction",
        "transliterated_reference",
        "transliterated_prediction",
        "character_similarity",
        "edit_distance",
        "normalized_similarity",
        "seed_lexicon_match",
        "classification",
        "confidence",
        "lexical_similarity_score",
        "reason",
    ]
    return {key: record[key] for key in ordered_keys}


def aggregate_pairs(pairs: list[dict[str, Any]], pairs_without_seed: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(pairs)
    counts = Counter(pair["classification"] for pair in pairs)
    with_seed = Counter("with_seed_lexicon" if pair["seed_lexicon_match"] else "without_seed_lexicon" for pair in pairs)
    without_seed_counts = Counter(pair["classification"] for pair in pairs_without_seed)
    direction_counts: dict[str, Any] = {}
    for direction in DIRECTIONS:
        direction_pairs = [pair for pair in pairs if pair["direction"] == direction]
        direction_total = len(direction_pairs)
        direction_classifications = Counter(pair["classification"] for pair in direction_pairs)
        direction_counts[direction] = {
            "total": direction_total,
            "classifications": counts_with_percentages(direction_classifications, direction_total),
            "seed_lexicon_matches": sum(1 for pair in direction_pairs if pair["seed_lexicon_match"]),
        }

    changed_by_seed = sum(
        1
        for with_pair, without_pair in zip(pairs, pairs_without_seed)
        if with_pair["classification"] != without_pair["classification"]
    )

    return {
        "analysis_version": ANALYSIS_VERSION,
        "total_cross_script_substitutions": total,
        "classifications": counts_with_percentages(counts, total),
        "with_seed_lexicon": with_seed["with_seed_lexicon"],
        "without_seed_lexicon": with_seed["without_seed_lexicon"],
        "seed_bias_analysis": {
            "with_seed_classifications": counts_with_percentages(counts, total),
            "without_seed_classifications": counts_with_percentages(without_seed_counts, total),
            "classification_changes_due_to_seed": changed_by_seed,
        },
        "direction_wise_results": direction_counts,
    }


def counts_with_percentages(counts: Counter[str], total: int) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for label in CLASSIFICATIONS:
        count = counts[label]
        payload[label] = {
            "count": count,
            "percentage": count / total if total else 0.0,
        }
    return payload


def direction_breakdown(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    breakdown: dict[str, Any] = {}
    for direction in DIRECTIONS:
        direction_pairs = [pair for pair in pairs if pair["direction"] == direction]
        scores = [pair["lexical_similarity_score"] for pair in direction_pairs]
        breakdown[direction] = {
            "total": len(direction_pairs),
            "classification_counts": dict(Counter(pair["classification"] for pair in direction_pairs)),
            "mean_lexical_similarity_score": sum(scores) / len(scores) if scores else None,
            "seed_lexicon_matches": sum(1 for pair in direction_pairs if pair["seed_lexicon_match"]),
        }
    return breakdown


def representative_examples(pairs: list[dict[str, Any]], limit: int = 6) -> dict[str, list[dict[str, Any]]]:
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sorted_pairs = sorted(pairs, key=lambda pair: (pair["classification"], pair["direction"], pair["utt_id"]))
    for pair in sorted_pairs:
        bucket = pair["classification"]
        if len(examples[bucket]) < limit:
            examples[bucket].append(pair)
    return {label: examples[label] for label in CLASSIFICATIONS}


def seed_lexicon_payload() -> dict[str, Any]:
    return {
        "note": "Small transparent seed lexicon used only for controlled Stage 3.2A analysis; not learned from the full evaluation pairs.",
        "entries": SEED_LEXICON,
    }


def run_analysis(input_file: str | Path, output_dir: str | Path) -> dict[str, Any]:
    input_path = Path(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stage3_segments = json.loads(input_path.read_text(encoding="utf-8"))

    pairs = extract_cross_script_pairs(stage3_segments, use_seed_lexicon=True)
    pairs_without_seed = extract_cross_script_pairs(stage3_segments, use_seed_lexicon=False)
    aggregate = aggregate_pairs(pairs, pairs_without_seed)
    directions = direction_breakdown(pairs)
    examples = representative_examples(pairs)

    write_json(output_path / "cross_script_pairs.json", pairs)
    write_json(output_path / "aggregate_metrics.json", aggregate)
    write_json(output_path / "direction_breakdown.json", directions)
    write_json(output_path / "representative_examples.json", examples)
    write_json(output_path / "seed_lexicon.json", seed_lexicon_payload())
    (output_path / "summary.txt").write_text(create_summary(aggregate, directions, examples), encoding="utf-8")
    return aggregate


def create_summary(aggregate: dict[str, Any], directions: dict[str, Any], examples: dict[str, list[dict[str, Any]]]) -> str:
    classifications = aggregate["classifications"]
    lines = [
        "Stage 3.2A - Controlled Cross-Script Lexical Normalization Analysis",
        "===================================================================",
        "",
        "Purpose:",
        "Classify Stage 3.1 cross-script substitutions as likely same lexical item, different lexical item, or uncertain.",
        "",
        "Important scope:",
        "- This is not Stage 3.2 language attribution.",
        "- This is not a classifier or code-switch detector.",
        "- Seed lexicon matches are transparent diagnostics, not learned model behavior.",
        "",
        f"Total cross-script substitutions: {aggregate['total_cross_script_substitutions']}",
    ]
    for label in CLASSIFICATIONS:
        item = classifications[label]
        lines.append(f"{label}: {item['count']} ({item['percentage']:.2%})")
    lines.extend(
        [
            "",
            "Seed lexicon bias analysis:",
            json.dumps(aggregate["seed_bias_analysis"], ensure_ascii=False, indent=2),
            "",
            "Direction breakdown:",
            json.dumps(directions, ensure_ascii=False, indent=2),
            "",
            "Representative examples:",
            json.dumps(examples, ensure_ascii=False, indent=2),
            "",
            "Limitations:",
            "- Transliteration is deliberately simple and deterministic.",
            "- The seed lexicon is small and can bias results toward known technical terms.",
            "- Medium-similarity items are left uncertain rather than forced into equivalence.",
            "- This analysis uses edit-distance token alignment from Stage 3.1, not linguistic alignment.",
            "- Results diagnose script-normalized lexical behavior; they are not word-level language labels.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_json(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
