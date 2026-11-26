"""Code-switch boundary detection.

This module converts word-level language attributions into meaningful language chunks 
and detects code-switch boundaries (e.g. hi -> en).
It handles 'other' and 'uncertain' tokens gracefully by not creating hard boundaries for them.
"""

from typing import Any
from collections import Counter


def build_language_chunks(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build language chunks from a sequence of word attributions.
    
    Tokens labeled 'other' or 'uncertain' are merged into the surrounding active
    language chunks (hi or en).
    """
    if not words:
        return []

    chunks: list[dict[str, Any]] = []
    current_chunk: dict[str, Any] | None = None
    
    # Find the first active language to gracefully handle leading other/uncertain
    active_language = None
    for w in words:
        lang = w.get("smoothed_language", w.get("language"))
        if lang in ("hi", "en"):
            active_language = lang
            break
            
    # Fallback if no hi/en tokens exist
    if not active_language:
        active_language = words[0].get("smoothed_language", words[0].get("language", "unknown"))

    for i, w in enumerate(words):
        word_lang = w.get("smoothed_language", w.get("language"))
        if word_lang in ("hi", "en"):
            active_language = word_lang
            
        if current_chunk is None or current_chunk["language"] != active_language:
            if current_chunk is not None:
                chunks.append(current_chunk)
            current_chunk = {
                "language": active_language,
                "start": w.get("start"),
                "end": w.get("end"),
                "text": w.get("word", w.get("token", "")),
                "word_indices": [i],
                "word_count": 1
            }
        else:
            if w.get("end") is not None:
                current_chunk["end"] = w["end"]
            if current_chunk["start"] is None and w.get("start") is not None:
                current_chunk["start"] = w["start"]
                
            word_text = w.get("word", w.get("token"))
            if word_text:
                if current_chunk["text"]:
                    current_chunk["text"] += " " + word_text
                else:
                    current_chunk["text"] = word_text
                    
            current_chunk["word_indices"].append(i)
            current_chunk["word_count"] += 1

    if current_chunk is not None:
        chunks.append(current_chunk)

    for c in chunks:
        c_words = [words[idx] for idx in c["word_indices"]]
        w_langs = [w.get("smoothed_language", w.get("language")) for w in c_words]
        c["word_languages"] = w_langs
        c["language_distribution"] = dict(Counter(w_langs))
        c["has_other_tokens"] = any(l not in ("hi", "en") for l in w_langs)

        # Propagate word-level review and conflict flags to the chunk
        word_review = any(w.get("review_required", False) for w in c_words)
        word_conflict = any(w.get("uncertain_boundary_conflict", False) for w in c_words)
        if word_review:
            c["review_required"] = True
        if word_conflict:
            c["uncertain_boundary_conflict"] = True

        # Validate and protect aggregate chunk span [start, end]
        w_starts = [w["start"] for w in c_words if w.get("start") is not None]
        w_ends = [w["end"] for w in c_words if w.get("end") is not None]

        c_st = c.get("start")
        c_en = c.get("end")

        if w_starts and w_ends:
            min_st = min(w_starts)
            max_en = max(w_ends)

            # Detect inverted or out-of-order aggregate spans
            is_inverted = (c_st is not None and c_en is not None and c_st > c_en)
            is_disordered = (c_st is not None and min_st < c_st) or (c_en is not None and max_en > c_en)

            if is_inverted or is_disordered:
                c["review_required"] = True
                c["uncertain_boundary_conflict"] = True
                c["uncertain_aggregate_span"] = True

                if min_st <= max_en:
                    # Establish safe bounding envelope over valid word timestamps
                    c["start"] = min_st
                    c["end"] = max_en
                else:
                    # Incompatible timestamps: schema fallback for indeterminate spans
                    c["start"] = None
                    c["end"] = None

        # Invariant: every emitted chunk must satisfy start <= end if timestamps present
        if c.get("start") is not None and c.get("end") is not None:
            if c["start"] > c["end"]:
                c["start"] = None
                c["end"] = None
                c["review_required"] = True
                c["uncertain_aggregate_span"] = True

    return chunks


def detect_boundaries(chunks: list[dict[str, Any]], words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect boundaries between language chunks.
    
    The timestamp is derived from the end of the left word and the start of the right word.
    """
    boundaries: list[dict[str, Any]] = []
    for i in range(len(chunks) - 1):
        left_chunk = chunks[i]
        right_chunk = chunks[i + 1]
        
        left_idx = left_chunk["word_indices"][-1]
        right_idx = right_chunk["word_indices"][0]
        
        left_word = words[left_idx]
        right_word = words[right_idx]
        
        l_end = left_word.get("end")
        r_start = right_word.get("start")
        
        boundary_time = None
        if l_end is not None and r_start is not None:
            boundary_time = round((l_end + r_start) / 2.0, 3)
        elif l_end is not None:
            boundary_time = l_end
        elif r_start is not None:
            boundary_time = r_start

        boundaries.append({
            "boundary_index": i + 1,
            "from_language": left_chunk["language"],
            "to_language": right_chunk["language"],
            "boundary_time": boundary_time,
            "left_word": left_word.get("word", left_word.get("token")),
            "right_word": right_word.get("word", right_word.get("token")),
            "left_word_raw_language": left_word.get("raw_language", left_word.get("language")),
            "right_word_raw_language": right_word.get("raw_language", right_word.get("language")),
            "left_word_smoothed_language": left_word.get("smoothed_language", left_word.get("language")),
            "right_word_smoothed_language": right_word.get("smoothed_language", right_word.get("language")),
        })
        
    return boundaries


def process_code_switches(words: list[dict[str, Any]]) -> dict[str, Any]:
    """Process a sequence of words to extract language chunks and code-switch boundaries."""
    chunks = build_language_chunks(words)
    boundaries = detect_boundaries(chunks, words)
    return {
        "chunks": chunks,
        "boundaries": boundaries
    }
