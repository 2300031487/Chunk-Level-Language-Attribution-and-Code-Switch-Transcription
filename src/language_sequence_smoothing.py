"""Language sequence smoothing.

This module implements Phase C: Language Sequence Smoothing.
It provides a configurable, rule-based baseline to suppress isolated false code-switches 
while preserving genuine ones, without using opaque ML models.
"""

from dataclasses import dataclass
from typing import Any
import copy

@dataclass
class SmoothingConfig:
    """Configuration for language sequence smoothing.
    
    Attributes:
        max_isolated_run_length: The maximum length of a language run to be considered an isolated switch.
        minimum_neighbor_agreement: If True, the candidate run must be surrounded by the identical language on both sides.
        minimum_confidence_to_preserve_switch: Confidence threshold above which a short switch is preserved.
        minimum_run_length_to_preserve: Length at which a run is preserved regardless of confidence (if > max_isolated_run_length, it's preserved anyway).
        allow_single_token_switch: If True, a 1-token switch can be preserved if its confidence meets the threshold.
        confidence_weighting: How to aggregate confidence for multi-token runs ("max" or "average").
        handle_other_tokens: "ignore" (skip over them when finding neighbors) or "treat_as_boundary".
        handle_uncertain_tokens: "ignore" or "treat_as_boundary".
    """
    max_isolated_run_length: int = 1
    minimum_neighbor_agreement: bool = True
    minimum_confidence_to_preserve_switch: float = 0.85
    minimum_run_length_to_preserve: int = 2
    allow_single_token_switch: bool = True
    confidence_weighting: str = "max"
    handle_other_tokens: str = "ignore"
    handle_uncertain_tokens: str = "ignore"


def smooth_language_sequence(words: list[dict[str, Any]], config: SmoothingConfig = None) -> dict[str, Any]:
    """Smooth isolated false code-switches in a sequence of word attributions.
    
    Args:
        words: List of word records (must contain 'language' and optionally 'confidence'/'attribution_confidence').
        config: SmoothingConfig object.
        
    Returns:
        A dict containing:
            - "smoothed_words": The new list of words with 'smoothed_language' and 'raw_language' fields.
            - "events": A list of smoothing events describing what changed and why.
    """
    if config is None:
        config = SmoothingConfig()
        
    smoothed_words = []
    for i, w in enumerate(words):
        sw = copy.deepcopy(w)
        # Support both V2 "token" and Phase B "word" fields, plus raw_language
        raw_lang = sw.get("language", "unknown")
        sw["raw_language"] = raw_lang
        sw["smoothed_language"] = raw_lang
        sw["token_index"] = i
        smoothed_words.append(sw)
        
    events = []
    
    def is_valid(lang: str) -> bool:
        if lang == "other" and config.handle_other_tokens == "treat_as_boundary":
            return True
        if lang == "uncertain" and config.handle_uncertain_tokens == "treat_as_boundary":
            return True
        return lang in {"hi", "en"}

    # Extract valid token indices based on config
    valid_indices = [i for i, sw in enumerate(smoothed_words) if is_valid(sw["raw_language"])]
    
    # Group into continuous runs
    runs = []
    if valid_indices:
        current_run = [valid_indices[0]]
        current_lang = smoothed_words[valid_indices[0]]["raw_language"]
        for idx in valid_indices[1:]:
            lang = smoothed_words[idx]["raw_language"]
            if lang == current_lang:
                current_run.append(idx)
            else:
                runs.append((current_lang, current_run))
                current_run = [idx]
                current_lang = lang
        runs.append((current_lang, current_run))
        
    for run_idx, (lang, indices) in enumerate(runs):
        run_length = len(indices)
        
        # Don't smooth 'other' or 'uncertain' even if they are treated as boundaries
        if lang not in {"hi", "en"}:
            continue
            
        left_lang = runs[run_idx - 1][0] if run_idx > 0 else None
        right_lang = runs[run_idx + 1][0] if run_idx < len(runs) - 1 else None
        
        surrounding_lang = None
        if config.minimum_neighbor_agreement:
            if left_lang and right_lang and left_lang == right_lang and left_lang != lang:
                surrounding_lang = left_lang
        else:
            if left_lang and left_lang != lang:
                surrounding_lang = left_lang
            elif right_lang and right_lang != lang:
                surrounding_lang = right_lang
                
        if not surrounding_lang:
            continue
            
        if run_length <= config.max_isolated_run_length:
            confidences = []
            for i in indices:
                w = smoothed_words[i]
                c = w.get("confidence", w.get("attribution_confidence", 0.0))
                confidences.append(c)
                
            if config.confidence_weighting == "max":
                agg_conf = max(confidences) if confidences else 0.0
            else:
                agg_conf = sum(confidences) / len(confidences) if confidences else 0.0
                
            should_smooth = True

            # Linguistic / Lexical verification guard:
            # If word has verified lexical identity, preserve the legitimate single-token code-switch
            has_verified_lexical = False
            for i in indices:
                ev = smoothed_words[i].get("evidence", [])
                if lang == "en":
                    if "english_transliteration_exact" in ev or "technical_term" in ev:
                        if smoothed_words[i].get("attribution_confidence", 0.0) >= 0.55:
                            has_verified_lexical = True
                            break
                elif lang == "hi":
                    if "hindi_lexicon" in ev or "romanized_hindi_canonical" in ev:
                        if smoothed_words[i].get("attribution_confidence", 0.0) >= 0.55:
                            has_verified_lexical = True
                            break

            if has_verified_lexical:
                should_smooth = False
            elif agg_conf >= config.minimum_confidence_to_preserve_switch:
                if run_length >= config.minimum_run_length_to_preserve:
                    should_smooth = False
                elif run_length == 1 and config.allow_single_token_switch:
                    should_smooth = False
                    
            if should_smooth:
                reason = "isolated_low_confidence_switch" if agg_conf < config.minimum_confidence_to_preserve_switch else "isolated_short_run"
                
                for i in indices:
                    smoothed_words[i]["smoothed_language"] = surrounding_lang
                    smoothed_words[i]["language"] = surrounding_lang
                    
                events.append({
                    "start_index": indices[0],
                    "end_index": indices[-1],
                    "original_languages": [lang] * run_length,
                    "smoothed_languages": [surrounding_lang] * run_length,
                    "replacement_language": surrounding_lang,
                    "reason": reason,
                    "left_language": left_lang,
                    "right_language": right_lang,
                    "original_confidences": confidences
                })
                
    return {
        "smoothed_words": smoothed_words,
        "events": events
    }
