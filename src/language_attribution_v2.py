"""Stage 3.2 multi-signal language-attribution baseline.

This module assigns rule-based language-attribution hypotheses to Qwen ASR
tokens. Unlike Stage 3.1, labels here are not Unicode script labels; they are
interpretable language-attribution estimates derived from script, lexical,
transliteration, and local-context evidence.

The confidence score is a rule-based evidence-strength score, not a calibrated
probability. MUCS does not provide authoritative word-level language labels, so
this module does not compute language-attribution precision/recall/F1.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.lexical_normalization import (
    SEED_LEXICON,
    character_similarity,
    normalize_token,
    normalized_similarity,
    seed_lexicon_lookup,
    transliterate_token,
)
from src.stage3_analysis import classify_script


ATTRIBUTION_VERSION = "stage3.2-multi-signal-language-attribution-v2"
LANGUAGE_LABELS = ["hi", "en", "other"]
CONTEXT_WINDOW = 3

ENGLISH_TECHNICAL_LEXICON = {
    "slide",
    "master",
    "design",
    "insert",
    "copy",
    "font",
    "format",
    "tutorial",
    "spoken",
    "background",
    "backgrounds",
    "layout",
    "layouts",
    "add",
    "basic",
    "diamond",
    "system",
    "operating",
    "linux",
    "gnu",
    "ubuntu",
    "libreoffice",
    "libre",
    "office",
    "impress",
    "document",
    "file",
    "window",
    "menu",
    "option",
    "options",
    "command",
    "line",
    "arguments",
    "block",
    "open",
    "save",
    "close",
    "text",
    "image",
    "page",
    "view",
    "select",
    "click",
    "clicks",
    "clicked",
    "tools",
    "bar",
    "toolbar",
    "dialog",
    "box",
    "folder",
    "terminal",
    "computer",
    "screen",
    "presentation",
    "program",
    "application",
    "snippets",
    "commands",
    "play",
    "button",
    "shift",
    "key",
    "keys",
    "preview",
    "default",
    "properties",
    "property",
    "animation",
    "animations",
    "tab",
    "tabs",
    "timeline",
    "layer",
    "layers",
    "effect",
    "effects",
    "speed",
    "duration",
    "audio",
    "video",
    "panel",
    "panels",
    "dropdown",
    "checkbox",
    "slider",
    "icon",
    "icons",
    "preset",
    "presets",
    "import",
    "export",
    "setting",
    "settings",
    "control",
    "controls",
    "object",
    "objects",
    "style",
    "styles",
    "color",
    "colors",
    "project",
    "projects",
    "delay",
    "delays",
    "animate",
    "animated",
    "animating",
    "frame",
    "frames",
    "render",
    "rendering",
    "clip",
    "clips",
    "track",
    "tracks",
    "transition",
    "transitions",
    "keyboard",
    "mouse",
    "cursor",
    "press",
    "pressed",
    "drag",
    "drop",
    "direction",
    "directions",
    "second",
    "seconds",
    "set",
    "ok",
    "okay",
    "windows",
}

ENGLISH_GENERAL_LEXICON = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "we",
    "with",
    "you",
    "your",
    "will",
    "can",
    "now",
    "new",
    "use",
    "using",
    "learn",
    "create",
    "change",
    "second",
    "seconds",
    "set",
    "ok",
    "okay",
    "windows",
}

HINDI_LEXICON = {
    "में",
    "हम",
    "यह",
    "ये",
    "इस",
    "और",
    "के",
    "की",
    "का",
    "को",
    "है",
    "हैं",
    "से",
    "पर",
    "करें",
    "करना",
    "करते",
    "करेंगे",
    "किया",
    "किए",
    "कैसे",
    "क्या",
    "यहाँ",
    "आप",
    "लिए",
    "बारे",
    "नमस्कार",
    "स्वागत",
    "सीखेंगे",
    "सीखते",
    "तथा",
    "अब",
    "फिर",
    "यदि",
    "तो",
    "उसे",
    "इसे",
    "द्वारा",
    "साथ",
    "जैसे",
    "कुछ",
    "जोड़",
    "ध्यान",
    "सूची",
    "क्रमबद्ध",
    "दिया",
    "गया",
    "भी",
}

ROMANIZED_HINDI_CANONICAL = {
    # Pronouns & demonstratives
    "mai": "मैं",
    "main": "मैं",
    "mein": "में",
    "hum": "हम",
    "ham": "हम",
    "tum": "तुम",
    "aap": "आप",
    "yeh": "यह",
    "ye": "ये",
    "woh": "वह",
    "wo": "वो",
    "jo": "जो",
    "koi": "कोई",
    "kuch": "कुछ",
    "kuchh": "कुछ",
    "sab": "सब",
    "sabhi": "सभी",
    "apna": "अपना",
    "apne": "अपने",
    "apni": "अपनी",
    "jise": "जिसे",
    "jisko": "जिसको",
    "jisme": "जिसमें",
    "jinhe": "जिन्हें",
    "kise": "किसे",
    "kisko": "किसको",
    "kisi": "किसी",
    # Postpositions & case markers
    "ke": "के",
    "ki": "की",
    "ka": "का",
    "ko": "को",
    "se": "से",
    "ne": "ने",
    "par": "पर",
    "pe": "पे",
    "tak": "तक",
    "liye": "लिए",
    "saath": "साथ",
    "sath": "साथ",
    "bhi": "भी",
    "aur": "और",
    "ya": "या",
    "toh": "तो",
    "lekin": "लेकिन",
    "magar": "मगर",
    "kyunki": "क्योंकि",
    "kyonki": "क्योंकि",
    "parantu": "परंतु",
    # Adverbs, questions, greetings
    "kaise": "कैसे",
    "kya": "क्या",
    "kyon": "क्यों",
    "kyun": "क्यों",
    "kab": "कब",
    "kahan": "कहाँ",
    "kaha": "कहाँ",
    "kaun": "कौन",
    "kitna": "कितना",
    "kitne": "कितने",
    "kitni": "कितनी",
    "yahan": "यहाँ",
    "yaha": "यहाँ",
    "wahan": "वहाँ",
    "waha": "वहाँ",
    "jaise": "जैसे",
    "aise": "ऐसे",
    "waise": "वैसे",
    "ab": "अब",
    "tab": "तब",
    "jab": "जब",
    "pehle": "पहले",
    "baad": "बाद",
    "bahut": "बहुत",
    "zyada": "ज़्यादा",
    "jyada": "ज़्यादा",
    "kam": "कम",
    "sirf": "सिर्फ",
    "namaskar": "नमस्कार",
    "swagat": "स्वागत",
    "baare": "बारे",
    "bare": "बारे",
    # Common auxiliaries & verbs
    "hai": "है",
    "hain": "हैं",
    "ho": "हो",
    "hoon": "हूं",
    "hun": "हूं",
    "tha": "था",
    "thi": "थी",
    "the": "थे",
    "hoga": "होगा",
    "hogi": "होगी",
    "hoge": "होंगे",
    "honge": "होंगे",
    "hona": "होना",
    "hota": "होता",
    "hoti": "होती",
    "hote": "होते",
    "hokar": "होकर",
    "kar": "कर",
    "kare": "करें",
    "karen": "करें",
    "karna": "करना",
    "karte": "करते",
    "karti": "करती",
    "karta": "करता",
    "karke": "करके",
    "karenge": "करेंगे",
    "kiya": "किया",
    "kiye": "किए",
    "raha": "रहा",
    "rahe": "रहे",
    "rahi": "रही",
    "diya": "दिया",
    "diye": "दिए",
    "dhiya": "दिया",
    "dhiyah": "दिया",
    "dijiye": "दीजिए",
    "liya": "लिया",
    "lijiye": "लीजिए",
    "gaya": "गया",
    "gaye": "गए",
    "gayi": "गई",
    "jaana": "जाना",
    "jaata": "जाता",
    "jaate": "जाते",
    "jaati": "जाती",
    "sakta": "सकता",
    "sakte": "सकते",
    "sakti": "सकती",
    "aata": "आता",
    "aate": "आते",
    "aati": "आती",
    "aana": "आना",
    "dekh": "देख",
    "dekhein": "देखें",
    "dekhe": "देखें",
    "dekhte": "देखते",
    "rakh": "रख",
    "rakhein": "रखें",
    "rakhe": "रखें",
    "rakhna": "रखना",
    "seekhenge": "सीखेंगे",
    "sikhate": "सिखाते",
    # Words specifically found in audio tutorial Hinglish:
    "jod": "जोड़",
    "jodh": "जोड़",
    "jhoodh": "जोड़",
    "dhyan": "ध्यान",
    "dhan": "ध्यान",
    "suchi": "सूची",
    "suji": "सूची",
    "krambadh": "क्रमबद्ध",
    "krambad": "क्रमबद्ध",
    "jhaise": "जैसे",
    "inhe": "इन्हें",
    "unhe": "उन्हें",
    "chune": "चुनें",
    "chun": "चुन",
    "adhik": "अधिक",
    "ek": "एक",
    "teen": "तीन",
    "chaar": "चार",
    "paanch": "पाँच",
    "pakar": "पकड़",
    "pakad": "पकड़",
    "bhanaya": "बनाया",
    "banaya": "बनाया",
    "chaliye": "चलिए",
    "aage": "आगे",
    "badhte": "बढ़ते",
    "badhein": "बढ़ें",
    "samay": "समय",
    "samasya": "समस्या",
}

ROMANIZED_HINDI_AMBIGUOUS = {
    "me": "में",
    "may": "में",
    "is": "इस",
    "in": "इन",
    "to": "तो",
    "us": "उस",
    "or": "और",
    "per": "पर",
    "do": "दो",
    "so": "सो",
    "no": "नौ",
    "h": "है",
}

AMBIGUOUS_LATIN_TOKENS = {"is", "in", "to", "me", "may", "on", "or", "per", "as", "do", "so", "no", "h", "ok"}
TECHNICAL_TERMS = ENGLISH_TECHNICAL_LEXICON

WEIGHTS = {
    "devanagari_script": 0.50,
    "devanagari_script_residual": 0.15,
    "latin_script": 0.50,
    "latin_script_residual": 0.15,
    "ambiguous_token_base": 0.35,
    "mixed_script": 0.20,
    "other_script": 0.50,
    "english_lexicon": 0.30,
    "english_technical_lexicon": 0.40,
    "hindi_lexicon": 0.35,
    "romanized_hindi_lexicon": 0.65,
    "english_transliteration_exact": 0.85,
    "english_transliteration_high": 0.70,
    "english_transliteration_moderate": 0.50,
    "transliteration_technical_boost": 0.20,
    "context_support": 0.05,
    "context_max_support": 0.15,
    "ambiguous_latin_penalty": 0.08,
}


@dataclass
class TokenFeatures:
    token: str
    normalized_token: str
    position: int
    script: str
    previous_tokens: list[str]
    next_tokens: list[str]
    evidence: list[str] = field(default_factory=list)
    hi_score: float = 0.0
    en_score: float = 0.0
    other_score: float = 0.0
    context_hi_support: int = 0
    context_en_support: int = 0
    transliteration_match: str | None = None
    transliteration_similarity: float = 0.0


def tokenize_whitespace(text: str) -> list[str]:
    return text.split() if text else []


def is_numeric_token(token: str) -> bool:
    normalized = normalize_token(token)
    return bool(re.fullmatch(r"\d+(?:\.\d+)?", normalized))


def is_other_token(token: str) -> bool:
    normalized = normalize_token(token)
    if not normalized:
        return True
    if is_numeric_token(normalized):
        return False
    return bool(re.fullmatch(r"[^\w\s]+", normalized, flags=re.UNICODE)) or bool(re.fullmatch(r"[\d\W_]+", normalized, flags=re.UNICODE))


def is_english_lexicon_match(normalized_token: str) -> bool:
    return normalized_token in ENGLISH_GENERAL_LEXICON or normalized_token in ENGLISH_TECHNICAL_LEXICON


def is_hindi_lexicon_match(normalized_token: str) -> bool:
    return normalized_token in HINDI_LEXICON


def is_romanized_hindi_canonical(normalized_token: str) -> bool:
    return normalized_token in ROMANIZED_HINDI_CANONICAL


def is_romanized_hindi_ambiguous(normalized_token: str) -> bool:
    return normalized_token in ROMANIZED_HINDI_AMBIGUOUS


def english_transliteration_match(normalized_token: str) -> tuple[str, float] | None:
    if not normalized_token or classify_script(normalized_token) not in {"hi", "mixed"}:
        return None
    for entry in SEED_LEXICON:
        latin = normalize_token(entry["latin"])
        for devanagari in entry["devanagari"]:
            if normalize_token(devanagari) == normalized_token or seed_lexicon_lookup(normalized_token, latin):
                return latin, 1.0

    transliterated = transliterate_token(normalized_token)
    if len(transliterated) < 4:
        return None
    candidates = sorted(ENGLISH_TECHNICAL_LEXICON | ENGLISH_GENERAL_LEXICON)
    best_candidate = None
    best_score = 0.0
    for candidate in candidates:
        score = max(normalized_similarity(transliterated, candidate), character_similarity(transliterated, candidate))
        if score > best_score:
            best_candidate = candidate
            best_score = score
    if best_score >= 0.75:
        return best_candidate, best_score
    return None


def initial_token_features(tokens: list[str], position: int, context_window: int = CONTEXT_WINDOW) -> TokenFeatures:
    token = tokens[position]
    normalized = normalize_token(token)
    script = classify_script(normalized)
    previous_tokens = tokens[max(0, position - context_window) : position]
    next_tokens = tokens[position + 1 : position + 1 + context_window]
    return TokenFeatures(
        token=token,
        normalized_token=normalized,
        position=position,
        script=script,
        previous_tokens=previous_tokens,
        next_tokens=next_tokens,
    )


def apply_intrinsic_evidence(features: TokenFeatures) -> TokenFeatures:
    if is_other_token(features.token):
        features.other_score += WEIGHTS["other_script"]
        features.evidence.append("other_token")
        return features

    norm = features.normalized_token

    if is_numeric_token(features.token):
        features.other_score += 0.20
        features.evidence.append("numeric_token")
        return features

    match_data = english_transliteration_match(norm)

    if features.script == "hi":
        if match_data and match_data[1] >= 0.82:
            features.hi_score += WEIGHTS["devanagari_script_residual"]
            features.evidence.append("devanagari_script_residual")
        else:
            features.hi_score += WEIGHTS["devanagari_script"]
            features.evidence.append("devanagari_script")
    elif features.script == "en":
        if is_romanized_hindi_canonical(norm):
            features.hi_score += WEIGHTS["romanized_hindi_lexicon"]
            features.en_score += WEIGHTS["latin_script_residual"]
            features.evidence.append("romanized_hindi_lexicon")
            features.transliteration_match = ROMANIZED_HINDI_CANONICAL[norm]
            features.transliteration_similarity = 1.0
        elif is_romanized_hindi_ambiguous(norm):
            features.en_score += WEIGHTS["ambiguous_token_base"]
            features.hi_score += WEIGHTS["ambiguous_token_base"]
            features.evidence.append("ambiguous_token")
            features.transliteration_match = ROMANIZED_HINDI_AMBIGUOUS[norm]
            features.transliteration_similarity = 0.50
        else:
            features.en_score += WEIGHTS["latin_script"]
            features.evidence.append("latin_script")
    elif features.script == "mixed":
        features.hi_score += WEIGHTS["mixed_script"]
        features.en_score += WEIGHTS["mixed_script"]
        features.evidence.append("mixed_script")
    else:
        features.other_score += WEIGHTS["other_script"]
        features.evidence.append("other_script")

    if is_english_lexicon_match(norm):
        if norm in ENGLISH_TECHNICAL_LEXICON:
            features.en_score += WEIGHTS["english_technical_lexicon"]
            features.evidence.extend(["english_lexicon", "technical_term", "proper_noun_or_technical_term"])
        else:
            features.en_score += WEIGHTS["english_lexicon"]
            features.evidence.append("english_lexicon")

    if is_hindi_lexicon_match(norm):
        features.hi_score += WEIGHTS["hindi_lexicon"]
        features.evidence.append("hindi_lexicon")

    if match_data:
        match, similarity = match_data
        if similarity == 1.0:
            weight = WEIGHTS["english_transliteration_exact"]
            features.evidence.append("english_transliteration_exact")
        elif similarity >= 0.82:
            weight = WEIGHTS["english_transliteration_high"]
            features.evidence.append("english_transliteration_high")
        else:
            weight = WEIGHTS["english_transliteration_moderate"]
            features.evidence.append("english_transliteration_moderate")
            
        features.en_score += weight
        features.transliteration_match = match
        features.transliteration_similarity = similarity
        
        if match in ENGLISH_TECHNICAL_LEXICON:
            features.evidence.extend(["technical_term", "proper_noun_or_technical_term"])
            features.en_score += WEIGHTS["transliteration_technical_boost"]

    if norm in AMBIGUOUS_LATIN_TOKENS and not is_romanized_hindi_ambiguous(norm):
        features.en_score = max(0.0, features.en_score - WEIGHTS["ambiguous_latin_penalty"])
        features.evidence.append("ambiguous_latin_token")

    features.evidence = dedupe(features.evidence)
    return features


def lexical_context_label(token: str) -> str | None:
    normalized = normalize_token(token)
    if is_other_token(token) or is_numeric_token(token):
        return None
    if is_romanized_hindi_ambiguous(normalized):
        return None
    if is_romanized_hindi_canonical(normalized):
        return "hi"
    if is_english_lexicon_match(normalized):
        return "en"
    script = classify_script(normalized)
    en_strength = 0
    hi_strength = 0
    if script == "en":
        en_strength += 1
    elif script == "hi":
        hi_strength += 1
    if english_transliteration_match(normalized):
        en_strength += 2
    if is_hindi_lexicon_match(normalized):
        hi_strength += 2
    if en_strength > hi_strength:
        return "en"
    if hi_strength > en_strength:
        return "hi"
    return None


def apply_context_evidence(features: TokenFeatures) -> TokenFeatures:
    context = features.previous_tokens + features.next_tokens
    hi_support = 0
    en_support = 0
    for token in context:
        label = lexical_context_label(token)
        if label == "hi":
            hi_support += 1
        elif label == "en":
            en_support += 1
    features.context_hi_support = hi_support
    features.context_en_support = en_support

    if "numeric_token" in features.evidence:
        prev_tok = features.previous_tokens[-1] if features.previous_tokens else None
        next_tok = features.next_tokens[0] if features.next_tokens else None
        
        prev_label = lexical_context_label(prev_tok) if prev_tok else None
        next_label = lexical_context_label(next_tok) if next_tok else None

        if prev_label == "en" or next_label == "en":
            features.en_score += 0.50 + min(en_support * WEIGHTS["context_support"], WEIGHTS["context_max_support"])
            features.evidence.append("contextual_numeral_en")
        elif prev_label == "hi" or next_label == "hi":
            features.hi_score += 0.50 + min(hi_support * WEIGHTS["context_support"], WEIGHTS["context_max_support"])
            features.evidence.append("contextual_numeral_hi")
        elif en_support > hi_support:
            features.en_score += 0.45 + min(en_support * WEIGHTS["context_support"], WEIGHTS["context_max_support"])
            features.evidence.append("contextual_numeral_en")
        elif hi_support > en_support:
            features.hi_score += 0.45 + min(hi_support * WEIGHTS["context_support"], WEIGHTS["context_max_support"])
            features.evidence.append("contextual_numeral_hi")
        else:
            features.other_score += 0.30
            features.evidence.extend(["contextual_numeral_other", "other_token"])
        features.evidence = dedupe(features.evidence)
        return features

    hi_context = min(hi_support * WEIGHTS["context_support"], WEIGHTS["context_max_support"])
    en_context = min(en_support * WEIGHTS["context_support"], WEIGHTS["context_max_support"])
    if hi_context:
        features.hi_score += hi_context
        features.evidence.append("context_hi_support")
    if en_context:
        features.en_score += en_context
        features.evidence.append("context_en_support")
    features.evidence = dedupe(features.evidence)
    return features


def decide_language(features: TokenFeatures) -> dict[str, Any]:
    norm = features.normalized_token
    is_ambig = is_romanized_hindi_ambiguous(norm) or norm in AMBIGUOUS_LATIN_TOKENS or "numeric_token" in features.evidence

    scores = {"hi": features.hi_score, "en": features.en_score, "other": features.other_score}

    if is_romanized_hindi_ambiguous(norm):
        # Ambiguous tokens retain their Latin baseline language hypothesis in attribution,
        # with low confidence and review flags, deferring isolated switch smoothing to Phase C.
        language = "en"
    elif features.other_score > 0 and features.hi_score == 0 and features.en_score == 0:
        language = "other"
    else:
        language = max(scores, key=lambda label: scores[label])
        if scores[language] < 0.20:
            language = "other"
            
    ordered_scores = sorted(scores.values(), reverse=True)
    top = ordered_scores[0]
    second = ordered_scores[1] if len(ordered_scores) > 1 else 0.0
    margin = top - second
    total = sum(scores.values())
    attribution_confidence = confidence_from_scores(top, second, total)
    
    ambiguous = is_ambig or margin < 0.20 or top < 0.45 or attribution_confidence < 0.45

    if "numeric_token" in features.evidence:
        ambiguous = True
        attribution_confidence = min(attribution_confidence, 0.65)
    elif is_ambig:
        ambiguous = True
        attribution_confidence = min(attribution_confidence, 0.60)
        
    if ambiguous and top < 0.50 and language not in {"other", "hi", "en"}:
        language = "uncertain"

    # Transliteration and Devanagari display resolution
    devanagari = None
    transliteration_confidence = 0.0
    display_token = features.token

    if language == "hi":
        if features.script == "hi":
            devanagari = features.token
            transliteration_confidence = 1.0
            display_token = features.token
        elif is_romanized_hindi_canonical(norm):
            devanagari = ROMANIZED_HINDI_CANONICAL[norm]
            transliteration_confidence = 0.95
            display_token = devanagari
        elif is_romanized_hindi_ambiguous(norm):
            devanagari = ROMANIZED_HINDI_AMBIGUOUS[norm]
            transliteration_confidence = 0.50
            display_token = features.token
    elif language == "en":
        display_token = features.token

    review_required = ambiguous or attribution_confidence < 0.50

    return {
        "token": features.token,
        "original_token": features.token,
        "original_word": features.token,
        "display_token": display_token,
        "display_word": display_token,
        "devanagari": devanagari,
        "transliteration_confidence": round(transliteration_confidence, 4),
        "review_required": review_required,
        "normalized_token": features.normalized_token,
        "position": features.position,
        "script": features.script,
        "previous_tokens": features.previous_tokens,
        "next_tokens": features.next_tokens,
        "context_hi_support": features.context_hi_support,
        "context_en_support": features.context_en_support,
        "hi_score": round(features.hi_score, 4),
        "en_score": round(features.en_score, 4),
        "other_score": round(features.other_score, 4),
        "language": language,
        "attribution_confidence": round(attribution_confidence, 4),
        "confidence_band": confidence_band(attribution_confidence),
        "evidence": features.evidence,
        "ambiguous": ambiguous,
        "transliteration_match": features.transliteration_match,
    }


def confidence_from_scores(top: float, second: float, total: float) -> float:
    if total <= 0:
        return 0.0
    margin = max(0.0, top - second)
    base = top / total
    margin_factor = min(1.0, 0.35 + margin)
    return min(0.99, base * margin_factor)


def confidence_band(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.45:
        return "medium"
    return "low"


def attribute_tokens(text: str, context_window: int = CONTEXT_WINDOW) -> list[dict[str, Any]]:
    tokens = tokenize_whitespace(text)
    attributed = []
    for position in range(len(tokens)):
        features = initial_token_features(tokens, position, context_window)
        apply_intrinsic_evidence(features)
        apply_context_evidence(features)
        attributed.append(decide_language(features))
    return attributed


def summarize_segment(segment: dict[str, Any], tokens: list[dict[str, Any]]) -> dict[str, Any]:
    language_counts = Counter(token["language"] for token in tokens)
    confidence_counts = Counter(token["confidence_band"] for token in tokens)
    return {
        "utt_id": segment.get("utt_id"),
        "reference": segment.get("reference", ""),
        "prediction": segment.get("prediction", ""),
        "tokens": tokens,
        "hi_count": language_counts["hi"],
        "en_count": language_counts["en"],
        "other_count": language_counts["other"],
        "high_confidence_count": confidence_counts["high"],
        "medium_confidence_count": confidence_counts["medium"],
        "low_confidence_count": confidence_counts["low"],
        "ambiguous_count": sum(1 for token in tokens if token["ambiguous"]),
    }


def analyze_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    successful = [segment for segment in segments if segment.get("status", "success") == "success"]
    return [summarize_segment(segment, attribute_tokens(segment.get("prediction", ""))) for segment in successful]


def aggregate_metrics(segment_attributions: list[dict[str, Any]]) -> dict[str, Any]:
    language_counts = Counter()
    confidence_counts = Counter()
    script_language = Counter()
    total_tokens = 0
    ambiguous_tokens = 0
    for segment in segment_attributions:
        for token in segment["tokens"]:
            total_tokens += 1
            language_counts[token["language"]] += 1
            confidence_counts[token["confidence_band"]] += 1
            ambiguous_tokens += int(token["ambiguous"])
            script_language[f"{token['script']}_script_to_{token['language']}"] += 1

    script_vs_language_changes = sum(
        1
        for segment in segment_attributions
        for token in segment["tokens"]
        if token["script"] in {"hi", "en"} and token["script"] != token["language"]
    )

    return {
        "attribution_version": ATTRIBUTION_VERSION,
        "segments_analyzed": len(segment_attributions),
        "total_tokens": total_tokens,
        "predicted_hi_tokens": language_counts["hi"],
        "predicted_en_tokens": language_counts["en"],
        "predicted_other_tokens": language_counts["other"],
        "high_confidence_tokens": confidence_counts["high"],
        "medium_confidence_tokens": confidence_counts["medium"],
        "low_confidence_tokens": confidence_counts["low"],
        "ambiguous_tokens": ambiguous_tokens,
        "script_vs_language_changes": script_vs_language_changes,
        "script_language_counts": {
            "devanagari_to_english": script_language["hi_script_to_en"],
            "latin_to_hindi": script_language["en_script_to_hi"],
            "devanagari_to_hindi": script_language["hi_script_to_hi"],
            "latin_to_english": script_language["en_script_to_en"],
            "other_to_other": script_language["other_script_to_other"],
        },
        "weights": WEIGHTS,
        "ground_truth_status": "No authoritative MUCS word-level language labels are used or claimed.",
    }


def compare_with_stage3_1(segment_attributions: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for segment in segment_attributions:
        for token in segment["tokens"]:
            script = token["script"]
            language = token["language"]
            if script == language:
                counts["same_label"] += 1
            elif script == "hi" and language == "en":
                counts["changed_hi_to_en"] += 1
            elif script == "en" and language == "hi":
                counts["changed_en_to_hi"] += 1
            elif language == "other":
                counts["changed_to_other"] += 1
            else:
                counts[f"changed_{script}_to_{language}"] += 1
            key = f"{script}_to_{language}"
            if len(examples[key]) < 8:
                examples[key].append(example_payload(segment["utt_id"], token))

    return {
        "note": "Stage 3.1 labels were script classes; Stage 3.2 labels are language-attribution hypotheses.",
        "same_label": counts["same_label"],
        "changed_hi_to_en": counts["changed_hi_to_en"],
        "changed_en_to_hi": counts["changed_en_to_hi"],
        "changed_to_other": counts["changed_to_other"],
        "all_change_counts": dict(counts),
        "devanagari_script_tokens_attributed_english": counts["changed_hi_to_en"],
        "latin_script_tokens_attributed_hindi": counts["changed_en_to_hi"],
        "examples": dict(examples),
    }


def representative_examples(segment_attributions: list[dict[str, Any]], limit: int = 8) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for segment in segment_attributions:
        for token in segment["tokens"]:
            if token["script"] == token["language"] and token["language"] in {"hi", "en"}:
                add_example(buckets, "script_language_agree", segment["utt_id"], token, limit)
            if token["script"] == "hi" and token["language"] == "en":
                add_example(buckets, "devanagari_attributed_english", segment["utt_id"], token, limit)
            if token["script"] == "en" and token["language"] == "hi":
                add_example(buckets, "latin_attributed_hindi", segment["utt_id"], token, limit)
            if token["ambiguous"]:
                add_example(buckets, "ambiguous", segment["utt_id"], token, limit)
            if token["language"] == "other":
                add_example(buckets, "other", segment["utt_id"], token, limit)
    return {
        "script_language_agree": buckets["script_language_agree"],
        "devanagari_attributed_english": buckets["devanagari_attributed_english"],
        "latin_attributed_hindi": buckets["latin_attributed_hindi"],
        "ambiguous": buckets["ambiguous"],
        "other": buckets["other"],
    }


def add_example(buckets: dict[str, list[dict[str, Any]]], bucket: str, utt_id: str, token: dict[str, Any], limit: int) -> None:
    if len(buckets[bucket]) < limit:
        buckets[bucket].append(example_payload(utt_id, token))


def example_payload(utt_id: str, token: dict[str, Any]) -> dict[str, Any]:
    return {
        "utt_id": utt_id,
        "token": token["token"],
        "script": token["script"],
        "language": token["language"],
        "confidence": token["attribution_confidence"],
        "evidence": token["evidence"],
        "context": {
            "previous_tokens": token["previous_tokens"],
            "next_tokens": token["next_tokens"],
            "context_hi_support": token["context_hi_support"],
            "context_en_support": token["context_en_support"],
        },
    }


def run_analysis(input_file: str | Path, output_dir: str | Path) -> dict[str, Any]:
    input_path = Path(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    segments = json.loads(input_path.read_text(encoding="utf-8"))

    segment_attributions = analyze_segments(segments)
    aggregate = aggregate_metrics(segment_attributions)
    comparison = compare_with_stage3_1(segment_attributions)
    examples = representative_examples(segment_attributions)

    write_json(output_path / "segment_attributions.json", segment_attributions)
    write_json(output_path / "aggregate_metrics.json", aggregate)
    write_json(output_path / "comparison_with_stage3_1.json", comparison)
    write_json(output_path / "representative_examples.json", examples)
    (output_path / "summary.txt").write_text(create_summary(aggregate, comparison, examples), encoding="utf-8")
    return aggregate


def create_summary(aggregate: dict[str, Any], comparison: dict[str, Any], examples: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "Stage 3.2 - Multi-Signal Language Attribution Baseline",
        "=======================================================",
        "",
        "Input:",
        "Qwen validation predictions",
        "",
        f"Segments: {aggregate['segments_analyzed']}",
        f"Tokens: {aggregate['total_tokens']}",
        "",
        "Predicted language distribution:",
        f"hi: {aggregate['predicted_hi_tokens']}",
        f"en: {aggregate['predicted_en_tokens']}",
        f"other: {aggregate['predicted_other_tokens']}",
        "",
        "Confidence distribution:",
        f"high: {aggregate['high_confidence_tokens']}",
        f"medium: {aggregate['medium_confidence_tokens']}",
        f"low: {aggregate['low_confidence_tokens']}",
        "",
        f"Ambiguous tokens: {aggregate['ambiguous_tokens']}",
        "",
        f"Script -> language changes: {aggregate['script_vs_language_changes']}",
        f"Devanagari -> English: {aggregate['script_language_counts']['devanagari_to_english']}",
        f"Latin -> Hindi: {aggregate['script_language_counts']['latin_to_hindi']}",
        "",
        "Stage 3.1 vs Stage 3.2:",
        json.dumps(comparison, ensure_ascii=False, indent=2),
        "",
        "Representative examples:",
        json.dumps(examples, ensure_ascii=False, indent=2),
        "",
        "Limitations:",
        "- Rule-based weights are initial baseline values, not optimized parameters.",
        "- Attribution confidence is rule-based evidence strength, not calibrated probability.",
        "- Local context is one-pass lexical/script context and does not perform sequence inference.",
        "- The controlled lexicons are transparent baseline resources, not ground truth.",
        "- MUCS does not provide authoritative word-level language labels in this setup.",
        "",
        "Ground-truth status:",
        "No language precision, recall, or F1 is reported because Devanagari=Hindi and Latin=English would be an invalid ground-truth assumption.",
        "",
        "Interpretation:",
        "Observed: this baseline produces interpretable language-attribution hypotheses using multiple signals.",
        "Not yet established: true language-attribution accuracy.",
        "Research hypothesis: recognizing lexical items independently of Unicode script may improve over script-only attribution on technical code-switched speech.",
    ]
    return "\n".join(lines) + "\n"


def write_json(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def dedupe(items: list[str]) -> list[str]:
    seen = set()
    deduped = []
    for item in items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)
    return deduped
