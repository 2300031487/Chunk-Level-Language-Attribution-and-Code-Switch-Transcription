import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Literal

@dataclass
class TokenAnnotation:
    token_id: str
    position: int
    token: str
    start: float
    end: float
    gold_language: Literal["hi", "en", "other", "uncertain"]
    language_confidence: Literal["high", "medium", "low"]
    timestamp_confidence: Literal["high", "medium", "low"]
    notes: str = ""

@dataclass
class BoundaryAnnotation:
    left_token_id: str
    right_token_id: str
    boundary_type: Literal["no_switch", "hi_to_en", "en_to_hi", "uncertain"]
    boundary_time: float
    confidence: Literal["high", "medium", "low"]
    notes: str = ""

@dataclass
class IndependentAnnotation:
    schema_version: str
    partition: str
    recording_id: str
    speaker_id: str
    annotator_id: str
    tokens: List[TokenAnnotation]
    boundaries: List[BoundaryAnnotation] = field(default_factory=list)

class IndependentAnnotationValidator:
    def __init__(self, partition_manifest_path: str = "outputs/independent_evaluation/partition_manifest.json"):
        self.partition_manifest_path = Path(partition_manifest_path)
        self.valid_recs = set()
        self.valid_spks = set()
        if self.partition_manifest_path.exists():
            data = json.loads(self.partition_manifest_path.read_text("utf-8"))
            self.valid_recs = set(data.get("recording_ids", []))
            self.valid_spks = set(data.get("speaker_ids", []))

    def validate(self, annotation: IndependentAnnotation):
        errors = []
        
        if not annotation.annotator_id:
            errors.append("Rater identity (annotator_id) is required.")
            
        if self.valid_recs and annotation.recording_id not in self.valid_recs:
            errors.append(f"Recording {annotation.recording_id} not in frozen partition.")
            
        if self.valid_spks and annotation.speaker_id not in self.valid_spks:
            errors.append(f"Speaker {annotation.speaker_id} not in frozen partition.")

        if annotation.partition != "independent_acceptance":
            errors.append(f"Partition mismatch: {annotation.partition}")

        if not annotation.tokens:
            errors.append("Empty annotation set is not allowed.")

        seen_tids = set()
        last_pos = -1
        
        for idx, t in enumerate(annotation.tokens):
            if t.token_id in seen_tids:
                errors.append(f"Duplicate token ID: {t.token_id}")
            seen_tids.add(t.token_id)
            
            if t.position <= last_pos:
                errors.append(f"Tokens not in chronological order at position {t.position}")
            last_pos = t.position
            
            if t.start < 0:
                errors.append(f"Negative timestamp start: {t.start} for {t.token_id}")
            if t.end <= t.start:
                errors.append(f"End <= start timestamp: {t.end} <= {t.start} for {t.token_id}")
                
            if t.gold_language not in ["hi", "en", "other", "uncertain"]:
                errors.append(f"Invalid language label: {t.gold_language} for {t.token_id}")
            
            if t.language_confidence not in ["high", "medium", "low"]:
                errors.append(f"Invalid language confidence: {t.language_confidence} for {t.token_id}")
                
            if t.timestamp_confidence not in ["high", "medium", "low"]:
                errors.append(f"Invalid timestamp confidence: {t.timestamp_confidence} for {t.token_id}")

        for b in annotation.boundaries:
            if b.left_token_id not in seen_tids:
                errors.append(f"Boundary left token missing: {b.left_token_id}")
            if b.right_token_id not in seen_tids:
                errors.append(f"Boundary right token missing: {b.right_token_id}")
            if b.left_token_id == b.right_token_id:
                errors.append(f"Self-boundary rejected: {b.left_token_id}")
                
            if b.boundary_type not in ["no_switch", "hi_to_en", "en_to_hi", "uncertain"]:
                errors.append(f"Invalid boundary type: {b.boundary_type}")
                
            if b.confidence not in ["high", "medium", "low"]:
                errors.append(f"Invalid boundary confidence: {b.confidence}")

        if errors:
            raise ValueError("\n".join(errors))

        return True

def serialize_annotation(annotation: IndependentAnnotation) -> str:
    return json.dumps(asdict(annotation), indent=2)

def deserialize_annotation(json_str: str) -> IndependentAnnotation:
    d = json.loads(json_str)
    tokens = [TokenAnnotation(**t) for t in d.pop("tokens", [])]
    boundaries = [BoundaryAnnotation(**b) for b in d.pop("boundaries", [])]
    return IndependentAnnotation(tokens=tokens, boundaries=boundaries, **d)
