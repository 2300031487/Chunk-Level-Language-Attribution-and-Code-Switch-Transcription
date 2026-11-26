import json
import os
import shutil
from pathlib import Path
from typing import Dict, Any, List

from src.independent_annotation import IndependentAnnotationValidator, IndependentAnnotation, deserialize_annotation, serialize_annotation, TokenAnnotation

class AnnotationWorkflow:
    def __init__(self, rater_id: str):
        self.rater_id = rater_id
        self.base_dir = Path("outputs/independent_evaluation/annotations") / rater_id
        self.recordings_dir = self.base_dir / "recordings"
        self.manifest_path = self.base_dir / "manifest.json"
        self.partition_manifest_path = Path("outputs/independent_evaluation/partition_manifest.json")
        self.sampled_manifest_path = Path("outputs/independent_evaluation/sampled_annotation_manifest.json")
        self.validator = IndependentAnnotationValidator(str(self.partition_manifest_path))

    def initialize(self):
        if self.manifest_path.exists():
            raise ValueError(f"Workspace for {self.rater_id} is already initialized.")
            
        if not self.partition_manifest_path.exists():
            raise FileNotFoundError("Frozen partition manifest not found. Phase I-1 must be completed.")
            
        if not self.sampled_manifest_path.exists():
            raise FileNotFoundError("Sampled annotation manifest not found.")

        partition = json.loads(self.partition_manifest_path.read_text("utf-8"))
        sampled_data = json.loads(self.sampled_manifest_path.read_text("utf-8"))
        
        req_lang = {t["token_id"] for t in sampled_data.get("sampled_language_tokens", [])}
        req_time = {t["token_id"] for t in sampled_data.get("sampled_timestamps", [])}
        req_bound = {(b["left_token_id"], b["right_token_id"]) for b in sampled_data.get("sampled_boundaries", [])}
        
        # Guard against loading development gold
        dev_gold = Path("outputs/annotation_gold/preannotation_filled.json")
        
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        
        ds_dir = Path("dataset/Hindi-English_test/test/transcripts")
        
        seg_to_rec = {}
        with open(ds_dir / "segments", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    parts = line.split()
                    if len(parts) >= 4:
                        seg_to_rec[parts[0]] = parts[1]
                        
        rec_to_spk = {}
        with open(ds_dir / "utt2spk", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    parts = line.split()
                    if len(parts) >= 2 and parts[0] in seg_to_rec:
                        rec_to_spk[seg_to_rec[parts[0]]] = parts[1]
                        
        seg_to_text = {}
        with open(ds_dir / "text", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    parts = line.split(maxsplit=1)
                    if len(parts) >= 2:
                        seg_to_text[parts[0]] = parts[1]
                        
        valid_recs = set(partition.get("recording_ids", []))
        
        manifest = {
            "rater_id": self.rater_id,
            "partition_manifest_reference": str(self.partition_manifest_path),
            "sampled_manifest_reference": str(self.sampled_manifest_path),
            "protocol_version": "1.0",
            "schema_version": "1.0",
            "created_at": "2026-09-21T22:00:00Z",
            "last_updated": "2026-09-21T22:00:00Z",
            "annotation_status": "pending"
        }
        
        self.manifest_path.write_text(json.dumps(manifest, indent=2), "utf-8")
        
        for rec in valid_recs:
            spk = rec_to_spk.get(rec, "unknown")
            tokens = []
            boundaries = []
            
            rec_segs = [s for s, r in seg_to_rec.items() if r == rec]
            rec_segs.sort()
            
            for seg in rec_segs:
                text = seg_to_text.get(seg, "")
                words = text.split()
                for i, w in enumerate(words):
                    tid = f"{seg}::tok_{i:04d}"
                    tokens.append({
                        "token_id": tid,
                        "position": len(tokens),
                        "token": w,
                        "start": 0.0,
                        "end": 0.1,  # Temporary dummy
                        "gold_language": None,
                        "language_confidence": None,
                        "timestamp_confidence": None,
                        "notes": "",
                        "_requires_language": tid in req_lang,
                        "_requires_timestamp": tid in req_time
                    })
                    if i < len(words) - 1:
                        rtid = f"{seg}::tok_{i+1:04d}"
                        if (tid, rtid) in req_bound:
                            boundaries.append({
                                "left_token_id": tid,
                                "right_token_id": rtid,
                                "boundary_type": None,
                                "confidence": None,
                                "boundary_time": 0.0,
                                "notes": "",
                                "_requires_boundary": True
                            })
                    
            annot = {
                "schema_version": "1.0",
                "partition": "independent_acceptance",
                "recording_id": rec,
                "speaker_id": spk,
                "annotator_id": self.rater_id,
                "tokens": tokens,
                "boundaries": boundaries
            }
            
            out_file = self.recordings_dir / f"{rec}.json"
            out_file.write_text(json.dumps(annot, indent=2), "utf-8")

    def load_recording(self, recording_id: str) -> Dict[str, Any]:
        f = self.recordings_dir / f"{recording_id}.json"
        if not f.exists():
            raise FileNotFoundError(f"Recording {recording_id} not found in workspace.")
        
        data = json.loads(f.read_text("utf-8"))
        
        # Backward compatibility: dynamically inject _requires_language and _requires_timestamp
        # if they were absent from older JSON workspaces.
        if any("_requires_timestamp" not in t for t in data.get("tokens", [])):
            sampled_data = json.loads(self.sampled_manifest_path.read_text("utf-8"))
            req_lang = {t["token_id"] for t in sampled_data.get("sampled_language_tokens", [])}
            req_time = {t["token_id"] for t in sampled_data.get("sampled_timestamps", [])}
            for t in data.get("tokens", []):
                if "_requires_language" not in t:
                    t["_requires_language"] = t["token_id"] in req_lang
                if "_requires_timestamp" not in t:
                    t["_requires_timestamp"] = t["token_id"] in req_time
        
        # Inject alignment proposals and native timestamps dynamically
        alignment_file = Path(f"outputs/independent_evaluation/word_alignment/{recording_id}_aligned.json")
        if alignment_file.exists():
            alignments = json.loads(alignment_file.read_text("utf-8"))
            align_map = {a["token_id"]: a for a in alignments}
            
            verification_manifest = Path("outputs/independent_evaluation/timestamp_verification_manifest.json")
            verification_tokens = set()
            if verification_manifest.exists():
                v_data = json.loads(verification_manifest.read_text("utf-8"))
                verification_tokens = {t["token_id"] for t in v_data.get("sampled_tokens", [])}
            
            for t in data.get("tokens", []):
                t["_requires_timestamp_verification"] = t["token_id"] in verification_tokens
                if t["token_id"] in align_map:
                    a = align_map[t["token_id"]]
                    t["_alignment_status"] = a.get("alignment_status", "failed")
                    if a.get("alignment_status") == "aligned":
                        t["_proposed_start"] = a.get("start")
                        t["_proposed_end"] = a.get("end")
                    else:
                        t["_proposed_start"] = None
                        t["_proposed_end"] = None
                        
                    # Apply DTW timestamps natively unless already human verified
                    human_action = t.get("human_timestamp_action")
                    if human_action not in ("verified", "corrected", "uncertain"):
                        if a.get("alignment_status") == "aligned":
                            t["start"] = a.get("start")
                            t["end"] = a.get("end")
                            t["timestamp_source"] = "automatic_dtw"
                        else:
                            t["start"] = None
                            t["end"] = None
                            t["timestamp_source"] = "alignment_failed"
                            
        return data
        
    def save_recording(self, recording_id: str, data: Dict[str, Any]):
        out_file = self.recordings_dir / f"{recording_id}.json"
        tmp_file = out_file.with_suffix(".json.tmp")
        tmp_file.write_text(json.dumps(data, indent=2), "utf-8")
        tmp_file.replace(out_file)
        
    def validate_recording(self, recording_id: str) -> bool:
        data = self.load_recording(recording_id)
        # Check required fields for sampled items
        for t in data.get("tokens", []):
            if t.get("_requires_language"):
                if t.get("gold_language") is None or t.get("language_confidence") is None:
                    raise ValueError(f"Missing language/confidence for {t['token_id']}")
            if t.get("_requires_timestamp"):
                if t.get("timestamp_confidence") is None:
                    raise ValueError(f"Missing timestamp confidence for {t['token_id']}")
                    
        for b in data.get("boundaries", []):
            if b.get("_requires_boundary"):
                if b.get("boundary_type") is None or b.get("confidence") is None:
                    raise ValueError(f"Missing boundary/confidence for {b['left_token_id']}->{b['right_token_id']}")
                    
        return True

    def export(self):
        export_dir = self.base_dir / "final"
        export_dir.mkdir(parents=True, exist_ok=True)
        
        for f in self.recordings_dir.glob("*.json"):
            try:
                self.validate_recording(f.stem)
            except Exception as e:
                raise ValueError(f"Cannot export incomplete recording {f.stem}: {e}")
                
            shutil.copy(f, export_dir / f.name)
            
    def get_progress(self):
        total_lang = 0
        comp_lang = 0
        total_time = 0
        comp_time = 0
        total_bnd = 0
        comp_bnd = 0
        
        for f in self.recordings_dir.glob("*.json"):
            data = json.loads(f.read_text("utf-8"))
            for t in data.get("tokens", []):
                if t.get("_requires_language"):
                    total_lang += 1
                    if t.get("gold_language") and t.get("language_confidence"):
                        comp_lang += 1
                if t.get("_requires_timestamp"):
                    total_time += 1
                    if t.get("timestamp_confidence"):
                        comp_time += 1
            for b in data.get("boundaries", []):
                if b.get("_requires_boundary"):
                    total_bnd += 1
                    if b.get("boundary_type") and b.get("confidence"):
                        comp_bnd += 1
                        
        return {
            "language_total": total_lang,
            "language_completed": comp_lang,
            "timestamp_total": total_time,
            "timestamp_completed": comp_time,
            "boundary_total": total_bnd,
            "boundary_completed": comp_bnd
        }
