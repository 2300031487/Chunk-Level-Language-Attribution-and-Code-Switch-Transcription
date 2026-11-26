import unittest
import json
from pathlib import Path
from src.independent_annotation import (
    IndependentAnnotation, TokenAnnotation, BoundaryAnnotation,
    IndependentAnnotationValidator, serialize_annotation, deserialize_annotation
)

class TestIndependentAnnotation(unittest.TestCase):
    def setUp(self):
        # We assume the partition manifest exists from I-1
        self.validator = IndependentAnnotationValidator("outputs/independent_evaluation/partition_manifest.json")
        # Ensure we don't strictly require valid_recs if it's missing in test environment,
        # but in actual repo it should exist. Let's just create a dummy if missing or override for tests.
        self.validator.valid_recs = {"rec1"}
        self.validator.valid_spks = {"spk1"}
        
        self.base_token = TokenAnnotation(
            token_id="t1", position=1, token="hello", start=0.0, end=1.0,
            gold_language="en", language_confidence="high", timestamp_confidence="high"
        )
        self.base_annot = IndependentAnnotation(
            schema_version="1.0", partition="independent_acceptance",
            recording_id="rec1", speaker_id="spk1", annotator_id="rater_A",
            tokens=[self.base_token]
        )

    def test_valid_annotation_accepted(self):
        self.assertTrue(self.validator.validate(self.base_annot))

    def test_invalid_language_label_rejected(self):
        self.base_annot.tokens[0].gold_language = "fr"
        with self.assertRaisesRegex(ValueError, "Invalid language label"):
            self.validator.validate(self.base_annot)

    def test_invalid_confidence_rejected(self):
        self.base_annot.tokens[0].language_confidence = "sure"
        with self.assertRaisesRegex(ValueError, "Invalid language confidence"):
            self.validator.validate(self.base_annot)
            
    def test_negative_timestamp_rejected(self):
        self.base_annot.tokens[0].start = -1.0
        with self.assertRaisesRegex(ValueError, "Negative timestamp"):
            self.validator.validate(self.base_annot)
            
    def test_end_leq_start_rejected(self):
        self.base_annot.tokens[0].end = 0.0
        with self.assertRaisesRegex(ValueError, "End <= start timestamp"):
            self.validator.validate(self.base_annot)
            
    def test_duplicate_token_id_rejected(self):
        self.base_annot.tokens.append(self.base_token)
        with self.assertRaisesRegex(ValueError, "Duplicate token ID"):
            self.validator.validate(self.base_annot)
            
    def test_invalid_boundary_type_rejected(self):
        self.base_annot.tokens.append(TokenAnnotation(
            token_id="t2", position=2, token="world", start=1.0, end=2.0,
            gold_language="en", language_confidence="high", timestamp_confidence="high"
        ))
        self.base_annot.boundaries.append(BoundaryAnnotation(
            left_token_id="t1", right_token_id="t2", boundary_type="weird", boundary_time=1.0, confidence="high"
        ))
        with self.assertRaisesRegex(ValueError, "Invalid boundary type"):
            self.validator.validate(self.base_annot)
            
    def test_boundary_missing_token_rejected(self):
        self.base_annot.boundaries.append(BoundaryAnnotation(
            left_token_id="t1", right_token_id="t2", boundary_type="no_switch", boundary_time=1.0, confidence="high"
        ))
        with self.assertRaisesRegex(ValueError, "Boundary right token missing"):
            self.validator.validate(self.base_annot)
            
    def test_self_boundary_rejected(self):
        self.base_annot.boundaries.append(BoundaryAnnotation(
            left_token_id="t1", right_token_id="t1", boundary_type="no_switch", boundary_time=1.0, confidence="high"
        ))
        with self.assertRaisesRegex(ValueError, "Self-boundary rejected"):
            self.validator.validate(self.base_annot)
            
    def test_partition_mismatch(self):
        self.base_annot.partition = "dev"
        with self.assertRaisesRegex(ValueError, "Partition mismatch"):
            self.validator.validate(self.base_annot)
            
    def test_unknown_recording(self):
        self.base_annot.recording_id = "rec2"
        with self.assertRaisesRegex(ValueError, "not in frozen partition"):
            self.validator.validate(self.base_annot)
            
    def test_wrong_speaker(self):
        self.base_annot.speaker_id = "spk2"
        with self.assertRaisesRegex(ValueError, "not in frozen partition"):
            self.validator.validate(self.base_annot)
            
    def test_rater_identity_required(self):
        self.base_annot.annotator_id = ""
        with self.assertRaisesRegex(ValueError, "Rater identity"):
            self.validator.validate(self.base_annot)
            
    def test_empty_annotation_rejected(self):
        self.base_annot.tokens = []
        with self.assertRaisesRegex(ValueError, "Empty annotation set"):
            self.validator.validate(self.base_annot)
            
    def test_serialization_roundtrip(self):
        s = serialize_annotation(self.base_annot)
        a2 = deserialize_annotation(s)
        self.assertEqual(a2.recording_id, "rec1")
        self.assertEqual(a2.tokens[0].token_id, "t1")
        self.assertEqual(a2.tokens[0].gold_language, "en")
        
    def test_chronological_order(self):
        self.base_annot.tokens.append(TokenAnnotation(
            token_id="t2", position=0, token="bad", start=1.0, end=2.0,
            gold_language="en", language_confidence="high", timestamp_confidence="high"
        ))
        with self.assertRaisesRegex(ValueError, "chronological order"):
            self.validator.validate(self.base_annot)

if __name__ == "__main__":
    unittest.main()
