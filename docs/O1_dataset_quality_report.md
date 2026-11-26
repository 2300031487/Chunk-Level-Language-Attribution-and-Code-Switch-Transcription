# Objective 1 (O1) — Dataset Quality & Validation Report

**Validation Status**: PASSED (No Schema/Integrity Violations)
**Total Errors**: 0
**Total Warnings**: 0

## Utterance Manifest Status Distribution

- **Total Manifest Utterances**: 100
- **Pending**: 100
- **Annotated (Complete)**: 0
- **Needs Review**: 0
- **Unusable / Corrupt**: 0

## Word & Boundary Ground Truth Counts

- **Annotated Words on Disk**: 0
- **Annotated Boundaries on Disk**: 0

## Quality Controls Verified

1. [x] **Language Label Integrity**: Labels restricted to `hi`, `en`, `other`.
2. [x] **Timestamp Temporal Consistency**: Mandatory $start < end$ and non-negative timestamps.
3. [x] **Boundary Monotonicity**: Boundary times validated within utterance intervals.
4. [x] **Rater / Annotator Identity**: Non-empty annotator metadata required for all submitted rows.
5. [x] **Status-Annotation Synchrony**: Completed status strictly requires corresponding word records.
6. [x] **Unusable Sample Auditing**: Problematic samples tracked with explicit justification notes.
7. [x] **No Fake Predictions**: Zero model predictions copied to gold fields.
