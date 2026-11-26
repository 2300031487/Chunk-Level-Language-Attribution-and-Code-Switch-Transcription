import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

wb = openpyxl.Workbook()

# Style definitions
header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
sub_header_fill = PatternFill(start_color="DCE6F1", end_color="DCE6F1", fill_type="solid")
sub_header_font = Font(name="Calibri", size=10, bold=True, color="1F497D")

title_font = Font(name="Calibri", size=14, bold=True, color="1F497D")
section_font = Font(name="Calibri", size=12, bold=True, color="000000")
data_font = Font(name="Calibri", size=10, color="000000")
bold_data_font = Font(name="Calibri", size=10, bold=True, color="000000")

thin_border_side = Side(style="thin", color="D9D9D9")
grid_border = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
thick_bottom = Border(bottom=Side(style="medium", color="1F497D"))

align_left = Alignment(horizontal="left", vertical="center", wrap_text=True)
align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
align_right = Alignment(horizontal="right", vertical="center")

def style_table(ws, start_row, headers, data, col_widths=None):
    # Header row
    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=col_idx, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = align_center
        cell.border = grid_border
    ws.row_dimensions[start_row].height = 26

    # Data rows
    curr_row = start_row + 1
    for row_data in data:
        for col_idx, val in enumerate(row_data, start=1):
            cell = ws.cell(row=curr_row, column=col_idx, value=val)
            cell.font = data_font
            cell.border = grid_border
            # Alignment logic
            if str(val) in ["PASS", "COMPLETED", "CLOSED", "SUPPORTED", "100%", "99.79%"]:
                cell.alignment = align_center
                cell.fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
                cell.font = Font(name="Calibri", size=10, bold=True, color="375623")
            elif "PARTIAL" in str(val) or "PILOT" in str(val) or "DEGRADED" in str(val) or "OPEN" in str(val) or "UNVERIFIED" in str(val):
                cell.alignment = align_center
                cell.fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
                cell.font = Font(name="Calibri", size=10, bold=True, color="7F6000")
            elif "NOT" in str(val) or "PENDING" in str(val) or "FAIL" in str(val):
                cell.alignment = align_center
                cell.fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
                cell.font = Font(name="Calibri", size=10, bold=True, color="C65911")
            elif col_idx in [1, 2] and len(str(val)) < 15:
                cell.alignment = align_center
            else:
                cell.alignment = align_left
        ws.row_dimensions[curr_row].height = 22
        curr_row += 1

    # Apply col widths
    if col_widths:
        for col_idx, w in enumerate(col_widths, start=1):
            ws.column_dimensions[get_column_letter(col_idx)].width = w

# -------------------------------------------------------------
# Sheet 1: KLEF Official Guideline Traceability
# -------------------------------------------------------------
ws1 = wb.active
ws1.title = "KLEF Guideline Traceability"
ws1.views.sheetView[0].showGridLines = True

ws1.cell(row=1, column=1, value="KLEF CLUSTER A - CAPSTONE REPORT REQUIREMENT TRACEABILITY MATRIX").font = title_font
ws1.cell(row=2, column=1, value="Platform: Chunk-Level Language Attribution and Code-Switch Transcription Platform | Academic Year: 2026-27").font = data_font

headers1 = [
    "KLEF Guideline Item", "Prescribed Purpose / Mandatory Content", "Report Chapter / Section", 
    "Report Status", "Evidence Source / Artifact Reference", "Compliance & Evaluation Notes"
]

data1 = [
    ("Outer Laminated Cover", "Institutional logo, project identity, team, guide, department", "Outer Cover", "COMPLETED", "Template A / Official KL Logo", "Complies with official branded format; no page number"),
    ("Inner Title Page", "Identical identity printed on white A4 paper; no page number", "Inner Title Page", "COMPLETED", "Template A specification", "Complies exactly with Outer Cover details"),
    ("Student Declaration", "Originality statement, signed table with student IDs and dates", "Preliminary Page iii", "COMPLETED", "Template B / Research Diary", "Includes 4 team members with explicit signature blocks"),
    ("Completion Certificate", "Guide, Co-guide, HOD, and External Examiner certification", "Preliminary Page iv", "COMPLETED", "Template C", "Formatted with exact university role blocks"),
    ("Approval / Evaluation Sheet", "Prescribed viva committee examination record", "Preliminary Page v", "COMPLETED", "Institutional Template", "Provided for viva voce committee signatures"),
    ("Acknowledgements", "Academic support, guide, university, challenge maintainers", "Preliminary Page vi", "COMPLETED", "Official acknowledgements", "Explicitly credits MUCS challenge and faculty"),
    ("Structured Abstract", "250-350 words: Problem, Mandate, SSE Method, Result, Impact, Keywords", "Preliminary Page vii", "COMPLETED", "Template D", "Structured under 7 mandatory prompts; 320 words"),
    ("Project at a Glance", "One-page non-specialist visual and evidence summary", "Preliminary Page viii", "COMPLETED", "Figure Glance / Summary Table", "High-level diagram and leading metrics table"),
    ("Team & AI Disclosure", "Provisional work allocation and responsible AI tool disclosures", "Preliminary Page ix", "COMPLETED", "Template O & Appendix H", "Discloses Whisper, Qwen, and coding tool boundaries"),
    ("Table of Contents", "Automatic multilevel numbering with Roman and Arabic pages", "Preliminary Pages x-xi", "COMPLETED", "Word Document Engine", "Multilevel headings from Preliminary to Appendix J"),
    ("List of Figures & Tables", "Sequential chapter-based figure and table captions", "Preliminary Pages xii-xiii", "COMPLETED", "Document Index", "Figures 4.1-4.7, Fig Glance, and Tables 1.1-10.2"),
    ("List of Abbreviations & Symbols", "Exhaustive acronym definitions and mathematical notation", "Preliminary Pages xiv-xv", "COMPLETED", "Engineering Glossaries", "Defines ASR, WER, CER, RTF, ECE, Platt params"),
    ("Chapter 1: Context & Objectives", "Mandate, problem source, stakeholders, scope, O1-O5, SDG", "Chapter 1 (Sec 1.1 - 1.10)", "COMPLETED", "docs/O1_dataset_audit.md, contract", "Strictly separates technical outcome from societal impact"),
    ("Chapter 2: Literature & Gap", "Multilingual ASR, code-switching, alignment, gap statement", "Chapter 2 (Sec 2.1 - 2.8)", "COMPLETED", "Interspeech/NeurIPS/IEEE papers", "Evidence-backed gap: lack of word-level attribution gold"),
    ("Chapter 3: Requirements & SRS", "Users, REQ-F01..08, quality attributes, security, acceptance", "Chapter 3 (Sec 3.1 - 3.9)", "COMPLETED", "docs/O1_engineering_contract.md", "Freezes testable functional and quality attribute contracts"),
    ("Chapter 4: System Architecture", "C4 Context, Pipeline, Components, DFD, Sequence, Schemas, ADRs", "Chapter 4 (Sec 4.1 - 4.9)", "COMPLETED", "generate_diagrams.py / ADRs", "Includes 7 architectural figures and ADR-01 to ADR-06"),
    ("Chapter 5: Implementation", "Modules, preprocessing, Whisper/Qwen ASR, alignment, fusion, API", "Chapter 5 (Sec 5.1 - 5.12)", "COMPLETED", "src/*.py, frontend/src/App.jsx", "Documents repository mapping, React UI, and test suites"),
    ("Chapter 6: Verification & Tests", "Test strategy, unit, component, API, negative tests, security", "Chapter 6 (Sec 6.1 - 6.9)", "COMPLETED", "tests/, outputs/evaluation/", "Documents NT-1..NT-5, AC-1..AC-4, and 13 regressions"),
    ("Chapter 7: Results & Evaluation", "Controlled baselines, Qwen Hinglish, excerpt adjustment, RTF", "Chapter 7 (Sec 7.1 - 7.9)", "COMPLETED", "outputs/o2_baselines/, phase5 report", "Reports fixed-chunk WER 0.3439 and adjusted WER 20.39%"),
    ("Chapter 8: Outcomes & Impact", "Planned vs achieved, SDG 4, feasibility, privacy, deployment", "Chapter 8 (Sec 8.1 - 8.8)", "COMPLETED", "Template F / Sustainability analysis", "Honest gap-to-impact: educational indexing potential"),
    ("Chapter 9: Project Execution", "Sem VII/VIII milestones, G0-Final Defence gates, contributions", "Chapter 9 (Sec 9.1 - 9.7)", "COMPLETED", "Review gate logs, Team matrix", "Tracks review gates and risk mitigations (CHG-ANN-001)"),
    ("Chapter 10: Conclusions", "Mandate resolution, O1-O5 status, limitations, future work", "Chapter 10 (Sec 10.1 - 10.6)", "COMPLETED", "Engineering synthesis", "Prioritizes 2-rater gold completion and chunk overlap"),
    ("References", "IEEE reference format; 20+ verified real citations", "References (Refs 1-22)", "COMPLETED", "Verified bibliographies", "No AI-invented or inaccessible citations"),
    ("Appendices A - J", "Mandatory templates A through O, traceability, reproducibility", "Appendices A through J", "COMPLETED", "Full Appendix Package", "Complete registers for ADRs, APIs, models, gate logs")
]

style_table(ws1, 4, headers1, data1, [24, 38, 22, 14, 32, 38])

# -------------------------------------------------------------
# Sheet 2: O1-O5 Traceability Matrix (Template H)
# -------------------------------------------------------------
ws2 = wb.create_sheet(title="Template H - O1-O5 Traceability")
ws2.views.sheetView[0].showGridLines = True

ws2.cell(row=1, column=1, value="TEMPLATE H: OBJECTIVE-TO-EVIDENCE TRACEABILITY MATRIX").font = title_font
ws2.cell(row=2, column=1, value="Cluster A - Software Systems Engineering | Two-Semester Capstone Project").font = data_font

headers2 = [
    "Obj ID", "Objective Mandate & Success Criterion", "Requirement Refs", 
    "Design / Protocol Refs", "Build / Experiment Refs", "Test / Validation Refs", 
    "Result / Evidence Refs", "Final Status"
]

data2 = [
    ("O1", "Dataset validation & ground-truth benchmark (100% file presence, stable token IDs, schema validity)", "REQ-F01, REQ-D01..03", "Sec 4.5, docs/O1_annotation_protocol.md", "annotation_app.py, create_annotation_subset.py", "validate_annotations.py, manifest quality audit", "E-DATA-001, 30 WAVs, 3,136 utts verified; 0 schema errors", "PARTIAL (Gold pending)"),
    ("O2", "Reproducible ASR baseline systems (Whisper Base, Qwen Hinglish, fixed-chunk comparison)", "REQ-F03, REQ-Q01", "Sec 4.6, docs/O2_baseline_experiment_design.md", "src/transcriber.py, run_o2_baselines.py, configs/", "src/asr_evaluator.py, Levenshtein WER/CER harness", "E-O2-001 (Qwen fixed-chunk: WER 0.3439, CER 0.3248, 26,676s)", "PARTIAL (1 full run)"),
    ("O3", "Improved language attribution & boundary detection (lexical normalization, smoothing, calibration)", "REQ-F05, REQ-F06, REQ-A01", "Sec 4.3, Sec 4.4, Sec 4.6, ADR-03", "src/language_attribution_v2.py, confidence_calibration.py", "tests/test_code_switch.py, NT-3, NT-4 tests", "E-PIPE-001 (0.142s pipeline run), E-KPI-001 (pilot F1 0.9697)", "PARTIAL (Pilot validated)"),
    ("O4", "Integrated application development (FastAPI backend + React 19/Vite 8 frontend + JSON export)", "REQ-F01..08, REQ-I01..03", "Sec 4.2, Sec 4.7, ADR-05", "src/api.py, frontend/src/App.jsx, run_server.py", "tests/test_api.py, test_api_save.py, AC-1, AC-2", "E-PIPE-001, interactive transcript badges, JSON download", "PARTIAL (Local prototype)"),
    ("O5", "Independent system evaluation (held-out partition, 2 raters, Cohen's kappa, reviewer time)", "REQ-Q02, REQ-A02", "Sec 4.5, docs/independent_evaluation_protocol.md", "src/create_partition.py, rater_A/B workspaces", "outputs/evaluation/acceptance_report.md, NT-5", "E-ACC-001 (AC-3 flagged NOT READY; 2-rater gold unadjudicated)", "NOT COMPLETE (Open)")
]

style_table(ws2, 4, headers2, data2, [10, 36, 18, 28, 30, 30, 36, 18])

# -------------------------------------------------------------
# Sheet 3: Requirements & Acceptance Matrix (Template J)
# -------------------------------------------------------------
ws3 = wb.create_sheet(title="Template J - Requirements Acceptance")
ws3.views.sheetView[0].showGridLines = True

ws3.cell(row=1, column=1, value="TEMPLATE J: SOFTWARE REQUIREMENTS AND RELEASE ACCEPTANCE MATRIX").font = title_font

headers3 = [
    "Req ID", "Function / Quality Attribute", "Metric + Acceptance Threshold", 
    "Build / Component", "Test ID + Test Condition", "Actual Measured Result", "Status", "Evidence ID"
]

data3 = [
    ("REQ-F01", "Audio ingestion & upload", "100% pass on standard audio formats (WAV, MP3, M4A, FLAC, OGG)", "src/audio_loader.py, src/api.py", "TC-INGEST-01 (format matrix decoding)", "Successfully decodes and resamples all tested containers", "PASS", "E-DATA-001"),
    ("REQ-F02", "Audio preprocessing & normalization", "16,000 Hz mono PCM float32 [-1.0, +1.0]", "src/audio_loader.py", "TC-PREPROC-01 (signal inspection)", "Output exact 16kHz mono float32 array", "PASS", "E-DATA-001"),
    ("REQ-F03", "Automatic speech recognition", "Generate verbatim Hindi-English code-switch transcript", "src/transcriber.py, qwen_live_transcriber.py", "TC-ASR-01 (MUCS 30-WAV benchmark)", "WER 0.3439, CER 0.3248 on Qwen fixed-chunk run", "SUPPORTED", "E-O2-001"),
    ("REQ-F04", "Word-level timestamp extraction", "Monotonic word intervals (start < end, coverage > 95%)", "src/word_alignment.py", "TC-ALIGN-01 (8-recording batch)", "10,679 of 10,702 words aligned (99.79% coverage)", "PASS", "E-ALIGN-001"),
    ("REQ-F05", "Multi-tier language attribution", "Script & lexical language tagging (hi/en/other/uncertain)", "src/language_attribution_v2.py", "TC-ATTR-01 (200-token gold pilot)", "Stage 3.2 Accuracy 96.97%, Macro-F1 0.9664", "PILOT ONLY", "E-KPI-001"),
    ("REQ-F06", "Code-switch boundary detection", "Identify adjacent token transitions (hi->en, en->hi)", "src/code_switch_detection.py", "TC-CSD-01 (30-segment benchmark)", "199 boundaries detected (96 hi->en, 103 en->hi)", "PASS", "E-KPI-001"),
    ("REQ-F07", "Interactive transcript display", "Render timestamped words, badges, and search filter", "frontend/src/App.jsx", "TC-UI-01 (browser functional validation)", "Interactive badge rendering and dynamic search verified", "PASS", "E-PIPE-001"),
    ("REQ-F08", "Structured transcript export", "Export valid JSON schema with tokens, spans, and labels", "src/api.py, src/output_writer.py", "TC-EXP-01 (schema validation test)", "Valid JSON payload export verified", "PASS", "E-PIPE-001"),
    ("REQ-S01", "Audio content & mime verification", "Reject non-audio files and disguised payloads", "src/audio_loader.py", "TC-SEC-01 (invalid payload upload)", "Raises descriptive decoding error on corrupt binary", "PASS", "E-ACC-001"),
    ("REQ-S06", "Ground-truth data separation", "Zero leakage of model predictions into rater gold", "annotation_app.py, run_independent_annotation.py", "TC-SEC-06 (13 regression test suite)", "Labels stored in separate schema; predictions untouched", "PASS", "E-ACC-001"),
    ("REQ-Q01", "Reproducible baseline execution", "Deterministic execution with fixed config JSON", "run_o2_baselines.py, experiments/configs/", "TC-REP-01 (repeated run verification)", "Exact config JSON logged; execution trace preserved", "SUPPORTED", "E-O2-001"),
    ("REQ-O01", "Production cloud deployment", "Multi-tenant auth, PostgreSQL, Docker containerization", "N/A (Local prototype boundary)", "TC-OPS-01 (deployment audit)", "No cloud deployment or database implemented", "NOT EVIDENCED", "E-ACC-001")
]

style_table(ws3, 4, headers3, data3, [12, 28, 30, 26, 26, 32, 16, 16])

# -------------------------------------------------------------
# Sheet 4: Architecture Decision Register (Template K)
# -------------------------------------------------------------
ws4 = wb.create_sheet(title="Template K - Architecture Decisions")
ws4.views.sheetView[0].showGridLines = True

ws4.cell(row=1, column=1, value="TEMPLATE K: ARCHITECTURE DECISION REGISTER (ADR)").font = title_font

headers4 = [
    "ADR ID", "Architecture Decision", "Alternatives Compared", 
    "Driving Requirements", "Selected Option + Justification", "Consequence / Architectural Risk", "Evidence Ref"
]

data4 = [
    ("ADR-01", "Whisper Base as Primary Baseline", "Wav2Vec2 XLS-R, Conformer ASR, Qwen-ASR", "REQ-F03, REQ-Q01", "OpenAI Whisper base selected for reproducible open-source baseline. Broad vocabulary and robust zero-shot transcription.", "Model may collapse into single-language translation or hallucinate repetitive text when decoding mixed speech.", "experiments/configs/baseline_a.json"),
    ("ADR-02", "Fixed-Chunk vs File-Level Inference", "Full file-level decoding vs 15s/30s fixed chunking", "REQ-F03, REQ-F04", "Evaluate both independently. Chunking bounds memory and prevents hallucination spirals, but risks truncating words at seams.", "Fixed chunking accounts for 30 of 67 deletions at boundary seams in 169.63s excerpt.", "docs/O2_baseline_comparison.md"),
    ("ADR-03", "Decoupled Multi-Tier Attribution", "End-to-end multi-task ASR-LID vs post-ASR decoupled pipeline", "REQ-F05, REQ-F06", "Decoupled pipeline: Stage 3.1 Script -> Stage 3.2 Lexical Normalizer -> Stage 4 Smoothing. Allows modular testing.", "Attribution inherits transcription spelling errors; Romanized Hindi requires lexicon coverage.", "src/language_attribution_v2.py"),
    ("ADR-04", "Independent Gold Annotation Separation", "Pre-filling model predictions for raters vs blank audio-first templates", "REQ-S06, REQ-Q02", "Blank audio-first templates. Prevents confirmation bias and circular evaluation validity.", "Increases manual annotation time and cognitive load for student raters.", "docs/O1_annotation_protocol.md"),
    ("ADR-05", "Local File Storage vs Relational DB", "PostgreSQL database vs Flat JSON/CSV storage", "REQ-F08, REQ-Q01", "Flat JSON and CSV storage selected for research phase. Transparent diffing, simple audit trails, and zero database overhead.", "Limits concurrent multi-user write throughput; requires careful file locking during annotation.", "FINAL_REPORT.md (Bugfix CHG-ANN-001)"),
    ("ADR-06", "Platt Logistic Confidence Calibration", "Raw softmax heuristics vs Isotonic regression vs Platt scaling", "REQ-F05, REQ-A01", "Platt logistic calibration selected. Reduces Expected Calibration Error (ECE) from 0.2111 to 0.0159 on pilot evaluation.", "Trained on small 99-token pilot set; requires re-fitting on full adjudicated gold dataset.", "outputs/stage5_confidence/summary.txt")
]

style_table(ws4, 4, headers4, data4, [10, 26, 26, 18, 36, 32, 26])

# -------------------------------------------------------------
# Sheet 5: Evidence Register (Template N)
# -------------------------------------------------------------
ws5 = wb.create_sheet(title="Template N - Evidence Register")
ws5.views.sheetView[0].showGridLines = True

ws5.cell(row=1, column=1, value="TEMPLATE N: MASTER EVIDENCE REGISTER").font = title_font

headers5 = [
    "Evidence ID", "Artefact Description", "Category", 
    "Objective / Req", "Repository File Location", "Access Verification"
]

data5 = [
    ("E-DATA-001", "MUCS 2021 Dataset Audit & Quality Manifest", "Dataset", "O1 / REQ-F01", "docs/O1_dataset_audit.md", "VERIFIED (Local Disk)"),
    ("E-DATA-002", "100-Utterance Dataset Quality Audit", "Dataset", "O1 / REQ-D02", "docs/O1_dataset_quality_report.md", "VERIFIED (Local Disk)"),
    ("E-O2-001", "Controlled Baseline Comparison JSON (30 WAVs)", "Experiment", "O2 / REQ-F03", "outputs/o2_baselines/comparison.json", "VERIFIED (Local Disk)"),
    ("E-QWEN-001", "Qwen Hinglish 100-Segment Validation Record", "Experiment", "O2 / REQ-F03", "outputs/qwen_validation/summary.txt", "VERIFIED (Local Disk)"),
    ("E-ALIGN-001", "Word Alignment 8-Recording Batch Summary", "Experiment", "O2 / REQ-F04", "outputs/independent_evaluation/word_alignment/batch_summary.json", "VERIFIED (Local Disk)"),
    ("E-PH5-001", "Benchmark Integrity & 67-Deletion Trace Report", "Experiment", "O2 / REQ-F03", "outputs/phase5_final_benchmark_integrity_report.md", "VERIFIED (Local Disk)"),
    ("E-PIPE-001", "Unified Pipeline Integration Execution Summary", "Pipeline", "O3, O4 / REQ-F01..08", "outputs/pipeline/summary.txt", "VERIFIED (Local Disk)"),
    ("E-ACC-001", "Acceptance & Negative Test Execution Report", "Testing", "O5 / REQ-Q01..02", "outputs/evaluation/acceptance_report.md", "VERIFIED (Local Disk)"),
    ("E-KPI-001", "Key Performance Indicator Status Register", "Evaluation", "O5 / REQ-A01..02", "outputs/evaluation/kpi_status.md", "VERIFIED (Local Disk)"),
    ("E-BUG-001", "Language Persistence Fix & 13 Regression Tests", "Code Quality", "O4 / REQ-S06", "FINAL_REPORT.md", "VERIFIED (Local Disk)")
]

style_table(ws5, 4, headers5, data5, [14, 34, 16, 16, 44, 20])

# -------------------------------------------------------------
# Sheet 6: Review Gate Matrix (Template I)
# -------------------------------------------------------------
ws6 = wb.create_sheet(title="Template I - Review Gates")
ws6.views.sheetView[0].showGridLines = True

ws6.cell(row=1, column=1, value="TEMPLATE I: REVIEW-GATE CLOSURE SUMMARY").font = title_font

headers6 = [
    "Gate ID", "Scheduled Milestone Point", "Review Decision & Conditions", 
    "Actions Raised", "Closure Evidence Reference", "Gate Status"
]

data6 = [
    ("G0", "CP1 Week 2 (Semester VII)", "Approved project charter; focus on code-switch Hindi-English speech", "Freeze MUCS corpus scope and initial baseline requirements", "docs/O1_engineering_contract.md", "UNVERIFIED (Diary needed)"),
    ("R1", "CP1 Week 6 (Semester VII)", "Feasibility approved; verified lack of word-level attribution ground truth", "Establish audio-first annotation protocol to prevent circularity", "docs/O1_annotation_protocol.md", "UNVERIFIED (Diary needed)"),
    ("PDR", "CP1 Week 15 (Semester VII)", "Preliminary Design Review passed; O1 audit and O2 baselines established", "Execute full manifest benchmark and design decoupled attribution stages", "docs/O2_baseline_comparison.md", "UNVERIFIED (Diary needed)"),
    ("CDR", "CP2 Week 3 (Semester VIII)", "Critical Design Review passed; frozen integration & smoothing pipeline", "Implement boundary detection, Platt calibration, and FastAPI backend", "src/pipeline.py, src/api.py", "UNVERIFIED (Diary needed)"),
    ("Final Defence", "CP2 Week 15 (Semester VIII)", "Final submission review and viva voce defense", "Complete two-rater gold adjudication and external user evaluation", "output_report/KLEF_Capstone_Final_Report_Draft.docx", "PENDING VIVA VOCE")
]

style_table(ws6, 4, headers6, data6, [14, 24, 36, 36, 36, 24])

# Save workbook
output_path = "output_report/Report_Requirement_Traceability.xlsx"
wb.save(output_path)
print(f"Report_Requirement_Traceability.xlsx generated successfully at {output_path}")
