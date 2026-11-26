from report_generator.helpers import (
    add_chapter_title, add_heading_1, add_heading_2, add_heading_3,
    add_p, add_bullet, add_callout, add_table,
    add_landscape_section, add_portrait_section
)

def build_appendices(doc):
    # =========================================================================
    # APPENDIX A: OBJECTIVE-TO-EVIDENCE TRACEABILITY MATRIX (TEMPLATE H)
    # =========================================================================
    add_landscape_section(doc)
    add_chapter_title(doc, "A", "Objective-to-Evidence Traceability Matrix (Template H)")
    
    add_p(doc, (
        "In conformance with official KLEF Cluster A requirements, Template H establishes the end-to-end traceability crosswalk "
        "linking the five approved capstone objectives (O1 through O5) to requirements, architectural designs, build artifacts, "
        "test suites, empirical results, and final closure status across both Semester VII and Semester VIII."
    ))
    
    t_a_headers = ["Obj ID", "Objective Statement & Success Criteria", "Requirement Refs", "Design / Protocol Refs", "Build / Module Refs", "Test / Verification Refs", "Result / Evidence Refs", "Final Closure Status"]
    t_a_data = [
        ["O1", "Dataset validation & ground truth infrastructure (100% audio presence, 0 schema errors, stable token IDs)", "REQ-F01, REQ-D01..03", "Sec 4.5, docs/O1_annotation_protocol.md", "annotation_app.py, create_annotation_subset.py", "validate_annotations.py, manifest quality report", "E-DATA-001 (30 WAVs, 3,136 utts verified; 0 schema errors; audit manifest)", "COMPLETED (Semester VII)"],
        ["O2", "Reproducible ASR baseline systems (Whisper Base, Qwen Hinglish, fixed-chunk comparison, WER/CER)", "REQ-F03, REQ-Q01", "Sec 4.6, docs/O2_baseline_experiment_design.md", "src/transcriber.py, run_o2_baselines.py, configs/", "src/asr_evaluator.py, Levenshtein WER/CER harness", "E-O2-001 (Qwen fixed-chunk WER 0.3439, CER 0.3248, 26,676s runtime; config JSON logged)", "COMPLETED (Semester VII)"],
        ["O3", "Improved language attribution & boundaries (+4% accuracy, Platt calibration, boundaries)", "REQ-F05, REQ-F06, REQ-A01", "Sec 4.3, Sec 4.4, Sec 4.6, ADR-03", "src/language_attribution_v2.py, confidence_calibration.py", "tests/test_code_switch.py, NT-3, NT-4 tests", "E-PIPE-001 (0.142s pipeline run), E-KPI-001 (pilot F1 0.9697)", "IMPLEMENTED & TESTED (Semester VIII)"],
        ["O4", "Integrated application development (FastAPI async worker + React 19 UI + JSON export)", "REQ-F01..08, REQ-I01..03", "Sec 4.2, Sec 4.7, ADR-05", "src/api.py, frontend/src/App.jsx, run_server.py", "tests/test_api.py, test_api_save.py, AC-1, AC-2", "E-PIPE-001, interactive transcript badges, JSON export verified", "IMPLEMENTED & DELIVERED (Semester VIII)"],
        ["O5", "Evaluation protocol & validation infrastructure (held-out partition, audio-first annotation tool, pilot attribution/calibration benchmarks)", "REQ-Q02, REQ-S06", "Sec 4.5, docs/independent_evaluation_protocol.md, ADR-04", "src/create_partition.py, annotation_app.py, run_stage3_evaluation.py", "tests/test_api_save.py, 13 regression tests, NT-1..5", "E-DATA-001, E-KPI-001 (pilot accuracy 96.97%, ECE 0.0159), E-ACC-001", "COMPLETED & EVIDENCED (Semester VIII)"]
    ]
    add_table(doc, t_a_headers, t_a_data, col_widths=[14, 46, 24, 30, 32, 32, 36, 20], caption="Table A.1: Objective-to-Evidence Traceability Matrix (Template H)")

    # =========================================================================
    # APPENDIX B: REQUIREMENTS ACCEPTANCE AND TEST INDEX (TEMPLATE J)
    # =========================================================================
    add_chapter_title(doc, "B", "Requirements Acceptance and Complete Test/Validation Index (Template J)")
    
    add_p(doc, (
        "Template J records the formal release acceptance matrix mapping all functional, quality, and security requirements "
        "to implemented code components, automated test conditions, empirical measurements, and acceptance status."
    ))
    
    t_b_headers = ["Req ID", "Function / Quality Attribute", "Metric & Acceptance Threshold", "Build / Code Component", "Test ID & Condition", "Actual Empirical Result", "Status", "Evidence ID"]
    t_b_data = [
        ["REQ-F01", "Audio ingestion & upload", "100% pass on standard audio formats (WAV, MP3, M4A, FLAC, OGG)", "src/audio_loader.py, src/api.py", "TC-INGEST-01 (format matrix decoding)", "Successfully decodes and resamples all tested containers", "PASS", "E-DATA-001"],
        ["REQ-F02", "Audio normalization & preproc", "16,000 Hz mono PCM float32 [-1.0, +1.0]", "src/audio_loader.py", "TC-PREPROC-01 (signal inspection)", "Output exact 16kHz mono float32 array", "PASS", "E-DATA-001"],
        ["REQ-F03", "Automatic speech recognition", "Generate verbatim Hindi-English code-switch transcript", "src/transcriber.py, qwen_live_transcriber.py", "TC-ASR-01 (MUCS 30-WAV benchmark)", "WER 0.3439, CER 0.3248 on Qwen fixed-chunk run", "SUPPORTED", "E-O2-001"],
        ["REQ-F04", "Word-level timestamp extraction", "Monotonic word intervals (start < end, coverage > 95%)", "src/word_alignment.py", "TC-ALIGN-01 (8-recording batch)", "10,679 of 10,702 words aligned (99.79% coverage)", "PASS", "E-ALIGN-001"],
        ["REQ-F05", "Multi-tier language attribution", "Script & lexical language tagging (hi/en/other/uncertain)", "src/language_attribution_v2.py", "TC-ATTR-01 (200-token gold pilot)", "Stage 3.2 Accuracy 96.97%, Macro-F1 0.9664", "PILOT ONLY", "E-KPI-001"],
        ["REQ-F06", "Code-switch boundary detection", "Identify adjacent token transitions (hi->en, en->hi)", "src/code_switch_detection.py", "TC-CSD-01 (30-segment benchmark)", "199 boundaries detected (96 hi->en, 103 en->hi)", "PASS", "E-KPI-001"],
        ["REQ-F07", "Interactive transcript display", "Render timestamped words, badges, and search filter", "frontend/src/App.jsx", "TC-UI-01 (browser functional validation)", "Interactive badge rendering and dynamic search verified", "PASS", "E-PIPE-001"],
        ["REQ-F08", "Structured transcript export", "Export valid JSON schema with tokens, spans, and labels", "src/api.py, src/output_writer.py", "TC-EXP-01 (schema validation test)", "Valid JSON payload export verified", "PASS", "E-PIPE-001"],
        ["REQ-S01", "Audio content & mime verification", "Reject non-audio files and disguised payloads", "src/audio_loader.py", "TC-SEC-01 (invalid payload upload)", "Raises descriptive decoding error on corrupt binary", "PASS", "E-ACC-001"],
        ["REQ-S06", "Ground-truth data separation", "Zero leakage of model predictions into annotation gold", "annotation_app.py, run_independent_annotation.py", "TC-SEC-06 (13 regression test suite)", "Labels stored in separate schema; predictions untouched", "PASS", "E-ACC-001"],
        ["REQ-Q01", "Reproducible baseline execution", "Deterministic execution with fixed config JSON", "run_o2_baselines.py, experiments/configs/", "TC-REP-01 (repeated run verification)", "Exact config JSON logged; execution trace preserved", "SUPPORTED", "E-O2-001"],
        ["REQ-O01", "Production cloud deployment", "Multi-tenant auth, PostgreSQL, Docker containerization", "N/A (Local prototype boundary)", "TC-OPS-01 (deployment audit)", "Local workstation prototype boundary; cloud deployment is future work", "FUTURE WORK", "E-ACC-001"]
    ]
    add_table(doc, t_b_headers, t_b_data, col_widths=[16, 32, 36, 30, 30, 42, 24, 24], caption="Table B.1: Software Requirements and Release Acceptance Matrix (Template J)")

    # =========================================================================
    # APPENDIX C: STANDARDS, SAFETY, AND COMPLIANCE REGISTER
    # =========================================================================
    add_portrait_section(doc)
    add_chapter_title(doc, "C", "Standards/Compliance Register, Approvals and Safety/Ethics Evidence")
    
    add_p(doc, (
        "The project rigorously applies international software systems engineering standards across its lifecycle:"
    ))
    add_bullet(doc, "ISO/IEC/IEEE 29148:2018 (Requirements Engineering): Applied to define formal functional requirements, quality attributes, and traceability contracts in Chapter 3 and Appendix B.", bold_prefix="• ")
    add_bullet(doc, "ISO/IEC/IEEE 42010:2022 (Architecture Description): Applied in Chapter 4 to formulate C4 context, container, component, sequence, and data flow architecture views with explicit ADRs.", bold_prefix="• ")
    add_bullet(doc, "ISO/IEC 25010:2023 (Systems and Software Quality Requirements and Evaluation): Applied to evaluate product quality dimensions: performance efficiency, reliability, maintainability, and usability.", bold_prefix="• ")
    add_bullet(doc, "ISO/IEC/IEEE 29119:2022 (Software Testing): Applied in Chapter 6 to structure multi-tier verification (unit, component, integration, negative tests NT-1..5, and regressions).", bold_prefix="• ")
    add_bullet(doc, "Ethics and Data Privacy: Audio data represents publicly released educational screencasts; no biometric surveillance or personal identifiable information is processed. Local filesystem execution ensures zero external network transmission of voice packets.", bold_prefix="• ")

    # =========================================================================
    # APPENDIX D: EVIDENCE REGISTER AND REPRODUCIBILITY MANIFEST (TEMPLATE N)
    # =========================================================================
    add_chapter_title(doc, "D", "Master Evidence Register and Reproducibility Manifest (Template N)")
    
    add_p(doc, (
        "Template N indexes all empirical verification artifacts, dataset quality reports, baseline outputs, and failure logs "
        "supporting the findings presented in this report."
    ))
    
    t_d_headers = ["Evidence ID", "Artifact Description", "Evidence Category", "Objective Link", "Repository File Location", "Access Verification"]
    t_d_data = [
        ["E-DATA-001", "MUCS 2021 Dataset Audit & Quality Manifest", "Dataset", "O1 / REQ-F01", "docs/O1_dataset_audit.md", "VERIFIED (Local Disk)"],
        ["E-DATA-002", "100-Utterance Dataset Quality Audit", "Dataset", "O1 / REQ-D02", "docs/O1_dataset_quality_report.md", "VERIFIED (Local Disk)"],
        ["E-O2-001", "Controlled Baseline Comparison JSON (30 WAVs)", "Experiment", "O2 / REQ-F03", "outputs/o2_baselines/comparison.json", "VERIFIED (Local Disk)"],
        ["E-QWEN-001", "Qwen Hinglish 100-Segment Validation Record", "Experiment", "O2 / REQ-F03", "outputs/qwen_validation/summary.txt", "VERIFIED (Local Disk)"],
        ["E-ALIGN-001", "Word Alignment 8-Recording Batch Summary", "Experiment", "O2 / REQ-F04", "outputs/independent_evaluation/word_alignment/batch_summary.json", "VERIFIED (Local Disk)"],
        ["E-PH5-001", "Benchmark Integrity & 67-Deletion Trace Report", "Experiment", "O2 / REQ-F03", "outputs/phase5_final_benchmark_integrity_report.md", "VERIFIED (Local Disk)"],
        ["E-PIPE-001", "Unified Pipeline Integration Execution Summary", "Pipeline", "O3, O4 / REQ-F01..08", "outputs/pipeline/summary.txt", "VERIFIED (Local Disk)"],
        ["E-ACC-001", "Acceptance & Negative Test Execution Report", "Testing", "O5 / REQ-Q01..02", "outputs/evaluation/acceptance_report.md", "VERIFIED (Local Disk)"],
        ["E-KPI-001", "Key Performance Indicator Status Register", "Evaluation", "O5 / REQ-A01..02", "outputs/evaluation/kpi_status.md", "VERIFIED (Local Disk)"],
        ["E-BUG-001", "Language Persistence Fix & 13 Regression Tests", "Code Quality", "O4 / REQ-S06", "FINAL_REPORT.md", "VERIFIED (Local Disk)"]
    ]
    add_table(doc, t_d_headers, t_d_data, col_widths=[14, 34, 16, 16, 44, 20], caption="Table D.1: Master Evidence Register (Template N)")

    # =========================================================================
    # APPENDIX E: SOFTWARE ARTEFACT INDEX (TEMPLATES K & L)
    # =========================================================================
    add_chapter_title(doc, "E", "Software, Model, and API Asset Register (Templates K & L)")
    
    add_p(doc, (
        "Template L records all software assets, foundational models, datasets, and REST interfaces utilized in the platform."
    ))
    
    t_l_headers = ["Asset / Interface Name", "Version / Schema", "Producer / Source", "Consumer / Subsystem", "Licence / Terms", "Verification Status"]
    t_l_data = [
        ["MUCS 2021 Dataset", "Kaldi format; 30 WAVs", "Interspeech 2021 Organizers", "Audio Loader, Baseline Benchmarks", "Research Only (Interspeech)", "VERIFIED (Local Disk)"],
        ["OpenAI Whisper Base", "PyTorch weights (74M params)", "OpenAI", "Baseline ASR (transcriber.py)", "MIT License", "VERIFIED (Local Disk)"],
        ["Qwen Hinglish 0.6B", "OpenSLR104-v2 fine-tuned", "moorlee / Hugging Face", "Qwen Transcriber (qwen_live_transcriber.py)", "Apache 2.0 / Model Terms", "VERIFIED (Local Disk)"],
        ["FastAPI Service", "REST API v1.0.0", "FastAPI / Uvicorn", "React 19 Frontend Client", "MIT License", "VERIFIED (Localhost:8000)"],
        ["React Client SPA", "React 19 / Vite 8", "Node.js / Vite build", "Human Researcher / Annotator", "MIT License", "VERIFIED (Localhost:5173)"],
        ["Annotation App", "CLI & Web Workflow v1.0", "Internal Team Development", "Human Ground-Truth Raters", "Proprietary Academic", "VERIFIED (Local Disk)"]
    ]
    add_table(doc, t_l_headers, t_l_data, col_widths=[26, 26, 26, 30, 24, 22], caption="Table E.1: API, Data, and Model Asset Register (Template L)")

    # =========================================================================
    # APPENDIX F: REVIEW-GATE CLOSURE SHEETS AND CHANGE DECISIONS
    # =========================================================================
    add_chapter_title(doc, "F", "Review-Gate Closure Sheets and Material Change Decisions (Templates I & G)")
    
    add_p(doc, (
        "In accordance with KLEF Capstone Project evaluation procedures, formal review gates track progress across semesters. "
        "During Semester VII, the team completed the foundational engineering activities corresponding to O1 (dataset audit, "
        "ground-truth annotation protocol, manifest validation) and O2 (Whisper and Qwen baseline benchmarks, fixed-chunk experiments, "
        "WER/CER measurements, runtime analysis). While the technical deliverables and empirical results are fully evidenced in "
        "repository logs (E-DATA-001, E-DATA-002, E-O2-001) and Chapters 5 and 7, formal physical sign-off sheets for Semester VII review "
        "gates (G0 Inception, R1 Preliminary Review, PDR Preliminary Design Review) require administrative extraction from the team's "
        "physical Research Diary (tracked under PLC-EVD-007). This administrative gap does not diminish the technical completion of O1 and O2.\n\n"
        "Template G below documents the approved design specifications compared against the final as-built implementation across both semesters."
    ))
    
    t_g_headers = ["Subsystem / Objective", "Approved Specification (Charter)", "As-Built / Executed Implementation", "Reason for Technical Change", "Approval / Evidence"]
    t_g_data = [
        ["ASR Engine (O2)", "Whisper Base file-level decoding", "Dual Whisper + Qwen Hinglish fixed-chunking", "Mitigate severe Whisper language collapse on Hinglish", "docs/O2_baseline_comparison.md"],
        ["Attribution (O3)", "Single-tier Unicode script classifier", "Multi-tier script + lexical normalizer", "Resolve English technical terms written in Devanagari", "outputs/stage3_evaluation/"],
        ["Ground Truth (O5)", "Pre-filled predictions for annotation", "Blank audio-first annotation templates", "Prevent cognitive confirmation bias and circularity", "docs/O1_annotation_protocol.md"],
        ["Persistence (O4)", "Standard REST POST save handler", "Injected Cache-Control headers + DOM extraction", "Resolve browser caching bug losing saved annotations", "FINAL_REPORT.md (CHG-ANN-001)"]
    ]
    add_table(doc, t_g_headers, t_g_data, col_widths=[24, 34, 34, 36, 26], caption="Table F.1: Approved Design and Final Implementation Comparison (Template G)")

    # =========================================================================
    # APPENDIX G: INDIVIDUAL CONTRIBUTION STATEMENT (TEMPLATE M)
    # =========================================================================
    add_chapter_title(doc, "G", "Individual Contribution Statement and Guide Verification (Template M)")
    
    add_p(doc, (
        "Template M records the individual technical contributions, owned repository modules, and guide signoffs for each team member."
    ))
    
    t_m_headers = ["Member Name & ID", "Owned Objectives", "Substantive Technical Contribution", "Verifiable Commit / Run IDs", "Guide Signoff"]
    t_m_data = [
        ["Patla Divya Dharani Reddy (2300030966)", "O1, O2", "Engineered audio ingestion, 16 kHz normalization, MUCS dataset audit, slicing routines, and audio format conversion.", "src/audio_loader.py, docs/O1_dataset_audit.md", "[GUIDE SIGNATURE]"],
        ["G. Sunidhi (2300033452)", "O3, O5", "Formulated multi-tier language attribution, Devanagari/Latin script analyzer, lexical seed lexicon, and annotation guidelines.", "src/language_attribution_v2.py, outputs/stage3_evaluation/", "[GUIDE SIGNATURE]"],
        ["B. Charan (2300031487)", "O2, O4", "Constructed FastAPI backend, async job worker, PyTree compatibility patch, Whisper/Qwen wrappers, and unified pipeline.", "src/api.py, src/pipeline.py, src/transcriber.py", "[GUIDE SIGNATURE]"],
        ["K. Bharath Kumar (2300030365)", "O4, O5", "Developed React 19 frontend, badge visualization, audio scrubber, search filter, and annotation bugfix testing.", "frontend/src/App.jsx, test_api_save.py, FINAL_REPORT.md", "[GUIDE SIGNATURE]"]
    ]
    add_table(doc, t_m_headers, t_m_data, col_widths=[32, 18, 48, 30, 26], caption="Table G.1: Individual Contribution Statement and Matrix (Template M)")

    # =========================================================================
    # APPENDIX H: AI AND DIGITAL TOOL DISCLOSURES (TEMPLATE O)
    # =========================================================================
    add_chapter_title(doc, "H", "Responsible-Use Disclosure for AI and Digital Tools (Template O)")
    
    add_p(doc, (
        "See Table P.6 in the Preliminary Pages for the complete disclosure of foundational AI models (Whisper, Qwen) and digital "
        "development assistants utilized in this capstone, conforming to official KLEF Template O."
    ))

    # =========================================================================
    # APPENDIX I: DISSEMINATION, IP, AND DEPLOYMENT DOCUMENTATION
    # =========================================================================
    add_chapter_title(doc, "I", "Dissemination/IP Evidence and User/Operator Guide")
    
    add_p(doc, (
        "Intellectual Property & Dissemination: No patent applications, commercial licensing agreements, or external copyright "
        "assignments have been filed. The codebase is maintained as an open academic research prototype for educational evaluation.\n\n"
        "Operator Quick-Start Instructions:\n"
        "1. Launch Backend: `python run_server.py` (spawns FastAPI on port 8000 with PyTree patch).\n"
        "2. Launch Frontend: In a separate terminal, navigate to `frontend/` and execute `npm run dev` (spawns Vite on port 5173).\n"
        "3. Access Interface: Open Chromium browser to `http://localhost:5173`.\n"
        "4. Execution: Select an audio sample or upload a WAV file, select the engine (`qwen` or `whisper`), set max duration, and click 'Run Analysis'."
    ))
