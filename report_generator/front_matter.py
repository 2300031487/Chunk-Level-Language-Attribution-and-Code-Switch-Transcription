import os
import docx
from docx.shared import Inches, Pt, RGBColor, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from report_generator.helpers import (
    FONT_FAMILY, COLOR_PRIMARY, COLOR_BLACK, COLOR_SECONDARY,
    add_p, add_bullet, add_prelim_heading, add_heading_2, add_callout, add_table, add_figure
)

def build_front_matter(doc):
    # ==========================================
    # 1. OUTER COVER PAGE (NO PAGE NUMBER)
    # ==========================================
    sec0 = doc.sections[0]
    
    p_inst = doc.add_paragraph()
    p_inst.paragraph_format.space_before = Pt(0)
    p_inst.paragraph_format.space_after = Pt(2)
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_inst.add_run("KONERU LAKSHMAIAH EDUCATION FOUNDATION\n")
    r.font.name = FONT_FAMILY
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = COLOR_PRIMARY
    r_sub = p_inst.add_run("(DEEMED TO BE UNIVERSITY)\n")
    r_sub.font.name = FONT_FAMILY
    r_sub.font.size = Pt(10)
    r_sub.font.bold = True
    r_sub.font.color.rgb = COLOR_BLACK
    r_col = p_inst.add_run("KLEF COLLEGE OF ENGINEERING\nCLUSTER A – SOFTWARE SYSTEMS ENGINEERING")
    r_col.font.name = FONT_FAMILY
    r_col.font.size = Pt(11)
    r_col.font.bold = True
    r_col.font.color.rgb = COLOR_PRIMARY

    # KL Logo
    if os.path.exists('kl_logo.jpg'):
        p_logo = doc.add_paragraph()
        p_logo.paragraph_format.space_before = Pt(8)
        p_logo.paragraph_format.space_after = Pt(8)
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.add_run().add_picture('kl_logo.jpg', width=Inches(3.2))

    # Final Project Report Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(2)
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_rep = p_title.add_run("FINAL PROJECT REPORT\n\n")
    r_rep.font.name = FONT_FAMILY
    r_rep.font.size = Pt(14)
    r_rep.font.bold = True
    r_rep.font.color.rgb = COLOR_PRIMARY
    
    r_main = p_title.add_run("CHUNK-LEVEL LANGUAGE ATTRIBUTION AND CODE-SWITCH TRANSCRIPTION PLATFORM\n")
    r_main.font.name = FONT_FAMILY
    r_main.font.size = Pt(15)
    r_main.font.bold = True
    r_main.font.color.rgb = COLOR_BLACK

    p_deg = doc.add_paragraph()
    p_deg.paragraph_format.space_before = Pt(4)
    p_deg.paragraph_format.space_after = Pt(6)
    p_deg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_deg = p_deg.add_run("A Final Project Report submitted in partial fulfilment of the requirements for the award of the degree of\n")
    r_deg.font.name = FONT_FAMILY
    r_deg.font.size = Pt(10.5)
    r_deg.font.italic = True
    r_deg2 = p_deg.add_run("BACHELOR OF TECHNOLOGY IN COMPUTER SCIENCE AND ENGINEERING\n(AI DRIVEN LANGUAGE TECHNOLOGIES)")
    r_deg2.font.name = FONT_FAMILY
    r_deg2.font.size = Pt(11)
    r_deg2.font.bold = True
    r_deg2.font.color.rgb = COLOR_PRIMARY

    # Submitted by
    p_team = doc.add_paragraph()
    p_team.paragraph_format.space_before = Pt(6)
    p_team.paragraph_format.space_after = Pt(4)
    p_team.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_team.add_run("Submitted by\n")
    r_sub.font.name = FONT_FAMILY
    r_sub.font.size = Pt(10.5)
    r_sub.font.italic = True
    r_members = p_team.add_run(
        "Patla Divya Dharani Reddy (2300030966)    |    G. Sunidhi (2300033452)\n"
        "B. Charan (2300031487)    |    K. Bharath Kumar (2300030365)\n\n"
    )
    r_members.font.name = FONT_FAMILY
    r_members.font.size = Pt(10.5)
    r_members.font.bold = True
    
    r_sup = p_team.add_run("Under the supervision of\n")
    r_sup.font.name = FONT_FAMILY
    r_sup.font.size = Pt(10.5)
    r_sup.font.italic = True
    r_guide = p_team.add_run("M. Kavitha, [GUIDE DESIGNATION – CONFIRM]")
    r_guide.font.name = FONT_FAMILY
    r_guide.font.size = Pt(11)
    r_guide.font.bold = True
    r_guide.font.color.rgb = COLOR_PRIMARY

    # Project Identity Box
    id_headers = ["Project Identity Field", "Approved Institutional Entry"]
    id_data = [
        ["Portal Project Use-Case ID", "[PORTAL USE-CASE ID – VERIFY] (e.g., LANG-25 / KLCAP-2026-XXXXX)"],
        ["Dominant Specialization", "AI Driven Language Technologies [VERIFY PORTAL WORDING]"],
        ["Approved Project Cluster", "Cluster A – Software Systems Engineering"],
        ["Team / Group Number", "[TEAM NUMBER – CONFIRM] (Conflict: 4 vs 17)"],
        ["Batch & Academic Year", "2027 Batch | Academic Year 2026–27"]
    ]
    add_table(doc, id_headers, id_data, col_widths=[55, 92])

    p_dept = doc.add_paragraph()
    p_dept.paragraph_format.space_before = Pt(4)
    p_dept.paragraph_format.space_after = Pt(0)
    p_dept.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_dept = p_dept.add_run(
        "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING (CSE)\n"
        "KLEF COLLEGE OF ENGINEERING\n"
        "Green Fields, Vaddeswaram – 522 502, Guntur District, Andhra Pradesh, India\n"
        "November 2026 | Academic Year 2026–27"
    )
    r_dept.font.name = FONT_FAMILY
    r_dept.font.size = Pt(10)
    r_dept.font.bold = True
    r_dept.font.color.rgb = COLOR_SECONDARY

    # ==========================================
    # 2. INNER TITLE PAGE (WHITE A4, NO PAGE NUM)
    # ==========================================
    doc.add_page_break()
    
    p_inst2 = doc.add_paragraph()
    p_inst2.paragraph_format.space_before = Pt(0)
    p_inst2.paragraph_format.space_after = Pt(2)
    p_inst2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_inst2.add_run("KONERU LAKSHMAIAH EDUCATION FOUNDATION\n(DEEMED TO BE UNIVERSITY)\nKLEF COLLEGE OF ENGINEERING\nCLUSTER A – SOFTWARE SYSTEMS ENGINEERING\n\n")
    r.font.name = FONT_FAMILY
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = COLOR_PRIMARY

    p_t2 = doc.add_paragraph()
    p_t2.paragraph_format.space_before = Pt(8)
    p_t2.paragraph_format.space_after = Pt(6)
    p_t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_rep2 = p_t2.add_run("FINAL PROJECT REPORT\n\n")
    r_rep2.font.name = FONT_FAMILY
    r_rep2.font.size = Pt(13)
    r_rep2.font.bold = True
    r_rep2.font.color.rgb = COLOR_PRIMARY
    
    r_main2 = p_t2.add_run("CHUNK-LEVEL LANGUAGE ATTRIBUTION AND CODE-SWITCH TRANSCRIPTION PLATFORM\n")
    r_main2.font.name = FONT_FAMILY
    r_main2.font.size = Pt(15)
    r_main2.font.bold = True
    r_main2.font.color.rgb = COLOR_BLACK

    p_d2 = doc.add_paragraph()
    p_d2.paragraph_format.space_before = Pt(6)
    p_d2.paragraph_format.space_after = Pt(8)
    p_d2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_deg_b = p_d2.add_run("A Final Project Report submitted in partial fulfilment of the requirements for the award of the degree of\n")
    r_deg_b.font.name = FONT_FAMILY
    r_deg_b.font.size = Pt(10.5)
    r_deg_b.font.italic = True
    r_deg_b2 = p_d2.add_run("BACHELOR OF TECHNOLOGY IN COMPUTER SCIENCE AND ENGINEERING\n(AI DRIVEN LANGUAGE TECHNOLOGIES)")
    r_deg_b2.font.name = FONT_FAMILY
    r_deg_b2.font.size = Pt(11)
    r_deg_b2.font.bold = True
    r_deg_b2.font.color.rgb = COLOR_PRIMARY

    p_tm2 = doc.add_paragraph()
    p_tm2.paragraph_format.space_before = Pt(8)
    p_tm2.paragraph_format.space_after = Pt(8)
    p_tm2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_by = p_tm2.add_run("by\n")
    r_by.font.name = FONT_FAMILY
    r_by.font.size = Pt(10.5)
    r_by.font.italic = True
    r_mem2 = p_tm2.add_run(
        "Patla Divya Dharani Reddy (2300030966)    |    G. Sunidhi (2300033452)\n"
        "B. Charan (2300031487)    |    K. Bharath Kumar (2300030365)\n\n"
    )
    r_mem2.font.name = FONT_FAMILY
    r_mem2.font.size = Pt(10.5)
    r_mem2.font.bold = True
    
    r_sup2 = p_tm2.add_run("under the supervision of\n")
    r_sup2.font.name = FONT_FAMILY
    r_sup2.font.size = Pt(10.5)
    r_sup2.font.italic = True
    r_gd2 = p_tm2.add_run("M. Kavitha, [GUIDE DESIGNATION – CONFIRM]")
    r_gd2.font.name = FONT_FAMILY
    r_gd2.font.size = Pt(11)
    r_gd2.font.bold = True
    r_gd2.font.color.rgb = COLOR_PRIMARY

    add_table(doc, id_headers, id_data, col_widths=[55, 92])

    p_dp2 = doc.add_paragraph()
    p_dp2.paragraph_format.space_before = Pt(8)
    p_dp2.paragraph_format.space_after = Pt(0)
    p_dp2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_dp2 = p_dp2.add_run(
        "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING (CSE)\n"
        "KLEF COLLEGE OF ENGINEERING\n"
        "Green Fields, Vaddeswaram – 522 502, Guntur District, Andhra Pradesh, India\n"
        "November 2026 | Academic Year 2026–27"
    )
    r_dp2.font.name = FONT_FAMILY
    r_dp2.font.size = Pt(10)
    r_dp2.font.bold = True
    r_dp2.font.color.rgb = COLOR_SECONDARY

    # ==========================================
    # 3. PRELIMINARY PAGES SECTION BREAK (ROMAN iii)
    # ==========================================
    sec_prelim = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    from report_generator.helpers import setup_page_geometry, add_page_number_fields, set_section_page_numbering
    setup_page_geometry(sec_prelim)
    sec_prelim.header.is_linked_to_previous = False
    sec_prelim.footer.is_linked_to_previous = False
    set_section_page_numbering(sec_prelim, fmt="lowerRoman", start=3)
    add_page_number_fields(sec_prelim.footer.paragraphs[0])

    # ------------------------------------------
    # TEMPLATE B: STUDENT DECLARATION
    # ------------------------------------------
    add_prelim_heading(doc, "Student Declaration and Originality Statement", page_break=False)
    
    decl_text = (
        "We hereby declare that the capstone project report entitled \"Chunk-Level Language Attribution and Code-Switch "
        "Transcription Platform\" is an authentic record of our own bona fide research and engineering work carried out in "
        "partial fulfilment of the requirements for the award of the degree of Bachelor of Technology in Computer Science and "
        "Engineering (AI Driven Language Technologies) at Koneru Lakshmaiah Education Foundation (Deemed to be University) "
        "during the academic year 2026–27 under the supervision of Ms. M. Kavitha, [GUIDE DESIGNATION – CONFIRM].\n\n"
        "All engineering implementations, source repositories, experimental outputs, and evaluation metrics cited in this report "
        "are traceable to our Cluster A research diary, project artifacts, and master evidence registers. All primary literature, "
        "benchmark datasets (MUCS 2021 Hindi-English test set), foundational ASR architectures (OpenAI Whisper, Qwen-ASR), and "
        "third-party libraries have been duly cited in accordance with IEEE formatting standards. We affirm that all AI-assisted "
        "tools utilized during exploratory research, model prototyping, or document synthesis have been fully disclosed in "
        "Appendix H in accordance with university academic integrity directives. This report has not been submitted previously "
        "to any other university, institute, or examining body for the award of any degree, diploma, or academic credential."
    )
    add_p(doc, decl_text, align="justify")
    
    dec_headers = ["Student Name", "University ID", "Signature Block", "Date of Signoff"]
    dec_data = [
        ["Patla Divya Dharani Reddy", "2300030966", "[SIGNATURE REQUIRED]", "[DATE]"],
        ["G. Sunidhi", "2300033452", "[SIGNATURE REQUIRED]", "[DATE]"],
        ["B. Charan", "2300031487", "[SIGNATURE REQUIRED]", "[DATE]"],
        ["K. Bharath Kumar", "2300030365", "[SIGNATURE REQUIRED]", "[DATE]"]
    ]
    add_table(doc, dec_headers, dec_data, col_widths=[48, 30, 42, 27], caption="Table P.1: Student Authorship and Formal Declaration Register")

    # ------------------------------------------
    # TEMPLATE C: PROJECT COMPLETION CERTIFICATE
    # ------------------------------------------
    add_prelim_heading(doc, "Project Completion Certificate")
    
    cert_text = (
        "This is to certify that the Capstone Final Project Report entitled \"Chunk-Level Language Attribution and "
        "Code-Switch Transcription Platform\" submitted by Patla Divya Dharani Reddy (2300030966), G. Sunidhi (2300033452), "
        "B. Charan (2300031487), and K. Bharath Kumar (2300030365) in partial fulfilment of the requirements for the award "
        "of the degree of Bachelor of Technology in Computer Science and Engineering (AI Driven Language Technologies) is a "
        "bona fide record of technical work carried out under my guidance and supervision in Cluster A – Software Systems "
        "Engineering during the academic year 2026–27.\n\n"
        "The software architecture, empirical baseline evaluations, decoupled language attribution pipelines, and verification "
        "test suites presented in this report conform to the approved Project Mandate, the Cluster A Capstone Research Diary, "
        "and the O1–O5 objective-to-evidence traceability requirements prescribed by the department."
    )
    add_p(doc, cert_text, align="justify")
    
    cert_headers = ["Official Role", "Designation & Faculty Name", "Signature Block", "Approval Date"]
    cert_data = [
        ["Project Guide", "M. Kavitha, [GUIDE DESIGNATION – CONFIRM]", "[SIGNATURE REQUIRED]", "[DATE]"],
        ["Co-Guide / Industry Mentor", "[CO-GUIDE NAME, IF APPLICABLE]", "[SIGNATURE REQUIRED]", "[DATE]"],
        ["Head of Department (CSE)", "Dr. [HOD NAME – CONFIRM], Professor & Head", "[SIGNATURE REQUIRED]", "[DATE]"],
        ["External Examiner", "[EXTERNAL EXAMINER NAME]", "[SIGNATURE REQUIRED]", "[DATE]"]
    ]
    add_table(doc, cert_headers, cert_data, col_widths=[38, 52, 35, 22], caption="Table P.2: Institutional Approval and Examination Certificate")

    # ------------------------------------------
    # APPROVAL / EVALUATION SHEET
    # ------------------------------------------
    add_prelim_heading(doc, "Approval and Viva Voce Evaluation Sheet")
    
    add_p(doc, (
        "This Capstone Final Project Report has been thoroughly examined and evaluated by the Departmental Project Evaluation "
        "Committee and the External Board of Examiners at KLEF College of Engineering, Vaddeswaram, in the Viva Voce examination "
        "conducted for Academic Year 2026–27."
    ))
    
    eval_headers = ["Evaluation Role", "Faculty / Examiner Name", "Department / Affiliation", "Marks / Decision", "Signature"]
    eval_data = [
        ["Internal Examiner 1", "[FACULTY NAME]", "CSE, KLEF", "[MARSHAL / GRADE]", "[SIGNATURE]"],
        ["Internal Examiner 2", "[FACULTY NAME]", "CSE, KLEF", "[MARSHAL / GRADE]", "[SIGNATURE]"],
        ["Project Guide", "M. Kavitha", "CSE, KLEF", "[MARSHAL / GRADE]", "[SIGNATURE]"],
        ["External Examiner", "[EXTERNAL EXAMINER]", "[EXTERNAL UNIVERSITY]", "[RECOMMENDED]", "[SIGNATURE]"]
    ]
    add_table(doc, eval_headers, eval_data, col_widths=[32, 38, 30, 24, 23], caption="Table P.3: Capstone Viva Voce Committee Evaluation Record")

    # ------------------------------------------
    # ACKNOWLEDGEMENTS
    # ------------------------------------------
    add_prelim_heading(doc, "Acknowledgements")
    
    ack_text = (
        "We express our profound gratitude to our project supervisor, Ms. M. Kavitha, [GUIDE DESIGNATION – CONFIRM], "
        "Department of Computer Science and Engineering, for her invaluable guidance, rigorous technical critique, and consistent "
        "encouragement throughout both semesters of this capstone endeavor. Her insistence on evidence-backed claims, modular "
        "software engineering design, and rigorous evaluation methodologies has significantly elevated the quality of this work.\n\n"
        "We extend our sincere thanks to Dr. [HOD NAME – CONFIRM], Head of the Department of Computer Science and Engineering, "
        "and the faculty members of the AI Driven Language Technologies specialization for providing computational resources, "
        "academic infrastructure, and a conducive research environment. We also acknowledge the leadership of Koneru "
        "Lakshmaiah Education Foundation for fostering engineering excellence across all capstone clusters.\n\n"
        "We gratefully acknowledge the organizers of the Interspeech 2021 Multilingual and Code-Switching (MUCS) ASR Challenge "
        "for Low Resource Indian Languages for curating and releasing the benchmark dataset utilized in our evaluations. "
        "Furthermore, we thank the open-source software and machine learning communities responsible for maintaining PyTorch, "
        "OpenAI Whisper, Hugging Face Transformers, FastAPI, and React, upon which our experimental platform is built."
    )
    add_p(doc, ack_text, align="justify")

    # ------------------------------------------
    # TEMPLATE D: STRUCTURED ABSTRACT
    # ------------------------------------------
    add_prelim_heading(doc, "Structured Abstract")
    
    abstract_entries = [
        ("Problem and Stakeholder Need: ", 
         "Transcribing Hindi-English (Hinglish) code-switched speech is fraught with failure modes where commercial and "
         "multilingual Automatic Speech Recognition (ASR) systems translate spoken vernacular into English, erase language-specific "
         "syntax, omit short tokens, or fail across acoustic boundaries. Researchers, annotators, and speech engineers face high "
         "manual overhead because existing benchmark corpora (such as MUCS 2021) provide only utterance-level transcripts devoid of "
         "word-level timestamps, language attribution labels, or code-switch transition boundaries."),
         
        ("Mandate and Integrated Delivery: ", 
         "Under the official mandate of KLEF Cluster A (Software Systems Engineering), the project engineered a reproducible, "
         "traceable platform that converts code-switched Hindi-English audio into timestamped, language-attributed word sequences with "
         "explicit code-switch transition boundaries. During Semester VII (Capstone Project 1), the team completed the foundational "
         "engineering activities corresponding to O1 and O2, establishing the local MUCS dataset audit, stable token identification, "
         "and reproducible ASR baseline systems. Building upon this completed Semester VII foundation, Semester VIII development "
         "realized word-level timestamp alignment, multi-tier lexical language attribution, temporal sequence smoothing, Platt-style "
         "confidence calibration, an asynchronous FastAPI backend service, and a React 19 interactive verification client, alongside "
         "held-out evaluation partitioning and audio-first annotation infrastructure."),
         
        ("Software Systems Engineering Method and Design: ", 
         "A decoupled architecture was selected (ADR-03) to strictly separate speech transcription from lexical attribution, enabling "
         "independent modular evaluation. The audio pipeline normalizes audio to 16 kHz mono float32. Speech recognition outputs are "
         "aligned via dynamic time warping and phoneme projection. A multi-tier attribution engine analyzes Devanagari/Latin scripts, "
         "normalizes Romanized tokens against an empirical lexicon, applies temporal window smoothing to suppress isolated label jitter, "
         "and computes calibrated probabilities using Platt logistic scaling. An independent annotation architecture enforces zero-leakage "
         "separation between model predictions and human ground truth."),
         
        ("Most Important Quantitative Result: ", 
         "On the complete 30-recording MUCS Hindi-English benchmark manifest (3,136 utterances; 18,682.62 s), the full-manifest fixed-chunk "
         "Qwen baseline achieved a Word Error Rate (WER) of 0.3439 and a Character Error Rate (CER) of 0.3248 with a runtime of 26,676.66 s "
         "(RTF 1.43). In a detailed 169.63 s excerpt evaluation, re-calculating Levenshtein alignment after excluding 16 physical audio-boundary "
         "tokens reduced WER from 23.80% to 20.39% and CER from 19.65% to 16.83%. Word alignment coverage achieved 99.79% (10,679 aligned words "
         "out of 10,702). Platt calibration reduced the Expected Calibration Error (ECE) from 0.2111 to 0.0159 on a 99-token pilot set."),
         
        ("Original Contribution and Achieved Technical Outcome: ", 
         "The primary contribution is an integrated, auditable software systems platform and evaluation methodology that links transcription, "
         "temporal alignment, script-independent lexical attribution, and boundary detection while exposing uncertainty. The technical outcome "
         "demonstrates end-to-end integration across all pipeline stages, verified via negative testing suites (NT-1 through NT-5) and 13 regression "
         "tests for state persistence."),
         
        ("Outcome, Demonstrated Impact and Limitations: ", 
         "The platform is currently validated as a functional local research prototype. While technical outcomes are established, real-world "
         "impact (reducing human annotation time for educational spoken tutorials) remains an unproven potential until a multi-subject user study "
         "is conducted. Limitations include evaluation on pilot benchmark subsets rather than multi-speaker full-corpus gold, heuristic fallback "
         "calibration when domain data is absent, and word-seam omissions caused by fixed chunking without acoustic overlap."),
         
        ("Keywords: ", "code-switching; Hindi-English speech; automatic speech recognition; language attribution; word alignment; software systems engineering.")
    ]
    for prompt, body in abstract_entries:
        add_p(doc, body, bold_prefix=prompt, align="justify", space_after=6)

    # ------------------------------------------
    # PROJECT AT A GLANCE
    # ------------------------------------------
    add_prelim_heading(doc, "Project at a Glance")
    
    add_p(doc, (
        "The visual diagram below and its associated empirical evidence register provide an executive architectural summary "
        "of the Chunk-Level Language Attribution and Code-Switch Transcription Platform. It illustrates the progression from "
        "stakeholder problem definition and MUCS corpus ingestion, through the dual ASR and multi-tier attribution pipelines, to "
        "the FastAPI/React delivery tier and measured baseline results."
    ))
    
    if os.path.exists('output_report/figures/fig_glance.png'):
        add_figure(doc, 'output_report/figures/fig_glance.png', "Figure P.1: Project at a Glance — High-Level Architecture, Operational Pipeline, and Empirical Evidence", width_in=5.8)
        
    glance_headers = ["Lifecycle Stage / Component", "Semester & Implemented Mechanism", "Empirical Finding / Metric", "Evidence Status & Demarcation"]
    glance_data = [
        ["Corpus Audit (O1)", "Semester VII Completed: Local empirical audit of MUCS 2021 test set; 3,136 utterances", "30 WAVs, 3,136 utterances, 18,682.62 s audio; 0 Kaldi schema errors", "Semester VII Completed Work (docs/O1_dataset_audit.md)"],
        ["ASR Baseline (O2)", "Semester VII Completed: Full-manifest fixed-chunk Qwen-ASR & Whisper diagnostics", "WER: 0.3439, CER: 0.3248, Time: 26,676.66 s; RTF 1.43 on GPU", "Semester VII Completed Work (outputs/o2_baselines/comparison.json)"],
        ["Word Alignment (O2/O3)", "Semester VIII: Phoneme projection & DTW boundary clamping (8 recordings)", "10,679 aligned / 10,702 words (99.79% temporal coverage)", "Semester VIII Tested Work (Coverage metric: 99.79% on 8 WAVs)"],
        ["Language Attribution (O3)", "Semester VIII: Multi-tier script & lexical normalizer against seed dictionary", "Stage 3.2 Accuracy: 96.97%, Macro-F1: 0.9664 (+4.04% vs script)", "Semester VIII Implemented & Pilot Validated"],
        ["Confidence Calibration (O3)", "Semester VIII: Platt logistic regression calibration & review triage flagging", "ECE reduced from 0.2111 to 0.0159 on 99-token pilot set", "Semester VIII Tested Work (Trained on pilot set)"],
        ["Integrated Delivery (O4)", "Semester VIII: FastAPI async worker + React 19 / Vite 8 badge UI & JSON export", "0.142 s cached pipeline execution latency; search response < 50ms", "Semester VIII Implemented & Delivered (Local Prototype)"],
        ["Evaluation Protocol (O5)", "Semester VIII: Held-out evaluation partitioning script and audio-first annotation interface", "Partition generated; zero prediction leakage; 13 persistence regression tests pass", "Semester VIII Completed & Evidenced (src/create_partition.py)"]
    ]
    add_table(doc, glance_headers, glance_data, col_widths=[30, 42, 42, 33], caption="Table P.4: Project at a Glance — Quantitative Evidence and Status Summary")

    # ------------------------------------------
    # TEAM CONTRIBUTIONS & RESPONSIBLE USE OF AI
    # ------------------------------------------
    add_prelim_heading(doc, "Team Contributions and Responsible Use of AI-Assisted Tools")
    
    add_p(doc, (
        "In accordance with Cluster A project governance, project execution responsibilities were partitioned across the four "
        "team members based on functional subsystems. The provisional responsibilities recorded in the research diary and technical "
        "handoffs are presented below. Each member is individually accountable for their owned subsystem code and verification evidence."
    ))
    
    team_headers = ["Team Member", "University ID", "Owned Objectives & Semester Role", "Substantive Technical Contribution", "Verifiable Artifact Reference"]
    team_data = [
        ["Patla Divya Dharani Reddy", "2300030966", "O1 (Semester VII Lead), O2", "Audio ingestion pipeline, 16 kHz normalizer, MUCS dataset audit, slicing routines, and audio format conversion.", "src/audio_loader.py, docs/O1_dataset_audit.md"],
        ["G. Sunidhi", "2300033452", "O3 (Semester VIII Lead), O5", "Multi-tier language attribution, Devanagari/Latin script analyzer, lexical seed lexicon, and annotation guidelines.", "src/language_attribution_v2.py, outputs/stage3_evaluation/"],
        ["B. Charan", "2300031487", "O2 (Semester VII Lead), O4 (Semester VIII Lead)", "FastAPI backend, asynchronous job queue, PyTree compatibility patch, Whisper/Qwen wrappers, and unified pipeline.", "src/api.py, src/pipeline.py, src/transcriber.py"],
        ["K. Bharath Kumar", "2300030365", "O4 (Semester VIII Frontend Lead), O5", "React 19 / Vite 8 frontend, transcript badge rendering, audio playback timeline scrubber, search filter, and UI testing.", "frontend/src/App.jsx, test_api_save.py, FINAL_REPORT.md"]
    ]
    add_table(doc, team_headers, team_data, col_widths=[32, 22, 18, 48, 27], caption="Table P.5: Provisional Team Member Responsibility Matrix")
    
    add_heading_2(doc, "P.1", "Responsible Use of AI-Assisted Tools Disclosure (Template O)")
    add_p(doc, (
        "All artificial intelligence and machine learning models utilized within the engineering artifact or applied during "
        "code construction and technical report writing are disclosed below in strict compliance with university academic integrity rules. "
        "No confidential student data, institutional credentials, or proprietary assets were transmitted to external AI APIs."
    ))
    
    ai_headers = ["Tool / Model Asset", "Category & Version", "Technical Purpose in Project", "Affected Subsystem / Section", "Human Verification Procedure"]
    ai_data = [
        ["OpenAI Whisper Base", "Pretrained ASR (20250625)", "Baseline speech-to-text transcription and temporal timestamp generation", "src/transcriber.py, Chapter 5, Chapter 7", "WER/CER evaluated against reference text; deletion audit"],
        ["Qwen Hinglish 0.6B", "Fine-tuned ASR (OpenSLR104-v2)", "High-accuracy Hinglish speech recognition baseline on code-switched audio", "src/qwen_live_transcriber.py, Chapter 7", "Benchmarked over 30 WAV manifest; failure logs analyzed"],
        ["Vakgyata Audio LID", "Acoustic LID Architecture", "Design reference for acoustic language identification (benchmark pending)", "Chapter 2, Chapter 4 (ADR-06)", "Design evaluation only; unverified benchmark demarcated"],
        ["AI Coding Assistant", "LLM-assisted development", "Refactoring regression test fixtures, boilerplate API endpoints, formatting scripts", "tests/, build_traceability_excel.py", "100% human code review, linting, and automated unit test validation"],
        ["Doc Engineering LLM", "LLM-assisted documentation", "Synthesizing comprehensive academic prose from empirical logs and markdown reports", "Report Draft (Chapters 1–10)", "Manual line-by-line verification against raw JSON outputs and code"]
    ]
    add_table(doc, ai_headers, ai_data, col_widths=[28, 26, 32, 30, 31], caption="Table P.6: Disclosure of AI and Digital Tool Utilization (Template O)")

    # ------------------------------------------
    # TABLE OF CONTENTS
    # ------------------------------------------
    add_prelim_heading(doc, "Table of Contents")
    
    toc_headers = ["Section Identifier", "Chapter / Section Title", "Page Range"]
    toc_data = [
        ["Preliminary Pages", "Front Matter, Declarations, Abstract, Glance, Team, and Glossaries", "iii – xix"],
        ["Chapter 1", "Project Context, Problem Definition and Objectives", "1 – 9"],
        ["Chapter 2", "Literature Review, Existing Solutions and Identified Gap", "10 – 16"],
        ["Chapter 3", "Requirements Specification and Acceptance Criteria", "17 – 23"],
        ["Chapter 4", "System Architecture, Data Design and Engineering Decisions", "24 – 32"],
        ["Chapter 5", "System Implementation, Integration and Deployment", "33 – 38"],
        ["Chapter 6", "Verification, Validation, Security and Operational Reliability", "39 – 42"],
        ["Chapter 7", "Results, Performance Evaluation and Discussion", "43 – 48"],
        ["Chapter 8", "Outcomes, Impact, Sustainability and Feasibility", "49 – 51"],
        ["Chapter 9", "Project Execution, Review-Gate Closure and Team Contributions", "52 – 55"],
        ["Chapter 10", "Conclusions, Contributions, Limitations and Future Work", "56 – 58"],
        ["References", "IEEE Bibliographic References (Refs [1] to [22])", "59 – 60"],
        ["Appendix A", "Objective-to-Evidence Traceability Matrix (Template H)", "61 – 63"],
        ["Appendix B", "Software Requirements and Release Acceptance Matrix (Template J)", "64 – 65"],
        ["Appendix C", "Standards, Safety, and Compliance Register", "66"],
        ["Appendix D", "Master Evidence Register and Reproducibility Manifest (Template N)", "67 – 68"],
        ["Appendix E", "Software, Model, and API Asset Register (Templates K & L)", "69"],
        ["Appendix F", "Review-Gate Closure Summaries and Change Decisions (Templates I & G)", "70 – 71"],
        ["Appendix G", "Individual Contribution Statement and Guide Verification (Template M)", "72"],
        ["Appendix H", "AI and Digital Tool Disclosures and Integrity Declarations (Template O)", "73"],
        ["Appendix I", "Dissemination, IP Declarations, and User Operations Guide", "74"]
    ]
    add_table(doc, toc_headers, toc_data, col_widths=[35, 90, 22], caption="Table P.7: Formal Table of Contents and Document Navigation Index")

    # ------------------------------------------
    # LIST OF FIGURES
    # ------------------------------------------
    add_prelim_heading(doc, "List of Figures")
    
    fig_headers = ["Figure Number", "Figure Caption / Technical Title", "Report Chapter"]
    fig_data = [
        ["Figure P.1", "Project at a Glance — High-Level Architecture, Operational Pipeline, and Empirical Evidence", "Front Matter"],
        ["Figure 4.1", "System Context Diagram (C4 Level 1) for the Code-Switch Platform", "Chapter 4"],
        ["Figure 4.2", "End-to-End Multilingual Processing Pipeline Architecture (Stages 1–7)", "Chapter 4"],
        ["Figure 4.3", "Container and Component Service Architecture (Client, Service, Storage)", "Chapter 4"],
        ["Figure 4.4", "Asynchronous Job Lifecycle and Processing Sequence Diagram", "Chapter 4"],
        ["Figure 4.5", "Data Flow Diagram (DFD Level 1) for Audio Ingestion and Annotation Streams", "Chapter 4"],
        ["Figure 4.6", "Relational and Document Schema for Manifests, Word Tokens, and Boundaries", "Chapter 4"],
        ["Figure 4.7", "Physical and Logical Deployment Topology with Trust Boundaries", "Chapter 4"]
    ]
    add_table(doc, fig_headers, fig_data, col_widths=[28, 92, 27], caption="Table P.8: Formal List of Figures and Engineering Diagrams")

    # ------------------------------------------
    # LIST OF TABLES
    # ------------------------------------------
    add_prelim_heading(doc, "List of Tables")
    
    tbl_headers = ["Table Number", "Table Caption / Subject Matter", "Report Section"]
    tbl_data = [
        ["Table P.1", "Student Authorship and Formal Declaration Register", "Front Matter"],
        ["Table P.2", "Institutional Approval and Examination Certificate", "Front Matter"],
        ["Table P.3", "Capstone Viva Voce Committee Evaluation Record", "Front Matter"],
        ["Table P.4", "Project at a Glance — Quantitative Evidence and Status Summary", "Front Matter"],
        ["Table P.5", "Provisional Team Member Responsibility Matrix", "Front Matter"],
        ["Table P.6", "Disclosure of AI and Digital Tool Utilization (Template O)", "Front Matter"],
        ["Table P.7", "Formal Table of Contents and Document Navigation Index", "Front Matter"],
        ["Table P.8", "Formal List of Figures and Engineering Diagrams", "Front Matter"],
        ["Table P.9", "Formal List of Tables", "Front Matter"],
        ["Table 1.1", "Project Administrative Identity and Conflict Resolution Register", "Section 1.1"],
        ["Table 1.2", "O1–O5 Project Objectives, Success Criteria, Owners, and Semesters", "Section 1.6"],
        ["Table 2.1", "Comparative Evaluation of Multilingual ASR, LID, and Alignment Approaches", "Section 2.5"],
        ["Table 3.1", "Functional Requirements Specification (REQ-F01 to REQ-F08)", "Section 3.2"],
        ["Table 3.2", "Requirements Acceptance Criteria, Measurement Metrics, and Verification Tests", "Section 3.9"],
        ["Table 4.1", "Architecture Decision Register (ADR-01 to ADR-06) Summary", "Section 4.9"],
        ["Table 5.1", "Repository Module Mapping and O1–O5 Subsystem Traceability", "Section 5.1"],
        ["Table 6.1", "Representative Test Scenarios and Boundary Conditions", "Section 6.4"],
        ["Table 6.2", "Empirical Negative Test (NT-1 to NT-5) Execution Summary", "Section 6.5"],
        ["Table 7.1", "MUCS 2021 Hindi-English Test Partition Dataset Audit Summary", "Section 7.2"],
        ["Table 7.2", "Controlled ASR Baseline Performance Matrix (WER, CER, RTF, Word Count)", "Section 7.3"],
        ["Table 7.3", "Classification and Root-Cause Attribution of the 67 ASR Deletions", "Section 7.4"],
        ["Table 7.4", "Multi-Tier Language Attribution Performance on Human Gold Pilot", "Section 7.6"],
        ["Table 8.1", "Planned versus Achieved Technical Outcomes Matrix (O1 to O5)", "Section 8.1"],
        ["Table 9.1", "Capstone Milestone Synthesis Across Semesters VII and VIII", "Section 9.1"],
        ["Table 9.2", "Review-Gate Closure Summary (G0, R1, PDR, CDR, Final Defence)", "Section 9.2"],
        ["Table 10.1", "Mandate-Level and Objective-Wise Final Closure Status", "Section 10.2"]
    ]
    add_table(doc, tbl_headers, tbl_data, col_widths=[28, 92, 27], caption="Table P.9: Formal List of Tables")

    # ------------------------------------------
    # LIST OF ABBREVIATIONS
    # ------------------------------------------
    add_prelim_heading(doc, "List of Abbreviations")
    
    abbr_headers = ["Abbreviation", "Expanded Technical Term", "Engineering Context"]
    abbr_data = [
        ["ADR", "Architecture Decision Record", "Software systems engineering rationale and trade-off tracking"],
        ["API", "Application Programming Interface", "RESTful communication endpoints between React and FastAPI"],
        ["ASR", "Automatic Speech Recognition", "Acoustic-to-text acoustic transcription models (Whisper/Qwen)"],
        ["CER", "Character Error Rate", "Levenshtein distance metric evaluated at character granularity"],
        ["C4", "Context, Containers, Components, Code", "Hierarchical software architecture modeling framework"],
        ["DFD", "Data Flow Diagram", "Structured analysis notation for data movement across processes"],
        ["DTW", "Dynamic Time Warping", "Non-linear alignment algorithm for matching audio and phonemes"],
        ["ECE", "Expected Calibration Error", "Weighted difference between model confidence and empirical accuracy"],
        ["HOD", "Head of Department", "Departmental academic administration and project signoff authority"],
        ["JSON", "JavaScript Object Notation", "Lightweight data-interchange schema format for platform outputs"],
        ["KLEF", "Koneru Lakshmaiah Education Foundation", "Accredited Deemed to be University and host institution"],
        ["LID", "Language Identification", "Classification of spoken or textual units by linguistic origin"],
        ["MUCS", "Multilingual and Code-Switching", "Interspeech 2021 low-resource Indian languages benchmark challenge"],
        ["PCM", "Pulse Code Modulation", "Uncompressed digital audio sample representation (16 kHz mono)"],
        ["PDR", "Preliminary Design Review", "Formal end-of-semester VII review milestone in Capstone Project 1"],
        ["REST", "Representational State Transfer", "Stateless HTTP protocol architecture utilized for API routing"],
        ["RTF", "Real-Time Factor", "Ratio of compute execution duration to input audio duration ($T_{exec}/T_{audio}$)"],
        ["SDG", "Sustainable Development Goal", "United Nations 2030 Agenda for Sustainable Development targets"],
        ["SPA", "Single Page Application", "Client-side browser architecture implemented using React 19 / Vite 8"],
        ["SRS", "Software Requirements Specification", "Formal requirements contract specified under ISO/IEC/IEEE 29148"],
        ["UUID", "Universally Unique Identifier", "128-bit pseudorandom identifier for asynchronous job tracking"],
        ["V&V", "Verification and Validation", "Quality engineering activities under ISO/IEC/IEEE 29119 standards"],
        ["WAV", "Waveform Audio File Format", "Container format for uncompressed linear PCM audio streams"],
        ["WER", "Word Error Rate", "Standard speech recognition evaluation metric ($WER = (S+D+I)/N$)"]
    ]
    add_table(doc, abbr_headers, abbr_data, col_widths=[26, 60, 61], caption="Table P.10: Exhaustive Register of Abbreviations and Technical Acronyms")

    # ------------------------------------------
    # LIST OF SYMBOLS AND NOTATION
    # ------------------------------------------
    add_prelim_heading(doc, "List of Symbols and Mathematical Notations")
    
    symb_headers = ["Symbol", "Mathematical Description", "Dimensionality / Units", "Operational Application"]
    symb_data = [
        ["x[n]", "Discrete-time audio sample sequence", "Amplitude normalized $[-1.0, +1.0]$", "Audio preprocessing ingestion signal"],
        ["f_s", "Audio sampling frequency", "Hertz (Hz), nominal $16,000\\text{ Hz}$", "Audio normalization and resampling standard"],
        ["w_i", "i-th discrete word token in transcript", "String entity", "Tokenized text representation in pipeline"],
        ["t_{start}, t_{end}", "Onset and offset temporal timestamps", "Seconds (s), float precision", "Word alignment and playback boundary intervals"],
        ["\\Delta t_i", "Duration of word token interval ($t_{end} - t_{start}$)", "Seconds (s)", "Timestamp sanity checking (flags zero duration)"],
        ["S, D, I, N", "Substitutions, Deletions, Insertions, References", "Integer counts", "Levenshtein distance calculation for WER/CER"],
        ["WER", "Word Error Rate ($(S + D + I) / N$)", "Dimensionless ratio / Percentage", "Primary automatic speech recognition accuracy metric"],
        ["CER", "Character Error Rate ($(S_c + D_c + I_c) / N_c$)", "Dimensionless ratio / Percentage", "Character-level phonetic transcription accuracy metric"],
        ["RTF", "Real-Time Factor ($T_{compute} / T_{audio}$)", "Dimensionless execution ratio", "Throughput and computational latency evaluation"],
        ["c_{raw}", "Raw heuristic confidence score", "Normalized interval $[0.0, 1.0]$", "Confidence generated by attribution engine"],
        ["\\hat{p}", "Calibrated probability of correctness", "Probability interval $[0.0, 1.0]$", "Platt logistic scaling calibrated confidence"],
        ["A, B", "Platt scaling logistic parameters", "Scalar regression coefficients", "Logistic mapping: $\\hat{p} = 1 / (1 + e^{A \\cdot c + B})$"],
        ["ECE", "Expected Calibration Error", "Dimensionless metric $[0.0, 1.0]$", "Weighted deviation between confidence and accuracy"]
    ]
    add_table(doc, symb_headers, symb_data, col_widths=[24, 56, 32, 35], caption="Table P.11: Mathematical Notation, Variables, and Evaluation Metrics")
