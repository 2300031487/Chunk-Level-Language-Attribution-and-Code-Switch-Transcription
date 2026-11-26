import os
import time
import docx
import win32com.client as win32

from report_generator.helpers import (
    setup_page_geometry, add_page_number_fields, set_section_page_numbering
)
from report_generator.front_matter import build_front_matter
from report_generator.chapters_1_to_3 import build_chapters_1_to_3
from report_generator.chapters_4_to_6 import build_chapters_4_to_6
from report_generator.chapters_7_to_10 import build_chapters_7_to_10
from report_generator.appendices import build_appendices

def main():
    print("=================================================================")
    print("STARTING KLEF CAPSTONE REVISED REPORT GENERATION PIPELINE")
    print("=================================================================")
    start_time = time.time()
    
    os.makedirs('output_report', exist_ok=True)
    
    doc = docx.Document()
    
    # Section 0: Cover and Title Page (no headers/footers)
    sec0 = doc.sections[0]
    setup_page_geometry(sec0, is_cover=True)
    
    print("[1/5] Building Branded Front Matter, Cover, Declarations & Lists...")
    build_front_matter(doc)
    
    print("[2/5] Creating Section Break for Chapters & Starting Arabic Page 1...")
    sec_main = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    setup_page_geometry(sec_main)
    sec_main.header.is_linked_to_previous = False
    sec_main.footer.is_linked_to_previous = False
    set_section_page_numbering(sec_main, fmt="decimal", start=1)
    add_page_number_fields(sec_main.footer.paragraphs[0])
    
    print("[3/5] Authoring Chapters 1 to 6 (Context, Lit Review, SRS, Architecture, Impl, Tests)...")
    build_chapters_1_to_3(doc)
    build_chapters_4_to_6(doc)
    
    print("[4/5] Authoring Chapters 7 to 10, References & Appendices A to K...")
    build_chapters_7_to_10(doc)
    build_appendices(doc)
    
    docx_path = os.path.abspath("output_report/KLEF_Capstone_Final_Report_Revised.docx")
    pdf_path = os.path.abspath("output_report/KLEF_Capstone_Final_Report_Revised.pdf")
    
    print(f"Saving Word Document to {docx_path}...")
    doc.save(docx_path)
    docx_size = os.path.getsize(docx_path) / (1024 * 1024)
    print(f"Word document saved successfully! File size: {docx_size:.2f} MB")
    
    print(f"[5/5] Post-processing via Word COM (continuous numbering & PDF export)...")
    word = win32.gencache.EnsureDispatch('Word.Application')
    word.Visible = False
    try:
        wdoc = word.Documents.Open(docx_path)
        # Ensure Section 4 (Appendix A/B Landscape) and Section 5 (Appendix C-K Portrait) continue Arabic numbering
        wdoc.Sections(4).Headers(1).PageNumbers.RestartNumberingAtSection = False
        wdoc.Sections(5).Headers(1).PageNumbers.RestartNumberingAtSection = False
        wdoc.Fields.Update()
        wdoc.Save()
        wdoc.ExportAsFixedFormat(pdf_path, 17) # 17 = wdExportFormatPDF
        wdoc.Close(False)
        pdf_size = os.path.getsize(pdf_path) / (1024 * 1024)
        print(f"PDF generated successfully via native Word engine! File size: {pdf_size:.2f} MB")
    except Exception as e:
        print(f"Error during Word COM processing: {e}")
    finally:
        word.Quit()
        
    elapsed = time.time() - start_time
    print(f"REVISED REPORT GENERATION COMPLETED IN {elapsed:.2f} SECONDS!")

if __name__ == "__main__":
    main()
