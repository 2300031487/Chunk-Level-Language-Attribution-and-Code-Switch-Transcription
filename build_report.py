import os
import time
import docx
import docx2pdf
from docx.shared import Inches, Pt, RGBColor, Mm
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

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
    print("STARTING KLEF CAPSTONE FINAL REPORT GENERATION PIPELINE")
    print("=================================================================")
    start_time = time.time()
    
    os.makedirs('output_report', exist_ok=True)
    
    doc = docx.Document()
    
    # Section 0: Cover and Title Page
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
    
    print("[4/5] Authoring Chapters 7 to 10, References & Appendices A to J...")
    build_chapters_7_to_10(doc)
    build_appendices(doc)
    
    docx_path = "output_report/KLEF_Capstone_Final_Report_Draft.docx"
    print(f"Saving Word Document to {docx_path}...")
    doc.save(docx_path)
    docx_size = os.path.getsize(docx_path) / (1024 * 1024)
    print(f"Word document saved successfully! File size: {docx_size:.2f} MB")
    
    pdf_path = "output_report/KLEF_Capstone_Final_Report_Draft.pdf"
    print(f"[5/5] Converting DOCX to PDF via native Word COM engine ({pdf_path})...")
    try:
        docx2pdf.convert(docx_path, pdf_path)
        pdf_size = os.path.getsize(pdf_path) / (1024 * 1024)
        print(f"PDF generated successfully! File size: {pdf_size:.2f} MB")
    except Exception as e:
        print(f"Error during PDF conversion: {e}")
        
    elapsed = time.time() - start_time
    print(f"REPORT GENERATION COMPLETED IN {elapsed:.2f} SECONDS!")

if __name__ == "__main__":
    main()
