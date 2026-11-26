import docx
from docx.shared import Inches, Pt, RGBColor, Mm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

FONT_FAMILY = "Times New Roman"
COLOR_PRIMARY = RGBColor(31, 73, 125)     # #1F497D Deep Navy
COLOR_SECONDARY = RGBColor(89, 89, 89)   # Dark Gray
COLOR_BLACK = RGBColor(0, 0, 0)
COLOR_WHITE = RGBColor(255, 255, 255)
COLOR_MUTED = RGBColor(115, 115, 115)

def setup_page_geometry(section, is_cover=False):
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.left_margin = Mm(38)   # 38 mm for binding
    section.right_margin = Mm(25)  # 25 mm margin
    section.top_margin = Mm(25)    # 25 mm margin
    section.bottom_margin = Mm(25) # 25 mm margin
    if is_cover:
        section.different_first_page_header_footer = True

def add_page_number_fields(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fldSimple = parse_xml(r'''
        <w:fldSimple %s w:instr="PAGE">
            <w:r>
                <w:rPr>
                    <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/>
                    <w:color w:val="595959"/>
                    <w:sz w:val="20"/>
                </w:rPr>
                <w:t>1</w:t>
            </w:r>
        </w:fldSimple>
    ''' % nsdecls('w'))
    paragraph._p.append(fldSimple)

def set_section_page_numbering(section, fmt="decimal", start=1):
    sectPr = section._sectPr
    # Remove existing pgNumType if any
    for child in sectPr.findall(qn('w:pgNumType')):
        sectPr.remove(child)
    pgNumType = parse_xml(r'<w:pgNumType %s w:fmt="%s" w:start="%d"/>' % (nsdecls('w'), fmt, start))
    sectPr.append(pgNumType)

def add_p(doc, text, bold_prefix=None, italic=False, align="justify", space_after=6, space_before=0, line_spacing=1.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    
    if align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = FONT_FAMILY
        r_pre.font.size = Pt(12)
        r_pre.font.bold = True
        r_pre.font.color.rgb = COLOR_BLACK
        
    r = p.add_run(text)
    r.font.name = FONT_FAMILY
    r.font.size = Pt(12)
    r.font.italic = italic
    r.font.color.rgb = COLOR_BLACK
    return p

def add_bullet(doc, text, bold_prefix=None, space_after=4):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = FONT_FAMILY
        r_pre.font.size = Pt(11.5)
        r_pre.font.bold = True
        r_pre.font.color.rgb = COLOR_BLACK
        
    r = p.add_run(text)
    r.font.name = FONT_FAMILY
    r.font.size = Pt(11.5)
    r.font.color.rgb = COLOR_BLACK
    return p

def add_chapter_title(doc, chapter_num, title, page_break=None):
    p = doc.add_paragraph()
    if page_break is None:
        page_break = str(chapter_num) not in ["1", "A", "C"]
    if page_break:
        p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(24)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    
    prefix = "APPENDIX" if str(chapter_num).isalpha() else "CHAPTER"
    r1 = p.add_run(f"{prefix} {chapter_num}\n")
    r1.font.name = FONT_FAMILY
    r1.font.size = Pt(14)
    r1.font.bold = True
    r1.font.color.rgb = COLOR_PRIMARY
    
    r2 = p.add_run(title.upper())
    r2.font.name = FONT_FAMILY
    r2.font.size = Pt(16)
    r2.font.bold = True
    r2.font.color.rgb = COLOR_BLACK
    
    # Add horizontal rule under chapter title
    p_hr = doc.add_paragraph()
    p_hr.paragraph_format.space_before = Pt(2)
    p_hr.paragraph_format.space_after = Pt(16)
    p_hr.paragraph_format.keep_with_next = True
    pBdr = parse_xml(r'<w:pBdr %s><w:bottom w:val="single" w:sz="12" w:space="1" w:color="1F497D"/></w:pBdr>' % nsdecls('w'))
    p_hr._p.get_or_add_pPr().append(pBdr)

def add_prelim_heading(doc, title, page_break=True):
    p = doc.add_paragraph()
    if page_break:
        p.paragraph_format.page_break_before = True
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    r = p.add_run(title.upper())
    r.font.name = FONT_FAMILY
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = COLOR_PRIMARY
    
    p_hr = doc.add_paragraph()
    p_hr.paragraph_format.space_before = Pt(2)
    p_hr.paragraph_format.space_after = Pt(16)
    pBdr = parse_xml(r'<w:pBdr %s><w:bottom w:val="single" w:sz="8" w:space="1" w:color="1F497D"/></w:pBdr>' % nsdecls('w'))
    p_hr._p.get_or_add_pPr().append(pBdr)

def add_landscape_section(doc):
    sec = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    sec.orientation = docx.enum.section.WD_ORIENT.LANDSCAPE
    sec.page_width = Mm(297)
    sec.page_height = Mm(210)
    sec.left_margin = Mm(38)   # 38 mm binding margin
    sec.right_margin = Mm(25)  # 25 mm
    sec.top_margin = Mm(25)    # 25 mm
    sec.bottom_margin = Mm(25) # 25 mm
    sec.different_first_page_header_footer = False
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False
    add_page_number_fields(sec.footer.paragraphs[0])
    return sec

def add_portrait_section(doc):
    sec = doc.add_section(docx.enum.section.WD_SECTION.NEW_PAGE)
    sec.orientation = docx.enum.section.WD_ORIENT.PORTRAIT
    sec.page_width = Mm(210)
    sec.page_height = Mm(297)
    sec.left_margin = Mm(38)   # 38 mm binding margin
    sec.right_margin = Mm(25)  # 25 mm
    sec.top_margin = Mm(25)    # 25 mm
    sec.bottom_margin = Mm(25) # 25 mm
    sec.different_first_page_header_footer = False
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False
    add_page_number_fields(sec.footer.paragraphs[0])
    return sec

def add_heading_1(doc, num_str, title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    
    r = p.add_run(f"{num_str}  {title}")
    r.font.name = FONT_FAMILY
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.color.rgb = COLOR_PRIMARY
    return p

def add_heading_2(doc, num_str, title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    
    r = p.add_run(f"{num_str}  {title}")
    r.font.name = FONT_FAMILY
    r.font.size = Pt(12.5)
    r.font.bold = True
    r.font.color.rgb = COLOR_BLACK
    return p

def add_heading_3(doc, num_str, title):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    
    r = p.add_run(f"{num_str}  {title}")
    r.font.name = FONT_FAMILY
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.italic = True
    r.font.color.rgb = COLOR_BLACK
    return p

def add_callout(doc, text, alert_type="NOTE", bold_title=None):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.rows[0].cells[0]
    cell.width = Mm(147)
    
    border_color = "1F497D" if alert_type == "NOTE" else ("C65911" if alert_type == "WARNING" else "375623")
    bg_color = "F2F5F8" if alert_type == "NOTE" else ("FFF8F2" if alert_type == "WARNING" else "F4F8F3")
    
    # Set borders: left thick, others none
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(r'''
        <w:tcBorders %s>
            <w:top w:val="none"/>
            <w:left w:val="single" w:sz="24" w:space="0" w:color="%s"/>
            <w:bottom w:val="none"/>
            <w:right w:val="none"/>
        </w:tcBorders>
    ''' % (nsdecls('w'), border_color))
    tcPr.append(tcBorders)
    
    shd = parse_xml(r'<w:shd %s w:fill="%s"/>' % (nsdecls('w'), bg_color))
    tcPr.append(shd)
    
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    
    prefix = bold_title if bold_title else f"[{alert_type}] "
    r_pre = p.add_run(prefix)
    r_pre.font.name = FONT_FAMILY
    r_pre.font.size = Pt(10.5)
    r_pre.font.bold = True
    r_pre.font.color.rgb = RGBColor.from_string(border_color)
    
    r_text = p.add_run(text)
    r_text.font.name = FONT_FAMILY
    r_text.font.size = Pt(10.5)
    r_text.font.color.rgb = COLOR_BLACK
    
    # Empty trailing spacing paragraph
    p_end = doc.add_paragraph()
    p_end.paragraph_format.space_before = Pt(0)
    p_end.paragraph_format.space_after = Pt(4)

def add_table(doc, headers, data, col_widths=None, caption=None):
    if caption:
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(10)
        p_cap.paragraph_format.space_after = Pt(4)
        p_cap.paragraph_format.keep_with_next = True
        r_cap = p_cap.add_run(caption)
        r_cap.font.name = FONT_FAMILY
        r_cap.font.size = Pt(10.5)
        r_cap.font.bold = True
        r_cap.font.color.rgb = COLOR_BLACK
        
    num_rows = len(data) + 1
    num_cols = len(headers)
    tbl = doc.add_table(rows=num_rows, cols=num_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    
    # Table borders: thin clean gray
    tblPr = tbl._tbl.tblPr
    tblBorders = parse_xml(r'''
        <w:tblBorders %s>
            <w:top w:val="single" w:sz="6" w:space="0" w:color="D3D3D3"/>
            <w:left w:val="none"/>
            <w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F497D"/>
            <w:right w:val="none"/>
            <w:insideH w:val="single" w:sz="4" w:space="0" w:color="E0E0E0"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
    ''' % nsdecls('w'))
    tblPr.append(tblBorders)
    
    # Header row
    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(r'<w:tblHeader %s/>' % nsdecls('w')))
    hdr_trPr.append(parse_xml(r'<w:cantSplit %s/>' % nsdecls('w')))
    
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        c_tcPr = cell._tc.get_or_add_tcPr()
        c_tcPr.append(parse_xml(r'<w:shd %s w:fill="1F497D"/>' % nsdecls('w')))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(h_text)
        r.font.name = FONT_FAMILY
        r.font.size = Pt(10)
        r.font.bold = True
        r.font.color.rgb = COLOR_WHITE
        
    # Data rows
    for r_idx, row_data in enumerate(data, start=1):
        row = tbl.rows[r_idx]
        row_trPr = row._tr.get_or_add_trPr()
        row_trPr.append(parse_xml(r'<w:cantSplit %s/>' % nsdecls('w')))
        bg_fill = "F9FAFC" if (r_idx % 2 == 0) else "FFFFFF"
        
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            c_tcPr = cell._tc.get_or_add_tcPr()
            if bg_fill != "FFFFFF":
                c_tcPr.append(parse_xml(r'<w:shd %s w:fill="%s"/>' % (nsdecls('w'), bg_fill)))
                
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.15
            
            # Text alignment logic
            str_val = str(val)
            if c_idx == 0 and len(str_val) < 15:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif str_val in ["PASS", "COMPLETED", "CLOSED", "SUPPORTED", "100%", "99.79%"]:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif any(w in str_val for w in ["PARTIAL", "PILOT", "DEGRADED", "OPEN", "UNVERIFIED", "NOT READY", "PENDING"]):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                
            r = p.add_run(str_val)
            r.font.name = FONT_FAMILY
            r.font.size = Pt(9.5)
            
            # Badge colors for statuses
            if str_val in ["PASS", "COMPLETED", "CLOSED", "SUPPORTED"]:
                r.font.bold = True
                r.font.color.rgb = RGBColor(55, 86, 35)
            elif any(w in str_val for w in ["PARTIAL", "PILOT", "DEGRADED", "OPEN", "UNVERIFIED"]):
                r.font.bold = True
                r.font.color.rgb = RGBColor(127, 96, 0)
            elif any(w in str_val for w in ["NOT READY", "FAIL", "PENDING"]):
                r.font.bold = True
                r.font.color.rgb = RGBColor(198, 89, 17)
            else:
                r.font.color.rgb = COLOR_BLACK

    # Set column widths
    if col_widths:
        for row in tbl.rows:
            for c_idx, w_mm in enumerate(col_widths):
                if c_idx < len(row.cells):
                    row.cells[c_idx].width = Mm(w_mm)
                    
    # Space after table
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(6)

def add_figure(doc, img_path, caption, width_in=5.8):
    p_img = doc.add_paragraph()
    p_img.paragraph_format.space_before = Pt(10)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_img = p_img.add_run()
    run_img.add_picture(img_path, width=Inches(width_in))
    
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(12)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap = p_cap.add_run(caption)
    r_cap.font.name = FONT_FAMILY
    r_cap.font.size = Pt(10)
    r_cap.font.italic = True
    r_cap.font.color.rgb = COLOR_BLACK
