"""Persian Phase 2 report: Markdown + LaTeX math -> DOCX (native Word equations, RTL, B Nazanin / B Titr)."""
import re, subprocess, sys
from pathlib import Path
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
H = Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H.parents[1] / "src")]
LAT = re.compile(r"[0-9]*[A-Za-zτλαβγρΔ][A-Za-z0-9_\-–/.+²³&@:=×]*(?: +(?=[A-Za-zτλαβγρΔ])[A-Za-z0-9_\-–/.+²³&@:=×]+)*")
DIG = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def fa(s):
    s = re.sub(r"(?<=\d)\.(?=\d)", "٫", s); s = re.sub(r"(?<=\d),(?=\d{3})", "٬", s)
    return s.translate(DIG).replace("%", "٪")


def el(tag, **a):
    e = OxmlElement(tag)
    for k, v in a.items(): e.set(qn("w:" + k), str(v))
    return e


def style_run(r, rtl, size, head):
    rp = r.find(qn("w:rPr"))
    if rp is None: rp = el("w:rPr"); r.insert(0, rp)
    for t in ("w:rFonts", "w:sz", "w:szCs", "w:rtl", "w:color", "w:bCs", "w:lang"):
        for x in rp.findall(qn(t)): rp.remove(x)
    font = "B Titr" if head else "B Nazanin"
    rp.insert(0, el("w:rFonts", ascii="Times New Roman", hAnsi="Times New Roman", cs=font))
    if rp.find(qn("w:b")) is not None: rp.find(qn("w:b")).addnext(el("w:bCs"))
    for x in ([el("w:color", val="1F3864" if head == 1 else "000000")] if head else []) + [el("w:sz", val=int((size if rtl else size - 1) * 2)), el("w:szCs", val=int(size * 2))] + ([el("w:rtl")] if rtl else []): rp.append(x)


def split_runs(p, size, head=0, digits=True):
    for r in list(p._p.iter(qn("w:r"))):
        t = r.find(qn("w:t"))
        if t is None or not t.text: continue
        parts, i = [], 0
        for m in LAT.finditer(t.text):
            if m.start() > i: parts.append((t.text[i:m.start()], True))
            parts.append((m.group(), False)); i = m.end()
        if i < len(t.text): parts.append((t.text[i:], True))
        import copy
        for s, rtl in parts:
            n = copy.deepcopy(r); u = n.find(qn("w:t")); u.text = fa(s) if rtl and digits else s; u.set(qn("xml:space"), "preserve")
            style_run(n, rtl, size, head); r.addprevious(n)
        r.getparent().remove(r)


def bidi(p, align=None):
    pp = p._p.get_or_add_pPr()
    for x in pp.findall(qn("w:bidi")): pp.remove(x)
    pp.append(el("w:bidi")); 
    if align is not None: p.alignment = align
    # schema order: bidi must precede spacing/ind/jc
    b = pp.find(qn("w:bidi")); pp.remove(b)
    pos = next((k for k, c in enumerate(pp) if c.tag in {qn("w:" + t) for t in ("adjustRightInd", "snapToGrid", "spacing", "ind", "contextualSpacing", "mirrorIndents", "jc", "textAlignment", "outlineLvl", "rPr", "sectPr")}), len(pp))
    pp.insert(pos, b)


def convert(src, out, title_block):
    body = Path(src).read_text(encoding="utf-8")
    md = H / "_tmp.md"; md.write_text(body, encoding="utf-8")
    subprocess.run(["pandoc", str(md), "-f", "markdown-smart-implicit_figures+tex_math_dollars+pipe_tables", "-o", str(out), "--resource-path", str(H.parents[1] / "results/figures")], check=True); md.unlink()
    d = docx.Document(out); s = d.sections[0]
    s.page_width, s.page_height = Cm(21), Cm(29.7); s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.2)
    refs = False
    for p in d.paragraphs:
        n = p.style.name; txt = p.text
        if n.startswith("Heading"):
            lv = int(n[-1]); split_runs(p, 12 if lv == 1 else 11, lv); bidi(p, AL.LEFT); p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(12 if lv == 1 else 8), Pt(4); p.paragraph_format.keep_with_next = True
            if "منابع" in txt: refs = True
            elif lv == 1: refs = False
            continue
        if refs and re.search("[A-Za-z]{4}", txt):
            for r in p._p.iter(qn("w:r")): style_run(r, False, 10, 0)
            pp = p._p.get_or_add_pPr(); q = el("w:rPr"); [q.append(el(t, val=20)) for t in ("w:sz", "w:szCs")]; pp.append(q)
            p.alignment = AL.LEFT; p.paragraph_format.space_after = Pt(3); continue
        if p._p.findall(".//" + qn("w:drawing")):
            p.alignment = AL.CENTER; p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6); continue
        cap = re.match(r"^(شکل|جدول) \d+", txt)
        eq = p._p.findall(qn("m:oMathPara"))
        split_runs(p, 9 if cap else 10); bidi(p, AL.CENTER if cap or eq else AL.JUSTIFY)
        p.paragraph_format.line_spacing = 1.0 if cap else 1.25; p.paragraph_format.space_after = Pt(8 if cap and cap[1] == "شکل" else 5); p.paragraph_format.space_before = Pt(0)
        if cap and cap[1] == "جدول": p.paragraph_format.keep_with_next = True; p.paragraph_format.space_before = Pt(6)
    W = s.page_width - s.left_margin - s.right_margin
    for t in d.tables:
        pr = t._tbl.tblPr; pr.insert(1, el("w:bidiVisual")); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        b = el("w:tblBorders")
        for e in ("top", "bottom", "insideH"): b.append(el("w:" + e, val="single", sz=8 if e != "insideH" else 4, space=0, color="1F3864" if e != "insideH" else "D9D9D9"))
        pr.append(b); nx = t._tbl.getnext()
        if nx is not None and nx.tag == qn("w:p"): docx.text.paragraph.Paragraph(nx, d).paragraph_format.space_before = Pt(8)
        ln = [max(len(c.text) for c in col.cells) ** .75 + 1.5 for col in t.columns]
        t.autofit = False
        for g, l in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), ln): g.set(qn("w:w"), str(int(W / 635 * l / sum(ln))))
        for i, row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(el("w:cantSplit"))
            if i == 0: row._tr.trPr.append(el("w:tblHeader"))
            for j, c in enumerate(row.cells):
                c.width = int(W * ln[j] / sum(ln))
                if i == 0: c._tc.get_or_add_tcPr().append(el("w:shd", val="clear", color="auto", fill="DCE6F2"))
                for p in c.paragraphs:
                    long = len(c.text) > 40
                    if not re.search("[\u0600-\u06ff]", c.text):          # purely Latin/numeric cell: left-to-right
                        for r in p._p.iter(qn("w:r")): style_run(r, False, 9, 0)
                        p.alignment = AL.CENTER; p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1.5)
                        if i == 0:
                            for r in p.runs: r.bold = True
                        continue
                    split_runs(p, 9); bidi(p, AL.LEFT if long else AL.CENTER); p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1.5)
                    if i == 0:
                        p.paragraph_format.keep_with_next = True
                        for r in p.runs: r.bold = True
        if len(t.rows) <= 12:
            for row in t.rows[:-1]:
                for c in row.cells:
                    for p in c.paragraphs: p.paragraph_format.keep_with_next = True
        for x in t._tbl.findall(".//" + qn("w:tblW")): x.set(qn("w:type"), "dxa"); x.set(qn("w:w"), str(int(W / 635)))
    # title block
    first = d.paragraphs[0]
    for k, (tx, sz, hd) in enumerate(title_block):
        p = first.insert_paragraph_before(tx); split_runs(p, sz, hd); bidi(p, AL.CENTER); p.paragraph_format.space_after = Pt(4)
    # footer page number
    fp = s.footer.paragraphs[0]; fp.alignment = AL.CENTER; r = fp.add_run()
    for k in ("begin", None, "end"):
        r._r.append(el("w:fldChar", fldCharType=k) if k else (lambda e: (setattr(e, "text", "PAGE"), e)[1])(el("w:instrText")))
    d.save(out); subprocess.run(["zip", "-qd", str(out), "*/"], check=False, capture_output=True)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(Path(out).parent), str(out)], check=True, capture_output=True)
