"""Apply tracked edits to a .docx.

Spec: a Python module defining EDITS, a list of tuples:
  ("del",  prefix)              delete the whole paragraph whose text starts with prefix
  ("rep",  prefix, new_text)    replace the whole text of that paragraph
  ("sub",  old, new)            replace substring old (must occur in exactly one paragraph, once)
Usage: redline.py in.docx spec.py tracked.docx clean.docx
"""
import copy, re, sys, zipfile, importlib.util
from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": W}
q = lambda t: "{%s}%s" % (W, t)
AUTHOR, DATE = "ajitbubu", "2026-11-08T00:00:00Z"
_id = [90000]


def nid():
    _id[0] += 1
    return str(_id[0])


def mark(tag):
    e = etree.Element(q(tag))
    e.set(q("id"), nid()); e.set(q("author"), AUTHOR); e.set(q("date"), DATE)
    return e


def text_runs(p):
    """Direct-child runs carrying w:t, in order (skips hyperlinks)."""
    return [r for r in p.findall("w:r", NS) if r.find("w:t", NS) is not None]


def ptext(p):
    return "".join(t.text or "" for r in p.findall("w:r", NS) for t in r.findall("w:t", NS))


def split_run(r, k):
    """Split run r (single w:t) at char k; return (left, right)."""
    t = r.find("w:t", NS); s = t.text or ""
    r2 = copy.deepcopy(r)
    t.text = s[:k]; t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t2 = r2.find("w:t", NS); t2.text = s[k:]
    t2.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    r.addnext(r2)
    return r, r2


def normalise(p):
    """Ensure each text run holds exactly one w:t and nothing else that carries text."""
    for r in text_runs(p):
        ts = r.findall("w:t", NS)
        if len(ts) > 1:
            ts[0].text = "".join(t.text or "" for t in ts)
            for t in ts[1:]:
                r.remove(t)


def replace_range(p, a, b, new):
    normalise(p)
    pos, hit = 0, []
    for r in text_runs(p):
        s = r.find("w:t", NS).text or ""
        lo, hi = pos, pos + len(s)
        pos = hi
        if hi <= a or lo >= b or lo == hi:
            continue
        if lo < a:
            _, r = split_run(r, a - lo); lo = a
        if hi > b:
            r, _ = split_run(r, b - lo)
        hit.append(r)
    assert hit, "empty range"
    first = hit[0]
    rpr = first.find("w:rPr", NS)
    d = mark("del")
    first.addprevious(d)
    for r in hit:
        for t in r.findall("w:t", NS):
            t.tag = q("delText")
        d.append(r)
    if new:
        ins = mark("ins")
        nr = etree.SubElement(ins, q("r"))
        if rpr is not None:
            nr.append(copy.deepcopy(rpr))
        t = etree.SubElement(nr, q("t")); t.text = new
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        d.addnext(ins)


def delete_para(p):
    normalise(p)
    rs = text_runs(p)
    if rs:
        replace_range(p, 0, len(ptext(p)), "")
    ppr = p.find("w:pPr", NS)
    if ppr is None:
        ppr = etree.Element(q("pPr")); p.insert(0, ppr)
    rpr = ppr.find("w:rPr", NS)
    if rpr is None:
        rpr = etree.Element(q("rPr"))
        after = [c for c in ppr if c.tag in (q("sectPr"), q("pPrChange"))]
        (after[0].addprevious(rpr) if after else ppr.append(rpr))
    rpr.insert(0, mark("del"))


def main(src, spec, out_tracked, out_clean):
    s = importlib.util.spec_from_file_location("spec", spec)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    z = zipfile.ZipFile(src)
    root = etree.fromstring(z.read("word/document.xml"))
    paras = root.findall(".//w:body//w:p", NS)
    errors = []
    for e in m.EDITS:
        kind = e[0]
        if kind in ("del", "rep"):
            c = [p for p in paras if (ptext(p) == e[1][:-1] if e[1].endswith("$") else ptext(p).startswith(e[1]))]
            if len(c) > 1:
                c = [p for p in c if not any(a.tag == q("tc") for a in p.iterancestors())]
            if len(c) != 1:
                errors.append("%s: %d matches for %r" % (kind, len(c), e[1][:60])); continue
            p = c[0]
            if kind == "del":
                delete_para(p)
            else:
                replace_range(p, 0, len(ptext(p)), e[2])
        else:
            c = [p for p in paras if e[1] in ptext(p)]
            if len(c) != 1 or ptext(c[0]).count(e[1]) != 1:
                errors.append("sub: %d paras for %r" % (len(c), e[1][:60])); continue
            a = ptext(c[0]).index(e[1])
            replace_range(c[0], a, a + len(e[1]), e[2])
    if errors:
        print("\n".join(errors)); sys.exit(1)
    write(z, root, out_tracked)
    # accept all: drop w:del, unwrap w:ins, drop paragraphs whose mark is deleted
    for p in root.findall(".//w:p", NS):
        if p.find("w:pPr/w:rPr/w:del", NS) is not None:
            p.getparent().remove(p)
    for d in root.findall(".//w:del", NS):
        d.getparent().remove(d)
    for i in root.findall(".//w:ins", NS):
        par = i.getparent(); idx = par.index(i)
        for ch in list(i):
            par.insert(idx, ch); idx += 1
        par.remove(i)
    write(z, root, out_clean)


def write(z, root, out):
    data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as o:
        for it in z.infolist():
            if it.filename.endswith("/"):
                continue
            o.writestr(it.filename, data if it.filename == "word/document.xml" else z.read(it.filename))


if __name__ == "__main__":
    main(*sys.argv[1:5])
