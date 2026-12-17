"""Structure-aware chunker for Journal Officiel (joradp.dz) issues.

  One issue:   python jo_chunker.py one  <issue.pdf> <out.jsonl> --lang ar|fr
  Whole folder: python jo_chunker.py batch <pdf_folder> <out_dir> --lang ar|fr [--workers 2]

Batch mode writes <out_dir>/chunks_<lang>.jsonl (all issues) and
<out_dir>/qa_<lang>.csv (one row per issue, with every check that failed).

Chunks: one per article (long ones split at list items), plus preambles,
annexes, short individual decrees, and tables (one chunk per ~20 rows,
header repeated). Every chunk carries issue, page(s), text type/number/date,
article number and a stable id such as JO-AR-2026-017-T04-A3.
"""
import argparse, csv, glob, json, os, re, sys, unicodedata
from collections import Counter
from difflib import SequenceMatcher
import pymupdf

# =================================================================== text normalisation
DIAC = re.compile(r"[ً-ْٰ]")
AR_LETTER = re.compile(r"[ء-ي]")
AR_IND = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
MIRROR = str.maketrans("()[]{}«»<>", ")(][}{»«><")


def key(t: str) -> str:
    """Form used for matching only: no diacritics, no tatweel."""
    return DIAC.sub("", t.replace("ـ", ""))


def clean(t: str) -> str:
    t = t.replace("ـ", "").translate(AR_IND)
    t = re.sub(r"\s+([ً-ْ])", r"\1", t)          # stray space before a diacritic
    return re.sub(r"\s+", " ", t).strip()


DIGITS = re.compile(r"\d+")


def digits_reversed(lines, year):
    """True for an issue whose text layer stores every number backwards. The Arabic issues of 2020 to
    mid-2024 print 'سنة ٠2٠2' for 2020 and 'رقم ٠2–٥3٤' for 20-435 while their letters are in order.
    Such an issue shows its own year (from the file name, or the year before for December texts) and
    the Hijri year mostly reversed. Pass only the lines that are in reading order: lines stored fully reversed (letters
    too, as in part of 2025-073) are put back by reverse_visual, digits included."""
    if not year:
        return False
    text = " ".join(lines).translate(AR_IND)
    count = lambda y: len(re.findall(rf"(?<!\d){y}(?!\d)", text))
    years = (str(year), str(year - 1))
    forward, backward = sum(count(y) for y in years), sum(count(y[::-1]) for y in years)
    # the Hijri year too (1441-1448 for 2020-2026): some issues never match their Gregorian year.
    # 1441 reads the same both ways and says nothing.
    forward += count(r"14(?:3\d|4[02-9])")
    backward += count(r"(?:\d3|[02-9]4)41")
    return backward >= 3 and backward > 2 * forward


def unreverse_digits(t: str) -> str:
    """Each run of digits read the right way round; the order of the runs is kept (20-435 stays 20-435)."""
    return DIGITS.sub(lambda m: m.group(0)[::-1], t)


def reverse_visual(s: str) -> str:
    """Reverse a run stored in visual order, keeping each letter with its marks."""
    clusters = []
    for ch in s:
        if clusters and unicodedata.category(ch) == "Mn":
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return "".join(reversed(clusters)).translate(MIRROR)


class Orientation:
    """Some lines of these PDFs (justified lines, bold headlines, table cells) are
    stored in visual order, so they come out reversed: 'ةدالما 8' for 'المادة 8'.
    We learn the issue's vocabulary, then flip a line when its words are more
    common read backwards than forwards."""

    digits_reversed = False        # set per issue by parse(): see digits_reversed()

    def __init__(self, lines):
        # Vocabulary built only from pieces the spelling rules are sure about,
        # with reversed pieces read the right way round, so it is not polluted
        # by the reversed text itself.
        self.freq = Counter()
        for l in lines:
            v = self._spelling(self._words(l))
            if v is not None:
                self.freq.update(w[::-1] if v else w for w in self._words(l))

    @staticmethod
    def _spelling(words):
        """Rules that hold in any Arabic text: 'ال' starts words, 'ة'/'ى' end them.
        Read backwards, 'ة'/'ى' start words and 'لا' ends them."""
        fwd = sum(w.startswith("ال") + w.endswith(("ة", "ى")) for w in words)
        rev = sum(w.startswith(("ة", "ى")) + (w.endswith("لا") and len(w) > 3) for w in words)
        return None if fwd == rev else rev > fwd

    @staticmethod
    def _words(s):
        return [w for w in re.findall(r"[ء-يً-ْ]+", key(s)) if len(w) >= 2]

    def is_reversed(self, s):
        return self.vote(s) is True

    def vote(self, s):
        """True = reversed, False = normal, None = no evidence (digits, punctuation)."""
        words = self._words(s)
        v = self._spelling(words)                           # 1. spelling rules
        if v is not None:
            return v
        # 2. Otherwise, which reading gives words this issue uses more often
        f2 = sum(self.freq[w] > self.freq[w[::-1]] for w in words)
        r2 = sum(self.freq[w[::-1]] > self.freq[w] for w in words)
        if f2 != r2:
            return r2 > f2
        # 3. Digits only, e.g. '٧٤٤١' for 1447
        d = re.fullmatch(r"\s*([٠-٩0-9]{4})\s*", s)
        if d:
            y = d.group(1).translate(AR_IND)
            return not re.fullmatch(r"(14|19|20)\d\d", y) and bool(re.fullmatch(r"(14|19|20)\d\d", y[::-1]))
        return None

    def fix(self, s):
        return reverse_visual(s) if self.is_reversed(s) else s


# =================================================================== patterns
AR_MONTHS = "يناير|فبراير|مارس|أبريل|مايو|يونيو|يوليو|غشت|سبتمبر|أكتوبر|نوفمبر|ديسمبر"
FR_MONTHS = "janvier|février|mars|avril|mai|juin|juillet|août|septembre|octobre|novembre|décembre"
P = {
    "ar": dict(
        toc=re.compile(r"^فهرس"),
        hdr=re.compile(r"^(مرسوم\s+تنفيذي|مرسوم\s+رئاسي|مراسيم\s+تنفيذية|مراسيم\s+رئاسية|مرسوم|قانون\s+عضوي|قانون|أمر|"
                       r"قرار\s+وزاري\s+مشترك|قرارات\s+وزارية\s+مشتركة|قرارات|قرار|مقرر|نظام|إعلان|منشور|تعليمة|رأي)"
                       r"(\s+رقم\s+(\d+)\s*[-–]\s*(\d+)|\s+رقم\s+[\w/\.\-]+)?\s+مؤر\s*خ\s*ة?\s+في"),
        art=re.compile(r"^ال\s*ماد\s*ة\s+(الأولى|الوحيدة|\d+(?:\s*مكرر(?:\s*\d+)?)?)\s*[:\.]"),
        enact=re.compile(r"(يرسم|يقرر|يقررون|يصدر\s+القانون|يصدر\s+الأمر|يأمر)\s+ما\s*يأتي"),
        end=re.compile(r"^حر\s*ر\s+بالجزائر\s+في"),
        annex=re.compile(r"^(ال)?ملحق"),
        ministry=re.compile(r"^(وزارة|رئاسة\s+الجمهورية|الوزارة\s+الأولى|المحكمة\s+الدستورية|بنك\s+الجزائر)"),
        section=re.compile(r"^(قوانين|أوامر|مراسيم\s+تنظيمية|مراسيم\s+فردية|قرارات\s*،?\s*مقررات\s*،?\s*آراء|"
                           r"إعلانات\s+وبلاغات|اتفاقيات\s+واتفاقات\s+دولية|استدراك)"),
        individual=re.compile(r"^بموجب\s+(مرسوم|قرار)"),
        heading=re.compile(r"^(الكتاب|الباب|الفصل|القسم|الفرع)\s+\S+"),
        preamble_start=("إن ", "إن،", "بناء", "إن الوزير", "إن رئيس"),
        year=re.compile(r"سنة\s+(\d{4})"),
        issue_date=re.compile(r"(\d{1,2}|أو\s*ل)\s+(" + AR_MONTHS + r")\s+سنة\s+(\d{4})"),
        months=AR_MONTHS.split("|"),
        rtl=True,
    ),
    "fr": dict(  # untested on real French issues: run batch on a few and read qa_fr.csv
        toc=re.compile(r"^SOMMAIRE", re.I),
        hdr=re.compile(r"^(Décrets?\s+exécutifs?|Décrets?\s+présidentiels?|Décrets?|Loi\s+organique|Loi|Ordonnance|"
                       r"Arrêtés?\s+interministériels?|Arrêtés?|Décisions?|Règlement|Avis|Instruction|Proclamation)"
                       r"(\s+n°\s*(\d+)\s*[-–]\s*(\d+)|\s+n°\s*[\w/\.\- ]+?)?\s+du\s+(\d|Aouel)"
                       r"|^(Règlement|Décision|Avis|Proclamation|Délibération|Résolution)\s+(fixant|portant|relati)"),
        art=re.compile(r"^Art(?:icle)?\.?\s*(1er|unique|\d+(?:\s*(?:bis|ter|quater)(?:\s*\d+)?)?)\s*[\.\-–:—]", re.I),
        enact=re.compile(r"^(Décrète|Arrête|Arrêtent|Promulgue|Ordonne|Décide)\s*:", re.I),
        end=re.compile(r"^Fait\s+à\s+Alger,?\s+le", re.I),
        annex=re.compile(r"^ANNEXE", re.I),
        ministry=re.compile(r"^(MINISTERE|PRESIDENCE\s+DE\s+LA\s+REPUBLIQUE|COUR\s+CONSTITUTIONNELLE|BANQUE\s+D'ALGERIE|ET\s+DE\s+LA\s+[A-Z ]+$|DES\s+[A-Z ]+$)"),
        section=re.compile(r"^(LOIS|ORDONNANCES|DECRETS|DECISIONS\s+INDIVIDUELLES|ARRETES,?\s+DECISIONS\s+ET\s+AVIS|"
                           r"ANNONCES\s+ET\s+COMMUNICATIONS|CONVENTIONS\s+ET\s+ACCORDS|RECTIFICATIF)\s*$"),
        individual=re.compile(r"^Par\s+(décret|arrêté)", re.I),
        heading=re.compile(r"^(LIVRE|TITRE|CHAPITRE|Section|Sous-section)\s+([IVXLC]+|\d+|premier|1er)\b", re.I),
        preamble_start=("Le ", "La ", "Les ", "Vu "),
        year=re.compile(r"(?:" + FR_MONTHS + r")\s+(\d{4})", re.I),
        issue_date=re.compile(r"(\d{1,2}|1er)\s+(" + FR_MONTHS + r")\s+(\d{4})", re.I),
        months=FR_MONTHS.split("|"),
        rtl=False,
    ),
}
SEP = re.compile(r"^[ـ\-–_—\s\.]{3,}$")
END_SEP = re.compile(r"^[ـ\-–_—\s]*H[ـ\-–_—\s]*$")      # '————H————' closes a text
QUOTED_ART = re.compile(r"^[«»\"“”]\s*(Art(icle)?\b|ال\s*ماد\s*ة)", re.I)
QUOTE_END = re.compile(r"[«»“”]\s*[\.;,]?\s*$")
FOOTER = re.compile(r"Imprimerie officielle|المطبعة الرسمية", re.I)
MAX_WORDS, ANNEX_WORDS, TABLE_WORDS = 350, 300, 400
WINDOW = ("2020-01-01", "2026-11-30")


# =================================================================== page reading
class Spans(list):
    bold = False


class Line(str):
    """A printed line; .bold is True when it starts in a bold font (titles do)."""
    bold = False


def raw_lines(page, rtl):
    """Yield (block_no, bbox, spans) with the spans in reading order of the
    script: right to left for Arabic, left to right for French."""
    for bno, b in enumerate(page.get_text("dict")["blocks"]):
        for l in b.get("lines", []):
            sp = sorted(l["spans"], key=lambda s: s["bbox"][0], reverse=rtl)
            spans = Spans(s["text"] for s in sp)   # raw glyphs: NFKC only after any reversal
            inked = [s for s in sp if s["text"].strip()]
            spans.bold = bool(inked) and bool(inked[0]["flags"] & 16 or "Bold" in inked[0]["font"])
            if inked:
                box = pymupdf.Rect(inked[0]["bbox"])        # ink only: trailing spaces can
                for x in inked[1:]:                         # stretch a line across the gutter
                    box |= pymupdf.Rect(x["bbox"])
                yield bno, tuple(box), spans, l["dir"]


def logical_line(spans, orient, rtl):
    """A normal line is the spans joined. A line stored in visual order is the
    same spans with each span's characters reversed."""
    if not rtl:
        return clean(nfkc("".join(spans)))
    # Decide piece by piece (a headline can be half reversed); a piece without
    # evidence, like a lone number, follows the line as a whole.
    line_vote = orient.vote(nfkc("".join(spans)))
    out = []
    for s in spans:
        v = orient.vote(nfkc(s))
        if v is None:
            v = line_vote
        out.append(nfkc(reverse_visual(s)) if v else nfkc(s))
    line = clean("".join(out))
    return unreverse_digits(line) if orient.digits_reversed else line


def nfkc(s):
    return unicodedata.normalize("NFKC", s)


def orient_text(raw, orient):
    """Same as logical_line for a single string (table cells)."""
    text = clean(nfkc(reverse_visual(raw)) if orient.vote(nfkc(raw)) else nfkc(raw))
    return unreverse_digits(text) if orient.digits_reversed else text


def is_data_table(tab):
    """A two-column list of names is laid out like a table but is text.
    Keep only grids where a fair share of cells hold numbers."""
    cells = [c for r in tab.extract() for c in r if c and c.strip()]
    return bool(cells) and sum(bool(re.search(r"\d", c)) for c in cells) / len(cells) >= 0.15


def holds_body_text(tab, p, orient=None):
    """Ruled lines around a title or a signature block can look like a grid. A
    real table never contains a text title, an article start or 'Décrète :'."""
    for row in tab.extract():
        for c in row:
            for ln in (c or "").split("\n"):
                k = key(orient_text(ln, orient) if orient else nfkc(ln)).strip()
                if p["individual"].match(k) or p["hdr"].match(k) or p["art"].match(k) or p["enact"].search(k) or p["end"].match(k):
                    return True
    return False


def printed_lines(parts, orient, rtl):
    """parts: [(Rect, raw_spans)]. Rebuild printed lines (pieces at the same
    height), order the pieces right to left for Arabic, fix orientation."""
    groups = []
    for r, spans in sorted(parts, key=lambda x: (x[0].y0 + x[0].y1) / 2):
        yc = (r.y0 + r.y1) / 2
        if groups and abs(groups[-1][0] - yc) < 3:
            groups[-1][1].append((r, spans))
        else:
            groups.append([yc, [(r, spans)]])
    out = []
    for _, pieces in groups:
        pieces.sort(key=lambda x: x[0].x0, reverse=rtl)
        spans = []
        for i, (r, sp) in enumerate(pieces):
            if i:                                   # pieces that do not touch are separate words
                prev = pieces[i - 1][0]
                gap = (prev.x0 - r.x1) if rtl else (r.x0 - prev.x1)
                if gap > 1.5:
                    spans.append(" ")
            spans.extend(sp)
        ln = Line(logical_line(spans, orient, rtl))
        ln.bold = getattr(pieces[0][1], "bold", False)
        out.append(ln)
    return [x for x in out if x]


def table_rows(page, tab, orient, rtl):
    """Read each cell from the raw glyphs inside its box (the table extractor's own
    text has the letter pairs already split, which breaks reversed Arabic)."""
    lines = [(pymupdf.Rect(b), sp, d) for _, b, sp, d in raw_lines(page, rtl)]
    rows = []
    for row in tab.rows:
        cells = []
        for c in row.cells:
            if c is None:
                cells.append(""); continue
            cr = pymupdf.Rect(c)
            inside = [(r, sp, d) for r, sp, d in lines
                      if cr.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))]
            flat = [(r, sp) for r, sp, d in inside if abs(d[1]) < 0.5]
            side = [(r, sp, d) for r, sp, d in inside if abs(d[1]) >= 0.5]
            # text printed sideways (column titles): lines follow each other along x
            side.sort(key=lambda x: x[0].x0, reverse=side[0][2][1] > 0 if side else False)
            txt = printed_lines(flat, orient, rtl) + [logical_line(sp, orient, rtl) for _, sp, _ in side]
            cells.append(" ".join(x for x in txt if x))
        rows.append(cells[::-1] if rtl else cells)          # Arabic tables read right to left
    return rows


def page_items(page, orient, rtl, tables):
    """Reading-order items: ('line', text) and ('table', index). Text inside a
    detected table is left out of the line stream, the table goes in at its position."""
    W, H = page.rect.width, page.rect.height
    mid = W / 2
    tboxes = [pymupdf.Rect(t.bbox) for t in tables]
    blocks = {}
    for bno, bbox, spans, _ in raw_lines(page, rtl):
        r = pymupdf.Rect(bbox)
        if r.y1 < 60 or r.y0 > H - 30:                      # running header / footer
            continue
        if any(tb.contains(r) or (r & tb).get_area() > 0.6 * r.get_area() for tb in tboxes):
            continue
        b = blocks.setdefault(bno, dict(r=pymupdf.Rect(r), parts=[]))
        b["r"] |= r
        b["parts"].append((r, spans))
    for b in blocks.values():
        # The PDF sometimes cuts one printed line into several pieces.
        b["lines"] = printed_lines(b["parts"], orient, rtl)
    # A block that crosses the gutter between the columns (a title, a centred
    # banner such as 'ARRETES, DECISIONS ET AVIS') splits the page into bands.
    rows = [(b["r"].y0, b["r"].x0, [("line", x) for x in b["lines"] if x],
             b["r"].x0 < mid - 30 and b["r"].x1 > mid + 30)
            for b in blocks.values()]
    rows += [(tb.y0, tb.x0, [("table", i)], tb.x0 < mid - 30 and tb.x1 > mid + 30)
             for i, tb in enumerate(tboxes)]
    rows.sort(key=lambda r: r[0])
    out, band = [], []

    def flush():
        right = sorted([r for r in band if r[1] >= mid - 20], key=lambda r: r[0])
        left = sorted([r for r in band if r[1] < mid - 20], key=lambda r: r[0])
        for r in (right + left if rtl else left + right):
            out.extend(r[2])

    for r in rows:
        if r[3]:
            flush(); band.clear(); out.extend(r[2])
        else:
            band.append(r)
    flush()
    return [it for it in out if it[0] == "table" or it[1]]


# =================================================================== parsing
def art_int(n):
    """'1er' -> 1, '12 bis' -> 12, 'unique' -> 1."""
    m = re.match(r"\d+", n)
    return int(m.group()) if m else 1


def issue_date(first_page_text, lang, file_year=None):
    """Date printed on the cover. The cover can carry other dates too (a text
    title, a reversed run of digits), so prefer the one in the file's own year."""
    p = P[lang]
    found = []
    for m in p["issue_date"].finditer(first_page_text):
        d = 1 if not m.group(1).isdigit() else int(m.group(1))
        mo = [x.lower() for x in p["months"]].index(m.group(2).lower()) + 1
        if 1 <= d <= 31:
            found.append(f"{int(m.group(3)):04d}-{mo:02d}-{d:02d}")
    same = [x for x in found if file_year and x.startswith(f"{file_year:04d}-")]
    if same:
        return same[0]
    return None if file_year else (found[0] if found else None)


def parse(pdf_path, lang, file_year=None):
    p, rtl = P[lang], P[lang]["rtl"]
    doc = pymupdf.open(pdf_path)
    # pass 1: vocabulary of the issue, for the orientation test
    raw = [nfkc("".join(sp)) for page in doc for _, _, sp, _ in raw_lines(page, rtl)]
    orient = Orientation(raw) if rtl else None
    if orient:
        orient.digits_reversed = digits_reversed([s for s in raw if not orient.is_reversed(s)], file_year)
    first = " ".join(logical_line(sp, orient, rtl) for _, _, sp, _ in raw_lines(doc[0], rtl))
    info = dict(date=issue_date(first, lang, file_year), toc=[], tables_found=0)
    texts, cur, mode = [], None, None
    ministry = section = None
    for pno, page in enumerate(doc, start=1):
        if pno <= 6:                                       # table of contents: keep for the QA check
            plain = page_items(page, orient, rtl, [])
            if any(p["toc"].match(key(x[1])) for x in plain if len(x[1]) < 30):
                info["toc"] += [x[1] for x in plain]
                continue
        try:
            tabs = [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]
            tabs = [t for t in tabs if is_data_table(t) and not holds_body_text(t, p, orient)]
        except Exception:
            tabs = []
        items = page_items(page, orient, rtl, tabs)
        for kind, val in items:
            if kind == "table":
                info["tables_found"] += 1
                rows = table_rows(page, tabs[val], orient, rtl)
                if cur is not None:
                    where = (cur["articles"][-1]["n"] if mode == "art" and cur["articles"] else None)
                    cur["tables"].append(dict(page=pno, rows=rows, article=where,
                                              annex=len(cur["annexes"]) if mode == "annex" else None))
                continue
            l, k = val, key(val)
            bold = getattr(val, "bold", False)
            if FOOTER.search(l):
                continue
            if END_SEP.match(l) and "H" in l:
                if cur is not None and mode != "annex":
                    mode = None
                continue
            if p["section"].match(k) and len(k) < 60:
                section, ministry = l, None; continue
            if p["ministry"].match(k) and len(k) < 90 and mode in (None, "after", "annex", "body_ind"):
                ministry = l; continue
            # A title is printed in bold; a body line that merely starts with
            # 'décret présidentiel n° 21-416 du ...' after a line wrap is not.
            m = p["hdr"].match(k) if bold else None
            if m:
                g = m.groups() + (None,) * 8
                number = f"{g[2]}-{g[3]}" if g[2] else (re.sub(r"^\S+\s*", "", g[1].strip()) if g[1] else None)
                cur = dict(type=g[0] or g[5], number=number,
                           title=l, page_start=pno, page_end=pno, section=section, ministry=ministry,
                           preamble=[], articles=[], annexes=[], tables=[], body_ind=[],
                           heading=None, heading_open=False, q=False)
                texts.append(cur); mode = "title"; continue
            if cur is None or mode is None:
                continue
            cur["page_end"] = pno
            if mode == "title":
                if SEP.match(l):
                    mode = "pre"; continue
                if p["individual"].match(k):
                    mode = "body_ind"
                elif p["art"].match(k) or k.startswith(p["preamble_start"]) or not bold:
                    mode = "pre"
                else:
                    cur["title"] += " " + l; continue
            if mode == "pre" and p["individual"].match(k):
                mode = "body_ind"
            if mode == "body_ind":
                cur["body_ind"].append((pno, l)); continue
            if p["end"].match(k):
                mode = "after"; cur["signature"] = l; continue
            if mode in ("after", "annex") and p["annex"].match(k) and len(k) < 120:
                cur["annexes"].append(dict(page=pno, lines=[], articles=[], heading=None,
                                           heading_open=False, q=False))
                mode = "annex"
            if mode == "after":
                cur.setdefault("dropped", []).append((pno, l)); continue
            # ---- body of the text, or of its current annex: same article logic
            box = cur["annexes"][-1] if mode == "annex" else cur
            if p["heading"].match(k) and len(k) < 40:
                box["heading"] = l; box["heading_open"] = True; continue
            if box["heading_open"] and not p["art"].match(k) and len(k) < 80:
                box["heading"] += " — " + l; box["heading_open"] = False; continue
            box["heading_open"] = False
            a = p["art"].match(k)
            arts = box["articles"]
            if a:
                n = re.sub(r"\s+", " ", a.group(1))
                num = art_int(n)
                last = art_int(arts[-1]["n"]) if arts else 0
                same = arts and arts[-1]["n"] == n
                dup = next((x for x in arts if x["n"] == n and x.get("tentative")), None)
                if dup is not None and not box["q"]:
                    # the earlier 'Art. n' was a quoted one inside the previous article
                    i = arts.index(dup)
                    for x in arts[i:]:
                        arts[i - 1]["lines"] += x["lines"]
                    del arts[i:]
                    last = art_int(arts[-1]["n"])
                    same = arts[-1]["n"] == n
                ok = (not same) and (num > last or (num == last and n != arts[-1]["n"]) or not arts)
                if box["q"]:
                    ok = ok and num == last + 1          # an unclosed quote must not swallow the text
                if ok:
                    arts.append(dict(n=n, page=pno, lines=[(pno, l)], heading=box["heading"],
                                     tentative=box["q"]))
                    box["q"] = False
                    if mode == "pre":
                        mode = "art"
                    continue
            if QUOTED_ART.match(k):
                box["q"] = True                           # « Art. 5. — ... : quoted, amended wording
            if box["q"] and QUOTE_END.search(k):
                box["q"] = False
            if mode == "pre" and p["enact"].search(k):
                cur["enacting"] = l; continue
            if arts:
                arts[-1]["lines"].append((pno, l))
            elif mode == "annex":
                box["lines"].append((pno, l))
            else:
                cur["preamble"].append((pno, l))
    info["pages"] = len(doc)
    return texts, info


# =================================================================== chunks
def split_long(lines, limit):
    """Parts of <= limit words. Break before a list item or after a line that ends
    a sentence; only a very long run (1.5 x limit) is cut anywhere else."""
    parts, cur, n = [], [], 0
    for pg, l in lines:
        w = len(l.split())
        new_item = bool(re.match(r"^([-–—•✓*]|\d+[\.\-)/]|[أ-ي][\.\-)]|[a-z][\.)])\s", l))
        sentence_end = bool(cur) and bool(re.search(r"[\.;:»]\s*$", cur[-1][1]))
        if cur and n + w > limit and (new_item or sentence_end or n > limit * 1.5):
            parts.append(cur); cur, n = [], 0
        cur.append((pg, l)); n += w
    if cur:
        parts.append(cur)
    return parts


def serialise_table(rows):
    """Markdown table. Header = leading rows that hold no plain number; merged
    header cells are carried to the right and stacked labels joined with ' / '.
    Returns (header_markdown, [row_markdown, ...]) so every chunk of a long table
    can repeat the header."""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    h = 0
    while h < len(rows) - 1 and not any(re.fullmatch(r"[\d\s,\.\-–—]+", c) for c in rows[h] if c):
        h += 1
    h = max(1, min(h, 4))
    filled = []
    for r in rows[:h]:
        last, out = "", []
        for c in r:
            last = c or last; out.append(last)
        filled.append(out)
    labels = [" / ".join(dict.fromkeys(x for x in col if x)) for col in zip(*filled)]
    esc = lambda c: c.replace("|", "/")
    header = "| " + " | ".join(esc(x) for x in labels) + " |\n|" + "---|" * ncol
    body = ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows[h:] if any(r)]
    return header, body


def chunks_for(texts, lang, year, no, date):
    base = f"JO-{lang.upper()}-{year}-{no:03d}"
    for ti, t in enumerate(texts, start=1):
        tid = f"{base}-T{ti:02d}"
        ym = P[lang]["year"].search(t["title"])
        meta = dict(lang=lang, issue_year=year, issue_no=no, issue_date=date, text_id=tid,
                    text_type=t["type"], text_number=t["number"], text_title=t["title"],
                    text_year=int(ym.group(1)) if ym else None, section=t["section"],
                    ministry=t["ministry"], text_pages=[t["page_start"], t["page_end"]])

        def emit(kind, cid, lines, label="", **extra):
            body = " ".join(l for _, l in lines)
            yield dict(id=cid, kind=kind, pages=sorted({pg for pg, _ in lines}), **meta, **extra, text=body,
                       embed_text="\n".join(x for x in (t["title"], extra.get("heading"), label, body) if x))

        if t["body_ind"]:
            # one chunk per decision: each 'بموجب مرسوم…' / 'Par décret…' starts a new one
            groups = []
            for pg, l in t["body_ind"]:
                if not groups or P[lang]["individual"].match(key(l)):
                    groups.append([])
                groups[-1].append((pg, l))
            for gi, g in enumerate(groups, start=1):
                for pi, part in enumerate(split_long(g, MAX_WORDS), start=1):
                    yield from emit("individual", f"{tid}-IND{gi}" + (f"-P{pi}" if pi > 1 else ""), part)
        if t["preamble"] and (t["articles"] or t["body_ind"]):
            parts = split_long(t["preamble"], MAX_WORDS * 2)      # a very long list of visas
            for pi, part in enumerate(parts, start=1):
                yield from emit("preamble", f"{tid}-PRE" + (f"-P{pi}" if len(parts) > 1 else ""), part)
        elif t["preamble"]:
            # a text without articles (a court decision, a notice): its whole body, in parts
            for pi, part in enumerate(split_long(t["preamble"], ANNEX_WORDS), start=1):
                yield from emit("body", f"{tid}-B{pi}", part)
        for a in t["articles"]:
            n = a["n"]
            num = "1" if n in ("الأولى", "1er", "unique", "الوحيدة") else n
            aid = f"{tid}-A{re.sub(r'[^0-9A-Za-z]+', '', num.replace('مكرر', 'bis'))}"
            label = ("المادة " if lang == "ar" else "Article ") + n
            parts = split_long(a["lines"], MAX_WORDS)
            for pi, part in enumerate(parts, start=1):
                yield from emit("article", aid if len(parts) == 1 else f"{aid}-P{pi}", part, label,
                                article=num, heading=a["heading"], part=pi, parts=len(parts))
        for xi, ax in enumerate(t["annexes"], start=1):
            for pi, part in enumerate(split_long(ax["lines"], ANNEX_WORDS), start=1):
                yield from emit("annex", f"{tid}-X{xi}-P{pi}", part, annex=xi)
            for a in ax["articles"]:                        # annexed rules with their own articles
                n = a["n"]
                num = "1" if n in ("الأولى", "1er", "unique", "الوحيدة") else n
                aid = f"{tid}-X{xi}-A{re.sub(r'[^0-9A-Za-z]+', '', num.replace('مكرر', 'bis'))}"
                label = (f"ملحق {xi} — المادة " if lang == "ar" else f"Annexe {xi} — Article ") + n
                parts = split_long(a["lines"], MAX_WORDS)
                for pi, part in enumerate(parts, start=1):
                    yield from emit("annex_article", aid if len(parts) == 1 else f"{aid}-P{pi}", part, label,
                                    annex=xi, article=num, heading=a["heading"], part=pi, parts=len(parts))
        for bi, tb in enumerate(t["tables"], start=1):
            header, body = serialise_table(tb["rows"])
            label = (("جدول" if lang == "ar" else "Tableau") + f" {bi}"
                     + (f" — {'المادة' if lang == 'ar' else 'Article'} {tb['article']}" if tb["article"] else ""))
            groups, cur, n = [], [], 0                      # rows packed up to ~TABLE_WORDS words
            for r in body:
                w = len(r.split())
                if cur and n + w > TABLE_WORDS:
                    groups.append(cur); cur, n = [], 0
                cur.append(r); n += w
            groups.append(cur)
            for gi, g in enumerate(groups, start=1):
                c = next(emit("table", f"{tid}-TB{bi}-R{gi}", [(tb["page"], header)] + [(tb["page"], r) for r in g],
                              label, table=bi, table_article=tb["article"], heading=label))
                c["text"] = header + "\n" + "\n".join(g)          # keep the markdown line breaks
                c["embed_text"] = "\n".join(x for x in (t["title"], label, c["text"]) if x)
                yield c


# =================================================================== quality checks
def qa(texts, info, chunks, lang):
    """Every failed check becomes a short string in the report."""
    issues = []
    def gaps(arts):
        nums = [art_int(a["n"]) for a in arts]
        return sorted(set(range(1, max(nums) + 1)) - set(nums)) if nums else []

    for i, t in enumerate(texts, start=1):
        if gaps(t["articles"]):
            issues.append(f"T{i:02d} {t['number'] or ''} missing articles {gaps(t['articles'])[:8]}")
        for xi, ax in enumerate(t["annexes"], start=1):
            if gaps(ax["articles"]):
                issues.append(f"T{i:02d} annex {xi} missing articles {gaps(ax['articles'])[:8]}")
        if (not t["articles"] and not t["body_ind"] and not t["tables"] and not t["preamble"]
                and not t["annexes"]):
            issues.append(f"T{i:02d} is empty (title only)")
    big = [c["id"] for c in chunks if len(c["text"].split()) > MAX_WORDS * 2
           and not (c["kind"] == "table" and c["text"].count(" | ") < 400)]   # one very wide row is fine
    if big:
        issues.append(f"oversized chunks {big[:5]}")
    # table of contents check: every listed text should be found in the body
    hdr = P[lang]["hdr"]
    toc_entries, curr = [], None
    for l in info["toc"]:
        if hdr.match(key(l)):
            curr = l; toc_entries.append(curr)
        elif curr is not None:
            toc_entries[-1] += " " + l
    found = [key(t["title"]).replace(" ", "")[:90] for t in texts]
    missing = []
    for e in toc_entries:
        e2 = re.sub(r"[\.\s]+\d*$", "", key(e)).replace(" ", "")[:90]
        if not any(SequenceMatcher(None, e2, f).ratio() > 0.8 for f in found):
            missing.append(e[:70])
    if missing:
        issues.append(f"{len(missing)}/{len(toc_entries)} table-of-contents entries not found, e.g. {missing[:2]}")
    return toc_entries, issues


def run_one(pdf, lang):
    m = re.search(r"([AF])(\d{4})(\d{3})\.pdf$", os.path.basename(pdf), re.I)
    year, no = (int(m.group(2)), int(m.group(3))) if m else (0, 0)
    try:
        texts, info = parse(pdf, lang, year or None)
    except Exception as e:
        return [], dict(file=os.path.basename(pdf), status=f"ERROR {e!r}")
    row = dict(file=os.path.basename(pdf), date=info["date"], pages=info["pages"])
    # The file name gives the year; the cover date only decides the December 2026 cut-off.
    out = (year and not 2020 <= year <= 2026) or (info["date"] and info["date"] > WINDOW[1])
    if not year and info["date"] and info["date"] < WINDOW[0]:
        out = True
    if out:
        row.update(status="SKIPPED: outside 2020-01-01..2026-11-30")
        return [], row
    chunks = list(chunks_for(texts, lang, year, no, info["date"]))
    toc, issues = qa(texts, info, chunks, lang)
    kinds = Counter(c["kind"] for c in chunks)
    row.update(status="OK" if not issues else "CHECK", texts=len(texts), toc_entries=len(toc),
               chunks=len(chunks), articles=kinds["article"] + kinds["annex_article"], tables=kinds["table"],
               annex=kinds["annex"], individual=kinds["individual"],
               dropped_lines=sum(len(t.get("dropped", [])) for t in texts),
               problems=" ; ".join(issues))
    if not info["date"]:
        row["problems"] = ("issue date not found ; " + row["problems"]).strip(" ;")
        row["status"] = "CHECK"
    return chunks, row


def _job(args):
    return run_one(*args)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("one"); a1.add_argument("pdf"); a1.add_argument("out")
    a1.add_argument("--lang", choices=["ar", "fr"], required=True)
    a2 = sub.add_parser("batch"); a2.add_argument("folder"); a2.add_argument("out_dir")
    a2.add_argument("--lang", choices=["ar", "fr"], required=True)
    a2.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "one":
        chunks, row = run_one(a.pdf, a.lang)
        with open(a.out, "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False, indent=1))
        return
    pdfs = sorted(glob.glob(os.path.join(a.folder, "**", "*.pdf"), recursive=True))
    os.makedirs(a.out_dir, exist_ok=True)
    from multiprocessing import Pool
    rows, n = [], 0
    with Pool(a.workers) as pool, open(os.path.join(a.out_dir, f"chunks_{a.lang}.jsonl"), "w", encoding="utf-8") as f:
        for chunks, row in pool.imap(_job, [(p, a.lang) for p in pdfs]):
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
            n += len(chunks); rows.append(row)
            print(f"{row['file']}: {row['status']} {row.get('chunks', '')}", file=sys.stderr)
    cols = ["file", "date", "status", "pages", "texts", "toc_entries", "chunks", "articles", "tables",
            "annex", "individual", "dropped_lines", "problems"]
    with open(os.path.join(a.out_dir, f"qa_{a.lang}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print(f"{len(pdfs)} files, {n} chunks, {sum(r['status'] == 'OK' for r in rows)} OK, "
          f"{sum(r['status'] == 'CHECK' for r in rows)} to check", file=sys.stderr)
    # Legal-status layer: rebuilt from every chunks_<lang>.jsonl in the output folder,
    # so French and Arabic are linked as soon as both have been chunked.
    try:
        import jo_relations
    except ImportError:
        print("jo_relations.py not found next to this script: relations not built", file=sys.stderr)
        return
    files = sorted(f for f in glob.glob(os.path.join(a.out_dir, "chunks_*.jsonl")) if ".enriched." not in f)
    texts, rel = jo_relations.build(files, a.out_dir)
    print(f"relations: {len(texts)} texts, {len(rel)} links, from {[os.path.basename(f) for f in files]}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
