"""Legal-status layer for the Journal Officiel chunks. Additive: it reads the
chunker's output and never changes existing fields.

  Build:  python jo_relations.py build out/chunks_fr.jsonl [out/chunks_ar.jsonl ...] --out out
          -> out/texts.jsonl       one row per legal text (key, dates, what it does)
          -> out/relations.jsonl   one row per explicit amend / repeal / ... with its evidence chunk
          -> out/chunks_<lang>.enriched.jsonl   same chunks + text_key, text_date, refs, flags

  Ask:    python jo_relations.py status out "loi/98-06" --article 49bis --as-of 2026-11-30

Principle: status is never stored on a text. Only what the gazette says
explicitly is recorded (text B, article n, amends/repeals text A, articles x),
each with the chunk that says it. Status is computed from those records for a
given date, so a late-arriving issue can never leave a stale "active" behind.
"""
import argparse, json, os, re, sys
from collections import defaultdict

DIAC = re.compile(r"[ً-ْٰـ]")
key = lambda t: DIAC.sub("", t)

# ------------------------------------------------------------------ vocab
FR_M = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
AR_M = {"يناير": 1, "جانفي": 1, "فبراير": 2, "فيفري": 2, "مارس": 3, "أبريل": 4, "أفريل": 4, "مايو": 5, "ماي": 5,
        "يونيو": 6, "جوان": 6, "يوليو": 7, "جويلية": 7, "غشت": 8, "أوت": 8, "سبتمبر": 9, "أكتوبر": 10,
        "نوفمبر": 11, "ديسمبر": 12}
TYPES_FR = [("loi organique", "loi-organique"), ("loi", "loi"), ("ordonnance", "ordonnance"),
            ("décret législatif", "decret-legislatif"), ("décret présidentiel", "decret-presidentiel"),
            ("décret exécutif", "decret-executif"), ("décret", "decret"),
            ("arrêté interministériel", "arrete-interministeriel"), ("arrêté", "arrete"),
            ("décision", "decision"), ("règlement", "reglement")]
TYPES_AR = [("القانون العضوي", "loi-organique"), ("قانون عضوي", "loi-organique"), ("القانون", "loi"), ("قانون", "loi"),
            ("الأمر", "ordonnance"), ("أمر", "ordonnance"), ("المرسوم التشريعي", "decret-legislatif"),
            ("المرسوم الرئاسي", "decret-presidentiel"), ("مرسوم رئاسي", "decret-presidentiel"),
            ("المرسوم التنفيذي", "decret-executif"), ("مرسوم تنفيذي", "decret-executif"),
            ("المرسوم", "decret"), ("مرسوم", "decret"),
            ("القرار الوزاري المشترك", "arrete-interministeriel"), ("قرار وزاري مشترك", "arrete-interministeriel"),
            ("القرار", "arrete"), ("قرار", "arrete"), ("المقرر", "decision"), ("مقرر", "decision"),
            ("النظام", "reglement"), ("نظام", "reglement")]
T_FR = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a, _ in TYPES_FR)
T_AR = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a, _ in TYPES_AR)
CODE = {re.sub(r"\s+", " ", a): c for a, c in TYPES_FR + TYPES_AR}

GREG_FR = r"(\d{1,2}|1er)\s+(" + "|".join(FR_M) + r")\s+(\d{4})"
GREG_AR = r"(\d{1,2}|أول)\s+(" + "|".join(AR_M) + r")\s+سنة\s+(\d{4})"
# "décret exécutif n° 16-176 du 9 Ramadhan 1437 correspondant au 14 juin 2016"
REF_FR = re.compile(r"\b(" + T_FR + r")s?\s+(?:n°\s*(\d{2,4})\s*[-–]\s*(\d{1,3})\s+)?du\s+"
                    r"(?:" + GREG_FR + r"|[^;,.]{3,40}?\s+correspondant\s+au\s+" + GREG_FR + r")", re.I)
REF_AR = re.compile(r"(" + T_AR + r")\s+(?:رقم\s+(\d{2,4})\s*[-–]\s*(\d{1,3})\s+)?(?:ال)?مؤر\s*خ\s*ة?\s+في\s+"
                    r"(?:" + GREG_AR + r"|[^،؛.]{3,45}?\s+الموافق\s+" + GREG_AR + r")")
SHORT_FR = re.compile(r"\b(" + T_FR + r")\s+n°\s*(\d{2,4})\s*[-–]\s*(\d{1,3})", re.I)   # "la loi n° 98-06"
SHORT_AR = re.compile(r"(" + T_AR + r")\s+رقم\s+(\d{2,4})\s*[-–]\s*(\d{1,3})")

ARTS_FR = re.compile(r"\barticles?\s+((?:\d+|1er)(?:\s*(?:bis|ter|quater))?(?:\s*(?:,|et|à)\s*(?:\d+|1er)(?:\s*(?:bis|ter|quater))?)*)", re.I)
ARTS_AR = re.compile(r"(?:المادتين|المادتان|المواد|المادة)\s+((?:\d+|الأولى)(?:\s*مكرر\s*\d*)?(?:\s*(?:،|و|إلى)\s*(?:\d+)(?:\s*مكرر\s*\d*)?)*)")

ACT = {  # action -> (french, arabic); matched in the sentence that carries a reference
    "repeals":    (r"\b(sont|est|seront|sera)\s+abrog|\babroge(nt)?\b|portant\s+abrogation",
                   r"تلغى|يلغى|تلغي|يلغي|ملغاة|يتضمن\s+إلغاء|المتضمن\s+إلغاء"),
    "replaces":   (r"\b(sont|est)\s+remplac|\bremplace(nt)?\b",
                   r"تعوض|يعوض|تستبدل|يستبدل"),
    "amends":     (r"\b(sont|est)\s+modifi|\bmodifiant\b|\bmodifie(nt)?\b",
                   r"تعدل|يعدل|تعد\s*ل|يعد\s*ل"),
    "completes":  (r"\b(sont|est)\s+complét|\bcomplétant\b|\bcomplète(nt)?\b",
                   r"تتمم|يتمم|تتم\s*م|يتم\s*م"),
    "implements": (r"\ben\s+application\s+d", r"تطبيقا\s+ل"),
    "corrects":   (r"\brectificatif\b", r"استدراك"),
}
ALREADY = (re.compile(r"^\s*,?\s*(modifi|complét)", re.I), re.compile(r"^\s*،?\s*(المعدل|المتمم|المعد\s*ل)"))
EFFECT = (re.compile(r"(prend(ra|ront)?\s+effet|entre(ra|ront)?\s+en\s+vigueur|produit\s+ses\s+effets|"
                     r"applicables?\s+à\s+compter)[^.;]{0,80}?" + GREG_FR, re.I),
          re.compile(r"(يسري\s+مفعول|تسري|يبدأ\s+سريان|يدخل\s+حيز\s+التنفيذ)[^.؛]{0,80}?" + GREG_AR))
SAVING = (re.compile(r"(demeurent|restent|reste|demeure)\s+(en\s+vigueur|applicables?)|continuent\s+(à|de)\s+produire", re.I),
          re.compile(r"تبقى\s+(سارية|نافذة)|يبقى\s+(ساري|نافذ)|تظل\s+سارية"))
CONTRARY = (re.compile(r"toutes?\s+(les\s+)?dispositions?\s+contraires?", re.I),
            re.compile(r"(كل|جميع)\s+الأحكام\s+المخالفة"))
EXCEPT = (re.compile(r"à\s+l['’]exception|\bsauf\b|\bexcepté|ne\s+s['’]appliquent?\s+pas|sous\s+réserve|par\s+dérogation|nonobstant", re.I),
          re.compile(r"باستثناء|ما\s+عدا|لا\s+تطبق|لا\s+تسري|مع\s+مراعاة|بغض\s+النظر|استثناء"))


SAME = re.compile(r"susvisé|précité|du\s+même|de\s+la\s+même|المذكور|نفسه|نفسها", re.I)


def iso(d, m, y, lang):
    day = 1 if not str(d).isdigit() else int(d)
    mon = FR_M.index(m.lower()) + 1 if lang == "fr" else AR_M[m]
    return f"{int(y):04d}-{mon:02d}-{day:02d}"


def make_key(type_code, number, date):
    """loi/98-06 when numbered; arrete/2013-11-17 (weaker, by date) when not."""
    if number:
        a, b = number.split("-")
        return f"{type_code}/{int(a):02d}-{int(b):02d}", True
    return f"{type_code}/{date}", False


def find_refs(text, lang):
    """Every legal text cited in `text`: [(start, end, key, exact, already_amended)]."""
    out, seen = [], []
    rx, short = (REF_FR, SHORT_FR) if lang == "fr" else (REF_AR, SHORT_AR)
    for m in rx.finditer(text):
        g = m.groups()
        d = g[3:6] if g[3] else g[6:9]
        code = CODE[re.sub(r"\s+", " ", g[0].lower() if lang == "fr" else g[0])]
        k, exact = make_key(code, f"{g[1]}-{g[2]}" if g[1] else None, iso(*d, lang))
        tail = text[m.end():m.end() + 40]
        out.append((m.start(), m.end(), k, exact, bool(ALREADY[lang == "ar"].match(tail))))
        seen.append((m.start(), m.end()))
    for m in short.finditer(text):                      # "la loi n° 98-06 susvisée"
        if any(a <= m.start() < b for a, b in seen):
            continue
        code = CODE[re.sub(r"\s+", " ", m.group(1).lower() if lang == "fr" else m.group(1))]
        k, _ = make_key(code, f"{m.group(2)}-{m.group(3)}", None)
        out.append((m.start(), m.end(), k, True, False))
    return sorted(out)


def articles_in(span, lang):
    ms = list((ARTS_FR if lang == "fr" else ARTS_AR).finditer(span))
    if not ms:
        return []
    m = ms[-1]                                   # the one nearest to the cited text
    s = m.group(1).replace("الأولى", "1").replace("1er", "1")
    rng = re.search(r"(\d+)\s*(?:à|إلى)\s*(\d+)", s)
    if rng and int(rng.group(2)) - int(rng.group(1)) < 200:
        return [str(i) for i in range(int(rng.group(1)), int(rng.group(2)) + 1)]
    out = []
    for a in re.finditer(r"(\d+)\s*(bis|ter|quater|مكرر)?\s*(\d+)?", s):
        suf = {"مكرر": "bis"}.get(a.group(2), a.group(2) or "")
        out.append(a.group(1) + suf + (a.group(3) or "" if suf else ""))
    return out


def sentences(text, lang):
    """Split at sentence ends, but never inside « quoted new wording »."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "«": depth += 1
        elif ch == "»": depth = max(0, depth - 1)
        elif ch in ".؛;" and depth == 0 and text[i + 1:i + 2] in ("", " "):
            if i > 0 and text[i - 1].isdigit() and text[i + 1:i + 3].strip()[:1].islower():
                continue
            out.append((start, text[start:i + 1])); start = i + 1
    out.append((start, text[start:]))
    return out


def actions_in(text, lang, default_target=None):
    """Explicit acts in one chunk. Only the part outside « » is read: quoted
    wording is the new text of the target, not an act of this text."""
    acts = []
    col = 0 if lang == "fr" else 1
    for off, sent in sentences(text, lang):
        head = sent.split("«")[0]
        k = key(head)
        refs = find_refs(k, lang)
        for name, pats in ACT.items():
            m = re.search(pats[col], k, re.I)
            if not m:
                continue
            if name in ("amends", "completes") and refs:
                # "loi n° 98-06, modifiée et complétée, fixant…" describes the cited law;
                # it is not an act of this text unless the verb stands elsewhere too
                k2 = k
                for a, b, *_ in refs:
                    k2 = k2[:b] + re.sub(r"^(\s*[,،]?\s*)(modifi\w+|complét\w+|المعدل\w*|المتمم\w*|و)(\s*(et|و)?\s*(complét\w+|المتمم\w*))?",
                                         lambda x: " " * len(x.group()), k2[b:b + 60], flags=re.I) + k2[b + 60:]
                if not re.search(pats[col], k2, re.I):
                    continue
            target = None
            if name == "implements":
                after = [r for r in refs if r[0] >= m.start()]
                target = after[0] if after else None
            else:
                before = [r for r in refs if r[0] < m.start()]
                target = (before[-1] if before else (refs[0] if refs else None))
            if (target is None and default_target and name in ("amends", "completes", "repeals")
                    and SAME.search(k)):         # "du même décret", "susvisé": the text named in the title
                target = (len(k), len(k), default_target, True, False)
            if target is None:
                continue
            span = k[:target[0]] if name != "implements" else k[m.start():target[0]]
            span = re.sub(r"^\s*(Art(icle)?\.?\s*(\d+|1er)[^—–-]{0,12}[—–-]|ال\s*مادة\s+(الأولى|\d+)\s*:)", "", span, flags=re.I)
            arts = articles_in(span[-160:], lang)
            act = dict(action=name, target_key=target[2], target_exact=target[3],
                       target_articles=arts, scope="articles" if arts else "text")
            d = re.search((r"à\s+compter\s+du\s+" + GREG_FR) if lang == "fr" else (r"ابتداء\s+من\s+" + GREG_AR), k, re.I)
            if d:
                act["effective"] = iso(*d.groups(), lang)     # the act states its own date
            acts.append(act)
    # same target + same articles: keep one row per action
    uniq = {(a["action"], a["target_key"], tuple(a["target_articles"])): a for a in acts}
    return list(uniq.values())


# ------------------------------------------------------------------ build
def build(chunk_files, out_dir):
    texts, relations = {}, []
    for path in chunk_files:
        chunks = [json.loads(l) for l in open(path, encoding="utf-8")]
        if not chunks:
            continue
        lang = chunks[0]["lang"]
        col = 0 if lang == "fr" else 1
        by_text = defaultdict(list)
        for c in chunks:
            by_text[c["text_id"]].append(c)
        enriched = []
        for tid, cs in by_text.items():
            c0 = cs[0]
            title = key(c0["text_title"])
            mdate = re.search(GREG_FR if lang == "fr" else GREG_AR, title, re.I)
            tdate = iso(*mdate.groups(), lang) if mdate else None
            tcode = CODE.get(re.sub(r"\s+", " ", re.sub(r"s\b", "", c0["text_type"].lower()) if lang == "fr" else c0["text_type"]), "autre")
            num = c0["text_number"] if c0["text_number"] and re.fullmatch(r"\d+-\d+", c0["text_number"]) else None
            tkey, exact = make_key(tcode, num, tdate)
            # what the title says the text does: "modifiant et complétant le décret n° 87-21 …"
            trefs = [r for r in find_refs(title, lang) if r[2] != tkey]
            title_acts = [n for n, pats in ACT.items() if n != "implements" and re.search(pats[col], title, re.I)]
            default_target = trefs[0][2] if trefs and title_acts else None
            eff, eff_basis = c0["issue_date"], "publication"       # default: the date of the issue
            saving = contrary = False
            for c in cs:
                body = key(c["text"])
                refs = find_refs(body, lang)
                acts = actions_in(c["text"], lang, default_target) if c["kind"] == "article" else []
                m = EFFECT[col].search(body)
                if m and c["kind"] == "article":
                    eff, eff_basis = iso(*m.groups()[-3:], lang), "explicit:" + c["id"]
                flags = [f for f, rx in (("exception", EXCEPT), ("saving_clause", SAVING), ("contrary_repeal", CONTRARY))
                         if rx[col].search(body)]
                saving |= "saving_clause" in flags; contrary |= "contrary_repeal" in flags
                for a in acts:
                    relations.append(dict(source_key=tkey, source_exact=exact, source_text_id=tid,
                                          source_article=c.get("article"), evidence_chunk=c["id"], lang=lang,
                                          published=c0["issue_date"], **a))
                enriched.append(dict(c, text_key=tkey, text_key_exact=exact, text_date=tdate,
                                     refs=sorted({r[2] for r in refs if r[2] != tkey}),
                                     acts=acts, flags=flags))
            row = texts.setdefault(tkey, dict(text_key=tkey, key_exact=exact, type=tcode, number=num,
                                              text_date=tdate, published=c0["issue_date"],
                                              issue=f"{c0['issue_year']}-{c0['issue_no']:03d}", text_ids={},
                                              titles={}, title_acts=title_acts, title_target=default_target))
            row["text_ids"][lang] = tid; row["titles"][lang] = c0["text_title"][:300]
            row.update(effective_date=eff, effective_basis=eff_basis,
                       has_saving_clause=saving, has_contrary_repeal=contrary)
        for r in relations:                                  # effective date of an act = that of its source
            if "effective" not in r and r["source_key"] in texts:
                r["effective"] = texts[r["source_key"]]["effective_date"]
        base = os.path.basename(path).replace(".jsonl", "")
        with open(os.path.join(out_dir, base + ".enriched.jsonl"), "w", encoding="utf-8") as f:
            for c in enriched:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    # the same act read in French and in Arabic is one relation with two evidence chunks
    merged = {}
    for r in relations:
        k = (r["source_key"], r["source_article"], r["action"], r["target_key"], tuple(r["target_articles"]))
        m = merged.setdefault(k, dict(r, evidence={}))
        m["evidence"][r["lang"]] = r["evidence_chunk"]
    rel = []
    for m in merged.values():
        m.pop("evidence_chunk"); m.pop("lang"); rel.append(m)
    with open(os.path.join(out_dir, "texts.jsonl"), "w", encoding="utf-8") as f:
        for t in texts.values():
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "relations.jsonl"), "w", encoding="utf-8") as f:
        for r in rel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return texts, rel


# ------------------------------------------------------------------ status
COVERAGE_START = "2020-01-01"


def norm_art(a):
    return re.sub(r"[^0-9a-z]", "", str(a).lower().replace("1er", "1")) if a is not None else None


_CACHE = {}


def _load(out_dir):
    """Read texts.jsonl and relations.jsonl once; reload only if they change on disk."""
    tp, rp = os.path.join(out_dir, "texts.jsonl"), os.path.join(out_dir, "relations.jsonl")
    stamp = (os.path.getmtime(tp), os.path.getmtime(rp))
    if _CACHE.get(out_dir, (None,))[0] != stamp:
        texts = {t["text_key"]: t for t in map(json.loads, open(tp, encoding="utf-8"))}
        rels = [json.loads(l) for l in open(rp, encoding="utf-8")]
        _CACHE[out_dir] = (stamp, texts, rels)
    return _CACHE[out_dir][1], _CACHE[out_dir][2]


_ISO = re.compile(r"(19|20)\d\d-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])")
_ISSUE_YEAR = re.compile(r"(?:^|-)((?:19|20)\d{2})-\d{3}(?:-|$)")


def _plausible(d):
    """True for a real ISO date. Many Arabic issues of 2020-2024 give None (cover date not read)
    or digits in reverse order (0202-05-51): neither can be compared with a date."""
    return isinstance(d, str) and _ISO.fullmatch(d) is not None


COVERAGE_END = "2026-11-30"          # the chunker keeps nothing published after this date


def _year_end(ref):
    """Last day of the issue year in a text id (JO-AR-2020-001-T01) or an issue (2020-001), and never
    after the end of the collection: the latest that text can have been published. None if no year."""
    m = _ISSUE_YEAR.search(ref or "")
    return min(f"{m.group(1)}-12-31", COVERAGE_END) if m else None


def get_legal_status(out_dir, text_key, article=None, as_of="2026-11-30"):
    """Status of a text (or one article) on a date, from recorded relations only."""
    texts, rels = _load(out_dir)
    art = norm_art(article)
    t = texts.get(text_key)

    def when(r):
        """Date a recorded change counts from: its own date, else the date of the text that makes it
        (the French edition usually has it), else the end of that issue's year. A change that cannot
        be dated at all is counted as already made: the collection stops at the reference date."""
        for d in (r.get("effective"), r.get("published"), texts.get(r["source_key"], {}).get("effective_date")):
            if _plausible(d):
                return d
        return _year_end(r.get("source_text_id")) or ""

    hits, pending = [], []
    for r in rels:
        if r["target_key"] != text_key or r["action"] == "implements":
            continue
        whole = r["scope"] == "text"
        if art and not whole and art not in [norm_art(x) for x in r["target_articles"]]:
            continue
        (hits if when(r) <= as_of else pending).append(r)
    hits.sort(key=when)
    notes = []
    t_from = None
    if t:
        t_from = t["effective_date"] if _plausible(t["effective_date"]) else (_year_end(t.get("issue")) or "")
    if t and t_from > as_of:
        status = "not_yet_effective"
    elif any(r["action"] == "repeals" and r["scope"] == "text" for r in hits):
        status = "repealed"
    elif any(r["action"] == "repeals" for r in hits):
        status = "repealed" if art else "partially_repealed"
    elif any(r["action"] in ("amends", "completes", "replaces", "corrects") for r in hits):
        status = "amended"
    elif t:
        status = "no_change_recorded"
    else:
        status = "unknown"
    if not t:
        notes.append("Text is not in the collection (published before 2020, or not ingested): "
                     "changes made before 2020 are not visible here.")
    elif status == "no_change_recorded":
        notes.append("No amendment or repeal found in the collection up to this date. "
                     "This is not proof that the text is still in force.")
    if pending:
        notes.append(f"{len(pending)} change(s) published but not yet effective on {as_of}.")
    src = {r["source_key"] for r in hits}
    if any(texts.get(s, {}).get("has_saving_clause") for s in src):
        notes.append("The changing text has a transitional clause (some provisions stay in force): read it.")
    if status == "repealed" and not art and any(r["scope"] == "text" for r in hits):
        notes.append("Implementing texts of a repealed law often remain in force until replaced.")
    if (t and not _plausible(t["effective_date"])) or any(not _plausible(r.get("effective")) for r in hits + pending):
        notes.append("A date could not be read from the gazette for this text or for a text that changes it: "
                     "it is placed at the end of its issue's year (at most the collection's last day), "
                     "so dates and order here are approximate.")
    shown = lambda d: d if _plausible(d) else None            # never hand an unreadable date on
    return dict(text_key=text_key, article=article, as_of=as_of, status=status,
                in_collection=bool(t), effective_from=t and shown(t["effective_date"]),
                changes=[dict(action=r["action"], by=r["source_key"], by_article=r["source_article"],
                              articles=r["target_articles"], effective=shown(r.get("effective")),
                              evidence=r["evidence"]) for r in hits],
                pending=[dict(action=r["action"], by=r["source_key"], effective=shown(r.get("effective")),
                              evidence=r["evidence"]) for r in pending],
                implemented_by=sorted({r["source_key"] for r in rels
                                       if r["target_key"] == text_key and r["action"] == "implements"}),
                notes=notes)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("chunks", nargs="+"); b.add_argument("--out", required=True)
    s = sub.add_parser("status"); s.add_argument("out"); s.add_argument("text_key")
    s.add_argument("--article"); s.add_argument("--as-of", default="2026-11-30")
    a = ap.parse_args()
    if a.cmd == "build":
        os.makedirs(a.out, exist_ok=True)
        texts, rel = build(a.chunks, a.out)
        from collections import Counter
        print(f"{len(texts)} texts, {len(rel)} relations", dict(Counter(r["action"] for r in rel)), file=sys.stderr)
    else:
        print(json.dumps(get_legal_status(a.out, a.text_key, a.article, a.as_of), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
