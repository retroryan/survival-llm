"""Phases 1 and 2 of the topic map, put together: read the walk (graph_links.py), pick the topics, type edges from
infoboxes and section headings (graph_schema.py's tables), find mentions in the sources without links, and write
<library>/graph/:

  topics.sqlite          topics, names and aliases, typed edges with their evidence, LINKS_TO top 20
  topics.rl              the typed edges again as a Relate graph (when relate-db is installed), for traversal
  mentions.u32/.off      per topic, the passages that mention it, strongest first (capped)
  doc_topics.u32/.off    per doc, its topics, strongest first
  meta.json              the library check (passage count and max id, as vectors.py does) and counts

No model is called anywhere (relate.md, "no model calls are approved").
"""
import gzip
import json
import math
import os
import functools
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_library as bl  # noqa: E402
from graph_schema import (fingerprint, MEDIA, QUERY_WORDS, ALIAS_HEADINGS, CONDITION_FIELDS, FOCUS_SOURCES, GENERIC_TOPICS, INFOBOX,
                          MEDICINE_FIELDS, NEGATED, SAME_TOPIC,  # noqa: E402
                          MEDICINE_HEADINGS, REVIEWED, SYMMETRIC, TEXT_HEADINGS, WIKI_HEADINGS, WIKI_SOURCES, base,
                          heading_rule, norm)

VERSION = 1
INLINKS = 20          # a Wikipedia article is a topic when this many articles link to it (or a focus wiki does)
LINKS_KEPT = 20       # LINKS_TO edges kept per topic
MENTIONS_KEPT = 500   # passages kept per topic
HUB_TOPICS = 150      # a doc naming more topics than this is an index page: its mentions aren't kept
DOC_TOPICS = 5        # topics kept per doc
GENERIC_DF = 0.02     # a name found in more than this share of the scanned passages is too common to count
TAG_MIN = 3           # a Stack Exchange tag on at least this many questions becomes a topic
HOME_ORDER = ["wikimed", "wikipedia", "medlineplus", "wikem", "nhs-medicines", "appropedia", "energypedia",
              "wikiciv", "gardenology"]
STOP = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "search.py")).read()
           .split('STOPWORDS = set("""', 1)[1].split('"""', 1)[0].split())
DRUG_PAIR_NO = {"SIDE_EFFECT_OF", "TREATED_BY", "CAUSES", "SYMPTOM_OF", "RISK_FOR", "COMPLICATION_OF", "PREVENTS"}
BULLET = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+(.+)$")
ITEM_END = re.compile(r"\s[(\[]|[,:;.]\s|\s[-–—]\s|\s(?:or|and)\s")
# The NHS medicine pages have no links to check a name against, and their side effect and interaction lists name
# one thing per bullet: there a name in a bullet is enough. Elsewhere bullets are advice ("avoid alcohol").
BULLET_TRUSTED = {"nhs-medicines"}
BULLET_RELATIONS = {"SIDE_EFFECT_OF", "INTERACTS_WITH"}
NOT_TOPIC = re.compile(r"^(list of|lists of|index of|outline of|glossary of|timeline of|drugs beginning with"
                       r"|medical encyclopedia)\b|\(disambiguation\)$|^\.", re.I)


def log(msg):
    print(f"  {msg}", flush=True)


def _accents():
    table = {}
    for c in range(0xC0, 0x250):
        d = unicodedata.normalize("NFKD", chr(c))
        b = "".join(x for x in d if not unicodedata.combining(x))
        if b != chr(c):
            table[c] = b
    return table


ACCENTS = _accents()
NONWORD = re.compile(r"[\W_]+")


def text_norm(s):
    """The fast version of graph_schema.norm for passage text: the same words, one space apart."""
    return NONWORD.sub(" ", s.lower().translate(ACCENTS))




def longest_hits(auto, name_list, text):
    """The names auto finds in text, leaving out any found inside a longer one: "fusidic acid" is Fusidic acid, not
    Acid as well; "hepatitis c" is not Hepatitis."""
    spans = sorted(((end - len(name_list[v][0]) - 1, end, v) for end, v in auto.iter(text)),
                   key=lambda x: (x[0], x[0] - x[1]))
    out, reach = [], -1
    for start, end, v in spans:
        if end > reach:
            out.append(v)
            reach = end
    return out


def find_names(auto, name_list, text, upper=()):
    """The names in raw text, longest first at each place, never across a comma or semicolon: "Acetaminophen,
    Dextromethorphan, Pseudoephedrine" is three medicines, not the Acetaminophen/dextromethorphan product. Names in
    upper (acronyms such as REST, AIDS) count only where the text spells them in capitals (anywhere between the same
    commas: "hearing aids and HIV/AIDS" still finds AIDS)."""
    out = []
    for piece in re.split(r"[,;]", text):
        if piece.strip():
            for v in longest_hits(auto, name_list, " " + text_norm(piece) + " "):
                if v not in upper or written_upper(name_list[v][0], piece):
                    out.append(v)
    return out


def is_acronym(title):
    """REST, AIDS, CYP3A4, COVID-19: a title in capitals (two letters or more)."""
    return len(re.sub(r"[^A-Za-z]", "", title)) >= 2 and title == title.upper()


@functools.lru_cache(maxsize=65536)
def _upper_pattern(name):
    return re.compile(r"(?<![A-Za-z0-9])" + r"\W+".join(re.escape(w) for w in name.split()) + r"s?(?![A-Za-z0-9])",
                      re.I)


def written_upper(name, raw):
    """Whether raw text spells the normalized name as an acronym, two capitals or more: "HIV/AIDS", "NSAIDs", "hCG",
    not "hearing aids", "Rest" or "Fits"."""
    return any(sum(c.isupper() for c in m.group()) >= 2 for m in _upper_pattern(name).finditer(raw))


def plain_redirect(title):
    """A redirect title that is a plain name: not ".run" (Linux), "Drink!" (a game) or "ReST" and "HeAT" (spelled
    oddly on purpose)."""
    if not title[:1].isalnum() or title[-1:] in "!?.":
        return False
    return not (" " not in title and len(title) <= 6 and re.search(r"[a-z][A-Z]", title))

NUMBER = re.compile(r"[\d.,]+( \((the )?number\))?")
# counting words name no topic: "one or more lumps", "two or more antibiotics"
NUMBER_WORDS = set("""zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
    seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion
    first second third fourth fifth sixth seventh eighth ninth tenth once twice both several many few single double
    triple half dozen""".split())


def matcher_rows(name_rows, tnames):
    """The (name, topic, how) rows text matching may use, best first: titles, then bare titles, then redirects. A
    film or song's bare title ("transplant" from "Transplant (TV series)") never stands for it, and its full title
    comes after everything else; a bare title several articles share ("mental", "run") is a guess unless a title or
    redirect claims it."""
    media = {tid for tid, t in enumerate(tnames) if t and MEDIA.search(t)}
    numbers = {tid for tid, t in enumerate(tnames) if t and NUMBER.fullmatch(t)}  # "one or more lumps" isn't 1
    name_rows = [r for r in name_rows if r[1] not in numbers and r[0] not in NUMBER_WORDS]
    rows = sorted(name_rows, key=lambda r: (r[1] in media, r[2]))
    bare = defaultdict(set)
    for n, tid, how in rows:
        if how == 1 and tid not in media:
            bare[n].add(tid)
    return [r for r in rows if not (r[1] in media and r[2] or r[2] == 1 and len(bare[r[0]]) > 1)]

class Loader:
    def __init__(self, lib, work, only=None):
        self.generic = set()  # general topics (GENERIC_TOPICS), set by finish_edges
        self.lib, self.work, self.only = lib, work, only
        self.db = sqlite3.connect(f"file:{os.path.join(lib, 'index.sqlite')}?mode=ro", uri=True)
        import graph_links
        self.first, self.npass = graph_links.doc_index(self.db, work)
        self.first, self.npass = np.asarray(self.first), np.asarray(self.npass)

    # ---------- 1. docs and urls ----------

    def read_docs(self):
        t = time.time()
        self.src_keys = {}
        for sid, key in self.db.execute("SELECT id, key FROM sources WHERE done=1"):
            self.src_keys[sid] = key
        (max_doc,) = self.db.execute("SELECT MAX(id) FROM docs").fetchone()
        self.max_doc = max_doc
        self.doc_src = np.full(max_doc + 1, -1, np.int16)
        self.key_ix = {k: i for i, k in enumerate(sorted(self.src_keys.values()))}
        self.keys = sorted(self.src_keys.values())
        self.titles, self.urls = {}, {}
        wiki_ids = {sid for sid, k in self.src_keys.items() if k in WIKI_SOURCES}
        keep = wiki_ids | {sid for sid, k in self.src_keys.items() if k in FOCUS_SOURCES or k in
                           ("medlineplus", "nhs-medicines")}
        self.url_doc = {}
        cur = self.db.execute("SELECT id, source_id, title, url FROM docs")
        while True:
            rows = cur.fetchmany(200_000)
            if not rows:
                break
            for did, sid, title, url in rows:
                if sid not in self.src_keys:
                    continue
                self.doc_src[did] = self.key_ix[self.src_keys[sid]]
                if sid in keep:
                    self.titles[did] = title
                    self.urls[did] = url
                if sid in wiki_ids and url:
                    self.url_doc[url] = did
        log(f"{len(self.doc_src):,} doc slots, {len(self.titles):,} candidate topic docs, "
            f"{len(self.url_doc):,} wiki urls ({time.time() - t:.0f} s)")

    def key_of(self, did):
        i = self.doc_src[did]
        return self.keys[i] if i >= 0 else None

    def files(self, kind):
        out = []
        for key in self.keys:
            if self.only and key not in self.only:
                continue
            p = os.path.join(self.work, f"links-{key}.{kind}.jsonl.gz")
            if os.path.exists(p):
                out.append((key, p))
        return out

    def prefix(self, key):
        for _p, (k, _l, _t, _kind, url_prefix) in bl.ZIM_SOURCES.items():
            if k == key:
                return url_prefix or ""
        return ""

    def read_redirects(self):
        """Redirect url -> doc id, followed through chains."""
        t = time.time()
        raw, self.redirect_titles, self.redirect_name = {}, defaultdict(list), {}
        for key, path in self.files("redirects"):
            pre = self.prefix(key)
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    src_path, title, target = json.loads(line)
                    raw[pre + src_path] = (pre + target, title)
        n = 0
        for url, (target, title) in raw.items():
            for _ in range(4):
                if target in self.url_doc:
                    break
                nxt = raw.get(target)
                if not nxt:
                    break
                target = nxt[0]
            did = self.url_doc.get(target)
            if did is not None:
                self.url_doc.setdefault(url, did)
                self.redirect_titles[did].append(title)
                self.redirect_name.setdefault(norm(title), did)
                n += 1
        log(f"{n:,} redirects resolved ({time.time() - t:.0f} s)")

    # ---------- 2. the wiki articles: links, infoboxes, sections ----------

    def read_articles(self):
        t = time.time()
        src, dst, pid, flag = [], [], [], []
        self.ib_kind = {}          # doc -> "Condition" | "Medicine" from its own infobox
        self.cands = []            # typed edge candidates: (page doc, rel, end, target doc, passage, how, section)
        self.tags = defaultdict(list)
        n_docs = 0
        for key, path in self.files("articles"):
            pre = self.prefix(key)
            focus = key in FOCUS_SOURCES
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    did = r["doc"]
                    if "tags" in r:
                        self.tags[did] = r["tags"]
                        continue
                    n_docs += 1
                    first = int(self.first[did])
                    kind = None
                    fields = {row[0] for row in r["ib"]}
                    if fields & MEDICINE_FIELDS:
                        kind = "Medicine"
                    elif fields & CONDITION_FIELDS:
                        kind = "Condition"
                    if kind:
                        self.ib_kind[did] = kind
                    lead_pid = {}
                    a_src, a_dst, a_pid, a_flag = [], [], [], []
                    typed = focus or kind is not None
                    for target, pidx, sec in r["links"]:
                        tdoc = self.url_doc.get(pre + target)
                        if tdoc is None or tdoc == did:
                            continue
                        p = first + pidx if pidx >= 0 else -1
                        a_src.append(did)
                        a_dst.append(tdoc)
                        a_pid.append(p)
                        a_flag.append(1 if sec == 0 else 0)
                        if sec == 0:
                            lead_pid.setdefault(tdoc, p)
                        if typed and sec:
                            label = r["secs"][sec]
                            h2, _, h3 = label.partition(" / ")
                            rule = None
                            for h in ((h3, h2) if h3 else (h2,)):
                                rule = heading_rule(WIKI_HEADINGS, h) or (
                                    heading_rule(MEDICINE_HEADINGS, h) if kind == "Medicine" else None)
                                if rule:
                                    break
                            if rule:
                                self.cands.append((did, rule[0], rule[1], tdoc, p, "section", label))
                    for field, targets, _text in r["ib"]:
                        rule = INFOBOX.get(field)
                        if not rule:
                            continue
                        for target in targets:
                            tdoc = self.url_doc.get(pre + target)
                            if tdoc is None or tdoc == did:
                                continue
                            self.cands.append((did, rule[0], rule[1], tdoc, lead_pid.get(tdoc, first), "infobox",
                                               field))
                    src += a_src
                    dst += a_dst
                    pid += a_pid
                    flag += a_flag
        self.l_src = np.array(src, np.int32)
        self.l_dst = np.array(dst, np.int32)
        self.l_pid = np.array(pid, np.int32)
        self.l_lead = np.array(flag, np.int8)
        del src, dst, pid, flag
        log(f"{n_docs:,} articles, {len(self.l_src):,} resolved links, {len(self.cands):,} typed candidates, "
            f"{len(self.tags):,} tagged questions ({time.time() - t:.0f} s)")

    # ---------- 3. topics ----------

    def pick_topics(self):
        t = time.time()
        wikipedia = self.key_ix.get("wikipedia", -99)
        inl = np.bincount(np.unique(self.l_dst.astype(np.int64) * (self.max_doc + 1) + self.l_src) //
                          (self.max_doc + 1), minlength=self.max_doc + 1) if len(self.l_src) else \
            np.zeros(self.max_doc + 1, np.int64)
        self.doc_inlinks = inl
        is_focus = np.isin(self.doc_src, [self.key_ix[k] for k in FOCUS_SOURCES if k in self.key_ix])
        from_focus = np.zeros(self.max_doc + 1, bool)
        if len(self.l_src):
            from_focus[self.l_dst[is_focus[self.l_src]]] = True
        typed_docs = {c[3] for c in self.cands} | {c[0] for c in self.cands}
        chosen = []
        wiki_names = {norm(t) for d, t in self.titles.items() if self.key_of(d) in WIKI_SOURCES}
        for did, title in self.titles.items():
            key = self.key_of(did)
            if NOT_TOPIC.search(title or ""):
                continue
            if self.doc_src[did] == wikipedia:
                if not (inl[did] >= INLINKS or from_focus[did] or did in typed_docs or did in self.ib_kind):
                    continue
            elif key == "medlineplus":
                url = self.urls.get(did) or ""
                if not re.search(r"medlineplus\.gov/([a-z0-9]+\.html|ency/article/|druginfo/meds/)", url):
                    continue
            elif key == "nhs-medicines":
                url = self.urls.get(did) or ""
                if not re.fullmatch(r"https://www\.nhs\.uk/medicines/[^/]+/", url):
                    continue
                title = title.split(":", 1)[0]
                plain = re.sub(r" for (adults|children)$", "", title, flags=re.I)
                if plain != title and (norm(plain) in wiki_names or norm(plain) in self.redirect_name):
                    title = plain  # "Ibuprofen for adults" and "for children" are both Ibuprofen
            chosen.append((did, title))
        # one topic per normalized title; its home article from the most trusted source
        order = {k: i for i, k in enumerate(HOME_ORDER)}
        # "Acid" and "ACID" (the database term) are one name: the plain word is the topic, the acronym joins it
        chosen.sort(key=lambda x: (order.get(self.key_of(x[0]), 99), (x[1] or "").isupper(), x[0]))
        self.topic_of_name, self.tnames, self.home, self.tkind = {}, [None], [0], [None]
        self.doc_topic = np.zeros(self.max_doc + 1, np.int32)
        for did, title in chosen:
            n = norm(title)
            if not n:
                continue
            tid = self.topic_of_name.get(n)
            if tid is None and self.key_of(did) not in WIKI_SOURCES:
                # "Giardia infection" (MedlinePlus) is a redirect to Giardiasis (WikiMed): the same topic
                rd = self.redirect_name.get(n)
                tid = int(self.doc_topic[rd]) if rd is not None and self.doc_topic[rd] else None
                if tid is None and SAME_TOPIC.get(n) in self.topic_of_name:
                    tid = self.topic_of_name[n] = self.topic_of_name[SAME_TOPIC[n]]
            if tid is None:
                tid = len(self.tnames)
                self.topic_of_name[n] = tid
                self.tnames.append(title)
                self.home.append(did)
                self.tkind.append(None)
            self.doc_topic[did] = tid
        # NHS sub-pages ("How and when to take amitriptyline") belong to their medicine's topic
        nhs = self.key_ix.get("nhs-medicines")
        if nhs is not None:
            slug_topic = {}
            for did, url in self.urls.items():
                if self.doc_src[did] == nhs and self.doc_topic[did]:
                    m = re.match(r"https://www\.nhs\.uk/medicines/([^/]+)/", url or "")
                    if m:
                        slug_topic[m.group(1)] = self.doc_topic[did]
            for (did,) in self.db.execute("SELECT id FROM docs WHERE source_id=(SELECT id FROM sources WHERE key=?)",
                                          ("nhs-medicines",)):
                m = re.match(r"https://www\.nhs\.uk/medicines/([^/]+)/", self.urls.get(did) or "")
                if m and not self.doc_topic[did] and m.group(1) in slug_topic:
                    self.doc_topic[did] = slug_topic[m.group(1)]
        # kinds that come from where a page is
        for tid in range(1, len(self.tnames)):
            did = self.home[tid]
            key, url = self.key_of(did), self.urls.get(did) or ""
            kind = self.ib_kind.get(did)
            if not kind and (key == "nhs-medicines" or "/druginfo/meds/" in url):
                kind = "Medicine"
            elif not kind and key == "gardenology":
                kind = "Plant"
            self.tkind[tid] = kind
        log(f"{len(self.tnames) - 1:,} topics from {len(chosen):,} docs ({time.time() - t:.0f} s)")

    def tag_topics(self):
        """Stack Exchange tags: a tag matching a topic's name joins it; a tag on TAG_MIN questions is a new topic."""
        count = defaultdict(int)
        for tags in self.tags.values():
            for tg in tags:
                count[tg] += 1
        self.tag_topic = {}
        new = 0
        for tg, n in count.items():
            name = tg.replace("-", " ")
            tid = self.topic_of_name.get(norm(name))
            if tid is None and n >= TAG_MIN:
                tid = len(self.tnames)
                self.topic_of_name[norm(name)] = tid
                self.tnames.append(name)
                self.home.append(0)
                self.tkind.append(None)
                new += 1
            if tid:
                self.tag_topic[tg] = tid
        log(f"{len(count):,} tags, {len(self.tag_topic):,} used, {new:,} new topics")

    def names(self):
        """name -> [(topic, how)]: how 0 title, 1 title without its bracket, 2 redirect or alias."""
        self.name_rows = []
        caps, other = set(), set()  # (name, topic) spelled in capitals / spelled some other way
        for n, tid in self.topic_of_name.items():
            self.name_rows.append((n, tid, 0))
            title = self.tnames[tid] or ""
            (caps if is_acronym(title) else other).add((n, tid))
            b = base(n)
            if b != n and b:
                self.name_rows.append((b, tid, 1))
                (caps if is_acronym(re.sub(r"\s*\(.*\)\s*$", "", title)) else other).add((b, tid))
        for did, titles in self.redirect_titles.items():
            tid = self.doc_topic[did]
            if tid:
                for tt in titles:
                    n = norm(tt)
                    if n and n not in self.topic_of_name and plain_redirect(tt):
                        self.name_rows.append((n, int(tid), 2))
                        (caps if is_acronym(tt) else other).add((n, int(tid)))
        # an acronym only if no spelling of it is a plain word: "DIARRHOEA" doesn't make "diarrhoea" one
        self.acronyms = caps - other
        self.aliases = defaultdict(set)
        log(f"{len(self.name_rows):,} names, {len(self.acronyms):,} acronyms")

    # ---------- 4. typed edges ----------

    def typed_edges(self):
        t = time.time()
        N = self.max_doc + 1
        keys = np.unique(self.l_src.astype(np.int64) * N + self.l_dst) if len(self.l_src) else np.zeros(0, np.int64)

        def linked(a, b):
            k = a * N + b
            i = np.searchsorted(keys, k)
            return i < len(keys) and keys[i] == k

        # targets that show up under section rules on too many pages are general words ("physician", "pain")
        pages = defaultdict(set)
        for page, rel, _end, tdoc, _p, how, _sec in self.cands:
            if how == "section":
                pages[tdoc].add(page)
        sec_pages = len({c[0] for c in self.cands if c[5] == "section"}) or 1
        generic = {d for d, ps in pages.items() if len(ps) > max(40, 0.02 * sec_pages)}
        self.edges = {}
        for page, rel, end, tdoc, p, how, sec in self.cands:
            a, b = int(self.doc_topic[page]), int(self.doc_topic[tdoc])
            if not a:
                continue
            if not b:
                b = self._topic_for_doc(tdoc)
                if not b:
                    continue
            if a == b or (how == "section" and tdoc in generic):
                continue
            if MEDIA.search(self.tnames[a]) or MEDIA.search(self.tnames[b]):  # "nuts" in a diet list isn't the film
                continue
            s, e = (b, a) if end == "link" else (a, b)
            if rel in SYMMETRIC and s > e:
                s, e = e, s
            ed = self.edges.setdefault((s, rel, e), {"ev": [], "how": set(), "secs": [], "srcs": [],
                                                     "recip": False})
            if p >= 0 and p not in ed["ev"]:
                ed["ev"].append(p)
            ed["how"].add(how)
            if sec not in ed["secs"]:
                ed["secs"].append(sec)
            if self.key_of(page) not in ed["srcs"]:
                ed["srcs"].append(self.key_of(page))
            if how == "section" and not ed["recip"]:
                ed["recip"] = linked(tdoc, page)
        log(f"{len(self.edges):,} typed edge candidates ({len(generic):,} general targets left out, "
            f"{time.time() - t:.0f} s)")

    def _topic_for_doc(self, did):
        """A typed edge reaches a Wikipedia article that isn't a topic yet: it becomes one."""
        title = self.titles.get(did)
        if not title or NOT_TOPIC.search(title):
            return 0
        n = norm(title)
        tid = self.topic_of_name.get(n)
        if tid is None:
            tid = len(self.tnames)
            self.topic_of_name[n] = tid
            self.tnames.append(title)
            self.home.append(did)
            self.tkind.append(self.ib_kind.get(did))
        self.doc_topic[did] = tid
        return tid

    # ---------- 5. text: mentions and the text-source section rules ----------

    def text_pass(self):
        import ahocorasick
        t = time.time()
        auto = ahocorasick.Automaton()
        self.name_list = []
        seen = set()
        self.exact = {}
        for n, tid, _how in matcher_rows(self.name_rows, self.tnames):
            self.exact.setdefault(n, tid)
            if not self.home[tid]:
                continue  # a tag-only topic: found through its tags, not by its name in text
            if len(n) < 4 or n in STOP or n in QUERY_WORDS or n.isdigit() or n.count(" ") > 5 or (n, tid) in seen:
                continue
            seen.add((n, tid))
            k = " " + n + " "
            if k in auto:
                continue  # one topic per name: the first (titles come before redirects)
            auto.add_word(k, len(self.name_list))
            self.name_list.append((n, tid))
        auto.make_automaton()
        self.upper = {v for v, row in enumerate(self.name_list) if row in self.acronyms}
        self.exact_upper = {n for n, tid in self.exact.items() if (n, tid) in self.acronyms}
        log(f"name matcher: {len(self.name_list):,} names ({time.time() - t:.0f} s)")
        rules = {k: v for k, v in TEXT_HEADINGS.items()}
        scan_keys = [k for k in self.keys if k not in WIKI_SOURCES and (not self.only or k in self.only)]
        m_pid, m_name = [], []
        self.text_cands = []
        df = np.zeros(len(self.name_list), np.int64)
        scanned = hubs = 0
        texts = os.path.join(self.lib, "text")
        for key in scan_keys:
            table = rules.get(key)
            q = self.db.execute("SELECT d.id, d.file_id, d.offset, d.length, f.path FROM docs d "
                                "JOIN files f ON f.id = d.file_id WHERE d.source_id=(SELECT id FROM sources "
                                "WHERE key=?) ORDER BY d.id", (key,))
            fh, fpath = None, None
            for did, _fid, offset, length, path in q:
                if path != fpath:
                    if fh:
                        fh.close()
                    fh, fpath = open(os.path.join(texts, path), "rb"), path
                fh.seek(offset)
                raw = fh.read(length)
                first, n = int(self.first[did]), int(self.npass[did])
                page = int(self.doc_topic[did])
                heading = ""
                doc_hits = []
                for pid, off, ln in self.db.execute(
                        "SELECT id, offset, length FROM passages WHERE id BETWEEN ? AND ? AND doc_id=? ORDER BY id",
                        (first, first + n - 1, did)):
                    text = raw[off - offset:off - offset + ln].decode("utf-8", "replace")
                    found = set()
                    # cut the passage at its headings so a rule applies to the words under its heading only
                    for seg_head, seg in _segments(text, heading):
                        heading = seg_head
                        hits = set(find_names(auto, self.name_list, seg, self.upper))
                        found |= hits
                        if table and page:
                            if seg_head.lower() in ALIAS_HEADINGS:
                                for a in re.split(r"[,;\n]", seg):
                                    a = norm(a.lstrip("#- "))
                                    if a and a != norm(seg_head) and len(a) < 60:
                                        self.aliases[page].add(a)
                                continue
                            rule = heading_rule(table, seg_head)
                            if rule:
                                self._section_items(page, rule, seg, seg_head, pid, key, auto)
                    doc_hits.append((pid, found))
                    if found:
                        df[list(found)] += 1
                    scanned += 1
                # an index page ("All Health Topics") names hundreds of topics and says nothing about any of them
                if len(set().union(*(f for _p, f in doc_hits))) <= HUB_TOPICS and not NOT_TOPIC.search(
                        self.titles.get(did) or ""):
                    for p_, f in doc_hits:
                        m_pid += [p_] * len(f)
                        m_name += list(f)
                else:
                    hubs += 1
            if fh:
                fh.close()
            log(f"  scanned {key}: {scanned:,} passages so far, {len(m_pid):,} mentions ({time.time() - t:.0f} s)")
        self.generic_names = set(np.nonzero(df > max(50, GENERIC_DF * scanned))[0].tolist())
        name_topic = np.array([tid for _n, tid in self.name_list] or [0], np.int32)
        m_pid = np.array(m_pid, np.int32)
        m_name = np.array(m_name, np.int32)
        if len(m_name):
            keep = ~np.isin(m_name, list(self.generic_names)) if self.generic_names else np.ones(len(m_name), bool)
            self.t_pid, self.t_topic = m_pid[keep], name_topic[m_name[keep]]
        else:
            self.t_pid, self.t_topic = np.zeros(0, np.int32), np.zeros(0, np.int32)
        log(f"text: {scanned:,} passages, {len(self.t_pid):,} mentions kept, {len(self.generic_names):,} names "
            f"too common, {hubs:,} index pages left out, {len(self.text_cands):,} section matches ({time.time() - t:.0f} s)")
        self.scanned = scanned

    def _section_items(self, page, rule, seg, head, pid, key, auto):
        """Things named under a rule heading: a bullet that is a known name exactly, else names found in the
        words (those need a link between the two topics as well, see text_edges)."""
        for line in seg.split("\n"):
            m = BULLET.match(line)
            if m and NEGATED.match(m.group(1)):
                continue  # "Impaired shivering" under Causes: not shivering
            if m:
                item = ITEM_END.split(m.group(1), 1)[0]
                n_item = norm(item)
                tid = self.exact.get(n_item)
                if tid and n_item in self.exact_upper and not written_upper(n_item, item):
                    tid = None  # "Rest" in a list isn't REST
                if tid and len(item) < 80 and re.search(r"[a-z]", n_item):
                    self.text_cands.append((page, rule[0], rule[1], tid, pid, head, key, True))
                    line = m.group(1)[len(item):]  # "anticoagulants (such as warfarin)": warfarin too
                    if not line.strip():
                        continue
            # a bullet in a reviewed source's list ("Serious side effects: - stomach ulcers") is trusted as it is;
            # names in other words need the two topics to be linked as well (text_edges)
            trusted = bool(m) and key in BULLET_TRUSTED and rule[0] in BULLET_RELATIONS
            for v in find_names(auto, self.name_list, line, self.upper):
                self.text_cands.append((page, rule[0], rule[1], self.name_list[v][1], pid, head, key,
                                        ("bullet", v) if trusted else v))

    def text_edges(self):
        """The text-source section edges: exact bullets, or names found in the words of topics already linked."""
        T = len(self.tnames)
        a = self.doc_topic[self.l_src].astype(np.int64)
        b = self.doc_topic[self.l_dst].astype(np.int64)
        ok = (a > 0) & (b > 0)
        pairs = np.unique(np.concatenate([a[ok] * T + b[ok], b[ok] * T + a[ok]]))

        def linked(x, y):
            k = x * T + y
            i = np.searchsorted(pairs, k)
            return i < len(pairs) and pairs[i] == k
        n_exact = n_linked = n_bullet = 0
        for page, rel, end, b, pid, head, key, how in self.text_cands:
            if b == page or b >= T:
                continue
            if isinstance(how, tuple):
                if how[1] in self.generic_names:
                    continue
                n_bullet += 1
            elif how is not True:
                if how in self.generic_names or not linked(page, b):
                    continue
                n_linked += 1
            else:
                n_exact += 1
            s, e = (b, page) if end == "link" else (page, b)
            if rel in SYMMETRIC and s > e:
                s, e = e, s
            ed = self.edges.setdefault((s, rel, e), {"ev": [], "how": set(), "secs": [], "srcs": [],
                                                     "recip": False})
            if pid not in ed["ev"]:
                ed["ev"].append(pid)
            ed["how"].add("section")
            if head not in ed["secs"]:
                ed["secs"].append(head)
            if key not in ed["srcs"]:
                ed["srcs"].append(key)
            ed["recip"] = True  # two signals already: the heading and an exact name or a link
        log(f"text section edges: {n_exact:,} exact bullets, {n_bullet:,} names in reviewed lists, {n_linked:,} names "
            f"in linked topics")

    # ---------- 6. putting it together ----------

    def finish_edges(self):
        """Keep the edges strong enough to show, weight them, and give topics their kinds from the edges."""
        kept = []
        for (s, rel, e), ed in self.edges.items():
            infobox = "infobox" in ed["how"]
            reviewed = bool(set(ed["srcs"]) & REVIEWED)
            if not (infobox or len(ed["ev"]) >= 2 or ed["recip"]):
                continue
            if not infobox and rel in DRUG_PAIR_NO and self.tkind[s] == "Medicine" and self.tkind[e] == "Medicine":
                continue  # one drug named on another's "Adverse effects" or "Uses" is a comparison, not a relation
            w = (3 if infobox else 0) + min(len(ed["ev"]), 5) + (1 if reviewed else 0) + (1 if ed["recip"] else 0)
            how = "infobox" if infobox else "section"
            sec = ed["secs"][0] if ed["secs"] else ""
            src = ed["srcs"][0] if ed["srcs"] else ""
            kept.append((s, rel, e, w, how, sec, ed["ev"][:3], src))
        generic = self.generic = {t for t in range(1, len(self.tnames)) if norm(self.tnames[t]) in GENERIC_TOPICS}
        kept = [k for k in kept if k[0] not in generic and k[2] not in generic]
        kept.sort(key=lambda x: (x[0], x[1], -x[3]))
        self.kept = kept
        # a topic without a kind from its own page gets the one most of its edges imply (weighted), so one stray
        # edge ("Death" under a Treatment heading) doesn't decide it
        votes = defaultdict(lambda: defaultdict(float))
        edges_for = defaultdict(lambda: defaultdict(int))

        def vote(t, kind, w):
            votes[t][kind] += w
            edges_for[t][kind] += 1

        for s, rel, e, w, how, _sec, _ev, _src in kept:
            if rel in ("SYMPTOM_OF", "SIDE_EFFECT_OF"):
                vote(s, "Symptom", w)
            if rel == "TREATED_BY" and self.tkind[s] in ("Condition", "Symptom"):
                vote(e, "Treatment", w)
            if rel in ("SYMPTOM_OF", "CAUSES", "RISK_FOR", "COMPLICATION_OF"):
                vote(e, "Condition", w)
            if rel == "COMPLICATION_OF":
                vote(s, "Condition", w)
            if rel == "IS_A" and self.tkind[s] == "Medicine":
                vote(e, "Medicine", w)
        # the winner needs two edges and more than half the weight: one stray edge ("Take" in a side-effects list,
        # "Fire" in the Fire ant article's symptoms) leaves the topic without a kind
        for t, v in votes.items():
            if not self.tkind[t]:
                best = max(sorted(v), key=lambda k: v[k])
                if edges_for[t][best] >= 2 and v[best] > sum(v.values()) / 2:
                    self.tkind[t] = best
        # "Treatment: treat the hypothermia first" names a condition, not a treatment
        # From headings only (an infobox says what it means):
        #  - "Prevention: drink fluids when you have diarrhea" names conditions, not what prevents one
        #  - "Do not: rub the skin, smoke" is first-aid advice; a contraindication has a medicine at one end
        ill = ("Condition", "Symptom")

        def noise(k):
            s, rel, e, how = k[0], k[1], k[2], k[4]
            if how == "infobox":
                return False
            return ((rel == "TREATED_BY" and self.tkind[e] in ill) or (rel == "PREVENTS" and self.tkind[s] in ill)
                    or (rel == "NOT_WITH" and "Medicine" not in (self.tkind[s], self.tkind[e])))

        self.kept = [k for k in kept if not noise(k)]
        log(f"{len(self.kept):,} typed edges kept of {len(self.edges):,}")

    def links_to(self):
        """LINKS_TO top LINKS_KEPT per topic: reciprocal links and links from the lead count more; topics often found
        in the same Q&A or how-to pages are linked too."""
        t = time.time()
        T = len(self.tnames)
        a = self.doc_topic[self.l_src].astype(np.int64)
        b = self.doc_topic[self.l_dst].astype(np.int64)
        ok = (a > 0) & (b > 0) & (a != b)
        a, b, lead = a[ok], b[ok], self.l_lead[ok]
        key = a * T + b
        order = np.argsort(key, kind="stable")
        key, lead = key[order], lead[order]
        uk, start = np.unique(key, return_index=True)
        lead_any = np.maximum.reduceat(lead, start) if len(start) else lead
        ua, ub = uk // T, uk % T
        recip = np.isin(ub * T + ua, uk)
        self.inlinks = np.bincount(ub, minlength=T)
        score = 1.0 + 2.0 * recip + lead_any
        # co-mentions in the doc_topics lists of sources without links
        co_a, co_b, co_s = self._co_mentions(T)
        ua = np.concatenate([ua, co_a])
        ub = np.concatenate([ub, co_b])
        score = np.concatenate([score, co_s])
        if self.generic:  # "Signs and symptoms", "Death": linked from everything, related to nothing in particular
            general = np.zeros(T, bool)
            general[list(self.generic)] = True
            ok = ~general[ub]
            ua, ub, score = ua[ok], ub[ok], score[ok]
        rank = np.lexsort((-self.inlinks[ub], -score, ua))
        ua, ub, score = ua[rank], ub[rank], score[rank]
        pos = np.arange(len(ua)) - np.searchsorted(ua, ua)
        keep = pos < LINKS_KEPT
        # a pair can come from links and co-mentions: keep its first (best) row
        rows, seen = [], set()
        for x, y, s in zip(ua[keep].tolist(), ub[keep].tolist(), score[keep].tolist()):
            if (x, y) not in seen:
                seen.add((x, y))
                rows.append((x, y, round(s, 2)))
        self.links = rows
        log(f"{len(rows):,} LINKS_TO rows kept ({time.time() - t:.0f} s)")

    def _co_mentions(self, T):
        if not hasattr(self, "dt_off"):
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        wiki = np.isin(self.doc_src, [self.key_ix[k] for k in WIKI_SOURCES if k in self.key_ix])
        pairs = []
        docs = np.nonzero((np.diff(self.dt_off) > 1) & ~wiki[:len(self.dt_off) - 1])[0]
        for d in docs:
            ts = self.dt_val[self.dt_off[d]:self.dt_off[d + 1]]
            for i in range(len(ts)):
                for j in range(len(ts)):
                    if i != j:
                        pairs.append(int(ts[i]) * T + int(ts[j]))
        if not pairs:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        u, c = np.unique(np.array(pairs, np.int64), return_counts=True)
        keep = c >= 3
        u, c = u[keep], c[keep]
        return u // T, u % T, np.minimum(c / 10.0, 2.5)

    def mentions(self):
        """mentions (topic -> passages) and doc_topics (doc -> topics), from links, tags and text matches."""
        t = time.time()
        T = len(self.tnames)
        reviewed = np.isin(self.doc_src, [self.key_ix[k] for k in REVIEWED if k in self.key_ix])
        focus = np.isin(self.doc_src, [self.key_ix[k] for k in FOCUS_SOURCES if k in self.key_ix])
        pid_doc = np.repeat(np.arange(len(self.first), dtype=np.int32), self.npass)
        pid_base = self.first[pid_doc]
        # map passage id -> doc via the sorted first-passage array
        order_docs = np.nonzero(self.npass)[0]
        firsts = self.first[order_docs]

        def doc_of(pids):
            return order_docs[np.searchsorted(firsts, pids, side="right") - 1]
        del pid_doc, pid_base
        parts_t, parts_p, parts_s = [], [], []
        # links: the passage a link sits in mentions its target
        lt = self.doc_topic[self.l_dst]
        ok = (lt > 0) & (self.l_pid >= 0)
        parts_t.append(lt[ok])
        parts_p.append(self.l_pid[ok])
        parts_s.append(np.where(focus[self.l_src[ok]], 200, 0) + self.l_lead[ok] * 20)
        # a topic's own articles: their first passage
        docs = np.nonzero(self.doc_topic)[0]
        docs = docs[self.npass[docs] > 0]
        parts_t.append(self.doc_topic[docs])
        parts_p.append(self.first[docs])
        parts_s.append(np.full(len(docs), 1000) + np.where(reviewed[docs], 300, 0))
        # tags
        tg_t, tg_p = [], []
        for did, tags in self.tags.items():
            for tg in tags:
                tid = self.tag_topic.get(tg)
                if tid and self.npass[did]:
                    tg_t.append(tid)
                    tg_p.append(int(self.first[did]))
        parts_t.append(np.array(tg_t, np.int32))
        parts_p.append(np.array(tg_p, np.int32))
        parts_s.append(np.full(len(tg_t), 150))
        # text matches
        parts_t.append(self.t_topic)
        parts_p.append(self.t_pid)
        parts_s.append(np.where(reviewed[doc_of(self.t_pid)], 300, 0) if len(self.t_pid) else np.zeros(0))
        mt = np.concatenate(parts_t).astype(np.int32)
        mp_ = np.concatenate(parts_p).astype(np.int32)
        ms = np.concatenate(parts_s).astype(np.int32)
        # one row per (topic, passage), its best score
        o = np.lexsort((-ms, mp_, mt))
        mt, mp_, ms = mt[o], mp_[o], ms[o]
        first_row = np.ones(len(mt), bool)
        first_row[1:] = (mt[1:] != mt[:-1]) | (mp_[1:] != mp_[:-1])
        mt, mp_, ms = mt[first_row], mp_[first_row], ms[first_row]
        self.mention_count = np.bincount(mt, minlength=T)
        # doc_topics, before the per-topic cap
        md = doc_of(mp_) if len(mp_) else np.zeros(0, np.int64)
        self._doc_topics(md, mt, ms, T)
        # a passage counts more for a topic its article is about (one of the article's main topics)
        dt_doc = np.repeat(np.arange(len(self.dt_off) - 1, dtype=np.int64), np.diff(self.dt_off))
        main = np.isin(md.astype(np.int64) * T + mt, dt_doc * T + self.dt_val.astype(np.int64))
        ms = ms + main * 400
        # strongest first, capped per topic
        o = np.lexsort((mp_, -ms, mt))
        mt, mp_ = mt[o], mp_[o]
        pos = np.arange(len(mt)) - np.searchsorted(mt, mt)
        keep = pos < MENTIONS_KEPT
        mt, mp_ = mt[keep], mp_[keep]
        self.m_off = np.zeros(T + 1, np.int64)
        np.cumsum(np.bincount(mt, minlength=T), out=self.m_off[1:])
        self.m_val = mp_.astype(np.uint32)
        log(f"mentions: {int(self.mention_count.sum()):,} found, {len(self.m_val):,} kept "
            f"({time.time() - t:.0f} s)")

    def _doc_topics(self, md, mt, ms, T):
        # per doc: its own topic first, then by how often a topic is named in it, rarer topics first
        own = self.doc_topic[md] == mt
        key = md.astype(np.int64) * T + mt
        u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        best = np.zeros(len(u))
        np.maximum.at(best, inv, own.astype(float) * 1e6 + ms)
        ud, ut = u // T, u % T
        idf = 1.0 / np.log(2.0 + self.mention_count[ut])
        score = best + cnt * idf * 100
        o = np.lexsort((-score, ud))
        ud, ut = ud[o], ut[o]
        pos = np.arange(len(ud)) - np.searchsorted(ud, ud)
        keep = pos < DOC_TOPICS
        ud, ut = ud[keep], ut[keep]
        self.dt_off = np.zeros(self.max_doc + 2, np.int64)
        np.cumsum(np.bincount(ud, minlength=self.max_doc + 1), out=self.dt_off[1:])
        self.dt_val = ut.astype(np.uint32)

    # ---------- 7. write ----------

    def write(self, out):
        t = time.time()
        tmp = out + ".part"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        db = sqlite3.connect(os.path.join(tmp, "topics.sqlite"))
        db.executescript("""
            PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
            CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, kind TEXT, doc_id INT, passage_id INT,
                                source TEXT, mentions INT, inlinks INT);
            CREATE TABLE names(name TEXT, topic INT, how INT);
            CREATE TABLE edges(e INTEGER PRIMARY KEY, src INT, rel TEXT, dst INT, w REAL, how TEXT, section TEXT,
                               source TEXT, ev TEXT);
            CREATE TABLE links(src INT, dst INT, score REAL);
            CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);
            CREATE VIRTUAL TABLE names_fts USING fts5(name, content='', tokenize='porter unicode61 remove_diacritics 2');
        """)
        T = len(self.tnames)
        rows = []
        for tid in range(1, T):
            did = self.home[tid]
            pid = int(self.first[did]) if did and self.npass[did] else None
            rows.append((tid, self.tnames[tid], self.tkind[tid] or "Other", did or None, pid,
                         self.key_of(did) if did else None, int(self.mention_count[tid]), int(self.inlinks[tid])))
        db.executemany("INSERT INTO topics VALUES(?,?,?,?,?,?,?,?)", rows)
        names = list(self.name_rows)
        for tid, al in self.aliases.items():
            names += [(a, tid, 2) for a in al]
        db.executemany("INSERT INTO names VALUES(?,?,?)", names)
        db.executemany("INSERT INTO names_fts(rowid, name) VALUES(?,?)", ((tid, self.tnames[tid]) for tid in
                                                                          range(1, T)))
        db.executemany("INSERT INTO edges(src, rel, dst, w, how, section, source, ev) VALUES(?,?,?,?,?,?,?,?)",
                       ((s, rel, e, w, how, sec, src, ",".join(map(str, ev))) for s, rel, e, w, how, sec, ev, src
                        in self.kept))
        db.executemany("INSERT INTO links VALUES(?,?,?)", self.links)
        db.executescript("""
            CREATE INDEX names_name ON names(name);
            CREATE INDEX edges_src ON edges(src); CREATE INDEX edges_dst ON edges(dst);
            CREATE INDEX links_src ON links(src);
        """)
        count, max_id = self.db.execute("SELECT COUNT(*), MAX(id) FROM passages").fetchone()
        meta = {"version": VERSION, "count": count, "max_id": max_id, "fingerprint": fingerprint(self.db, (count, max_id)),
                "topics": T - 1, "edges": len(self.kept),
                "links": len(self.links), "built": time.strftime("%Y-%m-%d %H:%M"), "only": sorted(self.only or []),
                "relate": None}
        db.executemany("INSERT INTO meta VALUES(?,?)", ((k, json.dumps(v)) for k, v in meta.items()))
        db.commit()
        db.close()
        self.m_val.tofile(os.path.join(tmp, "mentions.u32"))
        self.m_off.tofile(os.path.join(tmp, "mentions.off"))
        self.dt_val.tofile(os.path.join(tmp, "doc_topics.u32"))
        self.dt_off.tofile(os.path.join(tmp, "doc_topics.off"))
        meta["relate"] = write_relate(os.path.join(tmp, "topics.rl"), self.kept, self.tkind)
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)
        if os.path.exists(out):
            shutil.rmtree(out)
        os.replace(tmp, out)
        log(f"wrote {out} ({time.time() - t:.0f} s)")
        return meta


def _segments(text, heading):
    """[(heading, text under it)] for a passage, starting under the heading the previous passage ended in."""
    out, cur, buf = [], heading, []
    for line in text.split("\n"):
        if line.startswith("#"):
            if buf:
                out.append((cur, "\n".join(buf)))
            cur, buf = line.lstrip("#").strip(), []
        else:
            buf.append(line)
    out.append((cur, "\n".join(buf)))
    return out


def write_relate(path, kept, kinds):
    """The typed edges as a Relate graph: (:Topic {id}) nodes and one relationship type per relation, each with its
    weight and the edges table row (e) for the evidence. Returns relate's version, or None without relate."""
    try:
        import relate
    except ImportError:
        log("relate-db is not installed: topics.rl not written (the app uses topics.sqlite's edges)")
        return None
    t = time.time()
    if os.path.exists(path):
        os.remove(path)
    db = relate.connect(path)
    db.execute("CREATE INDEX topic_id FOR (t:Topic) ON (t.id)")
    ids = sorted({x[0] for x in kept} | {x[2] for x in kept})
    for i in range(0, len(ids), 5000):
        db.execute("UNWIND $rows AS r CREATE (:Topic {id: r})", {"rows": ids[i:i + 5000]})
    by_rel = defaultdict(list)
    for e, (s, rel, d, w, *_rest) in enumerate(kept, 1):
        by_rel[rel].append({"a": s, "b": d, "w": w, "e": e})
    for rel, rows in by_rel.items():
        for i in range(0, len(rows), 5000):
            db.execute(f"UNWIND $rows AS r MATCH (a:Topic {{id: r.a}}) MATCH (b:Topic {{id: r.b}}) "
                       f"CREATE (a)-[:{rel} {{w: r.w, e: r.e}}]->(b)", {"rows": rows[i:i + 5000]})
    db.close()
    version = getattr(relate, "__version__", "?")
    log(f"topics.rl: {len(ids):,} nodes, {len(kept):,} edges, {os.path.getsize(path) / 1e6:.0f} MB "
        f"({time.time() - t:.0f} s)")
    return version


def load(lib, work, only=None):
    t = time.time()
    ld = Loader(lib, work, only)
    ld.read_docs()
    ld.read_redirects()
    ld.read_articles()
    ld.pick_topics()
    ld.tag_topics()
    ld.typed_edges()
    ld.names()
    ld.text_pass()
    ld.text_edges()
    ld.finish_edges()
    ld.inlinks = np.zeros(len(ld.tnames), np.int64)
    ld.mentions()
    ld.links_to()
    meta = ld.write(os.path.join(lib, "graph"))
    print(f"graph built in {time.time() - t:.0f} s: {meta['topics']:,} topics, {meta['edges']:,} typed edges, "
          f"{meta['links']:,} links", flush=True)
    return meta
