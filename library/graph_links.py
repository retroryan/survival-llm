"""Phase 1 of the topic map: walk the wiki ZIMs for article links (with the section and library passage each sits
in), infobox fields and redirects, and the Stack Exchange ZIMs for question tags. Writes one gzipped JSONL file per
source into the work folder (links-<key>.articles.jsonl.gz and .redirects.jsonl.gz), which graph_load.py reads. No model is called (relate.md).

Records:
  {"r": [path, title, target_path]}  a redirect, an alias of the target (in links-<key>.redirects.jsonl.gz)
  {"doc": id, "path": p, "title": t, "secs": [...], "links": [[target_path, passage_index, section_index], ...],
   "ib": [[field, [target_path, ...], text], ...]}               an article of a wiki
  {"doc": id, "tags": [...]}                                      a Stack Exchange question
"""
import glob
import gzip
import json
import multiprocessing as mp
import os
import posixpath
import re
import sqlite3
import sys
import time
from urllib.parse import unquote

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_library as bl  # noqa: E402
from graph_schema import WIKI_SOURCES, norm  # noqa: E402

PER_DOC = 250          # distinct (target, section) links kept per article, in page order
SKIP_SECTIONS = {"references", "external links", "further reading", "notes", "sources", "bibliography",
                 "citations", "footnotes", "notes and references", "references and notes"}
NAMESPACE = re.compile(r"^(File|Image|Category|Help|Special|Template|Wikipedia|Portal|Talk|User|Module|Draft|"
                       r"MediaWiki|Media)[:_ ]", re.I)


def zim_for(key):
    """(ZIM path, kind, url prefix) for a source key, or None."""
    for prefix, (k, _label, _topic, kind, url_prefix) in bl.ZIM_SOURCES.items():
        if k == key:
            files = sorted(f for f in glob.glob(os.path.join(bl.ZIM_DIR, prefix + "_*.zim"))
                           if os.path.exists(f + ".done"))
            return (files[-1], kind, url_prefix) if files else None
    return None


def doc_index(db, work):
    """Each doc's first passage id and passage count, as two arrays indexed by doc id (cached in the work folder,
    keyed by the library's passage count and max id). Passages of a doc have consecutive ids."""
    count, max_id = db.execute("SELECT COUNT(*), MAX(id) FROM passages").fetchone()
    stamp = os.path.join(work, "docs.json")
    first_f, n_f = os.path.join(work, "doc_first.npy"), os.path.join(work, "doc_count.npy")
    if os.path.exists(stamp) and os.path.exists(first_f):
        with open(stamp) as f:
            if json.load(f) == {"count": count, "max_id": max_id}:
                return np.load(first_f, mmap_mode="r"), np.load(n_f, mmap_mode="r")
    print("  reading passage ranges", flush=True)
    (max_doc,) = db.execute("SELECT MAX(id) FROM docs").fetchone()
    first = np.zeros(max_doc + 1, np.int32)
    n = np.zeros(max_doc + 1, np.int32)
    cur = db.execute("SELECT id, doc_id FROM passages ORDER BY id")
    while True:
        rows = cur.fetchmany(500_000)
        if not rows:
            break
        a = np.array(rows, np.int64)
        ids, docs = a[:, 0], a[:, 1]
        np.add.at(n, docs, 1)
        # the first time a doc appears in id order is its first passage
        u, idx = np.unique(docs, return_index=True)
        mask = first[u] == 0
        first[u[mask]] = ids[idx[mask]]
    np.save(first_f, first)
    np.save(n_f, n)
    with open(stamp, "w") as f:
        json.dump({"count": count, "max_id": max_id}, f)
    return np.load(first_f, mmap_mode="r"), np.load(n_f, mmap_mode="r")


# ---------- the worker ----------

_W = {}


def _init(zim, kind, key, lib, work):
    from libzim.reader import Archive
    os.nice(10)
    db = sqlite3.connect(f"file:{os.path.join(lib, 'index.sqlite')}?mode=ro", uri=True)
    (sid,) = db.execute("SELECT id FROM sources WHERE key=?", (key,)).fetchone()
    _W.update(zim=Archive(zim), kind=kind, key=key, db=db, sid=sid, text=os.path.join(lib, "text"),
              first=np.load(os.path.join(work, "doc_first.npy"), mmap_mode="r"),
              n=np.load(os.path.join(work, "doc_count.npy"), mmap_mode="r"),
              files=dict(db.execute("SELECT id, path FROM files")))


def _find_doc(title, path):
    url_tail = "/" + path if not path.startswith("/") else path
    rows = _W["db"].execute("SELECT id, url, file_id, offset, length FROM docs WHERE title=? COLLATE NOCASE "
                            "AND source_id=?", (title, _W["sid"])).fetchall()
    for r in rows:
        if r[1] and (r[1].endswith(url_tail) or unquote(r[1]).endswith(unquote(url_tail))):
            return r
    return rows[0] if len(rows) == 1 else None


def _passages(doc):
    """[(heading set, lower-case text)] for a doc's passages, in order."""
    doc_id, _url, file_id, offset, length = doc
    first, n = int(_W["first"][doc_id]), int(_W["n"][doc_id])
    if not n:
        return []
    with open(os.path.join(_W["text"], _W["files"][file_id]), "rb") as f:
        f.seek(offset)
        raw = f.read(length)
    out, current = [], ""
    for _pid, off, ln in _W["db"].execute("SELECT id, offset, length FROM passages WHERE id BETWEEN ? AND ?",
                                          (first, first + n - 1)):
        text = raw[off - offset:off - offset + ln].decode("utf-8", "replace")
        heads = {current}
        for line in text.split("\n"):
            if line.startswith("#"):
                current = norm(line.lstrip("#"))
                heads.add(current)
        out.append((heads, text.lower()))
    return out


def _target(entry_path, href):
    if not href or "://" in href or href.startswith(("#", "mailto:", "javascript:", "//")):
        return None
    href = unquote(href.split("#", 1)[0].split("?", 1)[0])
    if not href:
        return None
    t = posixpath.normpath(posixpath.join(posixpath.dirname(entry_path), href)) if not href.startswith("/") \
        else href.lstrip("/")
    if t.startswith("..") or NAMESPACE.match(t.rsplit("/", 1)[-1]):
        return None
    return t


def _infobox(node, path):
    rows = []
    for box in node.xpath(".//table[contains(concat(' ', @class, ' '), ' infobox ')]")[:2]:
        for tr in box.xpath(".//tr"):
            th, td = tr.xpath("./th"), tr.xpath("./td")
            if not th or not td:
                continue
            field = norm(" ".join(th[0].itertext()))
            for bad in td[0].xpath(".//style|.//sup"):
                bad.drop_tree()
            links = [t for t in (_target(path, a.get("href")) for a in td[0].xpath(".//a[@href]")) if t]
            text = " ".join(td[0].text_content().split())[:400]
            rows.append([field, list(dict.fromkeys(links)), text])
    return rows


def _wiki(e, html):
    import lxml.html
    title = bl.clean_title(e.title or e.path)
    doc = _find_doc(title, e.path)
    if not doc:
        return None
    root = lxml.html.fromstring(html)
    found = root.xpath("//*[@id='mw-content-text']") or root.xpath("//*[contains(@class,'mw-parser-output')]") \
        or root.xpath("//body")
    if not found:
        return None
    node = found[0]
    ib = _infobox(node, e.path)
    for bad in node.xpath(bl.DROP_XPATH):
        bad.drop_tree()
    for el in node.xpath(".//*[@class]"):
        if bl.DROP_CLASS.search(el.get("class")):
            el.drop_tree()
    passages = _passages(doc)
    secs, sec_ix, h2, h3 = [""], {"": 0}, "", ""
    links, seen = [], set()
    for el in node.iter():
        tag = el.tag if isinstance(el.tag, str) else ""
        if tag in ("h2", "h3", "h4"):
            name = norm(el.text_content())
            if tag == "h2":
                h2, h3 = name, ""
            else:
                h3 = name
            continue
        if tag != "a" or h2 in SKIP_SECTIONS:
            continue
        t = _target(e.path, el.get("href"))
        if not t or t == e.path:
            continue
        sec = h3 or h2
        if (t, sec) in seen:
            continue
        seen.add((t, sec))
        if sec not in sec_ix:
            sec_ix[sec] = len(secs)
            secs.append(sec if not h3 else f"{h2} / {h3}")
        pidx = -1
        if h2 != "see also" and passages:
            anchor = " ".join(el.text_content().split()).lower()
            cands = [i for i, (heads, _) in enumerate(passages) if sec in heads] or \
                    ([i for i, (heads, _) in enumerate(passages) if h2 in heads] if h3 else []) or [0]
            pidx = next((i for i in cands if anchor and anchor in passages[i][1]), cands[0])
        links.append([t, pidx, sec_ix[sec]])
        if len(links) >= PER_DOC:
            break
    return {"doc": doc[0], "path": e.path, "title": title, "secs": secs, "links": links, "ib": ib}


def _se(e, html):
    import lxml.html
    if not e.path.startswith("questions/"):
        return None
    root = lxml.html.fromstring(html)
    tags = list(dict.fromkeys(" ".join(a.text_content().split()) for a in
                              root.xpath("//div[@id='question']//a[contains(@class,'post-tag')]"
                                         " | //div[contains(@class,'post-taglist')]//a[contains(@class,'post-tag')]")))
    if not tags:
        return None
    doc = _find_doc(bl.clean_title(e.title or e.path), e.path)
    return {"doc": doc[0], "tags": tags} if doc else None


def _walk(bounds):
    out = []
    for i in range(*bounds):
        try:
            e = _W["zim"]._get_entry_by_id(i)
            if re.match(r"(?i)h?ttps?:", e.path):
                continue
            if e.is_redirect:
                if _W["kind"] == "wiki":
                    out.append({"r": [e.path, e.title, e.get_redirect_entry().path]})
                continue
            item = e.get_item()
            if item.mimetype.split(";")[0] != "text/html":
                continue
            html = bytes(item.content)
            rec = _wiki(e, html) if _W["kind"] == "wiki" else _se(e, html)
            if rec:
                out.append(rec)
        except Exception as exc:  # noqa: BLE001 - one bad page must not stop a million-page walk
            print(f"    skipped entry {i}: {exc}", file=sys.stderr)
    return out


def walk(key, lib, work, limit=None, procs=10):
    """Walk one source's ZIM into <work>/links-<key>.jsonl.gz. Returns the number of records, or None."""
    found = zim_for(key)
    if not found:
        print(f"  {key}: no ZIM in {bl.ZIM_DIR}; skipped")
        return None
    zim, kind, _prefix = found
    if kind not in ("wiki", "se"):
        return None
    from libzim.reader import Archive
    count = Archive(zim).entry_count
    step = 500
    ranges = [(s, min(s + step, count)) for s in range(0, count, step)]
    if limit and limit < count:  # a sample spread over the whole file, for test builds
        every = max(1, len(ranges) * step // limit)
        ranges = ranges[::every]
        count = sum(b - a for a, b in ranges)
    out_path = os.path.join(work, f"links-{key}.articles.jsonl.gz")
    red_path = os.path.join(work, f"links-{key}.redirects.jsonl.gz")
    n, nr, t0 = 0, 0, time.time()
    with gzip.open(out_path + ".part", "wt", compresslevel=1, encoding="utf-8") as out, \
            gzip.open(red_path + ".part", "wt", compresslevel=1, encoding="utf-8") as red, \
            mp.Pool(procs, initializer=_init, initargs=(zim, kind, key, lib, work)) as pool:
        for k, batch in enumerate(pool.imap(_walk, ranges)):
            for rec in batch:
                if "r" in rec:
                    red.write(json.dumps(rec["r"], ensure_ascii=False) + "\n")
                    nr += 1
                else:
                    out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    n += 1
            if k % 200 == 199:
                print(f"  {key}: {min((k + 1) * step, count):,}/{count:,} entries, {n:,} pages, {nr:,} redirects, "
                      f"{time.time() - t0:.0f} s", flush=True)
    os.replace(out_path + ".part", out_path)
    os.replace(red_path + ".part", red_path)
    print(f"  {key}: {n:,} pages, {nr:,} redirects in {time.time() - t0:.0f} s", flush=True)
    return n


def sources(db, only=None):
    """The source keys the walk covers: the wikis and the Stack Exchange sites that are in the library."""
    have = {k for (k,) in db.execute("SELECT key FROM sources WHERE done=1")}
    keys = [k for k in WIKI_SOURCES if k in have] + sorted(k for k in have if k.startswith("se-"))
    return [k for k in keys if not only or k in only]
