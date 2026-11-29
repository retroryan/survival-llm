"""The topic map, read by the app: what build_graph.py wrote to <library>/graph/ (see relate.md).

  topics.sqlite        topics, names, typed edges with evidence passages, LINKS_TO (always used)
  topics.rl            the typed edges as a Relate graph, used for paths between two topics when relate-db is
                       installed (else the same two-step search runs in SQLite)
  mentions.u32/.off    per topic, passages that mention it, strongest first
  doc_topics.u32/.off  per doc, its topics, strongest first

Fails soft like vectors.py: with no graph folder, a graph for another build of the library, or no numpy, get()
says why and the app works without topics. No model is involved anywhere.
"""
import json
import os
import queue
import re
import sqlite3
import threading

try:
    import numpy as np
except ImportError:
    np = None

try:
    from library.graph_schema import GROUPS, MEDIA, QUERY_WORDS, SYMMETRIC, fingerprint, norm, variants
except ImportError:  # run with library/ itself on the path (build_graph.py)
    from graph_schema import GROUPS, MEDIA, QUERY_WORDS, SYMMETRIC, fingerprint, norm, variants

FOLDER = "graph"
VERSION = 1
WHY = {
    "no-graph": "This library has no topic map.",
    "no-numpy": "This copy of Survival LLM is missing numpy, which the topic map needs.",
    "mismatch": "The topic map belongs to another build of this library.",
    "error": "The topic map didn't open this time.",
}
KIND_WORD = {"Other": ""}

_lock = threading.Lock()
_open = {}  # library folder -> (meta.json stamp, Graph or None, status)


def folder_of(lib_dir):
    return os.path.join(lib_dir, FOLDER)


def _stamp(lib_dir):
    try:
        st = os.stat(os.path.join(folder_of(lib_dir), "meta.json"))
        return st.st_mtime_ns, st.st_size, st.st_ino
    except OSError:
        return None


def read_meta(lib_dir):
    try:
        with open(os.path.join(folder_of(lib_dir), "meta.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def get(lib_dir, db):
    """(Graph or None, status) for the library in lib_dir whose index is open as db; opened once and shared."""
    stamp = _stamp(lib_dir)
    with _lock:
        if lib_dir in _open and _open[lib_dir][0] == stamp:
            return _open[lib_dir][1:]
        g, status = _load(lib_dir, db)
        if status != "error":
            old = _open.get(lib_dir)
            if old and old[1]:
                old[1].close()
            _open[lib_dir] = (stamp, g, status)
        return g, status


def forget(lib_dir=None):
    with _lock:
        for key in [k for k in _open if lib_dir is None or k == lib_dir]:
            g = _open.pop(key)[1]
            if g:
                g.close()


def _load(lib_dir, db):
    meta = read_meta(lib_dir)
    if meta is None:
        return None, "no-graph"
    if np is None:
        return None, "no-numpy"
    try:
        count, max_id = db.execute("SELECT COUNT(*), MAX(id) FROM passages").fetchone()
    except sqlite3.Error:
        return None, "error"
    if (count, max_id) != (meta.get("count"), meta.get("max_id")) or meta.get("version") != VERSION:
        return None, "mismatch"
    # maps built before the fingerprint have none, and still open
    if meta.get("fingerprint") and meta["fingerprint"] != fingerprint(db, (count, max_id)):
        return None, "mismatch"
    try:
        return Graph(folder_of(lib_dir), meta), "on"
    except Exception:  # noqa: BLE001 - a missing, short or empty file (an interrupted copy): the app works without it
        return None, "mismatch"


def _memmap(path, dtype):
    """A read-only memmap, or an empty array for an empty file (numpy can't map 0 bytes)."""
    return np.memmap(path, dtype, "r") if os.path.getsize(path) else np.zeros(0, dtype)


class Graph:
    def __init__(self, folder, meta):
        self.folder, self.meta = folder, meta
        self.db = sqlite3.connect(f"file:{os.path.join(folder, 'topics.sqlite')}?mode=ro", uri=True,
                                  check_same_thread=False)
        self.relate = None
        try:
            self.db.execute("SELECT 1 FROM topics LIMIT 1")
            self._dblock = threading.Lock()
            self.m_off = np.fromfile(os.path.join(folder, "mentions.off"), np.int64)
            self.m_val = _memmap(os.path.join(folder, "mentions.u32"), np.uint32)
            self.dt_off = _memmap(os.path.join(folder, "doc_topics.off"), np.int64)
            self.dt_val = _memmap(os.path.join(folder, "doc_topics.u32"), np.uint32)
            if (not len(self.m_off) or not len(self.dt_off) or self.m_off[-1] != len(self.m_val)
                    or self.dt_off[-1] != len(self.dt_val)):
                raise ValueError("graph files don't match")
        except BaseException:
            self.db.close()
            raise
        self.relate = RelateThread(os.path.join(folder, "topics.rl")) if meta.get("relate") else None

    def close(self):
        """Let go of the files now, so the library can be moved or rebuilt (Windows won't replace open files)."""
        if self.relate:
            self.relate.close()
        self.db.close()
        self.m_val = self.dt_off = self.dt_val = np.zeros(0, np.uint32)

    def _q(self, sql, args=()):
        with self._dblock:
            return self.db.execute(sql, args).fetchall()

    # ---------- finding a topic ----------

    def topic(self, tid):
        rows = self._q("SELECT id, name, kind, doc_id, passage_id, source, mentions, inlinks FROM topics WHERE id=?",
                       (tid,))
        if not rows:
            return None
        r = rows[0]
        return {"id": r[0], "name": r[1], "kind": r[2], "doc_id": r[3], "passage_id": r[4], "source": r[5],
                "mentions": r[6], "inlinks": r[7]}

    def resolve(self, name, limit=5):
        """Topics a typed name could mean, best first: exact names (singular or plural, titles before redirects,
        better-linked first), then the same without question words, then words in topic names, and for a whole
        question that matches none of those, the longest run of its words that is a topic's name."""
        out, seen = [], set()

        def add(rows):
            for (tid,) in rows:
                if tid not in seen and len(out) < limit * 3:
                    seen.add(tid)
                    out.append(tid)

        def exact(phrase):
            for v in variants(phrase):
                add(self._q("SELECT n.topic FROM names n JOIN topics t ON t.id = n.topic WHERE n.name=? "
                            "ORDER BY n.how, t.inlinks + t.mentions DESC LIMIT ?", (v, limit)))

        exact(name)
        words = [w for w in re.findall(r"\w+", norm(name)) if len(w) > 1]
        content = [w for w in words if w not in QUERY_WORDS] or words
        if len(out) < limit and content and content != words:
            exact(" ".join(content))
        if len(out) < limit and content:
            try:
                add(self._q("SELECT f.rowid FROM names_fts f JOIN topics t ON t.id = f.rowid WHERE names_fts MATCH ? "
                            "ORDER BY t.inlinks + t.mentions DESC LIMIT ?",
                            (" ".join(f'"{w}"' for w in content), limit * 4)))
            except sqlite3.OperationalError:
                pass
        if not out and len(content) > 1:
            for n in range(len(content) - 1, 0, -1):  # "water purification tablets" -> "water purification"
                for i in range(len(content) - n + 1):
                    exact(" ".join(content[i:i + n]))
                if out:
                    break
        found = [t for t in (self.topic(x) for x in out) if t]
        if not MEDIA.search(name):  # films and songs only when nothing else matches, or they were asked for
            plain = [t for t in found if not MEDIA.search(t["name"])]
            found = plain or found
        return found[:limit]

    # ---------- a topic's neighbours ----------

    def edges(self, tid):
        """[(relation, direction, other topic id, weight, how, section, source, [evidence passage ids])]"""
        out = []
        for e, s, rel, d, w, how, sec, src, ev in self._q(
                "SELECT e, src, rel, dst, w, how, section, source, ev FROM edges WHERE src=? OR dst=?", (tid, tid)):
            other = d if s == tid else s
            direction = "any" if rel in SYMMETRIC else ("out" if s == tid else "in")
            out.append((rel, direction, other, w, how, sec, src, [int(x) for x in ev.split(",") if x]))
        return out

    def related(self, tid, limit=8):
        return [r[0] for r in self._q("SELECT dst FROM links WHERE src=? ORDER BY score DESC LIMIT ?", (tid, limit))]

    def mentions(self, tid, limit=None):
        if tid <= 0 or tid + 1 >= len(self.m_off):
            return []
        a, b = int(self.m_off[tid]), int(self.m_off[tid + 1])
        if limit:
            b = min(b, a + limit)
        return [int(x) for x in self.m_val[a:b]]

    def doc_topics(self, doc_ids):
        """{doc id: [topic ids, strongest first]}"""
        out = {}
        n = len(self.dt_off) - 1
        for d in doc_ids:
            if 0 <= d < n:
                a, b = int(self.dt_off[d]), int(self.dt_off[d + 1])
                if b > a:
                    out[d] = [int(x) for x in self.dt_val[a:b]]
        return out

    def names(self, tids):
        tids = list(dict.fromkeys(tids))
        if not tids:
            return {}
        marks = ",".join("?" * len(tids))
        return {r[0]: (r[1], r[2]) for r in self._q(f"SELECT id, name, kind FROM topics WHERE id IN ({marks})",
                                                    tids)}

    def explore(self, tid, limit=6, with_tid=None):
        """What the topic map knows about a topic: groups of typed neighbours (each with its evidence passage),
        related topics, and passages elsewhere that mention it. With with_tid: how the two connect."""
        t = self.topic(tid)
        if not t:
            return None
        groups = []
        by_key = {}
        for rel, direction, other, w, how, sec, src, ev in self.edges(tid):
            by_key.setdefault((rel, direction), []).append((w, other, how, sec, src, ev))
        names = self.names([x[1] for v in by_key.values() for x in v])
        for key, heading in GROUPS:
            items = sorted(by_key.get(key, []), key=lambda x: -x[0])[:limit]
            if items:
                groups.append({"heading": heading, "rel": key[0], "items": [
                    {"id": other, "name": names.get(other, ("?",))[0], "kind": names.get(other, ("", ""))[1],
                     "how": how, "section": sec, "source": src, "evidence": ev[0] if ev else None}
                    for _w, other, how, sec, src, ev in items]})
        shown = {i["id"] for g in groups for i in g["items"]} | {tid}
        rel_ids = [x for x in self.related(tid, limit + len(shown)) if x not in shown][:limit]
        rel_names = self.names(rel_ids)
        out = {"topic": t, "groups": groups,
               "related": [{"id": x, "name": rel_names[x][0], "kind": rel_names[x][1]} for x in rel_ids
                           if x in rel_names],
               "mentions": [p for p in self.mentions(tid, limit * 6) if p != t["passage_id"]]}
        if with_tid and with_tid != tid:
            out["with"] = self.between(tid, with_tid, limit)
        return out

    def between(self, a, b, limit=6):
        """How two topics connect: direct typed edges, a topic between them, and passages that mention both."""
        t = self.topic(b)
        direct = [e for e in self.edges(a) if e[2] == b]
        via = self.relate.paths(a, b) if self.relate else None
        if via is None:
            via = [r[0] for r in self._q(
                "SELECT m FROM (SELECT dst AS m FROM edges WHERE src=? UNION SELECT src FROM edges WHERE dst=?) "
                "INTERSECT SELECT m FROM (SELECT dst AS m FROM edges WHERE src=? UNION SELECT src FROM edges "
                "WHERE dst=?) LIMIT ?", (a, a, b, b, limit))]
        via_names = self.names(via)
        both = sorted(set(self.mentions(a)) & set(self.mentions(b)))[:limit]
        return {"topic": t, "direct": [{"rel": rel, "direction": d, "section": sec, "source": src,
                                        "evidence": ev[0] if ev else None}
                                       for rel, d, _o, _w, _h, sec, src, ev in direct],
                "via": [{"id": x, "name": via_names[x][0]} for x in via if x in via_names],
                "both": both}

    def status(self):
        return {k: self.meta.get(k) for k in ("topics", "edges", "links", "built", "relate")}


class RelateThread:
    """Relate connections are tied to the thread that opened them: one thread owns it and answers queries."""

    def __init__(self, path):
        self.path, self.q, self.ok = path, queue.Queue(), None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            import relate
            db = relate.connect(self.path, read_only=True)
            self.ok = True
        except Exception:  # noqa: BLE001 - not installed, or the file is from another version: SQLite does it
            self.ok = False
            db = None
        while True:
            job = self.q.get()
            if job is None:
                break
            cypher, params, reply = job
            try:
                reply.put(db.execute(cypher, params).data() if db else None)
            except Exception:  # noqa: BLE001
                reply.put(None)
        if db:
            db.close()

    def query(self, cypher, params, timeout=3):
        if self.ok is False:
            return None
        reply = queue.Queue()
        self.q.put((cypher, params, reply))
        try:
            return reply.get(timeout=timeout)
        except queue.Empty:
            return None

    def paths(self, a, b, limit=6):
        """Topics one step from both a and b (any relation, either way), strongest first; None if Relate can't."""
        rows = self.query("MATCH (x:Topic {id: $a})-[r1]-(m:Topic)-[r2]-(y:Topic {id: $b}) "
                          "RETURN m.id AS m, r1.w + r2.w AS w ORDER BY w DESC LIMIT $n", {"a": a, "b": b, "n": limit})
        if rows is None:
            return None
        return list(dict.fromkeys(r["m"] for r in rows))

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=2)  # it closes the Relate file on its way out


# ---------- text for the model ----------

def describe(ex, info, limit=6):
    """explore()'s result as text for the model. info(pids) -> {pid: (title, source label)} (search.Library)."""
    pids = [i["evidence"] for g in ex["groups"] for i in g["items"] if i["evidence"]] + ex["mentions"]
    if ex.get("with"):
        pids += [d["evidence"] for d in ex["with"]["direct"] if d["evidence"]] + ex["with"]["both"]
    t = ex["topic"]
    if t["passage_id"]:
        pids.append(t["passage_id"])
    meta = info(pids) if pids else {}
    kind = KIND_WORD.get(t["kind"], t["kind"].lower())
    lines = [f"Topic: {t['name']}" + (f" ({kind})" if kind else "")]
    if t["passage_id"] and t["passage_id"] in meta:
        title, src = meta[t["passage_id"]]
        lines.append(f"Main article: [id {t['passage_id']}] {title} ({src})")
    for g in ex["groups"]:
        parts = []
        for i in g["items"]:
            ev = i["evidence"]
            if ev and ev in meta:
                title, src = meta[ev]
                where = f"the infobox of {title}" if i["how"] == "infobox" else f"'{_section(i['section'])}' in {title}"
                parts.append(f"{i['name']} [id {ev}] ({where}, {src})")
            else:
                parts.append(i["name"])
        lines.append(f"{g['heading']}: " + "; ".join(parts))
    if ex["related"]:
        lines.append("Related topics: " + ", ".join(r["name"] for r in ex["related"]))
    also, seen = [], {(t["name"].lower(), None)}
    for p in ex["mentions"]:  # one passage per article, not the topic's own articles
        if p in meta and (meta[p][0].lower(), meta[p][1]) not in seen and meta[p][0].lower() != t["name"].lower():
            seen.add((meta[p][0].lower(), meta[p][1]))
            also.append(f"[id {p}] {meta[p][0]} ({meta[p][1]})")
    also = also[:limit]
    if also:
        lines.append("Also mentioned in:\n" + "\n".join(also))
    w = ex.get("with")
    if w and w["topic"]:
        lines.append(f"\nHow {t['name']} and {w['topic']['name']} connect:")
        for d in w["direct"]:
            ev = d["evidence"]
            label = d["rel"].replace("_", " ").lower()
            lines.append(f"- {t['name'] if d['direction'] != 'in' else w['topic']['name']} {label} "
                         f"{w['topic']['name'] if d['direction'] != 'in' else t['name']}"
                         + (f" [id {ev}] ({meta[ev][0]})" if ev in meta else ""))
        if w["via"]:
            lines.append("- through: " + ", ".join(v["name"] for v in w["via"]))
        both = [f"[id {p}] {meta[p][0]} ({meta[p][1]})" for p in w["both"] if p in meta]
        if both:
            lines.append("Passages naming both:\n" + "\n".join(both))
        if not (w["direct"] or w["via"] or both):
            lines.append("- the topic map has no link between them.")
    if len(lines) == 1:
        lines.append("The topic map has nothing more on this topic; search_library may.")
    lines.append("\nThese come from the articles' own structure (infoboxes, headings, links), not a reviewed source: "
                 "read the passage before relying on one. read_article(id=N) reads a passage.")
    return "\n".join(lines)


def _section(label):
    return (label or "").split(" / ")[-1].strip().capitalize()
