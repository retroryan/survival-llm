"""Checks for the topic map (library/graph.py, graph_schema.py, core.py's explore_topic and search topics, the Topic
map page's graph_viz.py and /api/graph/*), on a six-topic map written by hand next to a six-article library.
No Ollama, no model, no real library needed.

Usage: .venv/bin/python tests/graph_test.py
"""
import json
import os
import sqlite3
import sys
import tempfile
import threading
import urllib.error
import urllib.request

TMP = tempfile.mkdtemp(prefix="graph-test-")
LIB = os.path.join(TMP, "library")
os.environ.update(SURVIVAL_LLM_APP_DIR=os.path.join(TMP, "settings"), SURVIVAL_LLM_FILES=os.path.join(TMP, "files"),
                  SURVIVAL_LLM_LIBRARY=LIB, OLLAMA_HOST="127.0.0.1:9")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))
sys.path.insert(0, os.path.join(ROOT, "library"))  # graph_load imports its neighbours by bare name

import numpy as np  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f"  -> {detail}"))
    if not ok:
        failures.append(name)


# ---------- a made-up library: six articles of one passage each ----------

ARTICLES = [  # (title, source, text)
    ("Ibuprofen", "nhs-medicines", "## Taking ibuprofen with other medicines\n\n- anticoagulants (such as warfarin)"),
    ("Warfarin", "nhs-medicines", "## Side effects\n\n- bleeding"),
    ("Headache", "medlineplus", "A headache is pain in the head."),
    ("Hypothermia", "wikimed", "Hypothermia: shivering, then confusion."),
    ("Shivering", "wikimed", "Shivering is a symptom of hypothermia."),
    ("Bleeding", "wikimed", "Bleeding can follow warfarin or ibuprofen."),
]
os.makedirs(os.path.join(LIB, "text"))
db = sqlite3.connect(os.path.join(LIB, "index.sqlite"))
db.executescript("""
    CREATE TABLE sources(id INTEGER PRIMARY KEY, key TEXT UNIQUE, label TEXT, topic TEXT, origin TEXT,
                         docs INT DEFAULT 0, done INT DEFAULT 0, license TEXT);
    CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT UNIQUE);
    CREATE TABLE docs(id INTEGER PRIMARY KEY, source_id INT, title TEXT, url TEXT, file_id INT, offset INT, length INT);
    CREATE TABLE passages(id INTEGER PRIMARY KEY, doc_id INT, offset INT, length INT);
    CREATE VIRTUAL TABLE fts USING fts5(title, body, content='', contentless_delete=1,
                                        tokenize='porter unicode61 remove_diacritics 2');
""")
SOURCES = {"nhs-medicines": (1, "UK Medicines A to Z"), "medlineplus": (2, "MedlinePlus"), "wikimed": (3, "WikiMed")}
for key, (sid, label) in SOURCES.items():
    db.execute("INSERT INTO sources VALUES (?, ?, ?, 'medical', '', 2, 1, '')", (sid, key, label))
db.execute("INSERT INTO files VALUES (1, 'all.txt')")
PID = {}  # title -> passage id
with open(os.path.join(LIB, "text", "all.txt"), "wb") as f:
    for i, (title, key, body) in enumerate(ARTICLES):
        head = f"{title}\n\n".encode()
        start = f.tell()
        f.write(head + body.encode() + b"\n")
        pid = PID[title] = 10 + i * 3
        db.execute("INSERT INTO docs VALUES (?, ?, ?, '', 1, ?, ?)", (i + 1, SOURCES[key][0], title, start,
                                                                     len(head) + len(body.encode())))
        db.execute("INSERT INTO passages VALUES (?, ?, ?, ?)", (pid, i + 1, start + len(head), len(body.encode())))
        db.execute("INSERT INTO fts(rowid, title, body) VALUES (?, ?, ?)", (pid, title, body))
db.commit()
db.close()

# ---------- its topic map, as build_graph.py writes it (graph_load.Loader.write) ----------

from library import graph, graph_schema  # noqa: E402

KIND = {"Ibuprofen": "Medicine", "Warfarin": "Medicine", "Headache": "Symptom", "Hypothermia": "Condition",
        "Shivering": "Symptom", "Bleeding": "Condition"}
TID = {title: i + 1 for i, (title, _k, _b) in enumerate(ARTICLES)}  # topic id = doc id here
EDGES = [  # (src, rel, dst, w, how, section, source, evidence title)
    ("Ibuprofen", "INTERACTS_WITH", "Warfarin", 3.0, "bullet", "taking ibuprofen with other medicines",
     "nhs-medicines", "Ibuprofen"),
    ("Headache", "SIDE_EFFECT_OF", "Ibuprofen", 2.0, "section", "side effects", "nhs-medicines", "Ibuprofen"),
    ("Bleeding", "SIDE_EFFECT_OF", "Warfarin", 2.5, "bullet", "side effects", "nhs-medicines", "Warfarin"),
    ("Bleeding", "SIDE_EFFECT_OF", "Ibuprofen", 1.0, "section", "side effects", "wikimed", "Bleeding"),
    ("Shivering", "SYMPTOM_OF", "Hypothermia", 4.0, "infobox", "", "wikimed", "Hypothermia"),
]
GDIR = graph.folder_of(LIB)


def write_graph(count=len(ARTICLES), version=graph.VERSION, fp=None):
    os.makedirs(GDIR, exist_ok=True)
    path = os.path.join(GDIR, "topics.sqlite")
    if os.path.exists(path):
        os.remove(path)
    g = sqlite3.connect(path)
    g.executescript("""
        CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT, kind TEXT, doc_id INT, passage_id INT,
                            source TEXT, mentions INT, inlinks INT);
        CREATE TABLE names(name TEXT, topic INT, how INT);
        CREATE TABLE edges(e INTEGER PRIMARY KEY, src INT, rel TEXT, dst INT, w REAL, how TEXT, section TEXT,
                           source TEXT, ev TEXT);
        CREATE TABLE links(src INT, dst INT, score REAL);
        CREATE TABLE meta(k TEXT PRIMARY KEY, v TEXT);
        CREATE VIRTUAL TABLE names_fts USING fts5(name, content='', tokenize='porter unicode61 remove_diacritics 2');
    """)
    for title, key, _b in ARTICLES:
        t = TID[title]
        g.execute("INSERT INTO topics VALUES (?,?,?,?,?,?,?,?)", (t, title, KIND[title], t, PID[title], key, 3, 10 - t))
        g.execute("INSERT INTO names VALUES (?,?,0)", (graph_schema.norm(title), t))
        g.execute("INSERT INTO names_fts(rowid, name) VALUES (?,?)", (t, title))
    g.execute("INSERT INTO names VALUES ('advil', ?, 2)", (TID["Ibuprofen"],))  # an alias (a redirect)
    for s, rel, d, w, how, sec, src, ev in EDGES:
        g.execute("INSERT INTO edges(src, rel, dst, w, how, section, source, ev) VALUES (?,?,?,?,?,?,?,?)",
                  (TID[s], rel, TID[d], w, how, sec, src, str(PID[ev])))
    g.executemany("INSERT INTO links VALUES (?,?,?)", [(TID["Hypothermia"], TID["Headache"], 0.5),
                                                       (TID["Headache"], TID["Hypothermia"], 0.5)])
    g.commit()
    g.close()
    T = len(ARTICLES) + 1  # topic ids 1..6 (0 unused)
    # mentions: each topic's own passage, and Bleeding's passage mentions Ibuprofen and Warfarin
    per = {t: [PID[title]] for title, t in TID.items()}
    per[TID["Ibuprofen"]].append(PID["Bleeding"])
    per[TID["Warfarin"]].append(PID["Bleeding"])
    m_off, m_val = [0], []
    for t in range(T):
        m_val += per.get(t, [])
        m_off.append(len(m_val))
    np.array(m_off, np.int64).tofile(os.path.join(GDIR, "mentions.off"))
    np.array(m_val, np.uint32).tofile(os.path.join(GDIR, "mentions.u32"))
    # doc topics: each doc its own topic; Bleeding's doc also names Warfarin and Ibuprofen
    dt = {d: [d] for d in range(1, T)}
    dt[TID["Bleeding"]] += [TID["Warfarin"], TID["Ibuprofen"]]
    dt_off, dt_val = [0], []
    for d in range(T):
        dt_val += dt.get(d, [])
        dt_off.append(len(dt_val))
    np.array(dt_off, np.int64).tofile(os.path.join(GDIR, "doc_topics.off"))
    np.array(dt_val, np.uint32).tofile(os.path.join(GDIR, "doc_topics.u32"))
    with open(os.path.join(GDIR, "meta.json"), "w") as f:
        json.dump({"version": version, "count": count, "max_id": max(PID.values()), "topics": T - 1,
                   "edges": len(EDGES), "links": 2, "relate": None, **({"fingerprint": fp} if fp else {})}, f)


# ---------- graph_schema ----------

check("norm drops accents, case and punctuation", graph_schema.norm("Café_au-Lait!") == "cafe au lait")
check("variants try singular and plural", {"allergies", "allergy"} <= set(graph_schema.variants("Allergies"))
      and "burns" in graph_schema.variants("burn"), graph_schema.variants("Allergies"))
nhs = graph_schema.TEXT_HEADINGS["nhs-medicines"]
rule = graph_schema.heading_rule(nhs, "Taking ibuprofen with other medicines, food and drink")
check("an NHS heading naming the drug matches the INTERACTS_WITH pattern", rule and rule[0] == "INTERACTS_WITH", rule)
check("a heading nothing matches has no rule", graph_schema.heading_rule(nhs, "About the author") is None)
check("a list item saying the thing is missing isn't about it", graph_schema.NEGATED.match("Impaired shivering")
      and graph_schema.NEGATED.match("No shivering") and not graph_schema.NEGATED.match("Shivering, then confusion"))
M = graph_schema.MEDIA
check("film and song titles are told from the thing itself", M.search("Fire (1996 film)") and M.search("Bleach (manga)")
      and M.search("Fire (The Jimi Hendrix Experience song)") and not M.search("Fire (classical element)")
      and not M.search("Syncope (medicine)") and not M.search("Fire"))
check("question words like 'take' aren't topic names", {"take", "taking", "use", "how"} <= graph_schema.QUERY_WORDS)
check("general topics and hand-made merges are normalized names", all(graph_schema.norm(n) == n for n in
      graph_schema.GENERIC_TOPICS | set(graph_schema.SAME_TOPIC) | set(graph_schema.SAME_TOPIC.values())))

try:
    import graph_load
except ImportError as e:  # build-time only (pyahocorasick, build_library); the app doesn't need it
    graph_load = None
    print(f"SKIP graph_load checks: {e}")
if graph_load:
    segs = graph_load._segments("intro\n## Side effects\n- rash\n## Dosage\n200 mg", "Overview")
    check("a passage splits at its headings, starting under the previous one",
          [h for h, _t in segs] == ["Overview", "Side effects", "Dosage"] and "rash" in segs[1][1], segs)
    check("text_norm matches norm for plain words", graph_load.text_norm("Hypothermia, Shivering!").split()
          == graph_schema.norm("Hypothermia, Shivering!").split(), graph_load.text_norm("Hypothermia, Shivering!"))
    names = [None, "Transplant (TV series)", "Organ transplantation", "Nuts (1987 film)", "Nuts", "Run (baseball)",
             "Run (cricket)", "Mood (psychology)"]
    rows = [("transplant", 1, 1), ("transplant", 2, 2), ("nuts", 3, 1), ("nuts", 4, 0), ("run", 5, 1), ("run", 6, 1),
            ("mood", 7, 1), ("transplant (tv series)", 1, 0)]
    pick = {}
    for n, tid, _h in graph_load.matcher_rows(rows, names):
        pick.setdefault(n, names[tid])
    check("text matching picks the thing, not the film", pick.get("transplant") == "Organ transplantation"
          and pick.get("nuts") == "Nuts" and pick.get("mood") == "Mood (psychology)", pick)
    check("a bare name several articles share isn't matched", "run" not in pick, pick)
    import ahocorasick
    nl = [("fusidic acid", 1), ("acid", 2), ("hepatitis", 3), ("hepatitis c", 4), ("warfarin", 5)]
    auto = ahocorasick.Automaton()
    for i, (n, _t) in enumerate(nl):
        auto.add_word(" " + n + " ", i)
    auto.make_automaton()
    got = sorted(nl[v][0] for v in graph_load.longest_hits(auto, nl, " fusidic acid warfarin hepatitis c acid "))
    nl2 = [("acetaminophen dextromethorphan", 1), ("acetaminophen", 2), ("dextromethorphan", 3)]
    auto2 = ahocorasick.Automaton()
    for i, (n, _t) in enumerate(nl2):
        auto2.add_word(" " + n + " ", i)
    auto2.make_automaton()
    got2 = sorted(nl2[v][0] for v in graph_load.find_names(auto2, nl2, "Dayquil (containing Acetaminophen, Dextromethorphan)"))
    check("a name doesn't run across a comma", got2 == ["acetaminophen", "dextromethorphan"], got2)
    nl3 = [("rest", 1), ("hiv aids", 2), ("aids", 3), ("water", 4)]
    auto3 = ahocorasick.Automaton()
    for i, (n, _t) in enumerate(nl3):
        auto3.add_word(" " + n + " ", i)
    auto3.make_automaton()
    got3 = sorted(nl3[v][0] for v in graph_load.find_names(auto3, nl3, "Rest, water; hearing aids", upper={0, 1, 2})
                  + graph_load.find_names(auto3, nl3, "people with HIV/AIDS", upper={0, 1, 2}))
    check("an acronym counts only in capitals", got3 == ["hiv aids", "water"], got3)
    rows4 = graph_load.matcher_rows([("one", 0, 2), ("fifty", 1, 2), ("onion", 2, 0), ("two", 3, 2)],
                                    ["1", "50 (number)", "Onion", "Luv Is Rage 2"])
    check("number topics aren't matched in text", [r[0] for r in rows4] == ["onion"], rows4)
    check("an acronym may be plural or partly small", graph_load.written_upper("nsaid", "avoid NSAIDs")
          and graph_load.written_upper("hcg", "a raised hCG level") and not graph_load.written_upper("fits", "Fits"))
    check("odd redirect titles aren't names", not any(map(graph_load.plain_redirect, [".run", "/run", "Drink!", "ReST",
          "HeAT"])) and all(map(graph_load.plain_redirect, ["Walk", "COPD", "DiGeorge syndrome", "Tylenol"])))
    check("acronyms are titles in capitals", graph_load.is_acronym("REST") and graph_load.is_acronym("COVID-19")
          and not graph_load.is_acronym("Rest") and not graph_load.is_acronym("X"))
    check("a name inside a longer one isn't found too", got == ["acid", "fusidic acid", "hepatitis c", "warfarin"], got)

# ---------- graph.get: fails soft ----------

from library import search  # noqa: E402

lib = search.Library(os.path.join(LIB, "index.sqlite"))
doc = lib.document(PID["Warfarin"])
check("an article's passages stop at the next article", doc and [p["id"] for p in doc["parts"]] == [PID["Warfarin"]], doc)
check("reading from a passage stays in its article", lib.read(PID["Headache"], 100000)["text"].startswith("A headache")
      and "Hypothermia" not in lib.read(PID["Headache"], 100000)["text"])
check("no graph folder: no-graph", graph.get(LIB, lib.db) == (None, "no-graph"))
write_graph(count=99)
check("a graph for another build of the library: mismatch", graph.get(LIB, lib.db)[1] == "mismatch")
write_graph(fp="0" * 24)
check("same counts but other passages (fingerprint differs): mismatch", graph.get(LIB, lib.db)[1] == "mismatch")
fp = graph_schema.fingerprint(lib.db)
check("the fingerprint is the same each time and changes with the passages",
      fp == graph_schema.fingerprint(lib.db) and len(fp) == 24 and fp != "0" * 24, fp)
write_graph(fp=fp)
check("the matching fingerprint opens", graph.get(LIB, lib.db)[1] == "on")
graph.forget()
write_graph()
open(os.path.join(GDIR, "mentions.off"), "wb").close()
try:
    graph.Graph(GDIR, {})
    broken = "opened"
except ValueError:
    broken = "ValueError"
except Exception as e:  # noqa: BLE001
    broken = repr(e)
check("an empty graph file is refused cleanly (get() reads it as a mismatch)", broken == "ValueError", broken)
write_graph()
g, status = graph.get(LIB, lib.db)
check("the matching graph opens", status == "on" and g is not None, status)
check("Library.graph() finds it", lib.graph()[1] == "on")

# ---------- finding and exploring a topic ----------

check("resolve by name, any case", [t["name"] for t in g.resolve("IBUPROFEN")][:1] == ["Ibuprofen"])
check("resolve by alias", [t["name"] for t in g.resolve("Advil")][:1] == ["Ibuprofen"])
check("resolve a plural", [t["name"] for t in g.resolve("headaches")][:1] == ["Headache"])
check("an unknown name resolves to nothing", g.resolve("zzqx") == [])
check("a whole question finds its topic", [t["name"] for t in g.resolve("how do I treat a headache")][:1] == ["Headache"],
      g.resolve("how do I treat a headache"))
check("a question naming two topics finds both", {t["name"] for t in g.resolve("can I take advil with warfarin")}
      >= {"Ibuprofen", "Warfarin"}, g.resolve("can I take advil with warfarin"))
edges = g.edges(TID["Headache"])
check("edges read from the topic's side", ("SIDE_EFFECT_OF", "out", TID["Ibuprofen"]) in [e[:3] for e in edges], edges)
check("symmetric relations read 'any'", g.edges(TID["Warfarin"])[0][1] in ("any", "in"))
ex = g.explore(TID["Ibuprofen"])
groups = {grp["heading"]: [i["name"] for i in grp["items"]] for grp in ex["groups"]}
check("explore groups the typed neighbours", groups.get("Interacts with") == ["Warfarin"]
      and set(groups.get("Side effects", [])) == {"Headache", "Bleeding"}, groups)
check("each item carries its evidence passage", ex["groups"][0]["items"][0]["evidence"] in PID.values())
check("mentions leave out the topic's own article", PID["Bleeding"] in ex["mentions"]
      and PID["Ibuprofen"] not in ex["mentions"], ex["mentions"])
w = g.explore(TID["Ibuprofen"], with_tid=TID["Warfarin"])["with"]
check("between: the direct edge", [d["rel"] for d in w["direct"]] == ["INTERACTS_WITH"], w)
check("between: the topic both connect to", TID["Bleeding"] in [v["id"] for v in w["via"]], w["via"])
check("between: passages naming both", PID["Bleeding"] in w["both"], w["both"])
check("doc topics, own topic first", g.doc_topics([TID["Bleeding"]]) ==
      {TID["Bleeding"]: [TID["Bleeding"], TID["Warfarin"], TID["Ibuprofen"]]})
check("related comes from links", g.related(TID["Hypothermia"]) == [TID["Headache"]])

# ---------- core: the explore_topic tool and topics under search results ----------

import core  # noqa: E402

check("explore_topic is offered when there's a map", "explore_topic" in
      [t["function"]["name"] for t in core.tools_for(lib)])
text, event = core.explore_topic(lib, "ibuprofen", "warfarin")
check("explore_topic's text names the neighbours with passage ids", "Warfarin" in text and f"[id {PID['Ibuprofen']}]"
      in text, text[:300])
check("explore_topic's event names the two topics", event and event["name"] == "Ibuprofen"
      and event["with"] == "Warfarin", event)
text, event = core.explore_topic(lib, "zzqx")
check("an unknown topic says so", "No topic called" in text and event is None, text)
tops = core.result_topics(lib, [{"id": PID["Bleeding"]}, {"id": PID["Warfarin"]}])
check("search results' topics, most common first", [t["name"] for t in tops][:2] == ["Warfarin", "Bleeding"]
      or [t["name"] for t in tops][:1] == ["Bleeding"], tops)


class NoMap:  # a library without a topic map (an older library)
    def graph(self):
        return None, "no-graph"


check("no map: explore_topic isn't offered", "explore_topic" not in
      [t["function"]["name"] for t in core.tools_for(NoMap())])
check("no map: the tool says so", core.explore_topic(NoMap(), "x")[0] == core.NO_TOPIC_MAP)

# ---------- graph_viz: the Topic map page's pictures ----------

from library import graph_viz  # noqa: E402

if not graph_viz.available():
    print("SKIP graph_viz checks: neo4j-viz is not installed")
else:
    nodes, rels = graph_viz.neighbourhood(g, TID["Ibuprofen"])
    check("a topic's picture has it and its typed neighbours",
          {n.id for n in nodes} == {TID["Ibuprofen"], TID["Warfarin"], TID["Headache"], TID["Bleeding"]},
          [n.caption for n in nodes])
    check("its lines read as relations", {r.caption for r in rels} == {"interacts with", "side effect of"},
          [r.caption for r in rels])
    check("the picked topic is drawn bigger", max(nodes, key=lambda n: n.size).id == TID["Ibuprofen"])
    nodes, rels = graph_viz.neighbourhood(g, TID["Hypothermia"])
    check("few typed edges: linked topics are added, grey", any(r.caption == "related" for r in rels),
          [r.caption for r in rels])
    nodes, rels = graph_viz.connect(g, TID["Ibuprofen"], TID["Warfarin"])
    check("two topics: the direct line and the topic between them",
          TID["Bleeding"] in {n.id for n in nodes} and len(rels) == 3, ([n.caption for n in nodes], len(rels)))
    nodes, rels = graph_viz.slice_view(g, kinds=["Medicine"])
    check("a slice keeps only edges between the kinds asked for", [r.caption for r in rels] == ["interacts with"],
          [r.caption for r in rels])
    nodes, rels = graph_viz.slice_view(g, sources=["wikimed"], relations=["SYMPTOM_OF"])
    check("a slice by source and relation", [(r.source, r.target) for r in rels] ==
          [(TID["Shivering"], TID["Hypothermia"])], rels)
    nodes, rels = graph_viz.expand(g, TID["Warfarin"], have=[TID["Ibuprofen"]])
    out = graph_viz.as_json(nodes, rels)
    check("expanding adds new topics only, with lines to the ones on screen",
          str(TID["Ibuprofen"]) not in {n["id"] for n in out["nodes"]}  # NVL ids are strings
          and any(str(TID["Ibuprofen"]) in (r["from"], r["to"]) for r in out["relationships"]), out)
    check("lines carry their evidence passage", any(r["properties"].get("evidence") == PID["Warfarin"]
                                                    for r in out["relationships"]), out["relationships"])
    opts = graph_viz.options(g)
    check("the slice options list kinds, sources and relations with counts",
          {k["kind"] for k in opts["kinds"]} == {"Medicine", "Symptom", "Condition"}
          and {s["source"] for s in opts["sources"]} == {"nhs-medicines", "wikimed"}, opts)
    html = graph_viz.render(*graph_viz.neighbourhood(g, TID["Ibuprofen"]))
    check("the picture is a page that works offline (NVL inline, no outside scripts)",
          "graph_" in html and "<script src=\"http" not in html and len(html) > 100_000, len(html))
    from neo4j_viz import Node  # noqa: E402
    bad = graph_viz.render([Node(id="1", caption="</script><script>alert(1)</script>",
                                 properties={"name": "</script>&"})], [])
    check("a topic name can't end the picture's script", "alert(1)</script>" not in bad
          and bad.count("</script>") == html.count("</script>"), bad.count("</script>"))

# ---------- the server: /map and /api/graph/* ----------

import server  # noqa: E402

httpd = server.make_server(0)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
port = server.PORT = httpd.server_address[1]


def get(path, token=True):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"X-Token": server.TOKEN} if token else {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read()
            return r.status, (json.loads(body) if r.headers.get_content_type() == "application/json" else
                              body.decode())
    except urllib.error.HTTPError as e:
        return e.code, None


code, page = get("/map", token=False)
check("/map is served with the token filled in", code == 200 and server.TOKEN in page and "{{TOKEN}}" not in page, code)
check("/api/graph/* needs the token", get("/api/graph/options", token=False)[0] == 403)
check("status reports the map", get("/api/status")[1]["graph"]["status"] == "on")
code, opts = get("/api/graph/options")
if graph_viz.available():
    check("options", code == 200 and opts["status"] == "on" and opts["kinds"], opts)
    code, view = get("/api/graph/view?mode=topic&name=ibuprofen")
    check("view a topic", code == 200 and view["nodes"] == 4 and view["html"].lstrip().startswith("<"), {k: v for k, v in
                                                                                                (view or {}).items() if k != "html"})
    code, view = get("/api/graph/view?mode=connect&a=ibuprofen&b=warfarin")
    check("view two topics", view["nodes"] == 3 and [t["name"] for t in view["topics"]] == ["Ibuprofen", "Warfarin"],
          {k: v for k, v in view.items() if k != "html"})
    check("view a slice", get("/api/graph/view?mode=slice&kinds=Medicine")[1]["relationships"] == 1)
    check("an unknown topic is named back", get("/api/graph/view?mode=topic&name=zzqx")[1].get("missing") == "zzqx")
    code, more = get(f"/api/graph/expand?id={TID['Warfarin']}")
    check("expand", code == 200 and more["nodes"] and more["relationships"], more)
    check("expand checks its id", get("/api/graph/expand?id=x")[0] == 400)
    check("expand: an unknown topic is a 404", get("/api/graph/expand?id=999999")[0] == 404)
    code, more = get(f"/api/graph/expand?id={TID['Warfarin']}&have={TID['Warfarin']},{TID['Ibuprofen']}")
    check("expand leaves out the topics already on screen, the clicked one too",
          code == 200 and not {str(TID["Warfarin"]), str(TID["Ibuprofen"])} & {n["id"] for n in more["nodes"]}
          and more["relationships"], more)
else:
    check("without neo4j-viz the page says why", opts["status"] == "no-viz", opts)
check("/api/topic for the side panel", get("/api/topic?name=ibuprofen&with=warfarin")[1]["explore"]["with"]["direct"])
check("only the app's own pages open in a window", not server.open_page_window("https://example.com", "x")
      and not server.open_page_window("/map", "x"))  # no app window in a test: the page opens a tab instead
httpd.shutdown()
graph.forget()

print(f"{'FAILED ' + str(len(failures)) if failures else 'all passed'}: {len(failures)} of the checks above failed"
      if failures else "graph_test: all checks passed")
sys.exit(1 if failures else 0)
