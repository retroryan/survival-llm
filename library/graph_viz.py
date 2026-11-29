"""Pictures of the topic map (graph.py) for the app's Topic map page, drawn with neo4j-viz (no Neo4j database: the
nodes and edges come from topics.sqlite). Three views:

  neighbourhood(g, tid)    a topic and its typed neighbours, one or two steps out
  connect(g, a, b)         how two topics connect: direct edges, and the topics between them
  slice_view(g, ...)       every typed edge among some kinds of topic, from some sources (the strongest first)

Each returns (nodes, relationships) as neo4j-viz objects; render() turns them into the page's HTML, and
as_json() into the dicts the page's JavaScript adds when a node is expanded. Fails soft: without neo4j-viz,
available() is False and the page says so. neo4j-viz (and the IPython it brings) loads the first time the page is
used, not when the app starts.
"""
import json
_viz = None  # the neo4j_viz module, once loaded; False if it isn't installed

try:
    from library.graph_schema import GROUPS, KINDS, RELATIONS
except ImportError:
    from graph_schema import GROUPS, KINDS, RELATIONS

# One colour per kind, readable on light and dark backgrounds.
KIND_COLORS = {"Condition": "#d1495b", "Symptom": "#f08a4b", "Treatment": "#2e86ab", "Medicine": "#3a7d44",
               "Hazard": "#8e44ad", "Procedure": "#00a6a6", "Equipment": "#7f8c8d", "Material": "#a0522d",
               "Food": "#c9a227", "Plant": "#6ab04c", "Animal": "#b56576", "Other": "#9aa5b1"}
FOCUS_COLOR = "#1d3557"
RELATED = "RELATED"  # a LINKS_TO neighbour, shown when a topic has few typed edges
READING = {rel: rel.lower().replace("_", " ") for rel in RELATIONS} | {RELATED: "related"}
MAX_NODES = 1500  # the canvas renderer draws labels and arrows; past this a picture is a hairball anyway
SLICE_EDGES = 1200


class _SafeJSON:
    @staticmethod
    def dumps(obj, **kw):
        return json.dumps(obj, **kw).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def available():
    global _viz
    if _viz is None:
        try:
            import neo4j_viz
            import neo4j_viz.nvl
            import neo4j_viz.options  # noqa: F401 - Layout, Renderer
            # neo4j-viz writes the nodes' JSON straight into a <script>: a topic name or heading with "</script>" in
            # it (from a pack or someone's own files) would end the script and run what follows. Its JSON escapes
            # < > & instead, which reads the same to the script.
            neo4j_viz.nvl.json = _SafeJSON
            _viz = neo4j_viz
        except ImportError:  # not installed in this copy of the app
            _viz = False
    return bool(_viz)


class _Builder:
    """Collects nodes and edges once each, so views can add the same topic from several directions."""

    def __init__(self, g, focus=(), size=22):
        self.g, self.focus, self.size = g, set(focus), size
        self.nodes, self.rels, self.rel_keys = {}, [], set()

    def node(self, tid, name=None, kind=None):
        if tid in self.nodes or len(self.nodes) >= MAX_NODES:
            return tid in self.nodes
        if name is None:
            t = self.g.topic(tid) or {}
            name, kind = t.get("name", "?"), t.get("kind")
        self.nodes[tid] = (name, kind or "Other")
        return True

    def edge(self, a, rel, b, **props):
        key = (min(a, b), max(a, b), rel) if rel in ("CONFUSED_WITH", "INTERACTS_WITH", "NOT_WITH", "SUBSTITUTE_FOR",
                                                       RELATED) else (a, b, rel)
        if key in self.rel_keys or a not in self.nodes or b not in self.nodes:
            return
        self.rel_keys.add(key)
        self.rels.append((a, rel, b, props))

    def typed(self, tid, per=8):
        """tid's typed neighbours, the strongest few per group, added with their edges. Returns their ids."""
        by_key = {}
        for rel, direction, other, w, how, sec, src, ev in self.g.edges(tid):
            by_key.setdefault((rel, direction), []).append((w, other, how, sec, src, ev))
        names = self.g.names([x[1] for v in by_key.values() for x in v])
        out = []
        for (rel, direction), _heading in GROUPS:
            for w, other, how, sec, src, ev in sorted(by_key.get((rel, direction), []), key=lambda x: -x[0])[:per]:
                name, kind = names.get(other, ("?", "Other"))
                if not self.node(other, name, kind):
                    continue
                a, b = (other, tid) if direction == "in" else (tid, other)
                self.edge(a, rel, b, how=how, section=sec or "", source=src or "", evidence=ev[0] if ev else None)
                out.append(other)
        return out

    def related(self, tid, limit):
        ids = [x for x in self.g.related(tid, limit + 4) if x != tid][:limit]
        names = self.g.names(ids)
        for x in ids:
            if x in names and self.node(x, *names[x]):
                self.edge(tid, RELATED, x)
        return ids

    def result(self):
        if not available():
            return [], []
        nodes = []
        for tid, (name, kind) in self.nodes.items():
            focus = tid in self.focus
            nodes.append(_viz.Node(id=tid, caption=name, size=self.size * 3 // 2 if focus else self.size,
                                   color=FOCUS_COLOR if focus else KIND_COLORS.get(kind, KIND_COLORS["Other"]),
                                   properties={"name": name, "kind": kind}))
        rels = []
        for a, rel, b, props in self.rels:
            rels.append(_viz.Relationship(id=f"{a}-{rel}-{b}", source=a, target=b, caption=READING[rel],
                                          **({"color": "#c3cad3"} if rel == RELATED else {}),
                                          properties={"relation": READING[rel], **{k: v for k, v in props.items()
                                                                                    if v not in (None, "")}}))
        return nodes, rels


def neighbourhood(g, tid, hops=1, per=8):
    """A topic, its typed neighbours and (with hops=2) theirs. A topic with few typed edges gets its strongest
    linked topics as well, drawn grey."""
    b = _Builder(g, focus=[tid])
    b.node(tid)
    first = b.typed(tid, per)
    if len(first) < 6:
        first += b.related(tid, 8 - len(first))
    if hops > 1:
        for x in first:
            b.typed(x, max(2, per // 3))
    return b.result()


def expand(g, tid, have=(), per=8):
    """The typed neighbours of tid (or linked ones, if it has none) to add to a picture that already shows have."""
    b = _Builder(g)
    for x in have:  # the nodes on screen, so edges to them are kept; dropped from the answer below
        b.nodes[x] = ("", "Other")
    b.node(tid)
    if not b.typed(tid, per):
        b.related(tid, 8)
    nodes, rels = b.result()
    have = set(have)
    return [n for n in nodes if n.id not in have], rels


def connect(g, a, c, limit=8):
    """The two topics, the typed edges between them, and topics with an edge to both (each with its two edges)."""
    b = _Builder(g, focus=[a, c])
    b.node(a)
    b.node(c)
    ends = {a: {}, c: {}}
    for end in (a, c):
        for rel, direction, other, w, how, sec, src, ev in g.edges(end):
            ends[end].setdefault(other, []).append((w, rel, direction, how, sec, src, ev))
    shared = sorted(set(ends[a]) & set(ends[c]) - {a, c},
                    key=lambda x: -(max(e[0] for e in ends[a][x]) + max(e[0] for e in ends[c][x])))[:limit]
    names = g.names(shared)
    for x in shared:
        b.node(x, *names.get(x, ("?", "Other")))

    def add(end, other):
        for w, rel, direction, how, sec, src, ev in ends[end].get(other, []):
            s, t = (other, end) if direction == "in" else (end, other)
            b.edge(s, rel, t, how=how, section=sec or "", source=src or "", evidence=ev[0] if ev else None)
    add(a, c)
    for x in shared:
        add(a, x)
        add(c, x)
    if not shared and c not in ends[a]:  # nothing typed: their link neighbours in common, drawn grey
        common = [x for x in g.related(a, 60) if x in set(g.related(c, 60))][:limit]
        for x, (name, kind) in g.names(common).items():
            b.node(x, name, kind)
            b.edge(a, RELATED, x)
            b.edge(c, RELATED, x)
    return b.result()


def slice_view(g, kinds=(), sources=(), relations=(), limit=SLICE_EDGES):
    """The strongest typed edges whose two ends are of the given kinds (any if none), from the given sources."""
    where, args = [], []
    if kinds:
        marks = ",".join("?" * len(kinds))
        where.append(f"a.kind IN ({marks}) AND b.kind IN ({marks})")
        args += list(kinds) * 2
    if sources:
        where.append(f"e.source IN ({','.join('?' * len(sources))})")
        args += list(sources)
    if relations:
        where.append(f"e.rel IN ({','.join('?' * len(relations))})")
        args += list(relations)
    rows = g._q("SELECT e.src, a.name, a.kind, e.rel, e.dst, b.name, b.kind, e.how, e.section, e.source, e.ev "
                "FROM edges e JOIN topics a ON a.id=e.src JOIN topics b ON b.id=e.dst"
                + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY e.w DESC LIMIT ?",
                args + [limit])
    bld = _Builder(g, size=12)
    for s, sn, sk, rel, d, dn, dk, how, sec, src, ev in rows:
        if bld.node(s, sn, sk) and bld.node(d, dn, dk):
            bld.edge(s, rel, d, how=how, section=sec or "", source=src or "",
                     evidence=int(ev.split(",")[0]) if ev else None)
    return bld.result()


def options(g):
    """What the slice view can filter by: kinds, sources and relations that have edges, with counts."""
    kinds = dict(g._q("SELECT kind, COUNT(*) FROM topics GROUP BY kind"))
    return {"kinds": [{"kind": k, "topics": kinds.get(k, 0)} for k in KINDS if kinds.get(k)],
            "sources": [{"source": s, "edges": n} for s, n in
                        g._q("SELECT source, COUNT(*) FROM edges GROUP BY source ORDER BY 2 DESC")],
            "relations": [{"relation": r, "reading": READING[r], "edges": n} for r, n in
                          g._q("SELECT rel, COUNT(*) FROM edges GROUP BY rel ORDER BY 2 DESC")],
            "colors": KIND_COLORS, "focus_color": FOCUS_COLOR}


def render(nodes, rels, big=False):
    """The picture as HTML (neo4j-viz's own page: NVL's script inline, so it works offline)."""
    vg = _viz.VisualizationGraph(nodes=nodes, relationships=rels)
    layout, renderer = _viz.options.Layout, _viz.options.Renderer
    import warnings
    with warnings.catch_warnings():  # it warns about the renderer it was asked for
        warnings.simplefilter("ignore")
        html = vg.render(layout=layout.FORCE_DIRECTED, renderer=renderer.WEB_GL if big else renderer.CANVAS,
                         width="100%", height="100vh", max_allowed_nodes=MAX_NODES + 10, show_hover_tooltip=True)
    return html.data


def as_json(nodes, rels):
    """The nodes and relationships as the dicts NVL takes (addAndUpdateElementsInGraph)."""
    return {"nodes": [n.to_dict() for n in nodes], "relationships": [r.to_dict() for r in rels]}
