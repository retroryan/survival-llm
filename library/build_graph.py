"""Build the library's topic map (relate.md, Phases 1 and 2). No model is called: topics, names and typed edges
come from the library's own links, infoboxes, headings and tags.

  .venv/bin/python library/build_graph.py all                 walk every wiki and Stack Exchange site, then load
  .venv/bin/python library/build_graph.py links [--only K,K]  walk only (the slow part: Wikipedia is about an hour)
  .venv/bin/python library/build_graph.py load [--only K,K]   build <library>/graph/ from the walks so far
  .venv/bin/python library/build_graph.py check               open the graph as the app does and explore a few topics

--only limits a test build to some sources (e.g. wikimed,nhs-medicines,medlineplus,wikem,se-outdoors). The walk's
files go in <library>/graph-work/ (a few GB for Wikipedia) and can be deleted after the load.
"""
import argparse
import os
import resource
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search  # noqa: E402

CHECK = ["hypothermia", "ibuprofen", "carbon monoxide poisoning", "frostbite", "giardia", "water purification",
         "tick bite", "dehydration"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["links", "load", "all", "check"])
    ap.add_argument("--library", default=search.LIB, help="the library folder (default: %(default)s)")
    ap.add_argument("--only", help="comma-separated source keys")
    ap.add_argument("--limit", type=int, help="walk about this many ZIM entries per source, spread over the file")
    ap.add_argument("--procs", type=int, default=max(2, (os.cpu_count() or 4) - 4))
    ap.add_argument("--topic", action="append", help="for check: a topic to explore (repeatable)")
    a = ap.parse_args()
    lib = os.path.abspath(a.library)
    only = set(a.only.split(",")) if a.only else None
    work = os.path.join(lib, "graph-work")
    os.makedirs(work, exist_ok=True)
    t = time.time()
    # import both steps now, not when each starts: a code change during the hour-long walk would otherwise load a new
    # graph_load against the old graph_schema the walk already imported
    import graph_links
    import graph_load
    if a.command in ("links", "all"):
        db = sqlite3.connect(f"file:{os.path.join(lib, 'index.sqlite')}?mode=ro", uri=True)
        graph_links.doc_index(db, work)
        keys = graph_links.sources(db, only)
        db.close()
        print(f"walking {len(keys)} sources: {', '.join(keys)}", flush=True)
        for key in keys:
            if graph_links.zim_for(key) is None:
                print(f"  {key}: no ZIM file here, skipped", flush=True)
                continue
            graph_links.walk(key, lib, work, limit=a.limit, procs=a.procs)
    if a.command in ("load", "all"):
        graph_load.load(lib, work, only)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 30 if sys.platform == "darwin" else 1 << 20)
        print(f"peak memory {peak:.1f} GB", flush=True)
    if a.command in ("check", "all"):
        check(lib, a.topic or CHECK)
    print(f"done in {(time.time() - t) / 60:.1f} min", flush=True)


def check(lib, topics):
    import graph
    search.use_folder(lib)
    library = search.Library(os.path.join(lib, "index.sqlite"))
    t = time.time()
    g, status = graph.get(lib, library.db)
    if not g:
        sys.exit(f"the topic map is off: {status} ({graph.WHY.get(status, '')})")
    print(f"opened in {time.time() - t:.1f} s: {g.status()}")
    for name in topics:
        found = g.resolve(name)
        if not found:
            print(f"\n== {name}: no topic")
            continue
        t = time.time()
        text = graph.describe(g.explore(found[0]["id"]), library.passage_info)
        print(f"\n== {name} -> {found[0]['name']} ({time.time() - t:.2f} s)\n{text}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    print(f"\npeak memory with the graph open: {rss:.0f} MB")


if __name__ == "__main__":
    main()
