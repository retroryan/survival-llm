// The Topic map page: pictures of the library's topic map (library/graph_viz.py draws them with neo4j-viz).
// The picture runs in a frame; this page finds its NVL object there to grow it when a topic is clicked.
const token = document.querySelector('meta[name="token"]').content;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const frame = $("map-frame"), message = $("map-message"), side = $("side-body");
let mode = "topic", nvl = null, grown = new Set(), request = 0, options = null;

async function api(path) {
  const resp = await fetch(path, { headers: { "X-Token": token } });
  if (resp.status === 403) throw new Error("This page is out of date. Open the topic map again from the app.");
  return resp.json();
}

function setMode(m) {
  mode = m;
  for (const b of document.querySelectorAll(".map-modes button")) b.setAttribute("aria-selected", String(b.dataset.mode === m));
  for (const d of document.querySelectorAll("[data-for]")) d.hidden = d.dataset.for !== m;
  $("f-name").required = m === "topic";
  $("f-a").required = $("f-b").required = m === "connect";
}

function say(text) { message.textContent = text; message.hidden = false; }

async function loadOptions() {
  options = await api("/api/graph/options");
  if (options.status !== "on") { say(options.why || "This library has no topic map yet."); return false; }
  const pick = new Set(["Condition", "Medicine"]);
  $("f-kinds").innerHTML = options.kinds.map((k) => `<label><input type="checkbox" value="${esc(k.kind)}"
    ${pick.has(k.kind) ? "checked" : ""}> ${esc(k.kind)}</label>`).join("");
  $("f-source").innerHTML += options.sources.map((s) => `<option value="${esc(s.source)}">${esc(s.source)}
    (${s.edges.toLocaleString()})</option>`).join("");
  $("f-relation").innerHTML += options.relations.map((r) => `<option value="${esc(r.relation)}">${esc(r.reading)}
    (${r.edges.toLocaleString()})</option>`).join("");
  $("legend").innerHTML = `<span style="--dot:${options.focus_color}">picked</span>`
    + options.kinds.map((k) => `<span style="--dot:${options.colors[k.kind]}">${esc(k.kind.toLowerCase())}</span>`).join("")
    + `<span style="--dot:#c3cad3">linked only</span>`;
  return true;
}

function query() {
  const q = new URLSearchParams({ mode });
  if (mode === "topic") { q.set("name", $("f-name").value.trim()); q.set("hops", $("f-hops").value); }
  if (mode === "connect") { q.set("a", $("f-a").value.trim()); q.set("b", $("f-b").value.trim()); }
  if (mode === "slice") {
    q.set("kinds", [...$("f-kinds").querySelectorAll("input:checked")].map((i) => i.value).join(","));
    q.set("sources", $("f-source").value);
    q.set("relations", $("f-relation").value);
  }
  return q;
}

async function show() {
  const mine = ++request, q = query();
  history.replaceState(null, "", `/map?${q}`);
  say("Drawing…");
  nvl = null;
  grown = new Set();
  let data;
  try { data = await api(`/api/graph/view?${q}`); } catch (e) { say(e.message); return; }
  if (mine !== request) return;
  if (data.missing !== undefined) { say(`No topic called “${data.missing}”. Try another name.`); return; }
  if (data.empty || !data.html) { say(data.why || "Nothing to draw for that."); return; }
  const bg = getComputedStyle(document.body).backgroundColor, fg = getComputedStyle(document.body).color;
  frame.onload = () => { if (mine === request) hook(data); };
  frame.srcdoc = `<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;height:100%;overflow:hidden;
    background:${bg};color:${fg};font-family:system-ui,sans-serif}</style></head><body>${data.html}</body></html>`;
  if (data.topics?.length) {
    for (const t of data.topics) grown.add(String(t.id));
    showTopic(data.topics[0].name, data.topics[1]?.name);
  }
}

// Find the picture's NVL object (neo4j-viz names it graph_<random>) and listen for clicks on it.
function hook(data) {
  const win = frame.contentWindow, doc = frame.contentDocument;
  const key = Object.keys(win).find((k) => k.startsWith("graph_") && win[k]?.nvl);
  if (!key) { say("The picture didn't load."); return; }
  nvl = win[key].nvl;
  message.hidden = true;
  if (data.nodes < 400) setTimeout(() => fit(), 900);  // NVL starts zoomed out; a big slice stays that way
  if (data.nodes >= 1000) side.insertAdjacentHTML("afterbegin", `<p class="meta">${data.nodes.toLocaleString()} topics,
    ${data.relationships.toLocaleString()} lines: the strongest ones only.</p>`);
  let down = null;
  doc.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY }; }, true);
  doc.addEventListener("pointerup", (e) => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;  // a drag, not a click
    const hits = nvl.getHits(e, ["node", "relationship"]).nvlTargets;
    const node = hits.nodes[0]?.data, rel = hits.relationships[0]?.data;
    if (node) clickNode(node);
    else if (rel) showLine(rel);
  }, true);
}

async function clickNode(node) {
  showTopic(node.properties?.name || node.caption);
  if (grown.has(String(node.id))) return;
  grown.add(String(node.id));
  // send what's on screen, so lines to those topics come back and the clicked topic keeps its look
  const onScreen = nvl.getNodes().map((n) => n.id).slice(0, 2000).join(",");
  const resp = await fetch("/api/graph/expand?" + new URLSearchParams({ id: node.id, have: onScreen }),
    { headers: { "X-Token": token } });
  if (!resp.ok || !nvl) return;
  const more = await resp.json();
  const haveNodes = new Set(nvl.getNodes().map((n) => String(n.id)));
  const haveRels = new Set((nvl.getRelationships?.() || []).map((r) => String(r.id)));
  const nodes = more.nodes.filter((n) => !haveNodes.has(String(n.id)));
  const rels = more.relationships.filter((r) => !haveRels.has(String(r.id)));
  if (nodes.length || rels.length) nvl.addAndUpdateElementsInGraph(nodes, rels);
  if (nvl.getNodes().length < 400) setTimeout(() => fit(), 900);
}

function fit() {
  try { nvl?.fit(nvl.getNodes().map((n) => n.id), { animated: true }); } catch { /* older NVL: leave the zoom */ }
}

async function showTopic(name, other = "") {
  const mine = ++showTopic.n;
  side.innerHTML = `<h2>${esc(name)}</h2><p class="meta">Loading…</p>`;
  const data = await api(`/api/topic?name=${encodeURIComponent(name)}&with=${encodeURIComponent(other || "")}`);
  if (mine !== showTopic.n) return;
  const ex = data.explore;
  if (!ex) { side.innerHTML = `<h2>${esc(name)}</h2><p class="meta">Nothing more on this topic.</p>`; return; }
  const t = ex.topic, info = data.passages || {};
  let html = `<div><h2>${esc(t.name)}</h2><div class="meta">${esc((t.kind || "topic").toLowerCase())}</div></div>
    <div class="actions">
      ${t.passage_id ? `<button type="button" class="ghost" data-read="${t.passage_id}">Main article</button>` : ""}
      <button type="button" class="ghost" data-centre="${esc(t.name)}">Centre the map on it</button>
    </div>`;
  const w = ex.with;
  if (w) {
    html += `<h3>With ${esc(w.topic.name)}</h3>` + (w.direct.length ? w.direct.map((e) => `<div>${esc(t.name)}
      ${esc((e.direction === "in" ? `← ${e.rel}` : e.rel).toLowerCase().replaceAll("_", " "))} ${esc(w.topic.name)}${e.evidence
      ? ` · <button type="button" class="linklike ev" data-read="${e.evidence}">${esc(info[e.evidence]?.title || "where")}</button>` : ""}</div>`).join("")
      : `<div class="meta">No direct line between them.</div>`)
      + (w.via.length ? `<div class="meta">Through: ${w.via.map((v) => esc(v.name)).join(", ")}</div>` : "");
  }
  for (const g of ex.groups) {
    html += `<h3>${esc(g.heading)}</h3>` + g.items.map((i) => `<div>${esc(i.name)}${i.evidence
      ? ` · <button type="button" class="linklike ev" data-read="${i.evidence}">${esc(info[i.evidence]?.title || "where")}</button>` : ""}</div>`).join("");
  }
  side.innerHTML = html;
  wire();
}
showTopic.n = 0;

async function showLine(rel) {
  const p = rel.properties || {};
  side.innerHTML = `<h2>${esc(p.relation || rel.caption)}</h2>
    <p class="meta">${p.how === "infobox" ? "From the infobox" : p.section ? `Listed under “${esc(p.section)}”` : "The two articles link to each other"}
    ${p.source ? ` · ${esc(p.source)}` : ""}</p><div id="line-passage"></div>`;
  if (p.evidence) readPassage(p.evidence, $("line-passage"));
}

async function readPassage(id, into = null) {
  const box = into || side;
  if (!into) side.innerHTML = "";
  box.innerHTML = `<p class="meta">Opening…</p>`;
  let doc;
  try {
    const resp = await fetch(`/api/article?id=${encodeURIComponent(id)}`, { headers: { "X-Token": token } });
    doc = resp.ok ? await resp.json() : null;
  } catch { doc = null; }
  if (!doc) { box.innerHTML = `<p class="error">Couldn't open that passage.</p>`; return; }
  const part = doc.parts.find((x) => x.id === doc.focus) || doc.parts[0];
  box.innerHTML = `<h3>${esc(doc.title)}</h3><div class="meta">${esc(doc.source)}</div>
    <div class="passage">${esc(part.text.slice(0, 2500))}${part.text.length > 2500 ? "…" : ""}</div>`;
}

function wire() {
  for (const b of side.querySelectorAll("[data-read]")) b.onclick = () => readPassage(+b.dataset.read);
  for (const b of side.querySelectorAll("[data-centre]")) {
    b.onclick = () => { setMode("topic"); $("f-name").value = b.dataset.centre; show(); };
  }
}

for (const b of document.querySelectorAll(".map-modes button")) b.onclick = () => setMode(b.dataset.mode);
$("map-form").onsubmit = (e) => { e.preventDefault(); show(); };

(async () => {
  const q = new URLSearchParams(location.search);
  setMode(["topic", "connect", "slice"].includes(q.get("mode")) ? q.get("mode") : q.get("a") ? "connect" : "topic");
  $("f-name").value = q.get("name") || q.get("topic") || "";
  $("f-a").value = q.get("a") || "";
  $("f-b").value = q.get("b") || "";
  if (q.get("hops")) $("f-hops").value = q.get("hops");
  try { if (!(await loadOptions())) return; } catch (e) { say(e.message); return; }
  if (q.get("sources")) $("f-source").value = q.get("sources");
  if (q.get("relations")) $("f-relation").value = q.get("relations");
  if (q.get("kinds")) {
    const want = new Set(q.get("kinds").split(","));
    for (const i of $("f-kinds").querySelectorAll("input")) i.checked = want.has(i.value);
  }
  if (mode === "slice" || $("f-name").value || ($("f-a").value && $("f-b").value)) show();
})();
