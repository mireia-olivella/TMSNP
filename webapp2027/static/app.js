/* TMSNP 2027: autocomplete, TM topology SVG, client- and server-side tables (no external libraries). */
"use strict";

const COLORS = { 1: "#dc2626", 2: "#f97316", 0: "#2563eb", "-1": "#0f172a" };
const LABELS = { 1: "Pathogenic", 2: "Likely pathogenic", 0: "Non-pathogenic" };
const SRC = { uniprot: "UniProt", clinvar: "ClinVar", gnomad: "gnomAD" };
const tip = document.getElementById("tip");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function showTip(e, html) { tip.innerHTML = html; tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px"; }
function hideTip() { tip.style.display = "none"; }

/* ---------------------------------------------------------------- autocomplete */
document.querySelectorAll("input[data-suggest]").forEach(inp => {
  const list = document.createElement("div");
  list.className = "ac-list";
  inp.parentNode.appendChild(list);
  let timer, items = [], sel = -1;
  const render = () => {
    list.innerHTML = items.map((s, i) =>
      `<div class="ac-item${i === sel ? " sel" : ""}" data-i="${i}"><span><b>${esc(s.gene || s.entry_name)}</b> ${esc(s.entry_name)}</span><small>${esc(s.acc)}${s.in_db ? "" : " · no variants"}</small></div>`).join("");
    list.classList.toggle("open", items.length > 0);
  };
  const pick = i => { inp.value = items[i].acc; items = []; render(); };
  inp.addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      items = inp.value.trim().length < 2 ? [] : await (await fetch((document.body.dataset.suggestUrl || "/api/suggest") + "?q=" + encodeURIComponent(inp.value))).json();
      sel = -1; render();
    }, 150);
  });
  inp.addEventListener("keydown", e => {
    if (!items.length) return;
    if (e.key === "ArrowDown") { sel = Math.min(sel + 1, items.length - 1); render(); e.preventDefault(); }
    if (e.key === "ArrowUp") { sel = Math.max(sel - 1, 0); render(); e.preventDefault(); }
    if (e.key === "Enter" && sel >= 0) { pick(sel); e.preventDefault(); }
    if (e.key === "Escape") { items = []; render(); }
  });
  list.addEventListener("mousedown", e => { const it = e.target.closest(".ac-item"); if (it) { pick(+it.dataset.i); e.preventDefault(); } });
  inp.addEventListener("blur", () => setTimeout(() => { items = []; render(); }, 100));
});

/* ---------------------------------------------------------------- topology */
function drawTopology(svg, length, tms, variants, onClick, compact) {
  const NS = "http://www.w3.org/2000/svg", W = 1000, L = 20, R = 20;
  const H = compact ? 70 : 150, y0 = compact ? 40 : 75, tmH = 22;
  const x = p => L + (p - 0.5) / length * (W - L - R);
  const el = (tag, attrs, parent = svg) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); parent.appendChild(e); return e; };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  el("line", { x1: x(1), x2: x(length), y1: y0, y2: y0, class: "axis" });
  tms.forEach((t, i) => {
    const r = el("rect", { x: x(t.tm_start), y: y0 - tmH / 2, width: Math.max(2, x(t.tm_final) - x(t.tm_start)), height: tmH, rx: 4, class: "tm" });
    r.addEventListener("mousemove", e => showTip(e, `TM${i + 1}: ${t.tm_start}–${t.tm_final}`));
    r.addEventListener("mouseleave", hideTip);
    if (!compact && x(t.tm_final) - x(t.tm_start) > 18) el("text", { x: (x(t.tm_start) + x(t.tm_final)) / 2, y: y0 + 4, "text-anchor": "middle", style: "fill:#fff;font-weight:600;font-size:10px" }).textContent = i + 1;
  });
  [1, length].forEach(p => el("text", { x: x(p), y: H - 4, "text-anchor": p === 1 ? "start" : "end" }).textContent = p);
  // stack variants at the same position
  const stack = {};
  variants.forEach(v => {
    const up = v.pathogenic !== 0, key = v.snp_pos + (up ? "u" : "d");
    const k = stack[key] = (stack[key] || 0) + 1;
    const len = compact ? 22 : 18 + Math.min(k, 6) * 7, y1 = up ? y0 - tmH / 2 : y0 + tmH / 2, y2 = up ? y1 - len : y1 + len;
    const g = el("g", { class: "lp" });
    el("line", { x1: x(v.snp_pos), x2: x(v.snp_pos), y1, y2, stroke: COLORS[v.pathogenic], "stroke-width": 1.2, opacity: .7 }, g);
    el("circle", { cx: x(v.snp_pos), cy: y2, r: compact ? 5 : 3.6, fill: COLORS[v.pathogenic], stroke: "#fff", "stroke-width": 1 }, g);
    if (compact) el("text", { x: x(v.snp_pos), y: y2 - 8, "text-anchor": "middle", style: "fill:#0f172a;font-weight:700" }, g).textContent = `${v.aa_ref}${v.snp_pos}${v.aa_mut}`;
    g.addEventListener("mousemove", e => showTip(e, `<b>${esc(v.aa_ref)}${v.snp_pos}${esc(v.aa_mut)}</b>` + (LABELS[v.pathogenic] ? ` · ${LABELS[v.pathogenic]} · ${SRC[v.source] || ""}` : "")));
    g.addEventListener("mouseleave", hideTip);
    if (onClick) g.addEventListener("click", () => onClick(v));
  });
}

/* ---------------------------------------------------------------- client-side table (protein page) */
function initLocalTable(id, filterId, chipsId, countId) {
  const table = document.getElementById(id);
  if (!table) return;
  const tbody = table.tBodies[0], rows = [...tbody.rows], filter = document.getElementById(filterId), count = document.getElementById(countId);
  let cls = "";
  const apply = () => {
    const t = filter.value.trim().toLowerCase();
    let n = 0;
    rows.forEach(r => { const ok = (!cls || r.dataset.cls === cls) && (!t || r.textContent.toLowerCase().includes(t)); r.style.display = ok ? "" : "none"; n += ok; });
    count.textContent = `${n} of ${rows.length} variants`;
  };
  filter.addEventListener("input", apply);
  document.querySelectorAll(`#${chipsId} .chip`).forEach(c => c.addEventListener("click", () => {
    document.querySelectorAll(`#${chipsId} .chip`).forEach(x => x.classList.remove("on")); c.classList.add("on"); cls = c.dataset.cls; apply();
  }));
  table.querySelectorAll("th.sort").forEach(th => th.addEventListener("click", () => {
    const i = th.cellIndex, dir = th.classList.contains("asc") ? -1 : 1;
    table.querySelectorAll("th").forEach(h => h.classList.remove("asc", "desc")); th.classList.add(dir > 0 ? "asc" : "desc");
    const val = r => { const c = r.cells[i]; const v = c.dataset.v ?? c.textContent.trim(); return th.dataset.k === "num" || c.dataset.v ? parseFloat(v) : v; };
    rows.sort((a, b) => { const A = val(a), B = val(b); return (A > B ? 1 : A < B ? -1 : 0) * dir; }).forEach(r => tbody.appendChild(r));
  }));
  apply();
}

/* ---------------------------------------------------------------- server-side table (database page) */
function initServerTable(api, predictUrl, proteinUrl) {
  const st = { start: 0, length: 25, q: "", cls: "", source: "", sort: "gene", dir: "asc" };
  const tbody = document.querySelector("#dtable tbody"), info = document.getElementById("dinfo");
  const sci = x => x == null ? "–" : x < 1e-3 ? x.toExponential(2) : x.toFixed(4);
  let timer;
  const load = async () => {
    const r = await (await fetch(api + "?" + new URLSearchParams(st))).json();
    tbody.innerHTML = r.rows.map(v => `<tr>
      <td><a href="${proteinUrl.replace("ACC", v.acc)}"><b>${esc(v.gene)}</b></a></td><td>${esc(v.acc)}</td>
      <td class="num"><a href="${predictUrl}?protein=${v.acc}&pos=${v.snp_pos}&ref=${v.aa_ref}&mut=${v.aa_mut}">${v.snp_pos}</a></td>
      <td class="mono">${esc(v.aa_ref)}</td><td class="mono">${esc(v.aa_mut)}</td>
      <td><span class="badge b-${v.pathogenic}">${LABELS[v.pathogenic]}</span></td>
      <td><span class="badge b-src">${SRC[v.source]}</span></td>
      <td class="small">${esc(v.snp_rs || (v.snp_id || "").replace(/^BIG_/, ""))}</td>
      <td class="num">${sci(v.gnomad_freq)}</td>
      <td class="small fam">${(v.pfam || []).map(f => `<a href="https://www.ebi.ac.uk/interpro/entry/pfam/${esc(f.pfam)}/" target="_blank" rel="noopener" title="${esc(f.name || "")} (${esc(f.pfam)})">${esc(f.short || f.name || f.pfam)}</a>`).join(", ") || "–"}</td></tr>`).join("")
      || `<tr><td colspan="10" class="muted">No variants match.</td></tr>`;
    info.textContent = r.total ? `${(st.start + 1).toLocaleString()}–${Math.min(st.start + st.length, r.total).toLocaleString()} of ${r.total.toLocaleString()}` : "0 results";
    document.getElementById("dprev").disabled = st.start === 0;
    document.getElementById("dnext").disabled = st.start + st.length >= r.total;
  };
  document.getElementById("dq").addEventListener("input", e => { clearTimeout(timer); timer = setTimeout(() => { st.q = e.target.value; st.start = 0; load(); }, 250); });
  document.getElementById("dsrc").addEventListener("change", e => { st.source = e.target.value; st.start = 0; load(); });
  document.getElementById("dlen").addEventListener("change", e => { st.length = +e.target.value; st.start = 0; load(); });
  document.querySelectorAll("#dcls .chip").forEach(c => c.addEventListener("click", () => {
    document.querySelectorAll("#dcls .chip").forEach(x => x.classList.remove("on")); c.classList.add("on"); st.cls = c.dataset.v; st.start = 0; load();
  }));
  document.querySelectorAll("#dtable th.sort").forEach(th => th.addEventListener("click", () => {
    st.dir = st.sort === th.dataset.s && st.dir === "asc" ? "desc" : "asc"; st.sort = th.dataset.s;
    document.querySelectorAll("#dtable th").forEach(h => h.classList.remove("asc", "desc")); th.classList.add(st.dir); load();
  }));
  document.getElementById("dprev").addEventListener("click", () => { st.start = Math.max(0, st.start - st.length); load(); });
  document.getElementById("dnext").addEventListener("click", () => { st.start += st.length; load(); });
  load();
}


/* AlphaFold DB model of the protein with the queried residue as a sphere on its C-alpha. The file address comes from the
   AlphaFold DB API, so it follows the current model version. */
async function initAlphaFoldViewer(card) {
  const view = card.querySelector("#af-view"), note = card.querySelector("#af-note");
  const { acc, ref, mut } = card.dataset, pos = Number(card.dataset.pos);
  const fail = msg => { view.style.display = "none"; note.textContent = msg; };
  if (typeof $3Dmol === "undefined") return fail("The 3D viewer could not be loaded.");
  try {
    const r = await fetch("https://alphafold.ebi.ac.uk/api/prediction/" + encodeURIComponent(acc));
    if (r.status === 404) return fail("No AlphaFold model is available for this protein in the AlphaFold Database.");
    if (!r.ok) throw new Error("API " + r.status);
    const entry = (await r.json()).find(e => e.modelEntityId === "AF-" + acc + "-F1");
    if (!entry) return fail("No AlphaFold model is available for this protein in the AlphaFold Database.");
    const f = await fetch(entry.pdbUrl);
    if (!f.ok) throw new Error("model " + f.status);
    const viewer = $3Dmol.createViewer(view, { backgroundColor: "white" });
    viewer.addModel(await f.text(), "pdb");
    const plddt = b => b > 90 ? "#0053d6" : b > 70 ? "#65cbf3" : b > 50 ? "#ffdb13" : "#ff7d45";
    viewer.setStyle({}, { cartoon: { colorfunc: a => plddt(a.b), opacity: 0.8 } });
    const ca = viewer.selectedAtoms({ resi: pos, atom: "CA" })[0];
    const THREE = { A: "ALA", R: "ARG", N: "ASN", D: "ASP", C: "CYS", Q: "GLN", E: "GLU", G: "GLY", H: "HIS", I: "ILE",
      L: "LEU", K: "LYS", M: "MET", F: "PHE", P: "PRO", S: "SER", T: "THR", W: "TRP", Y: "TYR", V: "VAL" };
    if (!ca || ca.resn !== THREE[ref]) return fail("The AlphaFold model does not match the UniProt sequence at this position, so the residue is not mapped.");
    // turn the model so that the residue faces the viewer
    const cas = viewer.selectedAtoms({ atom: "CA" }), mean = k => cas.reduce((t, a) => t + a[k], 0) / cas.length;
    const c = { x: mean("x"), y: mean("y"), z: mean("z") }, dx = ca.x - c.x, dy = ca.y - c.y, dz = ca.z - c.z;
    const size = Math.sqrt(cas.reduce((t, a) => t + (a.x - c.x) ** 2 + (a.y - c.y) ** 2 + (a.z - c.z) ** 2, 0) / cas.length);
    viewer.addStyle({ resi: pos }, { stick: { radius: 0.2 } });
    viewer.addSphere({ center: { x: ca.x, y: ca.y, z: ca.z }, radius: Math.max(2, size * 0.07), color: "#dc2626" });
    viewer.addLabel(ref + pos + mut, { position: { x: ca.x, y: ca.y, z: ca.z }, alignment: "bottomLeft", screenOffset: { x: 22, y: 22 },
      fontSize: 14, fontColor: "white", backgroundColor: "#0f172a", backgroundOpacity: 0.85, inFront: true });
    viewer.zoomTo();
    viewer.rotate(-Math.atan2(dx, dz) * 180 / Math.PI, "y");
    viewer.rotate(Math.atan2(dy, Math.hypot(dx, dz)) * 180 / Math.PI, "x");
    viewer.zoom(1.3);
    viewer.render();
    note.innerHTML = 'Drag to rotate, scroll to zoom. Coloured by confidence (pLDDT): <b style="color:#0053d6">&gt;90</b>, ' +
      '<b style="color:#2a9fcf">70\u201390</b>, <b style="color:#b38f00">50\u201370</b>, <b style="color:#ff7d45">&lt;50</b>. Source: ' +
      '<a href="https://alphafold.ebi.ac.uk/entry/' + encodeURIComponent(acc) + '" target="_blank" rel="noopener">AlphaFold Database</a>, model v' + Number(entry.latestVersion) + ".";
  } catch (e) {
    console.error(e);
    fail("The AlphaFold model could not be loaded.");
  }
}
