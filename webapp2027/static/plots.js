/* TMSNP 2027: compact TM schematic, snake plot of the TM helices and variant-coloured AlphaFold model.
   No external libraries except 3Dmol.js, which is loaded on demand by the structure viewer. */
"use strict";

const NS_SVG = "http://www.w3.org/2000/svg";

function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(NS_SVG, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}

/* ------------------------------------------------- compact coordinate scale
   The informative parts of a membrane protein are the helices and the annotated positions; the
   terminal tails and the long intracellular loops only shrink everything else. keepRegions() builds
   the intervals worth showing (helices and variant positions, with a small margin); compactScale()
   maps a residue position to x so that those intervals are drawn to scale and everything between
   them collapses to a fixed-width ellipsis. */
function keepRegions(length, tms, variants, pad) {
  const iv = [];
  tms.forEach(t => iv.push([Math.max(1, t.tm_start - pad), Math.min(length, t.tm_final + pad)]));
  (variants || []).forEach(v => iv.push([Math.max(1, v.snp_pos - 3), Math.min(length, v.snp_pos + 3)]));
  iv.sort((a, b) => a[0] - b[0]);
  const out = [];
  iv.forEach(r => {
    const last = out[out.length - 1];
    if (last && r[0] <= last[1] + pad) last[1] = Math.max(last[1], r[1]);
    else out.push(r.slice());
  });
  return out;
}

function compactScale(length, regions, x0, x1, gapW) {
  const kept = regions.reduce((s, r) => s + (r[1] - r[0] + 1), 0);
  const gaps = [];                                   // stretches that are not drawn to scale
  if (regions.length && regions[0][0] > 1) gaps.push([1, regions[0][0] - 1]);
  for (let i = 1; i < regions.length; i++) gaps.push([regions[i - 1][1] + 1, regions[i][0] - 1]);
  if (regions.length && regions[regions.length - 1][1] < length) gaps.push([regions[regions.length - 1][1] + 1, length]);
  const scale = (x1 - x0 - gaps.length * gapW) / Math.max(1, kept);
  const starts = [];                                 // x where each kept region begins
  let x = x0;
  regions.forEach((r, i) => {
    if (gaps.some(g => g[1] === r[0] - 1)) x += gapW;
    starts.push(x);
    x += (r[1] - r[0] + 1) * scale;
  });
  const marks = gaps.map(g => {                      // x of each ellipsis, for drawing
    const before = regions.findIndex(r => r[0] === g[1] + 1);
    const xm = before >= 0 ? starts[before] - gapW / 2 : x + gapW / 2;
    return { from: g[0], to: g[1], x: xm };
  });
  const pos = p => {
    for (let i = 0; i < regions.length; i++) {
      const r = regions[i];
      if (p < r[0]) return starts[i];
      if (p <= r[1]) return starts[i] + (p - r[0] + 0.5) * scale;
    }
    return x;
  };
  return { pos, marks, scale };
}

/* Compact version of drawTopology(): same drawing, non-linear axis, ellipses for what is skipped. */
function drawTopologyCompact(svg, length, tms, variants, onClick, compact) {
  const W = 1000, L = 24, R = 24, H = compact ? 92 : 150, y0 = compact ? 60 : 75, tmH = 22;
  const regions = keepRegions(length, tms, variants, compact ? 6 : 10);
  const sc = compactScale(length, regions, L, W - R, 26);
  const x = sc.pos;
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svgEl("line", { x1: L, x2: W - R, y1: y0, y2: y0, class: "axis" }, svg);
  sc.marks.forEach(m => {
    const t = svgEl("text", { x: m.x, y: y0 + 5, "text-anchor": "middle",
                              style: "fill:var(--muted,#64748b);font-weight:700;font-size:13px" }, svg);
    t.textContent = "⋯";
    t.addEventListener("mousemove", e => showTip(e, `${m.to - m.from + 1} residues not shown (${m.from}–${m.to})`));
    t.addEventListener("mouseleave", hideTip);
  });
  tms.forEach((t, i) => {
    const r = svgEl("rect", { x: x(t.tm_start), y: y0 - tmH / 2, width: Math.max(2, x(t.tm_final) - x(t.tm_start)),
                              height: tmH, rx: 4, class: "tm" }, svg);
    r.addEventListener("mousemove", e => showTip(e, `TM${i + 1}: ${t.tm_start}–${t.tm_final}`));
    r.addEventListener("mouseleave", hideTip);
    if (!compact && x(t.tm_final) - x(t.tm_start) > 18)
      svgEl("text", { x: (x(t.tm_start) + x(t.tm_final)) / 2, y: y0 + 4, "text-anchor": "middle",
                      style: "fill:#fff;font-weight:600;font-size:10px" }, svg).textContent = i + 1;
  });
  svgEl("text", { x: L, y: H - 4, "text-anchor": "start" }, svg).textContent = regions.length ? regions[0][0] : 1;
  svgEl("text", { x: W - R, y: H - 4, "text-anchor": "end" }, svg).textContent =
    regions.length ? regions[regions.length - 1][1] : length;
  const stack = {};
  (variants || []).forEach(v => {
    const up = v.pathogenic !== 0, key = v.snp_pos + (up ? "u" : "d");
    const k = stack[key] = (stack[key] || 0) + 1;
    const len = compact ? 22 : 18 + Math.min(k, 6) * 7;
    const y1 = up ? y0 - tmH / 2 : y0 + tmH / 2, y2 = up ? y1 - len : y1 + len;
    const g = svgEl("g", { class: "lp" }, svg);
    svgEl("line", { x1: x(v.snp_pos), x2: x(v.snp_pos), y1, y2, stroke: COLORS[v.pathogenic], "stroke-width": 1.2, opacity: .7 }, g);
    svgEl("circle", { cx: x(v.snp_pos), cy: y2, r: compact ? 5 : 3.6, fill: COLORS[v.pathogenic], stroke: "#fff", "stroke-width": 1 }, g);
    if (compact)
      svgEl("text", { x: x(v.snp_pos), y: y2 - 8, "text-anchor": "middle", style: "fill:#0f172a;font-weight:700" }, g)
        .textContent = `${v.aa_ref}${v.snp_pos}${v.aa_mut}`;
    g.addEventListener("mousemove", e => showTip(e,
      `<b>${esc(v.aa_ref)}${v.snp_pos}${esc(v.aa_mut)}</b>` +
      (LABELS[v.pathogenic] ? ` · ${LABELS[v.pathogenic]} · ${SRC[v.source] || ""}` : "")));
    g.addEventListener("mouseleave", hideTip);
    if (onClick) g.addEventListener("click", () => onClick(v));
  });
}

/* Label that colours a position with several variants: pathogenic, then likely pathogenic, then non-pathogenic. */
function worstLabel(vs) { return [1, 2, 0].find(k => vs.some(v => v.pathogenic === k)); }

/* ------------------------------------------------- snake plot
   One column of residues per TM helix, snaking as in the classic GPCR diagrams. Each helix is drawn
   in the direction UniProt gives it, so that the cytoplasmic side is always at the bottom; where the
   topology is not annotated, every helix runs from its N-terminal end downwards and the plot says so.
   Loops and the terminal tails are not drawn: this is a TM database. A residue is coloured by the
   labelled variants it carries. */
function drawSnake(svg, seq, tms, variants, onClick) {
  const perRow = 4, r = 10.5, dx = 23, dy = 20, top = 52, colW = 118, left = 30;
  const byPos = {};
  (variants || []).forEach(v => (byPos[v.snp_pos] = byPos[v.snp_pos] || []).push(v));
  const rows = Math.max(...tms.map(t => Math.ceil((t.tm_final - t.tm_start + 1) / perRow)), 1);
  const known = tms.length > 0 && tms.every(t => t.cyto_first !== null && t.cyto_first !== undefined);
  const W = Math.max(left * 2 + tms.length * colW, known ? 178 : 520), H = top + rows * dy + 44;   // room for the side text
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.style.width = W + "px";
  // membrane band
  svgEl("rect", { x: 0, y: top - 14, width: W, height: rows * dy + 16, fill: "var(--mem,#f1f5f9)", rx: 8 }, svg);
  const side = (y, t) => svgEl("text", { x: 6, y, style: "fill:var(--muted,#64748b);font-size:11px" }, svg).textContent = t;
  side(12, known ? "Non-cytoplasmic side"
                 : "Membrane orientation not annotated in UniProt: helices drawn from the N-terminal end down");
  if (known) side(H - 8, "Cytoplasmic side");
  tms.forEach((t, i) => {
    const x0 = left + i * colW, down = !known || !t.cyto_first;   // true: the N-terminal end is at the top
    const n = t.tm_final - t.tm_start + 1;
    svgEl("text", { x: x0 + dx * 1.5, y: top - 20, "text-anchor": "middle",
                    style: "fill:var(--muted,#64748b);font-weight:600;font-size:11px" }, svg).textContent = "TM" + (i + 1);
    for (let k = 0; k < n; k++) {
      const pos = down ? t.tm_start + k : t.tm_final - k;
      const row = Math.floor(k / perRow), inRow = k % perRow;
      const even = row % 2 === 0;                          // snake: alternate left-to-right
      const cx = x0 + (even ? inRow : perRow - 1 - inRow) * dx + dx / 2;
      const cy = top + row * dy + r;
      const vs = byPos[pos] || [];
      const worst = vs.length ? worstLabel(vs) : null;
      const g = svgEl("g", { class: vs.length ? "lp" : "" }, svg);
      svgEl("circle", { cx, cy, r, fill: vs.length ? COLORS[worst] : "var(--chip,#e2e8f0)",
                        stroke: "#fff", "stroke-width": 1.2 }, g);
      svgEl("text", { x: cx, y: cy + 3.6, "text-anchor": "middle",
                      style: `font-size:10px;font-weight:600;fill:${vs.length ? "#fff" : "var(--muted,#64748b)"}` }, g)
        .textContent = seq ? seq[pos - 1] || "" : "";
      g.addEventListener("mousemove", e => showTip(e, `<b>${seq ? esc(seq[pos - 1]) : ""}${pos}</b>` + (vs.length
        ? "<br>" + vs.map(v => `${esc(v.aa_ref)}${v.snp_pos}${esc(v.aa_mut)} · ${LABELS[v.pathogenic]}`).join("<br>")
        : "<br>no labelled variant")));
      g.addEventListener("mouseleave", hideTip);
      if (onClick) g.addEventListener("click", () => onClick(pos, vs));
    }
  });
}

/* ------------------------------------------------- AlphaFold model coloured by pathogenicity
   Same model source as the variant page (the AlphaFold API gives the current file URL), but here the
   cartoon is grey and every position with labelled variants carries a sphere coloured by its label.
   Clicking a sphere opens that position. */
function load3Dmol() {
  if (window.$3Dmol) return Promise.resolve();
  if (!window.__p3d) window.__p3d = new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = "https://cdn.jsdelivr.net/npm/3dmol@2.4.2/build/3Dmol-min.js";
    s.integrity = "sha384-zxWwO8usW1MzUHquSL3foT+Cw2ndelPQ5bNzHVYdKGiJ0vqvqQ8Y9XeKLmotffmQ";
    s.crossOrigin = "anonymous";
    s.onload = res; s.onerror = rej;
    document.head.appendChild(s);
  });
  return window.__p3d;
}

async function initAlphaFoldVariants(card, variants, onClick) {
  const view = card.querySelector("[data-af-view]") || document.getElementById("afv-view");
  const note = card.querySelector("[data-af-note]") || document.getElementById("afv-note");
  const acc = card.dataset.acc;
  const say = t => { if (note) note.textContent = t; };
  try {
    const meta = await (await fetch(`https://alphafold.ebi.ac.uk/api/prediction/${encodeURIComponent(acc)}`)).json();
    const url = meta && meta[0] && (meta[0].pdbUrl || meta[0].cifUrl);
    if (!url) { say("The AlphaFold database has no model for this entry."); return; }
    const text = await (await fetch(url)).text();
    await load3Dmol();
    const v = window.$3Dmol.createViewer(view, { backgroundColor: "white" });
    v.addModel(text, url.endsWith(".cif") ? "cif" : "pdb");
    v.setStyle({}, { cartoon: { color: "#cbd5e1" } });
    const byPos = {};
    (variants || []).forEach(x => (byPos[x.snp_pos] = byPos[x.snp_pos] || []).push(x));
    Object.entries(byPos).forEach(([pos, vs]) => {
      const worst = worstLabel(vs);
      const sel = { resi: +pos, atom: "CA" };
      v.setStyle(sel, { sphere: { color: COLORS[worst], radius: 1.7 } });
      v.addStyle({ resi: +pos }, { cartoon: { color: COLORS[worst] } });
      if (onClick) v.setClickable(sel, true, () => onClick(+pos, vs));
      v.setHoverable(sel, true,
        () => say(`${vs[0].aa_ref}${pos}: ` + vs.map(x => `${x.aa_ref}${x.snp_pos}${x.aa_mut} ${LABELS[x.pathogenic]}`).join(", ")),
        () => say(hint));
    });
    v.zoomTo();
    v.render();
    const hint = `AlphaFold model (${meta[0].modelEntityId || ""} ${meta[0].latestVersion ? "v" + meta[0].latestVersion : ""}). `
      + "Red: positions with pathogenic variants. Orange: likely pathogenic. Blue: non-pathogenic. "
      + "Click a sphere to open the position.";
    say(hint);
  } catch (e) {
    say("The AlphaFold model could not be loaded.");
  }
}
