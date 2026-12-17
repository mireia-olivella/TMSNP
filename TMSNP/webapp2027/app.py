#!/usr/bin/env python3
"""TMSNP 2027 web prototype (Flask).

Reproduces the functionality of the original TMSNP web server (TMSNP/webapp) on the 2026-11 data:
  - variant query: protein (accession, entry name or gene) + position + reference/mutated residue; checks that the
    position lies in a helical TM segment and that the reference residue matches UniProt; reports the database label
    if the variant is known, the Pfam conservation features (as pipeline2027/pfam_features.py) and AlphaMissense
  - protein view: TM topology and all database variants of a protein with their labels
  - database browser (server-side paging, search, filters) and downloads
  - how it works / data versions
TMSNP score: model retrained by pipeline2027/train_model.py (copied to data/ by build_db.py); for variants of the
database the out-of-fold (protein-grouped CV) score is shown, since the final model was trained on them.

Run: TMSNP_DB=data/tmsnp.sqlite .venv/bin/python webapp2027/app.py   (http://127.0.0.1:5000)
"""
import math
import os
import re
import json
import sqlite3
import sys
from functools import lru_cache
from pathlib import Path

from flask import Flask, abort, g, jsonify, redirect, render_template, request, send_from_directory, url_for

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline2027"))
from pfam_features import AA, PHAT  # noqa: E402
from tmsnp_features import variant_features  # noqa: E402

DB = Path(os.environ.get("TMSNP_DB", HERE / "data" / "tmsnp.sqlite"))
DOWNLOADS = DB.parent / "downloads"
RELEASES = DB.parent / "releases"
MODEL = DB.parent / "tmsnp_model_2026-11.joblib"

app = Flask(__name__)
# Behind a reverse proxy under a sub-path (e.g. https://rarevariants.org/TMSNP/): trust one proxy hop for
# X-Forwarded-For/Proto/Host/Prefix so that url_for() builds links with the sub-path.
if os.environ.get("TMSNP_BEHIND_PROXY") == "1":
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)

# Static files change only on a deploy; a day of caching saves re-fetching the stylesheet on every page.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 86400


@app.after_request
def security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return resp


@app.url_defaults
def static_cache_buster(endpoint, values):
    """Append the file's mtime to static URLs, so the one-day cache never serves a stale asset."""
    if endpoint == "static" and "filename" in values:
        f = HERE / "static" / values["filename"]
        if f.exists():
            values["v"] = int(f.stat().st_mtime)


def releases():
    """Published releases, newest first, from data/releases/releases.json (written by make_release.py)."""
    f = RELEASES / "releases.json"
    if not f.exists():
        return []
    try:
        rel = json.loads(f.read_text())
    except ValueError:
        return []
    return sorted(rel, key=lambda r: str(r.get("release", "")), reverse=True)


@app.context_processor
def current_release():
    """Release tag shown on the home page and in the footer; falls back to the data build date."""
    rel = releases()
    return {"release": rel[0] if rel else None}


@app.context_processor
def model_version():
    """Version of the model that produced the scores, from its file name, for the footer."""
    return {"model_version": MODEL.stem.rsplit("_", 1)[-1] if MODEL.exists() else None}


# robots.txt is served by Apache for the whole host (/var/www/html/robots.txt), not by this app.

THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
         "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
         "TYR": "Y", "VAL": "V"}
ONE2THREE = {v: k.capitalize() for k, v in THREE.items()}
LABEL = {0: "Non-pathogenic", 1: "Pathogenic", 2: "Likely pathogenic"}
SOURCE = {"uniprot": "UniProt", "clinvar": "ClinVar", "gnomad": "gnomAD"}
SORTABLE = {"gene", "acc", "snp_pos", "aa_ref", "aa_mut", "pathogenic", "source", "gnomad_freq", "pfam"}


def db():
    if "db" not in g:
        g.db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    con = g.pop("db", None)
    if con is not None:
        con.close()


def q(sql, args=(), one=False):
    rows = db().execute(sql, args).fetchall()
    return (rows[0] if rows else None) if one else rows


@lru_cache(maxsize=1)
def meta():
    return {r["key"]: r["value"] for r in q("SELECT key, value FROM meta")}


@lru_cache(maxsize=1)
def pfam_names():
    """Pfam accession -> (short name, full name), from the pfam_name table written by add_pfam_names.py."""
    if not q("SELECT 1 FROM sqlite_master WHERE name = 'pfam_name'", one=True):
        return {}
    return {r["pfam"]: {"short": r["short"], "name": r["name"]} for r in q("SELECT pfam, short, name FROM pfam_name")}


@lru_cache(maxsize=1)
def h_bg():
    """Shannon entropy (nats) of the residue composition of all helical TM segments (entro_ini of the original)."""
    counts = dict.fromkeys(AA, 0)
    for r in q("SELECT p.sequence, t.tm_start, t.tm_final FROM tm_segments t JOIN proteins p USING (acc)"):
        for ch in r["sequence"][r["tm_start"] - 1:r["tm_final"]]:
            if ch in counts:
                counts[ch] += 1
    n = sum(counts.values())
    return -sum(c / n * math.log(c / n) for c in counts.values() if c)


@lru_cache(maxsize=1)
def model():
    """Retrained TMSNP model (dict: model, features, threshold, h_bg) and its card, or (None, None)."""
    if not MODEL.exists():
        return None, None
    import joblib
    card = DB.parent / "model_card.json"
    return joblib.load(MODEL), (json.load(open(card)) if card.exists() else {})


def tmsnp_score(acc, pos, ref, mut):
    """Score of the final model for one variant, with exactly the training feature code (tmsnp_features)."""
    import pandas as pd
    m, _ = model()
    if m is None:
        return None
    con = db()
    PT = pd.read_sql("SELECT * FROM pos_pfam WHERE acc = ?", con, params=(acc,))
    T = pd.read_sql("SELECT acc, tm_start, tm_final FROM tm_segments WHERE acc = ?", con, params=(acc,))
    V = pd.DataFrame([{"acc": acc, "snp_pos": pos, "aa_ref": ref, "aa_mut": mut}])
    has_pc = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'pos_context'").fetchone()
    PC = pd.read_sql("SELECT * FROM pos_context WHERE acc = ?", con, params=(acc,)) if has_pc else None
    X = variant_features(V, PT, T, m["h_bg"], PC)[m["features"]]
    return float(m["model"].predict_proba(X)[:, 1][0])


def to_one(aa):
    aa = (aa or "").strip().upper()
    return aa if len(aa) == 1 and aa in AA else THREE.get(aa)


def find_protein(text):
    """Accession (isoform suffix ignored), entry name or gene symbol (also synonyms are not searched)."""
    t = (text or "").strip().upper()
    if not t:
        return None
    t = re.sub(r"-\d+$", "", t)
    return q("SELECT * FROM proteins WHERE acc = ? OR entry_name = ? OR UPPER(gene) = ? ORDER BY in_db DESC",
             (t, t, t), one=True)


def suggestions(text, n=8):
    t = (text or "").strip().upper()
    if len(t) < 2:
        return []
    return q("SELECT acc, entry_name, gene, in_db FROM proteins WHERE UPPER(gene) LIKE ? OR acc LIKE ? "
             "OR entry_name LIKE ? ORDER BY in_db DESC, gene LIMIT ?", (t + "%", t + "%", t + "%", n))


def clinvar_stars(review):
    if not isinstance(review, str):
        return None
    r = review.lower()
    if "practice guideline" in r:
        return 4
    if "expert panel" in r:
        return 3
    if "multiple submitters" in r and "no conflicts" in r:
        return 2
    if "criteria provided" in r:
        return 1
    return 0


def variant_dict(r):
    d = dict(r)
    d["label"] = LABEL.get(d["pathogenic"], "?")
    d["source_name"] = SOURCE.get(d["source"], d["source"])
    d["stars"] = clinvar_stars(d.get("review"))
    if d.get("pfam"):   # Pfam families covering the position, with their short names for display
        names = pfam_names()
        d["pfam"] = [dict(pfam=a, **names.get(a, {"short": None, "name": None})) for a in str(d["pfam"]).split(",")]
    return d


@app.context_processor
def inject():
    return {"meta": meta(), "ONE2THREE": ONE2THREE}


@app.template_filter("sci")
def sci(x):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.2e}" if x < 1e-3 else f"{x:.4f}"


# ---------------------------------------------------------------- pages
@app.route("/")
def home():
    # Only positions covered by a Pfam full alignment, so that every example shows the Pfam features.
    examples = q("SELECT v.acc, p.gene, v.snp_pos, v.aa_ref, v.aa_mut FROM variants v JOIN proteins p USING (acc) "
                 "WHERE v.source = 'uniprot' AND v.pathogenic = 1 AND p.gene IN ('RHO', 'CFTR', 'FZD4', 'GJB2') "
                 "AND EXISTS (SELECT 1 FROM pos_pfam pp WHERE pp.acc = v.acc AND pp.pos = v.snp_pos) "
                 "GROUP BY p.gene LIMIT 4")
    return render_template("home.html", examples=examples)


@app.route("/protein")
def protein_search():
    text = request.args.get("q", "")
    p = find_protein(text)
    if p is None:
        return render_template("not_found.html", text=text, sugg=suggestions(text)), 404
    return redirect(url_for("protein", acc=p["acc"]))


@app.route("/protein/<acc>")
def protein(acc):
    p = q("SELECT * FROM proteins WHERE acc = ?", (acc.upper(),), one=True)
    if p is None:
        abort(404)
    tms = [dict(r) for r in q("SELECT tm_start, tm_final FROM tm_segments WHERE acc = ? ORDER BY tm_start", (p["acc"],))]
    vs = [variant_dict(r) for r in q("SELECT * FROM variants WHERE acc = ? ORDER BY snp_pos, aa_mut", (p["acc"],))]
    for v in vs:   # AlphaMissense is not shown on the page, so it is not sent in its source either
        v.pop("am", None), v.pop("am_class", None)
    # which end of each helix is cytoplasmic (UniProt topology; None if not annotated), to orient the snake plot
    dist = {r["pos"]: r["dist_cyto"] for r in q("SELECT pos, dist_cyto FROM pos_context WHERE acc = ? AND topo_known = 1",
                                                (p["acc"],))}
    for t in tms:
        a, b = dist.get(t["tm_start"]), dist.get(t["tm_final"])
        t["cyto_first"] = None if a is None or b is None or a == b else a < b
    counts = {k: sum(v["pathogenic_bin"] == b for v in vs) for k, b in (("patho", 1), ("nonpatho", 0))}
    return render_template("protein.html", p=p, tms=tms, vs=vs, counts=counts)


@app.route("/predict")
def predict():
    form = {k: request.args.get(k, "").strip() for k in ("protein", "pos", "ref", "mut")}
    if not any(form.values()):
        return render_template("predict_form.html", form=form, errors=[])
    p = find_protein(form["protein"])
    # a position clicked on the protein page arrives without a mutated residue: ask for it, do not report an error
    if p is not None and form["pos"].isdigit() and form["ref"] and not form["mut"] \
            and int(form["pos"]) <= p["length"] and p["sequence"][int(form["pos"]) - 1] == to_one(form["ref"]):
        return render_template("predict_form.html", form=form, errors=[], p=p,
                               hint=f"Position {form['pos']} of {p['gene'] or p['entry_name']} is "
                                    f"{ONE2THREE[to_one(form['ref'])]}. Choose the mutated residue to analyse it.")
    errors = []
    ref, mut = to_one(form["ref"]), to_one(form["mut"])
    pos = int(form["pos"]) if form["pos"].isdigit() else None
    if not all(form.values()):
        errors.append("All four fields are required.")
    if form["protein"] and p is None:
        errors.append(f"'{form['protein']}' is not a reviewed human protein with helical TM segments "
                      "(UniProtKB/Swiss-Prot). Use a UniProt accession, entry name or gene symbol.")
    if form["pos"] and pos is None:
        errors.append("The position must be a positive integer.")
    if form["ref"] and ref is None:
        errors.append(f"Reference residue '{form['ref']}' is not a standard amino acid (one- or three-letter code).")
    if form["mut"] and mut is None:
        errors.append(f"Mutated residue '{form['mut']}' is not a standard amino acid (one- or three-letter code).")
    if ref and mut and ref == mut:
        errors.append("Reference and mutated residues are identical (not a missense variant).")
    tms, seg = [], None
    if p is not None and pos is not None:
        tms = [dict(r) for r in q("SELECT tm_start, tm_final FROM tm_segments WHERE acc = ? ORDER BY tm_start",
                                  (p["acc"],))]
        if pos > p["length"]:
            errors.append(f"Position {pos} is beyond the length of {p['entry_name']} ({p['length']} residues).")
        else:
            if ref and p["sequence"][pos - 1] != ref:
                errors.append(f"The reference residue at position {pos} of {p['entry_name']} (UniProt canonical "
                              f"isoform) is {p['sequence'][pos - 1]} ({ONE2THREE[p['sequence'][pos - 1]]}), not {ref}.")
            seg = next((i for i, t in enumerate(tms) if t["tm_start"] <= pos <= t["tm_final"]), None)
            if seg is None:
                errors.append(f"Position {pos} is not in a helical transmembrane segment of {p['entry_name']}. "
                              "TMSNP only covers TM regions: " +
                              ", ".join(f"TM{i + 1} {t['tm_start']}–{t['tm_final']}" for i, t in enumerate(tms)) + ".")
    if errors:
        return render_template("predict_form.html", form=form, errors=errors, p=p)

    acc = p["acc"]
    known = [variant_dict(r) for r in q("SELECT * FROM variants WHERE acc = ? AND snp_pos = ? AND aa_mut = ?",
                                        (acc, pos, mut))]
    same_pos = [variant_dict(r) for r in q("SELECT * FROM variants WHERE acc = ? AND snp_pos = ? AND aa_mut != ? "
                                           "ORDER BY pathogenic DESC", (acc, pos, mut))]
    # Pfam conservation features: stored for database variants; computed from column frequencies otherwise
    i, j = AA.index(ref), AA.index(mut)
    pfam = []
    names = pfam_names()
    for r in q("SELECT * FROM pos_pfam WHERE acc = ? AND pos = ? ORDER BY pfam, copy", (acc, pos)):
        f = [r[f"f_{a}"] for a in AA]
        h_col = -sum(x * math.log(x) for x in f if x > 0)
        fam = names.get(r["pfam"], {})
        pfam.append({"pfam": r["pfam"], "short": fam.get("short"), "name": fam.get("name"),
                     "copy": r["copy"], "aln_col": r["aln_col"],
                     "entropy": h_bg() - h_col, "freq_ref": f[i], "freq_mut": f[j],
                     "profile": sorted(((a, x) for a, x in zip(AA, f) if x >= 0.02), key=lambda t: -t[1])})
    domains = q("SELECT pfam, MIN(pos) lo, MAX(pos) hi FROM pos_pfam WHERE acc = ? GROUP BY pfam ORDER BY lo", (acc,))
    has_pc = q("SELECT 1 FROM sqlite_master WHERE name = 'pos_context'", one=True)
    pc = q("SELECT * FROM pos_context WHERE acc = ? AND pos = ?", (acc, pos), one=True) if has_pc else None
    context = None
    if pc is not None:
        pc = dict(pc)
        context = {k: pc.get(k) for k in ("topo_known", "dist_cyto", "rel_cyto", "plddt", "rsa", "cn10",
                                           "tm_contacts", "z_mem", "abs_z", "o_n", "m_n", "act_seqdist",
                                           "act_dist3d", "ss_seqdist", "ptm_seqdist")}
        for pre in ("o", "m"):
            context[f"{pre}_ref"] = pc.get(f"{pre}_f_{ref}")
            context[f"{pre}_mut"] = pc.get(f"{pre}_f_{mut}")
        context["o_profile"] = sorted(((a, pc.get(f"o_f_{a}")) for a in AA if (pc.get(f"o_f_{a}") or 0) >= 0.02),
                                      key=lambda t: -t[1])
    am = q("SELECT am, am_class FROM am WHERE acc = ? AND pos = ? AND aa_mut = ?", (acc, pos, mut), one=True)
    m, card = model()
    tm = None
    if m is not None:
        oof = next((v["tmsnp_oof"] for v in known if v.get("tmsnp_oof") is not None), None)
        score = oof if oof is not None else tmsnp_score(acc, pos, ref, mut)
        # labelled variants without AlphaMissense are not in the cross-validation set: in-sample score
        in_sample = oof is None and any(v.get("pathogenic_bin") is not None for v in known)
        tm = {"score": score, "oof": oof is not None, "in_sample": in_sample, "threshold": m["threshold"],
              "label": "Pathogenic" if score >= m["threshold"] else "Non-pathogenic", "card": card,
              "has_pfam": bool(pfam)}
    t = tms[seg]
    ctx = {"segment": seg + 1, "start": t["tm_start"], "end": t["tm_final"], "offset": pos - t["tm_start"] + 1,
           "length": t["tm_final"] - t["tm_start"] + 1}
    return render_template("predict_result.html", p=p, pos=pos, ref=ref, mut=mut, known=known, same_pos=same_pos,
                           pfam=pfam, pfam_names=names, domains=domains, phat=int(PHAT[i, j]), am=am, tm=tm, context=context, ctx=ctx, tms=tms,
                           window=p["sequence"][max(0, t["tm_start"] - 6):t["tm_final"] + 5],
                           window_start=max(1, t["tm_start"] - 5))


@app.route("/database")
def database():
    return render_template("database.html")


@app.route("/downloads")
def downloads():
    files = sorted(f.name for f in DOWNLOADS.glob("*.tsv.gz")) if DOWNLOADS.exists() else []
    sizes = {f: (DOWNLOADS / f).stat().st_size for f in files}
    rel = releases()
    for r in rel:   # size of the release archive, when it is on disk
        a = RELEASES / str(r.get("archive", ""))
        r["size"] = a.stat().st_size if r.get("archive") and a.exists() else None
    # the 2027 repository is private until it is published; set TMSNP_REPO_URL to show the link
    return render_template("downloads.html", files=files, sizes=sizes, releases=rel,
                           repo_url=os.environ.get("TMSNP_REPO_URL"))


@app.route("/downloads/<path:name>")
def download_file(name):
    return send_from_directory(DOWNLOADS, name, as_attachment=True)


@app.route("/releases/<path:name>")
def release_file(name):
    return send_from_directory(RELEASES, name, as_attachment=True)


@app.route("/about")
def about():
    return render_template("about.html", tm_card=model()[1])


# ---------------------------------------------------------------- JSON API
@app.route("/api/suggest")
def api_suggest():
    return jsonify([dict(r) for r in suggestions(request.args.get("q", ""))])


@app.route("/api/variants")
def api_variants():
    a = request.args
    start = max(0, a.get("start", 0, type=int))
    length = min(200, max(1, a.get("length", 25, type=int)))
    where, args = [], []
    text = a.get("q", "").strip().upper()
    if text:
        where.append("(UPPER(v.gene) LIKE ? OR v.acc = ? OR v.id LIKE ? OR v.snp_rs = ? OR v.snp_id = ?)")
        args += [text + "%", text, text + "%", text.lower(), text]
    cls = a.get("cls", "")
    if cls in ("0", "1"):
        where.append("v.pathogenic_bin = ?")
        args.append(int(cls))
    src = a.get("source", "")
    if src in SOURCE:
        where.append("v.source = ?")
        args.append(src)
    w = ("WHERE " + " AND ".join(where)) if where else ""
    sort = a.get("sort", "gene")
    sort = sort if sort in SORTABLE else "gene"
    direction = "DESC" if a.get("dir") == "desc" else "ASC"
    total = q(f"SELECT COUNT(*) n FROM variants v {w}", args, one=True)["n"]
    rows = q(f"SELECT v.acc, v.id, v.gene, v.snp_pos, v.aa_ref, v.aa_mut, v.pathogenic, v.pathogenic_bin, v.source, "
             f"v.snp_id, v.snp_rs, v.gnomad_freq, v.clinsig, "
             f"(SELECT group_concat(DISTINCT pp.pfam) FROM pos_pfam pp "
             f" WHERE pp.acc = v.acc AND pp.pos = v.snp_pos) AS pfam FROM variants v {w} "
             f"ORDER BY {sort} {direction}, v.gene, v.snp_pos LIMIT ? OFFSET ?", args + [length, start])
    return jsonify({"total": total, "rows": [variant_dict(r) for r in rows]})


@app.errorhandler(404)
def not_found(_):
    return render_template("not_found.html", text=None, sugg=[]), 404


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=int(os.environ.get("PORT", 5000)))
