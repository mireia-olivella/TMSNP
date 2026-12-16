#!/usr/bin/env python3
"""Per-position context features of the helical TM residues (topology, UniProt sites, AlphaFold structure,
orthologue conservation) -> RESULTS/features/pos_context.tsv.gz (one row per acc x TM position).

Topology (UniProt TOPO_DOM flanking each TRANSMEM segment; 'Cytoplasmic' vs any other side)
  topo_known   1 if the side of the segment ends is known
  dist_cyto    residues from the cytoplasmic end of the segment (NaN if unknown)
  rel_cyto     dist_cyto / (segment length - 1): 0 = cytoplasmic interface, 1 = opposite interface
Functional sites (UniProt FT): act = ACT_SITE + BINDING + SITE (all residues of a range), ss = DISULFID (both
cysteines), ptm = MOD_RES + CARBOHYD + LIPID
  {g}_here     residue annotated
  {g}_seqdist  sequence distance to the nearest annotated residue (capped at 50; 50 if none)
  {g}_dist3d   C-alpha distance (A) to the nearest annotated residue in the AlphaFold model (capped at 30)
AlphaFold DB model (only if its sequence equals the UniProt canonical sequence; otherwise NaN)
  plddt        per-residue pLDDT
  rsa          relative solvent accessibility of the residue in the isolated model (Shrake-Rupley, Biopython;
               max ASA of Tien et al. 2013, theoretical). In a TM helix without lipids, high = lipid-facing,
               low = packed against other helices / buried
  cn10         number of C-beta (C-alpha for Gly) within 10 A
  tm_contacts  number of residues of OTHER TM segments with C-beta within 8 A
  z_mem        signed distance (A) of the C-alpha to the membrane mid-plane along the normal; negative =
               cytoplasmic side when the topology is known (otherwise the sign is arbitrary)
  abs_z        |z_mem|
               Membrane normal = normalised sum of the axes of the TM helices (mean C-alpha of the last 4 minus the
               first 4 residues), each oriented from the cytoplasmic to the non-cytoplasmic side (topology) or, if
               unknown, by alternation from the first segment; segments with mean pLDDT < 50 are not used; centre =
               mean of the helix midpoints. NaN if fewer than 1 usable segment.
Orthologues (Ensembl Compara pairwise alignments with the human canonical translation; the human sequence is
mapped to the UniProt canonical sequence, by identity or global alignment; one orthologue per species, highest
perc_id)
  o_n, o_gap   number of orthologues with a residue at the position; fraction of orthologues with a gap
  o_f_<aa>     residue frequencies among all orthologues with a residue
  m_n, m_f_<aa> the same for mammalian orthologues (taxonomy_level of the homology within Mammalia)

Usage: python context_features.py RESULTS_DIR UNIPROT_FLATFILE_GZ [--all]
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

from parse_uniprot import entries, parse_features, parse_loc
from pfam_features import AA

MAXASA = dict(A=129, R=274, N=195, D=193, C=167, Q=225, E=223, G=104, H=224, I=197, L=201, K=236, M=224, F=240,
              P=159, S=155, T=172, W=285, Y=263, V=174)
MAMMAL_LEVELS = {"Homininae", "Hominidae", "Hominoidea", "Catarrhini", "Simiiformes", "Haplorrhini", "Primates",
                 "Euarchontoglires", "Boreoeutheria", "Eutheria", "Theria", "Mammalia"}
GROUPS = {"act": {"ACT_SITE", "BINDING", "SITE"}, "ss": {"DISULFID"}, "ptm": {"MOD_RES", "CARBOHYD", "LIPID"}}


def uniprot_annotations(flatfile, accs):
    """acc -> {'topo': [(start, end, is_cyto)], 'act'|'ss'|'ptm': set(positions)}"""
    out = {}
    for lines in entries(flatfile):
        ac = next((ln for ln in lines if ln.startswith("AC   ")), None)
        if ac is None:
            continue
        acc = ac[5:].split(";")[0].strip()
        if acc not in accs:
            continue
        d = {"topo": [], "act": set(), "ss": set(), "ptm": set()}
        for key, loc, q in parse_features(lines):
            a, b = parse_loc(loc)
            if a is None:
                continue
            if key == "TOPO_DOM":
                d["topo"].append((a, b, q.get("note", "").startswith("Cytoplasmic")))
            elif key == "DISULFID":
                d["ss"].update({a, b})
            else:
                for g, keys in GROUPS.items():
                    if key in keys and g != "ss":
                        d[g].update(range(a, b + 1))
        out[acc] = d
    return out


def segment_sides(segs, topo):
    """For each (s, e): True if the N-terminal end is cytoplasmic, False if not, None if unknown."""
    def side(p):
        for a, b, cyto in topo:
            if a <= p <= b:
                return cyto
        return None
    out = []
    for s, e in segs:
        n, c = side(s - 1), side(e + 1)
        out.append(n if n is not None else (None if c is None else not c))
    return out


def structure(pdb_gz, segs, sides, sites):
    """Per-residue structure features dict pos -> {...} for the residues of the TM segments."""
    with gzip.open(pdb_gz, "rt") as fh:
        st = PDBParser(QUIET=True).get_structure("m", fh)
    chain = next(st[0].get_chains())
    res = {r.id[1]: r for r in chain if r.id[0] == " "}
    ShrakeRupley().compute(st[0], level="R")
    pos = np.array(sorted(res))
    ca = np.array([res[p]["CA"].coord for p in pos])
    cb = np.array([(res[p]["CB"] if "CB" in res[p] else res[p]["CA"]).coord for p in pos])
    idx = {p: i for i, p in enumerate(pos)}
    plddt = {p: res[p]["CA"].bfactor for p in pos}
    # membrane normal
    axes, mids = [], []
    for k, ((s, e), nc) in enumerate(zip(segs, sides)):
        ii = [idx[p] for p in range(s, e + 1) if p in idx]
        if len(ii) < 8 or np.mean([plddt[pos[i]] for i in ii]) < 50:
            continue
        v = ca[ii[-4:]].mean(0) - ca[ii[:4]].mean(0)
        v /= np.linalg.norm(v)
        sign = (1 if nc else -1) if nc is not None else (1 if k % 2 == 0 else -1)
        axes.append(sign * v)
        mids.append(ca[ii].mean(0))
    normal = center = None
    if axes:
        n = np.sum(axes, axis=0)
        if np.linalg.norm(n) > 0.3 * len(axes):
            normal, center = n / np.linalg.norm(n), np.mean(mids, axis=0)
    topo_known = all(x is not None for x in sides)
    seg_of = {p: k for k, (s, e) in enumerate(segs) for p in range(s, e + 1)}
    site_idx = {g: [idx[p] for p in v if p in idx] for g, v in sites.items()}
    seg_arr = np.array([seg_of.get(q, -1) for q in pos])
    out = {}
    for p, k in seg_of.items():
        if p not in idx:
            continue
        i = idx[p]
        aa = res[p].get_resname()
        one = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
               "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
               "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}.get(aa)
        d = np.linalg.norm(cb - cb[i], axis=1)
        other = (seg_arr != -1) & (seg_arr != k)
        f = {"plddt": plddt[p], "rsa": res[p].sasa / MAXASA[one] if one else np.nan,
             "cn10": int((d < 10).sum() - 1), "tm_contacts": int(((d < 8) & other).sum())}
        if normal is not None:
            z = float(np.dot(ca[i] - center, normal))
            f["z_mem"] = z if topo_known else np.nan
            f["abs_z"] = abs(z)
        for g, ii in site_idx.items():
            f[f"{g}_dist3d"] = min(30.0, float(np.linalg.norm(ca[ii] - ca[i], axis=1).min())) if ii else 30.0
        out[p] = f
    return out


def ortholog_counts(path, useq):
    """pos -> (counts_all[21], counts_mammal[21]) over one orthologue per species (index 20 = gap)."""
    recs = json.load(gzip.open(path, "rt"))
    if not recs:
        return {}
    src_prot = pd.Series([r["src_protein"] for r in recs]).mode()[0]
    recs = [r for r in recs if r["src_protein"] == src_prot]
    best = {}
    for r in recs:
        if r["species"] not in best or (r["perc_id"] or 0) > (best[r["species"]]["perc_id"] or 0):
            best[r["species"]] = r
    hseq = recs[0]["src"].replace("-", "")
    if hseq == useq:
        hmap = {i: i + 1 for i in range(len(hseq))}
    else:
        al = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-1, open_gap_score=-5,
                                   extend_gap_score=-0.5)
        a = al.align(hseq, useq)[0]
        hmap = {}
        for (s0, s1), (t0, t1) in zip(*a.aligned):
            for k in range(s1 - s0):
                if hseq[s0 + k] == useq[t0 + k]:
                    hmap[s0 + k] = t0 + k + 1
    out = {}
    for r in best.values():
        mam = r["level"] in MAMMAL_LEVELS
        h = -1
        for cs, ct in zip(r["src"], r["tgt"]):
            if cs == "-":
                continue
            h += 1
            p = hmap.get(h)
            if p is None:
                continue
            c = out.setdefault(p, (np.zeros(21), np.zeros(21)))
            j = AA.find(ct) if ct != "-" else 20
            if j < 0:
                continue
            c[0][j] += 1
            if mam:
                c[1][j] += 1
    return out


def main(res, flatfile, all_tm=False):
    res = Path(res)
    (res / "features").mkdir(exist_ok=True)
    T = pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t")
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "sequence"])
    seq = dict(zip(P.acc, P.sequence))
    accs = set(T.acc) if all_tm else set(pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t", usecols=["acc"]).acc)
    ann = uniprot_annotations(flatfile, accs)
    afm = res / "alphafold" / "meta.jsonl"
    af_ok = {r["acc"] for r in map(json.loads, open(afm)) if r.get("status") == "ok" and r.get("seq_match")} \
        if afm.exists() else set()
    rows, parts, stats = [], [], {"struct": 0, "orth": 0, "topo_known": 0}
    for n_done, acc in enumerate(sorted(accs), 1):
        segs = [(int(s), int(e)) for s, e in T.loc[T.acc == acc, ["tm_start", "tm_final"]].itertuples(index=False)]
        segs.sort()
        a = ann.get(acc, {"topo": [], "act": set(), "ss": set(), "ptm": set()})
        sides = segment_sides(segs, a["topo"])
        stats["topo_known"] += all(x is not None for x in sides)
        sites = {g: a[g] for g in GROUPS}
        st = {}
        if acc in af_ok:
            try:
                st = structure(res / "alphafold" / f"{acc}.pdb.gz", segs, sides, sites)
                stats["struct"] += 1
            except Exception as ex:   # noqa: BLE001 - report and continue
                print(f"structure failed {acc}: {ex}", flush=True)
        oc = {}
        of = res / "orthologs" / f"{acc}.json.gz"
        if of.exists():
            oc = ortholog_counts(of, seq[acc])
            stats["orth"] += bool(oc)
        for (s, e), nc in zip(segs, sides):
            L = e - s + 1
            for p in range(s, e + 1):
                r = {"acc": acc, "pos": p, "topo_known": float(nc is not None)}
                if nc is not None:
                    r["dist_cyto"] = p - s if nc else e - p
                    r["rel_cyto"] = r["dist_cyto"] / max(L - 1, 1)
                for g in GROUPS:
                    r[f"{g}_here"] = float(p in sites[g])
                    r[f"{g}_seqdist"] = float(min([50] + [abs(p - q) for q in sites[g]]))
                r.update(st.get(p, {}))
                if p in oc:
                    ca, cm = oc[p]
                    na, nm = ca[:20].sum(), cm[:20].sum()
                    r["o_n"], r["o_gap"], r["m_n"] = na, ca[20] / max(ca.sum(), 1), nm
                    for j, x in enumerate(AA):
                        r[f"o_f_{x}"] = ca[j] / na if na else np.nan
                        r[f"m_f_{x}"] = cm[j] / nm if nm else np.nan
                rows.append(r)
        if n_done % 200 == 0:   # compact the per-residue dicts into DataFrames (memory)
            parts.append(pd.DataFrame(rows).astype({c: float for c in pd.DataFrame(rows).columns if c not in ("acc", "pos")}))
            rows = []
            print(f"{n_done}/{len(accs)} {stats}", flush=True)
    parts.append(pd.DataFrame(rows))
    C = pd.concat(parts, ignore_index=True)
    C.to_csv(res / "features" / "pos_context.tsv.gz", sep="\t", index=False)
    print(f"positions {len(C):,}; proteins {len(accs)}; {stats}; non-missing:",
          C[["dist_cyto", "plddt", "rsa", "abs_z", "o_n", "m_n"]].notna().mean().round(3).to_dict(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--all" in sys.argv)
