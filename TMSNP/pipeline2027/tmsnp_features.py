#!/usr/bin/env python3
"""Feature definitions of the retrained TMSNP model (shared by train_model.py and the web prototype).

Per-position table (`position_table`): for every residue in a helical TM segment of the given proteins and every Pfam
full-alignment row covering it (same sequence check/shift as pfam_features.features()): family, copy, alignment
column, number of residues in the column, the 20 residue frequencies and the gap fraction of the column.

Per-variant features (`variant_features`), one row per (acc, pos, aa_ref, aa_mut); the Pfam row used is the first by
(pfam, copy), as benchmark_alphamissense.py; Pfam features are NaN when no row covers the position.
  original TMSNP   subs_mat (PHAT), freq_ref, freq_mut, entropy (= H_bg - H_col), one-hot aa_ref / aa_mut
  conservation+    n_col_log (log10 residues in column), gap_frac, max_freq (consensus frequency), ref_is_cons,
                   win_entropy (mean entropy of the TM positions +-3 in the same Pfam row, excluding the position),
                   has_pfam
  physico-chemical kd_ref, kd_mut, d_kd (Kyte & Doolittle 1982), d_vol (Zamyatnin 1972 residue volumes, A^3),
                   d_charge (D/E = -1, K/R = +1, H = 0)
  TM context       tm_len, tm_rel (relative position 0..1 from the N-terminal end of the segment), tm_center
                   (|tm_rel - 0.5| * 2: 0 = centre of the helix, 1 = end), tm_dist_end (residues to the nearest end),
                   n_tm (helical TM segments of the protein)
  topology / sites / structure / orthologues (optional per-position table from context_features.py)
                   TOPO, SITES, STRUCT as in context_features.py; ORTH: o_ref / o_mut (frequency of the reference /
                   mutated residue among orthologues), o_mut_seen, o_entropy, o_gap, o_n_log; m_* the same for
                   mammalian orthologues
"""
import json
import math

import numpy as np
import pandas as pd

from pfam_features import AA, PHAT, column_of

KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8,
          P=-1.6, S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
VOL = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8, E=138.4, G=60.1, H=153.2, I=166.7, L=166.7, K=168.6,
           M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0)
CHARGE = dict(D=-1, E=-1, K=1, R=1)

ORIGINAL = ["subs_mat", "freq_ref", "freq_mut", "entropy"]
ONEHOT = [f"{a}_r" for a in AA] + [f"{a}_m" for a in AA]
CONS_PLUS = ["n_col_log", "gap_frac", "max_freq", "ref_is_cons", "win_entropy", "has_pfam"]
PHYSCHEM = ["kd_ref", "kd_mut", "d_kd", "d_vol", "d_charge"]
TMCTX = ["tm_len", "tm_rel", "tm_center", "tm_dist_end", "n_tm"]
FREQ = [f"f_{a}" for a in AA]
# context features (context_features.py -> features/pos_context.tsv.gz)
TOPO = ["topo_known", "dist_cyto", "rel_cyto"]
SITES = [f"{g}_{k}" for g in ("act", "ss", "ptm") for k in ("here", "seqdist", "dist3d")]
STRUCT = ["plddt", "rsa", "cn10", "tm_contacts", "z_mem", "abs_z"]
ORTH = ["o_n_log", "o_gap", "o_ref", "o_mut", "o_mut_seen", "o_entropy", "m_n_log", "m_ref", "m_mut", "m_mut_seen"]
PC_NUM = (["topo_known", "dist_cyto", "rel_cyto", "plddt", "rsa", "cn10", "tm_contacts", "z_mem", "abs_z", "o_n",
           "o_gap", "m_n"] + [f"{g}_{k}" for g in ("act", "ss", "ptm") for k in ("here", "seqdist", "dist3d")]
          + [f"o_f_{a}" for a in AA] + [f"m_f_{a}" for a in AA])


def h_background(seq, T):
    """Shannon entropy (nats) of the residue composition of all helical TM segments (entro_ini)."""
    bg = np.zeros(20)
    for a, s, e in zip(T.acc, T.tm_start, T.tm_final):
        for ch in seq.get(a, "")[s - 1:e]:
            if ch in AA:
                bg[AA.index(ch)] += 1
    p = bg / bg.sum()
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def position_table(cache, seq, T, accs):
    """Per TM position x Pfam row: column statistics (see module docstring)."""
    tmpos = {}
    for a, s, e in zip(T.acc, T.tm_start, T.tm_final):
        if a in accs:
            tmpos.setdefault(a, set()).update(range(int(s), int(e) + 1))
    rows = {}
    for f in sorted(cache.glob("*.json")):
        info = json.load(open(f))
        for r in info.get("rows", []):
            acc = r["acc_version"].split(".")[0]
            s = seq.get(acc)
            if s is None or acc not in accs:
                continue
            ung = "".join(c for c in r["aligned"] if c not in "-.")
            shift = 0
            if s[r["start"] - 1:r["end"]] != ung:
                j = s.find(ung)
                if j < 0 or s.find(ung, j + 1) >= 0:
                    continue
                shift = j + 1 - r["start"]
            rows.setdefault(acc, []).append((f.stem, r["start"] + shift, r["end"] + shift, r["aligned"]))
    out, counts = [], {}
    for acc, hits in rows.items():
        seen = {}
        for pf, s, e, aligned in sorted(hits, key=lambda x: (x[0], x[1])):
            copy = seen[pf] = seen.get(pf, -1) + 1
            if pf not in counts:
                counts[pf] = np.load(cache / f"{pf}.npz")["counts"]
            for pos in sorted(p for p in tmpos.get(acc, ()) if s <= p <= e):
                col = column_of(aligned, s, pos)
                if col is None:
                    continue
                c = counts[pf][col].astype(float)
                n = c[:20].sum()
                if n == 0:
                    continue
                out.append([acc, pos, pf, copy, col, int(n), c[20] / c.sum()] + list(c[:20] / n))
    return pd.DataFrame(out, columns=["acc", "pos", "pfam", "copy", "aln_col", "n_col_residues", "gap_frac"] + FREQ)


def column_entropy(F):
    p = F[FREQ].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1)


def variant_features(V, PT, T, h_bg, PC=None):
    """V: DataFrame with acc, snp_pos, aa_ref, aa_mut. PT: position_table. T: tm_segments. PC: per-position context
    table (features/pos_context.tsv.gz) or None. Returns V + features (context features NaN when unavailable)."""
    V = V[["acc", "snp_pos", "aa_ref", "aa_mut"]].copy()
    V["snp_pos"] = V.snp_pos.astype(int)
    # Pfam: first row by (pfam, copy)
    P = PT.sort_values(["acc", "pos", "pfam", "copy"]).copy()
    P["h_col"] = column_entropy(P)
    P["ent"] = h_bg - P.h_col
    # window conservation within the same Pfam row (TM positions only)
    key = P.set_index(["acc", "pfam", "copy", "pos"]).ent
    win = []
    for a, pf, cp, pos in zip(P.acc, P.pfam, P["copy"], P.pos):
        vals = [key.get((a, pf, cp, pos + d)) for d in (-3, -2, -1, 1, 2, 3)]
        vals = [v for v in vals if v is not None]
        win.append(np.mean(vals) if vals else np.nan)
    P["win_entropy"] = win
    first = P.drop_duplicates(["acc", "pos"])
    D = V.merge(first.rename(columns={"pos": "snp_pos"}), on=["acc", "snp_pos"], how="left")
    num = ["n_col_residues", "gap_frac", "ent", "win_entropy"] + FREQ
    D[num] = D[num].astype(float)   # object dtype when no Pfam row exists (e.g. a single query variant)
    fr = D[FREQ].to_numpy()
    ri = D.aa_ref.map(AA.index).to_numpy()
    mi = D.aa_mut.map(AA.index).to_numpy()
    idx = np.arange(len(D))
    D["has_pfam"] = D.pfam.notna().astype(float)
    D["subs_mat"] = PHAT[ri, mi].astype(float)
    D["freq_ref"] = fr[idx, ri]
    D["freq_mut"] = fr[idx, mi]
    D["entropy"] = D.ent
    D["n_col_log"] = np.log10(D.n_col_residues)
    D["max_freq"] = np.nanmax(np.where(np.isnan(fr), -1, fr), axis=1)
    D.loc[D.has_pfam == 0, "max_freq"] = np.nan
    D["ref_is_cons"] = np.where(D.has_pfam == 1, (np.nanargmax(np.nan_to_num(fr, nan=-1), axis=1) == ri), np.nan)
    for a in AA:
        D[f"{a}_r"] = (D.aa_ref == a).astype(float)
        D[f"{a}_m"] = (D.aa_mut == a).astype(float)
    D["kd_ref"] = D.aa_ref.map(KD)
    D["kd_mut"] = D.aa_mut.map(KD)
    D["d_kd"] = D.kd_mut - D.kd_ref
    D["d_vol"] = D.aa_mut.map(VOL) - D.aa_ref.map(VOL)
    D["d_charge"] = D.aa_mut.map(CHARGE).fillna(0) - D.aa_ref.map(CHARGE).fillna(0)
    # TM context
    seg = T[["acc", "tm_start", "tm_final"]]
    ntm = seg.groupby("acc").size().rename("n_tm")
    S = D[["acc", "snp_pos"]].reset_index().merge(seg, on="acc")
    S = S[(S.tm_start <= S.snp_pos) & (S.snp_pos <= S.tm_final)].drop_duplicates("index").set_index("index")
    D["tm_len"] = S.tm_final - S.tm_start + 1
    D["tm_rel"] = (D.snp_pos - S.tm_start) / (D.tm_len - 1).clip(lower=1)
    D["tm_center"] = (D.tm_rel - 0.5).abs() * 2
    D["tm_dist_end"] = np.minimum(D.snp_pos - S.tm_start, S.tm_final - D.snp_pos)
    D["n_tm"] = D.acc.map(ntm)
    # context: topology, UniProt sites, AlphaFold structure, orthologues
    if PC is not None and len(PC):
        D = D.merge(PC.rename(columns={"pos": "snp_pos"}), on=["acc", "snp_pos"], how="left")
    for c in PC_NUM:
        D[c] = D[c].astype(float) if c in D else np.nan
    D["dist_cyto"] = D.dist_cyto.where(D.topo_known == 1)
    D["topo_known"] = D.topo_known.fillna(0.0)
    for pre, n in (("o", "o_n"), ("m", "m_n")):
        F = D[[f"{pre}_f_{a}" for a in AA]].to_numpy()
        D[f"{pre}_ref"] = F[idx, ri]
        D[f"{pre}_mut"] = F[idx, mi]
        D[f"{pre}_mut_seen"] = np.where(np.isnan(D[f"{pre}_mut"]), np.nan, (D[f"{pre}_mut"] > 0).astype(float))
        D[f"{pre}_n_log"] = np.log10(D[n] + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = D[[f"o_f_{a}" for a in AA]].to_numpy()
        D["o_entropy"] = np.where(np.isnan(F).all(axis=1), np.nan,
                                  -np.nansum(np.where(F > 0, F * np.log(F), 0.0), axis=1))
    return D


def entropy_from_freqs(f):
    return -sum(x * math.log(x) for x in f if x > 0)
