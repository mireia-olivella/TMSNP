#!/usr/bin/env python3
"""Merge UniProt and ClinVar TM missense variants (gnomAD added later) with priority UniProt > ClinVar > gnomAD.

Equivalent of main/duplicates_3db.py on files instead of MySQL. Conflicts (same acc,pos,aa_mut labelled pathogenic
by one source and non-pathogenic by another; the original kept the UniProt label) are written to conflicts_*.tsv and
removed.

Usage: python merge_sources.py RESULTS_DIR [--no-gnomad]   (expects uniprot/ and clinvar/ inside; writes merged/)
"""
import sys
from pathlib import Path

import pandas as pd

COLS = ["acc", "id", "gene", "snp_id", "snp_rs", "aa_ref", "aa_mut", "snp_pos", "pathogenic", "source"]


def main(res, use_gnomad=True):
    res = Path(res)
    out = res / "merged"
    out.mkdir(exist_ok=True)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "entry_name", "gene"])
    U = pd.read_csv(res / "uniprot/uniprot_variants.tsv", sep="\t")
    U = U[U.is_missense & U.in_tm & U.pathogenic.notna()].copy()
    U["source"] = "uniprot"
    C = pd.read_csv(res / "clinvar/clinvar_tm.tsv", sep="\t")
    C = C.drop(columns=["gene"]).merge(P.rename(columns={"entry_name": "id"}), on="acc", how="left")
    C["source"] = "clinvar"
    C["pathogenic_bin"] = 1
    U["pathogenic_bin"] = U.pathogenic.astype(int)
    parts = [U[COLS + ["pathogenic_bin"]], C[COLS + ["pathogenic_bin"]]]
    gfile = res / "gnomad/gnomad_tm_missense.tsv"
    use_gnomad = use_gnomad and gfile.exists()
    if use_gnomad:
        G = pd.read_csv(gfile, sep="\t")
        G = G[G.train].merge(P.rename(columns={"entry_name": "id"}), on="acc", how="left")
        G["source"], G["pathogenic_bin"] = "gnomad", 0
        parts.append(G[COLS + ["pathogenic_bin", "gnomad_freq"]])
        print(f"gnomAD training rows (AF filter, not P/LP in ClinVar-in-gnomAD): {len(G):,}")
    A = pd.concat(parts, ignore_index=True)
    A["pathogenic"] = A.pathogenic.astype(int)

    key = ["acc", "snp_pos", "aa_mut"]
    g = A.groupby(key).agg(n_src=("source", "nunique"), labels=("pathogenic_bin", "nunique"))
    # Conflicts = UniProt vs ClinVar disagreement only (user decision 2026-11-14): removed (original kept UniProt).
    # A pathogenic UniProt/ClinVar variant that is also in gnomAD is NOT a conflict: rare pathogenic alleles are
    # expected in gnomAD (carriers, recessive, incomplete penetrance); the curated label wins by priority, as in
    # main/duplicates_3db.py. These overlaps are written to patho_also_in_gnomad.tsv for inspection.
    UC = A[A.source != "gnomad"]
    gu = UC.groupby(key).pathogenic_bin.nunique()
    conflict_idx = gu[gu > 1].index
    A.set_index(key).loc[conflict_idx].reset_index().to_csv(out / "conflicts_uniprot_clinvar.tsv", sep="\t", index=False)
    if use_gnomad:
        pg = A.set_index(key).loc[g[g.labels > 1].index.difference(conflict_idx)].reset_index()
        pg.to_csv(out / "patho_also_in_gnomad.tsv", sep="\t", index=False)
        print(f"pathogenic (UniProt/ClinVar) variants also in gnomAD training rows: "
              f"{pg.set_index(key).index.nunique():,} (curated label kept)")
    A = A.set_index(key).drop(index=conflict_idx).reset_index()
    A["prio"] = A.source.map({"uniprot": 0, "clinvar": 1, "gnomad": 2})
    M = A.sort_values(key + ["prio"]).drop_duplicates(key, keep="first").drop(columns="prio")
    # proteins without any pathogenic variant are removed (main/nonpathogenic_proteins.py)
    patho_prots = set(M.loc[M.pathogenic_bin == 1, "acc"])
    M2 = M[M.acc.isin(patho_prots)]
    tag = "all_sources" if use_gnomad else "uniprot_clinvar"   # uniprot_clinvar = protein list for gnomAD steps
    M.to_csv(out / f"snps_{tag}_all.tsv", sep="\t", index=False)
    M2.to_csv(out / f"snps_{tag}.tsv", sep="\t", index=False)

    print(f"UniProt TM missense (classified): {len(U):,}; ClinVar TM: {len(C):,}")
    print(f"overlapping (acc,pos,aa_mut): {(g.n_src > 1).sum():,}; UniProt-ClinVar label conflicts: {len(conflict_idx):,} "
          f"(removed)")
    print("after dedup, by source x pathogenic (1=P, 2=LP ClinVar, 0=non-pathogenic):")
    print(pd.crosstab(M.source, M.pathogenic).to_string())
    print(f"total pathogenic: {(M.pathogenic_bin == 1).sum():,}; non-pathogenic: {(M.pathogenic_bin == 0).sum():,}; "
          f"proteins with >=1 pathogenic: {len(patho_prots):,}")
    print(f"kept after removing proteins without pathogenic variants: {len(M2):,} "
          f"(non-pathogenic: {(M2.pathogenic_bin == 0).sum():,})")


if __name__ == "__main__":
    main(sys.argv[1], use_gnomad="--no-gnomad" not in sys.argv)
