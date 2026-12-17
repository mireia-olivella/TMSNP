#!/usr/bin/env python3
"""AlphaMissense performance in TM vs non-TM regions of the same proteins.

Variant set: the 579 model proteins (>= 1 pathogenic TM variant), all regions, labelled with exactly the rules of
merge_sources.py: UniProt classes (pathogenic=1, benign/unannotated=0, others excluded), ClinVar P/LP >= 1 star with
residue/isoform-validated mapping, gnomAD training rows (AF > 1e-6 in a QC-passing dataset, not P/LP/VUS/conflicting
in the ClinVar data served by gnomAD); UniProt-vs-ClinVar label conflicts removed; priority UniProt > ClinVar > gnomAD.
Regions: TM = inside a helical TRANSMEM segment; nonTM = outside every TRANSMEM segment (beta-stranded excluded from both).

Metrics: ROC AUC of AlphaMissense per region, overall and by source of the pathogenic label; 95% CI by bootstrap over
proteins (1000 resamples); paired difference TM - nonTM with the same resampled proteins. Also on the subset of
proteins with both classes in both regions.

Usage: python benchmark_regions.py RESULTS_DIR AM_FILE
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from process_clinvar import MIN1STAR

KEY = ["acc", "snp_pos", "aa_mut"]


def intervals(df):
    return {a: list(zip(g.tm_start, g.tm_final)) for a, g in df.groupby("acc")}


def inside(acc, pos, iv):
    return any(a <= pos <= b for a, b in iv.get(acc, []))


def build(res):
    model = set(pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t", usecols=["acc"]).acc)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "entry_name"])
    U = pd.read_csv(res / "uniprot/uniprot_variants.tsv", sep="\t")
    U = U[U.acc.isin(model) & U.is_missense & U.pathogenic.notna()].copy()
    U["pathogenic_bin"], U["source"] = U.pathogenic.astype(int), "uniprot"
    C = pd.read_csv(res / "clinvar/clinvar_missense_PLP_mapped.tsv", sep="\t")
    C = C[C.acc.isin(model) & C.ref_ok & C.review.isin(MIN1STAR)].copy()
    C["snp_pos"] = C.snp_pos.astype(int)
    C = C.sort_values(KEY + ["pathogenic", "variation_id"]).drop_duplicates(KEY)
    C["pathogenic_bin"], C["source"] = 1, "clinvar"
    G = pd.read_csv(res / "gnomad/gnomad_missense_all_regions.tsv", sep="\t",
                    usecols=KEY + ["aa_ref", "train", "gnomad_freq"])
    G = G[G.train & G.acc.isin(model)].drop_duplicates(KEY).copy()
    G["pathogenic_bin"], G["source"] = 0, "gnomad"
    cols = KEY + ["aa_ref", "pathogenic_bin", "source"]
    A = pd.concat([U[cols], C[cols], G[cols + ["gnomad_freq"]]], ignore_index=True)
    uc = A[A.source != "gnomad"].groupby(KEY).pathogenic_bin.nunique()
    A = A.set_index(KEY).drop(index=uc[uc > 1].index).reset_index()
    A["prio"] = A.source.map({"uniprot": 0, "clinvar": 1, "gnomad": 2})
    A = A.sort_values(KEY + ["prio"]).drop_duplicates(KEY).drop(columns="prio")
    helical = intervals(pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t"))
    anytm = intervals(pd.read_csv(res / "uniprot/tm_segments_all.tsv", sep="\t"))
    A["in_tm"] = [inside(a, p, helical) for a, p in zip(A.acc, A.snp_pos)]
    A["in_any"] = [inside(a, p, anytm) for a, p in zip(A.acc, A.snp_pos)]
    A = A[A.in_tm | ~A.in_any].copy()
    A["region"] = np.where(A.in_tm, "TM", "nonTM")
    return A.drop(columns=["in_tm", "in_any"])


def load_am(path, keys, accs):
    parts = []
    for ch in pd.read_csv(path, sep="\t", comment="#", usecols=[0, 1, 2], chunksize=2_000_000,
                          names=["acc", "pv", "am"], header=0, dtype={"acc": str, "pv": str, "am": float}):
        ch = ch[ch.acc.isin(accs)]
        parts.append(ch[(ch.acc + "|" + ch.pv).isin(keys)])
    return pd.concat(parts, ignore_index=True)


def auc(df):
    return roc_auc_score(df.pathogenic_bin, df.am) if df.pathogenic_bin.nunique() == 2 else np.nan


def boot(df, n=1000, seed=0):
    """Protein bootstrap: AUC TM, AUC nonTM, difference (same resampled proteins)."""
    rng = np.random.default_rng(seed)
    prots = df.acc.unique()
    idx = {a: g.index.values for a, g in df.groupby("acc")}
    out = []
    for _ in range(n):
        s = df.loc[np.concatenate([idx[a] for a in rng.choice(prots, len(prots))])]
        t, o = auc(s[s.region == "TM"]), auc(s[s.region == "nonTM"])
        out.append((t, o, t - o))
    return np.nanpercentile(np.array(out), [2.5, 97.5], axis=0)


def summarise(name, df):
    t, o = auc(df[df.region == "TM"]), auc(df[df.region == "nonTM"])
    ci = boot(df)
    n = df.groupby("region").pathogenic_bin.agg(["sum", "size"])
    return {"subset": name, "proteins": df.acc.nunique(),
            "TM_patho/total": f"{int(n.loc['TM', 'sum'])}/{int(n.loc['TM', 'size'])}",
            "nonTM_patho/total": f"{int(n.loc['nonTM', 'sum'])}/{int(n.loc['nonTM', 'size'])}",
            "AUC_TM": f"{t:.3f} [{ci[0, 0]:.3f}-{ci[1, 0]:.3f}]",
            "AUC_nonTM": f"{o:.3f} [{ci[0, 1]:.3f}-{ci[1, 1]:.3f}]",
            "diff_TM-nonTM": f"{t - o:+.3f} [{ci[0, 2]:+.3f} to {ci[1, 2]:+.3f}]"}


def main(res, am_file):
    res = Path(res)
    A = build(res)
    A["key"] = A.acc + "|" + A.aa_ref + A.snp_pos.astype(int).astype(str) + A.aa_mut
    AM = load_am(am_file, set(A.key), set(A.acc))
    A = A.merge((AM.acc + "|" + AM.pv).to_frame("key").assign(am=AM.am.values), on="key", how="left")
    print(f"variants (579 proteins, TM + nonTM): {len(A):,}; with AlphaMissense: {A.am.notna().mean():.1%}")
    A = A.dropna(subset=["am"]).reset_index(drop=True)
    print(pd.crosstab([A.region, A.source], A.pathogenic_bin).to_string())
    print("median AF of gnomAD negatives:", A[A.source == "gnomad"].groupby("region").gnomad_freq.median().to_dict())

    rows = [summarise("all", A)]
    for src in ("clinvar", "uniprot"):   # pathogenic from one source vs all non-pathogenic
        rows.append(summarise(f"pathogenic={src}", A[(A.pathogenic_bin == 0) | (A.source == src)].reset_index(drop=True)))
    both = A.groupby(["acc", "region"]).pathogenic_bin.nunique().unstack()
    paired = both[(both.get("TM") == 2) & (both.get("nonTM") == 2)].index
    rows.append(summarise("proteins with both classes in both regions", A[A.acc.isin(paired)].reset_index(drop=True)))
    R = pd.DataFrame(rows)
    out = res / "benchmark"
    out.mkdir(exist_ok=True)
    R.to_csv(out / "alphamissense_tm_vs_nontm.tsv", sep="\t", index=False)
    A.drop(columns="key").to_csv(out / "region_evaluation_set.tsv.gz", sep="\t", index=False)
    print(R.to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
