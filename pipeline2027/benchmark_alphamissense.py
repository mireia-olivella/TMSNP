#!/usr/bin/env python3
"""Is TMSNP still useful? AlphaMissense vs a retrained TMSNP-style model on the 2026-11 TM variant set.

Steps
  1. AlphaMissense (Zenodo 8208688, canonical isoforms) scores for the variants of merged/snps_all_sources.tsv,
     read in chunks and filtered to those (acc, ref, pos, alt) keys. AlphaMissense used older UniProt sequences:
     a variant is matched only if its reference residue and position agree (the key contains both).
  2. TMSNP-style features from pfam/snp_eval.tsv (subs_mat, freq_ref, freq_mut, entropy; one row per variant: the
     first Pfam family/copy) + one-hot aa_ref and aa_mut, as in the original training files.
  3. Evaluation on the variants that have both AlphaMissense and Pfam features:
       - AlphaMissense score as is (no training)
       - TMSNP-style random forest, 5-fold CV grouped by protein (GroupKFold): no protein in both train and test
       - the same with a random (variant-level) split + one-hot protein accession, as in the original v2 model,
         to measure the optimism of that design
       - random forest on AlphaMissense + TMSNP features, grouped CV: does TMSNP add information?
     Metrics: ROC AUC and PR AUC (pathogenic = positive), overall and by source of the pathogenic label.
Caveats: AlphaMissense was trained with population-frequency weak labels (common human/primate variants = benign)
and calibrated on ClinVar, so it is not independent of gnomAD/ClinVar labels; numbers are an upper bound for it.

Usage: python benchmark_alphamissense.py RESULTS_DIR AM_FILE
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

AA = list("ARNDCQEGHILKMFPSTWYV")


def load_am(path, keys, accs):
    parts = []
    for ch in pd.read_csv(path, sep="\t", comment="#", usecols=[0, 1, 2], chunksize=2_000_000,
                          names=["acc", "pv", "am"], header=0, dtype={"acc": str, "pv": str, "am": float}):
        ch = ch[ch.acc.isin(accs)]
        ch = ch[(ch.acc + "|" + ch.pv).isin(keys)]
        parts.append(ch)
    return pd.concat(parts, ignore_index=True)


def rf():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                  n_jobs=2, random_state=0)


def cv_scores(X, y, splitter, groups=None):
    pred = np.zeros(len(y))
    for tr, te in splitter.split(X, y, groups):
        m = rf().fit(X.iloc[tr], y[tr])
        pred[te] = m.predict_proba(X.iloc[te])[:, 1]
    return pred


def report(name, y, s, src):
    out = {"model": name, "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s)}
    for lab in ("uniprot", "clinvar"):   # pathogenic from this source vs all non-pathogenic
        m = (y == 0) | (src == lab)
        out[f"roc_auc_patho_{lab}"] = roc_auc_score(y[m], s[m])
    return out


def main(res, am_file):
    res = Path(res)
    M = pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t")
    M["key"] = M.acc + "|" + M.aa_ref + M.snp_pos.astype(int).astype(str) + M.aa_mut
    A = load_am(am_file, set(M.key), set(M.acc))
    A["key"] = A.acc + "|" + A.pv
    M = M.merge(A[["key", "am"]], on="key", how="left")
    print(f"variants: {len(M):,}; with AlphaMissense: {M.am.notna().sum():,} ({M.am.notna().mean():.1%})")
    print("AlphaMissense ROC AUC, all variants with a score: "
          f"{roc_auc_score(M.pathogenic_bin[M.am.notna()], M.am[M.am.notna()]):.3f}")

    E = pd.read_csv(res / "pfam/snp_eval.tsv", sep="\t")
    E = E.sort_values(["acc", "snp_pos", "aa_mut", "pfam", "copy"]).drop_duplicates(["acc", "snp_pos", "aa_mut"])
    D = M.merge(E[["acc", "snp_pos", "aa_mut", "subs_mat", "freq_ref", "freq_mut", "entropy"]],
                on=["acc", "snp_pos", "aa_mut"], how="inner").dropna(subset=["am"]).reset_index(drop=True)
    y = D.pathogenic_bin.values
    print(f"evaluation set (AlphaMissense + Pfam features): {len(D):,} variants, {D.acc.nunique()} proteins, "
          f"pathogenic {int(y.sum()):,} / non-pathogenic {int((y == 0).sum()):,}")
    feats = ["subs_mat", "freq_ref", "freq_mut", "entropy"]
    onehot = pd.concat([pd.get_dummies(D.aa_ref).reindex(columns=AA, fill_value=0).add_suffix("_r"),
                        pd.get_dummies(D.aa_mut).reindex(columns=AA, fill_value=0).add_suffix("_m")], axis=1)
    X_tm = pd.concat([D[feats], onehot], axis=1).astype(float)
    X_acc = pd.concat([X_tm, pd.get_dummies(D.acc).astype(float)], axis=1)
    X_comb = pd.concat([X_tm, D[["am"]]], axis=1)
    gkf, skf = GroupKFold(n_splits=5), StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    rows = [report("AlphaMissense (no training)", y, D.am.values, D.source.values)]
    rows.append(report("TMSNP-style RF, grouped by protein", y, cv_scores(X_tm, y, gkf, D.acc), D.source.values))
    rows.append(report("TMSNP-style RF + one-hot protein, random split (original design)", y,
                       cv_scores(X_acc, y, skf), D.source.values))
    rows.append(report("RF AlphaMissense + TMSNP features, grouped by protein", y,
                       cv_scores(X_comb, y, gkf, D.acc), D.source.values))
    R = pd.DataFrame(rows).set_index("model").round(3)
    (res / "benchmark").mkdir(exist_ok=True)
    R.to_csv(res / "benchmark/alphamissense_vs_tmsnp.tsv", sep="\t")
    D.to_csv(res / "benchmark/evaluation_set.tsv", sep="\t", index=False)
    print(R.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
