#!/usr/bin/env python3
"""Retrain the TMSNP pathogenicity model on the 2026-11 data and compare models / feature sets.

Data: merged/snps_all_sources.tsv (pathogenic_bin), features from tmsnp_features.py (Pfam 39 cache, UniProt TM
segments). AlphaMissense only as a reference and as an optional feature (AM_TSV_GZ).

Feature sets (tmsnp_features.py): original (PHAT, freq_ref, freq_mut, entropy + one-hot residues); full (+ extra
Pfam conservation, physico-chemical, TM position); full+<group> and all-<group> ablations for the context groups
topo / sites / struct / orth (context_features.py: UniProt topology and sites, AlphaFold, Ensembl orthologues);
all (full + the 4 groups); all+AM (+ AlphaMissense).

Evaluation (no protein in both train and test: the original v2 model used one-hot accessions + a random split, which
inflates performance, see benchmark_alphamissense.py):
  stage 1  model (HGB; RF for the key sets) x feature set, StratifiedGroupKFold(5) grouped by protein, 3 repeats, on the variants with Pfam
           features (comparable with the original design, which required them)
  stage 2  best configurations on all variants (Pfam features missing -> NaN / imputed) and with a stricter split
           grouped by homology family (connected components of proteins sharing a UniProt Pfam family)
  CIs      protein bootstrap (1000) of ROC AUC and of differences, on the out-of-fold predictions of repeat 0
Final model: the best stage-2 configuration without AlphaMissense, refitted on all variants; threshold = Youden J
on the out-of-fold predictions.

Usage: python train_model.py RESULTS_DIR AM_TSV_GZ
Outputs: RESULTS_DIR/model/ (cv_results.tsv, bootstrap.tsv, oof_predictions.tsv.gz, features.tsv.gz,
         tmsnp_model_2026-11.joblib, model_card.json)
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tmsnp_features import (CONS_PLUS, ONEHOT, ORIGINAL, ORTH, PHYSCHEM, SITES, STRUCT, TMCTX, TOPO, h_background,
                            position_table, variant_features)

N_JOBS = 2
BASE = ORIGINAL + ONEHOT + CONS_PLUS + PHYSCHEM + TMCTX
GROUPS = {"topo": TOPO, "sites": SITES, "struct": STRUCT, "orth": ORTH}
ALL = BASE + TOPO + SITES + STRUCT + ORTH
FEATURE_SETS = {"original": ORIGINAL + ONEHOT, "full": BASE}
FEATURE_SETS.update({f"full+{g}": BASE + cols for g, cols in GROUPS.items()})
FEATURE_SETS["all"] = ALL
FEATURE_SETS.update({f"all-{g}": [c for c in ALL if c not in cols] for g, cols in GROUPS.items()})
FEATURE_SETS["all+AM"] = ALL + ["am"]
# stage-1 models per feature set (LogReg and ExtraTrees were clearly worse in the first run, 2026-11-24)
STAGE1 = {fs: ["HGB"] for fs in FEATURE_SETS}
STAGE1.update({"original": ["RF", "HGB"], "full": ["RF", "HGB"], "all": ["RF", "HGB"], "all+AM": ["RF", "HGB"]})


def models():
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True)  # noqa: E731
    return {
        "LogReg": lambda: make_pipeline(imp(), StandardScaler(),
                                        LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)),
        "RF": lambda: make_pipeline(imp(), RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", class_weight="balanced",
            n_jobs=N_JOBS, random_state=0)),
        "ExtraTrees": lambda: make_pipeline(imp(), ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", class_weight="balanced",
            n_jobs=N_JOBS, random_state=0)),
        "HGB": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            class_weight="balanced", random_state=0),
    }


def load_am(path, keys, accs):
    parts = []
    for ch in pd.read_csv(path, sep="\t", comment="#", usecols=[0, 1, 2], chunksize=2_000_000,
                          names=["acc", "pv", "am"], header=0, dtype={"acc": str, "pv": str, "am": float}):
        ch = ch[ch.acc.isin(accs)]
        parts.append(ch[(ch.acc + "|" + ch.pv).isin(keys)])
    return pd.concat(parts, ignore_index=True)


def family_groups(res, accs):
    """Connected components of proteins sharing >=1 UniProt Pfam family (proteins without Pfam: own group)."""
    F = pd.read_csv(res / "uniprot/receptor_pfam.tsv", sep="\t")
    F = F[F.acc.isin(accs)]
    parent = {a: a for a in accs}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for _, g in F.groupby("pfam"):
        a0 = g.acc.iloc[0]
        for a in g.acc.iloc[1:]:
            parent[find(a)] = find(a0)
    return {a: find(a) for a in accs}


def oof(make, X, y, groups, seed):
    pred = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups):
        m = make().fit(X.iloc[tr], y[tr])
        pred[te] = m.predict_proba(X.iloc[te])[:, 1]
    return pred


def boot(y, preds, groups, n=1000, seed=0):
    """Protein bootstrap: ROC AUC of each score and differences to the first one."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in ug}
    names = list(preds)
    out = {k: [] for k in names}
    for _ in range(n):
        idx = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))])
        if y[idx].min() == y[idx].max():
            continue
        for k in names:
            out[k].append(roc_auc_score(y[idx], preds[k][idx]))
    rows = []
    for k in names:
        a = np.array(out[k])
        d = a - np.array(out[names[0]])
        rows.append({"score": k, "auc": roc_auc_score(y, preds[k]), "ci_lo": np.percentile(a, 2.5),
                     "ci_hi": np.percentile(a, 97.5), f"diff_vs_{names[0]}": np.mean(d),
                     "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


def main(res, am_file):
    res = Path(res)
    out = res / "model"
    out.mkdir(exist_ok=True)
    t0 = time.time()
    M = pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t")
    M["snp_pos"] = M.snp_pos.astype(int)
    T = pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t")
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "sequence"])
    seq = dict(zip(P.acc, P.sequence))
    accs = set(M.acc)
    h_bg = h_background(seq, T)
    PT = position_table(res / "pfam" / "cache", seq, T, accs)
    pcf = res / "features" / "pos_context.tsv.gz"
    PC = pd.read_csv(pcf, sep="\t") if pcf.exists() else None
    D = variant_features(M, PT, T, h_bg, PC)
    D = D.merge(M[["acc", "snp_pos", "aa_mut", "pathogenic_bin", "source"]], on=["acc", "snp_pos", "aa_mut"])
    M["key"] = M.acc + "|" + M.aa_ref + M.snp_pos.astype(str) + M.aa_mut
    A = load_am(am_file, set(M.key), accs)
    D["key"] = D.acc + "|" + D.aa_ref + D.snp_pos.astype(str) + D.aa_mut
    D = D.merge((A.acc + "|" + A.pv).to_frame("key").assign(am=A.am.values), on="key", how="left")
    fam = family_groups(res, accs)
    D["family"] = D.acc.map(fam)
    D.to_csv(out / "features.tsv.gz", sep="\t", index=False)
    # consistency with pfam/snp_eval.tsv (first family/copy)
    E = pd.read_csv(res / "pfam/snp_eval.tsv", sep="\t").sort_values(["acc", "snp_pos", "aa_mut", "pfam", "copy"])
    E = E.drop_duplicates(["acc", "snp_pos", "aa_mut"])
    E["snp_pos"] = E.snp_pos.astype(int)
    C = D.merge(E[["acc", "snp_pos", "aa_mut"] + ORIGINAL], on=["acc", "snp_pos", "aa_mut"], suffixes=("", "_e"))
    dev = max(float((C[f] - C[f + "_e"]).abs().max()) for f in ORIGINAL)
    print(f"[{time.time() - t0:.0f}s] variants {len(D):,} (pathogenic {int(D.pathogenic_bin.sum()):,}), proteins "
          f"{D.acc.nunique()}, homology families {D.family.nunique()}; with Pfam {int(D.has_pfam.sum()):,}; "
          f"with AlphaMissense {int(D.am.notna().sum()):,}; max |diff| vs snp_eval.tsv: {dev:.2e}", flush=True)

    rows, store = [], {}
    S1 = D[(D.has_pfam == 1) & D.am.notna()].reset_index(drop=True)
    y1 = S1.pathogenic_bin.to_numpy()
    rows.append({"stage": 1, "set": "pfam", "split": "protein", "model": "AlphaMissense", "features": "-",
                 "roc_auc": roc_auc_score(y1, S1.am), "roc_sd": 0, "pr_auc": average_precision_score(y1, S1.am),
                 "n": len(S1), "n_patho": int(y1.sum())})
    for fs, cols in FEATURE_SETS.items():
        for mn in STAGE1[fs]:
            make = models()[mn]
            aucs, prs = [], []
            for r in range(3):
                p = oof(make, S1[cols], y1, S1.acc.to_numpy(), r)
                aucs.append(roc_auc_score(y1, p))
                prs.append(average_precision_score(y1, p))
                if r == 0:
                    store[("pfam", fs, mn)] = p
            rows.append({"stage": 1, "set": "pfam", "split": "protein", "model": mn, "features": fs,
                         "roc_auc": np.mean(aucs), "roc_sd": np.std(aucs), "pr_auc": np.mean(prs), "n": len(S1),
                         "n_patho": int(y1.sum())})
            print(f"[{time.time() - t0:.0f}s] stage1 {fs:16s} {mn:10s} ROC AUC {np.mean(aucs):.3f} "
                  f"+- {np.std(aucs):.3f}  PR AUC {np.mean(prs):.3f}", flush=True)
    R1 = pd.DataFrame(rows)
    best = R1[(R1.model != "AlphaMissense") & (R1.features != "all+AM")].sort_values("roc_auc").iloc[-1]
    best_am = R1[R1.features == "all+AM"].sort_values("roc_auc").iloc[-1]
    print(f"best without AM: {best.model} / {best.features}; with AM: {best_am.model}", flush=True)

    # bootstrap CIs on stage-1 set (repeat 0 OOF)
    preds = {"AlphaMissense": S1.am.to_numpy(),
             "original features, RF": store[("pfam", "original", "RF")],
             f"{best.features}, {best.model}": store[("pfam", best.features, best.model)],
             "full, HGB": store[("pfam", "full", "HGB")],
             f"all+AM, {best_am.model}": store[("pfam", "all+AM", best_am.model)]}
    B = boot(y1, preds, S1.acc.to_numpy())
    B.insert(0, "set", "pfam")

    # stage 2: all variants (missing Pfam allowed), protein and homology-family splits
    S2 = D[D.am.notna()].reset_index(drop=True)
    y2 = S2.pathogenic_bin.to_numpy()
    cfgs = list(dict.fromkeys([("original", "RF"), ("full", "HGB"), (best.features, best.model),
                               ("all+AM", best_am.model)]))
    rows2 = []
    for split in ("protein", "family"):
        groups = S2.acc.to_numpy() if split == "protein" else S2.family.to_numpy()
        rows2.append({"stage": 2, "set": "all", "split": split, "model": "AlphaMissense", "features": "-",
                      "roc_auc": roc_auc_score(y2, S2.am), "roc_sd": 0, "pr_auc": average_precision_score(y2, S2.am),
                      "n": len(S2), "n_patho": int(y2.sum())})
        for fs, mn in cfgs:
            make = models()[mn]
            aucs, prs = [], []
            for r in range(3):
                p = oof(make, S2[FEATURE_SETS[fs]], y2, groups, r)
                aucs.append(roc_auc_score(y2, p))
                prs.append(average_precision_score(y2, p))
                if r == 0:
                    store[("all", split, fs, mn)] = p
            rows2.append({"stage": 2, "set": "all", "split": split, "model": mn, "features": fs,
                          "roc_auc": np.mean(aucs), "roc_sd": np.std(aucs), "pr_auc": np.mean(prs), "n": len(S2),
                          "n_patho": int(y2.sum())})
            print(f"[{time.time() - t0:.0f}s] stage2 {split:8s} {fs:16s} {mn:10s} ROC AUC {np.mean(aucs):.3f} "
                  f"+- {np.std(aucs):.3f}  PR AUC {np.mean(prs):.3f}", flush=True)
    for split in ("protein", "family"):
        groups = S2.acc.to_numpy()   # bootstrap always resamples proteins
        b = boot(y2, {"AlphaMissense": S2.am.to_numpy(),
                      **{f"{fs}, {mn}": store[("all", split, fs, mn)] for fs, mn in cfgs}}, groups)
        b.insert(0, "set", f"all/{split}-split")
        B = pd.concat([B, b], ignore_index=True)
    R = pd.concat([R1, pd.DataFrame(rows2)], ignore_index=True)
    R.round(4).to_csv(out / "cv_results.tsv", sep="\t", index=False)
    B.round(4).to_csv(out / "bootstrap.tsv", sep="\t", index=False)

    # final model: best non-AM config, refitted on all variants (no AM needed)
    fs, mn = best.features, best.model
    p_oof = store[("all", "protein", fs, mn)]
    fpr, tpr, thr = roc_curve(y2, p_oof)
    j = np.argmax(tpr - fpr)
    threshold = float(thr[j])
    pred = (p_oof >= threshold).astype(int)
    by_source = {s: float(roc_auc_score(y2[(y2 == 0) | (S2.source == s)], p_oof[(y2 == 0) | (S2.source == s)]))
                 for s in ("uniprot", "clinvar")}
    OOF = S2[["acc", "snp_pos", "aa_ref", "aa_mut", "pathogenic_bin", "source", "family", "am"]].assign(
        tmsnp_oof=p_oof, tmsnp_original_oof=store[("all", "protein", "original", "RF")])
    OOF.to_csv(out / "oof_predictions.tsv.gz", sep="\t", index=False)
    ya = D.pathogenic_bin.to_numpy()
    final = models()[mn]().fit(D[FEATURE_SETS[fs]], ya)
    joblib.dump({"model": final, "features": FEATURE_SETS[fs], "threshold": threshold, "h_bg": h_bg,
                 "model_name": mn, "feature_set": fs}, out / "tmsnp_model_2026-11.joblib")
    card = {
        "model": mn, "feature_set": fs, "features": FEATURE_SETS[fs], "n_train": int(len(D)),
        "n_pathogenic": int(ya.sum()), "n_proteins": int(D.acc.nunique()), "threshold_youden": threshold,
        "oof_protein_split": {"roc_auc": float(roc_auc_score(y2, p_oof)), "pr_auc": float(average_precision_score(y2, p_oof)),
                              "sensitivity": float(tpr[j]), "specificity": float(1 - fpr[j]),
                              "mcc": float(matthews_corrcoef(y2, pred)), "roc_auc_by_patho_source": by_source},
        "data": "snps_all_sources.tsv 2026-11; Pfam 39; UniProt 2026_04", "built": time.strftime("%Y-%m-%d"),
    }
    json.dump(card, open(out / "model_card.json", "w"), indent=2)
    print(R.round(3).to_string(index=False))
    print(B.round(3).to_string(index=False))
    print(json.dumps(card["oof_protein_split"], indent=1), f"threshold {threshold:.3f}", f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main(*sys.argv[1:3])
