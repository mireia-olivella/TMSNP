#!/usr/bin/env python3
"""Additional analyses of the final TMSNP model (RF, 'all' features), requested 2026-11-25.

Inputs (RESULTS = results directory): model/features.tsv.gz (one row per variant: features, label, source,
AlphaMissense score `am`, homology family), merged/snps_all_sources.tsv (gnomAD allele frequency),
model/model_card.json. Outputs in RESULTS/extra/.

Subcommands
  cv    Repeated grouped 5-fold CV (protein split and homology-family split) on all 38,602 variants, with nested
        decision thresholds: the TMSNP threshold is chosen on inner grouped 3-fold CV predictions of the outer
        training folds only, either by Youden's J or to match the sensitivity that AlphaMissense reaches at its
        official threshold (0.564) on the same training folds. AlphaMissense is evaluated at 0.564 and at the
        Youden threshold of the training folds (no model fitting needed). Metrics are averaged over repeats;
        95% CIs by protein bootstrap (each resample: metric averaged over repeats). Outputs: cv_oof.tsv.gz
        (per-repeat out-of-fold scores and thresholds), cv_metrics.tsv, cv_thresholds.tsv, and oof_all.tsv.gz
        (protein-split OOF score averaged over repeats, for every variant; used by the web prototype).
  shap  Out-of-fold SHAP values (TreeExplainer, path-dependent): each variant of a stratified sample is explained
        by the fold model that did not see its protein (protein split, seed 0), so explanations match the
        cross-validated scores. Outputs: shap_values.tsv.gz, shap_importance.tsv (mean |SHAP| by feature and by
        feature group, overall and by true class), shap_direction.tsv (Spearman rho between feature value and SHAP
        value: sign = direction of the effect), shap_top_group.tsv (feature group with the largest contribution
        towards 'pathogenic' in correctly predicted pathogenic variants).
  bias  TMSNP (oof_all.tsv.gz, from `cv`) vs AlphaMissense by source of the negatives (gnomAD vs UniProt benign),
        by source of the positives, and by gnomAD allele-frequency bin of the negatives. Question: is the advantage
        of AlphaMissense concentrated on gnomAD negatives (AlphaMissense learnt from population frequencies)?
        Output: bias.tsv (ROC AUC of both scores and difference, protein-bootstrap CIs).

  combo TMSNP + AlphaMissense (all+AM RF) with the same 10 repeats and splits; Spearman TMSNP vs AM (needs cv).

Usage: python extra_analyses.py RESULTS {cv|shap|bias|combo} [--repeats=10] [--jobs=3] [--n=6000] [--boot=1000]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold

import train_model as tm
from tmsnp_features import CONS_PLUS, ONEHOT, ORIGINAL, ORTH, PHYSCHEM, SITES, STRUCT, TMCTX, TOPO

AM_THR = 0.564   # AlphaMissense 'likely pathogenic' cut-off (Cheng et al. 2023)
FEATURES = tm.FEATURE_SETS["all"]
GROUP_OF = {}
for name, cols in [("Pfam conservation (original)", ORIGINAL), ("Residue identity (one-hot)", ONEHOT),
                   ("Pfam conservation (extra)", CONS_PLUS), ("Physico-chemical change", PHYSCHEM),
                   ("Position in the TM helix", TMCTX), ("Topology", TOPO), ("UniProt sites", SITES),
                   ("AlphaFold structure / membrane depth", STRUCT), ("Orthologue conservation", ORTH)]:
    GROUP_OF.update({c: name for c in cols})
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:.0f}s]", *a, flush=True)


def youden(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def thr_for_sens(y, s, sens):
    """Highest threshold whose sensitivity is >= sens."""
    p = np.sort(s[y == 1])[::-1]
    k = min(len(p) - 1, max(0, int(np.ceil(sens * len(p))) - 1))
    return float(p[k])


def counts_metrics(y, call):
    tp = np.sum((call == 1) & (y == 1)); tn = np.sum((call == 0) & (y == 0))
    fp = np.sum((call == 1) & (y == 0)); fn = np.sum((call == 0) & (y == 1))
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"sensitivity": sens, "specificity": spec, "ppv": tp / max(tp + fp, 1), "npv": tn / max(tn + fn, 1),
            "mcc": (tp * tn - fp * fn) / den if den else 0.0, "balanced_acc": (sens + spec) / 2}


def load(res):
    F = pd.read_csv(res / "model/features.tsv.gz", sep="\t")
    F = F.sort_values(["acc", "snp_pos", "aa_mut"]).reset_index(drop=True)
    return F


# ----------------------------------------------------------------------------------------------------------- cv
def nested_cv(make, X, y, am, groups, seed):
    n = len(y)
    out = {"score": np.full(n, np.nan), "t_youden": np.full(n, np.nan), "t_match": np.full(n, np.nan),
           "am_t_youden": np.full(n, np.nan), "fold": np.zeros(n, int)}
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)):
        inner = np.zeros(len(tr))
        for itr, ite in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X.iloc[tr], y[tr], groups[tr]):
            inner[ite] = make().fit(X.iloc[tr[itr]], y[tr[itr]]).predict_proba(X.iloc[tr[ite]])[:, 1]
        a = ~np.isnan(am[tr])
        sens_am = np.mean(am[tr][a & (y[tr] == 1)] >= AM_THR)
        out["t_youden"][te] = youden(y[tr], inner)
        out["t_match"][te] = thr_for_sens(y[tr], inner, sens_am)
        out["am_t_youden"][te] = youden(y[tr][a], am[tr][a])
        out["score"][te] = make().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        out["fold"][te] = k
    return out


def repeat_metrics(y, R, am):
    """Metrics of one repeat (dict of arrays), on the AlphaMissense subset, for TMSNP and AlphaMissense."""
    s, a = R["score"], am
    d = {("roc_auc", "TMSNP"): roc_auc_score(y, s), ("roc_auc", "AlphaMissense"): roc_auc_score(y, a),
         ("pr_auc", "TMSNP"): average_precision_score(y, s), ("pr_auc", "AlphaMissense"): average_precision_score(y, a)}
    for setting, ct, ca in [("Youden (nested)", s >= R["t_youden"], a >= R["am_t_youden"]),
                            ("AM 0.564 / TMSNP matched sensitivity (nested)", s >= R["t_match"], a >= AM_THR)]:
        for m, v in counts_metrics(y, ct.astype(int)).items():
            d[(f"{m} | {setting}", "TMSNP")] = v
        for m, v in counts_metrics(y, ca.astype(int)).items():
            d[(f"{m} | {setting}", "AlphaMissense")] = v
    return d


def cmd_cv(res, out, repeats, jobs, nboot):
    tm.N_JOBS = jobs
    make = tm.models()["RF"]
    F = load(res)
    X, y, am = F[FEATURES], F.pathogenic_bin.to_numpy(), F.am.to_numpy()
    log(f"{len(F):,} variants ({y.sum():,} pathogenic), {F.acc.nunique()} proteins, {F.family.nunique()} families; "
        f"{repeats} repeats, RF n_jobs={jobs}")
    rows, oof_rows, thr_rows = [], [], []
    for split, groups in [("protein", F.acc.to_numpy()), ("family", F.family.to_numpy())]:
        reps = []
        for r in range(repeats):
            R = nested_cv(make, X, y, am, groups, seed=r)
            reps.append(R)
            oof_rows.append(pd.DataFrame({"split": split, "repeat": r, "row": np.arange(len(y)), **R}))
            thr_rows.append({"split": split, "repeat": r, **{k: R[k].mean() for k in
                                                              ("t_youden", "t_match", "am_t_youden")}})
            log(f"{split} repeat {r}: ROC AUC all {roc_auc_score(y, R['score']):.3f}; thresholds Youden "
                f"{np.unique(R['t_youden']).round(3)}, matched {np.unique(R['t_match']).round(3)}")
        # metrics on the AlphaMissense subset (paired comparison) + TMSNP on all variants
        a = ~np.isnan(am)
        ya, ama, ga = y[a], am[a], F.acc.to_numpy()[a]
        RA = [{k: v[a] for k, v in R.items()} for R in reps]
        point = pd.DataFrame([repeat_metrics(ya, R, ama) for R in RA])
        allv = np.array([roc_auc_score(y, R["score"]) for R in reps])
        # protein bootstrap (resample proteins; metric averaged over repeats in each resample)
        rng = np.random.default_rng(0)
        ug = np.unique(ga)
        idx_by = {g: np.flatnonzero(ga == g) for g in ug}
        boots = []
        for b in range(nboot):
            idx = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))])
            if ya[idx].min() == ya[idx].max():
                continue
            boots.append(pd.DataFrame([repeat_metrics(ya[idx], {k: v[idx] for k, v in R.items()}, ama[idx])
                                       for R in RA]).mean())
            if b % 200 == 0:
                log(f"{split} bootstrap {b}/{nboot}")
        B = pd.DataFrame(boots)
        for metric in dict.fromkeys(m for m, _ in point.columns):
            t, am_ = B[(metric, "TMSNP")], B[(metric, "AlphaMissense")]
            rows.append({"split": split, "metric": metric, "n": int(a.sum()), "n_patho": int(ya.sum()),
                         "TMSNP": point[(metric, "TMSNP")].mean(), "TMSNP_sd_repeats": point[(metric, "TMSNP")].std(),
                         "TMSNP_lo": t.quantile(.025), "TMSNP_hi": t.quantile(.975),
                         "AlphaMissense": point[(metric, "AlphaMissense")].mean(),
                         "AM_lo": am_.quantile(.025), "AM_hi": am_.quantile(.975),
                         "diff": (point[(metric, "TMSNP")] - point[(metric, "AlphaMissense")]).mean(),
                         "diff_lo": (t - am_).quantile(.025), "diff_hi": (t - am_).quantile(.975)})
        rows.append({"split": split, "metric": "roc_auc (all variants, TMSNP only)", "n": len(y),
                     "n_patho": int(y.sum()), "TMSNP": allv.mean(), "TMSNP_sd_repeats": allv.std(ddof=1)})
        pd.DataFrame(rows).to_csv(out / "cv_metrics.tsv", sep="\t", index=False, float_format="%.4f")
    O = pd.concat(oof_rows, ignore_index=True)
    O.to_csv(out / "cv_oof.tsv.gz", sep="\t", index=False, float_format="%.5f")
    pd.DataFrame(thr_rows).to_csv(out / "cv_thresholds.tsv", sep="\t", index=False, float_format="%.4f")
    P = O[O.split == "protein"].groupby("row").score.agg(["mean", "std"])
    keys = F[["acc", "snp_pos", "aa_ref", "aa_mut", "pathogenic_bin", "source", "am"]].copy()
    keys["tmsnp_oof"], keys["tmsnp_oof_sd"] = P["mean"].to_numpy(), P["std"].to_numpy()
    keys.to_csv(out / "oof_all.tsv.gz", sep="\t", index=False, float_format="%.5f")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(pd.DataFrame(rows).round(3).to_string(index=False))


# --------------------------------------------------------------------------------------------------------- shap
def cmd_shap(res, out, jobs, n):
    import shap
    tm.N_JOBS = jobs
    make = tm.models()["RF"]
    F = load(res)
    X, y = F[FEATURES], F.pathogenic_bin.to_numpy()
    thr = json.load(open(res / "model/model_card.json"))["threshold_youden"]
    rng = np.random.default_rng(0)
    pick = np.zeros(len(y), bool)
    for c in (0, 1):   # stratified sample: n/2 per class (all if fewer)
        idx = np.flatnonzero(y == c)
        pick[rng.choice(idx, min(len(idx), n // 2), replace=False)] = True
    log(f"SHAP sample: {pick.sum():,} variants ({y[pick].sum():,} pathogenic)")
    parts = []
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, F.acc)):
        te = te[pick[te]]
        pipe = make().fit(X.iloc[tr], y[tr])
        imp, rf = pipe[0], pipe[1]
        Xt = imp.transform(X.iloc[te])
        names = list(imp.get_feature_names_out())
        ex = shap.TreeExplainer(rf)
        sv = ex.shap_values(Xt, check_additivity=False)
        sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv[1]
        base = ex.expected_value[1] if np.ndim(ex.expected_value) else ex.expected_value
        S = pd.DataFrame(sv, columns=names)
        # missing-indicator columns are added to their feature
        for c in [c for c in names if c.startswith("missingindicator_")]:
            S[c.removeprefix("missingindicator_")] += S.pop(c)
        S.insert(0, "base", base)
        S.insert(0, "score", rf.predict_proba(Xt)[:, 1])
        S.insert(0, "row", te)
        parts.append(S)
        log(f"fold {k}: {len(te)} variants explained")
    S = pd.concat(parts).sort_values("row").reset_index(drop=True)
    meta = F.loc[S.row, ["acc", "snp_pos", "aa_ref", "aa_mut", "pathogenic_bin", "source", "am"]].reset_index(drop=True)
    pd.concat([meta, S], axis=1).to_csv(out / "shap_values.tsv.gz", sep="\t", index=False, float_format="%.5f")
    V = S[FEATURES]
    yy = meta.pathogenic_bin.to_numpy()
    imp_f = pd.DataFrame({"feature": FEATURES, "group": [GROUP_OF[c] for c in FEATURES],
                          "mean_abs_shap": V.abs().mean().to_numpy(),
                          "mean_abs_shap_patho": V[yy == 1].abs().mean().to_numpy(),
                          "mean_abs_shap_nonpatho": V[yy == 0].abs().mean().to_numpy(),
                          "mean_shap_patho": V[yy == 1].mean().to_numpy(),
                          "mean_shap_nonpatho": V[yy == 0].mean().to_numpy()})
    G = V.T.groupby(imp_f.set_index("feature").group).sum().T   # group SHAP = sum of its features (per variant)
    imp_g = pd.DataFrame({"feature": "(group total)", "group": G.columns, "mean_abs_shap": G.abs().mean().to_numpy(),
                          "mean_abs_shap_patho": G[yy == 1].abs().mean().to_numpy(),
                          "mean_abs_shap_nonpatho": G[yy == 0].abs().mean().to_numpy(),
                          "mean_shap_patho": G[yy == 1].mean().to_numpy(),
                          "mean_shap_nonpatho": G[yy == 0].mean().to_numpy()})
    imp_all = pd.concat([imp_g.sort_values("mean_abs_shap", ascending=False),
                         imp_f.sort_values("mean_abs_shap", ascending=False)])
    imp_all.to_csv(out / "shap_importance.tsv", sep="\t", index=False, float_format="%.5f")
    from scipy.stats import spearmanr
    Xs = F.loc[S.row, FEATURES].reset_index(drop=True)
    dirs = []
    for c in imp_f.sort_values("mean_abs_shap", ascending=False).feature.head(30):
        ok = Xs[c].notna()
        rho = spearmanr(Xs.loc[ok, c], V.loc[ok, c]).correlation if Xs.loc[ok, c].nunique() > 1 else np.nan
        dirs.append({"feature": c, "group": GROUP_OF[c], "mean_abs_shap": V[c].abs().mean(), "rho_value_vs_shap": rho,
                     "frac_missing": 1 - ok.mean()})
    pd.DataFrame(dirs).to_csv(out / "shap_direction.tsv", sep="\t", index=False, float_format="%.4f")
    tp = (yy == 1) & (S.score.to_numpy() >= thr)
    top = G[tp].idxmax(axis=1).value_counts()
    T = pd.DataFrame({"group": top.index, "n_true_positives": top.to_numpy(), "frac": (top / tp.sum()).to_numpy()})
    T.to_csv(out / "shap_top_group.tsv", sep="\t", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(imp_g.sort_values("mean_abs_shap", ascending=False).round(4).to_string(index=False))
        print(pd.DataFrame(dirs).head(20).round(3).to_string(index=False))
        print(f"true positives (OOF score >= {thr:.3f}): {tp.sum()}")
        print(T.round(3).to_string(index=False))


# --------------------------------------------------------------------------------------------------------- bias
def cmd_bias(res, out, nboot):
    O = pd.read_csv(out / "oof_all.tsv.gz", sep="\t")
    M = pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t", usecols=["acc", "snp_pos", "aa_mut", "gnomad_freq"])
    O = O.merge(M.drop_duplicates(["acc", "snp_pos", "aa_mut"]), on=["acc", "snp_pos", "aa_mut"], how="left")
    O = O[O.am.notna()].reset_index(drop=True)
    pos = O.pathogenic_bin == 1
    neg = O.pathogenic_bin == 0
    af = O.gnomad_freq
    comps = [("all positives vs all negatives", pos, neg),
             ("all positives vs gnomAD negatives", pos, neg & (O.source == "gnomad")),
             ("all positives vs UniProt benign negatives", pos, neg & (O.source == "uniprot")),
             ("UniProt positives vs gnomAD negatives", pos & (O.source == "uniprot"), neg & (O.source == "gnomad")),
             ("ClinVar positives vs gnomAD negatives", pos & (O.source == "clinvar"), neg & (O.source == "gnomad")),
             ("UniProt positives vs UniProt benign", pos & (O.source == "uniprot"), neg & (O.source == "uniprot")),
             ("ClinVar positives vs UniProt benign", pos & (O.source == "clinvar"), neg & (O.source == "uniprot"))]
    for lo, hi, lab in [(0, 1e-5, "AF < 1e-5"), (1e-5, 1e-4, "AF 1e-5 to 1e-4"), (1e-4, 1e-3, "AF 1e-4 to 1e-3"),
                        (1e-3, 1.1, "AF >= 1e-3")]:
        comps.append((f"all positives vs gnomAD negatives, {lab}", pos,
                      neg & (O.source == "gnomad") & (af >= lo) & (af < hi)))
    rows = []
    for name, p, q in comps:
        sel = (p | q).to_numpy()
        D = O[sel]
        b = tm.boot(D.pathogenic_bin.to_numpy(), {"TMSNP": D.tmsnp_oof.to_numpy(), "AlphaMissense": D.am.to_numpy()},
                    D.acc.to_numpy(), n=nboot)
        b = b.set_index("score")
        rows.append({"comparison": name, "n_patho": int(p.sum()), "n_nonpatho": int(q.sum()),
                     "n_proteins": D.acc.nunique(),
                     "TMSNP": b.auc["TMSNP"], "TMSNP_lo": b.ci_lo["TMSNP"], "TMSNP_hi": b.ci_hi["TMSNP"],
                     "AlphaMissense": b.auc["AlphaMissense"], "AM_lo": b.ci_lo["AlphaMissense"],
                     "AM_hi": b.ci_hi["AlphaMissense"],
                     "diff_TMSNP_minus_AM": -b.diff_vs_TMSNP["AlphaMissense"],
                     "diff_lo": -b.diff_hi["AlphaMissense"], "diff_hi": -b.diff_lo["AlphaMissense"]})
        log(name, "done")
    R = pd.DataFrame(rows)
    R.to_csv(out / "bias.tsv", sep="\t", index=False, float_format="%.4f")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(R.round(3).to_string(index=False))


# -------------------------------------------------------------------------------------------------------- combo
def cmd_combo(res, out, repeats, jobs, nboot):
    """TMSNP + AlphaMissense ('all+AM' RF) with the same repeats/splits/seeds as `cv`, on the AlphaMissense subset.

    ROC AUC of all+AM, TMSNP ('all', from cv_oof.tsv.gz) and AlphaMissense, averaged over repeats; protein bootstrap
    (each resample: AUC averaged over repeats) for the differences. Also Spearman rho between the repeat-mean TMSNP
    OOF score and AlphaMissense. Outputs: combo_metrics.tsv, combo_oof.tsv.gz.
    """
    from scipy.stats import spearmanr
    tm.N_JOBS = jobs
    make = tm.models()["RF"]
    F = load(res)
    a = F.am.notna().to_numpy()
    y_all = F.pathogenic_bin.to_numpy()
    X = F.loc[a, FEATURES + ["am"]].reset_index(drop=True)
    y, am = y_all[a], F.am.to_numpy()[a]
    CV = pd.read_csv(out / "cv_oof.tsv.gz", sep="\t", usecols=["split", "repeat", "row", "score"])
    rows, oof_rows = [], []
    for split, groups_all in [("protein", F.acc.to_numpy()), ("family", F.family.to_numpy())]:
        groups = groups_all[a]
        comb, tms = [], []
        for r in range(repeats):
            # same outer folds as cv (same seed, same rows): StratifiedGroupKFold on the subset differs from the folds
            # of the full set, so all+AM is refitted here with its own folds (seed r) on the subset
            p = tm.oof(make, X, y, groups, r)
            comb.append(p)
            t = CV[(CV.split == split) & (CV.repeat == r)].sort_values("row").score.to_numpy()[a]
            tms.append(t)
            oof_rows.append(pd.DataFrame({"split": split, "repeat": r, "row": np.flatnonzero(a), "score_all_am": p}))
            log(f"{split} repeat {r}: all+AM {roc_auc_score(y, p):.3f}  TMSNP {roc_auc_score(y, t):.3f}")
        point = {"all+AM": np.mean([roc_auc_score(y, p) for p in comb]),
                 "TMSNP": np.mean([roc_auc_score(y, t) for t in tms]), "AlphaMissense": roc_auc_score(y, am)}
        rng = np.random.default_rng(0)
        ug = np.unique(F.acc.to_numpy()[a])
        accs = F.acc.to_numpy()[a]
        idx_by = {g: np.flatnonzero(accs == g) for g in ug}
        B = []
        for b in range(nboot):
            idx = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug))])
            if y[idx].min() == y[idx].max():
                continue
            B.append({"all+AM": np.mean([roc_auc_score(y[idx], p[idx]) for p in comb]),
                      "TMSNP": np.mean([roc_auc_score(y[idx], t[idx]) for t in tms]),
                      "AlphaMissense": roc_auc_score(y[idx], am[idx])})
        B = pd.DataFrame(B)
        for k in point:
            rows.append({"split": split, "score": k, "roc_auc": point[k], "lo": B[k].quantile(.025),
                         "hi": B[k].quantile(.975)})
        for k1, k2 in [("all+AM", "AlphaMissense"), ("all+AM", "TMSNP"), ("TMSNP", "AlphaMissense")]:
            d = B[k1] - B[k2]
            rows.append({"split": split, "score": f"{k1} - {k2}", "roc_auc": point[k1] - point[k2],
                         "lo": d.quantile(.025), "hi": d.quantile(.975)})
        tmean = np.mean(tms, axis=0)
        rows.append({"split": split, "score": "Spearman rho (repeat-mean TMSNP OOF vs AlphaMissense)",
                     "roc_auc": spearmanr(tmean, am).correlation})
        rows.append({"split": split, "score": "Spearman rho, mean over single repeats",
                     "roc_auc": np.mean([spearmanr(t, am).correlation for t in tms])})
        pd.DataFrame(rows).to_csv(out / "combo_metrics.tsv", sep="\t", index=False, float_format="%.4f")
    pd.concat(oof_rows).to_csv(out / "combo_oof.tsv.gz", sep="\t", index=False, float_format="%.5f")
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    res = Path(sys.argv[1])
    opt = {a.split("=")[0][2:]: a.split("=")[1] for a in sys.argv[3:] if a.startswith("--")}
    out = res / "extra"
    out.mkdir(exist_ok=True)
    cmd = sys.argv[2]
    if cmd == "cv":
        cmd_cv(res, out, int(opt.get("repeats", 10)), int(opt.get("jobs", 3)), int(opt.get("boot", 1000)))
    elif cmd == "shap":
        cmd_shap(res, out, int(opt.get("jobs", 3)), int(opt.get("n", 6000)))
    elif cmd == "combo":
        cmd_combo(res, out, int(opt.get("repeats", 10)), int(opt.get("jobs", 3)), int(opt.get("boot", 1000)))
    elif cmd == "bias":
        cmd_bias(res, out, int(opt.get("boot", 1000)))
    else:
        sys.exit(__doc__)
