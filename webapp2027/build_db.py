#!/usr/bin/env python3
"""Build the SQLite database used by the TMSNP 2027 web prototype from the pipeline outputs.

Tables
  proteins     all reviewed human proteins with >=1 helical TM segment (UniProt 2026_04); in_db = has variants
  tm_segments  helical TRANSMEM segments (uniprot/tm_segments.tsv)
  variants     merged/snps_all_sources.tsv (one row per acc x position x aa_mut), enriched with the UniProt note,
               ClinVar significance / review status / VariationID and the AlphaMissense score
  variant_pfam pfam/snp_eval.tsv (one row per variant x Pfam family copy)
  pos_pfam     per TM position of the database proteins: tmsnp_features.position_table (Pfam family/copy,
               alignment column, residues, gap fraction, 20 residue frequencies), so that features of variants absent from the database can be computed
               on request with exactly the definitions of pipeline2027/pfam_features.py
  pos_context  per TM position context features (pipeline2027/context_features.py), if built
  am           AlphaMissense scores for every substitution at the TM positions of the database proteins
  meta         dataset versions and counts

Also writes gzipped TSV downloads to data/downloads/.

Usage: python build_db.py RESULTS_DIR ALPHAMISSENSE_TSV_GZ [OUT_DIR]
Memory: AlphaMissense (216 M rows) is streamed in chunks; run with ulimit/nice as the rest of the pipeline.
"""
import shutil
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline2027"))
from tmsnp_features import position_table  # noqa: E402


def tm_positions(T, accs):
    out = {}
    for a, s, e in zip(T.acc, T.tm_start, T.tm_final):
        if a in accs:
            out.setdefault(a, set()).update(range(int(s), int(e) + 1))
    return out


def load_am(path, tmpos):
    parts = []
    for ch in pd.read_csv(path, sep="\t", comment="#", chunksize=2_000_000, header=None,
                          names=["acc", "pv", "am", "am_class"], dtype=str):
        ch = ch[ch.acc.isin(tmpos.keys())]
        if ch.empty:
            continue
        ch = ch.assign(aa_ref=ch.pv.str[0], aa_mut=ch.pv.str[-1], pos=ch.pv.str[1:-1].astype(int))
        keep = [p in tmpos[a] for a, p in zip(ch.acc, ch.pos)]
        parts.append(ch.loc[keep, ["acc", "pos", "aa_ref", "aa_mut", "am", "am_class"]])
    A = pd.concat(parts, ignore_index=True)
    A["am"] = A.am.astype(float)
    return A


def main(res, am_file, out):
    res, out = Path(res), Path(out)
    (out / "downloads").mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t",
                    usecols=["acc", "entry_name", "gene", "length", "sequence", "mane_np", "ensg"])
    T = pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t")
    P = P[P.acc.isin(set(T.acc))].copy()
    V = pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t")
    V["snp_pos"] = V.snp_pos.astype(int)
    accs = set(V.acc)
    P["in_db"] = P.acc.isin(accs).astype(int)
    seq = dict(zip(P.acc, P.sequence))
    tmpos = tm_positions(T, accs)

    # enrichment: UniProt note, ClinVar significance
    U = pd.read_csv(res / "uniprot/uniprot_variants.tsv", sep="\t", usecols=["snp_id", "note", "uniprot_class"])
    C = pd.read_csv(res / "clinvar/clinvar_tm.tsv", sep="\t", usecols=["snp_id", "clinsig", "review", "variation_id"])
    V = V.merge(U.drop_duplicates("snp_id"), on="snp_id", how="left")
    V = V.merge(C.drop_duplicates("snp_id"), on="snp_id", how="left")

    print("AlphaMissense (streaming)...", flush=True)
    A = load_am(am_file, tmpos)
    # AlphaMissense used UniProt 2021 sequences: keep only substitutions whose reference residue matches the
    # current canonical sequence (otherwise a position can carry two reference residues)
    ok = [seq[a][p - 1] == r if p <= len(seq[a]) else False for a, p, r in zip(A.acc, A.pos, A.aa_ref)]
    print(f"AlphaMissense rows dropped (reference mismatch with UniProt 2026_04): {len(A) - sum(ok):,} "
          f"in {A.loc[[not x for x in ok], 'acc'].nunique()} proteins", flush=True)
    A = A[ok]
    V = V.merge(A[["acc", "pos", "aa_mut", "am", "am_class"]].rename(columns={"pos": "snp_pos"}),
                on=["acc", "snp_pos", "aa_mut"], how="left")

    # out-of-fold TMSNP score for database variants (protein-grouped CV): preferably the mean of 10 repeats over
    # all variants (pipeline2027/extra_analyses.py cv); else train_model.py's (variants with AlphaMissense only)
    oof = res / "extra" / "oof_all.tsv.gz"
    if not oof.exists():
        oof = res / "model" / "oof_predictions.tsv.gz"
    if oof.exists():
        O = pd.read_csv(oof, sep="\t", usecols=["acc", "snp_pos", "aa_mut", "tmsnp_oof"])
        V = V.merge(O, on=["acc", "snp_pos", "aa_mut"], how="left")
    E = pd.read_csv(res / "pfam/snp_eval.tsv", sep="\t",
                    usecols=["acc", "snp_pos", "aa_mut", "pfam", "copy", "aln_col", "n_col_residues",
                             "subs_mat", "freq_ref", "freq_mut", "entropy"])
    E["snp_pos"] = E.snp_pos.astype(int)

    print("Pfam per-position frequencies...", flush=True)
    PP = position_table(res / "pfam" / "cache", seq, T, accs)
    pcf = res / "features" / "pos_context.tsv.gz"   # context_features.py (topology, sites, AlphaFold, orthologues)
    PC = pd.read_csv(pcf, sep="\t") if pcf.exists() else None

    db = out / "tmsnp.sqlite"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    P.to_sql("proteins", con, index=False)
    T[["acc", "tm_start", "tm_final", "note"]].to_sql("tm_segments", con, index=False)
    V.to_sql("variants", con, index=False)
    E.to_sql("variant_pfam", con, index=False)
    PP.to_sql("pos_pfam", con, index=False)
    if PC is not None:
        PC.to_sql("pos_context", con, index=False)
    A.to_sql("am", con, index=False)
    meta = {
        "uniprot": "UniProtKB/Swiss-Prot 2026_04", "clinvar": "ClinVar variant_summary 2026-11",
        "gnomad": "gnomAD v4.1 (GRCh38)", "pfam": "Pfam 39 full alignments (InterPro API)",
        "alphamissense": "AlphaMissense (Cheng et al. 2023, Zenodo 8208688)",
        "n_variants": len(V), "n_pathogenic": int((V.pathogenic_bin == 1).sum()),
        "n_nonpathogenic": int((V.pathogenic_bin == 0).sum()), "n_proteins_db": len(accs),
        "n_tm_proteins": len(P), "n_tm_segments": len(T), "build": pd.Timestamp.now().strftime("%Y-%m-%d"),
    }
    pd.DataFrame(list(meta.items()), columns=["key", "value"]).astype(str).to_sql("meta", con, index=False)
    for sql in ["CREATE INDEX i_p_gene ON proteins(gene)", "CREATE INDEX i_p_entry ON proteins(entry_name)",
                "CREATE INDEX i_t ON tm_segments(acc)", "CREATE INDEX i_v ON variants(acc, snp_pos)",
                "CREATE INDEX i_vp ON variant_pfam(acc, snp_pos, aa_mut)", "CREATE INDEX i_pp ON pos_pfam(acc, pos)",
                "CREATE INDEX i_am ON am(acc, pos, aa_mut)"]\
            + (["CREATE INDEX i_pc ON pos_context(acc, pos)"] if PC is not None else []):
        con.execute(sql)
    con.commit()
    con.close()

    for f in ("tmsnp_model_2026-11.joblib", "model_card.json"):   # retrained model, if available
        if (res / "model" / f).exists():
            shutil.copy(res / "model" / f, out / f)
    cols = ["acc", "id", "gene", "snp_pos", "aa_ref", "aa_mut", "pathogenic", "pathogenic_bin", "source", "snp_id",
            "snp_rs", "gnomad_freq", "clinsig", "review", "note"] + (["tmsnp_oof"] if "tmsnp_oof" in V else [])
    # AlphaMissense columns are deliberately excluded from the public download: AlphaMissense data is
    # licensed CC BY-NC-SA 4.0, which we cannot re-license for redistribution from this server.
    V[cols].to_csv(out / "downloads/tmsnp_variants_2026-11.tsv.gz", sep="\t", index=False)
    E.to_csv(out / "downloads/tmsnp_pfam_features_2026-11.tsv.gz", sep="\t", index=False)
    T.to_csv(out / "downloads/tmsnp_tm_segments_2026-11.tsv.gz", sep="\t", index=False)
    print({k: v for k, v in meta.items() if k.startswith("n_")}, f"pos_pfam={len(PP):,} am={len(A):,}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else Path(__file__).parent / "data")
