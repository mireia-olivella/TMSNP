#!/usr/bin/env python3
"""ClinVar variant_summary -> pathogenic missense variants in UniProt TM segments.

Replaces clinvar/ClinVar.sh (sed/awk over the web export) + clinvar_clean.py + clinvar_reclean.py + clinvar2tmsnp.py.

Filters (original intent, made explicit):
  Assembly == GRCh38; Type == 'single nucleotide variant'; Name has a protein change '(p.Xaa123Yaa)' with two
  standard amino acids that differ (excludes '=', 'Ter', '?', delins, fs, ext, '[...]');
  germline classification P/LP with HomolVar2027's is_pathogenic rule (see plp_code; includes low penetrance and
  e.g. 'Pathogenic; risk factor'). Code as in the original: 1 = Pathogenic (or P/LP), 2 = Likely pathogenic.
  Conflicting, VUS, risk-factor-only, etc. are not included. ReviewStatus >= 1 star (MIN1STAR; the original did
  not filter it).

Mapping to UniProt (the original matched gene symbols only and never checked the residue):
  NM accession (version-less) -> UniProt entry + isoform through the RefSeq / MANE cross-references, reference
  residue checked on that isoform, position transferred to the canonical sequence by alignment (isoform_map.py).
  NMs not cross-referenced by UniProt are dropped (no gene-symbol fallback: it accepts chance residue matches).

Usage: python process_clinvar.py variant_summary.txt.gz UNIPROT_DIR ISOFORM_FASTA OUTDIR
"""
import re
import sys
from pathlib import Path

import pandas as pd

from isoform_map import IsoformMapper

THREE2ONE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
             "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
             "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
PCHANGE = re.compile(r"^(NM_\d+)\.\d+\(([^)]+)\):c\.[^ ]+ \(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)$")
# Same rule as HomolVar2027 settings.is_pathogenic: first ';'-part of the aggregate germline classification, every
# '/'-separated term in PLP_TERMS. Code: 2 if all terms are 'Likely ...' (LP), else 1 (P), as the original 1/2 codes.
PLP_TERMS = {"Pathogenic", "Likely pathogenic", "Pathogenic, low penetrance", "Likely pathogenic, low penetrance"}


# ClinVar review status with >= 1 star (user decision 2026-11-14); 0-star statuses ('no assertion criteria
# provided', 'no assertion provided', 'no classification provided') are excluded.
MIN1STAR = {"criteria provided, single submitter", "criteria provided, multiple submitters, no conflicts",
            "reviewed by expert panel", "practice guideline"}


def plp_code(classification):
    if not isinstance(classification, str):
        return 0
    terms = [t.strip() for t in classification.split("(Last reviewed")[0].split(";")[0].strip().split("/")]
    if not terms or not all(t in PLP_TERMS for t in terms):
        return 0
    return 2 if all(t.startswith("Likely") for t in terms) else 1


def main(src, updir, isoform_fasta, outdir):
    updir, outdir = Path(updir), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    head = pd.read_csv(src, sep="\t", nrows=0).columns.tolist()
    sigcol = "ClinicalSignificance" if "ClinicalSignificance" in head else [c for c in head if "Germline" in c and "lassification" in c][0]
    use = ["#AlleleID", "Type", "Name", "GeneSymbol", sigcol, "RS# (dbSNP)", "Assembly", "ReviewStatus",
           "VariationID", "OriginSimple", "LastEvaluated", "Chromosome", "PositionVCF", "ReferenceAlleleVCF",
           "AlternateAlleleVCF"]
    use = [c for c in use if c in head]
    # Read in chunks and filter each one: the full file (~8 M rows) does not fit comfortably in RAM.
    n0 = n1 = 0
    parts = []
    for ch in pd.read_csv(src, sep="\t", usecols=use, dtype=str, chunksize=200_000):
        ch = ch.rename(columns={"#AlleleID": "allele_id", "RS# (dbSNP)": "rs", sigcol: "clinsig"})
        n0 += len(ch)
        ch = ch[(ch.Assembly == "GRCh38") & (ch.Type == "single nucleotide variant")]
        n1 += len(ch)
        parts.append(ch[ch.clinsig.map(plp_code) > 0])
    cv = pd.concat(parts, ignore_index=True)
    del parts
    n2 = len(cv)
    m = cv.Name.str.extract(PCHANGE)
    m.columns = ["nm", "gene_name", "ref3", "pos", "mut3"]
    cv = pd.concat([cv, m], axis=1).dropna(subset=["nm"])
    cv = cv[cv.ref3.isin(THREE2ONE) & cv.mut3.isin(THREE2ONE) & (cv.ref3 != cv.mut3)].copy()
    n3 = len(cv)
    cv["aa_ref"] = cv.ref3.map(THREE2ONE)
    cv["aa_mut"] = cv.mut3.map(THREE2ONE)
    cv["snp_pos"] = cv.pos.astype(int)
    cv["pathogenic"] = cv.clinsig.map(plp_code)
    print(f"variant_summary rows: {n0:,}; GRCh38 SNV: {n1:,}; P/LP/P-LP: {n2:,}; missense p.: {n3:,} "
          f"(classification column: {sigcol})")

    mapper = IsoformMapper(updir, isoform_fasta)
    rows, status = [], {}
    for r in cv.itertuples(index=False):
        hits = mapper.to_canonical(r.nm, r.snp_pos, r.aa_ref)
        if not hits:
            status["nm_not_in_tm_entries"] = status.get("nm_not_in_tm_entries", 0) + 1
            continue
        good = [h for h in hits if h[3] == "ok"]
        for acc, cpos, iso, st in (good or hits[:1]):
            status[st] = status.get(st, 0) + 1
            rows.append(dict(acc=acc, snp_pos=cpos, isoform=iso, map_status=st, ref_ok=st == "ok",
                             pos_transcript=r.snp_pos, gene=r.gene_name, nm=r.nm, snp_id=f"CLI_{r.VariationID}",
                             snp_rs=("rs" + r.rs) if isinstance(r.rs, str) and r.rs != "-1" else "",
                             aa_ref=r.aa_ref, aa_mut=r.aa_mut, pathogenic=r.pathogenic, clinsig=r.clinsig,
                             review=r.ReviewStatus, variation_id=r.VariationID, chrom=r.Chromosome,
                             pos_vcf=r.PositionVCF, ref_vcf=r.ReferenceAlleleVCF, alt_vcf=r.AlternateAlleleVCF))
    M = pd.DataFrame(rows)
    print(f"NM linked to a TM UniProt entry: {len(M):,} rows ({M.acc.nunique():,} proteins); mapping status: {status}")
    print(f"mapped through a non-canonical isoform: {((M.map_status == 'ok') & (M.pos_transcript != M.snp_pos)).sum():,} "
          f"(position changed)")

    T = pd.read_csv(updir / "tm_segments.tsv", sep="\t")
    X = M[M.ref_ok].merge(T[["acc", "tm_start", "tm_final"]], on="acc", how="left")
    X = X[(X.snp_pos >= X.tm_start) & (X.snp_pos <= X.tm_final)].drop(columns=["tm_start", "tm_final"])
    M["in_tm"] = M.set_index(["acc", "snp_id"]).index.isin(X.set_index(["acc", "snp_id"]).index)
    M.to_csv(outdir / "clinvar_missense_PLP_mapped.tsv", sep="\t", index=False)
    M["star1"] = M.review.isin(MIN1STAR)
    ok = M[M.ref_ok & M.in_tm & M.star1]
    # one row per (acc, pos, aa_mut): several VariationIDs (different codons) can give the same protein change
    ok = ok.sort_values(["acc", "snp_pos", "aa_mut", "pathogenic", "variation_id"]) \
           .drop_duplicates(["acc", "snp_pos", "aa_mut"], keep="first")
    ok.to_csv(outdir / "clinvar_tm.tsv", sep="\t", index=False)
    print(f"in TM (mapped): {M.in_tm.sum():,} rows; >=1 star: {(M.in_tm & M.star1).sum():,}; "
          f"unique (acc,pos,aa_mut): {len(ok):,} in {ok.acc.nunique():,} proteins "
          f"(P: {(ok.pathogenic == 1).sum():,}, LP: {(ok.pathogenic == 2).sum():,})")


if __name__ == "__main__":
    main(*sys.argv[1:5])
