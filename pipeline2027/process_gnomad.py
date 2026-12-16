#!/usr/bin/env python3
"""gnomAD r4 raw JSON (per ENSG) -> missense variants in UniProt TM segments, non-pathogenic class (0).

Replaces gnomad/Gnomad.sh + gnomad2tmsnp.py. Raw JSON is read from several directories (HomolVar2027 download
first, then TMSNP's own), one gene at a time (low memory).

Per variant: consequence == missense_variant on the gnomAD canonical transcript, hgvsp p.Xaa123Yaa (standard aa,
ref != alt). The transcript (ENST) is mapped to UniProt entry + isoform through UniProt's Ensembl / MANE
cross-references; the reference residue is checked on that isoform and the position transferred to the canonical
sequence (isoform_map.py). Transcripts not cross-referenced by UniProt are dropped (a plain residue check on the
canonical sequence accepted ~8% chance matches). `same_as_mane`: gnomAD transcript == UniProt MANE-Select ENST.
AF: the query returns exome and genome AF separately (no joint AC/AN); gnomad_freq = max(exome AF, genome AF);
both are kept. Column `train` (used by merge_sources.py): AF > 1e-6 in exome OR genome, each AF counting only if that dataset
passes gnomAD QC (empty `filters`), as HomolVar2027 (drops AF 0/NA); raw JSON without QC filters is ignored; and
not excluded by the ClinVar significance served by gnomAD, with HomolVar's filter (P/LP, VUS, conflicting; see
homolvar_exclude). All rows are kept in the output with flags.

Usage: python process_gnomad.py RESULTS_DIR ISOFORM_FASTA RAW_DIR [RAW_DIR ...] [--all-regions]
  --all-regions: keep variants outside TM too (columns in_tm = helical TM, in_any_transmem = any TRANSMEM incl.
  beta-stranded) -> gnomad_missense_all_regions.tsv (for the TM vs non-TM benchmark)
"""
import csv
import json
import re
import sys
from pathlib import Path

import pandas as pd

from fetch_gnomad import has_filters
from isoform_map import IsoformMapper

THREE2ONE = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
             "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
             "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V"}
HGVSP = re.compile(r"^p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")
AF_THRESHOLD = 1e-6   # same as HomolVar2027 settings.AF_THRESHOLD: keep if exome AF > t OR genome AF > t
# ClinVar-in-gnomAD exclusion, copied from HomolVar2027 3_Data_filtering/gnomad_filtering.py:
#   exact values P / LP / P-LP / 'Pathogenic; drug response' / 'Pathogenic; other', or containing
#   'Uncertain significance', 'Conflicting interpretations of pathogenicity', 'Likely pathogenic'.
# Addition: ClinVar renamed 'Conflicting interpretations' -> 'Conflicting classifications of pathogenicity' (2024);
# HomolVar's literal string no longer matches current data, so both wordings are excluded here.
HV_EXACT = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic", "Pathogenic; drug response",
            "Pathogenic; other"}
HV_CONTAINS = ("Uncertain significance", "Conflicting interpretations of pathogenicity",
               "Conflicting classifications of pathogenicity", "Likely pathogenic")


def homolvar_exclude(cs):
    cs = cs if isinstance(cs, str) else ""
    return cs in HV_EXACT or any(t in cs for t in HV_CONTAINS)


def main(res, isoform_fasta, *rawdirs):
    all_regions = "--all-regions" in rawdirs
    rawdirs = [d for d in rawdirs if d != "--all-regions"]
    res = Path(res)
    out = res / "gnomad"
    out.mkdir(exist_ok=True)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", dtype=str).fillna("")
    M = pd.read_csv(res / "merged/snps_uniprot_clinvar.tsv", sep="\t", usecols=["acc"])
    P = P[P.acc.isin(set(M.acc))]
    seq = dict(zip(P.acc, P.sequence))
    model = set(P.acc)
    mane = {a: e.split(".")[0] for a, e in zip(P.acc, P.mane_enst)}
    mapper = IsoformMapper(res / "uniprot", isoform_fasta)
    by_ensg = {}
    for acc, s in zip(P.acc, P.ensg):
        for e in filter(None, s.split(",")):
            by_ensg.setdefault(e, []).append(acc)
    T = pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t")
    T = T[T.acc.isin(seq)]
    tm = {a: list(zip(g.tm_start, g.tm_final)) for a, g in T.groupby("acc")}
    TA = pd.read_csv(res / "uniprot/tm_segments_all.tsv", sep="\t")
    tm_any = {a: list(zip(g.tm_start, g.tm_final)) for a, g in TA[TA.acc.isin(seq)].groupby("acc")}
    tmp_path = out / "gnomad_missense_all_regions.tmp.tsv"
    tmp_fh, writer = (open(tmp_path, "w", newline=""), None) if all_regions else (None, None)

    rows, missing, stats = [], [], {"genes": 0, "missense": 0}
    for ensg, accs in sorted(by_ensg.items()):
        f = next((Path(d) / f"{ensg}.json" for d in rawdirs
                  if (Path(d) / f"{ensg}.json").exists() and has_filters(Path(d) / f"{ensg}.json")), None)
        if f is None:
            missing.append(ensg)
            continue
        g = json.load(open(f))["data"]["gene"]
        stats["genes"] += 1
        if not g or not g.get("variants"):
            continue
        cv = {c["variant_id"]: c["clinical_significance"] for c in (g.get("clinvar_variants") or [])}
        for v in g["variants"]:
            if v.get("consequence") != "missense_variant" or not v.get("hgvsp"):
                continue
            m = HGVSP.match(v["hgvsp"])
            if not m or m.group(1) not in THREE2ONE or m.group(3) not in THREE2ONE or m.group(1) == m.group(3):
                continue
            stats["missense"] += 1
            ref, pos, alt = THREE2ONE[m.group(1)], int(m.group(2)), THREE2ONE[m.group(3)]
            afe = (v.get("exome") or {}).get("af")
            afg = (v.get("genome") or {}).get("af")
            # QC as HomolVar2027: a dataset's AF only counts if that dataset passes QC (empty 'filters')
            qce = v.get("exome") is not None and not v["exome"].get("filters")
            qcg = v.get("genome") is not None and not v["genome"].get("filters")
            for acc, cpos, iso, st in mapper.to_canonical(v["transcript_id"], pos, ref):
                if acc not in model:
                    continue
                stats[st] = stats.get(st, 0) + 1
                if st != "ok":
                    continue
                in_tm = any(a <= cpos <= b for a, b in tm.get(acc, []))
                if not in_tm and not all_regions:
                    continue
                af = [x for x in (afe, afg) if x is not None]
                rows.append(dict(acc=acc, snp_id=f"BIG_{v['variant_id']}", snp_rs=v.get("rsid") or "",
                                 aa_ref=ref, aa_mut=alt, snp_pos=cpos, pos_transcript=pos, isoform=iso,
                                 pathogenic=0, gnomad_freq=max(af) if af else None, af_exome=afe, af_genome=afg,
                                 exome_pass=qce, genome_pass=qcg,
                                 transcript_id=v["transcript_id"], same_as_mane=v["transcript_id"] == mane.get(acc),
                                 clinvar_in_gnomad=cv.get(v["variant_id"], ""), ensg=ensg, in_tm=in_tm,
                                 in_any_transmem=any(a <= cpos <= b for a, b in tm_any.get(acc, []))))
        if all_regions and rows:   # stream to disk gene by gene (all regions: ~0.5 M rows)
            if writer is None:
                writer = csv.DictWriter(tmp_fh, fieldnames=list(rows[0]), delimiter="\t")
                writer.writeheader()
            writer.writerows(rows)
            rows = []
    if all_regions:
        tmp_fh.close()
        rows = pd.read_csv(tmp_path, sep="\t", dtype={"snp_rs": str, "clinvar_in_gnomad": str}).to_dict("records")
        tmp_path.unlink()
    # the same variant can come from two ENSG files (overlapping / readthrough genes)
    G = pd.DataFrame(rows).drop_duplicates(["acc", "snp_id"])
    G["clinvar_in_gnomad"] = G.clinvar_in_gnomad.fillna("")
    G["clinvar_patho_flag"] = G.clinvar_in_gnomad.map(homolvar_exclude)   # P/LP, VUS or conflicting
    G["af_pass"] = ((G.af_exome.fillna(0) > AF_THRESHOLD) & G.exome_pass) | \
                   ((G.af_genome.fillna(0) > AF_THRESHOLD) & G.genome_pass)
    # training set: same filters as HomolVar (AF, ClinVar P/LP/VUS/conflicting)
    G["train"] = G.af_pass & ~G.clinvar_patho_flag
    G.to_csv(out / ("gnomad_missense_all_regions.tsv" if all_regions else "gnomad_tm_missense.tsv"), sep="\t",
             index=False)
    print(f"ENSG read: {stats.pop('genes')}; missing raw JSON: {len(missing)}; missense (gnomAD canonical tx): "
          f"{stats.pop('missense'):,}; mapping status (variant x linked entry): {stats}")
    if len(G):
        print(f"{"all-region" if all_regions else "TM"} missense rows: {len(G):,}; unique (acc,pos,aa_mut): {len(G.drop_duplicates(['acc','snp_pos','aa_mut'])):,}; "
              f"proteins: {G.acc.nunique()}; same transcript as MANE: {G.same_as_mane.mean():.1%}; "
              f"excluded by ClinVar-in-gnomAD (P/LP/VUS/conflicting): {G.clinvar_patho_flag.sum():,}; "
              f"AF > {AF_THRESHOLD:g} (exome or genome): {G.af_pass.sum():,}; training rows: {G.train.sum():,}")
        af = G.gnomad_freq
        print("AF distribution: " + ", ".join(f"<{t:g}: {(af < t).sum():,}" for t in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2))
              + f"; AF==0/NA: {((af == 0) | af.isna()).sum():,}")
    if missing:
        (out / "missing_raw.txt").write_text("\n".join(missing) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
