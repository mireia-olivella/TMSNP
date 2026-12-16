#!/usr/bin/env python3
"""Parse the UniProt flat file (human, reviewed, with TRANSMEM) into TMSNP tables.

Replaces main/uniprot_tables.py + main/iker_snp.py (the old parser assumed the pre-2019 FT layout:
fixed-column positions, /FTId=, one-line notes; it does not work with the current format).

Outputs (TSV, in OUTDIR):
  proteins.tsv        acc, entry_name, gene, gene_synonyms, length, mane_enst, mane_ensp, mane_nm, mane_np,
                      mane_isoform, ensg, refseq_nm, sequence
  tm_segments.tsv     acc, tm_start, tm_final, note   helical TRANSMEM only ('Helical', 'Discontinuously helical');
                      'Beta stranded' segments (beta-barrels, pore-forming proteins) excluded (user decision
                      2026-11-14); INTRAMEM ignored as in the original
  tm_segments_all.tsv all TRANSMEM segments
  receptor_pfam.tsv   acc, pfam
  uniprot_variants.tsv  every VARIANT feature, single-residue substitutions flagged (is_missense) and classified
  transcripts.tsv     acc, transcript (ENST / NM, version-less), isoform, source (ensembl / refseq / mane)
                      Isoform tags come from the '[ACC-n]' suffix of DR Ensembl / RefSeq / MANE-Select lines; untagged
                      lines (entries without alternative isoforms) refer to the displayed (canonical) sequence.
                      Used to map ClinVar (NM) and gnomAD (ENST) protein positions to the canonical sequence.
  proteins.tsv also has `displayed_isoform` (IsoId with 'Sequence=Displayed'; = acc when there are no isoforms).

Pathogenicity of UniProt variants (column `uniprot_class`, `pathogenic`):
  original rule: pathogenic if the note contains the acronym of a disease in a CC DISEASE block ("in HTX12").
  Since ~2021 UniProt also writes "uncertain significance", "likely pathogenic", "benign"/"likely benign" in the
  note. New rule (explicit, see classify()):
    - benign / likely benign                          -> 'benign'      pathogenic=0
    - uncertain significance                          -> 'vus'         pathogenic=NA (excluded)
    - likely pathogenic, or disease acronym matched   -> 'pathogenic'  pathogenic=1
    - somatic only (no disease acronym)               -> 'somatic'     pathogenic=NA (excluded)
    - risk factor (no disease acronym)                -> 'risk_factor' pathogenic=NA (excluded)
    - functional effect reported, no disease (loss/decrease/increase/...) -> 'functional_effect' pathogenic=NA
      (user decision 2026-11-14: ambiguous label, excluded)
    - other text with "in/found in <disease>" but no CC DISEASE acronym -> 'disease_other' pathogenic=NA
    - nothing of the above (polymorphism, dbSNP only) -> 'polymorphism' pathogenic=0
  `pathogenic_original_rule` keeps the old acronym-only rule for comparison.

Usage: python parse_uniprot.py uniprot_human_transmem.txt.gz OUTDIR
"""
import gzip
import re
import sys
from pathlib import Path

import pandas as pd

AA = set("ACDEFGHIKLMNPQRSTVWY")
# functional effect reported without disease (e.g. 'decreased function in taurocholate transport'); mixed notes
# ('no effect on X; decreased Y') also count. Purely neutral notes ('does not affect ...') do not match.
EFFECT = re.compile(r"\b(loss|decreas\w*|reduc\w*|abolish\w*|impair\w*|increas\w*|gain|enhanc\w*|alter\w*|"
                    r"defect\w*|disrupt\w*|lower|higher)\b", re.I)
XREF_PREFIX = {"DR   Ensembl;": "ensembl", "DR   RefSeq;": "refseq", "DR   MANE-Select;": "mane"}


def entries(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    buf = []
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("//"):
                yield buf
                buf = []
            else:
                buf.append(line.rstrip("\n"))


def parse_features(lines):
    """Return list of (key, location, {qualifier: value}) from FT lines (multi-line qualifiers joined)."""
    feats = []
    cur = None
    qual = None
    for ln in lines:
        if not ln.startswith("FT   "):
            continue
        key = ln[5:21].strip()
        body = ln[21:]
        if key:
            cur = (key, body.strip(), {})
            feats.append(cur)
            qual = None
        elif body.startswith("/"):
            m = re.match(r'/(\w+)=?"?(.*?)"?$', body)
            qual = m.group(1)
            cur[2][qual] = m.group(2)
        elif qual is not None:
            # continuation line (notes wrap at word boundaries); long multi-residue sequences may get a
            # spurious space, irrelevant here because only single-residue substitutions are used
            cur[2][qual] = (cur[2][qual] + " " + body.strip()).rstrip('"')
    return feats


def parse_loc(loc):
    m = re.fullmatch(r"[<>?]?(\d+)(?:\.\.[<>?]?(\d+))?", loc)
    if not m:
        return None, None
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else a
    return a, b


def disease_acronyms(lines):
    """Acronyms of CC DISEASE blocks: 'CC   -!- DISEASE: Name (ACR) [MIM:...]'."""
    acr = set()
    text, inblock = [], False
    for ln in lines:
        if ln.startswith("CC   -!- "):
            if inblock:
                text.append("\n")
            inblock = ln.startswith("CC   -!- DISEASE:")
        if inblock and ln.startswith("CC   "):
            text.append(ln[9:] + " ")
    for block in "".join(text).split("\n"):
        m = re.match(r"\s*DISEASE:\s*[^\[]*?\(([^()]+)\)\s*\[MIM", block)
        if m:
            acr.add(m.group(1).strip())
    return acr


def classify(note, acronyms):
    par = re.search(r"\((.*)\)\s*$", note)
    p = par.group(1) if par else ""
    low = p.lower()
    hit = any(re.search(r"\bin " + re.escape(a) + r"\b", p) or re.search(r"\b" + re.escape(a) + r"\b", p)
              for a in acronyms) if p else False
    original = int(hit)
    if "likely benign" in low or re.search(r"\bbenign\b(?! familial)", low):
        return "benign", 0, original
    if "uncertain significance" in low:
        return "vus", pd.NA, original
    if "likely pathogenic" in low or hit:
        return "pathogenic", 1, original
    if "somatic" in low:
        return "somatic", pd.NA, original
    if "risk factor" in low:
        return "risk_factor", pd.NA, original
    rest = re.sub(r";?\s*(in )?dbSNP:rs\d+", "", p).strip(" ;")
    if EFFECT.search(rest):
        return "functional_effect", pd.NA, original
    if re.search(r"\b(in|found in)\b", re.sub(r"\bin dbSNP:rs\d+", "", p).replace("in allele", "")):
        txt = re.sub(r"dbSNP:rs\d+", "", p).strip(" ;")
        if re.match(r"^(in|found in)\b", txt):
            return "disease_other", pd.NA, original
    return "polymorphism", 0, original


def main(src, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    prots, tms, pfams, variants, txs = [], [], [], [], []
    for lines in entries(src):
        idl = lines[0]
        entry_name = idl.split()[1]
        acs = " ".join(l[5:] for l in lines if l.startswith("AC   ")).replace(";", " ").split()
        acc = acs[0]
        gn = " ".join(l[5:] for l in lines if l.startswith("GN   "))
        gene = re.search(r"Name=([^;{]+)", gn)
        gene = gene.group(1).strip() if gene else ""
        syn = re.findall(r"Synonyms=([^;]+)", gn)
        syn = ",".join(s.strip() for x in syn for s in re.sub(r"\{[^}]*\}", "", x).split(","))
        seq = "".join(l.strip().replace(" ", "") for l in lines[[i for i, l in enumerate(lines) if l.startswith("SQ   ")][0] + 1:])
        mane = [l for l in lines if l.startswith("DR   MANE-Select;")]
        mf = re.match(r"DR   MANE-Select; (\S+); (\S+); (\S+); (\S+)\.(?: \[(\S+)\])?", mane[0]) if mane else None
        ensg = sorted({m for l in lines if l.startswith("DR   Ensembl;") for m in re.findall(r"ENSG\d+", l)})
        refseq_nm = sorted({m for l in lines if l.startswith("DR   RefSeq;") for m in re.findall(r"NM_\d+\.\d+", l)})
        disp = re.search(r"IsoId=([^;,]+)[^;]*; Sequence=Displayed",
                         " ".join(l[5:].strip() for l in lines if l.startswith("CC   ")))
        disp = disp.group(1).strip() if disp else acc
        for l in lines:
            src = next((v for k, v in XREF_PREFIX.items() if l.startswith(k)), None)
            if src:
                tag = re.search(r"\[([A-Z0-9]+-\d+)\]\s*$", l)
                iso = tag.group(1) if tag else disp
                pat = r"ENST\d+" if src == "ensembl" else r"NM_\d+" if src == "refseq" else r"ENST\d+|NM_\d+"
                for t in re.findall(pat, l):
                    txs.append((acc, t, iso, src))
            if l.startswith("DR   Pfam;"):
                pfams.append((acc, l.split(";")[1].strip()))
        acr = disease_acronyms(lines)
        for key, loc, q in parse_features(lines):
            a, b = parse_loc(loc)
            if key == "TRANSMEM" and a is not None:
                tms.append((acc, a, b, q.get("note", "")))
            elif key == "VARIANT" and a is not None:
                note = q.get("note", "")
                m = re.match(r"^([A-Z]+) -> ([A-Z]+)", note)
                aa_ref, aa_mut = (m.group(1), m.group(2)) if m else ("MISS" if note.startswith("Missing") else "", "")
                is_mis = bool(m) and a == b and len(aa_ref) == 1 and len(aa_mut) == 1 and aa_ref in AA and aa_mut in AA
                rs = re.search(r"dbSNP:(rs\d+)", note)
                cls, path, orig = classify(note, acr)
                variants.append(dict(acc=acc, id=entry_name, gene=gene, snp_id=q.get("id", ""),
                                     snp_rs=rs.group(1) if rs else "", aa_ref=aa_ref, aa_mut=aa_mut,
                                     snp_pos=a, snp_end=b, is_missense=is_mis,
                                     ref_matches_seq=(seq[a - 1:b] == aa_ref) if m else pd.NA,
                                     uniprot_class=cls, pathogenic=path, pathogenic_original_rule=orig,
                                     note=note))
        prots.append(dict(acc=acc, entry_name=entry_name, gene=gene, gene_synonyms=syn, length=len(seq),
                          displayed_isoform=disp,
                          mane_enst=mf.group(1) if mf else "", mane_ensp=mf.group(2) if mf else "",
                          mane_nm=mf.group(3) if mf else "", mane_np=mf.group(4) if mf else "",
                          mane_isoform=(mf.group(5) or "") if mf else "",
                          ensg=",".join(ensg), refseq_nm=",".join(refseq_nm), sequence=seq))
    P = pd.DataFrame(prots)
    T_all = pd.DataFrame(tms, columns=["acc", "tm_start", "tm_final", "note"])
    T = T_all[~T_all.note.str.startswith("Beta stranded")]
    F = pd.DataFrame(pfams, columns=["acc", "pfam"])
    V = pd.DataFrame(variants)
    X = pd.DataFrame(txs, columns=["acc", "transcript", "isoform", "source"]).drop_duplicates()
    # in TM?
    V = V.merge(T[["acc", "tm_start", "tm_final"]], on="acc", how="left")
    V["in_tm"] = (V.snp_pos >= V.tm_start) & (V.snp_pos <= V.tm_final)
    V = (V.sort_values("in_tm", ascending=False)
          .drop_duplicates(subset=[c for c in V.columns if c not in ("tm_start", "tm_final", "in_tm")])
          .drop(columns=["tm_start", "tm_final"]).sort_values(["acc", "snp_pos", "snp_id"]))
    P.to_csv(outdir / "proteins.tsv", sep="\t", index=False)
    T.to_csv(outdir / "tm_segments.tsv", sep="\t", index=False)
    T_all.to_csv(outdir / "tm_segments_all.tsv", sep="\t", index=False)
    F.to_csv(outdir / "receptor_pfam.tsv", sep="\t", index=False)
    V.to_csv(outdir / "uniprot_variants.tsv", sep="\t", index=False)
    X.to_csv(outdir / "transcripts.tsv", sep="\t", index=False)
    print(f"transcript->isoform links: {len(X):,}; transcripts mapped to >1 isoform/entry: "
          f"{X.groupby('transcript')[['acc', 'isoform']].nunique().max(axis=1).gt(1).sum():,}")

    print(f"proteins: {len(P):,} (MANE-Select: {(P.mane_enst != '').sum():,}); TM segments: {len(T):,} helical "
          f"({len(T_all) - len(T)} beta-stranded excluded; proteins left without TM: {P.acc.nunique() - T.acc.nunique()}); "
          f"Pfam links: {len(F):,} ({F.acc.nunique():,} proteins)")
    print(f"VARIANT features: {len(V):,}; single-residue missense: {V.is_missense.sum():,}; "
          f"ref aa != sequence: {(V.ref_matches_seq == False).sum():,}")
    mis = V[V.is_missense]
    print("missense by class (all / in TM):")
    print(pd.concat([mis.uniprot_class.value_counts(), mis[mis.in_tm].uniprot_class.value_counts()],
                    axis=1, keys=["all", "in_tm"]).fillna(0).astype(int).to_string())
    tm = mis[mis.in_tm]
    print(f"TM missense, original rule: pathogenic={int(tm.pathogenic_original_rule.sum()):,}, "
          f"other={int((tm.pathogenic_original_rule == 0).sum()):,}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
