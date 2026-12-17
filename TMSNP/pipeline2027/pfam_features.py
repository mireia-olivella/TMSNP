#!/usr/bin/env python3
"""Pfam full-alignment conservation features per variant (replaces main/pfam_download.py, download_pfam_aln.py,
from_full_aln.py and the Pfam/PHAT part of main/evaluate_snps.py).

Phase A  (`fetch`): for every Pfam family of the model proteins (UniProt DR Pfam), stream the FULL alignment from the
         InterPro API (/entry/pfam/<PF>/?annotation=alignment:full, gzipped Stockholm) once, without storing it:
           - per-column residue counts over ALL sequences (20 aa, gap, other) -> cache/<PF>.npz
           - the aligned rows of the model proteins (identified by '#=GS <name> AC <acc>.<version>') -> cache/<PF>.json
         As the original (from_full_aln.py: upper-case, '.' -> '-'), insert columns are kept as columns.
         Resumable: families already in the cache are skipped. One family at a time (memory: one batch of lines).
Phase B  (`features`): per variant x Pfam row covering the variant position (as evaluate_snps.py, one output row per
         variant and family; variants outside every Pfam domain get no row):
           subs_mat  PHAT matrix score aa_ref -> aa_mut (Ng, Henikoff & Henikoff 2000, Bioinformatics 16:760; copied from evaluate_snps.py)
           freq_ref  relative frequency of aa_ref in the alignment column (gaps and non-standard residues excluded;
                     the original excluded '-' and 'X' only)
           freq_mut  relative frequency of aa_mut in the column
           entropy   H_bg - H_col, natural log; H_col over the column's residue frequencies, H_bg = Shannon entropy of
                     the residue composition of all helical TM segments of the UniProt set (entro_ini in the original)
         Check added: the ungapped Pfam row must equal the UniProt canonical sequence over start-end (Pfam 39 may use an
         older sequence version); if not, the domain is located in the canonical sequence by exact match, otherwise the
         row is skipped (reported). The original only used the first matching copy of a repeated domain
         (cal_freq_entro returns inside its loop); here every copy covering the position gives a row (flag `copy`).

Usage: python pfam_features.py fetch RESULTS_DIR [PF00001,PF00002]   (optional family subset, for tests)
       python pfam_features.py features RESULTS_DIR
"""
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://www.ebi.ac.uk/interpro/api/entry/pfam/{}/?annotation=alignment:full"
UA = {"User-Agent": "TMSNP-update/2027 (academic; python-requests)"}
AA = "ARNDCQEGHILKMFPSTWYV"          # PHAT matrix order (evaluate_snps.py dict_matrix)
GAP, OTHER = 20, 21
LUT = np.full(256, OTHER, dtype=np.uint8)
for i, c in enumerate(AA):
    LUT[ord(c)] = LUT[ord(c.lower())] = i
LUT[ord("-")] = LUT[ord(".")] = GAP
BATCH = 256

PHAT = np.array([
    [5, -6, -2, -5, 1, -3, -5, 1, -3, 0, -1, -7, -1, -1, -3, 2, 0, -4, -3, 1],
    [-6, 9, -3, -7, -8, -2, -6, -5, -4, -6, -6, -1, -6, -7, -7, -6, -6, -7, -6, -7],
    [-2, -3, 11, 2, -2, 2, 0, -1, 4, -3, -3, -2, -2, -1, -4, 1, -1, -5, 2, -3],
    [-5, -7, 2, 12, -7, 0, 6, -2, -1, -5, -5, -5, -5, -5, -5, -4, -5, -7, -4, -5],
    [1, -8, -2, -7, 7, -5, -7, -2, -7, -3, -2, -10, -2, 0, -8, 1, -1, -4, -1, -2],
    [-3, -2, 2, 0, -5, 9, 1, -2, 2, -3, -3, -1, -1, -2, -3, -1, -3, 1, 0, -3],
    [-5, -6, 0, 6, -7, 1, 12, -3, -1, -5, -5, -4, -5, -5, -5, -3, -5, -7, -2, -5],
    [1, -5, -1, -2, -2, -2, -3, 9, -4, -2, -2, -5, -1, -2, -3, 1, -1, -5, -3, -2],
    [-3, -4, 4, -1, -7, 2, -1, -4, 11, -5, -4, -5, -4, -2, -6, -2, -4, -3, 3, -5],
    [0, -6, -3, -5, -3, -3, -5, -2, -5, 5, 2, -7, 3, 0, -4, -2, -1, -4, -3, 3],
    [-1, -6, -3, -5, -2, -3, -5, -2, -4, 2, 4, -7, 2, 1, -5, -2, -1, -3, -2, 1],
    [-7, -1, -2, -5, -10, -1, -4, -5, -5, -7, -7, 5, -6, -7, -4, -5, -6, -8, -4, -8],
    [-1, -6, -2, -5, -2, -1, -5, -1, -4, 3, 2, -6, 6, 0, -5, -2, 0, -4, -2, 1],
    [-1, -7, -1, -5, 0, -2, -5, -2, -2, 0, 1, -7, 0, 6, -5, -2, -2, 0, 4, -1],
    [-3, -7, -4, -5, -8, -3, -5, -3, -6, -4, -5, -4, -5, -5, 13, -3, -4, -6, -5, -4],
    [2, -6, 1, -4, 1, -1, -3, 1, -2, -2, -2, -5, -2, -2, -3, 6, 1, -5, -2, -2],
    [0, -6, -1, -5, -1, -3, -5, -1, -4, -1, -1, -6, 0, -2, -4, 1, 3, -7, -3, 0],
    [-4, -7, -5, -7, -4, 1, -7, -5, -3, -4, -3, -8, -4, 0, -6, -5, -7, 11, 1, -4],
    [-3, -6, 2, -4, -1, 0, -2, -3, 3, -3, -2, -4, -2, 4, -5, -2, -3, 1, 11, -3],
    [1, -7, -3, -5, -2, -3, -5, -2, -5, 3, 1, -8, 1, -1, -4, -2, 0, -4, -3, 4],
])


def model_tables(res):
    M = pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t")
    F = pd.read_csv(res / "uniprot/receptor_pfam.tsv", sep="\t")
    F = F[F.acc.isin(set(M.acc))].drop_duplicates()
    return M, F


def add_counts(counts, batch):
    """batch: list of equal-length byte strings -> accumulate per-column residue-class counts."""
    arr = np.frombuffer(b"".join(batch), dtype=np.uint8).reshape(len(batch), -1)
    codes = LUT[arr].astype(np.int64)
    ncol = arr.shape[1]
    idx = codes + 22 * np.arange(ncol)[None, :]
    counts += np.bincount(idx.ravel(), minlength=22 * ncol).reshape(ncol, 22).astype(np.int64)


def fetch_family(pf, wanted, cache, tries=5):
    for k in range(tries):
        try:
            r = requests.get(API.format(pf), headers=UA, stream=True, timeout=900)
            if r.status_code in (204, 404):
                return {"family": pf, "status": f"HTTP {r.status_code}"}
            r.raise_for_status()
            names, rows, counts, batch, nseq, version = {}, [], None, [], 0, ""
            with gzip.GzipFile(fileobj=r.raw) as gz:
                for raw in gz:
                    if raw.startswith(b"#=GS "):
                        p = raw.split()
                        if len(p) >= 4 and p[2] == b"AC":
                            acc = p[3].decode().split(".")[0]
                            if acc in wanted:
                                names[p[1].decode()] = p[3].decode()
                        continue
                    if raw.startswith(b"#=GF AC"):
                        version = raw.split()[2].decode()
                        continue
                    if raw.startswith(b"#") or raw.startswith(b"//") or not raw.strip():
                        continue
                    name, seq = raw.split(None, 1)
                    seq = seq.strip().upper()
                    if counts is None:
                        counts = np.zeros((len(seq), 22), dtype=np.int64)
                    if len(seq) != counts.shape[0]:
                        raise RuntimeError(f"{pf}: ragged alignment")
                    nseq += 1
                    batch.append(seq)
                    if len(batch) == BATCH:
                        add_counts(counts, batch)
                        batch = []
                    n = name.decode()
                    if n in names:
                        se = n.split("/")[1].split("-")
                        rows.append({"name": n, "acc_version": names[n], "start": int(se[0]), "end": int(se[1]),
                                     "aligned": seq.decode()})
            if batch:
                add_counts(counts, batch)
            np.savez_compressed(cache / f"{pf}.npz", counts=counts.astype(np.int32))
            info = {"family": pf, "pfam_version": version, "nseq": nseq, "ncol": int(counts.shape[0]),
                    "rows": rows, "status": "ok", "date": time.strftime("%Y-%m-%d %H:%M")}
            tmp = cache / f"{pf}.json.tmp"
            json.dump(info, open(tmp, "w"))
            tmp.replace(cache / f"{pf}.json")
            return info
        except Exception as e:
            if k == tries - 1:
                return {"family": pf, "status": f"failed: {str(e)[:200]}"}
            time.sleep(30 * 2 ** k)


def fetch(res, only=None):
    cache = res / "pfam" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    M, F = model_tables(res)
    wanted = set(F.acc)
    fams = sorted(F.pfam.unique()) if not only else only
    todo = [f for f in fams if not (cache / f"{f}.json").exists()]
    print(f"families: {len(fams)}; cached: {len(fams) - len(todo)}; to fetch: {len(todo)}", flush=True)
    log = res / "pfam" / "fetch_log.jsonl"
    for i, pf in enumerate(todo, 1):
        t0 = time.time()
        info = fetch_family(pf, wanted, cache)
        with open(log, "a") as fh:
            fh.write(json.dumps({k: v for k, v in info.items() if k != "rows"}) + "\n")
        print(f"{i}/{len(todo)} {pf} {info['status']} nseq={info.get('nseq')} ncol={info.get('ncol')} "
              f"rows={len(info.get('rows', []))} {time.time() - t0:.0f}s", flush=True)
        time.sleep(1)


def column_of(aligned, start, pos):
    """0-based alignment column of residue `pos` in a row starting at residue `start` (None if outside)."""
    k = start - 1
    for col, ch in enumerate(aligned):
        if ch not in "-.":
            k += 1
            if k == pos:
                return col
    return None


def features(res):
    cache = res / "pfam" / "cache"
    M, F = model_tables(res)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "sequence"])
    seq = dict(zip(P.acc, P.sequence))
    T = pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t")
    # background entropy over all helical TM segments (entro_ini)
    bg = np.zeros(20)
    for a, s, e in zip(T.acc, T.tm_start, T.tm_final):
        for ch in seq[a][s - 1:e]:
            if ch in AA:
                bg[AA.index(ch)] += 1
    pb = bg / bg.sum()
    h_bg = float(-(pb[pb > 0] * np.log(pb[pb > 0])).sum())
    # Pfam rows per protein, with sequence check
    rows, row_stats = {}, {"ok": 0, "shifted": 0, "mismatch": 0}
    for pf in sorted(F.pfam.unique()):
        f = cache / f"{pf}.json"
        if not f.exists():
            continue
        info = json.load(open(f))
        for r in info.get("rows", []):
            acc = r["acc_version"].split(".")[0]
            s = seq.get(acc)
            if s is None:
                continue
            ung = "".join(c for c in r["aligned"] if c not in "-.")
            shift = 0
            if s[r["start"] - 1:r["end"]] != ung:
                j = s.find(ung)
                if j < 0 or s.find(ung, j + 1) >= 0:
                    row_stats["mismatch"] += 1
                    continue
                shift = j + 1 - r["start"]
                row_stats["shifted"] += 1
            else:
                row_stats["ok"] += 1
            rows.setdefault(acc, []).append((pf, r["start"] + shift, r["end"] + shift, r["aligned"]))
    counts = {}
    out = []
    for v in M.itertuples(index=False):
        hits = [x for x in rows.get(v.acc, []) if x[1] <= v.snp_pos <= x[2]]
        seen = {}
        for pf, s, e, aligned in sorted(hits, key=lambda x: (x[0], x[1])):
            copy = seen[pf] = seen.get(pf, -1) + 1
            col = column_of(aligned, s, v.snp_pos)
            if col is None:
                continue
            if pf not in counts:
                counts[pf] = np.load(cache / f"{pf}.npz")["counts"]
            c = counts[pf][col, :20].astype(float)
            n = c.sum()
            if n == 0:
                continue
            p = c / n
            h_col = float(-(p[p > 0] * np.log(p[p > 0])).sum())
            i, j = AA.index(v.aa_ref), AA.index(v.aa_mut)
            out.append(dict(v._asdict(), pfam=pf, copy=copy, aln_col=col, n_col_residues=int(n),
                            subs_mat=int(PHAT[i, j]), freq_ref=p[i], freq_mut=p[j], entropy=h_bg - h_col))
    E = pd.DataFrame(out)
    E.to_csv(res / "pfam" / "snp_eval.tsv", sep="\t", index=False)
    covered = E.drop_duplicates(["acc", "snp_pos", "aa_mut"]) if len(E) else E
    print(f"H_bg (helical TM composition) = {h_bg:.4f} nats; Pfam rows: {row_stats}")
    print(f"variants: {len(M):,}; with >=1 Pfam row: {len(covered):,} ({len(covered) / len(M):.1%}); "
          f"snp_eval rows (variant x family): {len(E):,}")
    if len(covered):
        print("covered by class:", covered.pathogenic_bin.value_counts().to_dict(),
              "| all by class:", M.pathogenic_bin.value_counts().to_dict())


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(Path(sys.argv[2]), sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    else:
        features(Path(sys.argv[2]))
