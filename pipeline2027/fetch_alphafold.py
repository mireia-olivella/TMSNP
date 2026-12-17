#!/usr/bin/env python3
"""Download AlphaFold DB models (latest version) of the TMSNP proteins.

For each UniProt accession: AlphaFold API /api/prediction/<acc>; the entry whose modelEntityId is AF-<acc>-F1 and
that covers the whole sequence is kept; its PDB file is saved gzipped as RESULTS/alphafold/<acc>.pdb.gz.
A record per accession is appended to RESULTS/alphafold/meta.jsonl: version, global pLDDT and whether the model
sequence equals the UniProt 2026_04 canonical sequence (structure features are only used when it does).
Proteins longer than 2,700 residues have no full-length model in AlphaFold DB (status 'no_model').
Resumable (accessions already in meta.jsonl are skipped); sequential, 0.2 s between requests.

Usage: python fetch_alphafold.py RESULTS_DIR [--all]   (default: proteins of merged/snps_all_sources.tsv;
                                                        --all: every protein with a helical TM segment)
"""
import gzip
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://alphafold.ebi.ac.uk/api/prediction/{}"
UA = {"User-Agent": "TMSNP-update/2027 (academic; python-requests)"}


def get(url, tries=5):
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def main(res, all_tm=False):
    res = Path(res)
    out = res / "alphafold"
    out.mkdir(exist_ok=True)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "sequence"])
    if all_tm:
        accs = sorted(set(pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t").acc))
    else:
        accs = sorted(set(pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t", usecols=["acc"]).acc))
    seq = dict(zip(P.acc, P.sequence))
    meta = out / "meta.jsonl"
    done = {json.loads(x)["acc"] for x in open(meta)} if meta.exists() else set()
    todo = [a for a in accs if a not in done]
    print(f"{len(accs)} proteins, {len(todo)} to fetch", flush=True)
    for i, acc in enumerate(todo, 1):
        rec = {"acc": acc}
        r = get(API.format(acc))
        entries = [e for e in (r.json() if r is not None else []) if e.get("modelEntityId") == f"AF-{acc}-F1"]
        if not entries:
            rec["status"] = "no_model"
        else:
            e = entries[0]
            rec.update(version=e.get("latestVersion"), plddt=e.get("globalMetricValue"),
                       seq_match=e.get("sequence") == seq.get(acc))
            pdb = get(e["pdbUrl"])
            if pdb is None:
                rec["status"] = "no_file"
            else:
                with gzip.open(out / f"{acc}.pdb.gz", "wb") as fh:
                    fh.write(pdb.content)
                rec["status"] = "ok"
        with open(meta, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if i % 50 == 0:
            print(f"{i}/{len(todo)}", flush=True)
        time.sleep(0.2)
    M = pd.read_json(meta, lines=True)
    print(M.status.value_counts().to_dict(), "seq_match:", M.get("seq_match", pd.Series()).value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], "--all" in sys.argv)
