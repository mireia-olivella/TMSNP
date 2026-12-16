#!/usr/bin/env python3
"""Download Ensembl Compara orthologues (aligned protein sequences) of the TMSNP proteins.

For each UniProt accession with an Ensembl gene (proteins.tsv `ensg`): Ensembl REST
/homology/id/human/<ENSG>?type=orthologues;sequence=protein;aligned=1 (pairwise alignments of the human canonical
translation with each orthologue). Kept per orthologue: species, taxon_id, homology type, taxonomy_level (clade of
the last common ancestor), perc_id, human aligned sequence and orthologue aligned sequence. Saved as
RESULTS/orthologs/<acc>.json.gz; status per accession in RESULTS/orthologs/meta.jsonl. Resumable; sequential,
respecting Ensembl's rate limit (Retry-After on HTTP 429).

Usage: python fetch_orthologs.py RESULTS_DIR [--all] [--shard=k/n]   (default: proteins of
       merged/snps_all_sources.tsv; --shard: run n workers in parallel, k = 0..n-1)
"""
import gzip
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

URL = ("https://rest.ensembl.org/homology/id/human/{}?type=orthologues;sequence=protein;aligned=1;cigar_line=0;"
       "content-type=application/json")
UA = {"User-Agent": "TMSNP-update/2027 (academic; python-requests)", "Content-Type": "application/json"}


def get(url, tries=6):
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=120)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 5)) + 1)
                continue
            if r.status_code in (400, 404):
                return None
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
    return None


def main(res, all_tm=False, shard=None):
    res = Path(res)
    out = res / "orthologs"
    out.mkdir(exist_ok=True)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "ensg"])
    if all_tm:
        accs = set(pd.read_csv(res / "uniprot/tm_segments.tsv", sep="\t").acc)
    else:
        accs = set(pd.read_csv(res / "merged/snps_all_sources.tsv", sep="\t", usecols=["acc"]).acc)
    P = P[P.acc.isin(accs)].sort_values("acc")
    meta = out / "meta.jsonl"
    done = {json.loads(x)["acc"] for x in open(meta)} if meta.exists() else set()
    todo = P[~P.acc.isin(done)]
    if shard:   # "k/n": process every n-th protein starting at k (parallel workers share meta.jsonl, append-only)
        k, n = map(int, shard.split("/"))
        todo = todo.iloc[k::n]
    print(f"{len(P)} proteins, {len(todo)} to fetch", flush=True)
    for i, (acc, ensg) in enumerate(zip(todo.acc, todo.ensg), 1):
        rec = {"acc": acc, "ensg": ensg}
        if not isinstance(ensg, str):
            rec["status"] = "no_ensg"
        else:
            ensg = ensg.split(";")[0].split(",")[0].strip().split(".")[0]
            d = get(URL.format(ensg))
            hom = (d or {}).get("data", [{}])
            hom = hom[0].get("homologies", []) if hom else []
            keep = [{"species": h["target"]["species"], "taxon_id": h["target"]["taxon_id"], "type": h["type"],
                     "level": h.get("taxonomy_level"), "perc_id": h["target"].get("perc_id"),
                     "src_protein": h["source"]["protein_id"], "src": h["source"]["align_seq"],
                     "tgt": h["target"]["align_seq"]} for h in hom]
            with gzip.open(out / f"{acc}.json.gz", "wt") as fh:
                json.dump(keep, fh)
            rec.update(status="ok" if keep else "empty", n=len(keep), species=len({k["species"] for k in keep}))
        with open(meta, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if i % 50 == 0:
            print(f"{i}/{len(todo)}", flush=True)
        time.sleep(0.1)
    M = pd.read_json(meta, lines=True)
    print(M.status.value_counts().to_dict(), "median species:", M.get("species", pd.Series()).median())


if __name__ == "__main__":
    sh = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--shard=")), None)
    main(sys.argv[1], "--all" in sys.argv, sh)
