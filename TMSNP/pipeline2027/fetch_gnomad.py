#!/usr/bin/env python3
"""Fetch gnomAD r4 (GRCh38) variants per gene for TMSNP proteins with >=1 pathogenic TM variant.

Reuses the raw JSON already downloaded by HomolVar2027 (same GraphQL query as its gnomad_API_v2.py, including the
per-dataset QC `filters`, so files are interchangeable): genes present there with QC filters are NOT re-queried;
files from the old query (no filters) are ignored. Missing genes are written to OUTDIR/gnomad_raw/<ENSG>.json.
Sequential (one request at a time, --min-interval seconds between requests), resumable, atomic writes.
Replaces gnomad/patho_ensembl.py + gnomad_download.py (scraping of gnomad-old, no longer available).

Usage: python fetch_gnomad.py RESULTS_DIR HOMOLVAR_GNOMAD_RAW [--min-interval 2] [--dry-run]
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://gnomad.broadinstitute.org/api"
# identical to HomolVar2027 gnomad_API_v2.py (version with QC filters, 2026-11-14)
Q = """
{ gene(%s, reference_genome: %s) {
    gene_id
    variants(dataset: %s) {
      chrom pos rsid ref alt transcript_id hgvsc hgvsp consequence gene_symbol
      variant_id: variantId
      genome { af homozygote_count hemizygote_count filters }
      exome  { af homozygote_count hemizygote_count filters }
    }
    clinvar_variants { clinical_significance clinvar_variation_id variant_id }
} }"""


def fetch(query, tries=6):
    for k in range(tries):
        try:
            r = requests.post(URL, json={"query": query}, timeout=180,
                              headers={"User-Agent": "TMSNP-update/2027 (academic)"})
            if r.status_code in (429, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            j = r.json()
            if j.get("errors"):
                if "not found" in str(j["errors"]).lower():
                    return {"data": {"gene": None}}
                raise RuntimeError(str(j["errors"])[:300])
            return j
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(min(600, 20 * 2 ** k) + random.random() * 5)


def has_filters(path):
    """True if the raw JSON was downloaded with the QC 'filters' field (or the gene has no variants)."""
    with open(path) as fh:
        head = fh.read(500_000)
    return '"filters"' in head or '"variants": []' in head or '"gene": null' in head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("homolvar_raw")
    ap.add_argument("--min-interval", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    res = Path(a.results)
    raw = res / "gnomad" / "gnomad_raw"
    raw.mkdir(parents=True, exist_ok=True)
    P = pd.read_csv(res / "uniprot/proteins.tsv", sep="\t", usecols=["acc", "gene", "ensg"], dtype=str)
    M = pd.read_csv(res / "merged/snps_uniprot_clinvar.tsv", sep="\t", usecols=["acc"])
    P = P[P.acc.isin(set(M.acc))]
    ensgs = sorted({e for s in P.ensg.dropna() for e in s.split(",") if e.startswith("ENSG")})
    have_hv = {f[:-5] for f in os.listdir(a.homolvar_raw)
               if f.endswith(".json") and has_filters(os.path.join(a.homolvar_raw, f))}
    # own files downloaded with the old query (no QC filters) are fetched again
    own_old = {e for e in ensgs if (raw / f"{e}.json").exists() and not has_filters(raw / f"{e}.json")}
    todo = [e for e in ensgs if e not in have_hv and (e in own_old or not (raw / f"{e}.json").exists())]
    print(f"proteins: {len(P)}; ENSG: {len(ensgs)}; in HomolVar (with QC filters): {len(set(ensgs) & have_hv)}; "
          f"to fetch: {len(todo)} (re-fetch old-query files: {len(own_old)})", flush=True)
    if a.dry_run:
        return
    failed = []
    for i, e in enumerate(todo, 1):
        t0 = time.time()
        try:
            j = fetch(Q % (f'gene_id: "{e}"', "GRCh38", "gnomad_r4"))
            tmp = raw / f"{e}.json.tmp"
            json.dump(j, open(tmp, "w"))
            os.replace(tmp, raw / f"{e}.json")
        except Exception as ex:
            failed.append((e, str(ex)[:200]))
            print("FAILED", e, ex, flush=True)
        if i % 25 == 0:
            print(f"{i}/{len(todo)}", flush=True)
        time.sleep(max(0.0, a.min_interval - (time.time() - t0)))
    json.dump({"ensg_total": len(ensgs), "from_homolvar": len(set(ensgs) & have_hv), "fetched": len(todo) - len(failed),
               "failed": failed, "dataset": "gnomad_r4", "date": time.strftime("%Y-%m-%d %H:%M")},
              open(res / "gnomad" / "fetch_report.json", "w"), indent=1)
    print(f"done; failed: {len(failed)}")


if __name__ == "__main__":
    main()
