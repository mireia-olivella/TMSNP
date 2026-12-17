#!/usr/bin/env python3
"""Build a TMSNP data release from the files written by build_db.py.

A release bundles the download tables of one data build into a single archive, so that users can cite and
re-download the exact dataset a result was obtained with. Releases are listed on the Downloads page.

Usage: python make_release.py RELEASE [--notes "text"] [--data DIR]
  RELEASE   release tag, e.g. 2026.11 (convention: year.month of the source data build)
  --data    the web application's data directory (default: data/ next to this script, or $TMSNP_DB's directory)

Writes data/releases/tmsnp_<RELEASE>.tar.gz (the download tables, the model card and a README) and updates
data/releases/releases.json, which the Downloads page reads. Run it after every build_db.py.
"""
import argparse
import json
import os
import sqlite3
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

README = """TMSNP data release {release}
==============================

Published:        {date}
Data build:       {build}
Sources:          {uniprot}; {clinvar}; {gnomad}; {pfam}
Variants:         {n_variants} ({n_pathogenic} pathogenic, {n_nonpathogenic} non-pathogenic)
Proteins:         {n_proteins_db} with labelled TM variants, {n_tm_proteins} reviewed human TM proteins

Files
-----
{files}

Positions refer to the UniProt canonical isoform. Labels: 0 non-pathogenic, 1 pathogenic, 2 likely pathogenic.
AlphaMissense scores are not redistributed here (CC BY-NC-SA 4.0); get them from Zenodo record 8208688.

Server: https://rarevariants.org/TMSNP/
Citation: TMSNP: a web server to predict pathogenesis of missense mutations in the transmembrane region of
membrane proteins. NAR Genom Bioinform 2021;3(1):lqab008. PMID 33655207.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("release")
    ap.add_argument("--notes", default="")
    ap.add_argument("--data", default=None)
    a = ap.parse_args()

    data = Path(a.data) if a.data else Path(os.environ.get("TMSNP_DB", HERE / "data" / "tmsnp.sqlite")).parent
    downloads, releases = data / "downloads", data / "releases"
    files = sorted(downloads.glob("*.tsv.gz"))
    if not files:
        raise SystemExit(f"no download tables in {downloads} (run build_db.py first)")
    releases.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(data / "tmsnp.sqlite")
    meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    con.close()
    meta.setdefault("pfam", "")
    date = time.strftime("%Y-%m-%d")
    listing = "\n".join(f"  {f.name}  ({f.stat().st_size / 1e6:.1f} MB)" for f in files)
    readme = README.format(release=a.release, date=date, files=listing,
                           **{k: meta.get(k, "?") for k in
                              ("build", "uniprot", "clinvar", "gnomad", "pfam", "n_variants", "n_pathogenic",
                               "n_nonpathogenic", "n_proteins_db", "n_tm_proteins")})

    archive = releases / f"tmsnp_{a.release}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for f in files:
            tar.add(f, arcname=f"tmsnp_{a.release}/{f.name}")
        card = data / "model_card.json"
        if card.exists():
            tar.add(card, arcname=f"tmsnp_{a.release}/model_card.json")
        info = tarfile.TarInfo(f"tmsnp_{a.release}/README.txt")
        info.size, info.mtime = len(readme.encode()), int(time.time())
        tar.addfile(info, __import__("io").BytesIO(readme.encode()))

    index = releases / "releases.json"
    rel = json.loads(index.read_text()) if index.exists() else []
    rel = [r for r in rel if r.get("release") != a.release]
    rel.append({"release": a.release, "date": date, "build": meta.get("build"), "archive": archive.name,
                "n_variants": meta.get("n_variants"), "n_pathogenic": meta.get("n_pathogenic"),
                "n_proteins_db": meta.get("n_proteins_db"), "notes": a.notes,
                "files": [f.name for f in files]})
    index.write_text(json.dumps(sorted(rel, key=lambda r: r["release"]), indent=1))
    print(f"wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB) and {index}")


if __name__ == "__main__":
    main()
