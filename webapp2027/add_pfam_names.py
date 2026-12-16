"""Fill a `pfam_name` table (accession, short name, full name; e.g. PF00001, 7tm_1) in the web database.

Names are not produced by the pipeline, so they are fetched once from the InterPro API for the
families that appear in pos_pfam. Re-running only fetches the families that are still missing.

    .venv/bin/python webapp2027/add_pfam_names.py [DB]
"""
import sqlite3
import sys
import time
from pathlib import Path

import requests

API = "https://www.ebi.ac.uk/interpro/api/entry/pfam/{}"


def main(db: Path) -> None:
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS pfam_name (pfam TEXT PRIMARY KEY, short TEXT, name TEXT)")
    todo = [r[0] for r in con.execute(
        "SELECT DISTINCT pfam FROM pos_pfam WHERE pfam IS NOT NULL "
        "AND pfam NOT IN (SELECT pfam FROM pfam_name)")]
    print(f"{len(todo)} families to fetch")
    for i, pf in enumerate(todo, 1):
        try:
            r = requests.get(API.format(pf), timeout=30)
            r.raise_for_status()
            meta = r.json()["metadata"]
            short, name = meta["name"]["short"], meta["name"]["name"]
        except Exception as exc:                      # keep going; a missing name only hides the label
            print(f"  {pf}: {exc}")
            continue
        con.execute("INSERT OR REPLACE INTO pfam_name VALUES (?, ?, ?)", (pf, short, name))
        if i % 25 == 0:
            con.commit()
            print(f"  {i}/{len(todo)}")
        time.sleep(0.2)                               # be gentle with the API
    con.commit()
    print("stored:", con.execute("SELECT COUNT(*) FROM pfam_name").fetchone()[0])
    con.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data" / "tmsnp.sqlite")
