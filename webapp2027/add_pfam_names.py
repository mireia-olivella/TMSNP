#!/usr/bin/env python3
"""Add the names of the Pfam families to the TMSNP database.

Creates the table pfam_name (pfam, short, name) and fills it from the InterPro API for the families of pos_pfam that
are not stored yet, so it can be rerun after a failure or a database rebuild. Existing tables are not modified.

Usage: python add_pfam_names.py data/tmsnp.sqlite
"""
import sqlite3
import sys
import time

import requests

API = "https://www.ebi.ac.uk/interpro/api/entry/pfam/{}/"


def fetch(acc, tries=4):
    for i in range(tries):
        try:
            r = requests.get(API.format(acc), headers={"Accept": "application/json"}, timeout=30)
            if r.status_code == 200:
                n = r.json()["metadata"]["name"]
                return n.get("short"), n.get("name")
            if r.status_code in (204, 404, 410):
                return None
        except (requests.RequestException, ValueError, KeyError):
            pass
        time.sleep(2 * (i + 1))
    return None


def main(db):
    con = sqlite3.connect(db, timeout=30)
    with con:
        con.execute("CREATE TABLE IF NOT EXISTS pfam_name (pfam TEXT PRIMARY KEY, short TEXT, name TEXT)")
    todo = [r[0] for r in con.execute("SELECT DISTINCT pfam FROM pos_pfam WHERE pfam NOT IN "
                                      "(SELECT pfam FROM pfam_name) ORDER BY pfam")]
    rows, failed = [], []
    for acc in todo:
        res = fetch(acc)
        if res and (res[0] or res[1]):
            rows.append((acc, *res))
        else:
            failed.append(acc)
        time.sleep(0.1)
    with con:
        con.executemany("INSERT INTO pfam_name VALUES (?, ?, ?)", rows)
    print(f"stored {len(rows)}, total {con.execute('SELECT COUNT(*) FROM pfam_name').fetchone()[0]}, failed {failed}")
    con.close()


if __name__ == "__main__":
    main(sys.argv[1])
