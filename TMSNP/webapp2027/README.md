# TMSNP 2027 web application

Flask application with the functionality of the original TMSNP server (`TMSNP/webapp`) on the 2026-11 data, styled after
the RareVariants suite (https://rarevariants.org/HomolVar/): left sidebar with the suite tools, coloured tool header
with sub-navigation, form cards, coloured footer. It is served at https://rarevariants.org/TMSNP/ behind a reverse
proxy (`wsgi.py`, gunicorn, `TMSNP_BEHIND_PROXY=1`).

| Original | This application |
|---|---|
| Pathogenicity prediction form (protein, position, ref, mut) with TM / reference-residue checks | `/predict`: same checks (also gene symbols and three-letter codes), database label with its evidence, TMSNP score of the retrained model (`pipeline2027/train_model.py`; cross-validated score for database variants), Pfam conservation features, structural and evolutionary context with the AlphaFold model, other variants at the position |
| List SNPs of a protein with pathogenicity tags | `/protein/<acc>`: compact TM schematic, snake plot of the helices, AlphaFold model coloured by pathogenicity, and a filterable, sortable variant table |
| TMSNPdb browser (DataTables, server side) | `/database`: server-side paging, search, class/source filters, sorting (`/api/variants`) |
| Dataset downloads | `/downloads`: the current release as one archive, plus the individual tables and the previous releases |
| How it works | `/about` |

AlphaMissense (CC BY-NC-SA 4.0) is used only for the benchmarks of the pipeline: it is not shown on the pages and not
redistributed in the releases. Not included yet: UniProt functional annotations beyond the nearest annotated site, and
SIFT/PolyPhen-2. Pfam conservation features are precomputed for the proteins with labelled variants; the TMSNP score
works for every TM protein, with missing Pfam features outside them.

Run `train_model.py` before `build_db.py`, so that the model is copied into `data/`, and `add_pfam_names.py` after
every `build_db.py`, which recreates the database and so drops the Pfam family names.

## Build and run

Paths and commands are relative to the `TMSNP/` folder of this repository: run them from there.

```bash
# 1. database (streams AlphaMissense for the benchmark table, ~10 min; respects the memory limits of the project)
(ulimit -v 3000000; nice -n 10 .venv/bin/python webapp2027/build_db.py results_2026-11 \
    data_shared/alphamissense/AlphaMissense_aa_substitutions.tsv.gz)
# 2. Pfam family names (InterPro API)
.venv/bin/python webapp2027/add_pfam_names.py webapp2027/data/tmsnp.sqlite
# 3. server (http://127.0.0.1:5000)
.venv/bin/python webapp2027/app.py
```

## Releases

`make_release.py RELEASE` bundles the download tables, the model card and a README into
`data/releases/tmsnp_<RELEASE>.tar.gz` and records it in `data/releases/releases.json`, which the Downloads page reads.
Set `TMSNP_REPO_URL` to show the repository link on that page.

`webapp2027/data/` (SQLite, downloads and releases) is git-ignored. SQL is parameterised (the original built queries by
string concatenation). Dependencies: flask, pandas, numpy, joblib, scikit-learn; `pipeline2027/pfam_features.py` is
imported for the PHAT matrix and the alignment-column logic, and `pipeline2027/tmsnp_features.py` for the model's
features.
