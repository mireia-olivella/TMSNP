# TMSNP 2027 web prototype

Flask prototype with the functionality of the original TMSNP server (`TMSNP/webapp`) on the 2026-11 data, styled after
the RareVariants suite (https://rarevariants.org/HomolVar/): left sidebar with the suite tools, coloured tool header
with sub-navigation, form cards, coloured footer.

| Original | Prototype |
|---|---|
| Pathogenicity prediction form (protein, position, ref, mut) with TM / reference-residue checks | `/predict`: same checks (also gene symbols and three-letter codes), database label with evidence, Pfam features, AlphaMissense, other variants at the position. TMSNP score of the retrained model (`pipeline2027/train_model.py`; out-of-fold score for database variants) |
| List SNPs of a protein with pathogenicity tags | `/protein/<acc>`: TM topology (SVG lollipop plot) + filterable, sortable variant table |
| TMSNPdb browser (DataTables, server side) | `/database`: server-side paging, search, class/source filters, sorting (`/api/variants`) |
| Dataset downloads | `/downloads` |
| How it works | `/about` |

Not included yet: UniProt functional annotations and SIFT/PolyPhen-2 (pending); Pfam features and AlphaMissense are
precomputed only for the proteins with labelled variants (the TMSNP score works for all TM proteins, with NaN Pfam
features outside them). Run `train_model.py` before `build_db.py` so that the model is copied into `data/`, and `add_pfam_names.py` after every `build_db.py`, which recreates the database and so drops the Pfam family names.

## Build and run

```bash
# 1. database (streams AlphaMissense, ~10 min; respects the memory limits of the project)
(ulimit -v 3000000; nice -n 10 .venv/bin/python webapp2027/build_db.py results_2026-11 \
    data_shared/alphamissense/AlphaMissense_aa_substitutions.tsv.gz)
# 2. server (http://127.0.0.1:5000)
.venv/bin/python webapp2027/app.py
```

`webapp2027/data/` (SQLite + downloads) is git-ignored. SQL is parameterised (the original built queries by string
concatenation). Dependencies: flask, pandas, numpy; `pipeline2027/pfam_features.py` is imported for the PHAT matrix and
alignment-column logic.
