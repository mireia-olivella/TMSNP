# TMSNP 2027

Code of the TMSNP update served at **https://rarevariants.org/TMSNP/**: the pipeline that rebuilds the database of
missense variants in the transmembrane (TM) helices of human membrane proteins, the retrained predictor, and the web
application.

TMSNP collects missense variants located in the helical TM segments of human membrane proteins, labels them as
pathogenic or non-pathogenic from curated sources, and describes each one with the conservation of its Pfam family
alignment, its position in the helix and in the membrane, its AlphaFold structure and its conservation in orthologues.

## Contents

Paths and commands in this folder are relative to it: run them from `TMSNP/`.

| Directory | What it holds |
| --- | --- |
| `pipeline2027/` | Data collection (UniProt, ClinVar, gnomAD, Pfam, AlphaFold, Ensembl Compara), feature building, model training and the benchmarks. |
| `webapp2027/` | The Flask application that is served under `/TMSNP/`, its database builder (`build_db.py`) and the release builder (`make_release.py`). |

The data themselves are not in this repository. Each release of the database is published as a single archive on the
[Downloads page](https://rarevariants.org/TMSNP/downloads) of the server; the SQLite database and the trained model are
built from the pipeline.

## Data sources and licences

UniProt, ClinVar, gnomAD, Pfam/InterPro, the AlphaFold Protein Structure Database and Ensembl Compara. AlphaMissense
(CC BY-NC-SA 4.0) was used only for the benchmarks: its scores are **not** redistributed here or in the published
releases, and the predictor that the server runs does not use them.

## Model

Random forest trained on all labelled variants, validated by ten repeats of five-fold cross-validation with no protein
shared between training and test and with the decision threshold chosen inside the training folds: ROC AUC 0.827
(95% CI 0.809–0.846), sensitivity 0.82, specificity 0.68. For variants that are in the database the server shows the
cross-validated score, not the score of the final model.

## Citation

TMSNP: a web server to predict pathogenesis of missense mutations in the transmembrane region of membrane proteins.
*NAR Genomics and Bioinformatics* 2021;3(1):lqab008. [PMID 33655207](https://pubmed.ncbi.nlm.nih.gov/33655207/).

Code of the original 2019 server: https://github.com/adriangarciarecio/TMSNP

## Authors

See [AUTHORS.md](AUTHORS.md). For research use only: the predictions are not a basis for diagnosis or clinical
decisions.
