# RareVariants: TMSNP

Code of the TMSNP web server, as deployed at https://rarevariants.org/TMSNP/. TMSNP predicts the pathogenicity of
missense variants in the transmembrane helices of human membrane proteins.

## Authorship

The pipeline, the model and the web application are the work of **Arnau Cordomí** (TMSNP2027). Mireia Olivella
maintains the RareVariants deployment. See `AUTHORS.md` and `CITATION.cff`.

Original server: TMSNP: a web server to predict pathogenesis of missense mutations in the transmembrane region of
membrane proteins. *NAR Genom Bioinform* 2021;3(1):lqab008. [PMID 33655207](https://pubmed.ncbi.nlm.nih.gov/33655207/).

## Contents

- `webapp2027/`: Flask web application
- `pipeline2027/`: data and training pipeline, and the feature code shared with the application
- `requirements.txt`: package versions installed on the server (Python 3.12)

The database, the trained model and the datasets are not included: the application reads them from
`webapp2027/data/`, which is git-ignored.
