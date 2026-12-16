"""Map protein positions from a transcript (ENST / NM) to the UniProt canonical (displayed) sequence.

ClinVar numbers residues on a RefSeq NM and gnomAD on its canonical Ensembl transcript; both may encode a UniProt
isoform other than the displayed one (e.g. when MANE-Select is isoform -2). Checking only that the reference residue
matches the canonical sequence at the same number accepts ~5-8% chance matches at shifted positions.

Procedure: transcript -> (acc, isoform) from transcripts.tsv (UniProt cross-references); the reference residue must
match the isoform sequence at the given position; the position is then transferred to the canonical sequence through
a global alignment isoform vs canonical (Biopython PairwiseAligner; alternative exons appear as gaps). Positions
falling in isoform-specific segments (aligned to a gap) or whose aligned canonical residue differs are rejected.
"""
import gzip
from functools import lru_cache

import pandas as pd
from Bio import Align


def read_fasta(path):
    seqs, name, buf = {}, None, []
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)) as fh:
        for line in fh:
            if line.startswith(">"):
                if name:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].split("|")[1], []
            else:
                buf.append(line.strip())
    if name:
        seqs[name] = "".join(buf)
    return seqs


class IsoformMapper:
    def __init__(self, uniprot_dir, isoform_fasta):
        P = pd.read_csv(f"{uniprot_dir}/proteins.tsv", sep="\t", usecols=["acc", "displayed_isoform", "sequence"])
        self.canon = dict(zip(P.acc, P.sequence))
        self.displayed = dict(zip(P.acc, P.displayed_isoform))
        self.iso = read_fasta(isoform_fasta)
        X = pd.read_csv(f"{uniprot_dir}/transcripts.tsv", sep="\t")
        X = X[X.acc.isin(self.canon)]
        self.tx = X.groupby("transcript")[["acc", "isoform"]].apply(
            lambda d: list(dict.fromkeys(zip(d.acc, d.isoform)))).to_dict()
        self.aligner = Align.PairwiseAligner(mode="global", match_score=2, mismatch_score=-1,
                                             open_gap_score=-6, extend_gap_score=-0.5)

    def iso_seq(self, acc, iso):
        if iso == self.displayed.get(acc) or iso == acc:
            return self.canon.get(acc)
        return self.iso.get(iso)

    @lru_cache(maxsize=4096)
    def _posmap(self, acc, iso):
        """dict isoform position (1-based) -> canonical position, for aligned identical residues."""
        a, b = self.iso_seq(acc, iso), self.canon[acc]
        aln = self.aligner.align(a, b)[0]
        m = {}
        for (s1, e1), (s2, e2) in zip(*aln.aligned):
            for k in range(e1 - s1):
                if a[s1 + k] == b[s2 + k]:
                    m[s1 + k + 1] = s2 + k + 1
        return m

    def to_canonical(self, transcript, pos, ref):
        """Return list of (acc, canonical_pos, isoform, status) for every UniProt entry linked to the transcript.
        status: 'ok' | 'ref_mismatch_isoform' | 'isoform_specific' | 'no_isoform_seq'."""
        out = []
        for acc, iso in self.tx.get(transcript.split(".")[0], []):
            s = self.iso_seq(acc, iso)
            if s is None:
                out.append((acc, None, iso, "no_isoform_seq"))
            elif pos > len(s) or s[pos - 1] != ref:
                out.append((acc, None, iso, "ref_mismatch_isoform"))
            elif s is self.canon[acc]:
                out.append((acc, pos, iso, "ok"))
            else:
                cp = self._posmap(acc, iso).get(pos)
                out.append((acc, int(cp) if cp else None, iso, "ok" if cp else "isoform_specific"))
        return out
