# EvoCrypto

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/pytorch-2.13-EE4C2C?logo=pytorch&amp;logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ESM3-esm3--sm--open--v1-1F6FB2" alt="ESM3">
  <img src="https://img.shields.io/badge/license-Apache--2.0-2E7D32" alt="License">
  <a href="https://colab.research.google.com/github/ding-oh/EvoCrypto/blob/main/notebooks/colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

**Evolutionary homolog context reveals information for predicting cryptic binding sites**

<p align="center">
  <img src="assets/overview.png" width="1000"
       alt="The EvoCrypto workflow: a query sequence, its representative homolog selection as a five-row alignment, ESM3 embedding of the five rows, the trained fold models, and a per-residue cryptic-site classification of the query">
</p>

<p align="center">
  <i>Overview of the EvoCrypto workflow, from representative homolog selection<br>
  and ESM3 encoding to residue-level cryptic-site prediction</i>
</p>

## Overview

A cryptic binding site is not clearly apparent in the ligand-free structure of a protein but forms
through structural rearrangement, so it cannot be found by looking for a pocket. EvoCrypto predicts,
for every residue of a protein, the probability that it belongs to one. It reads each query residue
together with the corresponding residues of up to four representative homologs, each encoded with
ESM3, so that what is learned is how the query and its evolutionary homologs relate at that
position.

Evolutionary homolog context improves cryptic-site prediction beyond the query alone. On the
held-out set of Cryptobase, a residue-level benchmark of 3,087 protein chains built from three
apo–holo resources, the four-homolog model reaches an average precision of 0.521 against 0.504 for
the same model trained without homologs, from sequence alone; conditioned on structure, 0.551
against 0.524. The predictive utility holds on a common benchmark against published predictors,
where the average precision is 0.508 from sequence alone and 0.534 conditioned on structure against
0.489 for the best published predictor, and on 21 sequence-distant external proteins, where it
exceeds the positive-residue prevalence on 19 and 20 of them.

This repository holds the two sequence-only models of seed 0, with four homologs (H4, the default)
and without homologs (H0); the code that runs them on any protein sequence; and the stored
per-residue predictions from which every table under [Results](#results) recomputes.

## Quick start

```bash
conda create -n evocrypto python=3.11 && conda activate evocrypto
pip install .                # in a clone; pip install -e . to keep editing it
huggingface-cli login        # after accepting the esm3-sm-open-v1 licence on HuggingFace
```

Installing brings both trained models with it and puts the `evocrypto` command on the path. The
reported numbers were computed with the versions `requirements.txt` pins; `pip install .` accepts
the wider ranges in `pyproject.toml`, so `pip install -r requirements.txt` first pins them.

```bash
evocrypto --fasta examples/9k00_A.fasta --output 9k00_A.csv
```

The output has one row per scored residue: `chain`, `position` (from 0), `aa`, `prob`.
`examples/9k00_A_expected.csv` holds the output of this command on a GPU; on another GPU model, or
with `--device cpu`, the probabilities can differ slightly.

Without a local install, [`notebooks/colab.ipynb`](https://colab.research.google.com/github/ding-oh/EvoCrypto/blob/main/notebooks/colab.ipynb) runs the same
prediction on Colab. It takes the homolog alignment from the ColabFold MMseqs2 server
instead of a UniRef50 search, so its probabilities can differ from the ones this command gives. Its
second part scores the 21 external proteins the same way and builds their table under
[Results](#results).

Two things are installed separately:

| Tool | Used for | Located via |
|---|---|---|
| MMseqs2, GPU build (18.8cc5c) | homolog search | `mmseqs` on `PATH` |
| UniRef50, as an MMseqs2 database | homolog search | `--uniref_db` |

`--uniref_db` defaults to `$EVOCRYPTO_UNIREF50`, and when that is unset to
`data/uniref50/uniref50_gpu_db` in the clone, or under the current directory. Build it once:

```bash
mkdir -p data/uniref50
mmseqs databases UniRef50 data/uniref50/uniref50 tmp
mmseqs makepaddedseqdb data/uniref50/uniref50 data/uniref50/uniref50_gpu_db
```

The ESM3 weights are downloaded from HuggingFace on first use. The EvoCrypto weights are in the
repository, so nothing else is downloaded.

## Data

| Folder | Contents |
|---|---|
| `data/predictions/` | held-out predictions, one file per model |
| `data/benchmark/` | the 238 chains of the common benchmark |
| `data/external/` | the 21 external proteins |

The prediction files cover the sequence-only and structure-conditioned models at 0, 1, 2, 4 and 8
homologs and seeds 0, 1 and 3, with the columns `chain`, `position`, `label` and `prob`. The
benchmark folder holds the chains' sequences, the residues and labels every method was scored on,
and the published predictors' scores. The external folder holds the proteins' UniProt sequences and
accessions, whether each was released after the training-corpus freeze, the residue scores of the
four-homolog and no-homolog models of both conditions, and, as the benchmark folder does, the
residues every method could score with the published predictors' scores on them.

Cryptobase applies one geometric definition of a cryptic site to three apo–holo structural
resources: CryptoBank, CryptoBench and BsitePDB–AHoJ-DB pairs. The dataset itself is not part of
this repository.

## Usage

### Prediction

```bash
evocrypto --fasta proteins.fasta --output proteins.csv
evocrypto --sequence MKTAYIAKQRQISFVKSHFSRQ --name my_protein --output my_protein.csv
```

In a clone, `python scripts/predict.py` runs the same thing without installing. From Python:

```python
import evocrypto
table = evocrypto.predict("MKTAYIAKQRQISFVKSHFSRQ", name="my_protein")
```

Give the full sequence of the protein, as UniProt has it, rather than only the residues resolved in
a structure: the homolog search and the representations both read the whole chain. A FASTA may hold
any number of sequences; ESM3 and the models are loaded once, and a sequence that occurs under
several names is computed once. A sequence that cannot be scored is reported and the others are
still written.

| Option | Default | Effect |
|---|---|---|
| `--model` | `sequence_h4` | `sequence_h0` reads the query alone |
| `--a3m` | none | an alignment used instead of the search |
| `--features_dir` | none | keeps representations for reuse |
| `--device` | `cuda` | `cpu` also searches on the CPU |
| `--max_gap` | 0.25 | gap fraction that drops a homolog |
| `--self_hit_identity` | 0.95 | identity that marks the query itself |

`--a3m` is for a machine that holds no UniRef50: give it an alignment in A3M, with the query first
and the hits in the query's columns, and the representative selection runs on those rows as it does
on a search result. The alignment then decides which homologs the model reads, so another search
tool or another database gives other probabilities than the ones reported here.

### Results from the stored predictions

```bash
python analysis/depth.py --output depth.csv
python analysis/external.py --output external.csv --per_protein_output external_per_protein.csv \
    --table_output external_table.csv
python analysis/benchmark.py --output benchmark.csv
```

`depth.py` takes about twenty minutes at the reported 10,000 bootstrap resamples; `--bootstrap 0`
gives the table without the intervals in a few seconds.

### Results from running the models

The sequence-only rows of the external and benchmark tables also come out of the released models,
from search to probabilities:

```bash
evocrypto --fasta data/external/sequences.fasta --features_dir features \
    --output external_h4.csv
evocrypto --fasta data/external/sequences.fasta --features_dir features \
    --model sequence_h0 --output external_h0.csv
python analysis/external.py --h4_predictions external_h4.csv --h0_predictions external_h0.csv \
    --output external.csv

evocrypto --fasta data/benchmark/sequences.fasta --output benchmark_run.csv
python analysis/benchmark.py --predictions benchmark_run.csv --output benchmark.csv
```

## How it works

<p align="center">
  <img src="assets/homolog_context.png" width="1000"
       alt="Homolog-context construction: MMseqs2 retrieval against UniRef50, representative homolog selection, ESM3 encoding in the sequence-only or structure-conditioned condition, mapping of each homolog onto the query residues, and the resulting residue-aligned context of the query and four homologs, with masked positions dashed">
</p>

<p align="center">
  <i>Homolog-context construction, from MMseqs2 retrieval and representative homolog selection<br>
  to ESM3 encoding and residue-wise alignment to the query.<br>
  The released models use the sequence‑only encoding.</i>
</p>

**Homologs.** The query is searched against UniRef50 with MMseqs2 (sensitivity 7.0, E-value 1e-3, at
most 10,000 hits, one iteration), and insertion columns are removed so that every hit is aligned to
the query columns. The first hit at 95% identity or more is the query's own cluster and is set
aside; hits with a gap fraction of 25% or more over the query are dropped. Representatives are then
chosen greedily in order of increasing gap fraction, with the identity cutoff bisected per query
over [0.20, 0.98] in 12 steps so that no more than four are chosen; any shortfall is filled with the
hits least similar to those already chosen.

**Representations.** ESM3 (`esm3-sm-open-v1`) encodes the query and each representative from its
sequence into 1,536-dimensional residue representations, so a query of `L` residues with four
homologs gives the `[5, L, 1536]` tensor of the overview figure. Each homolog's representations are
mapped onto the query residues along the alignment; a query position with no corresponding homolog
residue is masked.

<p align="center">
  <img src="assets/architecture.png" width="1000"
       alt="EvoCrypto architecture: the query and four homologs encoded by ESM3, projected, combined into pair tokens, passed through SetAttention blocks and attention pooling into a homolog context, and read with the query by a classifier that gives the cryptic-site probability of each residue">
</p>

<p align="center">
  <i>EvoCrypto architecture, integrating query and homolog representations through pair encoding,<br>
  permutation-invariant SetAttention and attention pooling. The sizes drawn are those of the<br>
  structure-conditioned model; the released sequence-only models use the sizes under Training.</i>
</p>

**The model.** For each query residue `q` and homolog residue `h_k`, a pair token `p_k = MLP([h_k, q
− h_k, |q − h_k|, q ⊙ h_k])` encodes the homolog together with its difference from and interaction
with the query. The pair tokens of one residue interact through a SetAttention block without
positional encoding, so the prediction does not depend on the order of the homologs. Attention
pooling with `q` as the query gives a homolog-context vector `z`, and the classifier reads `[q, z, q
− z, q ⊙ z]`. Where no homolog residue is available, a learned no-homolog context takes the place of
`z`; the H0 model is trained that way throughout. Four fold models are averaged.

**Training.** The sequence-only models have 716,673 parameters: a hidden width of 128, one
SetAttention block with 4 heads and a feed-forward width of 128, a classifier of 128 and 64, dropout
0.433. Focal loss (α 0.757, γ 1.60), AdamW at a learning rate of 1.378 × 10⁻⁴ and weight decay
4.28 × 10⁻⁴, batches of 512, at most 100 epochs with checkpoint selection on validation average
precision. Each of the four folds of the development set is held out in turn for validation.

## Results

**Homolog depth.** The 615 held-out chains with a selected homolog (188,431 residues, 13,638 in a
cryptic site). Each depth is a model trained separately with that many homologs; H0 has every
homolog row masked.

<p align="center">
  <img src="assets/homolog_depth.png" width="1000"
       alt="Box plots by homolog depth H0, H1, H2, H4 and H8 for the structure-conditioned and sequence-only models: a, average precision; b, MCC at a threshold of 0.5; c, the structure-conditioned minus sequence-only difference in AP and MCC">
</p>

<p align="center">
  <i>Average precision (a) and MCC at a threshold of 0.5 (b) of the models trained with 0, 1, 2, 4<br>
  or 8 homologs, and the structure-conditioned minus sequence-only difference at each depth (c).<br>
  Boxes show the interquartile range and whiskers the 95% confidence interval.</i>
</p>

The structure-conditioned model is the same design with structure supplied to ESM3 as well: the
query's own structure, and an AlphaFold DB model for each homolog. It has three SetAttention blocks
and its own hyperparameters (Supplementary Table S2 of the paper). Its weights are not in this
repository, because running it needs those structures; its stored predictions are.

**External proteins.** 21 proteins selected to limit sequence similarity to the training data and
its homolog donors, scored by the frozen four-homolog models without further fitting (median
prevalence 0.035).

| Model | Median AP (IQR) | AP > prevalence | Median ROC‑AUC | Mean ΔAP vs H0 |
|---|---|---|---|---|
| Structure‑conditioned | 0.561 (0.049–⁠0.668) | 20 / 21 | 0.948 | +0.032 |
| Sequence‑only | 0.457 (0.074–⁠0.772) | 19 / 21 | 0.922 | +0.027 |

The five published predictors of the common benchmark below were run on these proteins as well,
with the same pipelines. All methods are pooled over the residues every method could score, 8,567 of
the 8,573 labelled residues, 234 of them positive (2.73%), and scored at a threshold of 0.5 against
the same labels. The best value of each column is in bold.

| Method | AP | ROC‑AUC | MCC | F1 | Acc. | Prec. | Recall |
|---|---|---|---|---|---|---|---|
| EvoCrypto, structure‑conditioned | **0.447** | **0.925** | **0.469** | **0.480** | **0.974** | 0.523 | 0.444 |
| EvoCrypto, sequence‑only | 0.415 | 0.915 | 0.418 | 0.425 | 0.959 | 0.342 | 0.560 |
| Seq2Pocket | 0.322 | 0.909 | 0.357 | 0.326 | 0.921 | 0.213 | 0.697 |
| PLMNN-v2 | 0.294 | 0.886 | 0.299 | 0.268 | 0.973 | **0.532** | 0.179 |
| P2Rank 2.5 | 0.186 | 0.765 | 0.211 | 0.226 | 0.964 | 0.273 | 0.192 |
| SwinSite | 0.153 | 0.811 | 0.216 | 0.203 | 0.888 | 0.126 | 0.521 |
| PocketMiner | 0.102 | 0.746 | 0.112 | 0.089 | 0.557 | 0.047 | **0.791** |

The six residues left out are five modified residues the structure-based methods' input does not
carry, four selenomethionines and one S-hydroxycysteine, and one residue whose only Cα sits in a
minor alternate location. With 2.73% of residues positive, accuracy mostly reflects the negative
ones, as it does on the benchmark below.

**Common benchmark.** Held-out chains that match a published predictor's training sequences at 90%
identity or more over at least 50% of the chain are excluded, which leaves 249 of the 615; the
benchmark is the residues every method could score on those, 238 chains and 68,563 residues, 4,766
of them positive (6.95%). All methods are scored at a threshold of 0.5 and against the same labels.
The best value of each column is in bold.

| Method | AP | ROC‑AUC | MCC | F1 | Acc. | Prec. | Recall |
|---|---|---|---|---|---|---|---|
| EvoCrypto, structure‑conditioned | **0.534** | **0.900** | 0.492 | 0.501 | **0.945** | 0.674 | 0.398 |
| EvoCrypto, sequence‑only | 0.508 | 0.894 | **0.498** | **0.533** | 0.936 | 0.538 | 0.528 |
| Seq2Pocket | 0.489 | 0.882 | 0.450 | 0.478 | 0.898 | 0.370 | 0.675 |
| PLMNN-v2 | 0.400 | 0.853 | 0.249 | 0.181 | 0.934 | **0.678** | 0.104 |
| SwinSite | 0.335 | 0.804 | 0.345 | 0.390 | 0.887 | 0.311 | 0.520 |
| P2Rank 2.5 | 0.281 | 0.774 | 0.271 | 0.270 | 0.930 | 0.485 | 0.188 |
| PocketMiner | 0.217 | 0.742 | 0.171 | 0.203 | 0.580 | 0.117 | **0.769** |

EvoCrypto and PLMNN-v2 were trained on Cryptobase and Seq2Pocket on CryptoBench; SwinSite and
PocketMiner run their published weights, and P2Rank 2.5 its published model. AP is the primary
metric: with 6.95% of residues positive, accuracy mostly reflects the negative ones. The published
predictors' scores are in `data/benchmark/scores.csv`; the EvoCrypto rows are computed from the
predictions.

## Project structure

```
evocrypto/
  cli.py                      sequences to per-residue probabilities
  msa.py                      MMseqs2 search against UniRef50
  homologs.py                 representative homolog selection
  encode.py                   ESM3 representations from sequence
  dataset.py                  the per-residue tensors
  model.py                    the classifier
  checkpoint.py               loading the four fold models of one trained model
  stats.py                    average precision and its bootstrap
  checkpoints/                the four-homolog and no-homolog sequence-only models
scripts/predict.py            the command line, from a clone
analysis/
  depth.py                    the homolog-depth results
  external.py                 the external-protein table
  benchmark.py                the common-benchmark table
data/                         stored predictions, benchmark and external proteins
examples/                     a sequence and the probabilities it gives
notebooks/colab.ipynb         one protein and the external-protein table on Colab, from ColabFold
assets/                       the figures above
CHECKPOINTS.md                the trained models and their checksums
```

## Weights

Both models ship with the package, in `evocrypto/checkpoints/`, four folds of 2.8 MB each;
[CHECKPOINTS.md](CHECKPOINTS.md) lists them.

Also not here: the structure-conditioned weights; the models of the other homolog depths and seeds,
whose predictions are in `data/predictions/`; the training code; the Cryptobase dataset.

## Citation

If you use EvoCrypto, please cite:

> Dongwoo Kim†, Yoonkyoung Chun†, Juyong Lee\*.
> Evolutionary homolog context reveals information for predicting cryptic binding sites (2026).
>
> † Equal contribution. \* Corresponding author.

## License

Apache License 2.0, see [LICENSE](LICENSE).
