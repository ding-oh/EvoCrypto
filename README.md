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

EvoCrypto predicts, for each residue of a protein, the probability that it belongs to a cryptic
binding site, a pocket that is not apparent in the ligand-free structure but forms through
structural rearrangement. Each query residue is read together with the corresponding residues of up
to four representative homologs, all encoded with ESM3.

On the held-out set of Cryptobase, a benchmark of 3,087 chains from three apo–holo resources, the
four-homolog model reaches an average precision of 0.521 against 0.504 without homologs from
sequence alone, and 0.551 against 0.524 conditioned on structure. On a common benchmark it reaches
0.508 and 0.534 against 0.489 for the best published predictor, and on 21 external proteins it
exceeds the positive-residue prevalence on 19 and 20 of them.

This repository holds the two sequence-only models of seed 0, with four homologs (H4, the default)
and without (H0), the code that runs them, and the stored predictions from which every table under
[Results](#results) recomputes.

## Quick start

```bash
conda create -n evocrypto python=3.11 && conda activate evocrypto
pip install .                # in a clone; pip install -e . to keep editing it
huggingface-cli login        # after accepting the esm3-sm-open-v1 licence on HuggingFace
```

Both trained models install with the package. `pip install -r requirements.txt` first pins the
versions behind the reported numbers.

```bash
evocrypto --fasta examples/9k00_A.fasta --output 9k00_A.csv
```

The output has one row per residue: `chain`, `position` (from 0), `aa`, `prob`.
`examples/9k00_A_expected.csv` is the output on a GPU; other devices can differ slightly.

[`notebooks/colab.ipynb`](https://colab.research.google.com/github/ding-oh/EvoCrypto/blob/main/notebooks/colab.ipynb)
runs the prediction on Colab, with a ColabFold alignment instead of a UniRef50 search, and builds
the external-protein table.

Two things are installed separately:

| Tool | Used for | Located via |
|---|---|---|
| MMseqs2, GPU build (18.8cc5c) | homolog search | `mmseqs` on `PATH` |
| UniRef50, as an MMseqs2 database | homolog search | `--uniref_db` |

`--uniref_db` defaults to `$EVOCRYPTO_UNIREF50`, then `data/uniref50/uniref50_gpu_db`. Build it
once:

```bash
mkdir -p data/uniref50
mmseqs databases UniRef50 data/uniref50/uniref50 tmp
mmseqs makepaddedseqdb data/uniref50/uniref50 data/uniref50/uniref50_gpu_db
```

The ESM3 weights download from HuggingFace on first use.

## Data

| Folder | Contents |
|---|---|
| `data/predictions/` | held-out predictions, one file per model |
| `data/benchmark/` | the 238 chains of the common benchmark |
| `data/external/` | the 21 external proteins |

Prediction files have the columns `chain`, `position`, `label` and `prob`, for both conditions at
0, 1, 2, 4 and 8 homologs and seeds 0, 1 and 3. The benchmark and external folders hold the
sequences, the residues every method could score, and the published predictors' scores.

## Usage

### Prediction

```bash
evocrypto --fasta proteins.fasta --output proteins.csv
evocrypto --sequence MKTAYIAKQRQISFVKSHFSRQ --name my_protein --output my_protein.csv
```

In a clone, `python scripts/predict.py` does the same without installing. From Python:

```python
import evocrypto
table = evocrypto.predict("MKTAYIAKQRQISFVKSHFSRQ", name="my_protein")
```

Give the full UniProt sequence, not only the residues resolved in a structure. A FASTA may hold
many sequences; one that cannot be scored is reported and the rest are written.

| Option | Default | Effect |
|---|---|---|
| `--model` | `sequence_h4` | `sequence_h0` reads the query alone |
| `--a3m` | none | an alignment used instead of the search |
| `--features_dir` | none | keeps representations for reuse |
| `--device` | `cuda` | `cpu` also searches on the CPU |
| `--max_gap` | 0.25 | gap fraction that drops a homolog |
| `--self_hit_identity` | 0.95 | identity that marks the query itself |

`--a3m` takes an A3M alignment, query first and hits in the query's columns, for a machine without
UniRef50. The selected homologs, and so the probabilities, then depend on that alignment.

### Results from the stored predictions

```bash
python analysis/depth.py --output depth.csv
python analysis/external.py --output external.csv --per_protein_output external_per_protein.csv \
    --table_output external_table.csv
python analysis/benchmark.py --output benchmark.csv
```

`depth.py` takes about twenty minutes at 10,000 bootstrap resamples; `--bootstrap 0` skips the
intervals.

### Results from running the models

The sequence-only rows from the released models, search included:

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

**Homologs.** MMseqs2 searches UniRef50, and the hits are aligned to the query columns. The query's
own UniRef50 cluster and hits with many gaps are set aside, and up to four representatives are
chosen by greedy identity clustering with a per-query cutoff.

**Representations.** ESM3 (`esm3-sm-open-v1`) encodes the query and its homologs, `[5, L, 1536]`
for a query of `L` residues. Homolog representations are mapped onto the query residues; unmatched
positions are masked.

<p align="center">
  <img src="assets/architecture.png" width="1000"
       alt="EvoCrypto architecture: the query and four homologs encoded by ESM3, projected, combined into pair tokens, passed through SetAttention blocks and attention pooling into a homolog context, and read with the query by a classifier that gives the cryptic-site probability of each residue">
</p>

<p align="center">
  <i>EvoCrypto architecture. The sizes drawn are those of the structure-conditioned model;<br>
  the released sequence-only models are smaller (Supplementary Table S2 of the paper).</i>
</p>

**The model.** A pair token of the query and each homolog passes through SetAttention without
positional encoding, so homolog order does not matter. Attention pooling gives a homolog context
that the classifier reads with the query; H0 uses a learned no-homolog context instead. Four fold
models are averaged.

## Results

**Homolog depth.** The 615 held-out chains with a selected homolog (188,431 residues, 13,638
positive). Each depth is a separately trained model; H0 masks every homolog row.

<p align="center">
  <img src="assets/homolog_depth.png" width="1000"
       alt="Box plots by homolog depth H0, H1, H2, H4 and H8 for the structure-conditioned and sequence-only models: a, average precision; b, MCC at a threshold of 0.5; c, the structure-conditioned minus sequence-only difference in AP and MCC">
</p>

<p align="center">
  <i>Average precision (a) and MCC at a threshold of 0.5 (b) of the models trained with 0, 1, 2, 4<br>
  or 8 homologs, and the structure-conditioned minus sequence-only difference at each depth (c).<br>
  Boxes show the interquartile range and whiskers the 95% confidence interval.</i>
</p>

The structure-conditioned model also gives ESM3 the query's structure and an AlphaFold DB model of
each homolog; only its stored predictions are included.

**External proteins.** 21 proteins with limited sequence similarity to the training data and its
homolog donors, scored by the frozen four-homolog models (median prevalence 0.035).

| Model | Median AP (IQR) | AP > prevalence | Median ROC‑AUC | Mean ΔAP vs H0 |
|---|---|---|---|---|
| Structure‑conditioned | 0.561 (0.049–⁠0.668) | 20 / 21 | 0.948 | +0.032 |
| Sequence‑only | 0.457 (0.074–⁠0.772) | 19 / 21 | 0.922 | +0.027 |

Against the published predictors, on the 8,567 residues every method could score (234 positive,
2.73%), at a threshold of 0.5. Best value per column in bold.

| Method | AP | ROC‑AUC | MCC | F1 | Acc. | Prec. | Recall |
|---|---|---|---|---|---|---|---|
| EvoCrypto, structure‑conditioned | **0.447** | **0.925** | **0.469** | **0.480** | **0.974** | 0.523 | 0.444 |
| EvoCrypto, sequence‑only | 0.415 | 0.915 | 0.418 | 0.425 | 0.959 | 0.342 | 0.560 |
| Seq2Pocket | 0.322 | 0.909 | 0.357 | 0.326 | 0.921 | 0.213 | 0.697 |
| PLMNN-v2 | 0.294 | 0.886 | 0.299 | 0.268 | 0.973 | **0.532** | 0.179 |
| P2Rank 2.5 | 0.186 | 0.765 | 0.211 | 0.226 | 0.964 | 0.273 | 0.192 |
| SwinSite | 0.153 | 0.811 | 0.216 | 0.203 | 0.888 | 0.126 | 0.521 |
| PocketMiner | 0.102 | 0.746 | 0.112 | 0.089 | 0.557 | 0.047 | **0.791** |

Six labelled residues are left out: five modified residues absent from the structure-based
methods' input, and one whose Cα is only in an alternate location.

**Common benchmark.** Held-out chains that match a published predictor's training sequences at 90%
identity or more over at least 50% of the chain are excluded, leaving 249 of the 615. The benchmark
is the residues every method could score on them: 238 chains, 68,563 residues, 4,766 positive
(6.95%). Threshold 0.5; best value per column in bold.

| Method | AP | ROC‑AUC | MCC | F1 | Acc. | Prec. | Recall |
|---|---|---|---|---|---|---|---|
| EvoCrypto, structure‑conditioned | **0.534** | **0.900** | 0.492 | 0.501 | **0.945** | 0.674 | 0.398 |
| EvoCrypto, sequence‑only | 0.508 | 0.894 | **0.498** | **0.533** | 0.936 | 0.538 | 0.528 |
| Seq2Pocket | 0.489 | 0.882 | 0.450 | 0.478 | 0.898 | 0.370 | 0.675 |
| PLMNN-v2 | 0.400 | 0.853 | 0.249 | 0.181 | 0.934 | **0.678** | 0.104 |
| SwinSite | 0.335 | 0.804 | 0.345 | 0.390 | 0.887 | 0.311 | 0.520 |
| P2Rank 2.5 | 0.281 | 0.774 | 0.271 | 0.270 | 0.930 | 0.485 | 0.188 |
| PocketMiner | 0.217 | 0.742 | 0.171 | 0.203 | 0.580 | 0.117 | **0.769** |

EvoCrypto and PLMNN-v2 were trained on Cryptobase, Seq2Pocket on CryptoBench; SwinSite, PocketMiner
and P2Rank 2.5 use their published models. AP is the primary metric; with few positives, accuracy
mostly reflects the negatives. The published predictors' scores are in `data/benchmark/scores.csv`.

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

Both models ship with the package, in `evocrypto/checkpoints/`, four folds of 2.8 MB each;
[CHECKPOINTS.md](CHECKPOINTS.md) lists them.

Not included: the structure-conditioned weights, the other depths and seeds (their predictions are
in `data/predictions/`), the training code and the Cryptobase dataset.

## Citation

If you use EvoCrypto, please cite:

> Dongwoo Kim†, Yoonkyoung Chun†, Juyong Lee\*.
> Evolutionary homolog context reveals information for predicting cryptic binding sites (2026).
>
> † Equal contribution. \* Corresponding author.

## License

Apache License 2.0, see [LICENSE](LICENSE).
