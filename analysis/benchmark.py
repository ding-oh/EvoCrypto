"""EvoCrypto against published predictors on the common benchmark residues.

    python analysis/benchmark.py --output benchmark.csv

    evocrypto --fasta data/benchmark/sequences.fasta --output benchmark_run.csv
    python analysis/benchmark.py --predictions benchmark_run.csv --output benchmark.csv

The benchmark is the held-out chains with no training-data overlap with a published predictor,
restricted to the residues every method could score: 238 chains, 68,563 residues, all at a
threshold of 0.5 and against the same labels. The two EvoCrypto rows are computed here from the
stored predictions of the four-homolog models, on the residues and labels in
data/benchmark/residues.csv.gz; the published predictors' scores are read from
data/benchmark/scores.csv. --predictions takes the sequence-only row from a predict.py run of the
released model instead.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "data/predictions"
BENCHMARK = ROOT / "data/benchmark"
THRESHOLD = 0.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", default=str(PREDICTIONS / "sequence_h4_seed0.csv.gz"),
                   help="per-residue probabilities of the sequence model: the stored ones, or a "
                        "predict.py output for data/benchmark/sequences.fasta")
    p.add_argument("--output", required=True, help="CSV of the table")
    return p.parse_args()


def scores(path: Path, residues: pd.DataFrame, method: str) -> dict:
    if not Path(path).exists():
        raise SystemExit(f"{path}: not found")
    probabilities = pd.read_csv(path)[["chain", "position", "prob"]]
    frame = residues.merge(probabilities, on=["chain", "position"], how="left",
                           validate="one_to_one")
    if frame.prob.isna().any():
        raise SystemExit(f"{path}: {int(frame.prob.isna().sum())} benchmark residues not scored")
    y, p = frame.label.values, frame.prob.values
    called = (p >= THRESHOLD).astype(int)
    return {"method": method, "threshold": THRESHOLD,
            "AP": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "MCC": matthews_corrcoef(y, called), "F1": f1_score(y, called),
            "accuracy": accuracy_score(y, called), "precision": precision_score(y, called),
            "recall": recall_score(y, called)}


def main():
    args = parse_args()
    residues = pd.read_csv(BENCHMARK / "residues.csv.gz")
    published = pd.read_csv(BENCHMARK / "scores.csv")
    rows = [scores(PREDICTIONS / "structure_h4_seed0.csv.gz", residues,
                   "EvoCrypto, structure-conditioned"),
            scores(args.predictions, residues, "EvoCrypto, sequence-only")]
    table = pd.concat([pd.DataFrame(rows), published], ignore_index=True)
    table.to_csv(args.output, index=False)

    print(f"{residues.chain.nunique()} chains, {len(residues)} residues, "
          f"{int(residues.label.sum())} positive ({residues.label.mean():.2%}), "
          f"threshold {THRESHOLD}")
    for _, r in table.iterrows():
        print(f"{r.method:33} AP {r.AP:.3f}  ROC-AUC {r.ROC_AUC:.3f}  MCC {r.MCC:.3f}  "
              f"F1 {r.F1:.3f}  accuracy {r.accuracy:.3f}  precision {r.precision:.3f}  "
              f"recall {r.recall:.3f}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
