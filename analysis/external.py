"""Per-protein performance on the external proteins, for both conditions.

    python analysis/external.py --output external.csv

    evocrypto --fasta data/external/sequences.fasta --features_dir features \
        --output external_h4.csv
    evocrypto --fasta data/external/sequences.fasta --features_dir features \
        --model sequence_h0 --output external_h0.csv
    python analysis/external.py --h4_predictions external_h4.csv --h0_predictions external_h0.csv \
        --output external.csv

Reports, for the sequence-only and structure-conditioned models, the median average precision and
its interquartile range, how many proteins rank better than their own positive-residue prevalence,
the median area under the ROC curve, and the difference between the four-homolog and no-homolog
models over the same residues. The proteins
released after the training-corpus freeze (11 August 2025) are reported as a second row, and
--per_protein_output lists every protein of both conditions, and --table_output writes the table
against the published predictors, in the columns of the common benchmark, over the residues every
method could score (data/external/residues.csv.gz).

Both are read from the stored residue scores in data/external, whose positions are those of the
UniProt sequences in data/external/sequences.fasta. --h4_predictions and --h0_predictions take the
sequence-only rows from predict.py runs of the two released models instead.
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data/external"
CONDITIONS = ("sequence", "structure")
LABEL = {"structure": "structure-conditioned", "sequence": "sequence-only"}
THRESHOLD = 0.5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h4_predictions", default=None,
                   help="predict.py output of the four-homolog model for the external sequences")
    p.add_argument("--h0_predictions", default=None,
                   help="predict.py output of the no-homolog model for the external sequences")
    p.add_argument("--output", required=True, help="CSV of the summary rows")
    p.add_argument("--per_protein_output", default=None,
                   help="CSV of every protein of both conditions, side by side")
    p.add_argument("--table_output", default=None,
                   help="CSV of the pooled table against the published predictors")
    return p.parse_args()


def run_scores(h4: Path, h0: Path) -> pd.DataFrame:
    """The labelled residues with the probabilities of the two predict.py runs."""

    scores = pd.read_csv(EXTERNAL / "sequence_residue_scores.csv.gz")[
        ["chain", "position", "aa", "label"]]
    for column, path in (("h4_prob", h4), ("h0_prob", h0)):
        if not Path(path).exists():
            raise SystemExit(f"{path}: not found")
        run = pd.read_csv(path)[["chain", "position", "prob"]]
        scores = scores.merge(run.rename(columns={"prob": column}), on=["chain", "position"],
                              how="left", validate="one_to_one")
        if scores[column].isna().any():
            missing = sorted(scores.chain[scores[column].isna()].unique())
            raise SystemExit(f"{path}: labelled residues not scored in {', '.join(missing)}")
    return scores


def per_protein(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for chain, g in scores.groupby("chain", sort=True):
        h4_ap = average_precision_score(g.label, g.h4_prob)
        h0_ap = average_precision_score(g.label, g.h0_prob)
        rows.append({"chain": chain, "n_residues": len(g), "n_positives": int(g.label.sum()),
                     "prevalence": g.label.mean(), "h4_ap": h4_ap,
                     "h4_roc_auc": roc_auc_score(g.label, g.h4_prob), "h0_ap": h0_ap,
                     "delta_ap": h4_ap - h0_ap})
    return pd.DataFrame(rows)


def subset_row(frame: pd.DataFrame, condition: str, label: str) -> dict:
    quartiles = frame.h4_ap.quantile([0.25, 0.75])
    return {"condition": LABEL[condition], "subset": label, "proteins": len(frame),
            "median_AP": frame.h4_ap.median(),
            "IQR_low": quartiles[0.25], "IQR_high": quartiles[0.75],
            "median_prevalence": frame.prevalence.median(),
            "AP_above_prevalence": int((frame.h4_ap > frame.prevalence).sum()),
            "median_ROC_AUC": frame.h4_roc_auc.median(),
            "mean_delta_AP": frame.delta_ap.mean(),
            "median_delta_AP": frame.delta_ap.median(),
            "delta_AP_positive": int((frame.delta_ap > 0).sum())}


def pooled(method: str, label, prob) -> dict:
    """The metrics of one method over the pooled residues, as the common benchmark reports them."""

    called = (prob >= THRESHOLD).astype(int)
    return {"method": method, "threshold": THRESHOLD,
            "AP": average_precision_score(label, prob), "ROC_AUC": roc_auc_score(label, prob),
            "MCC": matthews_corrcoef(label, called), "F1": f1_score(label, called),
            "accuracy": accuracy_score(label, called),
            "precision": precision_score(label, called), "recall": recall_score(label, called)}


def pooled_table(scores: dict, output: Path):
    """EvoCrypto beside the published predictors, on the residues every method could score."""

    residues = pd.read_csv(EXTERNAL / "residues.csv.gz")
    rows = []
    for condition in ("structure", "sequence"):
        if condition not in scores:
            continue
        frame = residues.merge(scores[condition][["chain", "position", "h4_prob"]],
                               on=["chain", "position"], how="left", validate="one_to_one")
        if frame.h4_prob.isna().any():
            raise SystemExit(f"{LABEL[condition]}: {int(frame.h4_prob.isna().sum())} of the "
                             "table's residues not scored")
        rows.append(pooled(f"EvoCrypto, {LABEL[condition]}", frame.label, frame.h4_prob))
    rows += pd.read_csv(EXTERNAL / "scores.csv").to_dict("records")
    table = pd.DataFrame(rows)
    table.to_csv(output, index=False)
    print(f"\n{residues.chain.nunique()} proteins, {len(residues)} residues, "
          f"{int(residues.label.sum())} positive ({residues.label.mean():.2%}), "
          f"threshold {THRESHOLD}")
    for _, r in table.iterrows():
        print(f"{r.method:33} AP {r.AP:.3f}  ROC-AUC {r.ROC_AUC:.3f}  MCC {r.MCC:.3f}  "
              f"F1 {r.F1:.3f}  accuracy {r.accuracy:.3f}  precision {r.precision:.3f}  "
              f"recall {r.recall:.3f}")
    print(f"wrote {output}")


def main():
    args = parse_args()
    proteins = pd.read_csv(EXTERNAL / "proteins.csv")
    rows, tables, residues = [], {}, {}

    for condition in CONDITIONS:
        if condition == "sequence" and (args.h4_predictions or args.h0_predictions):
            if not (args.h4_predictions and args.h0_predictions):
                raise SystemExit("give both --h4_predictions and --h0_predictions")
            scores = run_scores(args.h4_predictions, args.h0_predictions)
        else:
            scores = pd.read_csv(EXTERNAL / f"{condition}_residue_scores.csv.gz")
        frame = per_protein(scores).merge(proteins, on="chain", how="left", validate="one_to_one")
        missing = sorted(set(proteins.chain) - set(frame.chain))
        if missing:
            raise SystemExit(f"{LABEL[condition]}: no scored residue for {', '.join(missing)}")
        tables[condition] = frame
        residues[condition] = scores
        rows.append(subset_row(frame, condition, "all"))
        rows.append(subset_row(frame[frame.released_after_freeze], condition,
                               "released_after_freeze"))

    table = pd.DataFrame(rows)
    table.to_csv(args.output, index=False)
    for _, r in table.iterrows():
        print(f"{r.condition:21} {r.subset:22} {int(r.proteins):>2} proteins  "
              f"median AP {r.median_AP:.3f} ({r.IQR_low:.3f}-{r.IQR_high:.3f})  "
              f"above prevalence {int(r.AP_above_prevalence)}/{int(r.proteins)}  "
              f"ROC {r.median_ROC_AUC:.3f}  mean delta AP {r.mean_delta_AP:+.4f} "
              f"(positive in {int(r.delta_AP_positive)}/{int(r.proteins)})")

    if args.per_protein_output:
        merged = proteins.merge(tables["sequence"][["chain", "n_residues", "n_positives",
                                                    "prevalence"]], on="chain")
        for condition in CONDITIONS:
            source = tables[condition].set_index("chain")
            for column in ("h4_ap", "h0_ap", "delta_ap", "h4_roc_auc"):
                merged[f"{condition}_{column}"] = merged.chain.map(source[column])
        merged.sort_values("sequence_h4_ap", ascending=False).to_csv(args.per_protein_output,
                                                                     index=False)
        print(f"wrote {args.per_protein_output}")

    if args.table_output:
        pooled_table(residues, Path(args.table_output))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
