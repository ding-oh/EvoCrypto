"""Held-out performance at each homolog depth, for both conditions.

    python analysis/depth.py --output depth.csv

Reads the stored per-residue predictions in data/predictions and reports, for the sequence-only and
structure-conditioned models at every homolog depth, average precision and the area under the ROC
curve as means over seeds 0, 1 and 3, and the difference in average precision from the no-homolog
model.
The 95% interval of that difference is a paired bootstrap over PDB entries on seed 0, at 10,000
resamples; the eight intervals take about twenty minutes, and --bootstrap 0 skips them.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evocrypto.stats import N_BOOT, SEED, paired_entry_bootstrap   # noqa: E402

PREDICTIONS = ROOT / "data/predictions"
CONDITIONS = ("structure", "sequence")
LABEL = {"structure": "structure-conditioned", "sequence": "sequence-only"}
DEPTHS = (0, 1, 2, 4, 8)
SEEDS = (0, 1, 3)
INTERVAL_SEED = 0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions_dir", default=str(PREDICTIONS),
                   help="directory of the stored per-residue predictions")
    p.add_argument("--bootstrap", type=int, default=N_BOOT,
                   help="resamples for the intervals; 0 skips them")
    p.add_argument("--bootstrap_seed", type=int, default=SEED, help="resampling seed")
    p.add_argument("--output", required=True, help="CSV of the table")
    return p.parse_args()


def read(directory: Path, condition: str, depth: int, seed: int) -> pd.DataFrame:
    path = directory / f"{condition}_h{depth}_seed{seed}.csv.gz"
    if not path.exists():
        raise SystemExit(f"{path}: not found")
    return pd.read_csv(path).sort_values(["chain", "position"], kind="stable",
                                         ignore_index=True)


def main():
    args = parse_args()
    directory = Path(args.predictions_dir)
    rows = []

    for condition in CONDITIONS:
        frames = {(depth, seed): read(directory, condition, depth, seed)
                  for depth in DEPTHS for seed in SEEDS}
        reference = frames[0, INTERVAL_SEED]
        for (depth, seed), frame in frames.items():
            if not (frame.chain.equals(reference.chain)
                    and frame.position.equals(reference.position)):
                raise SystemExit(f"{LABEL[condition]} H{depth} seed {seed}: not the same residues "
                                 "as H0")

        ap0 = None
        for depth in DEPTHS:
            runs = [frames[depth, seed] for seed in SEEDS]
            ap = sum(average_precision_score(f.label, f.prob) for f in runs) / len(SEEDS)
            roc = sum(roc_auc_score(f.label, f.prob) for f in runs) / len(SEEDS)
            row = {"condition": LABEL[condition], "homologs": depth, "residues": len(reference),
                   "AP": ap, "ROC_AUC": roc}
            if depth == 0:
                ap0 = ap
            else:
                row["delta_AP"] = ap - ap0
                if args.bootstrap:
                    interval = paired_entry_bootstrap(reference.label.values,
                                                      frames[depth, INTERVAL_SEED].prob.values,
                                                      reference.prob.values,
                                                      reference.chain.values,
                                                      n_boot=args.bootstrap,
                                                      seed=args.bootstrap_seed)
                    row["CI95_low"] = interval["CI95_low"]
                    row["CI95_high"] = interval["CI95_high"]
            rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(args.output, index=False)
    for _, r in table.iterrows():
        line = f"{r.condition:21} H{int(r.homologs)}  AP {r.AP:.3f}  ROC-AUC {r.ROC_AUC:.3f}"
        if r.homologs:
            line += f"  delta AP {r.delta_AP:+.3f}"
            if "CI95_low" in table and pd.notna(r.CI95_low):
                line += f" [{r.CI95_low:+.3f}, {r.CI95_high:+.3f}]"
        print(line)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
