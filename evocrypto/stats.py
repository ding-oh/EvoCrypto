"""Average precision, and the paired bootstrap over PDB entries that gives its interval.

Residues of one PDB entry are not independent, so the bootstrap resamples entries, not residues.
An entry is resampled by multiplicity rather than by gathering its rows: the multiplicities become
residue weights and average precision is computed once per replicate over the weighted ranking,
which costs one pass over the sorted scores instead of rebuilding the array.

Two predictions on the same residues are compared on the same resampled entries, so the interval is
for their difference and not for either value alone.
"""

import numpy as np
from sklearn.metrics import average_precision_score

N_BOOT = 10000
SEED = 9341


def pdb_entry(chain: str) -> str:
    """The PDB entry of a chain identifier: its first four characters, lowercased.

    Everything after them names the chain within the entry, sequence variants included, so two
    chains of one entry share a resampling unit.
    """

    text = str(chain)
    if len(text) < 4:
        raise ValueError(f"chain {chain!r}: a PDB entry id is four characters")
    return text[:4].lower()


def entry_index(chains) -> tuple[np.ndarray, np.ndarray]:
    """The distinct entries of `chains`, and each chain's index into them."""

    entries = np.array([pdb_entry(c) for c in chains])
    levels, index = np.unique(entries, return_inverse=True)
    return levels, index


def average_precision(y, prob) -> float:
    """Average precision of one prediction."""

    y = np.asarray(y)
    if y.sum() == 0:
        raise ValueError("no positive residue: average precision is undefined")
    return float(average_precision_score(y, np.asarray(prob, dtype=float)))


def _ranked(y, prob, entry_of_residue):
    """Sort by descending score and group the ties, which is what a replicate reweights."""

    prob = np.asarray(prob, dtype=float)
    order = np.argsort(-prob, kind="mergesort")
    ranked = prob[order]
    starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
    return np.asarray(y)[order], starts, np.asarray(entry_of_residue)[order]


def _weighted_ap(y_sorted, starts, weights) -> float:
    """Average precision of a ranking whose residues carry `weights`.

    Tied scores form one step, as average precision requires; a weight of zero drops a residue and
    a weight above one counts it that many times, which is how a resampled entry enters.
    """

    hits = np.add.reduceat(y_sorted * weights, starts)
    counts = np.add.reduceat(weights, starts)
    total = hits.sum()
    if total <= 0:
        return np.nan
    precision = np.cumsum(hits) / np.maximum(1, np.cumsum(counts))
    return float(np.sum(precision * hits) / total)


def entry_bootstrap(y, prob, chains, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Average precision of one prediction with its 95 % interval over resampled PDB entries."""

    levels, entry_of_chain = entry_index(chains)
    y_sorted, starts, entry_of_residue = _ranked(y, prob, entry_of_chain)
    rng = np.random.default_rng(seed)

    replicates = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, len(levels), len(levels)), minlength=len(levels))
        replicates[b] = _weighted_ap(y_sorted, starts, counts[entry_of_residue])

    low, high = np.quantile(replicates, [0.025, 0.975])
    return {"AP": average_precision(y, prob), "CI95_low": float(low), "CI95_high": float(high),
            "bootstrap_unit": "PDB entry", "n_boot": n_boot, "seed": seed,
            "entries": len(levels), "residues": len(y_sorted), "positives": int(np.sum(y))}


def paired_entry_bootstrap(y, prob_a, prob_b, chains, n_boot: int = N_BOOT,
                           seed: int = SEED) -> dict:
    """The difference in average precision between two predictions, with its 95 % interval.

    Both predictions are scored on the same resampled entries in every replicate, which is what
    makes the interval a paired one.
    """

    levels, entry_of_chain = entry_index(chains)
    ranked_a = _ranked(y, prob_a, entry_of_chain)
    ranked_b = _ranked(y, prob_b, entry_of_chain)
    rng = np.random.default_rng(seed)

    replicates = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, len(levels), len(levels)), minlength=len(levels))
        replicates[b] = (_weighted_ap(*ranked_a[:2], counts[ranked_a[2]])
                         - _weighted_ap(*ranked_b[:2], counts[ranked_b[2]]))

    low, high = np.quantile(replicates, [0.025, 0.975])
    return {"AP_a": average_precision(y, prob_a), "AP_b": average_precision(y, prob_b),
            "delta_AP": average_precision(y, prob_a) - average_precision(y, prob_b),
            "CI95_low": float(low), "CI95_high": float(high), "bootstrap_unit": "PDB entry",
            "n_boot": n_boot, "seed": seed, "entries": len(levels),
            "residues": len(y), "positives": int(np.sum(y))}
