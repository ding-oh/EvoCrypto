"""Load the four fold models of one trained ensemble.

A checkpoint holds the state dictionary, the decision threshold it was tested at, and the keyword
arguments the model was built with, so the architecture comes from the file rather than from a
default that could drift away from it.
"""

import json
from pathlib import Path

import torch

from evocrypto.model import PairwiseSetTransformer

N_FOLDS = 4


def load_checkpoint(path: Path, device: str = "cuda") -> tuple[PairwiseSetTransformer, float]:
    """One fold model in evaluation mode, and the threshold stored beside it."""

    stored = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(stored, (list, tuple)) or len(stored) != 3:
        raise ValueError(f"{path}: expected [state, threshold, kwargs], found {type(stored)}")
    state, threshold, kwargs = stored

    kwargs = dict(kwargs)
    kwargs.pop("gate", None)              # a stored option the constructor does not take

    model = PairwiseSetTransformer(**kwargs)
    model.load_state_dict(state)          # strict: a shape or name mismatch raises here
    model.to(device).eval()
    return model, float(threshold)


def load_ensemble(models_dir: Path, device: str = "cuda") -> list[PairwiseSetTransformer]:
    """The four fold models of `models_dir`, in fold order.

    A directory holds one checkpoint per fold, named with the fold index last.
    """

    directory = Path(models_dir)
    if not directory.is_dir():
        raise ValueError(f"{directory}: not a directory of fold checkpoints")

    found = sorted(directory.glob("*.pth"))
    if len(found) != N_FOLDS:
        raise ValueError(f"{directory}: {len(found)} checkpoint(s), expected {N_FOLDS}")

    models = []
    thresholds = set()
    for path in found:
        model, threshold = load_checkpoint(path, device)
        models.append(model)
        thresholds.add(threshold)
    if len(thresholds) > 1:
        raise ValueError(f"{directory}: folds disagree on the threshold: {sorted(thresholds)}")
    return models


def model_homologs(directory) -> int:
    """How many homologs the model in `directory` was trained with, from its model.json."""

    path = Path(directory) / "model.json"
    if not path.exists():
        raise ValueError(f"{path}: not found; it records the model's homolog count")
    homologs = json.loads(path.read_text()).get("homologs")
    if homologs not in (0, 4):
        raise ValueError(f"{path}: homologs {homologs!r}, expected 0 or 4")
    return homologs


def ensemble_probabilities(models, feats, mask, index, homologs: int = 4, device: str = "cuda",
                           batch_size: int = 4096):
    """Mean of the fold probabilities for every residue of one chain.

    `feats` is (residues, rows, esm_dim) with the query in row 0, and `mask` is (residues, rows)
    with True where a representative covers that residue. `index` holds the query positions the
    rows belong to, and is returned unchanged so a caller can line the probabilities up with its
    sequence. Only the first `homologs` homolog rows are read, as the model was trained: the
    no-homolog model reads the query row alone.
    """

    import numpy as np

    if feats.ndim != 3:
        raise ValueError(f"feats has shape {tuple(feats.shape)}, expected (residues, rows, dim)")
    if mask.shape != feats.shape[:2]:
        raise ValueError(f"mask has shape {tuple(mask.shape)}, expected {tuple(feats.shape[:2])}")
    if not 0 <= homologs <= feats.shape[1] - 1:
        raise ValueError(f"homologs {homologs}: the features hold {feats.shape[1] - 1} homolog rows")

    mask = mask.clone()
    mask[:, 1 + homologs:] = False
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(feats), batch_size):
            x = feats[start:start + batch_size].to(device).float()
            m = mask[start:start + batch_size].to(device)
            folds = torch.stack([torch.sigmoid(model(x, m).squeeze(-1)) for model in models])
            probabilities.append(folds.mean(0).cpu())
    return index, np.asarray(torch.cat(probabilities), dtype=float)
