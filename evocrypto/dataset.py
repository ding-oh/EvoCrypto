"""Turn one chain's representative embeddings into the per-residue tensors the model reads.

The encoder returns the representatives in selection order, with the query last, because that is
where the selection appends it. The model wants the query at index 0, so the rows are rolled by one
before anything else happens.

A residue is scored when the query row covers it. Each representative that is gapped at a residue is
masked there, so the number of real homolog rows varies from residue to residue; that is the normal
case the mask exists to express. A chain with fewer representatives than asked for is padded with
zero rows, which the mask marks as absent, and is rejected outright below `min_reps`: a chain with
only the query carries no homolog information at all, which is a different input rather than a
sparser one.
"""

import torch

N_REPS = 5
MIN_REPS = 2
MIN_COVERAGE = 0.0


def chain_tensors(record: dict, n_reps: int = N_REPS, min_coverage: float = MIN_COVERAGE,
                  min_reps: int = MIN_REPS) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The features, mask and query positions of the residues to score.

    `record` holds `embeddings` of shape (reps, length, dim) and `mask` of shape (reps, length),
    as the encoder returns them. The result is (features, mask, index) with features of shape
    (scored, n_reps, dim), mask of shape (scored, n_reps) where True means the representative is
    real, and index giving each row's position in the query sequence.
    """

    embeddings, mask = record["embeddings"], record["mask"]
    if embeddings.ndim != 3:
        raise ValueError(f"embeddings have shape {tuple(embeddings.shape)}, "
                         "expected (reps, length, dim)")
    reps, length, _ = embeddings.shape
    if mask.shape != (reps, length):
        raise ValueError(f"mask has shape {tuple(mask.shape)}, expected {(reps, length)}")

    # The query is the last representative; the model reads it at index 0.
    embeddings = torch.roll(embeddings, shifts=1, dims=0)
    mask = torch.roll(mask, shifts=1, dims=0)

    if reps < n_reps:
        if reps < min_reps:
            raise ValueError(f"{reps} representative(s): at least {min_reps} are needed, "
                             "the query and one homolog")
        # Padding follows the roll, so the query keeps index 0 and the zero rows land at the end.
        pad = n_reps - reps
        embeddings = torch.cat([embeddings, embeddings.new_zeros(pad, length, embeddings.shape[2])])
        mask = torch.cat([mask, mask.new_zeros(pad, length, dtype=torch.bool)])
    elif reps > n_reps:
        embeddings, mask = embeddings[:n_reps], mask[:n_reps]

    features = embeddings.permute(1, 0, 2).contiguous()
    per_residue = mask.permute(1, 0).contiguous()

    # The coverage fraction is over n_reps: padded rows count as absent, so a padded chain cannot
    # exceed reps / n_reps.
    keep = per_residue[:, 0] & (per_residue.float().mean(dim=1) >= min_coverage)
    if not bool(keep.any()):
        raise ValueError("the query row covers no residue at the required coverage")

    index = torch.nonzero(keep, as_tuple=False).squeeze(1)
    return features[keep], per_residue[keep], index
