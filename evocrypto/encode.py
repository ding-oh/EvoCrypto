"""ESM3 residue representations for a query and its representative homologs, from sequence alone.

Each representative is embedded as the real protein it is: the alignment gaps are dropped, the
ungapped sequence goes to the model, and the representations are scattered back onto the alignment
columns afterwards. A gap stays masked, so the model never reads a representation for a residue the
homolog does not have.

Every row of the alignment shares the query's columns, and the query row carries no gap, so a
column is a position in the query sequence and no further mapping is needed.

The model is `esm3-sm-open-v1`, which needs its licence accepted on HuggingFace and a
`huggingface-cli login`. No coordinates are passed: the released model is the sequence-only
condition, so ESM3 sees sequence and nothing else.
"""

import torch

MODEL_NAME = "esm3-sm-open-v1"
STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
MAX_LEN = 8000
ESM_DIM = 1536


def load_esm3(device: str = "cuda"):
    """The ESM3 model in evaluation mode."""

    try:
        from esm.models.esm3 import ESM3
    except ImportError as e:
        raise ValueError("the ESM3 SDK is not installed: pip install esm, then accept the "
                         f"{MODEL_NAME} licence on HuggingFace and run huggingface-cli login") from e
    return ESM3.from_pretrained(MODEL_NAME).to(device).eval()


def sanitize(sequence: str) -> str:
    """Non-standard residues become X, which is what the tokenizer expects."""

    return "".join(c if c in STANDARD_RESIDUES else "X" for c in sequence.upper())


@torch.no_grad()
def embed_sequence(model, sequence: str, device: str = "cuda") -> torch.Tensor:
    """Per-residue representations of one sequence, as (length, dim), without the terminal tokens."""

    from esm.sdk.api import ESMProtein, SamplingConfig

    encoded = model.encode(ESMProtein(sequence=sanitize(sequence)))
    sampled = model.forward_and_sample(
        encoded, SamplingConfig(return_per_residue_embeddings=True))
    embedding = sampled.per_residue_embedding

    if embedding.shape[0] == len(sequence) + 2:
        embedding = embedding[1:-1]            # drop the beginning and end tokens
    elif embedding.shape[0] != len(sequence):
        raise ValueError(f"{embedding.shape[0]} representations for a sequence of "
                         f"{len(sequence)} residues")
    return embedding.float().cpu()


def embed_row(model, aligned: str, device: str = "cuda",
              max_len: int = MAX_LEN) -> tuple[torch.Tensor, torch.Tensor] | None:
    """One alignment row embedded and scattered back onto its columns.

    Returns (representations, mask) over the row's columns, or None if the row holds no standard
    residue at all.
    """

    columns = [i for i, c in enumerate(aligned) if c in STANDARD_RESIDUES]
    if not columns:
        return None
    sequence = "".join(aligned[i] for i in columns)
    if len(sequence) > max_len:
        raise ValueError(f"an alignment row holds {len(sequence)} residues, over max_len {max_len}")

    embedding = embed_sequence(model, sequence, device)
    out = torch.zeros(len(aligned), embedding.shape[1], dtype=embedding.dtype)
    mask = torch.zeros(len(aligned), dtype=torch.bool)
    index = torch.tensor(columns, dtype=torch.long)
    out[index] = embedding
    mask[index] = True
    return out, mask


def encode_chain(model, name: str, selection: dict, sequence: str,
                 device: str = "cuda", max_len: int = MAX_LEN) -> dict:
    """Embed every representative of one query.

    `selection` is what the homolog selection returned, with the query as its last representative.
    The result carries `embeddings` of shape (reps, length, dim) and `mask` of shape (reps, length),
    in that same order, which is what the per-residue tensors expect.
    """

    representatives = selection["representatives"]
    if not representatives:
        raise ValueError(f"{name}: the selection holds no representative")
    if selection["query_aligned"] != sequence.upper():
        raise ValueError(f"{name}: the alignment's query row of {len(selection['query_aligned'])} "
                         f"columns does not match the {len(sequence)} residues given")

    embeddings, masks, headers = [], [], []
    for rep in representatives:
        row = embed_row(model, rep["aligned"], device, max_len)
        if row is None:
            continue                  # a row of gaps and non-standard residues only
        embeddings.append(row[0])
        masks.append(row[1])
        headers.append(rep["header"])

    if not embeddings:
        raise ValueError(f"{name}: no representative could be embedded")

    return {"query_id": name,
            "sequence": sequence.upper(),
            "rep_headers": headers,
            "embeddings": torch.stack(embeddings),
            "mask": torch.stack(masks),
            "model": MODEL_NAME}
