"""Per-residue classifier over query-homolog pair representations.

One residue is classified from the stack of representative embeddings covering it. The homolog axis
is not reduced to statistics first: each (query, homolog) pair becomes a relationship vector, the
vectors are treated as an unordered set that attends to itself, and the query then chooses what to
pool from it.

The pair vector is relational only, `p = MLP([h, q - h, |q - h|, q * h])`, with no raw query term. A
raw query term is identical in every pair, so it would let the set carry query-only signal and the
classifier could ignore the family. The query enters twice instead: as the Query of the pooling
attention, and in the classifier input at the end.

Homolog order comes from the alignment search, not from biology, so the output must not depend on
it. Nothing on that axis carries a position: one shared MLP builds every pair, self-attention is
permutation-equivariant, and the pooling collapses the axis with weights that travel with their
tokens.

Shapes: `x` is (batch, n_reps, esm_dim) with row 0 the query; `mask` is (batch, n_reps) and True
means the representative is real. The output is a logit, so it pairs with `BCEWithLogitsLoss`.
"""

import torch
import torch.nn as nn

ESM_DIM = 1536               # esm3-sm-open-v1 residue representations


class SetAttentionBlock(nn.Module):
    """A pre-norm transformer encoder block over an unordered set.

    Pre-norm keeps gradients well behaved without a warmup schedule. There is no positional
    encoding: the input is a set, not a sequence.
    """

    def __init__(self, hidden_dim: int, num_heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.norm_attn = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout,
                                          batch_first=True)
        self.drop_attn = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(nn.Linear(hidden_dim, ff_dim), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ff_dim, hidden_dim))
        self.drop_ff = nn.Dropout(dropout)

    def forward(self, p, key_padding_mask=None):
        """(batch, n, hidden) to (batch, n, hidden). `key_padding_mask` is True where to ignore."""

        h = self.norm_attn(p)
        attended, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        p = p + self.drop_attn(attended)
        return p + self.drop_ff(self.ff(self.norm_ff(p)))


class PairwiseSetTransformer(nn.Module):
    """Per-residue cryptic-site classifier.

    `esm_dim` is the width of the input embeddings, `hidden_dim` the working width of the
    projections, pairs and attention, `num_heads` the heads in both the set blocks and the pooling,
    `num_set_layers` how many blocks are stacked, `ff_dim` the feed-forward width inside a block,
    `fc_hidden1` and `fc_hidden2` the two widths of the classification head, and `dropout` applies
    in the projections, the pair MLP, the blocks and the head.
    """

    def __init__(self, esm_dim: int = ESM_DIM, hidden_dim: int = 128, num_heads: int = 4,
                 num_set_layers: int = 1, ff_dim: int = 128, fc_hidden1: int = 128,
                 fc_hidden2: int = 64, dropout: float = 0.4334):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError(f"hidden_dim {hidden_dim} is not divisible by num_heads {num_heads}")
        self.hidden_dim = hidden_dim

        # The query is the residue being classified and the homologs are its context, so the two
        # roles get their own projection rather than sharing one transform.
        self.proj_query = nn.Sequential(nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                        nn.GELU(), nn.Dropout(dropout))
        self.proj_homolog = nn.Sequential(nn.Linear(esm_dim, hidden_dim), nn.LayerNorm(hidden_dim),
                                          nn.GELU(), nn.Dropout(dropout))

        # One shared MLP over every pair, which is what makes the homolog index meaningless:
        # swapping two homologs swaps two identical computations.
        self.pair_mlp = nn.Sequential(nn.Linear(4 * hidden_dim, hidden_dim),
                                      nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden_dim, hidden_dim))

        self.set_blocks = nn.ModuleList([SetAttentionBlock(hidden_dim, num_heads, ff_dim, dropout)
                                         for _ in range(num_set_layers)])
        self.norm_context = nn.LayerNorm(hidden_dim)
        self.query_pool_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout,
                                                     batch_first=True)

        # Residues with no valid homolog get this learned vector rather than zeros, so that "no
        # family information" is a state the head can recognise and cannot be confused with a
        # context that happens to be zero.
        self.no_homolog_context = nn.Parameter(torch.zeros(hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(4 * hidden_dim, fc_hidden1), nn.LayerNorm(fc_hidden1), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden1, fc_hidden2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(fc_hidden2, 1))

    def forward(self, x, mask=None, return_attention: bool = False):
        """(batch, n_reps, esm_dim) to a (batch, 1) logit.

        `mask` is True where a representative is real, the convention used throughout. PyTorch
        attention takes the opposite one, where True means ignore the key, so it is inverted here
        and only the inverted form goes down. With `mask=None` every representative counts.
        """

        batch, n_reps, _ = x.shape
        n_homologs = n_reps - 1
        query_raw, homolog_raw = x[:, 0, :], x[:, 1:, :]
        homolog_mask = (torch.ones(batch, n_homologs, dtype=torch.bool, device=x.device)
                        if mask is None else mask[:, 1:].bool())

        q = self.proj_query(query_raw)
        h = self.proj_homolog(homolog_raw)

        q_expand = q.unsqueeze(1).expand(-1, n_homologs, -1)
        p = self.pair_mlp(torch.cat([h, q_expand - h, (q_expand - h).abs(), q_expand * h], dim=-1))

        # Invalid pairs are built anyway, which is cheaper than gathering, so they are zeroed to
        # keep them out of the residual paths; the attention masks are what actually excludes them.
        valid = homolog_mask.unsqueeze(-1).to(p.dtype)
        p = p * valid

        # A residue with no valid homolog would mask every key, and a softmax over an all-masked
        # row is 0/0. Such rows are given an all-valid mask so the attention stays finite, and
        # their result is replaced below by the learned fallback.
        has_any = homolog_mask.any(dim=1, keepdim=True)
        key_padding_mask = ~(homolog_mask | ~has_any)

        for block in self.set_blocks:
            p = block(p, key_padding_mask=key_padding_mask)
            p = p * valid          # a masked position still moves through its own residual branch
        p_context = self.norm_context(p)

        # Query-conditioned pooling: the query is the Query and the pair set is Key and Value, so
        # this is where the model decides which relationships matter for this residue.
        z, attention = self.query_pool_attn(q.unsqueeze(1), p_context, p_context,
                                            key_padding_mask=key_padding_mask,
                                            need_weights=True, average_attn_weights=True)
        z, attention = z.squeeze(1), attention.squeeze(1)
        z = torch.where(has_any, z, self.no_homolog_context.expand_as(z))
        attention = attention * has_any.to(attention.dtype)

        # The only place the raw query enters as itself; the pair tokens carry relations only.
        logits = self.head(torch.cat([q, z, q - z, q * z], dim=-1))
        return (logits, attention) if return_attention else logits


def count_parameters(model: nn.Module) -> int:
    """Trainable parameters of `model`."""

    return sum(p.numel() for p in model.parameters() if p.requires_grad)
