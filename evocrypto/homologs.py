"""Choose representative homologs for one query from its UniRef50 alignment.

The query's own UniRef50 cluster is returned by MMseqs2 as the top hit, so it is pulled out
first and does not consume a representative slot; it is appended last. The remaining hits are
clustered greedily on identity, with the threshold bisected per query over [0.20, 0.98] in 12
steps so the cluster count lands at or below `n_reps - 1`; any shortfall is filled by
farthest-point selection, which adds the least similar remaining row one at a time.

Rows are already aligned to the query columns, so identity is a column-wise comparison: the
fraction of columns where neither row is a gap and both carry the same residue.
"""

import numpy as np

GAP = ord("-")
N_REPS = 5                 # the query row plus up to four representative homologs
MAX_GAP = 0.25
SELF_HIT_IDENTITY = 0.95
BISECTION_BOUNDS = (0.20, 0.98)
BISECTION_STEPS = 12


def read_a3m(path) -> list[tuple[str, str]]:
    """An A3M as [(header, aligned row), ...]; the query is row 0."""

    records, header, chunks = [], None, []
    with open(path, encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            line = line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                name = line[1:].split()
                if not name:
                    raise ValueError(f"{path}: line {number} is a header with no name")
                header, chunks = name[0], []
            elif header is None:
                raise ValueError(f"{path}: line {number} holds a sequence before the first header")
            else:
                chunks.append(line)
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def query_columns(row: str) -> str:
    """Drop the A3M insertion columns, which are lowercase, leaving the query's coordinates."""

    return "".join(c for c in row if not c.islower())


def gap_fraction(row: str) -> float:
    """The fraction of query columns this row leaves as a gap."""

    return row.count("-") / len(row) if row else 1.0


def identity(a: str, b: str) -> float:
    """Identical fraction of the columns where neither row is a gap."""

    matches = aligned = 0
    for ca, cb in zip(a, b):
        if ca == "-" or cb == "-":
            continue
        aligned += 1
        matches += ca == cb
    return matches / aligned if aligned else 0.0


def identity_matrix(rows: list[str]) -> np.ndarray:
    """All-pairs identity as an [N, N] matrix, by one matrix product per residue type.

    For a residue type, (H @ H.T)[i, j] counts the columns where rows i and j both carry it,
    so summing over the types gives the match count; (G @ G.T)[i, j] counts the columns where
    neither is a gap.
    """

    n = len(rows)
    columns = np.frombuffer("".join(rows).encode(), dtype=np.uint8).reshape(n, -1)

    non_gap = (columns != GAP).astype(np.float32)
    aligned = non_gap @ non_gap.T

    matches = np.zeros((n, n), dtype=np.float32)
    for residue in np.unique(columns):
        if residue == GAP:
            continue
        hit = (columns == residue).astype(np.float32)
        matches += hit @ hit.T

    similarity = np.divide(matches, aligned, out=np.zeros_like(matches), where=aligned > 0)
    # Floating-point error leaves the matrix very slightly asymmetric.
    return (similarity + similarity.T) / 2


def greedy_cluster(similarity: np.ndarray, min_identity: float) -> list[int]:
    """Greedy set-cover clustering in row order; returns the representative indices."""

    reps: list[int] = []
    for i in range(similarity.shape[0]):
        if not reps or similarity[i, reps].max() < min_identity:
            reps.append(i)
    return reps


def cluster_to_target(similarity: np.ndarray, n_target: int) -> list[int]:
    """Bisect the identity threshold so the cluster count lands at or below `n_target`.

    The count does not decrease as the threshold rises, which is what makes bisection valid.
    Only undershoots are kept: rows enter the clustering least-gapped first, so truncating an
    overshoot would discard exactly the most distant rows, which are the ones worth keeping.
    `farthest_point_topup` fills the remaining slots by distance instead.
    """

    lo, hi = BISECTION_BOUNDS
    best_under: list[int] = []
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2
        reps = greedy_cluster(similarity, mid)
        if len(reps) == n_target:
            return reps
        if len(reps) < n_target:
            if len(reps) > len(best_under):
                best_under = reps
            lo = mid
        else:
            hi = mid
    return best_under or list(range(min(similarity.shape[0], n_target)))


def farthest_point_topup(similarity: np.ndarray, chosen: list[int],
                         n_target: int) -> list[int]:
    """Extend `chosen` to `n_target` rows, each time adding the least similar remaining row."""

    chosen = list(chosen)
    if not chosen:
        return chosen

    # Distance to the chosen set is the highest identity to any of its members, so a lower
    # value is farther. Keeping it updated costs one column read per addition.
    closest = similarity[:, chosen].max(axis=1)
    closest[chosen] = np.inf
    while len(chosen) < n_target:
        nxt = int(closest.argmin())
        if not np.isfinite(closest[nxt]):
            break
        chosen.append(nxt)
        np.maximum(closest, similarity[:, nxt], out=closest)
        closest[nxt] = np.inf
    return chosen


def select_representatives(a3m, n_reps: int = N_REPS, max_gap: float = MAX_GAP,
                           self_hit_identity: float = SELF_HIT_IDENTITY,
                           drop_near_duplicates: bool = False) -> dict | None:
    """Select `n_reps` rows for one query, the query itself last, or None if the alignment
    holds no usable row.

    A hit is skipped when its column count differs from the query's, when its identity to the
    query reaches `self_hit_identity` (the first such row is the query's own cluster; with
    `drop_near_duplicates` every later one is dropped as well), or when its gap fraction reaches
    `max_gap`.
    """

    records = read_a3m(a3m) if not isinstance(a3m, list) else a3m
    if len(records) < 2:
        return None
    if not 2 <= n_reps:
        raise ValueError(f"n_reps {n_reps}: at least 2, the query and one homolog")

    query_header, query_row = records[0]
    query = query_columns(query_row)

    hits: list[tuple[str, str]] = []
    self_hit = None
    n_near_duplicates = 0

    for header, row in records[1:]:
        columns = query_columns(row)
        if len(columns) != len(query):
            continue
        if self_hit is None or drop_near_duplicates:
            if identity(query, columns) >= self_hit_identity:
                if self_hit is None:
                    self_hit = (header, columns)
                else:
                    n_near_duplicates += 1
                continue
        if gap_fraction(columns) >= max_gap:
            continue
        hits.append((header, columns))

    if not hits and self_hit is None:
        return None

    chosen: list[tuple[str, str]] = []
    n_cluster = n_reps - 1                 # the query is appended below and always has a slot
    if hits and n_cluster > 0:
        # Seed the clustering with the least-gapped rows; greedy_cluster respects input order.
        hits.sort(key=lambda hit: gap_fraction(hit[1]))
        similarity = identity_matrix([row for _, row in hits])
        reps = cluster_to_target(similarity, n_cluster)
        if len(reps) < n_cluster:
            reps = farthest_point_topup(similarity, reps, n_cluster)
        chosen = [hits[i] for i in reps]

    chosen.append((query_header, query))
    return {
        "query_header": query_header,
        "query_aligned": query,
        "n_hits": len(hits) + 1,
        "has_self_hit": self_hit is not None,
        "n_near_duplicates_dropped": n_near_duplicates,
        "representatives": [
            {"header": header, "aligned": aligned, "gap_fraction": gap_fraction(aligned),
             "is_self_hit": self_hit is not None and i == len(chosen) - 1}
            for i, (header, aligned) in enumerate(chosen)
        ],
    }
