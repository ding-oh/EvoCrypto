"""Per-residue cryptic-site probability for protein sequences.

    evocrypto --fasta examples/9k00_A.fasta --output 9k00_A.csv

Searches UniRef50 with MMseqs2, selects representative homologs, encodes the query and each
homolog with ESM3 from sequence alone, and averages the probabilities of the four fold models.
A FASTA may hold any number of sequences; ESM3 and the models are loaded once, and a sequence that
occurs under several names is computed once. Writes a CSV with one row per scored residue: chain,
position (from 0), aa, prob.

--model picks the trained model: `sequence_h4`, the default, reads the query with four
representative homologs, and `sequence_h0` the query alone. A directory of fold checkpoints also
works. The number each model was trained with is in its model.json.

--a3m takes the alignment from a file instead of searching, for a machine that holds no UniRef50.
The representative selection then runs on those rows exactly as it does on a search result, so the
alignment decides which homologs the model reads: another search tool, or another database, gives
another set of representatives and therefore other probabilities than the reported ones.

--features_dir keeps each sequence's representations, so scoring the same sequences with the other
model skips the search and ESM3.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import pandas as pd
import torch

from evocrypto.checkpoint import ensemble_probabilities, load_ensemble, model_homologs
from evocrypto.dataset import chain_tensors
from evocrypto.encode import encode_chain, load_esm3, sanitize
from evocrypto.homologs import select_representatives
from evocrypto.msa import read_fasta, search_uniref50

PACKAGE = Path(__file__).resolve().parent
MODELS = PACKAGE / "checkpoints"
UNIREF50 = Path("data/uniref50/uniref50_gpu_db")
SELECTED = 4        # homologs in the representative selection


class Fatal(RuntimeError):
    """A failure that no other sequence would avoid, so the run stops."""


def default_uniref50() -> str:
    """$EVOCRYPTO_UNIREF50, else the database of the clone the package runs from, else the
    same path under the current directory."""

    if os.environ.get("EVOCRYPTO_UNIREF50"):
        return os.environ["EVOCRYPTO_UNIREF50"]
    clone = PACKAGE.parent / UNIREF50
    return str(clone if Path(f"{clone}.dbtype").exists() else UNIREF50)


def available_models() -> list[str]:
    """The names of the models that ship with the package."""

    return sorted(p.name for p in MODELS.iterdir() if (p / "model.json").exists())


def model_directory(model: str) -> Path:
    """The directory of `model`, which is a shipped name or a path."""

    shipped = MODELS / model
    if (shipped / "model.json").exists():
        return shipped
    path = Path(model)
    if (path / "model.json").exists():
        return path
    raise ValueError(f"{model}: not one of {', '.join(available_models())}, and not a directory "
                     "of fold checkpoints")


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="evocrypto", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fasta", help="FASTA with one or more protein sequences")
    p.add_argument("--sequence", help="one sequence, instead of --fasta")
    p.add_argument("--name", default="query", help="name of the --sequence")
    p.add_argument("--model", default="sequence_h4",
                   help=f"{' or '.join(available_models())}, or a directory with the four fold "
                        "checkpoints and model.json of one model")
    p.add_argument("--uniref_db", default=default_uniref50(),
                   help="MMseqs2 UniRef50 database; defaults to $EVOCRYPTO_UNIREF50, else to "
                        f"{UNIREF50} in the clone, else under the current directory")
    p.add_argument("--a3m", default=None,
                   help="alignment to select the representatives from, instead of searching: one "
                        "A3M for a single sequence, or a directory holding <name>.a3m per sequence")
    p.add_argument("--max_gap", type=float, default=0.25,
                   help="drop hits whose gap fraction over the query columns reaches this")
    p.add_argument("--self_hit_identity", type=float, default=0.95,
                   help="identity at which a hit counts as the query itself")
    p.add_argument("--drop_near_duplicates", action="store_true",
                   help="remove every hit at or above --self_hit_identity; by default only the "
                        "first, the query's own cluster, is removed, as in training")
    p.add_argument("--features_dir", default=None,
                   help="keep each sequence's representations here and reuse them on later runs "
                        "with the same alignment source, device type and selection settings")
    p.add_argument("--threads", type=int, default=8, help="MMseqs2 threads")
    p.add_argument("--device", default="cuda",
                   help="cuda or cpu; with cpu the search also runs on the CPU, and the "
                        "probabilities can differ slightly from those of a GPU")
    p.add_argument("--work_dir", default=None, help="search files are kept here when it is given")
    p.add_argument("--output", required=True, help="CSV: chain, position, aa, prob")
    return p.parse_args(argv)


def digest(path: Path) -> str:
    """A short content digest, so a cached record is reused only for the same alignment."""

    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:20]


class Representations:
    """Search, select and encode one sequence, or read it back from --features_dir."""

    def __init__(self, args):
        self.args = args
        self.selection = {"max_gap": args.max_gap, "self_hit_identity": args.self_hit_identity,
                          "drop_near_duplicates": args.drop_near_duplicates}
        self.a3m_dir = None
        if args.a3m:
            path = Path(args.a3m)
            if not path.exists():
                raise ValueError(f"{path}: no such alignment")
            if path.is_dir():
                self.a3m_dir = path
        self.cache = Path(args.features_dir) if args.features_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        if args.work_dir:
            Path(args.work_dir).mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix="evocrypto_", dir=args.work_dir))
        self.esm3 = None

    @property
    def searches(self) -> bool:
        return self.args.a3m is None

    def alignment(self, name: str) -> Path:
        """The A3M given for `name`, when --a3m is used."""

        if self.a3m_dir is None:
            return Path(self.args.a3m)
        path = self.a3m_dir / f"{name}.a3m"
        if not path.exists():
            raise ValueError(f"{self.a3m_dir}: no {name}.a3m")
        return path

    def options(self, name: str) -> dict:
        """What the representations of `name` depend on, which keys the cache."""

        if self.searches:
            source = {"database": str(Path(self.args.uniref_db).resolve()),
                      "gpu_search": not self.args.device.startswith("cpu")}
        else:
            source = {"a3m": digest(self.alignment(name)),
                      "gpu": not self.args.device.startswith("cpu")}
        return {**source, **self.selection}

    def path(self, name: str, sequence: str) -> Path | None:
        """The cache file of a sequence under the current alignment and selection settings."""

        if self.cache is None:
            return None
        key = f"{sequence}|{json.dumps(self.options(name), sort_keys=True)}"
        return self.cache / f"{hashlib.sha256(key.encode()).hexdigest()[:20]}.pt"

    def cached(self, name: str, sequence: str) -> bool:
        # A sequence whose alignment is missing counts as not cached, so the loop reports it
        # against its own name rather than stopping the run here.
        try:
            path = self.path(name, sequence)
        except (ValueError, OSError):
            return False
        return path is not None and path.exists()

    def load_esm3(self):
        if self.esm3 is None:
            try:
                self.esm3 = load_esm3(self.args.device)
            except Exception as e:
                raise Fatal(f"ESM3 could not be loaded: {e}") from e

    def get(self, name: str, sequence: str) -> dict:
        path = self.path(name, sequence)
        if path is not None and path.exists():
            record = torch.load(path, weights_only=True)
            if record["sequence"] != sequence or record["options"] != self.options(name):
                raise ValueError(f"{path} was made for another sequence or other settings")
            return record
        record = self.encode(name, sequence)
        if path is not None:
            # The representations are kept only if they can be written; the sequence is scored
            # either way.
            part = path.with_name(f"{path.name}.{os.getpid()}.part")
            try:
                torch.save(record, part)
                os.replace(part, path)
            except (OSError, RuntimeError) as e:
                part.unlink(missing_ok=True)
                print(f"  {name}: representations not kept in {self.cache}: {e}", flush=True)
        return record

    def encode(self, name: str, sequence: str) -> dict:
        a = self.args
        work = Path(tempfile.mkdtemp(prefix="query_", dir=self.work)) if self.searches else None
        try:
            a3m = (self.alignment(name) if not self.searches else
                   search_uniref50(sequence, Path(a.uniref_db), work, name, threads=a.threads,
                                   gpu=not a.device.startswith("cpu")))
            selection = select_representatives(a3m, max_gap=a.max_gap,
                                               self_hit_identity=a.self_hit_identity,
                                               drop_near_duplicates=a.drop_near_duplicates)
            if selection is None:
                raise ValueError("the alignment holds no usable homolog row")
            if not self.searches:
                # A given alignment carries the query's own letters; the search writes them as
                # the X that the sequence is compared in.
                query = sanitize(selection["query_aligned"])
                if len(query) != len(sequence):
                    raise ValueError(f"the alignment's query row has {len(query)} columns and the "
                                     f"sequence {len(sequence)} residues")
                if query != sequence:
                    k = next(i for i, (x, y) in enumerate(zip(query, sequence)) if x != y)
                    raise ValueError(f"the alignment's query row differs from the sequence at "
                                     f"residue {k + 1}: {query[k]} in the alignment, {sequence[k]} in the "
                                     "sequence")
                selection["query_aligned"] = query
            self.load_esm3()
            record = encode_chain(self.esm3, name, selection, sequence, a.device)
        finally:
            if work is not None and not a.work_dir:
                shutil.rmtree(work, ignore_errors=True)
        record["options"] = self.options(name)
        return record

    def close(self):
        if not self.args.work_dir:
            shutil.rmtree(self.work, ignore_errors=True)


def read_input(args) -> list[tuple[str, str]]:
    if (args.fasta is None) == (args.sequence is None):
        raise ValueError("give either --fasta or --sequence")
    records = (read_fasta(Path(args.fasta)) if args.fasta
               else [(args.name, args.sequence.strip().upper())])
    cleaned = []
    for name, sequence in records:
        sequence = sequence.rstrip("*")
        if not sequence.isalpha():
            raise ValueError(f"{name}: the sequence must be letters only")
        cleaned.append((name, sequence))
    return cleaned


def score(args) -> tuple[pd.DataFrame, list[str]]:
    """The probabilities of every sequence `args` names, and the names that were not scored."""

    records = read_input(args)
    directory = model_directory(args.model)
    homologs = model_homologs(directory)

    # Non-standard letters become X for the search, as the alignment would write them; ESM3 reads
    # the standard residues, so only those are scored. One sequence is computed once, whatever
    # its names, unless each name brings its own alignment.
    names_of: dict[str, list[tuple[str, str]]] = {}
    for name, sequence in records:
        key = sanitize(sequence) if args.a3m is None else f"{name}\0{sanitize(sequence)}"
        names_of.setdefault(key, []).append((name, sequence))

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("no CUDA device here; run with --device cpu")
    if args.a3m and len(records) > 1 and Path(args.a3m).is_file():
        raise ValueError(f"{args.a3m} is one alignment and {len(records)} sequences were given; "
                         "pass a directory holding <name>.a3m per sequence")

    reps = Representations(args)
    frames, failed = [], []
    try:
        uncached = any(not reps.cached(named[0][0], sanitize(named[0][1]))
                       for named in names_of.values())
        if uncached and reps.searches:
            if shutil.which("mmseqs") is None:
                raise Fatal("mmseqs not on PATH; it retrieves the homologs, "
                            "or give --a3m an alignment")
            if not Path(f"{args.uniref_db}.dbtype").exists():
                raise Fatal(f"{Path(args.uniref_db).resolve()}: no MMseqs2 database there; point "
                            "--uniref_db or $EVOCRYPTO_UNIREF50 at it")
        models = load_ensemble(directory, args.device)
        if uncached:
            reps.load_esm3()

        for i, named in enumerate(names_of.values(), 1):
            name, query = named[0][0], sanitize(named[0][1])
            label = name + (f" (+{len(named) - 1} of the same sequence)" if len(named) > 1 else "")
            t0 = time.time()
            try:
                record = reps.get(name, query)
                feats, mask, index = chain_tensors(record, n_reps=1 + SELECTED, min_reps=2)
                index, prob = ensemble_probabilities(models, feats, mask, index,
                                                     homologs=homologs, device=args.device)
            except Fatal:
                raise
            except Exception as e:
                failed += [n for n, _ in named]
                print(f"[{i}/{len(names_of)}] {label}: not scored, {type(e).__name__}: {e}",
                      flush=True)
                continue
            for n, sequence in named:
                frames.append(pd.DataFrame({"chain": n, "position": index,
                                            "aa": [sequence[j] for j in index],
                                            "prob": prob.round(6)}))
            print(f"[{i}/{len(names_of)}] {label}: {len(index)} of {len(query)} residues scored, "
                  f"{time.time() - t0:.0f} s", flush=True)
    finally:
        reps.close()

    if not frames:
        raise ValueError("no sequence was scored")
    return pd.concat(frames, ignore_index=True), failed


def predict(sequence: str | None = None, name: str = "query", fasta=None, a3m=None,
            model: str = "sequence_h4", device: str | None = None, **options) -> pd.DataFrame:
    """Score one sequence or a FASTA and return the table.

        evocrypto.predict("MKTAYIAKQRQISFVKSHFSRQ", a3m="query.a3m")
        evocrypto.predict(fasta="proteins.fasta")

    `device` defaults to cuda where one is available. Any other option of the command line may be
    given by keyword. A sequence that cannot be scored is named in a warning and in
    `table.attrs["not_scored"]`, and the others are returned. Input that cannot be used raises
    ValueError; a missing mmseqs, database or ESM3 raises RuntimeError.
    """

    if (sequence is None) == (fasta is None):
        raise ValueError("give either a sequence or a fasta")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    argv = ["--output", os.devnull, "--model", model, "--device", device]
    argv += ["--fasta", str(fasta)] if fasta else ["--sequence", sequence, "--name", name]
    if a3m:
        argv += ["--a3m", str(a3m)]
    args = parse_args(argv)
    for key, value in options.items():
        if key == "output":
            raise ValueError("output: predict returns the table; write it with table.to_csv")
        if not hasattr(args, key):
            raise ValueError(f"{key}: not an option of evocrypto.predict")
        setattr(args, key, value)

    table, failed = score(args)
    table.attrs["not_scored"] = failed
    if failed:
        warnings.warn(f"not scored: {', '.join(failed)}", stacklevel=2)
    return table


def run(args):
    # The input is read before anything else, so a problem with it is what gets reported.
    read_input(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    table, failed = score(args)
    table.to_csv(output, index=False)
    print(f"wrote {output}: {table.chain.nunique()} sequence(s) scored")
    if failed:
        raise SystemExit(f"not scored: {', '.join(failed)}")


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except Fatal as e:
        raise SystemExit(f"error: {e}") from None
    except (ValueError, OSError) as e:
        # Every module raises ValueError naming the value it objected to; the entry point is
        # where that becomes one line rather than a traceback.
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    sys.exit(main())
