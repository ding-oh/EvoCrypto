"""MMseqs2 search of one query sequence against UniRef50, and the A3M alignment it yields.

The search runs at sensitivity 7.0 with an E-value of 1e-3, keeps at most 10,000 hits and makes a
single iteration. Iterative profile search has no GPU path, so a GPU search is held to one
iteration; `gpu=False` with `num_iterations` above 1 runs the profile search on the CPU instead.

Insertion columns are dropped from the alignment by `--msa-format-mode 5`, so every row of the
A3M is aligned to the query columns and row 0 is the query itself.
"""

import shutil
import subprocess
from pathlib import Path

SENSITIVITY = 7.0
EVALUE = 1e-3
MAX_SEQS = 10000
NUM_ITERATIONS = 1
MSA_FORMAT_MODE = 5          # query columns only: insertions removed


def mmseqs_binary() -> str:
    """The mmseqs executable on PATH."""

    binary = shutil.which("mmseqs")
    if binary is None:
        raise ValueError("mmseqs not found on PATH")
    return binary


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Every (name, sequence) of a FASTA, in file order; names must be unique."""

    records, name, letters = [], None, []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(letters)))
            name, letters = (line[1:].split() or [f"record{len(records) + 1}"])[0], []
        elif line.strip():
            if name is None:
                raise ValueError(f"{path}: sequence before the first header")
            letters.append(line.strip().upper())
    if name is not None:
        records.append((name, "".join(letters)))
    if not records:
        raise ValueError(f"{path}: no sequence found")
    for name, sequence in records:
        if not sequence:
            raise ValueError(f"{path}: {name} has no sequence")
    names = [name for name, _ in records]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"{path}: names used more than once: {', '.join(repeated)}")
    return records


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _remove_db(db_path: Path) -> None:
    """Drop an existing database, so a rerun does not read stale entries."""

    if Path(f"{db_path}.dbtype").exists():
        _run([mmseqs_binary(), "rmdb", str(db_path)])


def search_uniref50(sequence: str, uniref_db: Path, work_dir: Path, name: str = "query",
                    threads: int = 8, sensitivity: float = SENSITIVITY, evalue: float = EVALUE,
                    max_seqs: int = MAX_SEQS, num_iterations: int = NUM_ITERATIONS,
                    gpu: bool = True) -> Path:
    """Search `sequence` against `uniref_db` and return the A3M alignment written under `work_dir`.

    `uniref_db` is an MMseqs2 database; GPU search needs the padded layout that
    `mmseqs makepaddedseqdb` writes.
    """

    if not sequence or not sequence.isalpha():
        raise ValueError(f"query sequence {sequence[:20]!r}: letters only")
    if not Path(f"{uniref_db}.dbtype").exists():
        raise ValueError(f"{uniref_db}: not an mmseqs database")
    if gpu and num_iterations > 1:
        raise ValueError(f"num_iterations {num_iterations} with gpu=True: "
                         "iterative profile search has no GPU path")

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    fasta, query_db = work / "query.fasta", work / "querydb"
    result_db, msa_db, flat = work / "result", work / "msa", work / "msa_flat"
    fasta.write_text(f">{name}\n{sequence}\n")

    for db in (query_db, result_db, msa_db):
        _remove_db(db)
    if flat.exists():
        shutil.rmtree(flat)

    binary = mmseqs_binary()
    _run([binary, "createdb", str(fasta), str(query_db)])

    command = [binary, "search", str(query_db), str(uniref_db), str(result_db), str(work / "tmp"),
               "-s", str(sensitivity), "--num-iterations", str(num_iterations),
               "-e", str(evalue), "--max-seqs", str(max_seqs),
               "--threads", str(threads), "--db-load-mode", "0"]
    if gpu:
        command += ["--gpu", "1"]
    _run(command)

    _run([binary, "result2msa", str(query_db), str(uniref_db), str(result_db), str(msa_db),
          "--msa-format-mode", str(MSA_FORMAT_MODE), "--threads", str(threads)])
    _run([binary, "unpackdb", str(msa_db), str(flat),
          "--unpack-suffix", ".a3m", "--unpack-name-mode", "0"])

    a3m = flat / "0.a3m"
    if not a3m.exists():
        raise ValueError(f"{a3m}: mmseqs wrote no alignment for {name}")
    return a3m
