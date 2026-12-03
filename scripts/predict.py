"""Per-residue cryptic-site probability for protein sequences, from a clone of this repository.

    python scripts/predict.py --fasta examples/9k00_A.fasta --output 9k00_A.csv

The same command is `evocrypto` once the package is installed; both run evocrypto/cli.py, whose
docstring holds the options.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evocrypto.cli import main        # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
