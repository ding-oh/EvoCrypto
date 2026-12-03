"""Per-residue cryptic-site probability for protein sequences.

    import evocrypto
    table = evocrypto.predict("MKTAYIAKQRQISFVKSHFSRQ")

`predict` returns a pandas DataFrame with one row per scored residue: chain, position (from 0),
aa, prob. The command line of the same thing is `evocrypto --help`.
"""

__all__ = ["available_models", "predict"]
__version__ = "1.0.2"


def __getattr__(name):
    # Imported on use, so that `from evocrypto.stats import average_precision` does not load ESM3.
    if name in __all__:
        from evocrypto import cli
        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted([*__all__, "__version__"])
