"""Build eight independent histories from WikiText-2 raw (CC BY-SA 3.0/GFDL).

Use the test and train parquet files in Salesforce/wikitext, wikitext-2-raw-v1
at b08601e04326c79dfdd32d625aee71d232d685c3 and the Lite tokenizer.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

REVISION = "aa6cf560dbf88cac0df3ccfdef6c3a68134308d5"
TEST_BANK = "5930744dbf0bfbc461bc232919a4f85be8cc4729f41ac711d2f5954e70f60780"
FULL_BANK = "700fefc62db07444cb370b927e1a61423039bdea03dcc6704818945f6ecb6d73"
INDEX = "e80ee7ca6b6b11de48ff21f749204196b7cb68dadb64d5aff650c05a8e68e7c1"


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def assemble(test, train):
    """Preserve the first four 64K test slices exactly, then extend with disjoint train slices."""
    n = 65536
    rows = np.empty((8, 2 * n), dtype="<i4")
    rows[:4, :n] = np.asarray(test[: 4 * n], dtype="<i4").reshape(4, n)
    rows[:4, n:] = np.asarray(train[: 4 * n], dtype="<i4").reshape(4, n)
    rows[4:] = np.asarray(train[4 * n : 12 * n], dtype="<i4").reshape(4, 2 * n)
    if (
        hashlib.sha256(rows[:4, :n].tobytes()).hexdigest() != TEST_BANK
        or hashlib.sha256(rows).hexdigest() != FULL_BANK
    ):
        raise ValueError("Token slices differ from the pinned WikiText inputs")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("train", type=Path)
    args = parser.parse_args()
    import duckdb
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.checkpoint / "tokenizer.json"))
    duckdb.execute("SET threads=1")

    def encode(path, limit=None):
        text = "\n\n".join(row[0] for row in duckdb.read_parquet(str(path)).fetchall())
        return tokenizer.encode(text[:limit], add_special_tokens=False).ids

    rows = assemble(encode(args.test), encode(args.train, 5_500_000))
    with (args.checkpoint / "tokens.bin").open("xb") as f:
        rows.tofile(f)


if __name__ == "__main__":
    main()
