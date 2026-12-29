"""Encode only the deterministic synthetic held-out corpus."""

import argparse
import os

import numpy as np
import torch

from app.services.heldout import VERSION, holdout
from app.services.local_vectors import LocalVectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(8)
    encoder = LocalVectors(os.environ["LOCAL_EMBEDDING_PATH"])
    docs, queries = set(), set()
    for length in (20, 100, 1000):
        for case in holdout(length):
            queries.add(case.question)
            for turn in case.dialogue():
                docs.update(turn)

    def encode(items, query):
        items = sorted(items)
        print(len(items), "queries" if query else "documents", flush=True)
        return items, np.concatenate(
            [encoder.batch(items[i : i + 96], query) for i in range(0, len(items), 96)]
        )

    texts, vectors = encode(docs, False)
    questions, q = encode(queries, True)
    np.savez_compressed(
        args.output,
        texts=texts,
        vectors=vectors,
        questions=questions,
        q=q,
        model=encoder.model,
        version=VERSION,
    )


if __name__ == "__main__":
    main()
