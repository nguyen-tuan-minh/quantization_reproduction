"""Sample calibration windows from a joined corpus of C4 documents."""

import random
from typing import Optional

from . import sample_joined_windows


def sample_c4_windows(
    tokenizer,
    count: int,
    seed: int = 0,
    *,
    shard: str = "hf://datasets/allenai/c4/en/c4-train.00001-of-01024.json.gz",
    sequence_length: int = 2048,
    corpus_documents: Optional[int] = 1024,
):
    """Sample fixed-length token windows from a C4 training shard.

    When `corpus_documents` is None, use every document in shard order.
    Otherwise, use `seed` to select up to that many documents without replacement.
    Join the selected texts with two newlines and tokenize the result once.

    Draw `count` start offsets with replacement from the joined token stream
    and take `sequence_length` tokens at each offset. A window may span document
    boundaries, and two windows may overlap or start at the same offset.

    Return the token rows and a calibration settings dictionary. Each token
    row contains `input_ids`, and each entry in the settings' `samples` list
    records the corresponding zero-based `token_offset` in the joined stream.
    """
    from datasets import load_dataset

    if corpus_documents is not None and corpus_documents < 1:
        raise ValueError("C4 corpus document count must be positive")
    rows = load_dataset("json", data_files=shard, split="train")
    rng = random.Random(seed)
    if corpus_documents is None:
        texts = rows["text"]
    else:
        documents = rng.sample(range(len(rows)), min(corpus_documents, len(rows)))
        texts = (rows[document]["text"] for document in documents)
    samples, offsets = sample_joined_windows(tokenizer, texts, count, rng, sequence_length)
    settings = {
        "shard": shard,
        "sampling": "joined_corpus",
        "corpus_document_limit": corpus_documents,
        "seed": seed,
        "sequence_length": sequence_length,
        "calibration_size": len(samples),
        "samples": offsets,
    }
    return samples, settings
