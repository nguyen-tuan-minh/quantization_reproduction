"""Sample calibration windows from the joined WikiText-2 training corpus."""

import random

from . import sample_joined_windows


DATASET = "Salesforce/wikitext"
SUBSET = "wikitext-2-raw-v1"
SPLIT = "train"


def sample_wikitext2_windows(
    tokenizer,
    count: int,
    seed: int = 0,
    *,
    sequence_length: int = 2048,
):
    """Sample fixed-length token windows from the raw WikiText-2 training split.

    Join all training rows in dataset order with two newlines and tokenize
    the resulting text once without truncation.

    Use `seed` to draw `count` start offsets with replacement, then take
    `sequence_length` tokens from each offset. Windows can span training
    rows, overlap, or share the same start.

    Return the token rows and a calibration settings dictionary. Each token
    row contains `input_ids`, and each entry in the settings' `samples` list
    records the corresponding zero-based `token_offset` in the joined stream.
    """
    from datasets import load_dataset

    rows = load_dataset(DATASET, SUBSET, split=SPLIT)
    samples, offsets = sample_joined_windows(tokenizer, rows["text"], count, random.Random(seed), sequence_length)
    settings = {
        "dataset": DATASET,
        "subset": SUBSET,
        "split": SPLIT,
        "sampling": "joined_corpus",
        "seed": seed,
        "sequence_length": sequence_length,
        "calibration_size": len(samples),
        "samples": offsets,
    }
    return samples, settings
