"""Sample fixed-length calibration windows from a C4 training shard."""

import random


def sample_c4_windows(
    tokenizer,
    count: int,
    seed: int = 0,
    *,
    shard: str = "hf://datasets/allenai/c4/en/c4-train.00001-of-01024.json.gz",
    sequence_length: int = 2048,
):
    """Return GPTQModel token rows and their source document and token offsets."""
    from datasets import load_dataset

    if sequence_length < 1:
        raise ValueError("Calibration sequence length must be positive")
    rows = load_dataset("json", data_files=shard, split="train")
    rng = random.Random(seed)
    documents = list(range(len(rows)))
    rng.shuffle(documents)
    samples, offsets = [], []
    for document in documents:
        tokens = tokenizer(rows[document]["text"], truncation=False, verbose=False)["input_ids"]
        last_start = len(tokens) - sequence_length
        if last_start < 0:
            continue
        start = rng.randint(0, last_start)
        samples.append({"input_ids": tokens[start:start + sequence_length]})
        offsets.append({"document": document, "token_offset": start})
        if len(samples) == count:
            return samples, offsets
    raise ValueError(f"Expected {count} eligible C4 documents, found {len(samples)}")
