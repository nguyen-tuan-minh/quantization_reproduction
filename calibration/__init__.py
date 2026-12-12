"""Calibration dataset preparation for quantization experiments."""


def sample_joined_windows(tokenizer, texts, count: int, rng, sequence_length: int):
    """Tokenize one joined corpus and sample starts with replacement within the GPTQ bounds."""
    if count < 1 or sequence_length < 1:
        raise ValueError("Calibration sample count and sequence length must both be positive")

    tokens = tokenizer("\n\n".join(texts), truncation=False, verbose=False)["input_ids"]
    # Original GPTQ leaves one token after the last possible calibration window.
    last_start = len(tokens) - sequence_length - 1
    if last_start < 0:
        raise ValueError(f"Calibration corpus has too few tokens for a {sequence_length}-token window")

    starts = [rng.randint(0, last_start) for _ in range(count)]
    samples = [{"input_ids": tokens[start:start + sequence_length]} for start in starts]
    return samples, [{"token_offset": start} for start in starts]
