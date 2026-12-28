# lmms-eval

Vendored from [EvolvingLMMs-Lab/lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/1faa11d17bf550e64c9ce389e938660a4828b115).

- Version 0.7.4
- Commit `1faa11d17bf550e64c9ce389e938660a4828b115`
- [MIT license](LICENSE)

## Local changes

The local `vmmu_vn` task uses the Vietnamese prompts from `anvo25/vmmu`
and the generic scoring rules from [VMMU](https://github.com/vytuongdang/VMMU/blob/af08075/src/result.py).
It omits provider-specific Claude and Gemini parsing. The 1024-token
generation limit is a local choice. Scores are fractions from 0 to 1.

In `pyproject.toml`, W&B 0.32.0 replaces 0.25.0 to allow Protobuf 7,
which GPTQModel 7.14.0 requires. The upstream lockfile still describes
the original dependencies.

The nested `.gitignore` has exceptions for upstream task files and a
validation script that Git would otherwise skip in the parent project.

From the parent project root, install with
`python -m pip install -r requirements-optional.txt`.
