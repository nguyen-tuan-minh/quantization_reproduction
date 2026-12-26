# lmms-eval

Vendored from [EvolvingLMMs-Lab/lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/1faa11d17bf550e64c9ce389e938660a4828b115).

- Version 0.7.4
- Commit `1faa11d17bf550e64c9ce389e938660a4828b115`
- [MIT license](LICENSE)

## Local changes

In `pyproject.toml`, W&B 0.32.0 replaces 0.25.0 to allow Protobuf 7,
which GPTQModel 7.14.0 requires. The upstream lockfile still describes
the original dependencies.

The nested `.gitignore` has exceptions for upstream task files and a
validation script that Git would otherwise skip in the parent project.

From the parent project root, install with
`python -m pip install -r requirements-optional.txt`.
