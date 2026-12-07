# Reproduction scripts

Choose the first suitable approach in this order:

1. Use the authors’ official implementation or a repository or library they publicly endorse.
2. Use another third-party repository or library.
3. Implement the method from scratch.

Each script must support both `--quantize` and `--evaluate`. Require at least one flag and allow both together.

- `--quantize --model-dir SRC --output-dir DEST` loads the source model from `SRC` and saves a reloadable quantized model to `DEST`. Use the configured `models_dir` in `variables/paths.json` as the default root for model artifacts.
- `--evaluate --model-dir DEST` loads the saved quantized model and evaluates it. Accept evaluation options such as `--eval-dataset` where applicable.
- `--quantize --evaluate --model-dir SRC --output-dir DEST` quantizes first, then evaluates the model saved in `DEST`.
