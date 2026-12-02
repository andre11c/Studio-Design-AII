# Teny architecture

## Current state (2026-12-02)

Implemented in 0.1.0: Data Engine 0.1, a local FastAPI application, WCAG 2.2 text contrast and the 3:1 non-text threshold (criterion 1.4.11) in `tools/contrast/`, HEX/RGB/HSL conversion and hue harmonies in `tools/color/`, saved palettes in `storage/palettes/`, JSON and HTML export of one contrast check, and the reference runner in `evaluation/`. The browser sends colors to the API. It does not calculate luminance or harmony angles. Records use the file helpers from `data_engine/storage.py`. In development the data root is the repository. A frozen build uses `%LOCALAPPDATA%\Project Studio Design\Teny`, never the install directory and never the process temporary directory. `configs/app.yaml` sets `model.enabled: false` and version `0.1.0`. There is no tokenizer, checkpoint, or vision encoder. Do not describe Teny as a language model, and do not describe these calculations as a neural network. The development plan is `DEVELOPMENT_ROADMAP.md`.

Keep future model code, deterministic design tools, the API, and the browser UI as separate layers.

WCAG contrast belongs in `tools/contrast/`. A text model must not invent those numbers.

## Hybrid layer started for 0.2.0

`core/` registers modules, runs an ordered pipeline, and merges results. It does not calculate luminance, palettes, or token probabilities. A failed step is recorded by reason code. Dependents of that step are skipped. The running web process does not import `core` or `vision`, so the 0.1.0 server still starts without Pillow, NumPy, or PyTorch.

`vision/` decodes PNG, JPEG, and WEBP, stores the original bytes apart from the report, and measures pixels. `tools/design/image_metrics.py` turns that report into named measurements through `tools.contrast`. The image pipeline skips text generation and records the language result as `not_trained` until a prepared-corpus checkpoint exists. `configs/app.yaml` remains version `0.1.0`. Vision metrics are in `docs/VISION.md`. The language module is in `docs/LANGUAGE.md`: a decoder-only Transformer, BPE `bpe-1`, and a reader over the Data Engine corpus. There is no training corpus in the repository, so `language.training.train` refuses to start. A GRU file remains only as the legacy infrastructure check and is not the model. The web process does not import `language` or PyTorch.
