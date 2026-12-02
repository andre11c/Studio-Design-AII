# Teny language module

The decoder-only Transformer is the language architecture. It is not a trained model. The repository has no training corpus, `language.training.train` refuses to start, and generation refuses every checkpoint that is not pretraining on a prepared corpus.

The released application remains Teny 0.1.0. `api/main.py` does not import PyTorch. The chat page can ask for status. With no checkpoint configured, that call does not load PyTorch or a weight file.

## Implemented

- Decoder-only Transformer: token embeddings, RoPE, causal multi-head attention, RMSNorm, SwiGLU, residual blocks, and a linear language-model head.
- Random initialization only. No downloaded weights and no external language API.
- Character-pair BPE `bpe-1`, trained on the train texts passed to the loop.
- Corpus reader over Data Engine documents, with a readiness report.
- Optional test holdout that does not rewrite stored splits.
- Causal training step: AdamW, gradient clipping, gradient accumulation, warmup/cosine schedule, validation loss, perplexity, checkpoint, and resume.
- Generation from a verified prepared-corpus checkpoint: greedy, temperature, top-k, length limit, and EOS. Sampling runs under `torch.inference_mode`.
- Dialog prompt builder. It keeps `user` and `assistant` turns and truncates to the Nano character budget. It does not write the training corpus.
- Chat HTTP status and refusal while weights are absent.
- Nano CPU benchmark on synthetic token ids.

## Experimental

- `infrastructure_check` still builds the old GRU. It is a legacy loop, not the Teny model, and its checkpoint stays `not_trained`.
- A checkpoint can be marked `corpus_kind: prepared` only by `train()` after the corpus gate. A unit test opens that gate in a temporary directory to prove generation loads. That file is not Teny.

## Not done

- No documents have been ingested, so no pretraining has been run. The chat refuses to generate.
- The page has a chat section. It does not invent replies.
- Tool calling to Color, Contrast, Vision, or Design is not implemented. Those tools stay on their own routes.
- The Data Engine itself still assigns only train and validation.
- Context longer than the Nano profile, and any profile above Nano, have not been measured.

## Architecture

The forward pass is:

`token ids → embeddings → N blocks (RMSNorm, causal attention, residual, RMSNorm, SwiGLU, residual) → RMSNorm → linear head → logits`

The attention mask is causal. A token at position `t` does not receive information from positions after `t`. RoPE rotates queries and keys by position and has no learned position table. The loss is next-token cross-entropy: the input is the sequence without the last token, and the target is the sequence without the first. Pad positions are ignored.

`TransformerConfig` holds `vocab_size`, `d_model`, `num_layers`, `num_heads`, `max_seq_len`, `intermediate_size`, `dropout`, `rope_theta`, and `initialization_seed`. `transformer_parameter_count` is the same total PyTorch reports for the trainable tensors. RoPE tables are buffers, not parameters.

The Nano profile used for the first CPU measurement is:

| Field | Value |
| --- | --- |
| vocab_size | 2048 |
| d_model | 320 |
| num_layers | 5 |
| num_heads | 5 |
| max_seq_len | 128 |
| intermediate_size | 640 |
| dropout | 0 |
| rope_theta | 10000 |
| parameters | 6,434,240 |

The head dimension is 64. Weights are about 24.6 MB at float32. This is the profile to keep until a larger one is measured on its own. It was not increased toward 20–40M or 50–100M.

## Tokenizer

`language.tokenizer` is character-pair BPE, version `bpe-1`. There is no second tokenizer.

- Special tokens: `<pad>`, `<unk>`, `<bos>`, `<eos>`, ids 0–3.
- A pair merges when it occurs at least twice. Ties break by the pair text.
- `encode` and `decode` round-trip text whose characters were in the training texts. An unseen character becomes `<unk>`.
- The saved JSON carries the version, vocabulary, merges, the hashes of the training texts, and a SHA-256 of those fields. A changed file is `tokenizer_corrupt`.
- The training loop calls `train_bpe` with eligible train texts only. Validation and test texts are not part of that list. The model embedding width is `len(tokenizer.vocab)`.
- The algorithm version stays `bpe-1`. A new training run produces a new SHA-256. `load_tokenizer` and generation both refuse a file whose SHA-256 does not match. An unseen character becomes `<unk>`.

## Corpus

Data Engine remains the only ingest. `language.corpus` reads `datasets/processed/documents`. It normalizes with `data_engine.clean.normalize_text`, drops empty documents, drops duplicate text inside one split, and raises `split_leak` when the same normalized text is in two splits. A vision record (`kind: vision`, `image_id`, or `byte_sha256`) is rejected as `not_a_text_document`. Source title and SPDX license are kept. The domain is copied from the document. `general`, `popular_science`, `technical_documentation`, `programming`, and `technology` count as general. The design ids, including typography and color science, count as design. Anything else is unclassified. A technology text is not counted as design.

`language.admin` writes the operator report, the optional topic confirmation, and the test holdout list. The commands are `python -m data_engine report`, `topics`, and `holdout`. The report reads stored files. `ready_for_review` means the train split has at least 1000 documents and 1,000,000 characters. It does not start training. `bpe_token_count` stays null until a tokenizer is trained on train text, and the report prints `not_counted` rather than a guessed token total. An empty corpus prints zeros.

The readiness report includes documents, characters, and, when a tokenizer is supplied, tokens for each split. It also includes sources, languages, domains, licenses, rejected documents, duplicates, and split leaks. A corpus that loaded has zero leaks, because a leak aborts loading. `quality_guaranteed` is always false. The statement stored with the report is: meeting the document and character minimum does not guarantee a useful language model.

The gate is unchanged: 1000 train documents and 1,000,000 train characters. It was not lowered. The repository currently has no documents, so every split is zero and `train()` raises `corpus_insufficient` before it creates a model.

### Test split

Data Engine still stores only train and validation, and this change does not rewrite those files. The language view reads an optional manifest:

`datasets/processed/splits/test_holdout.jsonl`

Each line is `{"doc_id": "sha256:…"}`. Named documents are reported as test. Their stored `split` stays as it was. If the manifest is absent, nothing is moved. `holdout add` appends one id and refuses an unknown id, the same normalized text under another id, a near-duplicate, or another document from the same `source.group`. It does not copy documents out of train by itself. An unknown id is counted as `holdout_unknown`. The same normalized text in two splits raises `split_leak`.

A document that remains stored as train or validation is removed from the training view when its id is held out. Near-duplicates and other members of that source group are removed from the train and validation views as well. The files and the recorded splits stay. `train.jsonl` for the tokenizer omits those rows. `train()` passes only the lists from `texts_for_optimizer`: eligible train text to BPE and to the batches, eligible validation text for the score. Test text is not an argument. A corpus with a leak, a missing attribution, or unconfirmed provenance raises `integrity_failed` before a checkpoint is written.

## Training

`language.training.train` is the pretraining entry. After the corpus gate it calls `fit_transformer` with `corpus_kind: prepared` and the Nano profile. Validation text is scored and is not used to learn the vocabulary or the weights. Test text is not passed in.

`fit_transformer` on caller-supplied text is the mechanical check. It records `corpus_kind: synthetic` and `trained_model: false`. The same seed repeats the losses on CPU. Resume loads the weights, AdamW state, scheduler, step, and both random generators, then continues. A two-step run continued for two more steps matches a four-step run when both use the same schedule length.

A checkpoint (`teny-transformer-checkpoint-1`) stores the weights, config, optimizer, scheduler, epoch, step, seed, RNG state, tokenizer version and SHA-256, corpus counts and version, and the last losses. `trained_model` is true only when the purpose is `training` and the corpus kind is `prepared`.

## Inference

`language.inference.generate` loads the BPE file beside the checkpoint, checks its SHA-256, rebuilds the decoder-only config, and loads the state dict on CPU. The network is set to eval. Sampling uses `torch.inference_mode`. A prompt longer than `max_seq_len` keeps its tail. Greedy decoding uses temperature 0. A positive temperature samples, and `top_k` limits the candidates. Generation stops at EOS or at `max_new_tokens` (32 from the chat path). A missing file, a corrupt file, a mismatched config, a GRU checkpoint, and a synthetic run raise or report a state other than ready. They do not return canned text.

`generate_from_model` runs the same decoder on a network the caller already built. It does not certify those weights.

`core.orchestrator.answer_chat` is the chat path: messages go through `language.dialog.prepare_context`, then `core_status`, and only then `generate`. Image analysis does not call it. There is no tool router.

The chat API is `GET /api/teny/status` and `POST /api/teny/chat`. Public states are `model_not_trained`, `model_loading`, `model_ready`, and `model_error`. The page shows `model_generating` only while a request that was allowed to start is in flight. With the shipped config the status is `model_not_trained`. See `docs/CHAT.md`.

## Benchmark

`python -m language.benchmark` builds Nano, runs one forward pass and one AdamW step on random token ids, and prints the timing. It does not read the corpus and does not save a checkpoint. The measured run on this machine:

- Windows 10 x64, AMD Ryzen 5 PRO 4650G, about 14 GB RAM, CUDA false
- development interpreter Python 3.15.1, torch 2.15.0+cpu
- 6,434,240 parameters, formula matches
- build 0.041 s
- forward 0.023 s for 256 tokens, about 11,000 tokens/s
- one training step 0.133 s
- process working set 203 MB before the model and 419 MB after
- logits and loss finite

The model fits. A larger profile is not justified by this run; it would need its own measurement.

## Status

`language.bridge.core_status` does not load PyTorch when no checkpoint path is given. It uses `find_spec`.

- `unavailable` / `torch_unavailable`: PyTorch is not installed
- `not_trained` / `weights_missing`: the architecture is present and no checkpoint was requested
- `training` / `training_in_progress`: `fit_transformer` is inside this process
- `not_trained` / `not_a_trained_model`: a GRU infrastructure file or a synthetic Transformer file loaded
- `trained` / `checkpoint_verified`: a Transformer checkpoint whose purpose is prepared-corpus pretraining
- `error`: the file is missing, corrupt, or does not match the network

It does not return `available`. Image analysis still skips the language step. The result records `not_trained` rather than inventing text. The module registry still shows an unregistered language module as `unavailable`.

## Dependency

PyTorch is optional. Importing `language` does not import it. See `requirements-language.txt`. The development build is `torch 2.15.0+cpu`.
