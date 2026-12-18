# Style 128 CC0 edition v1.0.0

AudioLib Explorer uses this optional encoder to retrieve similar sound effects from audio. It runs on a client with ONNX Runtime. A library server can store and search the vectors without loading the encoder. The model does not accept text.

## Identity and interoperability

- [Download style128.onnx](https://github.com/Freedragonlancer/AudioLib-Models/releases/download/style128-cc0-v1.0.0/style128.onnx) · 58,365,325 bytes · ONNX opset 17
- SHA-256 `7906cf29227ad18b7a67e834021ae96fb240cba81845fab6d2e4fd36c8961086`
- Input `mel` is float32 [1, 1, 1001, 64]. Use mono audio resampled to 48 kHz and a clip of up to 10 seconds. Apply repeat padding and the unfused CLAP Slaney log-mel frontend, with FFT 1024, hop 480 and passband 50–14,000 Hz. See the pinned preprocessor and evaluation code.
- Output `style` is float32 [1, 128]. Scale each vector by 127 divided by its maximum absolute component, round to signed INT8 and compare via cosine similarity. Reject degenerate vectors.
- Require the same SHA-256 for queries and stored vectors. The legacy and CC0 encoders have identical shapes and byte lengths but use different coordinate systems. Never combine them in one index. Old Style vectors cannot be relabelled or exactly converted from their 128 quantized coordinates. Re-encode the representative audio for a separate index. Existing DSP 384 segmentation is reusable.

## Provenance and modifications

AudioLib adapted the [LAION CLAP HTSAT unfused checkpoint](https://huggingface.co/laion/clap-htsat-unfused/tree/8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a) under Apache-2.0. The audio backbone is frozen. We pool the mean and sample standard deviation for each of the first four hidden states, normalize each summary and the concatenated 2,880-dimensional feature, then center it and project onto 128 principal components. The export omits the text encoder and the original final audio embedding head. Only the center and projection were refitted in this edition.

The PCA fit uses [bank-sfx at revision 22dc2d7](https://huggingface.co/datasets/Jacob121294/bank-sfx/tree/22dc2d7a7c2ff62e53a0cdbd881b533335f7dbae). We verified the archive digest, matched its manifest to the source snapshot and checked each file against the credits. All 1,946 entries carry [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/). Two duplicate mono waveforms were removed. The split groups Freesound uploads by contributor and other numbered clips by source and name stem. SHA-256 of each group key modulo five assigns one bucket to evaluation.

- 1,555 clips used for PCA, 389 held out. The public repository contains the split with bank IDs and hashes. Audio, original recordings and per-clip embeddings are excluded.
- No previous projection or private audio entered the new fit. We reproduced the identical model digest from the public inputs in a second clean directory.
- CC0 describes the additional fitting audio. The pretrained encoder has its own training history. This release makes no claim that its pretraining corpus was CC0. The model and scripts are distributed under Apache-2.0 with LICENSE and NOTICE.

## Retrieval evaluation

Both exported ONNX models ran on the same 1,517 clips with CPU inference and signed INT8 cosine ranking. A hit means at least one designated match appeared within the first K candidates. Counts use the same query set in each column.

| Task | Queries | Legacy Hits@1 / 3 / 10 | CC0 Hits@1 / 3 / 10 | Legacy MRR | CC0 MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired targets | 15 | 11 / 15 / 15 | 11 / 15 / 15 | 0.85556 | 0.84444 |
| Same-file variants | 105 | 83 / 91 / 101 | 82 / 91 / 100 | 0.84025 | 0.83572 |
| Held-out public category | 388 | 176 / 223 / 289 | 179 / 223 / 296 | 0.54548 | 0.55139 |

Paired queries have one target in a set of five plus 571 other source files. Each file receives the maximum similarity across its clips. For variants, the first clip of each multi-event file queries the remaining 1,112 clips. A sibling clip counts as a hit. The legacy projection was fitted on the 1,113 background clips. These two diagnostics use a private benchmark and release only aggregate statistics. The first set contains related queries.

The public benchmark searches the other 388 held-out sounds for the same category. One item has no other match, so it is eligible as a candidate only. Mean precision at 10 changed from 0.27397 to 0.27990. Category agreement and source identity approximate timbral similarity. No listening panel rated these results. Small differences here do not establish superiority. These tests measure encoder-only ranking. DSP fusion, feedback and keyword boosts are excluded.

A deliberate mismatch between CC0 queries and legacy vectors reduced Hits@10 to 2/15 on paired targets and 12/105 on variants. Reject mixed generations before scoring.

## Limitations

Short effects dominate the fitting data. Long ambiences, heavily layered sounds, music and atypical recording conditions can behave differently. Users must have permission to analyze their own recordings. The ONNX asset contains no runtime or GPU driver.
