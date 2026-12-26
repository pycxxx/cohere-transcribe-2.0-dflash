# cohere-transcribe-2.0-dflash

Trains DFlash-style speculative decoding drafts for Cohere Transcribe 2.

The trained drafts are on Hugging Face:

- [pycxxx/cohere-transcribe-2.0-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-dflash), for the 2B
- [pycxxx/cohere-transcribe-2.0-nano-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash), for Nano

The weights are not in git; the commands below recreate them.

A draft proposes several tokens in one pass and the target checks them in one pass, so the target runs fewer
times for the same transcript. The engine that uses these drafts is a separate project, [tsplash](https://github.com/pycxxx/tsplash).

## Targets

Each target has its own draft; both share this code.

| | [2B](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) |
| --- | ---: | ---: |
| Name in the commands | `2b` | `nano` |
| Encoder layers × width | 48 × 1280 | 24 × 768 |
| Decoder layers × width | 8 × 1024 | 4 × 1024 |
| Vocabulary | 16,384 | 16,384 |

The revisions are pinned in `src/cohere_dflash/target.py`.

## The draft

A few decoder layers like the target's own, started from the target's weights. They read the self-attention and
cross-attention K/V the target has already cached, so the draft has no context pass and stays small. A small
selector then keeps neighbouring tokens consistent.

[docs/draft-format.md](docs/draft-format.md) defines the file format and the decoding loop.

## Results

### Measured speed

In the `tsplash` engine (int8 decoder weights) with 7 proposals, on an M5 Pro (20 GPU cores), macOS 27.0.1, 2026-12-26.
Milliseconds per recording; the total includes the encoder, which a draft does not speed up.

| Model | Recording | Batch | Decoder, plain | Decoder, draft | Total, plain | Total, draft | Total speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 119.7 | 32.0 | 233.8 | **145.2** | 1.61x |
| 2B | Chinese, 31.1 s | 1 | 79.7 | 20.2 | 162.4 | **102.3** | 1.59x |
| 2B | FLEURS, 28 clips | 1 | 62.9 | 19.5 | 114.3 | **70.9** | 1.61x |
| 2B | English, 35.3 s | 8 | 35.2 | 17.6 | 144.9 | **127.5** | 1.14x |
| 2B | Chinese, 31.1 s | 8 | 15.0 | 9.1 | 94.0 | **88.2** | 1.07x |
| Nano | English, 35.3 s | 1 | 67.2 | 25.4 | 97.5 | **56.0** | 1.74x |
| Nano | Chinese, 31.1 s | 1 | 45.3 | 16.3 | 66.4 | **37.5** | 1.77x |
| Nano | FLEURS, 28 clips | 1 | 35.3 | 13.6 | 49.1 | **27.3** | 1.80x |
| Nano | English, 35.3 s | 8 | 19.8 | 13.8 | 46.7 | **40.6** | 1.15x |
| Nano | Chinese, 31.1 s | 8 | 8.5 | 7.3 | 26.6 | **25.4** | 1.05x |

Medians of 6 runs; the FLEURS rows are means over 28 test clips in 14 languages, 2 runs each. The transcripts were the
same with and without the draft in every run. 11 and 15 proposals were slower than 7 in every row. The model cards take
these numbers from [docs/engine-results.json](docs/engine-results.json).

### Accepted tokens

Tokens per verification pass on held-out audio (official test splits, up to 15 proposals, both modes together; the modes
differ by less than 0.1). 1 means no gain. The CTC baseline is the target's own word timestamp head as the
proposer: its best path is not a usable transcript, so it gains nothing.

| | 2B | Nano |
| --- | ---: | ---: |
| ar | 9.35 | 9.32 |
| de | 6.38 | 6.36 |
| el | 6.28 | 5.83 |
| en | 5.23 | 4.84 |
| es | 7.22 | 7.07 |
| fr | 6.70 | 6.23 |
| it | 6.71 | 6.26 |
| ja | 6.17 | 5.60 |
| ko | 6.68 | 6.04 |
| nl | 6.19 | 5.80 |
| pl | 7.02 | 6.45 |
| pt | 6.29 | 5.90 |
| vi | 6.13 | 5.35 |
| zh | 5.21 | 4.38 |
| **All** | **6.51** | **6.04** |
| CTC baseline, all | 1.00 | 1.00 |

**Estimated** decoder speedup by number of proposals, from pass times in MLX (BF16, M5 Pro, one clip), including the
draft's cost. The table above has the engine's measurements:

| Proposals | 2B | Nano |
| ---: | ---: | ---: |
| 5 | 2.5x | 1.9x |
| 7 | 2.8x | 2.1x |
| 11 | 2.9x | 2.2x |
| 15 | 2.9x | 2.1x |

Speculative output equaled one-token greedy decoding on 168 of 168 test transcripts for each draft in FP32. In BF16 a
rounding tie can differ (1 of 168 for Nano, 0 of 168 for the 2B).

Both drafts were trained on 195 hours of read speech and fit it almost perfectly, while the score on new audio levels
off: more and more varied speech, not more steps, is what would improve them. Spontaneous and long audio are untested.

| | 2B | Nano |
| --- | ---: | ---: |
| Draft layers, and the target layers they read (0-based) | 2: 3, 7 | 2: 1, 3 |
| Parameters | 35.8 M | 35.8 M |

## Reproduce

Needs an Apple silicon Mac, [uv](https://docs.astral.sh/uv/), and about 15 GB of free disk. Everything is public;
no account is needed. `uv.lock` pins the dependencies.

```sh
uv sync
uv run python -m cohere_dflash.data                 # download audio, repacked as Opus: data/audio
uv run python -m cohere_dflash.label nano test      # the target's own transcripts and features: data/features
uv run python -m cohere_dflash.label nano dev
uv run python -m cohere_dflash.label nano train
uv run python -m cohere_dflash.overlap nano         # test sentences that also occur in training, left out below
uv run python -m cohere_dflash.ctc nano test        # the baseline without training
uv run python -m cohere_dflash.train nano outputs/runs/nano --layers 1,3 --steps 20000      # 2b: --layers 3,7
uv run python -m cohere_dflash.evaluate nano test outputs/runs/nano/best --json outputs/eval/nano-dflash-test.json
uv run python -m cohere_dflash.evaluate nano test outputs/runs/nano/best --decode 4 --fp32   # output equals greedy
uv run python -m cohere_dflash.cost nano test outputs/runs/nano/best outputs/eval/nano-cost.json
uv run python -m cohere_dflash.export checkpoint nano outputs/runs/nano/best outputs/cohere-transcribe-2.0-nano-dflash
uv run python -m cohere_dflash.card nano outputs/cohere-transcribe-2.0-nano-dflash     # needs outputs/eval/nano-run.json
```

Use `2b` for the other target. Features take about 9 GB per target; delete one target's
`data/features/<target>/train` before labelling the other if disk is short.

- `outputs/eval/<target>-run.json` holds `{"note": "..."}`, a sentence on the training run for the model card.
- Every step resumes: finished packs are skipped, and training continues from `outputs/runs/<run>/last`.
- macOS sleeps during long jobs. Prefix them with `caffeinate -is`.
- `GPU_QUIET_FILE=<path>` makes every GPU job pause while that file exists, so another process can take timings.

## Data

| Source | License | Languages | Used for |
| --- | --- | --- | --- |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | CC-BY-4.0 | all 14 | training, development, test |
| [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) | CC-BY-4.0 | de es fr it nl pl pt | training, test |
| [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) (mirror) | CC0-1.0 | ar el en ja vi zh; ko for test only | training, test |
| [Zeroth-Korean](https://huggingface.co/datasets/kresnik/zeroth_korean) | CC-BY-4.0 | ko | training |

The labels are the target's own greedy transcripts, verbatim and clean; the datasets' transcripts are not used.
Training, development and test audio come from the datasets' own separate splits. Common Voice's unvalidated clips
(`other`), used for Greek and Vietnamese, are also filtered by speaker against its development and test splits.
Test clips whose sentence also occurs in training, read by someone else, are left out (33 clips, Common Voice only).

## Test

```sh
uv run pytest
uv run ruff check src tests
```

`tests/test_target.py` checks the MLX target against the release's own transcripts. `tests/test_draft.py` checks the
draft's passes, the file format, the decoding loop, the data split, and every exported `parity.safetensors`.

Weights, datasets and checkpoints stay out of git.
