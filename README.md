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

### Compared with transcribe.cpp

One recording at a time, tsplash with a draft is **172 to 183% faster than transcribe.cpp** on the 2B and
**225 to 233% faster** on Nano; without a draft, 68 to 71% and 83 to 88%.

| Model | Recording | Batch | tsplash | tsplash with a draft |
| --- | --- | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 68% (1.7x) | **183% (2.8x)** |
| 2B | Chinese, 31.1 s | 1 | 71% (1.7x) | **172% (2.7x)** |
| 2B | Chinese, 31.1 s | 8 | 193% (2.9x) | **209% (3.1x)** |
| Nano | English, 35.3 s | 1 | 83% (1.8x) | **225% (3.2x)** |
| Nano | Chinese, 31.1 s | 1 | 88% (1.9x) | **233% (3.3x)** |
| Nano | Chinese, 31.1 s | 8 | 353% (4.5x) | **373% (4.7x)** |

Faster means speed: 100% faster is half the time. Total time to transcribe a recording against transcribe.cpp
`fcdf11ce` with Q8_0 weights, on a MacBook Pro with an M5 Pro (20 GPU cores) and 64 GB of memory.

### Measured speed

In the `tsplash` engine (int8 weights) with 7 proposals, on a MacBook Pro with an M5 Pro (20 GPU cores) and
64 GB of memory, macOS 27.0.1, 2026-12-26.
Milliseconds per recording; the total includes the encoder, which a draft does not speed up.

| Model | Recording | Batch | Decoder, plain | Decoder, draft | Total, plain | Total, draft | Total speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 120.1 | 31.9 | 225.0 | **135.7** | 1.66x |
| 2B | Chinese, 31.1 s | 1 | 83.0 | 20.5 | 164.0 | **100.8** | 1.63x |
| 2B | FLEURS, 28 clips | 1 | 64.6 | 20.8 | 113.3 | **72.1** | 1.57x |
| 2B | English, 35.3 s | 8 | 37.5 | 17.6 | 140.4 | **118.3** | 1.19x |
| 2B | Chinese, 31.1 s | 8 | 16.5 | 9.3 | 96.7 | **86.2** | 1.12x |
| Nano | English, 35.3 s | 1 | 68.7 | 26.4 | 98.3 | **55.4** | 1.77x |
| Nano | Chinese, 31.1 s | 1 | 45.3 | 16.5 | 66.8 | **38.3** | 1.74x |
| Nano | FLEURS, 28 clips | 1 | 35.4 | 13.7 | 48.3 | **26.3** | 1.84x |
| Nano | English, 35.3 s | 8 | 20.1 | 14.2 | 45.8 | **39.9** | 1.15x |
| Nano | Chinese, 31.1 s | 8 | 8.5 | 7.3 | 26.6 | **25.5** | 1.04x |

Medians of 6 runs; the FLEURS rows are means over 28 test clips in 14 languages, 2 runs each. The transcripts were the
same with and without the draft in every run. Of 7, 11 and 15 proposals, 7 were the
fastest in every row but the 2B's FLEURS one, where 15 took 68.5 ms. The model cards take
these numbers from [docs/engine-results.json](docs/engine-results.json).

### Memory

On the same Mac; transcribe.cpp (`fcdf11ce`, Q8_0) has no draft and is there for comparison.

| Model | Recording | Batch | Engine | Footprint, GB | Metal, GB |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 2.67 | 2.41 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 0.25 | 2.62 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 2.66 | 2.41 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 0.25 | 2.61 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 2.93 | 2.62 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 2.97 | 2.67 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 0.28 | 2.61 |
| Nano | English, 35.3 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 0.93 | 0.68 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 0.21 | 0.77 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 0.94 | 0.68 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 0.22 | 0.76 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 1.06 | 0.78 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 1.09 | 0.82 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 0.27 | 0.76 |

**Footprint** is the process's peak memory as macOS counts it, loading included. It leaves out weights used straight
from a mapped file, as transcribe.cpp does; **Metal**, the peak of all GPU buffers, includes them. The two overlap,
so do not add them.

### GPU power

**These were measured before the encoder moved from BF16 to int8.** **GPU peak** is the highest average power over
500 ms, and **GPU energy** is per recording, without loading. Both are the whole GPU's. GPU utilisation peaked at 96 to
100% in every row.

| Model | Recording | Batch | Engine | GPU peak, W | GPU energy, J |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 26.6 | 6.13 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 31.9 | 4.56 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 27.0 | 9.16 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 29.6 | 4.89 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 37.3 | 3.81 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 26.5 | 7.13 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 44.7 | 3.75 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 44.9 | 3.85 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 28.2 | 7.37 |
| Nano | English, 35.3 s | 1 | tsplash | 22.1 | 2.15 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 23.2 | 1.34 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 18.1 | 3.09 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 23.4 | 1.56 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 27.9 | 1.02 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 20.3 | 2.38 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 33.1 | 0.86 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 38.8 | 0.98 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 21.9 | 2.47 |

A draft adds about 40 MB. It saved energy one recording at a time, and cost slightly more in a batch of 8.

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

**Estimated** decoder speedup by number of proposals, from pass times in MLX (BF16, M5 Pro with 64 GB, one clip), including the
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
