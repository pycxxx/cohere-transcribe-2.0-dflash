# cohere-transcribe-2.0-dflash

> [!WARNING]
> **Experimental, still in development and testing.** The design, the weights and the draft format may change without
> notice.
>
> **These are DFlash 2 with cross-attention added, not standard DFlash 2 drafts.** See
> [Differences from DFlash 2](#differences-from-dflash-2).

Trains speculative decoding drafts for Cohere Transcribe 2: DFlash 2 with cross-attention to the encoder.

The trained drafts are on Hugging Face:

- [pycxxx/cohere-transcribe-2.0-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-dflash), for the 2B, in format version 2
- [pycxxx/cohere-transcribe-2.0-nano-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash), for Nano, still in
  version 1: an older design, made with this repository at commit `e64ac06` and read by
  [tsplash](https://github.com/pycxxx/tsplash) up to `6ee66a7`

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

Two decoder layers like the target's own, started from the target's weights. The draft takes the last token and a row of
mask tokens, and fills them all in one pass in which they see each other. It reads what was said so far from the outputs
of five of the target's layers, and the audio through the target's cached cross-attention K/V. A small convolution
around each sublayer and a selector keep neighbouring tokens consistent.

[docs/draft-format.md](docs/draft-format.md) defines the file format and the decoding loop.

### Differences from DFlash 2

[DFlash](https://arxiv.org/abs/2602.06036) drafts a whole block of tokens in one pass, and
[DFlash 2](https://inco.ai/blog/dflash2/), which [splash](https://github.com/incoai/splash) uses, adds a selector that
picks a coherent path through each position's candidates, and small convolutions. This is an independent implementation
of DFlash 2 with two differences:

| | DFlash 2 | These drafts | Why |
| --- | --- | --- | --- |
| Audio | None; made for language models | Cross-attention to the encoder's output | The target's decoder never holds the audio |
| Draft layers | 5 in most published drafts | 2 | More is slower here: the target has only 8 |

Compared on a small sample for the 2B (56 hours, 2,500 steps each; `colab/ablation.py`), in tokens per verification pass
with 15 proposals, and the decoder's estimated time a token from passes timed in MLX on an M5 Pro:

| Design | Read | Spontaneous | ms a token, read | ms a token, spontaneous |
| --- | ---: | ---: | ---: | ---: |
| DFlash, 5 layers | 1.71 | 1.58 | | |
| DFlash 2, 5 layers | 1.75 | 1.59 | | |
| DFlash with cross-attention, 5 layers | 5.27 | 4.42 | 0.647 | 0.770 |
| DFlash 2 with cross-attention, 5 layers | 7.00 | 5.44 | 0.648 | 0.834 |
| **DFlash 2 with cross-attention, 2 layers (chosen)** | 5.99 | 4.54 | **0.581** | **0.767** |
| The first design (format version 1), 2 layers | 4.63 | 3.49 | 0.694 | 0.921 |

## Results

### Compared with transcribe.cpp

One recording at a time, tsplash with a draft is **189 to 206% faster than transcribe.cpp** on the 2B and
**225 to 233% faster** on Nano; without a draft, 68 to 71% and 83 to 88%.
Nano's rows with a draft, here and below, are its version 1 draft in tsplash `6ee66a7`.

| Model | Recording | Batch | tsplash | tsplash with a draft |
| --- | --- | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 68% (1.7x) | **206% (3.1x)** |
| 2B | Chinese, 31.1 s | 1 | 71% (1.7x) | **189% (2.9x)** |
| 2B | Chinese, 31.1 s | 8 | 193% (2.9x) | **211% (3.1x)** |
| Nano | English, 35.3 s | 1 | 83% (1.8x) | **225% (3.2x)** |
| Nano | Chinese, 31.1 s | 1 | 88% (1.9x) | **233% (3.3x)** |
| Nano | Chinese, 31.1 s | 8 | 353% (4.5x) | **373% (4.7x)** |

Faster means speed: 100% faster is half the time. Total time to transcribe a recording against transcribe.cpp
`fcdf11ce` with Q8_0 weights, on a MacBook Pro with an M5 Pro (20 GPU cores) and 64 GB of memory.

### Measured speed

In the `tsplash` engine (int8 weights) with 15 proposals for the 2B and 7 for Nano, on a MacBook Pro with an M5 Pro
(20 GPU cores) and 64 GB of memory, macOS 27.0.1, 2026-12-28 (2B) and 2026-12-26 (Nano).
Milliseconds per recording; the total includes the encoder, which a draft does not speed up.

| Model | Recording | Batch | Decoder, plain | Decoder, draft | Total, plain | Total, draft | Total speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 123.2 | 21.2 | 228.1 | **125.5** | 1.82x |
| 2B | Chinese, 31.1 s | 1 | 80.2 | 15.9 | 160.6 | **95.0** | 1.69x |
| 2B | FLEURS, 28 clips | 1 | 65.1 | 14.5 | 112.2 | **61.5** | 1.82x |
| 2B | English, 35.3 s | 8 | 35.0 | 16.4 | 135.0 | **116.4** | 1.16x |
| 2B | Chinese, 31.1 s | 8 | 14.9 | 9.8 | 90.7 | **85.4** | 1.06x |
| Nano | English, 35.3 s | 1 | 68.7 | 26.4 | 98.3 | **55.4** | 1.77x |
| Nano | Chinese, 31.1 s | 1 | 45.3 | 16.5 | 66.8 | **38.3** | 1.74x |
| Nano | FLEURS, 28 clips | 1 | 35.4 | 13.7 | 48.3 | **26.3** | 1.84x |
| Nano | English, 35.3 s | 8 | 20.1 | 14.2 | 45.8 | **39.9** | 1.15x |
| Nano | Chinese, 31.1 s | 8 | 8.5 | 7.3 | 26.6 | **25.5** | 1.04x |

Medians of 6 runs; the FLEURS rows are means over 28 test clips in 14 languages, 2 runs each. The transcripts were the
same with and without the draft in every run. The 2B's version 1 draft took 127.2, 97.6 and 62.4 ms in total one
recording at a time; in batches of 8 it was about 1% faster than this one (114.9 and 84.2 ms). The model card takes
these numbers from [docs/engine-results.json](docs/engine-results.json).

### Memory

On the same Mac; transcribe.cpp (`fcdf11ce`, Q8_0) has no draft and is there for comparison.

| Model | Recording | Batch | Engine | Footprint, GB | Metal, GB |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 2.71 | 2.43 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 0.26 | 2.62 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 2.71 | 2.43 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 0.25 | 2.61 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 2.93 | 2.62 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 3.06 | 2.73 |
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

**Nano's rows were measured before the encoder moved from BF16 to int8.** **GPU peak** is the highest average power over
500 ms, and **GPU energy** is per recording, without loading. Both are the whole GPU's. GPU utilisation peaked at 96 to
100% in every row.

| Model | Recording | Batch | Engine | GPU peak, W | GPU energy, J |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 30.4 | 6.45 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 37.4 | 4.80 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 26.9 | 8.83 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 32.7 | 5.15 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 42.7 | 4.12 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 26.9 | 6.89 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 50.0 | 4.01 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 50.5 | 4.19 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 26.9 | 7.11 |
| Nano | English, 35.3 s | 1 | tsplash | 22.1 | 2.15 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 23.2 | 1.34 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 18.1 | 3.09 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 23.4 | 1.56 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 27.9 | 1.02 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 20.3 | 2.38 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 33.1 | 0.86 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 38.8 | 0.98 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 21.9 | 2.47 |

The 2B's draft adds about 60 MB of GPU memory (105 MB in a batch of 8) and Nano's 40. A draft saved energy
one recording at a time, and cost slightly more in a batch of 8.

### Accepted tokens

Tokens per verification pass on held-out audio (up to 15 proposals, both modes together; 1 means no gain):

| | 2B, read | 2B, spontaneous | Nano, read |
| --- | ---: | ---: | ---: |
| ar | 11.87 | 5.54 | 9.32 |
| de | 10.89 | 11.57 | 6.36 |
| el | 9.24 | 9.96 | 5.83 |
| en | 8.94 | 11.71 | 4.84 |
| es | 10.88 | 11.85 | 7.07 |
| fr | 10.52 | 11.49 | 6.23 |
| it | 10.12 | 10.81 | 6.26 |
| ja | 9.74 | 9.67 | 5.60 |
| ko | 10.04 | 9.47 | 6.04 |
| nl | 9.56 | 11.99 | 5.80 |
| pl | 10.52 | 10.70 | 6.45 |
| pt | 9.17 | 9.80 | 5.90 |
| vi | 8.31 | 9.58 | 5.35 |
| zh | 9.30 | 10.02 | 4.38 |
| **All** | **9.96** | **10.71** | **6.04** |
| The 2B's version 1 draft, trained on the same audio | 8.42 | 8.95 | |
| CTC baseline, all | 1.00 | | 1.00 |

Read speech is from official test splits, spontaneous speech from recordings (YODAS, People's Speech) or speakers
(VoxPopuli) kept out of training. YODAS does not name channels, so a speaker can be in both. Arabic, Greek, Korean,
Vietnamese and Chinese have fewer than ten spontaneous recordings each, so those numbers are rough.
The CTC baseline is the target's own word timestamp head as the proposer: its best path is not a usable transcript, so
it gains nothing.

With 7 proposals the 2B's mean over everything is 6.75 rather than 10.53. Positions of a block see each other, so fewer
proposals are another pass, not a part of the longer one.

Speculative output equaled one-token greedy decoding on every test transcript tried in FP32 (438 for the 2B, 168 for
Nano). In BF16 a rounding tie can differ.

The 2B's draft was trained on 1,621 hours, most of it spontaneous, for 100,000 steps; Nano's on 195 hours of read speech
for 20,000. Nano is untested on spontaneous speech, where a 2B draft trained on read speech alone did
much worse (4.67 against 8.95 in the first design).

| | 2B | Nano |
| --- | ---: | ---: |
| Draft layers, and the target layers they start from (0-based) | 2: 3, 7 | 2: 1, 3 |
| Target layers whose outputs are the context | 1, 2, 3, 4, 5 | None (version 1) |
| Parameters | 44.9 M | 35.8 M |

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
uv run python -m cohere_dflash.train nano outputs/runs/nano --layers 1,3 --context 0,1,2,3 --steps 20000
# 2b: --layers 3,7 --context 1,2,3,4,5
uv run python -m cohere_dflash.evaluate nano test outputs/runs/nano/best --json outputs/eval/nano-dflash-test.json
uv run python -m cohere_dflash.evaluate nano test outputs/runs/nano/best --decode 4 --fp32   # output equals greedy
uv run python -m cohere_dflash.cost nano test outputs/runs/nano/best      # estimated speedup by proposals
uv run python -m cohere_dflash.export checkpoint nano outputs/runs/nano/best outputs/cohere-transcribe-2.0-nano-dflash
```

These make a version 2 draft for Nano, which has not been trained yet. For the published one, use commit `e64ac06`.

### The 2B's draft, on Colab

`colab/full.py` collected the audio, labelled it and trained the version 1 draft on one A100, in about four hours. It
keeps everything finished in `dflash-2b-spoken` on Google Drive (about 80 GB). `colab/full_drive.sh` then trained the
published version 2 draft from those features on one L4: 100,000 steps in about five hours. Both go on from the last
checkpoint on a new VM, and release the VM at the end, on an error or when it stalls.

```sh
python3 colab/notebook.py full dflash-full.ipynb        # upload to Colab, choose a GPU, run all, allow Drive
# from the Mac, with the colab CLI:
bash colab/full_drive.sh run 'RUN_STEPS=100000|RUN_VARIANTS=F-0|RUN_OUT=dflash2-enc|RUN_SHARE=1|RUN_FROM_DISK=1'
uv run python -m cohere_dflash.export checkpoint 2b run/best outputs/cohere-transcribe-2.0-dflash       # on the Mac
uv run python -m cohere_dflash.evaluate 2b test run/best --json outputs/eval/2b-dflash-test.json
uv run python -m cohere_dflash.evaluate 2b test run/best --slots 7 --json outputs/eval/2b-dflash-test-7.json
uv run python -m cohere_dflash.card 2b outputs/cohere-transcribe-2.0-dflash
```

The parts also run alone on an NVIDIA GPU: `cohere_dflash.spoken`, `cohere_dflash.cuda.label`, `cohere_dflash.cuda.train`
and `cohere_dflash.cuda.evaluate`. For the card, `outputs/eval/2b-data.json` holds the hours by source and language.

### Notes

Use `2b` for the other target. Features take about 9 GB per target; delete one target's
`data/features/<target>/train` before labelling the other if disk is short.

- `outputs/eval/2b-run.json` holds `{"note": "..."}`, a sentence on the training run for the model card.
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
| [YODAS](https://huggingface.co/datasets/espnet/yodas) | CC-BY-4.0; the videos CC-BY-3.0 | all 14 | 2B: training, development, test |
| [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) | CC0-1.0 | de en es fr it nl pl | 2B: training, development, test |
| [People's Speech](https://huggingface.co/datasets/MLCommons/peoples_speech), `clean` and `dirty` | CC-BY | en | 2B: training, development, test |

The labels are the target's own greedy transcripts, verbatim and clean; the datasets' transcripts are not used.
The read training, development and test audio come from the datasets' own separate splits. Common Voice's unvalidated clips
(`other`), used for Greek and Vietnamese, are also filtered by speaker against its development and test splits.
The 2B's draft also trained on more of Common Voice (`other` for Chinese and Arabic), filtered the same way.

Spontaneous recordings (speakers, for VoxPopuli) are divided at random between training, development and test. Short
pieces are joined to 20 to 35 s. Many YODAS videos hold music or another language than their label, so its clips are
kept only if the target's transcript is in the right language, dense enough and not repetitive (`clean.py`).

Test clips whose text also occurs in training are left out: 99 for the 2B; 33 for Nano, by whole sentences only.

## Test

```sh
uv run pytest
uv run ruff check src tests
```

`tests/test_target.py` checks the MLX target against the release's own transcripts. `tests/test_draft.py` checks the
draft's passes, the file format, the decoding loop, the data split, and every exported `parity.safetensors`.

Weights, datasets and checkpoints stay out of git.
