# cohere-transcribe-2.0-dflash

> [!WARNING]
> **Experimental, still in development and testing.** The design, the weights and the draft format may change without
> notice.
>
> **These are DFlash 2 with cross-attention added, not standard DFlash 2 drafts.** See
> [Differences from DFlash 2](#differences-from-dflash-2).

Trains speculative decoding drafts for Cohere Transcribe 2: DFlash 2 with cross-attention to the encoder.

The trained drafts are on Hugging Face:

- [pycxxx/cohere-transcribe-2.0-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-dflash), for the 2B
- [pycxxx/cohere-transcribe-2.0-nano-dflash](https://huggingface.co/pycxxx/cohere-transcribe-2.0-nano-dflash), for Nano

Both are in format version 2. Version 1, an older design, was made with this repository at commit `e64ac06` and is read
by [tsplash](https://github.com/pycxxx/tsplash) up to `6ee66a7`.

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
of several of the target's layers, and the audio through the target's cached cross-attention K/V. A small convolution
around each sublayer and a selector keep neighbouring tokens consistent.

[docs/draft-format.md](docs/draft-format.md) defines the file format and the decoding loop.

### Differences from DFlash 2

[DFlash](https://arxiv.org/abs/2602.06036) drafts a whole block of tokens in one pass, and
[DFlash 2](https://inco.ai/blog/dflash2/), which [splash](https://github.com/incoai/splash) uses, adds a selector that
picks a coherent path through each position's candidates, and small convolutions. This is an independent implementation
of DFlash 2 with two differences:

| | DFlash 2 | These drafts | Why |
| --- | --- | --- | --- |
| Audio | None; made for language models | Cross-attention to the encoder's output | The next words are decided by audio that is not transcribed yet, not by the text so far |
| Draft layers | 5 in most published drafts | 2 | More is slower here: the 2B has only 8, Nano 4 |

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

### Compared with transcribe.cpp and mlx-audio

| Model | Recording | transcribe.cpp | mlx-audio | tsplash | tsplash with a draft | Faster than transcribe.cpp | Faster than mlx-audio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 380.2 ms | 338.8 ms | 228.2 ms | **135.0 ms** | **182%** | **151%** |
| 2B | Chinese, 31.1 s | 269.4 ms | 230.2 ms | 162.0 ms | **100.8 ms** | **167%** | **128%** |
| Nano | English, 35.3 s | 176.5 ms | 161.6 ms | 96.1 ms | **50.1 ms** | **252%** | **223%** |
| Nano | Chinese, 31.1 s | 125.9 ms | 105.0 ms | 67.3 ms | **36.9 ms** | **241%** | **185%** |

Time to transcribe one recording, and how much faster tsplash is with a draft: 100% faster is half the time. All use 8-bit
weights: transcribe.cpp `fcdf11ce` with Q8_0, and mlx-audio 0.6.13 with `mlx-community`'s 8-bit conversions. The
drafts propose 7 tokens at a time, tsplash's default. Measured on a MacBook Pro with an M5 Pro (20 GPU cores) and 64 GB
of memory;
[tsplash's benchmarks](https://github.com/pycxxx/tsplash/blob/main/docs/benchmarks.md) have the method and batches of 8.

### Measured speed

In the `tsplash` engine (int8 weights) with 7 proposals, its default since 0.2.1, and with 15, on a MacBook Pro with an M5
Pro (20 GPU cores) and 64 GB of memory, macOS 27.0.1, 2026-12-28.
Milliseconds per recording; the total includes the encoder, which a draft does not speed up.

| Model | Recording | Batch | Decoder, plain | Decoder, 7 | Decoder, 15 | Total, plain | Total, 7 | Total, 15 | Total speedup, 7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | English, 35.3 s | 1 | 123.1 | 30.0 | 21.4 | 228.2 | 135.0 | **126.2** | 1.69x |
| 2B | Chinese, 31.1 s | 1 | 82.3 | 21.3 | 16.1 | 162.0 | 100.8 | **95.9** | 1.61x |
| 2B | FLEURS, 28 clips | 1 | 66.1 | 17.6 | 14.6 | 113.4 | 64.7 | **61.7** | 1.75x |
| 2B | English, 35.3 s | 8 | 36.1 | 16.0 | 16.4 | 137.4 | **117.4** | 117.6 | 1.17x |
| 2B | Chinese, 31.1 s | 8 | 15.3 | 9.4 | 10.2 | 99.0 | **93.0** | 94.3 | 1.06x |
| Nano | English, 35.3 s | 1 | 67.1 | 20.8 | 14.8 | 96.1 | 50.1 | **44.2** | 1.92x |
| Nano | Chinese, 31.1 s | 1 | 45.9 | 15.7 | 12.7 | 67.3 | 36.9 | **33.8** | 1.82x |
| Nano | FLEURS, 28 clips | 1 | 36.3 | 12.7 | 10.8 | 49.0 | 25.4 | **23.4** | 1.93x |
| Nano | English, 35.3 s | 8 | 19.8 | 11.0 | 11.3 | 45.3 | **36.5** | 36.7 | 1.24x |
| Nano | Chinese, 31.1 s | 8 | 8.6 | 6.7 | 7.6 | 26.7 | **24.8** | 25.7 | 1.08x |

Medians of 9 runs; the FLEURS rows are means over 28 test clips in 14 languages, 2 runs each. The transcripts were the
same with and without the draft in every run. The model cards take these numbers from
[docs/engine-results.json](docs/engine-results.json).

The version 1 drafts, each at its faster number of proposals, beside version 2 with 15, in
an earlier session, in milliseconds in total:

| Model | English | Chinese | FLEURS | English, batch of 8 | Chinese, batch of 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B, version 1 | 127.2 | 97.6 | 62.4 | 114.9 | 84.2 |
| 2B, version 2 | 125.5 | 95.0 | 61.5 | 116.4 | 85.4 |
| Nano, version 1 | 56.0 | 37.9 | 27.2 | 39.8 | 25.5 |
| Nano, version 2 | 44.5 | 34.1 | 23.4 | 37.0 | 25.9 |

### Memory

On the same Mac, with 7 proposals; transcribe.cpp (`fcdf11ce`, Q8_0) has no draft and is there for comparison.

| Model | Recording | Batch | Engine | Footprint, GB | Metal, GB |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 2.70 | 2.43 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 0.26 | 2.62 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 2.63 | 2.36 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 2.70 | 2.43 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 0.25 | 2.61 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 2.92 | 2.62 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 3.04 | 2.72 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 0.28 | 2.61 |
| Nano | English, 35.3 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 0.97 | 0.70 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 0.21 | 0.77 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 0.89 | 0.64 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 0.96 | 0.70 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 0.21 | 0.76 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 1.06 | 0.78 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 1.17 | 0.87 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 0.23 | 0.76 |

**Footprint** is the process's peak memory as macOS counts it, loading included. It leaves out weights used straight
from a mapped file, as transcribe.cpp does; **Metal**, the peak of all GPU buffers, includes them. The two overlap,
so do not add them.

### GPU power

**GPU peak** is the highest average power over
500 ms, and **GPU energy** is per recording, without loading. Both are the whole GPU's. GPU utilisation peaked at 95 to
100%, but at 87% for Nano with the draft on one Chinese recording.

| Model | Recording | Batch | Engine | GPU peak, W | GPU energy, J |
| --- | --- | ---: | --- | ---: | ---: |
| 2B | English, 35.3 s | 1 | tsplash | 31.3 | 6.69 |
| 2B | English, 35.3 s | 1 | tsplash, draft | 37.6 | 4.92 |
| 2B | English, 35.3 s | 1 | transcribe.cpp | 26.9 | 8.83 |
| 2B | Chinese, 31.1 s | 1 | tsplash | 33.7 | 5.28 |
| 2B | Chinese, 31.1 s | 1 | tsplash, draft | 42.0 | 4.15 |
| 2B | Chinese, 31.1 s | 1 | transcribe.cpp | 26.9 | 6.89 |
| 2B | Chinese, 31.1 s | 8 | tsplash | 50.8 | 3.96 |
| 2B | Chinese, 31.1 s | 8 | tsplash, draft | 50.8 | 3.87 |
| 2B | Chinese, 31.1 s | 8 | transcribe.cpp | 26.9 | 7.11 |
| Nano | English, 35.3 s | 1 | tsplash | 23.6 | 2.19 |
| Nano | English, 35.3 s | 1 | tsplash, draft | 25.8 | 1.26 |
| Nano | English, 35.3 s | 1 | transcribe.cpp | 17.1 | 2.88 |
| Nano | Chinese, 31.1 s | 1 | tsplash | 24.4 | 1.59 |
| Nano | Chinese, 31.1 s | 1 | tsplash, draft | 24.0 | 1.02 |
| Nano | Chinese, 31.1 s | 1 | transcribe.cpp | 18.3 | 2.25 |
| Nano | Chinese, 31.1 s | 8 | tsplash | 35.1 | 0.90 |
| Nano | Chinese, 31.1 s | 8 | tsplash, draft | 40.5 | 1.00 |
| Nano | Chinese, 31.1 s | 8 | transcribe.cpp | 20.1 | 2.32 |

Either draft adds about 60 MB of GPU memory, 100 MB in a batch of 8. A draft saved energy one recording at a time; in a
batch of 8 it made little difference on the 2B and cost 11% more on Nano.

### Accepted tokens

Tokens per verification pass on held-out audio (up to 15 proposals, both modes together; 1 means no gain):

| | 2B, read | 2B, spontaneous | Nano, read | Nano, spontaneous |
| --- | ---: | ---: | ---: | ---: |
| ar | 11.87 | 5.54 | 11.17 | 4.62 |
| de | 10.89 | 11.57 | 9.89 | 10.61 |
| el | 9.24 | 9.96 | 8.87 | 9.42 |
| en | 8.94 | 11.71 | 8.70 | 10.90 |
| es | 10.88 | 11.85 | 10.89 | 10.97 |
| fr | 10.52 | 11.49 | 9.86 | 10.46 |
| it | 10.12 | 10.81 | 9.80 | 10.18 |
| ja | 9.74 | 9.67 | 8.20 | 8.69 |
| ko | 10.04 | 9.47 | 9.23 | 8.42 |
| nl | 9.56 | 11.99 | 8.91 | 11.14 |
| pl | 10.52 | 10.70 | 9.55 | 7.74 |
| pt | 9.17 | 9.80 | 9.11 | 8.95 |
| vi | 8.31 | 9.58 | 7.59 | 8.24 |
| zh | 9.30 | 10.02 | 7.92 | 8.39 |
| **All** | **9.96** | **10.71** | **9.28** | **9.37** |
| The version 1 drafts | 8.42 | 8.95 | 6.02 | 4.28 |
| CTC baseline, all | 1.00 | | 1.00 | |

Read speech is from official test splits, spontaneous speech from recordings (YODAS, People's Speech) or speakers
(VoxPopuli) kept out of training. YODAS does not name channels, so a speaker can be in both. Arabic, Greek, Korean,
Vietnamese and Chinese have fewer than ten spontaneous recordings each, so those numbers are rough.
The CTC baseline is the target's own word timestamp head as the proposer: its best path is not a usable transcript, so
it gains nothing.

With 7 proposals the mean over everything is 6.75 rather than 10.53 for the 2B, and 6.37 rather than 9.35 for Nano.
Positions of a block see each other, so fewer proposals are another pass, not a part of the longer one.

Speculative output equaled one-token greedy decoding on every test transcript tried in FP32 (438 for each target).
In BF16 a rounding tie can differ.

The drafts were trained on about 1,620 hours each, most of it spontaneous, for 100,000 steps. The 2B's version 1 draft
had the same audio and steps; Nano's had only 195 hours of read speech and 20,000 steps, so its gain comes from the data
as well as the design.

| | 2B | Nano |
| --- | ---: | ---: |
| Draft layers, and the target layers they start from (0-based) | 2: 3, 7 | 2: 1, 3 |
| Target layers whose outputs are the context | 1, 2, 3, 4, 5 | 0, 1, 2, 3 |
| Parameters | 44.9 M | 43.8 M |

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

These train on read speech alone, on the Mac. The published drafts had more data:

### The published drafts, on Colab

`colab/full.py` collects the audio, labels it, trains and evaluates, all on one GPU. Nano's draft took 3.5 hours on an A100
and 35 compute units. It keeps everything finished in `dflash-<target>-spoken` on Google Drive (about 80 GB). The 2B's
draft was trained by `colab/ablation.py` from features collected earlier: 100,000 steps in about five hours on an L4.
Both go on from the last checkpoint on a new VM, and release the VM at the end, on an error or when it stalls.

```sh
python3 colab/notebook.py full dflash-full.ipynb        # upload to Colab, choose a GPU, run all, allow Drive
# or from the Mac, with the colab CLI: Nano, then the 2B from the features on Drive
SCRIPT=full bash colab/full_drive.sh run 'RUN_TARGET=nano|RUN_STEPS=100000|RUN_HOLD=30'
bash colab/full_drive.sh run 'RUN_STEPS=100000|RUN_VARIANTS=F-0|RUN_OUT=dflash2-enc|RUN_SHARE=1|RUN_FROM_DISK=1'
uv run python -m cohere_dflash.export checkpoint 2b run/best outputs/cohere-transcribe-2.0-dflash       # on the Mac
uv run python -m cohere_dflash.evaluate 2b test run/best --json outputs/eval/2b-dflash-test.json
uv run python -m cohere_dflash.evaluate 2b test run/best --slots 7 --json outputs/eval/2b-dflash-test-7.json
uv run python -m cohere_dflash.card 2b outputs/cohere-transcribe-2.0-dflash
```

The parts also run alone on an NVIDIA GPU: `cohere_dflash.spoken`, `cohere_dflash.cuda.label`, `cohere_dflash.cuda.train`
and `cohere_dflash.cuda.evaluate`. For the card, `outputs/eval/<target>-data.json` holds the hours by source and language.

### Notes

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
| [YODAS](https://huggingface.co/datasets/espnet/yodas) | CC-BY-4.0; the videos CC-BY-3.0 | all 14 | training, development, test |
| [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) | CC0-1.0 | de en es fr it nl pl | training, development, test |
| [People's Speech](https://huggingface.co/datasets/MLCommons/peoples_speech), `clean` and `dirty` | CC-BY | en | training, development, test |

The labels are the target's own greedy transcripts, verbatim and clean; the datasets' transcripts are not used.
The read training, development and test audio come from the datasets' own separate splits. Common Voice's unvalidated clips
(`other`), used for Greek and Vietnamese, are also filtered by speaker against its development and test splits.
The published drafts also trained on more of Common Voice (`other` for Chinese and Arabic), filtered the same way.

Spontaneous recordings (speakers, for VoxPopuli) are divided at random between training, development and test. Short
pieces are joined to 20 to 35 s. Many YODAS videos hold music or another language than their label, so its clips are
kept only if the target's transcript is in the right language, dense enough and not repetitive (`clean.py`).

Test clips whose text also occurs in training are left out: 99 for the 2B and 93 for Nano.

## Test

```sh
uv run pytest
uv run ruff check src tests
```

`tests/test_target.py` checks the MLX target against the release's own transcripts. `tests/test_draft.py` checks the
draft's passes, the file format, the decoding loop, the data split, and every exported `parity.safetensors`.

Weights, datasets and checkpoints stay out of git.

## License

The code is Apache-2.0, in [LICENSE](LICENSE). The published drafts are Apache-2.0 too, as the models they start from. The
training audio keeps its own licenses, listed under [Data](#data).
