"""Write a draft's model card from its evaluation files: `python -m cohere_dflash.card {2b,nano} OUT_DIR`."""

import json
import sys
from pathlib import Path

from .dataset import OVERLAP
from .evaluate import ratio
from .target import TARGETS

EVAL = Path("outputs/eval")
ENGINE = Path("docs/engine-results.json")
ENERGY = {"2b": "made little difference", "nano": "cost 11% more"}      # in batches of 8
UTILISATION = {"2b": "96 to 100% in every row", "nano": "95 to 100%, but 87% with the draft on one Chinese recording"}
PODCAST = """
A 40-minute Chinese podcast, as a whole command with loading: transcribe.cpp 30.5 s, mlx-audio 29.4 s, tsplash with this
draft **8.9 s**.
"""
COUNT = {4: "four", 5: "five"}
NAMES = {"2b": "Cohere Transcribe 2", "nano": "Cohere Transcribe 2 Nano"}
SOURCES = {
    "fleurs": ("FLEURS", "google/fleurs", "CC-BY-4.0"),
    "mls": ("Multilingual LibriSpeech", "facebook/multilingual_librispeech", "CC-BY-4.0"),
    "cv": ("Common Voice 22", "fsicoli/common_voice_22_0", "CC0-1.0"),
    "zeroth": ("Zeroth-Korean", "kresnik/zeroth_korean", "CC-BY-4.0"),
    "yodas": ("YODAS", "espnet/yodas", "CC-BY-4.0; the videos CC-BY-3.0"),
    "vox": ("VoxPopuli", "facebook/voxpopuli", "CC0-1.0"),
    "peoples": ("People's Speech, `clean` and `dirty`", "MLCommons/peoples_speech", "CC-BY"),
}
SPOKEN = ("yodas", "vox", "peoples")


def read(path):
    return {tuple(k.split("/")): v for k, v in json.loads(path.read_text()).items()}


def hours(split):
    """{(source, lang): hours} of the audio on disk."""
    out = {}
    for f in sorted(Path("data/audio", split).glob("*.jsonl")):
        source, lang = f.stem.split("_")
        out[source, lang] = sum(json.loads(x)["seconds"] for x in open(f)) / 3600
    return out


def data_used(name):
    """Hours of the training and test audio by (source, lang), and the number of test clips left out."""
    f = EVAL / f"{name}-data.json"      # for audio that was labelled elsewhere
    if not f.exists():
        return hours("train"), hours("test"), len(json.loads(OVERLAP.read_text()))
    d = json.loads(f.read_text())
    return *({tuple(k.split("/")): v for k, v in d[s].items()} for s in ("train", "test")), d["left_out"]


def spoken_table(draft):
    """Read and spontaneous speech by language."""
    def part(spoken):
        return {k: v for k, v in draft.items() if k[0].startswith(SPOKEN) == spoken}

    rows = ["| Language | Read | Spontaneous |", "| --- | ---: | ---: |"]
    for lang in [*sorted({k[1] for k in draft}), None]:
        cells = [f"{ratio(part(s), lang=lang):.2f}" for s in (False, True)]
        rows.append(f"| {lang} | {cells[0]} | {cells[1]} |" if lang else f"| **All** | **{cells[0]}** | **{cells[1]}** |")
    return "\n".join(rows)


def engine_table(rows):
    out = ["| Recording | Batch | Decoder, plain | Decoder, 7 | Decoder, 15 | Total, plain | Total, 7 | Total, 15 | "
           "Total speedup, 7 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for rec, batch, *ms in rows:
        cells = [f"{x:.1f}" for x in ms]
        best = min((4, 5), key=ms.__getitem__)
        cells[best] = f"**{cells[best]}**"
        out.append(f"| {rec} | {batch} | {' | '.join(cells)} | {ms[3] / ms[4]:.2f}x |")
    return "\n".join(out)


def faster(theirs, ours):
    return f"**{100 * (theirs / ours - 1):.0f}%**" if theirs else "-"


def versus_table(rows):
    out = ["| Recording | Batch | transcribe.cpp | mlx-audio | tsplash, no draft | tsplash, this draft | "
           "Faster than transcribe.cpp | Faster than mlx-audio |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    out += [f"| {rec} | {batch} | {cpp:.1f} ms | {f'{mlx:.1f} ms' if mlx else '-'} | {plain:.1f} ms | "
            f"**{draft:.1f} ms** | {faster(cpp, draft)} | {faster(mlx, draft)} |"
            for rec, batch, cpp, mlx, plain, draft in rows]
    return "\n".join(out)


def memory_table(rows):
    out = ["| Recording | Batch | Engine | Footprint, GB | Metal, GB |", "| --- | ---: | --- | ---: | ---: |"]
    out += [f"| {rec} | {batch} | {engine} | {foot / 1000:.2f} | {metal / 1000:.2f} |"
            for rec, batch, engine, foot, metal in rows]
    return "\n".join(out)


def power_table(rows):
    out = ["| Recording | Batch | Engine | GPU peak, W | GPU energy, J |", "| --- | ---: | --- | ---: | ---: |"]
    out += [f"| {rec} | {batch} | {engine} | {watts:.1f} | {joules:.2f} |"
            for rec, batch, engine, watts, joules in rows]
    return "\n".join(out)


def card(name, out):
    config = json.loads((out / "config.json").read_text())
    draft, fewer = read(EVAL / f"{name}-dflash-test.json"), read(EVAL / f"{name}-dflash-test-7.json")
    run = json.loads((EVAL / f"{name}-run.json").read_text())
    results = json.loads(ENGINE.read_text())
    engine, machine = results[name], results["machine"]
    train, test, left_out = data_used(name)
    repo, revision = TARGETS[name]
    langs = sorted({lang for _, lang in train})
    used = [s for s in SOURCES if any(k[0] == s for k in train)]
    data = "\n".join(
        f"| [{SOURCES[s][0]}](https://huggingface.co/datasets/{SOURCES[s][1]}) | {SOURCES[s][2]} | "
        f"{' '.join(k[1] for k in train if k[0] == s)} | {sum(v for k, v in train.items() if k[0] == s):.0f} |"
        for s in used)
    tested = [s for s in used if any(k[0] == s for k in test)]
    by_source = ", ".join(f"{SOURCES[s][0].split(',')[0]} "
                          f"{ratio({k: v for k, v in draft.items() if k[0].startswith(s)}):.2f}" for s in tested)
    accept = f"""Held-out audio, {sum(test.values()):.1f} hours, {config['num_proposals']} proposals, both modes.
Read speech is from the datasets' official test splits. Spontaneous speech is from recordings (YouTube, People's Speech)
or speakers (VoxPopuli) kept out of training; YODAS does not name channels, so a speaker can be in both.
{left_out} clips whose text also occurs in training are left out. A value of 1 means no gain.

{spoken_table(draft)}

Arabic, Greek, Korean, Vietnamese and Chinese have fewer than ten spontaneous recordings each, so their numbers are
rough. With 7 proposals the mean over everything is {ratio(fewer):.2f} rather than {ratio(draft):.2f}."""
    layers, reads = config["num_hidden_layers"], config["target_layers"]
    front = "\n".join(["---", "license: apache-2.0", f"base_model: {repo}", "language:", *(f"- {x}" for x in langs),
                       "datasets:", *(f"- {SOURCES[s][1]}" for s in used), "tags:", "- speculative-decoding", "- dflash",
                       "- automatic-speech-recognition", "---"])
    size = (out / "model.safetensors").stat().st_size
    fused = COUNT[len(config["context_layers"])]
    tested = "Tested on a small sample (56 hours, 2,500 steps each)"
    why = "More is slower here: the target has only 8"
    if name == "nano":
        tested = "Tested with the 2B only, on a small sample (56 hours, 2,500 steps each)"
        why = "Chosen on the 2B, where more was slower; Nano has only 4"
    return f"""{front}
# {out.name}

> [!WARNING]
> **Experimental, still in development and testing.** The design, the weights and the draft format may change without
> notice. Pin a revision if you depend on this one.
>
> **This is DFlash 2 with cross-attention added, not a standard DFlash 2 draft.** Tools that expect a DFlash 2 checkpoint
> cannot load it. See [Differences from DFlash 2](#differences-from-dflash-2).

A speculative decoding draft for [{NAMES[name]}](https://huggingface.co/{repo}).
It proposes up to {config['num_proposals']} tokens in one pass; the target checks them in one pass. The transcript stays
the target's own greedy transcript, up to rounding differences between wide and one-token passes.

This is not a speech recognition model: it needs the target, and an engine that implements the draft
format (`format_version` {config['format_version']}), such as
[tsplash](https://github.com/pycxxx/tsplash). The training code and the format are in
[cohere-transcribe-2.0-dflash](https://github.com/pycxxx/cohere-transcribe-2.0-dflash).

With tsplash 0.1.0 or later (`brew install pycxxx/tap/tsplash`):

```sh
hf download {repo} --local-dir target
hf download pycxxx/{out.name} --local-dir draft
tsplash --model target --draft draft recording.wav
```

| | |
| --- | --- |
| Target | `{repo}` at `{revision}` |
| Draft layers | {layers}, reading the encoder through the cross K/V of target layers {reads} (0-based) |
| Context | The outputs of target layers {config['context_layers']} |
| Parameters | {size / 2e6:.1f} M ({size / 1e6:.0f} MB, BF16) |
| Weights start from | The target's decoder layers {reads} |

## Differences from DFlash 2

[DFlash](https://arxiv.org/abs/2602.06036) drafts a whole block of tokens in one pass, and
[DFlash 2](https://inco.ai/blog/dflash2/) adds a selector that picks a coherent path through each position's candidates,
and small convolutions. This draft follows DFlash 2: a masked block whose positions see each other, the draft's own K/V
from {fused} target layers' hidden states, two-tap dynamic convolutions around every sublayer, and a selector over 16
candidates with rank {config['selector']['rank']}. It is an independent implementation. What differs:

| | DFlash 2 | This draft | Why |
| --- | --- | --- | --- |
| Audio | None; made for language models | Cross-attention to the encoder's output | See below |
| Draft layers | 5 in most published drafts | {layers} | {why} |

### Why the draft needs the encoder's output

A language model's draft can guess the next words from the text so far, which the target's hidden states already sum up.
In speech recognition the next words are decided by audio that has not been transcribed yet. The target's decoder
looks that audio up through cross-attention, one token at a time, so its hidden states say little about the words 5 or 15
positions ahead. Without the audio a draft can only guess from language; with it, the draft can listen ahead.

The difference is large. {tested}, in tokens per verification pass:

| Design | Read | Spontaneous |
| --- | ---: | ---: |
| DFlash, 5 layers | 1.71 | 1.58 |
| DFlash 2, 5 layers | 1.75 | 1.59 |
| DFlash with cross-attention, 5 layers | 5.27 | 4.42 |
| DFlash 2 with cross-attention, 5 layers | 7.00 | 5.44 |
| **DFlash 2 with cross-attention, 2 layers (this design)** | 5.99 | 4.54 |

At the same size, DFlash 2 goes from 1.75 to 7.00 on read speech with cross-attention. The encoder does not
run again: the draft reads the keys and values the target has already computed from its output.

Five layers have more tokens accepted, but each pass costs more: timed in MLX on an M5 Pro, two layers came out faster
per token. The target checks every token, so none of this affects the transcript.

## Speed: transcribe.cpp, mlx-audio, no draft, with this draft

{versus_table(results["versus"][name])}

Total time per recording, and how much faster tsplash is with this draft: 100% faster is half the time. All use 8-bit
weights: transcribe.cpp `fcdf11ce` with Q8_0, and mlx-audio 0.6.13 with `mlx-community`'s 8-bit conversion, which
has no batches for this model. The draft proposes 7 tokens at a time, tsplash's default. Medians, on a MacBook Pro with
an M5 Pro (20 GPU cores) and 64 GB of memory.
{PODCAST if name == "2b" else ""}
## Tokens per verification pass

{accept}

By source: {by_source}.

## What the draft adds

In the [tsplash](https://github.com/pycxxx/tsplash) engine (C++ and Metal, int8 weights)
with 7 proposals, the default since 0.2.1, and with `--draft-tokens 15`, on a {machine}, macOS 27.0.1,
2026-12-28. Milliseconds per recording; the total includes the encoder, which a draft does not speed up.

{engine_table(engine)}

Medians of 9 runs; the FLEURS row is the mean over 28 test clips in 14 languages, 2 runs each. The transcripts were
the same with and without the draft in every run.

15 is faster for one short recording at a time on an M5. 7 is for long recordings, which are decoded several chunks
together, and with the kernels for Macs before M5, tried on the same Mac.

## Memory

On the same Mac, with 7 proposals; transcribe.cpp (`fcdf11ce`, Q8_0) has no draft and is there for comparison.

{memory_table(results["memory"][name])}

**Footprint** is the process's peak memory as macOS counts it, loading included. It leaves out weights used straight
from a mapped file, as transcribe.cpp does; **Metal**, the peak of all GPU buffers, includes them. The two overlap,
so do not add them.

## GPU power

**GPU peak** is the highest average power over
500 ms, and **GPU energy** is per recording, without loading. Both are the whole GPU's.
GPU utilisation peaked at {UTILISATION[name]}.

{power_table(results["power"][name])}

The draft adds about 60 MB of GPU memory, 100 MB in a batch of 8. It saved energy one recording at a time, and
{ENERGY[name]} in a batch of 8.

## Training

The draft learned to predict the target's own greedy transcripts, verbatim and clean; no dataset transcript was
used. {run['note']}

| Source | License | Languages | Hours |
| --- | --- | --- | ---: |
{data}

Read speech comes from the datasets' own separate splits. Spontaneous recordings and speakers were
divided at random between training, development and test.

## Limits

- Fewer tokens are accepted on spontaneous Arabic than on any other language or on read speech.
- YODAS clips were kept only if the target's transcript was in the expected language and did not repeat itself, in the
  test too. Expect less on music, noise, other languages and code-switched audio.
- Speed was measured on one Mac (M5 Pro, 64 GB) only. In batches the gain is much smaller.

## License

Apache-2.0, as the target whose weights it starts from. The training audio's licenses are in the table above.
"""


def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    (out / "README.md").write_text(card(name, out))


if __name__ == "__main__":
    main()
