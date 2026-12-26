"""Write a draft's model card from its evaluation files: `python -m cohere_dflash.card TARGET OUT_DIR`."""

import json
import sys
from pathlib import Path

from .dataset import MODES, OVERLAP
from .evaluate import ratio
from .target import TARGETS

EVAL = Path("outputs/eval")
ENGINE = Path("docs/engine-results.json")
NAMES = {"2b": "Cohere Transcribe 2", "nano": "Cohere Transcribe 2 Nano"}
SOURCES = {
    "fleurs": ("FLEURS", "google/fleurs", "CC-BY-4.0"),
    "mls": ("Multilingual LibriSpeech", "facebook/multilingual_librispeech", "CC-BY-4.0"),
    "cv": ("Common Voice 22", "fsicoli/common_voice_22_0", "CC0-1.0"),
    "zeroth": ("Zeroth-Korean", "kresnik/zeroth_korean", "CC-BY-4.0"),
}


def read(path):
    return {tuple(k.split("/")): v for k, v in json.loads(path.read_text()).items()}


def hours(split):
    """{(source, lang): hours} of the audio on disk."""
    out = {}
    for f in sorted(Path("data/audio", split).glob("*.jsonl")):
        source, lang = f.stem.split("_")
        out[source, lang] = sum(json.loads(x)["seconds"] for x in open(f)) / 3600
    return out


def accept_table(draft, ctc):
    rows = ["| Language | Verbatim | Clean | CTC head, verbatim | CTC head, clean |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for lang in [*sorted({k[1] for k in draft}), None]:
        cells = [f"{ratio(t, lang=lang, mode=m):.2f}" for t in (draft, ctc) for m in MODES]
        rows.append(f"| {lang or '**All**'} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def cost_table(cost):
    rows = ["| Proposals | Tokens per pass | Verification pass alone, ms | Draft and verification, ms | "
            "Estimated decoder speedup |",
            "| ---: | ---: | ---: | ---: | ---: |"]
    rows += [f"| {r['slots']} | {r['accept']:.2f} | {r['verify_ms']:.2f} | {r['cycle_ms']:.2f} | "
             f"{r['estimated_speedup']:.1f}x |" for r in cost["rows"]]
    return "\n".join(rows)


def engine_table(rows):
    out = ["| Recording | Batch | Decoder, plain | Decoder, draft | Total, plain | Total, draft | Total speedup |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    out += [f"| {rec} | {batch} | {dp:.1f} | {dd:.1f} | {tp:.1f} | **{td:.1f}** | {tp / td:.2f}x |"
            for rec, batch, dp, dd, tp, td in rows]
    return "\n".join(out)


def faster(theirs, ours):
    return f"{100 * (theirs / ours - 1):.0f}% ({theirs / ours:.1f}x)"


def versus_table(rows):
    out = ["| Recording | Batch | tsplash | tsplash with this draft |", "| --- | ---: | ---: | ---: |"]
    out += [f"| {rec} | {batch} | {faster(cpp, plain)} | **{faster(cpp, draft)}** |"
            for rec, batch, cpp, plain, draft in rows]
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
    draft, ctc = read(EVAL / f"{name}-dflash-test.json"), read(EVAL / f"{name}-ctc-test.json")
    cost = json.loads((EVAL / f"{name}-cost.json").read_text())
    run = json.loads((EVAL / f"{name}-run.json").read_text())
    results = json.loads(ENGINE.read_text())
    engine, machine = results[name], results["machine"]
    except_row = " but the FLEURS one, where 15 took 68.5 ms" if name == "2b" else ""
    left_out = len(json.loads(OVERLAP.read_text()))
    train, test = hours("train"), hours("test")
    repo, revision = TARGETS[name]
    langs = sorted({lang for _, lang in train})
    used = [s for s in SOURCES if any(k[0] == s for k in train)]
    data = "\n".join(
        f"| [{SOURCES[s][0]}](https://huggingface.co/datasets/{SOURCES[s][1]}) | {SOURCES[s][2]} | "
        f"{' '.join(k[1] for k in train if k[0] == s)} | {sum(v for k, v in train.items() if k[0] == s):.0f} |"
        for s in used)
    tested = [s for s in used if any(k[0] == s for k in test)]
    by_source = ", ".join(f"{SOURCES[s][0]} {ratio(draft, source=s):.2f}" for s in tested)
    front = "\n".join(["---", "license: apache-2.0", f"base_model: {repo}", "language:", *(f"- {x}" for x in langs),
                       "datasets:", *(f"- {SOURCES[s][1]}" for s in used), "tags:", "- speculative-decoding", "- dflash",
                       "- automatic-speech-recognition", "---"])
    size = (out / "model.safetensors").stat().st_size
    return f"""{front}
# {out.name}

A speculative decoding draft for [{NAMES[name]}](https://huggingface.co/{repo}).
It proposes up to {config['num_proposals']} tokens in one pass; the target checks them in one pass. The transcript stays
the target's own greedy transcript, up to rounding differences between wide and one-token passes.

This is not a speech recognition model: it needs the target, and an engine that implements the draft
format (`format_version` {config['format_version']}), such as
[tsplash](https://github.com/pycxxx/tsplash). The training code and the format are in
[cohere-transcribe-2.0-dflash](https://github.com/pycxxx/cohere-transcribe-2.0-dflash).

```sh
hf download {repo} --local-dir target
hf download pycxxx/{out.name} --local-dir draft
build/tsplash --model target --draft draft recording.wav
```

| | |
| --- | --- |
| Target | `{repo}` at `{revision}` |
| Draft layers | {config['num_hidden_layers']}, reading the K/V of target layers {config['target_layers']} (0-based) |
| Parameters | {size / 2e6:.1f} M ({size / 1e6:.0f} MB, BF16) |
| Weights start from | The target's decoder layers |

## Faster than transcribe.cpp by

{versus_table(results["versus"][name])}

Faster means speed: 100% faster is half the time. Total time to transcribe a recording against transcribe.cpp
`fcdf11ce` with Q8_0 weights, on a MacBook Pro with an M5 Pro (20 GPU cores) and 64 GB of memory.

## Tokens per verification pass

Held-out audio: official test splits, {sum(test.values()):.1f} hours, {config['num_proposals']} proposals.
{left_out} Common Voice clips whose sentence also occurs in training are left out.
A value of 1 means no gain.
"CTC head" is the baseline that needs no training: the target's word timestamp head as the proposer.

{accept_table(draft, ctc)}

By source: {by_source}.

## Measured speedup

In the [tsplash](https://github.com/pycxxx/tsplash) engine (C++ and Metal, int8 weights)
with 7 proposals, on a {machine}, macOS 27.0.1,
2026-12-26. Milliseconds per recording; the total includes the encoder, which a draft does not speed up.

{engine_table(engine)}

Medians of 6 runs; the FLEURS row is the mean over 28 test clips in 14 languages, 2 runs each. The transcripts were
the same with and without the draft in every run. Of 7, 11 and 15 proposals, 7 were
the fastest in every row{except_row}.

## Memory

On the same Mac; transcribe.cpp (`fcdf11ce`, Q8_0) has no draft and is there for comparison.

{memory_table(results["memory"][name])}

**Footprint** is the process's peak memory as macOS counts it, loading included. It leaves out weights used straight
from a mapped file, as transcribe.cpp does; **Metal**, the peak of all GPU buffers, includes them. The two overlap,
so do not add them.

## GPU power

**These were measured before the encoder moved from BF16 to int8.** **GPU peak** is the highest average power over
500 ms, and **GPU energy** is per recording, without loading. Both are the whole GPU's. GPU utilisation peaked at 96 to
100% in every row.

{power_table(results["power"][name])}

The draft adds about 40 MB. It saved energy one recording at a time, and cost slightly more in a batch of 8.

## Estimated decoder speedup by number of proposals

**Estimates from MLX, not engine measurements.** Pass times are from MLX in BF16 on an Apple M5 Pro with 64 GB, for one
clip; one-token decoding took {cost['one_token_ms']:.2f} ms per token. It covers the decoder only, not the encoder,
and an optimized engine has other costs.

{cost_table(cost)}

## Training

The draft learned to predict the target's own greedy transcripts, verbatim and clean; no dataset transcript was
used. {run['note']}

| Source | License | Languages | Hours |
| --- | --- | --- | ---: |
{data}

Training, development and test audio come from the datasets' own separate splits.

## Limits

- Trained and tested on read speech. Expect fewer accepted tokens on spontaneous, noisy, long or code-switched audio.
- Speed was measured on one Mac (M5 Pro, 64 GB) only. In batches the gain is much smaller.
- The training set is small ({sum(train.values()):.0f} hours) next to what such drafts are usually trained on.

## License

Apache-2.0, as the target whose weights it starts from. The training audio's licenses are in the table above.
"""


def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    (out / "README.md").write_text(card(name, out))


if __name__ == "__main__":
    main()
