"""The MLX target against the transcripts the release ships for its own test clips."""

import json

import mlx.core as mx
import pytest
import soundfile as sf
from huggingface_hub import snapshot_download

from cohere_dflash.target import TARGETS, Target, features, greedy


@pytest.mark.parametrize("name", ["nano", "2b"])
def test_release_transcripts(name):
    repo, revision = TARGETS[name]
    d = snapshot_download(repo, revision=revision, allow_patterns=["tests/*"])
    samples = json.load(open(d + "/tests/samples.json"))["samples"]
    target = Target(name)
    same = total = 0
    for i in range(0, len(samples), 7):
        batch = samples[i : i + 7]
        mel, n = features([sf.read(f"{d}/tests/{s['audio']}", dtype="float32")[0] for s in batch])
        enc, lengths, _ = target.encoder(mel.astype(target.dtype), n)
        enc = target.decoder.encoder_bridge(enc)
        for mode in ("verbatim", "clean"):
            prompts = mx.array([target.prompt(s["language"], mode) for s in batch])
            for s, ids in zip(batch, greedy(target, enc, lengths, prompts)):
                same += target.tokenizer.decode(ids[:-1]).strip() == s["outputs"][mode]["transcript"].strip()
                total += 1
    assert same / total >= 0.85, (same, total)
