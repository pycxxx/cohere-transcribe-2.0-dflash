"""The draft's two forward passes, its file format, the decoding loop and the accept walk."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from cohere_dflash.data import MAX_S, usable
from cohere_dflash.dataset import OVERLAP, Features
from cohere_dflash.decode import speculate
from cohere_dflash.draft import FORMAT_VERSION, Draft, default_config, load, save
from cohere_dflash.evaluate import walk
from cohere_dflash.target import EOS, Target, cross_mask, greedy

FP32 = mx.float32


@pytest.fixture(scope="module")
def target():
    return Target("nano", dtype=FP32, encoder=False)


@pytest.fixture(scope="module")
def draft(target):
    mx.random.seed(1)
    d = Draft(default_config("nano", target.config, [1, 3], [0, 1, 2]))
    d.warm_start(target.decoder)
    d.selector.next_embed = mx.random.normal(d.selector.next_embed.shape)
    for layer in d.convs:
        for conv in layer.values():
            conv.base_kernel = conv.base_kernel + 0.1 * mx.random.normal(conv.base_kernel.shape)
            conv.kernel_projection.weight = 0.01 * mx.random.normal(conv.kernel_projection.weight.shape)
    return d


def close(a, b, tol=2e-3):
    return mx.abs(a - b).max().item() <= tol * mx.abs(b).max().item()


def test_packed_pass_is_the_reference_pass(target, draft):
    mx.random.seed(2)
    dec, layers = target.decoder, draft.config["target_layers"]
    bridged = mx.random.normal((2, 40, 1024))
    lengths = mx.array([40, 25])
    ids = mx.random.randint(300, 16000, (2, 30))
    cross, cm = dec.cross(bridged), cross_mask(lengths, 40)
    outputs = []
    dec(ids, cross, cm, outputs=outputs)
    context = draft.context_kv(draft.features(outputs))
    pos = mx.array([[6, 9, 20], [12, 7, 29]])
    rows = mx.arange(2)[:, None]
    emb = dec.embedding(ids[rows, pos])
    packed = draft.hidden_packed(emb, pos, context, [cross[m] for m in layers], cm, 15)
    for b in range(2):
        for n in range(3):
            p = pos[b, n].item()
            one = draft.hidden(emb[b, n : n + 1], p, [tuple(x[b : b + 1, :, :p] for x in kv) for kv in context],
                               [tuple(x[b : b + 1, :, : lengths[b].item()] for x in cross[m]) for m in layers], 15)
            assert close(packed[b, n], one[0])


def test_context_grows_by_the_verified_rows(target, draft):
    outputs = []
    target.decoder(mx.random.randint(300, 16000, (1, 9)), target.decoder.cross(mx.random.normal((1, 20, 1024))), None,
                   outputs=outputs)
    rows = draft.features(outputs)
    parts = draft.context_kv(rows[:, :6]), draft.context_kv(rows[:, 6:], 6)
    for whole, first, rest in zip(draft.context_kv(rows), *parts):
        assert all(close(mx.concatenate(x, axis=2), w) for w, x in zip(whole, zip(first, rest)))


def test_output_is_greedy_whatever_is_proposed(target, draft):
    mx.random.seed(3)
    bridged = mx.random.normal((1, 30, 1024)) * 3
    prompt = target.prompt("en", "clean")
    ref = greedy(target, bridged, mx.array([30]), mx.array([prompt]), 40)[0]

    def oracle(out, slots):
        good = ref[len(out) : len(out) + slots]
        return good[: len(good) // 2] + [77]

    for propose in (None, oracle, lambda out, slots: [EOS] * slots):
        out, accepts = speculate(target, draft, bridged, prompt, 40, propose=propose)
        assert out == ref
        assert sum(accepts) == len(ref) - 1


def test_round_trip_and_version(tmp_path, draft):
    save(draft, tmp_path)
    assert load(tmp_path).config == draft.config
    c = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps(c | {"format_version": 99}))
    with pytest.raises(ValueError):
        load(tmp_path)


def test_walk():
    tokens = [5, 6, 7, 8, 9, EOS]
    perfect = [tokens[i + 1 :] for i in range(6)]
    assert walk(tokens, perfect) == [5]
    assert walk(tokens, [[0]] * 6) == [1] * 5
    assert walk(tokens, [[6, 7, 0], [], [], [9, 0], [], []]) == [3, 2]


def test_evaluation_audio_is_not_in_training():
    def clips(split):
        return {(r["source"], r["lang"], r["clip"]) for f in Path("data/audio", split).glob("*.jsonl")
                for r in map(json.loads, open(f))}

    held = clips("test") | clips("dev")
    if not held:
        pytest.skip("no data")
    assert not held & clips("train")
    assert not clips("test") & clips("dev")


def test_sentences_seen_in_training_are_left_out_of_the_test():
    if not OVERLAP.exists() or not Path("data/features/nano/test").exists():
        pytest.skip("no data")
    drop = {tuple(x) for x in json.loads(OVERLAP.read_text())}
    kept = {(r["pack"], r["clip"]) for r, *_ in Features("nano", "test").items}
    every = {(r["pack"], r["clip"]) for r, *_ in Features("nano", "test", overlap=True).items}
    assert drop and drop <= every and kept == every - drop


def test_usable():
    assert usable(np.ones(32000, np.float32))
    assert not usable(np.zeros(32000, np.float32))
    assert not usable(np.ones(int((MAX_S + 1) * 16000), np.float32))


@pytest.mark.parametrize("path", sorted(Path("outputs").glob("*/parity.safetensors"))
                         + sorted(Path("outputs/fixtures").glob("*/parity.safetensors")), ids=str)
def test_parity_file(path):
    if json.loads((path.parent / "config.json").read_text())["format_version"] != FORMAT_VERSION:
        pytest.skip("an older format")
    d, t = load(path.parent, FP32), mx.load(str(path))
    name = "nano" if d.config["target"]["repo"].endswith("nano") else "2b"
    dec, n = Target(name, FP32, encoder=False).decoder, d.config["num_hidden_layers"]
    for case in ("first", "middle"):
        g = {k[len(case) + 1 :]: v for k, v in t.items() if k.startswith(case)}
        rows = mx.concatenate([g[f"target_output.{i}"] for i in range(len(d.config["context_layers"]))], axis=-1)
        context = d.context_kv(rows[None])
        for j, kv in enumerate(context):
            assert all(close(x[0], g[f"self_{c}.{j}"], 1e-3) for c, x in zip("kv", kv))
        z = d.hidden(g["anchor_embed"][None], g["anchor_position"].item(), context,
                     [(g[f"cross_k.{j}"][None], g[f"cross_v.{j}"][None]) for j in range(n)], d.config["num_proposals"])
        assert close(z[0], g["hidden"], 1e-3)
        assert (d.select(z, dec.logits(z), g["anchor_id"])[0] == g["proposal"]).all()
